using Reactant, Test, CUDA, KernelAbstractions, Enzyme
using Adapt: Adapt
using BFloat16s: BFloat16
const ReactantCUDAExt = Base.get_extension(Reactant, :ReactantCUDAExt)

const RunningOnTPU = contains(string(Reactant.devices()[1]), "TPU")
const RunningOnCUDA = contains(string(Reactant.devices()[1]), "CUDA")

# LLVM's X86 backend marks bf16 vector types legal on hosts advertising avx512_bf16 but has
# no selection patterns for them, so vectorized bf16 code aborts during instruction
# selection. With LLVM.jl loaded (which installs a throwing fatal-error handler) that abort
# instead unwinds out of the codegen lock and hangs the session, ignoring SIGTERM -- which
# is a miserable thing to hit while bisecting something unrelated.
#
# Bounded by Julia version rather than by LLVM version: this is fixed in LLVM 19, but Julia
# may equally ship a workaround in a 1.12 patch release while still on LLVM 18, and then
# the test should start running again on its own.
# See JuliaLang/julia#62666 and JuliaLLVM/LLVM.jl#581.
const BF16IselBroken =
    Sys.ARCH === :x86_64 &&
    VERSION <= v"1.12.6" &&
    Sys.islinux() &&
    isfile("/proc/cpuinfo") &&
    occursin("avx512_bf16", read("/proc/cpuinfo", String))

@testset "Promote CuTraced" begin
    TFT = ReactantCUDAExt.CuTracedRNumber{Float64,1}
    FT = Float64
    @test Reactant.promote_traced_type(TFT, FT) == TFT
    @test Base.promote_type(TFT, FT) == FT
end

function clamp_kernel!(out, val, lo, hi)
    @inbounds out[1] = clamp(val, lo, hi)
    return nothing
end

function clamp!(out, val, lo, hi)
    @cuda blocks = 1 threads = 1 clamp_kernel!(out, val, lo, hi)
    return nothing
end

# `val`, `lo`, `hi` arrive as `CuTracedRNumber` inside the compiled kernel (like
# `w::FT` in "Convert mul" above), so `clamp(val, lo, hi)` exercises the same
# `Base.clamp` code path that failed to compile before the identity-`convert`
# ambiguity was fixed.
@testset "Clamp Kernel" begin
    if !RunningOnTPU
        for FT in (Float32, Float64)
            lo = Reactant.ConcreteRNumber(FT(1))
            hi = Reactant.ConcreteRNumber(FT(3))
            for (v, expected) in ((FT(0), FT(1)), (FT(2), FT(2)), (FT(5), FT(3)))
                out = Reactant.to_rarray(zeros(FT, 1))
                val = Reactant.ConcreteRNumber(v)
                @jit clamp!(out, val, lo, hi)
                @test Array(out)[1] ≈ expected
            end
        end
    else
        @warn "Skipping Clamp Kernel test on TPU"
    end
end

function square_kernel!(x, y)
    i = threadIdx().x
    x[i] *= y[i]
    # We don't yet auto lower this via polygeist
    # sync_threads()
    return nothing
end

# basic squaring on GPU
function square!(x, y)
    @cuda blocks = 1 threads = length(x) square_kernel!(x, y)
    return nothing
end

@testset "Square Kernel" begin
    oA = collect(1:1:64)
    A = Reactant.to_rarray(oA)
    B = Reactant.to_rarray(100 .* oA)
    @jit square!(A, B)
    @test all(Array(A) .≈ (oA .* oA .* 100))
    @test all(Array(B) .≈ (oA .* 100))
end

function square_sum(x, y)
    x = copy(x)
    square!(x, y)
    return sum(x)
end

# Reverse-mode AD through the square kernel: d/dx sum(x .* y) = y, d/dy = x
@testset "Square Kernel AD" begin
    if !RunningOnTPU
        oA = collect(Float64, 1:1:64)
        oB = 100 .* oA
        A = Reactant.to_rarray(oA)
        B = Reactant.to_rarray(oB)
        dA, dB = @jit optimize = :kernelad Enzyme.gradient(Reverse, square_sum, A, B)
        @test Array(dA) ≈ oB
        @test Array(dB) ≈ oA
        @test Array(A) == oA
    else
        @warn "Skipping Square Kernel AD test on TPU"
    end
end

@static if VERSION >= v"1.12"
    if BF16IselBroken
        @warn "Skipping BF16 kernel tests: this host advertises avx512_bf16 and Julia's \
               LLVM ($(Base.libllvm_version)) cannot select bf16 vectors, so the test \
               would abort or hang rather than fail. Re-run with \
               `--cpu-target=$(Sys.CPU_NAME),-avx512bf16` to exercise them. \
               See JuliaLang/julia#62666."
    else
        @testset "Square BF16 raised Kernel" begin
            oA = collect(BFloat16, 1:1:64)
            A = Reactant.to_rarray(oA)
            B = Reactant.to_rarray(100 .* oA)
            @jit raise = true square!(A, B)
            @test all(Array(A) .≈ (oA .* oA .* 100))
            @test all(Array(B) .≈ (oA .* 100))
        end

        @testset "Square BF16 Kernel raise=false vs raise=true" begin
            oA = collect(BFloat16, 1:1:64)
            oB = 100 .* oA

            A_noraise = Reactant.to_rarray(oA)
            B_noraise = Reactant.to_rarray(oB)
            @jit raise = false square!(A_noraise, B_noraise)

            A_raise = Reactant.to_rarray(oA)
            B_raise = Reactant.to_rarray(oB)
            @jit raise = true square!(A_raise, B_raise)

            @test eltype(Array(A_noraise)) == BFloat16
            @test Array(A_noraise) == Array(A_raise)
            @test Array(B_noraise) == Array(B_raise)
            @test all(Array(A_noraise) .≈ (oA .* oB))
            @test Array(B_noraise) == oB
        end
    end
end

function sin_kernel!(x, y)
    i = threadIdx().x
    x[i] *= sin(y[i])
    return nothing
end

# basic squaring on GPU
function sin!(x, y)
    @cuda blocks = 1 threads = length(x) sin_kernel!(x, y)
    return nothing
end

function reshape_kernel!(out, x)
    xr = reshape(x, 2, 2)
    @inbounds out[1] = xr[1, 2]
    return nothing
end

function reshape!(out, x)
    @cuda blocks = 1 threads = 1 reshape_kernel!(out, x)
    return nothing
end

@testset "Reshape Kernel" begin
    x = Reactant.to_rarray([1.0, 2.0, 3.0, 4.0])
    out = Reactant.to_rarray(zeros(Float64, 1))

    @jit reshape!(out, x)
    @test Array(out) == [3.0]
end

@testset "Sin Kernel" begin
    oA = collect(Float64, 1:1:64)
    A = Reactant.to_rarray(oA)
    B = Reactant.to_rarray(100 .* oA)
    @jit sin!(A, B)
    @test all(Array(A) .≈ oA .* sin.(oA .* 100))
    @test all(Array(B) .≈ (oA .* 100))
end

function smul_kernel!(x, y)
    i = threadIdx().x
    x[i] *= y
    return nothing
end

# basic squaring on GPU
function smul!(x)
    @cuda blocks = 1 threads = length(x) smul_kernel!(x, 3)
    @cuda blocks = 1 threads = length(x) smul_kernel!(x, 5)
    return nothing
end

@testset "Constant Op Kernel" begin
    oA = collect(1:1:64)
    A = Reactant.to_rarray(oA)
    @jit smul!(A)
    @test all(Array(A) .≈ oA .* 15)
end

function tuplef!(tup)
    tup[1][] += 2
    return nothing
end

function tuplef2!(tup)
    tup[2][] *= tup[1]
    return nothing
end

tuplef(a) = @cuda threads = 1 tuplef!((a,))
tuplef2(a) = @cuda threads = 1 tuplef2!((5, a))

@testset "Structured Kernel Arguments" begin
    A = Reactant.to_rarray(fill(1))
    @jit tuplef(A)
    @test all(Array(A) .≈ 3)

    A = Reactant.to_rarray(fill(1))
    @jit tuplef2(A)
    @test all(Array(A) .≈ 5)
end
A = Reactant.to_rarray(fill(1))
@jit tuplef2(A)
@test all(Array(A) .≈ 5)

# TODO(#2253) this same code fails if we use a 0-d array...?
# maybe weird cuda things
function aliased!(tup)
    x, y = tup
    x[1] *= y[1]
    return nothing
end

function aliased(s)
    tup = (s, s)
    @cuda threads = 1 aliased!(tup)
    return nothing
end

@testset "Aliasing arguments" begin
    a = Reactant.to_rarray([3])

    @jit aliased(a)
    @test all(Array(a) .== 9)
end

function cmul!(a, b)
    b[1] *= a[1]
    return nothing
end

function mixed(a, b)
    @cuda threads = 1 cmul!(a, b)
    return nothing
end

@testset "Non-traced argument" begin
    if CUDA.functional()
        a = CuArray([4])
        b = Reactant.to_rarray([3])
        @jit mixed(a, b)
        @test all(Array(a) .== 4)
        @test all(Array(b) .== 12)
    end
end

function mul_number_kernel!(x, y)
    i = threadIdx().x
    x[i] *= y
    return nothing
end

function mul_number!(x, y)
    @cuda blocks = 1 threads = length(x) mul_number_kernel!(x, y)
    return nothing
end

@testset "Mul Number" begin
    oA = collect(Float64, 1:1:64)
    A = Reactant.to_rarray(oA)
    B = ConcreteRNumber(3.1)
    @jit mul_number!(A, B)
    @test all(Array(A) .≈ oA .* 3.1)
end

function pow_number_kernel!(x, y)
    i = threadIdx().x
    x[i] *= (y^2)
    return nothing
end

function pow_number!(x, y)
    @cuda blocks = 1 threads = length(x) pow_number_kernel!(x, y)
    return nothing
end

@testset "Pow Number" begin
    oA = collect(Float64, 1:1:64)
    A = Reactant.to_rarray(oA)
    B = ConcreteRNumber(3.1)
    @jit pow_number!(A, B)
    @test all(Array(A) .≈ oA .* 3.1 * 3.1)
end

function searchsorted_kernel!(x, y)
    i = threadIdx().x
    times = 0:0.01:4.5
    z = searchsortedfirst(times, y)
    x[i] = z
    return nothing
end

function searchsorted!(x, y)
    @cuda blocks = 1 threads = length(x) searchsorted_kernel!(x, y)
    return nothing
end

@testset "Search sorted" begin
    oA = collect(Float64, 1:1:64)
    A = Reactant.to_rarray(oA)
    B = ConcreteRNumber(3.1)
    @test begin
        @jit searchsorted!(A, B)
        all(Array(A) .≈ 311)
    end broken = contains(string(Reactant.devices()[1]), "TPU")
end

function convert_mul_kernel!(Gu, w::FT) where {FT}
    r = FT(0.5) * w
    @inbounds Gu[1, 1, 1] = r
    return nothing
end

function convert_mul!(Gu, w)
    @cuda blocks = 1 threads = 1 convert_mul_kernel!(Gu, w)
    return nothing
end

@testset "Convert mul" begin
    w = Reactant.ConcreteRNumber(0.6)
    Gu = Reactant.to_rarray(ones(24, 24, 24))
    @jit convert_mul!(Gu, w)
    Gui = Array((Gu))
    @test Gui[1] ≈ 0.3
end

struct MyClock{T}
    time::T        # ConcreteRNumber{Float64} → TracedRNumber{Float64} inside @compile
    iteration::Int
end

Adapt.adapt_structure(to, c::MyClock) = (time=c.time, iteration=c.iteration)

# ── Case 2: no adapt_structure at all ─────────────────────────────────────
struct RawParams{T}
    dt::T          # same story — a traced scalar
    nsteps::Int
end

Adapt.@adapt_structure RawParams

struct MyClock2{T}
    time::T        # ConcreteRNumber{Float64} → TracedRNumber{Float64} inside @compile
    iteration::Int
end

function Adapt.adapt_structure(to, c::MyClock2)
    return (time=Adapt.adapt(to, c.time), iteration=c.iteration)
end

@kernel function _touch!(arr, clock, params)
    i = @index(Global)
    @inbounds arr[i] = arr[i] + Float64(clock.iteration) + Float64(params.nsteps)
end

function run!(arr, clock, params)
    backend = KernelAbstractions.get_backend(arr)
    _touch!(backend)(arr, clock, params; ndrange=length(arr))
    KernelAbstractions.synchronize(backend)
    return nothing
end

@testset "Oceananigans Clock" begin
    arr = Reactant.to_rarray(zeros(Float64, 16))
    clock = MyClock(ConcreteRNumber(0.0), 3)
    params = RawParams(ConcreteRNumber(0.1), 7)

    @test_throws "GPU kernel argument of type @NamedTuple{time::Reactant.TracedRNumber{Float64}, iteration::Int64} contains an unadapted traced value at field: time" Reactant.@compile raise =
        true raise_first = true sync = true run!(arr, clock, params)

    clock2 = MyClock2(ConcreteRNumber(0.0), 3)

    r_run! = Reactant.@compile raise = true raise_first = true sync = true run!(
        arr, clock2, params
    )
    r_run!(arr, clock2, params)

    @test all(==(10), Array(arr))
end

const stream_bug_seen = Float32[]
stream_bug_record(x) = (push!(stream_bug_seen, x); nothing)

function stream_bug_f(A)
    s = sum(A * A) # long-running producer on XLA's stream
    Reactant.Ops.julia_callback(stream_bug_record, (), s; has_side_effect=true)
    return s
end

# The julia callback must observe the value produced on XLA's stream, rather than racing
# with the (still running) producer kernel.
@testset "julia_callback stream ordering" begin
    if RunningOnCUDA
        n = 4096
        A = Reactant.to_rarray(ones(Float32, n, n))
        fc = @compile sync = true stream_bug_f(A)
        expected = Float32(n)^3
        for _ in 1:20
            s = Float32(fc(A))
            @test s == expected
            @test stream_bug_seen[end] == s
        end
    end
end

# KernelAbstractions forbids the explicit return JuliaFormatter would insert.
#! format: off
@kernel function fill_cartesian_indices_kernel!(out)
    i, j = @index(Global, NTuple)
    out[i, j] = i + 1000j
end
#! format: on

function fill_cartesian_indices!(out)
    fill_cartesian_indices_kernel!(get_backend(out))(out; ndrange=size(out))
    return out
end

@testset "Implicit CUDA workgroup split (#3815)" begin
    expected = [i + 1000j for i in 1:1024, j in 1:3]
    for raise in (false, true)
        out = Reactant.to_rarray(zeros(Int32, size(expected)))
        @jit raise = raise fill_cartesian_indices!(out)
        @test Array(out) == expected
    end
end
