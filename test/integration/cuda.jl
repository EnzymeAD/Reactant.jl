using Reactant, Test, CUDA, KernelAbstractions, Enzyme
using Adapt: Adapt
using BFloat16s: BFloat16
const ReactantCUDAExt = Base.get_extension(Reactant, :ReactantCUDAExt)

const RunningOnCPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cpu"
const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"
const RunningOnCUDA = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cuda"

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

function cb_double_kernel!(y, x)
    i = threadIdx().x
    y[i] = 2 * x[i]
    return nothing
end

function cb_double!(y, x)
    if RunningOnCUDA
        @cuda threads = length(x) cb_double_kernel!(y, x)
    else
        GPUCompiler = Reactant.GPUCompiler
        CUDACore = ReactantCUDAExt.CUDACore
        target = GPUCompiler.PTXCompilerTarget(; cap=v"7.5", ptx=v"7.0", debuginfo=true)
        params = CUDACore.CUDACompilerParams(; sm=CUDACore.SMVersion(7, 5), ptx=v"7.0")
        config = GPUCompiler.CompilerConfig(
            target,
            params;
            kernel=true,
            name=nothing,
            always_inline=false,
            libraries=false,
            validate=false,
        )
        tt = Tuple{
            CUDA.CuDeviceVector{Float32,CUDA.AS.Global},
            CUDA.CuDeviceVector{Float32,CUDA.AS.Global},
        }
        source = GPUCompiler.methodinstance(typeof(cb_double_kernel!), tt)
        job = GPUCompiler.CompilerJob(source, config)
        GPUCompiler.JuliaContext() do _
            ir, _ = CUDACore.invoke_frozen(GPUCompiler.compile, :llvm, job)
            Reactant.LLVM.dispose(ir)
        end
        y .= 2 .* x
    end
    return nothing
end

function cb_double(x)
    return Reactant.Ops.julia_callback(cb_double!, ((Float32, size(x)),), x)
end

function raised_square_sqrt_kernel!(x)
    i = threadIdx().x
    x[i] = sqrt(x[i] * x[i]) * x[i]
    return nothing
end

function raised_square_sqrt!(x)
    @cuda threads = length(x) raised_square_sqrt_kernel!(x)
    return nothing
end

# Must run before any earlier `@cuda` test compiles a `ReactantCUDAJob`: when
# `CUDACore.invoke_frozen` compiles a kernel in its initialization world before
# `GPUCompiler.get_interpreter(::CompilerJob)` has native code (e.g. under
# `--code-coverage`), Julia 1.12+ can attach that older-world code onto the latest-world
# `CodeInstance` and drop `ReactantCUDAExt`'s method-table overrides (#4072).
@testset "raise=true kernel after julia_callback CUDA compilation (#4072)" begin
    GPUCompiler = Reactant.GPUCompiler
    CUDACore = ReactantCUDAExt.CUDACore
    has_invoke_frozen =
        isdefined(CUDACore, :invoke_frozen) && isdefined(CUDACore, :_initialization_world)

    prev_init_world = has_invoke_frozen ? CUDACore._initialization_world[] : typemax(UInt)
    try
        if has_invoke_frozen && !RunningOnCUDA && prev_init_world == typemax(UInt)
            ext_world =
                which(
                    GPUCompiler.can_vectorize, Tuple{ReactantCUDAExt.ReactantCUDAJob}
                ).primary_world
            CUDACore._initialization_world[] = ext_world - 1
        end

        if RunningOnCUDA || (RunningOnCPU && has_invoke_frozen)
            x = Float32[1, 2, 3, 4]
            @test Array(@jit cb_double(Reactant.to_rarray(x))) == Float32[2, 4, 6, 8]
        end

        cuda_cap = v"5.0"
        cuda_ptx = v"6.3"
        base_params = if ReactantCUDAExt.CUVERSION == 6
            CUDACore.CUDACompilerParams(;
                sm=CUDACore.SMVersion(cuda_cap.major, cuda_cap.minor), ptx=cuda_ptx
            )
        else
            CUDACore.CUDACompilerParams(; cap=cuda_cap, ptx=cuda_ptx)
        end
        tt_k = Tuple{ReactantCUDAExt.CuTracedArray{Float32,1,1,(4,)}}
        src_k = GPUCompiler.methodinstance(typeof(raised_square_sqrt_kernel!), tt_k)
        for raising_flag in (false, true)
            cfg = GPUCompiler.CompilerConfig(
                GPUCompiler.PTXCompilerTarget(;
                    cap=cuda_cap, ptx=cuda_ptx, debuginfo=false
                ),
                ReactantCUDAExt.ReactantCUDACompilerParams(base_params, raising_flag);
                kernel=true,
                name=nothing,
                always_inline=false,
                optimize=false,
                cleanup=false,
                validate=false,
                libraries=false,
            )
            job = GPUCompiler.CompilerJob(src_k, cfg)
            if Reactant.GPUCOMPILER_2
                @test GPUCompiler.method_table(job) === CUDACore.method_table
            end
            if isdefined(GPUCompiler, :method_tables)
                mts = GPUCompiler.method_tables(job)
                @test CUDACore.method_table in mts
                if raising_flag
                    @test first(mts) === ReactantCUDAExt.REACTANT_CUDA_METHOD_TABLE
                else
                    @test !(ReactantCUDAExt.REACTANT_CUDA_METHOD_TABLE in mts)
                end
            end
        end

        a = Reactant.to_rarray(Float32[1, 2, 3, 4])
        ir = repr(@code_hlo optimize = false raise = true raised_square_sqrt!(a))
        @test occursin("read.ptx.sreg.tid", ir)
        @test occursin("__nv_sqrtf", ir)
        @test !occursin("julia_error", ir)
        @test !occursin("throw_complex_domainerror", ir)
        @jit raise = true raised_square_sqrt!(a)
        @test Array(a) ≈ Float32[1, 4, 9, 16]

        b = Reactant.to_rarray(Float32[1, 2, 3, 4])
        @jit raised_square_sqrt!(b)
        @test Array(b) ≈ Float32[1, 4, 9, 16]
    finally
        if has_invoke_frozen
            CUDACore._initialization_world[] = prev_init_world
        end
    end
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

function scale_kernel!(x, s)
    i = threadIdx().x
    x[i] *= s[]
    return nothing
end

function scale_sum(x, s)
    @cuda blocks = 1 threads = length(x) scale_kernel!(x, s)
    return sum(x)
end

# Every thread accumulates into the shadow of `s`: d/ds sum(x .* s) = sum(x)
@testset "Shared scalar Kernel AD" begin
    if !RunningOnTPU
        ox = collect(Float64, 1:1:64)
        x = Reactant.to_rarray(ox)
        s = Reactant.to_rarray(fill(3.0))
        dx, ds = @jit optimize = :kernelad Enzyme.gradient(Reverse, scale_sum, x, s)
        @test Array(dx) ≈ fill(3.0, 64)
        @test only(Array(ds)) ≈ sum(ox)
    else
        @warn "Skipping Shared scalar Kernel AD test on TPU"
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
    end broken = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"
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
stream_bug_record(x) = (push!(stream_bug_seen, @allowscalar(x[])); nothing)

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

const CUDACore = ReactantCUDAExt.CUDACore

function capability_kernel!(out)
    capability = CUDACore.compute_capability()
    @inbounds out[1] = capability.major
    @inbounds out[2] = capability.minor
    return nothing
end

capability!(out) = (@cuda capability_kernel!(out); nothing)

@testset "Kernels see the GPU they run on" begin
    out = Reactant.to_rarray(zeros(Int32, 2))
    if RunningOnCUDA
        expected = CUDA.zeros(Int32, 2)
        capability!(expected)
        @jit capability!(out)
        @test Array(out) == Array(expected)
    end

    # Raising must not depend on the GPU
    @jit raise = true capability!(out)
    @test Array(out) == [5, 0]
end

function add_kernel!(y, x)
    i = threadIdx().x
    @inbounds y[i] += x[i]
    return nothing
end

function double_kernel!(y)
    i = threadIdx().x
    @inbounds y[i] *= 2
    return nothing
end

function same_name!(y, x)
    @cuda threads = length(x) name = "kernel" always_inline = true add_kernel!(y, x)
    @cuda threads = length(x) name = "kernel" always_inline = true double_kernel!(y)
    return nothing
end
maxregs!(y, x) = (@cuda threads = length(x) maxregs = 32 add_kernel!(y, x); nothing)
function cooperative!(y, x)
    return (@cuda threads = length(x) cooperative = true add_kernel!(y, x); nothing)
end
# Newer versions of CUDA.jl call this option `arch`
capability!(out, cap) = (@cuda cap = cap capability_kernel!(out); nothing)
# `@cuda` in CUDA.jl 5 already rejects unknown options, so leave it out
unknown_option(x) = (CUDA.cufunction(() -> nothing; no_such_option=1); x)

@testset "`@cuda` options" begin
    x = Reactant.to_rarray(collect(1.0f0:64.0f0))
    y = Reactant.to_rarray(ones(Float32, 64))
    @jit same_name!(y, x)
    @test Array(y) == 2 .* ((1:64) .+ 1)

    y = Reactant.to_rarray(zeros(Float32, 64))
    @test_logs (:warn, r"`maxregs` is ignored") match_mode = :any @jit maxregs!(y, x)
    @test Array(y) == 1:64

    @test_throws "`cooperative` isn't supported" @jit cooperative!(y, x)
    @test_throws "no_such_option" @jit unknown_option(y)

    out = Reactant.to_rarray(zeros(Int32, 2))
    if RunningOnCUDA
        @jit capability!(out, v"7.0")
        @test Array(out) == [7, 0]
        @test_throws "can't run on this GPU" @jit capability!(out, v"99.0")
        @test_throws "only supported for kernels" @jit raise = true capability!(out, v"7.0")
    else
        @test_throws "only supported for kernels" @jit capability!(out, v"7.0")
    end
end

@kernel function fill_cartesian_indices_kernel!(out)
    i, j = @index(Global, NTuple)
    @inbounds out[i, j] = i + 1000j
end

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

function libdevice_load_cse_kernel!(x, y)
    i = threadIdx().x
    @inbounds begin
        a = x[i]
        s = sin(y[i])
        # Distinct same-width index expression so Julia's SSA optimizer does not CSE before
        # LLVM, while InstSimplify + GVN/EarlyCSE eliminates the second load once @__nv_sin
        # is memory(none) (including under raising/TPU where InstCombine is disabled and
        # LLVM.jl 9 preserves Int32 GEP indices instead of widening to Int).
        b = x[(i + one(i)) - one(i)]
        x[i] = a + b + s
    end
    return nothing
end

function libdevice_load_cse!(x, y)
    @cuda blocks = 1 threads = length(x) libdevice_load_cse_kernel!(x, y)
    return nothing
end

function libdevice_sincos_load_cse_kernel!(out_s, out_c, x, y)
    i = threadIdx().x
    @inbounds begin
        a = x[i]
        s, c = sincos(y[i])
        b = x[(i + one(i)) - one(i)]
        out_s[i] = a + s
        out_c[i] = b + c
    end
    return nothing
end

function libdevice_sincos_load_cse!(out_s, out_c, x, y)
    @cuda blocks = 1 threads = length(out_s) libdevice_sincos_load_cse_kernel!(
        out_s, out_c, x, y
    )
    return nothing
end

@testset "libdevice __nv_* memory attributes and load CSE" begin
    LLVM = Reactant.LLVM
    LLVM.Context() do ctx
        mod = LLVM.Module("libdevice_attr_test")
        f32 = LLVM.FloatType()
        f64 = LLVM.DoubleType()
        i64 = LLVM.Int64Type()
        vty = LLVM.VoidType()
        pty = LLVM.supports_typed_pointers(ctx) ? LLVM.PointerType(f32) : LLVM.PointerType()

        f_fabsf = LLVM.Function(mod, "__nv_fabsf", LLVM.FunctionType(f32, [f32]))
        f_sincosf = LLVM.Function(
            mod, "__nv_sincosf", LLVM.FunctionType(vty, [f32, pty, pty])
        )
        f_sincos_i64 = LLVM.Function(
            mod, "__nv_sincos", LLVM.FunctionType(vty, [f64, i64, i64])
        )
        f_nanf = LLVM.Function(mod, "__nv_nanf", LLVM.FunctionType(f32, [pty]))
        f_nan_i64 = LLVM.Function(mod, "__nv_nan", LLVM.FunctionType(f64, [i64]))
        f_unknown_ptr = LLVM.Function(
            mod, "__nv_unknown_ptr", LLVM.FunctionType(vty, [pty])
        )
        f_unknown_void = LLVM.Function(
            mod, "__nv_unknown_void", LLVM.FunctionType(vty, [i64])
        )
        f_other = LLVM.Function(mod, "other_external", LLVM.FunctionType(f32, [f32]))
        f_preattr = LLVM.Function(mod, "__nv_fabs", LLVM.FunctionType(f64, [f64]))
        if LLVM.version().major <= 15
            push!(LLVM.function_attributes(f_preattr), LLVM.EnumAttribute("readonly"))
        else
            push!(LLVM.function_attributes(f_preattr), LLVM.EnumAttribute("memory", 1))
        end

        ReactantCUDAExt.mark_libdevice_attributes!(mod)

        function has_enum(fn, name, val=nothing)
            any(collect(LLVM.function_attributes(fn))) do attr
                attr isa LLVM.EnumAttribute &&
                    LLVM.kind(attr) == LLVM.kind(LLVM.EnumAttribute(name)) &&
                    (val === nothing || LLVM.value(attr) == val)
            end
        end

        if LLVM.version().major <= 15
            @test has_enum(f_fabsf, "readnone")
            @test has_enum(f_sincosf, "argmemonly") && has_enum(f_sincosf, "writeonly")
            @test has_enum(f_nanf, "argmemonly") && has_enum(f_nanf, "readonly")
            @test has_enum(f_preattr, "readonly") && !has_enum(f_preattr, "readnone")
        else
            @test has_enum(f_fabsf, "memory", 0)
            @test has_enum(f_sincosf, "memory", 2)
            @test has_enum(f_nanf, "memory", 1)
            @test has_enum(f_preattr, "memory", 1)
        end
        for fn in (f_fabsf, f_sincosf, f_sincos_i64, f_nanf, f_nan_i64)
            @test has_enum(fn, "nounwind")
            @test has_enum(fn, "willreturn")
        end
        # Pointer-taking libdevice calls whose Ptr args lowered to i64 must NOT get
        # memory(none) or argmem-only (argmem would not cover inttoptr writes/reads).
        @test !ReactantCUDAExt.has_memory_attr(f_sincos_i64)
        @test !ReactantCUDAExt.has_memory_attr(f_nan_i64)
        @test !ReactantCUDAExt.has_memory_attr(f_unknown_ptr)
        @test !has_enum(f_unknown_ptr, "nounwind")
        @test !ReactantCUDAExt.has_memory_attr(f_unknown_void)
        @test !has_enum(f_unknown_void, "nounwind")
        @test !ReactantCUDAExt.has_memory_attr(f_other)
        @test !has_enum(f_other, "nounwind")
        LLVM.dispose(mod)
    end

    ox = collect(Float64, 1:16)
    oy = collect(Float64, range(0.1, 1.6; length=16))
    x = Reactant.to_rarray(ox)
    y = Reactant.to_rarray(oy)

    ir = repr(@code_hlo optimize = false libdevice_load_cse!(x, y))
    sin_decls = filter(
        l -> occursin("llvm.func", l) && occursin("@__nv_sin(", l), split(ir, "\n")
    )
    @test length(sin_decls) == 1
    @test occursin("other = none, argMem = none, inaccessibleMem = none", sin_decls[1])
    @test occursin("no_unwind", sin_decls[1])
    @test occursin("will_return", sin_decls[1])
    @test count(r"llvm\.load .*!llvm\.ptr<1>", ir) == 2

    @jit libdevice_load_cse!(x, y)
    @test Array(x) ≈ 2 .* ox .+ sin.(oy)

    x2 = Reactant.to_rarray(ox)
    out_s = Reactant.to_rarray(zeros(Float64, 16))
    out_c = Reactant.to_rarray(zeros(Float64, 16))
    ir_sc = repr(@code_hlo optimize = false libdevice_sincos_load_cse!(out_s, out_c, x2, y))
    sincos_decls = filter(
        l -> occursin("llvm.func", l) && occursin("@__nv_sincos(", l), split(ir_sc, "\n")
    )
    @test length(sincos_decls) == 1
    @test occursin("no_unwind", sincos_decls[1])
    @test occursin("will_return", sincos_decls[1])
    if occursin(r"@__nv_sincos\([^)]*!llvm\.ptr", sincos_decls[1])
        # Julia 1.12+ lowers Ptr{T} in `ccall(..., llvmcall)` to `!llvm.ptr`, so
        # `mark_libdevice_attributes!` marks `@__nv_sincos` as `memory(argmem: write)`.
        @test occursin(
            "other = none, argMem = write, inaccessibleMem = none", sincos_decls[1]
        )
        @jit libdevice_sincos_load_cse!(out_s, out_c, x2, y)
        @test Array(out_s) ≈ ox .+ sin.(oy)
        @test Array(out_c) ≈ ox .+ cos.(oy)
    else
        # Earlier Julia lowers Ptr{T} in `ccall(..., llvmcall)` to `i64`, where
        # `memory(...)` must not be attached.
        @test !occursin("memory_effects", sincos_decls[1])
    end

    # On TPU/Neuron/Trainium, top-level `:llvm` ops must only be stripped after kernel/JIT
    # lowering; `optimize = false` (`:none`) must preserve verifiable `llvm.func` ops.
    Reactant.MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
        mod_unopt, _ = Reactant.Compiler.compile_mlir(
            ctx, libdevice_load_cse!, (x2, y); optimize=false, backend="tpu"
        )
        try
            @test Reactant.MLIR.IR.verify(Reactant.MLIR.IR.Operation(mod_unopt))
            ir_tpu = repr(Reactant.Compiler.TextualModule(mod_unopt))
            tpu_sin_decls = filter(
                l -> occursin("llvm.func", l) && occursin("@__nv_sin(", l),
                split(ir_tpu, "\n"),
            )
            @test length(tpu_sin_decls) == 1
            @test count(r"llvm\.load .*!llvm\.ptr<1>", ir_tpu) == 2
        finally
            Reactant.MLIR.IR.dispose(mod_unopt)
        end

        mod_opt, _ = Reactant.Compiler.compile_mlir(
            ctx, libdevice_load_cse!, (x2, y); optimize=true, backend="tpu"
        )
        try
            @test Reactant.MLIR.IR.verify(Reactant.MLIR.IR.Operation(mod_opt))
            @test all(
                op -> Reactant.MLIR.IR.dialect(op) != :llvm, Reactant.MLIR.IR.body(mod_opt)
            )
        finally
            Reactant.MLIR.IR.dispose(mod_opt)
        end
    end
end

function setmaxnreg_copy_kernel!(y, x)
    i = threadIdx().x
    if x[i] == 12345.0f0
        Reactant.LLVM.Interop.@asmcall(
            "setmaxnreg.dec.sync.aligned.u32 24;", "", true, Cvoid, Tuple{}
        )
    end
    y[i] = x[i]
    return nothing
end

function setmaxnreg_copy(x)
    y = similar(x)
    @cuda threads = length(x) setmaxnreg_copy_kernel!(y, x)
    return y
end

@testset "CUDA architecture-accelerated chip target (#4073)" begin
    @test Reactant.Compiler.cubinChip(8, 0, "+ptx87") == "sm_80"
    @test Reactant.Compiler.cubinChip(8, 9, "+ptx87") == "sm_89"
    # sm_90a requires PTX >= 8.0 (CUDA >= 12.0); CUDA 11.8 (PTX 7.8) only supports sm_90
    @test Reactant.Compiler.cubinChip(9, 0, "+ptx78") == "sm_90"
    @test Reactant.Compiler.cubinChip(9, 0, "+ptx80") == "sm_90a"
    @test Reactant.Compiler.cubinChip(10, 0, "+ptx87") == "sm_100a"
    @test Reactant.Compiler.cubinChip(12, 1, "+ptx90") == "sm_121a"

    ox = collect(1.0f0:64.0f0)
    x = Reactant.to_rarray(ox)

    for (major, minor, features) in ((9, 0, "+ptx80"), (12, 1, "+ptx90"))
        chip = Reactant.Compiler.cubinChip(major, minor, features)
        Reactant.MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
            mod, _ = Reactant.Compiler.compile_mlir(
                ctx, setmaxnreg_copy, (x,); optimize=:before_kernel, raise=false
            )
            Reactant.MLIR.IR.activate(ctx)
            try
                pipe = "lower-kernel,canonicalize,strip-gpu-info,deduplicate-gpu-modules,convert-polygeist-to-llvm{backend=cuda preserve-xla-funcs=true cuda-get-kernel=false},nvvm-attach-target{chip=$(chip) features=$(features) O=2},enzymexla-gpu-module-to-binary{format=assembly parallel=true}"
                Reactant.Compiler.run_pass_pipeline!(mod, pipe, "test_ptx_$(chip)")
                ir = repr(Reactant.Compiler.TextualModule(mod))
                @test occursin(".target $(chip)", ir)
                @test occursin("setmaxnreg.dec.sync.aligned.u32 24;", ir)
            finally
                Reactant.MLIR.IR.deactivate(ctx)
                Reactant.MLIR.IR.dispose(mod)
            end
        end
    end

    if RunningOnCUDA
        props = Reactant.XLA.device_properties(
            Reactant.XLA.default_device(Reactant.XLA.default_backend())
        )
        if props.major >= 9
            @test Array(@jit setmaxnreg_copy(x)) == ox
        end
    end
end
