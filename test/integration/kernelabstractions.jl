using CUDA, KernelAbstractions, Reactant, Test, FileCheck

# Simple kernel for matrix multiplication
@kernel function matmul_kernel!(output, a)
    i, j = @index(Global, NTuple)
    # creating a temporary sum variable for matrix multiplication

    tmp_sum = zero(eltype(output))
    for k in 1:size(a)[2]
        @inbounds tmp_sum += a[i, k] * a[k, j]
    end

    @inbounds output[i, j] = tmp_sum
end

# Creating a wrapper kernel for launching with error checks
function matmul!(output, a)
    backend = KernelAbstractions.get_backend(output)
    kernel! = matmul_kernel!(backend)
    kernel!(output, a; ndrange=size(output))
    return KernelAbstractions.synchronize(backend)
end

# TODO(#2253): raising fails on TPU CI.
#       https://github.com/EnzymeAD/Reactant.jl/pull/1923#discussion_r2580461294
if !Reactant.Accelerators.TPU.has_tpu()
    @testset "KernelAbstractions Matmul" begin
        A = Reactant.to_rarray(ones(100, 100))
        out = Reactant.to_rarray(ones(100, 100))
        platform_name = Reactant.XLA.platform_name(Reactant.XLA.default_backend())
        raise = platform_name ∉ ("cpu", "cuda", "rocm")
        @jit raise = raise matmul!(out, A)
        out_c = Array(out)
        A_c = Array(A)
        @test out_c ≈ A_c * A_c'
    end
end

# simple square kernel
@kernel function square_kernel!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = x[i] * x[i]
end

@kernel function weno_weights_kernel!(out, @Const(c))
    i = @index(Global)
    @inbounds begin
        α1 = (2 / 3) / c[i]
        α2 = (1 / 3) / c[i + 1]

        out[i] = α1 + α2   # bare sum of the two lanes
    end
end

function square(x)
    y = similar(x)
    backend = KernelAbstractions.get_backend(x)
    kernel! = square_kernel!(backend)
    kernel!(y, x; ndrange=length(x))
    return y
end

function run_weno!(out, c)
    backend = KernelAbstractions.get_backend(out)
    weno_weights_kernel!(backend)(out, c; ndrange=length(out))
    return KernelAbstractions.synchronize(backend)
end

@testset "KernelAbstractions Square" begin
    x = Reactant.to_rarray(collect(1:1:64) ./ 64)

    platform_name = Reactant.XLA.platform_name(Reactant.XLA.default_backend())
    raise = platform_name ∉ ("cpu", "cuda", "rocm")

    b = get_backend(x)
    @test b isa Base.get_extension(Reactant, :ReactantKernelAbstractionsExt).ReactantBackend
    let y = allocate(b, Float32, (100, 10))
        @test y isa ConcreteRArray{Float32,2}
        @test size(y) == (100, 10)
    end
    let y = KernelAbstractions.zeros(b, Float32, (100, 10))
        @test y isa ConcreteRArray{Float32,2}
        @test Array(y) == zeros(Float32, 100, 10)
    end
    let y = KernelAbstractions.ones(b, Float32, (100, 10))
        @test y isa ConcreteRArray{Float32,2}
        @test Array(y) == ones(Float32, 100, 10)
    end

    @test all(Array(@jit(raise = raise, square(x))) .≈ Array(x) .* Array(x))
end

@testset "KernelAbstractions WENO weights" begin
    N = 64
    c = Reactant.to_rarray(sin.((1:(N + 2)) ./ 3.0))
    out = Reactant.to_rarray(zeros(N))

    compiled! = Reactant.@compile raise = true run_weno!(out, c)
    compiled!(out, c)

    c_cpu = sin.((1:(N + 2)) ./ 3.0)
    expected = (2 / 3) ./ c_cpu[1:N] .+ (1 / 3) ./ c_cpu[2:(N + 1)]
    @test Array(out) ≈ expected
end

@kernel function fma_kernel!(out, @Const(a), @Const(b), @Const(c))
    i = @index(Global)
    @inbounds out[i] = fma(a[i], b[i], c[i])
end

function run_fma!(out, a, b, c)
    backend = KernelAbstractions.get_backend(out)
    kernel! = fma_kernel!(backend)
    kernel!(out, a, b, c; ndrange=length(out))
    return out
end

@testset "Compile FMA" begin
    a = Reactant.to_rarray(Float64[1.0, 2.0, 3.0, 4.0])
    b = Reactant.to_rarray(Float64[2.0, 3.0, 4.0, 5.0])
    c = Reactant.to_rarray(Float64[0.5, 0.5, 0.5, 0.5])
    out = Reactant.to_rarray(zeros(Float64, 4))

    platform_name = lowercase(Reactant.XLA.platform_name(Reactant.XLA.default_backend()))
    ir = repr(Reactant.@code_hlo raise = true run_fma!(out, a, b, c))
    if platform_name == "tpu" && occursin("stablehlo.multiply", ir)
        # lower-enzymexla-math decomposes unsupported stablehlo.fma on TPU into
        # multiply + add.
        @test @filecheck begin
            @check "%0 = stablehlo.multiply %arg1, %arg2 : tensor<4xf64>"
            @check_next "%1 = stablehlo.add %0, %arg3 : tensor<4xf64>"
            @check_next "return %1 : tensor<4xf64>"
            ir
        end
    else
        @test @filecheck begin
            @check "%0 = stablehlo.fma %arg1, %arg2, %arg3 : tensor<4xf64>"
            @check_next "return %0 : tensor<4xf64>"
            ir
        end
    end
end

# Scratch allocated *inside* a traced call must come back traced: a concrete array cannot take
# part in the traced program. `KA.allocate` used to return a `ConcreteRArray` unconditionally, so
# `KA.zeros` then hit `fill!` on it, which compiles a `fill!` kernel, which traces `fill!`, which
# recursed until the stack overflowed. Asking for a traced element type failed even earlier, while
# trying to build an XLA buffer whose elements were `TracedRNumber`s.
#
# This is the shape any backend-agnostic package hits when it allocates a temporary during a
# traced call, so both element-type spellings are covered.

@kernel function double_kernel!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = 2 * x[i]
end

function allocate_zeros(x, ::Type{T}) where {T}
    return KernelAbstractions.zeros(KernelAbstractions.get_backend(x), T, size(x))
end

function allocate_and_double(x, ::Type{T}) where {T}
    backend = KernelAbstractions.get_backend(x)
    y = allocate_zeros(x, T)
    double_kernel!(backend)(y, x; ndrange=size(x))
    return y
end

@testset "KernelAbstractions allocation within compile" begin
    x = Reactant.to_rarray(Float64[1.0, 2.0, 3.0, 4.0])

    # `eltype` of a traced array is `TracedRNumber{Float64}`, which has to be unwrapped before it
    # can name a buffer element type, so both spellings are covered.
    concrete_zeros(x) = allocate_zeros(x, Float64)
    traced_zeros(x) = allocate_zeros(x, eltype(x))

    @test Array(Reactant.@jit concrete_zeros(x)) ≈ zeros(4)
    @test Array(Reactant.@jit traced_zeros(x)) ≈ zeros(4)

    concrete_double(x) = allocate_and_double(x, Float64)
    traced_double(x) = allocate_and_double(x, eltype(x))

    @test Array(Reactant.@jit raise = true concrete_double(x)) ≈ 2 .* Array(x)
    @test Array(Reactant.@jit raise = true traced_double(x)) ≈ 2 .* Array(x)
end

@kernel function scale!(y, x, α)
    I = @index(Global, Cartesian)
    @inbounds y[I] = α * x[I]
end

function f(x, y, n)
    @trace for _ in 1:n
        scale!(get_backend(y))(y, x, 2.0; ndrange=size(y))   # y = 2x, x untouched
    end
    return sum(y)          # any reduction of the array the kernel wrote
end

@testset "XLA Relayouting" begin
    x = Reactant.to_rarray(randn(16, 3))
    y = Reactant.to_rarray(zeros(16, 3))
    n = Reactant.to_rarray(5; track_numbers=true)
    @jit f(x, y, n)

    @test Array(y) ≈ 2 .* Array(x)
end

# A raised kernel reads and writes a complex number as its two fields.
@kernel function real_to_complex_kernel!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = x[i]
end

@kernel function complex_square_kernel!(y, @Const(x))
    i = @index(Global)
    @inbounds xr, xi = reim(x[i])
    @inbounds y[i] = complex(xr^2 - xi^2, 2 * xr * xi)
end

@kernel function complex_to_real_kernel!(y, @Const(x))
    i = @index(Global)
    @inbounds y[i] = real(x[i]) + 2 * imag(x[i])
end

function launch_elementwise!(kernel, y, x)
    kernel(KernelAbstractions.get_backend(y))(y, x; ndrange=length(y))
    return nothing
end

@testset "KernelAbstractions complex numbers (raised)" begin
    @testset "$T" for T in (Float32, Float64)
        xr = T[1, 2, 3, 4, 5, 6]
        xc = Complex{T}[1 + 2im, 3 - 4im, -5 + 6im, 7 + 8im, 0 - 1im, 2 + 0im]

        @testset "real to complex" begin
            x = Reactant.to_rarray(xr)
            y = Reactant.to_rarray(zeros(Complex{T}, 6))
            @jit raise = true launch_elementwise!(real_to_complex_kernel!, y, x)
            @test Array(y) ≈ Complex{T}.(xr)
        end

        @testset "complex to complex" begin
            x = Reactant.to_rarray(xc)
            y = Reactant.to_rarray(zeros(Complex{T}, 6))
            @jit raise = true launch_elementwise!(complex_square_kernel!, y, x)
            @test Array(y) ≈ xc .^ 2

            x2 = Reactant.to_rarray(reshape(xc, 2, 3))
            y2 = Reactant.to_rarray(zeros(Complex{T}, 2, 3))
            @jit raise = true launch_elementwise!(complex_square_kernel!, y2, x2)
            @test Array(y2) ≈ reshape(xc, 2, 3) .^ 2
        end

        @testset "complex to real" begin
            x = Reactant.to_rarray(xc)
            y = Reactant.to_rarray(zeros(T, 6))
            @jit raise = true launch_elementwise!(complex_to_real_kernel!, y, x)
            @test Array(y) ≈ real.(xc) .+ 2 .* imag.(xc)
        end
    end
end

# A raised kernel stores an unsigned integer as its signless bits.
@kernel function unsigned_branch_kernel!(out, @Const(vals))
    i = @index(Global)
    branch = one(eltype(out))
    if @inbounds(vals[i]) >= 0.5
        branch = eltype(out)(2)
    end
    @inbounds out[i] = branch
end

@testset "KernelAbstractions unsigned integers (raised)" begin
    @testset "$T" for T in (UInt8, UInt32)
        out = Reactant.to_rarray(fill(T(99), 2))
        vals = Reactant.to_rarray([0.2, 0.7])
        @jit raise = true launch_elementwise!(unsigned_branch_kernel!, out, vals)
        @test Array(out) == T[1, 2]
    end
end

# A type passed as a kernel argument is a constant, which the kernel is compiled for and
# which is not passed at run time; the argument after it must still reach the kernel.
@kernel function fill_typed_kernel!(y, FT, x)
    i = @index(Global)
    @inbounds y[i] = convert(FT, 2) * x[i]
end

function launch_typed!(y, FT, x)
    fill_typed_kernel!(KernelAbstractions.get_backend(y))(y, FT, x; ndrange=length(y))
    return nothing
end

@testset "KernelAbstractions type argument (raised)" begin
    x = Float32[1, 2, 3]
    y_cpu = zeros(Float32, 3)
    launch_typed!(y_cpu, Float32, x)

    y = Reactant.to_rarray(zeros(Float32, 3))
    @jit raise = true launch_typed!(y, Float32, Reactant.to_rarray(x))
    @test Array(y) == y_cpu
end

# A raised kernel clamps traced numbers. Inside a kernel `convert` to the kernel's traced
# number type returns a pointer to the value, which `clamp` has to load rather than return.
@kernel function clamp_kernel!(out, @Const(x), s, ::Val{form}) where {form}
    i = @index(Global)
    T = typeof(s)
    xᵢ = @inbounds x[i]
    @inbounds out[i] = if form === :all_traced
        clamp(convert(T, xᵢ), convert(T, 2), convert(T, 5))
    elseif form === :traced_value
        clamp(convert(T, xᵢ), 2, 5)
    else
        clamp(xᵢ, convert(T, 2), convert(T, 5))
    end
end

function launch_clamp!(out, x, s, form)
    backend = KernelAbstractions.get_backend(out)
    clamp_kernel!(backend)(out, x, s, form; ndrange=length(out))
    return nothing
end

@testset "KernelAbstractions clamp of traced numbers (raised)" begin
    x = Float32[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    s = Reactant.to_rarray(1.0f0; track_numbers=true)
    @testset "$form" for form in (:all_traced, :traced_value, :traced_bounds)
        out = Reactant.to_rarray(zeros(Float32, 8))
        @jit raise = true launch_clamp!(out, Reactant.to_rarray(x), s, Val(form))
        @test Array(out) == clamp.(x, 2, 5)
    end
end

# An empty ndrange launches no work items. With a dynamic workgroup size the ndrange is also
# used as the preliminary workgroup size. This test makes sure we can handle this case without
# any divide by zero errors.
function launch_scale!(y, x)
    scale!(KernelAbstractions.get_backend(y))(y, x, 2.0; ndrange=size(y))
    return nothing
end

@testset "KernelAbstractions empty ndrange" begin
    @testset "raise = $raise" for raise in (false, true)
        x = Reactant.to_rarray(zeros(0))
        y = Reactant.to_rarray(zeros(0))
        @jit raise = raise launch_elementwise!(double_kernel!, y, x)
        @test size(Array(y)) == (0,)

        @testset "size $sz" for sz in ((0, 3), (3, 0))
            x = Reactant.to_rarray(zeros(sz))
            y = Reactant.to_rarray(zeros(sz))
            @jit raise = raise launch_scale!(y, x)
            @test size(Array(y)) == sz
        end
    end
end

@kernel function fill_linear_indices_kernel!(out)
    I = @index(Global, Cartesian)
    @inbounds out[I] = LinearIndices(out)[I]
end

function fill_linear_indices!(out)
    fill_linear_indices_kernel!(get_backend(out))(out; ndrange=size(out))
    return out
end

@testset "Raised Cartesian kernel spanning multiple workgroups" begin
    for sz in ((2048, 2), (2047, 2), (49, 44, 15, 2))
        out = Reactant.to_rarray(zeros(Int32, sz))
        @jit raise = true raise_first = true fill_linear_indices!(out)
        @test vec(Array(out)) == 1:prod(sz)
    end
end

# A kernel with a sequential loop over its last dimension.
@kernel function sweep_kernel!(c, a)
    i, j = @index(Global, NTuple)
    @inbounds for k in 2:size(c, 3)
        c[i, j, k] = a[i, j, k] * c[i, j, k - 1] + a[i, j, k]
    end
end

function sweep!(c, a)
    backend = KernelAbstractions.get_backend(c)
    sweep_kernel!(backend)(c, a; ndrange=(size(c, 1), size(c, 2)))
    return nothing
end

@testset "RaiseOptions" begin
    @test Reactant.raise_affine_to_stablehlo_options(RaiseOptions()) ==
        "prefer_while_raising=false unroll_budget=65536 enable_lockstep_for=true"

    c_init = ones(Float32, 3, 2, 16)
    a = Float32(0.5) .+ Float32(0.4) .* rand(Float32, 3, 2, 16)
    expected = copy(c_init)
    for k in 2:size(expected, 3)
        @. expected[:, :, k] = a[:, :, k] * expected[:, :, k - 1] + a[:, :, k]
    end

    @testset "$name" for (name, raise_options, has_while) in (
        ("default", RaiseOptions(), false),
        ("prefer_while_raising", RaiseOptions(; prefer_while_raising=true), true),
        ("unroll_budget", RaiseOptions(; unroll_budget=8), true),
    )
        c = Reactant.to_rarray(c_init)
        a_ra = Reactant.to_rarray(a)
        ir = repr(@code_hlo raise = true raise_options = raise_options sweep!(c, a_ra))
        # With `--check-bounds=yes` (as in CI), `@inbounds` is ignored and the bounds
        # checks make the loop non-unrollable, so it is always raised to a while.
        @test occursin("stablehlo.while", ir) == has_while skip = (
            !has_while && Base.JLOptions().check_bounds == 1
        )

        @jit raise = true raise_options = raise_options sweep!(c, a_ra)
        @test Array(c) ≈ expected
    end
end

@kernel function square_level_assume_kernel!(y, @Const(x), kref)
    i, j = @index(Global, NTuple)
    @inbounds begin
        k = kref[1]
        y[i, j, k] = x[i, j, k]^2
    end
end

@kernel function square_level_checked_kernel!(y, x, kref)
    i, j = @index(Global, NTuple)
    k = kref[1]
    # Bounds checked. The `if` keeps JuliaFormatter from adding a `return`,
    # which `@kernel` rejects.
    if true
        y[i, j, k] = x[i, j, k]^2
    end
end

@kernel function nd_edge_indexing_kernel!(out, @Const(src), idx32)
    I = @index(Global, Cartesian)
    @inbounds begin
        k = idx32[1]
        out[I] = src[I[1], I[2], k, 1]
    end
end

@kernel function setindex_return_kernel!(out1, outnd, dst1, dstnd, @Const(src))
    i, j = @index(Global, NTuple)
    @inbounds begin
        lin = i + (j - 1) * size(src, 1)
        ret1 = setindex!(dst1, src[lin], lin)
        out1[i, j] = ret1 === dst1 ? Int32(1) : Int32(0)
        retnd = setindex!(dstnd, src[i, j], i, j)
        outnd[i, j] = retnd === dstnd ? Int32(1) : Int32(0)
    end
end

@kernel function linear_and_0d_indexing_kernel!(
    out1d, out2d, out0d, @Const(src3d), @Const(src3d_singleton), @Const(src0d)
)
    i = @index(Global)
    @inbounds begin
        out1d[i] = src3d[i]
        out2d[i] = src3d_singleton[1, i]
        if i == 1
            out0d[] = src0d[]
        end
    end
end

@testset "CuTracedArray @inbounds llvm.assume" begin
    ReactantCUDAExt = Base.get_extension(Reactant, :ReactantCUDAExt)
    @testset "Bool indexing rejection and concrete Const" begin
        A_dummy = ReactantCUDAExt.CuTracedArray{Float32,2,1,(4, 3)}(
            Core.LLVMPtr{Float32,1}(C_NULL)
        )
        C_dummy = Base.Experimental.Const(A_dummy)
        @test isbitstype(typeof(C_dummy))
        @test size(C_dummy) == (4, 3)
        @test_throws ArgumentError A_dummy[true]
        @test_throws ArgumentError A_dummy[true, 1]
        @test_throws ArgumentError (A_dummy[true] = 1.0f0)
        @test_throws ArgumentError (A_dummy[true, 1] = 1.0f0)
        @test_throws ArgumentError C_dummy[true]
        @test_throws ArgumentError C_dummy[true, 1]
    end

    x = Float32.(reshape(1:(6 * 4 * 3), 6, 4, 3))
    y = zeros(Float32, 6, 4, 3)
    kref = [2]

    function launch_inbounds!(dst, src, kr)
        square_level_assume_kernel!(get_backend(dst), (4, 4))(dst, src, kr; ndrange=(6, 4))
        return dst
    end
    function launch_checked!(dst, src, kr)
        square_level_checked_kernel!(get_backend(dst), (4, 4))(dst, src, kr; ndrange=(6, 4))
        return dst
    end

    y_ra = Reactant.to_rarray(y)
    x_ra = Reactant.to_rarray(x)
    k_ra = Reactant.to_rarray(kref)

    ir_inbounds_raw = repr(@code_hlo optimize = false launch_inbounds!(y_ra, x_ra, k_ra))
    ir_inbounds = repr(
        @code_hlo optimize = :before_raise launch_inbounds!(y_ra, x_ra, k_ra)
    )
    @test occursin("llvm.intr.assume", ir_inbounds_raw)
    if Base.JLOptions().check_bounds != 1
        @test occursin("llvm.intr.assume", ir_inbounds)
        @test !occursin("throw_boundserror", ir_inbounds_raw)
    end

    ir_checked = repr(@code_hlo optimize = false launch_checked!(y_ra, x_ra, k_ra))
    if Base.JLOptions().check_bounds != 2
        @test occursin("throw_boundserror", ir_checked)
    end

    @jit raise = true launch_inbounds!(y_ra, x_ra, k_ra)
    expected = copy(y)
    expected[:, :, 2] .= x[:, :, 2] .^ 2
    @test Array(y_ra) == expected

    out2 = Reactant.to_rarray(zeros(Float32, 6, 4))
    idx32 = Reactant.to_rarray(Int32[3])
    function launch_edge!(dst, src, kr)
        nd_edge_indexing_kernel!(get_backend(dst), (4, 4))(dst, src, kr; ndrange=(6, 4))
        return dst
    end
    @jit raise = true launch_edge!(out2, x_ra, idx32)
    @test Array(out2) == x[:, :, 3]

    @testset "setindex! returns array" begin
        src2 = Float32.(reshape(1:12, 3, 4))
        src2_ra = Reactant.to_rarray(src2)
        dst1_ra = Reactant.to_rarray(zeros(Float32, 3, 4))
        dstnd_ra = Reactant.to_rarray(zeros(Float32, 3, 4))
        out1_ra = Reactant.to_rarray(zeros(Int32, 3, 4))
        outnd_ra = Reactant.to_rarray(zeros(Int32, 3, 4))
        function launch_setindex!(o1, ond, d1, dnd, s)
            setindex_return_kernel!(get_backend(s), (4, 4))(
                o1, ond, d1, dnd, s; ndrange=size(s)
            )
            return nothing
        end
        @jit raise = true launch_setindex!(out1_ra, outnd_ra, dst1_ra, dstnd_ra, src2_ra)
        @test Array(dst1_ra) == src2
        @test Array(dstnd_ra) == src2
        @test all(==(Int32(1)), Array(out1_ra))
        @test all(==(Int32(1)), Array(outnd_ra))
    end

    @testset "1D linear, trailing-singleton, and 0D indexing" begin
        src3d = Float32.(reshape(1:24, 2, 3, 4))
        src3d_singleton = Float32.(reshape(1:24, 2, 12, 1))
        src0d = fill(42.0f0)
        src3d_ra = Reactant.to_rarray(src3d)
        src3d_singleton_ra = Reactant.to_rarray(src3d_singleton)
        src0d_ra = Reactant.to_rarray(src0d)
        out1d_ra = Reactant.to_rarray(zeros(Float32, 12))
        out2d_ra = Reactant.to_rarray(zeros(Float32, 12))
        out0d_ra = Reactant.to_rarray(fill(0.0f0))
        function launch_linear_0d!(o1d, o2d, o0d, s3d, s3ds, s0d)
            linear_and_0d_indexing_kernel!(get_backend(o1d), 4)(
                o1d, o2d, o0d, s3d, s3ds, s0d; ndrange=12
            )
            return nothing
        end
        @jit raise = true launch_linear_0d!(
            out1d_ra, out2d_ra, out0d_ra, src3d_ra, src3d_singleton_ra, src0d_ra
        )
        @test Array(out1d_ra) == vec(src3d)[1:12]
        @test Array(out2d_ra) == vec(src3d_singleton[1, :, 1])
        @test Array(out0d_ra)[] == 42.0f0
    end

    @testset "for-loop kernel raises with llvm.intr.assume" begin
        c_init = ones(Float32, 3, 2, 8)
        a_sweep = fill(Float32(0.5), 3, 2, 8)
        expected_sweep = copy(c_init)
        for k in 2:size(expected_sweep, 3)
            @. expected_sweep[:, :, k] =
                a_sweep[:, :, k] * expected_sweep[:, :, k - 1] + a_sweep[:, :, k]
        end
        c_ra = Reactant.to_rarray(c_init)
        a_ra = Reactant.to_rarray(a_sweep)
        ir_sweep_raw = repr(@code_hlo optimize = false sweep!(c_ra, a_ra))
        @test occursin("llvm.intr.assume", ir_sweep_raw)
        if Base.JLOptions().check_bounds != 1
            ir_sweep = repr(@code_hlo optimize = :before_raise sweep!(c_ra, a_ra))
            @test occursin("llvm.intr.assume", ir_sweep)
        end
        @jit raise = true sweep!(c_ra, a_ra)
        @test Array(c_ra) ≈ expected_sweep
    end
end
