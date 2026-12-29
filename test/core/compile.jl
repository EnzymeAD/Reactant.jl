using Reactant, Test, Enzyme, InteractiveUtils, FileCheck

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"
const RunningOnJuliaCPU =
    Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "julia-cpu"

Base.sum(x::NamedTuple{(:a,),Tuple{T}}) where {T<:Reactant.TracedRArray} = (; a=sum(x.a))

@inline intout(vis::AbstractArray{T}) where {T<:Real} = similar(vis, T)
intout_caller(vis) = @noinline intout(vis)

@testset "compile" begin
    vis = rand(Float64, 64)
    visr = Reactant.to_rarray(vis)
    @test_throws MethodError @compile intout_caller(visr)
end

@testset "create_result" begin
    @testset "NamedTuple" begin
        x = (; a=Reactant.TestUtils.construct_test_array(Float64, 4, 3))
        x2 = Reactant.to_rarray(x)

        res = @jit sum(x2)
        @test res isa NamedTuple
        @test res.a isa ConcreteRNumber{Float64}
        @test isapprox(res.a, sum(x.a))
    end

    @testset "Array" begin
        x = [1 2; 3 4; 5 6]
        f = Reactant.compile(() -> x, ())
        @test f() ≈ x
    end

    @testset "Enum" begin
        @enum MyEnum begin
            MyEnumA = 1
            MyEnumB = 2
        end

        x = MyEnumA
        f = @compile identity(x)
        @test f(x) == x
    end

    @testset "XLA client and device" begin
        client = Reactant.XLA.default_backend()
        device = Reactant.XLA.default_device(client)
        x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 4))

        res = @jit ((x, handles) -> (sum(x), handles))(x, (; client, device))
        @test res[2].client === client
        @test res[2].device == device
    end
end

@testset "world-age" begin
    a = ones(2, 10)
    b = ones(10, 2)
    a_ra = Reactant.to_rarray(a)
    b_ra = Reactant.to_rarray(b)

    fworld(x, y) = @jit(x * y)

    @test fworld(a_ra, b_ra) ≈ ones(2, 2) * 10
end

@testset "type casting & optimized out returns" begin
    a = ones(2, 10)
    a_ra = Reactant.to_rarray(a)

    ftype1(x) = Float64.(x)
    ftype2(x) = Float32.(x)

    y1 = @jit ftype1(a_ra)
    y2 = @jit ftype2(a_ra)

    @test y1 isa Reactant.ConcreteRArray{Float64,2}
    @test y2 isa Reactant.ConcreteRArray{Float32,2}

    @test y1 ≈ Float64.(a)
    @test y2 ≈ Float32.(a)
end

@testset "no variable name collisions in compile macros (#237)" begin
    f(x) = x
    g(x) = f(x)
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 2)
    y = Reactant.to_rarray(x)
    @test (@jit g(y); true)
end

# disabled due to long test time (core tests go from 2m to 7m just with this test)
# @testset "resource exhaustation bug (#190)" begin
#     x = rand(2, 2)
#     y = Reactant.to_rarray(x)
#     @test try
#         for _ in 1:10_000
#             f = @compile sum(y)
#         end
#         true
#     catch e
#         false
#     end
# end

@testset "Module export" begin
    f(x) = sin.(cos.(x))
    x_ra = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 3))

    hlo_code = @code_hlo f(x_ra)
    @test !startswith(string(hlo_code), "Module")
    @test startswith(string(hlo_code), "module")
end

@testset "Bool attributes" begin
    x_ra = Reactant.to_rarray(false; track_numbers=Number)
    @test @jit(iszero(x_ra)) == true
    x_ra = Reactant.to_rarray(true; track_numbers=Number)
    @test @jit(iszero(x_ra)) == false
end

@testset "Vararg compilation: Issue #293" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 2)
    x_ra = Reactant.to_rarray(x)

    @test @allowscalar(x_ra[1]) ≈ x[1]
    @test @allowscalar(x_ra[1:1]) ≈ x[1:1]
end

@testset "no_nan passes" begin
    x_ra = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 4, 16))
    y_ra = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 4, 16))

    fn(x) = x .- x

    hlo = @code_hlo fn(x_ra)
    @test @filecheck begin
        @check_not "constant"
        @check "subtract"
        repr(hlo)
    end
    hlo = @code_hlo no_nan = true fn(x_ra)
    @test @filecheck begin
        @check_not "subtract"
        @check "constant"
        repr(hlo)
    end

    fn(x, y) = begin
        c = x .+ y
        return c .- y
    end

    hlo = @code_hlo fn(x_ra, y_ra)
    @test @filecheck begin
        @check_dag "subtract"
        @check_dag "add"
        repr(hlo)
    end
    hlo = @code_hlo no_nan = true fn(x_ra, y_ra)
    @test @filecheck begin
        @check_not "subtract"
        @check_not "add"
        repr(hlo)
    end
end

# While a bit specific, the following is used to check for a bug in `should_rewrite_call`
function sinusoidal_embedding(
    x::AbstractArray{T,4}, min_freq, max_freq, embedding_dims::Int
) where {T}
    if size(x)[1:3] != (1, 1, 1)
        throw(DimensionMismatch("Input shape must be (1, 1, 1, batch)"))
    end

    lower, upper = log(T(min_freq)), log(T(max_freq))
    n = embedding_dims ÷ 2
    x_ = 2 .* x .* exp.(reshape(range(lower, upper; length=n), 1, 1, n, 1))
    return cat(sinpi.(x_), cospi.(x_); dims=Val(3))
end

@testset "sinusoidal_embedding" begin
    x_ra = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 1, 1, 1, 4))
    hlo = @code_hlo sinusoidal_embedding(x_ra, 0.1, 10.0, 4)
end

# test #493
@testset "unique(::Vector{Symbol}) (#493)" begin
    x = [:a, :b, :a]
    @test @jit(unique(x)) == [:a, :b]
end

@testset "custom trace path" begin
    struct MockTestCustomPath{T}
        x::T
    end

    function Reactant.Compiler.make_tracer(
        seen, prev::MockTestCustomPath, path, mode; kwargs...
    )
        custom_path = Reactant.append_path(path, (; custom_id=1))
        traced_x = Reactant.make_tracer(seen, prev.x, custom_path, mode; kwargs...)
        return MockTestCustomPath(traced_x)
    end

    function Reactant.traced_getfield(
        x::MockTestCustomPath, fld::@NamedTuple{custom_id::Int}
    )
        return if fld.custom_id == 1
            x.x
        else
            error("this is awkward... shouldn't have reach here")
        end
    end

    function Reactant.Compiler.create_result(
        tocopy::MockTestCustomPath,
        path::Tuple,
        result_stores,
        path_to_shard_info,
        to_unreshard_results,
        unresharded_code::Vector{Expr},
        unresharded_arrays_cache,
        used_shardinfo,
        result_cache,
        var_idx,
        resultgen_code,
    )
        custom_path = Reactant.append_path(path, (; custom_id=1))

        args = (
            result_stores,
            path_to_shard_info,
            to_unreshard_results,
            unresharded_code::Vector{Expr},
            unresharded_arrays_cache,
            used_shardinfo,
            result_cache,
            var_idx,
            resultgen_code,
        )

        if !haskey(result_cache, tocopy)
            ar = Reactant.Compiler.create_result(tocopy.x, custom_path, args...)
            sym = Symbol("result", var_idx[])
            var_idx[] += 1

            push!(
                resultgen_code,
                quote
                    $sym = ($MockTestCustomPath)($ar)
                end,
            )
            result_cache[tocopy] = sym
        end

        return quote
            $(result_cache[tocopy])
        end
    end

    fcustom_path(x) = MockTestCustomPath(x.x)

    x = MockTestCustomPath(ones(Int))
    xre = MockTestCustomPath(Reactant.to_rarray(x.x))

    y = @jit fcustom_path(xre)
    @test y isa MockTestCustomPath
    @test y.x isa Reactant.RArray
    @test y.x == fcustom_path(x).x
end

# CHLO legalize options
# test that we are running some mhlo passes first before legalizing, else we will end up
# decomposing some necessary ops
function fn_test(x)
    y = Reactant.Ops.top_k(x, 16).values
    y_complex = Complex.(y, -y .+ 1)
    conj!(y_complex)
    return y_complex
end

@testset "chlo legalize" begin
    x_ra = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 128))
    hlo = @code_hlo legalize_chlo_to_stablehlo = true fn_test(x_ra)
    @test @filecheck begin
        @check "mhlo.topk"
        repr(hlo)
    end
end

function fn_test_for_synchronize(x)
    return x .+ 1
end

@testset "synchronize" begin
    @test isnothing(Reactant.synchronize(1))
    @test isnothing(Reactant.synchronize([1, 2, 3]))

    x = Reactant.TestUtils.construct_test_array(Float32, 10)

    @test isnothing(Reactant.synchronize(x))

    xr = Reactant.to_rarray(x)
    fsyncfalse = @compile sync = false fn_test_for_synchronize(xr)
    fsynctrue = @compile sync = true fn_test_for_synchronize(xr)

    ysyncfalse = fsyncfalse(xr)
    @test isnothing(Reactant.synchronize(ysyncfalse))

    ysynctrue = fsynctrue(xr)
    @test isnothing(Reactant.synchronize(ysynctrue))

    @test ysyncfalse == ysynctrue

    @test Reactant.synchronize((ysyncfalse, ysynctrue)) == nothing
end

@testset "Julia Compilation cache" begin
    x = @compile -(Reactant.to_rarray(ones(2)))
    y = @compile -(Reactant.to_rarray(ones(2)))

    @test typeof(x) == typeof(y)
end

f_var(args...) = sum(args)

@testset "Vararg" begin
    x = Reactant.to_rarray(ones(3))
    y = Reactant.to_rarray(3 * ones(3))
    z = Reactant.to_rarray(2.6 * ones(3))

    @test @jit(f_var(x, y, z)) ≈ [6.6, 6.6, 6.6]
end

sumcos(x) = sum(cos.(x))

function grad_ip(x)
    dx = Enzyme.make_zero(x)
    Enzyme.autodiff(Reverse, sumcos, Active, Duplicated(x, dx))
    return dx
end

function resgrad_ip(x)
    dx = Enzyme.make_zero(x)
    res = Enzyme.autodiff(ReverseWithPrimal, sumcos, Active, Duplicated(x, dx))
    return (res, dx)
end

@testset "Basic grad cos" begin
    c = Reactant.to_rarray(ones(3, 2))

    @test @jit(grad_ip(c)) ≈ -sin.(ones(3, 2))

    orig, r = @jit(resgrad_ip(c))

    @test orig[2] ≈ sum(cos.(ones(3, 2)))
    @test r ≈ -sin.(ones(3, 2))
end

@testset "matmul" begin
    c = Reactant.to_rarray(ones(50, 70))
    d = Reactant.to_rarray(ones(70, 30))

    @test @jit(*(c, d)) ≈ *(ones(50, 70), ones(70, 30))
end

@testset "@code_hlo" begin
    W = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 10, 20))
    x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 20, 5))
    res = @code_hlo W * x

    @test @filecheck begin
        @check "stablehlo.dot_general"
        sprint(show, res)
    end
end

@testset "@code_hlo broadcasting" begin
    x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 2, 2))
    y = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 2, 2))
    res = @code_hlo (.+)(x, y)

    @test @filecheck begin
        @check "stablehlo.add"
        sprint(show, res)
    end
end

@testset "@code_xla" begin
    x_ra = Reactant.to_rarray(ones(Float32, 4))
    hlo = repr(@code_xla(sin.(x_ra)))
    @test @filecheck begin
        @check_dag "HloModule"
        @check_dag "sine"
        hlo
    end
end

@testset "Raise keyword" begin
    v = Reactant.TestUtils.construct_test_array(Float32, 16)
    rv = Reactant.to_rarray(v)
    @test sin.(v) ≈ @jit raise = true sin.(rv)
    @test cos.(v) ≈ @jit raise = false cos.(rv)
    @test exp.(v) ≈ @jit raise = "canonicalize" exp.(rv)
    @test_throws Reactant.MLIR.IR.AddPipelineException @jit raise = "this_pass-does_not_ExisT" exp.(
        rv
    )
end

@testset "Broadcasting with Range" begin
    x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 10))
    fn(x) = x .+ (1:length(x))

    @test @jit(fn(x)) ≈ fn(Array(x))
end

@testset "don't expand ranges by default" begin
    fn(x) = Reactant.broadcast_to_size(x, (length(x),))

    hlo = repr(@code_hlo(fn(1:10000)))
    @test @filecheck begin
        @check_dag "stablehlo.iota"
        @check_dag "stablehlo.add"
        hlo
    end
    @test Array(@jit(fn(1:10000))) ≈ collect(1:10000)

    hlo = repr(@code_hlo(fn(32:10000)))
    @test @filecheck begin
        @check_dag "stablehlo.iota"
        @check_dag "stablehlo.add"
        hlo
    end
    @test Array(@jit(fn(32:10000))) ≈ collect(32:10000)

    hlo = repr(@code_hlo(fn(0:10000)))
    @test @filecheck begin
        @check_not "stablehlo.add"
        @check "stablehlo.iota"
        hlo
    end
    @test Array(@jit(fn(0:10000))) ≈ collect(0:10000)

    hlo = repr(@code_hlo(fn(Base.OneTo(10000))))
    @test @filecheck begin
        @check_dag "stablehlo.iota"
        @check_dag "stablehlo.add"
        hlo
    end
    @test Array(@jit(fn(Base.OneTo(10000)))) ≈ collect(Base.OneTo(10000))
end

function dip!(x)
    x[:a] = x[:a] .* x[:b]
    return nothing
end

@testset "Dict" begin
    x = Dict{Symbol,Vector{Float32}}()
    x[:a] = 2.7 * ones(4)
    x[:b] = 3.1 * ones(4)

    ra = Reactant.to_rarray(x)
    @jit dip!(ra)
    @test ra[:a] ≈ (2.7 * 3.1) * ones(4)
end

@testset "ConcreteRArray inplace broadcast" begin
    x = Reactant.to_rarray(zeros(Float32, 2, 3))
    y = Reactant.to_rarray(reshape(collect(Float32, 1:6), 2, 3))

    x .= y ./ 2

    @test Array(x) ≈ Array(y) ./ 2

    x = zeros(Float32, 2, 3)
    x .= y ./ 2

    @test Array(x) ≈ Array(y) ./ 2

    x = view(zeros(Float32, 2, 5), :, 1:3)
    x .= y ./ 2

    @test Array(x) ≈ Array(y) ./ 2
end

@testset "HLO Cost Analysis" begin
    x_ra = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 4, 4))
    mul_comp = @compile x_ra * x_ra
    @test begin
        Reactant.XLA.cost_analysis(mul_comp) isa
        Reactant.MLIR.API.JLHloCostAnalysisProperties
    end broken = RunningOnTPU || RunningOnJuliaCPU
end

function fractional_idx(times, t)
    n₂ = searchsortedfirst(times, t)
    n₁ = max(1, n₂ - 1)
    Nt = length(times)
    n₂ = min(Nt, n₂)

    t₁ = times[n₁]
    t₂ = times[n₂]

    ñ = (t - t₁) / (t₂ - t₁)

    return ñ, n₁, n₂
end

@testset "Fractional index" begin
    times = 0:0.01:4.5
    @test times isa Base.StepRangeLen
    res = @jit fractional_idx(times, ConcreteRNumber(2.143))
    @test res[1] ≈ 0.29999999999997334
    @test res[2] == 215
    @test res[3] == 216
end

@testset "Traced fractional index" begin
    times = Reactant.to_rarray(0:0.01:4.5; track_numbers=Number)
    @test times isa Reactant.TracedStepRangeLen
    res = @jit fractional_idx(times, ConcreteRNumber(2.143))
    @test res[1] ≈ 0.29999999999997334
    @test res[2] == 215
    @test res[3] == 216
end

@testset "Unitrange" begin
    x = 2:10
    @test (@jit getindex(x, 3)) == 4
    @test (@jit getindex(x, Reactant.ConcreteRNumber(4))) == 5

    x = Reactant.to_rarray(2:10; track_numbers=Number)
    @test (@jit getindex(x, 3)) == 4
    @test (@jit getindex(x, Reactant.ConcreteRNumber(4))) == 5
end

linrange_mat(x1, x2) = Reactant.materialize_traced_array(LinRange(x1, x2, 10024))

@testset "LinRange" begin
    x1 = 0.0f0
    x2 = 1.0f0
    x1_ra = Reactant.to_rarray(x1; track_numbers=Number)
    x2_ra = Reactant.to_rarray(x2; track_numbers=Number)

    @test @jit(linrange_mat(x1_ra, x2_ra)) ≈ collect(LinRange(x1, x2, 10024))
    hlo = repr(@code_hlo(linrange_mat(x1_ra, x2_ra)))
    @test @filecheck begin
        @check "stablehlo.iota"
        hlo
    end
end

@testset "chlo legalize to stablehlo" begin
    x = Reactant.TestUtils.construct_test_array(ComplexF32, 4, 4)
    x_ra = Reactant.to_rarray(x)

    hlo1 = repr(@code_hlo Reactant.Ops.conj(x_ra))
    hlo2 = repr(@code_hlo legalize_chlo_to_stablehlo = true Reactant.Ops.conj(x_ra))

    @test @filecheck begin
        @check "chlo.conj"
        hlo1
    end
    @test @filecheck begin
        @check_not "chlo"
        hlo2
    end
end

@testset "Module printing" begin
    for opt in (true, false, :before_jit), debug in (true, false)
        v = collect(Float32(1):Float32(64))
        vr = Reactant.to_rarray(v)
        mod = @code_hlo optimize = opt log.(vr)

        io = IOBuffer()
        show(IOContext(io, :debug => debug), mod)
        mod_string = String(take!(io))

        res = @jit(Reactant.Ops.hlo_call(mod_string, vr))[1]
        @test res ≈ log.(v)
    end
end

@testset "Dump MLIR modules" begin
    always_old = Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[]
    dir_old = Reactant.MLIR.IR.DUMP_MLIR_DIR[]

    mktempdir() do dir
        Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
        Reactant.MLIR.IR.DUMP_MLIR_DIR[] = dir
        @compile sin.(Reactant.to_rarray(Float32[1.0]))
        for mod in readdir(dir; join=true)
            @test @filecheck begin
                @check "hlo.sine"
                read(mod, String)
            end
        end
    end

    mktempdir() do dir
        Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = false
        Reactant.MLIR.IR.DUMP_MLIR_DIR[] = dir
        @compile exp.(Reactant.to_rarray(Float32[1.0]))
        @test isempty(readdir(dir; join=true))
    end

    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = always_old
    Reactant.MLIR.IR.DUMP_MLIR_DIR[] = dir_old
end

@testset "Allocator Stats" begin
    platform_name = lowercase(Reactant.XLA.platform_name(Reactant.XLA.default_backend()))
    if platform_name != "cpu"
        @test Reactant.XLA.allocatorstats() isa Reactant.XLA.AllocatorStats
    else
        @test_throws Reactant.XLA.ReactantInternalError Reactant.XLA.allocatorstats()
    end
end

@testset "kernel cache debug options" begin
    # https://github.com/EnzymeAD/Reactant.jl/issues/3845
    kernel_cache_old = Reactant.PersistentCompileCache.KERNEL_CACHE_ENABLED[]
    Reactant.PersistentCompileCache.KERNEL_CACHE_ENABLED[] = true
    try
        debug_options = Reactant.XLA.get_debug_options()
        @test debug_options.xla_gpu_kernel_cache_file ==
            Reactant.PersistentCompileCache.get_kernel_cache_path()
    finally
        Reactant.PersistentCompileCache.KERNEL_CACHE_ENABLED[] = kernel_cache_old
    end
end

# FIXME: this has too many intermittent failures. Re-enable once fixed
# @testset "compilation cache" begin
#     if Reactant.PersistentCompileCache.autotune_cache_enabled() &&
#         Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cuda"
#         A = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 2, 5))
#         B = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 5, 1000))
#         @jit A * B

#         @test any(
#             endswith(".textproto"),
#             readdir(Reactant.PersistentCompileCache.get_autotune_cache_directory()),
#         )
#     end
# end

@testset "call through inference barrier" begin
    points = [
        Reactant.TestUtils.construct_test_array(Float32, 2),
        Reactant.TestUtils.construct_test_array(Float32, 2),
    ]
    params = Reactant.TestUtils.construct_test_array(Float32, 4, 2)
    points_ra = Reactant.to_rarray(points)
    params_ra = Reactant.to_rarray(params)

    f(params, points) = mapreduce(Base.Fix1(*, params), +, points)

    @test @jit(f(params_ra, points_ra)) ≈ f(params, points)
end

@testset "Dict with Symbol Keys" begin
    f(x) = Dict(:Mhalo => x, :x => x .+ 1)
    x = Reactant.to_rarray([1.0f0, 2.0f0])
    y = @jit(f(x))

    @test y isa Dict
    @test haskey(y, :Mhalo)
    @test haskey(y, :x)
    @test Array(y[:Mhalo]) ≈ [1.0f0, 2.0f0]
    @test Array(y[:x]) ≈ [2.0f0, 3.0f0]
end

@testset "debug = true" begin
    x = Reactant.to_rarray([1, 2, 3])
    ir = sprint(show, @code_hlo debug = true sum(x))
    if !RunningOnTPU
        @test @filecheck begin
            @check_dag "loc(\"arg1 (path=(:args, 1))\")"
            ir
        end
    end
end

@testset "code_hlo throws when passed a thunk" begin
    x = Reactant.to_rarray([1, 2, 3])
    rsum = @compile sync = true sum(x)
    @test_throws "`@code_hlo` expects the original function, not a compiled `Thunk`." (@code_hlo rsum(
        x
    ))
end

_cwr_inv_f(x::Number) = x + 1
_cwr_inv_f(x::Real) = x * 10

@testset "call_with_reactant CallInfo & nested vararg closure rewrite" begin
    # Compiling Base.Broadcast.flatten's nested inline vararg closures (#3339)
    x_jl = rand(3)
    a_jl = rand(3)
    b = 0.9
    x = Reactant.to_rarray(x_jl)
    a = Reactant.to_rarray(a_jl)
    bc_flat = Broadcast.flatten(
        Broadcast.broadcasted(
            +,
            Broadcast.broadcasted(
                +, x, Broadcast.broadcasted(+, a, Broadcast.broadcasted(-, 1, b))
            ),
            1.0,
        ),
    )
    res_flat = Reactant.compile(Broadcast.BroadcastFunction(bc_flat.f), (bc_flat.args...,))(
        bc_flat.args...
    )
    @test Array(res_flat) ≈ x_jl .+ (a_jl .+ (1 .- b)) .+ 1.0

    # Direct CallWithReactant / call_with_reactant on inlineable methods & InvokeSignature
    @inline inner_pair(p, q) = (p + q, p - q)
    call_cwr(p, q) = Reactant.CallWithReactant(inner_pair)(p, q)
    call_ert(p, q) = Reactant.call_with_reactant(
        Reactant.EnsureReturnType{Tuple{Reactant.TracedRNumber{Float64},Any}}(),
        inner_pair,
        p,
        q,
    )
    call_inv(p) = Reactant.call_with_reactant(
        Reactant.EnsureReturnType{Any}(),
        Reactant.InvokeSignature{Tuple{typeof(_cwr_inv_f),Number}}(),
        _cwr_inv_f,
        p,
    )

    # Nested inline vararg forwarding (`applyiterate_with_reactant` must not be double-rewritten)
    @inline _inner_va(xs...) = +(xs...)
    @inline _outer_va(w, ys...) = _inner_va(w, ys...)

    p = ConcreteRNumber(3.0)
    q = ConcreteRNumber(1.5)
    s1, d1 = @jit call_cwr(p, q)
    @test Float64(s1) ≈ 4.5
    @test Float64(d1) ≈ 1.5
    s2, d2 = @jit call_ert(p, q)
    @test Float64(s2) ≈ 4.5
    @test Float64(d2) ≈ 1.5
    @test Float64(@jit call_inv(p)) ≈ 4.0
    @test Float64(@jit _outer_va(p, q, p)) ≈ 7.5
end

@testset "Non-ASCII function names and MLIR dump mode truncation (#3973)" begin
    double(x) = 2 .* x
    gradxθsquared(x) = sum(x .^ 2)
    θθθθθθθθθθθ(x) = sum(x)

    x = Reactant.to_rarray(ones(4))
    @test Float64(@jit (sum ∘ double)(x)) ≈ 8.0
    @test Float64(@jit gradxθsquared(x)) ≈ 4.0
    @test Float64(@jit θθθθθθθθθθθ(x)) ≈ 4.0

    mod = @code_hlo (sum ∘ double)(x)
    @test occursin("reactant_", string(mod))

    dir_old = Reactant.MLIR.IR.DUMP_MLIR_DIR[]
    mktempdir() do dir
        Reactant.MLIR.IR.DUMP_MLIR_DIR[] = dir
        ctx = Reactant.MLIR.IR.Context()
        Reactant.MLIR.IR.activate(ctx)
        try
            m = Reactant.MLIR.IR.Module(Reactant.MLIR.IR.Location())
            Reactant.MLIR.IR.dump_mlir(m, nothing, "α"^101)
            files = readdir(dir)
            @test length(files) == 1
            @test endswith(only(files), "_" * ("α"^100) * ".mlir")
        finally
            Reactant.MLIR.IR.deactivate(ctx)
            Reactant.MLIR.IR.DUMP_MLIR_DIR[] = dir_old
        end
    end
end

@noinline _issue4083_inner_add(y, x, t) = Reactant.Ops.add(y, x)
_issue4083_outer(x, t) = foldl((y, _) -> _issue4083_inner_add(y, x, t), 1:200; init=x)

@testset "Debug stack location caching (#4083)" begin
    x = Reactant.to_rarray(ones(4))
    t_short = Val(:a)
    t_long = Val(Symbol("a"^100_000))

    # Debug locations preserve the full callsite stack including argument types
    hlo = String(@code_hlo optimize = false debug = true _issue4083_outer(x, Val(:hello)))
    @test occursin("_issue4083_outer", hlo)
    @test occursin("_issue4083_inner_add", hlo)
    @test occursin("Val{:hello}", hlo)

    # Repeated calls with a large type parameter do not re-allocate the frame name per call
    @code_hlo optimize = false _issue4083_outer(x, t_short)
    @code_hlo optimize = false _issue4083_outer(x, t_long)
    alloc_short = @allocated @code_hlo optimize = false _issue4083_outer(x, t_short)
    alloc_long = @allocated @code_hlo optimize = false _issue4083_outer(x, t_long)
    @test abs(alloc_long - alloc_short) < 1_000_000

    # Debug stack helpers must never be rewritten/traced, and `call_with_reactant` must not
    # inline its llvmcall/debug-stack wrapper into native callers like `TracedUtils.elem_apply`
    # (which on Julia 1.11 can be inlined into traced `_copyto!` and rewritten).
    @test !Reactant.should_rewrite_call(typeof(Reactant.push_debug_stack!))
    @test !Reactant.should_rewrite_call(typeof(Reactant.pop_debug_stack!))
    elem_apply_ci = only(
        code_typed(
            Reactant.TracedUtils.elem_apply,
            (typeof(abs2), Reactant.TracedRNumber{Float64});
            optimize=true,
        ),
    )[1]
    elem_apply_ir = string(elem_apply_ci)
    @test !occursin("push_debug_stack!", elem_apply_ir)
    @test !occursin("pop_debug_stack!", elem_apply_ir)
    @test !occursin("llvmcall", elem_apply_ir)
    @test Reactant.to_number(@jit((a -> abs2.(a))(ConcreteRNumber(3.0)))) ≈ 9.0
    @test Array(@jit((v -> sort(v; by=abs2))(Reactant.to_rarray([3.0, -1.0, 2.0])))) ≈
        [-1.0, 2.0, 3.0]

    # Verify DebugCache prefix/frame caching and foreign-context isolation
    Reactant.MLIR.IR.@dispose ctx1 = Reactant.ReactantContext() begin
        Reactant.MLIR.IR.@with_context ctx1 begin
            dc = Reactant.Compiler.default_debugcache()
            Reactant.Compiler.activate_debugcache!(dc)
            try
                f1 = Reactant.DebugFrame("outer_fn", "outer.jl", Int64(10))
                f2 = Reactant.DebugFrame("inner_fn", "inner.jl", Int64(20))
                f3 = Reactant.DebugFrame("other_fn", "other.jl", Int64(30))

                Reactant.push_debug_stack!(f1)
                loc1 = Reactant.Ops.mlir_stacktrace("op1", "op.jl", 1)
                @test occursin("outer_fn", string(loc1))
                @test length(dc.locs) == 1
                @test length(dc.frame_locs) == 1

                Reactant.push_debug_stack!(f2)
                loc2 = Reactant.Ops.mlir_stacktrace("op2", "op.jl", 2)
                @test occursin("inner_fn", string(loc2))
                @test occursin("outer_fn", string(loc2))
                @test length(dc.locs) == 2
                @test length(dc.frame_locs) == 2

                # Temporary foreign context must not corrupt ctx1's cached locations
                Reactant.MLIR.IR.@dispose ctx2 = Reactant.ReactantContext() begin
                    Reactant.MLIR.IR.@with_context ctx2 begin
                        loc_foreign = Reactant.Ops.mlir_stacktrace("op_foreign", "f.jl", 99)
                        @test Reactant.MLIR.IR.context(loc_foreign) == ctx2
                        @test occursin("inner_fn", string(loc_foreign))
                        @test occursin("outer_fn", string(loc_foreign))
                    end
                end
                @test Reactant.Ops.mlir_stacktrace("op2", "op.jl", 2) == loc2

                # Popping f2 truncates prefix cache while retaining f1 and frame_locs[f2]
                Reactant.pop_debug_stack!()
                @test length(dc.locs) == 1
                Reactant.push_debug_stack!(f3)
                loc3 = Reactant.Ops.mlir_stacktrace("op3", "op.jl", 3)
                @test occursin("other_fn", string(loc3))
                @test occursin("outer_fn", string(loc3))
                @test !occursin("inner_fn", string(loc3))

                # Re-pushing f2 hits frame_locs and reproduces the exact location
                Reactant.pop_debug_stack!()
                Reactant.push_debug_stack!(f2)
                @test Reactant.Ops.mlir_stacktrace("op2", "op.jl", 2) == loc2

                Reactant.pop_debug_stack!()
                Reactant.pop_debug_stack!()
                @test isempty(dc)
                @test isempty(dc.locs)
                loc_empty = Reactant.Ops.mlir_stacktrace("op0", "op.jl", 0)
                @test !occursin("outer_fn", string(loc_empty))
            finally
                Reactant.Compiler.deactivate_debugcache!(dc)
            end
        end
    end
end

@testset "unique function names" begin
    lookup = Reactant.TracedUtils.__lookup_unique_name_in_module
    function module_with(names)
        return parse(
            Reactant.MLIR.IR.Module, join("func.func private @$name()\n" for name in names)
        )
    end

    Reactant.MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
        Reactant.MLIR.IR.@with_context ctx begin
            @test lookup(module_with(["g"]), "f") == "f"
            @test lookup(module_with(["f"]), "f") == "f_1"

            # every traced call of a function adds a copy of it, so one name can be
            # shared by any number of functions
            taken = ["f"; ["f_$i" for i in 1:10_500]]
            @test lookup(module_with(taken), "f") == "f_10501"

            # the suffixes in use need not be consecutive
            taken = ["f", "f_1", "f_2", "f_4", "f_7"]
            @test lookup(module_with(taken), "f") ∉ taken
        end
    end
end

struct _LLVMCallSlotBox
    a::Int
    b::Float64
end

const _LLVMCALL_SLOT_REF = Ref(10.0)
const _LLVMCALL_SLOT_BOX = _LLVMCallSlotBox(3, 2.5)
const _LLVMCALL_SLOT_TUP = (123456, 789)
const _LLVMCALL_SLOT_SYM = :reactant_llvmcall_slot_sym

function _llvmcall_slots_test_fn(x, flag::Bool)
    y = x .* _LLVMCALL_SLOT_REF[] .+ _LLVMCALL_SLOT_BOX.a .+ _LLVMCALL_SLOT_BOX.b
    z = flag ? _LLVMCALL_SLOT_TUP[1] : _LLVMCALL_SLOT_TUP[2]
    t = flag ? Int64 : _LLVMCallSlotBox
    s = flag ? _LLVMCALL_SLOT_SYM : :other_slot_sym
    return (y .+ z, t, s, _LLVMCALL_SLOT_REF, nothing, true, ())
end

@testset "llvmcall global slots (#4131)" begin
    if VERSION < v"1.13.6"
        @test !Reactant.LLVMCALL_GLOBAL_SLOTS
    end

    # Unit-test `_lower_constgv_relocations!(...; use_llvmcall_slots=true)` on every Julia
    # version: deduplication, dead-load pruning, metadata stripping, linkage/constant flags,
    # LLVM verification, and name-collision detection.
    LLVM = Reactant.LLVM
    obj1 = Ref(11)
    obj2 = :llvmcall_slot_unit_sym
    obj_dead = Ref(99)
    GC.@preserve obj1 obj2 obj_dead begin
        ptr1 = pointer_from_objref(obj1)
        ptr2 = pointer_from_objref(obj2)
        ptr_dead = pointer_from_objref(obj_dead)

        Reactant.LLVM.@dispose ctx = LLVM.Context() begin
            LLVM.activate(ctx)
            try
                jlvaluet = convert(LLVM.LLVMType, Any; allow_boxed=true)
                constgv_md = LLVM.MDNode(LLVM.Metadata[])

                Reactant.LLVM.@dispose mod = LLVM.Module("test_llvmcall_slots") begin
                    # Internal initialized global (GPUCompiler 1 shape)
                    g1 = LLVM.GlobalVariable(mod, jlvaluet, "constgv_1")
                    LLVM.linkage!(g1, LLVM.API.LLVMInternalLinkage)
                    LLVM.initializer!(
                        g1,
                        LLVM.const_inttoptr(
                            LLVM.ConstantInt(reinterpret(UInt, ptr1)), jlvaluet
                        ),
                    )
                    LLVM.metadata(g1)["julia.constgv"] = constgv_md

                    # External declaration for the same object (GPUCompiler 2 shape)
                    g2 = LLVM.GlobalVariable(mod, jlvaluet, "constgv_2")
                    LLVM.metadata(g2)["julia.constgv"] = constgv_md

                    # Second distinct object
                    g3 = LLVM.GlobalVariable(mod, jlvaluet, "constgv_3")
                    LLVM.metadata(g3)["julia.constgv"] = constgv_md

                    # Dead global with only an unused load
                    g_dead = LLVM.GlobalVariable(mod, jlvaluet, "constgv_dead")
                    LLVM.metadata(g_dead)["julia.constgv"] = constgv_md

                    ft = LLVM.FunctionType(jlvaluet, LLVM.LLVMType[LLVM.Int1Type()])
                    entry_f = LLVM.Function(mod, "entry_f", ft)
                    Reactant.LLVM.@dispose builder = LLVM.IRBuilder() begin
                        bb = LLVM.BasicBlock(entry_f, "entry")
                        Reactant._position_at_end!(builder, bb)
                        LLVM.load!(builder, jlvaluet, g_dead)
                        v1 = LLVM.load!(builder, jlvaluet, g1)
                        v2 = LLVM.load!(builder, jlvaluet, g2)
                        v3 = LLVM.load!(builder, jlvaluet, g3)
                        cond = first(LLVM.parameters(entry_f))
                        sel1 = LLVM.select!(builder, cond, v1, v2)
                        sel2 = LLVM.select!(builder, cond, sel1, v3)
                        LLVM.ret!(builder, sel2)
                    end

                    gmap = Dict{String,Ptr{Cvoid}}(
                        "constgv_2" => ptr1, "constgv_3" => ptr2, "constgv_dead" => ptr_dead
                    )
                    globals, reloc_gvs = Reactant._lower_constgv_relocations!(
                        mod, entry_f, gmap; use_llvmcall_slots=true
                    )

                    @test isempty(reloc_gvs)
                    @test length(globals) == 2
                    @test globals[1] === obj1
                    @test globals[2] === obj2
                    @test LLVM.linkage(entry_f) == LLVM.API.LLVMInternalLinkage

                    gvs = collect(LLVM.globals(mod))
                    @test length(gvs) == 2
                    @test Set(LLVM.name.(gvs)) ==
                        Set(["llvmcall_jl_global_0", "llvmcall_jl_global_1"])
                    for gv in gvs
                        @test LLVM.initializer(gv) === nothing
                        @test LLVM.linkage(gv) == LLVM.API.LLVMExternalLinkage
                        @test Bool(LLVM.API.LLVMIsGlobalConstant(gv))
                        @test !haskey(LLVM.metadata(gv), "julia.constgv")
                    end
                    LLVM.verify(mod)
                end

                # Pre-existing `@llvmcall_jl_global_0` must fail loudly instead of
                # silently renaming to `@llvmcall_jl_global_0.1`.
                Reactant.LLVM.@dispose mod = LLVM.Module("test_llvmcall_slots_collision") begin
                    existing = LLVM.GlobalVariable(mod, jlvaluet, "llvmcall_jl_global_0")
                    g1 = LLVM.GlobalVariable(mod, jlvaluet, "constgv_1")
                    LLVM.metadata(g1)["julia.constgv"] = constgv_md

                    ft = LLVM.FunctionType(jlvaluet, LLVM.LLVMType[LLVM.Int1Type()])
                    entry_f = LLVM.Function(mod, "entry_f", ft)
                    Reactant.LLVM.@dispose builder = LLVM.IRBuilder() begin
                        bb = LLVM.BasicBlock(entry_f, "entry")
                        Reactant._position_at_end!(builder, bb)
                        v0 = LLVM.load!(builder, jlvaluet, existing)
                        v1 = LLVM.load!(builder, jlvaluet, g1)
                        LLVM.ret!(
                            builder,
                            LLVM.select!(builder, first(LLVM.parameters(entry_f)), v0, v1),
                        )
                    end

                    gmap = Dict{String,Ptr{Cvoid}}("constgv_1" => ptr1)
                    @test_throws ErrorException Reactant._lower_constgv_relocations!(
                        mod, entry_f, gmap; use_llvmcall_slots=true
                    )
                end
            finally
                LLVM.deactivate(ctx)
            end
        end
    end

    if Reactant.LLVMCALL_GLOBAL_SLOTS
        x = Reactant.to_rarray([1.0, 2.0, 3.0])
        res_t = @jit _llvmcall_slots_test_fn(x, true)
        res_f = @jit _llvmcall_slots_test_fn(x, false)
        @test Array(res_t[1]) ≈ [1.0, 2.0, 3.0] .* 10.0 .+ 3 .+ 2.5 .+ 123456
        @test res_t[2] === Int64
        @test res_t[3] === _LLVMCALL_SLOT_SYM
        @test res_t[4][] == 10.0
        @test res_t[5] === nothing
        @test res_t[6] === true
        @test res_t[7] === ()
        @test Array(res_f[1]) ≈ [1.0, 2.0, 3.0] .* 10.0 .+ 3 .+ 2.5 .+ 789
        @test res_f[2] === _LLVMCallSlotBox
        @test res_f[3] === :other_slot_sym

        ci = only(
            code_typed(
                Reactant.call_with_reactant,
                (typeof(_llvmcall_slots_test_fn), Reactant.TracedRArray{Float64,1}, Bool);
                optimize=false,
            ),
        )[1]
        llvmcall_stmts = [
            s for s in ci.code if
            s isa Expr && s.head == :call && s.args[1] == GlobalRef(Base, :llvmcall)
        ]
        @test length(llvmcall_stmts) == 1
        stmt = only(llvmcall_stmts)
        mod_arg = stmt.args[2]
        @test mod_arg isa Tuple{Vector{UInt8},String,Tuple}
        @test stmt.args[4] == Tuple{Any,Core.LLVMPtr{Any,0},Int32}

        Reactant.LLVM.@dispose ctx = LLVM.Context() begin
            LLVM.activate(ctx)
            try
                Reactant.LLVM.@dispose m = parse(LLVM.Module, mod_arg[1]) begin
                    LLVM.verify(m)
                    slot_gvs = [
                        g for g in LLVM.globals(m) if
                        startswith(LLVM.name(g), "llvmcall_jl_global_")
                    ]
                    @test length(slot_gvs) == length(mod_arg[3])
                    @test !any(
                        g -> haskey(LLVM.metadata(g), "julia.constgv"), LLVM.globals(m)
                    )
                    @test all(g -> LLVM.initializer(g) === nothing, slot_gvs)
                    @test all(g -> Bool(LLVM.API.LLVMIsGlobalConstant(g)), slot_gvs)
                    @test length(LLVM.parameters(LLVM.functions(m)["entry"])) == 3
                end
            finally
                LLVM.deactivate(ctx)
            end
        end

        host_ir = sprint(
            io -> code_llvm(
                io,
                Reactant.call_with_reactant,
                (typeof(_llvmcall_slots_test_fn), Reactant.TracedRArray{Float64,1}, Bool);
                debuginfo=:none,
            ),
        )
        @test !occursin("llvmcall_jl_global_", host_ir)
    end
end

const _TEST_EXTERNAL_PASS_RUNS = Threads.Atomic{Int}(0)

struct _TestCountingPass <: Reactant.MLIR.IR.AbstractPass end

function Reactant.MLIR.IR.pass_run(
    ::Reactant.MLIR.IR.Context, ::_TestCountingPass, ::Reactant.MLIR.IR.Operation
)
    Threads.atomic_add!(_TEST_EXTERNAL_PASS_RUNS, 1)
    return nothing
end

@testset "MLIR callback wrappers" begin
    Reactant.MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
        Reactant.MLIR.IR.@with_context ctx begin
            Reactant.MLIR.IR.@dispose mod = parse(Reactant.MLIR.IR.Module, "module {}") begin
                op = Reactant.MLIR.IR.Operation(mod)
                @test occursin("module", string(op))
                @test !isempty(Reactant.MLIR.IR.bytecode(op))

                messages = String[]
                handler = Reactant.MLIR.IR.attach_diagnostic_handler!(; context=ctx) do diag
                    push!(messages, string(diag))
                    return true
                end
                try
                    Reactant.MLIR.IR.emit_error(
                        Reactant.MLIR.IR.Location(; context=ctx), "callback-test-diagnostic"
                    )
                finally
                    Reactant.MLIR.IR.detach_diagnostic_handler!(handler)
                end
                @test length(messages) == 1
                @test occursin("callback-test-diagnostic", only(messages))

                Reactant.MLIR.IR.@dispose pm = Reactant.MLIR.IR.PassManager(; context=ctx) begin
                    opm = Reactant.MLIR.IR.OpPassManager(pm)
                    parse(opm, "builtin.module(canonicalize)")
                    @test occursin(
                        "canonicalize", sprint(Reactant.MLIR.IR.print_pass_pipeline, opm)
                    )
                end

                _TEST_EXTERNAL_PASS_RUNS[] = 0
                Reactant.MLIR.IR.@dispose pm = Reactant.MLIR.IR.PassManager(; context=ctx) begin
                    ext = Reactant.MLIR.IR.create_external_pass!(
                        pm,
                        _TestCountingPass(),
                        "test-counting-pass",
                        "test-counting-pass",
                        "counts runs",
                    )
                    Reactant.MLIR.IR.add_owned_pass!(pm, ext)
                    Reactant.MLIR.IR.run!(pm, mod)
                end
                @test _TEST_EXTERNAL_PASS_RUNS[] >= 1
            end
        end
    end
end
