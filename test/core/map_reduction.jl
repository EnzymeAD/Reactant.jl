# Tests for reduction and mapreduce operations
using Reactant, Test, Enzyme, Statistics, FileCheck, Functors
using Reactant: TracedRArray, TracedRNumber

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"

fastmax(x::AbstractArray{T}) where {T} = reduce(max, x; dims=1, init=float(T)(-Inf))

@testset "2D sum" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)

    r_res = sum(x)

    a = Reactant.to_rarray(x)

    c_res = @allowscalar sum(a)
    @test c_res ≈ r_res

    @test @jit(sum(a)) ≈ r_res
end

@testset "Basic reduce max" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)

    r_res = fastmax(x)

    a = Reactant.to_rarray(x)

    c_res = @allowscalar fastmax(a)
    @test c_res ≈ r_res

    @test @jit(fastmax(a)) ≈ r_res
end

@testset "Empty reduce (#2226)" begin
    empty_prod() = prod(Int[])
    @test empty_prod() == @jit(empty_prod())

    empty_sum() = sum(Int[])
    @test empty_sum() == @jit(empty_sum())
end

sumexp(x) = sum(exp, x)

sum_compare(x) = sum(x) > 0

@testset "Basic mapreduce" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 10)
    a = Reactant.to_rarray(x)
    r_res = sumexp(x)

    f_res = @jit sumexp(a)

    @test f_res ≈ r_res

    # Ensure we are tracing as scalars. Else this will fail due to > not being defined on
    # arrays
    @test @jit(sum_compare(a)) == sum_compare(x)
end

@testset "Mapreduce output type inference" begin
    # non-regression test for https://github.com/EnzymeAD/Reactant.jl/issues/3261
    @testset "Inference on TracedRArray" begin
        function infer_overloaded_mapreduce(f::Function, op::Function, A::Type; kwargs...)
            kwcall_args = (
                typeof(NamedTuple(kwargs)),
                typeof(Reactant.TracedRArrayOverrides.overloaded_mapreduce),
                typeof(f),
                typeof(op),
                A,
            )
            return only(Base.return_types(Core.kwcall, kwcall_args))
        end

        # various dims
        @test infer_overloaded_mapreduce(abs2, +, TracedRArray{Float32,2}; dims=:) ===
            TracedRNumber{Float32}
        @test infer_overloaded_mapreduce(abs2, +, TracedRArray{Float32,2}; dims=1) ===
            TracedRArray{Float32,2}
        @test infer_overloaded_mapreduce(abs2, +, TracedRArray{Float32,2}; dims=(1, 2)) ===
            TracedRArray{Float32,2}
        @test infer_overloaded_mapreduce(abs2, +, TracedRArray{Float32,2}; dims=[1]) ===
            TracedRArray{Float32,2}
        @test infer_overloaded_mapreduce(abs2, +, TracedRArray{Float32,3}; dims=1:2) ===
            TracedRArray{Float32,3}
        # init of different type
        @test infer_overloaded_mapreduce(abs2, +, TracedRArray{Float32,2}; init=1.0) ===
            TracedRNumber{Float64}
        @test infer_overloaded_mapreduce(
            abs2, +, TracedRArray{Float32,2}; dims=1, init=1.0
        ) === TracedRArray{Float64,2}
        # f narrowing type
        @test infer_overloaded_mapreduce(x -> x == 1, +, TracedRArray{Float32,2}) ===
            TracedRNumber{Int64}
    end

    @testset "Inside @jit" begin
        function strict_reduction(reduction, v)
            T = Core.Compiler.return_type(reduction, Tuple{typeof(v)})
            res = reduction(v)
            isconcretetype(T) ||
                error("Inferred return type $T / actual return type $(typeof(res))")
            return res
        end

        x = Reactant.TestUtils.construct_test_array(Float32, 4)
        x_ra = Reactant.to_rarray(x)

        _sum1(x) = sum(x; init=1.0)
        _sum2(x) = sum(x; dims=1, init=1.0)
        @testset "$reduction" for reduction in (sum, maximum, _sum1, _sum2)
            y = @jit strict_reduction(reduction, x_ra)
            z = reduction(x)
            @test y ≈ z
            @test Reactant.unwrapped_eltype(y) == Reactant.unwrapped_eltype(z)
        end
    end
end

function mysoftmax!(x)
    max_ = fastmax(x)
    return x .- max_
end

@testset "Basic softmax" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    r_res = mysoftmax!(x)

    a = Reactant.to_rarray(x)

    f_res = @jit mysoftmax!(a)
    @test f_res ≈ r_res
end

sum_xxᵀ(x) = sum(x .* x')

@testset "sum(x .* x')" begin
    @testset "size(x): $(size(x))" for x in (
        Reactant.TestUtils.construct_test_array(Float64, 4, 4),
        Reactant.TestUtils.construct_test_array(Float64, 4),
    )
        x_ca = Reactant.to_rarray(x)

        @test @jit(sum_xxᵀ(x_ca)) ≈ sum_xxᵀ(x)
    end
end

@testset "reduce integers" begin
    x = [isodd(i) for i in 1:100]
    x_ra = Reactant.to_rarray(x)

    @test @jit(sum(x_ra)) == sum(x)

    x = collect(Int16, 1:100)
    x_ra = Reactant.to_rarray(x)

    @test @jit(sum(x_ra)) == sum(x)
end

# The reduction must run in the type `op` accumulates in, not the type `f` returns.
# Reducing a predicate's `Bool` in `i1` made `sum` a logical `or`, so this returned
# `true` rather than the count.
sum_eq1(x) = sum(y -> y == 1, x)
sum_eq1_dims(x) = sum(y -> y == 1, x; dims=1)
sum_eq1_init(x) = sum(y -> y == 1, x; init=10)

@testset "reduce over a narrowing map (#3161)" begin
    x = [1, 1, 2, 1]
    x_ra = Reactant.to_rarray(x)

    @test @jit(sum_eq1(x_ra)) == sum_eq1(x)
    @test Reactant.unwrapped_eltype(@jit(sum_eq1(x_ra))) === typeof(sum_eq1(x))
    @test @jit(sum_eq1_init(x_ra)) == sum_eq1_init(x)

    m = [1 1; 1 2]
    m_ra = Reactant.to_rarray(m)

    @test Array(@jit(sum_eq1_dims(m_ra))) == sum_eq1_dims(m)
    @test eltype(Array(@jit(sum_eq1_dims(m_ra)))) === eltype(sum_eq1_dims(m))

    # reductions whose `op` does not widen must keep Base's narrower type
    b = [true, false, true]
    b_ra = Reactant.to_rarray(b)

    @test Reactant.unwrapped_eltype(@jit(prod(b_ra))) === typeof(prod(b))
    @test Reactant.unwrapped_eltype(@jit(maximum(b_ra))) === typeof(maximum(b))
end

function fntest1(x)
    y = similar(x, 1, 1, 8)
    sum!(y, x)
    return y
end

function fntest2(x)
    y = similar(x, 2, 1, 8)
    sum!(y, x)
    return y
end

function fntest3(x)
    y = similar(x, 2, 1, 1)
    sum!(abs2, y, x)
    return y
end

@testset "mapreducedim!" begin
    x = reshape(collect(Float32, 1:64), 2, 4, 8) ./ 64
    x_ra = Reactant.to_rarray(x)

    @test Array(@jit(fntest1(x_ra))) ≈ fntest1(x)
    @test Array(@jit(fntest2(x_ra))) ≈ fntest2(x)
    @test Array(@jit(fntest3(x_ra))) ≈ fntest3(x)
end

@testset "mapreduce with unitrange dims" begin
    x = reshape(collect(Float32, 1:64), 2, 4, 8)
    x_ra = Reactant.to_rarray(x)

    @test @jit(sum(x_ra; dims=1:2)) ≈ sum(x; dims=1:2)
end

accum_fn(x, y) = abs2(x) + abs2(y)

@testset "accumulate" begin
    a = collect(Float32, 1:10) ./ 10
    a_ra = Reactant.to_rarray(a)

    b = reshape(collect(Float32, 1:60), (3, 4, 5)) ./ 60
    b_ra = Reactant.to_rarray(b)

    @testset "cumsum" begin
        @test @jit(cumsum(a_ra)) ≈ cumsum(a)

        @test @jit(cumsum(b_ra; dims=1)) ≈ cumsum(b; dims=1)
        @test @jit(cumsum(b_ra; dims=2)) ≈ cumsum(b; dims=2)
        @test @jit(cumsum(b_ra; dims=3)) ≈ cumsum(b; dims=3)

        @test begin
            z = similar(a_ra)
            @jit(cumsum!(z, a_ra))
            z
        end ≈ cumsum(a)

        @test begin
            z = similar(b_ra)
            @jit(cumsum!(z, b_ra; dims=1))
            z
        end ≈ cumsum(b; dims=1)
        @test begin
            z = similar(b_ra)
            @jit(cumsum!(z, b_ra; dims=2))
            z
        end ≈ cumsum(b; dims=2)
        @test begin
            z = similar(b_ra)
            @jit(cumsum!(z, b_ra; dims=3))
            z
        end ≈ cumsum(b; dims=3)
    end

    @testset "cumprod" begin
        @test @jit(cumprod(a_ra)) ≈ cumprod(a)

        @test @jit(cumprod(b_ra; dims=1)) ≈ cumprod(b; dims=1)
        @test @jit(cumprod(b_ra; dims=2)) ≈ cumprod(b; dims=2)
        @test @jit(cumprod(b_ra; dims=3)) ≈ cumprod(b; dims=3)

        @test begin
            z = similar(a_ra)
            @jit(cumprod!(z, a_ra))
            z
        end ≈ cumprod(a)
        @test begin
            z = similar(b_ra)
            @jit(cumprod!(z, b_ra; dims=1))
            z
        end ≈ cumprod(b; dims=1)
        @test begin
            z = similar(b_ra)
            @jit(cumprod!(z, b_ra; dims=2))
            z
        end ≈ cumprod(b; dims=2)
        @test begin
            z = similar(b_ra)
            @jit(cumprod!(z, b_ra; dims=3))
            z
        end ≈ cumprod(b; dims=3)
    end

    @testset "accumulate" begin
        @test @jit(accumulate(accum_fn, a_ra; init=0.0f0)) ≈
            accumulate(accum_fn, a; init=0.0f0)

        @test @jit(accumulate(accum_fn, b_ra; init=0.0f0, dims=1)) ≈
            accumulate(accum_fn, b; dims=1, init=0.0f0)
        @test @jit(accumulate(accum_fn, b_ra; init=0.0f0, dims=2)) ≈
            accumulate(accum_fn, b; dims=2, init=0.0f0)
        @test @jit(accumulate(accum_fn, b_ra; init=0.0f0, dims=3)) ≈
            accumulate(accum_fn, b; dims=3, init=0.0f0)

        @test begin
            z = similar(a_ra)
            @jit(accumulate!(accum_fn, z, a_ra; init=0.0f0))
            z
        end ≈ accumulate(accum_fn, a; init=0.0f0)

        @test begin
            z = similar(b_ra)
            @jit(accumulate!(accum_fn, z, b_ra; init=0.0f0, dims=1))
            z
        end ≈ accumulate(accum_fn, b; dims=1, init=0.0f0)
        @test begin
            z = similar(b_ra)
            @jit(accumulate!(accum_fn, z, b_ra; init=0.0f0, dims=2))
            z
        end ≈ accumulate(accum_fn, b; dims=2, init=0.0f0)
        @test begin
            z = similar(b_ra)
            @jit(accumulate!(accum_fn, z, b_ra; init=0.0f0, dims=3))
            z
        end ≈ accumulate(accum_fn, b; dims=3, init=0.0f0)
    end

    @testset "accumulate with init and length > 16 (#4071)" begin
        # Length > 16 triggers XLA's ReduceWindowRewriter tree scan, which requires
        # `reduce_window` to receive the identity element and an associative-commutative op.
        for n in (1, 16, 17, 100)
            x = ones(Float32, n)
            @test Array(@jit(accumulate(+, Reactant.to_rarray(x); init=5.0f0))) ==
                accumulate(+, x; init=5.0f0)
        end

        x25 = ones(Float32, 25)
        x25_ra = Reactant.to_rarray(x25)
        hlo_add = repr(@code_hlo optimize = false accumulate(+, x25_ra; init=5.0f0))
        @test @filecheck begin
            @check "stablehlo.reduce_window"
            @check_not "stablehlo.while"
            hlo_add
        end

        # Other associative-commutative ops with non-identity init and length > 16
        xm = fill(1.1f0, 25)
        @test Array(@jit(accumulate(*, Reactant.to_rarray(xm); init=3.0f0))) ≈
            accumulate(*, xm; init=3.0f0)
        @test Array(@jit(accumulate(Base.FastMath.add_fast, x25_ra; init=5.0f0))) ≈
            accumulate(Base.FastMath.add_fast, x25; init=5.0f0)
        @test Array(
            @jit(accumulate(Base.FastMath.mul_fast, Reactant.to_rarray(xm); init=3.0f0))
        ) ≈ accumulate(Base.FastMath.mul_fast, xm; init=3.0f0)

        xs = Float32.(sin.(1:25))
        xs_ra = Reactant.to_rarray(xs)
        @test Array(@jit(accumulate(min, xs_ra; init=0.0f0))) ==
            accumulate(min, xs; init=0.0f0)
        @test Array(@jit(accumulate(max, xs_ra; init=0.0f0))) ==
            accumulate(max, xs; init=0.0f0)

        xb = [isodd(i) for i in 1:25]
        xb_ra = Reactant.to_rarray(xb)
        @test Array(@jit(accumulate(&, xb_ra; init=false))) == accumulate(&, xb; init=false)
        @test Array(@jit(accumulate(|, xb_ra; init=true))) == accumulate(|, xb; init=true)
        @test Array(@jit(accumulate(xor, xb_ra; init=true))) ==
            accumulate(xor, xb; init=true)

        xi = Int32.(1:25)
        xi_ra = Reactant.to_rarray(xi)
        @test Array(@jit(accumulate(&, xi_ra; init=Int32(15)))) ==
            accumulate(&, xi; init=Int32(15))
        @test Array(@jit(accumulate(|, xi_ra; init=Int32(32)))) ==
            accumulate(|, xi; init=Int32(32))
        @test Array(@jit(accumulate(xor, xi_ra; init=Int32(7)))) ==
            accumulate(xor, xi; init=Int32(7))

        xc = ComplexF32.(1:25, 25:-1:1)
        @test Array(@jit(accumulate(+, Reactant.to_rarray(xc); init=1.0f0 + 2.0f0im))) ≈
            accumulate(+, xc; init=1.0f0 + 2.0f0im)

        # 2D dims=1, dims=2, and dims=nothing with init
        M = reshape(collect(Float32, 1:(4 * 25)), 4, 25)
        M_ra = Reactant.to_rarray(M)
        @test Array(@jit(accumulate(+, M_ra; dims=1, init=5.0f0))) ≈
            accumulate(+, M; dims=1, init=5.0f0)
        @test Array(@jit(accumulate(+, M_ra; dims=2, init=5.0f0))) ≈
            accumulate(+, M; dims=2, init=5.0f0)
        @test Array(@jit(accumulate(+, M_ra; init=5.0f0))) ≈ accumulate(+, M; init=5.0f0)

        # Non-associative / non-commutative ops fall back to a sequential while loop
        op_ema(s, e) = s / 2 + e
        x17 = Float32.(1:17)
        x17_ra = Reactant.to_rarray(x17)
        hlo_ema = repr(@code_hlo optimize = false accumulate(op_ema, x17_ra; init=0.0f0))
        @test @filecheck begin
            @check "stablehlo.while"
            @check_not "stablehlo.reduce_window"
            hlo_ema
        end
        @test Array(@jit(accumulate(op_ema, x17_ra; init=0.0f0))) ≈
            accumulate(op_ema, x17; init=0.0f0)
        @test Array(@jit(accumulate(op_ema, x17_ra))) ≈ accumulate(op_ema, x17)
        @test Array(@jit(accumulate(accum_fn, Reactant.to_rarray(x17 ./ 17); init=0.0f0))) ≈
            accumulate(accum_fn, x17 ./ 17; init=0.0f0)
        @test Array(@jit(accumulate(-, x17_ra; init=100.0f0))) ≈
            accumulate(-, x17; init=100.0f0)
        @test Array(@jit(accumulate(-, x17_ra))) ≈ accumulate(-, x17)
        op_last(x, y) = y
        @test Array(@jit(accumulate(op_last, x17_ra; init=99.0f0))) ==
            accumulate(op_last, x17; init=99.0f0)

        # Closure capturing a traced scalar
        f_cap(x, alpha, init) = accumulate((s, e) -> alpha * s + e, x; init)
        @test Array(@jit(f_cap(x17_ra, ConcreteRNumber(0.5f0), ConcreteRNumber(3.0f0)))) ≈
            f_cap(x17, 0.5f0, 3.0f0)

        # Type widening, heterogeneous init, empty, 0D, and aliasing
        @test Array(@jit(cumsum(Reactant.to_rarray([true, false, true, true])))) ==
            cumsum([true, false, true, true])
        @test Array(@jit(cumsum(Reactant.to_rarray(Int8[100, 28, 10])))) ==
            cumsum(Int8[100, 28, 10])
        @test Array(
            @jit(accumulate(+, Reactant.to_rarray(Int8[100, 28]); init=Int64(0)))
        ) == accumulate(+, Int8[100, 28]; init=Int64(0))
        got_f64 = Array(@jit(accumulate(+, x25_ra; init=5.0)))
        @test eltype(got_f64) === Float64
        @test got_f64 == accumulate(+, x25; init=5.0)
        @test isempty(Array(@jit(accumulate(+, Reactant.to_rarray(Float32[]); init=5.0f0))))
        @test Array(@jit(accumulate(+, Reactant.to_rarray(fill(3.0f0)); init=5.0f0))) ==
            accumulate(+, fill(3.0f0); init=5.0f0)

        x_alias = collect(Float32, 1:20)
        x_alias_ra = Reactant.to_rarray(copy(x_alias))
        @jit accumulate!(+, x_alias_ra, x_alias_ra; init=5.0f0)
        @test Array(x_alias_ra) == accumulate(+, x_alias; init=5.0f0)

        # Autodiff wrt both input and init on both reduce_window and while paths
        x20 = collect(Float32, 1:20) ./ 20
        w20 = collect(Float32, 20:-1:1) ./ 20
        x20_ra = Reactant.to_rarray(x20)
        w20_ra = Reactant.to_rarray(w20)

        loss_add(x, c, w) = sum(accumulate(+, x; init=c) .* w)
        g_add(x, c, w) = Enzyme.gradient(Reverse, loss_add, x, c, Const(w))
        dx_ref, dc_ref, _ = Enzyme.gradient(Reverse, loss_add, x20, 5.0f0, Const(w20))
        dx_got, dc_got, _ = @jit g_add(x20_ra, ConcreteRNumber(5.0f0), w20_ra)
        @test Array(dx_got) ≈ dx_ref
        @test dc_got ≈ dc_ref

        loss_ema(x, c, w) = sum(accumulate(op_ema, x; init=c) .* w)
        g_ema(x, c, w) = Enzyme.gradient(Reverse, loss_ema, x, c, Const(w))
        dx_ema_ref, dc_ema_ref, _ = Enzyme.gradient(
            Reverse, loss_ema, x20, 2.0f0, Const(w20)
        )
        dx_ema_got, dc_ema_got, _ = @jit g_ema(x20_ra, ConcreteRNumber(2.0f0), w20_ra)
        @test Array(dx_ema_got) ≈ dx_ema_ref
        @test dc_ema_got ≈ dc_ema_ref
    end
end

sameunitrange(x, y) = first(x) == first(y) && last(x) == last(y)

@testset "searchsorted" begin
    x = [1, 2, 4, 5, 5, 7]
    x_ra = Reactant.to_rarray(x)

    @testset "searchsortedfirst" begin
        @testset for val in (4, 5, 3, 9, 0)
            @test @jit(searchsortedfirst(x_ra, val)) == searchsortedfirst(x, val)
            @test @jit(searchsortedfirst(x_ra, ConcreteRNumber(val))) ==
                searchsortedfirst(x, val)
        end
    end

    @testset "searchsortedlast" begin
        @testset for val in (4, 5, 3, 9, 0)
            @test @jit(searchsortedlast(x_ra, val)) == searchsortedlast(x, val)
            @test @jit(searchsortedlast(x_ra, ConcreteRNumber(val))) ==
                searchsortedlast(x, val)
        end
    end

    @testset "searchsorted" begin
        @testset for val in (4, 5, 3, 9, 0)
            @test sameunitrange(@jit(searchsorted(x_ra, val)), searchsorted(x, val))
            @test sameunitrange(
                @jit(searchsorted(x_ra, ConcreteRNumber(val))), searchsorted(x, val)
            )
        end
    end
end

function mapreduce_with_closure(a, A)
    return sum(A) do Ax
        return log(a + Ax)
    end
end

@testset "mapreduce with closure" begin
    ρr = ConcreteRNumber(2.0)
    x = Reactant.TestUtils.construct_test_array(Float64, 5, 5)

    hlo = repr(@code_hlo mapreduce_with_closure(ρr, x))
    @test @filecheck begin
        @check "stablehlo.reduce"
        hlo
    end

    @test @jit(mapreduce_with_closure(ρr, x)) ≈ mapreduce_with_closure(2.0, x)
end

mapreduce_closure_not_traced(x) = prod(Base.Fix1(size, x), [1, 3])

@testset "mapreduce closure not traced" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 5, 32, 7)
    x_ra = Reactant.to_rarray(x)

    @test @jit(mapreduce_closure_not_traced(x_ra)) == prod(size(x)[[1, 3]])
end

@testset "scalar indexing in any #1434" begin
    xr = Reactant.to_rarray(ones(4, 4))
    @test @jit(any(<(0), xr)) == any(<(0), Array(xr))
end

zip_iterator(a, b) = mapreduce(splat(*), +, zip(a, b))
zip_iterator2(a, b) = mapreduce(splat(.-), +, zip(a, b))
enumerate_iterator(a) = mapreduce(splat(*), +, enumerate(a))
enumerate_iterator2(a) = mapreduce(splat(.-), +, enumerate(a))

function nested_mapreduce_zip(x, y)
    return mapreduce(+, zip(eachcol(x), eachcol(y)); init=0.0f0) do (x, y)
        return sum(abs2, x) + sum(abs2, y)
    end
end

function nested_mapreduce_hcat(x, y)
    return mapreduce(
        hcat, zip(eachcol(x), eachcol(y)); init=similar(x, size(x, 1), 0)
    ) do (x, y)
        return x .+ y
    end
end

function f_generator(points, params)
    return sum(params * point for point in points)
end

@testset "Base.Iterators" begin
    @testset "zip" begin
        N = 10
        a = collect(range(1.0, 5.0; length=N))
        x = collect(range(10.0, 15.0; length=N + 2))
        x_ra = Reactant.to_rarray(x)

        @test @jit(zip_iterator(a, x_ra)) ≈ zip_iterator(a, x)

        a = [Reactant.TestUtils.construct_test_array(Float32, 2, 3) for _ in 1:10]
        x = [Reactant.TestUtils.construct_test_array(Float32, 2, 3) for _ in 1:10]
        a_ra = Reactant.to_rarray(a)
        x_ra = Reactant.to_rarray(x)

        @test @jit(zip_iterator2(a_ra, x_ra)) ≈ zip_iterator2(a, x)
    end

    @testset "enumerate" begin
        x = collect(range(1.0, 5.0; length=10))
        x_ra = Reactant.to_rarray(x)

        @test @jit(enumerate_iterator(x_ra)) ≈ enumerate_iterator(x)

        x = [Reactant.TestUtils.construct_test_array(Float32, 2, 3) for _ in 1:10]
        x_ra = Reactant.to_rarray(x)

        @test @jit(enumerate_iterator2(x_ra)) ≈ enumerate_iterator2(x)
    end

    @testset "nested mapreduce" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 4, 3)
        y = Reactant.TestUtils.construct_test_array(Float32, 4, 3)
        x_ra = Reactant.to_rarray(x)
        y_ra = Reactant.to_rarray(y)
        @test @jit(nested_mapreduce_zip(x_ra, y_ra)) ≈ nested_mapreduce_zip(x, y)
    end

    @testset "nested mapreduce hcat" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 4, 3)
        y = Reactant.TestUtils.construct_test_array(Float32, 4, 3)
        x_ra = Reactant.to_rarray(x)
        y_ra = Reactant.to_rarray(y)

        @test @jit(nested_mapreduce_hcat(x_ra, y_ra)) ≈ nested_mapreduce_hcat(x, y)
    end
end

@testset "Base.Generator" begin
    points = eachcol(Reactant.TestUtils.construct_test_array(Float32, 2, 6))
    params = Reactant.TestUtils.construct_test_array(Float32, 4, 2)
    points_ra = Reactant.to_rarray(points)
    params_ra = Reactant.to_rarray(params)

    @test @jit(f_generator(points_ra, params_ra)) ≈ f_generator(points, params)
end

@testset "Slices" begin
    @testset "drop=true" begin
        x = eachslice(
            Reactant.TestUtils.construct_test_array(Float32, 2, 3, 4, 5); dims=(3, 1)
        )
        x_ra = Reactant.to_rarray(x)

        @test @jit(sum(x_ra)) ≈ sum(x)

        @testset for dims in (1, 2, (1, 2), (2, 1))
            res_ra = @jit sum(x_ra; dims)
            res = sum(x; dims)
            @test size(res_ra) == size(res)
            for (gt, comp) in zip(res_ra, res)
                @test gt ≈ comp
            end
        end
    end

    @testset "drop=false" begin
        x = eachslice(
            Reactant.TestUtils.construct_test_array(Float32, 2, 3, 4, 5);
            dims=(3, 1),
            drop=false,
        )
        x_ra = Reactant.to_rarray(x)

        @test @jit(sum(x_ra)) ≈ sum(x)

        @testset for dims in (1, 2, 3, 4, (1, 2), (1, 2, 4), (3, 4, 1), (2, 1))
            res_ra = @jit sum(x_ra; dims)
            res = sum(x; dims)
            @test size(res_ra) == size(res)
            for (gt, comp) in zip(res_ra, res)
                @test gt ≈ comp
            end
        end
    end
end

mapped_sub(xs...) = stack(map(-, xs...))

@testset "map of slices" begin
    @testset "Vector of Slices" begin
        x_full = Reactant.TestUtils.construct_test_array(Float32, 10, 5, 3)
        y_full = Reactant.TestUtils.construct_test_array(Float32, 10, 5, 3)
        x = [view(x_full, :, i, :) for i in 1:size(x_full, 2)]
        y = [view(y_full, :, i, :) for i in 1:size(y_full, 2)]
        x_ra = Reactant.to_rarray(x)
        y_ra = Reactant.to_rarray(y)

        @test @jit(mapped_sub(x_ra, y_ra)) ≈ mapped_sub(x, y) atol = 1e-5 rtol = 1e-5
    end

    @testset "Slices" begin
        x_full = Reactant.TestUtils.construct_test_array(Float32, 10, 5)

        @testset "ColumnSlices" begin
            x_sliced = eachcol(x_full)
            x_ra = Reactant.to_rarray(x_sliced)

            @test @jit(mapped_sub(x_ra)) ≈ mapped_sub(x_sliced) atol = 1e-5 rtol = 1e-5
        end
    end
end

struct MapTestDense{W,B}
    weight::W
    bias::B
end
Functors.@functor MapTestDense

struct MapTestAct end
Functors.@functor MapTestAct

function map_test_chain_loss(ls, inp)
    h = inp
    for l in ls
        if l isa MapTestDense
            h = sum(l.weight) + sum(l.bias) + h
        end
    end
    return h
end

function map_test_trainstep(ls, inp)
    g = Enzyme.gradient(Reverse, map_test_chain_loss, ls, Const(inp))[1]
    return Functors.fmap(
        (p, dp) -> (p isa AbstractArray && dp !== nothing) ? p .- 0.1f0 .* dp : p, ls, g
    )
end

@testset "map over Vector of traced arrays with heterogeneous return types (#4095)" begin
    x = Reactant.to_rarray(Float32[1, 2, 3])
    y = Reactant.to_rarray(Float32[1, 2])
    z2d = Reactant.to_rarray(Float32[1 2; 3 4])
    w64 = Reactant.to_rarray(Float64[1, 2])

    @testset "traced and nothing" begin
        f(v) = map(a -> length(a) == 3 ? sum(a) : nothing, v)[1]
        @test @jit(f((x, y))) ≈ 6.0f0
        @test @jit(f([x, y])) ≈ 6.0f0

        g(v) = map(a -> length(a) == 3 ? sum(a) : nothing, v)
        res = @jit g([x, y])
        @test res isa Vector{<:Union{Nothing,Reactant.ConcreteRNumber{Float32}}}
        @test res[1] ≈ 6.0f0
        @test res[2] === nothing

        res_rev = @jit g([y, x])
        @test res_rev isa Vector{<:Union{Nothing,Reactant.ConcreteRNumber{Float32}}}
        @test res_rev[1] === nothing
        @test res_rev[2] ≈ 6.0f0
    end

    @testset "host value widening" begin
        f_host(v) = map(a -> length(a) == 3 ? 1 : 2.5, v)
        @test @jit(f_host([x, y])) == Real[1, 2.5]
        @test @jit(f_host([x, y])) isa Vector{Real}
        @test @jit(f_host([y, x])) == Real[2.5, 1]
    end

    @testset "mixed traced and host numbers" begin
        f_mix(v) = map(a -> length(a) == 3 ? sum(a) : 1.0f0, v)
        res1 = @jit f_mix([x, y])
        @test res1 isa Vector{Number}
        @test res1[1] ≈ 6.0f0
        @test res1[2] === 1.0f0

        res2 = @jit f_mix([y, x])
        @test res2 isa Vector{Number}
        @test res2[1] === 1.0f0
        @test res2[2] ≈ 6.0f0

        f_sum_mix(v) = sum(a -> length(a) == 3 ? sum(a) : 1.0f0, v)
        @test @jit(f_sum_mix([x, y])) ≈ 7.0f0
        @test @jit(f_sum_mix([y, x])) ≈ 7.0f0
    end

    @testset "heterogeneous TracedRArray, SubArray, and NamedTuple results" begin
        f_arr(v) = map(a -> a === nothing ? nothing : a .+ 1.0f0, v)
        res_d = @jit f_arr(Any[x, z2d])
        @test Array(res_d[1]) ≈ Float32[2, 3, 4]
        @test Array(res_d[2]) ≈ Float32[2 3; 4 5]

        res_opt = @jit f_arr(Any[x, nothing, z2d])
        @test Array(res_opt[1]) ≈ Float32[2, 3, 4]
        @test res_opt[2] === nothing
        @test Array(res_opt[3]) ≈ Float32[2 3; 4 5]

        f_el(v) = map(a -> a .* 2, v)
        res_el = @jit f_el(Any[z2d, w64])
        @test Array(res_el[1]) ≈ Float32[2 4; 6 8]
        @test Array(res_el[2]) ≈ Float64[2, 4]

        f_view(a, m) = map(identity, Any[a, view(m, :, 1)])
        res_av = @jit f_view(x, z2d)
        @test Array(res_av[1]) ≈ Float32[1, 2, 3]
        @test Array(res_av[2]) ≈ Float32[1, 3]

        f_nt1(v) = map(a -> (w=a .+ 1.0f0, b=sum(a)), v)
        res_nt1 = @jit f_nt1(Any[x, z2d])
        @test Array(res_nt1[1].w) ≈ Float32[2, 3, 4]
        @test res_nt1[1].b ≈ 6.0f0
        @test Array(res_nt1[2].w) ≈ Float32[2 3; 4 5]
        @test res_nt1[2].b ≈ 10.0f0

        f_nt2(v) = map(a -> a === nothing ? nothing : (ndims(a) == 1 ? (w=a,) : (k=a,)), v)
        res_nt2 = @jit f_nt2(Any[x, z2d, nothing])
        @test Array(res_nt2[1].w) ≈ Float32[1, 2, 3]
        @test Array(res_nt2[2].k) ≈ Float32[1 2; 3 4]
        @test res_nt2[3] === nothing
    end

    @testset "multi-arg map and multi-dimensional shape preservation" begin
        f_two(u, v) = map((a, b) -> b === nothing ? nothing : a .+ b, u, v)
        res2 = @jit f_two(Any[x, z2d], Any[x, nothing])
        @test Array(res2[1]) ≈ Float32[2, 4, 6]
        @test res2[2] === nothing

        m_arr = reshape([x, y, y, x], 2, 2)
        f_mat(v, s) = map(a -> length(a) == 3 ? sum(a) + s : nothing, v)
        res_m = @jit f_mat(m_arr, ConcreteRNumber(1.0f0))
        @test size(res_m) == (2, 2)
        @test res_m[1, 1] ≈ 7.0f0
        @test res_m[2, 1] === nothing
        @test res_m[1, 2] === nothing
        @test res_m[2, 2] ≈ 7.0f0

        arr3_raw = Float32.(reshape(1:24, 2, 3, 4))
        arr3 = Reactant.to_rarray(arr3_raw)
        f_slices(a) = map(sum, eachslice(a; dims=(1, 2)))
        res_sl = @jit f_slices(arr3)
        @test size(res_sl) == size(f_slices(arr3_raw))
        @test map(Float32, res_sl) ≈ f_slices(arr3_raw)
    end

    @testset "Functors.fmap + Enzyme.gradient over heterogeneous layer Vector" begin
        y2 = Reactant.to_rarray(Float32[1, 2])
        layers = Any[MapTestDense(x, y), MapTestAct(), MapTestDense(z2d, y2)]
        updated = @jit map_test_trainstep(layers, ConcreteRNumber(1.0f0))
        @test length(updated) == 3
        @test updated[1] isa MapTestDense
        @test updated[2] isa MapTestAct
        @test updated[3] isa MapTestDense
        @test Array(updated[1].weight) ≈ Float32[0.9, 1.9, 2.9]
        @test Array(updated[1].bias) ≈ Float32[0.9, 1.9]
        @test Array(updated[3].weight) ≈ Float32[0.9 1.9; 2.9 3.9]
        @test Array(updated[3].bias) ≈ Float32[0.9, 1.9]
    end
end
