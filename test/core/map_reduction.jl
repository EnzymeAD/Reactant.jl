# Tests for reduction and mapreduce operations
using Reactant, Test, Enzyme, Statistics, FileCheck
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
            accumulate(accum_fn, a; init=0.0f0) broken = RunningOnTPU

        @test @jit(accumulate(accum_fn, b_ra; init=0.0f0, dims=1)) ≈
            accumulate(accum_fn, b; dims=1, init=0.0f0) broken = RunningOnTPU
        @test @jit(accumulate(accum_fn, b_ra; init=0.0f0, dims=2)) ≈
            accumulate(accum_fn, b; dims=2, init=0.0f0) broken = RunningOnTPU
        @test @jit(accumulate(accum_fn, b_ra; init=0.0f0, dims=3)) ≈
            accumulate(accum_fn, b; dims=3, init=0.0f0) broken = RunningOnTPU

        @test begin
            z = similar(a_ra)
            @jit(accumulate!(accum_fn, z, a_ra; init=0.0f0))
            z
        end ≈ accumulate(accum_fn, a; init=0.0f0) broken = RunningOnTPU

        @test begin
            z = similar(b_ra)
            @jit(accumulate!(accum_fn, z, b_ra; init=0.0f0, dims=1))
            z
        end ≈ accumulate(accum_fn, b; dims=1, init=0.0f0) broken = RunningOnTPU
        @test begin
            z = similar(b_ra)
            @jit(accumulate!(accum_fn, z, b_ra; init=0.0f0, dims=2))
            z
        end ≈ accumulate(accum_fn, b; dims=2, init=0.0f0) broken = RunningOnTPU
        @test begin
            z = similar(b_ra)
            @jit(accumulate!(accum_fn, z, b_ra; init=0.0f0, dims=3))
            z
        end ≈ accumulate(accum_fn, b; dims=3, init=0.0f0) broken = RunningOnTPU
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

@testset "Slices mapreduce with f and non-elementwise op (#3971)" begin
    A = [1.0 2.0 3.0; 4.0 5.0 6.0]
    B = cat([1.0 2.0; 3.0 4.0], [0.0 1.0; 1.0 0.0]; dims=3)
    C = reshape(Float64.(1:24), 2, 3, 4)
    D = cat(B, 2.0 .* B; dims=4)
    W = [1.0 2.0; 3.0 4.0; 5.0 6.0; 7.0 8.0]

    A_ra = Reactant.to_rarray(A)
    B_ra = Reactant.to_rarray(B)
    C_ra = Reactant.to_rarray(C)
    D_ra = Reactant.to_rarray(D)
    W_ra = Reactant.to_rarray(W)

    @testset "Scalar-valued f on Slices" begin
        columnmax(X) = sum(maximum, eachcol(X))
        @test @jit(columnmax(A_ra)) ≈ columnmax(A)

        rowmax(X) = sum(maximum, eachrow(X))
        @test @jit(rowmax(A_ra)) ≈ rowmax(A)

        colmax_d1(X) = sum(maximum, eachcol(X); dims=1)
        @test Array(@jit(colmax_d1(A_ra))) ≈ colmax_d1(A)

        colmax_init(X) = sum(maximum, eachcol(X); init=10.0)
        @test @jit(colmax_init(A_ra)) ≈ colmax_init(A)

        colmax_prod(X) = prod(maximum, eachcol(X))
        @test @jit(colmax_prod(A_ra)) ≈ colmax_prod(A)

        max_colsum(X) = maximum(sum, eachcol(X))
        @test @jit(max_colsum(A_ra)) ≈ max_colsum(A)

        for drop in (true, false)
            f_all(X) = sum(maximum, eachslice(X; dims=(3, 1), drop=drop))
            @test @jit(f_all(C_ra)) ≈ f_all(C)

            dims_list = if drop
                (1, 2, (1, 2), (2, 1))
            else
                (1, 2, 3, (1, 2), (1, 3), (3, 1))
            end
            for dims in dims_list
                f_d(X) = sum(maximum, eachslice(X; dims=(3, 1), drop=drop); dims=dims)
                @test Array(@jit(f_d(C_ra))) ≈ f_d(C)
            end
        end

        f_any(X) = any(x -> all(>(3.0), x), eachcol(X))
        @test @jit(f_any(A_ra)) == f_any(A)

        f_all_pred(X) = all(x -> sum(x) > 0, eachrow(X))
        @test @jit(f_all_pred(A_ra)) == f_all_pred(A)

        f_bool_sum(X) = sum(x -> sum(x) > 5.0, eachcol(X))
        @test @jit(f_bool_sum(A_ra)) == f_bool_sum(A)

        f_len(X) = sum(length, eachcol(X))
        @test @jit(f_len(A_ra)) == f_len(A)

        f_dims_empty_false(X) = sum(maximum, eachslice(X; dims=(), drop=false))
        @test @jit(f_dims_empty_false(A_ra)) ≈ f_dims_empty_false(A)

        f_closure_arr(X, W_) = sum(col -> sum(W_ * col), eachcol(X))
        @test @jit(f_closure_arr(A_ra, W_ra)) ≈ f_closure_arr(A, W)

        f_closure_num(X, a) = sum(col -> maximum(col) + a, eachcol(X))
        @test @jit(f_closure_num(A_ra, ConcreteRNumber(2.5))) ≈ f_closure_num(A, 2.5)

        f_adj(X) = sum(maximum, eachcol(X'))
        @test @jit(f_adj(A_ra)) ≈ f_adj(A)

        f_view(X) = sum(maximum, eachcol(view(X, :, 1:2)))
        @test @jit(f_view(A_ra)) ≈ f_view(A)

        # Verify columnmax lowers to batched reductions rather than unrolling.
        hlo = repr(@code_hlo columnmax(A_ra))
        @test @filecheck begin
            @check "stablehlo.reduce"
            @check_same "stablehlo.maximum"
            @check "stablehlo.reduce"
            @check_same "stablehlo.add"
            hlo
        end
    end

    @testset "Non-elementwise and array-valued op on Slices" begin
        matprod(X) = reduce(*, eachslice(X; dims=3))
        @test Array(@jit(matprod(B_ra))) ≈ matprod(B)

        matprod_prod(X) = prod(eachslice(X; dims=3))
        @test Array(@jit(matprod_prod(B_ra))) ≈ matprod_prod(B)

        init_mat = [2.0 0.0; 0.0 2.0]
        matprod_init(X, I0) = reduce(*, eachslice(X; dims=3); init=I0)
        @test Array(@jit(matprod_init(B_ra, Reactant.to_rarray(init_mat)))) ≈
            matprod_init(B, init_mat)

        f_elem_mul(X) = reduce(.*, eachslice(X; dims=3))
        @test Array(@jit(f_elem_mul(B_ra))) ≈ f_elem_mul(B)

        f_elem_add(X) = reduce(.+, eachslice(X; dims=3))
        @test Array(@jit(f_elem_add(B_ra))) ≈ f_elem_add(B)

        f_hcat(X) = reduce(hcat, eachcol(X))
        @test Array(@jit(f_hcat(A_ra))) ≈ f_hcat(A)

        f_vcat(X) = reduce(vcat, eachcol(X))
        @test Array(@jit(f_vcat(A_ra))) ≈ f_vcat(A)

        f_batched_matprod(X) = mapreduce(M -> M .+ 1.0, *, eachslice(X; dims=3))
        @test Array(@jit(f_batched_matprod(B_ra))) ≈ f_batched_matprod(B)

        f_outer(X) = mapreduce(x -> x * x', +, eachcol(X))
        @test Array(@jit(f_outer(A_ra))) ≈ f_outer(A)

        f_adj_sum(X) = mapreduce(x -> x', +, eachcol(X))
        @test Array(@jit(f_adj_sum(A_ra))) ≈ Array(f_adj_sum(A))

        f_matvec_sum(X, W_) = mapreduce(col -> W_ * col, +, eachcol(X))
        @test Array(@jit(f_matvec_sum(A_ra, W_ra))) ≈ f_matvec_sum(A, W)

        f_matprod_dims(X) = reduce(*, eachslice(X; dims=(3, 4)); dims=1)
        res_jit = @jit(f_matprod_dims(D_ra))
        res_cpu = f_matprod_dims(D)
        @test size(res_jit) == size(res_cpu)
        for (g, c) in zip(res_jit, res_cpu)
            @test Array(g) ≈ c
        end

        f_sum_init(X, i0) = sum(eachcol(X); init=i0)
        @test Array(@jit(f_sum_init(A_ra, Reactant.to_rarray([10.0, 20.0])))) ≈
            f_sum_init(A, [10.0, 20.0])

        f_sum_dims_init(X, i0) = sum(eachslice(X; dims=(3, 1)); dims=1, init=i0)
        res_jit = @jit(f_sum_dims_init(C_ra, Reactant.to_rarray([10.0, 20.0, 30.0])))
        res_cpu = f_sum_dims_init(C, [10.0, 20.0, 30.0])
        @test size(res_jit) == size(res_cpu)
        for (g, c) in zip(res_jit, res_cpu)
            @test Array(g) ≈ c
        end

        f_tuple(X) = mapreduce(
            x -> (minimum(x), maximum(x)),
            (a, b) -> (min(a[1], b[1]), max(a[2], b[2])),
            eachcol(X),
        )
        @test @jit(f_tuple(A_ra)) == f_tuple(A)
    end

    @testset "0D slices with permuted slicemap and stack" begin
        f_perm_all(X) = sum(eachslice(X; dims=(2, 1)))
        @test Array(@jit(f_perm_all(A_ra))) ≈ f_perm_all(A)

        for dims in (1, 2)
            f_perm_d(X) = sum(eachslice(X; dims=(2, 1)); dims=dims)
            res_jit = @jit(f_perm_d(A_ra))
            res_cpu = f_perm_d(A)
            @test size(res_jit) == size(res_cpu)
            for (g, c) in zip(res_jit, res_cpu)
                @test only(g) ≈ only(c)
            end
        end

        f_stack(X) = stack(eachcol(X))
        @test Array(@jit(f_stack(A_ra))) ≈ f_stack(A)

        E = zeros(2, 0)
        E_ra = Reactant.to_rarray(E)
        f_empty_scalar(X) = sum(maximum, eachcol(X); init=0.0)
        @test @jit(f_empty_scalar(E_ra)) ≈ f_empty_scalar(E)

        E2 = zeros(2, 2, 0)
        E2_ra = Reactant.to_rarray(E2)
        f_empty_mat(X) = reduce(*, eachslice(X; dims=3); init=[1.0 0.0; 0.0 1.0])
        @test Array(@jit(f_empty_mat(E2_ra))) ≈ f_empty_mat(E2)
    end

    @testset "Autodiff" begin
        columnmax(X) = sum(maximum, eachcol(X))
        g_colmax = @jit Enzyme.gradient(Reverse, columnmax, A_ra)
        @test Array(only(g_colmax)) ≈ [0.0 0.0 0.0; 1.0 1.0 1.0]

        matprod_sum(X) = sum(reduce(*, eachslice(X; dims=3)))
        g_matprod = @jit Enzyme.gradient(Reverse, matprod_sum, B_ra)
        expected_gB = cat([1.0 1.0; 1.0 1.0], [4.0 4.0; 6.0 6.0]; dims=3)
        @test Array(only(g_matprod)) ≈ expected_gB
    end
end
