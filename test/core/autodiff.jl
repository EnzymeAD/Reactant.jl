using Enzyme, Reactant, Test, Random, Statistics, FileCheck

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"

square(x) = x * 2

fwd(Mode, RT, x, y) = Enzyme.autodiff(Mode, square, RT, Duplicated(x, y))

@testset "Activity" begin
    @test Enzyme.guess_activity(Reactant.ConcretePJRTArray{Float32,2,1}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.ConcretePJRTArray{Float32}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.ConcreteIFRTArray{Float32,2}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.ConcretePJRTNumber{Float32,1}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.ConcretePJRTNumber{Float32}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.ConcretePJRTNumber{Float32,1}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.ConcretePJRTNumber{Float32}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.ConcreteIFRTNumber{Float32}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.TracedRArray{Float32,2}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.TracedRArray{Float32}, Enzyme.Reverse) <:
        Enzyme.Duplicated

    @test Enzyme.guess_activity(Reactant.TracedRNumber{Float32}, Enzyme.Reverse) <:
        Enzyme.Duplicated
end

@testset "Basic Forward Mode" begin
    res1 = @jit(
        fwd(
            Forward,
            Duplicated,
            Reactant.to_rarray(ones(3, 2)),
            Reactant.to_rarray(3.1 * ones(3, 2)),
        )
    )

    @test res1 isa Tuple{<:ConcreteRArray{Float64,2}}
    @test res1[1] ≈ fill(6.2, 3, 2)

    res1 = @jit(
        fwd(
            set_abi(ForwardWithPrimal, Reactant.ReactantABI),
            Duplicated,
            Reactant.to_rarray(ones(3, 2)),
            Reactant.to_rarray(3.1 * ones(3, 2)),
        )
    )

    @test res1 isa Tuple{<:ConcreteRArray{Float64,2},<:ConcreteRArray{Float64,2}}
    @test res1[1] ≈ fill(6.2, 3, 2)
    @test res1[2] ≈ fill(2.0, 3, 2)

    res1 = @jit(
        fwd(
            Forward,
            Const,
            Reactant.to_rarray(ones(3, 2)),
            Reactant.to_rarray(3.1 * ones(3, 2)),
        )
    )

    @test typeof(res1) == Tuple{}

    res1 = @jit(
        fwd(
            set_abi(ForwardWithPrimal, Reactant.ReactantABI),
            Const,
            Reactant.to_rarray(ones(3, 2)),
            Reactant.to_rarray(3.1 * ones(3, 2)),
        )
    )

    @test res1 isa Tuple{<:ConcreteRArray{Float64,2}}
    @test res1[1] ≈ fill(2.0, 3, 2)
end

function error_not_within_autodiff()
    !Enzyme.within_autodiff() && error("Not within autodiff")
    return nothing
end

fwd_within_autodiff(Mode, RT) = Enzyme.autodiff(Mode, error_not_within_autodiff, RT)

@testset "within_autodiff" begin
    @test_throws ErrorException error_not_within_autodiff()
    @test fwd_within_autodiff(Forward, Const) == ()

    @test_throws ErrorException @jit error_not_within_autodiff()
    @test (@jit fwd_within_autodiff(Forward, Const)) == ()
end

function gw(z)
    return Enzyme.gradient(Forward, sum, z; chunk=Val(1))
end

@testset "Forward Gradient" begin
    x = Reactant.to_rarray(3.1 * ones(2, 2))
    res = @jit gw(x)
    # TODO we should probably override https://github.com/EnzymeAD/Enzyme.jl/blob/5e6a82dd08e74666822b9d7b2b46c36b075668ca/src/Enzyme.jl#L2132
    # to make sure this gets merged as a tracedrarray
    @test res isa Tuple{<:Enzyme.TupleArray{<:ConcreteRNumber{Float64}}}
    @test size(res[1]) == (2, 2)
    @test res[1] ≈ ones(2, 2)
end

f_sincos(x) = map(sin, x) + map(cos, reverse(x))
function f_sincos_jac(x)
    return [
        cos(x[i]) * (i == j ? 1 : 0) -
        sin(x[end - i + 1]) * (i == (length(x) - j + 1) ? 1 : 0) for i in 1:length(x),
        j in 1:length(x)
    ]
end

@testset "Forward Jacobian" begin
    jac(x) = only(Enzyme.jacobian(Enzyme.Forward, f_sincos, x))
    x_r = Reactant.to_rarray(rand(10))

    j_gt = Reactant.@allowscalar f_sincos_jac(x_r)
    j_reactant = Reactant.@jit jac(x_r)

    @test j_reactant ≈ j_gt
end

# output shape and rank both differ from the input's, so that a transposed or
# mis-stacked jacobian cannot accidentally still line up
f_rect(x) = map(sin, x) * [1.0, 2.0, 3.0]
function f_rect_jac(x)
    return [(i == a) * cos(x[a, b]) * [1.0, 2.0, 3.0][b] for i in 1:2, a in 1:2, b in 1:3]
end

@testset "Forward Jacobian (outshape != inshape)" begin
    jac(x) = only(Enzyme.jacobian(Enzyme.Forward, f_rect, x))
    x_r = Reactant.to_rarray(rand(2, 3))

    j_gt = Reactant.@allowscalar f_rect_jac(x_r)
    j_reactant = Reactant.@jit jac(x_r)

    @test size(j_reactant) == (2, 2, 3)
    @test j_reactant ≈ j_gt
end

mutable struct StateReturn
    st::Any
end

mutable struct StateReturn1
    st1::Any
    st2::Any
end

function cached_return(x, stret::StateReturn)
    loss = sum(x)
    stret.st = x .+ 1
    return loss
end

function cached_return(x, stret::StateReturn1)
    loss = sum(x)
    tmp = x .+ 1
    stret.st1 = tmp
    stret.st2 = tmp
    return loss
end

@testset "Cached Return: Issue #416" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 10)
    x_ra = Reactant.to_rarray(x)

    stret = StateReturn(nothing)
    ret = @jit Enzyme.gradient(Reverse, cached_return, x_ra, Const(stret))

    @test @allowscalar all(isone, ret[1])
    @test stret.st isa ConcreteRArray
    @test stret.st ≈ x .+ 1

    stret = StateReturn1(nothing, nothing)
    ret = @jit Enzyme.gradient(Reverse, cached_return, x_ra, Const(stret))

    @test @allowscalar all(isone, ret[1])
    @test stret.st1 isa ConcreteRArray
    @test stret.st1 ≈ x .+ 1
    @test stret.st2 isa ConcreteRArray
    @test stret.st2 ≈ x .+ 1
    @test stret.st1 === stret.st2
end

@testset "Nested AD" begin
    x = ConcreteRNumber(3.1)
    f(x) = x * x * x * x
    df(x) = Enzyme.gradient(Reverse, f, x)[1]
    res1 = @jit df(x)
    @test res1 ≈ 4 * 3.1^3
    ddf(x) = Enzyme.gradient(Reverse, df, x)[1]
    res2 = @jit ddf(x)
    @test res2 ≈ 4 * 3 * 3.1^2
end

@testset "Seed initialization of Complex arrays on matmul: Issue #593" begin
    df(x, y) = Enzyme.gradient(ReverseWithPrimal, *, x, y)
    @test begin
        a = ones(ComplexF64, 2, 2)
        b = 2.0 * ones(ComplexF64, 2, 2)
        a_re = Reactant.to_rarray(a)
        b_re = Reactant.to_rarray(b)
        res = @jit df(a_re, b_re) # before, this segfaulted
        (res.val ≈ 4ones(2, 2)) &&
            (res.derivs[1] ≈ 4ones(2, 2)) &&
            (res.derivs[2] ≈ 2ones(2, 2))
    end skip = RunningOnTPU
end

@testset "onehot" begin
    x = Reactant.to_rarray(ones(3, 4))
    hlo = @code_hlo compile_options = CompileOptions(; max_constant_threshold=0) Enzyme.onehot(
        x
    )
    @test @filecheck begin
        @check "%cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>"
        @check "%cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<12x12xf64>"
        @check "%cst_1 = stablehlo.constant dense<1.000000e+00> : tensor<12xf64>"
        @check "%0 = stablehlo.iota dim = 0 : tensor<12x2xi64>"
        @check "%1 = \"stablehlo.scatter\"(%cst_0, %0, %cst_1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, unique_indices = true}> ({"
        @check "^bb0(%arg1: tensor<f64>, %arg2: tensor<f64>):"
        @check "stablehlo.return %cst : tensor<f64>"
        @check "}) : (tensor<12x12xf64>, tensor<12x2xi64>, tensor<12xf64>) -> tensor<12x12xf64>"
        @check_not "stablehlo.constant"
        hlo
    end
end

fn(x) = sum(abs2, x)
vector_forward_ad(x) = Enzyme.autodiff(Forward, fn, BatchDuplicated(x, Enzyme.onehot(x)))
function vector_forward_ad2(x, dx)
    return Enzyme.autodiff(Forward, fn, StackedBatchDuplicated(x, dx))
end

@testset "Vector Mode AD" begin
    x = reshape(collect(Float32, 1:6), 3, 2)
    x_ra = Reactant.to_rarray(x)
    res = @jit vector_forward_ad(x_ra)

    @test x_ra ≈ x # See https://github.com/EnzymeAD/Reactant.jl/issues/1733
    @test res[1][1] ≈ 2
    @test res[1][2] ≈ 4
    @test res[1][3] ≈ 6
    @test res[1][4] ≈ 8
    @test res[1][5] ≈ 10
    @test res[1][6] ≈ 12

    oh = Enzyme.onehot(x)
    oh_stacked = stack(oh)
    oh_ra = Reactant.to_rarray(oh_stacked)
    res2 = @jit vector_forward_ad2(x_ra, oh_ra)

    @test res2[1][1] ≈ 2
    @test res2[1][2] ≈ 4
    @test res2[1][3] ≈ 6
    @test res2[1][4] ≈ 8
    @test res2[1][5] ≈ 10
    @test res2[1][6] ≈ 12
end

function fn2!(y, x)
    copyto!(y, x .^ 2)
    return nothing
end

@testset "Vector Mode AD (Reverse)" begin
    x = [2.0, 3.0]
    x_ra = Reactant.to_rarray(x)
    y = [0.0, 0.0]
    y_ra = Reactant.to_rarray(y)

    dx1 = zeros(2)
    dx2 = zeros(2)
    dx3 = zeros(2)
    dx4 = zeros(2)
    dx1_ra = Reactant.to_rarray(dx1)
    dx2_ra = Reactant.to_rarray(dx2)
    dx3_ra = Reactant.to_rarray(dx3)
    dx4_ra = Reactant.to_rarray(dx4)

    dy1 = ones(2) .* 1
    dy2 = ones(2) .* 2
    dy3 = ones(2) .* 3
    dy4 = ones(2) .* 4
    dy1_ra = Reactant.to_rarray(dy1)
    dy2_ra = Reactant.to_rarray(dy2)
    dy3_ra = Reactant.to_rarray(dy3)
    dy4_ra = Reactant.to_rarray(dy4)

    @jit autodiff(
        Reverse,
        fn2!,
        BatchDuplicated(y_ra, (dy1_ra, dy2_ra, dy3_ra, dy4_ra)),
        BatchDuplicated(x_ra, (dx1_ra, dx2_ra, dx3_ra, dx4_ra)),
    )

    @test y_ra ≈ x .^ 2
    @test dx1_ra ≈ 2 .* x .* dy1
    @test dx2_ra ≈ 2 .* x .* dy2
    @test dx3_ra ≈ 2 .* x .* dy3
    @test dx4_ra ≈ 2 .* x .* dy4
end

@testset "make_zero!" begin
    x = Reactant.to_rarray([3.1])
    @jit Enzyme.make_zero!(x)

    @test @allowscalar x[1] ≈ 0.0
end

function simple_forward(x, st)
    rng = copy(st.rng)
    y = similar(x)
    rand!(rng, y)
    return x .+ y, (; rng)
end

function gradient_fn(x, st)
    stₙ = Ref{Any}(nothing)
    function lfn(x, st_old)
        y, st_new = simple_forward(x, st_old)
        stₙ[] = st_new
        return sum(abs2, y)
    end
    return Enzyme.gradient(Reverse, lfn, x, Const(st)), stₙ[]
end

@testset "seed" begin
    x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 2, 2))
    st = (; rng=Reactant.ReactantRNG())

    @test begin
        hlo = @code_hlo gradient_fn(x, st)
        @filecheck begin
            @check "stablehlo.rng_bit_generator"
            repr(hlo)
        end
    end
end

function divinf(x)
    return min(1.0, 1 / x)
end

function grad_divinf(x)
    return Enzyme.gradient(Reverse, divinf, x)
end

function grad_divinf_sz(x)
    return Enzyme.gradient(Enzyme.set_strong_zero(Reverse), divinf, x)
end

@testset "Strong zero" begin
    x = ConcreteRNumber(0.0)
    @test isnan((@jit grad_divinf(x))[1])
    @test iszero((@jit grad_divinf_sz(x))[1])
end

function simple_grad_without_ignore(x::AbstractArray{T}) where {T}
    return (sum(x; dims=1), x .- 1, (x, x .+ 2)), sum(abs2, x)
end

function simple_grad_with_ignore(x::AbstractArray{T}) where {T}
    return Enzyme.ignore_derivatives(sum(x; dims=1), x .- 1, (x, x .+ 2)), sum(abs2, x)
end

function zero_grad(x)
    return Enzyme.ignore_derivatives(sum(x))
end

function zero_grad2(x)
    return Enzyme.ignore_derivatives(sum(x), x)
end

@testset "ignore_derivatives" begin
    x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 4, 4))

    res1 = @jit Enzyme.gradient(Reverse, simple_grad_without_ignore, x)
    @test res1[1] ≈ (2 .* Array(x) .+ 4)

    res2 = @jit Enzyme.gradient(Reverse, simple_grad_with_ignore, x)
    @test res2[1] ≈ (2 .* Array(x))

    ∂x, result = @jit Enzyme.gradient(ReverseWithPrimal, zero_grad, x)
    @test result isa ConcreteRNumber{Float32}
    @test ∂x[1] ≈ zeros(Float32, 4, 4)

    ∂x2, result2 = @jit Enzyme.gradient(ReverseWithPrimal, zero_grad2, x)
    @test result2 isa Tuple{<:ConcreteRNumber{Float32},<:ConcreteRArray{Float32,2}}
    @test ∂x2[1] ≈ zeros(Float32, 4, 4)
end

cubic(x) = x .^ 3

function vjp_cubic(x, lambdas)
    vjps = similar(lambdas)
    for i in 1:size(lambdas, 2)
        lambda = lambdas[:, i]
        eval_jac_T_v(x) = sum(cubic(x) .* lambda)
        vjps[:, i] .= Enzyme.gradient(Reverse, Const(eval_jac_T_v), x)[1]
    end
    return vjps
end

function jvp_vjp_cubic(v, x, lambdas)
    vjp_cubic_inline(x) = vjp_cubic(x, lambdas)
    return Enzyme.autodiff(Forward, Const(vjp_cubic_inline), Duplicated(x, v))[1]
end

@testset "Nested Forward over Reverse AD" begin
    x = ones(3)
    x_r = Reactant.to_rarray(x)
    v = ones(3)
    v_r = Reactant.to_rarray(x)
    lambdas = ones(3, 2)
    lambdas_r = Reactant.to_rarray(lambdas)

    @test @jit(jvp_vjp_cubic(v_r, x_r, lambdas_r)) ≈ fill(6, (3, 2))
end

@testset "Finite Difference Gradient" begin
    x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float16, 2, 2))
    res = @jit Reactant.TestUtils.finite_difference_gradient(sum, x)
    @test res isa Reactant.ConcreteRArray{Float16,2}
end

function fdiff_multiple_args(f, nt, x)
    return sum(abs2, f(nt.y .+ x .- nt.x))
end

struct WrapperFunc{T}
    x::T
end

(f::WrapperFunc)(x) = x .^ 3 .+ f.x

@testset "Finite Difference Gradient (non vector inputs)" begin
    nt = (;
        x=Reactant.TestUtils.construct_test_array(Float64, 3, 4),
        y=Reactant.TestUtils.construct_test_array(Float64, 3, 4),
    )
    fn = WrapperFunc(Reactant.TestUtils.construct_test_array(Float64, 3, 4))
    x = Reactant.TestUtils.construct_test_array(Float64, 3, 4)

    nt_ra = Reactant.to_rarray(nt)
    fn_ra = Reactant.to_rarray(fn)
    x_ra = Reactant.to_rarray(x)

    results_fd = @jit Reactant.TestUtils.finite_difference_gradient(
        fdiff_multiple_args, fn_ra, nt_ra, x_ra
    )
    @test results_fd isa typeof((fn_ra, nt_ra, x_ra))

    results_enz = @jit Enzyme.gradient(Reverse, fdiff_multiple_args, fn_ra, nt_ra, x_ra)

    @test results_fd[1].x ≈ results_enz[1].x
    @test results_fd[2].x ≈ results_enz[2].x
    @test results_fd[2].y ≈ results_enz[2].y
    @test results_fd[3] ≈ results_enz[3]
end

@testset "Correct return tuple" begin
    # issue 1875
    x = ones(2)
    xr = Reactant.to_rarray(x)
    res = autodiff(Reverse, sum, Duplicated(x, zero(x)))
    res_reactant = @jit autodiff(Reverse, sum, Duplicated(xr, zero(xr)))
    @test length(res) == length(res_reactant)
end

function test_fn(x, nt)
    return sum(abs2, x .+ nt.y .- nt.x)
end

@testset "Finite Differences" begin
    x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 2, 2))
    nt = (;
        x=Reactant.to_rarray(ones(Int64, 2, 2)),
        y=Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 2, 2)),
    )

    @testset "Integer Inputs to Finite Differences" begin
        res = @jit Reactant.TestUtils.finite_difference_gradient(test_fn, x, nt)
        @test res isa typeof((x, nt))
        @test all(iszero, Array(res[2].x))
    end

    @testset "Skip Constant Inputs" begin
        res = @jit Reactant.TestUtils.finite_difference_gradient(
            test_fn, x, Enzyme.Const(nt)
        )
        @test res isa typeof((x, nt))
        @test all(iszero, Array(res[2].x))
        @test all(iszero, Array(res[2].y))
    end
end

function _fn_with_func(f::F, x, w) where {F}
    return sum(abs2, w * f(x))
end

function _grad_fn_with_func(f::F, x, w) where {F}
    dx = Enzyme.make_zero(x)
    dw = Enzyme.make_zero(w)
    Enzyme.autodiff(
        ReverseWithPrimal,
        Const(_fn_with_func),
        Const(f),
        Duplicated(x, dx),
        Duplicated(w, dw),
    )
    return dx, dw
end

_f_with_colon(x) = x .- mean(x; dims=:)
_f_with_range(x) = x .- mean(x; dims=1:2)

@testset "Gradients with mean function (dims variants)" begin
    x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 3, 2))
    w = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 1, 3))

    dx1, dw1 = @jit _grad_fn_with_func(_f_with_range, x, w)
    dx2, dw2 = @jit _grad_fn_with_func(_f_with_colon, x, w)

    @testset "autodiff with dims=1:2 (range)" begin
        @test dx1 isa ConcreteRArray{Float32,2}
        @test dw1 isa ConcreteRArray{Float32,2}
        @test size(dx1) == (3, 2)
        @test size(dw1) == (1, 3)
    end

    @testset "autodiff with dims=: (Colon)" begin
        @test dx2 isa ConcreteRArray{Float32,2}
        @test dw2 isa ConcreteRArray{Float32,2}
        @test size(dx2) == (3, 2)
        @test size(dw2) == (1, 3)
    end

    @testset "value equality" begin
        @test dx1 ≈ dx2
        @test dw1 ≈ dw2
    end

    @testset "Enzyme.gradient with dims=: (Colon)" begin
        res = @jit Enzyme.gradient(
            ReverseWithPrimal, _fn_with_func, Const(_f_with_colon), x, w
        )
        @test res.val isa ConcreteRNumber{Float32}
        @test res.derivs[2] isa ConcreteRArray{Float32,2}
        @test res.derivs[3] isa ConcreteRArray{Float32,2}
        @test size(res.derivs[2]) == (3, 2)
        @test size(res.derivs[3]) == (1, 3)

        @test res.derivs[2] ≈ dx2
        @test res.derivs[3] ≈ dw2
    end

    @testset "Enzyme.gradient with dims=1:2 (range)" begin
        res = @jit Enzyme.gradient(
            ReverseWithPrimal, _fn_with_func, Const(_f_with_range), x, w
        )
        @test res.val isa ConcreteRNumber{Float32}
        @test res.derivs[2] isa ConcreteRArray{Float32,2}
        @test res.derivs[3] isa ConcreteRArray{Float32,2}
        @test size(res.derivs[2]) == (3, 2)
        @test size(res.derivs[3]) == (1, 3)

        @test res.derivs[2] ≈ dx1
        @test res.derivs[3] ≈ dw1
    end

    @testset "infer_activity" begin
        @testset "ReverseWithPrimal with Colon dims" begin
            activity = Reactant.infer_activity(
                ReverseWithPrimal,
                Const(_fn_with_func),
                Const(_f_with_colon),
                Duplicated(x, x),
                Duplicated(w, w),
            )
            @test activity <: Duplicated
        end

        @testset "ReverseWithPrimal with range dims" begin
            activity = Reactant.infer_activity(
                ReverseWithPrimal,
                Const(_fn_with_func),
                Const(_f_with_range),
                Duplicated(x, x),
                Duplicated(w, w),
            )
            @test activity <: Duplicated
        end
    end
end

@testset "Forward mode AD with multi-dimensional dims" begin
    _f_multidim_sum(x) = sum(abs2, x; dims=(2, 3))

    x4d = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 3, 4, 5, 6))
    bx4d = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 3, 4, 5, 6))

    res = @jit Enzyme.autodiff(Forward, _f_multidim_sum, Duplicated(x4d, bx4d))
    @test res[1] isa ConcreteRArray{Float32}
    @test size(res[1]) == (3, 1, 1, 6)

    @test 2 .* _f_multidim_sum(Array(bx4d)) ≈ Array(res[1]) atol = 1e-5 rtol = 1e-5

    @testset "infer_activity" begin
        activity = Reactant.infer_activity(
            Forward, Const(_f_multidim_sum), Duplicated(x4d, bx4d)
        )
        @test activity <: Duplicated
    end
end

function f_ret_buf!(dx, x)
    copyto!(dx, x)
    return dx
end

function seeded_reverse(dx, x, λ)
    du = zero(x)
    Enzyme.autodiff(
        Reverse, Const(f_ret_buf!), Const, Duplicated(dx, copy(λ)), Duplicated(x, du)
    )
    return du
end

@testset "Seeded reverse-mode AD" begin
    dx = zeros(Float32, 2)
    x = Float32[3.0, 7.0]
    λ = ones(Float32, 2)
    r_dx = Reactant.ConcreteRArray(dx)
    r_x = Reactant.ConcreteRArray(x)
    r_λ = Reactant.ConcreteRArray(λ)

    res = seeded_reverse(dx, x, λ)
    r_res = @jit seeded_reverse(r_dx, r_x, r_λ)

    @test res ≈ convert(Array, r_res)
end

mutable struct TwoArgStruct{A,B}
    clock::A
    velocities::B
end

function two_arg_fn(model)
    model.clock = 0
    return nothing
end

function differentiate_two_arg_fn(model)
    dmodel = Enzyme.make_zero(model)
    dedν = autodiff(
        set_strong_zero(Enzyme.ReverseWithPrimal),
        two_arg_fn,
        Active,
        Duplicated(model, dmodel),
    )
    return dedν
end

@testset "Two Arg Struct" begin
    model = TwoArgStruct(ConcreteRNumber(0), Reactant.to_rarray(ones(Float32, 3)))
    @jit differentiate_two_arg_fn(model)
end

forward_to!(y, x, f) = (copyto!(y, f(x)); nothing)

function jvp_constarg(fwd, x0, v, yproto)
    y = zero(yproto)
    dy = zero(yproto)
    Enzyme.autodiff(
        Enzyme.Forward,
        forward_to!,
        Enzyme.Const,
        Enzyme.Duplicated(y, dy),
        Enzyme.Duplicated(x0, v),
        Enzyme.Const(fwd),
    )
    return dy
end

fwd_nocap(x) = complex.(x .* 2.0, x .* 3.0)

@testset "Forward Mode with complex output and mutated Duplicated args" begin
    N = 64
    x0 = Reactant.to_rarray(randn(N))
    v = Reactant.to_rarray(ones(N))
    yc = @jit fwd_nocap(x0)
    dy = @jit jvp_constarg(fwd_nocap, x0, v, yc)
    @test dy isa ConcreteRArray{ComplexF64,1}
    @test dy ≈ complex.(v .* 2.0, v .* 3.0)
end

# https://github.com/EnzymeAD/Reactant.jl/issues/3217
batch_extract_rhs(u) = vcat(u .* u, sin.(u) .* sum(u))

function batch_extract_fwd(u, seeds)
    return Enzyme.autodiff(
        Forward, Const(batch_extract_rhs), BatchDuplicated, BatchDuplicated(u, seeds)
    )
end

function batch_extract_fwd_serial(u, seed)
    return only(
        Enzyme.autodiff(Forward, Const(batch_extract_rhs), Duplicated, Duplicated(u, seed))
    )
end

@testset "Batched forward mode lowers enzyme.extract (#3217)" begin
    N, NS = 12, 4
    u = Reactant.to_rarray(collect(1.0:N))
    seeds = ntuple(s -> Reactant.to_rarray(Float64[i == s ? 1 : 0 for i in 1:N]), NS)

    batched = @jit batch_extract_fwd(u, seeds)

    for s in 1:NS
        serial = @jit batch_extract_fwd_serial(u, seeds[s])
        @test Array(batched[1][s]) ≈ Array(serial)
    end
end

function batch_fwd(umat, seedmat)
    NS = size(umat, 1)
    @assert size(seedmat, 1) == NS
    return only(
        Reactant.Ops.batch([umat, seedmat], [NS]) do uu, vv
            only(
                Enzyme.autodiff(
                    Forward, Const(batch_extract_rhs), Duplicated, Duplicated(uu, vv)
                ),
            )
        end,
    )
end

@testset "Forward mode inside Ops.batch" begin
    N = 10
    u = reshape(collect(1.0:(N^2)), N, N)
    seeds = Float64[i == j ? 1 : 0 for i in 1:N, j in 1:N]
    u_ra = Reactant.to_rarray(u)
    seeds_ra = Reactant.to_rarray(seeds)

    res = @jit batch_fwd(u_ra, seeds_ra)

    expected = stack(
        only(
            Enzyme.autodiff(
                Forward,
                Const(batch_extract_rhs),
                Duplicated,
                Duplicated(u[i, :], seeds[i, :]),
            ),
        ) for i in 1:N;
        dims=1,
    )

    @test size(res) == (N, 2N)
    @test Array(res) ≈ expected

    @test Array(u_ra) ≈ u
    @test Array(seeds_ra) ≈ seeds
end

# https://github.com/EnzymeAD/Reactant.jl/issues/3589
struct IntShadowColumn{F,I}
    x::F
    idx::I
    table::F
    y::F
end

function int_shadow_loss(c)
    c.idx .= unsafe_trunc.(Int32, clamp.(c.x, 1, 3.999))
    c.y .= c.table[c.idx] .* c.x .^ 2
    return sum(c.y)
end

function int_shadow_gradient!(c, dc)
    Enzyme.autodiff(Reverse, int_shadow_loss, Active, Duplicated(c, dc))
    return nothing
end

function int_shadow_fwd!(c, dc)
    Enzyme.autodiff(Forward, int_shadow_loss, Duplicated(c, dc))
    return nothing
end

struct IntShadowPair{A,B}
    a::A
    b::B
end

function int_shadow_mixed_return(x)
    return IntShadowPair(x .^ 2, unsafe_trunc.(Int32, x))
end

function int_shadow_fwd_mixed_return(x, dx)
    return Enzyme.autodiff(Forward, int_shadow_mixed_return, Duplicated, Duplicated(x, dx))
end

@testset "Integer tensors are never differentiable" begin
    N = 8
    x = collect(range(1.2, 3.7; length=N))
    table = [10.0, 20.0, 30.0, 40.0]
    exact_idx = unsafe_trunc.(Int32, clamp.(x, 1, 3.999))
    exact = [2 * table[i] * xi for (i, xi) in zip(exact_idx, x)]

    column(i) = IntShadowColumn(
        Reactant.to_rarray(x),
        Reactant.to_rarray(fill(Int32(i), N)),
        Reactant.to_rarray(table),
        Reactant.to_rarray(zeros(N)),
    )

    @testset "reverse mode" begin
        hlo = repr(
            @code_hlo optimize = false int_shadow_gradient!(
                column(4), Enzyme.make_zero(column(4))
            )
        )
        # the Int32 index buffer (2nd field) is never a differentiable argument / result
        @test occursin(
            "activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>, " *
            "#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>]",
            hlo,
        )
        @test occursin(
            "ret_activity = [#enzyme.activity<enzyme_activenoneed>, " *
            "#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>, " *
            "#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>]",
            hlo,
        )

        compiled = @compile int_shadow_gradient!(column(4), Enzyme.make_zero(column(4)))
        # The gradient must not depend on the contents of the integer "shadow"
        for shadow_idx in (0, 1, 4)
            c = column(4)
            dc = Enzyme.make_zero(column(shadow_idx))
            compiled(c, dc)
            @test Array(dc.x) ≈ exact
            @test Array(c.idx) == exact_idx
            @test all(Array(dc.idx) .== Int32(shadow_idx))
        end
    end

    @testset "forward mode" begin
        c = column(4)
        dc = Enzyme.make_zero(column(7))
        dc.x .= 1.0
        @jit int_shadow_fwd!(c, dc)
        @test Array(dc.y) ≈ exact
        @test Array(c.idx) == exact_idx
        @test all(Array(dc.idx) .== Int32(7))
    end

    @testset "forward mode mixed return" begin
        xr = Reactant.to_rarray([1.5, 2.5])
        dxr = Reactant.to_rarray([1.0, 1.0])
        res = @jit int_shadow_fwd_mixed_return(xr, dxr)
        @test Array(only(res).a) ≈ [3.0, 5.0]
        @test Array(only(res).b) == Int32[1, 2]
    end
end

co_vec_3296(θ, p) = sin.(θ) .* θ[2] .+ p
jac_vec_3296(θ, p) = Enzyme.jacobian(Forward, Const(co_vec_3296), θ, p)

@testset "width-1 BatchDuplicated in Enzyme.jacobian (#3296)" begin
    θ_host = [0.3, -0.7]
    p_host = [0.5]
    θ = Reactant.to_rarray(θ_host)
    p = Reactant.to_rarray(p_host)
    j1, j2 = @allowscalar @jit jac_vec_3296(θ, p)
    j1_ref, j2_ref = Enzyme.jacobian(Forward, Const(co_vec_3296), θ_host, p_host)
    @test Array(j1) ≈ j1_ref
    @test Array(j2) ≈ j2_ref
end

function active_plus_primal(x)
    ((dx,),) = Enzyme.autodiff(Reverse, abs2, Active, Active(x))
    return dx + x
end

f_two(a, b) = a * b^2

function two_active_same_val(x)
    ((dx1, dx2),) = Enzyme.autodiff(Reverse, f_two, Active, Active(x), Active(x))
    return dx1, dx2, x
end

function active_and_const_same_val(x)
    ((dx1, dx2),) = Enzyme.autodiff(Reverse, f_two, Active, Active(x), Const(x))
    return dx1, dx2, x
end

struct ActivePair3599{T}
    a::T
    b::T
end

f_pair_3599(p::ActivePair3599) = p.a^2 + 3 * p.b

function fwd_aliased_scalar_return(x)
    y = sin(x)
    return (y, y)
end

@testset "Reverse-mode Active traced scalar arguments: Issue #3599" begin
    res_real = @jit Enzyme.autodiff(Reverse, abs2, Active(Reactant.ConcreteRNumber(3.0)))
    @test res_real isa Tuple{Tuple{<:ConcreteRNumber{Float64}}}
    @test only(only(res_real)) ≈ 6.0

    res_primal = @jit Enzyme.autodiff(
        ReverseWithPrimal, abs2, Active(Reactant.ConcreteRNumber(3.0))
    )
    @test only(res_primal[1]) ≈ 6.0
    @test res_primal[2] ≈ 9.0

    res_id_primal = @jit Enzyme.autodiff(
        ReverseWithPrimal, identity, Active, Active(Reactant.ConcreteRNumber(3.0))
    )
    @test only(res_id_primal[1]) ≈ 1.0
    @test res_id_primal[2] ≈ 3.0

    z = 1.0 + 1.0im
    res_complex = @jit Enzyme.autodiff(
        Reverse, imag ∘ exp, Active(Reactant.ConcreteRNumber(z))
    )
    expected_complex = only(only(Enzyme.autodiff(Reverse, imag ∘ exp, Active(z))))
    @test only(only(res_complex)) ≈ expected_complex

    # Ensure set_act! does not overwrite the caller's primal input x with the gradient dx
    res_keep_primal = @jit active_plus_primal(Reactant.ConcreteRNumber(3.0))
    @test res_keep_primal ≈ 9.0

    # Two Active arguments referencing the same value Active(x), Active(x)
    x_same = Reactant.ConcreteRNumber(3.0)
    res_two_same = @jit two_active_same_val(x_same)
    @test res_two_same[1] ≈ 9.0
    @test res_two_same[2] ≈ 18.0
    @test res_two_same[3] ≈ 3.0

    res_two_same_direct = @jit Enzyme.autodiff(
        Reverse, f_two, Active, Active(x_same), Active(x_same)
    )
    @test res_two_same_direct[1][1] ≈ 9.0
    @test res_two_same_direct[1][2] ≈ 18.0

    res_active_const = @jit active_and_const_same_val(x_same)
    @test res_active_const[1] ≈ 9.0
    @test res_active_const[2] === nothing
    @test res_active_const[3] ≈ 3.0

    f_tup(t) = t[1]^2 + 3 * t[2]
    res_tup = @jit Enzyme.autodiff(
        Reverse,
        f_tup,
        Active((Reactant.ConcreteRNumber(4.0), Reactant.ConcreteRNumber(5.0))),
    )
    @test only(only(res_tup))[1] ≈ 8.0
    @test only(only(res_tup))[2] ≈ 3.0

    res_tup_same = @jit Enzyme.autodiff(Reverse, f_tup, Active((x_same, x_same)))
    @test only(only(res_tup_same))[1] ≈ 6.0
    @test only(only(res_tup_same))[2] ≈ 3.0

    res_struct_same = @jit Enzyme.autodiff(
        Reverse, f_pair_3599, Active(ActivePair3599(x_same, x_same))
    )
    @test only(only(res_struct_same)).a ≈ 6.0
    @test only(only(res_struct_same)).b ≈ 3.0

    # Ensure Base.deepcopy_internal on TracedRNumber preserves aliasing via stackdict
    res_fwd_alias = @jit Enzyme.autodiff(
        Forward,
        fwd_aliased_scalar_return,
        Duplicated(Reactant.ConcreteRNumber(0.7), Reactant.ConcreteRNumber(1.0)),
    )
    @test only(res_fwd_alias)[1] ≈ cos(0.7)
    @test only(res_fwd_alias)[2] ≈ cos(0.7)
end
