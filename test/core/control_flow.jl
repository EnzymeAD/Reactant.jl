using Reactant, Test, FileCheck
using LinearAlgebra
using Reactant.ReactantCore
using Reactant: MLIR
using Reactant: Periodic, Binomial, Online
using Enzyme

function condition1(x)
    y = sum(x)
    @trace if y > 0
        z = y + 1
    else
        z = y - 1
    end
    return z
end

@testset "condition1" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    @test @jit(condition1(x_ra)) ≈ condition1(x)

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    @test @jit(condition1(x_ra)) ≈ condition1(x)
end

function condition1_missing_var(x)
    y = sum(x)
    @trace if y > 0
        z = y + 1
        p = -1
    else
        z = y - 1
    end
    return z
end

@testset "condition1_missing_var" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    @test @jit(condition1_missing_var(x_ra)) ≈ condition1_missing_var(x)

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    @test @jit(condition1_missing_var(x_ra)) ≈ condition1_missing_var(x)
end

@testset "return not supported" begin
    @test_throws LoadError @eval @trace if x > 0
        return 1
    end
end

function condition2_nested_if(x, y)
    x_sum = sum(x)
    @trace if x_sum > 0
        y_sum = sum(y)
        @trace if y_sum > 0
            z = x_sum + y_sum
        else
            z = x_sum - y_sum
        end
    else
        y_sum = sum(y)
        z = x_sum - y_sum
    end
    return z
end

function condition2_if_else_if(x, y)
    x_sum = sum(x)
    y_sum = sum(y)
    @trace if x_sum > 0 && y_sum > 0
        z = x_sum + y_sum
    elseif x_sum > 0
        z = x_sum - y_sum
    else
        z = y_sum - x_sum
    end
    return z
end

@testset "condition2: multiple conditions" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @test @jit(condition2_nested_if(x_ra, y_ra)) ≈ condition2_nested_if(x, y)
    @test @jit(condition2_if_else_if(x_ra, y_ra)) ≈ condition2_if_else_if(x, y)

    y = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y_ra = Reactant.to_rarray(y)

    @test @jit(condition2_nested_if(x_ra, y_ra)) ≈ condition2_nested_if(x, y)
    @test @jit(condition2_if_else_if(x_ra, y_ra)) ≈ condition2_if_else_if(x, y)

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    # x and y hold the same values here and both sums are negative, so both
    # functions return the difference of the two sums and the reference is
    # exactly 0.0. isapprox defaults to atol = 0, so the test only holds while
    # the two reductions are computed bit for bit alike; a one ulp difference
    # between them (1.8e-15 was seen on the A100 IFRT run) is enough to fail it.
    @test @jit(condition2_nested_if(x_ra, y_ra)) ≈ condition2_nested_if(x, y) atol = 1e-10
    @test @jit(condition2_if_else_if(x_ra, y_ra)) ≈ condition2_if_else_if(x, y) atol = 1e-10
end

function condition3_mixed_conditions(x, y)
    x_sum = sum(x)
    y_sum = sum(y)
    @trace if x_sum > 0 && y_sum > 0
        z = x_sum + y_sum
    else
        z = -(x_sum + y_sum)
    end
    return z
end

@testset "condition3: mixed conditions" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @test @jit(condition3_mixed_conditions(x_ra, y_ra)) ≈ condition3_mixed_conditions(x, y)

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @test @jit(condition3_mixed_conditions(x_ra, y_ra)) ≈ condition3_mixed_conditions(x, y)

    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)
    @test @jit(condition3_mixed_conditions(x_ra, y_ra)) ≈ condition3_mixed_conditions(x, y)

    y = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    z = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y_ra = Reactant.to_rarray(y)
    z_ra = Reactant.to_rarray(z)
    @test @jit(condition3_mixed_conditions(x_ra, y_ra)) ≈ condition3_mixed_conditions(x, y)
end

function condition4_mixed_conditions(x, y)
    x_sum = sum(x)
    y_sum = sum(y)
    @trace if x_sum > 0 || y_sum > 0 && !(y_sum > 0)
        z = x_sum + y_sum
        p = 1
    else
        z = -(x_sum + y_sum)
        p = -1
    end
    return z
end

@testset "condition4: mixed conditions" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @test @jit(condition4_mixed_conditions(x_ra, y_ra)) ≈ condition4_mixed_conditions(x, y)

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @test @jit(condition4_mixed_conditions(x_ra, y_ra)) ≈ condition4_mixed_conditions(x, y)

    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)
    @test @jit(condition4_mixed_conditions(x_ra, y_ra)) ≈ condition4_mixed_conditions(x, y)

    y = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    z = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y_ra = Reactant.to_rarray(y)
    z_ra = Reactant.to_rarray(z)
    @test @jit(condition4_mixed_conditions(x_ra, y_ra)) ≈ condition4_mixed_conditions(x, y)
end

function condition5_multiple_returns(x, y)
    x_sum = sum(x)
    y_sum = sum(y)
    @trace if x_sum > 0
        z = x_sum + y_sum
        p = 1
    else
        z = -(x_sum + y_sum)
        p = -1
    end
    return z, p
end

@testset "condition5: multiple returns" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    res_ra = @jit(condition5_multiple_returns(x_ra, y_ra))
    res = condition5_multiple_returns(x, y)
    @test res_ra[1] ≈ res[1]
    @test res_ra[2] ≈ res[2]
end

function condition6_bareif_relu(x)
    @trace if x < 0
        x = 0.0
    end
    return x
end

@testset "condition6: bareif relu" begin
    x = 2.0
    x_ra = Reactant.to_rarray(x; track_numbers=Number)

    res_ra = @jit(condition6_bareif_relu(x_ra))
    res = condition6_bareif_relu(x)
    @test res_ra ≈ res

    x = -2.0
    x_ra = Reactant.to_rarray(x; track_numbers=Number)

    res_ra = @jit(condition6_bareif_relu(x_ra))
    res = condition6_bareif_relu(x)
    @test res_ra ≈ res
end

function condition7_bare_elseif(x)
    @trace if x > 0
        x = x + 1
    elseif x < 0
        x = x - 1
    elseif x == 0
        x = x
    end
    return x
end

@testset "condition7: bare elseif" begin
    x = 2.0
    x_ra = Reactant.to_rarray(x; track_numbers=Number)

    res_ra = @jit(condition7_bare_elseif(x_ra))
    res = condition7_bare_elseif(x)
    @test res_ra ≈ res

    x = -2.0
    x_ra = Reactant.to_rarray(x; track_numbers=Number)

    res_ra = @jit(condition7_bare_elseif(x_ra))
    res = condition7_bare_elseif(x)
    @test res_ra ≈ res

    x = 0.0
    x_ra = Reactant.to_rarray(x; track_numbers=Number)

    res_ra = @jit(condition7_bare_elseif(x_ra))
    res = condition7_bare_elseif(x)
    @test res_ra ≈ res
end

function condition8_return_if(x)
    @trace (y, z) = if sum(x) > 0
        -1, 2.0
    elseif sum(x) < 0
        1, -2.0
    else
        0, 0.0
    end
    return y, z
end

@testset "condition8: return if" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit(condition8_return_if(x_ra))
    res = condition8_return_if(x)
    @test res_ra[1] ≈ res[1]
    @test res_ra[2] ≈ res[2]

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit(condition8_return_if(x_ra))
    res = condition8_return_if(x)
    @test res_ra[1] ≈ res[1]
    @test res_ra[2] ≈ res[2]

    x = zeros(2, 10)
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit(condition8_return_if(x_ra))
    res = condition8_return_if(x)
    @test res_ra[1] ≈ res[1]
    @test res_ra[2] ≈ res[2]
end

function condition9_if_ends_with_nothing(x)
    @trace if sum(x) > 0
        y = 1.0
        nothing
    else
        y = 2.0
    end
    return y
end

@testset "condition9: if ends with nothing" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit(condition9_if_ends_with_nothing(x_ra))
    res = condition9_if_ends_with_nothing(x)
    @test res_ra ≈ res

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit(condition9_if_ends_with_nothing(x_ra))
    res = condition9_if_ends_with_nothing(x)
    @test res_ra ≈ res
end

function condition9_if_ends_with_pathological_nothing(x)
    @trace if sum(x) > 0
        y = 1.0
        nothing = 2.0
    else
        y = 2.0
        nothing = 3.0
    end
    return y, nothing
end

@testset "condition9: if ends with pathological nothing" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit(condition9_if_ends_with_pathological_nothing(x_ra))
    res = condition9_if_ends_with_pathological_nothing(x)
    @test res_ra[1] ≈ res[1]
    @test res_ra[2] ≈ res[2]
end

function condition10_condition_with_setindex(x)
    @trace if sum(x) > 0
        x[:, 1] = -1.0
    else
        @allowscalar x[1, 1] = 1.0
    end
    return x
end

@testset "condition10: condition with setindex!" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit(condition10_condition_with_setindex(x_ra))
    @test @allowscalar(res_ra[1, 1]) == -1.0
    @test @allowscalar(res_ra[2, 1]) == -1.0
    @test @allowscalar(x_ra[1, 1]) == -1.0
    @test @allowscalar(x_ra[2, 1]) == -1.0

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x[2, 1] = 0.0
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit(condition10_condition_with_setindex(x_ra))
    @test @allowscalar(res_ra[1, 1]) == 1.0
    @test @allowscalar(res_ra[2, 1]) == 0.0
    @test @allowscalar(x_ra[1, 1]) == 1.0
    @test @allowscalar(x_ra[2, 1]) == 0.0
end

function condition11_nested_ifff_and_for(x, y, z, n)
    x_sum = sum(x)
    @trace for _ in 1:n
        @trace if x_sum > 0
            y_sum = sum(y)
            @trace if y_sum > 0
                @trace if z > 0
                    z = x_sum + y_sum + z
                else
                    z = x_sum + y_sum
                end
            else
                z = x_sum - y_sum
            end
        else
            y_sum = sum(y)
            z = x_sum - y_sum
        end
    end
    return z
end

function condition11_nested_ifff(x, y, z)
    x_sum = sum(x)
    @trace if x_sum > 0
        y_sum = sum(y)
        @trace if y_sum > 0
            @trace if sum(z) > 0
                z = x_sum + y_sum + sum(z)
            else
                z = x_sum + y_sum
            end
        else
            z = x_sum - y_sum
        end
    else
        y_sum = sum(y)
        z = x_sum - y_sum
    end
    return z
end

@testset "condition11: nested if 3 levels deep" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    z = Float64(42.0)
    n = Int64(10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)
    z_ra = Reactant.ConcreteRNumber(z)
    n_ra = Reactant.ConcreteRNumber(n)

    @test @jit(condition11_nested_ifff(x_ra, y_ra, z_ra)) ≈ condition11_nested_ifff(x, y, z) atol =
        1e-10

    # positive inputs take the nested branches on every iteration, so the result depends on n
    @test @jit(condition11_nested_ifff_and_for(x_ra, y_ra, z_ra, n_ra)) ≈
        condition11_nested_ifff_and_for(x, y, z, n) atol = 1e-10

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    z = Float64(42.0)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)
    z_ra = Reactant.ConcreteRNumber(z)

    # x and y hold the same values here, so this branch returns x_sum - y_sum and
    # the reference is exactly 0.0. isapprox defaults to atol = 0, so it only
    # holds while both reductions are computed bit for bit alike; a one ulp
    # difference between them is enough to fail it.
    @test @jit(condition11_nested_ifff(x_ra, y_ra, z_ra)) ≈ condition11_nested_ifff(x, y, z) atol =
        1e-10

    @test @jit(condition11_nested_ifff_and_for(x_ra, y_ra, z_ra, n_ra)) ≈
        condition11_nested_ifff_and_for(x, y, z, n) atol = 1e-10
end

function condition12_compile_test(x, y, z)
    x_sum = sum(x)
    @trace if x_sum > 0
        y_sum = sum(y)
        z = x_sum + y_sum + sum(z)
    else
        y_sum = sum(y)
        z = x_sum - y_sum
    end
    return z
end

@testset "condition12: compile test" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    z = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)
    z_ra = Reactant.to_rarray(z)

    @test @jit(condition12_compile_test(x_ra, y_ra, z_ra)) ≈
        condition12_compile_test(x, y, z)

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    y = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    z = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)
    z_ra = Reactant.to_rarray(z)

    @test @jit(condition12_compile_test(x_ra, y_ra, z_ra)) ≈
        condition12_compile_test(x, y, z)
end

function condition_with_structure(x)
    y = x .+ 1
    @trace if sum(y) > 0
        z = (; a=y, b=(y .- 1, y))
    else
        z = (; a=(-y), b=(y, y .+ 1))
    end
    return z
end

@testset "condition with structure" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit condition_with_structure(x_ra)
    res = condition_with_structure(x)
    @test res_ra.a ≈ res.a
    @test res_ra.b[1] ≈ res.b[1]
    @test res_ra.b[2] ≈ res.b[2]

    x = -Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    res_ra = @jit condition_with_structure(x_ra)
    res = condition_with_structure(x)
    @test res_ra.a ≈ res.a
    @test res_ra.b[1] ≈ res.b[1]
    @test res_ra.b[2] ≈ res.b[2]
end

function for_with_step(x)
    @trace for i in 10:3:22
        @allowscalar x[i] = i * i
    end
    return x
end

@testset "for: for with step" begin
    x = collect(1:22)
    x_ra = Reactant.to_rarray(x)

    @test @jit(for_with_step(x_ra)) == for_with_step(x)
end

function nnorm(x, n)
    @trace for i in 1:n
        x = x * i ./ sum(x)
    end
    return x
end

@testset "for: induction" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 10)
    x_ra = Reactant.to_rarray(x)

    n = 10

    @test @jit(nnorm(x_ra, n)) ≈ nnorm(x, n)
end

function sinkhorn(μ, ν, C)
    λ = eltype(C)(0.8)
    K = @. exp(-C / λ)

    u = fill!(similar(μ), one(eltype(μ)))
    v = similar(ν)

    @trace for _ in 1:10
        v = ν ./ (K' * u)
        u = μ ./ (K * v)
    end

    return Diagonal(u) * K * Diagonal(v)
end

@testset "for: sinkhorn" begin
    Nμ = 10
    Nν = 5

    μ = ones(Float32, Nμ) ./ Nμ
    ν = ones(Float32, Nν) ./ Nν
    C = Reactant.TestUtils.construct_test_array(Float32, Nμ, Nν)

    μ_ra = Reactant.to_rarray(μ)
    ν_ra = Reactant.to_rarray(ν)
    C_ra = Reactant.to_rarray(C)

    @test @jit(sinkhorn(μ_ra, ν_ra, C_ra)) ≈ sinkhorn(μ, ν, C)
end

@testset "for: forbidden syntax" begin
    @test_throws "break" @eval function f_with_break()
        @trace for i in 1:10
            break
        end
    end

    @test_throws "continue" @eval function f_with_continue()
        @trace for i in 1:10
            continue
        end
    end

    @test_throws "return" @eval function f_with_return()
        @trace for i in 1:10
            return nothing
        end
    end
end

function cumsum!(x)
    v = zero(eltype(x))
    @trace for i in 1:length(x)
        v += @allowscalar x[i]
        @allowscalar x[i] = v
    end
    return x
end

@testset "for: mutation within loop" begin
    x = collect(1:10)
    x_ra = Reactant.to_rarray(x)

    @test @jit(cumsum!(x_ra)) == cumsum!(x)
end

function for_ref_outer(x)
    i = sum(x)
    @trace for i in 1:length(x)
        x .+= i
    end
    return x / i
end

@testset "for: outer reference" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 10)
    x_ra = Reactant.to_rarray(x)

    @test @jit(for_ref_outer(x_ra)) ≈ for_ref_outer(x)
end

function for_inner_scope(x)
    @trace for i in 1:10
        s = sum(x)
        x = x / s
    end
    return x
end

@testset "for: inner scope" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 10)
    x_ra = Reactant.to_rarray(x)

    @test @jit(for_inner_scope(x_ra)) ≈ for_inner_scope(x)
end

function for_with_named_tuple(x)
    st = (; x)
    res = x
    @trace for i in 1:10
        res .= res .+ st.x
    end
    return res
end

@testset "for: named tuple" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 10)
    x_ra = Reactant.to_rarray(x)

    @test @jit(for_with_named_tuple(x_ra)) ≈ for_with_named_tuple(x)
end

mutable struct Container{A,B,C}
    a::A
    b::B
    c::C
end

function for_in_container(ctr)
    dt = copy(ctr.a)
    @trace for i in 1:10
        ctr.b .+= ctr.c * dt
    end
end

@testset "for: container" begin
    x = Container(3.1, [1.4], [2.7])
    x_ra = Reactant.to_rarray(x)

    @jit(for_in_container(x_ra))
    for_in_container(x)

    @test x.a ≈ x_ra.a
    @test x.b ≈ x_ra.b
    @test x.c ≈ x_ra.c
end

function for_eachindex(s, x)
    @trace for i in eachindex(x)
        s += i
    end
    return s
end

@testset "for: eachindex" begin
    s = Reactant.ConcreteRNumber(0)
    x = Reactant.to_rarray([1, 2, 3])

    @test @jit(for_eachindex(s, x)) == 6
end

function for_untraced_accumulator(xs)
    s = 0.0
    @trace for i in eachindex(xs)
        s += xs[i]
    end
    return s
end

function while_untraced_accumulator(xs)
    s = 0.0
    i = 1
    @trace while i <= length(xs)
        s += xs[i]
        i += 1
    end
    return s, i
end

@testset "loops: untraced accumulator" begin
    xs = Reactant.to_rarray([1.0, 2.0, 3.0])

    @test @allowscalar(@jit(for_untraced_accumulator(xs))) ≈ 6.0
    s, i = @allowscalar @jit(while_untraced_accumulator(xs))
    @test s ≈ 6.0
    @test i == 4
end

function while_convergence(x, y)
    diff = x .- y
    @trace while sum(diff) >= 10
        x .= x .- diff ./ 2
        diff = x .- y
    end
    return diff
end

@testset "while: convergence" begin
    x = [1.0, 10.0, 20.0]
    y = [0.0, -2.0, -3.0]
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @test @jit(while_convergence(x_ra, y_ra)) ≈ while_convergence(x, y)
end

function for_no_track_numbers(x, n, tn)
    # Periodic(n) required for dynamic bounds (n:16 where n is traced)
    @trace mincut = false checkpointing = Periodic(3) track_numbers = tn for i in n:16
        x = x .+ 1
    end
    return x
end

@testset "for: track_numbers=false" begin
    x = [1, 2, 3]
    x_ra = Reactant.to_rarray(x)

    n = 12
    n_ra = Reactant.ConcreteRNumber(n)

    # set optimize to only do enzyme-batch to prevent crash in opt
    for_no_track_numbers_ra = @compile optimize = "enzyme-batch" for_no_track_numbers(
        x_ra, n_ra, false
    )
    @test for_no_track_numbers_ra(x_ra, n_ra, false) == for_no_track_numbers(x, n, false)

    ir = @code_hlo optimize = "enzyme-batch" for_no_track_numbers(x_ra, n_ra, false)
    @test @filecheck begin
        @check_dag "enzyme.disable_mincut"
        @check_dag "enzyme.enable_checkpointing"
        @check_dag "enzyme.checkpoint_period = 3"
        ir
    end
end

function for_explicit_checkpoints(x, n)
    @trace mincut = false checkpointing = Periodic(5) track_numbers = false for i in n:16
        x = x .+ 1
    end
    return x
end

@testset "for: explicit checkpoints" begin
    x = [1, 2, 3]
    x_ra = Reactant.to_rarray(x)

    n = 12
    n_ra = Reactant.ConcreteRNumber(n)

    # set optimize to only do enzyme-batch to prevent crash in opt
    for_explicit_checkpoints_ra = @compile optimize = "enzyme-batch" for_explicit_checkpoints(
        x_ra, n_ra
    )
    @test for_explicit_checkpoints_ra(x_ra, n_ra) == for_explicit_checkpoints(x, n)

    ir = sprint(
        show, @code_hlo optimize = "enzyme-batch" for_explicit_checkpoints(x_ra, n_ra)
    )
    @test @filecheck begin
        @check_dag "enzyme.enable_checkpointing"
        @check_dag "enzyme.checkpoint_period = 5"
        ir
    end
end

function while_explicit_checkpoints(x, n)
    i = zero(n)
    @trace mincut = false checkpointing = Periodic(5) track_numbers = false while i <= n
        x = 2 .* x
        i += one(i)
    end
    return x
end

@testset "while explicit checkpoints" begin
    n = 10
    n_ra = Reactant.ConcreteRNumber(n)
    x = Float32[1, 2, 3]
    x_ra = Reactant.to_rarray(x)

    while_explicit_checkpoints_ra = @compile while_explicit_checkpoints(x_ra, n_ra)
    @test while_explicit_checkpoints(x, n) == while_explicit_checkpoints(x_ra, n_ra)

    ir = sprint(show, @code_hlo while_explicit_checkpoints(x_ra, n_ra))
    @test @filecheck begin
        @check_dag "enzyme.enable_checkpointing"
        @check_dag "enzyme.checkpoint_period = 5"
        ir
    end
end

function for_default_checkpoints(x)
    @trace mincut = false checkpointing = true track_numbers = false for i in 1:100
        x = x .+ 1
    end
    return x
end

@testset "for: default checkpoints (sqrt)" begin
    x = [1, 2, 3]
    x_ra = Reactant.to_rarray(x)

    # set optimize to only do enzyme-batch to prevent crash in opt
    for_default_checkpoints_ra = @compile optimize = "enzyme-batch" for_default_checkpoints(
        x_ra
    )
    @test for_default_checkpoints_ra(x_ra) == for_default_checkpoints(x)

    ir = sprint(show, @code_hlo optimize = "enzyme-batch" for_default_checkpoints(x_ra))
    @test @filecheck begin
        @check_dag "enzyme.disable_mincut"
        @check_dag "enzyme.enable_checkpointing"
        ir
    end
end

function for_binomial_ckpt_body(x, n, ckpt)
    @trace checkpointing = ckpt for i in 1:n
        x = sin.(x)
    end
    return sum(x)
end

function for_binomial_ckpt_grad(x, n, ckpt)
    dx = Enzyme.make_zero(x)
    Enzyme.autodiff(
        Reverse, for_binomial_ckpt_body, Active, Duplicated(x, dx), Const(n), Const(ckpt)
    )
    return dx
end

@testset "for: binomial checkpointing autodiff matches no checkpointing" begin
    x = Float32[1.0, 0.5, -0.5]
    x_ra = Reactant.to_rarray(x)
    n_ra = Reactant.ConcreteRNumber(10)

    dx_binom = @jit for_binomial_ckpt_grad(x_ra, n_ra, Binomial(3))
    # Plain Julia reference: 10 iterations of sin, same loop body
    dx_ref = Enzyme.gradient(
        Reverse, x -> sum(foldl((v, _) -> sin.(v), 1:10; init=x)), copy(x)
    )[1]

    @test Array(dx_binom) ≈ dx_ref
end

function for_binomial_ir_check(x)
    @trace checkpointing = Binomial(4) track_numbers = false for i in 1:20
        x = x .+ 1
    end
    return x
end

@testset "for: binomial checkpointing IR attributes" begin
    x = [1, 2, 3]
    x_ra = Reactant.to_rarray(x)

    ir = sprint(show, @code_hlo optimize = "enzyme-batch" for_binomial_ir_check(x_ra))
    @test @filecheck begin
        @check_dag "enzyme.enable_checkpointing"
        @check_dag "enzyme.binomial_checkpointing"
        @check_dag "enzyme.checkpoint_period = 4"
        ir
    end
end

function while_binomial_ckpt_body(x, n, ckpt)
    i = zero(n)
    @trace checkpointing = ckpt track_numbers = false while i < n
        x = sin.(x)
        i += one(i)
    end
    return sum(x)
end

function while_binomial_ckpt_grad(x, n, ckpt)
    dx = Enzyme.make_zero(x)
    Enzyme.autodiff(
        Reverse, while_binomial_ckpt_body, Active, Duplicated(x, dx), Const(n), Const(ckpt)
    )
    return dx
end

@testset "while: binomial checkpointing autodiff matches no checkpointing" begin
    n = 10
    n_ra = Reactant.ConcreteRNumber(n)
    x = Float32[1.0, 0.5, -0.5]
    x_ra = Reactant.to_rarray(x)

    dx_binom = @jit while_binomial_ckpt_grad(x_ra, n_ra, Binomial(3))
    # Plain Julia reference: 10 iterations of sin, same loop body
    dx_ref = Enzyme.gradient(
        Reverse, x -> sum(foldl((v, _) -> sin.(v), 1:n; init=x)), copy(x)
    )[1]

    @test Array(dx_binom) ≈ dx_ref
end

@testset "while: online checkpointing IR attributes" begin
    x_ra = Reactant.to_rarray(Float32[1.0, 0.5, -0.5])
    n_ra = Reactant.ConcreteRNumber(10)

    ir = sprint(
        show, @code_hlo optimize = false while_binomial_ckpt_body(x_ra, n_ra, Online(4))
    )
    @test @filecheck begin
        @check_dag "enzyme.enable_checkpointing"
        @check_dag "enzyme.online_checkpointing"
        @check_dag "enzyme.checkpoint_period = 4"
        ir
    end
end

@testset "while: online checkpointing autodiff matches no checkpointing" begin
    x = Float64[1.0, 0.5, -0.5]
    ref(n) =
        Enzyme.gradient(Reverse, x -> sum(foldl((v, _) -> sin.(v), 1:n; init=x)), copy(x))[1]

    # One compiled program per budget; the trip count is only known at run time.
    # The Online_r2 schedule covers (s+2)(s+1)/2 steps (10 for s = 3, 15 for s = 4);
    # longer loops must still give exact gradients.
    # The compiled call writes the loop's final value back into `x`, so each call
    # gets a fresh array.
    for budget in (1, 3, 4)
        grad = @compile while_binomial_ckpt_grad(
            Reactant.to_rarray(x), Reactant.ConcreteRNumber(1), Online(budget)
        )
        for n in (0, 1, 7, 10, 15, 16, 25)
            dx = grad(Reactant.to_rarray(x), Reactant.ConcreteRNumber(n), Online(budget))
            @test Array(dx) ≈ ref(n)
        end
    end
end

# Trip count decided by the data: iterate x ← cos(x²) until the update is below tol.
function while_online_converge_body(x, tol, max_iter, ckpt)
    step = zero(max_iter)
    err = tol + one(tol)
    @trace checkpointing = ckpt track_numbers = false while (err > tol) & (step < max_iter)
        x_new = cos.(x .^ 2)
        err = maximum(abs.(x_new .- x))
        x = x_new
        step += one(step)
    end
    return sum(x)
end

function while_online_converge_grad(x, tol, max_iter, ckpt)
    dx = Enzyme.make_zero(x)
    Enzyme.autodiff(
        Reverse,
        while_online_converge_body,
        Active,
        Duplicated(x, dx),
        Const(tol),
        Const(max_iter),
        Const(ckpt),
    )
    return dx
end

function while_online_converge_ref(x, tol, max_iter)
    err = tol + 1
    step = 0
    while err > tol && step < max_iter
        x_new = cos.(x .^ 2)
        err = maximum(abs.(x_new .- x))
        x = x_new
        step += 1
    end
    return sum(x)
end

@testset "while: online checkpointing through a convergence loop" begin
    x = Float64[0.3, 0.7]
    for (tol, max_iter, budget) in ((1e-2, 20, 3), (1e-6, 40, 4))
        dx = @jit while_online_converge_grad(
            Reactant.to_rarray(x),
            Reactant.ConcreteRNumber(tol),
            Reactant.ConcreteRNumber(max_iter),
            Online(budget),
        )
        dx_ref = Enzyme.gradient(
            Reverse, x -> while_online_converge_ref(x, tol, max_iter), copy(x)
        )[1]
        @test Array(dx) ≈ dx_ref
    end
end

_call1(a, b) = a
function call1(a, b)
    x = @trace _call1(a, b)
    y = @trace _call1(a, b)
    return @trace _call1(x, y)
end

@testset "call: basic" begin
    a = Reactant.TestUtils.construct_test_array(Float64, 2, 3)
    b = Reactant.TestUtils.construct_test_array(Float64, 2, 3)
    a_ra = Reactant.to_rarray(a)
    b_ra = Reactant.to_rarray(b)

    @test @jit(call1(a_ra, b_ra)) ≈ call1(a, b)

    # check whether the func for _call1 was only generated once:
    MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
        ir = Reactant.code_hlo(ctx, call1, (a_ra, b_ra); optimize=false)
        ops = [op for op in Reactant.MLIR.IR.body(ir)]
        @test length(ops) == 2 # call1, _call1
        MLIR.IR.dispose(ir)
    end

    # With different operand sizes, different functions need to be generated:
    c = Reactant.TestUtils.construct_test_array(Float64, 4, 5)
    c_ra = Reactant.to_rarray(c)

    @test @jit(call1(a_ra, c_ra)) ≈ call1(a, c)

    MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
        ir = Reactant.code_hlo(ctx, call1, (a_ra, c_ra); optimize=false)
        ops = [op for op in Reactant.MLIR.IR.body(ir)]
        @test length(ops) == 3
        MLIR.IR.dispose(ir)
    end
end

_call2(a) = a + a
function call2(a)
    return @trace _call2(a)
end

@testset "call: rnumber" begin
    a = 10
    a_rn = ConcreteRNumber(a)

    @test @jit(call2(a_rn)) == call2(a)
end

function _call3(x::Int, y)
    if x > 10
        return y .+ y
    else
        return y .* y
    end
end

function call3(y)
    z = @trace _call3(1, y)
    @trace _call3(1, z) # doesn't generate new function because y.shape == z.shape
    @trace _call3(11, y) # new function because x changed.
end

@testset "call: caching for Julia operands" begin
    y = Reactant.TestUtils.construct_test_array(Float64, 3)
    y_ra = Reactant.to_rarray(y)

    MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
        ir = Reactant.code_hlo(ctx, call3, (y_ra,); optimize=false)
        ops = [op for op in Reactant.MLIR.IR.body(ir)]
        @test length(ops) == 5 # call3, .+, .*, _call3 (2X)
        MLIR.IR.dispose(ir)
    end
end

struct Foo
    x
end
struct Bar
    x
end

_call4(foobar::Union{Foo,Bar}) = foobar.x
function call4(foo, foo2, bar)
    @trace _call4(foo)
    @trace _call4(foo2)
    @trace _call4(bar)
end

@testset "call: Caching struct arguments" begin
    a = Reactant.TestUtils.construct_test_array(Float64, 10)
    b = Reactant.TestUtils.construct_test_array(Float64, 10)
    foo = Foo(Reactant.to_rarray(a))
    foo2 = Foo(Reactant.to_rarray(b))
    bar = Foo(Bar(Reactant.to_rarray(b))) # typeof(foo) == typeof(bar), but these don't match!
    MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
        ir = Reactant.code_hlo(ctx, call4, (foo, foo2, bar); optimize=false)
        ops = [op for op in Reactant.MLIR.IR.body(ir)]
        @test length(ops) == 3 # call4, _call4 for {foo, foo2}, and _call4 for bar
        MLIR.IR.dispose(ir)
    end
end

function _call5!(a, b)
    @allowscalar a[1] = zero(eltype(a))
    return b
end

function call5!(a, b)
    @trace _call5!(a, b)
    return a
end

@testset "call: argument mutation" begin
    a = ones(3)
    b = ones(3)
    a_ra = Reactant.to_rarray(a)
    b_ra = Reactant.to_rarray(b)
    @jit call5!(a_ra, b_ra)
    call5!(a, b)
    @test a_ra == a
end

@testset "trace function definitions" begin
    # Basic traced function definition
    @trace function traced_add(x, y)
        return x .+ y
    end

    @testset "basic traced function" begin
        a = Reactant.TestUtils.construct_test_array(Float64, 2, 3)
        b = Reactant.TestUtils.construct_test_array(Float64, 2, 3)
        a_ra = Reactant.to_rarray(a)
        b_ra = Reactant.to_rarray(b)

        # Should work the same as untraced when JIT compiled
        @test @jit(traced_add(a_ra, b_ra)) ≈ traced_add(a, b)
        MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
            ir = Reactant.code_hlo(ctx, traced_add, (a_ra, b_ra); optimize=false)
            func_names = [
                String(Reactant.MLIR.IR.getattr(op, "sym_name")) for
                op in Reactant.MLIR.IR.body(ir)
            ]
            @test any(contains("traced_add"), func_names)
            MLIR.IR.dispose(ir)
        end

        # Should also work with regular arrays (outside compile context)
        @test traced_add(a, b) ≈ a .+ b
    end

    # Traced function with typed arguments
    @trace function traced_multiply(x::AbstractArray, y::AbstractArray)
        return x .* y
    end

    @testset "traced function with type annotations" begin
        a = Reactant.TestUtils.construct_test_array(Float64, 3, 3)
        b = Reactant.TestUtils.construct_test_array(Float64, 3, 3)
        a_ra = Reactant.to_rarray(a)
        b_ra = Reactant.to_rarray(b)

        @test @jit(traced_multiply(a_ra, b_ra)) ≈ traced_multiply(a, b)

        MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
            ir = Reactant.code_hlo(ctx, traced_multiply, (a_ra, b_ra); optimize=false)
            func_names = [
                String(Reactant.MLIR.IR.getattr(op, "sym_name")) for
                op in Reactant.MLIR.IR.body(ir)
            ]
            @test any(contains("traced_multiply"), func_names)
            MLIR.IR.dispose(ir)
        end

        @test traced_multiply(a, b) ≈ a .* b
    end

    @trace singleline(x) = x .+ 1

    @testset "single line function" begin
        a = Reactant.TestUtils.construct_test_array(Float64, 2, 3)
        a_ra = Reactant.to_rarray(a)

        @test @jit(singleline(a_ra)) ≈ singleline(a)

        MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
            ir = Reactant.code_hlo(ctx, singleline, (a_ra,); optimize=false)
            func_names = [
                String(Reactant.MLIR.IR.getattr(op, "sym_name")) for
                op in Reactant.MLIR.IR.body(ir)
            ]
            @test any(contains("singleline"), func_names)
            MLIR.IR.dispose(ir)
        end

        @test singleline(a) ≈ a .+ 1
    end

    struct FunctorTest1{X}
        x::X
    end

    @trace function (f::FunctorTest1)(y)
        return f.x .+ y
    end

    @testset "function with functor" begin
        a = Reactant.TestUtils.construct_test_array(Float64, 2, 3)
        a_ra = Reactant.to_rarray(a)

        fn1 = FunctorTest1(2.0f0)

        @test @jit(fn1(a_ra)) ≈ fn1(a)
        MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
            ir = Reactant.code_hlo(ctx, fn1, (a_ra,); optimize=false)
            func_names = [
                String(Reactant.MLIR.IR.getattr(op, "sym_name")) for
                op in Reactant.MLIR.IR.body(ir)
            ]
            @test any(contains("FunctorTest1"), func_names)
            MLIR.IR.dispose(ir)
        end

        @test fn1(a) ≈ a .+ 2.0f0
    end

    @trace function func_with_kwargs(x; y=1)
        return x .+ y
    end

    @testset "function with kwargs" begin
        a = Reactant.TestUtils.construct_test_array(Float64, 2, 3)
        a_ra = Reactant.to_rarray(a)

        @test @jit(func_with_kwargs(a_ra; y=2.0f0)) ≈ func_with_kwargs(a; y=2.0f0)

        MLIR.IR.@dispose ctx = Reactant.ReactantContext() begin
            ir = Reactant.code_hlo(
                ctx, func_with_kwargs, (a_ra,); optimize=false, fn_kwargs=(; y=2.0f0)
            )
            func_names = [
                String(Reactant.MLIR.IR.getattr(op, "sym_name")) for
                op in Reactant.MLIR.IR.body(ir)
            ]
            @test any(contains("kwcall"), func_names)
            MLIR.IR.dispose(ir)
        end

        @test func_with_kwargs(a; y=2.0f0) ≈ a .+ 2.0f0
    end
end

mutable struct TestClock{I}
    iteration::I
end

mutable struct TestSimulation{C,I,B}
    clock::C
    stop_iteration::I
    running::B
end

function step!(sim)
    @trace if sim.clock.iteration >= sim.stop_iteration
        sim.running = false
    else
        sim.clock.iteration += 1 # time step
    end
    return nothing
end

function simulate!(sim)
    return ReactantCore.traced_while(sim -> sim.running, step!, (sim,))
end

@testset "simulation loop" begin
    clock = TestClock(ConcreteRNumber(0))
    simulation = TestSimulation(clock, ConcreteRNumber(3), ConcreteRNumber(true))

    f! = @compile sync = true simulate!(simulation)
    result = f!(simulation)

    @test result == [3, 3, false]
    @test simulation.running == false
    @test simulation.clock.iteration == 3
    @test simulation.stop_iteration == 3
end

mutable struct PlainFieldCache{U,C,B}
    u::U
    count::C
    done::B
end

function plain_field_assigned(u, threshold, init, assigned)
    c = PlainFieldCache(u, init, ReactantCore.promote_to_traced(false))
    @trace if sum(u) > threshold
        c.count = assigned
        c.done = true
    end
    return c.count, c.done
end

function plain_field_untouched(u, threshold)
    c = PlainFieldCache(u, 0, ReactantCore.promote_to_traced(false))
    @trace if sum(u) > threshold
        c.done = true
    end
    return c.count, c.done
end

@testset "if: assignment to an untraced struct field" begin
    u = Reactant.to_rarray(Float32[1, 1])
    @test_throws "untraced location" @jit plain_field_assigned(u, 1.0f0, 0, 1)
    @test_throws "untraced location" @jit plain_field_assigned(u, 1.0f0, 0.5, 2.5)
    @test @jit(plain_field_untouched(u, 1.0f0)) == (0, true)
end

function ternary_max(x, y)
    @trace result = x > y ? x : y
    return result
end

@testset "ternary operator return value" begin
    a, b = ConcreteRNumber(1), ConcreteRNumber(2)

    @test (@jit ternary_max(a, b)) == 2
end

mutable struct MaybeTraced
    x
end

@testset "is_traced of struct" begin
    containstraced = MaybeTraced(
        MaybeTraced(Reactant.TracedRArray{Float64,1}((), nothing, (3,)))
    )
    @test Reactant.ReactantCore.is_traced(containstraced)

    doesnotcontaintraced = MaybeTraced(MaybeTraced(3))
    @test !Reactant.ReactantCore.is_traced(doesnotcontaintraced)

    recursivetraced = MaybeTraced((
        1,
        "string",
        MaybeTraced(nothing),
        MaybeTraced(Reactant.TracedRArray{Float64,1}((), nothing, (3,))),
    ))
    recursivetraced.x[3].x = recursivetraced
    @test Reactant.ReactantCore.is_traced(recursivetraced)

    recursivenottraced = MaybeTraced((1, "string", MaybeTraced(nothing)))
    recursivenottraced.x[3].x = recursivenottraced
    @test !Reactant.ReactantCore.is_traced(recursivenottraced)
end

function loop_batched(x)
    y = similar(x)
    @trace for i in 1:size(x, 1)
        y[i, :] = x[i, :] .+ 1
        y[i, :] = y[i, :] .^ 2
    end
    return y
end

@testset "setindex: batched" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 1024, 128)
    x_ra = Reactant.to_rarray(x)

    @test @jit(loop_batched(x_ra)) ≈ loop_batched(x)
end

function loop!(h_mat::AbstractMatrix, η_mat::AbstractMatrix, H_mat::AbstractMatrix)
    m, n = size(h_mat)
    @inbounds @trace for i in 1:m
        @trace for j in 1:n
            @allowscalar h_mat[i, j] = η_mat[i, j] + H_mat[i, j]
        end
    end
end

@testset "loop! with nested traced loops and scalar setindex!" begin
    h = zeros(Float64, 2, 3)
    η = [1.0 2.0 3.0; 4.0 5.0 6.0]
    H = [0.5 1.5 2.5; 3.5 4.5 5.5]

    h_ra = Reactant.to_rarray(h)
    η_ra = Reactant.to_rarray(η)
    H_ra = Reactant.to_rarray(H)

    @jit loop!(h_ra, η_ra, H_ra)

    loop!(h, η, H)

    @test h_ra ≈ h
end

function different_branch_returns(cond, a, b)
    @trace if cond
        a .= sin.(a)
        nothing
    else
        b .= sin.(b)
        nothing
    end
    return a, b
end

@testset "one branch mutates variable" begin
    cond = true
    a = 3 .* ones(Float32, 2, 3)
    b = 4 .* ones(Float64, 2, 3)

    cond_ra = ConcreteRNumber{Bool}(cond)
    a_ra = Reactant.to_rarray(a)
    b_ra = Reactant.to_rarray(b)

    result_ra = @jit(different_branch_returns(cond_ra, a_ra, b_ra))
    result = different_branch_returns(cond, a, b)

    @test result_ra[1] == a_ra
    @test result_ra[2] == b_ra

    @test result[1] == a
    @test result[2] == b

    @test a_ra ≈ a
    @test b_ra ≈ b
end

function f_not_traced_conditional(cond, x)
    @trace if cond
        x = x .* 2
    else
        x = x .* 3
    end
    return x
end

@testset "not traced conditional" begin
    cond = false
    x = [1, 2, 3]
    x_ra = Reactant.to_rarray(x)
    cond = false

    @test f_not_traced_conditional(cond, x) == @jit(f_not_traced_conditional(cond, x_ra))
end

function condition_assign_static(cond, x)
    ans = 0.0
    @trace if cond
        ans = sum(x)
        nothing
    end
    return ans
end

function condition_assign_multiple(cond, x)
    a = 1.0
    b = 2.0
    @trace if cond
        a = sum(x)
        b = a * 2
    else
        a = -sum(x)
    end
    return a, b
end

function condition_assign_else_only(cond, x)
    ans = 0.0
    @trace if cond
        # nothing
    else
        ans = sum(x)
    end
    return ans
end

@testset "@trace if assignment to static/local variables" begin
    @testset "assign static" begin
        x = [1.0, 2.0, 3.0]
        x_ra = Reactant.to_rarray(x)

        cond_true = ConcreteRNumber{Bool}(true)
        @test @jit(condition_assign_static(cond_true, x_ra)) ≈ sum(x)
        @test condition_assign_static(true, x) ≈ sum(x)

        cond_false = ConcreteRNumber{Bool}(false)
        @test @jit(condition_assign_static(cond_false, x_ra)) ≈ 0.0
        @test condition_assign_static(false, x) ≈ 0.0
    end

    @testset "assign multiple" begin
        x = [1.0, 2.0, 3.0]
        x_ra = Reactant.to_rarray(x)

        cond_true = ConcreteRNumber{Bool}(true)
        res_ra = @jit(condition_assign_multiple(cond_true, x_ra))
        res = condition_assign_multiple(true, x)
        @test res_ra[1] ≈ res[1]
        @test res_ra[2] ≈ res[2]

        cond_false = ConcreteRNumber{Bool}(false)
        res_ra = @jit(condition_assign_multiple(cond_false, x_ra))
        res = condition_assign_multiple(false, x)
        @test res_ra[1] ≈ res[1]
        @test res_ra[2] ≈ res[2]
    end

    @testset "assign else only" begin
        x = [1.0, 2.0, 3.0]
        x_ra = Reactant.to_rarray(x)

        cond_true = ConcreteRNumber{Bool}(true)
        @test @jit(condition_assign_else_only(cond_true, x_ra)) ≈ 0.0
        @test condition_assign_else_only(true, x) ≈ 0.0

        cond_false = ConcreteRNumber{Bool}(false)
        @test @jit(condition_assign_else_only(cond_false, x_ra)) ≈ sum(x)
        @test condition_assign_else_only(false, x) ≈ sum(x)
    end
end

function _isreal2(num)  # 2686
    ren, imn = reim(num)
    ren2 = ren^2
    imn2 = imn^2
    return Base.:&(1, (imn2 / (imn2 + ren2)) < eps(real(num)))
end

function test(b)
    numreals = sum(_isreal2, b)
    ans = 0.0
    @trace if numreals == 4
        ans = sum(Base.real, b)
        nothing
    end
    return ans
end

@testset "Issue #2686" begin
    a = [rand(4) .+ rand(4)im, [-5.0 + 0.0im, 1.0 + 2.0im, 1.0 - 2.0im, -5.0 + 0.0im]]
    b = Reactant.to_rarray(a)
    testr = @compile test.(b)
    @test testr(b) == test.(a)
end

function while_loop_calling_closure(d, B)
    applyA = P -> d .* P
    X = zero(B)
    R = copy(B)
    conv = one(eltype(B))
    i = 0
    @trace while (i < 10) & (conv > 1e-12)
        AP = applyA(R)
        X = X .+ AP
        R = R .- AP .* 0.5
        conv = maximum(sum(abs2, R; dims=1))
        i += 1
    end
    return X
end

function for_loop_calling_closure(d, B)
    applyA = P -> d .* P
    X = zero(B)
    R = copy(B)
    @trace for i in 1:10
        AP = applyA(R)
        X = X .+ AP
        R = R .- AP .* 0.5
    end
    return X
end

@testset "traced loops calling closures that capture traced values" begin
    d = rand(3) .+ 1
    B = rand(3, 4)
    rd = Reactant.to_rarray(d)
    rB = Reactant.to_rarray(B)

    while_compiled = @compile while_loop_calling_closure(rd, rB)
    @test Array(while_compiled(rd, rB)) ≈ while_loop_calling_closure(d, B)

    for_compiled = @compile for_loop_calling_closure(rd, rB)
    @test Array(for_compiled(rd, rB)) ≈ for_loop_calling_closure(d, B)
end

function while_loop_inline_closure(A, w, n)
    i = 0
    @trace while i < n
        i += 1
        A = (a -> a .+ w)(A)
    end
    return A
end

function for_loop_inline_closure(A, w, n)
    @trace track_numbers = false for _ in 1:n
        A = (a -> a .+ w)(A)
    end
    return A
end

function if_inline_closure_mutate!(cond, w)
    @trace if cond
        (() -> (w .+= 1; nothing))()
    end
    return w
end

@testset "inline closures capturing outer traced values in @trace (#3617)" begin
    A_jl = ones(3, 2)
    w_jl = fill(0.5, 3)

    A_ra = Reactant.to_rarray(copy(A_jl))
    w_ra = Reactant.to_rarray(copy(w_jl))
    @test Array(@jit while_loop_inline_closure(A_ra, w_ra, 2)) ≈
        while_loop_inline_closure(copy(A_jl), w_jl, 2)

    A_ra = Reactant.to_rarray(copy(A_jl))
    w_ra = Reactant.to_rarray(copy(w_jl))
    @test Array(@jit for_loop_inline_closure(A_ra, w_ra, 2)) ≈
        for_loop_inline_closure(copy(A_jl), w_jl, 2)

    for cond in (true, false)
        w_ra = Reactant.to_rarray(copy(w_jl))
        @test Array(@jit if_inline_closure_mutate!(ConcreteRNumber(cond), w_ra)) ≈
            if_inline_closure_mutate!(cond, copy(w_jl))
    end
end

# A static parameter can't be rebound with `local`, so naming one in a traced loop body,
# whether called or passed as a value, must still lower.
function for_loop_using_static_param(x::AbstractVector{T}) where {T}
    @trace for i in 1:length(x)
        @allowscalar x[i] = T(0.5) * x[i] + convert(T, i)
    end
    return x
end

function while_loop_using_static_param(x::AbstractVector{T}, n) where {T}
    i = 1
    @trace while i <= n
        @allowscalar x[i] = x[i] + one(T)
        i += 1
    end
    return x
end

@testset "traced loops using static parameters" begin
    x = Float32[1, 2, 3, 4]

    @test Array(@jit(for_loop_using_static_param(Reactant.to_rarray(x)))) ≈
        for_loop_using_static_param(copy(x))
    @test Array(
        @jit(while_loop_using_static_param(Reactant.to_rarray(x), ConcreteRNumber(3)))
    ) ≈ while_loop_using_static_param(copy(x), 3)
end

function condition13_bareif_no_final_else(cond, numreals)
    @trace if cond
        1.0
    elseif numreals == 4
        2.0
    elseif numreals == 2
        3.0
    elseif numreals == 0
        4.0
    end
end

@testset "condition13: bare if with no final else" begin
    @test @jit(
        condition13_bareif_no_final_else(ConcreteRNumber(true), ConcreteRNumber(4))
    ) === nothing
    @test @jit(
        condition13_bareif_no_final_else(ConcreteRNumber(false), ConcreteRNumber(4))
    ) === nothing
    @test @jit(
        condition13_bareif_no_final_else(ConcreteRNumber(false), ConcreteRNumber(2))
    ) === nothing
    @test @jit(
        condition13_bareif_no_final_else(ConcreteRNumber(false), ConcreteRNumber(0))
    ) === nothing
    @test @jit(
        condition13_bareif_no_final_else(ConcreteRNumber(false), ConcreteRNumber(99))
    ) === nothing
end

function condition14_ifelse_assign_return(x)
    return @trace y = if x > 0
        1
    else
        -1
    end
end

@testset "condition14: if/else assign returned directly" begin
    @test @jit(condition14_ifelse_assign_return(ConcreteRNumber(1.0))) == 1
    @test @jit(condition14_ifelse_assign_return(ConcreteRNumber(-1.0))) == -1
end

function condition15_ifelseifelse_assign_return(x)
    return @trace y = if x > 0
        1
    elseif x == 0
        0
    else
        -1
    end
end

@testset "condition15: if/elseif/else assign returned directly" begin
    @test @jit(condition15_ifelseifelse_assign_return(ConcreteRNumber(1.0))) == 1
    @test @jit(condition15_ifelseifelse_assign_return(ConcreteRNumber(0.0))) == 0
    @test @jit(condition15_ifelseifelse_assign_return(ConcreteRNumber(-1.0))) == -1
end

function condition16_nested_ifelse_assign_return(x)
    return @trace y = if x > 0
        1
    else
        if x == 0
            0
        else
            -1
        end
    end
end

@testset "condition16: nested if/else assign returned directly" begin
    @test @jit(condition16_nested_ifelse_assign_return(ConcreteRNumber(1.0))) == 1
    @test @jit(condition16_nested_ifelse_assign_return(ConcreteRNumber(0.0))) == 0
    @test @jit(condition16_nested_ifelse_assign_return(ConcreteRNumber(-1.0))) == -1
end

function myfunc_traced_if_in_for(x)  # compute sum of positive elements in x
    s = zero(eltype(x))
    @trace for i in eachindex(x)
        @allowscalar cond = x[i] > 0
        @trace if cond
            @allowscalar s += x[i]
        end
    end
    return s
end

function nested_trace_if_for(u, mask)
    acc = zero(eltype(u))
    n = length(u)
    keep = sum(mask) > 0

    @trace if keep
        @trace for i in 1:n
            acc = acc + @allowscalar(u[i])
        end
        out = acc
    else
        out = acc
    end

    return out
end

@testset "for in if and if in for" begin
    u = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 16))
    for mask_val in (true, false)
        mask = Reactant.ConcreteRArray(fill(mask_val, 16))
        @test @jit(nested_trace_if_for(u, mask)) ≈
            nested_trace_if_for(Array(u), Array(mask))
    end

    x = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 10))
    @test @jit(myfunc_traced_if_in_for(x)) ≈ myfunc_traced_if_in_for(Array(x))
end

traced_call_double(x) = x .* 2

function traced_call_in_if(x)
    @trace if sum(x) > 0
        y = @trace traced_call_double(x)
    else
        y = x
    end
    return y
end

function traced_bcast_in_if(x)
    @trace if sum(x) > 0
        y = @trace sin.(x)
    else
        y = x
    end
    return y
end

@testset "@trace call inside @trace if" begin
    for x in (ones(4), -ones(4))
        x_ra = Reactant.to_rarray(x)
        @test @jit(traced_call_in_if(x_ra)) ≈ traced_call_in_if(x)
        @test @jit(traced_bcast_in_if(x_ra)) ≈ traced_bcast_in_if(x)
    end
end

# Issue #3476: a zero-length array captured by a traced loop (and thus carried
# through the `stablehlo.while`) must not end up as a `tensor.empty` in the
# optimized module, which XLA cannot export.
function zero_length_loop_capture!(state, n)
    @trace track_numbers = false for _ in 1:n
        state.x .+= length(state.empty)
    end
    return nothing
end

function zero_length_loop_capture_use!(state, n)
    @trace track_numbers = false for _ in 1:n
        state.x .+= sum(state.empty) .+ 1
    end
    return nothing
end

@testset "zero-length array captured by traced loop (#3476)" begin
    state = (
        empty=Reactant.to_rarray(zeros(Float32, 0)), x=Reactant.to_rarray(ones(Float32, 3))
    )
    hlo = repr(@code_hlo optimize = true zero_length_loop_capture!(state, 3))
    @test !occursin("tensor.empty", hlo)
    @jit zero_length_loop_capture!(state, 3)
    @test Array(state.x) ≈ ones(Float32, 3)
    @test length(state.empty) == 0

    hlo = repr(@code_hlo optimize = true zero_length_loop_capture_use!(state, 3))
    @test !occursin("tensor.empty", hlo)
    @jit zero_length_loop_capture_use!(state, 3)
    @test Array(state.x) ≈ fill(4.0f0, 3)
    @test length(state.empty) == 0
end

function f_undef_var_error(x)
    @trace for _ in 1:3
        s = sum(z)   # z not defined yet
        z = x .+ s
    end
    return x
end

@testset "UndefVarError in loop" begin
    x = Reactant.to_rarray([1, 2, 3])
    @test_throws UndefVarError @compile f_undef_var_error(x)
end

observe_captured(_, x) = nothing

function while_captured_value(x, p)
    i = 0
    @trace while i < 3
        observe_captured(p, x)   # `p` is captured from outside the loop and only read
        x = x .+ 1
        i += 1
    end
    return x
end

@testset "captured `nothing` in while loop (#3835)" begin
    for p in (nothing, missing)
        x = Reactant.to_rarray(zeros(Float32, 2))
        @test Array(@jit while_captured_value(x, p)) ≈ fill(3.0f0, 2)
    end
end

function triply_nested_trace_for(D::AbstractMatrix{T}) where {T}
    n, m = size(D)
    corr = zeros(T, m, m)
    @trace for i in 1:m
        @allowscalar corr[i, i] = one(T)
        @trace for j in 1:m
            @allowscalar corr[i, j] = zero(T)
            @trace for k in 1:n
                @allowscalar corr[i, j] += D[k, i] * D[k, j]
            end
        end
    end
    return corr
end

@testset "triply-nested @trace for loops (#3095)" begin
    D = Float32[1 2 3; 4 5 6; 7 8 9; 10 11 12]
    D_ra = Reactant.to_rarray(D)
    @test Array(@jit(triply_nested_trace_for(D_ra))) ≈ triply_nested_trace_for(D)
end

function loop_with_pi_var(x)
    s = zero(eltype(x))
    @trace for i in 1:length(x)
        pi = @allowscalar x[i]
        s += pi
    end
    return s
end

function loop_reading_outer_irrational(x)
    c = π
    s = zero(eltype(x))
    @trace for i in 1:length(x)
        s += c * @allowscalar x[i]
    end
    return s
end

@testset "Variables shadowing const globals and irrationals in @trace (#3282)" begin
    x = Float32[1, 2, 3]
    xr = Reactant.to_rarray(x)
    @test @jit(loop_with_pi_var(xr)) ≈ 6.0f0
    @test @jit(loop_reading_outer_irrational(xr)) ≈ Float32(π) * 6.0f0
end

struct AddBias3617{W}
    w::W
end
(f::AddBias3617)(a) = a .+ f.w

function argument_in_loop_3617(A, w, n)
    i = 0
    @trace track_numbers = false while i < n
        i += 1
        A = mapslices(AddBias3617(w), A; dims=1)
    end
    return A
end

function local_in_loop_3617(A, n)
    i = 0
    @trace track_numbers = false while i < n
        i += 1
        c = sum(A)
        A = mapslices(AddBias3617(c), A; dims=1)
    end
    return A
end

function count_cond_evals_3617(A, n, cond_calls::Base.RefValue{Int})
    i = 0
    @trace track_numbers = false while (cond_calls[] += 1; i < n)
        i += 1
        A = A .+ 1.0
    end
    return A
end

@testset "while_loop with plain Bool condition and track_numbers=false (#3617)" begin
    A = Reactant.to_rarray(ones(3, 2))
    w = Reactant.to_rarray(fill(0.5, 3))
    @test Array(@jit(argument_in_loop_3617(A, w, 2))) ≈ fill(2.0, 3, 2)
    @test Array(@jit(local_in_loop_3617(A, 2))) ≈ fill(49.0, 3, 2)

    c0 = Ref(0)
    @test Array(@jit(count_cond_evals_3617(A, 0, c0))) ≈ ones(3, 2)
    @test c0[] == 1

    c3 = Ref(0)
    @test Array(@jit(count_cond_evals_3617(A, 3, c3))) ≈ fill(4.0, 3, 2)
    @test c3[] == 4
end

function wrapped_carry_dropdims_4108(x)
    h = dropdims(copy(x); dims=2)
    @trace for i in 1:3
        h = dropdims(reshape(h, size(x)) .+ 1.0f0; dims=2)
    end
    return h
end

function wrapped_carry_dropdims_loss_4108(x)
    h = dropdims(copy(x); dims=2)
    @trace checkpointing = true for i in 1:4
        h = dropdims(reshape(h, size(x)) .* 2.0f0 .+ 1.0f0; dims=2)
    end
    return sum(h)
end

function wrapped_carry_dropdims_grad_4108(x)
    dx = Enzyme.make_zero(x)
    Enzyme.autodiff(Reverse, wrapped_carry_dropdims_loss_4108, Active, Duplicated(x, dx))
    return dx
end

function wrapped_carry_reshaped_view_4108(x)
    h = reshape(view(copy(x), 1:2, 1:2), 4)
    @trace for i in 1:3
        h = reshape(view(reshape(h, 2, 2) .+ 1.0f0, 1:2, 1:2), 4)
    end
    return h
end

function wrapped_carry_view_4108(x)
    h = view(copy(x), :, 1)
    @trace for i in 1:3
        h = view(reshape(h, size(x)) .+ 1.0f0, :, 1)
    end
    return h
end

function wrapped_carry_inplace_4108(x)
    p = copy(x)
    h = dropdims(p; dims=2)
    @trace for i in 1:3
        h .+= 1.0f0
    end
    return p, h
end

function wrapped_if_dropdims_4108(x)
    h = dropdims(copy(x); dims=2)
    @trace if sum(x) > 0.0f0
        h = dropdims(reshape(h, size(x)) .+ 1.0f0; dims=2)
    else
        h = dropdims(reshape(h, size(x)) .+ 2.0f0; dims=2)
    end
    return h
end

function wrapped_if_view_4108(x)
    h = view(copy(x), :, 1)
    @trace if sum(x) > 0.0f0
        h = view(reshape(h, size(x)) .+ 1.0f0, :, 1)
    else
        h = view(reshape(h, size(x)) .+ 2.0f0, :, 1)
    end
    return h
end

@trace function sum_first_row_4108(a)
    return sum(a[1, :])
end

function wrapped_cache_key_reshape_4108(x)
    return sum_first_row_4108(reshape(x, 2, 3)), sum_first_row_4108(reshape(x, 3, 2))
end

function wrapped_cache_key_view_4108(x)
    return sum_first_row_4108(view(x, 1:2, 1:2)), sum_first_row_4108(view(x, 1:2, 2:3))
end

@testset "Loop-carried and branched ReshapedArray / SubArray (#4108)" begin
    x = reshape(Float32[1, 2], 2, 1)
    rx = Reactant.to_rarray(x)

    res = @jit wrapped_carry_dropdims_4108(rx)
    @test res isa Base.ReshapedArray{Float32,1}
    @test Array(res) ≈ wrapped_carry_dropdims_4108(x)

    @test Array(@jit wrapped_carry_dropdims_grad_4108(rx)) ≈ fill(16.0f0, 2, 1)

    p_res, h_res = @jit wrapped_carry_inplace_4108(rx)
    @test Array(p_res) ≈ Float32[4.0; 5.0;;]
    @test Array(h_res) ≈ Float32[4.0, 5.0]

    v_res = @jit wrapped_carry_view_4108(rx)
    @test v_res isa SubArray{Float32,1}
    @test Array(v_res) ≈ wrapped_carry_view_4108(x)

    x2 = Float32[1 2; 3 4]
    rx2 = Reactant.to_rarray(x2)
    rv_res = @jit wrapped_carry_reshaped_view_4108(rx2)
    @test !isempty(rv_res.mi)
    @test Array(rv_res) ≈ wrapped_carry_reshaped_view_4108(x2)

    for xv in (x, -x)
        rxv = Reactant.to_rarray(xv)
        @test Array(@jit wrapped_if_dropdims_4108(rxv)) ≈ wrapped_if_dropdims_4108(xv)
        @test Array(@jit wrapped_if_view_4108(rxv)) ≈ wrapped_if_view_4108(xv)
    end

    x3 = Float32[1 2 3; 4 5 6]
    rx3 = Reactant.to_rarray(x3)
    r1, r2 = @jit wrapped_cache_key_reshape_4108(rx3)
    e1, e2 = wrapped_cache_key_reshape_4108(x3)
    @test r1 ≈ e1
    @test r2 ≈ e2

    v1, v2 = @jit wrapped_cache_key_view_4108(rx3)
    ev1, ev2 = wrapped_cache_key_view_4108(x3)
    @test v1 ≈ ev1
    @test v2 ≈ ev2
end
