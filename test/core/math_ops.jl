# Tests for mathematical operations
using Reactant, Test

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"
const RunningOnCUDA = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cuda"
const RunningOnCPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cpu"

sinexp(x) = sin(exp(x))
sinexpbc(x) = sinexp.(x)

@testset "Broadcast combined" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)

    r_res = sinexpbc(x)

    a = Reactant.to_rarray(x)

    c_res = @allowscalar sinexpbc(a)
    @test c_res isa ConcreteRArray
    @test c_res ≈ r_res
    @test @jit(sinexpbc(a)) ≈ r_res
end

bcast_cos(x) = cos.(x)

@testset "Basic cos" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 3, 2)
    c = Reactant.to_rarray(x)

    @test @jit(bcast_cos(c)) ≈ cos.(x)
end

@testset "Common Trig Functions" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 4, 16)[:, 1:7]
    x_ra = Reactant.to_rarray(x)

    @testset for fn in (sinpi, cospi, tanpi, sin, cos, tan)
        @test @jit(fn.(x_ra)) ≈ fn.(x)
        @test @jit(fn.(x_ra)) isa ConcreteRArray{Float32,2}
    end

    x2 = inv.(x)
    x2_ra = Reactant.to_rarray(x2)

    @testset for fn in (acscd, asecd)
        @test @jit(fn.(x2_ra)) ≈ fn.(x2)
        @test @jit(fn.(x2_ra)) isa ConcreteRArray{Float32,2}
    end

    xrad = deg2rad.(x)
    xrad_ra = Reactant.to_rarray(xrad)

    @testset for fn in (sind, cosd, tand, cscd, secd, cotd, asind, acosd, atand, acotd)
        @test @jit(fn.(xrad_ra)) ≈ fn.(xrad)
        @test @jit(fn.(xrad_ra)) isa ConcreteRArray{Float32,2}
    end

    yrad = Reactant.TestUtils.construct_test_array(Float32, 4, 16)[:, 3:9]
    yrad_ra = Reactant.to_rarray(yrad)

    @testset for fn in (atan, atand)
        @test @jit(fn.(yrad_ra, xrad_ra)) ≈ fn.(yrad, xrad)
        @test @jit(fn.(yrad_ra, xrad_ra)) isa ConcreteRArray{Float32,2}
    end

    x = 0.235f0
    x_ra = Reactant.to_rarray(x; track_numbers=Number)

    @testset for fn in (sinpi, cospi, tanpi, sin, cos, tan, asind, acosd, atand, acotd)
        @test @jit(fn.(x_ra)) ≈ fn.(x)
        @test @jit(fn.(x_ra)) isa ConcreteRNumber{Float32}
    end

    x2 = inv(x)
    x2_ra = Reactant.to_rarray(x2; track_numbers=Number)

    @testset for fn in (acscd, asecd)
        @test @jit(fn.(x2_ra)) ≈ fn.(x2)
        @test @jit(fn.(x2_ra)) isa ConcreteRNumber{Float32}
    end

    xrad = deg2rad(x)
    xrad_ra = Reactant.to_rarray(xrad; track_numbers=Number)

    @testset for fn in (sind, cosd, tand, cscd, secd, cotd)
        @test @jit(fn.(xrad_ra)) ≈ fn.(xrad)
        @test @jit(fn.(xrad_ra)) isa ConcreteRNumber{Float32}
    end

    @testset for fn in (sincospi, sincos)
        res = @jit fn(x_ra)
        @test res[1] ≈ fn(x)[1]
        @test res[2] ≈ fn(x)[2]
        @test res[1] isa ConcreteRNumber{Float32}
        @test res[2] isa ConcreteRNumber{Float32}
    end
    @testset for fn in (cispi, cis)
        res = @jit fn(x_ra)
        @test res ≈ fn(x)
        @test res isa ConcreteRNumber{Complex{Float32}}
    end

    @testset "sinc" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 4, 16)[:, 1:7]
        x_ra = Reactant.to_rarray(x)

        @test @jit(sinc.(x_ra)) ≈ sinc.(x)
        @test @jit(sinc.(x_ra)) isa ConcreteRArray{Float32,2}

        xz = ConcreteRNumber(0.0)
        xinf = ConcreteRNumber(Inf)
        @test @jit(sinc(ConcreteRNumber(0.0))) ≈ sinc(0.0)
        @test @jit(sinc(ConcreteRNumber(Inf))) ≈ sinc(Inf)

        # Complex test
        xc = Reactant.TestUtils.construct_test_array(ComplexF32, 4, 16)[:, 1:7]
        xc_ra = Reactant.to_rarray(xc)

        @test @jit(sinc.(xc_ra)) ≈ sinc.(xc)
        @test @jit(sinc.(xc_ra)) isa ConcreteRArray{ComplexF32,2}

        # Ensure we hit the small-argument branch
        xz0 = ComplexF32(1e-5 - 2e-5im)
        xz = ConcreteRNumber(xz0) # Below the threshold
        xinf = ConcreteRNumber(ComplexF32(Inf + 1im))
        @test @jit(sinc(xz)) ≈ sinc(xz0)
        @test @jit(sinc(xinf)) ≈ sinc(Inf + 1im)
    end

    @testset "angle" begin
        xc = ComplexF32[1 + 2im, -1 + 2im, -1 - 2im, 1 - 2im, -3 + 0im, 0 + 0im]
        xc_ra = Reactant.to_rarray(xc)
        @test @jit(angle.(xc_ra)) ≈ angle.(xc)
        @test @jit(angle.(xc_ra)) isa ConcreteRArray{Float32,1}
        @test @jit(angle(ConcreteRNumber(ComplexF64(-1, 0)))) ≈ π

        x = Float32[-2, -0.5, 0, 0.5, 2]
        x_ra = Reactant.to_rarray(x)
        @test @jit(angle.(x_ra)) ≈ angle.(x)
        @test @jit(angle.(x_ra)) isa ConcreteRArray{Float32,1}
    end
end

@testset "isfinite" begin
    x = Reactant.to_rarray([1.0, NaN, Inf, -Inf, NaN])
    @test @jit(isfinite.(x)) == [true, false, false, false, false]

    @test begin
        x = Reactant.to_rarray([1.0, NaN, Inf, -Inf, NaN] .* im)
        @jit(isfinite.(x)) == [true, false, false, false, false]
    end skip = RunningOnTPU
end

@testset "isnan" begin
    x = Reactant.to_rarray([1.0, NaN, Inf, -Inf, NaN])
    @test @jit(isnan.(x)) == [false, true, false, false, true]

    @test begin
        x = Reactant.to_rarray([1.0, NaN, Inf, -Inf, NaN] .* im)
        @jit(isnan.(x)) == [false, true, false, false, true]
    end skip = RunningOnTPU
end

@testset "isnan/isfinite" begin
    @test isnan(Reactant.to_rarray(NaN; track_numbers=Number))
    @test !isnan(Reactant.to_rarray(0.0; track_numbers=Number))
    @test isfinite(Reactant.to_rarray(0.0; track_numbers=Number))
    @test !isfinite(Reactant.to_rarray(Inf; track_numbers=Number))
end

@testset "isinf" begin
    @test Bool(@jit(isinf(ConcreteRNumber(Inf))))
    @test Bool(@jit(isinf(ConcreteRNumber(-Inf))))
    @test !Bool(@jit(isinf(ConcreteRNumber(2))))
    @test !Bool(@jit(isinf(ConcreteRNumber(2.0))))
    @test !Bool(@jit(isinf(ConcreteRNumber(true))))
end

@testset "ceil(T, x) traced" begin
    for x in (4.2313f0, -2.5f0, 7)
        for T in (Int32, Int64, Float32, Float64)
            r = @jit ceil(T, ConcreteRNumber(x))
            @test r isa ConcreteRNumber{T}
            @test Float64(r) == Float64(ceil(x))
        end
    end
    # `Int` (Int64) target with a Float32 input, scalar and broadcasted
    r = @jit ceil(Int, ConcreteRNumber(1.5f0))
    @test r isa ConcreteRNumber{Int}
    @test r == 2
    xs = Float32[1.5, -2.5, 3.0]
    xs_ra = Reactant.to_rarray(xs)
    @test Array(@jit(ceil.(Int, xs_ra))) == ceil.(Int, xs)
end

@testset "isinf/isnan/isfinite on concrete scalars" begin
    for x in (Inf, -Inf, NaN, 2.0, 2, true),
        xr in (ConcreteRNumber(x), ConcreteRArray(fill(x)))

        @test isinf(xr) === isinf(x)
        @test isnan(xr) === isnan(x)
        @test isfinite(xr) === isfinite(x)
    end
end

@testset "zero/one on concrete scalars" begin
    device = last(Reactant.devices())
    for x in (2.5, 0.0, -3, 1, true)
        xr = ConcreteRNumber(x; device)
        for f in (zero, one, oneunit, float)
            y = f(xr)
            @test y isa ConcreteRNumber
            @test Reactant.XLA.device(y) == Reactant.XLA.device(xr)
            @test Reactant.to_number(y) === f(x)
        end
        @test iszero(xr) === iszero(x)
        @test isone(xr) === isone(x)
    end
end

function result_or_error(f, x)
    try
        return f(x)
    catch e
        return typeof(e)
    end
end

@testset "host math on concrete scalars" begin
    # Outside `@jit`, functions of concrete numbers return host values
    for x in (0.5, -2.5f0, 3, true, ComplexF32(1, 2))
        xr = ConcreteRNumber(x)
        for f in (
            abs,
            abs2,
            -,
            inv,
            sign,
            conj,
            imag,
            eps,
            sqrt,
            cbrt,
            exp,
            exp2,
            expm1,
            log,
            log2,
            log10,
            log1p,
            sin,
            cos,
            tan,
            sinh,
            cosh,
            tanh,
            asin,
            acos,
            atan,
            asinh,
            acosh,
            atanh,
        )
            @test result_or_error(f, xr) === result_or_error(f, x)
        end
    end
    for x in (0.0, -0.0, -0.0f0, 1.0, -2.5f0, 3, true),
        xr in (ConcreteRNumber(x), ConcreteRArray(fill(x)))

        for f in (isinteger, signbit, iszero, isone)
            # On TPU, Float64(-0.0) is stored as a pair of Float32 values and
            # reconstructs on host transfer as Float64(-0.0f0) + Float64(+0.0f0) === +0.0.
            @test f(xr) === f(x) skip = (RunningOnTPU && x === -0.0 && f === signbit)
        end
    end
end

@testset "round/trunc/floor/ceil" begin
    for x in (4.2313f0, -2.5, 7)
        xr = ConcreteRNumber(x)
        for f in (round, trunc, floor, ceil)
            @test f(xr) === f(x)
            @test f(Int32, xr) === f(Int32, x)
            @test f(Integer, xr) === f(Integer, x)
            @test f(xr; digits=2) === f(x; digits=2)
            @test f(xr; sigdigits=2) === f(x; sigdigits=2)
            @test f(xr; digits=1, base=2) === f(x; digits=1, base=2)
        end
        for r in (RoundNearest, RoundNearestTiesAway, RoundUp, RoundDown, RoundToZero)
            @test round(xr, r) === round(x, r)
            @test round(xr, r; sigdigits=3) === round(x, r; sigdigits=3)
            # Julia 1.10 has no `round(::Type, ::Integer, ::RoundingMode)`
            x isa Integer || @test round(Int, xr, r) === round(Int, x, r)
        end
    end
end

@testset "isapprox" begin
    # `ConcreteRNumber` forwards `isapprox` straight to `Base` on the unwrapped
    # values (see the `AbstractConcreteNumber` methods in ConcreteRArray.jl), so
    # it never exercises `TracedRNumber`'s own `isapprox` method. Only calling
    # through `@jit` traces the comparison and hits the method under test.
    float_pairs = [
        (1.0, 1.0),                # exactly equal
        (1.0, 1.0 + 1e-12),        # within default rtol
        (1.0, 1.1),                # not close by default
        (0.0, 0.0),
        (0.0, 1e-20),
        (-5.0, -5.0000001),
        (1e10, 1e10 + 100.0),      # rtol-dominated at default tolerance
        (1.0f0, 1.0f0 + 1.0f-4),
        (1.0f0, 2.0f0),
        (NaN, NaN),
        (NaN, 1.0),
        (Inf, Inf),
        (Inf, -Inf),
        (-Inf, -Inf),
        (Inf, 1.0),
    ]

    kwargs_cases = [
        (;),
        (; atol=1.0),                 # atol>0 with no rtol must force rtol=0, like Base
        (; atol=200.0),
        (; atol=1e-6),
        (; rtol=1e-3),
        (; atol=1.0, rtol=1e-9),
        (; nans=true),
        (; nans=false),
        (; norm=abs2),
    ]

    @testset "traced vs traced: x=$x, y=$y, kwargs=$kwargs" for (x, y) in float_pairs,
        kwargs in kwargs_cases

        expected = isapprox(x, y; kwargs...)
        x_ra = Reactant.to_rarray(x; track_numbers=Number)
        y_ra = Reactant.to_rarray(y; track_numbers=Number)
        got = @jit isapprox(x_ra, y_ra; kwargs...)
        @test got isa ConcreteRNumber{Bool}
        # A TPU has no Float64 arithmetic: abs2(1e-20) = 1e-40 is below Float32's
        # smallest normal and flushes to zero there, so both sides of the
        # comparison become 0 and the two numbers test as approximately equal.
        @test Bool(got) == expected skip = (
            RunningOnTPU && (x, y) == (0.0, 1e-20) && haskey(kwargs, :norm)
        )
    end

    @testset "traced vs real: x=$x, y=$y" for (x, y) in float_pairs
        expected = isapprox(x, y)
        x_ra = Reactant.to_rarray(x; track_numbers=Number)
        @test Bool(@jit(isapprox(x_ra, y))) == expected
    end

    @testset "real vs traced: x=$x, y=$y" for (x, y) in float_pairs
        expected = isapprox(x, y)
        y_ra = Reactant.to_rarray(y; track_numbers=Number)
        @test Bool(@jit(isapprox(x, y_ra))) == expected
    end

    @testset "≈ operator" begin
        x_ra = Reactant.to_rarray(1.0; track_numbers=Number)
        y_ra = Reactant.to_rarray(1.0 + 1e-12; track_numbers=Number)
        z_ra = Reactant.to_rarray(2.0; track_numbers=Number)
        @test Bool(@jit(x_ra ≈ y_ra))
        @test !Bool(@jit(x_ra ≈ z_ra))
    end
end

@testset "mod and rem" begin
    a = [-1.1, 7.7, -3.3, 9.9, -5.5]
    b = [6.6, -2.2, -8.8, 4.4, -10.1]

    expected_mod = mod.(a, b)
    @test @jit(mod.(Reactant.to_rarray(a), Reactant.to_rarray(b))) ≈ expected_mod
    @test @jit(mod.(a, Reactant.to_rarray(b))) ≈ expected_mod
    @test @jit(mod.(Reactant.to_rarray(a), b)) ≈ expected_mod

    expected_rem = rem.(a, b)
    @test @jit(rem.(Reactant.to_rarray(a), Reactant.to_rarray(b))) ≈ expected_rem
    @test @jit(rem.(a, Reactant.to_rarray(b))) ≈ expected_rem
    @test @jit(rem.(Reactant.to_rarray(a), b)) ≈ expected_rem
end

@testset "rem2pi" begin
    a = [-1.1, 7.7, -3.3, 9.9, -5.5]

    @testset "$T" for (convfn, T) in [
        (identity, Float64), (x -> Float32.(x), Float32), (x -> floor.(Int32, x), Int32)
    ]
        if RunningOnTPU
            @warn "Skipping rem2pi test on TPU. F64 bitcast not supported on TPU"
            break
        end

        @testset for round_mode in
                     (Base.RoundUp, Base.RoundDown, Base.RoundNearest, Base.RoundToZero)
            a_ = convfn(a)
            expected_mod2pi = rem2pi.(a_, round_mode)
            reactant_mod2pi = @jit(rem2pi.(Reactant.to_rarray(a_), round_mode))
            @test reactant_mod2pi ≈ expected_mod2pi
            @test Reactant.unwrapped_eltype(reactant_mod2pi) == eltype(expected_mod2pi)
        end
    end
end

@testset "mod2pi" begin
    a = [-1.1, 7.7, -3.3, 9.9, -5.5]

    @testset "$T" for (convfn, T) in [
        (identity, Float64), (x -> Float32.(x), Float32), (x -> floor.(Int32, x), Int32)
    ]
        if RunningOnTPU
            @warn "Skipping rem2pi test on TPU. F64 bitcast not supported on TPU"
            break
        end

        a_ = convfn(a)
        expected_mod2pi = mod2pi.(a_)
        reactant_mod2pi = @jit(mod2pi.(Reactant.to_rarray(a_)))
        @test reactant_mod2pi ≈ expected_mod2pi
        @test Reactant.unwrapped_eltype(reactant_mod2pi) == eltype(expected_mod2pi)
    end
end

using Enzyme: Enzyme

rem2pi_bcast_2259(x, r) = rem2pi.(x, r)
mod2pi_bcast_2259(x) = mod2pi.(x)
rem2pi_sum_nearest_2259(x) = sum(rem2pi.(x, Base.RoundNearest))
rem2pi_grad_rev_2259(x) = Enzyme.gradient(Enzyme.Reverse, rem2pi_sum_nearest_2259, x)
rem2pi_grad_fwd_2259(x) = Enzyme.gradient(Enzyme.Forward, rem2pi_sum_nearest_2259, x)

@testset "rem2pi numerical stability (#2259)" begin
    if !RunningOnTPU && (!@isdefined(RunningOnMetal) || !RunningOnMetal)
        xs_f64 = Float64[
            0.0,
            -0.0,
            7 * Float64(π) / 4,
            9 * Float64(π) / 4,
            2 * Float64(π),
            -2 * Float64(π),
            397073.0 * (Float64(π) / 2),
            -397073.0 * (Float64(π) / 2),
            1.0e4,
            -1.0e5,
            1.0e6,
            1.0e8,
            -1.0e15,
            1.0e30,
            -1.0e100,
            1.0e300,
            6381956970095103.0 * 2.0^797,
            -6381956970095103.0 * 2.0^797,
            floatmax(Float64),
            -floatmax(Float64),
            Inf,
            -Inf,
            NaN,
        ]
        xs_ra = Reactant.to_rarray(xs_f64)
        for r in (Base.RoundNearest, Base.RoundToZero, Base.RoundDown, Base.RoundUp)
            expected = rem2pi.(xs_f64, r)
            got = Array(@jit(rem2pi_bcast_2259(xs_ra, r)))
            for i in eachindex(expected)
                if isnan(expected[i])
                    @test isnan(got[i])
                elseif iszero(expected[i])
                    @test signbit(got[i]) == signbit(expected[i])
                    @test iszero(got[i])
                else
                    @test isapprox(got[i], expected[i]; rtol=1e-15, atol=1e-15)
                end
            end
        end

        expected_mod = mod2pi.(xs_f64)
        got_mod = Array(@jit(mod2pi_bcast_2259(xs_ra)))
        for i in eachindex(expected_mod)
            if isnan(expected_mod[i])
                @test isnan(got_mod[i])
            else
                @test isapprox(got_mod[i], expected_mod[i]; rtol=1e-15, atol=1e-15)
            end
        end

        xs_f32 = Float32[1.0f5, -1.0f7, 1.0f20, -1.0f30, floatmax(Float32)]
        xs_f32_ra = Reactant.to_rarray(xs_f32)
        for r in (Base.RoundNearest, Base.RoundToZero, Base.RoundDown, Base.RoundUp)
            @test Array(@jit(rem2pi_bcast_2259(xs_f32_ra, r))) ≈ rem2pi.(xs_f32, r)
        end

        xs_i64 = Int64[0, 7, -19, 10_000_000, -123_456_789]
        xs_i64_ra = Reactant.to_rarray(xs_i64)
        @test Array(@jit(rem2pi_bcast_2259(xs_i64_ra, Base.RoundNearest))) ≈
            rem2pi.(xs_i64, Base.RoundNearest)

        pts = Float64[1.25, -12.34, 1.0e5, -1.0e12, 1.0e40]
        pts_ra = Reactant.to_rarray(pts)
        grad_rev = Array(only(@jit(rem2pi_grad_rev_2259(pts_ra))))
        grad_fwd = Array(only(@jit(rem2pi_grad_fwd_2259(pts_ra))))
        @test grad_rev ≈ ones(Float64, length(pts))
        @test grad_fwd ≈ ones(Float64, length(pts))
    end
end

@testset "xor" begin
    for a in (true, false), b in (true, false)
        @test @jit(xor(ConcreteRNumber(a), ConcreteRNumber(b))) == xor(a, b)
    end

    for (a, b) in Iterators.product((3, 0), (true, false))
        at = Reactant.to_rarray(a; track_numbers=Number)
        bt = Reactant.to_rarray(b; track_numbers=Number)

        @test @jit(xor(at, b)) == xor(a, b)
        @test @jit(xor(a, bt)) == xor(a, b)
        @test @jit(xor(at, bt)) == xor(a, b)
    end
end

@testset "signbit" begin
    @testset "$(typeof(x))" for x in (-4, -3.14, -0.0f0, 0.0, 0, 5, 6.28f0)
        @test @jit(signbit(ConcreteRNumber(x))) == signbit(x)
    end
end

@testset "copysign" begin
    @testset "$(typeof(a)) $(typeof(b))" for a in (-3.14, -2, 0.0, 2.71, 42),
        b in (-7, -0.57, -0.0, 1, 3.14)

        @test Reactant.to_number(@jit(copysign(ConcreteRNumber(a), ConcreteRNumber(b)))) ≈
            copysign(a, b)
    end
end

@testset "copysign/mod type check" begin
    x = ConcreteRNumber(Int32(5))
    y = ConcreteRNumber(Int32(3))
    @test @jit(copysign(x, y)) isa ConcreteRNumber{Int32}
    @test @jit(mod(x, y)) isa ConcreteRNumber{Int32}
end

@testset "mod1" begin
    x = collect(Int32, 1:12)
    y = Int32(10)

    @testset for xᵢ in x
        res = @jit mod1(ConcreteRNumber(xᵢ), ConcreteRNumber(y))
        @test res isa ConcreteRNumber{Int32}
        @test res == mod1(xᵢ, y)
    end
end

@testset "sign" begin
    x = collect(Float64, 0:0.01:1) .- 0.5
    x_ra = Reactant.to_rarray(x)
    @test Array(@jit(sign.(x_ra))) ≈ sign.(x)
end

@testset "/ on integers" begin
    @test @jit(/(ConcreteRNumber(2), ConcreteRNumber(4))) ≈ 0.5
    @test @jit(/(ConcreteRNumber(2), 4)) ≈ 0.5
    @test @jit(/(2, ConcreteRNumber(4))) ≈ 0.5
    @test @jit(/(2, ConcreteRNumber(Int32(4)))) ≈ 0.5
end

@testset "div" begin
    @test div(ConcreteRNumber(7), ConcreteRNumber(3)) == div(7, 3)
    @test div(ConcreteRNumber(7), 3) == div(7, 3)
    @test div(7, ConcreteRNumber(3)) == div(7, 3)
end

# https://github.com/EnzymeAD/Reactant.jl/issues/3823
@testset "integer div with rounding modes" begin
    x = vcat(collect(-9:9), typemin(Int), typemax(Int))
    x_ra = Reactant.to_rarray(x)
    @testset "$f, d=$d" for f in
                            (fld, cld, div, (a, b) -> div(a, b, RoundFromZero), mod, rem),
        d in (-8, -3, 3, 8)

        @test @jit(f.(x_ra, d)) == f.(x, d)
        @test @jit(f.(x_ra, Reactant.to_rarray(fill(d, length(x))))) ==
            f.(x, fill(d, length(x)))
    end
end

@testset "log10" begin
    x = collect(Float64, 1:10)
    x_ra = Reactant.to_rarray(x)
    @test Array(@jit(log10.(x_ra))) ≈ log10.(x)
end

@testset "log2" begin
    x = collect(Float64, 1:10)
    x_ra = Reactant.to_rarray(x)
    @test Array(@jit(log2.(x_ra))) ≈ log2.(x)
end

@testset for op in [round, ceil, floor]
    @testset "$(typeof(x)) : $(size(x))" for x in (
        Reactant.TestUtils.construct_test_array(Float32, 3, 3),
        Reactant.TestUtils.construct_test_array(Float64, 1),
    )
        intop = Base.Fix1(op, Int)
        x_ra = Reactant.to_rarray.(x; track_numbers=Number)

        @test @jit(op.(x_ra)) ≈ op.(x)
        @test @jit(intop.(x_ra)) ≈ intop.(x)
    end
end

@testset "round with RoundToZero" begin
    # Test with Float32 arrays
    x32 = Float32[-2.7, -2.3, -1.5, -0.9, 0.0, 0.9, 1.5, 2.3, 2.7]
    x32_ra = Reactant.to_rarray(x32)
    roundtozero32(arr) = round.(arr, RoundToZero)
    result32 = @jit(roundtozero32(x32_ra))
    expected32 = round.(x32, RoundToZero)
    @test result32 ≈ expected32
    @test result32 isa ConcreteRArray{Float32,1}
    @test sign.(Array(result32)) == sign.(expected32)

    # Test with Float64 arrays
    if !RunningOnTPU
        x64 = Float64[-2.7, -2.3, -1.5, -0.9, 0.0, 0.9, 1.5, 2.3, 2.7]
        x64_ra = Reactant.to_rarray(x64)
        roundtozero64(arr) = round.(arr, RoundToZero)
        result64 = @jit(roundtozero64(x64_ra))
        expected64 = round.(x64, RoundToZero)
        @test result64 ≈ expected64
        @test result64 isa ConcreteRArray{Float64,1}
        @test sign.(Array(result64)) == sign.(expected64)
    end

    # Test with scalar TracedRNumber (Float32)
    s32 = -3.7f0
    s32_ra = Reactant.to_rarray(s32; track_numbers=Number)
    roundtozero_scalar(x) = round(x, RoundToZero)
    result_s32 = @jit(roundtozero_scalar(s32_ra))
    expected_s32 = round(s32, RoundToZero)
    @test result_s32 ≈ expected_s32
    @test result_s32 isa ConcreteRNumber{Float32}
    @test sign(Reactant.to_number(result_s32)) == sign(expected_s32)

    # Test with scalar TracedRNumber (Float64)
    if !RunningOnTPU
        s64 = 5.9
        s64_ra = Reactant.to_rarray(s64; track_numbers=Number)
        result_s64 = @jit(roundtozero_scalar(s64_ra))
        expected_s64 = round(s64, RoundToZero)
        @test result_s64 ≈ expected_s64
        @test result_s64 isa ConcreteRNumber{Float64}
        @test sign(Reactant.to_number(result_s64)) == sign(expected_s64)
    end

    # Test edge case: values already integers
    already_int = Float32[-3.0, 0.0, 4.0]
    already_int_ra = Reactant.to_rarray(already_int)
    result_int = @jit(roundtozero32(already_int_ra))
    expected_int = round.(already_int, RoundToZero)
    @test result_int ≈ expected_int
    @test sign.(Array(result_int)) == sign.(expected_int)

    # Test edge case: very small values close to zero
    small_vals = Float32[-0.1, -0.001, 0.001, 0.1]
    small_vals_ra = Reactant.to_rarray(small_vals)
    result_small = @jit(roundtozero32(small_vals_ra))
    expected_small = round.(small_vals, RoundToZero)
    @test result_small ≈ expected_small
    @test sign.(Array(result_small)) == sign.(expected_small)
end

@testset "clamp" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 3)
    x_ra = Reactant.to_rarray(x)

    y = @jit(clamp!(x_ra, 0.0, 0.25))
    @allowscalar begin
        @test maximum(y) ≤ 0.25
        @test minimum(y) ≥ 0.0
        @test maximum(x_ra) == maximum(y)
        @test minimum(x_ra) == minimum(y)
    end

    x = Reactant.TestUtils.construct_test_array(Float64, 2, 3)
    x_ra = Reactant.to_rarray(x)

    y = @jit(clamp.(x_ra, 0.0, 0.25))
    @allowscalar begin
        @test maximum(y) ≤ 0.25
        @test minimum(y) ≥ 0.0
        @test x_ra ≈ x
    end

    x_ra = ConcreteRNumber(3.0)
    y = @jit(clamp(x_ra, 0.0, 0.25))
    @test y isa ConcreteRNumber{Float64}
end

@testset "clamp!" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 32, 32)
    x_ra = Reactant.to_rarray(x)
    @test @jit(clamp!(x_ra, 0.5, Inf32)) ≈ clamp!(x, 0.5, Inf32)
end

mulpi(x) = π * x

@testset "Irrational promotion" begin
    x = Reactant.to_rarray(ones(2))
    y = @jit mulpi(x)
    @test all(Array(y) .≈ π)
end

@testset "gcd" begin
    x = Reactant.to_rarray(UInt64(8); track_numbers=Integer)
    y = Reactant.to_rarray(UInt64(32); track_numbers=Integer)
    z = @jit gcd(x, y)
    @test z isa ConcreteRNumber{UInt64}
    @test z == 8
    @test y == 32
    @test x == 8

    xd, yd = @jit Base.divgcd(x, y)
    @test xd isa ConcreteRNumber{UInt64}
    @test yd isa ConcreteRNumber{UInt64}
    @test xd == 1
    @test yd == 4
end

@testset "hypot" begin
    x = ConcreteRNumber(3.0)
    y = ConcreteRNumber(4.0)
    @test @jit(hypot(x, y)) ≈ 5.0
    @test @jit(hypot(x, y)) isa ConcreteRNumber{Float64}

    # Mixed: one traced, one plain
    @test @jit(hypot(x, 4.0)) ≈ 5.0
    @test @jit(hypot(3.0, y)) ≈ 5.0

    # Zero edge case
    @test @jit(hypot(ConcreteRNumber(0.0), ConcreteRNumber(0.0))) ≈ 0.0

    # Large values that would overflow with naive x^2 + y^2
    large = ConcreteRNumber(floatmax(Float64) / 2)
    @test @jit(hypot(large, large)) ≈ large * sqrt(2)

    # Small values that would underflow with naive x^2 + y^2
    small = ConcreteRNumber(2 * nextfloat(0.0))
    @test @jit(hypot(small, small)) ≈ small * sqrt(2) broken = RunningOnCPU

    # Broadcast over arrays
    xs = Reactant.to_rarray([3.0, 5.0, 8.0])
    ys = Reactant.to_rarray([4.0, 12.0, 15.0])
    @test @jit(hypot.(xs, ys)) ≈ [5.0, 13.0, 17.0]
end

@testset "Traced Bool arithmetic follows Base" begin
    a = Reactant.to_rarray([1.0, -7.0, 8.0, 0.5])
    f(x, y) = ((x < -5.0) - (y > 5.0)) * 10
    g(x, y) = (x < 0.0) + (y > 5.0)
    h(x) = -(x < 0.0)
    k(x) = +(x < 0.0)
    @test Array(@jit(broadcast(f, a, a))) == f.(Array(a), Array(a))
    @test Array(@jit(broadcast(g, a, a))) == g.(Array(a), Array(a))
    @test Array(@jit(broadcast(h, a))) == h.(Array(a))
    @test Array(@jit(broadcast(k, a))) == k.(Array(a))
    @test eltype(@jit(broadcast(k, a))) == Int
end

@testset "fma" begin
    for T in (Float16, Float32, Float64)
        a = ConcreteRNumber(T(1.5))
        b = ConcreteRNumber(T(-2.25))
        c = ConcreteRNumber(T(0.75))
        res = @jit fma(a, b, c)
        @test res isa ConcreteRNumber{T}
        @test res ≈ fma(T(1.5), T(-2.25), T(0.75))
    end

    # Mixed traced/host arguments and promotion
    a32 = ConcreteRNumber(1.5f0)
    @test @jit(fma(a32, 2.0f0, 0.5f0)) ≈ fma(1.5f0, 2.0f0, 0.5f0)
    res64 = @jit fma(a32, 2.0, 3)
    @test res64 isa ConcreteRNumber{Float64}
    @test res64 ≈ fma(1.5, 2.0, 3.0)

    # Integer and Bool traced fma
    ai = ConcreteRNumber(Int32(3))
    bi = ConcreteRNumber(Int32(4))
    ci = ConcreteRNumber(Int32(5))
    @test @jit(fma(ai, bi, ci)) == Int32(17)
    @test @jit(fma(ConcreteRNumber(true), ConcreteRNumber(true), ConcreteRNumber(false))) ==
        1

    # Broadcast over arrays
    xs = Reactant.to_rarray(Float32[1.0, -2.5, 3.25])
    ys = Reactant.to_rarray(Float32[2.0, 3.0, -4.5])
    zs = Reactant.to_rarray(Float32[0.5, -1.5, 0.25])
    @test @jit(fma.(xs, ys, zs)) ≈ fma.(Array(xs), Array(ys), Array(zs))
end
