using SpecialFunctions, ErrorFunctions, Reactant

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"

macro ≈(a, b)
    return quote
        isapprox($a, $b; atol=1e-14)
    end
end

@testset "gamma" begin
    @test SpecialFunctions.gamma(0.5) ≈ @jit(SpecialFunctions.gamma(ConcreteRNumber(0.5))) atol =
        1e-5 rtol = 1e-3
    @test SpecialFunctions.gamma(Int32(2)) ≈
        @jit(SpecialFunctions.gamma(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol = 1e-3
end

@testset "loggamma" begin
    @test SpecialFunctions.loggamma(0.5) ≈
        @jit(SpecialFunctions.loggamma(ConcreteRNumber(0.5))) atol = 1e-5 rtol = 1e-3
    @test SpecialFunctions.loggamma(Int32(2)) ≈
        @jit(SpecialFunctions.loggamma(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol = 1e-3
end

@testset "digamma" begin
    @test SpecialFunctions.digamma(0.5) ≈
        @jit(SpecialFunctions.digamma(ConcreteRNumber(0.5)))
    @test SpecialFunctions.digamma(Int32(2)) ≈
        @jit(SpecialFunctions.digamma(ConcreteRNumber(Int32(2))))
end

@testset "trigamma" begin
    @test SpecialFunctions.trigamma(0.5) ≈
        @jit(SpecialFunctions.trigamma(ConcreteRNumber(0.5)))
    @test SpecialFunctions.trigamma(Int32(2)) ≈
        @jit(SpecialFunctions.trigamma(ConcreteRNumber(Int32(2))))
end

@testset "beta" begin
    @test SpecialFunctions.beta(0.5, 0.6) ≈
        @jit(SpecialFunctions.beta(ConcreteRNumber(0.5), ConcreteRNumber(0.6)))
    @test SpecialFunctions.beta(Int32(2), Int32(4)) ≈
        @jit(SpecialFunctions.beta(ConcreteRNumber(Int32(2)), ConcreteRNumber(Int32(4))))
end

@testset "logbeta" begin
    @test SpecialFunctions.logbeta(0.5, 0.6) ≈
        @jit(SpecialFunctions.logbeta(ConcreteRNumber(0.5), ConcreteRNumber(0.6)))
    @test SpecialFunctions.logbeta(Int32(2), Int32(4)) ≈ @jit(
        SpecialFunctions.logbeta(ConcreteRNumber(Int32(2)), ConcreteRNumber(Int32(4)))
    )
end

@testset "$M" for M in (SpecialFunctions, ErrorFunctions)
    @testset "erf" begin
        @test M.erf(0.5) ≈ @jit(M.erf(ConcreteRNumber(0.5)))
        @test M.erf(Int32(2)) ≈ @jit(M.erf(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol =
            1e-3
    end

    @testset "erf with 2 arguments" begin
        @test M.erf(0.5, 0.6) ≈ @jit(M.erf(ConcreteRNumber(0.5), ConcreteRNumber(0.6)))
        @test M.erf(Int32(2), Int32(4)) ≈
            @jit(M.erf(ConcreteRNumber(Int32(2)), ConcreteRNumber(Int32(4)))) atol = 1e-5 rtol =
            1e-3
    end

    @testset "erfinv" begin
        @test M.erfinv(0.5) ≈ @jit(M.erfinv(ConcreteRNumber(0.5)))
        @test M.erfinv(Int32(0)) ≈ @jit(M.erfinv(ConcreteRNumber(Int32(0)))) atol = 1e-5 rtol =
            1e-3
    end

    @testset "erfc" begin
        @test M.erfc(0.5) ≈ @jit(M.erfc(ConcreteRNumber(0.5)))
        @test M.erfc(Int32(2)) ≈ @jit(M.erfc(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol =
            1e-3
    end

    @testset "erfcinv" begin
        @test M.erfcinv(0.5) ≈ @jit(M.erfcinv(ConcreteRNumber(0.5)))
        @test M.erfcinv(Int32(1)) ≈ @jit(M.erfcinv(ConcreteRNumber(Int32(1)))) atol = 1e-5 rtol =
            1e-3
    end

    @testset "logerf" begin
        @test M.logerf(0.5, 0.6) ≈
            @jit(M.logerf(ConcreteRNumber(0.5), ConcreteRNumber(0.6)))
        @test M.logerf(Int32(2), Int32(4)) ≈
            @jit(M.logerf(ConcreteRNumber(Int32(2)), ConcreteRNumber(Int32(4)))) atol = 1e-5 rtol =
            1e-3
    end

    @testset "erfcx" begin
        @test M.erfcx(0.5) ≈ @jit(M.erfcx(ConcreteRNumber(0.5)))
        @test M.erfcx(Int32(2)) ≈ @jit(M.erfcx(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol =
            1e-3
    end

    @testset "logerfc" begin
        @test M.logerfc(0.5) ≈ @jit(M.logerfc(ConcreteRNumber(0.5)))
        @test M.logerfc(Int32(2)) ≈ @jit(M.logerfc(ConcreteRNumber(Int32(2))))
    end

    @testset "logerfcx" begin
        @test M.logerfcx(0.5) ≈ @jit(M.logerfcx(ConcreteRNumber(0.5)))
        @test M.logerfcx(Int32(2)) ≈ @jit(M.logerfcx(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol =
            1e-3
    end
end

@testset "loggamma1p" begin
    @test SpecialFunctions.loggamma1p(0.5) ≈
        @jit SpecialFunctions.loggamma1p(ConcreteRNumber(0.5))
end

@testset "loggammadiv" begin
    @test SpecialFunctions.loggammadiv(Int32(150), Int32(20)) ≈
        @jit SpecialFunctions.loggammadiv(
        ConcreteRNumber(Int32(150)), ConcreteRNumber(Int32(20))
    )
end

@testset "zeta" begin
    s = Reactant.to_rarray([1.0, 2.0, 50.0])
    z = Reactant.to_rarray([1e-8, 0.001, 2.0])
    @test SpecialFunctions.zeta.(Array(s), Array(z)) ≈ @jit SpecialFunctions.zeta.(s, z)
end
