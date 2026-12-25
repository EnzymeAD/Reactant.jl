using Reactant, Test, RecursiveArrayTools, LinearAlgebra, Random

const addressable_devices = Reactant.addressable_devices()

partitioned(a, b) = (ArrayPartition(a, b), NamedArrayPartition(; a, b))
parts(x::ArrayPartition) = x.x
parts(x::NamedArrayPartition) = parts(ArrayPartition(x))

@testset "ArrayPartition reductions" begin
    a, b = randn(Xoshiro(1), 6), randn(Xoshiro(2), 3, 2, 2)
    for (x, y) in zip(partitioned(a, b), partitioned(-a, 2 .* b))
        rx, ry = Reactant.to_rarray(x), Reactant.to_rarray(y)
        @test @jit(dot(rx, ry)) ≈ dot(x, y)
        @test @jit(norm(rx)) ≈ norm(x)
        @testset "norm, p = $p" for p in (1, 3, Inf, -Inf)
            @test @jit(norm(rx, p)) ≈ norm(x, p)
        end
        @test @jit(sum(rx)) ≈ sum(x)
        @test @jit(sum(abs2, rx)) ≈ sum(abs2, x)
        @test @jit(sum(rx .* ry)) ≈ sum(x .* y)
        @test @jit(maximum(rx)) ≈ maximum(x)
        @test @jit(mapreduce(abs, +, rx; init=1.0)) ≈ mapreduce(abs, +, x; init=1.0)
        @test @jit(sum(rx; dims=1)) ≈ sum(x; dims=1)
    end
end

@testset "ArrayPartition random numbers" begin
    for x in partitioned(zeros(1000), zeros(10, 10, 10))
        rx = Reactant.to_rarray(x)
        z = @jit randn!(Reactant.ReactantRNG(), similar(rx))
        @test z isa typeof(rx)
        zs = map(Array, parts(z))
        @test map(size, zs) == map(size, parts(x))
        @test all(
            z -> abs(sum(z) / length(z)) < 0.2 && 0.8 < sum(abs2, z) / length(z) < 1.2, zs
        )
        u = @jit rand!(Reactant.ReactantRNG(), similar(rx))
        @test all(z -> all(0 .<= Array(z) .<= 1), parts(u))
    end
end

noisy(rng, x) = x .+ randn!(rng, similar(x))

if length(addressable_devices) ≥ 4
    @testset "Sharded ArrayPartition" begin
        mesh = Sharding.Mesh(reshape(addressable_devices[1:4], 2, 2), (:x, :y))
        a, b = randn(Xoshiro(1), 8), randn(Xoshiro(2), 4, 2, 2)
        x = NamedArrayPartition(; a, b)
        rx = NamedArrayPartition(;
            a=Reactant.to_rarray(a; sharding=Sharding.Replicated(mesh)),
            b=Reactant.to_rarray(
                b; sharding=Sharding.NamedSharding(mesh, (nothing, :x, :y))
            ),
        )
        @test @jit(dot(rx, rx)) ≈ dot(x, x)
        @test @jit(norm(rx)) ≈ norm(x)
        z = @jit noisy(Reactant.ReactantRNG(), rx)
        @test z.b.sharding.sharding.partition_spec == rx.b.sharding.sharding.partition_spec
    end
end
