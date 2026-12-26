using Reactant, Test, RecursiveArrayTools, LinearAlgebra, Random

const addressable_devices = Reactant.addressable_devices()

partitioned(a, b) = (ArrayPartition(a, b), NamedArrayPartition(; a, b))
parts(x::ArrayPartition) = x.x
parts(x::NamedArrayPartition) = parts(ArrayPartition(x))

@testset "ArrayPartition tracing and element types" begin
    a, b = randn(Xoshiro(1), 6), randn(Xoshiro(2), 3, 2, 2)
    for x in partitioned(a, b)
        rx = Reactant.to_rarray(x)
        @test @jit(rx .+ rx) isa typeof(rx)
        @test @jit(copy(rx)) isa typeof(rx)
        @test @jit(zero(rx)) isa typeof(rx)
        m = @jit map(sin, rx)
        @test m isa typeof(rx)
        @test all(map((u, v) -> Array(u) ≈ map(sin, v), parts(m), parts(x)))
    end
end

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
        # RecursiveArrayTools ignores `dims` on ArrayPartition (and on NamedArrayPartition >= 4.8).
        @test @jit(sum(rx; dims=1)) ≈ sum(x)
    end

    # Mixed traced/untraced partitions, scalar partitions, and complex elements
    ap_mix = ArrayPartition(Reactant.to_rarray(a), b)
    ap_host = ArrayPartition(a, b)
    @test @jit(sum(ap_mix)) ≈ sum(ap_host)
    @test @jit(dot(ap_mix, ap_mix)) ≈ dot(ap_host, ap_host)
    @test @jit(norm(ap_mix)) ≈ norm(ap_host)

    ap_scalar = ArrayPartition(Reactant.to_rarray(a), 3.0)
    @test @jit(sum(ap_scalar)) ≈ sum(a) + 3.0
    @test @jit(dot(ap_scalar, ap_scalar)) ≈ dot(a, a) + 9.0

    ap_cplx = ArrayPartition(ComplexF64[1 + 2im, 3 - 4im], ComplexF64[5 + im 6 - 2im])
    rap_cplx = Reactant.to_rarray(ap_cplx)
    @test @jit(dot(rap_cplx, rap_cplx)) ≈ dot(ap_cplx, ap_cplx)
    @test @jit(norm(rap_cplx)) ≈ norm(ap_cplx)

    # `dot` shape / partition-layout edge cases
    rx2 = Reactant.to_rarray(ArrayPartition(ones(3), ones(3)))
    ry1 = Reactant.to_rarray(ArrayPartition(ones(3)))
    @test_throws DimensionMismatch @jit(dot(rx2, ry1))

    rx_split = Reactant.to_rarray(ArrayPartition(collect(1.0:6.0), collect(7.0:10.0)))
    ry_split = Reactant.to_rarray(
        ArrayPartition(collect(10.0:-1.0:8.0), collect(7.0:-1.0:1.0))
    )
    rv = Reactant.to_rarray(collect(10.0:-1.0:1.0))
    expected_dot = dot(collect(1.0:10.0), collect(10.0:-1.0:1.0))
    @test @jit(dot(rx_split, ry_split)) ≈ expected_dot
    @test @jit(dot(rx_split, rv)) ≈ expected_dot
    @test @jit(dot(rv, rx_split)) ≈ expected_dot
end

@testset "ArrayPartition random numbers" begin
    for x in partitioned(zeros(1000), zeros(10, 10, 10))
        rx = Reactant.to_rarray(x)
        rng = Reactant.ReactantRNG(Reactant.to_rarray(UInt64[1, 2]))
        z = @jit randn!(rng, similar(rx))
        @test z isa typeof(rx)
        zs = map(Array, parts(z))
        @test map(size, zs) == map(size, parts(x))
        @test vec(zs[1]) != vec(zs[2])
        @test all(
            z -> abs(sum(z) / length(z)) < 0.2 && 0.8 < sum(abs2, z) / length(z) < 1.2, zs
        )

        u = @jit rand!(Reactant.ReactantRNG(Reactant.to_rarray(UInt64[3, 4])), similar(rx))
        @test u isa typeof(rx)
        @test all(z -> all(0 .<= Array(z) .<= 1), parts(u))

        e = @jit randexp!(
            Reactant.ReactantRNG(Reactant.to_rarray(UInt64[5, 6])), similar(rx)
        )
        @test e isa typeof(rx)
        @test all(z -> all(Array(z) .>= 0), parts(e))

        # 1-arg forms on both `similar` and `copy` (which has eltype TracedRNumber)
        for fn! in (rand!, randn!, randexp!)
            f_sim(v) = fn!(similar(v))
            f_cpy(v) = fn!(copy(v))
            @test @jit(f_sim(rx)) isa typeof(rx)
            @test @jit(f_cpy(rx)) isa typeof(rx)
        end
    end

    # Untraced host ArrayPartition inside `@jit` keeps host RNG behavior
    function untraced_randn(r)
        x = ArrayPartition(zeros(4), zeros(4))
        randn!(Xoshiro(123), x)
        return r .+ x.x[1]
    end
    r4 = Reactant.to_rarray(zeros(4))
    @test Array(@jit(untraced_randn(r4))) == untraced_randn(zeros(4))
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
        @test eltype(z) === Float64
        @test z.b.sharding.sharding.partition_spec == rx.b.sharding.sharding.partition_spec
    end
end
