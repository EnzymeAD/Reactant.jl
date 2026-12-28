using Reactant, Test

function buffer_equals(x, y)
    if x isa Reactant.ConcreteIFRTArray
        y.data.buffer == x.data.buffer
    elseif x isa Reactant.ConcretePJRTArray
        all(((x, y),) -> x == y, zip(x.data, y.data))
    else
        error("invalid array type $(typeof(x))")
    end
end

function copy_with_broadcast!(a, b)
    a .= b
    return nothing
end

mutable struct X{T}
    x::T
    y::T
end

function br_func!(x, z)
    x.x .= z
    x.y = x.x
    return nothing
end

function f!(x, j)
    x.x .= 2.0 .* x.x
    x.y = x.x
    j .= x.y
    return nothing
end

@testset "Buffer aliasing" begin
    x = Reactant.to_rarray(ones(10))
    y = similar(x)
    @jit copy_with_broadcast!(y, x)
    @test !buffer_equals(x, y)

    x = Reactant.to_rarray(ones(10))
    y = Reactant.to_rarray(ones(10))
    x = X(x, y)
    z = Reactant.to_rarray(ones(10))
    @jit br_func!(x, z)
    @test buffer_equals(x.x, x.y)
    @test !buffer_equals(x.x, z)

    x = Reactant.to_rarray(ones(10))
    y = Reactant.to_rarray(ones(10))
    z = Reactant.to_rarray(ones(10))
    x = X(x, y)
    @jit f!(x, z)
    @test buffer_equals(x.x, x.y)
    @test !buffer_equals(x.y, z)
end

mutable struct State{A}
    u::A
    u⁰::A
end

function step!(state)
    state.u⁰ .= state.u
    state.u = state.u .+ 1.0
    return nothing
end

@testset "Mutable struct aliasing" begin
    sz = 3

    state_v = State(fill(0.5, sz), fill(0.0, sz))
    step!(state_v)

    state_r = State(ConcreteRArray(fill(0.5, sz)), ConcreteRArray(fill(0.0, sz)))

    r_step! = Reactant.@compile step!(state_r)
    r_step!(state_r)

    @test state_v.u == Array(state_r.u)
    @test state_v.u⁰ == Array(state_r.u⁰)
end

# https://github.com/EnzymeAD/Reactant.jl/issues/3469
# `copyto!(dest, src)` between concrete arrays writes back `dest.data = copy(src.data)`. That
# device copy is asynchronous; if the resulting buffer is not paired with its ready future,
# `wait(dest)` is a no-op and the raw-pointer scalar indexing path races with the in-flight
# copy (lost writes, reads of uninitialized memory).
@testset "copyto! result is synchronized before scalar access" begin
    x = Reactant.to_rarray(zeros(Float32, 560, 33, 2))
    v = view(x, :, 9:16, :)
    src = Reactant.to_rarray(ones(Float32, 560, 33, 2))

    for _ in 1:10
        copyto!(x, src)
        if x isa Reactant.ConcretePJRTArray
            # the copy must be tracked by a future, so that `wait`/`synchronize` cover it
            for buf in x.data
                @test buf.future !== nothing
            end
        end
        # `buffer_on_cpu` is only defined for PJRT buffers
        if x isa Reactant.ConcretePJRTArray && Reactant.buffer_on_cpu(x)
            Reactant.@allowscalar for I in CartesianIndices(v)
                v[I] *= 3
            end
            @test all(==(3), Array(v))
            @test all(==(1), Array(view(x, :, 1:8, :)))
        end
    end
end

# An array shared by many immutable wrappers, as when every field of a model holds its own
# copy of an immutable grid that references the same metric arrays.
struct SharedWrapper{A}
    data::A
end

struct ManyWrappers{W,A}
    wrappers::W
    other::A
end

function scale_other!(m)
    m.other .*= 2
    return nothing
end

function scale_shared!(m)
    first(m.wrappers).data .*= 2
    return nothing
end

@testset "Write-back to an array reachable through many paths" begin
    shared = Reactant.to_rarray(ones(4))
    other = Reactant.to_rarray(ones(4))
    m = ManyWrappers(ntuple(_ -> SharedWrapper(shared), 64), other)

    compiled = @compile scale_other!(m)
    body = string(only(code_lowered(compiled, Tuple{typeof(m)})))
    # the shared array is written back once, not once per path to it
    @test count("traced_setfield!", body) < 8

    compiled(m)
    @test all(==(2), Array(m.other))
    @test all(==(1), Array(shared))
    @test all(w -> w.data === shared, m.wrappers)

    @jit scale_shared!(m)
    @test all(==(2), Array(shared))
    @test all(w -> w.data === shared, m.wrappers)
    @test all(w -> all(==(2), Array(w.data)), m.wrappers)
end

@testset "Write-back to an array reachable through many paths, from a closure" begin
    shared = Reactant.to_rarray(ones(4))
    other = Reactant.to_rarray(ones(4))
    m = ManyWrappers(ntuple(_ -> SharedWrapper(shared), 64), other)

    # A closure is traced as the first argument: the deduplication must resolve its paths too
    factor = 2
    scale_other_by!(m) = (m.other .*= factor; nothing)
    compiled = @compile scale_other_by!(m)
    body = string(only(code_lowered(compiled, Tuple{typeof(m)})))
    @test count("traced_setfield!", body) < 8

    compiled(m)
    @test all(==(2), Array(m.other))
    @test all(==(1), Array(shared))
    @test all(w -> w.data === shared, m.wrappers)

    scale_shared_by!(m) = (first(m.wrappers).data .*= factor; nothing)
    @jit scale_shared_by!(m)
    @test all(==(2), Array(shared))
    @test all(w -> w.data === shared, m.wrappers)
    @test all(w -> all(==(2), Array(w.data)), m.wrappers)
end

@testset "Eager op cache (fill!, copyto!, materialize_traced_array)" begin
    Reactant.clear_eager_op_cache!()

    a = Reactant.to_rarray(zeros(Float32, 4, 6))
    @test fill!(a, 1.5f0) === a
    @test Array(a) == fill(1.5f0, 4, 6)
    n1 = length(Reactant.EAGER_OP_CACHE)
    @test fill!(a, -2.25f0) === a
    @test Array(a) == fill(-2.25f0, 4, 6)
    @test length(Reactant.EAGER_OP_CACHE) == n1

    v = view(a, 2:3, 2:5)
    @test Array(v) == fill(-2.25f0, 2, 4)
    fill!(v, 9.0f0)
    nv = length(Reactant.EAGER_OP_CACHE)
    @test nv >= 1
    fill!(v, 8.0f0)
    @test length(Reactant.EAGER_OP_CACHE) == nv
    expected = fill(-2.25f0, 4, 6)
    expected[2:3, 2:5] .= 8.0f0
    @test Array(a) == expected

    ac = Reactant.to_rarray(ComplexF32[1+2im 3+4im; 5+6im 7+8im])
    adj = adjoint(ac)
    @test Array(adj) == adjoint(ComplexF32[1+2im 3+4im; 5+6im 7+8im])
    fill!(adj, 2.0f0 + 3.0f0im)
    @test Array(ac) == fill(2.0f0 - 3.0f0im, 2, 2)

    # Non-aliased and aliased copyto! must not collide in the cache
    x = Reactant.to_rarray(Float32[1, 2, 3, 4, 5, 6])
    y = Reactant.to_rarray(Float32[10, 20, 30, 40, 50, 60])
    copyto!(x, y)
    @test Array(x) == Float32[10, 20, 30, 40, 50, 60]
    copyto!(x, x)
    @test Array(x) == Float32[10, 20, 30, 40, 50, 60]

    Reactant.clear_eager_op_cache!()
    z1 = Reactant.to_rarray(Float32[1, 2, 3, 4])
    z2 = Reactant.to_rarray(Float32[9, 8, 7, 6])
    copyto!(z1, z1)
    @test Array(z1) == Float32[1, 2, 3, 4]
    copyto!(z1, z2)
    @test Array(z1) == Float32[9, 8, 7, 6]

    ov = Reactant.to_rarray(Float32[1, 2, 3, 4, 5, 6])
    copyto!(view(ov, 1:4), view(ov, 3:6))
    @test Array(ov) == Float32[3, 4, 5, 6, 5, 6]

    Reactant.clear_eager_op_cache!()
    @test isempty(Reactant.EAGER_OP_CACHE)
end
