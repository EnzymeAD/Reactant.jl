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

struct NestedLeaf{A}
    data::A
    pad::NTuple{8,Float64}
end

struct NestedGroup{T}
    leaves::T
end

mutable struct NestedModel{G}
    group::G
end

struct NestedOuter{M}
    model::M
end

mutable struct AliasPair{A}
    a::A
    b::A
end

@enum CSETestEnum cse_enum_a = 1 cse_enum_b = 2

mutable struct MixedEnumContainer{E,A}
    flag::E
    arr1::A
    arr2::A
end

function inc_nested!(o)
    for leaf in o.model.group.leaves
        leaf.data .+= 1.0f0
    end
    return nothing
end

function inc_single!(x)
    x .+= 1.0f0
    return nothing
end

function preserved_nested_return(o, other)
    other .+= 1.0f0
    return o.model.group.leaves
end

function swap_nested_pairs!(o)
    for p in o.model.group.leaves
        p.a, p.b = p.b, p.a
    end
    return nothing
end

function scale_and_alias_nested_pairs!(o)
    for p in o.model.group.leaves
        p.a .*= 2.0f0
        p.b = p.a
    end
    return nothing
end

function inc_nested_dict!(d)
    for v in d[:g1]
        v .+= 1.0f0
    end
    for v in d[:g2]
        v .+= 2.0f0
    end
    return nothing
end

function update_mixed_enum!(o, threshold)
    c = o.model.group
    Reactant.@trace if sum(c.arr1) > threshold
        c.flag = cse_enum_b
    end
    c.arr1 .+= 1.0f0
    c.arr2 .+= 2.0f0
    return nothing
end

@testset "Prefix-path CSE in thunk codegen" begin
    @testset "Shared prefixes in flatten and unflatten" begin
        n = 32
        leaves = ntuple(
            i -> NestedLeaf(Reactant.to_rarray(fill(Float32(i), 4)), ntuple(Float64, 8)), n
        )
        outer = NestedOuter(NestedModel(NestedGroup(leaves)))

        compiled = @compile inc_nested!(outer)
        body = string(
            Reactant.Compiler.__thunk_fwd_body_cache[Reactant.Compiler.get_tag(compiled)]
        )
        # Without CSE, 32 leaves at depth 5 emit 32*5 + 32*3 = 256 traced_getfield calls;
        # with CSE, the shared outer.model.group.leaves prefix is traversed once per phase.
        @test count("traced_getfield", body) < 120
        @test contains(body, "_flatten_path_")
        @test contains(body, "_unflatten_path_")

        compiled(outer)
        for i in 1:n
            @test all(==(Float32(i + 1)), Array(outer.model.group.leaves[i].data))
        end

        # Unshared single-argument paths should not emit unnecessary prefix temporaries
        x = Reactant.to_rarray(ones(Float32, 4))
        compiled_single = @compile inc_single!(x)
        body_single = string(
            Reactant.Compiler.__thunk_fwd_body_cache[Reactant.Compiler.get_tag(
                compiled_single
            )],
        )
        @test !contains(body_single, "_flatten_path_")
        @test !contains(body_single, "_unflatten_path_")
        compiled_single(x)
        @test all(==(2.0f0), Array(x))
    end

    @testset "Shared prefixes in preserved resultgen" begin
        n = 16
        leaves = ntuple(
            i -> NestedLeaf(Reactant.to_rarray(fill(Float32(i), 4)), ntuple(Float64, 8)), n
        )
        outer = NestedOuter(NestedModel(NestedGroup(leaves)))
        other = Reactant.to_rarray(zeros(Float32, 4))

        compiled = @compile preserved_nested_return(outer, other)
        body = string(
            Reactant.Compiler.__thunk_fwd_body_cache[Reactant.Compiler.get_tag(compiled)]
        )
        @test contains(body, "_resultgen_path_")

        res = compiled(outer, other)
        @test all(==(1.0f0), Array(other))
        for i in 1:n
            @test all(==(Float32(i)), Array(res[i].data))
        end
    end

    @testset "Shared prefixes in aliased pre- and post-execution reads and writes" begin
        n = 16
        pairs_pre = ntuple(
            i -> AliasPair(
                Reactant.to_rarray(fill(Float32(i), 4)),
                Reactant.to_rarray(fill(Float32(100 + i), 4)),
            ),
            n,
        )
        outer_pre = NestedOuter(NestedModel(NestedGroup(pairs_pre)))
        compiled_pre = @compile swap_nested_pairs!(outer_pre)
        body_pre = string(
            Reactant.Compiler.__thunk_fwd_body_cache[Reactant.Compiler.get_tag(
                compiled_pre
            )],
        )
        @test contains(body_pre, "_preread_path_")
        @test contains(body_pre, "_alias_write_path_")
        compiled_pre(outer_pre)
        for i in 1:n
            @test all(==(Float32(100 + i)), Array(outer_pre.model.group.leaves[i].a))
            @test all(==(Float32(i)), Array(outer_pre.model.group.leaves[i].b))
        end

        pairs_post = ntuple(
            i -> AliasPair(
                Reactant.to_rarray(fill(Float32(i), 4)),
                Reactant.to_rarray(fill(Float32(0), 4)),
            ),
            n,
        )
        outer_post = NestedOuter(NestedModel(NestedGroup(pairs_post)))
        compiled_post = @compile scale_and_alias_nested_pairs!(outer_post)
        body_post = string(
            Reactant.Compiler.__thunk_fwd_body_cache[Reactant.Compiler.get_tag(
                compiled_post
            )],
        )
        @test contains(body_post, "_unflatten_path_")
        compiled_post(outer_post)
        for i in 1:n
            @test all(==(Float32(2i)), Array(outer_post.model.group.leaves[i].a))
            @test all(==(Float32(2i)), Array(outer_post.model.group.leaves[i].b))
            @test buffer_equals(
                outer_post.model.group.leaves[i].a, outer_post.model.group.leaves[i].b
            )
        end
    end

    @testset "Dict and mixed TracedEnum + array containers" begin
        d = Dict(
            :g1 => ntuple(i -> Reactant.to_rarray(fill(Float32(i), 4)), 8),
            :g2 => ntuple(i -> Reactant.to_rarray(fill(Float32(10 + i), 4)), 8),
        )
        @jit inc_nested_dict!(d)
        for i in 1:8
            @test all(==(Float32(i + 1)), Array(d[:g1][i]))
            @test all(==(Float32(12 + i)), Array(d[:g2][i]))
        end

        for (threshold, expected) in ((1.0f0, cse_enum_b), (10.0f0, cse_enum_a))
            c = MixedEnumContainer(
                Reactant.to_rarray(cse_enum_a; track_numbers=Number),
                Reactant.to_rarray(ones(Float32, 4)),
                Reactant.to_rarray(ones(Float32, 4)),
            )
            outer_enum = NestedOuter(NestedModel(c))
            compiled_enum = @compile update_mixed_enum!(outer_enum, threshold)
            body_enum = string(
                Reactant.Compiler.__thunk_fwd_body_cache[Reactant.Compiler.get_tag(
                    compiled_enum
                )],
            )
            @test contains(body_enum, "traced_setfield_buffer_at_parent!")
            compiled_enum(outer_enum, threshold)
            @test outer_enum.model.group.flag == expected
            @test all(==(2.0f0), Array(outer_enum.model.group.arr1))
            @test all(==(3.0f0), Array(outer_enum.model.group.arr2))
        end
    end
end

@testset "traced_setfield! on Dict stores under the key" begin
    d = Dict{Symbol,Any}(:a => 1)
    Reactant.Compiler.traced_setfield!(d, :a, 2, ())
    @test d == Dict{Symbol,Any}(:a => 2)
    @test Reactant.Compiler.traced_getfield(d, :a) == 2
end
