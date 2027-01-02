using Test, Reactant
using Reactant: use_overlayed_version, TracedRNumber, TracedRArray

struct MockStruct{A}
    data::A
end

struct NarrowBox
    a::Union{Nothing,Int}
end

@noinline _narrow_add1(x::Int) = x + 1

function _test_isnothing_narrow(x::Union{Nothing,Int})
    if !isnothing(x)
        return _narrow_add1(x)
    end
    return 0
end

function _test_getproperty_narrow(b::NarrowBox)
    if b.a !== nothing
        return _narrow_add1(b.a)
    end
    return 0
end

function _rec_native_test(n::Int)
    return n <= 0 ? 0 : Reactant.call_with_native(_rec_native_test, n - 1) + 1
end
_invoke_rewritten_target(x) = x + 1

@testset "use_overlayed_version" begin
    # primitive types
    @test use_overlayed_version(Int(1)) == false
    @test use_overlayed_version(Float32(1.0)) == false
    @test use_overlayed_version(Float64(1.0)) == false
    @test use_overlayed_version(1.0 + 1.0im) == false

    # concrete types
    @test use_overlayed_version(ConcreteRArray([1])) == false
    @test use_overlayed_version(ConcreteRArray([1.0])) == false
    @test use_overlayed_version(ConcreteRNumber(1)) == false
    @test use_overlayed_version(ConcreteRNumber(1.0)) == false

    # traced types
    @test use_overlayed_version(TracedRNumber{Int}((), nothing)) == true
    @test use_overlayed_version(TracedRArray{Int,1}((), nothing, (4,))) == true

    # array types
    @test use_overlayed_version([1]) == false
    @test use_overlayed_version([ConcreteRArray([1])]) == false
    @test use_overlayed_version([TracedRNumber{Int}((), nothing)]) == true
    @test use_overlayed_version([TracedRArray{Int,1}((), nothing, (1,))]) == true
    @test use_overlayed_version(Vector{Union{}}(undef, 1)) == false

    # composed types
    @test use_overlayed_version(MockStruct(1)) == false
    @test use_overlayed_version(MockStruct([1])) == false
    @test use_overlayed_version(MockStruct(ConcreteRArray([1]))) == false
    @test use_overlayed_version(MockStruct(ConcreteRNumber(1))) == false
    @test use_overlayed_version(MockStruct(TracedRArray{Int,1}((), nothing, (4,)))) == true
    @test use_overlayed_version(MockStruct(TracedRNumber{Int}((), nothing))) == true
end

@testset "interpreter native handoff and type-valued arguments" begin
    # `Base._all` overlay delegates back to native `Base._all` via `call_with_native`;
    # inferring `call_with_native` under `ReactantInterpreter` re-enters the overlay and
    # mis-infers `TracedRNumber{Bool}`, turning `r && ...` into a TypeError on Julia 1.14.
    perm = (2, 1)
    iperm = (2, 1)
    checkit(x::Matrix{Float64}) = all(d -> iperm[perm[d]] == d, 1:2) && x[1, 1] > 0
    @test @jit(checkit([1.0 2.0; 3.0 4.0])) == true

    # Type-valued arguments (concrete, UnionAll, Union) arrive as `Core.TypeEgal{T}` on 1.14.
    @test @jit((x -> sin(x) + cos(x))(0.5)) ≈ sin(0.5) + cos(0.5)
    g(a, ::Type{T}) where {T} = a + one(T)
    @test @jit(g(2.0, Float64)) == 3.0
    h(::Type{T}, x) where {T} = T(x)
    @test @jit(h(Float32, 2.0)) == 2.0f0
    f_unionall(::Type{T}, x) where {T} = eltype(T) === Any ? x + 1.0 : x
    @test @jit(f_unionall(Vector, 3.0)) == 4.0
    f_union(::Type{T}, x) where {T} = T <: Real ? x + 2.0 : x
    @test @jit(f_union(Union{Float32,Float64}, 3.0)) == 5.0

    # `Core.invoke` on both non-rewritten and rewritten targets, and recursive `call_with_native`.
    test_inv(x) =
        Core.invoke(Base.identity, Tuple{Any}, x) +
        Core.invoke(_invoke_rewritten_target, Tuple{Any}, x)
    @test @jit(test_inv(2.0)) == 5.0
    @test @jit((x -> x + _rec_native_test(3))(2.0)) == 5.0

    # `@skip_rewrite_func` native handoff preserves Conditional/MustAlias narrowing.
    interp = Reactant.ReactantInterpreter(; world=Base.get_world_counter())
    for (fn, argT, check_narrow) in (
        (
            _test_isnothing_narrow,
            Tuple{Union{Nothing,Int}},
            isdefined(Core, :throw_methoderror),
        ),
        (
            _test_getproperty_narrow,
            Tuple{NarrowBox},
            isdefined(Core, :throw_methoderror) && isdefined(Core, :InterMustAlias),
        ),
    )
        ci, rt = only(code_typed(fn, argT; interp))
        @test rt === Int
        if check_narrow
            @test !any(
                s -> s isa Expr && s.head === :call && s.args[1] === Core.throw_methoderror,
                ci.code,
            )
        end
    end
end

_overlay_eligible(::String) = true
Reactant.@reactant_overlay _overlay_eligible(::Int) = true
_scale_if_applicable(x) = Core.applicable(_overlay_eligible, 1) ? 3x : 2x

mutable struct OverlayCounter
    @atomic value::Int
end

@noinline _combine_counter(x::Int, y::Int) = x + y
Reactant.@reactant_overlay _combine_counter(x::Int, y::Int) = x - y

function _update_and_scale(x)
    counter = OverlayCounter(5)
    update = @atomic counter.value _combine_counter 2
    return x * update.second
end

@static if isdefined(Core, :AtomicMemory) && isdefined(Core, :memoryrefmodify!)
    const _atomic_memory_ref = Core.memoryrefnew(AtomicMemory{Int}(undef, 1))

    function _update_memory_and_scale(x)
        update = Core.memoryrefmodify!(
            _atomic_memory_ref, _combine_counter, 2, :sequentially_consistent, true
        )
        return x * update.second
    end
end

@static if isdefined(Core, :modifyglobal!)
    global _atomic_global_counter::Int = 0

    function _update_global_and_scale(x)
        update = Core.modifyglobal!(
            @__MODULE__,
            :_atomic_global_counter,
            _combine_counter,
            2,
            :sequentially_consistent,
        )
        return x * update.second
    end
end

@testset "native builtin dispatch" begin
    x = ConcreteRNumber(4.0)
    @test @jit(_scale_if_applicable(x)) == 8.0
    @test @jit(_update_and_scale(x)) == 28.0
    @test @jit((x -> _overlay_eligible(1) ? 3x : 2x)(x)) == 12.0
    @test @jit((x -> x * _combine_counter(5, 2))(x)) == 12.0

    @static if isdefined(Core, :AtomicMemory) && isdefined(Core, :memoryrefmodify!)
        @testset "atomic memory update" begin
            for (initial, stored) in ((5, 7), (10, 12))
                Core.memoryrefset!(
                    _atomic_memory_ref, initial, :sequentially_consistent, true
                )
                @test @jit(_update_memory_and_scale(x)) == 4.0 * stored
                @test Core.memoryrefget(
                    _atomic_memory_ref, :sequentially_consistent, true
                ) == stored
            end
        end
    end

    @static if isdefined(Core, :modifyglobal!)
        @testset "atomic global update" begin
            for (initial, stored) in ((5, 7), (10, 12))
                global _atomic_global_counter = initial
                @test @jit(_update_global_and_scale(x)) == 4.0 * stored
                @test _atomic_global_counter == stored
            end
        end
    end
end
