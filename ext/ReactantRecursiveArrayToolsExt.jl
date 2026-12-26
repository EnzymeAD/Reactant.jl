module ReactantRecursiveArrayToolsExt

using LinearAlgebra: LinearAlgebra
using Random: Random, AbstractRNG
using RecursiveArrayTools: ArrayPartition, NamedArrayPartition, recursive_bottom_eltype
using Reactant: Reactant, @reactant_overlay, TracedLinearAlgebra, TracedRArrayOverrides
using ReactantCore: ReactantCore

const Partitioned = Union{ArrayPartition,NamedArrayPartition}

partitions(x::ArrayPartition) = x.x
partitions(x::NamedArrayPartition) = ArrayPartition(x).x

Reactant._parent_type(T::Type{<:Partitioned}) = T

# Recompute the partition element type from its child arrays so `ConcreteToTraced` yields
# `TracedRNumber{T}` (matching `ArrayPartition(traced...)` and broadcast outputs) and
# `TracedToConcrete` unwraps back to `T` instead of leaking `ConcreteRNumber{T}`.
Base.@nospecializeinfer function Reactant.traced_type_inner(
    @nospecialize(_::Type{ArrayPartition{T,S}}),
    seen,
    @nospecialize(mode::Reactant.TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime),
) where {T,S}
    S2 = Reactant.traced_type_inner(S, seen, mode, track_numbers, ndevices, runtime)
    T2 =
        if (
            mode != Reactant.TracedToJAX &&
            S2 isa DataType &&
            !isempty(S2.parameters) &&
            !(last(S2.parameters) isa Core.TypeofVararg) &&
            !Base.has_free_typevars(S2)
        )
            promote_type(map(recursive_bottom_eltype, fieldtypes(S2))...)
        else
            Reactant.traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
        end
    return ArrayPartition{T2,S2}
end

Base.@nospecializeinfer function Reactant.traced_type_inner(
    @nospecialize(_::Type{NamedArrayPartition{T,A,NT}}),
    seen,
    @nospecialize(mode::Reactant.TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime),
) where {T,A,NT}
    A2 = Reactant.traced_type_inner(A, seen, mode, track_numbers, ndevices, runtime)
    NT2 = Reactant.traced_type_inner(NT, seen, mode, track_numbers, ndevices, runtime)
    return NamedArrayPartition{eltype(A2),A2,NT2}
end

# Fallback when `eltype(x)` is wider than `TracedRNumber` (e.g. heterogeneous `Any`).
function Reactant.use_overlayed_version(x::Partitioned)
    return Reactant.use_overlayed_version(partitions(x))
end

function _materialize_partition(a)
    a isa Number && return Reactant.promote_to(Reactant.TracedRArray, [a])
    return ReactantCore.materialize_traced_array(vec(a))
end

function ReactantCore.materialize_traced_array(x::Partitioned)
    parts = map(_materialize_partition, partitions(x))
    isempty(parts) && return Reactant.Ops.fill(zero(Reactant.unwrapped_eltype(x)), (0,))
    return length(parts) == 1 ? only(parts) : vcat(parts...)
end

function TracedRArrayOverrides.overloaded_map(f, A::ArrayPartition)
    return ArrayPartition(map(a -> Reactant.call_with_reactant(map, f, a), A.x))
end

function TracedRArrayOverrides.overloaded_map(f, A::NamedArrayPartition)
    return NamedArrayPartition(
        TracedRArrayOverrides.overloaded_map(f, ArrayPartition(A)),
        getfield(A, :names_to_indices),
    )
end

# Like RecursiveArrayTools' `mapreduce` on an `ArrayPartition`, this ignores `dims`.
function TracedRArrayOverrides.overloaded_mapreduce(
    @nospecialize(f), @nospecialize(op), A::Partitioned; dims=:, init=Base._InitialValue()
)
    parts = map(a -> Reactant.call_with_reactant(mapreduce, f, op, a), partitions(A))
    rop = Reactant.CallWithReactant(op)
    return init isa Base._InitialValue ? reduce(rop, parts) : reduce(rop, parts; init)
end

function TracedLinearAlgebra.overloaded_dot(x::Partitioned, y::Partitioned)
    if length(x) != length(y)
        throw(
            DimensionMismatch(
                lazy"x has length $(length(x)), but y has length $(length(y))"
            ),
        )
    end
    px, py = partitions(x), partitions(y)
    if length(px) == length(py) && all(map((a, b) -> length(a) == length(b), px, py))
        isempty(px) && return zero(promote_type(eltype(x), eltype(y)))
        return sum(
            map((a, b) -> Reactant.call_with_reactant(LinearAlgebra.dot, a, b), px, py)
        )
    end
    return TracedLinearAlgebra.overloaded_dot(
        ReactantCore.materialize_traced_array(x), ReactantCore.materialize_traced_array(y)
    )
end

for randfun! in (:rand!, :randn!, :randexp!)
    @eval begin
        @reactant_overlay function Random.$(randfun!)(rng::AbstractRNG, A::Partitioned)
            if Reactant.use_overlayed_version(A)
                foreach(partitions(A)) do a
                    if Reactant.use_overlayed_version(a)
                        Random.$(randfun!)(rng, a)
                    else
                        Reactant.call_with_native(Random.$(randfun!), rng, a)
                    end
                end
                return A
            end
            return Reactant.call_with_native(Random.$(randfun!), rng, A)
        end

        @reactant_overlay function Random.$(randfun!)(A::Partitioned)
            if Reactant.use_overlayed_version(A)
                return Random.$(randfun!)(Random.default_rng(), A)
            end
            return Reactant.call_with_native(Random.$(randfun!), A)
        end
    end
end

end
