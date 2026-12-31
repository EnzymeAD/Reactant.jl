module ReactantRecursiveArrayToolsExt

using LinearAlgebra: LinearAlgebra
using Random: Random, AbstractRNG
using RecursiveArrayTools:
    RecursiveArrayTools, ArrayPartition, NamedArrayPartition, recursive_bottom_eltype
using Reactant: Reactant, @reactant_overlay, TracedLinearAlgebra, TracedRArrayOverrides
using ReactantCore: ReactantCore

const Partitioned = Union{ArrayPartition,NamedArrayPartition}
const TracedPartition{T} = Union{
    ArrayPartition{Reactant.TracedRNumber{T}},NamedArrayPartition{Reactant.TracedRNumber{T}}
}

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
    return NamedArrayPartition{eltype(A2),A2,NT}
end

# `names_to_indices` maps names to partition indices, so it is never traced.
Base.@nospecializeinfer function Reactant.make_tracer(
    seen,
    @nospecialize(prev::NamedArrayPartition),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Reactant.Sharding.NoSharding()),
    kwargs...,
)
    names_to_indices = getfield(prev, :names_to_indices)
    if mode == Reactant.TracedToTypes
        push!(path, Core.Typeof(prev), names_to_indices)
        Reactant.make_tracer(seen, ArrayPartition(prev), path, mode; sharding, kwargs...)
        return nothing
    end
    array_partition = Reactant.make_tracer(
        seen,
        ArrayPartition(prev),
        Reactant.append_path(path, 1),
        mode;
        sharding=getproperty(sharding, 1),
        kwargs...,
    )
    array_partition === ArrayPartition(prev) && return prev
    return NamedArrayPartition(array_partition, names_to_indices)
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

function Reactant.TracedUtils.set_mlir_data!(
    x::ArrayPartition{Reactant.TracedRNumber{T}}, data
) where {T}
    v = Reactant.TracedRArray{T}(data)
    offset = 0
    for a in x.x
        copyto!(a, reshape(v[(offset + 1):(offset + length(a))], size(a)))
        offset += length(a)
    end
    return x
end

function Reactant.TracedUtils.set_mlir_data!(
    x::NamedArrayPartition{Reactant.TracedRNumber{T}}, data
) where {T}
    Reactant.TracedUtils.set_mlir_data!(ArrayPartition(x), data)
    return x
end

for I in (AbstractArray, Reactant.TracedRNumber{Int}, Colon)
    @eval function Base.getindex(x::TracedPartition, i::$I)
        return ReactantCore.materialize_traced_array(x)[i]
    end
end

Base.collect(x::TracedPartition) = copy(ReactantCore.materialize_traced_array(x))

Base.extrema(x::TracedPartition) = (minimum(x), maximum(x))

# Tuple `==`, which RecursiveArrayTools uses on the parts, takes a traced `Bool` as `true`.
function Base.:(==)(x::TracedPartition, y::TracedPartition)
    px, py = partitions(x), partitions(y)
    return length(px) == length(py) && reduce(&, map(==, px, py))
end

# Part by part, as RecursiveArrayTools fills an `ArrayPartition`. Reactant's `fill!` for
# traced arrays is ambiguous with RecursiveArrayTools' for a traced number, and fills a
# `NamedArrayPartition` element by element.
function Base.fill!(A::TracedPartition, x)
    foreach(a -> fill!(a, x), partitions(A))
    return A
end

function Base.fill!(A::TracedPartition, x::Reactant.TracedRNumber)
    foreach(a -> fill!(a, x), partitions(A))
    return A
end

function Base.copyto!(dest::TracedPartition, src::TracedPartition)
    pd, ps = partitions(dest), partitions(src)
    if map(size, pd) == map(size, ps)
        foreach(copyto!, pd, ps)
    else
        copyto!(dest, ReactantCore.materialize_traced_array(src))
    end
    return dest
end

function Base.copyto!(dest::Reactant.TracedRArray, src::TracedPartition)
    return copyto!(dest, ReactantCore.materialize_traced_array(src))
end

const PartitionStyle = Union{
    RecursiveArrayTools.ArrayPartitionStyle,Broadcast.ArrayStyle{NamedArrayPartition}
}

# A traced number is a scalar of a partition's broadcast; any other traced array makes the
# broadcast dense, as a host array does in RecursiveArrayTools.
function Base.BroadcastStyle(
    s::PartitionStyle, ::TracedRArrayOverrides.AbstractReactantArrayStyle{0}
)
    return s
end
function Base.BroadcastStyle(
    ::PartitionStyle, s::TracedRArrayOverrides.AbstractReactantArrayStyle
)
    return s
end

# RecursiveArrayTools combines part styles in one order only, which conflicts for a traced
# partition broadcast with a host one.
function Base.BroadcastStyle(
    ::RecursiveArrayTools.ArrayPartitionStyle{A},
    ::RecursiveArrayTools.ArrayPartitionStyle{B},
) where {A,B<:TracedRArrayOverrides.AbstractReactantArrayStyle}
    return RecursiveArrayTools.ArrayPartitionStyle(Broadcast.result_style(A(), B()))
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
