module ReactantRecursiveArrayToolsExt

using Random: Random, AbstractRNG
using RecursiveArrayTools: ArrayPartition, NamedArrayPartition
using Reactant: Reactant, @reactant_overlay, TracedLinearAlgebra, TracedRArrayOverrides

const Partitioned = Union{ArrayPartition,NamedArrayPartition}

partitions(x::ArrayPartition) = x.x
partitions(x::NamedArrayPartition) = ArrayPartition(x).x

# The element type of a traced `ArrayPartition` is that of its untraced arrays, so the
# overlays look at the arrays it holds.
function Reactant.use_overlayed_version(x::Partitioned)
    return Reactant.use_overlayed_version(partitions(x))
end

function TracedRArrayOverrides.overloaded_mapreduce(
    @nospecialize(f), @nospecialize(op), A::Partitioned; dims=:, init=Base._InitialValue()
)
    dims isa Colon ||
        throw(ArgumentError("mapreduce over an ArrayPartition supports only `dims = :`"))
    parts = map(a -> TracedRArrayOverrides.overloaded_mapreduce(f, op, a), partitions(A))
    return init isa Base._InitialValue ? reduce(op, parts) : reduce(op, parts; init)
end

function TracedLinearAlgebra.overloaded_dot(x::Partitioned, y::Partitioned)
    return sum(map(TracedLinearAlgebra.overloaded_dot, partitions(x), partitions(y)))
end

for randfun! in (:rand!, :randn!, :randexp!)
    @eval @reactant_overlay function Random.$(randfun!)(rng::AbstractRNG, A::Partitioned)
        foreach(a -> Random.$(randfun!)(rng, a), partitions(A))
        return A
    end
end

end
