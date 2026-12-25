# Keep `Reactant.TracedRNumber{T}` invariant (not `<:Reactant.TracedRNumber`) in `ReadOnly`
# parameters: a covariant bound matches `ReadOnly{Union{}, ...}`, which intersects
# `SparseArrays.ReadOnly{<:Integer, 1}` and invalidates `SparseArrays.nzrange` (and hundreds
# of downstream `Reactant` / `GPUCompiler` methods) whenever `ReactantSparseArraysExt` loads.
function Base.getindex(
    A::ReadOnly{Reactant.TracedRNumber{T},1}, inds::AbstractArray
) where {T}
    return getindex(parent(A), inds)
end

function Base.getindex(A::ReadOnly{Reactant.TracedRNumber{T},1}, ::Colon) where {T}
    return getindex(parent(A), :)
end

function Base.getindex(
    A::ReadOnly{Reactant.TracedRNumber{T}},
    i::Union{Integer,Reactant.TracedRNumber{<:Integer}},
) where {T}
    return getindex(parent(A), i)
end

function Base.getindex(
    A::ReadOnly{Reactant.TracedRNumber{T}}, inds::AbstractArray
) where {T}
    return getindex(parent(A), inds)
end

function Base.getindex(
    A::ReadOnly{Reactant.TracedRNumber{T},N}, idx::CartesianIndex{N}
) where {T,N}
    return getindex(parent(A), idx)
end

function Base.getindex(
    A::ReadOnly{Reactant.TracedRNumber{T},1}, idx::CartesianIndex{1}
) where {T}
    return getindex(parent(A), idx)
end

function Base.getindex(A::ReadOnly{Reactant.TracedRNumber{T}}, ::Colon) where {T}
    return getindex(parent(A), :)
end

function Base.getindex(
    x::ReadOnly{TracedRNumber{T},N},
    idx::Vararg{Union{Integer,Reactant.TracedRNumber{<:Integer}},N},
) where {T,N}
    return getindex(parent(x), idx...)
end

function Base.getindex(
    x::SparseArrays.ReadOnly{Reactant.TracedRNumber{T},1},
    idx::Union{Int64,Reactant.TracedRNumber{Int64}},
) where {T}
    return getindex(parent(x), idx)
end

function Base.getindex(
    x::SparseArrays.ReadOnly{Reactant.TracedRNumber{T},N},
    idx::Vararg{Union{Int64,Reactant.TracedRNumber{Int64}},N},
) where {T,N}
    return getindex(parent(x), idx...)
end
