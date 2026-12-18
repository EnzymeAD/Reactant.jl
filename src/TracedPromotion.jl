# convert julia types to traced types
## Promote to a Traced Type
promote_to(::TracedRArray{T,N}, rhs) where {T,N} = promote_to(TracedRArray{T,N}, rhs)
promote_to(::TracedRNumber{T}, rhs) where {T} = promote_to(TracedRNumber{T}, rhs)

## Array types
function promote_to(::Type{TracedRArray}, rhs)
    return promote_to(TracedRArray{unwrapped_eltype(rhs),ndims(rhs)}, rhs)
end
function promote_to(::Type{TracedRArray{T}}, rhs) where {T}
    return promote_to(TracedRArray{T,ndims(rhs)}, rhs)
end

promote_to(::Type{<:TracedRArray{T,N}}, rhs::TracedRArray{T,N}) where {T,N} = rhs
function promote_to(::Type{<:TracedRArray{T,N}}, rhs::TracedRArray{T2,N}) where {T,T2,N}
    return @opcall convert(TracedRArray{T,N}, rhs)
end

function promote_to(
    ::Type{<:TracedRArray{T,N}}, rhs::AbstractArray{<:TracedRNumber,N}
) where {T,N}
    return @opcall convert(TracedRArray{T,N}, aos_to_soa(materialize_traced_array(rhs)))
end

function promote_to(::Type{<:TracedRArray{T,1}}, rhs::AbstractRange) where {T}
    return @opcall convert(TracedRArray{T,1}, materialize_traced_array(rhs))
end

function promote_to(::Type{<:TracedRArray{T,1}}, rhs::Base.OneTo) where {T}
    return promote_to(TracedRArray{T,1}, first(rhs):last(rhs))
end

function promote_to(::Type{<:TracedRArray{T,N}}, rhs::LinearAlgebra.Diagonal) where {T,N}
    return LinearAlgebra.diagm(promote_to(TracedRArray{T,1}, rhs.diag))
end

function promote_to(::Type{<:TracedRArray{T,N}}, rhs::AbstractArray{<:Any,N}) where {T,N}
    if ancestor(rhs) isa AnyTracedRArray
        return promote_to(TracedRArray{T,N}, materialize_traced_array(rhs))
    end
    ## fallback option, almost certainly will emit a really bad IR
    return promote_to(TracedRArray{T,N}, @opcall(constant(rhs)))
end

function promote_to(::Type{<:TracedRArray{T,N}}, rhs::Number) where {T,N}
    return promote_to(TracedRArray{T,N}, [rhs])
end

## Number types
function promote_to(::Type{TracedRNumber}, rhs)
    T = rhs isa AbstractIrrational ? Float64 : unwrapped_eltype(rhs)
    return promote_to(TracedRNumber{T}, rhs)
end

function promote_to(
    ::Type{TracedRNumber}, rhs::Union{Rational{T},TracedRational{T}}
) where {T}
    return promote_to(TracedRNumber{float(unwrapped_eltype(T))}, rhs)
end

promote_to(::Type{<:TracedRNumber{T}}, rhs::TracedRNumber{T}) where {T} = rhs
function promote_to(::Type{<:TracedRNumber{T}}, rhs::TracedRNumber{T2}) where {T,T2}
    return @opcall convert(TracedRNumber{T}, rhs)
end
function promote_to(
    ::Type{<:TracedRNumber{T}}, rhs::TracedRNumber{T2}
) where {T<:ReactantFloat8,T2}
    return @opcall convert(TracedRNumber{T}, rhs)
end

function promote_to(::Type{<:TracedRArray{T,0}}, rhs::TracedRNumber{T2}) where {T,T2}
    return TracedRArray{T,0}(
        (), TracedUtils.get_mlir_data(@opcall(convert(TracedRNumber{T}, rhs))), ()
    )
end
function promote_to(::Type{<:TracedRNumber{T}}, rhs::TracedRArray{T2,0}) where {T,T2}
    return TracedRNumber{T}(
        (), TracedUtils.get_mlir_data(@opcall(convert(TracedRArray{T,0}, rhs)))
    )
end

function promote_to(::Type{<:TracedRNumber{T}}, rhs::Number) where {T<:ReactantFloat8}
    res = @opcall(fill(rhs))
    return @opcall convert(
        TracedRNumber{T},
        TracedRNumber{unwrapped_eltype(res)}((), TracedUtils.get_mlir_data(res)),
    )
end

function promote_to(::Type{<:TracedRNumber{T}}, rhs::Number) where {T}
    return promote_to(TracedRNumber{T}, T(rhs))
end

function promote_to(::Type{<:TracedRNumber{T}}, rhs::T) where {T<:ReactantPrimitive}
    res = @opcall fill(rhs)
    return TracedRNumber{T}((), TracedUtils.get_mlir_data(res))
end

function ReactantCore.promote_to_traced(x)
    return promote_to(TracedRNumber{unwrapped_eltype(typeof(x))}, x)
end

function _all_identical_untraced(arg::AbstractArray)
    isempty(arg) && return false
    first_val = @allowscalar first(arg)
    ReactantCore.is_traced(first_val) && return false
    for x in arg
        x === first_val || return false
    end
    return true
end

## Promote to a Traced Type and broadcast to a given size
function broadcast_to_size(arg::AbstractArray, rsize)
    if !(eltype(arg) <: Union{ReactantPrimitive,RNumber,TracedRNumber})
        if _all_identical_untraced(arg)
            return Ref(@allowscalar first(arg))
        end
        rsize_tup = Tuple(rsize)
        if size(arg) == rsize_tup
            return arg
        end
        out = Array{eltype(arg),length(rsize_tup)}(undef, rsize_tup)
        ext = Broadcast.extrude(arg)
        for I in CartesianIndices(rsize_tup)
            @inbounds out[I] = @allowscalar ext[I]
        end
        return out
    end
    return broadcast_to_size(promote_to(TracedRArray, arg), rsize)
end

function broadcast_to_size(arg::Number, rsize)
    return broadcast_to_size(promote_to(TracedRNumber, arg), rsize)
end

broadcast_to_size(arg::TracedRNumber, ::Tuple{}) = arg
broadcast_to_size(arg::TracedRNumber, rsize) = @opcall fill(arg, collect(Int64, rsize))

function broadcast_to_size(arg::TracedRArray, rsize)
    return @opcall broadcast_in_dim(
        arg, collect(Int64, 1:ndims(arg)), collect(Int64, rsize)
    )
end

function broadcast_to_size(arg::Broadcast.Extruded, rsize)
    rsize2 = (keep ? rsizev : 1 for (keep, rsizev) in zip(arg.keeps, rsize))
    return broadcast_to_size(broadcast_to_size(arg.x, rsize2), rsize)
end

broadcast_to_size(arg::Base.RefValue, rsize) = arg
broadcast_to_size(arg, rsize) = Ref(arg)
