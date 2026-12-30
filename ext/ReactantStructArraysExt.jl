module ReactantStructArraysExt

using Adapt: Adapt
using Reactant: Reactant, ReactantKernelAdaptor
using ReactantCore: ReactantCore
using StructArrays: StructArrays

import StructArrays:
    StructArrayStyle,
    StructArray,
    index_type,
    components,
    createinstance,
    maybe_convert_elt,
    foreachfield
import Reactant:
    TraceMode, traced_type_inner, ReactantPrimitive, broadcast_to_size, TracedRNumber
import Reactant.TracedRArrayOverrides: AbstractReactantArrayStyle, _copy
import Base.Broadcast: Broadcasted

function __init__()
    Reactant.@skip_rewrite_func StructArrays.index_type
end

StructArrays.always_struct_broadcast(::AbstractReactantArrayStyle) = true

function Base.copy(
    bc::Broadcasted{StructArrays.StructArrayStyle{S,N}}
) where {S<:AbstractReactantArrayStyle,N}
    return _copy(bc)
end

function Reactant.broadcast_to_size(arg::StructArray{T}, rsize) where {T}
    new = Tuple((broadcast_to_size(c, rsize) for c in components(arg)))
    return StructArray{T}(new)
end

function Base.copyto!(
    dest::StructArray, bc::Base.Broadcast.Broadcasted{<:AbstractReactantArrayStyle}
)
    axes(dest) == axes(bc) || Broadcast.throwdm(axes(dest), axes(bc))
    isempty(dest) && return dest

    bc = Broadcast.preprocess(dest, bc)

    args = (Reactant.broadcast_to_size(Base.materialize(a), size(bc)) for a in bc.args)
    res = Reactant.TracedUtils.elem_apply_via_while_loop(
        bc.f, args...; track_numbers=Union{}
    )
    copyto!(dest, res)

    return dest
end

function Reactant.TracedRArrayOverrides._copyto!(
    dest::StructArray, bc::Base.Broadcast.Broadcasted{<:AbstractReactantArrayStyle}
)
    return copyto!(dest, bc)
end

function Base.copyto!(
    dest::Reactant.TracedRArray, bc::Broadcasted{StructArrayStyle{S,N}}
) where {S<:AbstractReactantArrayStyle,N}
    axes(dest) == axes(bc) || Broadcast.throwdm(axes(dest), axes(bc))
    isempty(dest) && return dest

    bc = Broadcast.preprocess(dest, bc)
    args = (Reactant.broadcast_to_size(Base.materialize(a), size(bc)) for a in bc.args)
    res = Reactant.TracedUtils.elem_apply_via_while_loop(
        bc.f, args...; track_numbers=Union{}
    )
    return copyto!(dest, res)
end

function alloc_sarr(bc, T)
    # Short circuit for Complex since in Reactant they are just a regular number
    T <: Complex && return similar(bc, T)
    asa = Base.Fix1(alloc_sarr, bc)
    if StructArrays.isnonemptystructtype(T)
        return StructArrays.buildfromschema(asa, T)
    else
        return similar(bc, T)
    end
end

function Base.similar(
    bc::Broadcasted{StructArrayStyle{S,N}}, ::Type{ElType}
) where {S<:AbstractReactantArrayStyle,N,ElType}
    bc′ = convert(Broadcasted{S}, bc)
    # It is possible that we have multiple broadcasted arguments
    return alloc_sarr(bc′, ElType)
end

const TracedOrInt = Union{Int,TracedRNumber{<:Integer}}

function Reactant.use_overlayed_version(s::StructArray)
    return Reactant.use_overlayed_version(components(s))
end

function _getstruct_col(col, I...)
    if col isa AbstractArray && Base.issingletontype(eltype(col))
        return eltype(col).instance
    end
    if col isa Reactant.TracedRArray
        return @inbounds Reactant.@allowscalar col[I...]
    end
    return @inbounds Reactant.@allowscalar Reactant.call_with_reactant(getindex, col, I...)
end
struct GetStructCol{Idx}
    I::Idx
end
(g::GetStructCol)(col) = _getstruct_col(col, g.I...)

Base.@propagate_inbounds function _traced_struct_getindex(
    x::StructArray{T}, idxs...
) where {T}
    @boundscheck checkbounds(x, idxs...)
    vals = StructArrays._mapcols(GetStructCol(idxs), components(x))
    return createinstance(T, vals...)
end

Base.@propagate_inbounds function StructArrays._getindex(
    x::StructArray, I1::TracedRNumber{<:Integer}, I::TracedRNumber{<:Integer}...
)
    return _traced_struct_getindex(x, I1, I...)
end

Reactant.@reactant_overlay function StructArrays._getindex(
    x::StructArray, I::Vararg{TracedOrInt}
)
    if Reactant.use_overlayed_version(x) || Reactant.use_overlayed_version(I)
        return _traced_struct_getindex(x, I...)
    else
        return Reactant.call_with_native(StructArrays._getindex, x, I...)
    end
end

function setstruct(col, val, I...)
    if col isa AbstractArray && Base.issingletontype(eltype(col))
        convert(eltype(col), val)
        return col
    end
    if col isa Reactant.TracedRArray
        return @inbounds Reactant.@allowscalar col[I...] = val
    end
    return @inbounds Reactant.@allowscalar Reactant.call_with_reactant(
        setindex!, col, val, I...
    )
end
struct SetStruct{T}
    I::T
end
(s::SetStruct)(col, val) = setstruct(col, val, s.I...)
(s::SetStruct)(vals) = s(vals...)

function _maybe_convert_traced_elt(::Type{T}, vals) where {T}
    vals isa T && return vals
    V = typeof(vals)
    # User-defined parametric structs (e.g. `MyStruct{Float64}` assigned into a
    # `StructArray{MyStruct{TracedRNumber{Float64}}}`) rarely define `convert` across type
    # parameters; let per-column `setindex!` promote each field instead.
    if !(T <: Union{Tuple,NamedTuple}) &&
        T isa DataType &&
        V isa DataType &&
        T.name === V.name
        return vals
    end
    return maybe_convert_elt(T, vals)
end

Base.@propagate_inbounds function _traced_struct_setindex!(
    s::StructArray{T}, vals, idxs...
) where {T}
    @boundscheck checkbounds(s, idxs...)
    valsT = _maybe_convert_traced_elt(T, vals)
    setter = SetStruct(idxs)
    foreachfield(setter, s, valsT)
    return s
end

Base.@propagate_inbounds function Base.setindex!(
    s::StructArray, vals, I1::TracedRNumber{<:Integer}, I::TracedRNumber{<:Integer}...
)
    return _traced_struct_setindex!(s, vals, I1, I...)
end

Reactant.@reactant_overlay function Base.setindex!(
    s::StructArray, vals, I::Vararg{TracedOrInt}
)
    if Reactant.use_overlayed_version(s) || Reactant.use_overlayed_version(I)
        return _traced_struct_setindex!(s, vals, I...)
    else
        return Reactant.call_with_native(Base.setindex!, s, vals, I...)
    end
end

const MRarr = Union{Reactant.AnyTracedRArray,Reactant.RArray}
getstruct(col, n, I...) = @inbounds Reactant.@allowscalar col[n][I...]
struct GetStruct{C,Idx}
    cols::C
    I::Idx
end
(g::GetStruct)(n) = getstruct(g.cols, n, g.I...)

function StructArrays.get_ith(cols::NamedTuple{N,<:NTuple{K,<:MRarr}}, I...) where {N,K}
    getter = GetStruct(cols, I)
    ith = ntuple(getter, Val(K))
    return ith
end

function StructArrays.get_ith(cols::NTuple{K,<:MRarr}, I...) where {K}
    getter = GetStruct(cols, I)
    ith = ntuple(getter, Val(K))
    return ith
end

function _unwrap_kernel_eltype_impl(@nospecialize(T))
    if T isa Core.TypeofVararg
        T2 = _unwrap_kernel_eltype_impl(T.T)
        T2 === T.T && return T
        return isdefined(T, :N) ? Vararg{T2,T.N} : Vararg{T2}
    end
    T isa Type || return T
    T === Union{} && return T
    if T isa Union
        a = _unwrap_kernel_eltype_impl(T.a)
        b = _unwrap_kernel_eltype_impl(T.b)
        return (a === T.a && b === T.b) ? T : Union{a,b}
    end
    if T isa UnionAll
        body = _unwrap_kernel_eltype_impl(T.body)
        return body === T.body ? T : UnionAll(T.var, body)
    end
    T isa DataType || return T
    if T <: ReactantCore.RNumber
        S = T
        while S.name !== ReactantCore.RNumber.body.name
            S = supertype(S)
        end
        return S.parameters[1]
    end
    isempty(T.parameters) && return T
    changed = false
    new_params = Vector{Any}(undef, length(T.parameters))
    for i in eachindex(T.parameters)
        p = T.parameters[i]
        p2 = _unwrap_kernel_eltype_impl(p)
        if p2 !== p
            changed = true
        end
        new_params[i] = p2
    end
    changed || return T
    return Core.apply_type(T.name.wrapper, new_params...)
end

@generated function _unwrap_kernel_eltype(::Type{T}) where {T}
    ET = _unwrap_kernel_eltype_impl(T)
    return :($ET)
end

# `StructArrays`'s generic `Adapt.adapt_structure` calls `replace_storage`, which asserts that
# every adapted component keeps its original element type (`TracedRNumber{T}`) and preserves
# `StructArray`'s element type unchanged. `ReactantKernelAdaptor` converts `TracedRArray{T}` to
# `CuTracedArray{T}` (whose eltype is `T`, not `TracedRNumber{T}`), so adapt each component
# directly and unwrap `RNumber` wrappers out of the element type.
function Adapt.adapt_structure(to::ReactantKernelAdaptor, s::StructArray{T}) where {T}
    cols = StructArrays._mapcols(Base.Fix1(Adapt.adapt, to), components(s))
    ET = _unwrap_kernel_eltype(T)
    return StructArray{ET}(cols)
end

Reactant._parent_type(T::Type{<:StructArray}) = T

function _try_traced_eltype(
    @nospecialize(ET::Type),
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    @nospecialize(runtime),
)
    try
        return traced_type_inner(
            ET, Dict{Type,Type}(), mode, track_numbers, sharding, runtime
        )
    catch err
        err isa Reactant.NoFieldMatchError && return ET
        rethrow()
    end
end

Base.@nospecializeinfer function Reactant.traced_type_inner(
    @nospecialize(prev::Type{StructArray{ET,N,C,I}}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    @nospecialize(runtime)
) where {ET,N,C,I}
    C_traced = traced_type_inner(C, seen, mode, track_numbers, sharding, runtime)
    ET_traced = if mode == Reactant.ArrayToConcrete && C_traced !== C
        _try_traced_eltype(ET, mode, Union{ReactantPrimitive,track_numbers}, sharding, runtime)
    elseif mode == Reactant.ConcreteToTraced
        et1 = _try_traced_eltype(ET, mode, track_numbers, sharding, runtime)
        if C_traced !== C
            _try_traced_eltype(
                et1,
                Reactant.TracedTrack,
                Union{ReactantPrimitive,track_numbers},
                sharding,
                runtime,
            )
        else
            et1
        end
    elseif mode == Reactant.TracedToConcrete
        _try_traced_eltype(ET, mode, Union{ReactantPrimitive,track_numbers}, sharding, runtime)
    elseif track_numbers === Union{}
        traced_type_inner(ET, seen, mode, track_numbers, sharding, runtime)
    else
        _try_traced_eltype(ET, mode, track_numbers, sharding, runtime)
    end
    return StructArray{ET_traced,N,C_traced,index_type(fieldtypes(C_traced))}
end

@inline function Reactant.traced_getfield(@nospecialize(obj::StructArray), field)
    return Base.getfield(obj, field)
end

# This is to tell StructArrays to leave these array types alone.
StructArrays.staticschema(::Type{<:Reactant.AnyTracedRArray}) = NamedTuple{()}
StructArrays.staticschema(::Type{<:Reactant.RArray}) = NamedTuple{()}
StructArrays.staticschema(::Type{<:ReactantCore.RNumber}) = NamedTuple{()}
# # Even though RNumbers we have fields we want them to be threated as empty structs
StructArrays.isnonemptystructtype(::Type{<:ReactantCore.RNumber}) = false
StructArrays.isnonemptystructtype(::Type{<:Reactant.TracedRArray}) = false
end
