module TracedRArrayOverrides

using Base: Broadcast
using Base.Broadcast: Broadcasted, AbstractArrayStyle, instantiate

using ..Reactant: Reactant, TracedRArray, TracedRNumber, AnyTracedRArray, AnyTracedRVector
using ..Reactant: MLIR, unwrapped_eltype
using ..Ops: @opcall
using ..TracedUtils:
    TracedUtils, get_mlir_data, set_mlir_data!, get_paths, materialize_traced_array

using ReactantCore: ReactantCore
using GPUArraysCore: GPUArraysCore, @allowscalar

__lt(::Base.Order.ForwardOrdering, a, b) = isless.(a, b)
__lt(o::Base.Order.ReverseOrdering, a, b) = __lt(o.fwd, b, a)
__lt(o::Base.Order.By, a, b) = __lt(o.order, o.by.(a), o.by.(b))
__lt(o::Base.Order.Lt, a, b) = o.lt.(a, b)

ReactantCore.is_traced(::TracedRArray, _) = true
ReactantCore.is_traced(::TracedRArray) = true

Base.strides(x::TracedRArray) = Base.size_to_strides(1, size(x)...)

Base.IndexStyle(::Type{<:TracedRArray}) = Base.IndexLinear()

Base.elsize(::Type{<:TracedRArray{T,N}}) where {T,N} = sizeof(T)

# This is required otherwise we will copy a tracedrarray each time
# we use it
Base.convert(T::Type{<:TracedRArray}, x::AbstractArray) = Reactant.promote_to(T, x)

# Base.complex
Base.complex(x::TracedRArray{<:Real}) = complex.(x)
Base.complex(x::TracedRArray{<:Complex}) = x

function Base.deepcopy_internal(x::TracedRArray, stackdict::IdDict)
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end
    y = copy(x)
    stackdict[x] = y
    return y
end

TracedRArray{T,N}(x::AbstractArray) where {T,N} = convert(TracedRArray{T,N}, x)

Base.Tuple(x::TracedRArray) = ntuple(Base.Fix1(getindex, x), length(x))

Base.size(x::TracedRArray) = x.shape
function Base.size(x::TracedRArray, i::Integer)
    if i > ndims(x)
        1
    else
        x.shape[i]
    end
end

function Base.size(x::TracedRArray, i::TracedRNumber{<:Integer})
    return @allowscalar ifelse(
        i > ndims(x), 1, getindex(@opcall(constant([x.shape...])), i)
    )
end

Base.collect(x::TracedRArray) = copy(x)
Base.collect(x::SubArray{<:TracedRNumber,<:Any,<:TracedRArray}) = copy(x)

function Base.copy(A::TracedRArray{T,N}) where {T,N}
    return TracedRArray{T,N}((), get_mlir_data(A), size(A))
end

function Base.similar(::TracedRArray, ::Type{T}, dims::Dims{N}) where {T,N}
    return (@opcall fill(
        zero(unwrapped_eltype(T)), dims
    ))::TracedRArray{unwrapped_eltype(T),N}
end

function Base.similar(::Type{<:TracedRArray{T}}, dims::Dims{N}) where {T,N}
    return (@opcall fill(zero(T), dims))::TracedRArray{T,N}
end

function Base.show(io::IOty, X::AnyTracedRArray) where {IOty<:Union{IO,IOContext}}
    print(io, Core.Typeof(X), "(")
    parent(X) !== X && Base.show(io, parent(X))
    return print(io, ")")
end

function Base.show(io::IOty, X::TracedRArray{T,N}) where {T,N,IOty<:Union{IO,IOContext}}
    return print(
        io, "TracedRArray{", T, ",", N, "N}(", get_paths(X), ", size=", size(X), ")"
    )
end

for (jlop, _, _, merge) in
    ((:(Base.:(==)), :compare, "EQ", :all), (:(Base.:(!=)), :compare, "NE", :any))
    @eval function $jlop(
        @nospecialize(lhs::TracedRArray{T,N}), @nospecialize(rhs::TracedRArray{T,N})
    ) where {T,N}
        elems = $(jlop).(lhs, rhs)
        return N == 0 ? elems : $(merge)(elems)
    end
end

# Override _parentsmatch to avoid pointer comparisons during tracing
# Direct TracedRArray comparisons - they don't alias unless they're the same object
Base._parentsmatch(A::TracedRArray, B::TracedRArray) = A === B
# A TracedRArray and a regular Array can never share memory, so they never alias.
# Without this, the default DenseArray/StridedArray methods call pointer() which
# isn't defined for TracedRArray, causing "conversion to pointer not defined"
# errors when @views creates SubArray wrappers that trigger broadcast alias checking.
Base._parentsmatch(::TracedRArray, ::AbstractArray) = false
Base._parentsmatch(::AbstractArray, ::TracedRArray) = false
# Resolve method ambiguities with Base's DenseArray and StridedArray specializations
Base._parentsmatch(::TracedRArray, ::DenseArray) = false
Base._parentsmatch(::DenseArray, ::TracedRArray) = false
Base._parentsmatch(::TracedRArray, ::StridedArray) = false
Base._parentsmatch(::StridedArray, ::TracedRArray) = false
# ReshapedArray comparisons - check if they share the same parent (more specific than StridedArray)
function Base._parentsmatch(
    A::Base.ReshapedArray{
        <:TracedRNumber,
        <:Any,
        <:Union{TracedRArray,SubArray{<:TracedRNumber,<:Any,<:TracedRArray}},
    },
    B::Base.ReshapedArray{
        <:TracedRNumber,
        <:Any,
        <:Union{TracedRArray,SubArray{<:TracedRNumber,<:Any,<:TracedRArray}},
    },
)
    return Base._parentsmatch(parent(A), parent(B))
end

function __default_init(
    ::Type{T}, ::Union{typeof(Base.min),typeof(Base.FastMath.min_fast)}
) where {T}
    return Reactant.promote_to(TracedRNumber{T}, typemax(T))
end
function __default_init(
    ::Type{T}, ::Union{typeof(Base.max),typeof(Base.FastMath.max_fast)}
) where {T}
    return Reactant.promote_to(TracedRNumber{T}, typemin(T))
end
function __default_init(::Type{T}, op::F) where {T,F}
    return Reactant.promote_to(TracedRNumber, Base.reduce_empty(Base.BottomRF(op), T))
end

function __default_init(
    T::Type{<:Reactant.ReactantFloat8},
    ::Union{typeof(Base.min),typeof(Base.FastMath.min_fast)},
)
    return Reactant.promote_to(TracedRNumber{T}, typemax(Float16))
end
function __default_init(
    T::Type{<:Reactant.ReactantFloat8},
    ::Union{typeof(Base.max),typeof(Base.FastMath.max_fast)},
)
    return Reactant.promote_to(TracedRNumber{T}, typemin(Float16))
end
function __default_init(T::Type{<:Reactant.ReactantFloat8}, op::F) where {F}
    return Reactant.promote_to(TracedRNumber{T}, __default_init(Float16, op))
end

struct _MaterializeSliceResult{F}
    f::F
end

function (m::_MaterializeSliceResult)(x)
    res = m.f(x)
    if res isa TracedRNumber || res isa TracedRArray
        return res
    elseif res isa AnyTracedRArray
        return materialize_traced_array(res)
    elseif res isa Reactant.ReactantPrimitive
        return Reactant.promote_to(TracedRNumber, res)
    elseif res isa AbstractArray{<:Reactant.ReactantPrimitive}
        return TracedUtils.promote_to(TracedRArray, res)
    end
    return res
end

function _elementwise_array_reduction_op(op)
    if op === Base.:+ || op === Base.add_sum
        return op
    elseif op isa Base.Broadcast.BroadcastFunction
        sf = op.f
        if (
            sf === Base.:+ ||
            sf === Base.add_sum ||
            sf === Base.:* ||
            sf === Base.mul_prod ||
            sf === Base.min ||
            sf === Base.max ||
            sf === Base.:& ||
            sf === Base.:| ||
            sf === Base.FastMath.add_fast ||
            sf === Base.FastMath.mul_fast ||
            sf === Base.FastMath.min_fast ||
            sf === Base.FastMath.max_fast
        )
            return sf
        end
    end
    return nothing
end

function _normalize_container_dims(dims, M::Int)
    raw = if dims isa Integer
        Int64[dims]
    elseif dims isa Vector{Int64}
        dims
    else
        collect(Int64, dims)
    end
    return sort!(unique(Int64[d for d in raw if 1 <= d <= M]))
end

function _unrolled_reduce(@nospecialize(op), arr; dims=:, init=Base._InitialValue())
    wrapped_op = Reactant.CallWithReactant(op)
    if dims isa Colon
        return foldl(wrapped_op, arr; init)
    end
    @assert arr isa AbstractArray "dims not supported for mapreduce currently."
    M = ndims(arr)
    reduce_dims = _normalize_container_dims(dims, M)
    out_shape = ntuple(d -> d in reduce_dims ? 1 : size(arr, d), M)
    return [
        let idx = ntuple(d -> d in reduce_dims ? Colon() : I[d], M)
            foldl(wrapped_op, view(arr, idx...); init)
        end for I in CartesianIndices(out_shape)
    ]
end

function _try_batch_map_slices(
    @nospecialize(f), px_perm::TracedRArray{T,N}, batch_shape::Vector{Int64}
) where {T,N}
    B = length(batch_shape)
    slice_shape = Int64[size(px_perm, i) for i in (B + 1):N]

    if f === identity
        return px_perm, false, slice_shape
    end

    if B == 0
        res = Reactant.call_with_reactant(_MaterializeSliceResult(f), px_perm)
        if res isa TracedRNumber
            arr = TracedRArray{unwrapped_eltype(res),0}((), get_mlir_data(res), ())
            return arr, true, Int64[]
        elseif res isa TracedRArray
            return res, false, collect(Int64, size(res))
        end
        return nothing
    end

    wrapped_f = _MaterializeSliceResult(f)
    sample_input = @opcall fill(zero(unwrapped_eltype(px_perm)), slice_shape)
    argprefix = gensym("batcharg")
    mlir_fn_res = Reactant.TracedUtils.make_mlir_fn(
        wrapped_f,
        (sample_input,),
        (),
        "unbatched_" * string(f),
        false;
        args_in_result=:result,
        do_transpose=false,
        argprefix,
    )

    if (
        length(mlir_fn_res.linear_results) != 1 ||
        !isempty(mlir_fn_res.mutated_args) ||
        !(mlir_fn_res.result isa TracedRNumber || mlir_fn_res.result isa TracedRArray)
    )
        return nothing
    end

    func = mlir_fn_res.f
    @assert MLIR.IR.nregions(func) == 1

    if mlir_fn_res.fnwrapped
        final_inputs = TracedRArray[]
        seenargs = Reactant.OrderedIdDict()
        Reactant.make_tracer(
            seenargs, wrapped_f, (argprefix, 1), Reactant.TracedSetPath; toscalar=false
        )
        for (_, v) in seenargs
            v isa Reactant.TracedType || continue
            bcasted_arg = @opcall broadcast_in_dim(
                v,
                collect(Int64, (B + 1):(ndims(v) + B)),
                vcat(batch_shape, collect(Int64, size(v))),
            )
            push!(final_inputs, bcasted_arg)
        end
        push!(final_inputs, px_perm)
    else
        final_inputs = TracedRArray[px_perm]
    end

    res_val = only(mlir_fn_res.linear_results)
    res_is_scalar = mlir_fn_res.result isa TracedRNumber
    out_slice_shape = res_is_scalar ? Int64[] : collect(Int64, size(res_val))
    output_types = MLIR.IR.Type[
        MLIR.IR.TensorType(
            vcat(batch_shape, out_slice_shape),
            MLIR.IR.Type(unwrapped_eltype(res_val)),
        ),
    ]

    mapped = only(@opcall batch(final_inputs, output_types, batch_shape; fn=func))
    return mapped, res_is_scalar, out_slice_shape
end

function overloaded_mapreduce(
    @nospecialize(f),
    @nospecialize(op),
    @nospecialize(A::Slices);
    dims=:,
    init=Base._InitialValue(),
)
    px = parent(A)
    px_traced = if px isa AnyTracedRArray
        materialize_traced_array(px)
    elseif px isa AbstractArray{<:Reactant.ReactantPrimitive}
        TracedUtils.promote_to(TracedRArray, px)
    else
        nothing
    end

    if px_traced !== nothing
        N = ndims(px_traced)
        M = ndims(A)
        container_shape = collect(Int64, size(A))

        batch_parent_dims = Int64[]
        for k in 1:M
            idx = findfirst(isequal(k), A.slicemap)
            idx !== nothing && push!(batch_parent_dims, idx)
        end
        slice_dims = Int64[i for i in 1:N if A.slicemap[i] isa Colon]

        perm = vcat(batch_parent_dims, slice_dims)
        px_perm = perm == 1:N ? px_traced : @opcall(transpose(px_traced, perm))
        batch_shape = Int64[size(px_traced, d) for d in batch_parent_dims]

        batched = _try_batch_map_slices(f, px_perm, batch_shape)
        if batched !== nothing
            mapped, res_is_scalar, out_slice_shape = batched
            # Insert drop=false singleton container dims so the leading M dims equal
            # size(A).
            if length(batch_shape) != M
                mapped = reshape(mapped, container_shape..., out_slice_shape...)
            end

            if res_is_scalar
                if dims isa Colon
                    return overloaded_mapreduce(identity, op, mapped; dims=:, init)
                end
                reduce_dims = _normalize_container_dims(dims, M)
                return overloaded_mapreduce(identity, op, mapped; dims=reduce_dims, init)
            end

            # Elementwise StableHLO reduction over container dims is only valid when `op`
            # acts elementwise on arrays of the slice result shape.
            scalar_op = _elementwise_array_reduction_op(op)
            has_init = !(init isa Base._InitialValue || init === nothing)
            init_compatible = (
                !has_init ||
                (init isa AbstractArray && size(init) == Tuple(out_slice_shape))
            )

            if scalar_op !== nothing && init_compatible
                reduce_dims = if dims isa Colon
                    collect(Int64, 1:M)
                else
                    _normalize_container_dims(dims, M)
                end
                reduce_init = if has_init
                    U = M - length(reduce_dims)
                    reshape(init, ntuple(_ -> 1, U)..., size(init)...)
                else
                    init
                end
                reduced = overloaded_mapreduce(
                    identity, scalar_op, mapped; dims=reduce_dims, init=reduce_init
                )
                if dims isa Colon
                    return M == 0 ? reduced : dropdims(reduced; dims=Tuple(1:M))
                else
                    return eachslice(reduced; dims=Tuple(1:M), drop=true)
                end
            end

            # Non-elementwise array reduction (e.g. matrix `*`, `hcat`, `vcat`, custom `op`):
            # `f` was applied in batched form; fold `op` across the slice container.
            slices_arr = eachslice(mapped; dims=Tuple(1:M), drop=true)
            return _unrolled_reduce(op, slices_arr; dims, init)
        end
    end

    mapped_arr = _maybe_reshape(unrolled_map(f, A), A)
    return _unrolled_reduce(op, mapped_arr; dims, init)
end

function overloaded_mapreduce(
    @nospecialize(f), @nospecialize(op), @nospecialize(A); dims=:, init=Base._InitialValue()
)
    res, updated_dims, re = unwrapped_broadcast(f, A, dims)
    # This means we are unable to use the optimized dispatches. For now we will
    # unroll the mapreduce.
    if typeof(res) == typeof(A)
        return _unrolled_reduce(op, res; dims, init)
    end

    return re(overloaded_mapreduce(identity, op, res; dims=updated_dims, init))
end

function overloaded_mapreduce(
    @nospecialize(f),
    @nospecialize(op),
    @nospecialize(A::AbstractArray{<:Reactant.ReactantPrimitive});
    kwargs...,
)
    return overloaded_mapreduce(f, op, TracedUtils.promote_to(TracedRArray, A); kwargs...)
end

function overloaded_mapreduce(
    @nospecialize(f), @nospecialize(op), @nospecialize(A::AnyTracedRArray); kwargs...
)
    return overloaded_mapreduce(f, op, materialize_traced_array(A); kwargs...)
end

function overloaded_mapreduce(
    @nospecialize(f),
    @nospecialize(op),
    @nospecialize(A::TracedRArray{T,N});
    dims=:,
    init=Base._InitialValue(),
) where {T,N}
    # don't reassign dims to avoid the "captured variable in closure" type instability
    normalized_dims = sort(
        if dims isa Int
            Int64[dims]
        elseif dims isa Colon
            collect(Int64, 1:N)
        elseif dims isa Vector{Int64}
            dims
        else
            collect(Int64, dims)
        end,
    )

    op_in_T = unwrapped_eltype(Core.Compiler.return_type(f, Tuple{T}))
    # `op` may accumulate in a wider type than it consumes: `+(::Bool, ::Bool)::Int64`, so
    # `sum` over booleans is an `Int64` in Base. `__default_init` reports that wider type
    # (it is the type of `op`'s identity element), so reduce in it.
    init_val = __default_init(op_in_T, op)
    op_in_T = unwrapped_eltype(typeof(init_val))
    reduce_init = Reactant.promote_to(TracedRNumber{op_in_T}, init_val)

    # Widen *after* applying `f`, not before. `f` decides the element type actually being
    # reduced, so converting `A` up front is undone by anything narrowing -- e.g. the
    # predicate in `sum(x -> x == 1, a)` returns `Bool` whatever `A` was converted to.
    # Reducing in the narrow type is silently wrong: `stablehlo.add` over `i1` is a logical
    # `or`, and small integers wrap.
    reduce_input = materialize_traced_array(TracedUtils.elem_apply(f, A))
    if unwrapped_eltype(reduce_input) != op_in_T
        reduce_input = op_in_T.(reduce_input)
    end

    res_noinit = @opcall reduce(reduce_input, reduce_init, normalized_dims, op)

    if (init isa Base._InitialValue || init === nothing)
        res = res_noinit
        res_T = op_in_T
    else
        res = op.(res_noinit, init)
        res_T = Base.promote_op(op, op_in_T, unwrapped_eltype(typeof(init)))
    end

    if dims isa Colon
        @assert size(res) == () "expected size of result to be (), got $(size(res))"
        return TracedRNumber{unwrapped_eltype(res)}(
            (), get_mlir_data(res)
        )::TracedRNumber{res_T}
    end
    if res isa TracedRNumber
        res = TracedRArray{unwrapped_eltype(res),0}(
            (), get_mlir_data(res), ()
        )::TracedRArray{res_T,0}
    end
    shape = [ifelse(i in normalized_dims, 1, size(A, i)) for i in 1:N]
    res_reshaped = @opcall reshape(res, shape)
    return res_reshaped::TracedRArray{res_T,N}
end

function Base.mapreducedim!(
    @nospecialize(f),
    @nospecialize(op),
    @nospecialize(R::AnyTracedRArray{T,N}),
    A::Base.AbstractArrayOrBroadcasted,
) where {T,N}
    @assert length(size(R)) == length(size(A))
    dims = map(enumerate(zip(size(R), size(A)))) do (i, (sR, sA))
        sR == sA && return nothing
        @assert sR == 1
        return i
    end
    tmp = mapreduce(f, op, A; dims=filter(!isnothing, dims))
    copyto!(R, op.(R, tmp))
    return R
end

function _fill_traced_elementwise!(A::AbstractArray{TracedRNumber{T}}, x) where {T}
    xT = Reactant.promote_to(TracedRNumber{T}, x)
    for i in eachindex(A)
        @inbounds A[i] = copy(xT)
    end
    return A
end

function Base.fill!(A::AnyTracedRArray{T,N}, x) where {T,N}
    if Reactant.ancestor(A) isa TracedRArray
        bcast = Reactant.broadcast_to_size(T(x), size(A))
        set_mlir_data!(A, get_mlir_data(bcast))
        return A
    end
    return _fill_traced_elementwise!(A, x)
end

function Base.fill!(A::AnyTracedRArray{T,N}, x::TracedRNumber{T2}) where {T,N,T2}
    if Reactant.ancestor(A) isa TracedRArray
        bcast = Reactant.broadcast_to_size(
            Reactant.promote_to(TracedRNumber{T}, x), size(A)
        )
        set_mlir_data!(A, get_mlir_data(bcast))
        return A
    end
    return _fill_traced_elementwise!(A, x)
end

function Base.fill!(A::Array{TracedRNumber{T},N}, x) where {T,N}
    return _fill_traced_elementwise!(A, x)
end

function Base.fill!(A::Array{TracedRNumber{T},N}, x::TracedRNumber{T2}) where {T,N,T2}
    return _fill_traced_elementwise!(A, x)
end

function Base.fill!(A::Array{T,N}, x::TracedRNumber{T2}) where {T,N,T2}
    if x isa T
        for i in eachindex(A)
            @inbounds A[i] = copy(x)
        end
        return A
    end
    throw(MethodError(fill!, (A, x)))
end

struct AbstractReactantArrayStyle{N} <: AbstractArrayStyle{N} end

AbstractReactantArrayStyle(::Val{N}) where {N} = AbstractReactantArrayStyle{N}()
AbstractReactantArrayStyle{M}(::Val{N}) where {N,M} = AbstractReactantArrayStyle{N}()

function Broadcast.BroadcastStyle(::Type{<:AnyTracedRArray{T,N}}) where {T,N}
    return AbstractReactantArrayStyle{N}()
end
function Broadcast.BroadcastStyle(::Type{<:AbstractRange{<:TracedRNumber}})
    return AbstractReactantArrayStyle{1}()
end
function Broadcast.BroadcastStyle(::Type{<:TracedRNumber})
    return AbstractReactantArrayStyle{0}()
end

function Base.zeros(::Type{T}, dims::Tuple{}) where {T<:TracedRArray}
    return (@opcall fill(
        zero(unwrapped_eltype(T)), dims
    ))::TracedRArray{unwrapped_eltype(T),0}
end
function Base.zeros(::Type{T}, dims::NTuple{N,Int}) where {T<:TracedRArray,N}
    return (@opcall fill(
        zero(unwrapped_eltype(T)), dims
    ))::TracedRArray{unwrapped_eltype(T),N}
end

function Base.similar(
    ::Broadcasted{AbstractReactantArrayStyle{N}}, ::Type{T}, dims
) where {T<:Reactant.ReactantPrimitive,N}
    @assert N isa Int
    return (@opcall fill(zero(unwrapped_eltype(T)), dims))::TracedRArray{T,N}
end

function Base.similar(
    ::Broadcasted{AbstractReactantArrayStyle{N}}, ::Type{<:TracedRNumber{T}}, dims
) where {T<:Reactant.ReactantPrimitive,N}
    @assert N isa Int
    return (@opcall fill(zero(T), dims))::TracedRArray{T,N}
end

function Base.copy(bc::Broadcasted{<:AbstractReactantArrayStyle{0}})
    ElType = Broadcast.combine_eltypes(bc.f, bc.args)
    dest = copyto!(similar(bc, ElType), bc)
    return dest[CartesianIndex()]  # 0D broadcast needs to unwrap results
end

Base.eltype(::Broadcast.Extruded{T}) where {T} = eltype(T)

first_scalar(x) = @allowscalar first(x)
first_scalar(x::Broadcast.Extruded) = first_scalar(x.x)

# we need to override the outer copy method to make sure we never fall back to scalar
# iteration (see, e.g., CUDA.jl#145)
function _copy(bc)
    fn = if bc.f isa Type && bc.f <: Reactant.ReactantPrimitive
        TracedUtils.TypeCast{bc.f}()
    else
        bc.f
    end
    ElType = Broadcast.combine_eltypes(fn, bc.args)
    # Special case a union{} return so we can see the better error message
    if ElType === Union{} || ElType == Any || ElType == TracedRNumber
        ElType = Core.Typeof(fn(map(first_scalar, bc.args)...))
    end
    if ElType == Any || ElType == Union{}
        throw(AssertionError("Failed to deduce eltype of broadcast of $fn, found $ElType"))
    end
    sim = similar(bc, ElType)
    return copyto!(sim, bc)
end

@noinline function Base.copy(bc::Broadcasted{<:AbstractReactantArrayStyle})
    return _copy(bc)
end

function Base.materialize!(
    ::Style, dest, bc::Broadcasted
) where {Style<:AbstractReactantArrayStyle}
    _copyto!(dest, instantiate(Broadcasted{Style}(bc.f, bc.args, axes(dest))))
    return dest
end

Base.copyto!(dest::AnyTracedRArray, bc::Broadcasted{Nothing}) = _copyto!(dest, bc) # Keep it for ArrayConflict

function Base.copyto!(
    dest::AnyTracedRArray{T},
    dstart::Integer,
    src::TracedRArray{T},
    sstart::Integer,
    n::Integer,
) where {T}
    setindex!(dest, src[sstart:(sstart + n - 1)], dstart:(dstart + n - 1))
    return dest
end

function Base.copyto!(
    dest::AnyTracedRArray{T},
    dstart::Integer,
    src::TracedRArray,
    sstart::Integer,
    n::Integer,
) where {T}
    return copyto!(
        dest, dstart, @opcall(convert(TracedRArray{T,ndims(src)}, src)), sstart, n
    )
end

function Base.copyto!(
    dest::AnyTracedRArray,
    dstart::Integer,
    src::AnyTracedRArray,
    sstart::Integer,
    n::Integer,
)
    return copyto!(dest, dstart, materialize_traced_array(src), sstart, n)
end

function Base.copyto!(dest::AnyTracedRArray{T}, src::AnyTracedRArray{T}) where {T}
    set_mlir_data!(
        dest,
        get_mlir_data(
            materialize_traced_array(
                reshape(materialize_traced_array(src)[1:length(dest)], size(dest))
            ),
        ),
    )
    return dest
end

function Base.copyto!(dest::AnyTracedRArray{T}, src::AnyTracedRArray) where {T}
    src = materialize_traced_array(src)
    return copyto!(dest, @opcall(convert(TracedRArray{T,ndims(src)}, src)))
end

function Base.copyto!(dest::AnyTracedRArray, src::Array)
    return copyto!(dest, Reactant.promote_to(TracedRArray, src))
end

function _copyto!(dest::AnyTracedRArray, bc::Broadcasted)
    axes(dest) == axes(bc) || Broadcast.throwdm(axes(dest), axes(bc))
    isempty(dest) && return dest
    bc = Broadcast.preprocess(dest, bc)

    args = (Reactant.broadcast_to_size(Base.materialize(a), size(bc)) for a in bc.args)

    res0 = TracedUtils.elem_apply(bc.f, args...)
    if !(res0 isa Reactant.TracedType)
        # `bc.f` returned a constant that does not depend on its arguments:
        if res0 isa Number
            res0 = Reactant.promote_to(TracedRNumber{unwrapped_eltype(dest)}, res0)
        end
        res0 = Reactant.broadcast_to_size(res0, size(dest))
    end
    res = Reactant.promote_to(TracedRArray{unwrapped_eltype(dest),ndims(dest)}, res0)
    set_mlir_data!(dest, get_mlir_data(res))
    return dest
end

function _copyto!(dest::Array{<:TracedRNumber}, bc::Broadcasted)
    axes(dest) == axes(bc) || Broadcast.throwdm(axes(dest), axes(bc))
    isempty(dest) && return dest

    bc = Broadcast.preprocess(dest, bc)

    args = (Reactant.broadcast_to_size(Base.materialize(a), size(bc)) for a in bc.args)

    res = TracedUtils.elem_apply(bc.f, args...)
    if !(res isa Reactant.TracedType)
        if res isa Number
            res = Reactant.promote_to(TracedRNumber{unwrapped_eltype(dest)}, res)
        end
        res = Reactant.broadcast_to_size(res, size(dest))
    end
    for I in 1:length(dest)
        dest[I] = @allowscalar res[I]
    end
    return dest
end

dispatch_val(x) = x
dispatch_val(::Val{D}) where {D} = D

@inline function Base._typed_vcat(
    ::Type{T}, X::Base.AbstractVecOrTuple{<:TracedRArray}
) where {T}
    return Base._cat_t(Val(1), T, X...)
end

@inline function Base._typed_hcat(
    ::Type{T}, X::Base.AbstractVecOrTuple{<:TracedRArray}
) where {T}
    return Base._cat_t(Val(2), T, X...)
end

# `Base.typed_hvcat` is overloaded for `AbstractVecOrMat` using `setindex!` that breaks Reactant
# generic implementation uses `typed_hcat` and `typed_vcat` which is alright
@inline function Base.typed_hvcat(
    ::Type{T}, rows::Tuple{Vararg{Int}}, as::TracedRArray...
) where {T}
    return invoke(
        Base.typed_hvcat, Tuple{Type{T},Tuple{Vararg{Int}},Vararg{Any}}, T, rows, as...
    )
end
@inline function Base.typed_hvcat(
    ::Type{T}, rows::Tuple{Int}, as::TracedRArray...
) where {T}
    return invoke(
        Base.typed_hvcat, Tuple{Type{T},Tuple{Vararg{Int}},Vararg{Any}}, T, rows, as...
    )
end

function Base._typed_hvncat(
    ::Type{T}, dims::NTuple{N,Int}, row_first::Bool, a::TracedRArray, as::TracedRArray...
) where {T,N}
    return _typed_hvncat_internal(T, dims, row_first, a, as...)
end
function Base._typed_hvncat(
    ::Type{T}, dims::Tuple{Int}, ::Bool, a::TracedRArray, as::TracedRArray...
) where {T}
    return Base._typed_hvncat_1d(T, dims[1], Val(false), a, as...)
end
function Base._typed_hvncat(
    ::Type{T}, ::Tuple{}, ::Bool, a::TracedRArray, as::TracedRArray...
) where {T}
    return Base._typed_hvncat(T, Val(0), a, as...)
end

function _typed_hvncat_internal(
    ::Type{T}, dims::NTuple{N,Int}, row_first::Bool, as...
) where {T,N}
    As = if row_first
        perm = [2, 1, 3:N...]
        dims = [dims[2], dims[1], dims[3:end]...]
        permutedims(reshape(collect(as), dims...), perm)
    else
        reshape(collect(as), dims)
    end

    for d in 1:N
        Bs = Array{Any,N - d}(undef, size(As)[2:end]...)

        for (i, col) in
            zip(eachindex(Bs), eachslice(As; dims=Tuple(2:ndims(As)), drop=true))
            # TODO: row_first affects the flattening?
            Bs[i] = Base._cat_t(d, T, col...)
        end

        As = Bs
    end

    return only(As)
end

function maybe_expand_dims(x::AbstractArray{T,N}, dims) where {T,N}
    dims = dispatch_val(dims)
    dims ≤ N && return x
    return reshape(x, ntuple(i -> i ≤ N ? size(x, i) : 1, dims))
end

function Base._cat_t(dims, ::Type{T}, X::TracedRArray...) where {T}
    dims = dispatch_val(dims)
    @assert dims isa Integer "Support for non-integer dimensions is not implemented yet."

    # MLIR expects the dimension `dims` to be ≤ the rank of the input tensors
    X = maybe_expand_dims.(X, (dims,))

    catdims = Base.dims2cat(dims)
    shape = Base.cat_size_shape(catdims, X...)
    RT = unwrapped_eltype(Base.promote_eltype(T, X...))

    # convert to the target eltype
    X = map(Base.Fix1(Reactant.promote_to, TracedRArray{RT,length(shape)}), X)

    return TracedRArray{RT,length(shape)}(
        (),
        MLIR.IR.result(
            # TODO: maybe we should do some conversion?
            MLIR.Dialects.stablehlo.concatenate(
                collect(get_mlir_data.(X));
                result_0=MLIR.IR.TensorType(collect(Int, shape), MLIR.IR.Type(RT)),
                dimension=dims - 1, # stablehlo expects this to be zero-indexed
            ),
            1,
        ),
        shape,
    )
end

for (minT, maxT) in Iterators.product((Number, TracedRNumber), (Number, TracedRNumber))
    @eval function Base.clamp!(x::AnyTracedRArray, min::$(minT), max::$(maxT))
        T = unwrapped_eltype(x)
        min = Reactant.promote_to(TracedRNumber{T}, min)
        max = Reactant.promote_to(TracedRNumber{T}, max)
        y = @opcall clamp(min, materialize_traced_array(x), max)
        set_mlir_data!(x, get_mlir_data(y))
        return x
    end
end

# outer repeat
function repeat_outer_overloaded(x::AnyTracedRArray{T,N}, counts::Dims{N}) where {T,N}
    # (d1, d2, ..., dP) -> (d1, 1, d2, 1, ..., dP, 1)
    interleaved_size = ones(Int, 2N)
    interleaved_size[1:2:(2N)] .= size(x)

    x_interleaved = @opcall reshape(materialize_traced_array(x), interleaved_size...)

    # (d1, 1, d2, 1, ..., dP, 1) -> (d1, r1, d2, r2, ..., dP, rP)
    broadcast_target_size = interleaved_size
    broadcast_target_size[2:2:(2N)] .= counts

    x_broadcasted = Reactant.broadcast_to_size(x_interleaved, broadcast_target_size)

    # (d1, r1, d2, r2, ..., dP, rP) -> (d1*r1, d2*r2, ..., dP*rP)
    final_size = vec(prod(reshape(broadcast_target_size, 2, :); dims=1))

    return materialize_traced_array(reshape(x_broadcasted, final_size...))
end

function Base._RepeatInnerOuter.repeat_outer(
    x::AnyTracedRArray{T,1}, counts::Tuple{Any}
) where {T}
    return repeat_outer_overloaded(x, counts)
end
function Base._RepeatInnerOuter.repeat_outer(
    x::AnyTracedRArray{T,2}, counts::NTuple{2,Any}
) where {T}
    return repeat_outer_overloaded(x, counts)
end
function Base._RepeatInnerOuter.repeat_outer(
    x::AnyTracedRArray{T,N}, counts::NTuple{N,Any}
) where {T,N}
    return repeat_outer_overloaded(x, counts)
end

# inner repeat
function Base._RepeatInnerOuter.repeat_inner(
    x::AnyTracedRArray{T,N}, counts::NTuple{M,Any}
) where {T,N,M}
    P = max(N, M) # potentially padded

    # (d1, d2, ..., dP) -> (1, d1, 1, d2, 1, ..., 1, dP)
    interleaved_size = ones(Int, 2P)
    interleaved_size[2:2:(2N)] .= size(x)

    x_interleaved = reshape(materialize_traced_array(x), interleaved_size...)

    # (1, d1, 1, d2, 1, ..., 1, dP) -> (r1, d1, r2, d2, ..., rP, dP)
    broadcast_target_size = interleaved_size
    broadcast_target_size[1:2:(2N)] .= counts

    x_broadcasted = Reactant.broadcast_to_size(x_interleaved, broadcast_target_size)

    # (r1, d1, r2, d2, ..., rP, dP) -> (d1*r1, d2*r2, ..., dP*rP)
    final_size = vec(prod(reshape(broadcast_target_size, 2, :); dims=1))

    return materialize_traced_array(reshape(x_broadcasted, final_size...))
end

# stack
function overloaded_stack(dims::Union{Integer,Colon}, xs)
    dims = dims isa Colon ? nothing : dims
    res = []
    prev_dims = nothing
    for x in first(unwrapped_broadcast(identity, xs, Colon()))
        cur_dims = ndims(x)
        if prev_dims === nothing
            prev_dims = cur_dims
        else
            @assert prev_dims == cur_dims "All arrays must have the same number of \
                                           dimensions..."
        end

        dims === nothing && (dims = cur_dims + 1)

        new_shape = ntuple(
            i -> i == dims ? 1 : (i < dims ? size(x, i) : size(x, i - 1)), ndims(x) + 1
        )
        push!(res, materialize_traced_array(internal_stack_reshape(x, new_shape)))
    end
    return cat(res...; dims)
end

internal_stack_reshape(x, new_shape) = reshape(x, new_shape)
function internal_stack_reshape(x::TracedRNumber{T}, new_shape) where {T}
    return internal_stack_reshape(TracedRArray{T,0}((), get_mlir_data(x), ()), new_shape)
end

# sort
function Base.sort(x::AnyTracedRArray; alg=missing, kwargs...)
    return sort!(copy(x); alg, kwargs...)
end
function Base.sort(x::AnyTracedRVector; alg=missing, kwargs...)
    return sort!(copy(x); alg, kwargs...)
end

function Base.sort!(
    x::AnyTracedRVector;
    lt=isless,
    by=identity,
    rev::Bool=false,
    alg=missing,
    order=Base.Order.Forward,
)
    @assert alg === missing "Reactant doesn't support `alg` kwarg for `sort!`"

    ordering = Base.ord(lt, by, rev, order)
    comparator = (a, b) -> __lt(ordering, a, b)

    res = only(@opcall(sort(materialize_traced_array(x); comparator, dimension=1)))
    set_mlir_data!(x, get_mlir_data(res))
    return x
end

function Base.sort!(
    x::AnyTracedRArray;
    dims::Integer,
    lt=isless,
    by=identity,
    rev::Bool=false,
    alg=missing,
    order=Base.Order.Forward,
)
    @assert alg === missing "Reactant doesn't support `alg` kwarg for `sort!`"

    ordering = Base.ord(lt, by, rev, order)
    comparator = (a, b) -> __lt(ordering, a, b)

    res = only(@opcall(sort(materialize_traced_array(x); dimension=dims, comparator)))
    set_mlir_data!(x, get_mlir_data(res))
    return x
end

function Base.sortperm(x::AnyTracedRArray; alg=missing, kwargs...)
    return sortperm!(similar(x, Int), x; alg, kwargs...)
end
function Base.sortperm(x::AnyTracedRVector; alg=missing, kwargs...)
    return sortperm!(similar(x, Int), x; alg, dims=1, kwargs...)
end

function Base.sortperm!(
    ix::AnyTracedRArray{Int,N},
    x::AnyTracedRArray{<:Any,N};
    dims::Union{Integer,Nothing}=nothing,
    lt=isless,
    by=identity,
    rev::Bool=false,
    alg=missing,
    order=Base.Order.Forward,
) where {N}
    if dims === nothing
        @assert ndims(x) == 1
        dims = 1
    end

    @assert alg === missing "Reactant doesn't support `alg` kwarg for `sortperm!`"

    ordering = Base.ord(lt, by, rev, order)
    comparator = (a, b, _, _) -> __lt(ordering, a, b)

    idxs = @opcall constant(collect(LinearIndices(x)))
    _, res = @opcall sort(materialize_traced_array(x), idxs; dimension=dims, comparator)
    set_mlir_data!(ix, get_mlir_data(res))
    return ix
end

function Base.partialsort(
    x::AnyTracedRVector, k::Union{Integer,OrdinalRange}; rev=false, kwargs...
)
    if rev
        values, _ = overloaded_partialsort_descending(x, k; kwargs...)
    else
        values, _ = overloaded_partialsort_ascending(x, k; kwargs...)
    end
    k isa Integer && return @allowscalar(values[k])
    return view(values, k)
end

function Base.partialsort!(
    x::AnyTracedRVector, k::Union{Integer,OrdinalRange}; rev=false, kwargs...
)
    if rev
        values, _ = overloaded_partialsort_descending(x, k; kwargs...)
    else
        values, _ = overloaded_partialsort_ascending(x, k; kwargs...)
    end
    val = @allowscalar(values[k])
    @allowscalar setindex!(x, val, k)
    k isa Integer && return val
    return view(x, k)
end

function Base.partialsortperm(
    x::AnyTracedRVector, k::Union{Integer,OrdinalRange}; rev=false, kwargs...
)
    if rev
        _, idxs = overloaded_partialsort_descending(x, k; kwargs...)
    else
        _, idxs = overloaded_partialsort_ascending(x, k; kwargs...)
    end
    k isa Integer && return @allowscalar(idxs[k])
    return view(idxs, k)
end

function Base.partialsortperm!(
    ix::AnyTracedRVector{Int},
    x::AnyTracedRVector,
    k::Union{Integer,OrdinalRange};
    rev=false,
    kwargs...,
)
    if rev
        _, idxs = overloaded_partialsort_descending(x, k; kwargs...)
    else
        _, idxs = overloaded_partialsort_ascending(x, k; kwargs...)
    end
    val = @allowscalar(idxs[k])
    @allowscalar setindex!(ix, val, k)
    k isa Integer && return @allowscalar(ix[k])
    return val
end

function overloaded_partialsort_descending(
    x::AnyTracedRVector{T}, k::Union{Integer,OrdinalRange}; by=identity, lt=isless
) where {T}
    if lt !== isless || by !== identity
        sorted_x, sorted_idxs = @opcall sort(
            materialize_traced_array(x),
            @opcall(constant(collect(LinearIndices(x))));
            dimension=1,
            comparator=(a, b, _, _) -> !lt(by(a), by(b)),
        )
        return (getindex(sorted_x, 1:maximum(k)), getindex(sorted_idxs, 1:maximum(k)))
    end

    if Reactant.LOWER_PARTIALSORT_TO_APPROX_TOP_K[] && T <: Reactant.ReactantFloat
        result = @opcall approx_top_k(
            materialize_traced_array(x),
            maximum(k);
            comparator=(a, b, _, _) -> a > b,
            dimension=1,
            init_val=typemin(T),
        )
        return (
            getindex(result.values, 1:maximum(k)), getindex(result.indices, 1:maximum(k))
        )
    end

    (; values, indices) = @opcall top_k(materialize_traced_array(x), maximum(k))
    return values, indices
end

function overloaded_partialsort_ascending(
    x::AnyTracedRVector{T}, k::Union{Integer,OrdinalRange}; by=identity, lt=isless
) where {T}
    if lt !== isless || by !== identity || T <: Unsigned
        sorted_x, sorted_idxs = @opcall sort(
            materialize_traced_array(x),
            @opcall(constant(collect(LinearIndices(x))));
            dimension=1,
            comparator=(a, b, _, _) -> !lt(by(a), by(b)),
        )
        return (getindex(sorted_x, 1:maximum(k)), getindex(sorted_idxs, 1:maximum(k)))
    end

    if Reactant.LOWER_PARTIALSORT_TO_APPROX_TOP_K[] && T <: Reactant.ReactantFloat
        result = @opcall approx_top_k(
            materialize_traced_array(x),
            maximum(k);
            comparator=(a, b, _, _) -> a < b,
            dimension=1,
            init_val=typemax(T),
        )
        return (
            getindex(result.values, 1:maximum(k)), getindex(result.indices, 1:maximum(k))
        )
    end

    (; values, indices) = @opcall top_k(
        @opcall(negate(materialize_traced_array(x))), maximum(k)
    )
    return @opcall(negate(values)), indices
end

# arg* functions
function Base.argmin(f::F, x::AnyTracedRArray) where {F}
    idx = Reactant.TracedIndexing.scalar_index_to_cartesian(argmin(f.(x)), size(x))
    return @allowscalar x[idx...]
end

function Base.argmax(f::F, x::AnyTracedRArray) where {F}
    idx = Reactant.TracedIndexing.scalar_index_to_cartesian(argmax(f.(x)), size(x))
    return @allowscalar x[idx...]
end

Base.argmin(x::AnyTracedRArray; kwargs...) = findmin(identity, x; kwargs...)[2]
Base.argmax(x::AnyTracedRArray; kwargs...) = findmax(identity, x; kwargs...)[2]

# find* functions
Base.findfirst(x::AnyTracedRArray) = findfirst(identity, x)
Base.findlast(x::AnyTracedRArray) = findlast(identity, x)

# FIXME(#2236): we need to conditionally return `nothing` here if idx < 0
function Base.findfirst(f::Function, x::AnyTracedRArray)
    idx = @opcall findfirst(materialize_traced_array(vec(f.(x))))
    return TracedRNumber{Int}((), get_mlir_data(idx))
end

# FIXME(#2236): we need to conditionally return `nothing` here if idx < 0
function Base.findlast(f::Function, x::AnyTracedRArray)
    fA = @opcall reverse(materialize_traced_array(vec(f.(x))); dimensions=[1])
    idx = @opcall findfirst(fA)
    return length(x) + 1 - TracedRNumber{Int}((), get_mlir_data(idx))
end

Base.findmin(x::AnyTracedRVector) = findmin(identity, x; dims=1)
function Base.findmin(x::AnyTracedRArray; dims::Union{Integer,Nothing}=nothing)
    return findmin(identity, x; dims)
end

Base.findmax(x::AnyTracedRVector) = findmax(identity, x; dims=1)
function Base.findmax(x::AnyTracedRArray; dims::Union{Integer,Nothing}=nothing)
    return findmax(identity, x; dims)
end

## To avoid scalar indexing and constructing an array of tuples, we return the linear index
## instead of the cartesian index
function Base.findmin(f, x::AnyTracedRArray; dims::Union{Integer,Nothing}=nothing)
    if dims === nothing
        if ndims(x) == 1
            dims = 1
        else
            return findmin(f, vec(x); dims=1)
        end
    end

    fx = @opcall negate(materialize_traced_array(f.(x)))
    (; values, indices) = @opcall top_k(fx, 1; dimension=dims)

    # Compute linear indices
    strds = strides(x)
    iotas = [@opcall(iota(Int64, [size(indices)...]; iota_dimension=i)) for i in 1:ndims(x)]
    iotas[dims] = @opcall subtract(indices, @opcall(fill(Int64(1), size(indices))))
    linear_indices = @opcall fill(Int64(1), size(indices))
    for d in eachindex(iotas)
        linear_indices = @opcall add(
            linear_indices,
            @opcall(multiply(iotas[d], @opcall(fill(Int64(strds[d]), size(iotas[d]))))),
        )
    end

    values = @opcall negate(values)
    ndims(x) == 1 && return @allowscalar (values[1], linear_indices[1])
    return (values, linear_indices)
end

function Base.findmax(f, x::AnyTracedRArray; dims::Union{Integer,Nothing}=nothing)
    if dims === nothing
        if ndims(x) == 1
            dims = 1
        else
            return findmax(f, vec(x); dims=1)
        end
    end

    fx = materialize_traced_array(f.(x))
    (; values, indices) = @opcall top_k(fx, 1; dimension=dims)

    # Compute linear indices
    strds = strides(x)
    iotas = [@opcall(iota(Int64, [size(indices)...]; iota_dimension=i)) for i in 1:ndims(x)]
    iotas[dims] = @opcall subtract(indices, @opcall(fill(Int64(1), size(indices))))
    linear_indices = @opcall fill(Int64(1), size(indices))
    for d in eachindex(iotas)
        linear_indices = @opcall add(
            linear_indices,
            @opcall(multiply(iotas[d], @opcall(fill(Int64(strds[d]), size(iotas[d]))))),
        )
    end

    ndims(x) == 1 && return @allowscalar (values[1], linear_indices[1])
    return (values, linear_indices)
end

function overloaded_map(f, x::AbstractArray, xs::AbstractArray...)
    @assert allequal((axes(x), axes.(xs)...)) "Expected axes of all inputs to map to be \
                                               equal"

    needs_unrolling = falses(length(xs) + 1)
    inputs = ()
    for (i, input) in enumerate((x, xs...))
        if input isa AnyTracedRArray
            input = Reactant.materialize_traced_array(input)
        elseif eltype(input) <: Reactant.ReactantPrimitive
            input = Reactant.promote_to(TracedRArray{eltype(input),ndims(input)}, input)
        else
            needs_unrolling[i] = true
        end
        inputs = (inputs..., input)
    end

    @assert allequal(needs_unrolling) "All inputs to `overloaded_map` must be \
                                       unrolled or none of them. Open an issue."
    if needs_unrolling[1]
        length(inputs) == 1 && return unrolled_map(f, only(inputs))
        return unrolled_map(splat(f), zip(inputs...))
    end
    return TracedUtils.elem_apply(f, inputs...)
end

function overloaded_map!(f, y::AnyTracedRArray, x::AbstractArray, xs::AbstractArray...)
    copyto!(y, overloaded_map(f, x, xs...))
    return y
end

function Base.mapslices(f::F, A::AnyTracedRArray; dims) where {F}
    return mapslices(f, materialize_traced_array(A); dims)
end

function Base.mapslices(f::F, A::TracedRArray; dims) where {F}
    dims isa Integer && (dims = Int64[dims])
    dims isa AbstractVector || (dims = collect(Int64, dims))
    return @opcall batch(f, A, dims)
end

# accumulate interface
## Taken from https://github.com/JuliaGPU/CUDA.jl/blob/a4a7af45f54f0e57f5912bb52db48e2d27cf7b4f/src/accumulate.jl#L201
function Base.accumulate(
    op, A::AnyTracedRArray; dims::Union{Integer,Nothing}=nothing, kwargs...
)
    if dims === nothing && ndims(A) != 1
        return reshape(accumulate(op, A[:]), size(A)...)
    end

    nt = values(kwargs)
    # Base.promote_op was having issues
    if isempty(kwargs)
        zA = zero(unwrapped_eltype(A))
        out = similar(A, TracedRNumber{unwrapped_eltype(op(zA, zA))})
    elseif keys(nt) === (:init,)
        zA = zero(unwrapped_eltype(A))
        zI = zero(unwrapped_eltype(nt.init))
        out = similar(A, TracedRNumber{unwrapped_eltype(op(zA, zI))})
    else
        throw(
            ArgumentError(
                "accumulate does not support the keyword arguments $(setdiff(keys(nt), (:init,)))",
            ),
        )
    end

    return accumulate!(op, out, A; dims, kwargs...)
end

function Base.accumulate_pairwise!(op, A::AnyTracedRVector, B::AnyTracedRVector)
    return accumulate!(op, A, B; dims=1)
end

@static if isdefined(Base, :_accumulate_promote_op)
    function Base._accumulate_promote_op(op, A::AnyTracedRArray{T}; init=nothing) where {T}
        if init !== nothing
            init isa TracedRNumber && (init = zero(unwrapped_eltype(init)))
        end
        return TracedRNumber{
            unwrapped_eltype(
                Base._accumulate_promote_op(op, Array{T,ndims(A)}(undef, size(A)); init)
            ),
        }
    end
end

function Base._accumulate!(
    op, output::AnyTracedRArray, input::AnyTracedRVector, ::Nothing, ::Nothing
)
    return scan_impl!(op, output, input; dims=1)
end

function Base._accumulate!(
    op, output::AnyTracedRArray, input::AnyTracedRArray, dims::Integer, ::Nothing
)
    return scan_impl!(op, output, input; dims=dims)
end

function Base._accumulate!(
    op, output::AnyTracedRArray, input::AnyTracedRVector, ::Nothing, init::Some
)
    return scan_impl!(op, output, input; dims=1, init=init)
end

function Base._accumulate!(
    op, output::AnyTracedRArray, input::AnyTracedRArray, dims::Integer, init::Some
)
    return scan_impl!(op, output, input; dims=dims, init=init)
end

function scan_impl!(
    op,
    output::AnyTracedRArray{T,N},
    input::AnyTracedRArray{T,N};
    dims::Integer,
    init=Base._InitialValue(),
) where {T,N}
    @assert dims > 0 "dims must be a positive integer"
    @assert axes(output) == axes(input) "output and input must have the same shape"

    dims > ndims(input) && return copyto!(output, input)

    if init isa Base._InitialValue
        op_in_T = Core.Compiler.return_type(op, Tuple{T,T})
        op_in_T === Union{} && (op_in_T = T)
        init = __default_init(T, op)
        riT = unwrapped_eltype(typeof(init))
        if riT != op_in_T
            op_in_T = riT
            input = riT.(input)
        end
    else
        # Note: fix this for TPUs
        if contains(string(first(Reactant.devices())), "TPU")
            initT = __default_init(T, op)
            if initT != init && initT != something(init)
                throw(
                    AssertionError(
                        "Currently, `init` is not supported on TPUs, provided value $init does not match identity $initT.",
                    ),
                )
            end
        end
    end

    init = something(init) # unwrap Some
    init = Reactant.promote_to(TracedRNumber{unwrapped_eltype(init)}, init)

    window_dimensions = ones(Int64, N)
    window_dimensions[dims] = size(input, dims)

    padding_low = zeros(Int64, N)
    padding_low[dims] = size(input, dims) - 1

    reduction_result = @opcall(
        reduce_window(
            op,
            [materialize_traced_array(input)],
            [init];
            window_dimensions=window_dimensions,
            window_strides=ones(Int64, N),
            base_dilations=ones(Int64, N),
            window_dilations=ones(Int64, N),
            padding_low=padding_low,
            padding_high=zeros(Int64, N),
            output_shape=collect(Int64, size(output)),
        )
    )[1]
    copyto!(output, reduction_result)

    return output
end

for (aType, xType) in (
    (AbstractRange{<:Real}, TracedRNumber{<:Real}),
    (AbstractRange{<:TracedRNumber}, Real),
    (AbstractRange{<:TracedRNumber}, TracedRNumber{<:Real}),
)
    @eval function Base.searchsortedfirst(
        a::$(aType), x::$(xType), o::Base.DirectOrdering
    )::TracedRNumber{keytype(a)}
        x = TracedUtils.promote_to(TracedRNumber{Reactant.unwrapped_eltype(a)}, x)

        f, h, l = first(a), step(a), last(a)
        n = round(Int, (x - f) / h + 1)

        return ifelse(
            !Base.Order.lt(o, f, x),
            1,
            ifelse(
                (h == 0) | Base.Order.lt(o, l, x),
                length(a) + 1,
                ifelse(Base.Order.lt(o, @allowscalar(a[n]), x), n + 1, n),
            ),
        )
    end
end

function overloaded_searchsortedfirst(v, x, lo::T, hi::T, o::Base.Ordering) where {T}
    v = TracedUtils.broadcast_to_size(v, size(v))
    x = TracedUtils.promote_to(TracedRNumber{Reactant.unwrapped_eltype(v)}, x)
    return sum(T.(__lt(o, v[lo:hi], x)); init=lo)
end

function overloaded_searchsortedlast(v, x, lo::T, hi::T, o::Base.Ordering) where {T}
    v = TracedUtils.broadcast_to_size(v, size(v))
    x = TracedUtils.promote_to(TracedRNumber{Reactant.unwrapped_eltype(v)}, x)
    return sum(T.(.!(__lt(o, x, v[lo:hi]))); init=lo - 1)
end

function overloaded_searchsorted(v, x, lo::T, hi::T, o::Base.Ordering) where {T}
    v = TracedUtils.broadcast_to_size(v, size(v))
    x = TracedUtils.promote_to(TracedRNumber{Reactant.unwrapped_eltype(v)}, x)
    firstidx = overloaded_searchsortedfirst(v, x, lo, hi, o)
    lastidx = overloaded_searchsortedlast(v, x, lo, hi, o)
    return Reactant.TracedUnitRange(firstidx, lastidx)
end

for op in (:searchsortedfirst, :searchsortedlast, :searchsorted)
    rop = Symbol(:overloaded_, op)

    @eval begin
        function Base.$(op)(
            x::AnyTracedRVector, v, lo::T, hi::T, o::Base.Ordering
        ) where {T<:Integer}
            return $(rop)(x, v, lo, hi, o)
        end
        function Base.$(op)(
            x::AbstractVector, v::TracedRNumber, lo::T, hi::T, o::Base.Ordering
        ) where {T<:Integer}
            return $(rop)(x, v, lo, hi, o)
        end
        function Base.$(op)(
            x::AnyTracedRVector, v::TracedRNumber, lo::T, hi::T, o::Base.Ordering
        ) where {T<:Integer}
            return $(rop)(x, v, lo, hi, o)
        end
    end
end

function Base.reverse(
    v::AnyTracedRVector{T}, start::Integer, stop::Integer=lastindex(v)
) where {T}
    reversed = copy(v)
    reversed[start:stop] = reverse!(v[start:stop])
    return reversed
end

function Base.reverse!(
    v::AnyTracedRVector{T}, start::Integer, stop::Integer=lastindex(v)
) where {T}
    reverse!(view(v, start:stop))
    return v
end

function Base.reverse!(v::AnyTracedRVector{T}) where {T}
    v_mat = materialize_traced_array(v)
    copyto!(v, @opcall(reverse(v_mat; dimensions=1)))
    return v
end

function Base._reverse!(a::AnyTracedRArray{T,N}, dims::NTuple{M,Int}) where {T,N,M}
    a_mat = materialize_traced_array(a)
    copyto!(a, @opcall(reverse(a_mat; dimensions=dims)))
    return a
end

function Base.circshift!(
    dest::AnyTracedRArray{T,N}, src, shiftamt::Base.DimsInteger
) where {T,N}
    return circshift_internal!(dest, src, shiftamt)
end
function Base.circshift!(dest::AnyTracedRArray{T,N}, src, shiftamt::Tuple{}) where {T,N}
    return circshift_internal!(dest, src, shiftamt)
end

function circshift_internal!(
    dest::AnyTracedRArray{T,N}, src, shiftamt::Base.DimsInteger
) where {T,N}
    src = Reactant.promote_to(TracedRArray{T,N}, materialize_traced_array(src))
    shiftamt = Base.fill_to_length(shiftamt, 0, Val(N))

    for i in 1:N
        amt = shiftamt[i] % size(src, i)
        amt == 0 && continue
        if amt > 0
            src1 = selectdim(src, i, (size(src, i) - amt + 1):size(src, i))
            src2 = selectdim(src, i, 1:(size(src, i) - amt))
        else
            src1 = selectdim(src, i, (-amt + 1):size(src, i))
            src2 = selectdim(src, i, 1:(-amt))
        end
        src = cat(materialize_traced_array(src1), materialize_traced_array(src2); dims=i)
    end

    copyto!(dest, src)
    return dest
end

struct BroadcastIterator{F}
    f::F
end

(fn::BroadcastIterator)(args...) = fn.f((args...,))

abstract type AbstractUnwrappedBroadcastRestoreFunction end

struct __Identity <: AbstractUnwrappedBroadcastRestoreFunction end
(::__Identity)(x) = x

function unwrapped_broadcast(f::F, x::Base.Iterators.Zip, original_dims) where {F}
    min_length = Reactant.call_with_native(minimum, length, x.is)
    itrs = [length(itr) > min_length ? itr[1:min_length] : itr for itr in x.is]
    result = if any(Base.Fix2(isa, AnyTracedRArray), itrs)
        broadcast(BroadcastIterator(f), itrs...)
    else
        unrolled_map(f, x)
    end
    return result, original_dims, __Identity()
end

function unwrapped_broadcast(f::F, x::Base.Iterators.Enumerate, original_dims) where {F}
    result = if x.itr isa AnyTracedRArray
        broadcast(
            BroadcastIterator(f),
            Reactant.promote_to(TracedRArray, 1:length(x.itr)),
            x.itr,
        )
    else
        unrolled_map(f, x)
    end
    return result, original_dims, __Identity()
end

function _maybe_reshape(x, x2::Base.Generator)
    if hasmethod(size, Tuple{eltype(x2)})
        return applicable(size, x2) ? reshape(x, size(x2)) : x
    end
    return x
end
function _maybe_reshape(x, x2)
    return applicable(size, x2) ? reshape(x, size(x2)) : x
end

function unwrapped_broadcast(f::F, xs, original_dims) where {F}
    return _maybe_reshape(unrolled_map(f, xs), xs), original_dims, __Identity()
end

# Note: once traced_call supports internal mutations, we can use traced_call here
function unrolled_map(f::F, itr) where {F}
    y = Reactant.call_with_reactant(iterate, itr)
    y === nothing && return []

    first, state = y
    res_first = Reactant.call_with_reactant(f, first)
    result = [res_first]

    while true
        y = Reactant.call_with_reactant(iterate, itr, state)
        y === nothing && break

        val, state = y
        res = Reactant.call_with_reactant(f, val)
        push!(result, res)
    end

    return result
end

# permutedims for TracedRArrays and wrappers
function Base.permutedims(A::AnyTracedRArray{T,N}, perm) where {T,N}
    return @opcall transpose(materialize_traced_array(A), Int64[perm...])
end

function Base.permutedims!(dest::AnyTracedRArray, src::AnyTracedRArray, perm)
    result = @opcall transpose(materialize_traced_array(src), Int64[perm...])
    set_mlir_data!(dest, get_mlir_data(result))
    return dest
end

function Base.push!(a::TracedRArray{T,1}, items...) where {T}
    items_cat = Reactant.promote_to(TracedRArray{T,1}, [items...])
    result = @opcall concatenate([a, items_cat], 1)
    set_mlir_data!(a, get_mlir_data(result))
    a.shape = result.shape
    return a
end

function Base.pushfirst!(a::TracedRArray{T,1}, items...) where {T}
    items_cat = Reactant.promote_to(TracedRArray{T,1}, [items...])
    result = @opcall concatenate([items_cat, a], 1)
    set_mlir_data!(a, get_mlir_data(result))
    a.shape = result.shape
    return a
end

function Base.pop!(a::TracedRArray{T,1}) where {T}
    @assert length(a) > 0
    val = @allowscalar a[end]
    sliced = @opcall slice(a, [1], [length(a) - 1])
    set_mlir_data!(a, get_mlir_data(sliced))
    a.shape = sliced.shape
    return val
end

function Base.popfirst!(a::TracedRArray{T,1}) where {T}
    @assert length(a) > 0
    val = @allowscalar a[1]
    sliced = @opcall slice(a, [2], [length(a)])
    set_mlir_data!(a, get_mlir_data(sliced))
    a.shape = sliced.shape
    return val
end

function Base.append!(a::TracedRArray{T,1}, b::TracedRArray{T,1}) where {T}
    result = @opcall concatenate(TracedRArray{T,1}[a, b], 1)
    set_mlir_data!(a, get_mlir_data(result))
    a.shape = result.shape
    return a
end

Base.extrema(A::TracedRArray) = minimum(A), maximum(A)

end
