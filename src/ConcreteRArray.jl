function get_buffer(
    x::Union{ConcretePJRTArray,ConcretePJRTNumber}; no_error_for_scalar=false
)
    if Sharding.is_sharded(x.sharding)
        # For scalars this is mostly replicated
        no_error_for_scalar && return first(x.data).buffer
        error("`x` is sharded, so `get_buffer` is not defined")
    end
    return only(x.data).buffer
end

for runtime in (:PJRT, :IFRT)
    numType = Symbol(:Concrete, runtime, :Number)
    arrType = Symbol(:Concrete, runtime, :Array)
    @eval function Base.collect(x::$(numType){T}) where {T}
        return collect($(arrType){T,0}(copy(x).data, (), x.sharding))
    end
end

# copy
function Base.copy(x::Union{AbstractConcreteArray,AbstractConcreteNumber})
    fn = compile(copy, (x,))
    return fn(x)
end

function Base.copy(X::ConcreteIFRTArray{T,D,P}) where {T,D,P}
    return ConcreteIFRTArray{T,D}(Base.copy(X.data), X.shape, X.sharding, X.padding)
end

function Base.copy(X::ConcretePJRTArray)
    return Core.Typeof(X)(Base.copy.(X.data), X.shape, X.sharding)
end

function Base.copy(X::ConcreteIFRTNumber)
    return Core.Typeof(X)(Base.copy(X.data), X.sharding)
end

function Base.copy(X::ConcretePJRTNumber)
    return Core.Typeof(X)(Base.copy.(X.data), X.sharding)
end

# deepcopy
function Base.deepcopy(x::Union{AbstractConcreteArray,AbstractConcreteNumber})
    return Base.copy(x)
end

# One more reason why users shouldn't call `deepcopy`
function Base.deepcopy_internal(
    x::Union{AbstractConcreteArray,AbstractConcreteNumber}, stackdict::IdDict
)
    haskey(stackdict, x) && return stackdict[x]::typeof(x)
    y = copy(x)
    stackdict[x] = y
    return y
end

Base.size(::AbstractConcreteNumber) = ()
Base.real(x::AbstractConcreteNumber{<:Real}) = x
function Base.rtoldefault(T::Type{<:AbstractConcreteNumber})
    return T(Base.rtoldefault(unwrapped_eltype(T)))
end

Base.strides(x::AbstractConcreteArray) = Base.size_to_strides(1, size(x)...)

Base.OneTo(x::AbstractConcreteNumber{<:Integer}) = Base.OneTo(to_number(x))

@static if isdefined(Base, :unchecked_oneto)
    function Base.unchecked_oneto(x::AbstractConcreteNumber{<:Integer})
        return Base.unchecked_oneto(to_number(x))
    end
end

# Ensure the device and client are the same as the input
for numType in (:ConcretePJRTNumber, :ConcreteIFRTNumber)
    @eval begin
        function Base.float(x::$(numType){T}) where {T}
            return $(numType)(
                float(T)(to_number(x));
                client=XLA.client(x),
                device=XLA.device(x),
                x.sharding,
            )
        end
        function Base.zero(x::$(numType){T}) where {T}
            return $(numType)(
                zero(T); client=XLA.client(x), device=XLA.device(x), x.sharding
            )
        end
        function Base.one(x::$(numType){T}) where {T}
            return $(numType)(
                one(T); client=XLA.client(x), device=XLA.device(x), x.sharding
            )
        end
    end
end

# written like this to avoid ambiguity errors
for T in Base.uniontypes(ReactantPrimitive)
    @eval (::Type{$(T)})(x::AbstractConcreteNumber) = convert($T, x)
end

function Base.convert(::Type{T}, x::AbstractConcreteNumber) where {T<:Number}
    T == typeof(x) && return x
    return convert(T, to_number(x))
end
function Base.convert(::Type{T}, x::AbstractConcreteNumber) where {T<:ReactantFloat8}
    T == typeof(x) && return x
    return convert(T, to_number(x))
end

Adapt.adapt_storage(::Type{T}, x::AbstractArray) where {T<:AbstractConcreteArray} = T(x)

"""
    ConcreteRArrayAdaptor(; materialize_ranges=false)

An [Adapt.jl](https://github.com/JuliaGPU/Adapt.jl) adaptor that converts the arrays inside
a structure into `ConcreteRArray`s:

```julia
Adapt.adapt(Reactant.ConcreteRArrayAdaptor(), x)
```

`Adapt.adapt` recurses through every type that defines `Adapt.adapt_structure`, so any
structure that can be moved to a GPU array type this way can be moved to `ConcreteRArray`s
too, without Reactant knowing about its type. Only arrays whose element type could be stored
in a `Reactant.ConcreteRArray` are converted; other arrays, numbers and `nothing` pass
through unchanged.

## Keyword Arguments

- `materialize_ranges::Bool = false`: Adapt rebuilds ranges (`UnitRange`, `StepRange`,
  `StepRangeLen`, `LinRange`, `Base.OneTo`) from their endpoints, so by default they stay
  CPU ranges, as with `Adapt.adapt(ConcreteRArray, x)`. With `materialize_ranges=true`
  they are collected into `ConcreteRArray`s instead.

See also [`to_rarray`](@ref), which traverses arbitrary structures with Reactant's own
tracing machinery and does not require `Adapt.adapt_structure` methods.
"""
@kwdef struct ConcreteRArrayAdaptor
    materialize_ranges::Bool = false
end

Adapt.adapt_storage(::ConcreteRArrayAdaptor, x::AbstractConcreteArray) = x
function Adapt.adapt_storage(::ConcreteRArrayAdaptor, x::AbstractArray{<:ReactantPrimitive})
    return to_rarray(x)
end

for R in (UnitRange, Base.OneTo, StepRange, StepRangeLen, LinRange)
    @eval function Adapt.adapt_structure(to::ConcreteRArrayAdaptor, r::$R)
        if to.materialize_ranges && eltype(r) <: ReactantPrimitive
            return to_rarray(collect(r))
        end
        return @invoke Adapt.adapt_structure(to::Any, r::$R)
    end
end

Base.size(x::AbstractConcreteArray) = x.shape

#     is_buffer_deleted(x)
#
# Return `true` if the device buffer(s) backing the concrete array or number # `x` have been
# freed (e.g. after donation). This is unrelated to `isempty`, which follows # Julia semantics
# and is `true` only for arrays with zero elements.
function is_buffer_deleted(x::Union{AbstractConcreteArray,AbstractConcreteNumber})
    data = x.data
    data isa Tuple && return any(isempty, data)
    return isempty(data)
end

function is_buffer_deleted(x::Union{WrappedConcretePJRTArray,WrappedConcreteIFRTArray})
    return is_buffer_deleted(ancestor(x))
end

function Base.convert(::Type{<:Array}, X::AbstractConcreteArray{T,N}) where {T,N}
    if has_padding(X)
        padding = get_padding(X)
        data = Array{T,N}(undef, (size(X) .+ padding)...)
        write_to_host_buffer!(data, X)
        return view(data, [1:size(X, i) for i in 1:ndims(X)]...)
    else
        data = Array{T,N}(undef, size(X)...)
        write_to_host_buffer!(data, X)
        return data
    end
end

function write_to_host_buffer!(data::Array, X::ConcretePJRTArray{T,N}) where {T,N}
    if Sharding.is_sharded(X)
        completed = Set{eltype(X.sharding.device_to_array_slices)}()
        for idx in 1:length(X.data)
            slice = X.sharding.device_to_array_slices[idx]
            slice ∈ completed && continue
            push!(completed, slice)
            data_slice = data[slice...]
            XLA.to_host(X.data[idx], data_slice, Sharding.NoSharding())
            data[slice...] .= data_slice
        end
    else
        XLA.to_host(XLA.synced_buffer(only(X.data)), data, Sharding.NoSharding())
    end
    return nothing
end

function write_to_host_buffer!(data::Array, X::ConcreteIFRTArray{T,N}) where {T,N}
    XLA.to_host(X.data, data, X.sharding)
    return nothing
end

const EAGER_OP_CACHE_MAX_SIZE = Ref{Int}(512)
const EAGER_OP_CACHE_LOCK = Base.ReentrantLock()
const EAGER_OP_CACHE = OrderedCollections.OrderedDict{Any,Any}()

function clear_eager_op_cache!()
    lock(EAGER_OP_CACHE_LOCK) do
        empty!(EAGER_OP_CACHE)
    end
    return nothing
end

function _get_or_compile_eager_op(key, compile_fn)
    key === nothing && return compile_fn()
    cached = lock(EAGER_OP_CACHE_LOCK) do
        if haskey(EAGER_OP_CACHE, key)
            val = EAGER_OP_CACHE[key]
            delete!(EAGER_OP_CACHE, key)
            EAGER_OP_CACHE[key] = val
            return val
        end
        return nothing
    end
    cached !== nothing && return cached
    fn = compile_fn()
    lock(EAGER_OP_CACHE_LOCK) do
        if !haskey(EAGER_OP_CACHE, key)
            max_sz = EAGER_OP_CACHE_MAX_SIZE[]
            if max_sz > 0
                while length(EAGER_OP_CACHE) >= max_sz
                    popfirst!(EAGER_OP_CACHE)
                end
                EAGER_OP_CACHE[key] = fn
            end
        end
    end
    return fn
end

function _eager_mesh_key(m::Sharding.Mesh)
    return (Tuple(m.device_ids), Tuple(m.logical_device_ids), m.axis_names, m.axis_sizes)
end

_eager_sharding_key(::Sharding.NoShardInfo) = :unsharded
_eager_sharding_key(::Sharding.NoSharding) = :unsharded
function _eager_sharding_key(s::Sharding.ShardInfo)
    inner = _eager_sharding_key(s.sharding)
    inner === nothing && return nothing
    return (:shardinfo, inner, Tuple(s.device_to_array_slices))
end
_eager_sharding_key(s::Sharding.Replicated) = (:replicated, _eager_mesh_key(s.mesh))
function _eager_sharding_key(s::Sharding.NamedSharding)
    return (
        :named,
        _eager_mesh_key(s.mesh),
        Tuple(Tuple(x) for x in s.partition_spec),
        s.is_closed,
        s.priority,
        Tuple(Tuple(x) for x in s.subaxes),
    )
end
function _eager_sharding_key(s::Sharding.DimsSharding)
    return (
        :dims,
        _eager_mesh_key(s.mesh),
        s.dims,
        Tuple(s.partition_spec),
        s.is_closed,
        s.priority,
    )
end
_eager_sharding_key(_) = nothing

function _eager_arg_key(x::ConcreteIFRTArray)
    skey = _eager_sharding_key(x.sharding)
    skey === nothing && return nothing
    return (typeof(x), x.shape, x.padding, skey, XLA.client(x), XLA.device(x))
end

function _eager_arg_key(x::ConcretePJRTArray)
    skey = _eager_sharding_key(x.sharding)
    skey === nothing && return nothing
    return (typeof(x), x.shape, skey, XLA.client(x), XLA.device(x))
end

function _eager_arg_key(x::Union{ConcreteIFRTNumber,ConcretePJRTNumber})
    skey = _eager_sharding_key(x.sharding)
    skey === nothing && return nothing
    return (typeof(x), skey, XLA.client(x), XLA.device(x))
end

function _eager_index_key(idx)
    if idx isa Union{AbstractUnitRange{<:Integer},Base.Slice,Colon,Integer}
        return idx
    end
    return nothing
end

function _eager_arg_key(x::SubArray)
    pkey = _eager_arg_key(parent(x))
    pkey === nothing && return nothing
    pidxs = parentindices(x)
    ikeys = map(_eager_index_key, pidxs)
    any(isnothing, ikeys) && return nothing
    return (:subarray, typeof(x), pkey, ikeys)
end

function _eager_arg_key(x::Base.ReshapedArray)
    pkey = _eager_arg_key(parent(x))
    pkey === nothing && return nothing
    return (:reshaped, typeof(x), size(x), pkey)
end

function _eager_arg_key(
    x::Union{PermutedDimsArray,LinearAlgebra.Adjoint,LinearAlgebra.Transpose}
)
    pkey = _eager_arg_key(parent(x))
    pkey === nothing && return nothing
    return (:wrapped, typeof(x), pkey)
end

_eager_arg_key(_) = nothing

function _concrete_scalar_for(a::ConcreteIFRTArray{T}, val) where {T}
    v = convert(T, val isa AbstractConcreteNumber ? to_number(val) : val)
    sharded = Sharding.is_sharded(a)
    sharding = sharded ? Sharding.Replicated(a.sharding.mesh) : Sharding.NoSharding()
    device = sharded ? nothing : XLA.device(a)
    return ConcreteIFRTNumber{T}(v; client=XLA.client(a), device, sharding)
end

function _concrete_scalar_for(a::ConcretePJRTArray{T}, val) where {T}
    v = convert(T, val isa AbstractConcreteNumber ? to_number(val) : val)
    sharded = Sharding.is_sharded(a)
    sharding = sharded ? Sharding.Replicated(a.sharding.mesh) : Sharding.NoSharding()
    device = sharded ? nothing : XLA.device(a)
    return ConcretePJRTNumber{T}(v; client=XLA.client(a), device, sharding)
end

function _compile_eager_fill!(x, val_r)
    ancestor_x = ancestor(x)
    kx = _eager_arg_key(x)
    kv = _eager_arg_key(val_r)
    opt = if kx === nothing || Sharding.is_sharded(ancestor_x) || has_padding(ancestor_x)
        :all
    else
        :canonicalize
    end
    key = (kx === nothing || kv === nothing) ? nothing : (:fill!, opt, kx, kv)
    return _get_or_compile_eager_op(key, () -> compile(fill!, (x, val_r); optimize=opt))
end

function _compile_eager_copyto!(dest, src)
    ancestor_dest = ancestor(dest)
    ancestor_src = ancestor(src)
    aliased = ancestor_dest === ancestor_src
    kd = aliased ? nothing : _eager_arg_key(dest)
    ks = aliased ? nothing : _eager_arg_key(src)
    opt =
        if aliased ||
            kd === nothing ||
            ks === nothing ||
            Sharding.is_sharded(ancestor_dest) ||
            Sharding.is_sharded(ancestor_src) ||
            has_padding(ancestor_dest) ||
            has_padding(ancestor_src)
            :all
        else
            :noopt
        end
    key = (kd === nothing || ks === nothing) ? nothing : (:mycopyto!, opt, kd, ks)
    return _get_or_compile_eager_op(
        key, () -> compile(mycopyto!, (dest, src); optimize=opt)
    )
end

function Base.convert(
    ::Type{<:Array}, X::Union{WrappedConcretePJRTArray,WrappedConcreteIFRTArray}
)
    ancestor_X = ancestor(X)
    kx = _eager_arg_key(X)
    opt = if kx === nothing || Sharding.is_sharded(ancestor_X) || has_padding(ancestor_X)
        :all
    else
        :canonicalize
    end
    key = kx === nothing ? nothing : (:materialize_traced_array, opt, kx)
    fn = _get_or_compile_eager_op(
        key, () -> compile(TracedUtils.materialize_traced_array, (X,); optimize=opt)
    )
    return convert(Array, fn(X))
end

Base.Array(x::Union{AnyConcretePJRTArray,AnyConcreteIFRTArray}) = convert(Array, x)

"""
    synchronize(x::Union{ConcretePJRTArray,ConcretePJRTNumber})
    synchronize(x::Union{ConcreteIFRTArray,ConcreteIFRTNumber})

Blocks until the computation is complete. Returns `nothing`.
Does nothing if the input is not supported by Reactant.
For tuples, synchronizes each element of the tuple.

!!! note
    This function is internal and is not part of the public API. 
    Prefer `@compile` with `sync=true` to compile functions that block until the computation is complete instead of calling this function.
"""
synchronize(any) = nothing
synchronize(tuple::Tuple) = foreach(synchronize, tuple)

function synchronize(x::Union{ConcretePJRTArray,ConcretePJRTNumber})
    foreach(wait, x.data)
    return nothing
end
function synchronize(x::Union{ConcreteIFRTArray,ConcreteIFRTNumber})
    wait(x.data)
    return nothing
end

function to_number(tp::Base.TwicePrecision)
    return Base.TwicePrecision(to_number(tp.hi), to_number(tp.lo))
end

to_number(x::Number) = x

function to_number(X::ConcretePJRTScalar{T}) where {T}
    data = Ref{T}()
    XLA.to_host(get_buffer(X; no_error_for_scalar=true), data, X.sharding)
    return data[]
end

function to_number(X::ConcreteIFRTScalar{T}) where {T}
    data = Ref{T}()
    XLA.to_host(X.data, data, X.sharding)
    return data[]
end

function Base.convert(
    ::Type{T}, x::Union{ConcretePJRTScalar{T},ConcreteIFRTScalar{T}}
) where {T<:Number}
    return to_number(x)
end
function Base.convert(
    ::Type{T}, x::Union{ConcretePJRTScalar{T},ConcreteIFRTScalar{T}}
) where {T<:ReactantFloat8}
    return to_number(x)
end

for jlop in (
    :(Base.abs),
    :(Base.abs2),
    :(Base.:-),
    :(Base.inv),
    :(Base.sign),
    :(Base.conj),
    :(Base.imag),
    :(Base.eps),
    :(Base.sqrt),
    :(Base.cbrt),
    :(Base.exp),
    :(Base.exp2),
    :(Base.expm1),
    :(Base.log),
    :(Base.log2),
    :(Base.log10),
    :(Base.log1p),
    :(Base.sin),
    :(Base.cos),
    :(Base.tan),
    :(Base.sinh),
    :(Base.cosh),
    :(Base.tanh),
    :(Base.asin),
    :(Base.acos),
    :(Base.atan),
    :(Base.asinh),
    :(Base.acosh),
    :(Base.atanh),
)
    @eval $(jlop)(x::AbstractConcreteNumber) = $(jlop)(to_number(x))
end

for jlop in (
        :(Base.isless),
        :(Base.:+),
        :(Base.:-),
        :(Base.:*),
        :(Base.:/),
        :(Base.:^),
        :(Base.:(==)),
    ),
    T in (AbstractConcreteNumber, AbstractConcreteArray{<:Number,0})

    @eval begin
        $(jlop)(x::$(T), y::$(T)) = $(jlop)(to_number(x), to_number(y))
        $(jlop)(x::$(T), y::Number) = $(jlop)(to_number(x), y)
        $(jlop)(x::Number, y::$(T)) = $(jlop)(x, to_number(y))

        $(jlop)(x::$(T), y::TracedRNumber) = throw(MethodError(jlop, (x, y)))
        $(jlop)(x::TracedRNumber, y::$(T)) = throw(MethodError(jlop, (x, y)))
    end
end

for T in (AbstractConcreteNumber, AbstractConcreteArray{<:Number,0})
    @eval Base.div(x::$(T), y::$(T), r::RoundingMode=RoundToZero) =
        div(to_number(x), to_number(y), r)
    @eval Base.div(x::$(T), y::Number, r::RoundingMode=RoundToZero) =
        div(to_number(x), y, r)
    @eval Base.div(x::Number, y::$(T), r::RoundingMode=RoundToZero) =
        div(x, to_number(y), r)

    @eval Base.div(x::$(T), y::TracedRNumber, r::RoundingMode=RoundToZero) =
        div(to_number(x), y, r)
    @eval Base.div(x::TracedRNumber, y::$(T), r::RoundingMode=RoundToZero) =
        div(x, to_number(y), r)
    @eval Base.div(x::TracedRNumber{S}, y::$(T), r::RoundingMode) where {S<:Integer} =
        div(x, to_number(y), r)
    @eval Base.div(x::TracedRNumber{S}, y::$(T), r::RoundingMode) where {S<:AbstractFloat} =
        div(x, to_number(y), r)
    @eval Base.div(x::$(T), y::TracedRNumber{S}, r::RoundingMode) where {S<:Integer} =
        div(to_number(x), y, r)
    @eval Base.div(x::$(T), y::TracedRNumber{S}, r::RoundingMode) where {S<:AbstractFloat} =
        div(to_number(x), y, r)
end

for T in (Integer, Rational)
    @eval Base.:^(x::AbstractConcreteNumber, y::$(T)) = ^(to_number(x), y)
end
Base.:^(::Irrational{:ℯ}, x::AbstractConcreteNumber) = exp(x)

for jlop in (
        :(Base.isnan),
        :(Base.isfinite),
        :(Base.isinf),
        :(Base.isinteger),
        :(Base.signbit),
        :(Base.iszero),
        :(Base.isone),
    ),
    T in (AbstractConcreteNumber, AbstractConcreteArray{<:Any,0})

    @eval $(jlop)(x::$(T)) = $(jlop)(to_number(x))
end

for (T1, T2) in (
    (AbstractConcreteNumber, AbstractConcreteNumber),
    (AbstractConcreteNumber, Number),
    (Number, AbstractConcreteNumber),
    (AbstractConcreteArray{<:Any,0}, Number),
    (Number, AbstractConcreteArray{<:Any,0}),
)
    @eval begin
        function Base.isapprox(x::$(T1), y::$(T2); kwargs...)
            return Base.isapprox(to_number(x), to_number(y); kwargs...)
        end
        function Base.isapprox(
            x::AbstractArray{<:$(T1)}, y::AbstractArray{<:$(T2)}; kwargs...
        )
            return Base.isapprox(to_number.(x), to_number.(y); kwargs...)
        end
    end
end

for (T1, T2) in (
    (AnyConcretePJRTArray, AbstractArray),
    (AbstractArray, AnyConcretePJRTArray),
    (AnyConcretePJRTArray, AnyConcretePJRTArray),
    (AnyConcreteIFRTArray, AbstractArray),
    (AbstractArray, AnyConcreteIFRTArray),
    (AnyConcreteIFRTArray, AnyConcreteIFRTArray),
    (AnyConcretePJRTArray, AnyConcreteIFRTArray),
    (AnyConcreteIFRTArray, AnyConcretePJRTArray),
)
    @eval begin
        function Base.isapprox(x::$(T1), y::$(T2); kwargs...)
            return Base.isapprox(convert(Array, x), convert(Array, y); kwargs...)
        end
        Base.:(==)(x::$(T1), y::$(T2)) = convert(Array, x) == convert(Array, y)
    end
end

function Base.show(io::IO, X::Union{ConcretePJRTScalar,ConcreteIFRTScalar})
    if is_buffer_deleted(X)
        print(io, "<Empty Buffer eltype $(eltype(X)) of size $(size(X))>")
        return nothing
    end
    print(io, "$(typeof(X))(")
    show(io, to_number(X))
    print(io, ")")
    return nothing
end

function Base.print_array(io::IO, X::Union{AnyConcretePJRTArray,AnyConcreteIFRTArray})
    if is_buffer_deleted(X)
        print(io, "<Empty Buffer eltype $(eltype(X)) of size $(size(X))>")
        return nothing
    end
    return Base.print_array(io, convert(Array, X))
end

function Base.showarg(
    io::IO, a::Union{ConcretePJRTArray{T,N},ConcreteIFRTArray{T,N}}, toplevel
) where {T,N}
    toplevel || print(io, "::")
    print(io, "$(typeof(a).name.wrapper){$T,$N}")
    if Sharding.is_sharded(a)
        (; hlo_sharding) = Sharding.HloSharding(
            Sharding.unwrap_shardinfo(a.sharding), size(a)
        )
        print(io, " with \"mhlo.sharding = $(string(hlo_sharding))\"")
    end
    return nothing
end

function Base.show(io::IO, X::Union{AnyConcretePJRTArray,AnyConcreteIFRTArray})
    if is_buffer_deleted(X)
        print(io, "<Empty Buffer eltype $(eltype(X)) of size $(size(X))>")
        return nothing
    end
    print(io, "$(typeof(X))(")
    show(io, convert(Array, X))
    print(io, ")")
    return nothing
end

# To avoid ambiguity
function Base.show(
    io::IO,
    v::LinearAlgebra.Adjoint{
        <:Real,<:Union{AnyConcretePJRTArray{T,1},AnyConcreteIFRTArray{T,1}}
    },
) where {T}
    print(io, "adjoint(")
    show(io, parent(v))
    print(io, ")")
    return nothing
end

function Base.show(
    io::IO,
    v::LinearAlgebra.Transpose{
        <:Number,<:Union{AnyConcretePJRTArray{T,1},AnyConcreteIFRTArray{T,1}}
    },
) where {T}
    print(io, "transpose(")
    show(io, parent(v))
    print(io, ")")
    return nothing
end

function Base.getindex(
    a::ConcretePJRTArray{T,N}, args::Vararg{Int,N}
) where {T<:ReactantPrimitive,N}
    is_buffer_deleted(a) && throw("Cannot getindex from empty buffer")

    wait(a)
    if buffer_on_cpu(a) && !Sharding.is_sharded(a)
        buf = get_buffer(a)
        GC.@preserve buf begin
            ptr = Base.unsafe_convert(Ptr{T}, XLA.unsafe_buffer_pointer(buf))
            start = 0
            for i in 1:N
                start *= size(a, N - i + 1)
                start += (args[N - i + 1] - 1)
            end
            start += 1
            return unsafe_load(ptr, start)
        end
    end

    GPUArraysCore.assertscalar("getindex(::ConcretePJRTArray, ::Vararg{Int, N})")
    return convert(Array, a)[args...]
end

function Base.getindex(
    a::ConcreteIFRTArray{T,N}, args::Vararg{Int,N}
) where {T<:ReactantPrimitive,N}
    GPUArraysCore.assertscalar("getindex(::ConcreteIFRTArray, ::Vararg{Int, N})")
    return convert(Array, a)[args...]
end

function Base.getindex(
    a::Union{ConcreteIFRTArray{T,N},ConcretePJRTArray{T,N}}, args::Vararg{Any,N}
) where {T<:ReactantPrimitive,N}
    return compile(getindex, (a, args...))(a, args...)
end

# This doesn't follow the semantics of getindex with ranges. It is mostly meant to be used
# inside Compiler.jl
function _fast_slice(a::AbstractConcreteArray{T,N}, args::Vararg{UnitRange,N}) where {T,N}
    # Avoid slicing all-together
    args == ntuple(Base.Fix1(UnitRange, 1) ∘ Base.Fix1(size, a), N) && return a
    # For all other cases do a compile
    fn = compile(getindex, (a, args...))
    return fn(a, args...)
end

_fast_slice(a::AbstractConcreteNumber) = a

function mysetindex!(a, v, args::Vararg{Any,N}) where {N}
    setindex!(a, v, args...)
    return nothing
end

function Base.setindex!(a::ConcretePJRTArray{T}, v, args::Vararg{Int,N}) where {T,N}
    is_buffer_deleted(a) && throw("Cannot setindex! to empty buffer")

    wait(a)
    if buffer_on_cpu(a) && !Sharding.is_sharded(a)
        buf = get_buffer(a)
        GC.@preserve buf begin
            ptr = Base.unsafe_convert(Ptr{T}, XLA.unsafe_buffer_pointer(buf))
            start = 0
            for i in 1:N
                start *= size(a, N - i + 1)
                start += (args[N - i + 1] - 1)
            end
            start += 1
            unsafe_store!(ptr, v, start)
        end
        return a
    end

    GPUArraysCore.assertscalar("setindex!(::ConcretePJRTArray, ::Any, ::Vararg{Int, N})")
    fn = compile(mysetindex!, (a, v, args...))
    fn(a, v, args...)
    return a
end

function Base.setindex!(a::ConcreteIFRTArray, v, args::Vararg{Int,N}) where {N}
    is_buffer_deleted(a) && throw("Cannot setindex! to empty buffer")

    GPUArraysCore.assertscalar("setindex!(::ConcreteIFRTArray, ::Any, ::Vararg{Int, N})")
    fn = compile(mysetindex!, (a, v, args...))
    fn(a, v, args...)
    return a
end

function Base.similar(
    ::Type{<:ConcretePJRTArray},
    ::Type{S},
    dims::Dims;
    client::Union{Nothing,XLA.PJRT.Client}=nothing,
    idx::Union{Int,Nothing}=nothing,
    device::Union{Nothing,XLA.PJRT.Device}=nothing,
    sharding::Sharding.AbstractSharding=Sharding.NoSharding(),
) where {S}
    return ConcretePJRTArray{S}(
        undef, dims; client=client, idx=idx, device=device, sharding=sharding
    )
end

function Base.similar(
    a::ConcretePJRTArray{T,N,D}, ::Type{S}=T, dims::Dims=size(a)
) where {S,T,N,D}
    if D == 1 && !Sharding.is_sharded(a.sharding)
        return ConcretePJRTArray{S,length(dims),1}(
            (similar(only(a.data), S, dims),), dims, a.sharding
        )
    end
    shardinfo = if dims == size(a)
        a.sharding
    else
        base_sharding = if length(dims) == N
            a.sharding
        else
            Sharding.Replicated(a.sharding.mesh)
        end
        device_to_array_slices, sharding = Sharding.sharding_to_array_slices(
            base_sharding, dims; return_updated_sharding=Val(true), client=XLA.client(a)
        )
        Sharding.ShardInfo(sharding, device_to_array_slices)
    end
    slices = shardinfo.device_to_array_slices
    @assert length(slices) == D
    sdata = ntuple(Val(D)) do i
        Base.@_inline_meta
        similar(a.data[i], S, Dims(length.(slices[i])))
    end
    return ConcretePJRTArray{S,length(dims),D}(sdata, dims, shardinfo)
end

Base.similar(a::ConcretePJRTArray, dims::Dims) = similar(a, eltype(a), dims)

# A concrete array asked for a traced element type (e.g. via LinearAlgebra's
# generic `similar`/`\` while tracing) cannot hold traced values in its device
# buffer, so produce a traced array instead.
function Base.similar(::ConcretePJRTArray, ::Type{S}, dims::Dims) where {S<:TracedRNumber}
    return similar(TracedRArray{unwrapped_eltype(S)}, dims)
end

function Base.similar(AT::Type{<:ConcretePJRTArray{T}}, dims::Dims; kwargs...) where {T}
    return similar(AT, T, dims; kwargs...)
end

function Base.similar(
    a::ConcreteIFRTArray{T,N}, ::Type{S}=T, dims::Dims=size(a)
) where {T,N,S}
    sharding = if Sharding.is_sharded(a.sharding) && length(dims) != N
        Sharding.Replicated(a.sharding.mesh)
    else
        a.sharding
    end
    return ConcreteIFRTArray(
        Array{S}(undef, dims); client=XLA.client(a), device=XLA.device(a), sharding
    )
end
function Base.similar(::ConcreteIFRTArray, ::Type{S}, dims::Dims) where {S<:TracedRNumber}
    return similar(TracedRArray{unwrapped_eltype(S)}, dims)
end
Base.similar(a::ConcreteIFRTArray, dims::Dims) = similar(a, eltype(a), dims)
function Base.similar(::Type{ConcreteIFRTArray{T}}, dims::Dims) where {T}
    return ConcreteIFRTArray{T}(undef, dims)
end

# Broadcasting interface
function Broadcast.BroadcastStyle(::Type{<:ConcretePJRTArray})
    return Broadcast.ArrayStyle{ConcretePJRTArray}()
end
function Broadcast.BroadcastStyle(::Type{<:ConcreteIFRTArray})
    return Broadcast.ArrayStyle{ConcreteIFRTArray}()
end

function Base.similar(
    bc::Broadcast.Broadcasted{Broadcast.ArrayStyle{ConcretePJRTArray}}, ::Type{T}
) where {T}
    return similar(ConcretePJRTArray, T, axes(bc))
end

function Base.similar(
    bc::Broadcast.Broadcasted{Broadcast.ArrayStyle{ConcreteIFRTArray}}, ::Type{T}
) where {T}
    return similar(ConcreteIFRTArray, T, axes(bc))
end

@static if VERSION < v"1.11"
    # On Julia < 1.11, `Broadcast.flatten` builds the flattened function out of
    # recursively nested vararg closures. For deeply nested broadcasts (e.g.
    # `x .+ (a .+ (v .+ (1 .+ b)))`) inference gives up on that closure and the
    # flattened broadcast infers as `Any`, even though the un-flattened one infers
    # fine. That breaks both `combine_eltypes` (eager CPU path) and tracing of the
    # flattened function (compiled path). Julia 1.11 rewrote `flatten`
    # (JuliaLang/julia#43322) to be inference friendly; this is a backport of that
    # implementation. See #3339.
    function flatten_broadcasted(bc::Broadcast.Broadcasted)
        Broadcast.isflat(bc) && return bc
        args = Broadcast.cat_nested(bc)
        makeargs = _bc_make_makeargs(bc.args)
        f = Base.maybeconstructor(bc.f)
        newf = (args...) -> (@inline; f(_bc_prepare_args(makeargs, args)...))
        return Broadcast.Broadcasted(bc.style, newf, args, bc.axes)
    end

    _bc_make_makeargs(args::Tuple) = _bc_make_makeargs(args, 1)[1]

    @inline function _bc_make_makeargs(args::Tuple, n::Int)
        head, n = _bc_make_makeargs1(args[1], n)
        rest, n = _bc_make_makeargs(Base.tail(args), n)
        return (head, rest...), n
    end
    _bc_make_makeargs(::Tuple{}, n::Int) = (), n

    struct _BroadcastPick{N} <: Function end
    (::_BroadcastPick{N})(@nospecialize(args::Tuple)) where {N} = args[N]

    @inline _bc_make_makeargs1(_, n::Int) = _BroadcastPick{n}(), n + 1
    @inline function _bc_make_makeargs1(bc::Broadcast.Broadcasted, n::Int)
        makeargs, n = _bc_make_makeargs(bc.args, n)
        f = Base.maybeconstructor(bc.f)
        makeargs1 = (args::Tuple) -> (@inline; f(_bc_prepare_args(makeargs, args)...))
        return makeargs1, n
    end

    @inline function _bc_prepare_args(makeargs::Tuple, @nospecialize(x::Tuple))
        return (makeargs[1](x), _bc_prepare_args(Base.tail(makeargs), x)...)
    end
    @inline _bc_prepare_args(makeargs::Tuple{Any}, @nospecialize(x::Tuple)) =
        (makeargs[1](x),)
    _bc_prepare_args(::Tuple{}, ::Tuple) = ()
else
    const flatten_broadcasted = Broadcast.flatten
end

# TODO(#2255) replace this copy for `setindex!` maybe? how to copy data to already existing buffer? (i.e. `copyto!`)
function Base.copy(bc::Base.Broadcast.Broadcasted{Broadcast.ArrayStyle{ConcretePJRTArray}})
    bc = flatten_broadcasted(bc)
    for x in bc.args
        x isa ConcretePJRTArray && wait(x)
    end

    if all(buffer_on_cpu, bc.args) && all(
        x ->
            !(x isa ConcretePJRTArray) ||
                (x isa ConcretePJRTArray && !Sharding.is_sharded(x)),
        bc.args,
    )
        ElType = Base.Broadcast.combine_eltypes(bc.f, bc.args)
        if !Base.isconcretetype(ElType)
            throw(
                ErrorException(
                    "`copy` on `ConcretePJRTArray` for non-concrete eltype is not implemented",
                ),
            )
        end

        aux = similar(ConcretePJRTArray, ElType, length.(axes(bc)))

        copyto!(aux, convert(Broadcast.Broadcasted{Nothing}, bc))
        return ConcretePJRTArray(aux) # TODO(#2255): result should be on correct device?
    end

    fn = compile(Broadcast.BroadcastFunction(bc.f), (bc.args...,))
    return fn(bc.args...)
end

function Base.copy(bc::Base.Broadcast.Broadcasted{Broadcast.ArrayStyle{ConcreteIFRTArray}})
    bc = flatten_broadcasted(bc)
    fn = compile(Broadcast.BroadcastFunction(bc.f), (bc.args...,))
    return fn(bc.args...)
end

function mycopyto!(dest, src)
    dest .= src # use broadcasting instead of copyto!
    return nothing
end

for aType in (:ConcretePJRTArray, :ConcreteIFRTArray)
    @eval begin
        function Base.copyto!(
            dest::$(aType){<:TracedRNumber}, src::$(aType){<:TracedRNumber}
        )
            throw(MethodError(copyto!, (dest, src)))
        end

        function Base.copyto!(dest::$(aType), src::$(aType))
            # We can't directly set the data field. it will alias the inner buffers without
            # actually copying them.
            fn = _compile_eager_copyto!(dest, src)
            fn(dest, src)
            return dest
        end
    end
end

function Base.copyto!(dest::UnionAnyConcreteRArray, src::AbstractConcreteArray)
    fn = _compile_eager_copyto!(dest, src)
    fn(dest, src)
    return dest
end

for aType in (:ConcretePJRTArray, :ConcreteIFRTArray)
    anyaType = Symbol(:Any, aType)
    @eval function Base.copyto!(dest::$(anyaType), src::Array{<:ReactantPrimitive})
        ancestor_dest = ancestor(dest)
        return copyto!(
            dest,
            $(aType)(
                src;
                sharding=ancestor_dest.sharding,
                client=XLA.client(ancestor_dest),
                device=XLA.device(ancestor_dest),
            ),
        )
    end
end

function Base.copyto!(
    dest::Array{T}, doffs::Int64, src::ConcreteIFRTArray{T}, soffs::Int64, n::Int64
) where {T<:ReactantPrimitive}
    n == 0 && return dest
    n > 0 || Base._throw_argerror("Number of elements to copy must be non-negative.")
    @boundscheck checkbounds(dest, doffs:(doffs + n - 1))
    @boundscheck checkbounds(src, soffs:(soffs + n - 1))

    if n != length(src)
        throw(AssertionError("Only full array copyto! supported from ConcreteIFRTArray"))
    end
    if doffs != 1
        throw(AssertionError("Dest offset not yet supported in ConcreteIFRTArray copyto!"))
    end

    src_async = src.data
    src_sync = src_async.buffer
    wait(src_async)

    GC.@preserve dest src_sync begin
        MLIR.API.ifrt_array_copy_to_host_buffer(src_sync.buffer, pointer(dest, doffs))
    end

    return dest
end

# For the shard of an array of size `sz` that holds `slice`, returns the range of
# (column-major) linear indices into the shard whose elements have a linear index into the
# full array within `rng`, along with those linear indices into the full array. Since both
# orderings are column-major, the elements of a shard that overlap `rng` are contiguous.
function shard_linear_overlap(sz::Dims, slice, rng::UnitRange{Int64})
    # An empty slice means that the whole array is present on the device.
    slice = isempty(slice) ? map(Base.OneTo, sz) : slice
    full_idxs = vec(view(LinearIndices(sz), slice...))
    shard_rng =
        searchsortedfirst(full_idxs, first(rng)):searchsortedlast(full_idxs, last(rng))
    return shard_rng, view(full_idxs, shard_rng)
end

function Base.copyto!(
    dest::Array{T}, doffs::Int64, src::ConcretePJRTArray{T}, soffs::Int64, n::Int64
) where {T<:ReactantPrimitive}
    n == 0 && return dest
    n > 0 || Base._throw_argerror("Number of elements to copy must be non-negative.")
    @boundscheck checkbounds(dest, doffs:(doffs + n - 1))
    @boundscheck checkbounds(src, soffs:(soffs + n - 1))

    client = XLA.client(src)

    if length(src.data) != 1
        # Sharded array: each buffer only holds a slice of the array, so only read the
        # part of each shard that overlaps the requested range.
        slices = src.sharding.device_to_array_slices
        @assert length(slices) == length(src.data)
        completed = Set{eltype(slices)}()
        for (src_async, slice) in zip(src.data, slices)
            # The same slice can be replicated across multiple devices.
            slice ∈ completed && continue
            push!(completed, slice)
            shard_rng, src_idxs = shard_linear_overlap(
                size(src), slice, soffs:(soffs + n - 1)
            )
            isempty(shard_rng) && continue
            chunk = Vector{T}(undef, length(shard_rng))
            unsafe_copyto_from_pjrt_buffer!(
                client, chunk, 1, src_async, first(shard_rng), length(shard_rng)
            )
            for (i, src_idx) in enumerate(src_idxs)
                @inbounds dest[doffs + src_idx - soffs] = chunk[i]
            end
        end
        return dest
    end

    unsafe_copyto_from_pjrt_buffer!(client, dest, doffs, src.data[1], soffs, n)
    return dest
end

# Copies `n` elements of the single PJRT buffer `src_async` (starting at element `soffs`)
# into `dest` (starting at `doffs`). The caller must ensure the ranges are in bounds.
function unsafe_copyto_from_pjrt_buffer!(
    client, dest::Array{T}, doffs::Int64, src_async, soffs::Int64, n::Int64
) where {T}
    src_sync = src_async.buffer
    wait(src_async)
    wait(XLA.PJRT.ready_future(src_sync))

    GC.@preserve client src_sync dest begin
        MLIR.API.CopyFromBuffer(
            client.client,
            src_sync.buffer,
            pointer(dest, doffs),
            (soffs - 1) * sizeof(T),
            n * sizeof(T),
            C_NULL,
        )
    end

    return nothing
end

function Base.copyto!(
    dest::Array{T}, src::Union{ConcretePJRTArray{T},ConcreteIFRTArray{T}}
) where {T<:ReactantPrimitive}
    return copyto!(dest, 1, src, 1, length(src))
end

function Base.copyto!(
    dest::ConcretePJRTArray{T}, doffs::Int64, src::Array{T}, soffs::Int64, n::Int64
) where {T<:ReactantPrimitive}
    n == 0 && return dest
    n > 0 || Base._throw_argerror("Number of elements to copy must be non-negative.")
    @boundscheck checkbounds(dest, doffs:(doffs + n - 1))
    @boundscheck checkbounds(src, soffs:(soffs + n - 1))

    client = XLA.client(dest)

    if length(dest.data) != 1
        # Sharded array: each buffer only holds a slice of the array, so writing `n`
        # elements into the first buffer would overrun it. Instead only update the part
        # of each shard that overlaps the requested range.
        slices = dest.sharding.device_to_array_slices
        @assert length(slices) == length(dest.data)
        for (dest_async, slice) in zip(dest.data, slices)
            shard_rng, dest_idxs = shard_linear_overlap(
                size(dest), slice, doffs:(doffs + n - 1)
            )
            isempty(shard_rng) && continue
            chunk = T[@inbounds(src[soffs + dest_idx - doffs]) for dest_idx in dest_idxs]
            unsafe_copyto_pjrt_buffer!(
                client, dest_async, chunk, 1, first(shard_rng), length(shard_rng)
            )
        end
        return dest
    end

    unsafe_copyto_pjrt_buffer!(client, dest.data[1], src, soffs, doffs, n)
    return dest
end

# Copies `n` elements of `src` (starting at `soffs`) into the single PJRT buffer `dest_async`
# (starting at element `doffs`). The caller must ensure the ranges are in bounds.
function unsafe_copyto_pjrt_buffer!(
    client, dest_async, src::Array{T}, soffs::Int64, doffs::Int64, n::Int64
) where {T}
    dest_sync = dest_async.buffer
    wait(dest_async)
    wait(XLA.PJRT.ready_future(dest_sync))

    # On platforms where the device buffer can't be written in place (TPU through the
    # PJRT C API), `CopyToBuffer` frees the old buffer and returns a replacement
    # holding the updated contents through this out-parameter.
    new_buffer = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve dest_sync client src begin
        MLIR.API.CopyToBuffer(
            client.client,
            dest_sync.buffer,
            pointer(src, soffs),
            (doffs - 1) * sizeof(T),
            n * sizeof(T),
            new_buffer,
        )
    end
    if new_buffer[] != C_NULL
        # The old buffer has already been freed by `CopyToBuffer`; adopt the new one so
        # the finalizer releases it (and doesn't double free the old one).
        dest_sync.buffer = new_buffer[]
    end

    return nothing
end

function Base.copyto!(
    dest::ConcretePJRTArray{T}, src::Array{T}
) where {T<:ReactantPrimitive}
    return copyto!(dest, 1, src, 1, length(src))
end

for aType in (:ConcretePJRTArray, :ConcreteIFRTArray)
    @eval begin
        function Base.copyto!(
            dest::AbstractConcreteArray,
            src::Broadcast.Broadcasted{Broadcast.ArrayStyle{$(aType)}},
        )
            dest.data = copy(src).data
            return dest
        end

        function Base.copyto!(
            dest::Array, src::Broadcast.Broadcasted{Broadcast.ArrayStyle{$(aType)}}
        )
            write_to_host_buffer!(dest, copy(src))
            return dest
        end

        function Base.copyto!(
            dest::AbstractArray, src::Broadcast.Broadcasted{Broadcast.ArrayStyle{$(aType)}}
        )
            copyto!(dest, convert(Array, copy(src)))
            return dest
        end

        function Base.copyto!(
            dest::SubArray{<:Any,<:Any,<:$(aType)}, src::SubArray{<:Any,<:Any,<:Array}
        )
            return Base.copyto!(dest, convert(Array, copy(src)))
        end

        function Base.copyto!(
            dest::SubArray{<:TracedRNumber,<:Any,<:$(aType)},
            src::SubArray{<:TracedRNumber,<:Any,<:Array},
        )
            throw(MethodError(copyto!, (dest, src)))
        end
    end
end

Base.collect(x::AbstractConcreteArray) = convert(Array, x)

function Base.mapreduce(
    @nospecialize(f),
    @nospecialize(op),
    @nospecialize(A::AbstractConcreteArray{T,N});
    dims=:,
    init=Base._InitialValue(),
) where {T,N}
    fn = compile(CallMapReduce(f, op, dims, init), (A,))
    return fn(A)
end

struct CallMapReduce{Fn,Op,Dims,Init}
    f::Fn
    op::Op
    dims::Dims
    init::Init
end

(f::CallMapReduce)(A) = Base.mapreduce(f.f, f.op, A; f.dims, f.init)

buffer_on_cpu(::Any) = true
buffer_on_cpu(x::ConcretePJRTArray) = all(XLA.buffer_on_cpu, x.data)
buffer_on_cpu(x::ConcreteIFRTArray) = XLA.buffer_on_cpu(x.data)

function Base.zero(x::ConcretePJRTArray{T,N}) where {T,N}
    return ConcretePJRTArray(
        zeros(T, size(x)...); client=XLA.client(x), device=XLA.device(x), x.sharding
    )
end
function Base.zero(x::ConcreteIFRTArray{T,N}) where {T,N}
    return ConcreteIFRTArray(
        zeros(T, size(x)...); client=XLA.client(x), device=XLA.device(x), x.sharding
    )
end

function Base.fill!(a::ConcretePJRTArray{<:TracedRNumber}, val::TracedRNumber)
    throw(MethodError(fill!, (a, val)))
end

function Base.fill!(a::ConcretePJRTArray{T,N}, val) where {T,N}
    is_buffer_deleted(a) && throw("Cannot setindex! to empty buffer")

    wait(a)
    if buffer_on_cpu(a) && !Sharding.is_sharded(a)
        buf = get_buffer(a)
        GC.@preserve buf begin
            ptr = Base.unsafe_convert(Ptr{T}, XLA.unsafe_buffer_pointer(buf))
            for start in 1:length(a)
                unsafe_store!(ptr, val, start)
            end
        end
        return a
    end

    val_r = _concrete_scalar_for(a, val)
    fn = _compile_eager_fill!(a, val_r)
    fn(a, val_r)
    return a
end

function Base.fill!(a::ConcreteIFRTArray{T,N}, val) where {T,N}
    is_buffer_deleted(a) && throw("Cannot setindex! to empty buffer")

    val_r = _concrete_scalar_for(a, val)
    fn = _compile_eager_fill!(a, val_r)
    fn(a, val_r)
    return a
end

function Base.fill!(a::ConcreteIFRTArray{<:TracedRNumber}, val::TracedRNumber)
    throw(MethodError(fill!, (a, val)))
end

function Base.fill!(x::UnionAnyConcreteRArray, val)
    ancestor_x = ancestor(x)
    is_buffer_deleted(ancestor_x) && throw("Cannot setindex! to empty buffer")

    val_r = _concrete_scalar_for(ancestor_x, val)
    fn = _compile_eager_fill!(x, val_r)
    fn(x, val_r)
    return x
end

function Base.fill!(
    x::Union{ConcreteIFRTArray{<:TracedRNumber},ConcretePJRTArray{<:TracedRNumber}}, val
)
    throw(MethodError(fill!, (x, val)))
end
function Base.fill!(
    x::Union{ConcreteIFRTArray{<:TracedRNumber},ConcretePJRTArray{<:TracedRNumber}},
    val::TracedRNumber,
)
    throw(MethodError(fill!, (x, val)))
end
function Base.fill!(
    x::Union{AnyConcreteIFRTArray{<:TracedRNumber},AnyConcretePJRTArray{<:TracedRNumber}},
    val,
)
    throw(MethodError(fill!, (x, val)))
end

function mymapreducedim!(f, op, R, A)
    Base.mapreducedim!(f, op, R, A)
    return nothing
end

# To avoid ambiguities
for (fType, opType) in (
    (typeof(identity), Union{typeof(*),typeof(Base.mul_prod)}),
    (Any, Base.PermutedDimsArrays.CommutativeOps),
    (Any, Any),
)
    @eval function Base.mapreducedim!(
        f::$(fType),
        op::$(opType),
        R::UnionAnyConcreteRArray,
        A::Union{Base.AbstractBroadcasted,AbstractArray},
    )
        fn = compile(mymapreducedim!, (f, op, R, A))
        fn(f, op, R, A)
        return R
    end
end

function mymap!(f, R, A)
    map!(f, R, A)
    return nothing
end

function Base.map!(f, R::UnionAnyConcreteRArray, A::AbstractArray)
    fn = compile(mymap!, (f, R, A))
    fn(f, R, A)
    return R
end

function myfill(val, dims)
    @opcall fill(val, dims)
end

# Directly initialize a Device Array
for T in (Number, Integer)
    @eval function Base.fill(
        ::Type{<:Union{ConcreteIFRTArray,ConcretePJRTArray}},
        val::$(T),
        dims::Union{Integer,AbstractUnitRange{<:Integer}}...;
        sharding::Sharding.AbstractSharding=Sharding.NoSharding(),
    )
        output_shardings = Sharding.is_sharded(sharding) ? Dict(1 => sharding) : nothing
        dims = collect(Int64, last.(dims))
        fn = compile(myfill, (val, dims); output_shardings)
        return fn(val, dims)
    end
end

# Julia 1.10 has no generic rounding fallbacks for non-`Real` numbers, so define each form.
# `T<:Number` avoids ambiguities with Base's `T>:Missing` methods.
for jlop in (:(Base.round), :(Base.trunc), :(Base.floor), :(Base.ceil))
    @eval begin
        $(jlop)(x::AbstractConcreteNumber; kwargs...) = $(jlop)(to_number(x); kwargs...)
        function $(jlop)(::Type{T}, x::AbstractConcreteNumber) where {T<:Number}
            return $(jlop)(T, to_number(x))
        end
    end
end
function Base.round(x::AbstractConcreteNumber, r::RoundingMode; kwargs...)
    return round(to_number(x), r; kwargs...)
end
function Base.round(::Type{T}, x::AbstractConcreteNumber, r::RoundingMode) where {T<:Number}
    return round(T, to_number(x), r)
end

Base._parentsmatch(A::ConcreteIFRTArray, B::ConcreteIFRTArray) = A === B
Base._parentsmatch(A::ConcretePJRTArray, B::ConcretePJRTArray) = A === B
function Base._parentsmatch(A::UnionAnyConcreteRArray, B::UnionAnyConcreteRArray)
    return Base._parentsmatch(ancestor(A), ancestor(B))
end

for srcStyle in (IndexStyle, IndexCartesian),
    (dstType, srcType) in [
        (UnionAnyConcreteRArray, UnionAnyConcreteRArray),
        (UnionAnyConcreteRArray, AbstractArray),
        (AbstractArray, UnionAnyConcreteRArray),
        (
            AbstractMatrix,
            Union{
                LinearAlgebra.AdjOrTransAbsMat{T,M} where {T,S,M<:ConcreteIFRTArray{T,2,S}},
                LinearAlgebra.AdjOrTransAbsMat{T,M} where {T,S,M<:ConcretePJRTArray{T,2,S}},
            },
        ),
    ]

    @eval function Base.copyto_unaliased!(
        ::IndexStyle, dst::$(dstType), ::$(srcStyle), src::$(srcType)
    )
        fn = compile(Base.copyto!, (dst, src))
        fn(dst, src)
        return dst
    end
end

Base.to_index(x::AbstractConcreteNumber) = to_number(x)
