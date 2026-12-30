# This file defines the Julia code generation logic that is ultimately the body of a `Thunk`.

using ..Reactant:
    Reactant,
    TracedRArray,
    TracedRNumber,
    ConcretePJRTArray,
    ConcretePJRTNumber,
    ConcreteIFRTArray,
    ConcreteIFRTNumber,
    AbstractConcreteArray,
    AbstractConcreteNumber,
    ancestor

const DEBUG_DISABLE_RESHARDING = Ref(false)
const DEBUG_ALIASED_BUFFER_ASSIGNMENT_ERROR = Ref(false)
const DEBUG_BUFFER_POINTERS_STORE_DICT = Base.IdDict()

function check_aliased_buffer_assignment(
    @nospecialize(obj), field, val, path; buffer_field=:data
)
    if DEBUG_ALIASED_BUFFER_ASSIGNMENT_ERROR[] && field == buffer_field
        if val ∈ keys(DEBUG_BUFFER_POINTERS_STORE_DICT)
            if obj !== DEBUG_BUFFER_POINTERS_STORE_DICT[val]
                error("Aliased buffer cannot be assigned to multiple Concrete Structs. \
                       Path: $path.")
            end
        else
            DEBUG_BUFFER_POINTERS_STORE_DICT[val] = obj
        end
    end
end

@inline function traced_getfield(@nospecialize(obj::Dict), field)
    return Base.getindex(obj, field)
end

@inline function traced_getfield(@nospecialize(obj), field)
    return Base.getfield(obj, field)
end

# A path can address the payload inside a `TracedEnum` while the object actually present at
# the enum's position (e.g. an untraced branch counterpart) is still the plain enum; there
# is nothing to descend into, and callers skip untraced targets.
@inline function traced_getfield(@nospecialize(obj::Base.Enum), field)
    # Only the synthetic payload field can stand in for a plain enum.
    field === 1 && return obj
    return Base.getfield(obj, field)
end

@inline function traced_getfield(
    @nospecialize(
        obj::AbstractArray{<:Union{ConcretePJRTNumber,ConcreteIFRTNumber,TracedRNumber}}
    ),
    field,
)
    return Base.getfield(obj, field)
end

@inline function traced_getfield(
    @nospecialize(obj::Array{<:Union{ConcretePJRTNumber,ConcreteIFRTNumber,TracedRNumber}}),
    field,
)
    return Base.getindex(obj, field)
end

@inline function traced_getfield(
    @nospecialize(obj::Union{AbstractConcreteArray,AbstractConcreteNumber}), field
)
    return Base.getproperty(obj, field)
end

@inline function traced_getfield(@nospecialize(obj::AbstractArray{T}), field) where {T}
    (isbitstype(T) || ancestor(obj) isa RArray || obj isa AbstractRange) &&
        return Base.getfield(obj, field)
    return Base.getindex(obj, field)
end

@inline function traced_setfield!(
    @nospecialize(obj::AbstractConcreteNumber), field, val, path
)
    check_aliased_buffer_assignment(obj, field, val, path)
    return Base.setproperty!(obj, field, val)
end

@inline traced_setfield!(@nospecialize(obj), field, val, _path) =
    Base.setfield!(obj, field, val)

@inline function traced_setfield!(
    @nospecialize(obj::AbstractArray{T}), field, val, path
) where {T}
    ancestor_obj = ancestor(obj)
    (isbitstype(T) || ancestor_obj isa RArray) &&
        return setfield_carray!(obj, field, val, path)
    return Base.setindex!(obj, val, field)
end

@inline function traced_setfield!(
    @nospecialize(obj::AbstractArray{<:Union{ConcretePJRTNumber,ConcreteIFRTNumber}}),
    field,
    val,
    path,
)
    return setfield_carray!(obj, field, val, path)
end

@inline function traced_setfield!(@nospecialize(obj::Dict), field, val, _path)
    # `field` is the dictionary key (as in `traced_getfield(::Dict, field)`)
    return Base.setindex!(obj, val, field)
end

# fallback
@inline function setfield_carray!(obj, field, val, path)
    check_aliased_buffer_assignment(obj, field, val, path)
    return Base.setproperty!(obj, field, val)
end

@inline function setfield_carray!(obj::ConcretePJRTArray, field, val, path)
    check_aliased_buffer_assignment(obj, field, val, path)

    if field !== :data || typeof(val) == typeof(getfield(obj, field))
        return Base.setproperty!(obj, field, val)
    end

    # This case is triggered if the user had provided an unsharded input (NoSharding), but
    # we had to replicate it before feeding it to XLA
    @assert !Sharding.is_sharded(obj) "Expected unsharded input. Open an issue on \
                                       Reactant.jl with a MWE."
    devices = Reactant.XLA.device.(val)
    device = Reactant.XLA.device(only(getfield(obj, :data)))
    idx = findfirst(isequal(device), devices)
    return Base.setproperty!(obj, field, (val[idx],))
end

function traced_setfield_buffer!(runtime::Val, cache_dict, concrete_res, obj, field, path)
    return traced_setfield_buffer!(
        runtime, cache_dict, traced_getfield(obj, field), concrete_res, obj, field, path
    )
end

# A captured traced enum must be replaced in its containing field: its typed payload
# cannot accept a concrete number. Other values retain the usual payload write-back.
function traced_setfield_buffer_at_parent!(
    runtime, cache_dict, concrete_res, parent, field, payload_field, path
)
    obj = traced_getfield(parent, field)
    if obj isa Reactant.TracedEnum
        if haskey(cache_dict, obj)
            concrete_enum = cache_dict[obj]
        else
            payload = obj.value
            if haskey(cache_dict, payload)
                concrete_payload = cache_dict[payload]
            else
                T = Reactant.unwrapped_eltype(payload)
                concrete_payload = if runtime isa Val{:PJRT}
                    ConcretePJRTNumber{T}(concrete_res)
                else
                    ConcreteIFRTNumber{T}(concrete_res)
                end
                cache_dict[payload] = concrete_payload
            end
            E = typeof(obj).parameters[1]
            concrete_enum = Reactant.ConcreteEnum{E}(concrete_payload)
            cache_dict[obj] = concrete_enum
        end
        return traced_setfield!(parent, field, concrete_enum, path)
    end
    return traced_setfield_buffer!(
        runtime, cache_dict, concrete_res, obj, payload_field, path
    )
end

function traced_setfield_buffer!(::Val, _cache_dict, val, concrete_res, _obj, _field, path)
    return traced_setfield!(val, :data, concrete_res, path)
end

function traced_setfield_buffer!(
    ::Val{:PJRT},
    cache_dict,
    val::Union{TracedRArray,TracedRNumber},
    concrete_res,
    obj,
    field,
    path,
)
    if haskey(cache_dict, val)
        cval = cache_dict[val]
    else
        cval = if val isa TracedRArray
            ConcretePJRTArray{Reactant.unwrapped_eltype(val),ndims(val)}(
                concrete_res, size(val)
            )
        else
            ConcretePJRTNumber{Reactant.unwrapped_eltype(val)}(concrete_res)
        end
        cache_dict[val] = cval
    end
    return traced_setfield!(obj, field, cval, path)
end

function traced_setfield_buffer!(
    ::Val{:IFRT},
    cache_dict,
    val::Union{TracedRArray,TracedRNumber},
    concrete_res,
    obj,
    field,
    path,
)
    if haskey(cache_dict, val)
        cval = cache_dict[val]
    else
        cval = if val isa TracedRArray
            ConcreteIFRTArray{Reactant.unwrapped_eltype(val),ndims(val)}(
                concrete_res, size(val)
            )
        else
            ConcreteIFRTNumber{Reactant.unwrapped_eltype(val)}(concrete_res)
        end
        cache_dict[val] = cval
    end
    return traced_setfield!(obj, field, cval, path)
end

# The concrete results are constructed without sharding information, so the device count
# of any `ConcretePJRTArray{T,N,1}` / `ConcretePJRTNumber{T,1}` appearing in the type
# parameters of a wrapper type can differ from that of the sharded result. Drop the device
# count from those parameters so that the wrapper can hold the sharded result.
function drop_pjrt_device_count(@nospecialize(T))
    (T isa DataType && !isempty(T.parameters)) || return T
    T <: ConcretePJRTArray && return ConcretePJRTArray{T.parameters[1],T.parameters[2]}
    T <: ConcretePJRTNumber && return ConcretePJRTNumber{T.parameters[1]}
    params = Any[drop_pjrt_device_count(p) for p in T.parameters]
    all(((p, q),) -> p === q, zip(params, T.parameters)) && return T
    return Core.apply_type(T.name.wrapper, params...)
end

Base.@nospecializeinfer function create_result(
    @nospecialize(tocopy),
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    unresharded_code::Vector{Expr},
    unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
)
    if !isstructtype(typeof(tocopy))
        error(lazy"cannot copy $tocopy of type $(Core.Typeof(tocopy))")
    end

    T = Core.Typeof(tocopy)
    path_to_shard_info === nothing || (T = drop_pjrt_device_count(T))

    args = (
        result_stores,
        path_to_shard_info,
        to_unreshard_results,
        unresharded_code::Vector{Expr},
        unresharded_arrays_cache,
        used_shardinfo,
        result_cache,
        var_idx,
        resultgen_code,
    )

    if !haskey(result_cache, tocopy)
        sym = Symbol("result", var_idx[])
        var_idx[] += 1

        elems = Union{Symbol,Expr}[]

        for i in 1:fieldcount(T)
            # If the field is undefined we don't set it. A common example for this is `du2`
            # for Tridiagonal
            isdefined(tocopy, i) || continue
            ev = create_result(getfield(tocopy, i), append_path(path, i), args...)
            push!(elems, ev)
        end

        result = Expr(:new, T, elems...)

        push!(
            resultgen_code,
            quote
                $sym = $result
            end,
        )
        result_cache[tocopy] = sym
    end

    return result_cache[tocopy]
end

Base.@nospecializeinfer function create_result(
    @nospecialize(tocopy::Enum),
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    _unresharded_code::Vector{Expr},
    _unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
)
    if !haskey(result_cache, tocopy)
        sym = Symbol("result", var_idx[])
        var_idx[] += 1

        result = Meta.quot(tocopy)

        push!(
            resultgen_code,
            quote
                $sym = $result
            end,
        )
        result_cache[tocopy] = sym
    end

    return result_cache[tocopy]
end

function create_result(
    tocopy::ConcretePJRTNumber{T,D},
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    _unresharded_code::Vector{Expr},
    _unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
) where {T,D}
    if !haskey(result_cache, tocopy)
        sym = Symbol("result", var_idx[])
        var_idx[] += 1

        @assert haskey(result_stores, path) lazy"Expected $(path) in $(keys(result_stores))"
        restore = result_stores[path]
        delete!(result_stores, path)
        if path_to_shard_info !== nothing && haskey(path_to_shard_info, path)
            if haskey(to_unreshard_results, path)
                error("TODO(#2234): Not yet Implemented. Use IFRT for this.")
            end
            sharding = pop!(path_to_shard_info, path)
            push!(used_shardinfo, sharding)
            result = :(ConcretePJRTNumber{$T}(($(restore)...,), $sharding))
        else
            result = :(ConcretePJRTNumber{$T}($restore))
        end
        push!(
            resultgen_code,
            quote
                $sym = $result
            end,
        )
        result_cache[tocopy] = sym
    end

    return result_cache[tocopy]
end

function create_result(
    tocopy::ConcreteIFRTNumber{T},
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    _unresharded_code::Vector{Expr},
    _unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
) where {T}
    if !haskey(result_cache, tocopy)
        sym = Symbol("result", var_idx[])
        var_idx[] += 1

        @assert haskey(result_stores, path)
        restore = result_stores[path]
        delete!(result_stores, path)
        if path_to_shard_info !== nothing && haskey(path_to_shard_info, path)
            if haskey(to_unreshard_results, path)
                error("TODO(#2234): Not yet Implemented.")
            end
            sharding = pop!(path_to_shard_info, path)
            push!(used_shardinfo, sharding)
            result = :(ConcreteIFRTNumber{$T}($(restore), $sharding))
        else
            result = :(ConcreteIFRTNumber{$T}($restore))
        end
        push!(
            resultgen_code,
            quote
                $sym = $result
            end,
        )
        result_cache[tocopy] = sym
    end

    return result_cache[tocopy]
end

function create_result(
    tocopy::ConcretePJRTArray{T,N,D},
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    _unresharded_code::Vector{Expr},
    _unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
) where {T,N,D}
    if !haskey(result_cache, tocopy)
        sym = Symbol("result", var_idx[])
        var_idx[] += 1

        @assert haskey(result_stores, path)
        restore = result_stores[path]
        delete!(result_stores, path)
        if path_to_shard_info !== nothing && haskey(path_to_shard_info, path)
            if haskey(to_unreshard_results, path)
                error("TODO(#2234): Not yet Implemented. Use IFRT for this.")
            end
            sharding = pop!(path_to_shard_info, path)
            push!(used_shardinfo, sharding)
            result =
                :(ConcretePJRTArray{$T,$N}(($(restore)...,), $(tocopy.shape), $sharding))
        else
            result = :(ConcretePJRTArray{$T,$N}($restore, $(tocopy.shape)))
        end
        push!(
            resultgen_code,
            quote
                $sym = $result
            end,
        )
        result_cache[tocopy] = sym
    end

    return result_cache[tocopy]
end

function create_result(
    tocopy::ConcreteIFRTArray{T,N},
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    unresharded_code::Vector{Expr},
    unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
) where {T,N}
    if !haskey(result_cache, tocopy)
        sym = Symbol("result", var_idx[])
        var_idx[] += 1

        @assert haskey(result_stores, path)
        restore = result_stores[path]
        delete!(result_stores, path)
        if path_to_shard_info !== nothing && haskey(path_to_shard_info, path)
            if haskey(to_unreshard_results, path)
                if !haskey(unresharded_arrays_cache, restore)
                    unresharded_array_sym = gensym(:unresharded_array)
                    push!(
                        unresharded_code,
                        :(
                            $unresharded_array_sym = generate_unresharded_ifrt_array(
                                $(restore),
                                $(to_unreshard_results[path][1]),
                                $(to_unreshard_results[path][2]),
                                global_mesh,
                            )
                        ),
                    )
                    unresharded_arrays_cache[restore] = unresharded_array_sym
                end
                return :(ConcreteIFRTArray{$T,$N}(
                    $(unresharded_arrays_cache[restore]), $(tocopy.shape)
                ))
            end
            sharding = pop!(path_to_shard_info, path)
            push!(used_shardinfo, sharding)
            result = :(ConcreteIFRTArray{$T,$N}($(restore), $(tocopy.shape), $sharding))
        else
            result = :(ConcreteIFRTArray{$T,$N}($(restore), $(tocopy.shape)))
        end
        push!(
            resultgen_code,
            quote
                $sym = $result
            end,
        )
        result_cache[tocopy] = sym
    end

    return result_cache[tocopy]
end

function generate_unresharded_ifrt_array(
    arr::Reactant.XLA.IFRT.AsyncArray, target_device, output_sharding, mesh
)
    size_arr = reverse(size(arr))

    single_device_arrays = Reactant.XLA.IFRT.disassemble_into_single_device_arrays(
        Reactant.XLA.IFRT.replicate_array_to_all_devices(
            arr, output_sharding, mesh, size_arr
        ),
        true,
    )
    devs = Reactant.XLA.device.(single_device_arrays)
    idx = findfirst(isequal(target_device), devs)
    @assert idx !== nothing
    res_arr = Reactant.XLA.IFRT.AsyncArray(single_device_arrays[idx], nothing)
    res_arr_size = reverse(size(res_arr))
    @assert size_arr == res_arr_size "Expected size of array to be $(size_arr), but got \
                                      $(res_arr_size)"

    ifrt_sharding = Reactant.XLA.sharding(res_arr)
    if !Reactant.XLA.IFRT.is_single_device_sharding(ifrt_sharding)
        error(lazy"Unexpected sharding of result array: $(ifrt_sharding)")
    end

    return res_arr
end

function create_result(
    tocopy::Array{T,N},
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    unresharded_code::Vector{Expr},
    unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
) where {T,N}
    args = (
        result_stores,
        path_to_shard_info,
        to_unreshard_results,
        unresharded_code::Vector{Expr},
        unresharded_arrays_cache,
        used_shardinfo,
        result_cache,
        var_idx,
        resultgen_code,
    )

    if !haskey(result_cache, tocopy)
        sym = Symbol("result", var_idx[])
        var_idx[] += 1

        push!(
            resultgen_code,
            quote
                $sym = $(Array{T,N})(undef, $(size(tocopy)...,))
            end,
        )

        result_cache[tocopy] = sym

        for (i, v) in enumerate(tocopy)
            subexpr = create_result(v, append_path(path, i), args...)
            push!(
                resultgen_code,
                quote
                    @inbounds $sym[$i] = $subexpr
                end,
            )
        end
    end

    return result_cache[tocopy]
end

function create_result(
    tocopy::Tuple,
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    unresharded_code::Vector{Expr},
    unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
)
    args = (
        result_stores,
        path_to_shard_info,
        to_unreshard_results,
        unresharded_code::Vector{Expr},
        unresharded_arrays_cache,
        used_shardinfo,
        result_cache,
        var_idx,
        resultgen_code,
    )
    elems = Union{Symbol,Expr}[]
    for (k, v) in pairs(tocopy)
        push!(elems, create_result(v, append_path(path, k), args...))
    end
    return :(($(elems...),))
end

function create_result(
    tocopy::NamedTuple{K,T},
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    unresharded_code::Vector{Expr},
    unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
) where {K,T}
    args = (
        result_stores,
        path_to_shard_info,
        to_unreshard_results,
        unresharded_code::Vector{Expr},
        unresharded_arrays_cache,
        used_shardinfo,
        result_cache,
        var_idx,
        resultgen_code,
    )
    elems = Union{Symbol,Expr}[]
    for (i, (_, v)) in enumerate(pairs(tocopy))
        push!(elems, create_result(v, append_path(path, i), args...))
    end
    return :(NamedTuple{$K}(($(elems...),)))
end

Base.@nospecializeinfer function create_result(
    @nospecialize(tocopy::Base.Pairs),
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    unresharded_code::Vector{Expr},
    unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
)
    args = (
        result_stores,
        path_to_shard_info,
        to_unreshard_results,
        unresharded_code,
        unresharded_arrays_cache,
        used_shardinfo,
        result_cache,
        var_idx,
        resultgen_code,
    )

    if !haskey(result_cache, tocopy)
        sym = Symbol("result", var_idx[])
        var_idx[] += 1

        T = Core.Typeof(tocopy)
        K, V, _, A = T.parameters
        data_expr = create_result(getfield(tocopy, 1), append_path(path, 1), args...)
        itr_expr = create_result(getfield(tocopy, 2), append_path(path, 2), args...)
        ctor = if path_to_shard_info === nothing
            T
        elseif V === eltype(A)
            Base.Pairs{K}
        else
            Base.Pairs{K,drop_pjrt_device_count(V)}
        end
        push!(resultgen_code, :($sym = $(Expr(:call, ctor, data_expr, itr_expr))))
        result_cache[tocopy] = sym
    end

    return result_cache[tocopy]
end

function create_result(
    tocopy::D,
    @nospecialize(path::Tuple),
    result_stores,
    path_to_shard_info,
    to_unreshard_results,
    unresharded_code::Vector{Expr},
    unresharded_arrays_cache,
    used_shardinfo,
    result_cache,
    var_idx,
    resultgen_code,
) where {K,V,D<:AbstractDict{K,V}}
    args = (
        result_stores,
        path_to_shard_info,
        to_unreshard_results,
        unresharded_code::Vector{Expr},
        unresharded_arrays_cache,
        used_shardinfo,
        result_cache,
        var_idx,
        resultgen_code,
    )

    if !haskey(result_cache, tocopy)
        sym = Symbol("result", var_idx[])
        var_idx[] += 1

        push!(
            resultgen_code,
            quote
                $sym = $D()
            end,
        )

        result_cache[tocopy] = sym

        for (k, v) in pairs(tocopy)
            subexpr = create_result(v, append_path(path, k), args...)
            # symbol keys must be quoted in generated code; otherwise
            # they are interpreted as variable references
            k_expr = k isa Symbol ? QuoteNode(k) : k
            push!(
                resultgen_code,
                quote
                    @inbounds $sym[$k_expr] = $subexpr
                end,
            )
        end
    end

    return quote
        $(result_cache[tocopy])
    end
end

function create_result(
    tocopy::Union{Reactant.XLA.AbstractClient,Reactant.XLA.AbstractDevice},
    @nospecialize(_path::Tuple),
    _result_stores,
    _path_to_shard_info,
    _to_unreshard_results,
    _unresharded_code::Vector{Expr},
    _unresharded_arrays_cache,
    _used_shardinfo,
    _result_cache,
    _var_idx,
    _resultgen_code,
)
    return Meta.quot(:($(tocopy)))
end

function create_result(
    tocopy::Union{Integer,AbstractFloat,AbstractString,Nothing,Type,Symbol,Char},
    @nospecialize(_path::Tuple),
    _result_stores,
    _path_to_shard_info,
    _to_unreshard_results,
    _unresharded_code::Vector{Expr},
    _unresharded_arrays_cache,
    _used_shardinfo,
    _result_cache,
    _var_idx,
    _resultgen_code,
)
    return Meta.quot(tocopy)
end

function assert_mismatched_sharding(
    sharding_from_input, hlo_sharding_from_executable::Reactant.XLA.HloSharding, size_x
)
    return assert_mismatched_sharding(
        Sharding.HloSharding(sharding_from_input, size_x).hlo_sharding,
        hlo_sharding_from_executable,
        size_x,
    )
end

function assert_mismatched_sharding(
    hlo_sharding_from_input::Reactant.XLA.HloSharding,
    hlo_sharding_from_executable::Reactant.XLA.HloSharding,
    _size_x,
)
    # The metadata is ignored on purpose: XLA attaches things like the shardy reduction op
    # to the sharding it computes, which doesn't change how the data is laid out.
    @assert Reactant.XLA.isequal_ignoring_metadata(
        hlo_sharding_from_executable, hlo_sharding_from_input
    ) "Sharding provided by the user ($(string(hlo_sharding_from_input))) does not match the sharding computed by XLA ($(string(hlo_sharding_from_executable))). This generally means that Reactant.jl made an error in generating the executable. Please open an issue with the error message and an MWE."
end

# The variables of a list of generated statements that hold the objects along the argument
# paths it follows, so that paths sharing a prefix traverse it only once. Otherwise every
# buffer has its own `traced_getfield` chain from `args`, each of which copies the large
# immutable objects on its way (a struct stored inline in a mutable one, a long tuple): a
# thunk compiled without optimization keeps all of those copies on its stack.
struct PathVars
    prefix::Symbol
    # (variable of the parent object, path entry) => variable of the object
    vars::Dict{Tuple{Symbol,Any},Symbol}
end

PathVars(prefix::Symbol) = PathVars(prefix, Dict{Tuple{Symbol,Any},Symbol}())

# Returns the variable holding the object at `path` (`args[path[2]]`, then the fields
# `path[3:end]`), after pushing to `code` the definitions of the variables along the path
# that `paths` does not have yet.
function codegen_path!(code::Vector{Expr}, paths::PathVars, path::Tuple)
    var = :args
    for i in 2:length(path)
        key = (var, path[i])
        if !haskey(paths.vars, key)
            obj = if i == 2
                :(getindex(args, $(path[i])))
            else
                :(traced_getfield($var, $(Meta.quot(path[i]))))
            end
            paths.vars[key] = Symbol(paths.prefix, length(paths.vars) + 1)
            push!(code, :($(paths.vars[key]) = $obj))
        end
        var = paths.vars[key]
    end
    return var
end

"""
    codegen_flatten!

Generate Julia code to extract the XLA buffers from input arguments.
The name is due to its similarity to the `flatten` function in `jax.tree_util.register_pytree_node`.

# Arguments

- `linear_args`: A list of arguments to be flattened.

# Returns

- `flatten_names`: A list of `Symbol`s representing the names of the flattened arguments.
- `flatten_code`: A list of `Expr`s to extract the XLA buffers from the input arguments.

# Note

The _linearized arguments_ do not directly refer to the arguments that have been flattened into a single list.
"""
function codegen_flatten!(
    linear_args,
    seen_args,
    is_sharded::Bool,
    linear_parameter_shardings,
    client,
    ndevices::Int,
)
    flatten_names = Symbol[]
    flatten_code = Expr[]
    runtime = XLA.runtime(client)
    resharded_inputs = Dict{Tuple,Any}()

    inv_seen_args = if is_sharded
        result = Reactant.OrderedIdDict()
        for (k, v) in seen_args
            result[v] = k
        end
        result
    else
        nothing
    end

    xla_parameter_sharding_sym = missing

    flatten_paths = PathVars(:flatten_path_)
    for (i, arg) in enumerate(linear_args)
        paths = ((p for p in get_paths(arg) if length(p) > 0 && p[1] == :args)...,)
        path = if length(paths) == 1
            paths[1]::Tuple
        else
            error(lazy"Invalid path duplication $(get_paths(arg)) into $(paths)")
        end

        carg_sym = codegen_path!(flatten_code, flatten_paths, path)
        usbuf = Symbol(:usbuf_, i)

        if runtime isa Val{:PJRT}
            if is_sharded
                carg = inv_seen_args[arg]

                condensed_op_sharding = convert(
                    XLA.CondensedOpSharding, linear_parameter_shardings[i]
                )
                hlo_sharding_from_executable = convert(
                    XLA.HloSharding, condensed_op_sharding
                )
                if Sharding.is_sharded(carg)
                    # Check if the sharding provided is same as the one we have
                    assert_mismatched_sharding(
                        carg.sharding.sharding.hlo_sharding,
                        hlo_sharding_from_executable,
                        size(carg),
                    )

                    push!(flatten_code, :($usbuf = $carg_sym.data))
                    for j in 1:(length(carg.sharding.mesh)::Int)
                        logical_id = carg.sharding.mesh.logical_device_ids[j]
                        sbuf = Symbol(:sbuf_, i, "_", logical_id)
                        push!(flatten_names, sbuf)
                        push!(
                            flatten_code,
                            :($sbuf = XLA.unsynced_buffer(getindex($usbuf, $(j)))),
                        )
                    end
                else
                    if DEBUG_DISABLE_RESHARDING[]
                        error(
                            LazyString(
                                "Resharding is disabled. Problematic input:\ntypeof: ",
                                typeof(carg),
                                "\nsize: ",
                                size(carg),
                                "\nsharding: ",
                                carg.sharding,
                                "\nInput Index: ",
                                i,
                                "\nInput Path: ",
                                Base.tail(Base.tail(path)),
                            ),
                        )
                    end

                    push!(flatten_code, :($usbuf = $carg_sym))
                    device_sym = gensym(:device)
                    push!(flatten_code, :($device_sym = Reactant.XLA.device($usbuf)))

                    if xla_parameter_sharding_sym === missing
                        xla_parameter_sharding_sym = :xla_parameter_sharding
                        pushfirst!(
                            flatten_code,
                            :(
                                $(xla_parameter_sharding_sym) = Reactant.XLA.get_parameter_shardings(
                                    thunk.exec
                                )
                            ),
                        )
                    end

                    resharded_inputs[Base.tail(Base.tail(path))] = (
                        device_sym, xla_parameter_sharding_sym
                    )

                    device_to_array_slices, _ = XLA.sharding_to_concrete_array_indices(
                        condensed_op_sharding, size(carg), 0:(ndevices - 1)
                    )

                    # Extract the buffer_slice
                    buf_slice = Dict{eltype(device_to_array_slices),Symbol}()
                    counter = 0
                    for j in 1:ndevices
                        sliced_buf = Symbol(:sliced_buf_, i, :_, counter)
                        slice = device_to_array_slices[j]
                        haskey(buf_slice, slice) && continue
                        counter += 1
                        push!(
                            flatten_code,
                            :(
                                $sliced_buf = only(
                                    Reactant._fast_slice($usbuf, $(slice...)).data
                                )
                            ),
                        )
                        buf_slice[slice] = sliced_buf
                    end

                    for j in 1:ndevices
                        buf = Symbol(:buf_, i, :_, j)
                        slice = device_to_array_slices[j]
                        sbuf = Symbol(:s, buf)
                        push!(flatten_names, sbuf)
                        push!(
                            flatten_code,
                            :(
                                $sbuf = XLA.copy_buffer_to_device(
                                    XLA.synced_buffer($(buf_slice[slice])),
                                    XLA.get_device(
                                        thunk.client, global_mesh.device_ids[$(j)]
                                    ),
                                )
                            ),
                        )
                    end
                end
            else
                push!(flatten_code, :($usbuf = $carg_sym.data))
                sbuf = Symbol(:sbuf_, i)
                push!(flatten_names, sbuf)
                if arg isa TracedRArray || arg isa TracedRNumber
                    push!(flatten_code, :($sbuf = only(XLA.unsynced_buffer($usbuf))))
                else
                    error(lazy"Unsupported type $(typeof(arg))")
                end
            end
            # Important to mark donated after we have extracted the data
            push!(
                flatten_code,
                :(donate_argument!(
                    donated_args_mask, $carg_sym, $i, donated_buffers, $(path)
                )),
            )
        elseif runtime isa Val{:IFRT}
            push!(flatten_code, :($usbuf = $carg_sym.data))
            sbuf = Symbol(:sbuf_, i)
            push!(flatten_names, sbuf)
            if is_sharded
                carg = inv_seen_args[arg]

                condensed_op_sharding = convert(
                    XLA.CondensedOpSharding, linear_parameter_shardings[i]
                )

                if Sharding.is_sharded(carg)
                    # Check if the sharding provided is same as the one we have
                    assert_mismatched_sharding(
                        carg.sharding.sharding.hlo_sharding,
                        convert(XLA.HloSharding, condensed_op_sharding),
                        size(carg),
                    )

                    push!(flatten_code, :($sbuf = XLA.unsynced_buffer($usbuf)))
                else
                    if DEBUG_DISABLE_RESHARDING[]
                        error(
                            LazyString(
                                "Resharding is disabled. Problematic input:\ntypeof: ",
                                typeof(carg),
                                "\nsize: ",
                                size(carg),
                                "\nsharding: ",
                                carg.sharding,
                                "\nInput Index: ",
                                i,
                                "\nInput Path: ",
                                Base.tail(Base.tail(path)),
                            ),
                        )
                    end

                    device_sym = gensym(:device)
                    push!(flatten_code, :($device_sym = Reactant.XLA.device($usbuf)))

                    if xla_parameter_sharding_sym === missing
                        xla_parameter_sharding_sym = :xla_parameter_sharding
                        pushfirst!(
                            flatten_code,
                            :(
                                $(xla_parameter_sharding_sym) = Reactant.XLA.get_parameter_shardings(
                                    thunk.exec
                                )
                            ),
                        )
                    end

                    resharded_inputs[path] = (
                        device_sym, :($(xla_parameter_sharding_sym)[$(i)])
                    )

                    push!(
                        flatten_code,
                        :(
                            $(sbuf) = ifrt_resharded_buffer(
                                $(Reactant.unwrapped_eltype(carg)),
                                $(usbuf),
                                $(size(carg)),
                                thunk.client,
                                $(carg_sym).sharding,
                                thunk.global_device_ids,
                                $(xla_parameter_sharding_sym)[$(i)],
                            )
                        ),
                    )
                end
            else
                push!(flatten_code, :($sbuf = XLA.unsynced_buffer($usbuf)))
            end
            # Important to mark donated after we have extracted the data
            push!(
                flatten_code,
                :(donate_argument!(
                    donated_args_mask, $carg_sym, $i, donated_buffers, $(path)
                )),
            )
        else
            error(lazy"Unsupported runtime $runtime")
        end
    end

    # We reorder how the buffers are passed to the XLA call
    if is_sharded && runtime isa Val{:PJRT}
        flatten_names = vec(permutedims(reshape(flatten_names, ndevices, :)))
    end

    return flatten_names, flatten_code, resharded_inputs
end

function donate_argument!(
    donated_args_mask,
    carg::Union{ConcretePJRTNumber,ConcretePJRTArray},
    i::Int,
    donated_buffers,
    path,
)
    if donated_args_mask[i]
        buffers = map(Base.Fix2(getfield, :buffer), carg.data)
        if buffers in donated_buffers
            error("Donated buffer $(carg.data) is already marked as donated. Can't donate \
                   the same buffer multiple times. The argument is present at $(path)")
        end
        push!(donated_buffers, buffers)
        Reactant.mark_donated!(carg)
    end
end

function donate_argument!(
    donated_args_mask,
    carg::Union{ConcreteIFRTNumber,ConcreteIFRTArray},
    i::Int,
    donated_buffers,
    path,
)
    if donated_args_mask[i]
        if carg.data.buffer in donated_buffers
            error("Donated buffer $(carg.data) is already marked as donated. Can't donate \
                   the same buffer multiple times. The argument is present at $(path)")
        end
        push!(donated_buffers, carg.data.buffer)
        Reactant.mark_donated!(carg)
    end
end

# TODO(#2233): Currently we copy to host and then make the transfer to the sharded devices. This is
#      not ideal, we should be able to do a direct transfer using remapplan
function ifrt_resharded_buffer(
    ::Type{T}, ifrt_array, sz, client, reactant_sharding, global_device_ids, opsharding
) where {T}
    hlo_sharding = convert(XLA.HloSharding, opsharding)
    ifrt_sharding = XLA.IFRT.Sharding(
        XLA.get_device.((client,), global_device_ids), hlo_sharding
    )

    data = similar(Array{T,length(sz)}, sz)
    XLA.to_host(XLA.synced_buffer(ifrt_array), data, reactant_sharding)
    return XLA.IFRT.Array(client, data, ifrt_sharding)
end

function same_concrete_sharding(src_carg, dst_carg)
    src_carg === dst_carg && return true
    if !(src_carg isa Union{AbstractConcreteArray,AbstractConcreteNumber}) ||
        !(dst_carg isa Union{AbstractConcreteArray,AbstractConcreteNumber})
        return false
    end
    src_sharded = Sharding.is_sharded(src_carg)
    dst_sharded = Sharding.is_sharded(dst_carg)
    src_sharded != dst_sharded && return false
    if !src_sharded
        src_dev = XLA.device(src_carg)
        dst_dev = XLA.device(dst_carg)
        return src_dev !== nothing && src_dev == dst_dev
    end
    Reactant.get_padding(src_carg) == Reactant.get_padding(dst_carg) || return false
    src_carg.sharding === dst_carg.sharding && return true
    src_hlo = Sharding.HloSharding(src_carg.sharding, size(src_carg))
    dst_hlo = Sharding.HloSharding(dst_carg.sharding, size(dst_carg))
    return src_hlo.mesh.device_ids == dst_hlo.mesh.device_ids &&
           src_hlo.mesh.logical_device_ids == dst_hlo.mesh.logical_device_ids &&
           XLA.isequal_ignoring_metadata(src_hlo.hlo_sharding, dst_hlo.hlo_sharding)
end

function matches_output_sharding(src_carg, out_sharding)
    src_sharded = Sharding.is_sharded(src_carg)
    out_sharded = Sharding.is_sharded(out_sharding)
    src_sharded != out_sharded && return false
    !src_sharded && return true
    src_hlo = Sharding.HloSharding(src_carg.sharding, size(src_carg))
    out_hlo = Sharding.HloSharding(out_sharding, size(src_carg))
    return src_hlo.mesh.device_ids == out_hlo.mesh.device_ids &&
           src_hlo.mesh.logical_device_ids == out_hlo.mesh.logical_device_ids &&
           XLA.isequal_ignoring_metadata(src_hlo.hlo_sharding, out_hlo.hlo_sharding)
end

const UNRESOLVED_PATH = gensym(:unresolved_path)

# Follow `path` (indices into `args` and then fields, as in the generated `traced_getfield`
# chains) through the compile-time `concrete_args`, returning the object found there, or
# `UNRESOLVED_PATH` if it cannot be followed.
function resolve_path(concrete_args, path)
    concrete_args === nothing && return UNRESOLVED_PATH
    try
        ptup = path::Tuple
        obj = concrete_args[ptup[1]]
        for p in ptup[2:end]
            obj = traced_getfield(obj, p)
        end
        return obj
    catch
        return UNRESOLVED_PATH
    end
end

# Whether the write-back to the object at `path` (resolved through the compile-time
# `concrete_args`) with `key` has already been emitted. The same object is often reachable
# through many argument paths (e.g. a mutable array shared by many immutable wrappers);
# writing the same value to it through every path is redundant and, since the thunk body is
# a single straight-line function, makes its native code generation superlinearly slower.
# The thunk already assumes the aliasing seen at compile time, as aliased inputs are
# flattened only once.
function is_redundant_write!(written, concrete_args, path, key)
    obj = resolve_path(concrete_args, path)
    obj === UNRESOLVED_PATH && return false
    # compare by identity: `isequal` on arrays would compare (and fetch) their contents
    entry = (obj, key)
    entry in written && return true
    push!(written, entry)
    return false
end

new_written_set() = Base.IdSet{Any}()

"""
    codegen_unflatten!

Generate Julia code to wrap the XLA buffers back into the output result datatypes.
The name is due to its similarity to the `unflatten` function in `jax.tree_util.register_pytree_node`.
"""
function codegen_unflatten!(
    linear_args,
    preserved_args,
    concretized_res_names,
    linear_results,
    concrete_result,
    result_stores,
    path_to_shard_info,
    linear_result_shard_info,
    client,
    resharded_inputs;
    concrete_args=nothing,
)
    cache_dict = Symbol("cache_dict")
    needs_cache_dict = false
    unresharded_arrays_cache = Dict{Symbol,Symbol}()
    unresharded_code = Expr[]
    unflatten_code = Expr[]
    used_shardinfo = Set{Symbol}()

    runtime = XLA.runtime(client)
    if runtime isa Val{:PJRT}
        numtype = ConcretePJRTNumber
        arrtype = ConcretePJRTArray
    elseif runtime isa Val{:IFRT}
        numtype = ConcreteIFRTNumber
        arrtype = ConcreteIFRTArray
    else
        error(lazy"Unsupported runtime $runtime")
    end
    ctypes = Union{arrtype,numtype}

    to_unreshard_results = Dict{Tuple,Any}()
    written = new_written_set()

    # Ofcourse not thread-safe but this isn't meant for end-users anyways
    if DEBUG_ALIASED_BUFFER_ASSIGNMENT_ERROR[]
        push!(unflatten_code, :(empty!(DEBUG_BUFFER_POINTERS_STORE_DICT)))
    end

    # mutate the result stores to point to the correct concrete results

    argprefix::Symbol = :args
    resprefix::Symbol = :result
    resargprefix::Symbol = :resargs

    unflatten_paths = PathVars(:unflatten_path_)
    for (concrete_res_name, result, shard_info) in
        zip(concretized_res_names, linear_results, linear_result_shard_info)
        paths = (
            (
                p for p in get_paths(result) if
                length(p) > 0 && (p[1] == resprefix || p[1] == resargprefix)
            )...,
        )
        for path in paths
            path = path::Tuple
            if path[1] == resprefix
                unflatcode = :result
                path = path[2:end]

                if Reactant.TracedUtils.has_idx(result, argprefix)
                    argidx = Reactant.TracedUtils.get_idx(result, argprefix)
                    if haskey(resharded_inputs, argidx)
                        to_unreshard_results[path] = resharded_inputs[argidx]
                    end
                end

                result_stores[path] = concrete_res_name
                if path_to_shard_info !== nothing
                    path_to_shard_info[path] = shard_info
                end
                continue
            else
                @assert path[1] == resargprefix

                need_to_unreshard = get(resharded_inputs, (:args, path[2:end]...), nothing)
                if need_to_unreshard !== nothing
                    @assert runtime isa Val{:IFRT} "PJRT is not supported here. Use IFRT \
                                                    instead."
                end

                argidx = path[2]
                path = path[3:end]
                # The buffer is written through the object holding it, which is read once
                # for all of its buffers. Only what may be the payload of a `TracedEnum` (a
                # number, in field 1) goes through the parent of that object instead, where
                # the enum itself is replaced.
                at_parent = length(path) > 1 && result isa TracedRNumber && path[end] === 1
                nfields = min(length(path), at_parent ? 2 : 1)
                objpath = (argidx, path[1:(end - nfields)]...)
                if length(path) > 0 && is_redundant_write!(
                    written,
                    concrete_args,
                    objpath,
                    (path[(end - nfields + 1):end]..., concrete_res_name),
                )
                    continue
                end
                unflatcode = codegen_path!(
                    unflatten_code, unflatten_paths, (resargprefix, objpath...)
                )

                concrete_res_name_final = concrete_res_name
                if need_to_unreshard !== nothing
                    if !haskey(unresharded_arrays_cache, concrete_res_name)
                        unreshard_sym = gensym(:unresharded_buffer)
                        push!(
                            unresharded_code,
                            :(
                                $unreshard_sym = generate_unresharded_ifrt_array(
                                    $(concrete_res_name),
                                    $(need_to_unreshard[1]),
                                    $(need_to_unreshard[2]),
                                    global_mesh,
                                )
                            ),
                        )
                        unresharded_arrays_cache[concrete_res_name] = unreshard_sym
                    end
                    concrete_res_name_final = unresharded_arrays_cache[concrete_res_name]
                end

                if at_parent
                    needs_cache_dict = true
                    unflatcode = quote
                        traced_setfield_buffer_at_parent!(
                            $(runtime),
                            $(cache_dict),
                            $(concrete_res_name_final),
                            $(unflatcode),
                            $(Meta.quot(path[end - 1])),
                            $(Meta.quot(path[end])),
                            $(path),
                        )
                    end
                elseif length(path) > 0
                    needs_cache_dict = true
                    # TODO(#2233): we might need to handle sharding here
                    unflatcode = quote
                        traced_setfield_buffer!(
                            $(runtime),
                            $(cache_dict),
                            $(concrete_res_name_final),
                            $(unflatcode),
                            $(Meta.quot(path[end])),
                            $(path),
                        )
                    end
                else
                    unflatcode = :(traced_setfield!(
                        $(unflatcode), :data, $(concrete_res_name_final), $(path)
                    ))
                end
                push!(unflatten_code, unflatcode)
            end
        end
    end

    if needs_cache_dict
        pushfirst!(
            unflatten_code,
            :(
                $cache_dict = IdDict{
                    Union{TracedRArray,TracedRNumber,Reactant.TracedEnum},
                    Union{$ctypes,Reactant.ConcreteEnum},
                }()
            ),
        )
    end

    result_cache = IdDict{Any,Symbol}()
    var_idx = Ref(0)
    resultgen_code = Expr[]

    # A preserved argument is returned unchanged, so its result aliases the buffer the
    # caller passed in. That buffer is intact even if the argument was resharded on entry.
    result_paths = PathVars(:result_path_)
    for (result, arg_idx) in preserved_args
        paths = ((p for p in get_paths(result) if length(p) > 0 && (p[1] == :result))...,)

        for path in paths
            path = path::Tuple
            arg = linear_args[arg_idx + 1]
            argpath =
                only((p for p in get_paths(arg) if length(p) > 0 && p[1] == :args))::Tuple

            path = path[2:end]

            if in(path, keys(result_stores))
                continue
            end

            argres = codegen_path!(resultgen_code, result_paths, argpath)

            sym = Symbol("result", var_idx[])
            var_idx[] += 1

            push!(
                resultgen_code,
                quote
                    $sym = $argres.data
                end,
            )

            result_stores[path] = sym
        end
    end

    result_code = create_result(
        concrete_result,
        (),
        result_stores,
        path_to_shard_info,
        to_unreshard_results,
        unresharded_code,
        unresharded_arrays_cache,
        used_shardinfo,
        result_cache,
        var_idx,
        resultgen_code,
    )

    # If some argument is mutated, change them to point to the correct concrete results.
    #
    # The source-buffer reads are split from the destination writes so each can be placed
    # at the correct point relative to the execution-result write-back generated in
    # `unflatten_code`:
    #   * A result that aliases an input argument (it has an `:args` path) takes the
    #     source argument's *pre-execution* buffer, so that read must be captured before
    #     any of the result assignments (`resultgen_code`, the `result` construction, and
    #     the write-back) read from or overwrite the arguments. Those reads go at the very
    #     front of the returned body.
    #   * A pure `:resargs` mutation takes the *post-execution* value, so that read
    #     happens after the write-back.
    # In all cases the writes are applied after the write-back so an aliased argument is
    # not clobbered by it.
    orig_buffer_available = trues(length(linear_args))
    pre_execution_read_code = Expr[]
    post_execution_read_code = Expr[]
    alias_write_code = Expr[]
    codegen_unflatten_aliased_args!(
        pre_execution_read_code,
        post_execution_read_code,
        alias_write_code,
        preserved_args,
        linear_args,
        orig_buffer_available,
        runtime;
        concrete_args,
        written,
    )

    # generate return object which stores the concrete results in some arbitrary way
    body_code = Expr[
        pre_execution_read_code...,
        unresharded_code...,
        resultgen_code...,
        :(result = $result_code),
        unflatten_code...,
        post_execution_read_code...,
        alias_write_code...,
    ]

    if DEBUG_ALIASED_BUFFER_ASSIGNMENT_ERROR[]
        push!(body_code, :(empty!(DEBUG_BUFFER_POINTERS_STORE_DICT)))
    end

    return (body_code, used_shardinfo)
end

function codegen_unflatten_aliased_args!(
    pre_execution_read_code,
    post_execution_read_code,
    write_code,
    preserved_args,
    linear_args,
    orig_buffer_available,
    runtime;
    concrete_args=nothing,
    written=new_written_set(),
)
    pre_read_paths = PathVars(:pre_read_path_)
    post_read_paths = PathVars(:post_read_path_)
    write_paths = PathVars(:alias_write_path_)
    for (pi, (result, arg_idx)) in enumerate(preserved_args)
        paths = (
            (
                p for p in get_paths(result) if
                length(p) > 0 && (p[1] == :args || p[1] == :resargs)
            )...,
        )
        isempty(paths) && continue

        arg = linear_args[arg_idx + 1]
        argpath = only((p for p in get_paths(arg) if length(p) > 0 && p[1] == :args))
        argpath_value = nothing

        if any(parg -> parg[2] == arg_idx, preserved_args)
            orig_buffer_available[arg_idx + 1] = false
        end

        # A result that also lives at an `:args` path aliases an input argument, so its
        # source buffer must be captured before the execution results overwrite the
        # arguments. Otherwise it is a pure mutation and the post-execution value is used.
        aliases_input = any(p -> p[1] == :args, paths)
        read_code = aliases_input ? pre_execution_read_code : post_execution_read_code
        read_paths = aliases_input ? pre_read_paths : post_read_paths

        seen_dsts = Set{Any}()
        argpath_tail = Base.tail(argpath::Tuple)
        # The argument itself already holds this value, so a write through another path to
        # the same object is redundant.
        is_redundant_write!(written, concrete_args, argpath_tail, (:data, pi))
        for path in paths
            path = path::Tuple
            initial_path = path
            path_tail = Base.tail(path)
            # We can optimize cases where we set the arg to itself.
            # Use `isequal` rather than `==` on untyped `Tuple`s to avoid invalidations from
            # packages defining `Base.:(==)` on specialized tuple types (e.g. DataStructures).
            if isequal(path_tail, argpath_tail)
                continue
            end
            # The destination position is independent of the path prefix; an `:args` and a
            # `:resargs` path can resolve to the same argument slot. Write it only once.
            path_tail in seen_dsts && continue
            push!(seen_dsts, path_tail)
            # Another path to the same object already received this value.
            is_redundant_write!(written, concrete_args, path_tail, (:data, pi)) && continue

            res = codegen_path!(write_code, write_paths, path)
            path = path[3:end]

            # The destination takes over the source's buffer(s), which is only valid if
            # both are laid out over the devices in the same way.
            src = resolve_path(concrete_args, argpath_tail)
            dst = resolve_path(concrete_args, path_tail)
            if src !== UNRESOLVED_PATH &&
                dst !== UNRESOLVED_PATH &&
                Sharding.is_sharded(src) != Sharding.is_sharded(dst)
                error("TODO(#2234): Not yet Implemented. Assigning between an argument \
                       that is sharded and one that is not. Open an issue on Reactant.jl.")
            end

            if isnothing(argpath_value)
                # this traced array take an identity value derived from another argument but
                # is its own traced array. As such, it needs to allocate a new buffer instead of using the arg directly.
                needs_copy =
                    initial_path[1] === :args &&
                    argpath[1] === :args &&
                    !orig_buffer_available[arg_idx + 1]
                orig_buffer_available[arg_idx + 1] = false

                argres = codegen_path!(read_code, read_paths, argpath)
                argpath_value = Symbol(:argpath_value_, pi)
                argres_data = :($(argres).data)
                if needs_copy
                    if runtime isa Val{:PJRT}
                        argres_data = :(map(copy, $argres_data))
                    elseif runtime isa Val{:IFRT}
                        argres_data = :(copy($argres_data))
                    else
                        error(lazy"unknown runtime $runtime")
                    end
                end
                # Capture the source buffer into a temporary so the actual write can be
                # applied later without re-reading the (possibly overwritten) argument.
                push!(read_code, :($argpath_value = $argres_data))
            end

            push!(write_code, :(traced_setfield!($res, :data, $argpath_value, $(path))))
        end
    end
    return pre_execution_read_code, post_execution_read_code, write_code
end

"""
    codegen_xla_call

Generate Julia code to call the XLA executable.

# Arguments

- `flatten_names`: A list of `Symbol`s representing the names of the flattened linear arguments.
- `nresults`: The number of results to expect.
- `is_pure`: Whether the function being compiled is pure (i.e., has no side effects)
"""
function codegen_xla_call(
    flatten_names::Vector{Symbol}, nresults, is_sharded::Bool, ndevices::Int, is_pure::Bool
)
    flatten_buffer_refs = map(n -> :($n.buffer), flatten_names)

    base_symbol_name = is_sharded ? Symbol(:result_buffer_m, ndevices, :_) : :result_buffer_
    concretized_res_names = Symbol[Symbol(base_symbol_name, i) for i in 1:nresults]
    concretized_res_code = map(enumerate(concretized_res_names)) do (i, varname)
        :($varname = linearized_results[$i])
    end

    xla_call_code = if nresults == 0 && is_pure
        :()
    else
        if is_sharded
            quote
                GC.@preserve $(flatten_names...) begin
                    linearized_results = XLA.execute(
                        thunk.exec,
                        ($(flatten_buffer_refs...),),
                        UInt8.(Tuple(donated_args_mask)),
                        Val($nresults),
                        Val($ndevices),
                    )
                end
                $(concretized_res_code...)
            end
        else
            quote
                GC.@preserve $(flatten_names...) begin
                    linearized_results = XLA.execute_sharded(
                        thunk.exec,
                        thunk.device,
                        ($(flatten_buffer_refs...),),
                        UInt8.(Tuple(donated_args_mask)),
                        Val($nresults),
                    )
                end
                $(concretized_res_code...)
            end
        end
    end

    return concretized_res_names, xla_call_code
end

# generate the shard info code. we cannot embed any mesh information into the code here,
# else serialization will be incorrect.
function codegen_shard_info(
    is_sharded,
    nresults::Int,
    linear_results,
    output_reactant_shardings,
    exec,
    ndevices::Int,
)
    !is_sharded && return Expr[], Expr[], [nothing for _ in 1:nresults]

    shard_info_code = Expr[]
    optional_shard_info_code = Expr[]
    output_hlo_shardings_var = missing
    output_hlo_shardings = XLA.get_output_shardings(exec)

    linear_result_shard_info = Vector{Symbol}(undef, length(linear_results))
    mesh_codegen_cache = Dict{Tuple,Symbol}()

    for i in 1:nresults
        res_size = size(linear_results[i])
        array_slices, hlo_sharding = XLA.compute_array_indices_and_hlo_sharding(
            output_hlo_shardings[i],
            res_size,
            0:(ndevices - 1), # verify if this is correct?
        )

        if output_reactant_shardings !== missing
            reactant_sharding = output_reactant_shardings[i]
            use_hlo_sharding =
                reactant_sharding isa Sharding.NoSharding ||
                Sharding.HloSharding(reactant_sharding, res_size).hlo_sharding !=
                hlo_sharding
        else
            use_hlo_sharding = true
        end

        var_name = Symbol(:shard_info_, i)
        if use_hlo_sharding
            if output_hlo_shardings_var === missing
                output_hlo_shardings_var = :output_hlo_shardings
                pushfirst!(
                    shard_info_code,
                    :(
                        $(output_hlo_shardings_var) = Reactant.XLA.get_output_shardings(
                            thunk.exec
                        )
                    ),
                )
            end

            push!(
                optional_shard_info_code,
                :(
                    $(var_name) = Sharding.ShardInfo(
                        Sharding.HloSharding(
                            convert(XLA.HloSharding, $(output_hlo_shardings_var)[$(i)]),
                            global_mesh,
                            $(ntuple(Returns(true), length(res_size))),
                            $(ntuple(Returns(-1), length(res_size))),
                            nothing,
                        ),
                        $(array_slices),
                    )
                ),
            )
        else
            mesh = output_reactant_shardings[i].mesh
            mesh_key = (mesh.logical_device_ids, mesh.axis_names, mesh.axis_sizes)
            if haskey(mesh_codegen_cache, mesh_key)
                mesh_name = mesh_codegen_cache[mesh_key]
            else
                mesh_name = gensym(:mesh)
                push!(
                    shard_info_code,
                    :(
                        $(mesh_name) = Sharding.Mesh(
                            thunk.global_device_ids,
                            $(mesh.logical_device_ids),
                            $(mesh.axis_names),
                            $(mesh.axis_sizes),
                        )
                    ),
                )
                mesh_codegen_cache[mesh_key] = mesh_name
            end

            new_sharding = Sharding.codegen_with_new_mesh(
                output_reactant_shardings[i], mesh_name
            )
            push!(
                optional_shard_info_code,
                :($(var_name) = Sharding.ShardInfo($(new_sharding), $(array_slices))),
            )
        end
        linear_result_shard_info[i] = var_name
    end
    return shard_info_code, optional_shard_info_code, linear_result_shard_info
end
