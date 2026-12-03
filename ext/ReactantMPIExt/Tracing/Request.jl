using Reactant
using Reactant: MLIR, Sharding, TracedRArray, TracedRNumber, append_path
using Reactant.MLIR: IR
import ReactantCore: is_traced
import Reactant: traced_type_inner, make_tracer
import Reactant.TracedUtils: get_mlir_data, set_mlir_data!, get_paths, set_paths!
using MPI

const RequestInt = sizeof(MPI.API.MPI_Request) == 4 ? Int32 : Int64

# like `MPI.Request`, keeps a reference to the buffer so it outlives the in-flight operation
struct ConcreteRequest
    data::Reactant.AbstractConcreteNumber{RequestInt}
    buffer::Union{Nothing,Reactant.AbstractConcreteArray}

    ConcreteRequest(data, buffer=nothing) = new(data, buffer)
end

function ConcreteRequest(x::MPI.Request)
    return ConcreteRequest(
        ConcreteRNumber{RequestInt}(mpi_convert_to_int(RequestInt, x.val))
    )
end

# currently stored as a traced scalar so that control-flow ops linearize it like any other value
# we reimplement traced types methods to adapt to the future custom tracer types proposal
mutable struct TracedRequest <: MPI.AbstractRequest
    paths::Tuple
    data::Union{Nothing,TracedRNumber{RequestInt}}
    buffer::Union{Nothing,TracedRArray}

    TracedRequest(paths, data, buffer=nothing) = new(paths, data, buffer)
end

function TracedRequest(paths::Tuple, data::IR.Value, buffer=nothing)
    return TracedRequest(paths, TracedRNumber{RequestInt}(paths, data), buffer)
end

function Reactant.Ops.mlir_type(::Type{TracedRequest})
    return IR.Type(MLIR.API.enzymexlaCommMpiRequestTypeGet(IR.current_context()))
end

is_traced(::TracedRequest) = true
is_traced(::TracedRequest, _) = true

function Base.show(io::IOty, X::TracedRequest) where {IOty<:Union{IO,IOContext}}
    return print(io, TracedRequest, "(paths=", X.paths, ")")
end

get_mlir_data(x::TracedRequest) = get_mlir_data(x.data)
set_mlir_data!(x::TracedRequest, data) = (set_mlir_data!(x.data, data); return x)

get_paths(x::TracedRequest) = x.paths
set_paths!(x::TracedRequest, paths) = (x.paths=paths; return x)

function traced_type_inner(
    T::Type{MPI.Request},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == Reactant.ArrayToConcrete
        return ConcreteRequest
    else
        return T
    end
end

function traced_type_inner(
    T::Type{ConcreteRequest},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == Reactant.ConcreteToTraced
        return TracedRequest
    else
        return T
    end
end

function traced_type_inner(
    T::Type{TracedRequest},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == Reactant.TracedToConcrete
        return ConcreteRequest
    else
        return T
    end
end

function make_tracer(
    seen,
    @nospecialize(prev::MPI.Request),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(track_numbers::Type = Union{}),
    kwargs...,
)
    if Sharding.is_sharded(sharding)
        error("Simultaneous use of sharding and MPI is not supported")
    end

    if mode == Reactant.ArrayToConcrete
        # here path should be () or nothing (not used)
        haskey(seen, prev) && return seen[prev]::ConcreteRequest
        track_numbers = Union{RequestInt,track_numbers}
        res = ConcreteRequest(
            make_tracer(
                seen,
                mpi_convert_to_int(RequestInt, prev.val),
                path,
                mode;
                kwargs...,
                sharding,
                track_numbers,
            ),
        )
        seen[prev] = res
        return res
    else
        return prev
    end
end

function make_tracer(
    seen,
    @nospecialize(prev::ConcreteRequest),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    kwargs...,
)
    if Sharding.is_sharded(sharding)
        error("Simultaneous use of sharding and MPI is not supported")
    end

    if mode == Reactant.ArrayToConcrete
        # here path should be () or nothing (not used)
        haskey(seen, prev) && return seen[prev]::ConcreteRequest
        data = make_tracer(seen, prev.data, path, mode; kwargs..., sharding)
        buffer = make_tracer(seen, prev.buffer, path, mode; kwargs..., sharding)
        res = ConcreteRequest(data, buffer)
        seen[prev] = res
        return res

    elseif mode == Reactant.ConcreteToTraced
        haskey(seen, prev) && return seen[prev]::TracedRequest
        data = make_tracer(
            seen, prev.data, append_path(path, :data), mode; kwargs..., sharding
        )
        buffer = make_tracer(
            seen, prev.buffer, append_path(path, :buffer), mode; kwargs..., sharding
        )
        res = TracedRequest((path,), data, buffer)
        seen[prev] = res
        return res

    else
        throw("Trace mode $mode not implemented for ConcreteRequest")
    end
end

function make_tracer(
    seen,
    @nospecialize(prev::TracedRequest),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    kwargs...,
)
    if Sharding.is_sharded(sharding)
        error("Simultaneous use of sharding and MPI is not supported")
    end

    if mode == Reactant.ConcreteToTraced
        throw("Cannot trace existing trace type")

    elseif mode == Reactant.TracedToTypes
        push!(path, IR.type(get_mlir_data(prev)))
        return nothing

    elseif mode == Reactant.TracedSetPath
        # entering a region
        set_paths!(prev, (get_paths(prev)..., path))
        haskey(seen, prev) && return seen[prev]
        data = make_tracer(seen, prev.data, append_path(path, :data), mode; kwargs...)
        buffer = make_tracer(seen, prev.buffer, append_path(path, :buffer), mode; kwargs...)
        res = TracedRequest((path,), data, buffer)
        seen[prev] = res
        return res

    elseif mode == Reactant.TracedTrack
        # writing back after the region
        set_paths!(prev, (get_paths(prev)..., path))
        haskey(seen, prev) && return seen[prev]
        make_tracer(seen, prev.data, append_path(path, :data), mode; kwargs...)
        make_tracer(seen, prev.buffer, append_path(path, :buffer), mode; kwargs...)
        return seen[prev] = prev

    elseif mode == Reactant.NoStopTracedTrack
        # writing back after the region
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            seen[prev] = prev # don't return!
        end
        make_tracer(seen, prev.data, append_path(path, :data), mode; kwargs...)
        make_tracer(seen, prev.buffer, append_path(path, :buffer), mode; kwargs...)
        return prev

    elseif mode == Reactant.TracedToConcrete
        haskey(seen, prev) && return seen[prev]::ConcreteRequest
        data = make_tracer(
            seen, prev.data, append_path(path, :data), mode; kwargs..., sharding, runtime
        )
        buffer = make_tracer(
            seen,
            prev.buffer,
            append_path(path, :buffer),
            mode;
            kwargs...,
            sharding,
            runtime,
        )
        res = ConcreteRequest(data, buffer)
        seen[prev] = res
        return res

    else
        throw("Trace mode $mode not implemented for TracedRequest")
    end
end

function Reactant.Compiler.create_result(
    tocopy::ConcreteRequest,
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
    haskey(result_cache, tocopy) && return result_cache[tocopy]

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
    data = Reactant.Compiler.create_result(tocopy.data, append_path(path, :data), args...)
    buffer = Reactant.Compiler.create_result(
        tocopy.buffer, append_path(path, :buffer), args...
    )

    sym = Symbol("result", var_idx[])
    var_idx[] += 1
    push!(resultgen_code, :($sym = $ConcreteRequest($data, $buffer)))
    return result_cache[tocopy] = sym
end

function Reactant.Compiler.traced_setfield!(
    @nospecialize(obj::ConcreteRequest), field, val, path
)
    # Reactant.Compiler.check_aliased_buffer_assignment(obj, field, val, path)
    # return Base.setproperty!(obj, field, val)
    return Reactant.Compiler.traced_setfield!(obj.data, field, val, path)
end

# NOTE currently broken because `codegen_unflatten!` uses Union of typed values for `cache_dict`
# required for passing through the compile boundary
# function Reactant.Compiler.traced_setfield_buffer!(
#     ::Val{:PJRT}, cache_dict, val::TracedRequest, concrete_res, obj, field, path
# )
#     if haskey(cache_dict, val)
#         cval = cache_dict[val]
#     else
#         cval = ConcreteRequest(ConcretePJRTNumber{RequestInt}(concrete_res))
#         cache_dict[val] = cval
#     end

#     Reactant.Compiler.check_aliased_buffer_assignment(obj, field, cval, path)
#     return Base.setproperty!(obj, field, cval)
# end

Reactant.use_overlayed_version(::TracedRequest) = true
