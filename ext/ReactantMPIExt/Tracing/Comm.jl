using Reactant
using Reactant: MLIR, Sharding
using Reactant.MLIR: IR
import ReactantCore: is_traced
import Reactant: traced_type_inner, make_tracer
import Reactant.TracedUtils: get_mlir_data, set_mlir_data!, get_paths, set_paths!
using MPI

struct ConcreteComm
    data::Reactant.AbstractConcreteNumber{Int64}
end

function ConcreteComm(x::MPI.Comm)
    return ConcreteComm(ConcreteRNumber{Int64}(mpi_convert_to_int(Int64, x.val)))
end

mutable struct TracedComm
    paths::Tuple
    mlir_data::Union{Nothing,IR.Value}
end

function Reactant.Ops.mlir_type(::Type{TracedComm})
    return IR.Type(MLIR.API.enzymexlaCommMpiCommTypeGet(IR.current_context()))
end

is_traced(::TracedComm) = true
is_traced(::TracedComm, _) = true

function Base.show(io::IOty, X::TracedComm) where {IOty<:Union{IO,IOContext}}
    return print(io, TracedComm, "(paths=", X.paths, ")")
end

get_mlir_data(x::TracedComm) = x.mlir_data
set_mlir_data!(x::TracedComm, data) = (x.mlir_data = data; return x)

get_paths(x::TracedComm) = x.paths
set_paths!(x::TracedComm, paths) = (x.paths = paths; return x)

function traced_type_inner(
    ::Type{MPI.Comm},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == Reactant.ArrayToConcrete
        return ConcreteComm
    else
        return MPI.Comm
    end
end

function traced_type_inner(
    ::Type{ConcreteComm},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == Reactant.ConcreteToTraced
        return TracedComm
    else
        return ConcreteComm
    end
end

function traced_type_inner(
    ::Type{TracedComm},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == Reactant.TracedToConcrete
        return ConcreteComm
    else
        return TracedComm
    end
end

function make_tracer(
    seen,
    @nospecialize(prev::MPI.Comm),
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
        haskey(seen, prev) && return seen[prev]::ConcreteComm
        track_numbers = Union{Int64,track_numbers}
        res = ConcreteComm(
            make_tracer(
                seen,
                mpi_convert_to_int(Int64, prev.val),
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
    @nospecialize(prev::ConcreteComm),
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
        haskey(seen, prev) && return seen[prev]::ConcreteComm
        res = ConcreteComm(make_tracer(seen, prev.data, path, mode; kwargs..., sharding))
        seen[prev] = res
        return res

    elseif mode == Reactant.ConcreteToTraced
        haskey(seen, prev) && return seen[prev]::TracedComm
        res = TracedComm((path,), nothing)
        seen[prev] = res
        return res

    else
        throw("Trace mode $mode not implemented for ConcreteComm")
    end
end

function make_tracer(
    seen,
    @nospecialize(prev::TracedComm),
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
        res = TracedComm((path,), get_mlir_data(prev))
        seen[prev] = res
        return res

    elseif mode == Reactant.TracedTrack
        # writing back after the region
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            return seen[prev] = prev
        end
        return seen[prev]

    elseif mode == Reactant.NoStopTracedTrack
        # writing back after the region
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            seen[prev] = prev # don't return!
        end
        return prev

    elseif mode == Reactant.TracedToConcrete
        if runtime isa Val{:PJRT}
            haskey(seen, prev) && return seen[prev]::ConcreteComm
            if Sharding.is_sharded(sharding)
                error("Attempting to use sharding and MPI simultaneously")
            end

            res = ConcreteComm(
                ConcretePJRTNumber{Int64,1}(
                    (Reactant.XLA.PJRT.AsyncEmptyBuffer,), Sharding.NoShardInfo()
                ),
            )
            seen[prev] = res
            return res

        elseif runtime isa Val{:IFRT}
            haskey(seen, prev) && return seen[prev]::ConcreteComm
            if Sharding.is_sharded(sharding)
                error("Attempting to use sharding and MPI simultaneously")
            end

            res = ConcreteComm(
                ConcreteIFRTNumber{Int64}(
                    Reactant.XLA.IFRT.AsyncEmptyArray, Sharding.NoShardInfo()
                ),
            )
            seen[prev] = res
            return res

        else
            error("Unsupported runtime $runtime")
        end

    else
        throw("Trace mode $mode not implemented for TracedComm")
    end
end

function Reactant.Compiler.create_result(
    tocopy::ConcreteComm,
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
    if haskey(result_cache, tocopy)
        return result_cache[tocopy]
    end

    if path_to_shard_info !== nothing && haskey(path_to_shard_info, path)
        error("Attempting to use sharding and MPI simultaneously")
    end

    sym = Symbol("result", var_idx[])
    var_idx[] += 1

    result_cache[tocopy] = sym

    restore = result_stores[path]
    delete!(result_stores, path)

    result = if tocopy.data isa ConcretePJRTNumber
        :($ConcreteComm(ConcretePJRTNumber{Int64}($restore)))
    elseif tocopy.data isa ConcreteIFRTNumber
        :($ConcreteComm(ConcreteIFRTNumber{Int64}($restore)))
    else
        throw("Unknown runtime")
    end
    push!(
        resultgen_code,
        quote
            $sym = $result
        end,
    )

    return result_cache[tocopy]
end

function Reactant.Compiler.traced_setfield!(
    @nospecialize(obj::ConcreteComm), field, val, path
)
    # Reactant.Compiler.check_aliased_buffer_assignment(obj, field, val, path)
    # return Base.setproperty!(obj, field, val)
    return Reactant.Compiler.traced_setfield!(obj.data, field, val, path)
end

# NOTE currently broken because `codegen_unflatten!` uses Union of typed values for `cache_dict`
# required for passing through the compile boundary
# function Reactant.Compiler.traced_setfield_buffer!(
#     ::Val{:PJRT}, cache_dict, val::TracedComm, concrete_res, obj, field, path
# )
#     if haskey(cache_dict, val)
#         cval = cache_dict[val]
#     else
#         cval = ConcreteComm(ConcretePJRTNumber{Int64}(concrete_res))
#         cache_dict[val] = cval
#     end

#     Reactant.Compiler.check_aliased_buffer_assignment(obj, field, cval, path)
#     return Base.setproperty!(obj, field, cval)
# end

Reactant.use_overlayed_version(::TracedComm) = true
