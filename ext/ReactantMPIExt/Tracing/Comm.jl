using Reactant
using Reactant: MLIR, Sharding, TracedRNumber
using ReactantCore: RNumber
using Reactant.MLIR: IR
import Reactant: traced_type_inner, make_tracer
using MPI

struct Comm{D<:RNumber{Int64}}
    data::D

    # MPI.Comm created through API (e.g. Comm_dup, Comm_split, Comm_create...) have finalizers that free when all refs are lost
    # hold a reference here to keep it alive
    orig::Union{Nothing,MPI.Comm}
end

Comm(data::IR.Value) = Comm(TracedRNumber{Int64}((), data), nothing)

const TracedComm = Comm{<:TracedRNumber}
const ConcreteComm = Comm{<:Reactant.AbstractConcreteNumber}

function Reactant.Ops.mlir_type(::Type{TracedComm})
    return IR.Type(MLIR.API.enzymexlaCommMpiCommTypeGet(IR.current_context()))
end

function traced_type_inner(
    T::Type{MPI.Comm},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == Reactant.ArrayToConcrete
        D = traced_type_inner(
            Int64, seen, mode, Union{Int64,track_numbers}, ndevices, runtime
        )
        return Comm{D}
    end
    return T
end

function traced_type_inner(
    ::Type{Comm{T}},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {T}
    Tt = traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
    return Comm{Tt}
end

function make_tracer(
    seen,
    prev::MPI.Comm,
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
        haskey(seen, prev) && return seen[prev]::ConcreteComm

        track_numbers = Union{Int64,track_numbers}
        data = make_tracer(
            seen,
            mpi_convert_to_int(Int64, prev.val),
            path,
            mode;
            kwargs...,
            sharding,
            track_numbers,
        )
        res = Comm(data, prev)
        seen[prev] = res
        return res
    end
    return prev
end

function make_tracer(seen, @nospecialize(prev::Comm), @nospecialize(path), mode; kwargs...)
    if mode == Reactant.ArrayToConcrete
        data = make_tracer(
            seen, prev.data, Reactant.append_path(path, :data), mode; kwargs...
        )
        return Comm(data, prev.orig)
    end
    return Reactant.make_tracer_unknown(seen, prev, path, mode; kwargs...)
end

# `orig` field is forwarded as the same object to keep it alive
# TODO add arg variable name to `create_result` to avoid hardcoding value and recreate from input
function Reactant.Compiler.create_result(
    tocopy::Comm,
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

    data = Reactant.Compiler.create_result(
        tocopy.data,
        Reactant.append_path(path, 1),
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

    sym = Symbol("result", var_idx[])
    var_idx[] += 1
    push!(resultgen_code, :($sym = $Comm($data, $(Meta.quot(tocopy.orig)))))
    result_cache[tocopy] = sym
    return sym
end
