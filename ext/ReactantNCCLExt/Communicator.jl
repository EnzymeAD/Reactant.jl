using Reactant
using Reactant: MLIR, Sharding, TracedRNumber, RNumber
using ReactantCore: ReactantCore
using Reactant.TracedUtils: get_mlir_data, get_paths, set_paths!

# NCCL.Communicator.handle is a Ptr{UInt64}, which we represent as UInt
struct Communicator{D<:RNumber{UInt}}
    data::D
end

const TracedCommunicator = Communicator{<:TracedRNumber}
const ConcreteCommunicator = Communicator{<:Reactant.AbstractConcreteNumber}

function Base.show(io::IOty, X::T) where {IOty<:Union{IO,IOContext},T<:TracedCommunicator}
    return print(io, "$T(paths=", X.paths, ")")
end

function Reactant.Ops.mlir_type(::Type{TracedCommunicator})
    return IR.Type(MLIR.API.enzymexlaCommNcclCommTypeGet(IR.current_context()))
end

function Reactant.traced_type_inner(
    T::Type{NCCL.Communicator},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime),
)
    mode == Reactant.ArrayToConcrete && return TracedRNumber{UInt}
    return T
end

Base.@nospecializeinfer function Reactant.make_tracer(
    seen,
    prev::NCCL.Communicator,
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(device = nothing),
    @nospecialize(client = nothing),
    kwargs...,
)
    if Sharding.is_sharded(sharding)
        error("Simultaneous use of sharding and NCCL is not supported")
    end

    if mode == Reactant.ArrayToConcrete
        haskey(seen, prev) && return seen[prev]::ConcreteCommunicator

        if runtime isa Val{:PJRT}
            return ConcretePJRTNumber(UInt(prev.handle); sharding, device, client)
        elseif runtime isa Val{:IFRT}
            return ConcreteIFRTNumber(UInt(prev.handle); sharding, device, client)
        else
            error("Unsupported runtime $runtime")
        end
    end

    return prev
end

# ---

function Reactant.traced_type_inner(
    T::Type{TracedCommunicator},
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == Reactant.TracedToConcrete
        error("Returning a NCCL communicator from a compiled function is not supported yet")
    end
    return T
end

function Reactant.make_tracer(
    seen,
    @nospecialize(prev::TracedCommunicator),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    kwargs...,
)
    if Sharding.is_sharded(sharding)
        error("Simultaneous use of sharding and NCCL is not supported")
    end

    if mode == Reactant.ConcreteToTraced
        throw("Cannot trace existing trace type")

    elseif mode == Reactant.TracedToTypes
        push!(path, MLIR.IR.type(get_mlir_data(prev)))
        return nothing

    elseif mode == Reactant.TracedTrack || mode == Reactant.TracedSetPath
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            return seen[prev] = prev
        end
        return prev

    elseif mode == Reactant.NoStopTracedTrack
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            seen[prev] = prev # don't return!
        end
        return prev

    else
        throw("Trace mode $mode not implemented for TracedCommunicator")
    end
end

Reactant.use_overlayed_version(::TracedCommunicator) = true

function Reactant.Ops.mlir_type(::Type{TracedCommunicator})
    return MLIR.IR.Type(MLIR.API.enzymexlaCommNcclCommTypeGet(MLIR.IR.current_context()))
end
