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
