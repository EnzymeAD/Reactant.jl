using Reactant
using Reactant: MLIR, TracedRNumber
using ReactantCore: RNumber
using Reactant.MLIR: IR
using MPI

const RequestInt = sizeof(MPI.API.MPI_Request) == 4 ? Int32 : Int64

struct Request{D<:RNumber{RequestInt}} <: MPI.AbstractRequest
    data::D
    buffer::Any
end

const TracedRequest = Request{<:TracedRNumber}
const ConcreteRequest = Request{<:Reactant.AbstractConcreteNumber}

function Request(data::IR.Value, buffer=nothing)
    return Request(TracedRNumber{RequestInt}((), data), buffer)
end

function Reactant.Ops.mlir_type(::Type{TracedRequest})
    return IR.Type(MLIR.API.enzymexlaCommMpiRequestTypeGet(IR.current_context()))
end

function Reactant.make_tracer(
    seen, @nospecialize(prev::MPI.Request), @nospecialize(path), mode; kwargs...
)
    # TODO check whether buffer is not nothing or check whether (1) that buffer is a `ConcreteRArray` and (2) has already been traced
    return error(
        "`MPI.Request` cannot be used with Reactant; start the operation inside `@jit` instead.",
    )
end
