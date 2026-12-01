module Ops
using Reactant: Reactant, MLIR, TracedRArray, TracedRNumber
using Reactant.TracedUtils: get_mlir_data, set_mlir_data!
using Reactant.MLIR: IR
using Reactant.MLIR.Dialects: comm, builtin
using Reactant.Ops: mlir_stacktrace, mlir_type
using MPI: MPI
using ..ReactantMPIExt: TracedComm, TracedRequest, RequestInt

const MPI_OP_MAP = Dict{MPI.API.MPI_Request,MLIR.API.EnzymeXlaCommMpiOp}()

function map_mpi_op(op::MPI.Op)
    if haskey(MPI_OP_MAP, op.val)
        return MPI_OP_MAP[op.val]
    else
        throw(ArgumentError("Custom MPI operations are not supported currently"))
    end
end

const MPI_COMM_MAP = Dict{MPI.API.MPI_Op,MLIR.API.EnzymeXlaCommMpiComm}()

function map_mpi_comm(c::MPI.Comm)
    if haskey(MPI_COMM_MAP, c.val)
        return MPI_COMM_MAP[c.val]
    else
        throw(ArgumentError("Custom MPI communicators are not supported currently"))
    end
end

function __init__()
    MPI_OP_MAP[MPI.OP_NULL.val] = MLIR.API.ENZYMEXLA_COMM_MPI_OP_NULL
    MPI_OP_MAP[MPI.BAND.val] = MLIR.API.ENZYMEXLA_COMM_MPI_BAND
    MPI_OP_MAP[MPI.BOR.val] = MLIR.API.ENZYMEXLA_COMM_MPI_BOR
    MPI_OP_MAP[MPI.BXOR.val] = MLIR.API.ENZYMEXLA_COMM_MPI_BXOR
    MPI_OP_MAP[MPI.LAND.val] = MLIR.API.ENZYMEXLA_COMM_MPI_LAND
    MPI_OP_MAP[MPI.LOR.val] = MLIR.API.ENZYMEXLA_COMM_MPI_LOR
    MPI_OP_MAP[MPI.LXOR.val] = MLIR.API.ENZYMEXLA_COMM_MPI_LXOR
    MPI_OP_MAP[MPI.MAX.val] = MLIR.API.ENZYMEXLA_COMM_MPI_MAX
    MPI_OP_MAP[MPI.MIN.val] = MLIR.API.ENZYMEXLA_COMM_MPI_MIN
    MPI_OP_MAP[MPI.PROD.val] = MLIR.API.ENZYMEXLA_COMM_MPI_PROD
    MPI_OP_MAP[MPI.REPLACE.val] = MLIR.API.ENZYMEXLA_COMM_MPI_REPLACE
    MPI_OP_MAP[MPI.SUM.val] = MLIR.API.ENZYMEXLA_COMM_MPI_SUM
    MPI_OP_MAP[MPI.NO_OP.val] = MLIR.API.ENZYMEXLA_COMM_MPI_NO_OP

    MPI_COMM_MAP[MPI.COMM_NULL.val] = MLIR.API.ENZYMEXLA_COMM_MPI_COMM_NULL
    MPI_COMM_MAP[MPI.COMM_WORLD.val] = MLIR.API.ENZYMEXLA_COMM_MPI_COMM_WORLD
    return MPI_COMM_MAP[MPI.COMM_SELF.val] = MLIR.API.ENZYMEXLA_COMM_MPI_COMM_SELF
end

@noinline function constant(
    c::MPI.Comm; location=mlir_stacktrace("comm.mpi.constant", @__FILE__, @__LINE__)
)
    if c != MPI.COMM_WORLD && c != MPI.COMM_SELF && c != MPI.COMM_NULL
        throw(ArgumentError("Only MPI communicator constants are supported currently"))
    end
    type_result = mlir_type(TracedComm)
    value = MLIR.API.enzymexlaCommMpiCommAttrGet(IR.current_context(), map_mpi_comm(c))
    op = comm.mpi_constant(; result=type_result, value, location)
    return TracedComm((), IR.result(op))
end

@noinline function comm_rank(
    c::TracedComm; location=mlir_stacktrace("comm.mpi.comm_rank", @__FILE__, @__LINE__)
)
    type_rank = mlir_type(TracedRArray{Int32,0}, ())
    op = comm.mpi_comm_rank(get_mlir_data(c); rank=type_rank, location)
    return TracedRNumber{Int32}((), IR.result(op))
end

@noinline function comm_size(
    c::TracedComm; location=mlir_stacktrace("comm.mpi.comm_size", @__FILE__, @__LINE__)
)
    type_size = mlir_type(TracedRArray{Int32,0}, ())
    op = comm.mpi_comm_size(get_mlir_data(c); size=type_size, location)
    return TracedRNumber{Int32}((), IR.result(op))
end

@noinline function comm_split(
    c::TracedComm,
    color::TracedRNumber,
    key::TracedRNumber;
    location=mlir_stacktrace("comm.mpi.comm_split", @__FILE__, @__LINE__),
)
    type_newcomm = mlir_type(TracedComm)
    op = comm.mpi_comm_split(
        get_mlir_data(c),
        get_mlir_data(color),
        get_mlir_data(key);
        newcomm=type_newcomm,
        location,
    )
    return TracedComm((), IR.result(op))
end

@noinline function barrier(
    c::TracedComm; location=mlir_stacktrace("comm.mpi.barrier", @__FILE__, @__LINE__)
)
    comm.mpi_barrier(get_mlir_data(c); location)
    return nothing
end

@noinline function send(
    buf::TracedRArray,
    dest::TracedRNumber,
    tag::TracedRNumber,
    c::TracedComm;
    location=mlir_stacktrace("comm.mpi.send", @__FILE__, @__LINE__),
)
    comm.mpi_send(
        get_mlir_data(buf),
        get_mlir_data(dest),
        get_mlir_data(tag),
        get_mlir_data(c);
        location,
    )
    return nothing
end

@noinline function isend(
    buf::TracedRArray,
    dest::TracedRNumber,
    tag::TracedRNumber,
    c::TracedComm;
    location=mlir_stacktrace("comm.mpi.isend", @__FILE__, @__LINE__),
)
    type_request = mlir_type(TracedRequest)
    op = comm.mpi_isend(
        get_mlir_data(buf),
        get_mlir_data(dest),
        get_mlir_data(tag),
        get_mlir_data(c);
        request=type_request,
        location,
    )
    req = IR.result(op)
    tensor_type = IR.TensorType(Int[], IR.Type(RequestInt); location)
    cast_op = builtin.unrealized_conversion_cast(IR.Value[req]; outputs=IR.Type[tensor_type], location)
    return TracedRequest((), IR.result(cast_op), buf)
end

@noinline function recv!(
    buf::TracedRArray,
    src::TracedRNumber,
    tag::TracedRNumber,
    c::TracedComm;
    location=mlir_stacktrace("comm.mpi.recv", @__FILE__, @__LINE__),
)
    op = comm.mpi_recv(
        get_mlir_data(src),
        get_mlir_data(tag),
        get_mlir_data(c);
        buffer=mlir_type(buf),
        location,
    )
    set_mlir_data!(buf, IR.result(op))
    return buf
end

@noinline function irecv!(
    buf::TracedRArray,
    src::TracedRNumber,
    tag::TracedRNumber,
    c::TracedComm;
    location=mlir_stacktrace("comm.mpi.irecv", @__FILE__, @__LINE__),
)
    op = comm.mpi_irecv(
        get_mlir_data(src),
        get_mlir_data(tag),
        get_mlir_data(c);
        buffer=mlir_type(buf),
        request=mlir_type(TracedRequest),
        location,
    )
    set_mlir_data!(buf, IR.result(op, 1))

    req = IR.result(op, 2)
    tensor_type = IR.TensorType(Int[], IR.Type(RequestInt); location)
    cast_op = builtin.unrealized_conversion_cast(IR.Value[req]; outputs=IR.Type[tensor_type], location)
    return TracedRequest((), IR.result(cast_op), buf)
end

@noinline function wait(
    request::TracedRequest; location=mlir_stacktrace("comm.mpi.wait", @__FILE__, @__LINE__)
)
    req_type = mlir_type(TracedRequest)
    cast_op = builtin.unrealized_conversion_cast(IR.Value[get_mlir_data(request)]; outputs=IR.Type[req_type], location)
    req = IR.result(cast_op)
    comm.mpi_wait(req; location)
    return nothing
end

@noinline function waitall(
    requests::AbstractVector{TracedRequest};
    location=mlir_stacktrace("comm.mpi.waitall", @__FILE__, @__LINE__),
)
    req_type = mlir_type(TracedRequest)
    cast_op = builtin.unrealized_conversion_cast(get_mlir_data.(requests); outputs=IR.Type[req_type for _ in requests], location)
    reqs = IR.Value[IR.result(cast_op, i) for i in eachindex(requests)]
    comm.mpi_waitall(reqs; location)
    return nothing
end

@noinline function sync(
    request::TracedRequest; location=mlir_stacktrace("comm.mpi.sync", @__FILE__, @__LINE__)
)
    req_type = mlir_type(TracedRequest)
    cast_op = builtin.unrealized_conversion_cast(IR.Value[get_mlir_data(request)]; outputs=IR.Type[req_type], location)
    req = IR.result(cast_op)

    alias = comm.mpi_sync(req, get_mlir_data(request.buffer); location)
    set_mlir_data!(request.buffer, IR.result(alias))
    return nothing
end

@noinline function syncall(
    requests::AbstractVector{TracedRequest};
    location=mlir_stacktrace("comm.mpi.syncall", @__FILE__, @__LINE__),
)
    req_type = mlir_type(TracedRequest)
    cast_op = builtin.unrealized_conversion_cast(get_mlir_data.(requests); outputs=IR.Type[req_type for _ in requests], location)
    reqs = IR.Value[IR.result(cast_op, i) for i in eachindex(requests)]

    buffers = [req.buffer for req in requests]
    aliases = comm.mpi_syncall(reqs, get_mlir_data.(buffers); location)

    for (i, buffer) in enumerate(buffers)
        set_mlir_data!(buffer, IR.result(aliases, i))
    end
    return nothing
end

# TODO inplace and outplace versions?
@noinline function allreduce!(
    sendbuff::TracedRArray,
    recvbuff::TracedRArray,
    mpi_op::MPI.Op,
    c::TracedComm;
    location=mlir_stacktrace("comm.mpi.allreduce", @__FILE__, @__LINE__),
)
    mapped_mpi_op = map_mpi_op(mpi_op)
    mpi_op_attr = MLIR.API.enzymexlaCommMpiOpAttrGet(IR.current_context(), mapped_mpi_op)
    type_recvbuf = mlir_type(recvbuff)
    op = comm.mpi_allreduce(
        get_mlir_data(sendbuff),
        get_mlir_data(c);
        recvbuf=type_recvbuf,
        reduceOp=mpi_op_attr,
        location,
    )
    set_mlir_data!(recvbuff, IR.result(op))
    return recvbuff
end

# TODO inplace and outplace versions?
@noinline function bcast!(
    buf::TracedRArray,
    root::TracedRNumber,
    c::TracedComm;
    location=mlir_stacktrace("comm.mpi.bcast", @__FILE__, @__LINE__),
)
    op = comm.mpi_bcast(
        get_mlir_data(buf),
        get_mlir_data(root),
        get_mlir_data(c);
        outBuffer=mlir_type(buf),
        location,
    )
    set_mlir_data!(buf, IR.result(op))
    return buf
end

end # module
