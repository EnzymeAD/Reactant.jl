module Ops
using Reactant: Reactant, MLIR, TracedRArray, TracedRNumber
using Reactant.TracedUtils: get_mlir_data, set_mlir_data!
using Reactant.MLIR: IR
using Reactant.MLIR.Dialects: comm, builtin
using Reactant.Ops: mlir_stacktrace, mlir_type
using MPI: MPI
using ..ReactantMPIExt: Comm, TracedComm, Request, TracedRequest, RequestInt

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

RequestedType(buffer_type::IR.Type) = IR.Type(MLIR.API.enzymexlaCommMpiRequestedTypeGet(buffer_type))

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
    tensor_type = IR.TensorType(Int[], IR.Type(Int64); location)
    cast_op = builtin.unrealized_conversion_cast(
        IR.Value[IR.result(op)]; outputs=IR.Type[tensor_type], location
    )
    return Comm(IR.result(cast_op))
end

@noinline function comm_rank(
    c::TracedComm; location=mlir_stacktrace("comm.mpi.comm_rank", @__FILE__, @__LINE__)
)
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )
    type_rank = mlir_type(TracedRArray{Int32,0}, ())
    op = comm.mpi_comm_rank(IR.result(c_cast); rank=type_rank, location)
    return TracedRNumber{Int32}((), IR.result(op))
end

@noinline function comm_size(
    c::TracedComm; location=mlir_stacktrace("comm.mpi.comm_size", @__FILE__, @__LINE__)
)
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )
    type_size = mlir_type(TracedRArray{Int32,0}, ())
    op = comm.mpi_comm_size(IR.result(c_cast); size=type_size, location)
    return TracedRNumber{Int32}((), IR.result(op))
end

@noinline function comm_split(
    c::TracedComm,
    color::TracedRNumber,
    key::TracedRNumber;
    location=mlir_stacktrace("comm.mpi.comm_split", @__FILE__, @__LINE__),
)
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )
    type_newcomm = mlir_type(TracedComm)
    op = comm.mpi_comm_split(
        IR.result(c_cast),
        get_mlir_data(color),
        get_mlir_data(key);
        newcomm=type_newcomm,
        location,
    )
    tensor_type = IR.TensorType(Int[], IR.Type(Int64); location)
    cast_op = builtin.unrealized_conversion_cast(
        IR.Value[IR.result(op)]; outputs=IR.Type[tensor_type], location
    )
    return Comm(IR.result(cast_op))
end

@noinline function barrier(
    c::TracedComm; location=mlir_stacktrace("comm.mpi.barrier", @__FILE__, @__LINE__)
)
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )
    comm.mpi_barrier(IR.result(c_cast); location)
    return nothing
end

@noinline function send(
    buf::TracedRArray,
    dest::TracedRNumber,
    tag::TracedRNumber,
    c::TracedComm;
    location=mlir_stacktrace("comm.mpi.send", @__FILE__, @__LINE__),
)
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )
    comm.mpi_send(
        get_mlir_data(buf),
        get_mlir_data(dest),
        get_mlir_data(tag),
        IR.result(c_cast);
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
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )

    buffer_type = mlir_type(buf)
    future_type = RequestedType(buffer_type)
    op = comm.mpi_isend(
        get_mlir_data(buf),
        get_mlir_data(dest),
        get_mlir_data(tag),
        IR.result(c_cast);
        requested=future_type,
        location,
    )
    future = IR.result(op)

    request_type = IR.TensorType(Int[], IR.Type(RequestInt); location)
    cast_op = builtin.unrealized_conversion_cast(
        IR.Value[future]; outputs=IR.Type[buffer_type, request_type], location
    )

    # `buf_alias` cannot be `nothing` because we need to keep the buffer alive until the request is completed
    # e.g. if mpi.wait is inside control flow, the buffer must be carried to it.
    buf_alias = TracedRArray(IR.result(cast_op, 1))
    request = IR.result(cast_op, 2)
    return Request(request, buf_alias)
end

@noinline function recv!(
    buf::TracedRArray,
    src::TracedRNumber,
    tag::TracedRNumber,
    c::TracedComm;
    location=mlir_stacktrace("comm.mpi.recv", @__FILE__, @__LINE__),
)
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )
    op = comm.mpi_recv(
        get_mlir_data(src),
        get_mlir_data(tag),
        IR.result(c_cast);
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
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )

    buffer_type = mlir_type(buf)
    future_type = RequestedType(buffer_type)
    op = comm.mpi_irecv(
        get_mlir_data(src),
        get_mlir_data(tag),
        IR.result(c_cast);
        buffer=mlir_type(buf),
        requested=future_type,
        location,
    )

    # TODO point buffer's MLIR value to the `comm.mpi.requested<...>` type instead of the `tensor` value so compilation
    # fails if the buffer is used before the request is completed (`mpi.wait(all)` will correctly update the value)
    # set_mlir_data!(buf, IR.result(op))

    future = IR.result(op)
    request_type = IR.TensorType(Int[], IR.Type(RequestInt); location)
    cast_op = builtin.unrealized_conversion_cast(
        IR.Value[future]; outputs=IR.Type[buffer_type, request_type], location
    )

    set_mlir_data!(buf, IR.result(cast_op, 1))
    return Request(IR.result(cast_op, 2), buf)
end

@noinline function wait(
    future::TracedRequest; location=mlir_stacktrace("comm.mpi.wait", @__FILE__, @__LINE__)
)
    buffer = get_mlir_data(future.buffer)
    request = get_mlir_data(future.data)
    cast_op = builtin.unrealized_conversion_cast(
        IR.Value[buffer, request]; outputs=IR.Type[mlir_type(future)], location
    )
    alias = comm.mpi_wait(IR.result(cast_op); buffer=IR.type(buffer), location)
    set_mlir_data!(future.buffer, IR.result(alias))
    return nothing
end

@noinline function waitall(
    futures::AbstractVector{<:TracedRequest};
    location=mlir_stacktrace("comm.mpi.waitall", @__FILE__, @__LINE__),
)
    future_values = map(futures) do future
        buffer = get_mlir_data(future.buffer)
        request = get_mlir_data(future.data)
        cast_op = builtin.unrealized_conversion_cast(
            IR.Value[buffer, request]; outputs=IR.Type[mlir_type(future)], location
        )
        IR.result(cast_op)
    end

    buffer_types = IR.Type[mlir_type(fut.buffer) for fut in futures]
    aliases = comm.mpi_waitall(future_values; buffers=buffer_types, location)

    for (i, future) in enumerate(futures)
        set_mlir_data!(future.buffer, IR.result(aliases, i))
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
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )
    mapped_mpi_op = map_mpi_op(mpi_op)
    mpi_op_attr = MLIR.API.enzymexlaCommMpiOpAttrGet(IR.current_context(), mapped_mpi_op)
    type_recvbuf = mlir_type(recvbuff)
    op = comm.mpi_allreduce(
        get_mlir_data(sendbuff),
        IR.result(c_cast);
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
    c_cast = builtin.unrealized_conversion_cast(
        IR.Value[get_mlir_data(c.data)]; outputs=IR.Type[mlir_type(TracedComm)], location
    )
    op = comm.mpi_bcast(
        get_mlir_data(buf),
        get_mlir_data(root),
        IR.result(c_cast);
        outBuffer=mlir_type(buf),
        location,
    )
    set_mlir_data!(buf, IR.result(op))
    return buf
end

end # module
