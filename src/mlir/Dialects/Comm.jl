module comm
using ...IR
import ...IR:
    NamedAttribute,
    Value,
    Location,
    Block,
    Region,
    Attribute,
    create_operation,
    context,
    IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes
import ...API

function mpi_allreduce(
    sendbuf::Value,
    comm::Value;
    recvbuf=nothing::Union{Nothing,IR.Type},
    reduceOp,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[sendbuf, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("reduceOp", reduceOp),]
    !isnothing(recvbuf) && push!(op_ty_results, recvbuf)

    return create_operation(
        "comm.mpi.allreduce",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function mpi_barrier(comm::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.mpi.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_bcast(
    inBuffer::Value,
    root::Value,
    comm::Value;
    outBuffer=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[inBuffer, root, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(outBuffer) && push!(op_ty_results, outBuffer)

    return create_operation(
        "comm.mpi.bcast",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function mpi_comm_rank(
    comm::Value; rank=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(rank) && push!(op_ty_results, rank)

    return create_operation(
        "comm.mpi.comm_rank",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function mpi_comm_size(
    comm::Value; size=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(size) && push!(op_ty_results, size)

    return create_operation(
        "comm.mpi.comm_size",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function mpi_comm_split(
    comm::Value,
    color::Value,
    key::Value;
    newcomm=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[comm, color, key]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(newcomm) && push!(op_ty_results, newcomm)

    return create_operation(
        "comm.mpi.comm_split",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function mpi_constant(; result=nothing::Union{Nothing,IR.Type}, value, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("value", value),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "comm.mpi.constant",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`mpi_irecv`

The receive buffer is held by the result until `comm.mpi.wait` or `comm.mpi.waitall` returns it, since reading it
is not valid before the request completes.
"""
function mpi_irecv(
    source::Value, tag::Value, comm::Value; requested::IR.Type, location=Location()
)
    op_ty_results = IR.Type[requested,]
    operands = Value[source, tag, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.mpi.irecv",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mpi_isend`

The sent buffer is held by the result until `comm.mpi.wait` or `comm.mpi.waitall` returns it, since modifying or
freeing it is not valid before the request completes.
"""
function mpi_isend(
    buffer::Value,
    dest::Value,
    tag::Value,
    comm::Value;
    requested=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[buffer, dest, tag, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(requested) && push!(op_ty_results, requested)

    return create_operation(
        "comm.mpi.isend",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function mpi_recv(
    source::Value, tag::Value, comm::Value; buffer::IR.Type, location=Location()
)
    op_ty_results = IR.Type[buffer,]
    operands = Value[source, tag, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.mpi.recv",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_send(buffer::Value, dest::Value, tag::Value, comm::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[buffer, dest, tag, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.mpi.send",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mpi_wait`

Completes the request and returns the buffer it holds.
"""
function mpi_wait(
    requested::Value; buffer=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[requested,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(buffer) && push!(op_ty_results, buffer)

    return create_operation(
        "comm.mpi.wait",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`mpi_waitall`

Completes the requests and returns the buffers they hold, in the same order.
"""
function mpi_waitall(
    requesteds::Vector{Value};
    buffers=nothing::Union{Nothing,Vector{IR.Type}},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[requesteds...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(buffers) && push!(op_ty_results, buffers...)

    return create_operation(
        "comm.mpi.waitall",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function nccl_allreduce(
    sendbuf::Value, comm::Value; recvbuf::IR.Type, reduceOp, location=Location()
)
    op_ty_results = IR.Type[recvbuf,]
    operands = Value[sendbuf, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("reduceOp", reduceOp),]

    return create_operation(
        "comm.nccl.allreduce",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function nccl_barrier(comm::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.nccl.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function nccl_broadcast(
    sendbuff::Value, root::Value, comm::Value; recvbuff::IR.Type, location=Location()
)
    op_ty_results = IR.Type[recvbuff,]
    operands = Value[sendbuff, root, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.nccl.broadcast",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function nccl_comm_abort(comm::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.nccl.comm_abort",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function nccl_comm_count(
    comm::Value; count=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(count) && push!(op_ty_results, count)

    return create_operation(
        "comm.nccl.comm_count",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function nccl_comm_cudevice(
    comm::Value; cu_device=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(cu_device) && push!(op_ty_results, cu_device)

    return create_operation(
        "comm.nccl.comm_cudevice",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function nccl_comm_destroy(comm::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.nccl.comm_destroy",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function nccl_comm_finalize(comm::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.nccl.comm_finalize",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function nccl_comm_split(
    comm::Value,
    color::Value,
    key::Value;
    new_comm=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[comm, color, key]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(new_comm) && push!(op_ty_results, new_comm)

    return create_operation(
        "comm.nccl.comm_split",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function nccl_comm_user_rank(
    comm::Value; user_rank=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[comm,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(user_rank) && push!(op_ty_results, user_rank)

    return create_operation(
        "comm.nccl.comm_user_rank",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function nccl_get_comm_world(; comm=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(comm) && push!(op_ty_results, comm)

    return create_operation(
        "comm.nccl.get_comm_world",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function nccl_group(; results::Vector{IR.Type}, region::Region, location=Location())
    op_ty_results = IR.Type[results...,]
    operands = Value[]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.nccl.group",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function nccl_recv(peer::Value, comm::Value; recvbuff::IR.Type, location=Location())
    op_ty_results = IR.Type[recvbuff,]
    operands = Value[peer, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.nccl.recv",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function nccl_send(sendbuff::Value, peer::Value, comm::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[sendbuff, peer, comm]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.nccl.send",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function nccl_yield(values::Vector{Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[values...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "comm.nccl.yield",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

end # comm
