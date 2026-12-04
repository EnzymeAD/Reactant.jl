using Reactant:
    @reactant_overlay,
    TracedRArray,
    TracedRNumber,
    call_with_native,
    use_overlayed_version,
    MPI_OVERLAY_NATIVE_CALLS
using MPI

function MPI.Comm_rank(comm::TracedComm)
    return Ops.comm_rank(comm)
end

@reactant_overlay function MPI.Comm_rank(comm::MPI.Comm)
    if MPI_OVERLAY_NATIVE_CALLS[]
        return Ops.comm_rank(Ops.constant(comm))
    else
        return call_with_native(MPI.Comm_rank, comm)
    end
end

function MPI.Comm_size(comm::TracedComm)
    return Ops.comm_size(comm)
end

@reactant_overlay function MPI.Comm_size(comm::MPI.Comm)
    if MPI_OVERLAY_NATIVE_CALLS[]
        return Ops.comm_size(Ops.constant(comm))
    else
        return call_with_native(MPI.Comm_size, comm)
    end
end

function MPI.Barrier(comm::TracedComm)
    return Ops.barrier(comm)
end

@reactant_overlay function MPI.Barrier(comm::MPI.Comm)
    if MPI_OVERLAY_NATIVE_CALLS[]
        return Ops.barrier(Ops.constant(comm))
    else
        return call_with_native(MPI.Barrier, comm)
    end
end

# TODO(#2241) status not supported yet
@reactant_overlay function MPI.Wait(req::MPI.Request)
    return error(
        "Cannot call MPI.Wait(::MPI.Request) inside a Reactant compilation context"
    )
end

function MPI.Wait(req::TracedRequest)
    return Ops.wait(req)
end

# TODO(#2241) status not supported yet
@reactant_overlay MPI.Waitall(reqs::AbstractVector{<:TracedRequest}) = Ops.waitall(reqs)
@reactant_overlay function MPI.Waitall(::AbstractVector)
    return error(
        "Cannot call `MPI.Waitall` on a `MPI.Request` inside a Reactant compilation context"
    )
end

# TODO(#2241) use `make_tracer` to linearize arbitrary types? check out `MPI.Buffer`
@reactant_overlay function MPI.Send(buf, dest, tag, comm)
    if !any(use_overlayed_version, (buf, dest, tag, comm)) && !MPI_OVERLAY_NATIVE_CALLS[]
        return call_with_native(MPI.Send, buf, dest, tag, comm)
    else
        buf_traced = buf isa TracedRArray ? buf : Reactant.Ops.constant(buf)
        dest_traced = Reactant.promote_to(TracedRNumber{Int32}, dest)
        tag_traced = Reactant.promote_to(TracedRNumber{Int32}, tag)
        comm_traced = comm isa TracedComm ? comm : Ops.constant(comm)
        return Ops.send(buf_traced, dest_traced, tag_traced, comm_traced)
    end
end

# TODO(#2241) use `make_tracer` to linearize arbitrary types? check out `MPI.Buffer`
@reactant_overlay function MPI.Isend(buffer, dest, tag, comm, req)
    if !any(use_overlayed_version, (buffer, dest, tag, comm)) && !MPI_OVERLAY_NATIVE_CALLS[]
        return call_with_native(MPI.Isend, buffer, dest, tag, comm, req)
    else
        if !MPI.isnull(req)
            throw(
                ArgumentError(
                    "Do not pass a request to MPI.Isend when using Reactant. Use the one returned.",
                ),
            )
        end
        return MPI.Isend(buffer, dest, tag, comm)
    end
end

@reactant_overlay function MPI.Isend(buffer::TracedRArray, dest, tag, comm)
    if !any(use_overlayed_version, (buffer, dest, tag, comm)) && !MPI_OVERLAY_NATIVE_CALLS[]
        return call_with_native(MPI.Isend, buffer, dest, tag, comm, req)
    else
        dest_traced = Reactant.promote_to(TracedRNumber{Int32}, dest)
        tag_traced = Reactant.promote_to(TracedRNumber{Int32}, tag)
        comm_traced = comm isa TracedComm ? comm : Ops.constant(comm)
        return Ops.isend(buffer, dest_traced, tag_traced, comm_traced)
    end
end

# TODO(#2241) use `make_tracer` to delinearize arbitrary types? check out `MPI.Buffer`
@reactant_overlay function MPI.Recv!(buf, source, tag, comm, status)
    if !any(use_overlayed_version, (buf, source, tag, comm)) && !MPI_OVERLAY_NATIVE_CALLS[]
        return call_with_native(MPI.Recv!, buf, source, tag, comm)
    else
        if !isnothing(status)
            throw(ArgumentError("status argument is not supported"))
        end
        buf_traced = buf isa TracedRArray ? buf : Reactant.Ops.constant(buf)
        source_traced = Reactant.promote_to(TracedRNumber{Int32}, source)
        tag_traced = Reactant.promote_to(TracedRNumber{Int32}, tag)
        comm_traced = comm isa TracedComm ? comm : Ops.constant(comm)
        return Ops.recv!(buf_traced, source_traced, tag_traced, comm_traced)
    end
end

# TODO(#2241) use `make_tracer` to delinearize arbitrary types? check out `MPI.Buffer`
@reactant_overlay function MPI.Irecv!(buffer::TracedRArray, source, tag, comm)
    if !any(use_overlayed_version, (buffer, source, tag, comm)) &&
        !MPI_OVERLAY_NATIVE_CALLS[]
        return call_with_native(MPI.Irecv!, buffer, source, tag, comm, req)
    else
        source_traced = Reactant.promote_to(TracedRNumber{Int32}, source)
        tag_traced = Reactant.promote_to(TracedRNumber{Int32}, tag)
        comm_traced = comm isa TracedComm ? comm : Ops.constant(comm)
        return Ops.irecv!(buffer, source_traced, tag_traced, comm_traced)
    end
end

@reactant_overlay function MPI.Irecv!(buffer, source, tag, comm, req)
    if !any(use_overlayed_version, (buffer, source, tag, comm)) &&
        !MPI_OVERLAY_NATIVE_CALLS[]
        return call_with_native(MPI.Irecv!, buffer, source, tag, comm, req)
    else
        if !MPI.isnull(req)
            throw(
                ArgumentError(
                    "Do not pass a request to MPI.Isend when using Reactant. Use the one returned.",
                ),
            )
        end
        return MPI.Irecv!(buffer, source, tag, comm)
    end
end

@reactant_overlay function MPI.Allreduce!(sendbuf, recvbuf, op, comm)
    if !any(use_overlayed_version, (sendbuf, recvbuf, op, comm)) &&
        !MPI_OVERLAY_NATIVE_CALLS[]
        return call_with_native(MPI.Allreduce!, sendbuf, recvbuf, op, comm)
    else
        sendbuf_traced = sendbuf isa TracedRArray ? sendbuf : Reactant.Ops.constant(sendbuf)
        recvbuf_traced = recvbuf isa TracedRArray ? recvbuf : Reactant.Ops.constant(recvbuf)
        comm_traced = comm isa TracedComm ? comm : Ops.constant(comm)
        return Ops.allreduce!(sendbuf_traced, recvbuf_traced, op, comm_traced)
    end
end

@reactant_overlay function MPI.Bcast!(buf, root, comm)
    if !any(use_overlayed_version, (buf, root, comm)) && !MPI_OVERLAY_NATIVE_CALLS[]
        return call_with_native(MPI.Bcast!, buf, root, comm)
    else
        buf_traced = buf isa TracedRArray ? buf : Reactant.Ops.constant(buf)
        root_traced = Reactant.promote_to(TracedRNumber{Int32}, root)
        comm_traced = comm isa TracedComm ? comm : Ops.constant(comm)
        return Ops.bcast!(buf_traced, root_traced, comm_traced)
    end
end
