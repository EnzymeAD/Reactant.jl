using Test
using MPI
using NCCL
using Reactant

# MPI only launches the ranks and bootstraps the NCCL communicator
MPI.Init()

const RANK = MPI.Comm_rank(MPI.COMM_WORLD)
const NRANKS = MPI.Comm_size(MPI.COMM_WORLD)

# NCCL requires exactly one GPU per rank, so XLA only sees the GPU of the local rank.
# This must happen before the GPU XLA client is created.
const LOCAL_RANK = MPI.Comm_rank(
    MPI.Comm_split_type(MPI.COMM_WORLD, MPI.COMM_TYPE_SHARED, RANK)
)
Reactant.XLA.global_state.local_gpu_device_ids = [LOCAL_RANK]
Reactant.set_default_backend("gpu")

const comm = NCCL.Communicator(MPI.COMM_WORLD; device=LOCAL_RANK)
atexit(() -> NCCL.destroy(comm))

# abort the whole job if a rank fails on its own, avoiding hangs on CI
atexit(exitcode -> exitcode == 0 || MPI.Abort(MPI.COMM_WORLD, exitcode))

const DATATYPES = [Int32, UInt32, Int64, UInt64, Float32, Float64]

const REDUCTION_OPERATIONS = [+, *, min, max, NCCL.avg]

# The point-to-point tests exchange messages between ranks 0 and 1. On a host with a single
# GPU the tests run with one rank (see `runtests.jl`), which has no peer to talk to.
const HAS_PEER_RANK = NRANKS >= 2
HAS_PEER_RANK || @warn "Only one NCCL rank; skipping the point-to-point NCCL tests"

@testset "rank" begin
    @test @jit(NCCL.rank(comm)) == NCCL.rank(comm)

    rcomm = Reactant.to_rarray(comm)
    @test @jit(NCCL.rank(rcomm)) == NCCL.rank(comm)
end

@testset "nranks" begin
    @test @jit(NCCL.nranks(comm)) == NCCL.nranks(comm)

    rcomm = Reactant.to_rarray(comm)
    @test @jit(NCCL.nranks(rcomm)) == NCCL.nranks(comm)
end

@testset "Allreduce!" begin
    rcomm = Reactant.to_rarray(comm)

    @testset "$op" for op in REDUCTION_OPERATIONS
        @testset "$T" for T in DATATYPES
            # NCCL averages integers with an integer division
            op === NCCL.avg && !(T <: AbstractFloat) && continue

            # every rank contributes `rank + 1`
            expected = if op === NCCL.avg
                fill(T(sum(1:NRANKS) / NRANKS), 5)
            else
                fill(T(reduce(op, 1:NRANKS)), 5)
            end

            # separate buffers: result lands in `recvbuf`, `sendbuf` is left untouched
            sendbuf = ConcreteRArray(fill(T(RANK + 1), 5))
            recvbuf = ConcreteRArray(zeros(T, 5))
            result = @jit sync = true NCCL.Allreduce!(sendbuf, recvbuf, op, comm)
            @test Array(result) == expected
            @test Array(recvbuf) == expected
            @test Array(sendbuf) == fill(T(RANK + 1), 5)

            # in-place
            sendrecvbuf = ConcreteRArray(fill(T(RANK + 1), 5))
            result = @jit sync = true NCCL.Allreduce!(sendrecvbuf, op, comm)
            @test Array(result) == expected
            @test Array(sendrecvbuf) == expected

            # separate buffers with concrete communicator
            recvbuf = ConcreteRArray(zeros(T, 5))
            result = @jit sync = true NCCL.Allreduce!(sendbuf, recvbuf, op, rcomm)
            @test Array(result) == expected
            @test Array(recvbuf) == expected
            @test Array(sendbuf) == fill(T(RANK + 1), 5)

            # in-place with concrete communicator
            sendrecvbuf = ConcreteRArray(fill(T(RANK + 1), 5))
            result = @jit sync = true NCCL.Allreduce!(sendrecvbuf, op, rcomm)
            @test Array(result) == expected
            @test Array(sendrecvbuf) == expected
        end
    end

    @testset "unsupported arguments" begin
        x = ConcreteRArray(ones(Float32, 5))

        # non-traced arrays cannot be used as recv buffers
        allreduce_untraced!(x, comm) = NCCL.Allreduce!(x, zeros(Float32, 5), +, comm)
        @test_throws "must be a traced array" @jit allreduce_untraced!(x, comm)
        @test_throws "must be a traced array" @jit allreduce_untraced!(x, rcomm)

        # streams are managed by XLA
        allreduce_stream!(x, comm) = NCCL.Allreduce!(x, +, comm; stream=1)
        @test_throws "stream argument is not supported" @jit allreduce_stream!(x, comm)
        @test_throws "stream argument is not supported" @jit allreduce_stream!(x, rcomm)

        # reductions without an NCCL equivalent
        allreduce_minus!(x, comm) = NCCL.Allreduce!(x, -, comm)
        @test_throws "Unsupported NCCL reduction operator" @jit allreduce_minus!(x, comm)
        @test_throws "Unsupported NCCL reduction operator" @jit allreduce_minus!(x, rcomm)
    end
end

@testset "Broadcast!" begin
    rcomm = Reactant.to_rarray(comm)

    @testset "root = $root" for root in 0:(NRANKS - 1)
        @testset "$T" for T in DATATYPES
            # every rank ends with the `rank + 1` of `root`
            expected = fill(T(root + 1), 5)

            # separate buffers
            sendbuf = ConcreteRArray(fill(T(RANK + 1), 5))
            recvbuf = ConcreteRArray(zeros(T, 5))
            result = @jit sync = true NCCL.Broadcast!(sendbuf, recvbuf, comm; root)
            @test Array(result) == expected
            @test Array(recvbuf) == expected

            # in-place
            sendrecvbuf = ConcreteRArray(fill(T(RANK + 1), 5))
            result = @jit sync = true NCCL.Broadcast!(sendrecvbuf, comm; root)
            @test Array(result) == expected
            @test Array(sendrecvbuf) == expected

            # separate buffers with concrete communicator
            recvbuf = ConcreteRArray(zeros(T, 5))
            result = @jit sync = true NCCL.Broadcast!(sendbuf, recvbuf, rcomm; root)
            @test Array(result) == expected
            @test Array(recvbuf) == expected

            # in-place with concrete communicator
            sendrecvbuf = ConcreteRArray(fill(T(RANK + 1), 5))
            result = @jit sync = true NCCL.Broadcast!(sendrecvbuf, rcomm; root)
            @test Array(result) == expected
            @test Array(sendrecvbuf) == expected
        end
    end

    @testset "unsupported arguments" begin
        x = ConcreteRArray(ones(Float32, 5))

        # non-traced arrays cannot be used as recv buffers
        broadcast_untraced!(x, comm) = NCCL.Broadcast!(x, zeros(Float32, 5), comm)
        @test_throws "must be a traced array" @jit broadcast_untraced!(x, comm)
        @test_throws "must be a traced array" @jit broadcast_untraced!(x, rcomm)
    end
end

HAS_PEER_RANK && @testset "Send / Recv!" begin
    # ungrouped point-to-point: the opposite call order on each side avoids a deadlock
    function sendrecv!(send_buf, recv_buf, comm)
        if RANK == 0
            NCCL.Send(send_buf, comm; dest=1)
            NCCL.Recv!(recv_buf, comm; source=1)
        elseif RANK == 1
            NCCL.Recv!(recv_buf, comm; source=0)
            NCCL.Send(send_buf, comm; dest=0)
        end
        return nothing
    end

    rcomm = Reactant.to_rarray(comm)
    @testset "$T" for T in DATATYPES
        send_buf = ConcreteRArray(fill(T(RANK + 1), 5))
        recv_buf = ConcreteRArray(zeros(T, 5))

        @jit sync = true sendrecv!(send_buf, recv_buf, comm)

        # each rank receives the `rank + 1` of its peer
        if RANK in (0, 1)
            @test Array(recv_buf) == fill(T(2 - RANK), 5)
        end

        recv_buf = ConcreteRArray(zeros(T, 5))
        @jit sync = true sendrecv!(send_buf, recv_buf, rcomm)

        if RANK in (0, 1)
            @test Array(recv_buf) == fill(T(2 - RANK), 5)
        end
    end

    @testset "unsupported arguments" begin
        # non-traced arrays cannot be used as recv buffers
        recv_untraced!(comm) = NCCL.Recv!(zeros(Float32, 5), comm; source=0)
        @test_throws "must be a traced array" @jit recv_untraced!(comm)
        @test_throws "must be a traced array" @jit recv_untraced!(rcomm)
    end
end

@testset "group" begin
    rcomm = Reactant.to_rarray(comm)

    # every rank sends to the next one and receives from the previous one, which would
    # deadlock without grouping the calls
    HAS_PEER_RANK && @testset "ring exchange" begin
        function ring_exchange!(send_buf, recv_buf, comm)
            NCCL.group() do
                NCCL.Send(send_buf, comm; dest=mod(RANK + 1, NRANKS))
                NCCL.Recv!(recv_buf, comm; source=mod(RANK - 1, NRANKS))
            end
            return nothing
        end

        @testset "$T" for T in DATATYPES
            send_buf = ConcreteRArray(fill(T(RANK + 1), 5))
            recv_buf = ConcreteRArray(zeros(T, 5))

            @jit sync = true ring_exchange!(send_buf, recv_buf, comm)

            @test Array(recv_buf) == fill(T(mod(RANK - 1, NRANKS) + 1), 5)

            recv_buf = ConcreteRArray(zeros(T, 5))
            @jit sync = true ring_exchange!(send_buf, recv_buf, rcomm)

            @test Array(recv_buf) == fill(T(mod(RANK - 1, NRANKS) + 1), 5)
        end
    end

    # several collectives with different reductions in a single group
    # @testset "collectives" begin
    #     function grouped_allreduces!(x, y, comm)
    #         NCCL.group() do
    #             NCCL.Allreduce!(x, +, comm)
    #             NCCL.Allreduce!(y, max, comm)
    #         end
    #         return nothing
    #     end

    #     x = ConcreteRArray(fill(Float32(RANK + 1), 5))
    #     y = ConcreteRArray(fill(Float32(RANK + 1), 5))

    #     @jit sync = true grouped_allreduces!(x, y, comm)

    #     @test Array(x) == fill(Float32(sum(1:NRANKS)), 5)
    #     @test Array(y) == fill(Float32(NRANKS), 5)

    #     x = ConcreteRArray(fill(Float32(RANK + 1), 5))
    #     y = ConcreteRArray(fill(Float32(RANK + 1), 5))

    #     @jit sync = true grouped_allreduces!(x, y, rcomm)

    #     @test Array(x) == fill(Float32(sum(1:NRANKS)), 5)
    #     @test Array(y) == fill(Float32(NRANKS), 5)
    # end

    # values returned by the group body escape the group
    # @testset "returned value" begin
    #     grouped_allreduce!(x, comm) = NCCL.group(() -> NCCL.Allreduce!(x, +, comm))

    #     x = ConcreteRArray(fill(Float32(RANK + 1), 5))
    #     result = @jit sync = true grouped_allreduce!(x, comm)

    #     @test Array(result) == fill(Float32(sum(1:NRANKS)), 5)
    #     @test Array(x) == fill(Float32(sum(1:NRANKS)), 5)

    #     x = ConcreteRArray(fill(Float32(RANK + 1), 5))
    #     result = @jit sync = true grouped_allreduce!(x, rcomm)

    #     @test Array(result) == fill(Float32(sum(1:NRANKS)), 5)
    #     @test Array(x) == fill(Float32(sum(1:NRANKS)), 5)
    # end

    # communicators created inside a group are usable once the group ends
    # @testset "communicator escaping the group" begin
    #     function split_in_group_allreduce!(x, comm)
    #         sub = NCCL.group(() -> NCCL.split(comm, 0))
    #         NCCL.Allreduce!(x, +, sub)
    #         return nothing
    #     end

    #     x = ConcreteRArray(fill(Float32(RANK + 1), 5))
    #     @jit sync = true split_in_group_allreduce!(x, comm)
    #     @test Array(x) == fill(Float32(sum(1:NRANKS)), 5)

    #     x = ConcreteRArray(fill(Float32(RANK + 1), 5))
    #     @jit sync = true split_in_group_allreduce!(x, rcomm)
    #     @test Array(x) == fill(Float32(sum(1:NRANKS)), 5)
    # end

    # NCCL can't create and use a communicator within the same group
    # @testset "communicator creation mixed with communication" begin
    #     x = ConcreteRArray(fill(Float32(RANK + 1), 5))

    #     function split_allreduce_new_in_group!(x, comm)
    #         NCCL.group() do
    #             sub = NCCL.split(comm, 0)
    #             NCCL.Allreduce!(x, +, sub)
    #         end
    #         return nothing
    #     end
    #     @test_throws Any @jit split_allreduce_new_in_group!(x, comm)
    #     @test_throws Any @jit split_allreduce_new_in_group!(x, rcomm)

    #     function split_allreduce_parent_in_group!(x, comm)
    #         NCCL.group() do
    #             NCCL.split(comm, 0)
    #             NCCL.Allreduce!(x, +, comm)
    #         end
    #         return nothing
    #     end
    #     @test_throws Any @jit split_allreduce_parent_in_group!(x, comm)
    #     @test_throws Any @jit split_allreduce_parent_in_group!(x, rcomm)
    # end
end

@testset "split" begin
    rcomm = Reactant.to_rarray(comm)

    # same color and default key: same ranks as `comm`
    @testset "default key" begin
        function split_rank_nranks(comm)
            sub = NCCL.split(comm, 0)
            return NCCL.rank(sub), NCCL.nranks(sub)
        end

        rank, nranks = @jit sync = true split_rank_nranks(comm)
        @test rank == RANK
        @test nranks == NRANKS

        rank, nranks = @jit sync = true split_rank_nranks(rcomm)
        @test rank == RANK
        @test nranks == NRANKS
    end

    # color = rank: every rank ends alone in its own communicator
    @testset "one communicator per rank" begin
        function split_rank_nranks(comm)
            sub = NCCL.split(comm, NCCL.rank(comm))
            return NCCL.rank(sub), NCCL.nranks(sub)
        end

        rank, nranks = @jit sync = true split_rank_nranks(comm)
        @test rank == 0
        @test nranks == 1

        rank, nranks = @jit sync = true split_rank_nranks(rcomm)
        @test rank == 0
        @test nranks == 1
    end

    # same color, reversed keys: the new communicator orders the ranks backwards
    @testset "reversed ranks" begin
        reversed_key(comm) = NCCL.nranks(comm) - NCCL.rank(comm) - Int32(1)

        function split_rank_nranks(comm)
            sub = NCCL.split(comm, 0, reversed_key(comm))
            return NCCL.rank(sub), NCCL.nranks(sub)
        end

        rank, nranks = @jit sync = true split_rank_nranks(comm)
        @test rank == NRANKS - RANK - 1
        @test nranks == NRANKS

        rank, nranks = @jit sync = true split_rank_nranks(rcomm)
        @test rank == NRANKS - RANK - 1
        @test nranks == NRANKS

        # root 0 of the new communicator is the last rank of `comm`
        function split_broadcast!(x, comm)
            sub = NCCL.split(comm, 0, reversed_key(comm))
            NCCL.Broadcast!(x, sub; root=0)
            return nothing
        end

        x = ConcreteRArray(fill(Float32(RANK + 1), 5))
        @jit sync = true split_broadcast!(x, comm)
        @test Array(x) == fill(Float32(NRANKS), 5)

        x = ConcreteRArray(fill(Float32(RANK + 1), 5))
        @jit sync = true split_broadcast!(x, rcomm)
        @test Array(x) == fill(Float32(NRANKS), 5)
    end
end

# the same `NCCL.Communicator` maps to the same communicator
@testset "Communicator crossing the compile boundary" begin
    cs = Reactant.to_rarray((comm, comm))
    @test cs[1] === cs[2]

    cs2 = @jit identity((comm, comm))
    @test cs[1] === cs[2]
end

# the communicator is carried into the body of a traced `while` loop
@testset "Communicator through control-flow" begin
    function repeated_allreduce!(x, comm, n)
        @trace for i in 1:n
            NCCL.Allreduce!(x, +, comm)
        end
        return nothing
    end

    # after the first iteration every rank holds the same value, so each next one multiplies
    # it by the number of ranks
    expected = fill(Float32(sum(1:NRANKS) * NRANKS^2), 5)

    rcomm = Reactant.to_rarray(comm)

    @testset "$kind" for (kind, n) in [
        ("static trip-count", 3), ("dynamic trip-count", ConcreteRNumber(3))
    ]
        x = ConcreteRArray(fill(Float32(RANK + 1), 5))
        @jit sync = true repeated_allreduce!(x, comm, n)
        @test Array(x) == expected

        x = ConcreteRArray(fill(Float32(RANK + 1), 5))
        @jit sync = true repeated_allreduce!(x, rcomm, n)
        @test Array(x) == expected
    end
end
