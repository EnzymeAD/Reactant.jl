using Test
using MPI
using CUDA
using Reactant

enable_native_mpi_overlay() = Reactant.MPI_OVERLAY_NATIVE_CALLS[] = true
disable_native_mpi_overlay() = Reactant.MPI_OVERLAY_NATIVE_CALLS[] = false

const MPI_BACKEND = lowercase(ENV["REACTANT_MPI_BACKEND"])

const RUN_CPU_MPI_TESTS = MPI_BACKEND == "cpu"
RUN_CPU_MPI_TESTS && Reactant.set_default_backend("cpu")

const RUN_GPU_MPI_TESTS = MPI_BACKEND == "cuda" # rocm not currently supported
# gpu backend gets set in ReactantMPIExt.initialize! below

const ReactantMPIExt =
    RUN_GPU_MPI_TESTS ? Base.get_extension(Reactant, :ReactantMPIExt) : nothing

# Julia types which map surjectively to MPI datatypes in MPI.jl
const CPU_DATATYPES = [
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Cshort,
    Cushort,
    Cint,
    Cuint,
    Clong,
    Culong,
    Clonglong,
    Culonglong,
    Cchar,
    Cuchar,
    Cwchar_t,
    Float32,
    Float64,
    ComplexF32,
    ComplexF64,
    Bool,
]

# NCCL-backed datatypes
const GPU_DATATYPES = [Int32, UInt32, Int64, UInt64, Float32, Float64]

const DATATYPES = RUN_GPU_MPI_TESTS ? GPU_DATATYPES : CPU_DATATYPES

const CPU_ALLREDUCE_OPERATIONS = [
    ("OP_NULL", MPI.OP_NULL),
    ("BAND", MPI.BAND),
    ("BOR", MPI.BOR),
    ("BXOR", MPI.BXOR),
    ("LAND", MPI.LAND),
    ("LOR", MPI.LOR),
    ("LXOR", MPI.LXOR),
    ("MAX", MPI.MAX),
    ("MIN", MPI.MIN),
    ("PROD", MPI.PROD),
    ("REPLACE", MPI.REPLACE),
    ("SUM", MPI.SUM),
    ("NO_OP", MPI.NO_OP),
]

# NCCL-backed allreduce operations
const GPU_ALLREDUCE_OPERATIONS = [
    ("MAX", MPI.MAX), ("MIN", MPI.MIN), ("PROD", MPI.PROD), ("SUM", MPI.SUM)
]

const ALLREDUCE_OPERATIONS =
    RUN_GPU_MPI_TESTS ? GPU_ALLREDUCE_OPERATIONS : CPU_ALLREDUCE_OPERATIONS

if RUN_CPU_MPI_TESTS
    MPI.Init()

    atexit(MPI.Finalize)

elseif RUN_GPU_MPI_TESTS
    Reactant.initialize_nccl_comm!(MPI.COMM_WORLD)
    atexit(ReactantMPIExt.destroy_comm)
end

# run tests
@testset "Comm_rank" begin
    enable_native_mpi_overlay()
    comm = MPI.COMM_WORLD
    expected = MPI.Comm_rank(comm)
    @test expected == @jit MPI.Comm_rank(comm)
    disable_native_mpi_overlay()
end

@testset "Comm_size" begin
    enable_native_mpi_overlay()
    comm = MPI.COMM_WORLD
    expected = MPI.Comm_size(comm)
    @test expected == @jit MPI.Comm_size(comm)
    disable_native_mpi_overlay()
end

@testset "Allreduce" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

    # Operations that only work with integer/boolean types
    integer_bool_ops = Set([MPI.LAND, MPI.LOR, MPI.LXOR, MPI.BAND, MPI.BOR, MPI.BXOR])

    for (opname, op) in ALLREDUCE_OPERATIONS
        @testset "$opname" begin
            for T in DATATYPES
                # Skip some invalid combinations of T and op
                # only relevant if RUN_CPU_MPI_TESTS
                if op in integer_bool_ops && !(T <: Integer || T <: Bool)
                    continue
                end

                @testset "Type: $T" begin
                    # use rank-dependent values so the reduction is non-trivial
                    sendbuf = fill(T === Bool ? true : T(rank + 1), 5)

                    # try block catches any invalid combinations we missed above,
                    # depending on mpi implem
                    expected = try
                        MPI.Allreduce(sendbuf, op, comm)
                    catch
                        continue
                    end

                    rsendbuf = ConcreteRArray(sendbuf)
                    rrecvbuf = ConcreteRArray(zeros(T, 5))
                    result = @jit sync = true MPI.Allreduce!(rsendbuf, rrecvbuf, op, comm)

                    # # *debug*
                    # println("""MPI rank $(rank) datatype=$T, op=$opname
                    #            sendbuf = $(sendbuf)
                    #            result = $(Array(result))
                    #            rrecvbuf = $(Array(rrecvbuf))
                    #            expected = $(expected)""")

                    @test Array(result) == expected
                    @test Array(rrecvbuf) == expected
                end
            end
        end
    end
end

@testset "Barrier" begin
    @testset "Single Barrier" begin
        enable_native_mpi_overlay()
        comm = MPI.COMM_WORLD
        ret = @jit MPI.Barrier(comm)
        @test ret === nothing
        disable_native_mpi_overlay()
    end

    @testset "Consecutive Barriers" begin
        enable_native_mpi_overlay()
        comm = MPI.COMM_WORLD
        for i in 1:3
            ret = @jit MPI.Barrier(comm)
            @test ret === nothing
        end
        disable_native_mpi_overlay()
    end
end

@testset "Send / Recv!" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

    # # useful for isolating whether Reactant Send or Recv! is the issue
    # # ONly works on CPU
    # if RUN_CPU_MPI_TESTS
    #     @testset "MPI.jl Send / Reactant Recv!" begin
    #         send_buf = ones(5)
    #         tag = 43
    #         if rank == 0
    #             MPI.Send(send_buf, comm; dest=1, tag=tag)
    #         elseif rank == 1
    #             recv_buf = ConcreteRArray(zeros(5))
    #             source = 0
    #             @jit MPI.Recv!(recv_buf, source, tag, comm)
    #             @test recv_buf == send_buf
    #         end
    #     end
    #     @testset "Reactant Send / MPI.jl Recv!" begin
    #         send_buf = ConcreteRArray(ones(5))
    #         tag = 43
    #         if rank == 0
    #             dest = 1
    #             @jit MPI.Send(send_buf, dest, tag, comm)
    #         elseif rank == 1
    #             recv_buf = zeros(5)
    #             MPI.Recv!(recv_buf, comm; source=0, tag=tag)
    #             @test recv_buf == send_buf
    #         end
    #     end
    # end

    # @testset "Reactant Send / Recv! - compiled separately" begin
    #     for T in DATATYPES
    #         @testset "Type: $T" begin
    #             send_buf = ConcreteRArray(ones(T, 5))
    #             recv_buf = ConcreteRArray(zeros(T, 5))
    #             tag = 43
    #             if rank == 0
    #                 peer = 1
    #                 @jit MPI.Send(send_buf, peer, tag, comm)
    #                 @jit MPI.Recv!(recv_buf, peer, tag + 1, comm, nothing)
    #                 @test recv_buf == send_buf
    #             elseif rank == 1
    #                 peer = 0
    #                 @jit MPI.Recv!(recv_buf, peer, tag, comm, nothing)
    #                 @jit MPI.Send(send_buf, peer, tag + 1, comm)
    #                 @test recv_buf == send_buf
    #             end
    #         end
    #     end
    # end

    function sendrecv!(comm, rank, send_buf, recv_buf, tag)
        if rank == 0
            peer = 1
            MPI.Send(send_buf, peer, tag, comm)
            MPI.Recv!(recv_buf, peer, tag + 1, comm, nothing)
        elseif rank == 1
            peer = 0
            MPI.Recv!(recv_buf, peer, tag, comm, nothing)
            MPI.Send(send_buf, peer, tag + 1, comm)
        end
        return nothing
    end

    for T in DATATYPES
        @testset "Type: $T" begin
            send_buf = ConcreteRArray(ones(T, 5))
            recv_buf = ConcreteRArray(zeros(T, 5))
            tag = 43

            @jit sync = true sendrecv!(comm, rank, send_buf, recv_buf, tag)
            @test recv_buf == send_buf

            MPI.Barrier(comm)
        end
    end
end

@testset "Isend / Irecv! / Wait" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

    # NOTE:: currently don't allow a request to cross the compile boundary
    # Debugging tip: if this fails, can use pair Send with Irecv! + Wait, or Recv!
    # with Isend + Wait to isolate the problematic op
    function IsendIrecvWait!(send_buf, recv_buf, rank, tag, comm)
        if rank == 0
            peer = 1
            req = MPI.Isend(send_buf, peer, tag, comm)
            MPI.Wait(req)
            req = MPI.Irecv!(recv_buf, peer, tag + 1, comm)
            MPI.Wait(req)
        elseif rank == 1
            peer = 0
            req = MPI.Irecv!(recv_buf, peer, tag, comm)
            MPI.Wait(req)
            req = MPI.Isend(send_buf, peer, tag + 1, comm)
            MPI.Wait(req)
        end
        return nothing
    end

    for T in DATATYPES
        @testset "Type: $T" begin
            send_buf = ConcreteRArray(ones(T, 5))
            recv_buf = ConcreteRArray(zeros(T, 5))
            tag = 42

            @jit sync = true IsendIrecvWait!(send_buf, recv_buf, rank, tag, comm)
            @test recv_buf == send_buf

            MPI.Barrier(comm)
        end
    end
end

@testset "Isend / Irecv! / Waitall" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    tag = 42

    # NOTE: currently don't allow a request to cross the compile boundary
    function IsendIrecvWaitall!(send_buf, recv_buf)
        reqs = []

        if rank == 0
            peer = 1
            req = MPI.Isend(send_buf, peer, tag + 1, comm)
            push!(reqs, req)
            req = MPI.Irecv!(recv_buf, peer, tag - 1, comm)
            push!(reqs, req)
        elseif rank == 1
            peer = 0
            req = MPI.Isend(send_buf, peer, tag - 1, comm)
            push!(reqs, req)
            req = MPI.Irecv!(recv_buf, peer, tag + 1, comm)
            push!(reqs, req)
        end

        reqs = vcat(reqs...)
        return MPI.Waitall(reqs)
    end

    for T in DATATYPES
        @testset "Type: $T" begin
            send_buf = ConcreteRArray(ones(T, 5))
            recv_buf = ConcreteRArray(zeros(T, 5))

            @jit sync = true IsendIrecvWaitall!(send_buf, recv_buf)

            # # debug
            # if rank==0
            #     println(T)
            #     println("\ncode_hlo optimize=false:\n",
            #             @code_hlo optimize=false IsendIrecvWaitall!(send_buf, recv_buf))
            #     println("\ncode_hlo optimize=\"lower-comm-to-jit{mpi_request_width=$(Reactant.MPI_REQUEST_WIDTH[])}\":\n",
            #             @code_hlo optimize="lower-comm-to-jit{mpi_request_width=$(Reactant.MPI_REQUEST_WIDTH[])}" IsendIrecvWaitall!(send_buf, recv_buf))
            #     println("\ncode_hlo:\n",
            #             @code_hlo IsendIrecvWaitall!(send_buf, recv_buf))
            # end

            @test recv_buf == send_buf

            MPI.Barrier(comm)
        end
    end
end


# @testset "Request through control-flow" begin
#     comm = MPI.COMM_WORLD
#     rank = MPI.Comm_rank(comm)
#     tag = 42

#     # the request crosses the `while` boundary: created before the loop, waited and
#     # recreated inside the loop body, and waited after the loop
#     function IsendIrecvWhileWait!(send_buf, recv_buf)
#         if rank == 0
#             req = MPI.Isend(send_buf, 1, tag, comm)
#             @trace for i in 1:3
#                 MPI.Wait(req)
#                 req = MPI.Isend(send_buf, 1, tag, comm)
#             end
#             MPI.Wait(req)
#         elseif rank == 1
#             req = MPI.Irecv!(recv_buf, 0, tag, comm)
#             @trace for i in 1:3
#                 MPI.Wait(req)
#                 req = MPI.Irecv!(recv_buf, 0, tag, comm)
#             end
#             MPI.Wait(req)
#         end
#         return nothing
#     end

#     for T in DATATYPES
#         @testset "Type: $T" begin
#             send_buf = ConcreteRArray(ones(T, 5))
#             recv_buf = ConcreteRArray(zeros(T, 5))

#             @jit sync = true IsendIrecvWhileWait!(send_buf, recv_buf)

#             rank == 1 && @test recv_buf == send_buf

#             MPI.Barrier(comm)
#         end
#     end
# end

@testset "Bcast!" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    root = 0

    for T in DATATYPES
        @testset "Type: $T" begin
            # just the root have the real values, others have zeros
            if rank == root
                x = ones(T, 5)
            else
                x = zeros(T, 5)
            end
            # try block catches any invalid combinations we missed above, depending on
            # mpi implem
            expected = try
                MPI.Bcast!(copy(x), root, comm)
            catch
                continue
            end

            result = @jit sync = true MPI.Bcast!(ConcreteRArray(x), root, comm)
            @test Array(result) == expected
        end
    end
end


# Breaks with fuse-jit{dag=false, adjacent=true}. Turning on dag=true fixes it,
# but is only a stopgap solution in my mind - the only reason that works is bc 
# dag fusion runs before adjacent fusion. Also neither fusion pass should be relied on
# for correct code imo, or ever produce bad code, even if it's not a case we expect to hit in 
# practice.
@testset "Isend / Irecv! / Waitall - chained exchanges" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    peer = 1 - rank

    function exchange!(send_buf, recv_buf, tag)
        reqs = [MPI.Irecv!(recv_buf, peer, tag, comm), MPI.Isend(send_buf, peer, tag, comm)]
        MPI.Waitall(reqs)
        return nothing
    end

    # Each exchange sends what the previous one received, so every received buffer must be
    # read only after its Waitall
    function chained_exchanges!(x, recv1, recv2, recv3)
        exchange!(x, recv1, 42)
        exchange!(recv1 .+ 1, recv2, 43)
        exchange!(recv2 .+ 1, recv3, 44)
        return nothing
    end

    x = ConcreteRArray(fill(Float64(rank + 1), 5))
    recv1, recv2, recv3 = (ConcreteRArray(zeros(5)) for _ in 1:3)

    @jit sync = true chained_exchanges!(x, recv1, recv2, recv3)

    @test Array(recv1) == fill(peer + 1.0, 5)
    @test Array(recv2) == fill(rank + 2.0, 5)
    @test Array(recv3) == fill(peer + 3.0, 5)

    MPI.Barrier(comm)
end

# CPU backend failure:
#
# Since received buffers come out of the Irecv! (not the Wait), the reads in the second
# exchange can run before the first exchange's Waits complete.
# fuse-jit{dag=true adjacent=false} doesn't fix this - since there are other MPI calls
# between each dag-connected pair, Irecvs and Waits don't fuse.
#
# Also breaks with the NCCL backend, in two stages:
#
# 1. Compile error ("mpi.wait is not in a form supported by MPI-to-NCCL legalization").
#    The problem is overlapping request scopes, which we don't support:
#    legalize-mpi-to-nccl's FoldMpiWaitOp only folds an Isend/Irecv! + Wait pair into a
#    blocking send/recv when no other comm op sits between the request producer and its
#    Wait. Here all four requests are posted before any Wait, so every Wait has other comm
#    ops in between and none of them fold. Folding them one at a time would be wrong anyway:
#    the first Irecv! would become a blocking recv ahead of every send, and both ranks would
#    deadlock. Overlapping requests have to lower to a single nccl.group, which only
#    FoldMpiWaitallOp builds. A possible fix is to merge runs of adjacent Waits into one
#    Waitall before folding.
#
# 2. Once that's fixed, expect wrong results for the same reason as the test below: tags are
#    dropped, and NCCL pairs west1/east1 with the peer's sends by posting order, so the halos
#    come out swapped.
#
# Worth keeping both this test and the one below so the Wait and Waitall lowerings are both
# covered
@testset "Isend / Irecv! / Wait - chained two-sided exchanges" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    peer = 1 - rank

    # Post both receives, then both sends, then wait on each request separately
    function two_sided_exchange!(send_west, send_east, recv_west, recv_east, tag)
        recv_west_req = MPI.Irecv!(recv_west, peer, tag, comm)
        recv_east_req = MPI.Irecv!(recv_east, peer, tag + 1, comm)
        send_west_req = MPI.Isend(send_west, peer, tag + 1, comm)
        send_east_req = MPI.Isend(send_east, peer, tag, comm)
        MPI.Wait(recv_west_req)
        MPI.Wait(send_west_req)
        MPI.Wait(recv_east_req)
        MPI.Wait(send_east_req)
        return nothing
    end

    # The second exchange sends what the first one received
    function chained_two_sided_exchanges!(x, west1, east1, west2, east2)
        two_sided_exchange!(x, x .+ 10, west1, east1, 10)
        two_sided_exchange!(west1 .+ 1, east1 .+ 1, west2, east2, 20)
        return nothing
    end

    x = ConcreteRArray(fill(Float64(rank + 1), 5))
    west1, east1, west2, east2 = (ConcreteRArray(zeros(5)) for _ in 1:4)

    @jit sync = true chained_two_sided_exchanges!(x, west1, east1, west2, east2)

    @test Array(west1) == fill(peer + 11.0, 5)
    @test Array(east1) == fill(peer + 1.0, 5)
    @test Array(west2) == fill(rank + 2.0, 5)
    @test Array(east2) == fill(rank + 12.0, 5)

    MPI.Barrier(comm)
end

# Should break with CPU backend unless we use dag fusion (but haven't tested this).
# Breaks with the NCCL backend: legalize-mpi-to-nccl drops the tags, and NCCL matches
# point-to-point messages between the same pair of ranks by posting order alone. With 2
# ranks the west and east neighbours are the same rank (a periodic halo exchange), so
# receives posted west-then-east get paired with the peer's sends posted west-then-east,
# swapping the two halos. MPI matches by tag, so the CPU backend gets it right.
# Concretely: each rank posts recvs as (tag, tag + 1) but sends as (tag + 1, tag), so under
# NCCL recv_west gets the peer's send_west, and the two @tests below fail with recv_west
# and recv_east swapped. Unlike the Wait version above, this one compiles: the Waitall
# folds into a single nccl.group
@testset "Isend / Irecv! / Waitall - two-sided exchange with the same peer" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    peer = 1 - rank
    tag = 10

    # What I send west arrives in my peer's east halo, so send_west pairs with recv_east
    # (tag + 1) and send_east pairs with recv_west (tag)
    function two_sided_exchange!(send_west, send_east, recv_west, recv_east)
        reqs = [
            MPI.Irecv!(recv_west, peer, tag, comm),
            MPI.Irecv!(recv_east, peer, tag + 1, comm),
            MPI.Isend(send_west, peer, tag + 1, comm),
            MPI.Isend(send_east, peer, tag, comm),
        ]
        MPI.Waitall(reqs)
        return nothing
    end

    send_west = ConcreteRArray(fill(Float64(rank + 1), 5))
    send_east = ConcreteRArray(fill(Float64(rank + 11), 5))
    recv_west, recv_east = (ConcreteRArray(zeros(5)) for _ in 1:2)

    @jit sync = true two_sided_exchange!(send_west, send_east, recv_west, recv_east)

    @test Array(recv_west) == fill(peer + 11.0, 5)
    @test Array(recv_east) == fill(peer + 1.0, 5)

    MPI.Barrier(comm)
end
