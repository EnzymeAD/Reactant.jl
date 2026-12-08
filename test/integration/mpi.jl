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

# abort the whole job if a rank fails on its own, avoiding hangs on CI
atexit(exitcode -> exitcode == 0 || MPI.Abort(MPI.COMM_WORLD, exitcode))

# The point-to-point tests exchange messages between ranks 0 and 1. On a host with
# a single GPU the GPU tests run with one rank (see `runtests.jl`), which has no
# peer to talk to.
const HAS_PEER_RANK = MPI.Comm_size(MPI.COMM_WORLD) >= 2
HAS_PEER_RANK || @warn "Only one MPI rank; skipping the point-to-point MPI tests"

# run tests
@testset "Comm_rank" begin
    enable_native_mpi_overlay()

    expected = MPI.Comm_rank(MPI.COMM_WORLD)
    @test expected == @jit MPI.Comm_rank(MPI.COMM_WORLD)

    if RUN_CPU_MPI_TESTS
        comm = Reactant.to_rarray(MPI.COMM_WORLD)
        @test expected == @jit MPI.Comm_rank(comm)
    end

    disable_native_mpi_overlay()
end

@testset "Comm_size" begin
    enable_native_mpi_overlay()

    expected = MPI.Comm_size(MPI.COMM_WORLD)
    @test expected == @jit MPI.Comm_size(MPI.COMM_WORLD)

    if RUN_CPU_MPI_TESTS
        comm = Reactant.to_rarray(MPI.COMM_WORLD)
        @test expected == @jit MPI.Comm_size(comm)
    end

    disable_native_mpi_overlay()
end

@testset "Allreduce" begin
    comm = MPI.COMM_WORLD
    rcomm = Reactant.to_rarray(comm)
    rank = MPI.Comm_rank(comm)

    # Operations that only work with integer/boolean types
    integer_bool_ops = Set([MPI.LAND, MPI.LOR, MPI.LXOR, MPI.BAND, MPI.BOR, MPI.BXOR])

    @testset "$opname" for (opname, op) in ALLREDUCE_OPERATIONS
        @testset "$T" for T in DATATYPES
            # Skip some invalid combinations of T and op
            # only relevant if RUN_CPU_MPI_TESTS
            if op in integer_bool_ops && !(T <: Integer || T <: Bool)
                continue
            end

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

            if RUN_CPU_MPI_TESTS
                rrecvbuf = ConcreteRArray(zeros(T, 5))
                result = @jit sync = true MPI.Allreduce!(rsendbuf, rrecvbuf, op, rcomm)
                @test Array(result) == expected
                @test Array(rrecvbuf) == expected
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

        if RUN_CPU_MPI_TESTS
            rcomm = Reactant.to_rarray(comm)
            ret = @jit MPI.Barrier(rcomm)
            @test ret === nothing
        end

        disable_native_mpi_overlay()
    end

    @testset "Consecutive Barriers" begin
        enable_native_mpi_overlay()

        comm = MPI.COMM_WORLD
        rcomm = Reactant.to_rarray(comm)
        for i in 1:3
            ret = @jit MPI.Barrier(comm)
            @test ret === nothing

            if RUN_CPU_MPI_TESTS
                ret = @jit MPI.Barrier(rcomm)
                @test ret === nothing
            end
        end

        disable_native_mpi_overlay()
    end
end

if RUN_CPU_MPI_TESTS
    HAS_PEER_RANK && @testset "Send" begin
        comm = MPI.COMM_WORLD
        rcomm = Reactant.to_rarray(comm)
        rank = MPI.Comm_rank(comm)
        tag = 43

        @testset "$T" for T in DATATYPES
            if rank == 0
                send_buf = ConcreteRArray(ones(T, 5))
                @jit sync = true MPI.Send(send_buf, 1, tag, comm)
                @jit sync = true MPI.Send(send_buf, 1, tag, rcomm)
            elseif rank == 1
                recv_buf = zeros(T, 5)
                MPI.Recv!(recv_buf, comm; source=0, tag)
                @test recv_buf == ones(T, 5)

                recv_buf = zeros(T, 5)
                MPI.Recv!(recv_buf, comm; source=0, tag)
                @test recv_buf == ones(T, 5)
            end

            MPI.Barrier(comm)
        end
    end

    HAS_PEER_RANK && @testset "Recv!" begin
        comm = MPI.COMM_WORLD
        rcomm = Reactant.to_rarray(comm)
        rank = MPI.Comm_rank(comm)
        tag = 43

        @testset "$T" for T in DATATYPES
            if rank == 0
                MPI.Send(ones(T, 5), comm; dest=1, tag)
                MPI.Send(ones(T, 5), comm; dest=1, tag)
            elseif rank == 1
                recv_buf = ConcreteRArray(zeros(T, 5))
                @jit sync = true MPI.Recv!(recv_buf, 0, tag, comm, nothing)
                @test Array(recv_buf) == ones(T, 5)

                recv_buf = ConcreteRArray(zeros(T, 5))
                @jit sync = true MPI.Recv!(recv_buf, 0, tag, rcomm, nothing)
                @test Array(recv_buf) == ones(T, 5)
            end

            MPI.Barrier(comm)
        end
    end

    # the request is completed by a separately compiled `MPI.Wait`
    HAS_PEER_RANK && @testset "Isend" begin
        comm = MPI.COMM_WORLD
        rcomm = Reactant.to_rarray(comm)
        rank = MPI.Comm_rank(comm)
        tag = 42

        @testset "$T" for T in DATATYPES
            if rank == 0
                send_buf = ConcreteRArray(ones(T, 5))
                req = @jit sync = true MPI.Isend(send_buf, 1, tag, comm)
                @jit sync = true MPI.Wait(req)

                send_buf = ConcreteRArray(ones(T, 5))
                req = @jit sync = true MPI.Isend(send_buf, 1, tag, rcomm)
                @jit sync = true MPI.Wait(req)
            elseif rank == 1
                recv_buf = zeros(T, 5)
                MPI.Recv!(recv_buf, comm; source=0, tag)
                @test recv_buf == ones(T, 5)

                recv_buf = zeros(T, 5)
                MPI.Recv!(recv_buf, comm; source=0, tag)
                @test recv_buf == ones(T, 5)
            end

            MPI.Barrier(comm)
        end
    end

    # the request is completed by a separately compiled `MPI.Wait`
    HAS_PEER_RANK && @testset "Irecv!" begin
        comm = MPI.COMM_WORLD
        rcomm = Reactant.to_rarray(comm)
        rank = MPI.Comm_rank(comm)
        tag = 42

        @testset "$T" for T in DATATYPES
            if rank == 0
                MPI.Send(ones(T, 5), comm; dest=1, tag)
                MPI.Send(ones(T, 5), comm; dest=1, tag)
            elseif rank == 1
                recv_buf = ConcreteRArray(zeros(T, 5))
                req = @jit sync = true MPI.Irecv!(recv_buf, 0, tag, comm)
                @jit sync = true MPI.Wait(req)
                @test Array(req.buffer) == ones(T, 5)

                recv_buf = ConcreteRArray(zeros(T, 5))
                req = @jit sync = true MPI.Irecv!(recv_buf, 0, tag, rcomm)
                @jit sync = true MPI.Wait(req)
                @test Array(req.buffer) == ones(T, 5)
            end

            MPI.Barrier(comm)
        end
    end

    # the requests are started by separately compiled `MPI.Isend` and `MPI.Irecv!`
    HAS_PEER_RANK && @testset "Waitall" begin
        comm = MPI.COMM_WORLD
        rcomm = Reactant.to_rarray(comm)
        rank = MPI.Comm_rank(comm)
        tag = 42

        @testset "$T" for T in DATATYPES
            if rank == 0
                send_buf = ConcreteRArray(ones(T, 5))
                recv_buf = ConcreteRArray(zeros(T, 5))
                sreq = @jit sync = true MPI.Isend(send_buf, 1, tag, comm)
                rreq = @jit sync = true MPI.Irecv!(recv_buf, 1, tag + 1, comm)
                @jit sync = true MPI.Waitall([sreq, rreq])
                @test Array(rreq.buffer) == ones(T, 5)

                send_buf = ConcreteRArray(ones(T, 5))
                recv_buf = ConcreteRArray(zeros(T, 5))
                sreq = @jit sync = true MPI.Isend(send_buf, 1, tag, rcomm)
                rreq = @jit sync = true MPI.Irecv!(recv_buf, 1, tag + 1, rcomm)
                @jit sync = true MPI.Waitall([sreq, rreq])
                @test Array(rreq.buffer) == ones(T, 5)
            elseif rank == 1
                recv_buf = zeros(T, 5)
                MPI.Recv!(recv_buf, comm; source=0, tag)
                MPI.Send(ones(T, 5), comm; dest=0, tag=tag + 1)
                @test recv_buf == ones(T, 5)

                recv_buf = zeros(T, 5)
                MPI.Recv!(recv_buf, comm; source=0, tag)
                MPI.Send(ones(T, 5), comm; dest=0, tag=tag + 1)
                @test recv_buf == ones(T, 5)
            end

            MPI.Barrier(comm)
        end
    end
end

HAS_PEER_RANK && @testset "Send / Recv!" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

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

    rcomm = Reactant.to_rarray(comm)
    @testset "$T" for T in DATATYPES
        send_buf = ConcreteRArray(ones(T, 5))
        recv_buf = ConcreteRArray(zeros(T, 5))
        tag = 43

        @jit sync = true sendrecv!(comm, rank, send_buf, recv_buf, tag)
        @test recv_buf == send_buf

        if RUN_CPU_MPI_TESTS
            recv_buf = ConcreteRArray(zeros(T, 5))
            @jit sync = true sendrecv!(rcomm, rank, send_buf, recv_buf, tag)
            @test recv_buf == send_buf
        end

        MPI.Barrier(comm)
    end
end

HAS_PEER_RANK && @testset "Isend / Irecv! / Wait" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)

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

    rcomm = Reactant.to_rarray(comm)

    @testset "$T" for T in DATATYPES
        send_buf = ConcreteRArray(ones(T, 5))
        recv_buf = ConcreteRArray(zeros(T, 5))
        tag = 42

        @jit sync = true IsendIrecvWait!(send_buf, recv_buf, rank, tag, comm)
        @test recv_buf == send_buf

        if RUN_CPU_MPI_TESTS
            recv_buf = ConcreteRArray(zeros(T, 5))
            @jit sync = true IsendIrecvWait!(send_buf, recv_buf, rank, tag, rcomm)
            @test recv_buf == send_buf
        end

        MPI.Barrier(comm)
    end
end

HAS_PEER_RANK && @testset "Isend / Irecv! / Waitall" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    tag = 42

    function IsendIrecvWaitall!(send_buf, recv_buf, comm)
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

    rcomm = Reactant.to_rarray(comm)
    @testset "$T" for T in DATATYPES
        send_buf = ConcreteRArray(ones(T, 5))
        recv_buf = ConcreteRArray(zeros(T, 5))

        @jit sync = true IsendIrecvWaitall!(send_buf, recv_buf, comm)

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

        if RUN_CPU_MPI_TESTS
            recv_buf = ConcreteRArray(zeros(T, 5))
            @jit sync = true IsendIrecvWaitall!(send_buf, recv_buf, rcomm)
            @test recv_buf == send_buf
        end

        MPI.Barrier(comm)
    end
end

@testset "Bcast!" begin
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    root = 0

    rcomm = Reactant.to_rarray(comm)
    @testset "$T" for T in DATATYPES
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

        if RUN_CPU_MPI_TESTS
            result = @jit sync = true MPI.Bcast!(ConcreteRArray(x), root, rcomm)
            @test Array(result) == expected
        end
    end
end

HAS_PEER_RANK &&
    RUN_CPU_MPI_TESTS &&
    @testset "Request crossing the compile boundary" begin
        comm = MPI.COMM_WORLD
        rank = MPI.Comm_rank(comm)
        tag = 43

        # native requests cannot be converted
        @test_throws ErrorException Reactant.to_rarray(MPI.Request())

        buf = zeros(Float32, 3)
        req = MPI.Irecv!(buf, 0, tag, MPI.COMM_SELF)
        @test_throws ErrorException Reactant.to_rarray(req)
        @test_throws ErrorException @jit identity(req)
        MPI.Send(ones(Float32, 3), 0, tag, MPI.COMM_SELF)
        MPI.Wait(req)

        # request started in one `@jit` and waited in another
        function start!(send_buf, recv_buf, comm)
            if rank == 0
                return MPI.Isend(send_buf, 1, tag, comm)
            elseif rank == 1
                return MPI.Irecv!(recv_buf, 0, tag, comm)
            end
            return nothing
        end

        # TODO `create_result` wraps the argument's buffer in a new array instead of returning the argument, so
        # donating `req.buffer` in the next `@jit` deletes `send_buf`/`recv_buf`
        send_buf = ConcreteRArray(ones(Float32, 5))
        recv_buf = ConcreteRArray(zeros(Float32, 5))

        req = @jit sync = true start!(send_buf, recv_buf, comm)
        if rank in (0, 1)
            @test_broken req.buffer === (rank == 0 ? send_buf : recv_buf)
            @jit sync = true MPI.Wait(req)
        end
        if rank == 1
            @test Array(req.buffer) == ones(Float32, 5)
            @test_broken recv_buf == send_buf
        end

        MPI.Barrier(comm)

        rcomm = Reactant.to_rarray(comm)
        send_buf = ConcreteRArray(ones(Float32, 5))
        recv_buf = ConcreteRArray(zeros(Float32, 5))

        req = @jit sync = true start!(send_buf, recv_buf, rcomm)
        if rank in (0, 1)
            @test_broken req.buffer === (rank == 0 ? send_buf : recv_buf)
            @jit sync = true MPI.Wait(req)
        end
        if rank == 1
            @test Array(req.buffer) == ones(Float32, 5)
            @test_broken recv_buf == send_buf
        end

        MPI.Barrier(comm)
    end

@testset "Comm crossing the compile boundary" begin
    comm = MPI.COMM_WORLD
    c = Reactant.to_rarray(comm)

    # the same `MPI.Comm` maps to the same `Comm`
    cs = Reactant.to_rarray((comm, comm))
    @test cs[1] === cs[2]

    r = @jit identity(c)
    @test r.orig === comm

    # compiled with `c`, called with another comm
    # TODO `create_result` embeds the trace-time `orig` instead of taking it from the argument
    c2 = Reactant.to_rarray(MPI.Comm_dup(comm))

    f = @compile identity(c)
    @test_broken f(c2).orig === c2.orig

    f = @compile identity((; a=c))
    @test_broken f((; a=c2)).a.orig === c2.orig
end

RUN_CPU_MPI_TESTS && @testset "Comm through control-flow" begin
    comm = MPI.COMM_WORLD
    c = Reactant.to_rarray(comm)

    function loop(c, n)
        @trace for i in 1:n
            MPI.Barrier(c)
        end
        return c
    end
    r = @jit loop(c, ConcreteRNumber(3))
    @test r.orig === comm

    # compiled with `c`, called with another comm
    # TODO `create_result` embeds the trace-time `orig` instead of taking it from the argument
    c2 = Reactant.to_rarray(MPI.Comm_dup(comm))

    f = @compile loop(c, ConcreteRNumber(3))
    @test_broken f(c2, ConcreteRNumber(3)).orig === c2.orig
end

# the request (and comm) crosses the `while` boundary
function IsendIrecvWhileWait!(send_buf, recv_buf, comm, n, tag, rank)
    if rank == 0
        req = MPI.Isend(send_buf, 1, tag, comm)
        @trace for i in 1:n
            MPI.Wait(req)
            send_buf .+= one(eltype(send_buf))
            req = MPI.Isend(send_buf, 1, tag, comm)
        end
        MPI.Wait(req)
    elseif rank == 1
        acc = zero(recv_buf)
        req = MPI.Irecv!(recv_buf, 0, tag, comm)
        @trace for i in 1:n
            MPI.Wait(req)
            acc .+= recv_buf
            req = MPI.Irecv!(recv_buf, 0, tag, comm)
        end
        MPI.Wait(req)
        acc .+= recv_buf
        return acc
    end
    return nothing
end

HAS_PEER_RANK &&
    RUN_CPU_MPI_TESTS &&
    @testset "Request through control-flow" begin
        @testset "$kind with $name" for (kind, n) in [
                ("static trip-count", 3), ("dynamic trip-count", ConcreteRNumber(3))
            ],
            (name, comm) in [
                ("MPI.COMM_WORLD", MPI.COMM_WORLD),
                ("Reactant Comm", Reactant.to_rarray(MPI.COMM_WORLD)),
            ]

            tag = 42
            rank = MPI.Comm_rank(MPI.COMM_WORLD)
            send_buf = ConcreteRArray(ones(Float32, 5))
            recv_buf = ConcreteRArray(zeros(Float32, 5))

            acc = @jit sync = true IsendIrecvWhileWait!(
                send_buf, recv_buf, MPI.COMM_WORLD, n, tag, rank
            )

            if rank == 0
                @test Array(send_buf) == fill(Float32(4), 5)
            elseif rank == 1
                @test Array(recv_buf) == fill(Float32(4), 5)
                @test Array(acc) == fill(Float32(1 + 2 + 3 + 4), 5)
            end

            MPI.Barrier(MPI.COMM_WORLD)
        end
    end

# Motivation: to stress the CPU backend. Ensures that ops (stablehlo.add in this case)
# that act on the received buffer aren't hoisted above mpi.waitall.
HAS_PEER_RANK && @testset "Isend / Irecv! / Waitall - chained exchanges" begin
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

    # MPI.Barrier(comm)
end

# Motivation: to stress the CPU backend. Ensures that ops (stablehlo.add in this case)
# that act on the received buffers aren't hoisted above an mpi.wait
if HAS_PEER_RANK
    if RUN_CPU_MPI_TESTS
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

            # MPI.Barrier(comm)
        end
    elseif RUN_GPU_MPI_TESTS
        # We don't support overlapping request scopes on nccl
    end
end

# Motivation: to stress the NCCL backend. Each rank posts recvs as (tag, tag + 1) 
# and posts sends as (tag + 1, tag). But NCCL drops the tags, and thus requires both sides to post recvs and sends in
# matching tag order. MPI to NCCL legalization does a stable sort by tag. This test
# stresses that canonicalization.
HAS_PEER_RANK &&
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
