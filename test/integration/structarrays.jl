using Adapt,
    CUDA,
    FillArrays,
    KernelAbstractions,
    LinearAlgebra,
    OffsetArrays,
    Reactant,
    StaticArrays,
    StructArrays,
    Test

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"
const RunningOnJuliaCPU =
    Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "julia-cpu"

@testset "StructArray to_rarray and make_tracer" begin
    x = StructArray(;
        a=rand(10, 2), b=fill("some strings", (10, 2)), c=rand(Float32, 10, 2)
    )
    x_ra = Reactant.to_rarray(x)

    # Note that the element type (the NamedTuple) contains ConcreteRNumbers even though track_numbers is not enabled.
    # This is because when the backing arrays are converted to TracedRArrays, their elements will contain TracedRNumbers.
    # In order for the element type to match the backing arrays, we need to use ConcreteRNumbers here as well:
    @test typeof(x_ra) <: (StructArray{
        <:NamedTuple{
            (:a, :b, :c),
            <:Tuple{<:ConcreteRNumber{Float64},String,<:ConcreteRNumber{Float32}},
        },
        2,
        <:NamedTuple{
            (:a, :b, :c),
            <:Tuple{<:ConcreteRArray{Float64,2},Matrix{String},<:ConcreteRArray{Float32,2}},
        },
        CartesianIndex{2},
    })

    @test typeof(
        Reactant.make_tracer(Reactant.OrderedIdDict(), x_ra, (), Reactant.ConcreteToTraced)
    ) == StructArray{
        @NamedTuple{
            a::Reactant.TracedRNumber{Float64},
            b::String,
            c::Reactant.TracedRNumber{Float32},
        },
        2,
        @NamedTuple{
            a::Reactant.TracedRArray{Float64,2},
            b::Matrix{String},
            c::Reactant.TracedRArray{Float32,2},
        },
        Int64,
    }
end

@noinline function elwise(e::NamedTuple)
    return (; c=e.b, d=sin(e.a))
end

function broadcast_elwise(x)
    return elwise.(x)
end

@testset "structarray broadcasting" begin
    x = StructVector(; a=rand(10), b=rand(Float32, 10))

    x_ra = Reactant.to_rarray(x)

    result = @jit broadcast_elwise(x_ra)

    @test typeof(result) <: StructVector{
        <:NamedTuple{
            (:c, :d),<:Tuple{<:ConcreteRNumber{Float32},<:ConcreteRNumber{Float64}}
        },
        <:NamedTuple{
            (:c, :d),<:Tuple{<:ConcreteRArray{Float32,1},<:ConcreteRArray{Float64,1}}
        },
        CartesianIndex{1},
    }
    for (component_ra, component) in
        zip(components(result), components(broadcast_elwise(x)))
        @test component_ra ≈ component
    end
end

@testset "structarray with static array broadcasting" begin
    trel(x) = tr.(x)
    s1 = StructArray{SMatrix{2,2,Float64,4}}((
        fill(1.0, 4), fill(2.0, 4), fill(3.0, 4), fill(4.0, 4)
    ))
    sr = Reactant.to_rarray(s1)
    out = @jit(trel(sr))
    @test out ≈ trel(s1)
    @test out isa ConcreteRArray
    @test @jit(sum(sr)) ≈ sum(s1)

    s2 = StructArray{SMatrix{2,2,Float64,4}}((
        fill(1.0, 4, 4), fill(2.0, 4, 4), fill(3.0, 4, 4), fill(4.0, 4, 4)
    ))
    sr = Reactant.to_rarray(s2)
    out = @jit(trel(sr))
    @test out ≈ trel(s2)
    @test out isa ConcreteRArray
    @test @jit(sum(sr)) ≈ sum(s2)
end

@testset "structarray with complex numbers" begin
    s = randn(64)

    elcom(x) = complex(x, x)
    sr = Reactant.to_rarray(s)
    out = @jit(elcom.(sr))
    @test out ≈ elcom.(s)
    @test out isa ConcreteRArray
    @test @jit(sum(sr)) ≈ sum(s)
end

struct FractionalIndex{I,J,K}
    i::I
    j::J
    k::K
end

struct PairPoint{X,Y}
    x::X
    y::Y
end

struct ConcretePairPoint
    x::Float64
    y::Int32
end

struct StructArrayHolder{S,P}
    arr::S
    pt::P
end

function _sum_pair_at(s, i)
    t = s[i]
    return t[1] + t[2]
end

function _holder_sum_at(h, i)
    p = h.arr[i]
    return p.x + p.y + h.pt.x + h.pt.y
end

_sum_concrete_pts(s) = sum(s.x) + sum(s.y)

function _sum_fi_at(s, i, j)
    el = s[i, j]
    return el.i + el.j
end

function _set_fi_at!(s, i, j)
    s[i, j] = FractionalIndex(99.0, 88.0, nothing)
    return nothing
end

function _set_pair_at!(s, i)
    s[i] = (Int16(7), Int16(8))
    return nothing
end

@testset "StructArray from ConcreteRArrays, views, Nothing columns, and concrete structs" begin
    # StructArray built from ConcreteRArrays (or ConcreteRArrayAdaptor) keeps plain primitive
    # eltypes before tracing; ConcreteToTraced must upgrade them to match TracedRArray columns.
    a = Reactant.to_rarray(Int16[1, 2, 3, 4])
    b = Reactant.to_rarray(Int16[10, 20, 30, 40])
    sa = StructArray((a, b))
    idx = Reactant.to_rarray(2; track_numbers=true)
    @test Int(@jit _sum_pair_at(sa, idx)) == 22

    # Tracing a StructArray eltype must not pollute `seen` for a sibling field of the same type.
    pts = StructArray([PairPoint(Float64(i), Float64(2i)) for i in 1:4])
    holder = StructArrayHolder(
        Adapt.adapt(Reactant.ConcreteRArrayAdaptor(), pts), PairPoint(10.0, 20.0)
    )
    @test @jit(_holder_sum_at(holder, idx)) ≈ 36.0

    # Non-parametric concrete struct eltype (fields cannot hold ConcreteRNumber/TracedRNumber)
    cpts = Reactant.to_rarray(
        StructArray([ConcretePairPoint(Float64(i), Int32(10i)) for i in 1:4])
    )
    @test cpts isa StructVector{ConcretePairPoint}
    @test @jit(_sum_concrete_pts(cpts)) ≈ 110.0

    # Heterogeneous StructArray with a singleton (`Matrix{Nothing}`) column: 2D getindex &
    # setindex! with static, mixed, and fully traced indices
    fi = StructArray([FractionalIndex(i + 0.5, j / 4, nothing) for i in 1:4, j in 1:3])
    rfi = Reactant.to_rarray(fi)
    idx_i = Reactant.to_rarray(2; track_numbers=true)
    idx_j = Reactant.to_rarray(3; track_numbers=true)
    @test @jit(_sum_fi_at(rfi, 2, 3)) ≈ 2.5 + 0.75
    @test @jit(_sum_fi_at(rfi, 2, idx_j)) ≈ 2.5 + 0.75
    @test @jit(_sum_fi_at(rfi, idx_i, 3)) ≈ 2.5 + 0.75
    @test @jit(_sum_fi_at(rfi, idx_i, idx_j)) ≈ 2.5 + 0.75

    @jit _set_fi_at!(rfi, idx_i, idx_j)
    @test Array(rfi.i)[2, 3] == 99.0
    @test Array(rfi.j)[2, 3] == 88.0

    # SubArray wrapping a StructVector (not just view(sa, ...) which yields a StructArray of views)
    cells = Reactant.to_rarray(StructArray([(Int16(i), Int16(2i)) for i in 1:6]))
    sub = SubArray(cells, (1:3,))
    @test Int(@jit _sum_pair_at(sub, idx)) == 6
    @jit _set_pair_at!(sub, idx)
    @test Array(StructArrays.components(cells)[1])[2] == Int16(7)
    @test Array(StructArrays.components(cells)[2])[2] == Int16(8)
end

@kernel function _sa_read_tuple_kernel!(out, cells)
    n = @index(Global)
    i, j = @inbounds cells[n]
    @inbounds out[n] = i + 10 * j
end

@kernel function _sa_read_const_tuple_kernel!(out, @Const(cells))
    n = @index(Global)
    i, j = @inbounds cells[n]
    @inbounds out[n] = i + 10 * j
end

@kernel function _sa_shift_fi_kernel!(shifted, fi_arr, cells)
    i, j = @index(Global, NTuple)
    δi, δj = @inbounds cells[i]
    fi = @inbounds fi_arr[i, j]
    @inbounds shifted[i, j] = FractionalIndex(fi.i + δi, fi.j + δj, fi.k)
end

@kernel function _sa_read_fi_kernel!(out, @Const(fi_arr))
    i, j = @index(Global, NTuple)
    fi = @inbounds fi_arr[i, j]
    @inbounds out[i, j] = fi.i + fi.j + (fi.k === nothing ? 1.0 : 0.0)
end

@kernel function _sa_namedtuple_kernel!(out, inp)
    i = @index(Global)
    el = @inbounds inp[i]
    @inbounds out[i] = (; a=el.a + 1.0, b=el.b * Int32(2))
end

@kernel function _sa_nested_kernel!(out, inp)
    i = @index(Global)
    p = @inbounds inp[i]
    @inbounds out[i] = p.x.x + p.x.y + p.y
end

@kernel function _sa_concrete_struct_kernel!(out, pts)
    i = @index(Global)
    p = @inbounds pts[i]
    @inbounds out[i] = p.x + p.y
end

@kernel function _sa_svec_kernel!(out, pts)
    i = @index(Global)
    v = @inbounds pts[i]
    @inbounds out[i] = v[1] + 2 * v[2]
end

@kernel function _sa_complex_kernel!(out, zs)
    i = @index(Global)
    z = @inbounds zs[i]
    @inbounds out[i] = real(z) + 10 * imag(z)
end

@kernel function _sa_offset_kernel!(out, pts)
    i = @index(Global)
    p = @inbounds pts[i - 1]
    @inbounds out[i] = p.x + p.y
end

@kernel function _sa_nothing_array_kernel!(out, narr)
    i, j = @index(Global, NTuple)
    v = narr[i, j]
    narr[i, j] = v
    @inbounds out[i, j] = v === nothing ? Int32(i + 10j) : Int32(-1)
end

function _launch_sa_kernel!(k, out, args...)
    k(get_backend(out), 4)(out, args...; ndrange=size(out))
    return nothing
end

function _launch_shift_fi!(shifted, fi_arr, cells)
    _sa_shift_fi_kernel!(get_backend(cells), 4)(
        shifted, fi_arr, cells; ndrange=size(shifted)
    )
    return nothing
end

if !RunningOnJuliaCPU
    @testset "StructArray in KernelAbstractions kernels (raise=$raise)" for raise in (
        RunningOnTPU ? (true,) : (true, false)
    )
        cells_cpu = StructArray([(Int16(i), Int16(2i)) for i in 1:6])
        expected_tuple = Int32[i + 20i for i in 1:6]

        # Tuple StructVector, via to_rarray and ConcreteRArrayAdaptor, and @Const
        for rcells in (
            Reactant.to_rarray(cells_cpu),
            Adapt.adapt(Reactant.ConcreteRArrayAdaptor(), cells_cpu),
        )
            out = Reactant.to_rarray(zeros(Int32, 6))
            @jit raise = raise _launch_sa_kernel!(_sa_read_tuple_kernel!, out, rcells)
            @test Array(out) == expected_tuple
        end

        let rcells = Reactant.to_rarray(cells_cpu),
            out = Reactant.to_rarray(zeros(Int32, 6))

            @jit raise = raise _launch_sa_kernel!(_sa_read_const_tuple_kernel!, out, rcells)
            @test Array(out) == expected_tuple

            # Both view(sa, ...) (StructArray of views) and SubArray(sa, ...) (view of StructArray)
            for v in (view(rcells, 1:3), SubArray(rcells, (1:3,)))
                out3 = Reactant.to_rarray(zeros(Int32, 3))
                @jit raise = raise _launch_sa_kernel!(_sa_read_tuple_kernel!, out3, v)
                @test Array(out3) == expected_tuple[1:3]
            end
        end

        # StructArray with Matrix{Nothing} column (read + write) and Fill(nothing, sz) column (read)
        let cells = Reactant.to_rarray(StructArray([(Int16(i), Int16(2i)) for i in 1:4])),
            fi_cpu = [FractionalIndex(i + 0.5, j / 4, nothing) for i in 1:4, j in 1:3],
            rfi = Reactant.to_rarray(StructArray(fi_cpu)),
            rshifted = Reactant.to_rarray(StructArray(similar(fi_cpu)))

            @jit raise = raise _launch_shift_fi!(rshifted, rfi, cells)
            @test Array(rshifted.i) == [fi_cpu[i, j].i + i for i in 1:4, j in 1:3]
            @test Array(rshifted.j) == [fi_cpu[i, j].j + 2i for i in 1:4, j in 1:3]
            @test rshifted.k isa Matrix{Nothing}

            # @Const on a StructArray containing a Matrix{Nothing} column (CuSingletonArray)
            out_fi = Reactant.to_rarray(zeros(4, 3))
            @jit raise = raise _launch_sa_kernel!(_sa_read_fi_kernel!, out_fi, rfi)
            @test Array(out_fi) == [i + 0.5 + j / 4 + 1.0 for i in 1:4, j in 1:3]
        end

        let fi_fill = Reactant.to_rarray(
                StructArray{FractionalIndex{Float64,Float64,Nothing}}((
                    [i + 0.5 for i in 1:4, j in 1:3],
                    [j / 4 for i in 1:4, j in 1:3],
                    Fill(nothing, (4, 3)),
                )),
            ),
            out = Reactant.to_rarray(zeros(4, 3))

            @jit raise = raise _launch_sa_kernel!(_sa_read_fi_kernel!, out, fi_fill)
            @test Array(out) == [i + 0.5 + j / 4 + 1.0 for i in 1:4, j in 1:3]
        end

        # Direct Array{Nothing} read + write (including bounds check)
        let narr = fill(nothing, 4, 3), out = Reactant.to_rarray(zeros(Int32, 4, 3))
            @jit raise = raise _launch_sa_kernel!(_sa_nothing_array_kernel!, out, narr)
            @test Array(out) == [Int32(i + 10j) for i in 1:4, j in 1:3]
        end

        # NamedTuple, nested StructArray, ConcretePairPoint, SVector, Complex, OffsetArray columns
        let inp = Reactant.to_rarray(
                StructArray(; a=[1.0, 2.0, 3.0, 4.0], b=Int32[10, 20, 30, 40])
            ),
            out = Reactant.to_rarray(StructArray(; a=zeros(4), b=zeros(Int32, 4)))

            @jit raise = raise _launch_sa_kernel!(_sa_namedtuple_kernel!, out, inp)
            @test Array(out.a) == [2.0, 3.0, 4.0, 5.0]
            @test Array(out.b) == Int32[20, 40, 60, 80]
        end

        let inner = StructArray([PairPoint(Float64(i), Float64(2i)) for i in 1:4]),
            outer = Reactant.to_rarray(
                StructArray{PairPoint{PairPoint{Float64,Float64},Float64}}((
                    inner, Float64[10, 20, 30, 40]
                )),
            ),
            out = Reactant.to_rarray(zeros(4))

            @jit raise = raise _launch_sa_kernel!(_sa_nested_kernel!, out, outer)
            @test Array(out) == [13.0, 26.0, 39.0, 52.0]
        end

        let pts = Reactant.to_rarray(
                StructArray([ConcretePairPoint(Float64(i), Int32(10i)) for i in 1:4])
            ),
            out = Reactant.to_rarray(zeros(4))

            @jit raise = raise _launch_sa_kernel!(_sa_concrete_struct_kernel!, out, pts)
            @test Array(out) == [11.0, 22.0, 33.0, 44.0]
        end

        let pts = Reactant.to_rarray(
                StructArray{SVector{2,Float64}}((
                    Float64[1, 2, 3, 4], Float64[10, 20, 30, 40]
                )),
            ),
            out = Reactant.to_rarray(zeros(4))

            @jit raise = raise _launch_sa_kernel!(_sa_svec_kernel!, out, pts)
            @test Array(out) == [21.0, 42.0, 63.0, 84.0]
        end

        let zs = Reactant.to_rarray(
                StructArray(ComplexF64[1 + 2im, 3 + 4im, 5 + 6im, 7 + 8im])
            ),
            out = Reactant.to_rarray(zeros(4))

            @jit raise = raise _launch_sa_kernel!(_sa_complex_kernel!, out, zs)
            @test Array(out) == [21.0, 43.0, 65.0, 87.0]
        end

        let pts = Reactant.to_rarray(
                StructArray{PairPoint{Float64,Float64}}((
                    OffsetArray(Float64[1, 2, 3, 4], 0:3),
                    OffsetArray(Float64[10, 20, 30, 40], 0:3),
                )),
            ),
            out = Reactant.to_rarray(zeros(4))

            @jit raise = raise _launch_sa_kernel!(_sa_offset_kernel!, out, pts)
            @test Array(out) == [11.0, 22.0, 33.0, 44.0]
        end
    end
end
