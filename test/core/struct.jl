using Reactant, Test, Adapt

# from bsc-quantic/Tenet.jl
struct MockTensor{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    data::A
    inds::Vector{Symbol}
end

MockTensor(data::A, inds) where {T,N,A<:AbstractArray{T,N}} = MockTensor{T,N,A}(data, inds)
Base.parent(t::MockTensor) = t.data
Base.size(t::MockTensor) = size(parent(t))

Adapt.parent_type(::Type{MockTensor{T,N,A}}) where {T,N,A} = A

Base.cos(x::MockTensor) = MockTensor(cos.(parent(x)), x.inds)
bcast_cos(x::MockTensor) = cos(x)

mutable struct MutableMockTensor{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    data::A
    inds::Vector{Symbol}
end

Base.@nospecializeinfer function Reactant.traced_type_inner(
    @nospecialize(A::Type{<:MockTensor}),
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    T2 = Reactant.traced_type_inner(
        A.parameters[3], seen, mode, track_numbers, ndevices, runtime
    )
    MT = MockTensor{eltype(T2),ndims(A),T2}
    return MT
end

function MutableMockTensor(data::A, inds) where {T,N,A<:AbstractArray{T,N}}
    return MutableMockTensor{T,N,A}(data, inds)
end

Base.parent(t::MutableMockTensor) = t.data
Base.size(t::MutableMockTensor) = size(parent(t))

Adapt.parent_type(::Type{MutableMockTensor{T,N,A}}) where {T,N,A} = A

Base.cos(x::MutableMockTensor) = MutableMockTensor(cos.(parent(x)), x.inds)

bcast_cos(x) = cos.(x)
bcast_cos(x::MutableMockTensor) = cos(x)

# modified from JuliaCollections/DataStructures.jl
# NOTE original uses abstract type instead of union, which is not supported
mutable struct MockLinkedList{T}
    head::T
    tail::Union{MockLinkedList{T},Nothing}
end

function list(x::T...) where {T}
    l = nothing
    for i in Iterators.reverse(eachindex(x))
        l = MockLinkedList{T}(x[i], l)
    end
    return l
end

function Base.sum(x::MockLinkedList{T}) where {T}
    if isnothing(x.tail)
        return sum(x.head)
    else
        return sum(x.head) + sum(x.tail)
    end
end

@testset "Struct" begin
    @testset "MockTensor" begin
        @testset "immutable" begin
            x = MockTensor(Reactant.TestUtils.construct_test_array(Float64, 4, 4), [:i, :j])
            x2 = MockTensor(Reactant.to_rarray(parent(x)), x.inds)

            y = @jit(bcast_cos(x2))

            @test y isa MockTensor{Float64,2,<:ConcreteRArray{Float64,2}}
            @test size(y) == (4, 4)
            @test isapprox(parent(y), bcast_cos(parent(x)))
            @test x.inds == [:i, :j]
        end

        @testset "mutable" begin
            x = MutableMockTensor(
                Reactant.TestUtils.construct_test_array(Float64, 4, 4), [:i, :j]
            )
            x2 = MutableMockTensor(Reactant.to_rarray(parent(x)), x.inds)

            y = @jit(bcast_cos(x2))

            @test y isa MutableMockTensor{Float64,2,<:ConcreteRArray{Float64,2}}
            @test size(y) == (4, 4)
            @test isapprox(parent(y), bcast_cos(parent(x)))
            @test x.inds == [:i, :j]
        end
    end

    @testset "MockLinkedList" begin
        x = [Reactant.TestUtils.construct_test_array(Float64, 2, 2) for _ in 1:2]
        x2 = list(x...)
        x3 = Reactant.to_rarray(x2)

        # TODO(#2253) this should be able to run without problems, but crashes
        @test_broken isapprox(@jit(identity(x3)), x3)

        @test isapprox(@allowscalar(sum(x3)), only(@jit(sum(x3))))
    end

    # Regression: concrete subtype (Bar{NF,A}) has more type params than the abstract
    # bound used in the container (AbstractFoo{NF} has 1, Bar has 2).  Previously this
    # caused a BoundsError inside apply_type_with_promotion when it tried to recurse
    # using the abstract bound as the wrapper instead of Bar's own wrapper.
    @testset "abstract bound fewer params than concrete subtype" begin
        abstract type AbstractBar{NF} end
        abstract type AbstractBaz{NF} end

        struct Bar{NF,A} <: AbstractBar{NF}
            a::A
        end
        struct Baz{NF,A<:AbstractVector{NF}} <: AbstractBaz{NF}
            z::A
        end
        struct Container{NF,G<:AbstractBaz{NF},F<:AbstractBar{NF}}
            grid::G
            foo::F
        end

        f_container(c) = sum(c.grid.z) + c.foo.a

        z = Float32[1, 2, 3, 4]
        zr = Reactant.to_rarray(z)
        cr = Container{Float32,Baz{Float32,typeof(zr)},Bar{Float32,Float32}}(
            Baz{Float32,typeof(zr)}(zr), Bar{Float32,Float32}(1.0f0)
        )

        result = @jit f_container(cr)
        @test @allowscalar(result) ≈ sum(z) + 1.0f0
    end

    @testset "Base.Pairs (#3151)" begin
        struct Carrier3151{K,X}
            kwargs::K
            x::X
        end
        carrier_empty_pairs(x) = Carrier3151(pairs(NamedTuple()), x .* 2)
        carrier_nonempty_pairs(x) = Carrier3151(pairs((; a=x .+ 1, b=3)), x .* 2)
        carrier_homog_pairs(x) = Carrier3151(pairs((; a=x .+ 1, b=x .* 3)), x)
        inner_kwargs(x; kwargs...) = (x .* 2, kwargs)
        outer_kwargs(x, y) = inner_kwargs(x; k1=x .+ 1, k2=y .+ 1)

        x = Float32[1, 2, 3, 4]
        y = Float32[1 2; 3 4]
        z = Float64[1, 2, 3, 4]
        xr = Reactant.to_rarray(x)
        yr = Reactant.to_rarray(y)
        zr = Reactant.to_rarray(z)

        res1 = @jit carrier_empty_pairs(xr)
        @test isempty(res1.kwargs)
        @test res1.kwargs isa Base.Pairs{Symbol,Union{}}
        @test Array(res1.x) ≈ x .* 2

        res2 = @jit carrier_nonempty_pairs(xr)
        @test res2.kwargs isa Base.Pairs{Symbol,Any}
        @test Array(res2.kwargs[:a]) ≈ x .+ 1
        @test res2.kwargs[:b] == 3
        @test Array(res2.x) ≈ x .* 2

        res3 = @jit carrier_homog_pairs(xr)
        @test valtype(res3.kwargs) <: ConcreteRArray{Float32,1}
        @test Array(res3.kwargs[:a]) ≈ x .+ 1
        @test Array(res3.kwargs[:b]) ≈ x .* 3

        # Heterogeneous-rank, heterogeneous-eltype, and traced + Vector pairs
        res_rank = @jit(((a, b) -> pairs((; a=a .+ 1, b=b .+ 1)))(xr, yr))
        @test valtype(res_rank) == typejoin(typeof(xr), typeof(yr))
        @test Array(res_rank[:a]) ≈ x .+ 1
        @test Array(res_rank[:b]) ≈ y .+ 1

        res_eltype = @jit(((a, b) -> pairs((; a=a .+ 1, b=b .+ 1)))(xr, zr))
        @test valtype(res_eltype) == typejoin(typeof(xr), typeof(zr))
        @test Array(res_eltype[:a]) ≈ x .+ 1
        @test Array(res_eltype[:b]) ≈ z .+ 1

        plain = Float32[5, 6]
        res_mixed = @jit((a -> pairs((; a=a .+ 1, b=plain)))(xr))
        @test valtype(res_mixed) == DenseVector{Float32}
        @test Array(res_mixed[:a]) ≈ x .+ 1
        @test res_mixed[:b] == plain

        # Splatted kwargs, array-backed, and tuple-backed pairs
        kw_x, kw_p = @jit outer_kwargs(xr, yr)
        @test Array(kw_x) ≈ x .* 2
        @test Array(kw_p[:k1]) ≈ x .+ 1
        @test Array(kw_p[:k2]) ≈ y .+ 1

        res_arr = @jit((a -> pairs(a .+ 1))(xr))
        @test res_arr isa Base.Pairs{Int,Float32}
        @test Array(values(res_arr)) ≈ x .+ 1

        res_tup = @jit(((a, b) -> pairs((a .+ 1, b .+ 1)))(xr, yr))
        @test res_tup isa Base.Pairs{Int}
        @test Array(res_tup[1]) ≈ x .+ 1
        @test Array(res_tup[2]) ≈ y .+ 1

        # Explicit wide V and abstract A field type
        res_wide = @jit((a -> Base.Pairs{Symbol,Any}((; a=a .+ 1), (:a,)))(xr))
        @test res_wide isa Base.Pairs{Symbol,Any}
        @test Array(res_wide[:a]) ≈ x .+ 1

        res_abs = @jit(
            (
                a -> Base.Pairs{Symbol,Any,Tuple{Symbol},NamedTuple{(:a,),Tuple{Any}}}(
                    NamedTuple{(:a,),Tuple{Any}}((a .+ 1,)), (:a,)
                )
            )(
                xr
            )
        )
        @test res_abs isa Base.Pairs{Symbol,Any,Tuple{Symbol},NamedTuple{(:a,),Tuple{Any}}}
        @test Array(res_abs[:a]) ≈ x .+ 1

        # Input, round-trip, in-place mutation, and to_rarray with track_numbers
        pin = pairs((; a=xr, b=3))
        pout = @jit identity(pin)
        @test Array(pout[:a]) ≈ x
        @test pout[:b] == 3
        @test Array(@jit((p -> p[:a] .+ p[:b])(pin))) ≈ x .+ 3

        xm = Reactant.to_rarray(copy(x))
        @jit((p -> (p[:a] .+= 1; nothing))(pairs((; a=xm))))
        @test Array(xm) ≈ x .+ 1

        p_idx = Reactant.to_rarray(Base.Pairs(Float32[1, 2], [1, 2]); track_numbers=true)
        @test keytype(p_idx) === Int
        @test valtype(p_idx) === Float32
        p_tn = Reactant.to_rarray(pairs((; a=1.0f0, b=2)); track_numbers=Float32)
        @test p_tn isa Base.Pairs{Symbol,Number}
        @test p_tn[:a] isa Reactant.AbstractConcreteNumber{Float32}
        @test p_tn[:b] === 2
    end
end
