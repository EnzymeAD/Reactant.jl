using Reactant, Test
using Reactant:
    traced_type,
    TracedRArray,
    TracedRNumber,
    ConcreteToTraced,
    ArrayToConcrete,
    NoFieldMatchError,
    TracedTypeError,
    ReactantPrimitive

struct Wrapper{A,B}
    a::A
    b::B
end

struct Descent{T}
    eta::T
end

struct RMSProp{Teta,Trho,Teps,C<:Bool}
    eta::Teta
    rho::Trho
    epsilon::Teps
    centred::C
end

struct MockScalarOrAbstractArrayUnion{
    T<:Number,V<:AbstractVecOrMat{T},S<:Union{T,AbstractVector{T}}
}
    x::V
    b::S
end

@testset "Traced Type" begin
    @test !(Vector{Union{}} <: Reactant.AnyTracedRArray)
end

mul(a, b) = a .* b

struct MyFix{N,FT,XT} <: Base.Function
    f::FT
    x::XT
end

@testset "trace_type (mode = ConcreteToTraced)" begin
    @testset "$origty" for (origty, targetty, targettynum) in [
        (Any, Any, Any),
        (Real, Real, Real),
        (Module, Module, Module),
        (DataType, DataType, DataType),
        # (Union{}, Union{}), # fails
        (Nothing, Nothing, Nothing),
        (Symbol, Symbol, Symbol),
        (Char, Char, Char),
        (AbstractString, AbstractString, AbstractString),
        (String, String, String),
        (VersionNumber, VersionNumber, VersionNumber),

        # Numeric types
        (AbstractFloat, AbstractFloat, AbstractFloat),
        (Float16, Float16, TracedRNumber{Float16}),
        (Float32, Float32, TracedRNumber{Float32}),
        (Float64, Float64, TracedRNumber{Float64}),
        (Integer, Integer, Integer),
        (Int8, Int8, TracedRNumber{Int8}),
        (Int16, Int16, TracedRNumber{Int16}),
        (Int32, Int32, TracedRNumber{Int32}),
        (Int64, Int64, TracedRNumber{Int64}),
        (UInt8, UInt8, TracedRNumber{UInt8}),
        (UInt16, UInt16, TracedRNumber{UInt16}),
        (UInt32, UInt32, TracedRNumber{UInt32}),
        (UInt64, UInt64, TracedRNumber{UInt64}),
        (Complex{Float32}, Complex{Float32}, TracedRNumber{Complex{Float32}}),
        (Complex{Float64}, Complex{Float64}, TracedRNumber{Complex{Float64}}),
        (Complex{Int8}, Complex{Int8}, TracedRNumber{Complex{Int8}}),
        (Complex{Int16}, Complex{Int16}, TracedRNumber{Complex{Int16}}),
        (Complex{Int32}, Complex{Int32}, TracedRNumber{Complex{Int32}}),
        (Complex{Int64}, Complex{Int64}, TracedRNumber{Complex{Int64}}),
        (Complex{UInt8}, Complex{UInt8}, TracedRNumber{Complex{UInt8}}),
        (Complex{UInt16}, Complex{UInt16}, TracedRNumber{Complex{UInt16}}),
        (Complex{UInt32}, Complex{UInt32}, TracedRNumber{Complex{UInt32}}),
        (Complex{UInt64}, Complex{UInt64}, TracedRNumber{Complex{UInt64}}),

        # RArray types
        (ConcreteRArray{Float64,0}, TracedRArray{Float64,0}, TracedRArray{Float64,0}),
        (ConcreteRArray{Float64,1}, TracedRArray{Float64,1}, TracedRArray{Float64,1}),
        (ConcreteRArray{Float64,2}, TracedRArray{Float64,2}, TracedRArray{Float64,2}),
        (ConcreteRArray{Float64,3}, TracedRArray{Float64,3}, TracedRArray{Float64,3}),

        # Array types
        (Array{Float64,1}, Array{Float64,1}, Array{TracedRNumber{Float64},1}),
        (
            Array{ConcreteRArray{Float64,2},1},
            Array{TracedRArray{Float64,2},1},
            Array{TracedRArray{Float64,2},1},
        ),

        # AbstractArray types
        (
            AbstractArray{Float64,1},
            AbstractArray{Float64,1},
            AbstractArray{TracedRNumber{Float64},1},
        ),
        (AbstractArray, AbstractArray, AbstractArray),
        (
            AbstractArray{Float64},
            AbstractArray{Float64},
            AbstractArray{TracedRNumber{Float64}},
        ),
        (AbstractVector, AbstractVector, AbstractVector),
        (AbstractMatrix, AbstractMatrix, AbstractMatrix),
        (AbstractVector{<:Integer}, AbstractVector{<:Integer}, AbstractVector{<:Integer}),
        (
            AbstractVector{<:Int},
            AbstractVector{<:Int},
            AbstractVector{<:TracedRNumber{Int}},
        ),

        # BitArray types
        (BitArray, BitArray, BitArray),
        (BitArray{1}, BitArray{1}, BitArray{1}),

        # Union types
        (Union{Nothing,Int}, Union{Nothing,Int}, Union{Nothing,TracedRNumber{Int}}),
        (
            Union{Nothing,ConcreteRArray{Float64,1}},
            Union{Nothing,TracedRArray{Float64,1}},
            Union{Nothing,TracedRArray{Float64,1}},
        ),

        # UnionAll types
        (Array, Array, Array),
        (Array{Float64}, Array{Float64}, Array{TracedRNumber{Float64}}),
        (Matrix, Matrix, Matrix),
        (Array{<:AbstractFloat}, Array{<:AbstractFloat}, Array{<:AbstractFloat}),
        (Array{>:Float32}, Array{>:Float32}, Array{>:Float32}),
        (ConcreteRNumber, TracedRNumber, TracedRNumber),
        (ConcreteRArray, TracedRArray, TracedRArray),
        (ConcreteRArray{Float64}, TracedRArray{Float64}, TracedRArray{Float64}),
        (
            ConcreteRArray{T,2} where {T},
            TracedRArray{T,2} where {T},
            TracedRArray{T,2} where {T},
        ),
        (
            ConcreteRArray{<:AbstractFloat},
            TracedRArray{<:AbstractFloat},
            TracedRArray{<:AbstractFloat},
        ),
        (ConcreteRArray{>:Float32}, TracedRArray{>:Float32}, TracedRArray{>:Float32}),
        (Union{Nothing,Array}, Union{Nothing,Array}, Union{Nothing,Array}),
        (
            Union{Nothing,Array{Float64}},
            Union{Nothing,Array{Float64}},
            Union{Nothing,Array{TracedRNumber{Float64}}},
        ),
        (
            Union{Nothing,ConcreteRArray},
            Union{Nothing,TracedRArray},
            Union{Nothing,TracedRArray},
        ),
        (
            Union{Nothing,ConcreteRArray{Float64}},
            Union{Nothing,TracedRArray{Float64}},
            Union{Nothing,TracedRArray{Float64}},
        ),
        (
            Union{Nothing,ConcreteRArray{T,2} where {T}},
            Union{Nothing,TracedRArray{T,2} where {T}},
            Union{Nothing,TracedRArray{T,2} where {T}},
        ),
        (
            Union{Nothing,ConcreteRArray{T,2}} where {T},
            Union{Nothing,TracedRArray{T,2}} where {T},
            Union{Nothing,TracedRArray{T,2}} where {T},
        ),

        # Ptr types
        (Ptr{Float64}, Ptr{Float64}, Ptr{TracedRNumber{Float64}}),
        (
            Ptr{ConcreteRArray{Float64,1}},
            Ptr{TracedRArray{Float64,1}},
            Ptr{TracedRArray{Float64,1}},
        ),
        (
            Core.LLVMPtr{Float64},
            Core.LLVMPtr{Float64},
            Core.LLVMPtr{TracedRNumber{Float64}},
        ),
        (
            Core.LLVMPtr{ConcreteRArray{Float64,1}},
            Core.LLVMPtr{TracedRArray{Float64,1}},
            Core.LLVMPtr{TracedRArray{Float64,1}},
        ),
        (
            Base.RefValue{Float64},
            Base.RefValue{Float64},
            Base.RefValue{TracedRNumber{Float64}},
        ),
        (
            Base.RefValue{ConcreteRArray{Float64,1}},
            Base.RefValue{TracedRArray{Float64,1}},
            Base.RefValue{TracedRArray{Float64,1}},
        ),
        (Ref{Float64}, Ref{Float64}, Ref{TracedRNumber{Float64}}),
        (
            Ref{ConcreteRArray{Float64,1}},
            Ref{TracedRArray{Float64,1}},
            Ref{TracedRArray{Float64,1}},
        ),

        # Function types
        (
            MyFix{2,typeof(mul),ConcreteRArray{Float64,1}},
            MyFix{2,typeof(mul),TracedRArray{Float64,1}},
            MyFix{2,typeof(mul),TracedRArray{Float64,1}},
        ),

        # Val types
        (Val{0}, Val{0}, Val{0}),
        (Val{0.5}, Val{0.5}, Val{0.5}),
        (Val{:x}, Val{:x}, Val{:x}),
        (
            Dict{Int,ConcreteRArray{Float64,0}},
            Dict{Int,TracedRArray{Float64,0}},
            Dict{Int,TracedRArray{Float64,0}},
        ),

        # others
        (Dict{Int}, Dict{Int}, Dict{Int}),
        (Dict, Dict, Dict),
        (
            (Dict{A,ConcreteRArray{Float64,0}} where {A}),
            (Dict{A,TracedRArray{Float64,0}} where {A}),
            (Dict{A,TracedRArray{Float64,0}} where {A}),
        ),
        (
            (
                Dict{
                    Symbol,NTuple{nsteps,SpectralVariable3D}
                } where {nsteps} where {SpectralVariable3D}
            ),
            (
                Dict{
                    Symbol,NTuple{nsteps,SpectralVariable3D}
                } where {nsteps} where {SpectralVariable3D}
            ),
            (
                Dict{
                    Symbol,NTuple{nsteps,SpectralVariable3D}
                } where {nsteps} where {SpectralVariable3D}
            ),
        ),
        (
            Base.Pairs{Symbol,Union{}},
            Base.Pairs{Symbol,Union{}},
            Base.Pairs{Symbol,Union{}},
        ),
        (
            Base.Pairs{Symbol,ConcreteRArray{Float64,1}},
            Base.Pairs{Symbol,TracedRArray{Float64,1}},
            Base.Pairs{Symbol,TracedRArray{Float64,1}},
        ),
        (
            Base.Pairs{Symbol,ConcreteRArray{Float64,1},Nothing},
            Base.Pairs{Symbol,TracedRArray{Float64,1},Nothing},
            Base.Pairs{Symbol,TracedRArray{Float64,1},Nothing},
        ),
        (
            (
                Base.Pairs{
                    Symbol,
                    ConcreteRArray{Float64,1},
                    I,
                    @NamedTuple{a::ConcreteRArray{Float64,1}}
                } where {I}
            ),
            (
                Base.Pairs{
                    Symbol,TracedRArray{Float64,1},I,@NamedTuple{a::TracedRArray{Float64,1}}
                } where {I}
            ),
            (
                Base.Pairs{
                    Symbol,TracedRArray{Float64,1},I,@NamedTuple{a::TracedRArray{Float64,1}}
                } where {I}
            ),
        ),
        (
            Base.Pairs{
                Symbol,
                DenseVector{Float64},
                Nothing,
                @NamedTuple{a::ConcreteRArray{Float64,1}, b::Vector{Float64}}
            },
            Base.Pairs{
                Symbol,
                DenseVector,
                Nothing,
                @NamedTuple{a::TracedRArray{Float64,1}, b::Vector{Float64}}
            },
            Base.Pairs{
                Symbol,
                DenseVector,
                Nothing,
                @NamedTuple{a::TracedRArray{Float64,1}, b::Vector{Float64}}
            },
        ),
        (
            NTuple{nsteps,SpectralVariable3D} where {nsteps,SpectralVariable3D},
            NTuple{nsteps,SpectralVariable3D} where {nsteps,SpectralVariable3D},
            NTuple{nsteps,SpectralVariable3D} where {nsteps,SpectralVariable3D},
        ),
        (
            Base.RefValue{A} where {A},
            Base.RefValue{A} where {A},
            Base.RefValue{A} where {A},
        ),
        (IOStream, IOStream, IOStream),
        (Wrapper{Symbol,Symbol}, Wrapper{Symbol,Symbol}, Wrapper{Symbol,Symbol}),
        (
            Wrapper{Float64,Vector{Float64}},
            Wrapper{Float64,Vector{Float64}},
            Wrapper{TracedRNumber{Float64},Vector{Float64}},
        ),
        (
            Wrapper{Float64,ConcreteRArray{Float64,1}},
            Wrapper{Float64,TracedRArray{Float64,1}},
            Wrapper{TracedRNumber{Float64},TracedRArray{Float64,1}},
        ),
        (Wrapper{Symbol}, Wrapper{Symbol}, Wrapper{Symbol}),
        (Wrapper{Float64}, Wrapper{Float64}, Wrapper{TracedRNumber{Float64}}),
        (
            Wrapper{ConcreteRArray{Float64,1}},
            Wrapper{TracedRArray{Float64,1}},
            Wrapper{TracedRArray{Float64,1}},
        ),
        (Wrapper, Wrapper, Wrapper),
    ]
        tracedty = traced_type(
            origty,
            Val(ConcreteToTraced),
            Union{},
            Sharding.NoSharding(),
            Reactant.XLA.runtime(),
        )
        @test tracedty == targetty

        tracedty2 = traced_type(
            origty,
            Val(ConcreteToTraced),
            ReactantPrimitive,
            Sharding.NoSharding(),
            Reactant.XLA.runtime(),
        )
        @test tracedty2 == targetty
    end
end

@testset "traced_type exceptions" begin
    @testset "$type" for type in [
        TracedRArray{Float64,0},
        TracedRArray{Float64,1},
        TracedRArray{Float64,2},
        TracedRArray{Float64,3},
    ]
        @test_throws Union{ErrorException,String} traced_type(
            type,
            Val(ConcreteToTraced),
            Union{},
            Sharding.NoSharding(),
            Reactant.XLA.runtime(),
        )
    end

    struct Node
        x::Vector{Float64}
        y::Union{Nothing,Node}
    end
    @test_throws NoFieldMatchError traced_type(
        Node, Val(ArrayToConcrete), Union{}, Sharding.NoSharding(), Reactant.XLA.runtime()
    )
end

@testset "length-free Vararg" begin
    deps = IdSet{TypeVar}()
    @test isnothing(Reactant.collect_tvars_in_type!(deps, Vararg{Float64}))
    @test isnothing(Reactant.collect_tvars_in_type!(deps, Vararg))
    @test isempty(deps)

    struct VarargField{T}
        xs::Tuple{Vararg{T}}
    end
    for ty in (Tuple{Vararg{Float64}}, Tuple{Int,Vararg}, VarargField{Float64})
        @test traced_type(
            ty, Val(ConcreteToTraced), Union{}, Sharding.NoSharding(), Reactant.XLA.runtime()
        ) == ty
    end

    # A bare `Vararg` has neither `T` nor `N`; inside a `Tuple` it normalizes to
    # `Vararg{Any}`, so only a direct call reaches it.
    @test Reactant.traced_type_inner(
        Vararg, Dict{Type,Type}(), ConcreteToTraced, Union{}, nothing, Reactant.XLA.runtime()
    ) === Vararg
end

@testset "apply_type_with_promotion" begin
    struct Bar{T}
        b::T
    end
    struct Foo{T,B<:Bar{T},AT<:AbstractArray{T}}
        a::AT
        b::B
    end
    @test Reactant.apply_type_with_promotion(
        Foo, [Float64, Bar{Float64}, Reactant.TracedRArray{Float64,1}]
    ) == (
        Foo{
            TracedRNumber{Float64},
            Bar{TracedRNumber{Float64}},
            Reactant.TracedRArray{Float64,1},
        },
        [true, true, false],
    )

    @test Reactant.apply_type_with_promotion(
        Foo,
        [
            ConcreteRNumber{Float64},
            Bar{ConcreteRNumber{Float64}},
            ConcreteRArray{Float64,1},
        ],
    ) == (Foo{Float64,Bar{Float64},ConcreteRArray{Float64,1}}, [true, true, false])

    # Regression: concrete subtype has more params than the abstract bound.
    # Container{NF, G<:AbstractGridLike{NF}, F<:AbstractFoo{NF}} where F's concrete
    # type Bar{NF,A} has 2 params but AbstractFoo{NF} (the bound) has only 1.
    # apply_type_with_promotion must use param.name.wrapper (Bar), not rewrapped
    # (AbstractFoo), when recursing to fix up Bar's NF — otherwise it crashes with
    # a BoundsError accessing index 2 on a 1-element SimpleVector.
    abstract type AbstractMockFoo{NF} end
    abstract type AbstractMockGrid{NF} end

    struct MockBar{NF,A} <: AbstractMockFoo{NF}
        a::A
    end
    struct MockGrid{NF,A<:AbstractVector{NF}} <: AbstractMockGrid{NF}
        z::A
    end
    struct MockContainer{NF,G<:AbstractMockGrid{NF},F<:AbstractMockFoo{NF}}
        grid::G
        foo::F
    end

    NF_traced = TracedRNumber{Float64}
    @test Reactant.apply_type_with_promotion(
        MockContainer,
        [Float64, MockGrid{NF_traced,TracedRArray{Float64,1}}, MockBar{Float64,Float64}],
    ) == (
        MockContainer{
            NF_traced,MockGrid{NF_traced,TracedRArray{Float64,1}},MockBar{NF_traced,Float64}
        },
        [true, false, true],
    )

    CN = typeof(ConcreteRNumber(1.0f0))
    CA = typeof(ConcreteRArray(Float32[1, 2, 3]))
    @test Reactant.apply_type_with_promotion(
        MockScalarOrAbstractArrayUnion, [CN, CA, CN]
    ) == (MockScalarOrAbstractArrayUnion{Float32,CA,Float32}, [true, false, true])

    @test Reactant.apply_type_with_promotion(
        MockScalarOrAbstractArrayUnion, [CN, CA, CA]
    ) == (MockScalarOrAbstractArrayUnion{Float32,CA,CA}, [true, false, false])

    @test Reactant.apply_type_with_promotion(
        MockScalarOrAbstractArrayUnion,
        [TracedRNumber{Float32}, TracedRArray{Float32,1}, TracedRNumber{Float32}],
    ) == (
        MockScalarOrAbstractArrayUnion{
            TracedRNumber{Float32},TracedRArray{Float32,1},TracedRNumber{Float32}
        },
        [false, false, false],
    )
end

@testset "specialized dispatches" begin
    @test @inferred Union{Float64,ConcreteRArray{Float64}} Reactant.to_rarray(
        1.0; track_numbers=Number
    ) isa ConcreteRNumber
    @test @inferred Reactant.to_rarray(1.0) isa Float64
    @test @inferred Reactant.to_rarray(
        Reactant.TestUtils.construct_test_array(Float64, 3)
    ) isa ConcreteRArray

    x_ra = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 3))
    @test @inferred Reactant.to_rarray(x_ra) isa ConcreteRArray

    x_ra = Reactant.to_rarray(1.0; track_numbers=Number)
    @test @inferred Reactant.to_rarray(x_ra) isa ConcreteRNumber
end

@testset "BitArray" begin
    mask = BitVector([true, true, false])
    mask_ra = Reactant.to_rarray(mask)
    @test mask_ra isa ConcreteRArray{Bool,1}
    @test Array(mask_ra) == Bool[true, true, false]

    mask2d = BitArray([true false; false true])
    mask2d_ra = Reactant.to_rarray(mask2d)
    @test mask2d_ra isa ConcreteRArray{Bool,2}
    @test Array(mask2d_ra) == Bool[true false; false true]

    struct BitVecStorage{B}
        v::B
    end

    mask_struct = BitVecStorage(mask)
    mask_struct_ra = Reactant.to_rarray(mask_struct)
    @test mask_struct_ra isa BitVecStorage{<:ConcreteRArray{Bool,1}}
    @test mask_struct_ra.v isa ConcreteRArray{Bool,1}
    @test Array(mask_struct_ra.v) == Bool[true, true, false]
end

@testset "no trace Val" begin
    st = (; a=1, training=Val(true))
    st_traced = Reactant.to_rarray(st; track_numbers=Number)
    @test st_traced.training isa Val{true}
end

@testset "to_rarray(::AbstractRule)" begin
    opt = Descent(0.1)
    opt_traced = Reactant.to_rarray(opt; track_numbers=AbstractFloat)
    @test opt_traced.eta isa ConcreteRNumber{Float64}

    opt = RMSProp(0.1, 0.9, 1e-8, true)
    opt_traced = Reactant.to_rarray(opt; track_numbers=AbstractFloat)
    @test opt_traced.eta isa ConcreteRNumber{Float64}
    @test opt_traced.rho isa ConcreteRNumber{Float64}
    @test opt_traced.epsilon isa ConcreteRNumber{Float64}
    @test opt_traced.centred isa Bool
end

@testset "to_rarray with Union-bound type parameter" begin
    x = Float32[1, 2, 3]
    f(s) = s.x .* s.b

    @testset let b = 2.0f0
        mock = MockScalarOrAbstractArrayUnion(x, b)
        mock_re = Reactant.to_rarray(mock)
        @test mock_re isa
            MockScalarOrAbstractArrayUnion{Float32,<:ConcreteRArray{Float32,1},Float32}
        @test Array(mock_re.x) == x
        @test mock_re.b === b
        @test @jit(f(mock_re)) ≈ 2 .* x
    end

    @testset let b2 = Float32[4, 5, 6]
        mock = MockScalarOrAbstractArrayUnion(x, b2)
        mock_re = Reactant.to_rarray(mock)
        @test mock_re isa MockScalarOrAbstractArrayUnion{
            Float32,<:ConcreteRArray{Float32,1},<:ConcreteRArray{Float32,1}
        }
        @test Array(mock_re.b) == b2
        @test Array(@jit(f(mock_re))) ≈ x .* b2
    end
end

# When `a` and `b` alias on loop entry and `b` is reassigned inside the loop,
# the aliasing pattern changes (a and b no longer refer to the same object after
# the body runs). `@trace` detects this dynamically and throws an error, since
# Reactant's pre-loop unaliasing would silently give wrong results.
function aliased_trace_for_array_mutate_then_reassign(ms::AbstractArray{T}) where {T}
    a = ms
    b = ms   # alias on entry

    Reactant.@trace for _ in 1:8
        a .+= one(eltype(a))   # in-place mutation of shared array
        b = b .* 2             # reassign b AFTER the mutation
    end

    return a, b
end

@testset "aliased mutate-then-reassign in @trace for throws" begin
    ms = Float64[0.01, 0.1, 0.5, 0.9]
    ms_r = Reactant.to_rarray(ms)

    @test_throws ErrorException @jit aliased_trace_for_array_mutate_then_reassign(ms_r)
end

@testset "@skip_rewrite_func" begin
    a = ConcreteRArray([1.0 2.0; 3.0 4.0])

    # TODO(#2253) we should test it with a type-unstable method
    add_skip_rewrite(x) = x + x
    Reactant.@skip_rewrite_func add_skip_rewrite

    # wrapper because `@skip_rewrite_*` doesn't work with top-functions
    f(x) = add_skip_rewrite(x)

    # warmup
    @code_hlo optimize = false f(a)

    t = @timed @code_hlo optimize = false f(a)

    # `@timed` only measures compile time from v1.11.0 onward
    @static if VERSION >= v"1.11.0"
        @test iszero(t.compile_time)
    end
end

struct KindOptions{A}
    a::A
end

# `fieldnames(::UnionAll)` unwraps its argument and calls itself on the body, a
# `DataType` with a free typevar, which Julia's method cache does not tell apart
# from the UnionAll (#3518).
reflect_fieldnames(x) = x .+ length(fieldnames(KindOptions))
reflect_fieldname(x) = x .+ length(string(fieldname(KindOptions, 1)))
reflect_nameof(x) = x .+ length(string(nameof(KindOptions)))
reflect_parentmodule(x) = x .+ length(string(parentmodule(KindOptions)))
reflect_hasfield(x) = x .+ hasfield(KindOptions, :a)

@testset "reflection on a UnionAll (#3518)" begin
    x = Reactant.to_rarray([1.0])
    @test @jit(reflect_fieldnames(x)) ≈ [2.0]
    @test @jit(reflect_fieldname(x)) ≈ [2.0]
    @test @jit(reflect_nameof(x)) ≈ [1.0 + length("KindOptions")]
    @test @jit(reflect_parentmodule(x)) ≈ [1.0 + length(string(@__MODULE__))]
    @test @jit(reflect_hasfield(x)) ≈ [2.0]
end

@testset "Base.Pairs traced_type (#3151)" begin
    nos = Sharding.NoSharding()
    rt = Reactant.XLA.runtime()
    C1 = traced_type(
        TracedRArray{Float32,1}, Val(Reactant.TracedToConcrete), Union{}, nos, rt
    )
    C2 = traced_type(
        TracedRArray{Float32,2}, Val(Reactant.TracedToConcrete), Union{}, nos, rt
    )

    T_free = Base.Pairs{Symbol,V,Nothing,@NamedTuple{a::V}} where {V}
    @test traced_type(T_free, Val(ConcreteToTraced), Union{}, nos, rt) == T_free

    T_free_mixed = Base.Pairs{
        Symbol,V,Nothing,@NamedTuple{a::V, b::ConcreteRArray{Float32,1}}
    } where {V}
    T_free_mixed_traced =
        Base.Pairs{Symbol,V,Nothing,@NamedTuple{a::V, b::TracedRArray{Float32,1}}} where {V}
    @test traced_type(T_free_mixed, Val(ConcreteToTraced), Union{}, nos, rt) ==
        T_free_mixed_traced

    T_bounded = Base.Pairs{Symbol,V,Nothing,NT} where {V,NT<:NamedTuple}
    @test traced_type(T_bounded, Val(ConcreteToTraced), Union{}, nos, rt) == T_bounded

    @test traced_type(
        Base.Pairs{Symbol,TracedRArray{Float32,1},Nothing},
        Val(Reactant.TracedToConcrete),
        Union{},
        nos,
        rt,
    ) == Base.Pairs{Symbol,C1,Nothing}

    NT_rank = NamedTuple{(:a, :b),Tuple{C1,C2}}
    @test traced_type(
        Base.Pairs{
            Symbol,
            TracedRArray{Float32},
            Nothing,
            @NamedTuple{a::TracedRArray{Float32,1}, b::TracedRArray{Float32,2}}
        },
        Val(Reactant.TracedToConcrete),
        Union{},
        nos,
        rt,
    ) == Base.Pairs{Symbol,eltype(NT_rank),Nothing,NT_rank}

    @test traced_type(
        Base.Pairs{Int,Float32,Vector{Int},Vector{Float32}},
        Val(ArrayToConcrete),
        Number,
        nos,
        rt,
    ) == Base.Pairs{
        Int,
        Float32,
        traced_type(Vector{Int}, Val(ArrayToConcrete), Number, nos, rt),
        traced_type(Vector{Float32}, Val(ArrayToConcrete), Number, nos, rt),
    }

    @test traced_type(
        Base.Pairs{Int,Float32,Nothing,Vector{Float32}},
        Val(ArrayToConcrete),
        Number,
        nos,
        rt,
    ) == Base.Pairs{
        Int,
        Float32,
        Nothing,
        traced_type(Vector{Float32}, Val(ArrayToConcrete), Number, nos, rt),
    }
end

@testset "UnionAll TracedToConcrete (#4095)" begin
    nos = Reactant.Sharding.NoSharding()
    @testset "runtime=$rt" for rt in (Val(:PJRT), Val(:IFRT))
        C = rt isa Val{:PJRT} ? Reactant.ConcretePJRTArray : Reactant.ConcreteIFRTArray
        P = rt isa Val{:PJRT} ? 1 : Nothing

        @test traced_type(
            TracedRArray{Float32}, Val(Reactant.TracedToConcrete), Union{}, nos, rt
        ) == (C{Float32,N,P} where {N})
        @test traced_type(
            TracedRArray{T,1} where {T}, Val(Reactant.TracedToConcrete), Union{}, nos, rt
        ) == (C{T,1,P} where {T})
        @test traced_type(TracedRArray, Val(Reactant.TracedToConcrete), Union{}, nos, rt) ==
            (C{T,N,P} where {T,N})
        @test traced_type(
            Union{Nothing,TracedRArray{T,2}} where {T},
            Val(Reactant.TracedToConcrete),
            Union{},
            nos,
            rt,
        ) == (Union{Nothing,C{T,2,P}} where {T})

        @test traced_type(NamedTuple, Val(Reactant.TracedToConcrete), Union{}, nos, rt) ==
            NamedTuple
        @test traced_type(
            NamedTuple{(:w, :b)}, Val(Reactant.TracedToConcrete), Union{}, nos, rt
        ) == NamedTuple{(:w, :b)}
        @test traced_type(
            NamedTuple{names,Tuple{TracedRArray{Float32,1}}} where {names},
            Val(Reactant.TracedToConcrete),
            Union{},
            nos,
            rt,
        ) == (NamedTuple{names,Tuple{C{Float32,1,P}}} where {names})

        @test traced_type(
            AbstractArray{TracedRNumber{Float32}},
            Val(Reactant.TracedToConcrete),
            Union{},
            nos,
            rt,
        ) == AbstractArray
        @test traced_type(
            AbstractArray{TracedRNumber{Float32},1},
            Val(Reactant.TracedToConcrete),
            Union{},
            nos,
            rt,
        ) == AbstractVector
    end
end

@testset "ReshapedArray and SubArray tracing with track_numbers (#4108)" begin
    nos = Reactant.Sharding.NoSharding()
    MI1 = Tuple{Base.MultiplicativeInverses.SignedMultiplicativeInverse{Int}}

    @testset "runtime=$rt" for rt in (Val(:PJRT), Val(:IFRT))
        C = rt isa Val{:PJRT} ? Reactant.ConcretePJRTArray : Reactant.ConcreteIFRTArray
        P = rt isa Val{:PJRT} ? 1 : Nothing

        R_traced = Base.ReshapedArray{
            TracedRNumber{Float32},1,TracedRArray{Float32,2},Tuple{}
        }
        R_traced_mi = Base.ReshapedArray{
            TracedRNumber{Float32},1,TracedRArray{Float32,2},MI1
        }
        R_conc = Base.ReshapedArray{Float32,1,C{Float32,2,P},Tuple{}}
        R_conc_mi = Base.ReshapedArray{Float32,1,C{Float32,2,P},MI1}

        @test traced_type(R_traced, Val(Reactant.NoStopTracedTrack), Number, nos, rt) ==
            R_traced
        @test traced_type(R_traced_mi, Val(Reactant.NoStopTracedTrack), Number, nos, rt) ==
            R_traced_mi
        @test traced_type(R_traced, Val(Reactant.TracedToConcrete), Union{}, nos, rt) ==
            R_conc
        @test traced_type(R_traced_mi, Val(Reactant.TracedToConcrete), Union{}, nos, rt) ==
            R_conc_mi
        @test traced_type(R_conc, Val(ConcreteToTraced), Union{}, nos, rt) == R_traced
        @test traced_type(R_conc_mi, Val(ConcreteToTraced), Union{}, nos, rt) == R_traced_mi
        @test traced_type(
            Base.ReshapedArray{Float32,1,Matrix{Float32},MI1},
            Val(ArrayToConcrete),
            Number,
            nos,
            rt,
        ) == R_conc_mi

        @test traced_type(
            Base.ReshapedArray, Val(Reactant.NoStopTracedTrack), Number, nos, rt
        ) == Base.ReshapedArray
        @test traced_type(
            Base.ReshapedArray{TracedRNumber{Float32},1,TracedRArray{Float32,2}},
            Val(Reactant.TracedToConcrete),
            Union{},
            nos,
            rt,
        ) == Base.ReshapedArray{Float32,1,C{Float32,2,P}}
        @test traced_type(
            Base.ReshapedArray{TracedRNumber{Float32},1},
            Val(Reactant.TracedToConcrete),
            Union{},
            nos,
            rt,
        ) == (Base.ReshapedArray{S,1} where {S})

        I_slice = Tuple{Base.Slice{Base.OneTo{Int}},Int}
        I_arr = Tuple{Vector{Int},Base.Slice{Base.OneTo{Int}}}
        I_arr_c = Tuple{C{Int,1,P},Base.Slice{Base.OneTo{Int}}}
        I_arr_t = Tuple{TracedRArray{Int,1},Base.Slice{Base.OneTo{Int}}}

        S_traced = SubArray{TracedRNumber{Float32},1,TracedRArray{Float32,2},I_slice,true}
        S_conc = SubArray{Float32,1,C{Float32,2,P},I_slice,true}

        @test traced_type(S_traced, Val(Reactant.NoStopTracedTrack), Number, nos, rt) ==
            S_traced
        @test traced_type(S_traced, Val(Reactant.TracedToConcrete), Union{}, nos, rt) ==
            S_conc
        @test traced_type(S_conc, Val(ConcreteToTraced), Union{}, nos, rt) == S_traced
        @test traced_type(
            SubArray{Float32,2,Matrix{Float32},I_arr,false},
            Val(ArrayToConcrete),
            Number,
            nos,
            rt,
        ) == SubArray{Float32,2,C{Float32,2,P},I_arr_c,false}
        @test traced_type(
            SubArray{Float32,2,C{Float32,2,P},I_arr_c,false},
            Val(ConcreteToTraced),
            Union{},
            nos,
            rt,
        ) == SubArray{TracedRNumber{Float32},2,TracedRArray{Float32,2},I_arr_t,false}

        @test traced_type(SubArray, Val(Reactant.NoStopTracedTrack), Number, nos, rt) ==
            SubArray
        @test traced_type(
            SubArray{TracedRNumber{Float32},1},
            Val(Reactant.TracedToConcrete),
            Union{},
            nos,
            rt,
        ) == (SubArray{S,1} where {S})
    end

    x = Float32[1 2 3; 4 5 6]
    rx = Reactant.to_rarray(x)

    r1 = Reactant.to_rarray(reshape(rx, 6); track_numbers=true)
    @test r1 isa Base.ReshapedArray{Float32,1}
    @test Array(r1) == vec(x)

    r2 = Reactant.to_rarray(reshape(view(x, 1:2, 1:2), 4); track_numbers=true)
    @test r2 isa Base.ReshapedArray{Float32,1}
    @test Array(r2) == vec(x[1:2, 1:2])

    v1 = Reactant.to_rarray(view(x, :, 1); track_numbers=true)
    @test v1 isa SubArray{Float32,1}
    @test Array(v1) == x[:, 1]

    v2 = Reactant.to_rarray(view(x, 1:2, 1); track_numbers=true)
    @test v2 isa SubArray{Float32,1}
    @test Array(v2) == x[1:2, 1]

    v3 = Reactant.to_rarray(view(x, [2, 1], :); track_numbers=true)
    @test v3 isa SubArray{Float32,2}
    @test parent(v3) isa Reactant.ConcreteRArray{Float32,2}
    @test v3.indices[1] isa Reactant.ConcreteRArray{Int,1}
end
