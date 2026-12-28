# Tests for type handling, scalars, and number operations
using Reactant, Test, Enzyme, FileCheck
using ArrayInterface

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"

@testset "Scalars" begin
    @testset "Only Scalars" begin
        x = (3, 3.14)

        f1(x) = x[1] * x[2]

        x_ra = Reactant.to_rarray(x; track_numbers=Number)
        f2 = @compile f1(x_ra)
        @test f2(Reactant.to_rarray((5, 5.2); track_numbers=Number)) ≈ 5 * 5.2
        @test f2(Reactant.to_rarray((5, 5.2); track_numbers=Number)) isa ConcreteRNumber

        x_ra = Reactant.to_rarray(x)
        f3 = @compile f1(x_ra)
        @test f3(Reactant.to_rarray((5, 5.2))) ≈ f1(x)
        @test !(f3(Reactant.to_rarray((5, 5.2))) isa ConcreteRNumber)
        @test f3(Reactant.to_rarray((5, 5.2))) isa Number

        x_ra = Reactant.to_rarray(x; track_numbers=Int)
        f4 = @compile f1(x_ra)
        @test f4(Reactant.to_rarray((5, 5.2); track_numbers=Int)) ≈ 5 * 3.14
        @test f4(Reactant.to_rarray((5, 5.2); track_numbers=Int)) isa ConcreteRNumber
    end

    @testset "Mixed" begin
        x = (3, [3.14])

        f1(x) = x[1] * x[2]

        x_ra = Reactant.to_rarray(x; track_numbers=Number)

        f2 = @compile f1(x_ra)
        res2 = f2(Reactant.to_rarray((5, [3.14]); track_numbers=Number))
        @test @allowscalar(only(res2)) ≈ 5 * 3.14
        @test res2 isa ConcreteRArray

        x_ra = Reactant.to_rarray(x)

        f3 = @compile f1(x_ra)
        res3 = f3(Reactant.to_rarray((5, [3.14])))
        @test @allowscalar(only(res3)) ≈ only(f1(x))
        @test res3 isa ConcreteRArray
    end
end

relu(x::T) where {T<:Number} = max(T(0), x)
relu(x) = relu.(x)

@testset "type casting" begin
    x = Reactant.TestUtils.construct_test_array(Float64, 2, 10)
    x_ra = Reactant.to_rarray(x)

    @test @jit(relu(x_ra)) ≈ relu(x)
end

@testset "concrete number to julia number" begin
    x = Reactant.to_rarray(3.14; track_numbers=Number)
    @test Float32(x) isa Float32
    @test Float64(x) isa Float64
    @test_throws InexactError Int(x)

    x = Reactant.to_rarray(3; track_numbers=Number)
    @test Float32(x) isa Float32
    @test Float64(x) isa Float64
    @test Int(x) isa Int
    @test float(x) isa ConcreteRNumber{Float64}
end

@testset "concrete number with fill" begin
    x = Reactant.to_rarray(10; track_numbers=Number)
    x_ra = @jit fill(x, (10, 10))
    @test fill(x, (10, 10)) == Array(x_ra)
end

@testset "aos_to_soa" begin
    x_res = collect(reshape(1.0:4.0, 2, 1, 2))
    x_ca = Reactant.to_rarray.(x_res; track_numbers=Number)

    y_ca1 = @allowscalar ArrayInterface.aos_to_soa(x_ca)
    @test y_ca1 ≈ x_res
    @test y_ca1 isa ConcreteRArray

    y_ca2 = @jit(ArrayInterface.aos_to_soa(x_ca))
    @test y_ca2 ≈ x_res
    @test y_ca2 isa ConcreteRArray

    # An array long enough that its elements cannot be the arguments of one call.
    function scaled_elements(x)
        vals = [@allowscalar(x[i, j]) * (i + 10j) for i in axes(x, 1), j in axes(x, 2)]
        return Reactant.aos_to_soa(vals)
    end
    x_long = rand(40, 50)
    @test @jit(scaled_elements(Reactant.to_rarray(x_long))) ≈
        x_long .* [i + 10j for i in 1:40, j in 1:50]
end

@testset "ifelse" begin
    # The warning is `maxlog = 1`, so whether the process has already emitted it
    # depends on which test files the worker ran before this one. @test_logs
    # installs a fresh TestLogger with its own maxlog count, so it sees the
    # warning either way; @test_warn only reads what reaches stderr.
    @test 1.0 ==
        @test_logs (:warn, r"`ifelse` with different element-types") match_mode = :any @jit(
        ifelse(ConcreteRNumber(true), ConcreteRNumber(1.0), ConcreteRNumber(0.0f0))
    )
    @test @jit(
        ifelse(ConcreteRNumber(false), ConcreteRNumber(1.0), ConcreteRNumber(0.0f0))
    ) isa ConcreteRNumber{Float64}
    @test 0.0f0 ==
        @jit ifelse(ConcreteRNumber(false), ConcreteRNumber(1.0), ConcreteRNumber(0.0f0))
    @test @jit(
        ifelse(ConcreteRNumber(false), ConcreteRNumber(1.0f0), ConcreteRNumber(0.0f0))
    ) isa ConcreteRNumber{Float32}

    cond = ConcreteRNumber(true)
    x = ConcreteRNumber(1.0)
    @test @jit(ifelse(cond, x, 0.0)) == ConcreteRNumber(1.0)
    @test @jit(ifelse(cond, 0.0, x)) == ConcreteRNumber(0.0)
    @test @jit(ifelse(cond, 1.0, 0.0)) == ConcreteRNumber(1.0)
    @test @jit(ifelse(cond, 0.0, 1.0)) == ConcreteRNumber(0.0)
end

@testset "fill! and zero on Reactant.to_rarray" begin
    x_ra = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 3, 4))

    z = zero(x_ra)
    @test z isa ConcreteRArray
    @test size(z) == size(x_ra)
    @test all(iszero, Array(z))

    fill!(z, 1.0)
    @test all(==(1.0), Array(z))
end

@testset "typemin/typemax" begin
    fn(x) = [typemin(eltype(x)), typemax(eltype(x))]

    x_ra = Reactant.to_rarray(ones(4))
    @test @jit(fn(x_ra)) == fn(ones(4))

    x_ra = Reactant.to_rarray(ones(Int, 4))
    @test @jit(fn(x_ra)) == fn(ones(Int, 4))
end

@testset "eltype conversion inside interpreter" begin
    function test_convert(x::AbstractArray{T}, eta) where {T}
        eta = T(eta)
        return x .* eta, eta
    end

    res = @jit test_convert(
        Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 4, 2)),
        Reactant.to_rarray(3.0f0; track_numbers=Number),
    )

    @test res[1] isa ConcreteRArray{Float64,2}
    @test res[2] isa ConcreteRNumber{Float64}
end

tuple_byref(x) = (; a=(; b=x))
tuple_byref2(x) = abs2.(x), tuple_byref(x)

@testset "Tuple byref" begin
    x = Reactant.to_rarray([1.0 -2.0; -3.0 4.0])
    @test @jit(tuple_byref(x)).a.b.data === x.data

    f2 = @compile tuple_byref2(x)
    r2 = f2(x)
    @test r2[2].a.b.data === x.data
    @test r2[1] == abs2.([1.0 -2.0; -3.0 4.0])
end

@testset "Preserve Aliasing" begin
    x = Reactant.to_rarray([3])

    if x isa ConcretePJRTArray
        T = Any[nothing]

        function ip(m, T)
            @allowscalar m[1] = 2
            T[1] = m
            return m
        end

        res = @jit ip(x, T)
        @test @allowscalar res[1] == 2
        @test @allowscalar x[1] == 2
        @test @allowscalar T[1][1] == 2

        ptr_x = Base.unsafe_convert(
            Ptr{Float64}, Reactant.XLA.unsafe_buffer_pointer(x.data[1].buffer)
        )
        ptr_res = Base.unsafe_convert(
            Ptr{Float64}, Reactant.XLA.unsafe_buffer_pointer(res.data[1].buffer)
        )
        ptr_T1 = Base.unsafe_convert(
            Ptr{Float64}, Reactant.XLA.unsafe_buffer_pointer(T[1].data[1].buffer)
        )

        @test ptr_x == ptr_res == ptr_T1
    end
end

function test_aliased_numbers(ps, x)
    return map(Returns(x), ps)
end

@testset "Correct Aliasing" begin
    ps = Reactant.to_rarray((
        a=Reactant.TestUtils.construct_test_array(Float64, 4),
        b=Reactant.TestUtils.construct_test_array(Float64, 2),
        c=Reactant.TestUtils.construct_test_array(Float64, 4),
    ))
    x = ConcreteRNumber(3.14)
    res = @jit test_aliased_numbers(ps, x)

    @test res[1] === res[2] === res[3]
end

init_zeros(x) = zeros(eltype(x), 2, 3, 4)
init_zeros_0d(x) = zeros(eltype(x))
init_ones(x) = ones(eltype(x), 2, 3, 4)
init_ones_0d(x) = ones(eltype(x))
init_fill(x) = fill(eltype(x)(5), 2, 3, 4)
init_fill_0d(x) = fill(eltype(x)(5))

@testset "zeros/ones/fill" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 2)
    x_ra = Reactant.to_rarray(x)

    @test @jit(init_zeros(x_ra)) ≈ init_zeros(x)
    @test @jit(init_zeros_0d(x_ra)) ≈ init_zeros_0d(x)
    @test @jit(init_ones(x_ra)) ≈ init_ones(x)
    @test @jit(init_ones_0d(x_ra)) ≈ init_ones_0d(x)
    @test @jit(init_fill(x_ra)) ≈ init_fill(x)
    @test @jit(init_fill_0d(x_ra)) ≈ init_fill_0d(x)
end

@testset "Mismatched Thunk Error" begin
    x_ra1 = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 2))
    x_ra2 = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 2))

    fn = @compile sum(x_ra1)
    @test_throws Reactant.Compiler.MisMatchedThunkTypeError fn(x_ra2)
end

@testset "AbstractRange Unwanted Promotions" begin
    hlo1 = @code_hlo Reactant.promote_to(Reactant.TracedRArray, Base.OneTo(Int32(42)))
    @test @filecheck begin
        @check_not "42xi64"
        @check "42xi32"
        repr(hlo1)
    end

    hlo2 = @code_hlo Reactant.promote_to(Reactant.TracedRArray, Int32(34):(Int32(42)))
    @test @filecheck begin
        @check_not "9xi64"
        @check "9xi32"
        repr(hlo2)
    end

    hlo3 = @code_hlo Reactant.promote_to(
        Reactant.TracedRArray, Int16(34):Int16(3):(Int16(42))
    )
    @test @filecheck begin
        @check_not "3xi64"
        @check_not "3xi32"
        @check "3xi16"
        repr(hlo3)
    end
end

bc_apply(t::NTuple{N,T}, x) where {N,T} = sum(ntuple(n -> t[n], Val(N))) * x
function tobc(nt, x)
    nt = Ref(nt)
    return bc_apply.(nt, x)
end

@testset "Broadcast Ref" begin
    x = [2.7, 3.1]
    xr = Reactant.to_rarray(x)
    nt = map(ConcreteRNumber, (10.0, 10.0))

    res = @jit tobc(nt, x)

    @test res ≈ tobc((10.0, 10.0), x)
end

@testset "Mixed-type ifelse promotion" begin
    t = ConcreteRNumber(true)
    f = ConcreteRNumber(false)
    x = ConcreteRNumber(2.0f0)

    r1 = @jit ifelse(t, x, im)
    r2 = @jit ifelse(f, x, im)
    @test r1 isa Reactant.AbstractConcreteNumber{ComplexF32}
    @test r2 isa Reactant.AbstractConcreteNumber{ComplexF32}
    @test ComplexF32(r1) == ComplexF32(2, 0)
    @test ComplexF32(r2) == ComplexF32(0, 1)

    r3 = @jit ifelse(t, 1im, x)
    r4 = @jit ifelse(f, 1im, x)
    @test r3 isa Reactant.AbstractConcreteNumber{ComplexF32}
    @test r4 isa Reactant.AbstractConcreteNumber{ComplexF32}
    @test ComplexF32(r3) == ComplexF32(0, 1)
    @test ComplexF32(r4) == ComplexF32(2, 0)

    r5 = @jit ifelse(f, x, ComplexF16(3, -4))
    @test r5 isa Reactant.AbstractConcreteNumber{ComplexF32}
    @test ComplexF32(r5) == ComplexF32(3, -4)

    cond = [true, false, true]
    vals = Float32[1, 2, 3]
    cond_ra = Reactant.to_rarray(cond)
    vals_ra = Reactant.to_rarray(vals)
    res = @jit ifelse.(cond_ra, vals_ra, Ref(im))
    @test res isa Reactant.AbstractConcreteArray{ComplexF32,1}
    @test Array(res) == ifelse.(cond, vals, Ref(im))
end

@testset "fill! on Array{TracedRNumber} and wrappers" begin
    # Same-eltype TracedRNumber (issue #3963)
    function fill_same(t)
        v = Vector{typeof(t)}(undef, 3)
        fill!(v, zero(t))
        return v[1]
    end
    @test @jit(fill_same(ConcreteRNumber(1.0))) == ConcreteRNumber(0.0)

    # Cross-eltype TracedRNumber promotion
    function fill_diff(t)
        v = Vector{Reactant.TracedRNumber{Float64}}(undef, 3)
        fill!(v, t)
        return (v[1], v[2], v[3])
    end
    @test @jit(fill_diff(ConcreteRNumber(2))) ==
        (ConcreteRNumber(2.0), ConcreteRNumber(2.0), ConcreteRNumber(2.0))
    @test @jit(fill_diff(ConcreteRNumber(2.5f0))) ==
        (ConcreteRNumber(2.5), ConcreteRNumber(2.5), ConcreteRNumber(2.5))

    # Untraced values, 0-D, 2-D, and empty Array{TracedRNumber}
    function fill_untraced(t)
        v1 = Vector{typeof(t)}(undef, 3)
        fill!(v1, 4.0)
        v2 = Array{typeof(t),0}(undef)
        fill!(v2, t + 1.0)
        v3 = Matrix{typeof(t)}(undef, 2, 2)
        fill!(v3, t * 2.0)
        v4 = Vector{typeof(t)}(undef, 0)
        fill!(v4, t)
        return (v1[1], v2[], v3[2, 2], length(v4))
    end
    @test @jit(fill_untraced(ConcreteRNumber(3.0))) ==
        (ConcreteRNumber(4.0), ConcreteRNumber(4.0), ConcreteRNumber(6.0), 0)

    # Abstract-eltype host Arrays accept TracedRNumber
    for ET in (
        Any, Number, Reactant.TracedRNumber, Union{Nothing,Reactant.TracedRNumber{Float64}}
    )
        function fill_abs(t)
            v = Vector{ET}(undef, 3)
            fill!(v, t + 1.0)
            return (v[1], v[3])
        end
        @test @jit(fill_abs(ConcreteRNumber(2.0))) ==
            (ConcreteRNumber(3.0), ConcreteRNumber(3.0))
    end

    # Concrete host Array{Float64} intentionally throws MethodError(fill!, ...)
    function fill_concrete_fail(t)
        v = Vector{Float64}(undef, 3)
        fill!(v, t)
        return v[1]
    end
    err = try
        @jit fill_concrete_fail(ConcreteRNumber(1.0))
        nothing
    catch e
        e
    end
    @test err isa MethodError && err.f === fill!

    # Wrappers (view, PermutedDimsArray) over Array{TracedRNumber}
    function fill_view_vec(t)
        v = Vector{typeof(t)}(undef, 3)
        fill!(v, t)
        fill!(view(v, 1:2), zero(t))
        return (v[1], v[2], v[3])
    end
    @test @jit(fill_view_vec(ConcreteRNumber(5.0))) ==
        (ConcreteRNumber(0.0), ConcreteRNumber(0.0), ConcreteRNumber(5.0))

    function fill_view_vec_untraced(t)
        v = Vector{typeof(t)}(undef, 3)
        fill!(v, t)
        fill!(view(v, 1:2), 7.0)
        return (v[1], v[2], v[3])
    end
    @test @jit(fill_view_vec_untraced(ConcreteRNumber(5.0))) ==
        (ConcreteRNumber(7.0), ConcreteRNumber(7.0), ConcreteRNumber(5.0))

    function fill_perm_mat(t)
        m = Matrix{typeof(t)}(undef, 2, 2)
        p = PermutedDimsArray(m, (2, 1))
        fill!(p, t + 1.0)
        return (m[1, 2], m[2, 1])
    end
    @test @jit(fill_perm_mat(ConcreteRNumber(3.0))) ==
        (ConcreteRNumber(4.0), ConcreteRNumber(4.0))

    # No element aliasing across @trace while loops
    function fill_while_zero(t)
        v = Vector{typeof(t)}(undef, 3)
        fill!(v, zero(t))
        i = Reactant.promote_to(Reactant.TracedRNumber{Int}, 1)
        @trace while i <= 3
            v[1] = v[1] + t
            i = i + 1
        end
        return (v[1], v[2], v[3])
    end
    @test @jit(fill_while_zero(ConcreteRNumber(2.0))) ==
        (ConcreteRNumber(6.0), ConcreteRNumber(0.0), ConcreteRNumber(0.0))

    function fill_while_t(t)
        v = Vector{typeof(t)}(undef, 3)
        fill!(v, t)
        i = Reactant.promote_to(Reactant.TracedRNumber{Int}, 1)
        @trace while i <= 3
            v[1] = v[1] + t
            i = i + 1
        end
        return (v[1], v[2], v[3])
    end
    @test @jit(fill_while_t(ConcreteRNumber(2.0))) ==
        (ConcreteRNumber(8.0), ConcreteRNumber(2.0), ConcreteRNumber(2.0))

    function fill_while_untraced(t)
        v = Vector{typeof(t)}(undef, 3)
        fill!(v, 0.0)
        i = Reactant.promote_to(Reactant.TracedRNumber{Int}, 1)
        @trace while i <= 3
            v[1] = v[1] + t
            i = i + 1
        end
        return (v[1], v[2], v[3])
    end
    @test @jit(fill_while_untraced(ConcreteRNumber(2.0))) ==
        (ConcreteRNumber(6.0), ConcreteRNumber(0.0), ConcreteRNumber(0.0))

    # Reverse-mode AD through fill!(Vector{TracedRNumber}, ...)
    function fill_sum(t)
        v = Vector{typeof(t)}(undef, 3)
        fill!(v, t * t)
        return v[1] + v[2] + v[3]
    end
    grad = @jit Enzyme.gradient(Reverse, fill_sum, ConcreteRNumber(3.0))
    @test only(grad) == ConcreteRNumber(18.0)
end

@testset "RNumber and RealOrRReal in ReactantCore" begin
    @test Reactant.RNumber === Reactant.ReactantCore.RNumber
    @test Reactant.RealOrRReal === Reactant.ReactantCore.RealOrRReal
    @test RealOrRReal === Reactant.ReactantCore.RealOrRReal

    @test Float64 <: RealOrRReal
    @test Float32 <: RealOrRReal
    @test Int <: RealOrRReal
    @test Reactant.TracedRNumber{Float64} <: Reactant.RNumber{Float64}
    @test Reactant.TracedRNumber{Float64} <: RealOrRReal
    @test Reactant.TracedRNumber{Int32} <: RealOrRReal
    @test ConcretePJRTNumber{Float64,1} <: RealOrRReal
    @test ConcreteIFRTNumber{Float32} <: RealOrRReal
    @test ConcreteRNumber(1.5) isa RealOrRReal

    @test !(ComplexF64 <: RealOrRReal)
    @test !(Reactant.TracedRNumber{ComplexF64} <: RealOrRReal)
    @test !(ConcretePJRTNumber{ComplexF64,1} <: RealOrRReal)
    @test !(ConcreteRNumber(1.0 + 2.0im) isa RealOrRReal)

    @test Reactant.TracedRArray{Float64,1} <: AbstractArray{<:RealOrRReal}
    @test !(Reactant.TracedRArray{ComplexF64,1} <: AbstractArray{<:RealOrRReal})
end

all_shifts(x, counts) = map(n -> (x .<< n, x .>> n, x .>>> n), counts)

@testset "shifts of $(T)" for T in (Int8, UInt8, Int32, UInt32, Int64, UInt64)
    x = T[typemin(T), typemax(T), 1, 5, T(0) - T(5), 0x12]
    x_ra = Reactant.to_rarray(x)

    nbits = 8 * sizeof(T)
    n = (0, 1, nbits - 1, nbits, 256, -1, -nbits, typemin(Int), 0x02, true)
    @test @jit(all_shifts(x_ra, n)) == all_shifts(x, n)

    n = (
        Int8[-128, 127, -1, 0, 3, 8],
        UInt8[0, 1, 7, 8, 64, 255],
        [typemin(Int), typemax(Int), -2, 64, 300, 5],
        [true, false, true, false, true, false],
    )
    res = @jit(all_shifts(x_ra, Reactant.to_rarray(n)))
    @test res == all_shifts(x, n)
    @test all(r -> eltype(r) === T, Iterators.flatten(res))
end

@testset "shift result type" begin
    # The type of the count doesn't matter
    shift_one(n) = 1 .<< n
    n = UInt8[0, 7, 8, 40, 64]
    res = @jit(shift_one(Reactant.to_rarray(n)))
    @test res isa ConcreteRArray{Int,1}
    @test res == shift_one(n)

    shift_bool(x) = x .<< 2
    x = [true, false]
    res = @jit(shift_bool(Reactant.to_rarray(x)))
    @test res isa ConcreteRArray{Int,1}
    @test res == shift_bool(x)
end

@testset "reinterpret" begin
    bits(::Type{T}, x) where {T} = reinterpret.(T, x)
    for (T, x) in (
        (UInt32, Float32[1, -2.5, NaN32, 0]),
        (Float32, UInt32[0x3f800000, 0xc0200000]),
        (Int64, [1.0, -0.0]),
        (UInt8, Int8[-1, 127]),
        (Float16, UInt16[0x3c00, 0x8000]),
        (UInt64, ComplexF32[1 + 2im, -2.5 + 0im]),
        (ComplexF32, UInt64[0x400000003f800000, 0xc0200000]),
        (Float32, Float32[1, 2]),
    )
        res = @jit(bits(T, Reactant.to_rarray(x)))
        @test res isa ConcreteRArray{T,1}
        @test res == reinterpret.(T, x)
    end

    # `eltype` of a traced array is a traced number type
    as_other(x, y) = reinterpret.(eltype(y), x)
    x = UInt32[0x3f800000, 0xc0200000]
    y = Float32[0]
    @test @jit(as_other(Reactant.to_rarray(x), Reactant.to_rarray(y))) == as_other(x, y)

    # unpack two 4-bit values per byte
    unpack(u) = stack((u .& 0x0f, u .>> 4); dims=1)
    u = UInt8[0x12 0x34; 0xab 0xff]
    @test @jit(unpack(Reactant.to_rarray(u))) == unpack(u)

    x_ra = Reactant.to_rarray(Float32[1, 2])
    @test_throws ArgumentError @jit(bits(UInt64, x_ra))
    @test_throws ArgumentError @jit(bits(Bool, Reactant.to_rarray(UInt8[0, 1])))
    @test_throws ArgumentError @jit(bits(String, x_ra))
end
