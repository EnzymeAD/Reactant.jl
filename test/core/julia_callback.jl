using Reactant, CUDA, Test, InteractiveUtils

const RunningOnCPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cpu"
const RunningOnCUDA = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cuda"

struct _SingletonCallback end
function (::_SingletonCallback)(out, x)
    out .= x .* 3.0
    return nothing
end

struct _TypeCallableCallback end
function (::Type{_TypeCallableCallback})(out, x)
    out .= x .* 5.0
    return nothing
end

struct _LargeBitsCallback
    weights::NTuple{16,Float64}
end
function (cb::_LargeBitsCallback)(out, x)
    out .= x .+ cb.weights[1] .+ cb.weights[16]
    return nothing
end

mutable struct _MutableAdderCallback
    delta::Float64
end
function (cb::_MutableAdderCallback)(out, x)
    out .= x .+ cb.delta
    return nothing
end

const _CALLBACK_SINK_SEEN = Float32[]
_callback_sink(s) = (push!(_CALLBACK_SINK_SEEN, s); nothing)

function assert_no_cfunction_trampoline(f, output_specs, input_specs)
    ptr = Reactant.Ops._make_c_callback(f, output_specs, input_specs)
    @test ptr != C_NULL
    entry = @lock Reactant.Ops._CALLBACK_LOCK Reactant.Ops._CALLBACK_REGISTRY[UInt(ptr)]
    cfunc = entry[3]
    @test cfunc isa Base.CFunction
    @test cfunc._1 == C_NULL
    @test cfunc._2 == C_NULL
    ir = sprint(
        io -> code_llvm(
            io,
            Reactant.Ops._compile_callback_cfunction,
            (typeof(cfunc.f),);
            debuginfo=:none,
        ),
    )
    @test !occursin("trampoline", ir)
    @test Reactant.Ops._make_c_callback(f, output_specs, input_specs) == ptr
    return ptr
end

if RunningOnCPU || RunningOnCUDA
    @testset "simple element-wise add" begin
        function my_add!(out, x, y)
            out .= x .+ y
            return nothing
        end

        function traced_add(x, y)
            return Reactant.Ops.julia_callback(my_add!, ((eltype(x), size(x)),), x, y)
        end

        x = Reactant.TestUtils.construct_test_array(Float32, 4, 32)
        x_ra = Reactant.to_rarray(x)
        y = Reactant.TestUtils.construct_test_array(Float32, 4, 32) .+ 10.0f0
        y_ra = Reactant.to_rarray(y)
        result = @jit traced_add(x_ra, y_ra)
        @test Array(result) ≈ x .+ y
        assert_no_cfunction_trampoline(
            my_add!, ((Float32, (4, 32)),), ((Float32, (4, 32)), (Float32, (4, 32)))
        )
    end

    @testset "scaling" begin
        function my_scale!(out, x, alpha::Number)
            out .= alpha .* x
            return nothing
        end

        function traced_scale(x, alpha)
            return Reactant.Ops.julia_callback(my_scale!, ((eltype(x), size(x)),), x, alpha)
        end

        x = Reactant.TestUtils.construct_test_array(Float64, 3, 7)
        x_ra = Reactant.to_rarray(x)
        alpha = 3.0f0
        alpha_ra = Reactant.to_rarray(alpha; track_numbers=true)
        result = @jit traced_scale(x_ra, alpha_ra)
        @test Array(result) ≈ x .* alpha
        assert_no_cfunction_trampoline(
            my_scale!, ((Float64, (3, 7)),), ((Float64, (3, 7)), (Float32, ()))
        )
    end

    @testset "multiple outputs" begin
        function my_split!(out1, out2, x)
            out1 .= x[1:3]
            out2 .= x[4:6]
            return nothing
        end

        function traced_split(x)
            return Reactant.Ops.julia_callback(
                my_split!, ((Float32, (3,)), (Float32, (3,))), x
            )
        end

        x = Reactant.to_rarray(Float32[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        a, b = @jit traced_split(x)
        @test Array(a) ≈ Float32[1.0, 2.0, 3.0]
        @test Array(b) ≈ Float32[4.0, 5.0, 6.0]
    end

    @testset "2D matrix transpose" begin
        function my_transpose!(out, x)
            @allowscalar for i in 1:2, j in 1:3
                out[j, i] = x[i, j]
            end
            return nothing
        end

        function traced_transpose(x)
            return Reactant.Ops.julia_callback(my_transpose!, ((Float32, (3, 2)),), x)
        end

        x = Reactant.to_rarray(Float32[1 2 3; 4 5 6])
        result = @jit traced_transpose(x)
        @test Array(result) ≈ Float32[1 4; 2 5; 3 6]
    end

    @testset "no input (generator)" begin
        function my_ones!(out)
            out .= 1.0f0
            return nothing
        end

        function traced_ones()
            return Reactant.Ops.julia_callback(my_ones!, ((Float32, (4,)),))
        end

        result = @jit traced_ones()
        @test Array(result) ≈ Float32[1.0, 1.0, 1.0, 1.0]
        assert_no_cfunction_trampoline(my_ones!, ((Float32, (4,)),), ())
    end

    @testset "integer types" begin
        function my_inc!(out, x)
            out .= x .+ 1
            return nothing
        end

        function traced_inc(x)
            return Reactant.Ops.julia_callback(my_inc!, ((Int64, (3,)),), x)
        end

        x = Reactant.to_rarray(Int64[10, 20, 30])
        result = @jit traced_inc(x)
        @test Array(result) == Int64[11, 21, 31]
    end

    @testset "has_side_effect=false" begin
        function my_pure_fn!(out, x)
            out .= x .* x
            return nothing
        end

        function traced_pure(x)
            return Reactant.Ops.julia_callback(
                my_pure_fn!, ((Float32, (2,)),), x; has_side_effect=false
            )
        end

        x = Reactant.to_rarray(Float32[3.0, 4.0])
        result = @jit traced_pure(x)
        @test Array(result) ≈ Float32[9.0, 16.0]
    end

    @testset "zero outputs (side-effecting sink)" begin
        empty!(_CALLBACK_SINK_SEEN)

        function traced_sink(x)
            s = sum(x)
            Reactant.Ops.julia_callback(_callback_sink, (), s; has_side_effect=true)
            return s
        end

        x = Reactant.to_rarray(Float32[1.0, 2.0, 3.0, 4.0])
        g = @compile sync = true traced_sink(x)
        @test Float32(g(x)) ≈ 10.0f0
        @test _CALLBACK_SINK_SEEN == Float32[10.0f0]
        assert_no_cfunction_trampoline(_callback_sink, (), ((Float32, ()),))
    end

    @testset "singleton callables without cfunction trampolines (#3814)" begin
        # Non-capturing anonymous function
        anon_cb = (out, x) -> (out .= x .* 2.0; nothing)
        traced_anon(x) = Reactant.Ops.julia_callback(anon_cb, ((Float64, size(x)),), x)
        x = Reactant.to_rarray([1.0, 2.0, 3.0])
        @test Array(@jit traced_anon(x)) ≈ [2.0, 4.0, 6.0]
        assert_no_cfunction_trampoline(anon_cb, ((Float64, (3,)),), ((Float64, (3,)),))

        # Zero-field callable struct
        singleton_cb = _SingletonCallback()
        traced_singleton(x) =
            Reactant.Ops.julia_callback(singleton_cb, ((Float64, size(x)),), x)
        @test Array(@jit traced_singleton(x)) ≈ [3.0, 6.0, 9.0]
        assert_no_cfunction_trampoline(singleton_cb, ((Float64, (3,)),), ((Float64, (3,)),))

        # Small isbits closure
        make_bits_cb(alpha::Float64) = (out, x) -> (out .= alpha .* x; nothing)
        bits_cb = make_bits_cb(3.5)
        @test isbits(bits_cb) && !Base.issingletontype(typeof(bits_cb))
        traced_bits(x) = Reactant.Ops.julia_callback(bits_cb, ((Float64, size(x)),), x)
        @test Array(@jit traced_bits(x)) ≈ [3.5, 7.0, 10.5]
        assert_no_cfunction_trampoline(bits_cb, ((Float64, (3,)),), ((Float64, (3,)),))

        # Base.Fix1 with isbits argument
        scaled_add!(scale, out, x) = (out .= scale .* x; nothing)
        fix1_cb = Base.Fix1(scaled_add!, 4.0)
        traced_fix1(x) = Reactant.Ops.julia_callback(fix1_cb, ((Float64, size(x)),), x)
        @test Array(@jit traced_fix1(x)) ≈ [4.0, 8.0, 12.0]
        assert_no_cfunction_trampoline(fix1_cb, ((Float64, (3,)),), ((Float64, (3,)),))

        # Type callable
        traced_type(x) =
            Reactant.Ops.julia_callback(_TypeCallableCallback, ((Float64, size(x)),), x)
        @test Array(@jit traced_type(x)) ≈ [5.0, 10.0, 15.0]
        assert_no_cfunction_trampoline(
            _TypeCallableCallback, ((Float64, (3,)),), ((Float64, (3,)),)
        )
    end

    @testset "boxed capturing closures without cfunction trampolines (#3814)" begin
        x = Reactant.to_rarray([1.0, 2.0, 3.0])

        # Large isbits callable struct (>64 bytes)
        large_cb = _LargeBitsCallback(ntuple(Float64, 16))
        @test isbits(large_cb) && sizeof(large_cb) > 64
        traced_large(x) = Reactant.Ops.julia_callback(large_cb, ((Float64, size(x)),), x)
        @test Array(@jit traced_large(x)) ≈ [18.0, 19.0, 20.0]
        assert_no_cfunction_trampoline(large_cb, ((Float64, (3,)),), ((Float64, (3,)),))

        # Non-isbits closure capturing a Ref (survives GC across repeated executions)
        function make_counter_cb()
            cnt = Ref(0)
            return function (out)
                cnt[] += 1
                fill!(out, cnt[])
                return nothing
            end
        end
        counter_cb = make_counter_cb()
        @test !isbits(counter_cb)
        traced_counter() = Reactant.Ops.julia_callback(counter_cb, ((Int64, (1,)),))
        g_counter = @compile traced_counter()
        GC.gc()
        @test Array(g_counter()) == Int64[1]
        @test Array(g_counter()) == Int64[2]
        assert_no_cfunction_trampoline(counter_cb, ((Int64, (1,)),), ())

        # Core.Box closure (reassigned captured local)
        function make_box_cb()
            n = 0
            return function (out)
                n += 10
                fill!(out, n)
                return nothing
            end
        end
        box_cb = make_box_cb()
        @test !isbits(box_cb)
        traced_box() = Reactant.Ops.julia_callback(box_cb, ((Int64, (1,)),))
        g_box = @compile traced_box()
        GC.gc()
        @test Array(g_box()) == Int64[10]
        @test Array(g_box()) == Int64[20]
        assert_no_cfunction_trampoline(box_cb, ((Int64, (1,)),), ())

        # Distinct closures capturing equal-valued Vectors remain independent (IdDict)
        make_vec_adder(v::Vector{Float64}) = (out, x) -> (out .= x .+ v[1]; nothing)
        v1 = [10.0]
        v2 = [10.0]
        cb1 = make_vec_adder(v1)
        cb2 = make_vec_adder(v2)
        traced_v1(x) = Reactant.Ops.julia_callback(cb1, ((Float64, (3,)),), x)
        traced_v2(x) = Reactant.Ops.julia_callback(cb2, ((Float64, (3,)),), x)
        g1 = @compile traced_v1(x)
        g2 = @compile traced_v2(x)
        v1[1] = 99.0
        @test Array(g1(x)) ≈ [100.0, 101.0, 102.0]
        @test Array(g2(x)) ≈ [11.0, 12.0, 13.0]
        assert_no_cfunction_trampoline(cb1, ((Float64, (3,)),), ((Float64, (3,)),))
        assert_no_cfunction_trampoline(cb2, ((Float64, (3,)),), ((Float64, (3,)),))

        # Mutable callable struct
        mut_cb = _MutableAdderCallback(5.0)
        traced_mut(x) = Reactant.Ops.julia_callback(mut_cb, ((Float64, size(x)),), x)
        g_mut = @compile traced_mut(x)
        @test Array(g_mut(x)) ≈ [6.0, 7.0, 8.0]
        mut_cb.delta = 100.0
        @test Array(g_mut(x)) ≈ [101.0, 102.0, 103.0]
        assert_no_cfunction_trampoline(mut_cb, ((Float64, (3,)),), ((Float64, (3,)),))
    end
end
