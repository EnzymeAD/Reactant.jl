using Reactant, CUDA, Test, InteractiveUtils

const RunningOnCPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cpu"
const RunningOnCUDA = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "cuda"

struct _SingletonCallback end
function (::_SingletonCallback)(out, x)
    out .= x .* 3.0
    return nothing
end

struct _TypeCallback end
function (::Type{_TypeCallback})(out, x)
    out .= x .* 4.0
    return nothing
end

mutable struct _MutableCallback
    scale::Float64
end
function (m::_MutableCallback)(out, x)
    out .= x .* m.scale
    return nothing
end

const _CALLBACK_SINK_SEEN = Float32[]
_callback_sink(s) = (push!(_CALLBACK_SINK_SEEN, s); nothing)

function assert_no_cfunction_trampoline(
    f, output_specs, input_specs, backend::Val=RunningOnCUDA ? Val(:cuda) : Val(:cpu)
)
    spec_type = Reactant.Ops._callback_spec_type(f, output_specs, input_specs)
    ptr = Reactant.Ops._make_c_callback(spec_type, backend)
    @test ptr != C_NULL
    cfunc = @lock Reactant.Ops._CALLBACK_LOCK Reactant.Ops._CALLBACK_REGISTRY[UInt(ptr)]
    @test cfunc isa Base.CFunction
    @test cfunc._1 == C_NULL
    @test cfunc._2 == C_NULL
    has_data = !Reactant.Ops._is_sizeless_callable(Core.Typeof(f))
    ir = sprint(
        io -> code_llvm(
            io,
            Reactant.Ops._compile_callback_cfunction,
            (typeof(cfunc.f), Val{has_data});
            debuginfo=:none,
        ),
    )
    @test !occursin("trampoline", ir)
    @test Reactant.Ops._make_c_callback(spec_type, backend) == ptr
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

    @testset "scalar outputs" begin
        function my_scale_and_sum!(out, total, n, x, alpha::Number)
            out .= alpha .* x
            total .= sum(x)
            n .= length(x)
            return nothing
        end

        function traced_scale_and_sum(x, alpha)
            return Reactant.Ops.julia_callback(
                my_scale_and_sum!,
                ((Float32, size(x)), (Float32, ()), (Int64, ())),
                x,
                alpha,
            )
        end

        x = Float32[1.0, 2.0, 3.0, 4.0]
        out, total, n = @jit traced_scale_and_sum(
            Reactant.to_rarray(x), Reactant.to_rarray(3.0f0; track_numbers=true)
        )
        @test Array(out) ≈ 3 .* x
        @test Float32(total) ≈ 10
        @test Int64(n) == 4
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
        @test Reactant.Ops._is_sizeless_callable(Core.Typeof(singleton_cb))

        # Callable Type (sizeless: no callback_data)
        traced_type(x) =
            Reactant.Ops.julia_callback(_TypeCallback, ((Float64, size(x)),), x)
        @test Array(@jit traced_type(x)) ≈ [4.0, 8.0, 12.0]
        assert_no_cfunction_trampoline(
            _TypeCallback, ((Float64, (3,)),), ((Float64, (3,)),)
        )
        @test Reactant.Ops._is_sizeless_callable(Core.Typeof(_TypeCallback))
        hlo_sizeless = repr(@code_hlo optimize = :none traced_type(x))
        @test !occursin("callback_data", hlo_sizeless)

        # Closure capturing only singletons (sizeless: no callback_data)
        cap_singleton_cb = let f = sin
            (out, x) -> (out .= f.(x); nothing)
        end
        traced_cap_singleton(x) =
            Reactant.Ops.julia_callback(cap_singleton_cb, ((Float64, size(x)),), x)
        @test Array(@jit traced_cap_singleton(x)) ≈ sin.([1.0, 2.0, 3.0])
        assert_no_cfunction_trampoline(
            cap_singleton_cb, ((Float64, (3,)),), ((Float64, (3,)),)
        )
        @test Reactant.Ops._is_sizeless_callable(Core.Typeof(cap_singleton_cb))
    end

    @testset "per-backend callbacks" begin
        # The array type that wraps a buffer is statically known from the backend
        arr = Float32[1.0, 2.0, 3.0, 4.0]
        ptrs = Ptr{Cvoid}[pointer(arr)]
        specs = Tuple{Reactant.Ops._CallbackBufferSpec{Float32,(4,)}}
        GC.@preserve arr ptrs begin
            wrapped = @inferred Reactant.Ops._wrap_buffers(pointer(ptrs), specs, Val(:cpu))
            @test wrapped == (arr,)
        end

        for backend in (Val(:cpu), Val(:cuda), Val(:rocm))
            assert_no_cfunction_trampoline(
                _SingletonCallback(), ((Float64, (3,)),), ((Float64, (3,)),), backend
            )
        end

        # The callback is lowered to the backend also when the optimization passes do not run
        traced_cb(a) =
            Reactant.Ops.julia_callback(_SingletonCallback(), ((Float64, size(a)),), a)
        x_ra = Reactant.to_rarray([1.0, 2.0, 3.0])
        @test Array(@jit optimize = :none traced_cb(x_ra)) ≈ [3.0, 6.0, 9.0]
    end

    @testset "capturing closures without cfunction trampolines (#3814)" begin
        function make_adder(v::Vector{Float64})
            return (out, x) -> (out .= x .+ v[1]; nothing)
        end
        cb1 = make_adder([10.0])
        cb2 = make_adder([20.0])
        @test !Reactant.Ops._is_sizeless_callable(Core.Typeof(cb1))

        # Both instances share one compiled C entry point per closure type
        for backend in (Val(:cpu), Val(:cuda), Val(:rocm))
            p1 = assert_no_cfunction_trampoline(
                cb1, ((Float64, (3,)),), ((Float64, (3,)),), backend
            )
            p2 = assert_no_cfunction_trampoline(
                cb2, ((Float64, (3,)),), ((Float64, (3,)),), backend
            )
            @test p1 == p2
        end

        traced_cl1(x) = Reactant.Ops.julia_callback(cb1, ((Float64, size(x)),), x)
        traced_cl2(x) = Reactant.Ops.julia_callback(cb2, ((Float64, size(x)),), x)
        x = Reactant.to_rarray([1.0, 2.0, 3.0])
        f1 = @compile traced_cl1(x)
        f2 = @compile traced_cl2(x)
        GC.gc()
        @test Array(f1(x)) ≈ [11.0, 12.0, 13.0]
        @test Array(f2(x)) ≈ [21.0, 22.0, 23.0]
        @test occursin("callback_data", repr(@code_hlo optimize = :none traced_cl1(x)))

        # isbits capturing closure
        isbits_cb = let alpha = 2.5
            (out, x) -> (out .= alpha .* x; nothing)
        end
        traced_isbits(x) = Reactant.Ops.julia_callback(isbits_cb, ((Float64, size(x)),), x)
        assert_no_cfunction_trampoline(isbits_cb, ((Float64, (3,)),), ((Float64, (3,)),))
        @test Array(@jit traced_isbits(x)) ≈ [2.5, 5.0, 7.5]

        # Mutable functor reflects mutations between executions
        mut_cb = _MutableCallback(5.0)
        traced_mut(x) = Reactant.Ops.julia_callback(mut_cb, ((Float64, size(x)),), x)
        assert_no_cfunction_trampoline(mut_cb, ((Float64, (3,)),), ((Float64, (3,)),))
        compiled_mut = @compile traced_mut(x)
        @test Array(compiled_mut(x)) ≈ [5.0, 10.0, 15.0]
        mut_cb.scale = 7.0
        @test Array(compiled_mut(x)) ≈ [7.0, 14.0, 21.0]

        # Core.Box capturing closure (reassigned captured variable)
        box_cb = let acc = 1.0
            acc = 2.0
            (out, x) -> (acc += 1.0; out .= x .+ acc; nothing)
        end
        traced_box(x) = Reactant.Ops.julia_callback(box_cb, ((Float64, size(x)),), x)
        assert_no_cfunction_trampoline(box_cb, ((Float64, (3,)),), ((Float64, (3,)),))
        compiled_box = @compile traced_box(x)
        GC.gc()
        @test Array(compiled_box(x)) ≈ [4.0, 5.0, 6.0]
        @test Array(compiled_box(x)) ≈ [5.0, 6.0, 7.0]
    end
end
