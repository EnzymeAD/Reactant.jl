const _CALLBACK_REGISTRY = Dict{UInt,Any}()
const _CALLBACK_LOCK = ReentrantLock()

function _register_callback!(ptr::Ptr{Cvoid}, closure)
    @lock _CALLBACK_LOCK begin
        _CALLBACK_REGISTRY[UInt(ptr)] = closure
    end
    return nothing
end

@inline function _construct_host_julia_buffer(::Type{T}, shape, ptr) where {T}
    return unsafe_wrap(Array, Ptr{T}(ptr), shape)
end

# Defined in CUDAExt.jl
function __construct_cuda_julia_buffer end
function __with_cuda_stream_fork end

@inline function _construct_cuda_julia_buffer(::Type{T}, shape, ptr) where {T}
    if !Reactant.is_extension_loaded(Val(:CUDA))
        error("CUDA.jl extension must be loaded to perform julia callbacks on the GPU.")
    end
    return __construct_cuda_julia_buffer(T, shape, ptr)
end

function __construct_rocm_julia_buffer end

@inline function _construct_rocm_julia_buffer(::Type{T}, shape, ptr) where {T}
    if !Reactant.is_extension_loaded(Val(:AMDGPU))
        error("AMDGPU.jl extension must be loaded to perform julia callbacks on ROCm.")
    end
    return __construct_rocm_julia_buffer(T, shape, ptr)
end

struct _CallbackBufferSpec{T,Shape} end

function _encode_callback_specs(specs::Tuple)
    return Tuple{
        (
            _CallbackBufferSpec{unwrapped_eltype(T),map(Int, Tuple(shape))} for
            (T, shape) in specs
        )...,
    }
end

@inline function _wrap_buffer(
    ::Type{_CallbackBufferSpec{T,Shape}}, ptr::Ptr{Cvoid}, ::Val{:cpu}
) where {T,Shape}
    return _construct_host_julia_buffer(T, Shape, ptr)
end

@inline function _wrap_buffer(
    ::Type{_CallbackBufferSpec{T,Shape}}, ptr::Ptr{Cvoid}, ::Val{:cuda}
) where {T,Shape}
    return _construct_cuda_julia_buffer(T, Shape, ptr)
end

@inline function _wrap_buffer(
    ::Type{_CallbackBufferSpec{T,Shape}}, ptr::Ptr{Cvoid}, ::Val{:rocm}
) where {T,Shape}
    return _construct_rocm_julia_buffer(T, Shape, ptr)
end

@inline function _wrap_buffers(
    data_ptrs::Ptr{Ptr{Cvoid}}, ::Type{Specs}, backend::Val
) where {Specs<:Tuple}
    return ntuple(Val(fieldcount(Specs))) do i
        ptr = unsafe_load(data_ptrs, i)
        return _wrap_buffer(fieldtype(Specs, i), ptr, backend)
    end
end

# Scalar inputs are passed as numbers. Outputs stay arrays, so that the callback can write to them.
@inline _scalar_to_number(x::AbstractArray{<:Any,0}) = @allowscalar x[]
@inline _scalar_to_number(x::AbstractArray) = x

# Sizeless callables (singleton types such as top-level functions, non-capturing
# closures, zero-field immutable structs, closures over singletons, and `Type`
# callables) need no runtime `callback_data` pointer.
_is_sizeless_callable(::Type{F}) where {F} = Base.issingletontype(F)
_is_sizeless_callable(::Type{Type{T}}) where {T} = true

_sizeless_callable(::Type{F}) where {F} = F.instance
_sizeless_callable(::Type{Type{T}}) where {T} = T

# Type-level descriptor of a traced `@reactant_julia_callback`. Its `DataType` object is
# permanently rooted in Julia's type cache, so the op carries `pointer_from_objref(spec)`
# for `lower-julia-callback` without allocating or rooting an instance per trace.
struct _CallbackSpec{F,OutSpecs<:Tuple,InSpecs<:Tuple} end

function _callback_spec_type(f, output_specs::Tuple, input_specs::Tuple)
    out_specs = _encode_callback_specs(output_specs)
    in_specs = _encode_callback_specs(input_specs)
    return _CallbackSpec{Core.Typeof(f),out_specs,in_specs}
end

# Zero-field callable: always a singleton, so `@cfunction` never needs an LLVM
# closure trampoline (unsupported on AArch64, ARM, and PPC64) even when `F` is
# a capturing closure or mutable functor.
struct _JuliaCallback{F,OutSpecs<:Tuple,InSpecs<:Tuple,Backend} end

@inline function _call_julia_callback(
    ::_JuliaCallback{F,OutSpecs,InSpecs,Backend},
    inputs_ptr::Ptr{Ptr{Cvoid}},
    outputs_ptr::Ptr{Ptr{Cvoid}},
    box::Union{Nothing,Base.RefValue{F}},
) where {F,OutSpecs<:Tuple,InSpecs<:Tuple,Backend}
    backend = Val(Backend)
    output_arrays = _wrap_buffers(outputs_ptr, OutSpecs, backend)
    inputs = map(_scalar_to_number, _wrap_buffers(inputs_ptr, InSpecs, backend))
    f = box === nothing ? _sizeless_callable(F) : box[]
    return f(output_arrays..., inputs...)
end

@inline function _invoke_julia_callback(
    cb::_JuliaCallback{F,OutSpecs,InSpecs,Backend},
    inputs_ptr::Ptr{Ptr{Cvoid}},
    outputs_ptr::Ptr{Ptr{Cvoid}},
    stream::Ptr{Cvoid},
    box::Union{Nothing,Base.RefValue{F}},
)::Bool where {F,OutSpecs<:Tuple,InSpecs<:Tuple,Backend}
    try
        # Wrapping must happen inside the stream fork: scalar inputs are read
        # eagerly from the device and need to be ordered after XLA's stream.
        if Backend === :cuda
            __with_cuda_stream_fork(
                _call_julia_callback, stream, cb, inputs_ptr, outputs_ptr, box
            )
        else
            _call_julia_callback(cb, inputs_ptr, outputs_ptr, box)
        end
        return true
    catch e
        @error "CustomCall callback failed" exception = (e, catch_backtrace())
        return false
    end
end

# `stream` is XLA's `cudaStream_t` on CUDA and its `hipStream_t` on ROCm. The host backend
# does not pass one. `box` is passed as `callback_data` only for non-sizeless callables.
function (cb::_JuliaCallback{F,OutSpecs,InSpecs,:cpu})(
    inputs_ptr::Ptr{Ptr{Cvoid}},
    outputs_ptr::Ptr{Ptr{Cvoid}},
    box::Union{Nothing,Base.RefValue{F}}=nothing,
)::Bool where {F,OutSpecs<:Tuple,InSpecs<:Tuple}
    return _invoke_julia_callback(cb, inputs_ptr, outputs_ptr, C_NULL, box)
end

function (cb::_JuliaCallback{F,OutSpecs,InSpecs,Backend})(
    inputs_ptr::Ptr{Ptr{Cvoid}},
    outputs_ptr::Ptr{Ptr{Cvoid}},
    stream::Ptr{Cvoid},
    box::Union{Nothing,Base.RefValue{F}}=nothing,
)::Bool where {F,OutSpecs<:Tuple,InSpecs<:Tuple,Backend}
    return _invoke_julia_callback(cb, inputs_ptr, outputs_ptr, stream, box)
end

# Keep `@cfunction` in `@noinline` methods parameterized on the concrete singleton
# `_JuliaCallback` type so Julia always compiles a direct C entry point without
# an LLVM closure trampoline (unsupported on AArch64, ARM, and PPC64).
@noinline function _compile_callback_cfunction(
    cb::_JuliaCallback{F,OutSpecs,InSpecs,:cpu}, ::Val{false}
) where {F,OutSpecs<:Tuple,InSpecs<:Tuple}
    return @cfunction($cb, Bool, (
        Ptr{Ptr{Cvoid}},  # inputs
        Ptr{Ptr{Cvoid}},  # outputs
    ))
end

@noinline function _compile_callback_cfunction(
    cb::_JuliaCallback{F,OutSpecs,InSpecs,:cpu}, ::Val{true}
) where {F,OutSpecs<:Tuple,InSpecs<:Tuple}
    return @cfunction($cb, Bool, (
        Ptr{Ptr{Cvoid}},       # inputs
        Ptr{Ptr{Cvoid}},       # outputs
        Ref{Base.RefValue{F}}, # data
    ))
end

@noinline function _compile_callback_cfunction(
    cb::CB, ::Val{false}
) where {CB<:_JuliaCallback}
    return @cfunction($cb, Bool, (
        Ptr{Ptr{Cvoid}},  # inputs
        Ptr{Ptr{Cvoid}},  # outputs
        Ptr{Cvoid},       # stream
    ))
end

@noinline function _compile_callback_cfunction(
    cb::_JuliaCallback{F,OutSpecs,InSpecs,Backend}, ::Val{true}
) where {F,OutSpecs<:Tuple,InSpecs<:Tuple,Backend}
    return @cfunction(
        $cb, Bool, (
            Ptr{Ptr{Cvoid}},       # inputs
            Ptr{Ptr{Cvoid}},       # outputs
            Ptr{Cvoid},            # stream
            Ref{Base.RefValue{F}}, # data
        )
    )
end

function _make_c_callback(
    ::Type{_CallbackSpec{F,OutSpecs,InSpecs}}, ::Val{B}
) where {F,OutSpecs<:Tuple,InSpecs<:Tuple,B}
    trampoline = _JuliaCallback{F,OutSpecs,InSpecs,B}()
    has_data = !_is_sizeless_callable(F)
    cfunc = _compile_callback_cfunction(trampoline, Val(has_data))

    # Extract raw pointer from Base.CFunction
    ptr = Base.unsafe_convert(Ptr{Cvoid}, cfunc)
    # Keep the CFunction alive in the registry
    _register_callback!(ptr, cfunc)
    return ptr
end

# Called by the `lower-julia-callback` pass with the spec that a `@reactant_julia_callback`
# carries. Returns the address of its `@cfunction` for `backend`, or 0 if compiling it
# failed: an exception must not unwind through the pass.
function _compile_julia_callback(spec, backend::Cstring)::Int64
    try
        callback_ptr = _make_c_callback(spec, Val(Symbol(unsafe_string(backend))))
        return UInt(callback_ptr) % Int64
    catch e
        @error "Failed to compile julia_callback" exception = (e, catch_backtrace())
        return 0
    end
end

# The pass that rewrites each `@reactant_julia_callback` into the callback of `backend`.
function lower_julia_callback_pass(backend::AbstractString)
    compile_fn = @cfunction(_compile_julia_callback, Int64, (Any, Cstring))
    return "lower-julia-callback{backend=$backend compile_fn=$(UInt(compile_fn))}"
end

function _col_major_layout(ndims::Integer)
    return MLIR.IR.DenseIndexElementsAttribute(collect(Int64, 0:(ndims - 1)))
end

_col_major_layout(::Tuple{}) = MLIR.IR.Attribute(MLIR.IR.Attribute[])

function _col_major_layout(specs::Tuple)
    return MLIR.IR.Attribute(_col_major_layout.([length(spec[2]) for spec in specs]))
end

"""
    julia_callback(
        f,
        result_specs::Tuple,
        args::Union{TracedRArray, TracedRNumber}...;
        has_side_effect::Bool = true,
        result_alias = nothing,
        location = Ops.mlir_stacktrace("julia_callback", @__FILE__, @__LINE__),
    )

Emit a `stablehlo.custom_call` that will call back into Julia function `f` at
execution time.

!!! warning "Limited Backend Support"

    Currently this only supports CUDA and CPU backends. For CUDA support, `CUDA.jl`
    must be loaded.

!!! warning "Single Device"

    This function doesn't support sharding across multiple devices.

!!! warning "CUDA Stream ordering"

    On CUDA, the callback must be careful to do operation on the current's task stream.
    Or make sure that operations performed on another stream are completed before returning
    to the XLA runtime.

# Arguments

  - `f`: A Julia function with signature `f(output_arrays..., input_arrays...)`.
    The function receives N output arrays followed by M input arrays as positional
    arguments.
    Scalar inputs are passed as numbers. Scalar outputs are zero-dimensional arrays, so
    write to them with `out .= value`.

  - `result_specs`: A tuple of `(ElementType, shape)` pairs describing each output.
    - `ElementType` is a Julia type (e.g., `Float32`, `Int64`).
    - `shape` is a tuple of integers (e.g., `(3, 4)`). Use `()` for scalars.
    - Example: `((Float32, (4,)), (Int64, ()))` for one 4-element vector and one scalar.

  - `args...`: Traced inputs (`TracedRArray` or `TracedRNumber`).

# Keyword Arguments

  - `has_side_effect::Bool = true`: Whether the custom call has side effects. Set to `true`
    if the callback modifies global state or the ordering matters. Default is `true` for
    safety; set to `false` if the call is a pure function.

  - `output_operand_aliases`: Optional output operand aliasing specification.

# Returns

A tuple of `TracedRArray` / `TracedRNumber` corresponding to the `result_specs`.
If there is exactly one result, returns it unwrapped (not in a tuple).

# Example

```julia
function my_scale!(out, x, alpha)
    out .= alpha .* x
    return nothing
end

function traced_fn(x, alpha)
    return Reactant.Ops.julia_callback(
        my_scale!, ((promote_type(eltype(x), eltype(alpha)), size(x)),), x, alpha
    )
end
```
"""
function julia_callback(
    f,
    result_specs::Tuple,
    args::Union{TracedRArray,TracedRNumber}...;
    has_side_effect::Bool=true,
    output_operand_aliases=nothing,
    location=mlir_stacktrace("julia_callback", @__FILE__, @__LINE__),
)
    # Build specs tuples for the callback (captured at trace time)
    output_specs = Tuple((unwrapped_eltype(T), Tuple(shape)) for (T, shape) in result_specs)
    input_specs = Tuple((unwrapped_eltype(typeof(arg)), Tuple(size(arg))) for arg in args)

    # The backend is not known while tracing: the `lower-julia-callback` pass rewrites this
    # op to the callback of the backend, and compiles its `@cfunction` from the spec type.
    spec_type = _callback_spec_type(f, output_specs, input_specs)
    spec_addr = MLIR.IR.Attribute(UInt(pointer_from_objref(spec_type)) % Int64)

    # Build MLIR input values
    input_values = MLIR.IR.Value[Reactant.TracedUtils.get_mlir_data(arg) for arg in args]

    # Build MLIR result types
    result_types = MLIR.IR.Type[]
    for (T, shape) in output_specs
        shape_vec = collect(Int, shape)
        push!(result_types, MLIR.IR.TensorType(shape_vec, MLIR.IR.Type(T)))
    end

    backend_config = if _is_sizeless_callable(Core.Typeof(f))
        Dict("callback_ptr" => spec_addr)
    else
        box = Ref{Core.Typeof(f)}(f)
        box_ptr = pointer_from_objref(box)
        _register_callback!(box_ptr, box)
        Dict(
            "callback_ptr" => spec_addr,
            "callback_data" => MLIR.IR.Attribute(UInt(box_ptr) % Int64),
        )
    end

    # Emit the custom call op
    op = stablehlo.custom_call(
        input_values;
        result_0=result_types,
        call_target_name="reactant_julia_callback",
        has_side_effect=MLIR.IR.Attribute(has_side_effect),
        backend_config,
        api_version=Int32(4),
        output_operand_aliases=output_operand_aliases,
        result_layouts=_col_major_layout(output_specs),
        operand_layouts=_col_major_layout(input_specs),
        location,
    )

    # Wrap results
    results = []
    for (i, (T, shape)) in enumerate(output_specs)
        res = MLIR.IR.result(op, i)
        if shape == () || shape == (1,) && length(shape) == 0
            push!(results, TracedRNumber{T}((), res))
        else
            shape_tuple = Tuple(shape)
            N = length(shape)
            push!(results, TracedRArray{T,N}((), res, shape_tuple))
        end
    end

    # Unwrap single results for convenience
    if length(results) == 1
        return results[1]
    end
    return Tuple(results)
end
