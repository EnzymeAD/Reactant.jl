module ReactantCUDAExt

using BFloat16s: BFloat16
using Reactant:
    Reactant,
    TracedRArray,
    AnyConcretePJRTArray,
    MLIR,
    TracedRNumber,
    ReactantPrecompilationException,
    call_with_native
using Reactant.Compiler: raising, kernelad, LLVMFunc, llvm_compiler_cache
using Reactant.TracedUtils: get_mlir_data, set_mlir_data!, get_paths
using Reactant.Ops: @opcall

using Enzyme
using Adapt: Adapt, adapt
using CUDA: CUDA, CuDim, DenseCuArray, unsafe_cached_load
# Compatibility for CUDA v5 and v6

const CUVERSION = isdefined(CUDA, :CUDACore) ? 6 : 5
if CUVERSION == 6
    using CUDA: CUDACore
else
    const CUDACore = CUDA
end

using GPUCompiler: GPUCompiler
using KernelAbstractions: KernelAbstractions
using LLVM: LLVM

using PrecompileTools: @setup_workload, @compile_workload

const KA = KernelAbstractions

Reactant.is_extension_loaded(::Val{:CUDA}) = true

Base.Experimental.@MethodTable(REACTANT_CUDA_METHOD_TABLE)

macro reactant_cuda_overlay(def)
    return Base.Experimental.var"@overlay"(
        __source__, __module__, REACTANT_CUDA_METHOD_TABLE, def
    )
end

# We keep this to avoid issues with raising where a bounds error is thrown. See https://github.com/EnzymeAD/Reactant.jl/issues/2964
@reactant_cuda_overlay Base.sqrt(x::Float64) =
    ccall("extern __nv_sqrt", llvmcall, Cdouble, (Cdouble,), x)
@reactant_cuda_overlay Base.sqrt(x::Float32) =
    ccall("extern __nv_sqrtf", llvmcall, Cfloat, (Cfloat,), x)
@reactant_cuda_overlay Base.FastMath.sqrt_fast(x::Union{Float32,Float64}) = sqrt(x)

struct CuTracedArray{T,N,A,Size} <: DenseArray{T,N}
    ptr::Core.LLVMPtr{T,A}

    function CuTracedArray{T,N,A,Size}(xs::TracedRArray) where {T,N,A,Size}
        Reactant.Compiler.guard_from_gc_for_module(MLIR.IR.current_module(), xs)
        ptr = Base.reinterpret(Core.LLVMPtr{T,CUDA.AS.Global}, Base.pointer_from_objref(xs))
        return new(ptr)
    end
    function CuTracedArray{T,N,A,Size}(ptr::Core.LLVMPtr{T,A}) where {T,N,A,Size}
        return new(ptr)
    end
end

Reactant.use_overlayed_version(::CuTracedArray) = true

struct CuTracedRNumber{T,A} <: Number
    ptr::Core.LLVMPtr{T,A}

    function CuTracedRNumber{T,A}(xs::TracedRNumber) where {T,A}
        Reactant.Compiler.guard_from_gc_for_module(MLIR.IR.current_module(), xs)
        ptr = Base.reinterpret(Core.LLVMPtr{T,CUDA.AS.Global}, Base.pointer_from_objref(xs))
        return new(ptr)
    end
    function CuTracedRNumber{T,A}(ptr::Core.LLVMPtr{T,A}) where {T,A}
        return new(ptr)
    end
end

Reactant.use_overlayed_version(::CuTracedRNumber) = true

Base.@nospecializeinfer Reactant.is_traced_number(
    @nospecialize(T::Type{<:CuTracedRNumber})
) = true
Reactant.unwrapped_eltype(::Type{<:CuTracedRNumber{T}}) where {T} = T

@inline CuTracedRNumber{T,A}(val::Number) where {T,A} = convert(CuTracedRNumber{T,A}, val)

function Base.getindex(RN::CuTracedRNumber{T,A}) where {T,A}
    align = alignment(RN)
    return @inbounds unsafe_load(RN.ptr, 1, Val(align))
end

Base.convert(::Type{T}, RN::CuTracedRNumber) where {T<:Number} = convert(T, getindex(RN))

for jlop in (
    :(Base.min),
    :(Base.mod),
    :(Base.max),
    :(Base.:+),
    :(Base.:-),
    :(Base.:*),
    :(Base.:/),
    :(Base.:\),
    :(Base.:^),
    :(Base.rem),
    :(Base.mod1),
    :(Base.ldexp),
    :(Base.lcm),
    :(Base.div),
    :(Base.fld),
    :(Base.cld),
    :(Base.divrem),
    :(Base.fldmod),
    :(Base.hypot),
    :(Base.atan),
    :(Base.atand),
    :(Base.copysign),
    :(Base.flipsign),
    :(Base.complex),
    :(Base.gcd),
    :(Base.:&),
    :(Base.:|),
    :(Base.xor),
    :(Base.nand),
    :(Base.nor),
    :(Base.:(<<)),
    :(Base.:(>>)),
    :(Base.:(>>>)),
    :(Base.isless),
    :(Base.:(==)),
    :(Base.:(!=)),
)
    @eval begin
        @inline $jlop(a::CuTracedRNumber, b::CuTracedRNumber) = $jlop(a[], b[])
        @inline $jlop(a::CuTracedRNumber{T,A}, b::Number) where {T,A} = $jlop(a[], b)
        @inline $jlop(a::Number, b::CuTracedRNumber{T,A}) where {T,A} = $jlop(a, b[])
    end
end

@inline Base.ifelse(cond::Bool, a, b::CuTracedRNumber) = ifelse(cond, a, b[])
@inline Base.ifelse(cond::Bool, a::CuTracedRNumber, b) = ifelse(cond, a[], b)
@inline Base.ifelse(cond::Bool, a::CuTracedRNumber, b::CuTracedRNumber) =
    ifelse(cond, a[], b[])
@inline Base.ifelse(cond::CuTracedRNumber, a, b) = ifelse(cond[], a, b)
@inline Base.ifelse(cond::CuTracedRNumber, a::CuTracedRNumber, b) = ifelse(cond[], a[], b)
@inline Base.ifelse(cond::CuTracedRNumber, a, b::CuTracedRNumber) = ifelse(cond[], a, b[])
@inline Base.ifelse(cond::CuTracedRNumber, a::CuTracedRNumber, b::CuTracedRNumber) =
    ifelse(cond[], a[], b[])

# `Base.clamp` returns one of its arguments when all three share a type, which for
# `CuTracedRNumber`s is a pointer chosen by a branch, and raising reads zeros through it.
# Clamp the loaded values instead.
@inline loaded_value(x::CuTracedRNumber) = x[]
@inline loaded_value(x) = x

for X in (:CuTracedRNumber, :Number),
    L in (:CuTracedRNumber, :Number),
    H in (:CuTracedRNumber, :Number)

    X === L === H === :Number && continue
    @eval @inline Base.clamp(x::$X, lo::$L, hi::$H) =
        clamp(loaded_value(x), loaded_value(lo), loaded_value(hi))
end

Base.@constprop :aggressive @inline Base.:^(
    a::CuTracedRNumber{T,A}, b::Integer
) where {T,A} = ^(a[], b)

@inline Base.unsafe_trunc(::Type{T}, a::CuTracedRNumber) where {T} =
    Base.unsafe_trunc(T, a[])

for jlop in (
    :(Base.:+),
    :(Base.:-),
    :(Base.abs),
    :(Base.sign),
    :(Base.signbit),
    :(Base.conj),
    :(Base.real),
    :(Base.imag),
    :(Base.sin),
    :(Base.cos),
    :(Base.tan),
    :(Base.sinh),
    :(Base.cosh),
    :(Base.tanh),
    :(Base.asin),
    :(Base.acos),
    :(Base.atan),
    :(Base.asinh),
    :(Base.acosh),
    :(Base.atanh),
    :(Base.sinpi),
    :(Base.cospi),
    :(Base.tanpi),
    :(Base.sincospi),
    :(Base.sinc),
    :(Base.cis),
    :(Base.cispi),
    :(Base.complex),
    :(Base.exp),
    :(Base.exp2),
    :(Base.exp10),
    :(Base.expm1),
    :(Base.log),
    :(Base.log2),
    :(Base.log10),
    :(Base.log1p),
    :(Base.sqrt),
    :(Base.cbrt),
    :(Base.frexp),
    :(Base.modf),
    :(Base.isqrt),
    :(Base.:~),
    :(Base.leading_zeros),
    :(Base.trailing_zeros),
    :(Base.count_ones),
    :(Base.bswap),
    :(Base.typemin),
    :(Base.typemax),
    :(Base.isnan),
    :(Base.isfinite),
    :(Base.isinf),
    :(Base.isreal),
    :(Base.isinteger),
    :(Base.iseven),
    :(Base.isodd),
    :(Base.floor),
    :(Base.ceil),
    :(Base.round),
    :(Base.trunc),
    :(Base.float),
    :(Base.nextfloat),
    :(Base.prevfloat),
    :(Base.:!),
)
    @eval begin
        @inline $jlop(a::CuTracedRNumber) = $jlop(a[])
    end
end

Base.OneTo(x::CuTracedRNumber{<:Integer}) = Base.OneTo(x[])

@static if isdefined(Base, :unchecked_oneto)
    function Base.unchecked_oneto(x::CuTracedRNumber{<:Integer})
        return Base.unchecked_oneto(x[])
    end
end

@inline function Base.convert(CT::Type{<:CuTracedRNumber{Float64,1}}, x::Number)
    return CT(
        Base.reinterpret(
            Core.LLVMPtr{Float64,1},
            Base.llvmcall(
                (
                    """define i8 addrspace(1)* @entry(double %d) alwaysinline {
              %a = alloca double
              store atomic double %d, double* %a release, align 8
       %bc = bitcast double* %a to i8*
              %ac = addrspacecast i8* %bc to i8 addrspace(1)*
              ret i8 addrspace(1)* %ac
                        }
          """,
                    "entry",
                ),
                Core.LLVMPtr{UInt8,1},
                Tuple{Float64},
                convert(Float64, x),
            ),
        ),
    )
end

@inline function Base.convert(CT::Type{<:CuTracedRNumber{Float32,1}}, x::Number)
    return CT(
        Base.reinterpret(
            Core.LLVMPtr{Float32,1},
            Base.llvmcall(
                (
                    """define i8 addrspace(1)* @entry(float %d) alwaysinline {
              %a = alloca float
              store atomic float %d, float* %a release, align 4
       %bc = bitcast float* %a to i8*
              %ac = addrspacecast i8* %bc to i8 addrspace(1)*
              ret i8 addrspace(1)* %ac
                        }
          """,
                    "entry",
                ),
                Core.LLVMPtr{UInt8,1},
                Tuple{Float32},
                convert(Float32, x),
            ),
        ),
    )
end

Base.convert(::Type{<:CuTracedRNumber{T}}, x::CuTracedRNumber{T}) where {T} = x
Base.convert(::Type{<:CuTracedRNumber{BFloat16,1}}, x::CuTracedRNumber{BFloat16,1}) = x
Base.convert(::Type{<:CuTracedRNumber{Float32,1}}, x::CuTracedRNumber{Float32,1}) = x
Base.convert(::Type{<:CuTracedRNumber{Float64,1}}, x::CuTracedRNumber{Float64,1}) = x

Base.one(a::CuTracedRNumber) = one(a[])
Base.one(::Type{<:CuTracedRNumber{T,A}}) where {T,A} = one(T)
Base.zero(a::CuTracedRNumber) = zero(a[])
Base.zero(::Type{<:CuTracedRNumber{T,A}}) where {T,A} = zero(T)

Base.@nospecializeinfer function Base.promote_rule(
    @nospecialize(a::Type{<:CuTracedRNumber{T}}),
    @nospecialize(b::Type{<:CuTracedRNumber{T2}})
) where {T,T2}
    return promote_rule(T, T2)
end
Base.@nospecializeinfer function Base.promote_rule(
    ::Type{Any}, @nospecialize(b::Type{<:CuTracedRNumber})
)
    return Any
end
Base.@nospecializeinfer function Base.promote_rule(
    @nospecialize(a::Type{<:CuTracedRNumber}), ::Type{Any}
)
    return Any
end
Base.@nospecializeinfer function Base.promote_rule(
    @nospecialize(T2::Type), @nospecialize(b::Type{<:CuTracedRNumber{T}})
) where {T}
    if T == T2
        return T
    else
        return promote_rule(T, T2)
    end
end
Base.@nospecializeinfer function Base.promote_rule(
    @nospecialize(a::Type{<:CuTracedRNumber{T}}), @nospecialize(T2::Type)
) where {T}
    if T == T2
        return T
    else
        return promote_rule(T, T2)
    end
end

Base.@nospecializeinfer function Reactant.promote_traced_type(
    @nospecialize(a::Type{<:CuTracedRNumber{T,A}}),
    @nospecialize(b::Type{<:CuTracedRNumber{T2,A}})
) where {T,T2,A}
    return CuTracedRNumber{Reactant.promote_traced_type(T, T2),A}
end
Base.@nospecializeinfer function Reactant.promote_traced_type(
    ::Type{Any}, @nospecialize(b::Type{<:CuTracedRNumber})
)
    return Any
end
Base.@nospecializeinfer function Reactant.promote_traced_type(
    @nospecialize(a::Type{<:CuTracedRNumber}), ::Type{Any}
)
    return Any
end
Base.@nospecializeinfer function Reactant.promote_traced_type(
    @nospecialize(T2::Type), ::Type{<:CuTracedRNumber{T,A}}
) where {T,A}
    if T == T2
        return CuTracedRNumber{T,A}
    else
        return CuTracedRNumber{Reactant.promote_trace_type(T, T2),A}
    end
end
Base.@nospecializeinfer function Reactant.promote_traced_type(
    ::Type{<:CuTracedRNumber{T,A}}, @nospecialize(T2::Type)
) where {T,A}
    if T == T2
        return CuTracedRNumber{T,A}
    else
        return CuTracedRNumber{Reactant.promote_trace_type(T, T2),A}
    end
end

function Base.show(io::IO, a::AT) where {AT<:CuTracedArray}
    return print(io, join(size(a), '×'), " cu traced array at ", repr(UInt(pointer(a))))
end

function Base.show(io::IO, a::AT) where {AT<:CuTracedRNumber}
    return print(io, join(size(a), '×'), " cu traced rnumber at ", repr(UInt(pointer(a))))
end

## array interface

Base.elsize(::Type{<:CuTracedArray{T}}) where {T} = sizeof(T)
Base.size(g::CuTracedArray{T,N,A,Size}) where {T,N,A,Size} = Size
Base.sizeof(x::CuTracedArray) = Base.elsize(x) * length(x)
function Base.pointer(x::CuTracedArray{T,<:Any,A}) where {T,A}
    return Base.unsafe_convert(Core.LLVMPtr{T,A}, x)
end
@inline function Base.pointer(x::CuTracedArray{T,<:Any,A}, i::Integer) where {T,A}
    return Base.unsafe_convert(Core.LLVMPtr{T,A}, x) + Base._memory_offset(x, i)
end

## conversions

function Base.unsafe_convert(
    ::Type{Core.LLVMPtr{T,A}}, x::CuTracedArray{T,<:Any,A}
) where {T,A}
    return x.ptr
end

# TODO: arrays as allocated by the CUDA APIs are 256-byte aligned. we should keep track of
#       this information, because it enables optimizations like Load Store Vectorization
#       (cfr. shared memory and its wider-than-datatype alignment)

@generated function alignment(::CuTracedArray{T}) where {T}
    if Base.isbitsunion(T)
        _, sz, al = Base.uniontype_layout(T)
        al
    else
        Base.datatype_alignment(T)
    end
end
@generated function alignment(::CuTracedRNumber{T}) where {T}
    if Base.isbitsunion(T)
        _, sz, al = Base.uniontype_layout(T)
        al
    else
        Base.datatype_alignment(T)
    end
end

## indexing intrinsics

CUDA.@device_function @inline function arrayref(
    A::CuTracedArray{T}, index::Integer
) where {T}
    @boundscheck checkbounds(A, index)
    if Base.isbitsunion(T)
        arrayref_union(A, index)
    else
        arrayref_bits(A, index)
    end
end

@inline function arrayref_bits(A::CuTracedArray{T}, index::Integer) where {T}
    align = alignment(A)
    return unsafe_load(pointer(A), index, Val(align))
end

@inline @generated function arrayref_union(
    A::CuTracedArray{T,<:Any,AS}, index::Integer
) where {T,AS}
    typs = Base.uniontypes(T)

    # generate code that conditionally loads a value based on the selector value.
    # lacking noreturn, we return T to avoid inference thinking this can return Nothing.
    ex = :(Base.llvmcall("unreachable", $T, Tuple{}))
    for (sel, typ) in Iterators.reverse(enumerate(typs))
        ex = quote
            if selector == $(sel - 1)
                ptr = reinterpret(Core.LLVMPtr{$typ,AS}, data_ptr)
                unsafe_load(ptr, 1)
            else
                $ex
            end
        end
    end

    quote
        selector_ptr = typetagdata(A, index)
        selector = unsafe_load(selector_ptr)

        data_ptr = pointer(A, index)

        return $ex
    end
end

CUDA.@device_function @inline function arrayset(
    A::CuTracedArray{T}, x::T, index::Integer
) where {T}
    @boundscheck checkbounds(A, index)
    if Base.isbitsunion(T)
        arrayset_union(A, x, index)
    else
        arrayset_bits(A, x, index)
    end
    return A
end

@inline function arrayset_bits(A::CuTracedArray{T}, x::T, index::Integer) where {T}
    align = alignment(A)
    return unsafe_store!(pointer(A), x, index, Val(align))
end

@inline @generated function arrayset_union(
    A::CuTracedArray{T,<:Any,AS}, x::T, index::Integer
) where {T,AS}
    typs = Base.uniontypes(T)
    sel = findfirst(isequal(x), typs)

    quote
        selector_ptr = typetagdata(A, index)
        unsafe_store!(selector_ptr, $(UInt8(sel - 1)))

        align = alignment(A)
        data_ptr = pointer(A, index)

        unsafe_store!(reinterpret(Core.LLVMPtr{$x,AS}, data_ptr), x, 1, Val(align))
        return nothing
    end
end

CUDA.@device_function @inline function const_arrayref(
    A::CuTracedArray{T}, index::Integer
) where {T}
    @boundscheck checkbounds(A, index)
    align = alignment(A)
    return unsafe_cached_load(pointer(A), index, Val(align))
end

## indexing

Base.IndexStyle(::Type{<:CuTracedArray}) = Base.IndexLinear()

Base.@propagate_inbounds Base.getindex(A::CuTracedArray{T}, i1::Integer) where {T} =
    arrayref(A, i1)
Base.@propagate_inbounds Base.setindex!(A::CuTracedArray{T}, x, i1::Integer) where {T} =
    arrayset(A, convert(T, x)::T, i1)

# preserve the specific integer type when indexing device arrays,
# to avoid extending 32-bit hardware indices to 64-bit.
Base.to_index(::CuTracedArray, i::Integer) = i

# Base doesn't like Integer indices, so we need our own ND get and setindex! routines.
# See also: https://github.com/JuliaLang/julia/pull/42289
Base.@propagate_inbounds Base.getindex(
    A::CuTracedArray, I::Union{Integer,CartesianIndex}...
) = A[Base._to_linear_index(A, to_indices(A, I)...)]
Base.@propagate_inbounds Base.setindex!(
    A::CuTracedArray, x, I::Union{Integer,CartesianIndex}...
) = A[Base._to_linear_index(A, to_indices(A, I)...)] = x

## const indexing

"""
    Const(A::CuTracedArray)

Mark a CuTracedArray as constant/read-only. The invariant guaranteed is that you will not
modify an CuTracedArray for the duration of the current kernel.

This API can only be used on devices with compute capability 3.5 or higher.

!!! warning
    Experimental API. Subject to change without deprecation.
"""
struct Const{T,N,AS} <: DenseArray{T,N}
    a::CuTracedArray{T,N,AS}
end
Base.Experimental.Const(A::CuTracedArray) = Const(A)

Base.IndexStyle(::Type{<:Const}) = IndexLinear()
Base.size(C::Const) = size(C.a)
Base.axes(C::Const) = axes(C.a)
Base.@propagate_inbounds Base.getindex(A::Const, i1::Integer) = const_arrayref(A.a, i1)

# deprecated
Base.@propagate_inbounds ldg(A::CuTracedArray, i1::Integer) = const_arrayref(A, i1)

## other

@inline function Base.iterate(A::CuTracedArray, i=1)
    if (i % UInt) - 1 < length(A)
        (@inbounds A[i], i + 1)
    else
        nothing
    end
end

function Base.reinterpret(::Type{T}, a::CuTracedArray{S,N,A}) where {T,S,N,A}
    err = GPUArrays._reinterpret_exception(T, a)
    err === nothing || throw(err)

    if sizeof(T) == sizeof(S) # fast case
        return derived_array(a, T, size(a))
    end

    isize = size(a)
    size1 = div(isize[1] * sizeof(S), sizeof(T))
    osize = tuple(size1, Base.tail(isize)...)
    return derived_array(a, T, osize)
end

## reshape

function Base.reshape(a::CuTracedArray{T,M,A}, dims::NTuple{N,Int}) where {T,N,M,A}
    if prod(dims) != length(a)
        throw(
            DimensionMismatch(
                "new dimensions (argument `dims`) must be consistent with array size (`size(a)`)",
            ),
        )
    end
    if N == M && dims == size(a)
        return a
    end
    return derived_array(a, T, dims)
end

# A `CuTracedArray` is a pointer and its size in its type, so a reshaped or reinterpreted array is the
# same pointer under the new element type and size
@inline function derived_array(
    a::CuTracedArray{<:Any,<:Any,A}, ::Type{T}, osize::Dims{N}
) where {T,N,A}
    return CuTracedArray{T,N,A,osize}(reinterpret(Core.LLVMPtr{T,A}, a.ptr))
end

struct ReactantKernelAdaptor end

function Adapt.adapt_storage(to::ReactantKernelAdaptor, p::CUDA.CuPtr)
    return error("Cannot convert CuPtr argument of Reactant Kernel")
end
function Adapt.adapt_storage(ka::ReactantKernelAdaptor, xs::DenseCuArray)
    return Adapt.adapt_storage(ka, Array(xs))
end
function Adapt.adapt_storage(ka::ReactantKernelAdaptor, xs::Array)
    return Adapt.adapt_storage(ka, @opcall(constant(xs)))
end
function Adapt.adapt_structure(
    to::ReactantKernelAdaptor, bc::Broadcast.Broadcasted{Style,<:Any,Type{T}}
) where {Style,T}
    return Broadcast.Broadcasted{Style}(
        (x...) -> T(x...), Adapt.adapt(to, bc.args), bc.axes
    )
end

function threads_to_workgroupsize(threads, ndrange)
    total = 1
    return map(ndrange) do n
        x = min(div(threads, total), n)
        total *= x
        return x
    end
end

function Reactant.ka_with_reactant(ndrange, workgroupsize, obj, args...)
    backend = KA.backend(obj)

    ndrange, workgroupsize, iterspace, dynamic = KA.launch_config(
        obj, ndrange, workgroupsize
    )

    # skip empty launch
    length(KA.blocks(iterspace)) == 0 && return nothing

    # this might not be the final context, since we may tune the workgroupsize
    ctx = KA.mkcontext(obj, ndrange, iterspace)

    # If the kernel is statically sized we can tell the compiler about that
    if KA.workgroupsize(obj) <: KA.StaticSize
        maxthreads = prod(KA.get(KA.workgroupsize(obj)))
    else
        maxthreads = nothing
    end

    kernel = CUDA.@cuda launch = false always_inline = backend.always_inline maxthreads =
        maxthreads obj.f(ctx, args...)

    # figure out the optimal workgroupsize automatically
    if KA.workgroupsize(obj) <: KA.DynamicSize && workgroupsize === nothing
        if !Reactant.Compiler.PartitionKA[] || raising() || !CUDA.functional()
            # KA flattens local Cartesian indices into CUDA threadIdx().x.
            # Its NVVM intrinsic only represents 1024 distinct thread IDs.
            threads = min(1024, prod(ndrange))
        else
            config = CUDA.launch_configuration(kernel.fun; max_threads=prod(ndrange))
            if backend.prefer_blocks
                # Prefer blocks over threads
                threads = min(prod(ndrange), config.threads)
                # XXX: Some kernels performs much better with all blocks active
                cu_blocks = max(cld(prod(ndrange), threads), config.blocks)
                threads = cld(prod(ndrange), cu_blocks)
            else
                threads = config.threads
            end
        end
        workgroupsize = threads_to_workgroupsize(threads, ndrange)
        iterspace, dynamic = KA.partition(obj, ndrange, workgroupsize)
        ctx = KA.mkcontext(obj, ndrange, iterspace)
    end

    blocks = length(KA.blocks(iterspace))
    threads = length(KA.workitems(iterspace))

    if blocks == 0
        return nothing
    end

    # Launch kernel
    kernel(ctx, args...; threads, blocks)

    return nothing
end

Adapt.adapt_storage(to::KA.ConstAdaptor, a::CuTracedArray) = Base.Experimental.Const(a)

struct ReactantRefValue{T} <: Ref{T}
    val::T
end
Base.getindex(r::ReactantRefValue{T}) where {T} = r.val
function Adapt.adapt_structure(to::ReactantKernelAdaptor, ref::Base.RefValue)
    return ReactantRefValue(adapt(to, ref[]))
end

function recudaconvert(arg)
    return adapt(ReactantKernelAdaptor(), arg)
end
Reactant.@reactant_overlay function CUDA.cudaconvert(arg)
    return recudaconvert(arg)
end
# CUDA.jl 6.4.1's `@cuda` converts the arguments, compiles and launches the kernel behind
# the `compile_and_launch` function barrier: intercept that as a whole, with Reactant's
# argument conversion and kernel object. Earlier versions of `@cuda` call the overlaid
# `cudaconvert` and `cufunction` directly.
@static if isdefined(CUDACore, :compile_and_launch)
    Reactant.@reactant_overlay function CUDACore.compile_and_launch(
        backend::CUDACore.LLVMBackend,
        f::F,
        args::Tuple,
        ::Val{launch},
        launch_kwargs::NamedTuple,
        compiler_kwargs::NamedTuple,
    ) where {F,launch}
        kernel_f = recudaconvert(f)
        kernel_args = map(recudaconvert, args)
        kernel_tt = Tuple{map(Core.Typeof, kernel_args)...}
        kernel = CUDA.cufunction(kernel_f, kernel_tt; compiler_kwargs...)
        if launch
            kernel(kernel_args...; launch_kwargs..., convert=Val(false))
        end
        return kernel
    end
end

function Adapt.adapt_storage(::ReactantKernelAdaptor, xs::TracedRArray{T,N}) where {T,N}
    res = CuTracedArray{T,N,CUDA.AS.Global,size(xs)}(xs)
    return res
end

function Adapt.adapt_storage(::ReactantKernelAdaptor, xs::TracedRNumber{T}) where {T}
    res = CuTracedRNumber{T,CUDA.AS.Global}(xs)
    return res
end

import Reactant.TracedStepRangeLen

function Adapt.adapt_storage(::ReactantKernelAdaptor, r::TracedStepRangeLen)
    return TracedStepRangeLen(
        Adapt.adapt(ReactantKernelAdaptor(), r.ref),
        Adapt.adapt(ReactantKernelAdaptor(), r.step),
        Adapt.adapt(ReactantKernelAdaptor(), r.len),
        Adapt.adapt(ReactantKernelAdaptor(), r.offset),
    )
end

function Adapt.adapt_storage(::ReactantKernelAdaptor, r::Base.TwicePrecision)
    return Base.TwicePrecision(
        Adapt.adapt(ReactantKernelAdaptor(), r.hi),
        Adapt.adapt(ReactantKernelAdaptor(), r.lo),
    )
end

# TODO in the future we may want to avoid doing a second cufunction compilation
# for computing the thread/block count (or potentially do it ourselves).
@noinline function CUDA.launch_configuration(
    f::LLVMFunc{F,tt}; shmem::Union{Integer,Base.Callable}=0, max_threads::Integer=0
) where {F,tt}
    return CUDA.launch_configuration(
        call_with_native(CUDA.cufunction, f.f, Tuple{tt.parameters[2:end]...}).fun;
        shmem,
        max_threads,
    )
end

@static if Reactant.LLVM_10
    const _PassBuilder = LLVM.PassBuilder
    const _ModulePassManager = LLVM.ModulePassManager
    const _ModulePass = LLVM.ModulePass
    const _FunctionPass = LLVM.FunctionPass
else
    const _PassBuilder = LLVM.NewPMPassBuilder
    const _ModulePassManager = LLVM.NewPMModulePassManager
    const _ModulePass = LLVM.NewPMModulePass
    const _FunctionPass = LLVM.NewPMFunctionPass
end

function noop_pass(x)
    return false
end
function kern_pass(mod)
    for fname in ("julia.gpu.state_getter",)
        if LLVM.haskey(LLVM.functions(mod), fname)
            fn = LLVM.functions(mod)[fname]
            insts = LLVM.Instruction[]
            for u in LLVM.uses(fn)
                u = LLVM.user(u)
                LLVM.replace_uses!(u, LLVM.UndefValue(LLVM.value_type(u)))
                push!(insts, u)
            end
            for inst in insts
                Reactant.Enzyme.Compiler.eraseInst(LLVM.parent(inst), inst)
            end
            Reactant.Enzyme.Compiler.eraseInst(mod, fn)
        end
    end

    return true
end

AddKernelStatePass() = _ModulePass("AddKernelStatePass", kern_pass)
LowerKernelStatePass() = _FunctionPass("LowerKernelStatePass", noop_pass)
CleanupKernelStatePass() = _ModulePass("CleanupKernelStatePass", noop_pass)

# `buildNewPMPipeline!` refers to GPUCompiler's own passes by name, so they have to be
# registered with the pass builder. Which ones exist, and what their constructors take,
# depends on the GPUCompiler version.
function register_gpucompiler_passes!(pb, job, meta)
    for name in (
        :GPULowerCPUFeaturesPass,
        :GPULowerPTLSPass,
        :GPULowerGCFramePass,
        :GPULinkRuntimePass,
        :GPUInternalizeRuntimePass,
        :GPULinkLibrariesPass,
        :GPUFinishRuntimeIntrinsicsPass,
        :IRCEWithCleanupPass,
        :AnnotateThrowBranchesPass,
        :DemoteTagLoadsPass,
        :GPULowerJuliaAddrspacesPass,
    )
        isdefined(GPUCompiler, name) || continue
        pass = getfield(GPUCompiler, name)
        if Reactant.GPUCOMPILER_2 && applicable(pass, job, meta.relocations)
            LLVM.register!(pb, pass(job, meta.relocations))
        elseif applicable(pass, job)
            LLVM.register!(pb, pass(job))
        else
            LLVM.register!(pb, pass())
        end
    end
    if isdefined(GPUCompiler, :JuliaIR)
        # Julia's own passes, which GPUCompiler 2.33 registers separately
        getfield(GPUCompiler, :JuliaIR).register!(pb)
    end
    return nothing
end

# Pointer-taking libdevice functions whose pointer arguments are read-only or write-only.
const LIBDEVICE_ARGMEM_READONLY = (
    "__nv_nan", "__nv_nanf", "__nv_norm", "__nv_normf", "__nv_rnorm", "__nv_rnormf"
)
const LIBDEVICE_ARGMEM_WRITEONLY = (
    "__nv_fast_sincosf",
    "__nv_frexp",
    "__nv_frexpf",
    "__nv_lgamma_r",
    "__nv_lgammaf_r",
    "__nv_modf",
    "__nv_modff",
    "__nv_remquo",
    "__nv_remquof",
    "__nv_sincos",
    "__nv_sincosf",
    "__nv_sincospi",
    "__nv_sincospif",
)

function has_memory_attr(fn::LLVM.Function)
    mem_kinds = if LLVM.version().major <= 15
        (
            LLVM.kind(LLVM.EnumAttribute("readnone")),
            LLVM.kind(LLVM.EnumAttribute("readonly")),
            LLVM.kind(LLVM.EnumAttribute("writeonly")),
            LLVM.kind(LLVM.EnumAttribute("argmemonly")),
        )
    else
        (LLVM.kind(LLVM.EnumAttribute("memory")),)
    end
    for attr in collect(LLVM.function_attributes(fn))
        if attr isa LLVM.EnumAttribute && LLVM.kind(attr) in mem_kinds
            return true
        end
    end
    return false
end

# Reactant intentionally skips linking libdevice.bc so MLIR's `libdevice-funcs-raise`
# can raise `@__nv_*` calls directly. Without bodies, LLVM treats external `@__nv_*`
# declarations as having arbitrary memory effects and refuses to CSE/hoist loads across
# them during GPUCompiler's optimization pipeline. Annotate declarations with their
# libdevice memory effects so LLVM can optimize across them.
function mark_libdevice_attributes!(mod::LLVM.Module)
    # LLVM >= 16 encodes MemoryEffects as 2 bits per IRMemLocation with ArgMem at bits 0..1
    # (NoModRef = 0, Ref = 1, Mod = 2) and all other locations 0 (NoModRef).
    legacy_mem = LLVM.version().major <= 15
    for fn in LLVM.functions(mod)
        LLVM.isdeclaration(fn) || continue
        fname = LLVM.name(fn)
        startswith(fname, "__nv_") || continue
        has_memory_attr(fn) && continue

        attrs = LLVM.function_attributes(fn)
        has_ptr_arg = any(p -> LLVM.value_type(p) isa LLVM.PointerType, LLVM.parameters(fn))
        # Check pointer-taking libdevice functions by name first: Julia's `ccall(..., llvmcall)`
        # lowers `Ptr{T}` arguments to integer (`i64`) parameters, where `argmem` would not
        # cover `inttoptr` accesses and `memory(none)` would miscompile the out-pointer writes.
        if fname in LIBDEVICE_ARGMEM_WRITEONLY
            if has_ptr_arg
                if legacy_mem
                    push!(attrs, LLVM.EnumAttribute("argmemonly"))
                    push!(attrs, LLVM.EnumAttribute("writeonly"))
                else
                    push!(attrs, LLVM.EnumAttribute("memory", 2))
                end
            end
        elseif fname in LIBDEVICE_ARGMEM_READONLY
            if has_ptr_arg
                if legacy_mem
                    push!(attrs, LLVM.EnumAttribute("argmemonly"))
                    push!(attrs, LLVM.EnumAttribute("readonly"))
                else
                    push!(attrs, LLVM.EnumAttribute("memory", 1))
                end
            end
        elseif !has_ptr_arg && !(LLVM.return_type(LLVM.function_type(fn)) isa LLVM.VoidType)
            if legacy_mem
                push!(attrs, LLVM.EnumAttribute("readnone"))
            else
                push!(attrs, LLVM.EnumAttribute("memory", 0))
            end
        else
            continue
        end
        push!(attrs, LLVM.EnumAttribute("nounwind"))
        push!(attrs, LLVM.EnumAttribute("willreturn"))
    end
    return nothing
end

# LLVM bitcode of a kernel, ready to be linked into an MLIR module.  This is a mutable
# struct so that it's hashed by identity when used as key of the per-module caches.
mutable struct KernelBitcode
    const bitcode::Vector{UInt8}
    const entryname::String
    const datalayout::String
end

# Kernels compiled with GPUCompiler, shared across all MLIR modules.  Compiling a kernel with
# GPUCompiler is expensive and, in current versions of Julia, leaks the whole LLVM module
# and context of the compilation (the native code descriptor returned by
# `jl_emit_native`/`jl_create_native` can't be freed), so we want to do it at most once per
# kernel, instead of once per MLIR module (e.g. at every eager kernel launch).
# NOTE: this is global mutable state, it must only be accessed while holding
# `CUDACore.cufunction_lock` (see the `CUDA.cufunction` overlay below): the lock inside
# `GPUCompiler.cached_compilation` alone isn't sufficient, as not all cache writes take it.
const KERNEL_BITCODE_CACHE = Dict{Any,KernelBitcode}()

# compile to LLVM bitcode
@static if isdefined(GPUCompiler, :invoke_compiler)
    compile(job) = GPUCompiler.invoke_compiler(_compile, job)
else
    compile(job) = _compile(job)
end

function _compile(job)
    # lower to PTX
    # TODO(#2240): on 1.9, this actually creates a context. cache those.
    return GPUCompiler.JuliaContext() do ctx
        mod, meta = GPUCompiler.compile(
            # :llvm, job; optimize=false, cleanup=false, validate=false, libraries=true
            :llvm,
            job;
            # :llvm, job; optimize=false, cleanup=false, validate=true, libraries=false
            # :llvm, job; optimize=false, cleanup=false, validate=false, libraries=false
        )

        try
            if !Reactant.precompiling()
                link_runtime!(mod, job)
            end
            entryname = LLVM.name(meta.entry)

            if Reactant.Compiler.DUMP_LLVMIR[]
                println("cuda.jl immediate IR\n", string(mod))
            end
            mark_libdevice_attributes!(mod)
            opt_level = 2
            # Raised kernels are converted to MLIR rather than PTX: optimize them without the
            # NVPTX target machine, whose unrolling/cost heuristics would otherwise make the
            # IR (and whether it can be raised) depend on whether the host LLVM has NVPTX.
            tm = if job.config.params.raising
                nothing
            else
                GPUCompiler.llvm_machine(job.config.target)
            end

            if isdefined(GPUCompiler, :current_job)
                prev_job = GPUCompiler.current_job
                GPUCompiler.current_job = job
            end

            try
                LLVM.@dispose pb = _PassBuilder() begin
                    register_gpucompiler_passes!(pb, job, meta)
                    LLVM.register!(pb, AddKernelStatePass())
                    LLVM.register!(pb, LowerKernelStatePass())
                    LLVM.register!(pb, CleanupKernelStatePass())

                    LLVM.add!(pb, _ModulePassManager()) do mpm
                        GPUCompiler.buildNewPMPipeline!(mpm, job, opt_level)
                    end
                    LLVM.run!(pb, mod, tm)
                end
                if Reactant.Compiler.DUMP_LLVMIR[]
                    println("cuda.jl pre vendor IR\n", string(mod))
                end

                LLVM.run!(LLVM.AlwaysInlinerPass(), mod, tm)

                GPUCompiler.optimize_module!(job, mod)
                if Reactant.Compiler.DUMP_LLVMIR[]
                    println("cuda.jl post vendor IR\n", string(mod))
                end
                LLVM.run!(GPUCompiler.DeadArgumentEliminationPass(), mod, tm)
            finally
                if isdefined(GPUCompiler, :current_job)
                    GPUCompiler.current_job = prev_job
                end
                # The target machine isn't owned by the LLVM context: dispose it explicitly,
                # otherwise it's leaked at every kernel compilation. There is none when
                # raising, or when LLVM was built without the NVPTX backend (macOS), where
                # llvm_machine returns nothing and the passes above run without one.
                tm === nothing || LLVM.dispose(tm)
            end

            for fname in ("gpu_report_exception", "gpu_signal_exception")
                if LLVM.haskey(LLVM.functions(mod), fname)
                    fn = LLVM.functions(mod)[fname]
                    insts = LLVM.Instruction[]
                    for u in LLVM.uses(fn)
                        push!(insts, LLVM.user(u))
                    end
                    for inst in insts
                        Reactant.Enzyme.Compiler.eraseInst(LLVM.parent(inst), inst)
                    end
                    Reactant.Enzyme.Compiler.eraseInst(mod, fn)
                end
            end

            errors = check_ir(job, mod, meta)
            unique!(errors)
            filter!(errors) do err
                (kind, bt, meta) = err
                if meta !== nothing
                    if kind == GPUCompiler.UNKNOWN_FUNCTION && startswith(meta, "__nv")
                        return false
                    end
                end
                return true
            end
            if Reactant.Compiler.DUMP_LLVMIR[]
                println("cuda.jl postopt IR\n", string(mod))
            end
            if !isempty(errors)
                throw(GPUCompiler.InvalidIRError(job, errors))
            end
            # LLVM.strip_debuginfo!(mod)
            dl = string(LLVM.datalayout(mod))
            # This is a bit weird since we're taking a module from julia's llvm into reactant's llvm version
            # so we serialize and reparse with the right llvm module api. Bitcode is used rather than
            # textual IR: the bitcode reader auto-upgrades constructs whose spelling changed between the
            # two LLVM versions (e.g. `llvm.loop.distribute.enable` metadata), whereas the .ll parser does
            # not, and mismatches there abort the process in the verifier.
            KernelBitcode(convert(Vector{UInt8}, mod), entryname, dl)
        finally
            # GPUCompiler 2's LLVM.jl 10 port hands ownership of the module to the caller
            @static if Reactant.GPUCOMPILER_2 && Reactant.LLVM_10
                LLVM.dispose(mod)
            end
        end
    end
end

# link the compiled kernel into the current MLIR module, return the name of the entry point
function link_into_current_module(compiled::KernelBitcode)
    modbc = compiled.bitcode
    mmodref = GC.@preserve modbc MLIR.API.ConvertLLVMBCToMLIR(
        pointer(modbc), length(modbc), MLIR.IR.current_context()
    )
    mmod = MLIR.IR.Module(mmodref)
    @assert mmod != C_NULL

    cur_module = MLIR.IR.current_module()
    linkRes = MLIR.API.LinkInModule(cur_module, mmod, compiled.entryname)

    dl = compiled.datalayout
    dl_attr_name = "llvm.data_layout"
    prevdlattr = MLIR.IR.getattr(MLIR.IR.Operation(cur_module), dl_attr_name)
    if !isnothing(prevdlattr)
        prevdl = String(prevdlattr)
        @assert prevdl == dl "data layout mismatch, tried compiling cuda kernels for different target machines?"
    else
        MLIR.IR.setattr!(MLIR.IR.Operation(cur_module), dl_attr_name, MLIR.IR.Attribute(dl))
    end

    return String(Reactant.TracedUtils.get_attribute_by_name(linkRes, "sym_name"))
end

# link into an executable kernel
function link(job, compiled)
    # load as an executable kernel object
    return compiled
end

function abi_sizeof(@nospecialize(x))
    return sizeof(typeof(x))
end
function abi_sizeof(@nospecialize(x::CuTracedArray))
    return sizeof(Ptr)
end
function abi_sizeof(@nospecialize(x::CUDA.CuDeviceArray))
    return sizeof(Ptr)
end

# Int8 rather than UInt8: these bytes become an llvm.mlir.constant of type
# !llvm.array<N x i8>, and llvm.mlir.constant requires the attribute's integer
# element type to match the result's. A UInt8 array yields tensor<Nxui8>, which
# the verifier rejects against i8.
function to_bytes(x)
    sz = abi_sizeof(x)
    ref = Ref(x)
    GC.@preserve ref begin
        ptr = Base.reinterpret(Ptr{Int8}, Base.unsafe_convert(Ptr{Cvoid}, ref))
        vec = Vector{Int8}(undef, sz)
        for i in 1:sz
            @inbounds vec[i] = Base.unsafe_load(ptr, i)
        end
        vec
    end
end

function Reactant.make_tracer(
    seen, @nospecialize(prev::CuTracedArray), @nospecialize(path), mode; kwargs...
)
    x = Base.unsafe_pointer_to_objref(Base.reinterpret(Ptr{Cvoid}, prev.ptr))
    x = x::TracedRArray
    Reactant.make_tracer(seen, x, path, mode; kwargs...)
    return prev
end

function Reactant.make_tracer(
    seen, @nospecialize(prev::CuTracedRNumber), @nospecialize(path), mode; kwargs...
)
    x = Base.unsafe_pointer_to_objref(Base.reinterpret(Ptr{Cvoid}, prev.ptr))
    x = x::TracedRNumber
    Reactant.make_tracer(seen, x, path, mode; kwargs...)
    return prev
end

function get_field_offset(T::Type, path)
    offset = 0
    current_type = T

    for field in path
        # Get the field index
        field_idx = if field isa Integer
            field
        else
            @assert field isa Symbol
            findfirst(==(field), fieldnames(current_type))
        end
        if field_idx === nothing
            error(
                "Field $field not found in type $current_type, fieldnames=$(fieldnames(current_type)) T=$T path=$path",
            )
        end

        # Add the offset of this field
        toffset = fieldoffset(current_type, field_idx)
        tcurrent_type = fieldtype(current_type, field_idx)
        offset += toffset

        # Update current_type to the field's type for next iteration
        current_type = tcurrent_type
    end

    return offset
end
function mlir_extract_roots_from_value!(
    val::MLIR.IR.Value,
    roots_ptr::MLIR.IR.Value,
    @nospecialize(argty::MLIR.IR.Type),
    @nospecialize(njlvaluet::MLIR.IR.Type)
)
    ctx = MLIR.IR.current_context()
    llvmptr = MLIR.IR.Type(MLIR.API.mlirLLVMPointerTypeGet(ctx, 0))
    count = 0
    # path uses Int32 for extractvalue position which takes Int32 array
    todo = [(Int32[], argty)]
    while !isempty(todo)
        path, ty = popfirst!(todo)
        if MLIR.API.mlirTypeIsALLVMPointerType(ty)
            addrspace = MLIR.API.mlirLLVMPointerTypeGetAddressSpace(ty)
            if 10 <= addrspace <= 12
                extr = MLIR.IR.result(
                    MLIR.Dialects.llvm.extractvalue(
                        val; res=ty, position=MLIR.IR.Attribute(Int32.(path))
                    ),
                    1,
                )
                gep_ptr = MLIR.IR.result(
                    MLIR.Dialects.llvm.getelementptr(
                        roots_ptr,
                        MLIR.IR.Value[];
                        res=llvmptr,
                        elem_type=njlvaluet,
                        rawConstantIndices=MLIR.IR.Attribute([Int32(0), Int32(count)]),
                    ),
                    1,
                )
                MLIR.Dialects.llvm.store(extr, gep_ptr)
                count += 1
                continue
            end
        end
        if MLIR.API.mlirTypeIsALLVMStructType(ty)
            numfields = MLIR.API.mlirLLVMStructTypeGetNumElementTypes(ty)
            for i in (numfields - 1):-1:0
                fty = MLIR.API.mlirLLVMStructTypeGetElementType(ty, i)
                npath = copy(path)
                push!(npath, Int32(i))
                pushfirst!(todo, (npath, MLIR.IR.Type(fty)))
            end
            continue
        end
    end
end

function _find_unadapted_traced(
    @nospecialize(T::Type), seen::Set{Any}=Set{Any}(), path::String=""
)
    T isa UnionAll && return nothing
    # A type passed as an argument (`Type{Float32}`) is a constant: GPUCompiler drops it
    # from the kernel
    Core.Compiler.isconstType(T) && return nothing
    T in seen && return nothing
    push!(seen, T)
    T <: TracedRNumber && return isempty(path) ? "<arg>" : path
    T <: TracedRArray && return isempty(path) ? "<arg>" : path
    isbitstype(T) && return nothing
    n = fieldcount(T)
    n == 0 && return nothing
    fnames = fieldnames(T)
    for i in 1:n
        FT = fieldtype(T, i)
        fname = fnames[i]
        subpath = isempty(path) ? string(fname) : "$path.$fname"
        !isconcretetype(FT) && return (subpath, FT)
        FT === T && continue  # avoid infinite recursion on self-referential types
        result = _find_unadapted_traced(FT, seen, subpath)
        result !== nothing && return result
    end
    return nothing
end

# Mirror of GPUCompiler's explain_nonisbits: recursively list non-isbits fields.
function _explain_nonbitstype(@nospecialize(dt), depth=1; maxdepth=10)
    depth > maxdepth && return ""
    try
        fieldcount(dt)
    catch
        return ""
    end
    msg = ""
    for (ft, fn) in zip(fieldtypes(dt), fieldnames(dt))
        if !isbitstype(ft)
            msg *= "  "^depth * ".$fn is of type $ft which is not isbits.\n"
            msg *= _explain_nonbitstype(ft, depth + 1)
        end
    end
    return msg
end

@noinline function _throw_unadapted_traced_error(@nospecialize(T::Type), bad)
    if bad isa Tuple  # (path, non-concrete-type)
        path, FT = bad
        explanation = _explain_nonbitstype(T)
        error("""passing non-bitstype argument
               Argument to your kernel function is of type $T, which is not a bitstype:
               $(isempty(explanation) ? "" : explanation)
               Field .$path has declared type $FT, which is not a concrete type \
(it is a UnionAll / abstract type). Julia stores abstract-typed struct fields as \
GC-managed heap pointers that cannot be represented in a GPU kernel.

               Only bitstypes, which are "plain data" types that are immutable and \
contain no references to other values, can be used in GPU kernels.
               For more information, see the `Base.isbitstype` function.

               Fix: replace the abstract field type with its concrete parametric form \
(e.g. use `$(nameof(FT)){I}` instead of `$(nameof(FT))` in the struct definition).""")
    end

    # bad is a path String: a TracedRNumber/TracedRArray was not adapted
    return error(
        """
      GPU kernel argument of type $T contains an unadapted traced value at field: $bad

      All TracedRNumber/TracedRArray must have been replaced by their
      CuTracedRNumber/CuTracedArray counterparts. A surviving traced value means
      some struct in the hierarchy is missing `Adapt.@adapt_structure`, so its fields
      were not recursed into during GPU adaptation.

      Fix: add `Adapt.@adapt_structure <StructName>` to the struct that contains the
      field at the path above.
  """
    )
end

function _check_no_traced_in_kernel_arg(@nospecialize(T::Type))
    bad = _find_unadapted_traced(T)
    bad === nothing && return nothing
    return invokelatest(_throw_unadapted_traced_error, T, bad)
end

# Emit the `ptx_kernelcc` function which takes the buffers as arguments, builds the kernel
# arguments and calls the kernel `fname`.  Returns the name of the wrapper.
function emit_kernel_wrapper(
    mod,
    gpufunc,
    fname,
    allargs,
    argbytes,
    ptr_stores,
    wrapper_tys,
    has_cast_float_type,
    bfloat16_compile_type,
)
    ctx = MLIR.IR.current_context()
    sym_name = String(gensym("call_$fname"))
    CConv = MLIR.IR.Attribute(
        MLIR.API.mlirLLVMCConvAttrGet(ctx, MLIR.API.MlirLLVMCConvPTX_Kernel)
    )
    voidty = MLIR.IR.Type(MLIR.API.mlirLLVMVoidTypeGet(ctx))
    wrapftype = MLIR.IR.Type(
        MLIR.API.mlirLLVMFunctionTypeGet(voidty, length(wrapper_tys), wrapper_tys, false)
    )
    wrapfunc = MLIR.IR.@with_block MLIR.IR.body(mod) begin
        MLIR.Dialects.llvm.func(;
            sym_name,
            sym_visibility=MLIR.IR.Attribute("private"),
            function_type=wrapftype,
            body=MLIR.IR.Region(),
            CConv,
        )
    end
    wrapbody = MLIR.IR.Block(wrapper_tys, [MLIR.IR.Location() for _ in wrapper_tys])
    push!(MLIR.IR.region(wrapfunc, 1), wrapbody)
    if has_cast_float_type
        MLIR.IR.setattr!(
            wrapfunc, "enzymexla.float_type", MLIR.IR.Attribute(MLIR.IR.Type(BFloat16))
        )
        MLIR.IR.setattr!(
            wrapfunc,
            "enzymexla.src_float_type",
            MLIR.IR.Attribute(MLIR.IR.Type(bfloat16_compile_type)),
        )
    end
    for i in 1:length(wrapper_tys)
        MLIR.API.ReactantFuncSetArgAttr(
            wrapfunc,
            (i - 1),
            Base.unsafe_convert(MLIR.API.MlirStringRef, "llvm.noalias"),
            MLIR.IR.UnitAttribute(),
        )
    end

    wrapargs = MLIR.IR.Value[]

    gpu_function_type = MLIR.IR.Type(
        Reactant.TracedUtils.get_attribute_by_name(gpufunc, "function_type")
    )

    trueidx = 1
    allocs = Union{Tuple{MLIR.IR.Value,MLIR.IR.Type,Int},Nothing}[]

    llvmptr = MLIR.IR.Type(MLIR.API.mlirLLVMPointerTypeGet(ctx, 0))
    i8 = MLIR.IR.Type(UInt8)
    # `inline_roots_type` converts Julia types to LLVM types, which needs a context
    LLVM.@dispose llvm_ctx = LLVM.Context() begin
        for (a, val) in zip(allargs, argbytes)
            if val === nothing
                push!(allocs, nothing)
                continue
            end

            # TODO(#2240): check for only integer and explicitly non cutraced types
            MLIR.IR.@with_block wrapbody begin
                argty = MLIR.IR.Type(
                    MLIR.API.mlirLLVMFunctionTypeGetInput(gpu_function_type, trueidx - 1)
                )
                trueidx += 1
                jltyp = Core.Typeof(a)
                nroots = Enzyme.Compiler.inline_roots_type(jltyp)
                if nroots != 0
                    trueidx += 1
                end
                c1 = MLIR.IR.result(
                    MLIR.Dialects.llvm.mlir_constant(;
                        res=MLIR.IR.Type(Int64), value=MLIR.IR.Attribute(1)
                    ),
                    1,
                )
                alloc = MLIR.IR.result(
                    MLIR.Dialects.llvm.alloca(
                        c1; elem_type=MLIR.IR.Attribute(argty), res=llvmptr
                    ),
                    1,
                )
                push!(allocs, (alloc, argty, nroots))

                if has_cast_float_type
                    # The argument `a` has BFloat16 fields but the GPU function was
                    # compiled with a substitute type (e.g. Float32). We need to:
                    # 1. Create an alloca with the bf16 layout
                    # 2. Store the raw bf16 bytes into it
                    # 3. Load, walk the struct fields, extend bf16→f32, store into alloc
                    compile_float_ty = MLIR.IR.Type(bfloat16_compile_type)
                    bf16_float_ty = MLIR.IR.Type(BFloat16)
                    bf16_ty = _replace_float_in_llvm_type(
                        argty, compile_float_ty, bf16_float_ty
                    )

                    bf16_c1 = MLIR.IR.result(
                        MLIR.Dialects.llvm.mlir_constant(;
                            res=MLIR.IR.Type(Int64), value=MLIR.IR.Attribute(1)
                        ),
                        1,
                    )
                    bf16_alloc = MLIR.IR.result(
                        MLIR.Dialects.llvm.alloca(
                            bf16_c1; elem_type=MLIR.IR.Attribute(bf16_ty), res=llvmptr
                        ),
                        1,
                    )

                    sz = abi_sizeof(a)
                    array_ty = MLIR.IR.Type(
                        MLIR.API.mlirLLVMArrayTypeGet(MLIR.IR.Type(Int8), sz)
                    )
                    cdata = MLIR.IR.result(
                        MLIR.Dialects.llvm.mlir_constant(;
                            res=array_ty, value=MLIR.IR.DenseElementsAttribute(val)
                        ),
                        1,
                    )
                    MLIR.Dialects.llvm.store(cdata, bf16_alloc)

                    bf16_val = MLIR.IR.result(
                        MLIR.Dialects.llvm.load(bf16_alloc; res=bf16_ty), 1
                    )
                    converted_val = _convert_bf16_value(
                        bf16_val, bf16_ty, argty, bf16_float_ty, compile_float_ty
                    )
                    MLIR.Dialects.llvm.store(converted_val, alloc)
                else
                    sz = abi_sizeof(a)
                    array_ty = MLIR.IR.Type(
                        MLIR.API.mlirLLVMArrayTypeGet(MLIR.IR.Type(Int8), sz)
                    )
                    cdata = MLIR.IR.result(
                        MLIR.Dialects.llvm.mlir_constant(;
                            res=array_ty, value=MLIR.IR.DenseElementsAttribute(val)
                        ),
                        1,
                    )
                    MLIR.Dialects.llvm.store(cdata, alloc)
                end
            end
        end
    end

    for (argidx, kernelargidx, offset) in ptr_stores
        # Get the allocation corresponding to which arg we're doing
        alloc = allocs[kernelargidx][1]
        MLIR.IR.@with_block wrapbody begin
            ptr = MLIR.IR.result(
                MLIR.Dialects.llvm.getelementptr(
                    alloc,
                    MLIR.IR.Value[];
                    res=llvmptr,
                    elem_type=i8,
                    rawConstantIndices=MLIR.IR.Attribute([Int32(offset)]),
                ),
                1,
            )
            MLIR.Dialects.llvm.store(MLIR.IR.argument(wrapbody, argidx), ptr)
        end
    end

    MLIR.IR.@with_block wrapbody begin
        for arg in allocs
            if arg === nothing
                continue
            end
            alloc, argty, roots_count = arg
            argres = MLIR.IR.result(MLIR.Dialects.llvm.load(alloc; res=argty), 1)
            push!(wrapargs, argres)
            if roots_count != 0
                c1 = MLIR.IR.result(
                    MLIR.Dialects.llvm.mlir_constant(;
                        res=MLIR.IR.Type(Int64), value=MLIR.IR.Attribute(1)
                    ),
                    1,
                )
                jlvaluet = MLIR.IR.Type(MLIR.API.mlirLLVMPointerTypeGet(ctx, 10))
                njlvaluet = MLIR.IR.Type(
                    MLIR.API.mlirLLVMArrayTypeGet(jlvaluet, roots_count)
                )
                roots_ptr = MLIR.IR.result(
                    MLIR.Dialects.llvm.alloca(
                        c1; elem_type=MLIR.IR.Attribute(njlvaluet), res=llvmptr
                    ),
                    1,
                )

                mlir_extract_roots_from_value!(argres, roots_ptr, argty, njlvaluet)
                push!(wrapargs, roots_ptr)
            end
        end
        nargs = MLIR.IR.nargs(MLIR.IR.first_block(MLIR.IR.region(gpufunc, 1)))
        if length(wrapargs) != nargs
            error(
                "detected ABI breakage, please open an issue on https://github.com/EnzymeAD/Reactant.jl/issues/new with instructions on how to reproduce.",
            )
        end

        MLIR.Dialects.llvm.call(
            wrapargs,
            MLIR.IR.Value[];
            callee=MLIR.IR.FlatSymbolRefAttribute(Base.String(fname)),
            op_bundle_sizes=MLIR.IR.Attribute(Int32[]),
        )
        MLIR.Dialects.llvm.return_(nothing)
    end

    return sym_name
end

Reactant.@reactant_overlay function (func::LLVMFunc{F,tt})(
    args...;
    convert=Val(true),
    blocks::CuDim=1,
    threads::CuDim=1,
    cooperative::Bool=false,
    shmem::Integer=0,
    clustersize::CuDim=1,
    dependent::Bool=false,
    stream=nothing,
) where {F,tt}
    for (option, used) in (
        :cooperative => cooperative,
        :clustersize => prod(Tuple(clustersize)) != 1,
        :dependent => dependent,
    )
        used && throw(
            ArgumentError(
                "`@cuda` option `$option` isn't supported in functions compiled by Reactant",
            ),
        )
    end
    # XLA chooses the stream
    call_with_native(warn_ignored_option, :stream, stream)

    blockdim = CUDA.CuDim3(blocks)
    threaddim = CUDA.CuDim3(threads)
    mod = MLIR.IR.current_module()

    if convert == Val(true)
        args = recudaconvert.(args)
    end

    for arg in Any[func.f, args...]
        _check_no_traced_in_kernel_arg(Core.Typeof(arg))
    end

    mlir_args = MLIR.IR.Value[]
    restys = MLIR.IR.Type[]
    operand_layouts = MLIR.IR.Attribute[]
    aliases = MLIR.IR.Attribute[]

    fname = func.entry

    wrapper_tys = MLIR.IR.Type[]
    ctx = MLIR.IR.current_context()
    cullvm_ty = MLIR.IR.Type(MLIR.API.mlirLLVMPointerTypeGet(ctx, 1))

    # linearize kernel arguments
    seen = Reactant.OrderedIdDict()
    kernelargsym = gensym("kernelarg")

    for (i, prev) in enumerate(Any[func.f, args...])
        Reactant.make_tracer(seen, prev, (kernelargsym, i), Reactant.NoStopTracedTrack)
    end
    bfloat16_compile_type = _bfloat16_compile_type()
    has_cast_float_type =
        bfloat16_compile_type !== BFloat16 && any(values(seen)) do arg
            (arg isa TracedRArray || arg isa TracedRNumber) &&
                Reactant.unwrapped_eltype(typeof(arg)) === BFloat16
        end

    wrapper_tys = MLIR.IR.Type[]
    for arg in values(seen)
        if !(arg isa TracedRArray || arg isa TracedRNumber)
            continue
        end
        push!(wrapper_tys, cullvm_ty)
    end

    gpufunc = LLVM.@dispose symtab = MLIR.IR.SymbolTable(MLIR.IR.Operation(mod)) begin
        MLIR.IR.lookup(symtab, fname)
    end
    MLIR.IR.setattr!(
        gpufunc,
        "CConv",
        MLIR.IR.Attribute(MLIR.API.mlirLLVMCConvAttrGet(ctx, MLIR.API.MlirLLVMCConvC)),
    )

    allargs = Any[func.f, args...]
    # bytes of the kernel arguments, stored as constants in the wrapper. Ghost and
    # constant-type arguments are absent from the compiled kernel's signature, as in
    # GPUCompiler
    argbytes = Union{Vector{Int8},Nothing}[
        if Core.Compiler.isconstType(Core.Typeof(a)) || sizeof(a) == 0
            nothing
        else
            to_bytes(a)
        end for a in allargs
    ]

    # See `_to_kernel_buffer`. Kernels differentiated by `:kernelad` go through the same
    # affine conversion, so they need the same buffer types.
    raised_buffers = raising() || kernelad()

    # (wrapper argument index, kernel argument index, byte offset): the buffer passed as
    # wrapper argument is stored at that offset of the kernel argument
    ptr_stores = NTuple{3,Int}[]
    argidx = 1
    for arg in values(seen)
        if !(arg isa TracedRArray || arg isa TracedRNumber)
            continue
        end

        paths = get_paths(arg)
        arg = Reactant.TracedUtils.transpose_val(get_mlir_data(arg))
        if raised_buffers
            arg = _to_kernel_buffer(arg)
        end
        push!(restys, MLIR.IR.type(arg))
        push!(mlir_args, arg)
        # The transposed value is row-major, i.e. Julia's column-major memory order.
        # Pin it so XLA can't choose another layout for the kernel's buffers.
        if Reactant.Compiler.CONSTRAIN_LAYOUTS[]
            push!(
                operand_layouts,
                MLIR.IR.DenseIndexElementsAttribute(
                    collect(Int64, (ndims(MLIR.IR.type(arg)) - 1):-1:0)
                ),
            )
        end

        out_tup = Ref{Int64}(argidx - 1)
        push!(
            aliases,
            MLIR.IR.Attribute(
                GC.@preserve ctx out_tup MLIR.API.stablehloOutputOperandAliasGet(
                    ctx,
                    length(wrapper_tys) == 1 ? 0 : 1,
                    pointer_from_objref(out_tup),
                    argidx - 1,
                    0,
                    C_NULL,
                )
            ),
        )

        for p in paths
            p = p::Tuple
            if p[1] !== kernelargsym
                continue
            end
            # we need to now compute the offset in bytes of the path
            julia_arg = allargs[p[2]]
            ptail = p[3:end]
            src_offset = get_field_offset(typeof(julia_arg), ptail)

            offset = if has_cast_float_type
                get_field_offset(
                    _bfloat16_to_ft_type(typeof(julia_arg), bfloat16_compile_type),
                    ptail,
                )
            else
                src_offset
            end
            push!(ptr_stores, (argidx, p[2], offset))

            # The bytes at this location hold the address of the traced Julia object,
            # which is overwritten by the store of the buffer pointer: zero them so that
            # the wrapper doesn't depend on it and can be shared between launches.
            bytes = argbytes[p[2]]::Vector{Int8}
            bytes[(src_offset + 1):min(src_offset + sizeof(Ptr{Cvoid}), length(bytes))] .= 0
        end
        argidx += 1
    end

    # The wrapper only depends on the kernel, the kernel arguments (with the pointers to
    # the buffers zeroed out) and where the buffers are stored in them, so launches of the
    # same kernel with the same non-buffer arguments can share it.
    wrapper_key = (
        :kernel_wrapper,
        fname,
        map(Core.Typeof, allargs),
        argbytes,
        ptr_stores,
        has_cast_float_type,
        bfloat16_compile_type,
    )
    sym_name = get!(llvm_compiler_cache(mod), wrapper_key) do
        emit_kernel_wrapper(
            mod,
            gpufunc,
            fname,
            allargs,
            argbytes,
            ptr_stores,
            wrapper_tys,
            has_cast_float_type,
            bfloat16_compile_type,
        )
    end

    output_operand_aliases = MLIR.IR.Attribute(aliases)

    blk_operands = MLIR.IR.Value[]
    for idx in
        (blockdim.x, blockdim.y, blockdim.z, threaddim.x, threaddim.y, threaddim.z, shmem)
        push!(
            blk_operands,
            get_mlir_data(Reactant.promote_to(Reactant.TracedRNumber{Int}, idx)),
        )
    end

    @assert length(restys) == length(aliases)
    call = MLIR.Dialects.enzymexla.kernel_call(
        blk_operands...;
        inputs=mlir_args,
        result_0=restys,
        fn=MLIR.IR.FlatSymbolRefAttribute(sym_name),
        operand_layouts=if Reactant.Compiler.CONSTRAIN_LAYOUTS[]
            MLIR.IR.Attribute(operand_layouts)
        else
            nothing
        end,
        output_operand_aliases=MLIR.IR.Attribute(output_operand_aliases),
        xla_side_effect_free=MLIR.IR.UnitAttribute(),
        location=Reactant.Ops.mlir_stacktrace(
            "enzymexla.kernel_call", @__FILE__, @__LINE__
        ),
    )
    if has_cast_float_type
        MLIR.IR.setattr!(call, "cast_float_type", MLIR.IR.UnitAttribute())
    end

    argidx = 1
    for arg in values(seen)
        if !(arg isa TracedRArray || arg isa TracedRNumber)
            continue
        end
        res = MLIR.IR.result(call, argidx)
        T = Reactant.unwrapped_eltype(typeof(arg))
        if raised_buffers
            res = _from_kernel_buffer(res, T)
        end
        set_mlir_data!(arg, Reactant.TracedUtils.transpose_val(res))
        argidx += 1
    end
end

# A raised kernel's buffers are typed by the operands the kernel is called with,
# but the kernel itself moves values of its LLVM types: a complex number as its
# `[2 x T]` aggregate, an unsigned integer as a signless one. A store through a
# view of another element type than its buffer's is not written back when
# raising, so hand the kernel each buffer as what it moves:
#   - a complex buffer as the interleaved reals it is in memory (a trailing
#     dimension of 2 in row-major order), whose fields the kernel accesses one
#     by one;
#   - an unsigned integer buffer as its signless bits.
function _to_kernel_buffer(val::MLIR.IR.Value)
    ty = MLIR.IR.type(val)
    ety = eltype(ty)
    shape = collect(Int64, size(ty))
    if MLIR.IR.iscomplex(ety)
        rty = eltype(ety)
        parts = MLIR.IR.Value[]
        for part in (MLIR.Dialects.stablehlo.real, MLIR.Dialects.stablehlo.imag)
            v = MLIR.IR.result(part(val; result=MLIR.IR.TensorType(shape, rty)), 1)
            v = MLIR.IR.result(
                MLIR.Dialects.stablehlo.reshape(
                    v; result_0=MLIR.IR.TensorType([shape..., 1], rty)
                ),
                1,
            )
            push!(parts, v)
        end
        return MLIR.IR.result(
            MLIR.Dialects.stablehlo.concatenate(parts; dimension=length(shape)), 1
        )
    elseif MLIR.IR.isinteger(ety) && MLIR.IR.isunsigned(ety)
        sty = MLIR.IR.Type(
            MLIR.API.mlirIntegerTypeGet(MLIR.IR.current_context(), MLIR.IR.bitwidth(ety))
        )
        return MLIR.IR.result(
            MLIR.Dialects.stablehlo.bitcast_convert(
                val; result_0=MLIR.IR.TensorType(shape, sty)
            ),
            1,
        )
    end
    return val
end

# The inverse of `_to_kernel_buffer`, back to a buffer of `T`.
function _from_kernel_buffer(val::MLIR.IR.Value, ::Type{T}) where {T}
    ty = MLIR.IR.type(val)
    ety = eltype(ty)
    full = collect(Int64, size(ty))
    if T <: Complex
        shape = full[1:(end - 1)]
        parts = MLIR.IR.Value[]
        for k in 0:1
            start = zeros(Int64, length(full))
            start[end] = k
            limit = copy(full)
            limit[end] = k + 1
            v = MLIR.IR.result(
                MLIR.Dialects.stablehlo.slice(
                    val;
                    result_0=MLIR.IR.TensorType([shape..., 1], ety),
                    start_indices=MLIR.IR.DenseArrayAttribute(start),
                    limit_indices=MLIR.IR.DenseArrayAttribute(limit),
                    strides=MLIR.IR.DenseArrayAttribute(ones(Int64, length(full))),
                ),
                1,
            )
            v = MLIR.IR.result(
                MLIR.Dialects.stablehlo.reshape(v; result_0=MLIR.IR.TensorType(shape, ety)),
                1,
            )
            push!(parts, v)
        end
        return MLIR.IR.result(
            MLIR.Dialects.stablehlo.complex(
                parts[1], parts[2]; result=MLIR.IR.TensorType(shape, MLIR.IR.Type(T))
            ),
            1,
        )
    elseif T <: Unsigned
        return MLIR.IR.result(
            MLIR.Dialects.stablehlo.bitcast_convert(
                val; result_0=MLIR.IR.TensorType(full, MLIR.IR.Type(T))
            ),
            1,
        )
    end
    return val
end

_bfloat16_compile_type() = raising() ? Reactant.Compiler.BFLOAT16_COMPILE_TYPE[] : BFloat16

function _bfloat16_to_ft_type(@nospecialize(T), @nospecialize(FT))
    T === BFloat16 && return FT
    T isa DataType || return T
    isempty(T.parameters) && return T
    new_params = Any[_bfloat16_to_ft_type(p, FT) for p in T.parameters]
    all(p1 === p2 for (p1, p2) in zip(T.parameters, new_params)) && return T
    return T.name.wrapper{new_params...}
end

function _substitute_bfloat16_tt(@nospecialize(tt::Type{<:Tuple}), @nospecialize(FT))
    new_params = Any[_bfloat16_to_ft_type(T, FT) for T in tt.parameters]
    return Tuple{new_params...}
end

"""
    _replace_float_in_llvm_type(ty, src_float_ty, tgt_float_ty)

Recursively walk an LLVM type and replace `src_float_ty` with `tgt_float_ty`.
Handles struct types and array types.
"""
function _replace_float_in_llvm_type(
    ty::MLIR.IR.Type, src_float_ty::MLIR.IR.Type, tgt_float_ty::MLIR.IR.Type
)
    ty == src_float_ty && return tgt_float_ty
    if MLIR.API.mlirTypeIsALLVMStructType(ty)
        n = MLIR.API.mlirLLVMStructTypeGetNumElementTypes(ty)
        field_types = MLIR.IR.Type[
            _replace_float_in_llvm_type(
                MLIR.IR.Type(MLIR.API.mlirLLVMStructTypeGetElementType(ty, i - 1)),
                src_float_ty,
                tgt_float_ty,
            ) for i in 1:n
        ]
        if all(
            field_types[i] ==
            MLIR.IR.Type(MLIR.API.mlirLLVMStructTypeGetElementType(ty, i - 1)) for i in 1:n
        )
            return ty
        end
        ctx = MLIR.IR.current_context()
        is_packed = MLIR.API.mlirLLVMStructTypeIsPacked(ty)
        return MLIR.IR.Type(
            MLIR.API.mlirLLVMStructTypeLiteralGet(ctx, n, field_types, is_packed)
        )
    elseif MLIR.API.mlirTypeIsALLVMArrayType(ty)
        elem_ty = MLIR.IR.Type(MLIR.API.mlirLLVMArrayTypeGetElementType(ty))
        new_elem_ty = _replace_float_in_llvm_type(elem_ty, src_float_ty, tgt_float_ty)
        if new_elem_ty == elem_ty
            return ty
        end
        num_elems = MLIR.API.mlirLLVMArrayTypeGetNumElements(ty)
        return MLIR.IR.Type(MLIR.API.mlirLLVMArrayTypeGet(new_elem_ty, num_elems))
    end
    return ty
end

"""
    _convert_bf16_value(src_val, src_ty, tgt_ty, src_float_ty, tgt_float_ty)

Recursively walk an LLVM value, converting float fields from `src_float_ty` to
`tgt_float_ty` using arith.extf. Returns a new value of type `tgt_ty`.
"""
function _convert_bf16_value(
    src_val::MLIR.IR.Value,
    src_ty::MLIR.IR.Type,
    tgt_ty::MLIR.IR.Type,
    src_float_ty::MLIR.IR.Type,
    tgt_float_ty::MLIR.IR.Type,
)
    src_ty == tgt_ty && return src_val
    if src_ty == src_float_ty
        src_width = MLIR.API.mlirFloatTypeGetWidth(src_float_ty)
        tgt_width = MLIR.API.mlirFloatTypeGetWidth(tgt_float_ty)
        if tgt_width > src_width
            return MLIR.IR.result(MLIR.Dialects.llvm.fpext(src_val; res=tgt_float_ty), 1)
        elseif tgt_width < src_width
            return MLIR.IR.result(MLIR.Dialects.llvm.fptrunc(src_val; res=tgt_float_ty), 1)
        else
            return MLIR.IR.result(MLIR.Dialects.llvm.fptrunc(src_val; res=tgt_float_ty), 1)
        end
    end
    if MLIR.API.mlirTypeIsALLVMStructType(src_ty)
        n = MLIR.API.mlirLLVMStructTypeGetNumElementTypes(src_ty)
        tgt_val = MLIR.IR.result(MLIR.Dialects.llvm.mlir_undef(; res=tgt_ty), 1)
        for i in 0:(n - 1)
            field_src_ty = MLIR.IR.Type(
                MLIR.API.mlirLLVMStructTypeGetElementType(src_ty, i)
            )
            field_tgt_ty = MLIR.IR.Type(
                MLIR.API.mlirLLVMStructTypeGetElementType(tgt_ty, i)
            )
            field_val = MLIR.IR.result(
                MLIR.Dialects.llvm.extractvalue(
                    src_val; res=field_src_ty, position=MLIR.IR.Attribute(Int64[i])
                ),
                1,
            )
            converted = _convert_bf16_value(
                field_val, field_src_ty, field_tgt_ty, src_float_ty, tgt_float_ty
            )
            tgt_val = MLIR.IR.result(
                MLIR.Dialects.llvm.insertvalue(
                    tgt_val, converted; res=tgt_ty, position=MLIR.IR.Attribute(Int64[i])
                ),
                1,
            )
        end
        return tgt_val
    elseif MLIR.API.mlirTypeIsALLVMArrayType(src_ty)
        num_elems = MLIR.API.mlirLLVMArrayTypeGetNumElements(src_ty)
        elem_src_ty = MLIR.IR.Type(MLIR.API.mlirLLVMArrayTypeGetElementType(src_ty))
        elem_tgt_ty = MLIR.IR.Type(MLIR.API.mlirLLVMArrayTypeGetElementType(tgt_ty))
        tgt_val = MLIR.IR.result(MLIR.Dialects.llvm.mlir_undef(; res=tgt_ty), 1)
        for i in 0:(num_elems - 1)
            elem_val = MLIR.IR.result(
                MLIR.Dialects.llvm.extractvalue(
                    src_val; res=elem_src_ty, position=MLIR.IR.Attribute(Int64[i])
                ),
                1,
            )
            converted = _convert_bf16_value(
                elem_val, elem_src_ty, elem_tgt_ty, src_float_ty, tgt_float_ty
            )
            tgt_val = MLIR.IR.result(
                MLIR.Dialects.llvm.insertvalue(
                    tgt_val, converted; res=tgt_ty, position=MLIR.IR.Attribute(Int64[i])
                ),
                1,
            )
        end
        return tgt_val
    end
    return src_val
end

struct ReactantCUDACompilerParams <: CUDACore.AbstractCUDACompilerParams
    parent::CUDACore.CUDACompilerParams
    raising::Bool
end

const ReactantCUDAJob = GPUCompiler.CompilerJob{
    GPUCompiler.PTXCompilerTarget,ReactantCUDACompilerParams
}
GPUCompiler.can_vectorize(job::ReactantCUDAJob) = !job.config.params.raising

@static if isdefined(GPUCompiler, :FrozenWorld)
    const initialization_world = GPUCompiler.FrozenWorld()
    GPUCompiler.compiler_world(@nospecialize(job::ReactantCUDAJob)) = initialization_world
end

# GPUCompiler 2 describes the references to Julia values in the IR with relocation records,
# which the runtime library and the IR validation take too. GPUCompiler 1 resolved them into
# the IR right away.
@static if Reactant.GPUCOMPILER_2
    # The kernel's IR is linked into the MLIR module rather than loaded by CUDA.jl, so
    # resolve the references into the IR, instead of the patchable globals CUDA.jl uses.
    GPUCompiler.relocation_lowering(@nospecialize(job::ReactantCUDAJob)) = :bake

    function link_runtime!(mod, job)
        runtime, runtime_relocs = GPUCompiler.load_runtime(job)
        LLVM.link!(mod, runtime)
        GPUCompiler.apply_relocations!(mod, runtime_relocs)
        return nothing
    end

    function check_ir(job, mod, meta)
        return GPUCompiler.check_ir!(job, GPUCompiler.IRError[], mod, meta.relocations)
    end
else
    function link_runtime!(mod, job)
        LLVM.link!(mod, GPUCompiler.load_runtime(job))
        return nothing
    end

    function check_ir(job, mod, meta)
        return GPUCompiler.check_ir!(job, GPUCompiler.IRError[], mod)
    end
end

function GPUCompiler.optimization_options(job::ReactantCUDAJob)
    raising = job.config.params.raising
    return (; instcombine=!raising, fastmath=!raising, aggressiveinstcombine=!raising)
end

@static if isdefined(GPUCompiler, :method_tables)
    function GPUCompiler.method_tables(@nospecialize(job::ReactantCUDAJob))
        base = invoke(GPUCompiler.method_tables, Tuple{CUDACore.AnyCUDAJob}, job)
        return job.config.params.raising ? (REACTANT_CUDA_METHOD_TABLE, base...) : base
    end
else
    # GPUCompiler 1 keys its inference cache token on `method_table(job)` rather than
    # `job.config.params`, so raising and non-raising jobs need distinct tables there.
    @static if !Reactant.GPUCOMPILER_2
        function GPUCompiler.method_table(@nospecialize(job::ReactantCUDAJob))
            return if job.config.params.raising
                REACTANT_CUDA_METHOD_TABLE
            else
                CUDACore.method_table
            end
        end
    end
    function GPUCompiler.method_table_view(@nospecialize(job::ReactantCUDAJob))
        pview = GPUCompiler.get_method_table_view(job.world, CUDACore.method_table)
        return if job.config.params.raising
            GPUCompiler.StackedMethodTable(job.world, REACTANT_CUDA_METHOD_TABLE, pview)
        else
            pview
        end
    end
end

function Base.getproperty(RCP::ReactantCUDACompilerParams, field::Symbol)
    if field == :parent || field == :raising
        return getfield(RCP, field)
    else
        return Base.getproperty(getfield(RCP, :parent), field)
    end
end

# The target to compile a kernel for. It decides what `compute_capability()` returns on the
# device, and with that which instructions CUDA.jl uses or refuses.
function kernel_target(arch=nothing, ptx=nothing)
    # Raised kernels become tensor operations, and `:kernelad` ones are converted to affine
    # like them. Whether that works shouldn't depend on the GPU, so they don't get to use
    # instructions of newer chips.
    portable = raising() || kernelad()
    target =
        portable ? Reactant.Compiler.PORTABLE_CUDA_TARGET : Reactant.Compiler.cuda_target()
    if arch !== nothing || ptx !== nothing
        target == Reactant.Compiler.PORTABLE_CUDA_TARGET && throw(
            ArgumentError(
                "`@cuda` options `arch` and `ptx` are only supported for kernels that run " *
                "unchanged on a CUDA GPU, not for ones that are raised, compiled with " *
                "`optimize=:kernelad`, or run on another backend",
            ),
        )
        target = requested_target(target, arch, ptx)
    end
    @static if CUVERSION == 5
        # GPUCompiler then hands the target to Julia's LLVM, which may be too old to know it.
        support = CUDA.llvm_compat()
        cap = maximum(filter(<=(target.cap), support.cap))
        ptx = maximum(filter(<=(target.ptx), support.ptx))
        target = Reactant.Compiler.CUDATarget(cap, ptx, :baseline)
    end
    return target
end

# Kernels are always assembled for the GPU they run on, `device`, so the requested target can
# be any that `device` runs the PTX of.
function requested_target(device, arch, ptx)
    (; cap, feature_set) = device
    if arch !== nothing
        cap, feature_set = @static if CUVERSION == 6
            sm = CUDACore.SMVersion(arch)
            VersionNumber(sm.major, sm.minor), sm.feature_set
        else
            arch, :baseline
        end
        compatible = if feature_set === :arch
            cap == device.cap && device.feature_set === :arch
        elseif feature_set === :family
            cap.major == device.cap.major && cap <= device.cap
        else
            cap <= device.cap
        end
        compatible || throw(
            ArgumentError(
                "a kernel compiled for `arch=$arch` can't run on this GPU, which is " *
                "$(Reactant.Compiler.cubinChip(device.cap.major, device.cap.minor))",
            ),
        )
    end
    if ptx !== nothing
        ptx <= device.ptx ||
            throw(ArgumentError("PTX $ptx isn't supported, the newest is $(device.ptx)"))
    else
        ptx = device.ptx
    end
    return Reactant.Compiler.CUDATarget(cap, ptx, feature_set)
end

# For options that can be ignored without changing what a kernel computes. Printing waits for
# IO, which crashes when that code is rewritten by Reactant: call this with `call_with_native`.
function warn_ignored_option(option, value)
    value === nothing ||
        @warn "`@cuda` option `$option` is ignored in functions compiled by Reactant" maxlog =
            1 _id = option
    return nothing
end

Reactant.@reactant_overlay function CUDA.cufunction(
    f::F,
    tt::TT=Tuple{};
    kernel=true,
    name=nothing,
    always_inline=false,
    arch=nothing,
    cap=nothing, # the old name of `arch`
    ptx=nothing,
    minthreads=nothing,
    maxthreads=nothing,
    maxregs=nothing,
    blocks_per_sm=nothing,
    target_kwargs...,
) where {F,TT}
    # `minthreads` and `maxthreads` have nothing to add: kernels are assembled for the exact
    # block size they are launched with.
    call_with_native(warn_ignored_option, :maxregs, maxregs)
    call_with_native(warn_ignored_option, :blocks_per_sm, blocks_per_sm)
    target = kernel_target(something(arch, cap, Some(nothing)), ptx)
    res = Base.@lock CUDACore.cufunction_lock begin
        # compile the function
        cache = llvm_compiler_cache(MLIR.IR.current_module())
        effective_tt = _substitute_bfloat16_tt(tt, _bfloat16_compile_type())
        source = GPUCompiler.methodinstance(F, effective_tt)
        (; cap, ptx, feature_set) = target

        params = if CUVERSION == 6
            sm = CUDACore.SMVersion(cap.major, cap.minor, feature_set)
            CUDACore.CUDACompilerParams(; sm, ptx)
        else
            CUDACore.CUDACompilerParams(; cap, ptx)
        end

        config = GPUCompiler.CompilerConfig(
            # As in CUDA.jl, other options go to the target, which rejects unknown ones
            GPUCompiler.PTXCompilerTarget(;
                cap, ptx, feature_set, debuginfo=false, target_kwargs...
            ),
            # Kernels differentiated by `:kernelad` are converted to affine like raised
            # ones, so compile them the same way (e.g. without vectorization)
            ReactantCUDACompilerParams(params, raising() || kernelad());
            kernel,
            name,
            always_inline,
            optimize=false,
            cleanup=false,
            validate=false,
            libraries=false,
        )
        # While precompiling, the runtime library isn't linked in, don't let those kernels
        # end up in the global cache.
        bitcode_cache =
            Reactant.precompiling() ? Dict{Any,KernelBitcode}() : KERNEL_BITCODE_CACHE
        compiled = GPUCompiler.cached_compilation(
            bitcode_cache, source, config, compile, link
        )
        entry = get!(() -> link_into_current_module(compiled), cache, compiled)
        LLVMFunc{source.specTypes.parameters[1],source.specTypes}(f, entry)
    end
    return res
end

Base.@nospecializeinfer function Reactant.traced_type_inner(
    @nospecialize(A::Type{<:CuTracedArray}),
    seen,
    @nospecialize(mode::Reactant.TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    return A
end

Base.@nospecializeinfer function Reactant.traced_type_inner(
    @nospecialize(A::Type{<:CuTracedRNumber}),
    seen,
    @nospecialize(mode::Reactant.TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    return A
end

Base.@nospecializeinfer function Reactant.traced_type_inner(
    @nospecialize(A::Type{<:CUDA.CuArray}),
    seen,
    mode::Reactant.TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    T = eltype(A)
    N = ndims(A)
    if mode == Reactant.ArrayToConcrete && T <: Reactant.ReactantPrimitive
        if runtime isa Val{:PJRT}
            return Reactant.ConcretePJRTArray{T,N,Reactant._unwrap_val(ndevices)}
        elseif runtime isa Val{:IFRT}
            return Reactant.ConcreteIFRTArray{T,N}
        end
        error("Unsupported runtime $runtime")
    else
        TT = Reactant.traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
        TT === T && return A
        return Array{
            Reactant.traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime),N
        }
    end
end

function Reactant.make_tracer(
    seen,
    @nospecialize(prev::CUDA.CuArray),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Reactant.Sharding.NoSharding()),
    @nospecialize(runtime),
    kwargs...,
)
    RT = Core.Typeof(prev)
    # TODO(#2231): If someone wants to shard the same array with different shardings, we need to
    #      somehow handle this correctly... Right now we just use the first sharding.
    if haskey(seen, prev)
        return seen[prev]
    end
    if mode == Reactant.ArrayToConcrete && eltype(RT) <: Reactant.ReactantPrimitive
        if runtime isa Val{:PJRT}
            return seen[prev] = Reactant.ConcretePJRTArray(Array(prev); sharding)
        elseif runtime isa Val{:IFRT}
            return seen[prev] = Reactant.ConcreteIFRTArray(Array(prev); sharding)
        end
        error("Unsupported runtime $runtime")
    end
    TT = Reactant.traced_type(eltype(RT), Val(mode), track_numbers, sharding, runtime)
    if TT === eltype(RT)
        return prev
    end
    newa = Array{TT,ndims(RT)}(undef, size(prev))
    seen[prev] = newa
    same = true
    for I in eachindex(prev)
        if isassigned(prev, I)
            pv = prev[I]
            nv = Reactant.make_tracer(
                seen,
                pv,
                append_path(path, I),
                mode;
                track_numbers,
                sharding=Base.getproperty(sharding, I),
                runtime,
                kwargs...,
            )
            if pv !== nv
                same = false
            end
            @inbounds newa[I] = nv
        end
    end
    if same
        seen[prev] = prev
        return prev
    end
    return newa
end

@inline function Reactant.Ops.__construct_cuda_julia_buffer(::Type{T}, shape, ptr) where {T}
    return unsafe_wrap(CUDA.CuArray, reinterpret(CUDA.CuPtr{T}, UInt(ptr)), shape)
end

const CUDA_SUPPORTS_BORROWED_STREAMS = hasmethod(
    Base.unsafe_wrap, Tuple{Type{CUDACore.CuStream},CUDACore.CUstream}
)

# Make the work submitted to `waiter` from now on wait for the work submitted to
# `source` so far, without blocking the host. `cuStreamWaitEvent` only waits on the
# recording made before it was called, so `event` can be re-recorded afterwards.
function cuda_stream_wait(waiter, source, event)
    @static if CUDA_SUPPORTS_BORROWED_STREAMS
        CUDACore.record(event, source)
        CUDACore.wait(event, waiter)
    else
        CUDACore.cuEventRecord(event, source)
        CUDACore.cuStreamWaitEvent(waiter, event, 0)
    end
    return nothing
end

# Fork the task-local CUDA.jl stream off XLA's stream for the duration of a
# `julia_callback`, and join it back afterwards, so that neither the host nor the
# rest of XLA's stream has to wait on a full synchronization.
function Reactant.Ops.__with_cuda_stream_fork(
    f::F, xla_stream_ptr::Ptr{Cvoid}, args::Vararg{Any,N}
) where {F,N}
    xla_stream = @static if CUDA_SUPPORTS_BORROWED_STREAMS
        unsafe_wrap(CUDACore.CuStream, CUDACore.CUstream(xla_stream_ptr))
    else
        CUDACore.CUstream(xla_stream_ptr)
    end
    julia_stream = CUDACore.stream()
    event = CUDACore.CuEvent(CUDACore.EVENT_DISABLE_TIMING)

    cuda_stream_wait(julia_stream, xla_stream, event)
    try
        return f(args...)
    finally
        cuda_stream_wait(xla_stream, julia_stream, event)
        # Destroying a pending event is fine: the driver releases it once it completes.
        finalize(event)
    end
end

# In Julia v1.11.3 precompiling this module caches bad code:
# <https://github.com/EnzymeAD/Reactant.jl/issues/614>.
@static if !Sys.isapple()
    @setup_workload begin
        Reactant.initialize_dialect()

        if Reactant.XLA.REACTANT_XLA_RUNTIME == "PJRT"
            client = Reactant.Accelerators.CPU.make_pjrt_client()
        elseif Reactant.XLA.REACTANT_XLA_RUNTIME == "IFRT"
            client = Reactant.Accelerators.CPU.make_ifrt_client()
        else
            error("Unsupported runtime: $(Reactant.XLA.REACTANT_XLA_RUNTIME)")
        end

        @compile_workload begin
            # On Windows, Julia v1.11 cannot link the pkgimage this workload
            # produces. Compiling a GPU kernel during precompilation leaves an
            # unmarked reference to the `jl_boxed_uint8_cache` runtime global in
            # the image, and since COFF has no import thunk for data, lld
            # rejects it:
            #     lld: error: undefined symbol: jl_boxed_uint8_cache
            # ReactantCUDAExt then fails to precompile and never loads at all.
            # Skipping the workload here only costs precompilation: any package
            # compiling a GPU kernel in its own workload hits this too, so the
            # actual fix has to come from Julia. The upper bound assumes that
            # fix ships in the next v1.11 patch release, so that precompilation
            # resumes on its own; raise it if it slips.
            @static if Reactant.precompilation_supported() &&
                VERSION != v"1.11.3" &&
                !(Sys.iswindows() && v"1.11" <= VERSION <= v"1.11.9")
                function square_kernel!(x)
                    i = CUDA.threadIdx().x
                    x[i] *= x[i]
                    return nothing
                end

                function square!(x)
                    CUDA.@cuda blocks = 1 threads = length(x) square_kernel!(x)
                    return nothing
                end
                y = Reactant.ConcreteRArray([2.0]; client)
                try
                    Reactant.@code_hlo optimize = false square!(y)
                catch e
                    if !(e isa ReactantPrecompilationException)
                        rethrow()
                    end
                end

                if y isa Reactant.ConcreteIFRTArray
                    Reactant.XLA.free_buffer(y.data.buffer)
                    y.data.buffer.buffer = C_NULL
                else
                    for dat in y.data
                        Reactant.XLA.free_buffer(dat.buffer)
                        dat.buffer.buffer = C_NULL
                    end
                end
            end
        end

        Reactant.XLA.free_client(client)
        Reactant.deinitialize_dialect()
    end
end

function __init__()
    # Required to unbreak with_profile
    delete!(ENV, "NVTX_INJECTION64_PATH")
    # Work around a Julia 1.12+ code-cache soundness bug in `add_codeinsts_to_jit!`
    # (`jl_get_ci_equiv` / `find_equivalent_cached_ci`, JuliaLang/julia#66101): when an
    # `@nospecialize` GPUCompiler wrapper is inferred without being JIT-compiled in the
    # current world (for example under `--code-coverage`, where precompiled CodeInstances
    # are discarded, during `@jit` on `NativeCompilerJob`), a subsequent
    # `CUDACore.invoke_frozen` call in `CUDACore`'s older initialization world can attach
    # native code compiled without `ReactantCUDAExt`'s methods onto the latest-world
    # `CodeInstance`. Precompiling these wrappers ensures their current-world
    # `CodeInstance`s already have native code before `CUDACore` compiles in its frozen
    # world.
    # TODO(#4087): Restrict this guard to Julia versions without JuliaLang/julia#66101
    # once the fix ships.
    @static if VERSION >= v"1.12-"
        precompile(GPUCompiler.get_interpreter, (GPUCompiler.CompilerJob,))
        precompile(GPUCompiler.method_table_view, (GPUCompiler.CompilerJob,))
        @static if isdefined(GPUCompiler, :method_tables)
            precompile(GPUCompiler.method_tables, (GPUCompiler.CompilerJob,))
        end
    end
    @static if isdefined(GPUCompiler, :FrozenWorld)
        GPUCompiler.freeze!(initialization_world)
    end
    return nothing
end

end # module ReactantCUDAExt
