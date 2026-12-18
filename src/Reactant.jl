module Reactant

using ReactantCore:
    ReactantCore,
    @annotate,
    @trace,
    annotate,
    within_compile,
    MissingTracedValue,
    materialize_traced_array,
    Periodic,
    Binomial

using LinearAlgebra: LinearAlgebra, RowMaximum, NoPivot
using Random: Random, AbstractRNG
using EnumX: @enumx
using Functors: Functors, @leaf

using Libdl: Libdl
using Reactant_jll: Reactant_jll
using LLVMOpenMP_jll: LLVMOpenMP_jll

using Adapt: Adapt, WrappedArray
using BFloat16s: BFloat16s, BFloat16
using GPUArraysCore: GPUArraysCore, @allowscalar, allowscalar

using Enzyme: Enzyme
using EnzymeCore:
    EnzymeCore,
    Mode,
    Annotation,
    Active,
    BatchDuplicated,
    BatchDuplicatedNoNeed,
    Const,
    Duplicated,
    DuplicatedNoNeed,
    EnzymeRules,
    ReverseMode,
    ForwardMode

export allowscalar, @allowscalar # re-exported from GPUArraysCore

is_extension_loaded(::Val) = false

include("PersistentCompileCache.jl")

#! explicit-imports: off
include("proto/Proto.jl")
#! explicit-imports: on
include("ProtoUtils.jl")

# auxiliary types and functions
include("OrderedIdDict.jl")
include("WeakKeyIdDict.jl")

function precompiling()
    return (@ccall jl_generating_output()::Cint) == 1
end

struct ReactantABI <: EnzymeCore.ABI end

include("PrimitiveTypes.jl")
include("mlir/MLIR.jl")
include("xla/XLA.jl")

function ancestor(x::AbstractArray)
    p_x = applicable(_parent, x) ? _parent(x) : parent(x)
    p_x === x && return x
    return ancestor(p_x)
end

function ancestor(T::Type{<:AbstractArray})
    if applicable(Adapt.parent_type, T)
        p_T = Adapt.parent_type(T)
        p_T == T && return T
        return ancestor(p_T)
    end
    if applicable(_parent_type, T)
        p_T = _parent_type(T)
        p_T == T && return T
        return ancestor(p_T)
    end
    @warn "`Adapt.parent_type` is not implemented for $(T). Assuming $T isn't a wrapped \
           array." maxlog = 1
    return T
end

# A lot of packages don't define `Adapt.parent_type`. We use `_parent_type` as a way to
# define the parent type of an array without type-piracy.
function _parent_type end
function _parent end

_parent_type(::Type{Array}) = Array
_parent_type(::Type{Array{T}}) where {T} = Array{T}
_parent_type(::Type{Array{T,N}}) where {T,N} = Array{T,N}
_parent_type(::Type{<:Slices{P}}) where {P} = P

include("accelerators/Accelerators.jl")

include("CompileOptions.jl")

export OptimizeCommunicationOptions,
    ShardyPropagationOptions, CompileOptions, MultiFloatOptions, RaiseOptions

include("Configuration.jl")
include("Sharding.jl")
include("Devices.jl")
include("Interpreter.jl")
include("Profiler.jl")
include("Types.jl")
include("Distributed.jl")

using .Profiler: @time, @timed, @profile

const with_profiler = Profiler.with_profiler

export Sharding

include("utils.jl")

isa_traced_soa(_) = false
isa_traced_soa(::TracedRArray) = true
isa_traced_soa(::AbstractRange{<:TracedRNumber}) = true

unwrapped_eltype(::Type{T}) where {T<:Number} = T
unwrapped_eltype(::Type{<:RNumber{T}}) where {T} = T
unwrapped_eltype(::Type{TracedRNumber{T}}) where {T} = T

unwrapped_eltype(::T) where {T<:Number} = T
unwrapped_eltype(::RNumber{T}) where {T} = T
unwrapped_eltype(::TracedRNumber{T}) where {T} = T

unwrapped_eltype(::Type{<:AbstractArray{T}}) where {T} = unwrapped_eltype(T)
unwrapped_eltype(::AbstractArray{T}) where {T} = unwrapped_eltype(T)

include("Ops.jl")
Base.push!(no_rewrite_ancestor_modules, Ops)

using .Ops: @opcall

function TracedRArray{T}(data::MLIR.IR.Value) where {T}
    data_type = MLIR.IR.type(data)
    if T == eltype(MLIR.IR.julia_type(data_type))
        return TracedRArray{T,ndims(data_type)}((), data, size(data_type))
    end
    tdata = TracedRArray(data)
    return @opcall convert(TracedRArray{T,ndims(data_type)}, tdata)
end

function TracedRArray(data::MLIR.IR.Value)
    return TracedRArray{eltype(MLIR.IR.julia_type(MLIR.IR.type(data)))}(data)
end

promote_traced_type(a::Type, b::Type) = Base.promote_type(a, b)

aos_to_soa(x::AbstractArray) = x

aos_to_soa(x::TracedRArray) = x
aos_to_soa(x::AnyTracedRArray) = x

function aos_to_soa(x::Array{TracedRNumber{T}}) where {T}
    isa_traced_soa(ancestor(x)) && return x
    isempty(x) && return similar(TracedRArray{T}, size(x))
    for i in eachindex(x)
        if !isassigned(x, i)
            x[i] = promote_to(TracedRNumber{T}, 0)
        end
    end
    return @opcall reshape(vcat(x...), size(x)...)
end

function aos_to_soa(x::AbstractArray{<:ConcretePJRTNumber{T}}) where {T}
    all_clients = XLA.client.(x)
    @assert allequal(all_clients)
    all_devices = XLA.device.(x)
    @assert allequal(all_devices)
    all_shardings = [xᵢ.sharding for xᵢ in x]
    @assert allequal(all_shardings)

    x_c = ConcretePJRTArray(
        zeros(T, size(x));
        client=first(all_clients),
        device=first(all_devices),
        sharding=first(all_shardings),
    )
    x_c .= x
    return x_c
end
function aos_to_soa(x::AbstractArray{<:ConcreteIFRTNumber{T}}) where {T}
    all_clients = XLA.client.(x)
    @assert allequal(all_clients)
    all_devices = XLA.device.(x)
    @assert allequal(all_devices)
    all_shardings = [xᵢ.sharding for xᵢ in x]
    @assert allequal(all_shardings)

    x_c = ConcreteIFRTArray(
        zeros(T, size(x));
        client=first(all_clients),
        device=first(all_devices),
        sharding=first(all_shardings),
    )
    x_c .= x
    return x_c
end

include("TracedPromotion.jl")
include("TracedUtils.jl")
Base.push!(no_rewrite_ancestor_modules, TracedUtils)

include("TracedRNumber.jl")
include("TracedRArray.jl")
include("TracedRange.jl")
include("TracedRational.jl")
include("Indexing.jl")

include("ConcreteRArray.jl")

function use_overlayed_version(x::T, seen::Base.IdSet{Any}=Base.IdSet{Any}()) where {T}
    isstructtype(T) || return false
    (x in seen) && return false
    ismutabletype(T) && push!(seen, x)
    for i in 1:nfields(x)
        if isdefined(x, i) && use_overlayed_version(getfield(x, i), seen)
            return true
        end
    end
    return false
end
use_overlayed_version(::Symbol, ::Base.IdSet{Any}=Base.IdSet{Any}()) = false
use_overlayed_version(::Module, ::Base.IdSet{Any}=Base.IdSet{Any}()) = false
use_overlayed_version(::Core.SimpleVector, ::Base.IdSet{Any}=Base.IdSet{Any}()) = false
use_overlayed_version(::DataType, ::Base.IdSet{Any}=Base.IdSet{Any}()) = false
use_overlayed_version(::Exception, ::Base.IdSet{Any}=Base.IdSet{Any}()) = false
use_overlayed_version(::Nothing, ::Base.IdSet{Any}=Base.IdSet{Any}()) = false
use_overlayed_version(::Missing, ::Base.IdSet{Any}=Base.IdSet{Any}()) = false
function use_overlayed_version(x::Base.Generator, seen::Base.IdSet{Any}=Base.IdSet{Any}())
    return use_overlayed_version((x.f, x.iter), seen)
end
function use_overlayed_version(
    x::Base.Iterators.Zip, seen::Base.IdSet{Any}=Base.IdSet{Any}()
)
    return use_overlayed_version(x.is, seen)
end
function use_overlayed_version(
    x::Base.Iterators.Enumerate, seen::Base.IdSet{Any}=Base.IdSet{Any}()
)
    return use_overlayed_version(x.itr, seen)
end
function use_overlayed_version(x::Array, seen::Base.IdSet{Any}=Base.IdSet{Any}())
    (x in seen) && return false
    push!(seen, x)
    for i in eachindex(x)
        if isassigned(x, i) && use_overlayed_version(x[i], seen)
            return true
        end
    end
    return false
end
function use_overlayed_version(iter::Tuple, seen::Base.IdSet{Any}=Base.IdSet{Any}())
    for v in iter
        use_overlayed_version(v, seen) && return true
    end
    return false
end
function use_overlayed_version(iter::NamedTuple, seen::Base.IdSet{Any}=Base.IdSet{Any}())
    return use_overlayed_version(values(iter), seen)
end
use_overlayed_version(::Number, ::Base.IdSet{Any}=Base.IdSet{Any}()) = false
use_overlayed_version(::MissingTracedValue, ::Base.IdSet{Any}=Base.IdSet{Any}()) = true
function use_overlayed_version(rng::ReactantRNG, seen::Base.IdSet{Any}=Base.IdSet{Any}())
    return use_overlayed_version(rng.seed, seen)
end
use_overlayed_version(::TracedRArray, ::Base.IdSet{Any}=Base.IdSet{Any}()) = true
use_overlayed_version(::TracedRNumber, ::Base.IdSet{Any}=Base.IdSet{Any}()) = true
use_overlayed_version(::TracedStepRangeLen, ::Base.IdSet{Any}=Base.IdSet{Any}()) = true
use_overlayed_version(::TracedUnitRange, ::Base.IdSet{Any}=Base.IdSet{Any}()) = true
use_overlayed_version(::TracedRational, ::Base.IdSet{Any}=Base.IdSet{Any}()) = true
function use_overlayed_version(x::AbstractArray, seen::Base.IdSet{Any}=Base.IdSet{Any}())
    T = eltype(x)
    # `Union{}` is a subtype of everything, but an array of it holds no traced values.
    T !== Union{} && T <: TracedRNumber && return true
    (x in seen) && return false
    push!(seen, x)
    a = ancestor(x)
    a === x && return false
    return use_overlayed_version(a, seen)
end

## We avoid calling into `any` to avoid triggering the `any` overlay
function looped_any(f::F, itr) where {F}
    @inbounds for x in itr
        f(x) && return true
    end
    return false
end

function looped_any(f::F, itr::AbstractArray) where {F}
    for I in eachindex(itr)
        if isassigned(itr, I)
            f(@inbounds itr[I]) && return true
        end
    end
    return false
end

# StdLib Overloads
include("stdlibs/LinearAlgebra.jl")
include("stdlibs/Random.jl")
include("stdlibs/Base.jl")
include("stdlibs/BLAS.jl")

# Other Integrations
include("Enzyme.jl")

export StackedBatchDuplicated, StackedBatchDuplicatedNoNeed

const TracedType = Union{TracedRArray,TracedRNumber,MissingTracedValue}

include("ControlFlow.jl")
include("Enums.jl")
include("Tracing.jl")

include("integration/MPI.jl")

include("compiler/Compiler.jl")

include("Overlay.jl")

# Serialization
include("serialization/Serialization.jl")

# ProbProg
include("probprog/ProbProg.jl")

using .Compiler:
    @compile,
    @jit,
    @code_hlo,
    @code_mhlo,
    @code_xla,
    code_hlo,
    code_mhlo,
    code_xla,
    traced_getfield,
    compile
export ConcreteRArray,
    ConcreteRNumber,
    ConcretePJRTArray,
    ConcretePJRTNumber,
    ConcreteIFRTArray,
    ConcreteIFRTNumber,
    @compile,
    @code_hlo,
    @code_mhlo,
    @code_xla,
    @jit,
    @trace,
    within_compile,
    @annotate,
    annotate

@static if VERSION ≥ v"1.11"
    @eval $(Expr(:public, :Periodic, :Binomial, :TracedEnum, :ConcreteEnum, :devices))
end

const registry = Ref{Union{Nothing,MLIR.IR.DialectRegistry}}()

function register_enzymexla_dialects(ctx::MLIR.IR.Context)
    MLIR.API.RegisterDialects(ctx)
    return nothing
end

ReactantContext(; kwargs...) = ReactantContext(registry[]; kwargs...)
function ReactantContext(args...; threading::Bool=false, kwargs...)
    ctx = MLIR.IR.Context(args...; threading, kwargs...)
    register_enzymexla_dialects(ctx)
    return ctx
end

const passes_initialized = Ref(false)
function initialize_dialect()
    registry[] = MLIR.IR.DialectRegistry()
    MLIR.API.InitializeRegistry(registry[])
    if !passes_initialized[]
        MLIR.API.InitializePasses(registry[])
        passes_initialized[] = true
    end
    return nothing
end

function deinitialize_dialect()
    passes_initialized[] = false
    return registry[] = nothing
end

function initialize_ptrs()
    for name in (
        "__kmpc_barrier",
        "__kmpc_global_thread_num",
        "__kmpc_for_static_fini",
        "__kmpc_for_static_init_8u",
        "__kmpc_fork_call",
    )
        MLIR.API.EnzymeJaXMapSymbol(name, Libdl.dlsym(LLVMOpenMP_jll.libomp_handle, name))
    end
    if MLIR.API.ReactantHermeticCudaGetVersion() != 0
        for name in (
            "cuLaunchKernel",
            "cuModuleLoadData",
            "cuModuleGetFunction",
            "cuStreamSynchronize",
            "cuMemcpyAsync",
            "ncclAllReduce",
            "ncclSend",
            "ncclRecv",
            "ncclGroupStart",
            "ncclGroupEnd",
            "ncclBroadcast",
            "ncclCommUserRank",
            "ncclCommCount",
        )
            MLIR.API.EnzymeJaXMapSymbol(
                name, Libdl.dlsym(Reactant_jll.libReactantExtra_handle, name)
            )
        end
    end
    # LLVM lowers float -> bfloat truncation to a compiler-rt libcall on targets without
    # native bf16 conversions.
    @static if Sys.iswindows() && VERSION >= v"1.11"
        MLIR.API.EnzymeJaXMapSymbol("__truncsfbf2", cglobal(:julia__truncsfbf2))
        MLIR.API.EnzymeJaXMapSymbol("__truncdfbf2", cglobal(:julia__truncdfbf2))
    end
end

function __init__()
    if Reactant_jll.is_available()
        initialize_ptrs()
        initialize_dialect()
    else
        @warn "Reactant_jll isn't availble for your platform $(Reactant_jll.host_platform)"
    end

    Base.Experimental.register_error_hint(XLA.ReactantInternalError) do io, exc
        if occursin("'stablehlo.dynamic_pad' op can't be translated to XLA HLO", exc.msg) &&
            occursin("stablehlo.while", exc.msg)
            print(
                io,
                "\nAttempted to perform automatic differentation of a loop with non-statically known bounds. Try using `checkpointing=Reactant.Binomial(budget)` where `budget` is an integer specifying the maximum number of checkpoints Reactant is able to take during the augmented primal computation.",
            )
        end
    end

    Base.Experimental.register_error_hint(MethodError) do io, exc, argtypes, kwargs
        if string(exc.f) == "ka_with_reactant" && !is_extension_loaded(Val(:CUDA))
            print(
                io,
                "\nAttempted to raise a KernelAbstractions kernel with Reactant \
                   but CUDA.jl is not loaded. Note that CUDA.jl is needed regardless of the \
                   target backend. \nLoad CUDA.jl using `using CUDA`. You might \
                   need to restart the Julia process (even if Revise.jl is loaded).",
            )
        end
    end
    MLIR.Highlight.register_reactant_theme()
    return nothing
end

function set_default_backend(backend::Union{String,XLA.AbstractClient})
    XLA.set_default_backend(backend)
    return nothing
end

# Not part of the public API. Exclusively for testing purposes.
include("TestUtils.jl")

include("Precompile.jl")

end # module
