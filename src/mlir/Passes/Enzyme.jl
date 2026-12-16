
"""
    AddToOpToIndexAndLoadPass(; kwargs...)

`add-to-op-to-index-and-load`: Convert AddTo op inside linalg generic to index and memref load/store DEPRECATED
"""
@kwdef struct AddToOpToIndexAndLoadPass <: Pass end
argument(::AddToOpToIndexAndLoadPass) = "add-to-op-to-index-and-load"
export AddToOpToIndexAndLoadPass

"""
    AddToOpToSplitPass(; kwargs...)

`add-to-op-to-split`: Duplicate linalg.generic once for each output to remove enzyme.addTo op
"""
@kwdef struct AddToOpToSplitPass <: Pass end
argument(::AddToOpToSplitPass) = "add-to-op-to-split"
export AddToOpToSplitPass

"""
    BatchDiffPass(; kwargs...)

`enzyme-diff-batch`: Batching enzyme.fwddiff and enzyme.autodiff calls
"""
@kwdef struct BatchDiffPass <: Pass end
argument(::BatchDiffPass) = "enzyme-diff-batch"
export BatchDiffPass

"""
    BatchPass(; kwargs...)

`enzyme-batch`: Batch Passes
"""
@kwdef struct BatchPass <: Pass end
argument(::BatchPass) = "enzyme-batch"
export BatchPass

"""
    DifferentiatePass(; kwargs...)

`enzyme`: Differentiate Passes

# Options
- `postpasses::String`: Optimization passes to apply to generated derivative functions
- `verifyPostPasses::Bool=true`: Whether or not to run verifier for the postpasses pass manager.
- `dataflow::Bool=false`: Whether or not to use the dataflow activity analysis
- `markReadonly::Bool=false`: If using dataflow analysis, this will annotate loads from pointers that are never modified in the function
"""
@kwdef struct DifferentiatePass <: Pass
    postpasses::Union{Nothing,String} = nothing
    verifyPostPasses::Union{Nothing,Bool} = nothing
    dataflow::Union{Nothing,Bool} = nothing
    markReadonly::Union{Nothing,Bool} = nothing
end
argument(::DifferentiatePass) = "enzyme"
export DifferentiatePass
function options(pass::DifferentiatePass)
    return (
        "postpasses" => pass.postpasses,
        "verifyPostPasses" => pass.verifyPostPasses,
        "dataflow" => pass.dataflow,
        "markReadonly" => pass.markReadonly,
    )
end

"""
    DifferentiateWrapperPass(; kwargs...)

`enzyme-wrap`: Add wrapper function to be differentiated

# Options
- `infn::String`: Input function to differentiate
- `outfn::String`: Output function to differentiate
- `mode::Any=DerivativeMode::ForwardMode`: mode to differentiate
- `retTys::String`: The activity of the returns
- `argTys::String`: The activity of the arguments
- `dataflow::Bool=false`: Whether or not to use the dataflow activity analysis
- `strongZero::Bool=false`: Whether or not to use a strong zero
- `atomicAdd::Bool=false`: Whether or not to use atomics by default (e.g. if within a parallel context)
- `markReadonly::Bool=false`: If using dataflow analysis, this will annotate loads from pointers that are never modified in the function
"""
@kwdef struct DifferentiateWrapperPass <: Pass
    infn::Union{Nothing,String} = nothing
    outfn::Union{Nothing,String} = nothing
    mode::Union{Nothing,Any} = nothing
    retTys::Union{Nothing,String} = nothing
    argTys::Union{Nothing,String} = nothing
    dataflow::Union{Nothing,Bool} = nothing
    strongZero::Union{Nothing,Bool} = nothing
    atomicAdd::Union{Nothing,Bool} = nothing
    markReadonly::Union{Nothing,Bool} = nothing
end
argument(::DifferentiateWrapperPass) = "enzyme-wrap"
export DifferentiateWrapperPass
function options(pass::DifferentiateWrapperPass)
    return (
        "infn" => pass.infn,
        "outfn" => pass.outfn,
        "mode" => pass.mode,
        "retTys" => pass.retTys,
        "argTys" => pass.argTys,
        "dataflow" => pass.dataflow,
        "strongZero" => pass.strongZero,
        "atomicAdd" => pass.atomicAdd,
        "markReadonly" => pass.markReadonly,
    )
end

"""
    EnzymeActivityOpt(; kwargs...)

`enzyme-activity-opt`: Optimize activity for differentiation

# Options
- `dataflow::Bool=false`: Whether to use the new Dataflow activity analysis
- `print::Bool=false`: Print the dataflow activity analysis results used by the optimizer
"""
@kwdef struct EnzymeActivityOpt <: Pass
    dataflow::Union{Nothing,Bool} = nothing
    print::Union{Nothing,Bool} = nothing
end
argument(::EnzymeActivityOpt) = "enzyme-activity-opt"
export EnzymeActivityOpt
options(pass::EnzymeActivityOpt) = ("dataflow" => pass.dataflow, "print" => pass.print)

"""
    EnzymeBatchToTensorPass(; kwargs...)

`enzyme-batch-to-tensor`: Legalize batching specific operations to tensor dialect
"""
@kwdef struct EnzymeBatchToTensorPass <: Pass end
argument(::EnzymeBatchToTensorPass) = "enzyme-batch-to-tensor"
export EnzymeBatchToTensorPass

"""
    EnzymeOpsToMemRefPass(; kwargs...)

`convert-enzyme-to-memref`: Lower custom Enzyme ops to the MemRef dialect
"""
@kwdef struct EnzymeOpsToMemRefPass <: Pass end
argument(::EnzymeOpsToMemRefPass) = "convert-enzyme-to-memref"
export EnzymeOpsToMemRefPass

"""
    ExpandImpulsePass(; kwargs...)

`expand-impulse`: Materialize Impulse ops to probabilistic programming algorithms

# Options
- `postpasses::String`: Optimization passes to apply to expanded probabilistic programs
- `debug_dump::Bool=false`: Enable debug dump
"""
@kwdef struct ExpandImpulsePass <: Pass
    postpasses::Union{Nothing,String} = nothing
    debug_dump::Union{Nothing,Bool} = nothing
end
argument(::ExpandImpulsePass) = "expand-impulse"
export ExpandImpulsePass
function options(pass::ExpandImpulsePass)
    return ("postpasses" => pass.postpasses, "debug-dump" => pass.debug_dump)
end

"""
    FlattenEnzymeCachesPass(; kwargs...)

`flatten-enzyme-caches`: Flatten multi-dimensional enzyme memory ops to 1-D memrefs.
"""
@kwdef struct FlattenEnzymeCachesPass <: Pass end
argument(::FlattenEnzymeCachesPass) = "flatten-enzyme-caches"
export FlattenEnzymeCachesPass

"""
    HoistEnzymeFromRegionPass(; kwargs...)

`hoist-enzyme-regions`: Hoist independent primal ops out of autodiff_region.
"""
@kwdef struct HoistEnzymeFromRegionPass <: Pass end
argument(::HoistEnzymeFromRegionPass) = "hoist-enzyme-regions"
export HoistEnzymeFromRegionPass

"""
    HoistLoopAllocationsPass(; kwargs...)

`hoist-loop-allocations`: Hoist per-iteration scratch buffers out of sequential loops.


Lifts an allocation and its matching deallocation out of an `scf.for` or
`affine.for`, so a buffer that a loop body allocates and frees on every
iteration is allocated once for the whole loop:

```mlir
scf.for %i = %lb to %ub step %st {   |   %0 = memref.alloc()
  %0 = memref.alloc()                |   scf.for %i = %lb to %ub step %st {
  ...                                |     ...
  memref.dealloc %0                  |   }
}                                    |   memref.dealloc %0
```

Only applies when the buffer is private to one iteration: its size operands
are loop invariant, exactly one deallocation frees it, both ops sit
directly in the body\'s entry block, and nothing derived from the buffer
escapes the iteration. Parallel loops are never eligible, since the
iterations would then share one buffer.

Note that the allocation becomes unconditional, so a loop that never runs
now allocates; `max-hoisted-bytes` bounds how much memory that can cost.

# Options
- `max_hoisted_bytes::UInt64=0`: Do not hoist buffers larger than this many bytes (0 = no limit)
"""
@kwdef struct HoistLoopAllocationsPass <: Pass
    max_hoisted_bytes::Union{Nothing,UInt64} = nothing
end
argument(::HoistLoopAllocationsPass) = "hoist-loop-allocations"
export HoistLoopAllocationsPass
options(pass::HoistLoopAllocationsPass) = ("max-hoisted-bytes" => pass.max_hoisted_bytes,)

"""
    InlineEnzymeIntoRegionPass(; kwargs...)

`inline-enzyme-regions`: Inline enzyme.autodiff ops into enzyme.autodiff_region ops.
"""
@kwdef struct InlineEnzymeIntoRegionPass <: Pass end
argument(::InlineEnzymeIntoRegionPass) = "inline-enzyme-regions"
export InlineEnzymeIntoRegionPass

"""
    LowerAffineAtomicRmwPass(; kwargs...)

`lower-affine-atomic-rmw`: Lower AffineRmw to MemrefRmw
"""
@kwdef struct LowerAffineAtomicRmwPass <: Pass end
argument(::LowerAffineAtomicRmwPass) = "lower-affine-atomic-rmw"
export LowerAffineAtomicRmwPass

"""
    LowerBinomialProgressPass(; kwargs...)

`lower-enzyme-binomial-progress`: Lower enzyme.binomial_progress to scf/arith
"""
@kwdef struct LowerBinomialProgressPass <: Pass end
argument(::LowerBinomialProgressPass) = "lower-enzyme-binomial-progress"
export LowerBinomialProgressPass

"""
    LowerLLVMExtPass(; kwargs...)

`lower-llvm-ext`: Lower LLVM ext operations to the LLVM dialect.

# Options
- `lower_to_alloca_threshold::UInt64=0`: Maximum static size at which an alloc/free is promoted to an alloca (default -1: promotion disabled)
"""
@kwdef struct LowerLLVMExtPass <: Pass
    lower_to_alloca_threshold::Union{Nothing,UInt64} = nothing
end
argument(::LowerLLVMExtPass) = "lower-llvm-ext"
export LowerLLVMExtPass
function options(pass::LowerLLVMExtPass)
    return ("lower-to-alloca-threshold" => pass.lower_to_alloca_threshold,)
end

"""
    MathematicSimplificationPass(; kwargs...)

`enzyme-simplify-math`: Simplify basic mathematical operations
"""
@kwdef struct MathematicSimplificationPass <: Pass end
argument(::MathematicSimplificationPass) = "enzyme-simplify-math"
export MathematicSimplificationPass

"""
    OutlineEnzymeFromRegionPass(; kwargs...)

`outline-enzyme-regions`: Outlines enzyme.autodiff_region ops into enzyme.autodiff ops.
"""
@kwdef struct OutlineEnzymeFromRegionPass <: Pass end
argument(::OutlineEnzymeFromRegionPass) = "outline-enzyme-regions"
export OutlineEnzymeFromRegionPass

"""
    PrintActivityAnalysisPass(; kwargs...)

`print-activity-analysis`: Print the results of activity analysis

# Options
- `funcs::Vector{String}`: The names of the functions to perform activity analysis on
- `verbose::Bool=false`: Print detailed activity information
- `annotate::Bool=false`: Annotate every operation and value with its activity
- `infer::Bool=false`: Infer the argument and return activity from an __enzyme_autodiff call
- `dataflow::Bool=true`: Whether to use the new Dataflow activity analysis
- `relative::Bool=false`: Use relative bottom-up activity analysis
- `inactive_args::Bool=false`: Whether all arguments are assumed to be inactive
- `duplicated_ret::Bool=false`: Whether the return is duplicated
"""
@kwdef struct PrintActivityAnalysisPass <: Pass
    funcs::Union{Nothing,Vector{String}} = nothing
    verbose::Union{Nothing,Bool} = nothing
    annotate::Union{Nothing,Bool} = nothing
    infer::Union{Nothing,Bool} = nothing
    dataflow::Union{Nothing,Bool} = nothing
    relative::Union{Nothing,Bool} = nothing
    inactive_args::Union{Nothing,Bool} = nothing
    duplicated_ret::Union{Nothing,Bool} = nothing
end
argument(::PrintActivityAnalysisPass) = "print-activity-analysis"
export PrintActivityAnalysisPass
function options(pass::PrintActivityAnalysisPass)
    return (
        "funcs" => pass.funcs,
        "verbose" => pass.verbose,
        "annotate" => pass.annotate,
        "infer" => pass.infer,
        "dataflow" => pass.dataflow,
        "relative" => pass.relative,
        "inactive-args" => pass.inactive_args,
        "duplicated-ret" => pass.duplicated_ret,
    )
end

"""
    PrintAliasAnalysisPass(; kwargs...)

`test-print-alias-analysis`: Print the results of alias analysis
"""
@kwdef struct PrintAliasAnalysisPass <: Pass end
argument(::PrintAliasAnalysisPass) = "test-print-alias-analysis"
export PrintAliasAnalysisPass

"""
    PrintBaseObjectPass(; kwargs...)

`test-print-base-object`: Print the base object of each function return operand

# Options
- `offset_allowed::Bool=true`: Look through operations that can change the address
"""
@kwdef struct PrintBaseObjectPass <: Pass
    offset_allowed::Union{Nothing,Bool} = nothing
end
argument(::PrintBaseObjectPass) = "test-print-base-object"
export PrintBaseObjectPass
options(pass::PrintBaseObjectPass) = ("offset-allowed" => pass.offset_allowed,)

"""
    RaiseLLVMExtPass(; kwargs...)

`raise-llvm-ext`: Raise LLVM operations to the LLVM Ext dialect.
"""
@kwdef struct RaiseLLVMExtPass <: Pass end
argument(::RaiseLLVMExtPass) = "raise-llvm-ext"
export RaiseLLVMExtPass

"""
    RemoveUnusedEnzymeOpsPass(; kwargs...)

`remove-unnecessary-enzyme-ops`: Remove Unnecessary Enzyme Ops
"""
@kwdef struct RemoveUnusedEnzymeOpsPass <: Pass end
argument(::RemoveUnusedEnzymeOpsPass) = "remove-unnecessary-enzyme-ops"
export RemoveUnusedEnzymeOpsPass

"""
    SimplifyMemrefCachePass(; kwargs...)

`simplify-memref-cache`: Rewrite all cache<memref<cache<...>>> to cache<memref<...>> if possible
"""
@kwdef struct SimplifyMemrefCachePass <: Pass end
argument(::SimplifyMemrefCachePass) = "simplify-memref-cache"
export SimplifyMemrefCachePass

"""
    SinkCheckpointViewsPass(; kwargs...)

`sink-checkpoint-views`: Sink pure views of mutable values into checkpointed loops.


Checkpointing snapshots every mutable value a loop captures. A view and its
source are the same memory, so capturing both produces two snapshots of one
buffer and a replay that reads half its state from each. Sinking the view
into the loop leaves only the source captured, and the view is re-derived
from it inside the body.

Must run before `enzyme`, which is what reads the captures.
"""
@kwdef struct SinkCheckpointViewsPass <: Pass end
argument(::SinkCheckpointViewsPass) = "sink-checkpoint-views"
export SinkCheckpointViewsPass

"""
    SplitMultiResultsPass(; kwargs...)

`split-multi-results`: Split region ops that yield multiple results into separate ops
"""
@kwdef struct SplitMultiResultsPass <: Pass end
argument(::SplitMultiResultsPass) = "split-multi-results"
export SplitMultiResultsPass
