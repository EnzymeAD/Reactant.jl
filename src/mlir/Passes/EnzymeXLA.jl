
"""
    AffineCFG(; kwargs...)

`affine-cfg`: Replace scf.if and similar with affine.if

# Options
- `enable_split_on_affine_if_constants::Bool=false`: Enable the SplitOnAffineIfConstants pattern
"""
@kwdef struct AffineCFG <: Pass
    enable_split_on_affine_if_constants::Union{Nothing,Bool} = nothing
end
argument(::AffineCFG) = "affine-cfg"
export AffineCFG
function options(pass::AffineCFG)
    return (
        "enable_split_on_affine_if_constants" => pass.enable_split_on_affine_if_constants,
    )
end

"""
    AffineToStableHLORaising(; kwargs...)

`raise-affine-to-stablehlo`: Raise affine parallel loops to stablehlo ops if possible

# Options
- `err_if_not_fully_raised::Bool=true`: Whether to throw a pass error if not fully raised
- `enable_lockstep_for::Bool=true`: Whether to enable the lockstep for raising
- `dump_failed_lockstep::Bool=false`: Whether to enable the lockstep for raising
- `strip_llvm_debuginfo::Bool=false`: Whether to strip llvm debug info
- `prefer_while_raising::Bool=true`: Whether to prefer raising to while instead of unrolling
- `unroll_budget::Int64=65536`: Raise a constant-bound loop as a while instead of unrolling when its nested unrolled op count exceeds this. -1 for no budget
- `specialize_loop_bounds::Bool=true`: Mark the scalar arguments a raised while loop's exit test reads as scalars the runtime specializes the executable over (trailing xla_wrapper inputs, num_specialized)
- `specialize_index_strides::Bool=false`: Specialize the kernel over a scalar argument an access index reads, such as a stride, so the index folds to a constant
- `specialize_int_scalars::Bool=false`: Specialize the kernel over every scalar integer argument it only reads (lengths, flags), so none reaches the device as a buffer
"""
@kwdef struct AffineToStableHLORaising <: Pass
    err_if_not_fully_raised::Union{Nothing,Bool} = nothing
    enable_lockstep_for::Union{Nothing,Bool} = nothing
    dump_failed_lockstep::Union{Nothing,Bool} = nothing
    strip_llvm_debuginfo::Union{Nothing,Bool} = nothing
    prefer_while_raising::Union{Nothing,Bool} = nothing
    unroll_budget::Union{Nothing,Int64} = nothing
    specialize_loop_bounds::Union{Nothing,Bool} = nothing
    specialize_index_strides::Union{Nothing,Bool} = nothing
    specialize_int_scalars::Union{Nothing,Bool} = nothing
end
argument(::AffineToStableHLORaising) = "raise-affine-to-stablehlo"
export AffineToStableHLORaising
function options(pass::AffineToStableHLORaising)
    return (
        "err_if_not_fully_raised" => pass.err_if_not_fully_raised,
        "enable_lockstep_for" => pass.enable_lockstep_for,
        "dump_failed_lockstep" => pass.dump_failed_lockstep,
        "strip_llvm_debuginfo" => pass.strip_llvm_debuginfo,
        "prefer_while_raising" => pass.prefer_while_raising,
        "unroll_budget" => pass.unroll_budget,
        "specialize_loop_bounds" => pass.specialize_loop_bounds,
        "specialize_index_strides" => pass.specialize_index_strides,
        "specialize_int_scalars" => pass.specialize_int_scalars,
    )
end

"""
    ArithRaisingPass(; kwargs...)

`arith-raise`: Raise Arith to mhlo

# Options
- `stablehlo::Bool=true`: Whether to raise to stablehlo vs mhlo
"""
@kwdef struct ArithRaisingPass <: Pass
    stablehlo::Union{Nothing,Bool} = nothing
end
argument(::ArithRaisingPass) = "arith-raise"
export ArithRaisingPass
options(pass::ArithRaisingPass) = ("stablehlo" => pass.stablehlo,)

"""
    AutoBatchingPass(; kwargs...)

`auto-batching`: Check if a sequence of ops can be fused into a single batch op

# Options
- `concat_insert_dim_passes::Bool=true`: Whether to run concat insert dim passes
- `slice_to_batch_passes::Bool=true`: Whether to run slice to batch passes
- `while_loop_batching_mode::String="greedy"`: Whether to run while loop batching passes (greedy, none)
- `while_elementwise_reduction_to_reduce_passes::Bool=true`: Whether to run while elementwise reduction to reduce passes
- `while_is_copy_simplify_passes::Bool=true`: Whether to run while is copy simplify passes
- `while_remove_loop_carried_dependencies_from_load_operations::Bool=true`: remove loop carried deps from load operations
- `parallel_while_to_batched_scatter_passes::Bool=true`: A parallel while of a raised kernel with a constant trip count becomes a batched scatter
- `parallel_while_max_nested_batch_size::Int64=100000`: Maximum batch chunk size when strip-mining parallel while loops with nested while loops
- `parallel_while_min_chunk_size::Int64=1024`: Minimum chunk size when strip-mining parallel while loops with nested while loops
- `max_iterations::Int64=4`: Maximum number of pattern iterations
- `top_down::Bool=false`: Use top down traversal
"""
@kwdef struct AutoBatchingPass <: Pass
    concat_insert_dim_passes::Union{Nothing,Bool} = nothing
    slice_to_batch_passes::Union{Nothing,Bool} = nothing
    while_loop_batching_mode::Union{Nothing,String} = nothing
    while_elementwise_reduction_to_reduce_passes::Union{Nothing,Bool} = nothing
    while_is_copy_simplify_passes::Union{Nothing,Bool} = nothing
    while_remove_loop_carried_dependencies_from_load_operations::Union{Nothing,Bool} =
        nothing
    parallel_while_to_batched_scatter_passes::Union{Nothing,Bool} = nothing
    parallel_while_max_nested_batch_size::Union{Nothing,Int64} = nothing
    parallel_while_min_chunk_size::Union{Nothing,Int64} = nothing
    max_iterations::Union{Nothing,Int64} = nothing
    top_down::Union{Nothing,Bool} = nothing
end
argument(::AutoBatchingPass) = "auto-batching"
export AutoBatchingPass
function options(pass::AutoBatchingPass)
    return (
        "concat_insert_dim_passes" => pass.concat_insert_dim_passes,
        "slice_to_batch_passes" => pass.slice_to_batch_passes,
        "while_loop_batching_mode" => pass.while_loop_batching_mode,
        "while_elementwise_reduction_to_reduce_passes" =>
            pass.while_elementwise_reduction_to_reduce_passes,
        "while_is_copy_simplify_passes" => pass.while_is_copy_simplify_passes,
        "while_remove_loop_carried_dependencies_from_load_operations" =>
            pass.while_remove_loop_carried_dependencies_from_load_operations,
        "parallel_while_to_batched_scatter_passes" =>
            pass.parallel_while_to_batched_scatter_passes,
        "parallel_while_max_nested_batch_size" => pass.parallel_while_max_nested_batch_size,
        "parallel_while_min_chunk_size" => pass.parallel_while_min_chunk_size,
        "max_iterations" => pass.max_iterations,
        "top_down" => pass.top_down,
    )
end

"""
    CanonicalizeElementwiseShapesPass(; kwargs...)

`canonicalize-elementwise-shapes`: Give each maximal elementwise chain a single tensor shape


`stablehlo.reshape` preserves the linearized element order, so two shapes
with the same number of elements denote the same buffer and a reshape
between them is a bitcast. Reshape propagation is free to move such a
reshape across an elementwise op, and doing so is neutral in isolation.

It stops being neutral once a value in the chain is consumed at more than
one of those shapes, which is common after differentiation: the primal
reads an intermediate at the propagated shape while the reverse pass reads
it at the pre-propagation shape. The chain then straddles two
bitcast-equivalent shapes. XLA groups elementwise producers into a fusion
by shape, so a chain whose shape changes part way through can no longer be
fused into the op consuming it, and that consumer -- typically a transpose
-- is emitted as a standalone kernel instead of absorbing the chain.

This pass repairs that. For each maximal chain of elementwise ops connected
through bitcast reshapes, it picks the shape minimizing the number of
reshapes materialized at the chain boundary and rewrites the whole chain
into it, leaving reshapes only where a value genuinely escapes to a
consumer wanting a different shape. It never increases the boundary reshape
count, and does not duplicate arithmetic.
"""
@kwdef struct CanonicalizeElementwiseShapesPass <: Pass end
argument(::CanonicalizeElementwiseShapesPass) = "canonicalize-elementwise-shapes"
export CanonicalizeElementwiseShapesPass

"""
    CanonicalizeLoopsPass(; kwargs...)

`canonicalize-loops`: Canonicalize loops

# Options
- `speculate_if::Bool=false`: Whether to speculate if statement bodies
- `speculate_partial_if::Bool=false`: Whether to partially speculate if statement bodies
"""
@kwdef struct CanonicalizeLoopsPass <: Pass
    speculate_if::Union{Nothing,Bool} = nothing
    speculate_partial_if::Union{Nothing,Bool} = nothing
end
argument(::CanonicalizeLoopsPass) = "canonicalize-loops"
export CanonicalizeLoopsPass
function options(pass::CanonicalizeLoopsPass)
    return (
        "speculate_if" => pass.speculate_if,
        "speculate_partial_if" => pass.speculate_partial_if,
    )
end

"""
    CanonicalizeParallelPass(; kwargs...)

`canonicalize-parallel`: Canonicalize top-level ops in parallel, confining region simplification to each

# Options
- `parallel::Bool=false`: Rewrite top-level ops on the context's thread pool; without it they are processed serially, still confining region simplification to each op
"""
@kwdef struct CanonicalizeParallelPass <: Pass
    parallel::Union{Nothing,Bool} = nothing
end
argument(::CanonicalizeParallelPass) = "canonicalize-parallel"
export CanonicalizeParallelPass
options(pass::CanonicalizeParallelPass) = ("parallel" => pass.parallel,)

"""
    ConsumingInterpreterPass(; kwargs...)

`enzyme-consuming-transform-interpreter`: Run the transform interpreter and remove the script

This pass isolates the transform script in a separate module,
        making it possible to apply the script to the anchor operation of the
            pass.
"""
@kwdef struct ConsumingInterpreterPass <: Pass end
argument(::ConsumingInterpreterPass) = "enzyme-consuming-transform-interpreter"
export ConsumingInterpreterPass

"""
    ConvertAllConstantsToSplattedConstantPass(; kwargs...)

`convert-all-constants-to-splatted-constant`: Convert all constants to splatted constants. This is supposed to be used for debugging purposes when dumping the module.
"""
@kwdef struct ConvertAllConstantsToSplattedConstantPass <: Pass end
function argument(::ConvertAllConstantsToSplattedConstantPass)
    return "convert-all-constants-to-splatted-constant"
end
export ConvertAllConstantsToSplattedConstantPass

"""
    ConvertCudaRTtoHipRT(; kwargs...)

`convert-cudart-to-hiprt`: Convert CUDA runtime calls to HIP runtime calls
"""
@kwdef struct ConvertCudaRTtoHipRT <: Pass end
argument(::ConvertCudaRTtoHipRT) = "convert-cudart-to-hiprt"
export ConvertCudaRTtoHipRT

"""
    ConvertLLVMToControlFlowPass(; kwargs...)

`convert-llvm-to-cf`: Convert LLVM cf operations to the ControlFlow dialect
"""
@kwdef struct ConvertLLVMToControlFlowPass <: Pass end
argument(::ConvertLLVMToControlFlowPass) = "convert-llvm-to-cf"
export ConvertLLVMToControlFlowPass

"""
    ConvertParallelToGPU1(; kwargs...)

`convert-parallel-to-gpu1`: Convert parallel loops to gpu

# Options
- `arch::String="sm_60"`: Target GPU architecture
- `emit_alternatives::Bool=false`: Emit multiple block-size alternatives for autotuning
- `block_size::Cuint=0`: Block size to split kernels with; 0 picks one automatically
"""
@kwdef struct ConvertParallelToGPU1 <: Pass
    arch::Union{Nothing,String} = nothing
    emit_alternatives::Union{Nothing,Bool} = nothing
    block_size::Union{Nothing,Cuint} = nothing
end
argument(::ConvertParallelToGPU1) = "convert-parallel-to-gpu1"
export ConvertParallelToGPU1
function options(pass::ConvertParallelToGPU1)
    return (
        "arch" => pass.arch,
        "emit-alternatives" => pass.emit_alternatives,
        "block-size" => pass.block_size,
    )
end

"""
    ConvertParallelToGPU2(; kwargs...)

`convert-parallel-to-gpu2`: Convert parallel loops to gpu

# Options
- `emitGPUKernelLaunchBounds::Bool=false`: Convert Periodic Concat to Manual Computation with CollectivePermute
- `backend::String="cuda"`: Target backend (cuda or rocm)
- `index_bitwidth::Cuint=64`: Bitwidth of the index type in the data layout of created GPU modules
"""
@kwdef struct ConvertParallelToGPU2 <: Pass
    emitGPUKernelLaunchBounds::Union{Nothing,Bool} = nothing
    backend::Union{Nothing,String} = nothing
    index_bitwidth::Union{Nothing,Cuint} = nothing
end
argument(::ConvertParallelToGPU2) = "convert-parallel-to-gpu2"
export ConvertParallelToGPU2
function options(pass::ConvertParallelToGPU2)
    return (
        "emitGPUKernelLaunchBounds" => pass.emitGPUKernelLaunchBounds,
        "backend" => pass.backend,
        "index-bitwidth" => pass.index_bitwidth,
    )
end

"""
    ConvertPolygeistToLLVM(; kwargs...)

`convert-polygeist-to-llvm`: Convert scalar and vector operations from the Standard to the LLVM dialect


Convert standard operations into the LLVM IR dialect operations.

    ####Input invariant

    - operations including : arithmetic on integers and floats,
    constants, direct calls, returns and branches;
-no `tensor` types;
-all `vector` are one - dimensional;
-all blocks are reachable by following the successors of the first basic
    block;

If other operations are present and their results are required by the LLVM
    IR dialect operations,
    the pass will
            fail.Any LLVM IR operations or types already present in the IR
                will be kept as is
                    .

        ####Output IR

            Functions converted to LLVM IR.Function arguments types are
                converted one -
        to - one.Function results are converted one - to - one and,
    in case more than 1 value is returned,
    packed into an LLVM
        IR struct type.Function calls and returns are updated accordingly
            .Block argument types are updated to use LLVM IR types.

# Options
- `use_bare_ptr_memref_call_conv::Bool=false`: Replace FuncOp's MemRef arguments with bare pointers to the MemRef element types
- `index_bitwidth::Cuint=0`: Bitwidth of the index type, 0 to use size of machine word
- `data_layout::String=""`: String description (LLVM format) of the data layout that is expected on the produced module
- `use_c_style_memref::Bool=true`: Use C-style nested-array lowering of memref instead of the default MLIR descriptor structure
- `use_async::Bool=false`: Use C-style nested-array lowering of memref instead of the default MLIR descriptor structure
- `preserve_xla_funcs::Bool=false`: Leave functions holding StableHLO or tensor-typed signatures (and their bodies) untouched instead of erasing them, so the pass can run on a module that still contains the XLA host program
- `cuda_get_kernel::Bool=false`: Resolve CUDA kernels with cudaGetKernel in the module constructor and pass the resulting cudaKernel_t handle to runtime calls
- `backend::String="cpu"`: HW backend
"""
@kwdef struct ConvertPolygeistToLLVM <: Pass
    use_bare_ptr_memref_call_conv::Union{Nothing,Bool} = nothing
    index_bitwidth::Union{Nothing,Cuint} = nothing
    data_layout::Union{Nothing,String} = nothing
    use_c_style_memref::Union{Nothing,Bool} = nothing
    use_async::Union{Nothing,Bool} = nothing
    preserve_xla_funcs::Union{Nothing,Bool} = nothing
    cuda_get_kernel::Union{Nothing,Bool} = nothing
    backend::Union{Nothing,String} = nothing
end
argument(::ConvertPolygeistToLLVM) = "convert-polygeist-to-llvm"
export ConvertPolygeistToLLVM
function options(pass::ConvertPolygeistToLLVM)
    return (
        "use-bare-ptr-memref-call-conv" => pass.use_bare_ptr_memref_call_conv,
        "index-bitwidth" => pass.index_bitwidth,
        "data-layout" => pass.data_layout,
        "use-c-style-memref" => pass.use_c_style_memref,
        "use_async" => pass.use_async,
        "preserve-xla-funcs" => pass.preserve_xla_funcs,
        "cuda-get-kernel" => pass.cuda_get_kernel,
        "backend" => pass.backend,
    )
end

"""
    ConvertTritonToTritonGPUPreservingModuleAttributesPass(; kwargs...)

`convert-triton-to-triton-gpu-preserving-module-attributes`: Triton generally compiles a single kernel, so they can specify the number of ctas and warps. However, we want to be able to compile multiple kernels. This pass will use the attributes from the module and use that to lower to TritonGPU.

# Options
- `target::String=""`: the GPU target, e.g., cuda:80, hip:gfx942
"""
@kwdef struct ConvertTritonToTritonGPUPreservingModuleAttributesPass <: Pass
    target::Union{Nothing,String} = nothing
end
function argument(::ConvertTritonToTritonGPUPreservingModuleAttributesPass)
    return "convert-triton-to-triton-gpu-preserving-module-attributes"
end
export ConvertTritonToTritonGPUPreservingModuleAttributesPass
function options(pass::ConvertTritonToTritonGPUPreservingModuleAttributesPass)
    return ("target" => pass.target,)
end

"""
    CuDNNHLOOpt(; kwargs...)

`enzymexla-cudnn-hlo-opt`: Optimize stablehlo to emit cuDNN specific optimizations
"""
@kwdef struct CuDNNHLOOpt <: Pass end
argument(::CuDNNHLOOpt) = "enzymexla-cudnn-hlo-opt"
export CuDNNHLOOpt

"""
    DeduplicateGPUModulesPass(; kwargs...)

`deduplicate-gpu-modules`: Deduplicate structurally equivalent gpu.module operations
"""
@kwdef struct DeduplicateGPUModulesPass <: Pass end
argument(::DeduplicateGPUModulesPass) = "deduplicate-gpu-modules"
export DeduplicateGPUModulesPass

"""
    DelinearizeIndexingPass(; kwargs...)

`delinearize-indexing`: Delinearize indexing
"""
@kwdef struct DelinearizeIndexingPass <: Pass end
argument(::DelinearizeIndexingPass) = "delinearize-indexing"
export DelinearizeIndexingPass

"""
    DialectCanonicalize(; kwargs...)

`dialect-canonicalize`: Canonicalize specific dialects listed in options

# Options
- `dialects::Vector{String}`: List of dialects to fetch canonicalization patterns from
- `max_num_rewrites::UInt64=static_cast<uint64_t>(-1)`: Maximum number of rewrites to apply (default -1: unlimited)
- `max_iterations::UInt64=static_cast<uint64_t>(-1)`: Maximum number of times a pattern can be applied (default -1: inherit from the driver)
- `enable_folding::Bool=true`: Perform folding
- `enable_constant_cse::Bool=true`: Deduplicate constants
"""
@kwdef struct DialectCanonicalize <: Pass
    dialects::Union{Nothing,Vector{String}} = nothing
    max_num_rewrites::Union{Nothing,UInt64} = nothing
    max_iterations::Union{Nothing,UInt64} = nothing
    enable_folding::Union{Nothing,Bool} = nothing
    enable_constant_cse::Union{Nothing,Bool} = nothing
end
argument(::DialectCanonicalize) = "dialect-canonicalize"
export DialectCanonicalize
function options(pass::DialectCanonicalize)
    return (
        "dialects" => pass.dialects,
        "max-num-rewrites" => pass.max_num_rewrites,
        "max-iterations" => pass.max_iterations,
        "enable-folding" => pass.enable_folding,
        "enable-constant-cse" => pass.enable_constant_cse,
    )
end

"""
    DiscardUnreferencedLinkoncePass(; kwargs...)

`discard-unreferenced-linkonce`: Erase linkonce function definitions nothing references
"""
@kwdef struct DiscardUnreferencedLinkoncePass <: Pass end
argument(::DiscardUnreferencedLinkoncePass) = "discard-unreferenced-linkonce"
export DiscardUnreferencedLinkoncePass

"""
    DropUnsupportedAttributesPass(; kwargs...)

`drop-unsupported-attributes`: Drop unsupported attributes for XLA

# Options
- `enzymexla_memory_effects::Bool=true`: Drop enzymexla.memory_effects attribute
- `enzymexla_analysis_result::Bool=true`: Drop attribute from various analysis results
"""
@kwdef struct DropUnsupportedAttributesPass <: Pass
    enzymexla_memory_effects::Union{Nothing,Bool} = nothing
    enzymexla_analysis_result::Union{Nothing,Bool} = nothing
end
argument(::DropUnsupportedAttributesPass) = "drop-unsupported-attributes"
export DropUnsupportedAttributesPass
function options(pass::DropUnsupportedAttributesPass)
    return (
        "enzymexla-memory-effects" => pass.enzymexla_memory_effects,
        "enzymexla-analysis-result" => pass.enzymexla_analysis_result,
    )
end

"""
    EnzymeBatchToStableHLOPass(; kwargs...)

`enzyme-batch-to-stablehlo`: Legalize batching specific enzyme ops to stablehlo dialect
"""
@kwdef struct EnzymeBatchToStableHLOPass <: Pass end
argument(::EnzymeBatchToStableHLOPass) = "enzyme-batch-to-stablehlo"
export EnzymeBatchToStableHLOPass

"""
    EnzymeHLOOptPass(; kwargs...)

`enzyme-hlo-opt`: Optimize stablehlo

# Options
- `all_finite::Bool=false`: Whether to raise to assume all variables are finite
- `licm_passes::Bool=false`: Whether to run LICM passes
- `no_nan::Bool=false`: Whether to raise to assume no variables are nan
- `max_constant_expansion::UInt64=1024`: Maximum size to expand constants into
- `max_iterations::Int64=100`: Maximum number of pattern iterations
- `top_down::Bool=false`: Use top down traversal
- `cse::Bool=true`: Run CSE alongside
- `passses::UInt64=24575`: Additional optimization passes
- `enable_convert_to_convolution::Bool=false`: Enable convert to convolution
- `enable_auto_batching_passes::Bool=false`: Enable auto batching passes
- `structured_tensors_detection::Bool=false`: Enable detection of structured tensor operations (syrk, symm, etc.)
"""
@kwdef struct EnzymeHLOOptPass <: Pass
    all_finite::Union{Nothing,Bool} = nothing
    licm_passes::Union{Nothing,Bool} = nothing
    no_nan::Union{Nothing,Bool} = nothing
    max_constant_expansion::Union{Nothing,UInt64} = nothing
    max_iterations::Union{Nothing,Int64} = nothing
    top_down::Union{Nothing,Bool} = nothing
    cse::Union{Nothing,Bool} = nothing
    passses::Union{Nothing,UInt64} = nothing
    enable_convert_to_convolution::Union{Nothing,Bool} = nothing
    enable_auto_batching_passes::Union{Nothing,Bool} = nothing
    structured_tensors_detection::Union{Nothing,Bool} = nothing
end
argument(::EnzymeHLOOptPass) = "enzyme-hlo-opt"
export EnzymeHLOOptPass
function options(pass::EnzymeHLOOptPass)
    return (
        "all_finite" => pass.all_finite,
        "licm_passes" => pass.licm_passes,
        "no_nan" => pass.no_nan,
        "max_constant_expansion" => pass.max_constant_expansion,
        "max_iterations" => pass.max_iterations,
        "top_down" => pass.top_down,
        "cse" => pass.cse,
        "passses" => pass.passses,
        "enable_convert_to_convolution" => pass.enable_convert_to_convolution,
        "enable_auto_batching_passes" => pass.enable_auto_batching_passes,
        "structured_tensors_detection" => pass.structured_tensors_detection,
    )
end

"""
    EnzymeHLOUnrollPass(; kwargs...)

`enzyme-hlo-unroll`: Unroll stablehlo

# Options
- `max_num_iterations::Cint=-1`: Only unroll if total iterations is less than this value. If -1, no limit.
- `max_operation_threshold::Cint=-1`: Only unroll if total operations is less than this value. If -1, no limit.
- `max_bounded_iterations::Cint=-1`: A loop whose limit is only bounded unrolls to at most this many trips. If -1, as max-num-iterations.
- `bounded_guard_if::Bool=false`: Put the copies past a bounded loop's certain trips under a stablehlo.if rather than run them and select their results.
"""
@kwdef struct EnzymeHLOUnrollPass <: Pass
    max_num_iterations::Union{Nothing,Cint} = nothing
    max_operation_threshold::Union{Nothing,Cint} = nothing
    max_bounded_iterations::Union{Nothing,Cint} = nothing
    bounded_guard_if::Union{Nothing,Bool} = nothing
end
argument(::EnzymeHLOUnrollPass) = "enzyme-hlo-unroll"
export EnzymeHLOUnrollPass
function options(pass::EnzymeHLOUnrollPass)
    return (
        "max-num-iterations" => pass.max_num_iterations,
        "max-operation-threshold" => pass.max_operation_threshold,
        "max-bounded-iterations" => pass.max_bounded_iterations,
        "bounded-guard-if" => pass.bounded_guard_if,
    )
end

"""
    EnzymeLiftControlFlowToSCFPass(; kwargs...)

`enzyme-lift-cf-to-scf`: Lift ControlFlow dialect to SCF dialect


Lifts ControlFlow operations to SCF dialect operations.

This pass is prefixed with \"lift\" instead of \"convert\" as it is not always
guaranteed to replace all ControlFlow ops.
If a region contains only a single kind of return-like operation, all
ControlFlow operations will be replaced successfully.
Otherwise a single ControlFlow switch branching to one block per return-like
operation kind remains.

This pass may need to create unreachable terminators in case of infinite
loops, which is only supported for \'func.func\' for now. If you potentially
have infinite loops inside CFG regions not belonging to \'func.func\',
consider using `transformCFGToSCF` function directly with corresponding
`CFGToSCFInterface::createUnreachableTerminator` implementation.

# Options
- `rewrite_index_switch::Bool=true`: Rewrite scf.index_switch to a chain of scf.if ops
"""
@kwdef struct EnzymeLiftControlFlowToSCFPass <: Pass
    rewrite_index_switch::Union{Nothing,Bool} = nothing
end
argument(::EnzymeLiftControlFlowToSCFPass) = "enzyme-lift-cf-to-scf"
export EnzymeLiftControlFlowToSCFPass
function options(pass::EnzymeLiftControlFlowToSCFPass)
    return ("rewrite_index_switch" => pass.rewrite_index_switch,)
end

"""
    EnzymeRefineArgumentsPass(; kwargs...)

`enzyme-refine-arguments`: Refine function arguments with potential type conversion.

# Options
- `refined_types::Vector{String}`: List of refined types for function arguments
"""
@kwdef struct EnzymeRefineArgumentsPass <: Pass
    refined_types::Union{Nothing,Vector{String}} = nothing
end
argument(::EnzymeRefineArgumentsPass) = "enzyme-refine-arguments"
export EnzymeRefineArgumentsPass
options(pass::EnzymeRefineArgumentsPass) = ("refined-types" => pass.refined_types,)

"""
    FixGPUFunc(; kwargs...)

`fix-gpu-func`: Fix nested calls to gpu functions we generate in the frontend
"""
@kwdef struct FixGPUFunc <: Pass end
argument(::FixGPUFunc) = "fix-gpu-func"
export FixGPUFunc

"""
    FuseJITPass(; kwargs...)

`fuse-jit`: Fuse JIT calls

# Options
- `top_down::Bool=false`: Use top down traversal
- `dag::Bool=true`: Fuse JIT calls connected by data dependency
- `adjacent::Bool=false`: Fuse communication JIT calls separated only by ops without memory effects
"""
@kwdef struct FuseJITPass <: Pass
    top_down::Union{Nothing,Bool} = nothing
    dag::Union{Nothing,Bool} = nothing
    adjacent::Union{Nothing,Bool} = nothing
end
argument(::FuseJITPass) = "fuse-jit"
export FuseJITPass
function options(pass::FuseJITPass)
    return ("top_down" => pass.top_down, "dag" => pass.dag, "adjacent" => pass.adjacent)
end

"""
    GPULaunchRecognition(; kwargs...)

`gpu-launch-recognition`: Recognize and convert GPU kernel launches to GPU dialect operations

# Options
- `use_launch_func::Bool=false`: Convert Periodic Concat to Manual Computation with CollectivePermute
- `backend::String="cuda"`: HW backend
- `index_bitwidth::Cuint=64`: Bitwidth of the index type in the data layout of created GPU modules
"""
@kwdef struct GPULaunchRecognition <: Pass
    use_launch_func::Union{Nothing,Bool} = nothing
    backend::Union{Nothing,String} = nothing
    index_bitwidth::Union{Nothing,Cuint} = nothing
end
argument(::GPULaunchRecognition) = "gpu-launch-recognition"
export GPULaunchRecognition
function options(pass::GPULaunchRecognition)
    return (
        "use_launch_func" => pass.use_launch_func,
        "backend" => pass.backend,
        "index-bitwidth" => pass.index_bitwidth,
    )
end

"""
    GpuModuleToBinarySink(; kwargs...)

`enzymexla-gpu-module-to-binary`: Serialize GPU modules to binaries, sinking cheap address arithmetic after the LLVM optimization pipeline


Drop-in for the upstream `gpu-module-to-binary` pass that additionally
rematerializes cheap integer/address computations next to their uses on
the optimized LLVM IR, immediately before ISA generation. Running after
the target\'s optimization pipeline means EarlyCSE/GVN can no longer
re-hoist the clones, shortening live ranges that otherwise inflate
register pressure in large kernels.

By default, sets `-nvptx-fma-level=1` when the NVPTX target is registered
and the option has not already been specified, matching nvcc/XLA FMA
contraction behavior. Additional LLVM command-line options can be forwarded
via `llvm-opts`.

# Options
- `toolkit::String=""`: Toolkit path.
- `l::Vector{String}`: Extra files to link to.
- `opts::String=""`: Command line options to pass to the tools.
- `llvm_opts::String=""`: Command line options to forward to LLVM.
- `format::String="fatbin"`: The target representation of the compilation process.
- `section::String=""`: ELF section where binary is to be located.
- `sink::Cint=2`: 0: no sinking; 1: sink only within the defining loop; 2: also sink into deeper loops
- `dump::Bool=false`: Print each serialized module's LLVM IR as handed to instruction selection, after any sinking
- `parallel::Bool=false`: Serialize gpu.modules concurrently on the context's thread pool (ignored when dump is set)
"""
@kwdef struct GpuModuleToBinarySink <: Pass
    toolkit::Union{Nothing,String} = nothing
    l::Union{Nothing,Vector{String}} = nothing
    opts::Union{Nothing,String} = nothing
    llvm_opts::Union{Nothing,String} = nothing
    format::Union{Nothing,String} = nothing
    section::Union{Nothing,String} = nothing
    sink::Union{Nothing,Cint} = nothing
    dump::Union{Nothing,Bool} = nothing
    parallel::Union{Nothing,Bool} = nothing
end
argument(::GpuModuleToBinarySink) = "enzymexla-gpu-module-to-binary"
export GpuModuleToBinarySink
function options(pass::GpuModuleToBinarySink)
    return (
        "toolkit" => pass.toolkit,
        "l" => pass.l,
        "opts" => pass.opts,
        "llvm-opts" => pass.llvm_opts,
        "format" => pass.format,
        "section" => pass.section,
        "sink" => pass.sink,
        "dump" => pass.dump,
        "parallel" => pass.parallel,
    )
end

"""
    HoistAllocasPass(; kwargs...)

`hoist-allocas`: Move stack allocations to the start of the region that frees them
"""
@kwdef struct HoistAllocasPass <: Pass end
argument(::HoistAllocasPass) = "hoist-allocas"
export HoistAllocasPass

"""
    InvokeToCallPass(; kwargs...)

`invoke-to-call`: Call, rather than invoke, the callees that cannot unwind
"""
@kwdef struct InvokeToCallPass <: Pass end
argument(::InvokeToCallPass) = "invoke-to-call"
export InvokeToCallPass

"""
    JITCallToJITRegionPass(; kwargs...)

`jit-call-to-jit-region`: Inline jit_calls into jit_regions


Replaces each jit_call of a single-block function returning nothing, whose
arguments are pointers or memrefs holding its tensor operands, by a
jit_region running a copy of the function\'s body on the buffers of the
operands. Pointer arguments are pointers to the buffers. Calls of other
functions are left alone, and private functions left without uses are
erased.
"""
@kwdef struct JITCallToJITRegionPass <: Pass end
argument(::JITCallToJITRegionPass) = "jit-call-to-jit-region"
export JITCallToJITRegionPass

"""
    JITRegionToJITCallPass(; kwargs...)

`jit-region-to-jit-call`: Outline jit_regions into functions called by jit_calls


Moves the body of each jit_region into a new private function taking the
region\'s buffers as memref arguments, and replaces the region by a
jit_call of that function with the same operands, aliases and attributes.
Constants defined above the region and used in it are cloned into the
function. Its gpu_wrappers are placed in async.executes waiting on the
stream XLA runs the jit_call on, which convert-parallel-to-gpu1 gives to
the kernels it launches.
"""
@kwdef struct JITRegionToJITCallPass <: Pass end
argument(::JITRegionToJITCallPass) = "jit-region-to-jit-call"
export JITRegionToJITCallPass

"""
    KernelCastPass(; kwargs...)

`kernelcast`: Cast GPU kernel floating point type based on enzymexla.float_type attribute
"""
@kwdef struct KernelCastPass <: Pass end
argument(::KernelCastPass) = "kernelcast"
export KernelCastPass

"""
    LLVMToAffineAccessPass(; kwargs...)

`llvm-to-affine-access`
"""
@kwdef struct LLVMToAffineAccessPass <: Pass end
argument(::LLVMToAffineAccessPass) = "llvm-to-affine-access"
export LLVMToAffineAccessPass

"""
    LLVMToMemrefAccessPass(; kwargs...)

`llvm-to-memref-access`
"""
@kwdef struct LLVMToMemrefAccessPass <: Pass end
argument(::LLVMToMemrefAccessPass) = "llvm-to-memref-access"
export LLVMToMemrefAccessPass

"""
    LibDeviceFuncsRaisingPass(; kwargs...)

`libdevice-funcs-raise`: Raise libdevice function calls to arith/math operations

# Options
- `remove_freeze::Bool=true`: Whether to remove llvm freeze operations
"""
@kwdef struct LibDeviceFuncsRaisingPass <: Pass
    remove_freeze::Union{Nothing,Bool} = nothing
end
argument(::LibDeviceFuncsRaisingPass) = "libdevice-funcs-raise"
export LibDeviceFuncsRaisingPass
options(pass::LibDeviceFuncsRaisingPass) = ("remove_freeze" => pass.remove_freeze,)

"""
    LowerAlignedAffineAccessesPass(; kwargs...)

`lower-aligned-affine-accesses`: Lower affine accesses that carry an alignment attribute to memref accesses that keep it


llvm-to-affine-access records the alignment of the access it raised as an
attribute on the affine.load/affine.store it made. Upstream lower-affine
rebuilds those as memref accesses without carrying attributes over, so the
recorded alignment is lost and the final llvm access is emitted at the
element type\'s ABI alignment -- which may promise more than the pointer
holds (a 16-byte member swap clang emits as `load i128, align 8`).

Run before lower-affine, this lowers exactly the accesses that carry an
alignment attribute, keeping their attributes; lower-affine handles the
affine.apply this leaves behind, and everything else, as before.
"""
@kwdef struct LowerAlignedAffineAccessesPass <: Pass end
argument(::LowerAlignedAffineAccessesPass) = "lower-aligned-affine-accesses"
export LowerAlignedAffineAccessesPass

"""
    LowerComplexOperationsPass(; kwargs...)

`lower-complex-operations`: Lower operations on complex-element tensor types to use real elements with an extra dimension.

# Options
- `concat_dimension::String="first"`: Dimension to concatenate ('first' or 'last')
"""
@kwdef struct LowerComplexOperationsPass <: Pass
    concat_dimension::Union{Nothing,String} = nothing
end
argument(::LowerComplexOperationsPass) = "lower-complex-operations"
export LowerComplexOperationsPass
options(pass::LowerComplexOperationsPass) = ("concat-dimension" => pass.concat_dimension,)

"""
    LowerEnzymeJacobianStableHLO(; kwargs...)

`lower-enzyme-jacobian-stablehlo`: Lowers JVPs/VJPs in StableHLO to fwddiff/autodiff calls
"""
@kwdef struct LowerEnzymeJacobianStableHLO <: Pass end
argument(::LowerEnzymeJacobianStableHLO) = "lower-enzyme-jacobian-stablehlo"
export LowerEnzymeJacobianStableHLO

"""
    LowerEnzymeXLABLASPass(; kwargs...)

`lower-enzymexla-blas`: Lower enzymexla.blas ops to stablehlo

# Options
- `backend::String="cpu"`: HW backend
- `blas_int_width::Cint=64`: Blas int width (32 or 64). Only used for CPU backend.
"""
@kwdef struct LowerEnzymeXLABLASPass <: Pass
    backend::Union{Nothing,String} = nothing
    blas_int_width::Union{Nothing,Cint} = nothing
end
argument(::LowerEnzymeXLABLASPass) = "lower-enzymexla-blas"
export LowerEnzymeXLABLASPass
function options(pass::LowerEnzymeXLABLASPass)
    return ("backend" => pass.backend, "blas_int_width" => pass.blas_int_width)
end

"""
    LowerEnzymeXLALapackPass(; kwargs...)

`lower-enzymexla-lapack`: Lower enzymexla.lapack ops to stablehlo

# Options
- `backend::String="cpu"`: HW backend
- `blas_int_width::Cint=64`: Blas int width (32 or 64). Only used for CPU backend.
"""
@kwdef struct LowerEnzymeXLALapackPass <: Pass
    backend::Union{Nothing,String} = nothing
    blas_int_width::Union{Nothing,Cint} = nothing
end
argument(::LowerEnzymeXLALapackPass) = "lower-enzymexla-lapack"
export LowerEnzymeXLALapackPass
function options(pass::LowerEnzymeXLALapackPass)
    return ("backend" => pass.backend, "blas_int_width" => pass.blas_int_width)
end

"""
    LowerEnzymeXLALinalgPass(; kwargs...)

`lower-enzymexla-linalg`: Lower enzymexla linalg ops

# Options
- `backend::String="cpu"`: HW backend
- `blas_int_width::Cint=64`: Blas int width (32 or 64). Only used for CPU backend.
"""
@kwdef struct LowerEnzymeXLALinalgPass <: Pass
    backend::Union{Nothing,String} = nothing
    blas_int_width::Union{Nothing,Cint} = nothing
end
argument(::LowerEnzymeXLALinalgPass) = "lower-enzymexla-linalg"
export LowerEnzymeXLALinalgPass
function options(pass::LowerEnzymeXLALinalgPass)
    return ("backend" => pass.backend, "blas_int_width" => pass.blas_int_width)
end

"""
    LowerEnzymeXLAMLPass(; kwargs...)

`lower-enzymexla-ml`: Lower enzymexla math ops to stablehlo (deprecated alias for lower-enzymexla-math)

# Options
- `backend::String="cpu"`: HW backend
- `decompose_tpu_fma::Bool=true`: Always decompose stablehlo.fma to multiply and add on TPU
"""
@kwdef struct LowerEnzymeXLAMLPass <: Pass
    backend::Union{Nothing,String} = nothing
    decompose_tpu_fma::Union{Nothing,Bool} = nothing
end
argument(::LowerEnzymeXLAMLPass) = "lower-enzymexla-ml"
export LowerEnzymeXLAMLPass
function options(pass::LowerEnzymeXLAMLPass)
    return ("backend" => pass.backend, "decompose-tpu-fma" => pass.decompose_tpu_fma)
end

"""
    LowerEnzymeXLAMPIPass(; kwargs...)

`lower-enzymexla-mpi`: Lower MPI Ops to LLVM

# Options
- `backend::String="cpu"`: HW backend
- `ncclCommPtr::UInt64=0`: Pointer to nccl communicator instance
"""
@kwdef struct LowerEnzymeXLAMPIPass <: Pass
    backend::Union{Nothing,String} = nothing
    ncclCommPtr::Union{Nothing,UInt64} = nothing
end
argument(::LowerEnzymeXLAMPIPass) = "lower-enzymexla-mpi"
export LowerEnzymeXLAMPIPass
function options(pass::LowerEnzymeXLAMPIPass)
    return ("backend" => pass.backend, "ncclCommPtr" => pass.ncclCommPtr)
end

"""
    LowerEnzymeXLAMathPass(; kwargs...)

`lower-enzymexla-math`: Lower enzymexla math ops to stablehlo

# Options
- `backend::String="cpu"`: HW backend
- `decompose_tpu_fma::Bool=true`: Always decompose stablehlo.fma to multiply and add on TPU
"""
@kwdef struct LowerEnzymeXLAMathPass <: Pass
    backend::Union{Nothing,String} = nothing
    decompose_tpu_fma::Union{Nothing,Bool} = nothing
end
argument(::LowerEnzymeXLAMathPass) = "lower-enzymexla-math"
export LowerEnzymeXLAMathPass
function options(pass::LowerEnzymeXLAMathPass)
    return ("backend" => pass.backend, "decompose-tpu-fma" => pass.decompose_tpu_fma)
end

"""
    LowerImpulseToStableHLOPass(; kwargs...)

`lower-impulse-to-stablehlo`: Lower Impulse dialect ops to StableHLO


Lower Impulse dialect ops (loop, dot, cholesky, triangular_solve, random, etc.)
to StableHLO dialect operations.

# Options
- `backend::String="cpu"`: HW backend
- `debug_dump::Bool=false`: Enable debug dump
"""
@kwdef struct LowerImpulseToStableHLOPass <: Pass
    backend::Union{Nothing,String} = nothing
    debug_dump::Union{Nothing,Bool} = nothing
end
argument(::LowerImpulseToStableHLOPass) = "lower-impulse-to-stablehlo"
export LowerImpulseToStableHLOPass
function options(pass::LowerImpulseToStableHLOPass)
    return ("backend" => pass.backend, "debug-dump" => pass.debug_dump)
end

"""
    LowerImpulseTraceOpsPass(; kwargs...)

`lower-impulse-trace-ops`: Lower Impulse trace manipulation ops to JIT calls


Lower Impulse ops that requires JIT calls

# Options
- `backend::String="cpu"`: HW backend
"""
@kwdef struct LowerImpulseTraceOpsPass <: Pass
    backend::Union{Nothing,String} = nothing
end
argument(::LowerImpulseTraceOpsPass) = "lower-impulse-trace-ops"
export LowerImpulseTraceOpsPass
options(pass::LowerImpulseTraceOpsPass) = ("backend" => pass.backend,)

"""
    LowerJITPass(; kwargs...)

`lower-jit`: Lower jit call to custom call

# Options
- `jit::Bool=true`: Whether to jit the kernel
- `dump_final_module::Bool=false`: whether to dump the final module before jit
"""
@kwdef struct LowerJITPass <: Pass
    jit::Union{Nothing,Bool} = nothing
    dump_final_module::Union{Nothing,Bool} = nothing
end
argument(::LowerJITPass) = "lower-jit"
export LowerJITPass
function options(pass::LowerJITPass)
    return ("jit" => pass.jit, "dump_final_module" => pass.dump_final_module)
end

"""
    LowerKernelPass(; kwargs...)

`lower-kernel`: Lower kernel to custom call

# Options
- `backend::String="cuda"`: HW backend
"""
@kwdef struct LowerKernelPass <: Pass
    backend::Union{Nothing,String} = nothing
end
argument(::LowerKernelPass) = "lower-kernel"
export LowerKernelPass
options(pass::LowerKernelPass) = ("backend" => pass.backend,)

"""
    LowerKernelToPolygeistPass(; kwargs...)

`lower-kernel-to-polygeist`: Expose kernel calls as differentiable parallel loops


Replaces each kernel_call by a jit_call of a new function taking the
kernel\'s pointer arguments, which runs the kernel body over an
affine.parallel of its grid and blocks. With `gpu-wrapper`, the loop is
in a gpu_wrapper so that it runs on the device; without, it runs on the
host.

# Options
- `gpu_wrapper::Bool=true`: Run the kernel body in a gpu_wrapper, on the device, rather than on the host
"""
@kwdef struct LowerKernelToPolygeistPass <: Pass
    gpu_wrapper::Union{Nothing,Bool} = nothing
end
argument(::LowerKernelToPolygeistPass) = "lower-kernel-to-polygeist"
export LowerKernelToPolygeistPass
options(pass::LowerKernelToPolygeistPass) = ("gpu-wrapper" => pass.gpu_wrapper,)

"""
    LowerTritonPass(; kwargs...)

`lower-triton`: Lower Triton to xla custom call

# Options
- `backend::String="cuda"`: HW backend
"""
@kwdef struct LowerTritonPass <: Pass
    backend::Union{Nothing,String} = nothing
end
argument(::LowerTritonPass) = "lower-triton"
export LowerTritonPass
options(pass::LowerTritonPass) = ("backend" => pass.backend,)

"""
    MapSymbolPass(; kwargs...)

`map-symbol`: Register a symbol to address mapping


Register a symbol to address mapping, mainly used for JIT.

This pass is not thought to be used on a regular pipeline. It exists because
some transformation passes fail to run when run through `enzymexlamlir-opt`. 
As they rely on taking symbols from the symbol table, it fails because such
symbols are registered on runtime initialization by a frontend (e.g.
Reactant).

This pass is a workaround to register the symbols with mock values as if you
were calling `EnzymeJaxMapSymbol`. This pass should only be used for
testing.

# Options
- `symbols::Vector{String}`: List of symbols to register with mock values
"""
@kwdef struct MapSymbolPass <: Pass
    symbols::Union{Nothing,Vector{String}} = nothing
end
argument(::MapSymbolPass) = "map-symbol"
export MapSymbolPass
options(pass::MapSymbolPass) = ("symbols" => pass.symbols,)

"""
    MarkFunctionMemoryEffectsPass(; kwargs...)

`mark-func-memory-effects`: Attach enzymexla.memory_effects attribute summarizing memory access

# Options
- `max_iterations::Int32=8`: propgate memory effects up to this many iterations (only for call graphs with cycles)
- `assume_no_memory_effects::Bool=false`: assume no memory effects for ops not implementing MemoryEffectOpInterface
"""
@kwdef struct MarkFunctionMemoryEffectsPass <: Pass
    max_iterations::Union{Nothing,Int32} = nothing
    assume_no_memory_effects::Union{Nothing,Bool} = nothing
end
argument(::MarkFunctionMemoryEffectsPass) = "mark-func-memory-effects"
export MarkFunctionMemoryEffectsPass
function options(pass::MarkFunctionMemoryEffectsPass)
    return (
        "max_iterations" => pass.max_iterations,
        "assume_no_memory_effects" => pass.assume_no_memory_effects,
    )
end

"""
    MergeGPUModulesPass(; kwargs...)

`merge-gpu-modules`: Merge all gpu modules into one
"""
@kwdef struct MergeGPUModulesPass <: Pass end
argument(::MergeGPUModulesPass) = "merge-gpu-modules"
export MergeGPUModulesPass

"""
    MultiFloatConversionPass(; kwargs...)

`multi-float-conversion`: Rewrite floating-point computations to use multi-float representation (tensor of 2xY).

# Options
- `source_type::String="f64"`: Source floating-point type (e.g., f64, f32)
- `target_type::String="f32"`: Target floating-point type (e.g., f32, f16, bf16)
- `concat_dimension::String="first"`: Dimension to concatenate ('first' or 'last')
- `expansion_size::Int32=2`: Number of limbs for expansion (1 or 2)
- `convert_signatures::Bool=false`: Whether to convert function signatures
- `div_substeps::Int32=0`: Number of Newton-Raphson iterations for division (0 for Dekker's algorithm)
- `dot_general_to_reduce::Bool=true`: Whether to rewrite dot_general to mul + reduce as preprocessing
- `precise_reduce::Bool=false`: Whether to use precise MultiFloat reduction with custom addition in block
"""
@kwdef struct MultiFloatConversionPass <: Pass
    source_type::Union{Nothing,String} = nothing
    target_type::Union{Nothing,String} = nothing
    concat_dimension::Union{Nothing,String} = nothing
    expansion_size::Union{Nothing,Int32} = nothing
    convert_signatures::Union{Nothing,Bool} = nothing
    div_substeps::Union{Nothing,Int32} = nothing
    dot_general_to_reduce::Union{Nothing,Bool} = nothing
    precise_reduce::Union{Nothing,Bool} = nothing
end
argument(::MultiFloatConversionPass) = "multi-float-conversion"
export MultiFloatConversionPass
function options(pass::MultiFloatConversionPass)
    return (
        "source-type" => pass.source_type,
        "target-type" => pass.target_type,
        "concat-dimension" => pass.concat_dimension,
        "expansion-size" => pass.expansion_size,
        "convert-signatures" => pass.convert_signatures,
        "div-substeps" => pass.div_substeps,
        "dot-general-to-reduce" => pass.dot_general_to_reduce,
        "precise-reduce" => pass.precise_reduce,
    )
end

"""
    OptimizeCommunication(; kwargs...)

`optimize-communication`: Optimize communication

# Options
- `periodic_concat::Cint=0`: Convert Periodic Concat to Manual Computation with CollectivePermute
- `rotate_comm::Cint=0`: Convert Rotate to Manual Computation with CollectivePermute
- `rotate_spmd::Cint=0`: Convert Rotate to Spmd custom call
- `multi_buffer::Cint=0`: Force multi-X to buffer
- `multirotate_spmd::Cint=0`: Convert MultiRotate to Manual Computation with CollectivePermute
- `wrap_custom_call::Cint=0`: Convert Wrap to Spmd custom call
- `multirotate_custom_call::Cint=0`: Convert MultiRotate to Spmd custom call
- `multislice_custom_call::Cint=0`: Convert MultiSlice to Spmd custom call
- `multipad_custom_call::Cint=0`: Convert MultiPad to Spmd custom call
- `rotate_to_pad_comm::Cint=1`: Perform a rotate with Padding to optimize the communication
- `wrap_comm::Cint=0`: Convert Wrap to Manual Computation with CollectivePermute
- `extend_comm::Cint=0`: Convert Extend to Manual Computation with CollectivePermute
- `dus_to_pad_manual_comp_comm::Cint=0`: Perform a DUS with Padding with Manual Computation to optimize the communication
- `dus_to_pad_comm::Cint=1`: Perform a DUS with Padding to optimize the communication
- `dus_sink_slices_comm::Cint=0`: Move the slices feeding the update of a DUS on a sharded dimension down to the DUS, recomputing the update at the full extent
- `dus_sink_slices_max_extra_percent::Cint=100`: Largest amount of discarded work dus_sink_slices_comm may add, as a percentage of the update's size along the dimension
- `concat_two_operands_comm::Cint=0`: Convert Concatenate two operands to Manual Computation with CollectivePermute
- `concat_to_dus::Cint=0`: Perform a Concatenate with Padding to optimize the communication
- `concat_to_dus_any::Cint=0`: Perform a Concatenate with Padding to optimize the communication
- `concat_to_rotatepad::Cint=0`: Perform a Concatenate with Padding to optimize the communication
- `concat_to_pad_comm::Cint=1`: Perform a Concatenate with Padding to optimize the communication
- `extend_to_pad_comm::Cint=1`: Perform an Extend with Padding to optimize the communication
- `extend_to_pad_comm2::Cint=0`: Perform an Extend with Padding to optimize the communication
- `concat_two_dus_like::Cint=0`: Perform a two-concat with pads and a manual select
- `extend_dus_like::Cint=0`: Perform a two-concat with pads and a manual select
- `dus_of_concat_slices::Cint=2`: Optimize DUS of concat of slices
- `wrap_to_pad_comm::Cint=1`: Perform a Wrap with Padding to optimize the communication
- `wrap_to_rotate::Cint=0`: Rewrite Wrap operations in terms of Extend and Rotate
- `updatewithoutcorners_to_select::Cint=1`: Rewrite updatewithoutcorners_to_select to a select
- `reorder_associative::Cint=1`: Reorder associative operations to minimize communication
"""
@kwdef struct OptimizeCommunication <: Pass
    periodic_concat::Union{Nothing,Cint} = nothing
    rotate_comm::Union{Nothing,Cint} = nothing
    rotate_spmd::Union{Nothing,Cint} = nothing
    multi_buffer::Union{Nothing,Cint} = nothing
    multirotate_spmd::Union{Nothing,Cint} = nothing
    wrap_custom_call::Union{Nothing,Cint} = nothing
    multirotate_custom_call::Union{Nothing,Cint} = nothing
    multislice_custom_call::Union{Nothing,Cint} = nothing
    multipad_custom_call::Union{Nothing,Cint} = nothing
    rotate_to_pad_comm::Union{Nothing,Cint} = nothing
    wrap_comm::Union{Nothing,Cint} = nothing
    extend_comm::Union{Nothing,Cint} = nothing
    dus_to_pad_manual_comp_comm::Union{Nothing,Cint} = nothing
    dus_to_pad_comm::Union{Nothing,Cint} = nothing
    dus_sink_slices_comm::Union{Nothing,Cint} = nothing
    dus_sink_slices_max_extra_percent::Union{Nothing,Cint} = nothing
    concat_two_operands_comm::Union{Nothing,Cint} = nothing
    concat_to_dus::Union{Nothing,Cint} = nothing
    concat_to_dus_any::Union{Nothing,Cint} = nothing
    concat_to_rotatepad::Union{Nothing,Cint} = nothing
    concat_to_pad_comm::Union{Nothing,Cint} = nothing
    extend_to_pad_comm::Union{Nothing,Cint} = nothing
    extend_to_pad_comm2::Union{Nothing,Cint} = nothing
    concat_two_dus_like::Union{Nothing,Cint} = nothing
    extend_dus_like::Union{Nothing,Cint} = nothing
    dus_of_concat_slices::Union{Nothing,Cint} = nothing
    wrap_to_pad_comm::Union{Nothing,Cint} = nothing
    wrap_to_rotate::Union{Nothing,Cint} = nothing
    updatewithoutcorners_to_select::Union{Nothing,Cint} = nothing
    reorder_associative::Union{Nothing,Cint} = nothing
end
argument(::OptimizeCommunication) = "optimize-communication"
export OptimizeCommunication
function options(pass::OptimizeCommunication)
    return (
        "periodic_concat" => pass.periodic_concat,
        "rotate_comm" => pass.rotate_comm,
        "rotate_spmd" => pass.rotate_spmd,
        "multi_buffer" => pass.multi_buffer,
        "multirotate_spmd" => pass.multirotate_spmd,
        "wrap_custom_call" => pass.wrap_custom_call,
        "multirotate_custom_call" => pass.multirotate_custom_call,
        "multislice_custom_call" => pass.multislice_custom_call,
        "multipad_custom_call" => pass.multipad_custom_call,
        "rotate_to_pad_comm" => pass.rotate_to_pad_comm,
        "wrap_comm" => pass.wrap_comm,
        "extend_comm" => pass.extend_comm,
        "dus_to_pad_manual_comp_comm" => pass.dus_to_pad_manual_comp_comm,
        "dus_to_pad_comm" => pass.dus_to_pad_comm,
        "dus_sink_slices_comm" => pass.dus_sink_slices_comm,
        "dus_sink_slices_max_extra_percent" => pass.dus_sink_slices_max_extra_percent,
        "concat_two_operands_comm" => pass.concat_two_operands_comm,
        "concat_to_dus" => pass.concat_to_dus,
        "concat_to_dus_any" => pass.concat_to_dus_any,
        "concat_to_rotatepad" => pass.concat_to_rotatepad,
        "concat_to_pad_comm" => pass.concat_to_pad_comm,
        "extend_to_pad_comm" => pass.extend_to_pad_comm,
        "extend_to_pad_comm2" => pass.extend_to_pad_comm2,
        "concat_two_dus_like" => pass.concat_two_dus_like,
        "extend_dus_like" => pass.extend_dus_like,
        "dus_of_concat_slices" => pass.dus_of_concat_slices,
        "wrap_to_pad_comm" => pass.wrap_to_pad_comm,
        "wrap_to_rotate" => pass.wrap_to_rotate,
        "updatewithoutcorners_to_select" => pass.updatewithoutcorners_to_select,
        "reorder_associative" => pass.reorder_associative,
    )
end

"""
    ParallelLICM(; kwargs...)

`parallel-licm`: Perform LICM on known parallel (and serial) loops
"""
@kwdef struct ParallelLICM <: Pass end
argument(::ParallelLICM) = "parallel-licm"
export ParallelLICM

"""
    ParallelLower(; kwargs...)

`parallel-lower`: Lower gpu launch op to parallel ops

# Options
- `wrapParallelOps::Bool=false`: Whether to throw a pass error if not fully raised
"""
@kwdef struct ParallelLower <: Pass
    wrapParallelOps::Union{Nothing,Bool} = nothing
end
argument(::ParallelLower) = "parallel-lower"
export ParallelLower
options(pass::ParallelLower) = ("wrapParallelOps" => pass.wrapParallelOps,)

"""
    PartialSymmetryAnnotatePass(; kwargs...)

`partial-symmetry-annotate`: Annotate operations using partial symmetry analysis
"""
@kwdef struct PartialSymmetryAnnotatePass <: Pass end
argument(::PartialSymmetryAnnotatePass) = "partial-symmetry-annotate"
export PartialSymmetryAnnotatePass

"""
    PolygeistMem2Reg(; kwargs...)

`polygeist-mem2reg`: Replace scf.if and similar with affine.if
"""
@kwdef struct PolygeistMem2Reg <: Pass end
argument(::PolygeistMem2Reg) = "polygeist-mem2reg"
export PolygeistMem2Reg

"""
    PrintLocationPass(; kwargs...)

`print-location`: Print locations of attributed operations

# Options
- `print::Bool=true`: Whether to print the location
- `attach::Bool=true`: Whether to attach the location as attribute
"""
@kwdef struct PrintLocationPass <: Pass
    print::Union{Nothing,Bool} = nothing
    attach::Union{Nothing,Bool} = nothing
end
argument(::PrintLocationPass) = "print-location"
export PrintLocationPass
options(pass::PrintLocationPass) = ("print" => pass.print, "attach" => pass.attach)

"""
    PrintPass(; kwargs...)

`print`: Print the module

# Options
- `stdout::Bool=true`: Whether to print to stdout (vs stderr)
- `debug::Bool=false`: Whether to print to stdout (vs stderr)
- `generic::Bool=false`: Whether to print to generic mlir form
- `filename::String`: If not-empty, will print the module to a file
"""
@kwdef struct PrintPass <: Pass
    stdout::Union{Nothing,Bool} = nothing
    debug::Union{Nothing,Bool} = nothing
    generic::Union{Nothing,Bool} = nothing
    filename::Union{Nothing,String} = nothing
end
argument(::PrintPass) = "print"
export PrintPass
function options(pass::PrintPass)
    return (
        "stdout" => pass.stdout,
        "debug" => pass.debug,
        "generic" => pass.generic,
        "filename" => pass.filename,
    )
end

"""
    PropagateConstantBoundsPass(; kwargs...)

`propagate-constant-bounds`: Propagate constant bounds


Propagate constant bounds information:
1. thread index 
2. Block dimension 
3. Block index.
Additionally, set all the following attributes for all kernel pointers:
1. align 128
2. no alias 
3. dereferenceable = tensor.size() * sizeof(element_type)
"""
@kwdef struct PropagateConstantBoundsPass <: Pass end
argument(::PropagateConstantBoundsPass) = "propagate-constant-bounds"
export PropagateConstantBoundsPass

"""
    RaiseTritonCustomCallPass(; kwargs...)

`raise-triton-custom-call`: Raise triton custom kernel call
"""
@kwdef struct RaiseTritonCustomCallPass <: Pass end
argument(::RaiseTritonCustomCallPass) = "raise-triton-custom-call"
export RaiseTritonCustomCallPass

"""
    RemoveAtomicsPass(; kwargs...)

`remove-atomics`: Remove unnecessary atomics
"""
@kwdef struct RemoveAtomicsPass <: Pass end
argument(::RemoveAtomicsPass) = "remove-atomics"
export RemoveAtomicsPass

"""
    RemoveDuplicateFuncDefPass(; kwargs...)

`remove-duplicate-func-def`: Remove duplicate function definitions
"""
@kwdef struct RemoveDuplicateFuncDefPass <: Pass end
argument(::RemoveDuplicateFuncDefPass) = "remove-duplicate-func-def"
export RemoveDuplicateFuncDefPass

"""
    RestorePreserveNVVMPass(; kwargs...)

`restore-preserve-nvvm`: Undo PreserveNVVM(Begin)'s linkage and inlining fixups once the raising has consumed the calls they protected
"""
@kwdef struct RestorePreserveNVVMPass <: Pass end
argument(::RestorePreserveNVVMPass) = "restore-preserve-nvvm"
export RestorePreserveNVVMPass

"""
    SCFCPUify(; kwargs...)

`cpuify`: remove barrier ig

# Options
- `method::String="distribute"`: Method of doing distribution
"""
@kwdef struct SCFCPUify <: Pass
    method::Union{Nothing,String} = nothing
end
argument(::SCFCPUify) = "cpuify"
export SCFCPUify
options(pass::SCFCPUify) = ("method" => pass.method,)

"""
    SCFCanonicalizeFor(; kwargs...)

`canonicalize-scf-for`: Run some additional canonicalization for scf::for
"""
@kwdef struct SCFCanonicalizeFor <: Pass end
argument(::SCFCanonicalizeFor) = "canonicalize-scf-for"
export SCFCanonicalizeFor

"""
    SCFParallelLoopUnroll(; kwargs...)

`scf-parallel-loop-unroll`: Unroll and interleave scf parallel loops

# Options
- `unrollFactor::Cint=2`: Unroll factor
"""
@kwdef struct SCFParallelLoopUnroll <: Pass
    unrollFactor::Union{Nothing,Cint} = nothing
end
argument(::SCFParallelLoopUnroll) = "scf-parallel-loop-unroll"
export SCFParallelLoopUnroll
options(pass::SCFParallelLoopUnroll) = ("unrollFactor" => pass.unrollFactor,)

"""
    SCFParallelSerialization(; kwargs...)

`parallel-serialization`: Serialize SCF parallel loops
"""
@kwdef struct SCFParallelSerialization <: Pass end
argument(::SCFParallelSerialization) = "parallel-serialization"
export SCFParallelSerialization

"""
    SROAWrappersPass(; kwargs...)

`sroa-wrappers`: Run LLVM SROA (Scalar Replacement of Aggregates)

# Options
- `dump_prellvm::Bool=false`: Whether to dump LLVM before optimizations
- `dump_postllvm::Bool=false`: Whether to dump LLVM after optimizations
- `instcombine::Bool=false`: Whether to run instcombine
- `instsimplify::Bool=true`: Whether to run instsimplify
- `sroa::Bool=true`: Whether to run instsimplify
- `set_private::Bool=true`: Whether to run instsimplify
- `attributor::Bool=true`: Whether to run instsimplify
"""
@kwdef struct SROAWrappersPass <: Pass
    dump_prellvm::Union{Nothing,Bool} = nothing
    dump_postllvm::Union{Nothing,Bool} = nothing
    instcombine::Union{Nothing,Bool} = nothing
    instsimplify::Union{Nothing,Bool} = nothing
    sroa::Union{Nothing,Bool} = nothing
    set_private::Union{Nothing,Bool} = nothing
    attributor::Union{Nothing,Bool} = nothing
end
argument(::SROAWrappersPass) = "sroa-wrappers"
export SROAWrappersPass
function options(pass::SROAWrappersPass)
    return (
        "dump_prellvm" => pass.dump_prellvm,
        "dump_postllvm" => pass.dump_postllvm,
        "instcombine" => pass.instcombine,
        "instsimplify" => pass.instsimplify,
        "sroa" => pass.sroa,
        "set_private" => pass.set_private,
        "attributor" => pass.attributor,
    )
end

"""
    SimplifyAffineExprsPass(; kwargs...)

`simplify-affine-exprs`
"""
@kwdef struct SimplifyAffineExprsPass <: Pass end
argument(::SimplifyAffineExprsPass) = "simplify-affine-exprs"
export SimplifyAffineExprsPass

"""
    SortBlockMemoryPass(; kwargs...)

`sort-block-memory`: Hoist non-overlapping loads to the start of their block and sink stores to the end
"""
@kwdef struct SortBlockMemoryPass <: Pass end
argument(::SortBlockMemoryPass) = "sort-block-memory"
export SortBlockMemoryPass

"""
    SortMemory(; kwargs...)

`sort-memory`: Sort memory accesses
"""
@kwdef struct SortMemory <: Pass end
argument(::SortMemory) = "sort-memory"
export SortMemory

"""
    SplitBranchedAccessesPass(; kwargs...)

`split-branched-accesses`: Do an access whose index a branch chose in each arm instead


An access at an index chosen between constants by a branch names no slot
the store forwarding can see. Doing it in each arm, at the constant that
arm chose, gives a constant index there, and the arithmetic in between
rides along and folds.
"""
@kwdef struct SplitBranchedAccessesPass <: Pass end
argument(::SplitBranchedAccessesPass) = "split-branched-accesses"
export SplitBranchedAccessesPass

"""
    StripDeadPersonalityPass(; kwargs...)

`strip-dead-personality`: Drop the personality of functions that have no landing pad, so the inliner accepts them
"""
@kwdef struct StripDeadPersonalityPass <: Pass end
argument(::StripDeadPersonalityPass) = "strip-dead-personality"
export StripDeadPersonalityPass

"""
    StripGPUInfo(; kwargs...)

`strip-gpu-info`: Stirng GPU Debug info
"""
@kwdef struct StripGPUInfo <: Pass end
argument(::StripGPUInfo) = "strip-gpu-info"
export StripGPUInfo

"""
    TensorEmptyOpRaisingPass(; kwargs...)

`tensor-empty-raise`: Raise tensor.empty ops
"""
@kwdef struct TensorEmptyOpRaisingPass <: Pass end
argument(::TensorEmptyOpRaisingPass) = "tensor-empty-raise"
export TensorEmptyOpRaisingPass

"""
    TestPolymerPass(; kwargs...)

`test-polymer`
"""
@kwdef struct TestPolymerPass <: Pass end
argument(::TestPolymerPass) = "test-polymer"
export TestPolymerPass

"""
    TrimCallsites(; kwargs...)

`trim-callsites`: Trim callsite debug info

# Options
- `to_trim::String=""`: ;-separated list of prefixes to trim
"""
@kwdef struct TrimCallsites <: Pass
    to_trim::Union{Nothing,String} = nothing
end
argument(::TrimCallsites) = "trim-callsites"
export TrimCallsites
options(pass::TrimCallsites) = ("to_trim" => pass.to_trim,)

"""
    UnrollSmallLoops(; kwargs...)

`unroll-small-loops`: Fully unroll scf.for and affine.for loops of few iterations


Fully unrolls every scf.for and affine.for whose trip count is a compile
time constant of at most max_trip_count, while the operations it leaves
(its trip count times the operations nested in its body, inner loops
already unrolled) number at most max_nested_ops. A loop of no iteration
(replaced by its initial values) or of a single one (by its body) is
always removed, whatever the limits. No loop is partially unrolled.

# Options
- `max_trip_count::Int64=0`: Unroll a loop of at most this many iterations; loops of zero or one iteration are always removed
- `max_nested_ops::Int64=-1`: Unroll a loop of two or more iterations only while its iterations times the operations nested in its body, inner loops already unrolled, is at most this (negative: no limit)
"""
@kwdef struct UnrollSmallLoops <: Pass
    max_trip_count::Union{Nothing,Int64} = nothing
    max_nested_ops::Union{Nothing,Int64} = nothing
end
argument(::UnrollSmallLoops) = "unroll-small-loops"
export UnrollSmallLoops
function options(pass::UnrollSmallLoops)
    return (
        "max_trip_count" => pass.max_trip_count, "max_nested_ops" => pass.max_nested_ops
    )
end

"""
    XLAMegakernelizePass(; kwargs...)

`xla-megakernelize`: Fuse XLA wrappers and move host loops into XLA


Combine compatible sequential enzymexla.xla_wrapper calls into one call.
Operations between the calls must have no memory effects. Use one tensor
state for each shared buffer. Pass the updated state from the first
computation to the second computation. Keep separate state for other
buffers. Allow duplicate buffer inputs when each view returns its input
unchanged. For contiguous views of equal total size, use bitcasts and
reshapes to read the shared state with a different shape or element type.
Get dynamic buffer sizes from the runtime. Do not combine writes through
duplicate inputs or views with different total sizes.
Also apply the registered XLA wrapper canonicalization patterns.

All inputs to the combined call must be available before the first call.
Put specialized scalar inputs after the buffer inputs, in call order.
Add the specialized input counts. Do not return results for these scalars.
Do not combine calls with argument or result metadata.

Replace an scf.for or affine.for with one XLA wrapper call. Put a
stablehlo.while in the new function to execute the loop. The host loop
must have one body block, no results, and an unused induction variable.
Its body must contain exactly one wrapper call. Other body operations
must have no regions and must be pure. These operations must be safe to
execute even when the loop has zero iterations. Move them before the
new wrapper call. The called StableHLO function must have one body block.

Pass the induction variable and updated tensors to the next iteration.
Read the upper bound, step, and specialized scalars from the new function\'s
entry block. Do not pass them as loop state. Put constant bounds and steps
directly in the new function.

Use module-owned device storage for each dynamic bound or step. Later
lowering passes allocate this storage at module initialization and free
it at module finalization. Copy the current value to this storage before
each call. Calls to the same loop must not overlap because they share
this storage.

Keep function references in the same symbol scope. Preserve the wrapper
and function attributes. Add empty argument and result attributes for
new bound buffers. Keep specialized inputs and their attributes at the end
of the input list. Do not add results for specialized inputs.

Compile the new function as one XLA program. The XLA backend determines
the number of GPU kernels.
"""
@kwdef struct XLAMegakernelizePass <: Pass end
argument(::XLAMegakernelizePass) = "xla-megakernelize"
export XLAMegakernelizePass
