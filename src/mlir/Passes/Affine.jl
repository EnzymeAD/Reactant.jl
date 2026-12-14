
"""
    AffineDataCopyGeneration(; kwargs...)

`affine-data-copy-generate`: Generate explicit copying for affine memory operations

# Options
- `fast_mem_capacity::UInt64=std::numeric_limits<uint64_t>::max()`: Set fast memory space capacity in KiB (default: unlimited)
- `fast_mem_space::Cuint=1`: Fast memory space identifier for copy generation (default: 1)
- `generate_dma::Bool=false`: Generate DMA instead of point-wise copy
- `min_dma_transfer::Cint=1024`: Minimum DMA transfer size supported by the target in bytes
- `slow_mem_space::Cuint=0`: Slow memory space identifier for copy generation (default: 0)
- `skip_non_unit_stride_loops::Bool=false`: Testing purposes: avoid non-unit stride loop choice depths for copy placement
- `tag_mem_space::Cuint=0`: Tag memory space identifier for copy generation (default: 0)
"""
@kwdef struct AffineDataCopyGeneration <: Pass
    fast_mem_capacity::Union{Nothing,UInt64} = nothing
    fast_mem_space::Union{Nothing,Cuint} = nothing
    generate_dma::Union{Nothing,Bool} = nothing
    min_dma_transfer::Union{Nothing,Cint} = nothing
    slow_mem_space::Union{Nothing,Cuint} = nothing
    skip_non_unit_stride_loops::Union{Nothing,Bool} = nothing
    tag_mem_space::Union{Nothing,Cuint} = nothing
end
argument(::AffineDataCopyGeneration) = "affine-data-copy-generate"
export AffineDataCopyGeneration
function options(pass::AffineDataCopyGeneration)
    return (
        "fast-mem-capacity" => pass.fast_mem_capacity,
        "fast-mem-space" => pass.fast_mem_space,
        "generate-dma" => pass.generate_dma,
        "min-dma-transfer" => pass.min_dma_transfer,
        "slow-mem-space" => pass.slow_mem_space,
        "skip-non-unit-stride-loops" => pass.skip_non_unit_stride_loops,
        "tag-mem-space" => pass.tag_mem_space,
    )
end

"""
    AffineExpandIndexOps(; kwargs...)

`affine-expand-index-ops`: Lower affine operations operating on indices into more fundamental operations
"""
@kwdef struct AffineExpandIndexOps <: Pass end
argument(::AffineExpandIndexOps) = "affine-expand-index-ops"
export AffineExpandIndexOps

"""
    AffineExpandIndexOpsAsAffine(; kwargs...)

`affine-expand-index-ops-as-affine`: Lower affine operations operating on indices into affine.apply operations
"""
@kwdef struct AffineExpandIndexOpsAsAffine <: Pass end
argument(::AffineExpandIndexOpsAsAffine) = "affine-expand-index-ops-as-affine"
export AffineExpandIndexOpsAsAffine

"""
    AffineFoldMemRefAliasOps(; kwargs...)

`affine-fold-memref-alias-ops`: Fold memref alias ops into affine memory ops


The pass folds memref.subview, memref.expand_shape, and memref.collapse_shape
operations into affine memory operations (currently only `affine.load` and
`affine.store`) . This is similar to the `fold-memref-alias-ops` pass in the
`memref` dialect but adds handling specific to affine operations.
"""
@kwdef struct AffineFoldMemRefAliasOps <: Pass end
argument(::AffineFoldMemRefAliasOps) = "affine-fold-memref-alias-ops"
export AffineFoldMemRefAliasOps

"""
    AffineLoopFusion(; kwargs...)

`affine-loop-fusion`: Fuse affine loop nests


This pass performs fusion of loop nests using a slicing-based approach. The
transformation works on an MLIR `Block` granularity and applies to all
blocks of the pass is run on. It combines two fusion strategies:
producer-consumer fusion and sibling fusion. Producer-consumer fusion is
aimed at fusing pairs of loops where the first one writes to a memref that
the second reads. Sibling fusion targets pairs of loops that share no
dependences between them but that load from the same memref. The fused loop
nests, when possible, are rewritten to access significantly smaller local
buffers instead of the original memref\'s, and the latter are often either
completely optimized away or contracted. This transformation leads to
enhanced locality and lower memory footprint through the elimination or
contraction of temporaries/intermediate memref\'s. These benefits are
sometimes achieved at the expense of redundant computation through a cost
model that evaluates available choices such as the depth at which a source
slice should be materialized in the designation slice.

Example 1: Producer-consumer fusion.
Input:
```mlir
func.func @producer_consumer_fusion(%arg0: memref<10xf32>, %arg1: memref<10xf32>) {
  %0 = memref.alloc() : memref<10xf32>
  %1 = memref.alloc() : memref<10xf32>
  %cst = arith.constant 0.000000e+00 : f32
  affine.for %arg2 = 0 to 10 {
    affine.store %cst, %0[%arg2] : memref<10xf32>
    affine.store %cst, %1[%arg2] : memref<10xf32>
  }
  affine.for %arg2 = 0 to 10 {
    %2 = affine.load %0[%arg2] : memref<10xf32>
    %3 = arith.addf %2, %2 : f32
    affine.store %3, %arg0[%arg2] : memref<10xf32>
  }
  affine.for %arg2 = 0 to 10 {
    %2 = affine.load %1[%arg2] : memref<10xf32>
    %3 = arith.mulf %2, %2 : f32
    affine.store %3, %arg1[%arg2] : memref<10xf32>
  }
  return
}
```
Output:
```mlir
func.func @producer_consumer_fusion(%arg0: memref<10xf32>, %arg1: memref<10xf32>) {
  %0 = memref.alloc() : memref<1xf32>
  %1 = memref.alloc() : memref<1xf32>
  %cst = arith.constant 0.000000e+00 : f32
  affine.for %arg2 = 0 to 10 {
    affine.store %cst, %0[0] : memref<1xf32>
    affine.store %cst, %1[0] : memref<1xf32>
    %2 = affine.load %1[0] : memref<1xf32>
    %3 = arith.mulf %2, %2 : f32
    affine.store %3, %arg1[%arg2] : memref<10xf32>
    %4 = affine.load %0[0] : memref<1xf32>
    %5 = arith.addf %4, %4 : f32
    affine.store %5, %arg0[%arg2] : memref<10xf32>
  }
  return
}
```

Example 2: Sibling fusion.
Input:
```mlir
func.func @sibling_fusion(%arg0: memref<10x10xf32>, %arg1: memref<10x10xf32>,
                     %arg2: memref<10x10xf32>, %arg3: memref<10x10xf32>,
                     %arg4: memref<10x10xf32>) {
  affine.for %arg5 = 0 to 3 {
    affine.for %arg6 = 0 to 3 {
      %0 = affine.load %arg0[%arg5, %arg6] : memref<10x10xf32>
      %1 = affine.load %arg1[%arg5, %arg6] : memref<10x10xf32>
      %2 = arith.mulf %0, %1 : f32
      affine.store %2, %arg3[%arg5, %arg6] : memref<10x10xf32>
    }
  }
  affine.for %arg5 = 0 to 3 {
    affine.for %arg6 = 0 to 3 {
      %0 = affine.load %arg0[%arg5, %arg6] : memref<10x10xf32>
      %1 = affine.load %arg2[%arg5, %arg6] : memref<10x10xf32>
      %2 = arith.addf %0, %1 : f32
      affine.store %2, %arg4[%arg5, %arg6] : memref<10x10xf32>
    }
  }
  return
}
```
Output:
```mlir
func.func @sibling_fusion(%arg0: memref<10x10xf32>, %arg1: memref<10x10xf32>,
                     %arg2: memref<10x10xf32>, %arg3: memref<10x10xf32>,
                     %arg4: memref<10x10xf32>) {
  affine.for %arg5 = 0 to 3 {
    affine.for %arg6 = 0 to 3 {
      %0 = affine.load %arg0[%arg5, %arg6] : memref<10x10xf32>
      %1 = affine.load %arg1[%arg5, %arg6] : memref<10x10xf32>
      %2 = arith.mulf %0, %1 : f32
      affine.store %2, %arg3[%arg5, %arg6] : memref<10x10xf32>
      %3 = affine.load %arg0[%arg5, %arg6] : memref<10x10xf32>
      %4 = affine.load %arg2[%arg5, %arg6] : memref<10x10xf32>
      %5 = arith.addf %3, %4 : f32
      affine.store %5, %arg4[%arg5, %arg6] : memref<10x10xf32>
    }
  }
  return
}
```

# Options
- `compute_tolerance::Float64=0.30f`: Fractional increase in additional computation tolerated while fusing
- `fast_mem_space::Cuint=0`: Faster memory space number to promote fusion buffers to
- `local_buf_threshold::UInt64=0`: Threshold size (KiB) for promoting local buffers to fast memory space
- `maximal::Bool=false`: Enables maximal loop fusion
- `mode::Any=mlir::affine::FusionMode::Greedy`: fusion mode to attempt
"""
@kwdef struct AffineLoopFusion <: Pass
    compute_tolerance::Union{Nothing,Float64} = nothing
    fast_mem_space::Union{Nothing,Cuint} = nothing
    local_buf_threshold::Union{Nothing,UInt64} = nothing
    maximal::Union{Nothing,Bool} = nothing
    mode::Union{Nothing,Any} = nothing
end
argument(::AffineLoopFusion) = "affine-loop-fusion"
export AffineLoopFusion
function options(pass::AffineLoopFusion)
    return (
        "compute-tolerance" => pass.compute_tolerance,
        "fast-mem-space" => pass.fast_mem_space,
        "local-buf-threshold" => pass.local_buf_threshold,
        "maximal" => pass.maximal,
        "mode" => pass.mode,
    )
end

"""
    AffineLoopInvariantCodeMotion(; kwargs...)

`affine-loop-invariant-code-motion`: Hoist loop invariant instructions outside of affine loops
"""
@kwdef struct AffineLoopInvariantCodeMotion <: Pass end
argument(::AffineLoopInvariantCodeMotion) = "affine-loop-invariant-code-motion"
export AffineLoopInvariantCodeMotion

"""
    AffineLoopNormalize(; kwargs...)

`affine-loop-normalize`: Apply normalization transformations to affine loop-like ops

# Options
- `promote_single_iter::Bool=true`: Promote single iteration loops
- `use_expensive_math::Bool=false`: Use Presburger arithmetic to constantize loop upper bounds (higher analysis cost)
"""
@kwdef struct AffineLoopNormalize <: Pass
    promote_single_iter::Union{Nothing,Bool} = nothing
    use_expensive_math::Union{Nothing,Bool} = nothing
end
argument(::AffineLoopNormalize) = "affine-loop-normalize"
export AffineLoopNormalize
function options(pass::AffineLoopNormalize)
    return (
        "promote-single-iter" => pass.promote_single_iter,
        "use-expensive-math" => pass.use_expensive_math,
    )
end

"""
    AffineLoopTiling(; kwargs...)

`affine-loop-tile`: Tile affine loop nests

# Options
- `cache_size::UInt64=512`: Set size of cache to tile for in KiB (default: 512)
- `separate::Bool=false`: Separate full and partial tiles (default: false)
- `tile_size::Cuint`: Use this tile size for all loops
- `tile_sizes::Vector{Cuint}`: List of tile sizes for each perfect nest (overridden by -tile-size)
"""
@kwdef struct AffineLoopTiling <: Pass
    cache_size::Union{Nothing,UInt64} = nothing
    separate::Union{Nothing,Bool} = nothing
    tile_size::Union{Nothing,Cuint} = nothing
    tile_sizes::Union{Nothing,Vector{Cuint}} = nothing
end
argument(::AffineLoopTiling) = "affine-loop-tile"
export AffineLoopTiling
function options(pass::AffineLoopTiling)
    return (
        "cache-size" => pass.cache_size,
        "separate" => pass.separate,
        "tile-size" => pass.tile_size,
        "tile-sizes" => pass.tile_sizes,
    )
end

"""
    AffineLoopUnroll(; kwargs...)

`affine-loop-unroll`: Unroll affine loops

# Options
- `unroll_factor::Int64=4`: Use this unroll factor for all loops being unrolled, set it to -1, and it will fully unroll.
- `unroll_up_to_factor::Bool=false`: Allow unrolling up to the factor specified
- `unroll_num_reps::Cuint=1`: Unroll innermost loops repeatedly this many times
- `unroll_full_threshold::Cuint=1`: Unroll all loops with trip count less than or equal to this
- `cleanup_unroll::Bool=false`: Fully unroll the cleanup loop when possible.
"""
@kwdef struct AffineLoopUnroll <: Pass
    unroll_factor::Union{Nothing,Int64} = nothing
    unroll_up_to_factor::Union{Nothing,Bool} = nothing
    unroll_num_reps::Union{Nothing,Cuint} = nothing
    unroll_full_threshold::Union{Nothing,Cuint} = nothing
    cleanup_unroll::Union{Nothing,Bool} = nothing
end
argument(::AffineLoopUnroll) = "affine-loop-unroll"
export AffineLoopUnroll
function options(pass::AffineLoopUnroll)
    return (
        "unroll-factor" => pass.unroll_factor,
        "unroll-up-to-factor" => pass.unroll_up_to_factor,
        "unroll-num-reps" => pass.unroll_num_reps,
        "unroll-full-threshold" => pass.unroll_full_threshold,
        "cleanup-unroll" => pass.cleanup_unroll,
    )
end

"""
    AffineLoopUnrollAndJam(; kwargs...)

`affine-loop-unroll-jam`: Unroll and jam affine loops

# Options
- `unroll_jam_factor::Cuint=4`: Use this unroll jam factor for all loops (default 4)
"""
@kwdef struct AffineLoopUnrollAndJam <: Pass
    unroll_jam_factor::Union{Nothing,Cuint} = nothing
end
argument(::AffineLoopUnrollAndJam) = "affine-loop-unroll-jam"
export AffineLoopUnrollAndJam
options(pass::AffineLoopUnrollAndJam) = ("unroll-jam-factor" => pass.unroll_jam_factor,)

"""
    AffineParallelize(; kwargs...)

`affine-parallelize`: Convert affine.for ops into 1-D affine.parallel

# Options
- `max_nested::Cuint=-1u`: Maximum number of nested parallel loops to produce. Defaults to unlimited (UINT_MAX).
- `parallel_reductions::Bool=false`: Whether to parallelize reduction loops. Defaults to false.
"""
@kwdef struct AffineParallelize <: Pass
    max_nested::Union{Nothing,Cuint} = nothing
    parallel_reductions::Union{Nothing,Bool} = nothing
end
argument(::AffineParallelize) = "affine-parallelize"
export AffineParallelize
function options(pass::AffineParallelize)
    return (
        "max-nested" => pass.max_nested, "parallel-reductions" => pass.parallel_reductions
    )
end

"""
    AffinePipelineDataTransfer(; kwargs...)

`affine-pipeline-data-transfer`: Pipeline non-blocking data transfers between explicitly managed levels of the memory hierarchy


This pass performs a transformation to overlap non-blocking DMA operations
in a loop with computations through double buffering. This is achieved by
advancing dma_start operations with respect to other operations.

Input

```mlir
func.func @pipelinedatatransfer() {
  %0 = memref.alloc() : memref<256xf32>
  %1 = memref.alloc() : memref<32xf32, 1>
  %2 = memref.alloc() : memref<1xf32>
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  affine.for %i0 = 0 to 8 {
    affine.dma_start %0[%i0], %1[%i0], %2[%c0], %c128 : memref<256xf32>, memref<32xf32, 1>, memref<1xf32>
    affine.dma_wait %2[%c0], %c128 : memref<1xf32>
    %3 = affine.load %1[%i0] : memref<32xf32, 1>
    %4 = \"compute\"(%3) : (f32) -> f32
    affine.store %4, %1[%i0] : memref<32xf32, 1>
  }
  return
}
```

Output

```mlir
module {
  func.func @pipelinedatatransfer() {
    %c8 = arith.constant 8 : index
    %c0 = arith.constant 0 : index
    %0 = memref.alloc() : memref<256xf32>
    %c0_0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %1 = memref.alloc() : memref<2x32xf32, 1>
    %2 = memref.alloc() : memref<2x1xf32>
    affine.dma_start %0[%c0], %1[%c0 mod 2, %c0], %2[%c0 mod 2, symbol(%c0_0)], %c128 : memref<256xf32>, memref<2x32xf32, 1>, memref<2x1xf32>
    affine.for %arg0 = 1 to 8 {
      affine.dma_start %0[%arg0], %1[%arg0 mod 2, %arg0], %2[%arg0 mod 2, symbol(%c0_0)], %c128 : memref<256xf32>, memref<2x32xf32, 1>, memref<2x1xf32>
      %8 = affine.apply #map3(%arg0)
      %9 = affine.apply #map4(%8)
      %10 = affine.apply #map4(%8)
      affine.dma_wait %2[%8 mod 2, symbol(%c0_0)], %c128 : memref<2x1xf32>
      %11 = affine.load %1[%8 mod 2, %8] : memref<2x32xf32, 1>
      %12 = \"compute\"(%11) : (f32) -> f32
      affine.store %12, %1[%8 mod 2, %8] : memref<2x32xf32, 1>
    }
    %3 = affine.apply #map3(%c8)
    %4 = affine.apply #map4(%3)
    %5 = affine.apply #map4(%3)
    affine.dma_wait %2[%3 mod 2, symbol(%c0_0)], %c128 : memref<2x1xf32>
    %6 = affine.load %1[%3 mod 2, %3] : memref<2x32xf32, 1>
    %7 = \"compute\"(%6) : (f32) -> f32
    affine.store %7, %1[%3 mod 2, %3] : memref<2x32xf32, 1>
    memref.dealloc %2 : memref<2x1xf32>
    memref.dealloc %1 : memref<2x32xf32, 1>
    return
  }
}
```
"""
@kwdef struct AffinePipelineDataTransfer <: Pass end
argument(::AffinePipelineDataTransfer) = "affine-pipeline-data-transfer"
export AffinePipelineDataTransfer

"""
    AffineScalarReplacement(; kwargs...)

`affine-scalrep`: Replace affine memref accesses by scalars by forwarding stores to loads and eliminating redundant loads


This pass performs store to load forwarding and redundant load elimination
for affine memref accesses and potentially eliminates the entire memref
if all its accesses are forwarded.

Input

```mlir
func.func @store_load_affine_apply() -> memref<10x10xf32> {
  %cf7 = arith.constant 7.0 : f32
  %m = memref.alloc() : memref<10x10xf32>
  affine.for %i0 = 0 to 10 {
    affine.for %i1 = 0 to 10 {
      affine.store %cf7, %m[%i0, %i1] : memref<10x10xf32>
      %v0 = affine.load %m[%i0, %i1] : memref<10x10xf32>
      %v1 = arith.addf %v0, %v0 : f32
    }
  }
  return %m : memref<10x10xf32>
}
```

Output

```mlir
module {
  func.func @store_load_affine_apply() -> memref<10x10xf32> {
    %cst = arith.constant 7.000000e+00 : f32
    %0 = memref.alloc() : memref<10x10xf32>
    affine.for %arg0 = 0 to 10 {
      affine.for %arg1 = 0 to 10 {
        affine.store %cst, %0[%arg0, %arg1] : memref<10x10xf32>
        %1 = arith.addf %cst, %cst : f32
      }
    }
    return %0 : memref<10x10xf32>
  }
}
```
"""
@kwdef struct AffineScalarReplacement <: Pass end
argument(::AffineScalarReplacement) = "affine-scalrep"
export AffineScalarReplacement

"""
    AffineVectorize(; kwargs...)

`affine-super-vectorize`: Vectorize to a target independent n-D vector abstraction

# Options
- `virtual_vector_size::Vector{Int64}`: Specify an n-D virtual vector size for vectorization. This must be greater than zero.
- `test_fastest_varying::Vector{Int64}`: Specify a 1-D, 2-D or 3-D pattern of fastest varying memory dimensions to match. See defaultPatterns in Vectorize.cpp for a description and examples. This is used for testing purposes
- `vectorize_reductions::Bool=false`: Vectorize known reductions expressed via iter_args. Switched off by default.
"""
@kwdef struct AffineVectorize <: Pass
    virtual_vector_size::Union{Nothing,Vector{Int64}} = nothing
    test_fastest_varying::Union{Nothing,Vector{Int64}} = nothing
    vectorize_reductions::Union{Nothing,Bool} = nothing
end
argument(::AffineVectorize) = "affine-super-vectorize"
export AffineVectorize
function options(pass::AffineVectorize)
    return (
        "virtual-vector-size" => pass.virtual_vector_size,
        "test-fastest-varying" => pass.test_fastest_varying,
        "vectorize-reductions" => pass.vectorize_reductions,
    )
end

"""
    LoopCoalescing(; kwargs...)

`affine-loop-coalescing`: Coalesce nested loops with independent bounds into a single loop
"""
@kwdef struct LoopCoalescing <: Pass end
argument(::LoopCoalescing) = "affine-loop-coalescing"
export LoopCoalescing

"""
    RaiseMemrefDialect(; kwargs...)

`affine-raise-from-memref`: Turn some memref operators to affine operators where supported


Raise memref.load and memref.store to affine.store and affine.load, inferring
the affine map of those operators if needed. This allows passes like --affine-scalrep
to optimize those loads and stores (forwarding them or eliminating them).
They can be turned back to memref dialect ops with --lower-affine.
"""
@kwdef struct RaiseMemrefDialect <: Pass end
argument(::RaiseMemrefDialect) = "affine-raise-from-memref"
export RaiseMemrefDialect

"""
    SimplifyAffineMinMaxPass(; kwargs...)

`affine-simplify-min-max`: Simplify affine min/max/apply


Apply the SimplifyAffineMaxOp, SimplifyAffineMinOp and SimplifyAffineApplyOp
patterns in addition to AffineMin/Max canonicalization patterns until a
fixed point is reached.
These patterns apply ValueBoundsOp interface on AffineMin/Max ops and
additional simplifications such as:
```
   min(x, y, cst) / cst -> 1
```
when x, y, cst are all >= 0.
This is typically useful to extract more static informationfrom IR after
tiling but can also come at a cost due to Presburger-style analysis.
"""
@kwdef struct SimplifyAffineMinMaxPass <: Pass end
argument(::SimplifyAffineMinMaxPass) = "affine-simplify-min-max"
export SimplifyAffineMinMaxPass

"""
    SimplifyAffineStructures(; kwargs...)

`affine-simplify-structures`: Simplify affine expressions in maps/sets and normalize memrefs
"""
@kwdef struct SimplifyAffineStructures <: Pass end
argument(::SimplifyAffineStructures) = "affine-simplify-structures"
export SimplifyAffineStructures

"""
    SimplifyAffineWithBounds(; kwargs...)

`affine-simplify-with-bounds`: Simplify affine index operations using value bounds analysis


This pass simplifies `affine.delinearize_index` / `affine.linearize_index`
pairs and `affine.for` by using value bounds analysis to match basis products.
Unlike the built-in canonicalization patterns which only use exact `OpFoldResult`
comparisons, this pass can prove equality of dynamic basis products through
`ValueBoundsConstraintSet`.
"""
@kwdef struct SimplifyAffineWithBounds <: Pass end
argument(::SimplifyAffineWithBounds) = "affine-simplify-with-bounds"
export SimplifyAffineWithBounds
