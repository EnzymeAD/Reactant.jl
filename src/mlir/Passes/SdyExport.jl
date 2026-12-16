
"""
    CloseShardingsPass(; kwargs...)

`sdy-close-shardings`: Closes tensor shardings and drops replicated axes.
"""
@kwdef struct CloseShardingsPass <: Pass end
argument(::CloseShardingsPass) = "sdy-close-shardings"
export CloseShardingsPass

"""
    ConstantOrScalarMergerPass(; kwargs...)

`sdy-constant-or-scalar-merger`: Merge identical constants and scalar expansions with matching shardings.


Performs a lightweight CSE on constants with identical shardings.

The import pipeline splits and duplicates the constants and scalar
expansions such that sharding is not propagated between different uses of a
constant sub-computation. If the constants have same shardings after
propagation, this pass merges them to save compilation time. See
-sdy-constant-or-scalar-splitter for more info.
"""
@kwdef struct ConstantOrScalarMergerPass <: Pass end
argument(::ConstantOrScalarMergerPass) = "sdy-constant-or-scalar-merger"
export ConstantOrScalarMergerPass

"""
    ConvertGlobalToLocalPass(; kwargs...)

`sdy-convert-global-to-local`: Converts an SDY program from global shapes to local shapes.


Converts an SDY program from global shapes to local shapes by partitioning
logical dimensions based on sharding attributes.

This pass leverages a type converter to map RankedTensorType from global
logical shapes to device-local physical shapes.

# Options
- `per_dim_all_gather::Bool=false`: Keep per-dimension all-gather without combining them into a single all-gather.
- `combine_multi_dimension_reduce_scatter::Bool=false`: Combine multi-dimension reduce-scatter into a single reduce-scatter.
- `enable_rgv3::Bool=true`: Use StableHLO ReplicaGroupV3 (mesh-axes based) for collectives.
- `replica_count::Int64=1`: Number of replicas (data parallelism).
- `partition_count::Int64=1`: Number of partitions (model parallelism).
"""
@kwdef struct ConvertGlobalToLocalPass <: Pass
    per_dim_all_gather::Union{Nothing,Bool} = nothing
    combine_multi_dimension_reduce_scatter::Union{Nothing,Bool} = nothing
    enable_rgv3::Union{Nothing,Bool} = nothing
    replica_count::Union{Nothing,Int64} = nothing
    partition_count::Union{Nothing,Int64} = nothing
end
argument(::ConvertGlobalToLocalPass) = "sdy-convert-global-to-local"
export ConvertGlobalToLocalPass
function options(pass::ConvertGlobalToLocalPass)
    return (
        "per-dim-all-gather" => pass.per_dim_all_gather,
        "combine-multi-dimension-reduce-scatter" =>
            pass.combine_multi_dimension_reduce_scatter,
        "enable-rgv3" => pass.enable_rgv3,
        "replica-count" => pass.replica_count,
        "partition-count" => pass.partition_count,
    )
end

"""
    DropShardingAndMeshPass(; kwargs...)

`sdy-drop-sharding-and-mesh`: Removes the mesh op and sharding notation from the program.

# Options
- `keep_module_sharding_metadata::Bool=false`: Whether to keep module-level sharding metadata (sdy.parameters_shardings and sdy.output_shardings).
"""
@kwdef struct DropShardingAndMeshPass <: Pass
    keep_module_sharding_metadata::Union{Nothing,Bool} = nothing
end
argument(::DropShardingAndMeshPass) = "sdy-drop-sharding-and-mesh"
export DropShardingAndMeshPass
function options(pass::DropShardingAndMeshPass)
    return ("keep-module-sharding-metadata" => pass.keep_module_sharding_metadata,)
end

"""
    DropShardingRulesPass(; kwargs...)

`sdy-drop-sharding-rules`: Drops `OpShardingRuleAttr` from all registered ops.
"""
@kwdef struct DropShardingRulesPass <: Pass end
argument(::DropShardingRulesPass) = "sdy-drop-sharding-rules"
export DropShardingRulesPass

"""
    InsertExplicitReshardsPass(; kwargs...)

`sdy-insert-explicit-reshards`: Inserts explicit reshards to make all operations have compatible shardings.


A compatible sharding essentially means that the operation can accept the
sharded operands and produce a sharded result without requiring any reshard
communications (note that the operation might still require communication
such as all-reduce or halo-swaps).

After propagation, some operations may still have incompatible shardings.

Note that when an axis (or sub-axis) is used to shard non-corresponding
dimensions (e.g. non-contracting dimensions in matmul) across multiple
tensors, or when an axis shards a dimension in one tensor but not the
corresponding dimension in the other tensor, it is said that the operation
has a sharding conflict. Hence, after this pass, the operations become
conflict-free.

This pass injects reshard operations explicitly so that, for each operation,
corresponding dimensions become sharded in the same way across all operands
and results, and every axis (or sub-axis) can only be used to shard a single
dimension type.

# Example

Input:
```mlir
mesh = <\"x\"=4, \"y\"=2>
%lhs : tensor<8x32xf32> {sdy.sharding=<@mesh, \\[{\"x\"}, {\"y\"}\\]>}
%rhs : tensor<32x16xf32> {sdy.sharding=<@mesh, \\[{\"y\"}, {\"x\"}\\]>}
stablehlo.dot %lhs, %rhs {sdy.sharding_per_value=<[<@mesh, \\[{\"x\"}, {}\\]>]>}
  : (tensor<8x32xf32>, tensor<32x16xf32>) -> tensor<8x16xf32>
```

Output:
```mlir
sdy.mesh = <\"x\"=4, \"y\"=2>
%lhs : tensor<8x32xf32> {sdy.sharding=<@mesh, \\[{\"x\"}, {\"y\"}\\]>}
%rhs : tensor<32x16xf32> {sdy.sharding=<@mesh, \\[{\"y\"}, {\"x\"}\\]>}
%0 = sdy.reshard %rhs <@mesh, \\[{\"y\"}, {}\\]> : tensor<32x16xf32>
stablehlo.dot %lhs, %0 {sdy.sharding_per_value=<[<@mesh, \\[{\"x\"}, {}\\]>]>}
  : (tensor<8x32xf32>, tensor<32x16xf32>) -> tensor<8x16xf32>
```

In the example above, `lhs` and `rhs` are both sharded on axis \"x\" on their
non-contracting dimensions, which is incompatible. The pass inserts an
explicit reshard on `rhs` before the dot operation, so that the dot
operation has compatible shardings.

# Options
- `enable_full_version::Bool=false`: Enable full version.
- `mark_partial_result_with_unreduced_axes::Bool=false`: Whether to mark partial reduction results with unreduced axes.
- `shardy_generates_device_code::Bool=true`: Whether Shardy generates device code (i.e. sdy-convert-global-to-local).
"""
@kwdef struct InsertExplicitReshardsPass <: Pass
    enable_full_version::Union{Nothing,Bool} = nothing
    mark_partial_result_with_unreduced_axes::Union{Nothing,Bool} = nothing
    shardy_generates_device_code::Union{Nothing,Bool} = nothing
end
argument(::InsertExplicitReshardsPass) = "sdy-insert-explicit-reshards"
export InsertExplicitReshardsPass
function options(pass::InsertExplicitReshardsPass)
    return (
        "enable-full-version" => pass.enable_full_version,
        "mark-partial-result-with-unreduced-axes" =>
            pass.mark_partial_result_with_unreduced_axes,
        "shardy-generates-device-code" => pass.shardy_generates_device_code,
    )
end

"""
    InsertFuncCallReshardsPass(; kwargs...)

`sdy-insert-func-call-reshards`: Inserts reshards for func and call sharding conflicts.


Inserts reshards for func and call sharding conflicts on results.
"""
@kwdef struct InsertFuncCallReshardsPass <: Pass end
argument(::InsertFuncCallReshardsPass) = "sdy-insert-func-call-reshards"
export InsertFuncCallReshardsPass

"""
    OptimizeCollectivesPass(; kwargs...)

`sdy-optimize-collectives`: Optimizes collective communication operations.


Optimizes collective communication operations, including:
- Eliminating redundant collective-permute operations preceding all-to-all
  chains by decomposing split dimensions and fusing into a combined
  all-to-all.
- Commuting reduction-preserving binary operations (`add`, `subtract`,
  `maximum`, `minimum`) before `sdy.all_reduce` when operand/result types
  and shardings match.
"""
@kwdef struct OptimizeCollectivesPass <: Pass end
argument(::OptimizeCollectivesPass) = "sdy-optimize-collectives"
export OptimizeCollectivesPass

"""
    PadForDivisibilityPass(; kwargs...)

`sdy-pad-for-divisibility`: Pads tensors with non-divisible shardings to divisible shapes.
"""
@kwdef struct PadForDivisibilityPass <: Pass end
argument(::PadForDivisibilityPass) = "sdy-pad-for-divisibility"
export PadForDivisibilityPass

"""
    PerInstructionPartitioningPass(; kwargs...)

`sdy-per-instruction-partitioning`: Selectively extracts target instructions, runs the partitioner pipeline on them to generate device-local code, and wraps them in sdy.manual_computation.


For debugging and bisection purposes, selectively partitions individual instructions using
the standalone Shardy partitioner pipeline (resolve-permutation-factors,
reshard-to-collectives, pad-for-divisibility, convert-global-to-local), and
wraps the resulting device-local code inside sdy.manual_computation. This
keeps the rest of the global program intact so XLA SPMD partitions only the
unwrapped global instructions.

# Options
- `filter::String=""`: Filter string for selective partitioning. Can be empty (all sharded ops), comma-separated op name substrings (e.g. 'dot, pad'), or key-values like 'selectLow=0, selectHigh=10, func=subroutine'.
- `enable_halo_exchange::Bool=true`: Implement halo exchange logic for windowed operations inside the sub-pipeline.
- `replica_count::Int64=1`: Number of replicas (data parallelism).
- `partition_count::Int64=1`: Number of partitions (model parallelism).
- `rng_bit_generator_unsafe::Bool=true`: Whether to allow unsafe partitioning of stablehlo.rng_bit_generator.
"""
@kwdef struct PerInstructionPartitioningPass <: Pass
    filter::Union{Nothing,String} = nothing
    enable_halo_exchange::Union{Nothing,Bool} = nothing
    replica_count::Union{Nothing,Int64} = nothing
    partition_count::Union{Nothing,Int64} = nothing
    rng_bit_generator_unsafe::Union{Nothing,Bool} = nothing
end
argument(::PerInstructionPartitioningPass) = "sdy-per-instruction-partitioning"
export PerInstructionPartitioningPass
function options(pass::PerInstructionPartitioningPass)
    return (
        "filter" => pass.filter,
        "enable-halo-exchange" => pass.enable_halo_exchange,
        "replica-count" => pass.replica_count,
        "partition-count" => pass.partition_count,
        "rng-bit-generator-unsafe" => pass.rng_bit_generator_unsafe,
    )
end

"""
    PropagateToFuncResultsPass(; kwargs...)

`sdy-propagate-to-func-results`: Propagate shardings from the func terminator to func results.


Copies the shardings of func terminator values to the corresponding `func.func`
results, preserving existing shardings on the main function.
"""
@kwdef struct PropagateToFuncResultsPass <: Pass end
argument(::PropagateToFuncResultsPass) = "sdy-propagate-to-func-results"
export PropagateToFuncResultsPass

"""
    RemoveAllGatherReduceScatterForCMV1Pass(; kwargs...)

`sdy-remove-all-gather-reduce-scatter-for-cmv1`: Removes sdy.all_gather and sdy.reduce_scatter for CMV1.


Removes all-gather in the pattern all-gather + dot. Removes reduce-scatter
in the pattern dot + reduce-scatter. This pass is for compatibility with
collective matmul V1 (CMV1). It is a temporary solution for b/432019089.
"""
@kwdef struct RemoveAllGatherReduceScatterForCMV1Pass <: Pass end
function argument(::RemoveAllGatherReduceScatterForCMV1Pass)
    return "sdy-remove-all-gather-reduce-scatter-for-cmv1"
end
export RemoveAllGatherReduceScatterForCMV1Pass

"""
    RemovePropagationBarriersPass(; kwargs...)

`sdy-remove-propagation-barriers`: Removes PropagationBarrierOps after propagation.
"""
@kwdef struct RemovePropagationBarriersPass <: Pass end
argument(::RemovePropagationBarriersPass) = "sdy-remove-propagation-barriers"
export RemovePropagationBarriersPass

"""
    RemovePropagationDebugInfoPass(; kwargs...)

`sdy-remove-propagation-debug-info`: Removes propagation debug info (propagation edges and origin shardings) during export.
"""
@kwdef struct RemovePropagationDebugInfoPass <: Pass end
argument(::RemovePropagationDebugInfoPass) = "sdy-remove-propagation-debug-info"
export RemovePropagationDebugInfoPass

"""
    RemoveShardingGroupsPass(; kwargs...)

`sdy-remove-sharding-groups`: Removes ShardingGroupOps after propagation.
"""
@kwdef struct RemoveShardingGroupsPass <: Pass end
argument(::RemoveShardingGroupsPass) = "sdy-remove-sharding-groups"
export RemoveShardingGroupsPass

"""
    RemoveSubAxesInInputOutputShardingsPass(; kwargs...)

`sdy-remove-sub-axes-in-input-output-shardings`: Removes sub-axes in input/output shardings.


Some users of Shardy expect the function inputs/outputs to have shardings
without sub-axes. This pass removes sub-axes and their trailing axes from
input/output open dimension shardings. This pass is usually after
`sdy-update-non-divisible-input-output-shardings` to ensure that the removal
of sub-axes does not introduce any non-divisible shardings.
"""
@kwdef struct RemoveSubAxesInInputOutputShardingsPass <: Pass end
function argument(::RemoveSubAxesInInputOutputShardingsPass)
    return "sdy-remove-sub-axes-in-input-output-shardings"
end
export RemoveSubAxesInInputOutputShardingsPass

"""
    ReshardToCollectivesPass(; kwargs...)

`sdy-reshard-to-collectives`: Converts ReshardOp into various Shardy collective ops.


Matches reshard ops and rewrites them into various Shardy collective
ops. By default, remaining `sdy.reshard` ops are limited to single-device
shardings and cross-mesh ops (fully replicated reshards without unreduced
axes, or sharded reshards across incompatible meshes). If
`keepRedundantReshards` is true, intra-mesh redundant reshards are also
kept. By default it assumes that explicit reshards have already been
inserted (`sdy-insert-explicit-reshards`) and does not keep redundant
reshards. It should keep redundant reshards if explicit reshards may have
not been already inserted.

# Example

Input:
```mlir
mesh = <\"x\"=2, \"y\"=2, \"z\"=2>
%0 : tensor<16x2xf32> {sdy.sharding<@mesh, \\[{\"x\", \"y\", \"z\"}, {}\\]>
%1 = sdy.reshard %arg0 <@mesh, \\[{\"x\"}, {}\\]> : tensor<16x2xf32>
```

Output:
```mlir
mesh = <\"x\"=2, \"y\"=2, \"z\"=2>
%0 : tensor<16x2xf32> {sdy.sharding<@mesh, \\[{\"x\", \"y\", \"z\"}, {}\\]>
%1 = sdy.all_gather  \\[{\"y\", \"z\"}, {}\\] %arg0 out_sharding=<@mesh, \\[{\"x\"}, {}\\]> : tensor<16x2xf32>
```

In the example above, the tensor `%0 : tensor<16x2xf32>` is sharded as
`\\[{\"x\", \"y\", \"z\"}, {}\\]`. Then, there\'s a `reshard` op resharding it as
`\\[{\"x\"}, {}\\]`. On the first axes, since the suffix `{\"y\", \"z\"}` is removed
after the reshard, we infer that we have all-gathered `{\"y\", \"z\"}`. The
second dimension is not changed.

# Options
- `keep_redundant_reshards::Bool=false`: Whether it keeps redundant reshards or removes.
"""
@kwdef struct ReshardToCollectivesPass <: Pass
    keep_redundant_reshards::Union{Nothing,Bool} = nothing
end
argument(::ReshardToCollectivesPass) = "sdy-reshard-to-collectives"
export ReshardToCollectivesPass
function options(pass::ReshardToCollectivesPass)
    return ("keep-redundant-reshards" => pass.keep_redundant_reshards,)
end

"""
    ResolveSingleDeviceShardingPass(; kwargs...)

`sdy-resolve-single-device-sharding`: Lowers single-device operations and promotes single-device boundary slots.


Lowers single-device operations into conditional execution guarded by the
target device ID, and promotes remaining single-device shardings on
dataflow and call boundary operations (non-sdy ShardableDataFlowOpInterface
ops such as stablehlo.while, stablehlo.if, stablehlo.case, and
stablehlo.optimization_barrier, as well as func.call) to global replicated
shardings while erasing or rewriting leftover single-device boundary
reshards.

# Options
- `replica_count::Int64=1`: Number of replicas per partition.
- `partition_count::Int64=1`: Number of partitions per replica.
"""
@kwdef struct ResolveSingleDeviceShardingPass <: Pass
    replica_count::Union{Nothing,Int64} = nothing
    partition_count::Union{Nothing,Int64} = nothing
end
argument(::ResolveSingleDeviceShardingPass) = "sdy-resolve-single-device-sharding"
export ResolveSingleDeviceShardingPass
function options(pass::ResolveSingleDeviceShardingPass)
    return (
        "replica-count" => pass.replica_count, "partition-count" => pass.partition_count
    )
end

"""
    ShardingConstraintToReshardPass(; kwargs...)

`sdy-sharding-constraint-to-reshard`: Converts ShardingConstraintOp into ReshardOp.
"""
@kwdef struct ShardingConstraintToReshardPass <: Pass end
argument(::ShardingConstraintToReshardPass) = "sdy-sharding-constraint-to-reshard"
export ShardingConstraintToReshardPass

"""
    ShardyResolvePermutationFactorsPass(; kwargs...)

`sdy-resolve-permutation-factors`: Resolves sharding on dimensions mapped to kPermutation factors.


Sharding dimensions with `kPermutation` factors may require cross-device
communication (e.g., halo exchange for windows or collective permutes for
reverses).

If `enableHaloExchange` is true, the pass would use an available optimized
communication logic to resolve the permutation factors. Otherwise, the pass
would simply insert `sdy.reshard` ops to replicate those dimensions. The
default of `enableHaloExchange` is true.

# Options
- `enable_halo_exchange::Bool=true`: Implement halo exchange logic for windowed operations.
- `replica_count::Int64=1`: Number of replicas (data parallelism).
- `partition_count::Int64=1`: Number of partitions (model parallelism).
- `rng_bit_generator_unsafe::Bool=true`: Whether to allow unsafe partitioning of stablehlo.rng_bit_generator.
- `shardy_generates_device_code::Bool=true`: Whether Shardy generates device code (i.e. sdy-convert-global-to-local).
"""
@kwdef struct ShardyResolvePermutationFactorsPass <: Pass
    enable_halo_exchange::Union{Nothing,Bool} = nothing
    replica_count::Union{Nothing,Int64} = nothing
    partition_count::Union{Nothing,Int64} = nothing
    rng_bit_generator_unsafe::Union{Nothing,Bool} = nothing
    shardy_generates_device_code::Union{Nothing,Bool} = nothing
end
argument(::ShardyResolvePermutationFactorsPass) = "sdy-resolve-permutation-factors"
export ShardyResolvePermutationFactorsPass
function options(pass::ShardyResolvePermutationFactorsPass)
    return (
        "enable-halo-exchange" => pass.enable_halo_exchange,
        "replica-count" => pass.replica_count,
        "partition-count" => pass.partition_count,
        "rng-bit-generator-unsafe" => pass.rng_bit_generator_unsafe,
        "shardy-generates-device-code" => pass.shardy_generates_device_code,
    )
end

"""
    SinkDataFlowEdgesPass(; kwargs...)

`sdy-sink-data-flow-edges`: Sinks all `DataFlowEdgeOp` into their input.


Moves the sharding of each `DataFlowEdgeOp` to its input (the root target of
the edge), and replaces the op with its input.

# Options
- `sink_debug_sharding_origins::Bool=false`: Whether to sink the debug sharding origins info. See `debug-sharding-origins` option in propagation for more info.
- `sink_debug_propagation_edge_sharding::Bool=false`: Whether to sink the debug propagation edge sharding info. See `debug-propagation-edge-sharding` option in propagation for more info.
"""
@kwdef struct SinkDataFlowEdgesPass <: Pass
    sink_debug_sharding_origins::Union{Nothing,Bool} = nothing
    sink_debug_propagation_edge_sharding::Union{Nothing,Bool} = nothing
end
argument(::SinkDataFlowEdgesPass) = "sdy-sink-data-flow-edges"
export SinkDataFlowEdgesPass
function options(pass::SinkDataFlowEdgesPass)
    return (
        "sink-debug-sharding-origins" => pass.sink_debug_sharding_origins,
        "sink-debug-propagation-edge-sharding" => pass.sink_debug_propagation_edge_sharding,
    )
end

"""
    SinkFuncDataFlowEdgesPass(; kwargs...)

`sdy-sink-func-data-flow-edges`: Sinks all `FuncDataFlowEdgeOp` into their input.


Moves the sharding of each `FuncDataFlowEdgeOp` to its input and replaces
the op with its input.
"""
@kwdef struct SinkFuncDataFlowEdgesPass <: Pass end
argument(::SinkFuncDataFlowEdgesPass) = "sdy-sink-func-data-flow-edges"
export SinkFuncDataFlowEdgesPass

"""
    UnflattenCallGraphPass(; kwargs...)

`sdy-unflatten-call-graph`: Unflattens the call graph.


Unflattens the graph. It deduplicates functions with the same
input/output shardings *and* the same origin as desribed by the
\'original_func_name\' attribute attached to the functions.

# Options
- `dedup_functions_fully::Bool=false`: If true, regardless of the input and output shardings of functions, it keeps one callee function for each caller function. The default is false, meaning it will deduplicate only if the input and output shardings are the same.
"""
@kwdef struct UnflattenCallGraphPass <: Pass
    dedup_functions_fully::Union{Nothing,Bool} = nothing
end
argument(::UnflattenCallGraphPass) = "sdy-unflatten-call-graph"
export UnflattenCallGraphPass
function options(pass::UnflattenCallGraphPass)
    return ("dedup-functions-fully" => pass.dedup_functions_fully,)
end

"""
    UpdateNonDivisibleInputOutputShardingsPass(; kwargs...)

`sdy-update-non-divisible-input-output-shardings`: Makes FuncOp inputs/outputs evenly sharded, removing any need for padding due to non-divisible shardings.


Users of Shardy expect the function inputs/outputs to be evenly
divisible/shardable to avoid requiring padding their tensors. Propagation
may make inputs/outputs have non-divisible shardings, so this pass updates
them to the largest dimension sharding prefix of the original sharding that
is evenly sharded.
"""
@kwdef struct UpdateNonDivisibleInputOutputShardingsPass <: Pass end
function argument(::UpdateNonDivisibleInputOutputShardingsPass)
    return "sdy-update-non-divisible-input-output-shardings"
end
export UpdateNonDivisibleInputOutputShardingsPass

"""
    VerifySingleMeshConsistencyPass(; kwargs...)

`sdy-verify-single-mesh-consistency`: Verifies single-mesh consistency after explicit reshard insertion.


Verifies that after `sdy-insert-explicit-reshards` with
`enable-full-version=true`, every regular operation and Shardy collective
uses a single consistent mesh across its ranked-tensor operands and results,
boundary operations (`func.call`, `func.return`, and
`ShardableDataFlowOpInterface`) agree on the mesh per slot/edge, and
cross-mesh `sdy.reshard` ops only represent allowed
replicated/single-device transitions or same-axes device-order permutes
with matching unreduced axes.
"""
@kwdef struct VerifySingleMeshConsistencyPass <: Pass end
argument(::VerifySingleMeshConsistencyPass) = "sdy-verify-single-mesh-consistency"
export VerifySingleMeshConsistencyPass

"""
    VerifyUnreducedAxesPass(; kwargs...)

`sdy-verify-unreduced-axes`: Verifies the consistency of unreduced axis usage.


Verifies that for every operation, if its operands have unreduced axes, the
operation either explicitly reduces them (e.g., via `sdy.reshard`) or passes
them through to its results (or is a bounding operation like `func.call`).
"""
@kwdef struct VerifyUnreducedAxesPass <: Pass end
argument(::VerifyUnreducedAxesPass) = "sdy-verify-unreduced-axes"
export VerifyUnreducedAxesPass
