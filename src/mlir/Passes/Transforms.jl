
"""
    BubbleDownMemorySpaceCasts(; kwargs...)

`bubble-down-memory-space-casts`: Bubbles down memory-space cast operations.


This pass tries to iteratively bubble down all possible memory-space cast
operations. It is important to note that the determination of which casts
are bubbled down is based on the interfaces
`MemorySpaceCastConsumerOpInterface`, and `MemorySpaceCastOpInterface`, and
not the pass. The pass only looks for operations implementing the
`MemorySpaceCastConsumerOpInterface` interface, and invoking the interface
methods to perform the bubbling down.

# Example

```mlir
func.func @op_with_cast_sequence(%arg0: memref<4x4xf32, 1>, %arg1: index, %arg2: f32) -> memref<16xf32> {
  %memspacecast = memref.memory_space_cast %arg0 : memref<4x4xf32, 1> to memref<4x4xf32>
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %expanded = memref.expand_shape %memspacecast [[0], [1, 2]] output_shape [4, 2, 2] : memref<4x4xf32> into memref<4x2x2xf32>
  %collapsed = memref.collapse_shape %expanded [[0, 1, 2]] : memref<4x2x2xf32> into memref<16xf32>
  %loaded = memref.load %collapsed[%c0] : memref<16xf32>
  %added = arith.addf %loaded, %arg2 : f32
  memref.store %added, %collapsed[%c0] : memref<16xf32>
  %atomic_result = memref.atomic_rmw addf %arg2, %collapsed[%c4] : (f32, memref<16xf32>) -> f32
  return %collapsed : memref<16xf32>
}
// mlir-opt --bubble-down-memory-space-casts
func.func @op_with_cast_sequence(%arg0: memref<4x4xf32, 1>, %arg1: index, %arg2: f32) -> memref<16xf32> {
  %c4 = arith.constant 4 : index
  %c0 = arith.constant 0 : index
  %expand_shape = memref.expand_shape %arg0 [[0], [1, 2]] output_shape [4, 2, 2] : memref<4x4xf32, 1> into memref<4x2x2xf32, 1>
  %collapse_shape = memref.collapse_shape %expand_shape [[0, 1, 2]] : memref<4x2x2xf32, 1> into memref<16xf32, 1>
  %memspacecast = memref.memory_space_cast %collapse_shape : memref<16xf32, 1> to memref<16xf32>
  %0 = memref.load %collapse_shape[%c0] : memref<16xf32, 1>
  %1 = arith.addf %0, %arg2 : f32
  memref.store %1, %collapse_shape[%c0] : memref<16xf32, 1>
  %2 = memref.atomic_rmw addf %arg2, %collapse_shape[%c4] : (f32, memref<16xf32, 1>) -> f32
  return %memspacecast : memref<16xf32>
}
```
"""
@kwdef struct BubbleDownMemorySpaceCasts <: Pass end
argument(::BubbleDownMemorySpaceCasts) = "bubble-down-memory-space-casts"
export BubbleDownMemorySpaceCasts

"""
    CSEPass(; kwargs...)

`cse`: Eliminate common sub-expressions


This pass implements a generalized algorithm for common sub-expression
elimination. This pass relies on information provided by the
`Memory SideEffect` interface to identify when it is safe to eliminate
operations. See [Common subexpression elimination](https://en.wikipedia.org/wiki/Common_subexpression_elimination)
for more general details on this optimization.
"""
@kwdef struct CSEPass <: Pass end
argument(::CSEPass) = "cse"
export CSEPass

"""
    CanonicalizerPass(; kwargs...)

`canonicalize`: Canonicalize operations


This pass performs various types of canonicalizations over a set of
operations by iteratively applying the canonicalization patterns of all
loaded dialects until either a fixpoint is reached or the maximum number of
iterations/rewrites is exhausted. Canonicalization is best-effort and does
not guarantee that the entire IR is in a canonical form after running this
pass. See [Operation Canonicalization](Canonicalization.md) for more
details.

# Options
- `top_down::Bool=true`: Seed the worklist in general top-down order
- `region_simplify::Any=mlir::GreedySimplifyRegionLevel::Normal`: Perform control flow optimizations to the region tree
- `max_iterations::Int64=10`: Max. iterations between applying patterns / simplifying regions
- `max_num_rewrites::Int64=-1`: Max. number of pattern rewrites within an iteration
- `test_convergence::Bool=false`: Test only: Fail pass on non-convergence to detect cyclic pattern
- `cse_between_iterations::Bool=false`: Run full CSE between each pattern-application iteration. CSE-driven changes trigger extra iterations, so this may push the iteration count up to max-iterations and affect convergence under test-convergence.
- `filter_dialects::Vector{String}`: If non-empty, only collect canonicalization patterns from the dialects with the given namespaces. The listed dialects are force-loaded into the context as dependent dialects.
- `disable_patterns::Vector{String}`: Labels of patterns that should be filtered out during application
- `enable_patterns::Vector{String}`: Labels of patterns that should be used during application, all other patterns are filtered out
"""
@kwdef struct CanonicalizerPass <: Pass
    top_down::Union{Nothing,Bool} = nothing
    region_simplify::Union{Nothing,Any} = nothing
    max_iterations::Union{Nothing,Int64} = nothing
    max_num_rewrites::Union{Nothing,Int64} = nothing
    test_convergence::Union{Nothing,Bool} = nothing
    cse_between_iterations::Union{Nothing,Bool} = nothing
    filter_dialects::Union{Nothing,Vector{String}} = nothing
    disable_patterns::Union{Nothing,Vector{String}} = nothing
    enable_patterns::Union{Nothing,Vector{String}} = nothing
end
argument(::CanonicalizerPass) = "canonicalize"
export CanonicalizerPass
function options(pass::CanonicalizerPass)
    return (
        "top-down" => pass.top_down,
        "region-simplify" => pass.region_simplify,
        "max-iterations" => pass.max_iterations,
        "max-num-rewrites" => pass.max_num_rewrites,
        "test-convergence" => pass.test_convergence,
        "cse-between-iterations" => pass.cse_between_iterations,
        "filter-dialects" => pass.filter_dialects,
        "disable-patterns" => pass.disable_patterns,
        "enable-patterns" => pass.enable_patterns,
    )
end

"""
    CompositeFixedPointPass(; kwargs...)

`composite-fixed-point-pass`: Composite fixed point pass


Composite pass runs provided set of passes until fixed point or maximum
number of iterations reached.

# Options
- `name::String="CompositeFixedPointPass"`: Composite pass display name
- `pipeline::String`: Composite pass inner pipeline
- `max_iterations::Cint=10`: Maximum number of iterations if inner pipeline
- `on_convergence_failure::Any=mlir::ConvergenceFailureAction::Warn`: Action to take if the pass fails to converge within max-iterations
"""
@kwdef struct CompositeFixedPointPass <: Pass
    name::Union{Nothing,String} = nothing
    pipeline::Union{Nothing,String} = nothing
    max_iterations::Union{Nothing,Cint} = nothing
    on_convergence_failure::Union{Nothing,Any} = nothing
end
argument(::CompositeFixedPointPass) = "composite-fixed-point-pass"
export CompositeFixedPointPass
function options(pass::CompositeFixedPointPass)
    return (
        "name" => pass.name,
        "pipeline" => pass.pipeline,
        "max-iterations" => pass.max_iterations,
        "on-convergence-failure" => pass.on_convergence_failure,
    )
end

"""
    ControlFlowSinkPass(; kwargs...)

`control-flow-sink`: Sink operations into conditional blocks


This pass implements control-flow sink on operations that implement
`RegionBranchOpInterface` by moving dominating operations whose only uses
are in a conditionally-executed regions into those regions so that
executions paths where their results are not needed do not perform
unnecessary computations.

This is similar (but opposite) to loop-invariant code motion, which hoists
operations out of regions executed more than once. The implementation of
control-flow sink uses a simple and conversative cost model: operations are
never duplicated and are only moved into singly-executed regions.

It is recommended to run canonicalization first to remove unreachable
blocks: ops in unreachable blocks may prevent other operations from being
sunk as they may contain uses of their results
"""
@kwdef struct ControlFlowSinkPass <: Pass end
argument(::ControlFlowSinkPass) = "control-flow-sink"
export ControlFlowSinkPass

"""
    GenerateRuntimeVerificationPass(; kwargs...)

`generate-runtime-verification`: Generate additional runtime op verification checks


This pass generates op-specific runtime checks using the
`RuntimeVerifiableOpInterface`. It can be run for debugging purposes after
passes that are suspected to introduce faulty IR.

# Options
- `verbose_level::Cuint=1`: Verbosity level for runtime verification messages: 0 = Minimum (only source location), 1 = Detailed (include full operation details, names, types, shapes, etc.)
"""
@kwdef struct GenerateRuntimeVerificationPass <: Pass
    verbose_level::Union{Nothing,Cuint} = nothing
end
argument(::GenerateRuntimeVerificationPass) = "generate-runtime-verification"
export GenerateRuntimeVerificationPass
options(pass::GenerateRuntimeVerificationPass) = ("verbose-level" => pass.verbose_level,)

"""
    InlinerPass(; kwargs...)

`inline`: Inline function calls

# Options
- `default_pipeline::String="canonicalize"`: The optimizer pipeline used for callables that do not have a dedicated optimizer pipeline in opPipelineList
- `op_pipelines::Vector{Any}`: Callable operation specific optimizer pipelines (in the form of `dialect.op(pipeline)`)
- `max_iterations::Cuint=4`: Maximum number of iterations when inlining within an SCC
- `inlining_threshold::Cuint=-1U`: If the ratio between the number of the operations in the callee and the number of the operations in the caller exceeds this value (in percentage), then the callee is not inlined even if it is legal to inline it
"""
@kwdef struct InlinerPass <: Pass
    default_pipeline::Union{Nothing,String} = nothing
    op_pipelines::Union{Nothing,Vector{Any}} = nothing
    max_iterations::Union{Nothing,Cuint} = nothing
    inlining_threshold::Union{Nothing,Cuint} = nothing
end
argument(::InlinerPass) = "inline"
export InlinerPass
function options(pass::InlinerPass)
    return (
        "default-pipeline" => pass.default_pipeline,
        "op-pipelines" => pass.op_pipelines,
        "max-iterations" => pass.max_iterations,
        "inlining-threshold" => pass.inlining_threshold,
    )
end

"""
    LocationSnapshot(; kwargs...)

`snapshot-op-locations`: Generate new locations from the current IR


This pass allows for generating new locations from the IR during any stage
of compilation, by snapshotting the IR to a file and using that file to
generate new locations for the operations.

Depending on the value of the `tag` option, different resulting locations
may be generated:

* If unset, the original location of the operation is replaced.

# Example

```mlir
// old:
... loc(\"original_source.cpp\":1:1)

// new:
... loc(\"snapshot_source.mlir\":10:10)
```

* If set, the new location is fused with the original location in the form
of a [`Name Location`](Dialects/Builtin.md/#nameloc) with the specified tag.

# Example

```mlir
// old:
... loc(\"original_source.cpp\":1:1)

// new:
... loc(fused[\"original_source.cpp\":1:1, \"snapshot\"(\"snapshot_source.mlir\":10:10)])
```

# Options
- `filename::String`: The filename to print the generated IR
- `tag::String`: A tag to use when fusing the new locations with the original. If unset, the locations are replaced.
- `print_debuginfo::Bool=false`: Print debug info in MLIR output
- `print_op_generic::Bool=false`: Print the generic op form
- `print_local_scope::Bool=false`: Print with local scope and inline information (eliding aliases for attributes, types, and locations
- `pretty_debuginfo::Bool=false`: Print pretty debug info in MLIR output
"""
@kwdef struct LocationSnapshot <: Pass
    filename::Union{Nothing,String} = nothing
    tag::Union{Nothing,String} = nothing
    print_debuginfo::Union{Nothing,Bool} = nothing
    print_op_generic::Union{Nothing,Bool} = nothing
    print_local_scope::Union{Nothing,Bool} = nothing
    pretty_debuginfo::Union{Nothing,Bool} = nothing
end
argument(::LocationSnapshot) = "snapshot-op-locations"
export LocationSnapshot
function options(pass::LocationSnapshot)
    return (
        "filename" => pass.filename,
        "tag" => pass.tag,
        "print-debuginfo" => pass.print_debuginfo,
        "print-op-generic" => pass.print_op_generic,
        "print-local-scope" => pass.print_local_scope,
        "pretty-debuginfo" => pass.pretty_debuginfo,
    )
end

"""
    LoopInvariantCodeMotionPass(; kwargs...)

`loop-invariant-code-motion`: Hoist loop invariant instructions outside of the loop
"""
@kwdef struct LoopInvariantCodeMotionPass <: Pass end
argument(::LoopInvariantCodeMotionPass) = "loop-invariant-code-motion"
export LoopInvariantCodeMotionPass

"""
    LoopInvariantSubsetHoistingPass(; kwargs...)

`loop-invariant-subset-hoisting`: Hoist loop invariant subset ops outside of the loop
"""
@kwdef struct LoopInvariantSubsetHoistingPass <: Pass end
argument(::LoopInvariantSubsetHoistingPass) = "loop-invariant-subset-hoisting"
export LoopInvariantSubsetHoistingPass

"""
    Mem2Reg(; kwargs...)

`mem2reg`: Promotes memory slots into values.


This pass removes loads out of and stores into a memory slot, and turns
them into direct uses of SSA values. This is done generically using the
`PromotableAllocationOpInterface`, `PromotableOpInterface`,
`PromotableMemOpInterface` and `PromotableRegionOpInterface` interfaces.

This pass will attempt to compute which definitions of the content of
the memory slot reach operations that use the memory slot pointer. It
will rewire or remove operations that use the slot pointer so they no
longer use it. If any of this is not possible, the IR will be left
without mutation.

# Options
- `region_simplify::Bool=true`: Perform control flow optimizations to the region tree
"""
@kwdef struct Mem2Reg <: Pass
    region_simplify::Union{Nothing,Bool} = nothing
end
argument(::Mem2Reg) = "mem2reg"
export Mem2Reg
options(pass::Mem2Reg) = ("region-simplify" => pass.region_simplify,)

"""
    PrintIRPass(; kwargs...)

`print-ir`: Print IR on the debug stream


Print the entire IR on the debug stream. This is meant for debugging
purposes to inspect the IR at a specific point in the pipeline.

# Options
- `label::String`: Label
"""
@kwdef struct PrintIRPass <: Pass
    label::Union{Nothing,String} = nothing
end
argument(::PrintIRPass) = "print-ir"
export PrintIRPass
options(pass::PrintIRPass) = ("label" => pass.label,)

"""
    PrintOpStatsPass(; kwargs...)

`print-op-stats`: Print statistics of operations

# Options
- `json::Bool=false`: print the stats as JSON
"""
@kwdef struct PrintOpStatsPass <: Pass
    json::Union{Nothing,Bool} = nothing
end
argument(::PrintOpStatsPass) = "print-op-stats"
export PrintOpStatsPass
options(pass::PrintOpStatsPass) = ("json" => pass.json,)

"""
    RemoveDeadValuesPass(; kwargs...)

`remove-dead-values`: Remove dead values


The goal of this pass is optimization (reducing runtime) by removing
unnecessary instructions. Unlike other passes that rely on local information
gathered from patterns to accomplish optimization, this pass uses a full
analysis of the IR, specifically, liveness analysis, and is thus more
powerful.

Currently, this pass performs the following optimizations:
(A) Removes function arguments that are not live,
(B) Removes function return values that are not live across all callers of
the function,
(C) Removes unneccesary operands, results, region arguments, and region
terminator operands of region branch ops, and,
(D) Removes simple and region branch ops that have all non-live results and
don\'t affect memory in any way.

The pass applies only to nested operations. It preserves the root
operation, including its operands, results, and function signature.

Here, a \"simple op\" refers to an op that isn\'t a symbol op, symbol-user op,
region branch op, branch op, region branch terminator op, or return-like.

It is noteworthy that we do not refer to non-live values as \"dead\" in this
file to avoid confusing it with dead code analysis\'s \"dead\", which refers to
unreachable code (code that never executes on hardware) while \"non-live\"
refers to code that executes on hardware but is unnecessary. Thus, while the
removal of dead code helps little in reducing runtime, removing non-live
values should theoretically have significant impact (depending on the amount
removed).

It is also important to note that unlike other passes (like `canonicalize`)
that apply op-specific optimizations through patterns, this pass uses
different interfaces to handle various types of ops and tries to cover all
existing ops through these interfaces.

It is because of its reliance on (a) liveness analysis and (b) interfaces
that makes it so powerful that it can optimize ops that don\'t have a
canonicalizer and even when an op does have a canonicalizer, it can perform
more aggressive optimizations, as observed in the test files associated with
this pass.

Example of optimization (A):-

```
int add_2_to_y(int x, int y) {
  return 2 + y
}

print(add_2_to_y(3, 4))
print(add_2_to_y(5, 6))
```

becomes

```
int add_2_to_y(int y) {
  return 2 + y
}

print(add_2_to_y(4))
print(add_2_to_y(6))
```

Example of optimization (B):-

```
int, int get_incremented_values(int y) {
  store y somewhere in memory
  return y + 1, y + 2
}

y1, y2 = get_incremented_values(4)
y3, y4 = get_incremented_values(6)
print(y2)
```

becomes

```
int get_incremented_values(int y) {
  store y somewhere in memory
  return y + 2
}

y2 = get_incremented_values(4)
y4 = get_incremented_values(6)
print(y2)
```

Example of optimization (C):-

Assume only `%result1` is live here. Then,

```
%result1, %result2, %result3 = scf.while (%arg1 = %operand1, %arg2 = %operand2) {
  %terminator_operand2 = add %arg2, %arg2
  %terminator_operand3 = mul %arg2, %arg2
  %terminator_operand4 = add %arg1, %arg1
  scf.condition(%terminator_operand1) %terminator_operand2, %terminator_operand3, %terminator_operand4
} do {
^bb0(%arg3, %arg4, %arg5):
  %terminator_operand6 = add %arg4, %arg4
  %terminator_operand5 = add %arg5, %arg5
  scf.yield %terminator_operand5, %terminator_operand6
}
```

becomes

```
%result1, %result2 = scf.while (%arg2 = %operand2) {
  %terminator_operand2 = add %arg2, %arg2
  %terminator_operand3 = mul %arg2, %arg2
  scf.condition(%terminator_operand1) %terminator_operand2, %terminator_operand3
} do {
^bb0(%arg3, %arg4):
  %terminator_operand6 = add %arg4, %arg4
  scf.yield %terminator_operand6
}
```

It is interesting to see that `%result2` won\'t be removed even though it is
not live because `%terminator_operand3` forwards to it and cannot be
removed. And, that is because it also forwards to `%arg4`, which is live.

Example of optimization (D):-

```
int square_and_double_of_y(int y) {
  square = y ^ 2
  double = y * 2
  return square, double
}

sq, do = square_and_double_of_y(5)
print(do)
```

becomes

```
int square_and_double_of_y(int y) {
  double = y * 2
  return double
}

do = square_and_double_of_y(5)
print(do)
```

Note: If `canonicalize` is set to \"false\", this pass does not remove any
block arguments / op results from ops that implement the
RegionBranchOpInterface. Instead, it just sets dead operands to
\"ub.poison\".

# Options
- `canonicalize::Bool=true`: Canonicalize region branch ops
"""
@kwdef struct RemoveDeadValuesPass <: Pass
    canonicalize::Union{Nothing,Bool} = nothing
end
argument(::RemoveDeadValuesPass) = "remove-dead-values"
export RemoveDeadValuesPass
options(pass::RemoveDeadValuesPass) = ("canonicalize" => pass.canonicalize,)

"""
    SCCPPass(; kwargs...)

`sccp`: Sparse Conditional Constant Propagation


This pass implements a general algorithm for sparse conditional constant
propagation. This algorithm detects values that are known to be constant and
optimistically propagates this throughout the IR. Any values proven to be
constant are replaced, and removed if possible.

This implementation is based on the algorithm described by Wegman and Zadeck
in [“Constant Propagation with Conditional Branches”](https://dl.acm.org/doi/10.1145/103135.103136) (1991).
"""
@kwdef struct SCCPPass <: Pass end
argument(::SCCPPass) = "sccp"
export SCCPPass

"""
    SROA(; kwargs...)

`sroa`: Scalar Replacement of Aggregates


Scalar Replacement of Aggregates. Replaces allocations of aggregates into
independant allocations of its elements.

Allocators must implement `DestructurableAllocationOpInterface` to provide
the list of memory slots for which destructuring should be attempted.

This pass will only be applied if all accessors of the aggregate implement
the `DestructurableAccessorOpInterface`. If the accessors provide a view
into the struct, users of the view must ensure it is used in a type-safe
manner and within bounds by implementing `TypeSafeOpInterface`.
"""
@kwdef struct SROA <: Pass end
argument(::SROA) = "sroa"
export SROA

"""
    StripDebugInfoPass(; kwargs...)

`strip-debuginfo`: Strip debug info from all operations


This pass strips the IR of any location information, by replacing all
operation locations with [`unknown`](Dialects/Builtin.md/#unknownloc).
"""
@kwdef struct StripDebugInfoPass <: Pass end
argument(::StripDebugInfoPass) = "strip-debuginfo"
export StripDebugInfoPass

"""
    SymbolDCEPass(; kwargs...)

`symbol-dce`: Eliminate dead symbols


This pass deletes all symbols that are found to be unreachable. This is done
by computing the set of operations that are known to be live, propagating
that liveness to other symbols, and then deleting all symbols that are not
within this live set. Live symbols are those that have a
[visibility](SymbolsAndSymbolTables.md/#symbol-visibility) that extends
beyond the IR, e.g. `public`, or those that are referenced by live symbols
or other non-Symbol operations.

For example, consider the following input:

```mlir
func.func private @dead_private_function()
func.func private @live_private_function()

// Note: The `public` isn\'t necessary here, as this is the default.
func.func public @public_function() {
  \"foo.return\"() {uses = [@live_private_function]} : () -> ()
}
```

A known live function, `public_function`, contains a reference to an
otherwise non-live function `live_private_function`. After running
`symbol-dce`, only these two symbols should remain, as the final symbol
`dead_private_function` is not visible outside of the current IR and there
are no links to known-live operations. After running, we get the expected:

```mlir
func.func private @live_private_function()

func.func public @public_function() {
  \"foo.return\"() {uses = [@live_private_function]} : () -> ()
}
```

See [Symbols and SymbolTables](SymbolsAndSymbolTables.md) for more
information on `Symbols`.
"""
@kwdef struct SymbolDCEPass <: Pass end
argument(::SymbolDCEPass) = "symbol-dce"
export SymbolDCEPass

"""
    SymbolPrivatizePass(; kwargs...)

`symbol-privatize`: Mark symbols private


This pass marks all top-level symbols of the operation run as `private`
except if listed in `exclude` pass option.

# Options
- `exclude::Vector{String}`: Comma separated list of symbols that should not be marked private
"""
@kwdef struct SymbolPrivatizePass <: Pass
    exclude::Union{Nothing,Vector{String}} = nothing
end
argument(::SymbolPrivatizePass) = "symbol-privatize"
export SymbolPrivatizePass
options(pass::SymbolPrivatizePass) = ("exclude" => pass.exclude,)

"""
    TopologicalSortPass(; kwargs...)

`topological-sort`: Sort regions without SSA dominance in topological order


Recursively sorts all nested regions without SSA dominance in topological
order. The main purpose is readability, as well as potentially processing of
certain transformations and analyses. The function sorts the operations in
all nested regions such that, as much as possible, all users appear after
their producers.

This sort is stable. If the block is already topologically sorted, the IR
is not changed. Operations that form a cycle are moved to the end of the
regions in a stable order.
"""
@kwdef struct TopologicalSortPass <: Pass end
argument(::TopologicalSortPass) = "topological-sort"
export TopologicalSortPass

"""
    TrivialDeadCodeEliminationPass(; kwargs...)

`trivial-dce`: Remove trivially dead operations and blocks


This pass eliminates only trivially dead operations; that is,
side-effect-free operations with no users. By default, it also removes
trivially dead blocks; that is, blocks that are unreachable from their
region entry block. The `remove-blocks` option can be disabled to preserve
unreachable blocks.

This pass does not run a liveness analysis and does not remove dead
use-def cycles.

By default, this pass recursively visits nested regions. The `recursive`
option can be disabled to restrict the pass to only the immediate regions
nested under the current operation.

# Options
- `recursive::Bool=true`: Recursively visit nested regions
- `remove_blocks::Bool=true`: Remove unreachable blocks
"""
@kwdef struct TrivialDeadCodeEliminationPass <: Pass
    recursive::Union{Nothing,Bool} = nothing
    remove_blocks::Union{Nothing,Bool} = nothing
end
argument(::TrivialDeadCodeEliminationPass) = "trivial-dce"
export TrivialDeadCodeEliminationPass
function options(pass::TrivialDeadCodeEliminationPass)
    return ("recursive" => pass.recursive, "remove-blocks" => pass.remove_blocks)
end

"""
    ViewOpGraphPass(; kwargs...)

`view-op-graph`: Print Graphviz visualization of an operation


This pass prints a Graphviz graph of a module.

- Operations are represented as nodes;
- Uses (data flow) as edges;
- Control flow as dashed edges;
- Regions/blocks as subgraphs.

By default, only data flow edges are printed.

Note: See https://www.graphviz.org/doc/info/lang.html for more information
about the Graphviz DOT language.

# Options
- `max_label_len::Cuint=20`: Limit attribute/type length to number of chars
- `print_attrs::Bool=true`: Print attributes of operations
- `print_control_flow_edges::Bool=false`: Print control flow edges
- `print_data_flow_edges::Bool=true`: Print data flow edges
- `print_result_types::Bool=true`: Print result types of operations
"""
@kwdef struct ViewOpGraphPass <: Pass
    max_label_len::Union{Nothing,Cuint} = nothing
    print_attrs::Union{Nothing,Bool} = nothing
    print_control_flow_edges::Union{Nothing,Bool} = nothing
    print_data_flow_edges::Union{Nothing,Bool} = nothing
    print_result_types::Union{Nothing,Bool} = nothing
end
argument(::ViewOpGraphPass) = "view-op-graph"
export ViewOpGraphPass
function options(pass::ViewOpGraphPass)
    return (
        "max-label-len" => pass.max_label_len,
        "print-attrs" => pass.print_attrs,
        "print-control-flow-edges" => pass.print_control_flow_edges,
        "print-data-flow-edges" => pass.print_data_flow_edges,
        "print-result-types" => pass.print_result_types,
    )
end
