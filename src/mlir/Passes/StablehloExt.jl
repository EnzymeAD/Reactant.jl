module StablehloExt
import ...IR: Pass, argument, options

"""
    ChloPreserveHighLevelOpsPass(; kwargs...)

`stablehlo-ext-chlo-preserve-high-level-ops`: (Experimental) Preserve select CHLO ops as composites.


Experimental version of CHLO serialization support.

This pass converts the following CHLO ops to composites:
* chlo.ragged_dot

```
chlo.some_op {attr = 1}
==>
stablehlo.composite \"chlo.some_op\" {
  composite_attributes = {attr = 1},
  decomposition = @chlo.some_op.decomposition
}
func.func @chlo.some_op.decomposition {
  %0 = chlo.some_op {attr = 1}
  return %0
}
```

When CHLO to StableHLO is then run, the decomposition function will be a
pure StableHLO implementaiton of the CHLO op\'s semantics.
"""
@kwdef struct ChloPreserveHighLevelOpsPass <: Pass end
argument(::ChloPreserveHighLevelOpsPass) = "stablehlo-ext-chlo-preserve-high-level-ops"
export ChloPreserveHighLevelOpsPass

"""
    ChloRecomposeOpsPass(; kwargs...)

`stablehlo-ext-chlo-recompose-ops`: (Experimental) Recompose CHLO ops serialized as custom calls and composites.


Experimental version of CHLO serialization support.
"""
@kwdef struct ChloRecomposeOpsPass <: Pass end
argument(::ChloRecomposeOpsPass) = "stablehlo-ext-chlo-recompose-ops"
export ChloRecomposeOpsPass

"""
    SinkConstantsToControlFlowPass(; kwargs...)

`stablehlo-ext-sink-constants-to-control-flow`: Sink constants implicitly captured in control flow regions. This is necessary to export to XLA.


A pass that sinks constants implicitly captured in control flow regions. This
is necessary to export to XLA, because XLA\'s representation of control flow
doesn\'t have the notion of implicit capture.

For example given this function:

```mlir
  func @sink_const_to_sort(%arg0: tensor<16xf32>) {
    %c0 = stablehlo.constant dense<1.0> : tensor<f32>
    %0 = \"stablehlo.sort\"(%arg0) ( {
    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
      %1 = \"stablehlo.divide\"(%arg1, %c0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %2 = \"stablehlo.divide\"(%arg2, %c0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %3 = \"stablehlo.compare\"(%1, %2) {comparison_direction = \"GT\"} : (tensor<f32>, tensor<f32>) -> tensor<i1>
      \"stablehlo.return\"(%3) : (tensor<i1>) -> ()
    }) {is_stable = true} : (tensor<16xf32>) -> tensor<16xi32>
    return
  }
```

Observe how the arith.constant is moved into the region it\'s used in:

```mlir
  module  {
    func @sink_const_to_sort(%arg0: tensor<16xf32>) {
      %0 = \"stablehlo.sort\"(%arg0) ( {
      ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
        %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
        %1 = stablehlo.divide %arg1, %cst : tensor<f32>
        %2 = stablehlo.divide %arg2, %cst : tensor<f32>
        %3 = \"stablehlo.compare\"(%1, %2) {comparison_direction = \"GT\"} : (tensor<f32>, tensor<f32>) -> tensor<i1>
        \"stablehlo.return\"(%3) : (tensor<i1>) -> ()
      }) {is_stable = true} : (tensor<16xf32>) -> tensor<16xi32>
      return
    }
  }
```
"""
@kwdef struct SinkConstantsToControlFlowPass <: Pass end
argument(::SinkConstantsToControlFlowPass) = "stablehlo-ext-sink-constants-to-control-flow"
export SinkConstantsToControlFlowPass

"""
    StablehloAddQDQAfterConvPass(; kwargs...)

`stablehlo-ext-add-qdq-after-conv`: Add quant and dequant ops after convolution op.
"""
@kwdef struct StablehloAddQDQAfterConvPass <: Pass end
argument(::StablehloAddQDQAfterConvPass) = "stablehlo-ext-add-qdq-after-conv"
export StablehloAddQDQAfterConvPass

"""
    StablehloCanonicalizeDynamismPass(; kwargs...)

`stablehlo-ext-canonicalize-dynamism`: Canonicalizes dynamic StableHLO ops into static ops, with some XLA specialization.


Experimental version of the --stablehlo-canonicalize-dynamism pass.
"""
@kwdef struct StablehloCanonicalizeDynamismPass <: Pass end
argument(::StablehloCanonicalizeDynamismPass) = "stablehlo-ext-canonicalize-dynamism"
export StablehloCanonicalizeDynamismPass

"""
    StablehloCanonicalizeFromHloImportPass(; kwargs...)

`stablehlo-ext-canonicalize-from-hlo-import`: Simplify StableHLO imported from HLO


This pass simplifies StableHLO imported from HLO. This pass is a subset of
the graph simplification passes and is intended to bring the imported HLO
back to a more canonical form without applying a full set of graph
simplifications.

Namely, this pass:
* Simplifies tuples, undoing `tuple(get_tuple_element)` and
  `get_tuple_element(tuple)`.
* Converts WhileOp explicit captured constants to implicit captures.
* Flattens tuples in operands and results of operators that support both
  tuple and variadic type.
* Flattens tuples in entry function of the module.

# Options
- `entry_function::String="main"`: the name of entry function of the module
"""
@kwdef struct StablehloCanonicalizeFromHloImportPass <: Pass
    entry_function::Union{Nothing,String} = nothing
end
function argument(::StablehloCanonicalizeFromHloImportPass)
    return "stablehlo-ext-canonicalize-from-hlo-import"
end
export StablehloCanonicalizeFromHloImportPass
function options(pass::StablehloCanonicalizeFromHloImportPass)
    return ("entry-function" => pass.entry_function,)
end

"""
    StablehloLegalizeQuantCompositePass(; kwargs...)

`stablehlo-ext-legalize-quant-composite`: Lowers the quantization related composites op to native quantized ops.


Legalizes the following composite ops to native quantized ops:
* quant.composite \"quant.quantize\" to `quant.quantize`
* quant.composite \"quant.dequantize\" to `quant.dequantize`
* quant.composite \"quant.fake_quant\" to `quant.quantize` and `quant.dequantize`

Only the following patterns are supported for legalization:
1.
```
// before legalize
int_output = quant.composite \"quant.quantize\" float_input
float_output = quant.composite \"quant.dequantize\" int_output
// after legalize
qint_output = quant.quantize float_input
float_output = quant.dequantize qint_output
```

2.
```
// before legalize
func.func @main(...) -> int_type
  int_output = quant.composite \"quant.quantize\" float_input
  return int_output
// after legalize
func.func @main(...) -> qint_type
  qint_output = quant.quantize float_input
  return qint_output
```

3.
```
// before legalize
func.func @main(int_argument)
  float_output = quant.composite \"quant.dequantize\" int_argument
// after legalize
func.func @main(qint_argument)
  float_output = quant.dequantize qint_argument
```
"""
@kwdef struct StablehloLegalizeQuantCompositePass <: Pass end
argument(::StablehloLegalizeQuantCompositePass) = "stablehlo-ext-legalize-quant-composite"
export StablehloLegalizeQuantCompositePass

"""
    StablehloPrepareForHloExportPass(; kwargs...)

`stablehlo-ext-prepare-for-hlo-export`: Prepare StableHLO for HLO export


This pass transforms functions in preparation for exporting to HLO. This

* converts splat constants to constants and broadcasts to reduce size of
  and speedup the creation of the generated proto during export.

Note: The result of this pass need not be a module in canonical form and
canonicalization may undo transformations.
"""
@kwdef struct StablehloPrepareForHloExportPass <: Pass end
argument(::StablehloPrepareForHloExportPass) = "stablehlo-ext-prepare-for-hlo-export"
export StablehloPrepareForHloExportPass

"""
    StablehloRefineShapesPass(; kwargs...)

`stablehlo-ext-refine-shapes`: Refines shapes across a StableHLO program, with some XLA specialization.


Experimental version of the --stablehlo-refine-shapes pass.
"""
@kwdef struct StablehloRefineShapesPass <: Pass end
argument(::StablehloRefineShapesPass) = "stablehlo-ext-refine-shapes"
export StablehloRefineShapesPass

"""
    StablehloSanitizeDiscardableAttributesPass(; kwargs...)

`stablehlo-ext-sanitize-discardable-attributes`: Removes discardable attributes that are unrecognized in XLA


This pass removes discardable attributes that are unrecognized in XLA.
Only specific attributes are supported in HLO, and many are silently
dropped. This pass makes that behavior more explicit and allows users to
more clearly represent the HLO that will be generated.

This is especilly useful in fingerprinting XLA MLIR programs, today if
discardable attributes change, the fingerprint will change, even though the
resulting HLO is the same.
"""
@kwdef struct StablehloSanitizeDiscardableAttributesPass <: Pass end
function argument(::StablehloSanitizeDiscardableAttributesPass)
    return "stablehlo-ext-sanitize-discardable-attributes"
end
export StablehloSanitizeDiscardableAttributesPass

"""
    SymbolicShapeOptimizationPass(; kwargs...)

`stablehlo-ext-symbolic-shape-optimization`: Analyzes shapes and performs shape-related optimizations


This pass analyzes shapes and performs shape-related optimizations, mostly
only used from programs resulting from TF compilation. This pass is largely
unmaintained otherwise.
"""
@kwdef struct SymbolicShapeOptimizationPass <: Pass end
argument(::SymbolicShapeOptimizationPass) = "stablehlo-ext-symbolic-shape-optimization"
export SymbolicShapeOptimizationPass

end # StablehloExt
export StablehloExt
