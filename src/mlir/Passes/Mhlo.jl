
"""
    ChloLegalizeToHighLevelMhloPass(; kwargs...)

`chlo-legalize-to-high-level-mhlo`: Legalize CHLO's with XLA counterparts, like TopK and Erf.


Performs direct legalization of CHLO->MHLO only for high-level (non-basis)
ops with XLA support. These are MHLO ops that directly model the CHLO op,
such as TopK and Erf.

# Options
- `enable_acosh::Bool=false`: Enable chlo.acosh to mhlo.acosh lowering.
- `enable_acos::Bool=false`: Enable chlo.acos to mhlo.acos lowering.
- `enable_f64_acos::Bool=false`: Enable chlo.acos to mhlo.acos lowering for F64.
- `enable_atanh::Bool=false`: Enable chlo.atanh to mhlo.atanh lowering.
- `enable_cosh::Bool=false`: Enable chlo.cosh to mhlo.cosh lowering.
- `enable_sinh::Bool=false`: Enable chlo.sinh to mhlo.sinh lowering.
- `enable_asin::Bool=false`: Enable chlo.asin to mhlo.asin lowering.
- `enable_f64_asin::Bool=false`: Enable chlo.asin to mhlo.asin lowering for F64.
- `enable_asinh::Bool=false`: Enable chlo.asinh to mhlo.asinh lowering.
"""
@kwdef struct ChloLegalizeToHighLevelMhloPass <: Pass
    enable_acosh::Union{Nothing,Bool} = nothing
    enable_acos::Union{Nothing,Bool} = nothing
    enable_f64_acos::Union{Nothing,Bool} = nothing
    enable_atanh::Union{Nothing,Bool} = nothing
    enable_cosh::Union{Nothing,Bool} = nothing
    enable_sinh::Union{Nothing,Bool} = nothing
    enable_asin::Union{Nothing,Bool} = nothing
    enable_f64_asin::Union{Nothing,Bool} = nothing
    enable_asinh::Union{Nothing,Bool} = nothing
end
argument(::ChloLegalizeToHighLevelMhloPass) = "chlo-legalize-to-high-level-mhlo"
export ChloLegalizeToHighLevelMhloPass
function options(pass::ChloLegalizeToHighLevelMhloPass)
    return (
        "enable-acosh" => pass.enable_acosh,
        "enable-acos" => pass.enable_acos,
        "enable-f64-acos" => pass.enable_f64_acos,
        "enable-atanh" => pass.enable_atanh,
        "enable-cosh" => pass.enable_cosh,
        "enable-sinh" => pass.enable_sinh,
        "enable-asin" => pass.enable_asin,
        "enable-f64-asin" => pass.enable_f64_asin,
        "enable-asinh" => pass.enable_asinh,
    )
end

"""
    ChloLegalizeToHloPass(; kwargs...)

`chlo-legalize-to-hlo`: Legalize CHLO to MHLO with XLA-supported ops.


Performs legalization of CHLO->StableHLO->MHLO, while also preserving MHLO
high level operations when possible (see ChloLegalizeToHighLevelMhloPass).
"""
@kwdef struct ChloLegalizeToHloPass <: Pass end
argument(::ChloLegalizeToHloPass) = "chlo-legalize-to-hlo"
export ChloLegalizeToHloPass

"""
    CollapseElementwiseMapPass(; kwargs...)

`mhlo-collapse-elementwise-map`: Collapse the mhlo.map if the map only has elementwise ops.
"""
@kwdef struct CollapseElementwiseMapPass <: Pass end
argument(::CollapseElementwiseMapPass) = "mhlo-collapse-elementwise-map"
export CollapseElementwiseMapPass

"""
    ExpandHloTuplesPass(; kwargs...)

`expand-hlo-tuples`: Expand HLO tuple for the entry function of the module.

# Options
- `entry_function::String`: the name of entry function of the module
"""
@kwdef struct ExpandHloTuplesPass <: Pass
    entry_function::Union{Nothing,String} = nothing
end
argument(::ExpandHloTuplesPass) = "expand-hlo-tuples"
export ExpandHloTuplesPass
options(pass::ExpandHloTuplesPass) = ("entry-function" => pass.entry_function,)

"""
    FlattenTuplePass(; kwargs...)

`mhlo-flatten-tuple`: Flatten tuples in operands and results of operators that support both tuple and variadic type.
"""
@kwdef struct FlattenTuplePass <: Pass end
argument(::FlattenTuplePass) = "mhlo-flatten-tuple"
export FlattenTuplePass

"""
    HloLegalizeToStablehloPass(; kwargs...)

`hlo-legalize-to-stablehlo`: Legalize HLO to StableHLO.

# Options
- `allow_experimental_features::Bool=false`: Allow legalization of experimental MHLO features via StableHLO custom_call
- `allow_xla_features::Bool=false`: Allow XLA's MHLO ops not in StableHLO to remain present after legalization (copy, add_dependency, fusion, etc.)
"""
@kwdef struct HloLegalizeToStablehloPass <: Pass
    allow_experimental_features::Union{Nothing,Bool} = nothing
    allow_xla_features::Union{Nothing,Bool} = nothing
end
argument(::HloLegalizeToStablehloPass) = "hlo-legalize-to-stablehlo"
export HloLegalizeToStablehloPass
function options(pass::HloLegalizeToStablehloPass)
    return (
        "allow-experimental-features" => pass.allow_experimental_features,
        "allow-xla-features" => pass.allow_xla_features,
    )
end

"""
    LegalizeDotToDotGeneralPass(; kwargs...)

`mhlo-legalize-dot-to-dot-general`: Legalizes dot ops to dot_general ops.
"""
@kwdef struct LegalizeDotToDotGeneralPass <: Pass end
argument(::LegalizeDotToDotGeneralPass) = "mhlo-legalize-dot-to-dot-general"
export LegalizeDotToDotGeneralPass

"""
    LegalizeEinsumToDotGeneralPass(; kwargs...)

`mhlo-legalize-einsum-to-dot-general`: Legalizes einsum ops to dot_general ops.
"""
@kwdef struct LegalizeEinsumToDotGeneralPass <: Pass end
argument(::LegalizeEinsumToDotGeneralPass) = "mhlo-legalize-einsum-to-dot-general"
export LegalizeEinsumToDotGeneralPass

"""
    LegalizeTanhToApproximationPass(; kwargs...)

`mhlo-legalize-trigonometric-to-approximation`: Legalize trigonometric operations from standard dialect to an approximation.
"""
@kwdef struct LegalizeTanhToApproximationPass <: Pass end
argument(::LegalizeTanhToApproximationPass) = "mhlo-legalize-trigonometric-to-approximation"
export LegalizeTanhToApproximationPass

"""
    LegalizeTorchIndexSelectToGatherPass(; kwargs...)

`mhlo-legalize-torch-index-select-to-gather`: Legalizes torch index select to a gather.
"""
@kwdef struct LegalizeTorchIndexSelectToGatherPass <: Pass end
function argument(::LegalizeTorchIndexSelectToGatherPass)
    return "mhlo-legalize-torch-index-select-to-gather"
end
export LegalizeTorchIndexSelectToGatherPass

"""
    PrepareForExportPass(; kwargs...)

`xla-prepare-for-export`: Prepare for XLA export


This pass transforms functions in preparation for exporting to XLA. This

* converts splat constants to constants and broadcasts to reduce size of
  and speedup the creation of the generated proto during export.

Note: The result of this pass need not be a module in canonical form and
canonicalization may undo transformations.
"""
@kwdef struct PrepareForExportPass <: Pass end
argument(::PrepareForExportPass) = "xla-prepare-for-export"
export PrepareForExportPass

"""
    SinkConstantsToControlFlowPass(; kwargs...)

`mhlo-sink-constants-to-control-flow`: Sink constants implicitly captured in control flow regions. This is necessary to export to XLA.


A pass that sinks constants implicitly captured in control flow regions. This
is necessary to export to XLA, because XLA\'s representation of control flow
doesn\'t have the notion of implicit capture.

For example given this function:

```mlir
  func @sink_const_to_sort(%arg0: tensor<16xf32>) {
    %c0 = arith.constant dense<1.0> : tensor<f32>
    %0 = \"mhlo.sort\"(%arg0) ( {
    ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
      %1 = \"mhlo.divide\"(%arg1, %c0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %2 = \"mhlo.divide\"(%arg2, %c0) : (tensor<f32>, tensor<f32>) -> tensor<f32>
      %3 = \"mhlo.compare\"(%1, %2) {comparison_direction = \"GT\"} : (tensor<f32>, tensor<f32>) -> tensor<i1>
      \"mhlo.return\"(%3) : (tensor<i1>) -> ()
    }) {is_stable = true} : (tensor<16xf32>) -> tensor<16xi32>
    return
  }
```

Observe how the arith.constant is moved into the region it\'s used in:

```mlir
  module  {
    func @sink_const_to_sort(%arg0: tensor<16xf32>) {
      %0 = \"mhlo.sort\"(%arg0) ( {
      ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
        %cst = arith.constant dense<1.000000e+00> : tensor<f32>
        %1 = mhlo.divide %arg1, %cst : tensor<f32>
        %2 = mhlo.divide %arg2, %cst : tensor<f32>
        %3 = \"mhlo.compare\"(%1, %2) {comparison_direction = \"GT\"} : (tensor<f32>, tensor<f32>) -> tensor<i1>
        \"mhlo.return\"(%3) : (tensor<i1>) -> ()
      }) {is_stable = true} : (tensor<16xf32>) -> tensor<16xi32>
      return
    }
  }
```
"""
@kwdef struct SinkConstantsToControlFlowPass <: Pass end
argument(::SinkConstantsToControlFlowPass) = "mhlo-sink-constants-to-control-flow"
export SinkConstantsToControlFlowPass

"""
    StablehloLegalizeToHloPass(; kwargs...)

`stablehlo-legalize-to-hlo`: Legalize StableHLO to HLO.

# Options
- `convert_xla_supported_stablehlo::Bool=true`: Don't convert ops that have direct HLO lowering support.
"""
@kwdef struct StablehloLegalizeToHloPass <: Pass
    convert_xla_supported_stablehlo::Union{Nothing,Bool} = nothing
end
argument(::StablehloLegalizeToHloPass) = "stablehlo-legalize-to-hlo"
export StablehloLegalizeToHloPass
function options(pass::StablehloLegalizeToHloPass)
    return ("convert-xla-supported-stablehlo" => pass.convert_xla_supported_stablehlo,)
end

"""
    TestInferShapedTypeMethodsPass(; kwargs...)

`mhlo-test-infer-shaped-type-methods`: Uses test ops to invoke InferShapedTypeOpInterface methods.
"""
@kwdef struct TestInferShapedTypeMethodsPass <: Pass end
argument(::TestInferShapedTypeMethodsPass) = "mhlo-test-infer-shaped-type-methods"
export TestInferShapedTypeMethodsPass

"""
    TestMaterializeBroadcastsPass(; kwargs...)

`mhlo-test-materialize-broadcasts`: Test pass for materializing 'broadcast_dimensions' attributes.
"""
@kwdef struct TestMaterializeBroadcastsPass <: Pass end
argument(::TestMaterializeBroadcastsPass) = "mhlo-test-materialize-broadcasts"
export TestMaterializeBroadcastsPass

"""
    TestUnfuseBatchNormPass(; kwargs...)

`mhlo-test-unfuse-batch-norm`: Test pass for materializing 'broadcast_dimensions' attributes.
"""
@kwdef struct TestUnfuseBatchNormPass <: Pass end
argument(::TestUnfuseBatchNormPass) = "mhlo-test-unfuse-batch-norm"
export TestUnfuseBatchNormPass
