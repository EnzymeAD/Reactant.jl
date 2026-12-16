
"""
    GpuNVVMAttachTarget(; kwargs...)

`nvvm-attach-target`: Attaches an NVVM target attribute to a GPU Module.


This pass searches for all GPU Modules in the immediate regions and attaches
an NVVM target if the module matches the name specified by the `module` argument.

# Example
```
// File: in.mlir:
gpu.module @nvvm_module_1 {...}
gpu.module @nvvm_module_2 {...}
gpu.module @rocdl_module_1 {...}
// mlir-opt --nvvm-attach-target=\"module=nvvm.* chip=sm_90\" in.mlir
gpu.module @nvvm_module_1 [#nvvm.target<chip = \"sm_90\">] {...}
gpu.module @nvvm_module_2 [#nvvm.target<chip = \"sm_90\">] {...}
gpu.module @rocdl_module_1 {...}
```

# Options
- `module_::String=""`: Regex used to identify the modules to attach the target to.
- `triple::String="nvptx64-nvidia-cuda"`: Target triple.
- `chip::String="sm_75"`: Target chip.
- `features::String=""`: Target features.
- `O::Cuint=2`: Optimization level.
- `fast::Bool=false`: Enable fast math mode.
- `ftz::Bool=false`: Enable flush to zero for denormals.
- `collect_compiler_diagnostics::Bool=false`: Enable collection of compiler diagnostics.
- `l::Vector{String}`: Extra bitcode libraries paths to link to.
- `ptxas_cmd_options::String=""`: Command line options passed to downstream compiler
- `verify_target_arch::Bool=true`: Enable verification of the target architecture
"""
@kwdef struct GpuNVVMAttachTarget <: Pass
    module_::Union{Nothing,String} = nothing
    triple::Union{Nothing,String} = nothing
    chip::Union{Nothing,String} = nothing
    features::Union{Nothing,String} = nothing
    O::Union{Nothing,Cuint} = nothing
    fast::Union{Nothing,Bool} = nothing
    ftz::Union{Nothing,Bool} = nothing
    collect_compiler_diagnostics::Union{Nothing,Bool} = nothing
    l::Union{Nothing,Vector{String}} = nothing
    ptxas_cmd_options::Union{Nothing,String} = nothing
    verify_target_arch::Union{Nothing,Bool} = nothing
end
argument(::GpuNVVMAttachTarget) = "nvvm-attach-target"
export GpuNVVMAttachTarget
function options(pass::GpuNVVMAttachTarget)
    return (
        "module" => pass.module_,
        "triple" => pass.triple,
        "chip" => pass.chip,
        "features" => pass.features,
        "O" => pass.O,
        "fast" => pass.fast,
        "ftz" => pass.ftz,
        "collect-compiler-diagnostics" => pass.collect_compiler_diagnostics,
        "l" => pass.l,
        "ptxas-cmd-options" => pass.ptxas_cmd_options,
        "verify-target-arch" => pass.verify_target_arch,
    )
end
