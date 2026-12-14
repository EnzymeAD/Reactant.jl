
"""
    GpuROCDLAttachTarget(; kwargs...)

`rocdl-attach-target`: Attaches a ROCDL target attribute to a GPU Module.


This pass searches for all GPU Modules in the immediate regions and attaches
a ROCDL target if the module matches the name specified by the `module` argument.

# Example
```
// File: in.mlir:
gpu.module @nvvm_module_1 {...}
gpu.module @nvvm_module_2 {...}
gpu.module @rocdl_module_1 {...}
// mlir-opt --nvvm-attach-target=\"module=rocdl.* chip=gfx90a\" in.mlir
gpu.module @nvvm_module_1 {...}
gpu.module @nvvm_module_2 {...}
gpu.module @rocdl_module_1 [#rocdl.target<chip = \"gfx90a\">] {...}
```

# Options
- `module_::String=""`: Regex used to identify the modules to attach the target to.
- `arch::String=""`: Target architecture, in the spelling the conversion passes take (e.g. gfx942, gfx90a:xnack+, amdgpu9.4-amd-amdhsa, amdgcn-amd-amdhsa--gfx90a:xnack-). When non-empty this supersedes 'triple' and 'chip', and its target-ID modifiers become the module's 'rocdl.xnack' and 'rocdl.sramecc' attributes rather than target features.
- `triple::String="amdgcn-amd-amdhsa"`: Target triple. Ignored when 'arch' is given.
- `chip::String="gfx900"`: Target chip. Ignored when 'arch' is given.
- `features::String=""`: Target features.
- `abi::String="600"`: ABI version.
- `O::Cuint=2`: Optimization level.
- `wavesize::Cuint=0`: Wavefront size (32 or 64). 0 takes the size from the target when 'arch' is given, and Wave64 otherwise.
- `fast::Bool=false`: Enable fast relaxed math opt.
- `daz::Bool=false`: Enable denormals are zero opt.
- `finite_only::Bool=false`: Enable finite only opt.
- `unsafe_math::Bool=false`: Enable unsafe math opt.
- `correct_sqrt::Bool=true`: Enable correct rounded sqrt.
- `l::Vector{String}`: Extra bitcode libraries paths to link to.
"""
@kwdef struct GpuROCDLAttachTarget <: Pass
    module_::Union{Nothing,String} = nothing
    arch::Union{Nothing,String} = nothing
    triple::Union{Nothing,String} = nothing
    chip::Union{Nothing,String} = nothing
    features::Union{Nothing,String} = nothing
    abi::Union{Nothing,String} = nothing
    O::Union{Nothing,Cuint} = nothing
    wavesize::Union{Nothing,Cuint} = nothing
    fast::Union{Nothing,Bool} = nothing
    daz::Union{Nothing,Bool} = nothing
    finite_only::Union{Nothing,Bool} = nothing
    unsafe_math::Union{Nothing,Bool} = nothing
    correct_sqrt::Union{Nothing,Bool} = nothing
    l::Union{Nothing,Vector{String}} = nothing
end
argument(::GpuROCDLAttachTarget) = "rocdl-attach-target"
export GpuROCDLAttachTarget
function options(pass::GpuROCDLAttachTarget)
    return (
        "module" => pass.module_,
        "arch" => pass.arch,
        "triple" => pass.triple,
        "chip" => pass.chip,
        "features" => pass.features,
        "abi" => pass.abi,
        "O" => pass.O,
        "wavesize" => pass.wavesize,
        "fast" => pass.fast,
        "daz" => pass.daz,
        "finite-only" => pass.finite_only,
        "unsafe-math" => pass.unsafe_math,
        "correct-sqrt" => pass.correct_sqrt,
        "l" => pass.l,
    )
end
