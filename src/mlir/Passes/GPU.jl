
"""
    GpuAsyncRegionPass(; kwargs...)

`gpu-async-region`: Make GPU ops async
"""
@kwdef struct GpuAsyncRegionPass <: Pass end
argument(::GpuAsyncRegionPass) = "gpu-async-region"
export GpuAsyncRegionPass

"""
    GpuAttachSelectObjectPass(; kwargs...)

`gpu-attach-select-object`: Attaches a select object offloading handler to GPU modules.


This pass walks GPU modules and attaches a `#gpu.select_object` offloading
handler with the given `priority`, the priority of the global constructor
and destructor that load and unload the binary of the module.

Modules with no offloading handler get a handler selecting the first
object. Modules with a `#gpu.select_object` handler keep the target of the
handler. Modules with a handler that already specifies a priority, or with
any other offloading handler, are left unchanged.

# Options
- `module_::String=""`: Regex used to identify the modules to attach the handler to.
- `priority::Cuint=gpu::SelectObjectAttr::kDefaultPriority`: Priority of the global constructor and destructor that load and unload the binary.
"""
@kwdef struct GpuAttachSelectObjectPass <: Pass
    module_::Union{Nothing,String} = nothing
    priority::Union{Nothing,Cuint} = nothing
end
argument(::GpuAttachSelectObjectPass) = "gpu-attach-select-object"
export GpuAttachSelectObjectPass
function options(pass::GpuAttachSelectObjectPass)
    return ("module" => pass.module_, "priority" => pass.priority)
end

"""
    GpuDecomposeMemrefsPass(; kwargs...)

`gpu-decompose-memrefs`: Decomposes memref index computation into explicit ops.


This pass decomposes memref index computation into explicit computations on
sizes/strides, obtained from `memref.extract_memref_metadata` which it tries
to place outside of `gpu.launch` body. Memrefs are then reconstructed using
`memref.reinterpret_cast`.
This is needed for as some targets (SPIR-V) lower memrefs to bare pointers
and sizes/strides for dynamically-sized memrefs are not available inside
`gpu.launch`.
"""
@kwdef struct GpuDecomposeMemrefsPass <: Pass end
argument(::GpuDecomposeMemrefsPass) = "gpu-decompose-memrefs"
export GpuDecomposeMemrefsPass

"""
    GpuEliminateBarriers(; kwargs...)

`gpu-eliminate-barriers`: Erase unnecessary barriers


Barrier elimination pass. If a barrier does not enforce any conflicting
pair of memory effects, including a pair that is enforced by another
barrier, it is unnecessary and can be removed. Adapted from
\"High-Performance GPU-to-CPU Transpilation and Optimization via High-Level
Parallel Constructs\" by Moses, Ivanov, Domke, Endo, Doerfert, and Zinenko in
PPoPP 2023 and implementation in Polygeist.
"""
@kwdef struct GpuEliminateBarriers <: Pass end
argument(::GpuEliminateBarriers) = "gpu-eliminate-barriers"
export GpuEliminateBarriers

"""
    GpuKernelOutliningPass(; kwargs...)

`gpu-kernel-outlining`: Outline gpu.launch bodies to kernel functions

# Options
- `data_layout_str::String`: String description of the data layout
"""
@kwdef struct GpuKernelOutliningPass <: Pass
    data_layout_str::Union{Nothing,String} = nothing
end
argument(::GpuKernelOutliningPass) = "gpu-kernel-outlining"
export GpuKernelOutliningPass
options(pass::GpuKernelOutliningPass) = ("data-layout-str" => pass.data_layout_str,)

"""
    GpuLaunchSinkIndexComputationsPass(; kwargs...)

`gpu-launch-sink-index-computations`: Sink index computations into gpu.launch body
"""
@kwdef struct GpuLaunchSinkIndexComputationsPass <: Pass end
argument(::GpuLaunchSinkIndexComputationsPass) = "gpu-launch-sink-index-computations"
export GpuLaunchSinkIndexComputationsPass

"""
    GpuMapParallelLoopsPass(; kwargs...)

`gpu-map-parallel-loops`: Greedily maps loops to GPU hardware dimensions.


Maps the parallel loops found in the given function to workgroups. The first
loop encountered will be mapped to the global workgroup and the second loop
encountered to the local workgroup. Within each mapping, the first three
dimensions are mapped to x/y/z hardware ids and all following dimensions are
mapped to sequential loops.

Ordering of the loop mapping against the different dimensions is controlled
by the `mapping-policy` option.
Two policies are supported:
   1. `outermost-first` (default): the outermost loop maps to X, then Y
      and finally Z.
   2. `innermost-first`: the innermost loop maps to X, then Y and finally Z.

# Options
- `mapping_policy::String="outermost-first"`: Policy outlining how to assign loops to GPU dimensions.Supported values are `outermost-first` and `innermost-first`.
"""
@kwdef struct GpuMapParallelLoopsPass <: Pass
    mapping_policy::Union{Nothing,String} = nothing
end
argument(::GpuMapParallelLoopsPass) = "gpu-map-parallel-loops"
export GpuMapParallelLoopsPass
options(pass::GpuMapParallelLoopsPass) = ("mapping-policy" => pass.mapping_policy,)

"""
    GpuModuleToBinaryPass(; kwargs...)

`gpu-module-to-binary`: Transforms a GPU module into a GPU binary.


This pass searches for all nested GPU modules and serializes the module
using the target attributes attached to the module, producing a GPU binary
with an object for every target.

The `format` argument can have the following values:
1. `offloading`, `llvm`: produces an offloading representation.
2. `assembly`, `isa`: produces assembly code.
3. `binary`, `bin`: produces binaries.
4. `fatbinary`, `fatbin`: produces fatbinaries.

# Options
- `toolkit::String=""`: Toolkit path.
- `l::Vector{String}`: Extra files to link to.
- `opts::String=""`: Command line options to pass to the tools.
- `format::String="fatbin"`: The target representation of the compilation process.
- `section::String=""`: ELF section where binary is to be located.
"""
@kwdef struct GpuModuleToBinaryPass <: Pass
    toolkit::Union{Nothing,String} = nothing
    l::Union{Nothing,Vector{String}} = nothing
    opts::Union{Nothing,String} = nothing
    format::Union{Nothing,String} = nothing
    section::Union{Nothing,String} = nothing
end
argument(::GpuModuleToBinaryPass) = "gpu-module-to-binary"
export GpuModuleToBinaryPass
function options(pass::GpuModuleToBinaryPass)
    return (
        "toolkit" => pass.toolkit,
        "l" => pass.l,
        "opts" => pass.opts,
        "format" => pass.format,
        "section" => pass.section,
    )
end
