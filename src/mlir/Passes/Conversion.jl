
"""
    ArithToAMDGPUConversionPass(; kwargs...)

`convert-arith-to-amdgpu`: Convert Arith operations to AMDGPU-specific implementations


Convert `arith` operations (currently extf and truncf on 8-bit floats)
to operations in the `amdgpu` dialect. This pass is done in two steps
in order to avoid running a notional arith-to-rocdl and arith-to-llvm
simultaniously.

# Options
- `arch::String="invalid"`: Target architecture, as in Clang, with optional target-ID modifiers. New-style triples such as amdgpu9.42-amd-amdhsa are preferred, and can be extended to a full target ID like amdgpu9.42-amd-amdhsa--gfx942:xnack+:sramecc-. Bare chip names like gfx1250 or gfx942:xnack- are also supported. Defaults to an invalid target so that one must be given explicitly
- `chipset::String=""`: Deprecated alias for 'arch'.
- `saturate_fp8_truncf::Bool=false`: Use saturating truncation for 8-bit float types
- `allow_packed_f16_round_to_zero::Bool=false`: Whether we should allow f32->f16 packed round-to-zero conversion
"""
@kwdef struct ArithToAMDGPUConversionPass <: Pass
    arch::Union{Nothing,String} = nothing
    chipset::Union{Nothing,String} = nothing
    saturate_fp8_truncf::Union{Nothing,Bool} = nothing
    allow_packed_f16_round_to_zero::Union{Nothing,Bool} = nothing
end
argument(::ArithToAMDGPUConversionPass) = "convert-arith-to-amdgpu"
export ArithToAMDGPUConversionPass
function options(pass::ArithToAMDGPUConversionPass)
    return (
        "arch" => pass.arch,
        "chipset" => pass.chipset,
        "saturate-fp8-truncf" => pass.saturate_fp8_truncf,
        "allow-packed-f16-round-to-zero" => pass.allow_packed_f16_round_to_zero,
    )
end

"""
    ArithToAPFloatConversionPass(; kwargs...)

`convert-arith-to-apfloat`: Convert Arith ops to APFloat runtime library calls


This pass converts supported Arith ops to APFloat-based runtime library
calls (APFloatWrappers.cpp). APFloat is a software implementation of
floating-point arithmetic operations.
"""
@kwdef struct ArithToAPFloatConversionPass <: Pass end
argument(::ArithToAPFloatConversionPass) = "convert-arith-to-apfloat"
export ArithToAPFloatConversionPass

"""
    ArithToArmSMEConversionPass(; kwargs...)

`convert-arith-to-arm-sme`: Convert Arith dialect to ArmSME dialect
"""
@kwdef struct ArithToArmSMEConversionPass <: Pass end
argument(::ArithToArmSMEConversionPass) = "convert-arith-to-arm-sme"
export ArithToArmSMEConversionPass

"""
    ArithToLLVMConversionPass(; kwargs...)

`convert-arith-to-llvm`: Convert Arith dialect to LLVM dialect


This pass converts supported Arith ops to LLVM dialect instructions.

# Options
- `index_bitwidth::Cuint=0`: Bitwidth of the index type, 0 to use size of machine word
"""
@kwdef struct ArithToLLVMConversionPass <: Pass
    index_bitwidth::Union{Nothing,Cuint} = nothing
end
argument(::ArithToLLVMConversionPass) = "convert-arith-to-llvm"
export ArithToLLVMConversionPass
options(pass::ArithToLLVMConversionPass) = ("index-bitwidth" => pass.index_bitwidth,)

"""
    ConvertACCToLLVMPass(; kwargs...)

`acc-to-llvm`: Lower OpenACC operations to LLVM dialect.
"""
@kwdef struct ConvertACCToLLVMPass <: Pass end
argument(::ConvertACCToLLVMPass) = "acc-to-llvm"
export ConvertACCToLLVMPass

"""
    ConvertAMDGPUToROCDLPass(; kwargs...)

`convert-amdgpu-to-rocdl`: Convert AMDGPU dialect to ROCDL dialect


This pass converts supported AMDGPU ops to ROCDL dialect intrinsics.

# Options
- `arch::String="invalid"`: Target architecture, as in Clang, with optional target-ID modifiers. New-style triples such as amdgpu9.42-amd-amdhsa are preferred, and can be extended to a full target ID like amdgpu9.42-amd-amdhsa--gfx942:xnack+:sramecc-. Bare chip names like gfx1250 or gfx942:xnack- are also supported. Defaults to an invalid target so that one must be given explicitly
- `chipset::String=""`: Deprecated alias for 'arch'.
"""
@kwdef struct ConvertAMDGPUToROCDLPass <: Pass
    arch::Union{Nothing,String} = nothing
    chipset::Union{Nothing,String} = nothing
end
argument(::ConvertAMDGPUToROCDLPass) = "convert-amdgpu-to-rocdl"
export ConvertAMDGPUToROCDLPass
options(pass::ConvertAMDGPUToROCDLPass) = ("arch" => pass.arch, "chipset" => pass.chipset)

"""
    ConvertAffineForToGPUPass(; kwargs...)

`convert-affine-for-to-gpu`: Convert top-level AffineFor Ops to GPU kernels

# Options
- `gpu_block_dims::Cuint=1u`: Number of GPU block dimensions for mapping
- `gpu_thread_dims::Cuint=1u`: Number of GPU thread dimensions for mapping
"""
@kwdef struct ConvertAffineForToGPUPass <: Pass
    gpu_block_dims::Union{Nothing,Cuint} = nothing
    gpu_thread_dims::Union{Nothing,Cuint} = nothing
end
argument(::ConvertAffineForToGPUPass) = "convert-affine-for-to-gpu"
export ConvertAffineForToGPUPass
function options(pass::ConvertAffineForToGPUPass)
    return (
        "gpu-block-dims" => pass.gpu_block_dims, "gpu-thread-dims" => pass.gpu_thread_dims
    )
end

"""
    ConvertArithToEmitC(; kwargs...)

`convert-arith-to-emitc`: Convert Arith dialect to EmitC dialect
"""
@kwdef struct ConvertArithToEmitC <: Pass end
argument(::ConvertArithToEmitC) = "convert-arith-to-emitc"
export ConvertArithToEmitC

"""
    ConvertArithToSPIRVPass(; kwargs...)

`convert-arith-to-spirv`: Convert Arith dialect to SPIR-V dialect

# Options
- `emulate_lt_32_bit_scalar_types::Bool=true`: Emulate narrower scalar types with 32-bit ones if not supported by the target
- `emulate_unsupported_float_types::Bool=true`: Emulate unsupported float types by representing them with integer types of same bit width
"""
@kwdef struct ConvertArithToSPIRVPass <: Pass
    emulate_lt_32_bit_scalar_types::Union{Nothing,Bool} = nothing
    emulate_unsupported_float_types::Union{Nothing,Bool} = nothing
end
argument(::ConvertArithToSPIRVPass) = "convert-arith-to-spirv"
export ConvertArithToSPIRVPass
function options(pass::ConvertArithToSPIRVPass)
    return (
        "emulate-lt-32-bit-scalar-types" => pass.emulate_lt_32_bit_scalar_types,
        "emulate-unsupported-float-types" => pass.emulate_unsupported_float_types,
    )
end

"""
    ConvertArmNeon2dToIntrPass(; kwargs...)

`arm-neon-2d-to-intr`: Convert Arm NEON structured ops to intrinsics


Creates a pass to lower Arm NEON 2D ops to intrinsics, i.e.
equivalent ops operating on flattened 1D vectors and mapping more
directly to the corresponding Arm NEON instruction.
"""
@kwdef struct ConvertArmNeon2dToIntrPass <: Pass end
argument(::ConvertArmNeon2dToIntrPass) = "arm-neon-2d-to-intr"
export ConvertArmNeon2dToIntrPass

"""
    ConvertArmSMEToLLVM(; kwargs...)

`convert-arm-sme-to-llvm`: Lower the operations from the ArmSME dialect into the LLVM dialect

# Options
- `dump_tile_live_ranges::Bool=false`: Dump the live ranges of SME tiles (for debugging)
"""
@kwdef struct ConvertArmSMEToLLVM <: Pass
    dump_tile_live_ranges::Union{Nothing,Bool} = nothing
end
argument(::ConvertArmSMEToLLVM) = "convert-arm-sme-to-llvm"
export ConvertArmSMEToLLVM
function options(pass::ConvertArmSMEToLLVM)
    return ("dump-tile-live-ranges" => pass.dump_tile_live_ranges,)
end

"""
    ConvertArmSMEToSCFPass(; kwargs...)

`convert-arm-sme-to-scf`: Lower the operations from the ArmSME dialect into the SCF dialect
"""
@kwdef struct ConvertArmSMEToSCFPass <: Pass end
argument(::ConvertArmSMEToSCFPass) = "convert-arm-sme-to-scf"
export ConvertArmSMEToSCFPass

"""
    ConvertAsyncToLLVMPass(; kwargs...)

`convert-async-to-llvm`: Convert the operations from the async dialect into the LLVM dialect


Convert `async.execute` operations to LLVM coroutines and use async runtime
API to execute them.
"""
@kwdef struct ConvertAsyncToLLVMPass <: Pass end
argument(::ConvertAsyncToLLVMPass) = "convert-async-to-llvm"
export ConvertAsyncToLLVMPass

"""
    ConvertBufferizationToMemRefPass(; kwargs...)

`convert-bufferization-to-memref`: Convert operations from the Bufferization dialect to the MemRef dialect



This pass converts bufferization operations into memref operations.

In the current state, this pass only transforms a `bufferization.clone`
operation into `memref.alloc` and `memref.copy` operations and
`bufferization.dealloc` operations (the same way as the
`-bufferization-lower-deallocations` pass). The conversion of `clone`
operations is needed, since some clone operations could remain after
applying several transformation processes. Currently, only `canonicalize`
transforms clone operations or even eliminates them. This can lead to errors
if any clone op survived after all conversion passes (starting from the
bufferization dialect) are performed.

See:
https://llvm.discourse.group/t/bufferization-error-related-to-memref-clone/4665

To avoid these errors, this pass can be performed as a last clean-up pass to
transform remaining operations and to proceed in other dialects (memref
e.g.).

Note that this pass only transforms the operation without any further
analyses. This pass does not consider any memory analysis or optimization
and hence does not resolve any memory leaks.
"""
@kwdef struct ConvertBufferizationToMemRefPass <: Pass end
argument(::ConvertBufferizationToMemRefPass) = "convert-bufferization-to-memref"
export ConvertBufferizationToMemRefPass

"""
    ConvertComplexToLLVMPass(; kwargs...)

`convert-complex-to-llvm`: Convert Complex dialect to LLVM dialect

# Options
- `complex_range::Any=::mlir::complex::ComplexRangeFlags::basic`: Control the intermediate calculation of complex number division
"""
@kwdef struct ConvertComplexToLLVMPass <: Pass
    complex_range::Union{Nothing,Any} = nothing
end
argument(::ConvertComplexToLLVMPass) = "convert-complex-to-llvm"
export ConvertComplexToLLVMPass
options(pass::ConvertComplexToLLVMPass) = ("complex-range" => pass.complex_range,)

"""
    ConvertComplexToLibm(; kwargs...)

`convert-complex-to-libm`: Convert Complex dialect to libm calls


This pass converts supported Complex ops to libm calls.
"""
@kwdef struct ConvertComplexToLibm <: Pass end
argument(::ConvertComplexToLibm) = "convert-complex-to-libm"
export ConvertComplexToLibm

"""
    ConvertComplexToROCDLLibraryCalls(; kwargs...)

`convert-complex-to-rocdl-library-calls`: Convert Complex dialect to ROCDL library calls


This pass converts supported Complex ops to calls to the AMD device library.
"""
@kwdef struct ConvertComplexToROCDLLibraryCalls <: Pass end
argument(::ConvertComplexToROCDLLibraryCalls) = "convert-complex-to-rocdl-library-calls"
export ConvertComplexToROCDLLibraryCalls

"""
    ConvertComplexToSPIRVPass(; kwargs...)

`convert-complex-to-spirv`: Convert Complex dialect to SPIRV dialect
"""
@kwdef struct ConvertComplexToSPIRVPass <: Pass end
argument(::ConvertComplexToSPIRVPass) = "convert-complex-to-spirv"
export ConvertComplexToSPIRVPass

"""
    ConvertComplexToStandardPass(; kwargs...)

`convert-complex-to-standard`: Convert Complex dialect to standard dialect

# Options
- `complex_range::Any=::mlir::complex::ComplexRangeFlags::improved`: Control the intermediate calculation of complex number division
"""
@kwdef struct ConvertComplexToStandardPass <: Pass
    complex_range::Union{Nothing,Any} = nothing
end
argument(::ConvertComplexToStandardPass) = "convert-complex-to-standard"
export ConvertComplexToStandardPass
options(pass::ConvertComplexToStandardPass) = ("complex-range" => pass.complex_range,)

"""
    ConvertControlFlowToLLVMPass(; kwargs...)

`convert-cf-to-llvm`: Convert ControlFlow operations to the LLVM dialect


Convert ControlFlow operations into LLVM IR dialect operations.

If other operations are present and their results are required by the LLVM
IR dialect operations, the pass will fail.  Any LLVM IR operations or types
already present in the IR will be kept as is.

# Options
- `index_bitwidth::Cuint=0`: Bitwidth of the index type, 0 to use size of machine word
"""
@kwdef struct ConvertControlFlowToLLVMPass <: Pass
    index_bitwidth::Union{Nothing,Cuint} = nothing
end
argument(::ConvertControlFlowToLLVMPass) = "convert-cf-to-llvm"
export ConvertControlFlowToLLVMPass
options(pass::ConvertControlFlowToLLVMPass) = ("index-bitwidth" => pass.index_bitwidth,)

"""
    ConvertControlFlowToSPIRVPass(; kwargs...)

`convert-cf-to-spirv`: Convert ControlFlow dialect to SPIR-V dialect

# Options
- `emulate_lt_32_bit_scalar_types::Bool=true`: Emulate narrower scalar types with 32-bit ones if not supported by the target
- `emulate_unsupported_float_types::Bool=true`: Emulate unsupported float types by representing them with integer types of same bit width
"""
@kwdef struct ConvertControlFlowToSPIRVPass <: Pass
    emulate_lt_32_bit_scalar_types::Union{Nothing,Bool} = nothing
    emulate_unsupported_float_types::Union{Nothing,Bool} = nothing
end
argument(::ConvertControlFlowToSPIRVPass) = "convert-cf-to-spirv"
export ConvertControlFlowToSPIRVPass
function options(pass::ConvertControlFlowToSPIRVPass)
    return (
        "emulate-lt-32-bit-scalar-types" => pass.emulate_lt_32_bit_scalar_types,
        "emulate-unsupported-float-types" => pass.emulate_unsupported_float_types,
    )
end

"""
    ConvertFuncToEmitC(; kwargs...)

`convert-func-to-emitc`: Convert Func dialect to EmitC dialect

# Options
- `lower_to_cpp::Bool=true`: Target C++ (true) instead of C (false)
"""
@kwdef struct ConvertFuncToEmitC <: Pass
    lower_to_cpp::Union{Nothing,Bool} = nothing
end
argument(::ConvertFuncToEmitC) = "convert-func-to-emitc"
export ConvertFuncToEmitC
options(pass::ConvertFuncToEmitC) = ("lower-to-cpp" => pass.lower_to_cpp,)

"""
    ConvertFuncToLLVMPass(; kwargs...)

`convert-func-to-llvm`: Convert from the Func dialect to the LLVM dialect


Convert Func dialect operations into the LLVM IR dialect operations.

#### Input invariant

-   no `tensor` types;
-   all `vector` are one-dimensional;
-   all blocks are reachable by following the successors of the first basic
    block;

If other operations are present and their results are required by the LLVM
IR dialect operations, the pass will fail.  Any LLVM IR operations or types
already present in the IR will be kept as is.

An LLVM datalayout string can be attached as an attribute to the module on
which the pass anchors. Such an attribute is attached by calling the
set-module-datalayout pass. If present, an llvm::DataLayout object is
created from this attribute and used in the conversion to LLVM.

#### Output IR

Functions converted to LLVM IR. Function arguments types are converted
one-to-one. Function results are converted one-to-one and, in case more than
1 value is returned, packed into an LLVM IR struct type. Function calls and
returns are updated accordingly. Block argument types are updated to use
LLVM IR types.

#### Function discardable attributes

Discardable attributes on `func.func` are lowered as follows.

- **LLVM `llvm.func` properties.**  Each inherent attribute defined on
  `llvm.func` (ODS properties such as `target_cpu`, `linkage`,
  `vscale_range`, `passthrough`, and so on) must be attached to `func.func`
  using the `llvm.` prefix (for example `llvm.target_cpu`,
  `llvm.vscale_range`). The pass strips that prefix, validates the attribute
  value the same way as for `llvm.func`, and fills the corresponding fields
  on the generated `llvm.func`. Values that fail validation make conversion
  fail.

- **Unprefixed legacy names.**  A discardable attribute whose name equals
  the bare ODS property name (without `llvm.`) is **not** forwarded: it is
  dropped. Only the explicit `llvm.*` spelling is lowered into `llvm.func`
  properties so that front ends cannot accidentally rely on ambiguous
  short names.

- **Opaque pass-through.**  Any other discardable attribute is copied onto
  the `llvm.func` unchanged, so arbitrary metadata can survive the
  conversion. That includes names that start with `llvm.` but are **not**
  inherent `llvm.func` properties (for example dialect-specific markers): they
  are not interpreted as properties and are forwarded as discardable
  attributes on the result.

- **`func.varargs`.**  This attribute is interpreted when converting the
  function type (variadic LLVM signature). It is not an LLVM IR dialect
  property and is handled separately from the `llvm.*` property mapping
  above.

- **`llvm.readnone`.**  If present, the pass also sets `memory_effects` on
  the `llvm.func` to read-none semantics, in addition to any other attribute
  handling.

# Options
- `use_bare_ptr_memref_call_conv::Bool=false`: Replace FuncOp's MemRef arguments with bare pointers to the MemRef element types
- `index_bitwidth::Cuint=0`: Bitwidth of the index type, 0 to use size of machine word
"""
@kwdef struct ConvertFuncToLLVMPass <: Pass
    use_bare_ptr_memref_call_conv::Union{Nothing,Bool} = nothing
    index_bitwidth::Union{Nothing,Cuint} = nothing
end
argument(::ConvertFuncToLLVMPass) = "convert-func-to-llvm"
export ConvertFuncToLLVMPass
function options(pass::ConvertFuncToLLVMPass)
    return (
        "use-bare-ptr-memref-call-conv" => pass.use_bare_ptr_memref_call_conv,
        "index-bitwidth" => pass.index_bitwidth,
    )
end

"""
    ConvertFuncToSPIRVPass(; kwargs...)

`convert-func-to-spirv`: Convert Func dialect to SPIR-V dialect

# Options
- `emulate_lt_32_bit_scalar_types::Bool=true`: Emulate narrower scalar types with 32-bit ones if not supported by the target
- `emulate_unsupported_float_types::Bool=true`: Emulate unsupported float types by representing them with integer types of same bit width
"""
@kwdef struct ConvertFuncToSPIRVPass <: Pass
    emulate_lt_32_bit_scalar_types::Union{Nothing,Bool} = nothing
    emulate_unsupported_float_types::Union{Nothing,Bool} = nothing
end
argument(::ConvertFuncToSPIRVPass) = "convert-func-to-spirv"
export ConvertFuncToSPIRVPass
function options(pass::ConvertFuncToSPIRVPass)
    return (
        "emulate-lt-32-bit-scalar-types" => pass.emulate_lt_32_bit_scalar_types,
        "emulate-unsupported-float-types" => pass.emulate_unsupported_float_types,
    )
end

"""
    ConvertGPUToSPIRV(; kwargs...)

`convert-gpu-to-spirv`: Convert GPU dialect to SPIR-V dialect


This pass converts supported GPU device ops to SPIR-V ops. It does not
handle GPU host ops.

A `gpu.func` op can have parameters to pass in resources. But in SPIR-V
entry functions cannot take parameters; they use descriptors to access
resources. By default, parameters to a `gpu.func` op will be converted to
global variables. These global variables will be assigned sequential binding
numbers following their order in the original `gpu.func` op, starting from
0, in set 0. One can attach `spirv.interface_var_abi` to those parameters
to control the set and binding if wanted.

# Options
- `use_64bit_index::Bool=false`: Use 64-bit integers to convert index types
"""
@kwdef struct ConvertGPUToSPIRV <: Pass
    use_64bit_index::Union{Nothing,Bool} = nothing
end
argument(::ConvertGPUToSPIRV) = "convert-gpu-to-spirv"
export ConvertGPUToSPIRV
options(pass::ConvertGPUToSPIRV) = ("use-64bit-index" => pass.use_64bit_index,)

"""
    ConvertGpuOpsToLLVMSPVOps(; kwargs...)

`convert-gpu-to-llvm-spv`: Generate LLVM operations to be ingested by a SPIR-V backend for gpu operations

# Options
- `use_64bit_index::Bool=false`: Use 64-bit integers to convert index types
"""
@kwdef struct ConvertGpuOpsToLLVMSPVOps <: Pass
    use_64bit_index::Union{Nothing,Bool} = nothing
end
argument(::ConvertGpuOpsToLLVMSPVOps) = "convert-gpu-to-llvm-spv"
export ConvertGpuOpsToLLVMSPVOps
options(pass::ConvertGpuOpsToLLVMSPVOps) = ("use-64bit-index" => pass.use_64bit_index,)

"""
    ConvertGpuOpsToNVVMOps(; kwargs...)

`convert-gpu-to-nvvm`: Generate NVVM operations for gpu operations

# Options
- `index_bitwidth::Cuint=0`: Bitwidth of the index type, 0 to use size of machine word
- `has_redux::Bool=false`: Target gpu supports redux
- `use_bare_ptr_memref_call_conv::Bool=false`: Replace memref arguments in GPU functions with bare pointers. All memrefs must have static shape.
- `allow_pattern_rollback::Bool=true`: Experimental performance flag to disallow pattern rollback
- `allowed_dialects::Vector{String}`: Run conversion patterns of only the specified dialects
"""
@kwdef struct ConvertGpuOpsToNVVMOps <: Pass
    index_bitwidth::Union{Nothing,Cuint} = nothing
    has_redux::Union{Nothing,Bool} = nothing
    use_bare_ptr_memref_call_conv::Union{Nothing,Bool} = nothing
    allow_pattern_rollback::Union{Nothing,Bool} = nothing
    allowed_dialects::Union{Nothing,Vector{String}} = nothing
end
argument(::ConvertGpuOpsToNVVMOps) = "convert-gpu-to-nvvm"
export ConvertGpuOpsToNVVMOps
function options(pass::ConvertGpuOpsToNVVMOps)
    return (
        "index-bitwidth" => pass.index_bitwidth,
        "has-redux" => pass.has_redux,
        "use-bare-ptr-memref-call-conv" => pass.use_bare_ptr_memref_call_conv,
        "allow-pattern-rollback" => pass.allow_pattern_rollback,
        "allowed-dialects" => pass.allowed_dialects,
    )
end

"""
    ConvertGpuOpsToROCDLOps(; kwargs...)

`convert-gpu-to-rocdl`: Generate ROCDL operations for gpu operations

# Options
- `arch::String="invalid"`: Target architecture, as in Clang, with optional target-ID modifiers. New-style triples such as amdgpu9.42-amd-amdhsa are preferred, and can be extended to a full target ID like amdgpu9.42-amd-amdhsa--gfx942:xnack+:sramecc-. Bare chip names like gfx1250 or gfx942:xnack- are also supported. Defaults to an invalid target so that one must be given explicitly
- `chipset::String=""`: Deprecated alias for 'arch'.
- `wavesize::Cuint=0`: Wavefront size (32 or 64) for targets that run at either, or 0 to use the architecture's default
- `index_bitwidth::Cuint=0`: Bitwidth of the index type, 0 to use size of machine word
- `use_bare_ptr_memref_call_conv::Bool=false`: Replace memref arguments in GPU functions with bare pointers.All memrefs must have static shape
- `runtime::Any=::mlir::gpu::amd::Runtime::Unknown`: Runtime code will be run on (default is Unknown, can also use HIP or OpenCL)
- `allowed_dialects::Vector{String}`: Run conversion patterns of only the specified dialects
"""
@kwdef struct ConvertGpuOpsToROCDLOps <: Pass
    arch::Union{Nothing,String} = nothing
    chipset::Union{Nothing,String} = nothing
    wavesize::Union{Nothing,Cuint} = nothing
    index_bitwidth::Union{Nothing,Cuint} = nothing
    use_bare_ptr_memref_call_conv::Union{Nothing,Bool} = nothing
    runtime::Union{Nothing,Any} = nothing
    allowed_dialects::Union{Nothing,Vector{String}} = nothing
end
argument(::ConvertGpuOpsToROCDLOps) = "convert-gpu-to-rocdl"
export ConvertGpuOpsToROCDLOps
function options(pass::ConvertGpuOpsToROCDLOps)
    return (
        "arch" => pass.arch,
        "chipset" => pass.chipset,
        "wavesize" => pass.wavesize,
        "index-bitwidth" => pass.index_bitwidth,
        "use-bare-ptr-memref-call-conv" => pass.use_bare_ptr_memref_call_conv,
        "runtime" => pass.runtime,
        "allowed-dialects" => pass.allowed_dialects,
    )
end

"""
    ConvertIndexToLLVMPass(; kwargs...)

`convert-index-to-llvm`: Lower the `index` dialect to the `llvm` dialect.


This pass lowers Index dialect operations to LLVM dialect operations.
Operation conversions are 1-to-1 except for the exotic divides: `ceildivs`,
`ceildivu`, and `floordivs`, which expand to series of LLVM operations.
Importantly, the index bitwidth should be correctly set to the target
pointer width via `index-bitwidth`.

# Options
- `index_bitwidth::Cuint=0`: Bitwidth of the index type, 0 to use size of machine word
"""
@kwdef struct ConvertIndexToLLVMPass <: Pass
    index_bitwidth::Union{Nothing,Cuint} = nothing
end
argument(::ConvertIndexToLLVMPass) = "convert-index-to-llvm"
export ConvertIndexToLLVMPass
options(pass::ConvertIndexToLLVMPass) = ("index-bitwidth" => pass.index_bitwidth,)

"""
    ConvertIndexToSPIRVPass(; kwargs...)

`convert-index-to-spirv`: Lower the `index` dialect to the `spirv` dialect.


This pass lowers Index dialect operations to SPIR-V dialect operations.
Operation conversions are 1-to-1 except for the exotic divides: `ceildivs`,
`ceildivu`, and `floordivs`. The index bitwidth will be 32 or 64 as
specified by use-64bit-index.

# Options
- `use_64bit_index::Bool=false`: Use 64-bit integers to convert index types
"""
@kwdef struct ConvertIndexToSPIRVPass <: Pass
    use_64bit_index::Union{Nothing,Bool} = nothing
end
argument(::ConvertIndexToSPIRVPass) = "convert-index-to-spirv"
export ConvertIndexToSPIRVPass
options(pass::ConvertIndexToSPIRVPass) = ("use-64bit-index" => pass.use_64bit_index,)

"""
    ConvertLinalgToStandardPass(; kwargs...)

`convert-linalg-to-std`: Convert the operations from the linalg dialect into the Standard dialect
"""
@kwdef struct ConvertLinalgToStandardPass <: Pass end
argument(::ConvertLinalgToStandardPass) = "convert-linalg-to-std"
export ConvertLinalgToStandardPass

"""
    ConvertMathToEmitC(; kwargs...)

`convert-math-to-emitc`: Convert some Math operations to EmitC call_opaque operations


This pass converts supported Math ops to `call_opaque` ops targeting libc/libm
functions. Unlike convert-math-to-funcs pass, converting to `call_opaque` ops
allows to overload the same function with different argument types.

# Options
- `language_target::Any=::mlir::emitc::LanguageTarget::cpp11`: Select the language standard target for callees (c99 or cpp11).
"""
@kwdef struct ConvertMathToEmitC <: Pass
    language_target::Union{Nothing,Any} = nothing
end
argument(::ConvertMathToEmitC) = "convert-math-to-emitc"
export ConvertMathToEmitC
options(pass::ConvertMathToEmitC) = ("language-target" => pass.language_target,)

"""
    ConvertMathToFuncs(; kwargs...)

`convert-math-to-funcs`: Convert Math operations to calls of outlined implementations.


This pass converts supported Math ops to calls of compiler generated
functions implementing these operations in software.
The LLVM dialect is used for LinkonceODR linkage of the generated functions,
unless `set-llvm-linkage` is disabled.

# Options
- `min_width_of_fpowi_exponent::Cuint=1`: Convert FPowI only if the width of its exponent's integer type is greater than or equal to this value
- `convert_ctlz::Bool=false`: Convert math.ctlz to a software implementation. Enable for targets that do not natively support ctlz.
- `set_llvm_linkage::Bool=true`: Give the generated functions LinkonceODR LLVM linkage. Disable for targets that do not lower through LLVM.
"""
@kwdef struct ConvertMathToFuncs <: Pass
    min_width_of_fpowi_exponent::Union{Nothing,Cuint} = nothing
    convert_ctlz::Union{Nothing,Bool} = nothing
    set_llvm_linkage::Union{Nothing,Bool} = nothing
end
argument(::ConvertMathToFuncs) = "convert-math-to-funcs"
export ConvertMathToFuncs
function options(pass::ConvertMathToFuncs)
    return (
        "min-width-of-fpowi-exponent" => pass.min_width_of_fpowi_exponent,
        "convert-ctlz" => pass.convert_ctlz,
        "set-llvm-linkage" => pass.set_llvm_linkage,
    )
end

"""
    ConvertMathToLLVMPass(; kwargs...)

`convert-math-to-llvm`: Convert Math dialect to LLVM dialect

# Options
- `approximate_log1p::Bool=true`: Enable approximation of Log1p.
"""
@kwdef struct ConvertMathToLLVMPass <: Pass
    approximate_log1p::Union{Nothing,Bool} = nothing
end
argument(::ConvertMathToLLVMPass) = "convert-math-to-llvm"
export ConvertMathToLLVMPass
options(pass::ConvertMathToLLVMPass) = ("approximate-log1p" => pass.approximate_log1p,)

"""
    ConvertMathToLibmPass(; kwargs...)

`convert-math-to-libm`: Convert Math dialect to libm calls


This pass converts supported Math ops to libm calls.
"""
@kwdef struct ConvertMathToLibmPass <: Pass end
argument(::ConvertMathToLibmPass) = "convert-math-to-libm"
export ConvertMathToLibmPass

"""
    ConvertMathToNVVM(; kwargs...)

`convert-math-to-nvvm`: Convert Math dialect to CUDA libdevice calls


This pass converts supported Math ops to CUDA libdevice calls.
"""
@kwdef struct ConvertMathToNVVM <: Pass end
argument(::ConvertMathToNVVM) = "convert-math-to-nvvm"
export ConvertMathToNVVM

"""
    ConvertMathToROCDL(; kwargs...)

`convert-math-to-rocdl`: Convert Math dialect to ROCDL library calls


This pass converts supported Math ops to ROCDL library calls.

The `arch` option specifies the target AMDGPU architecture. If it is empty,
none of the target-dependent patterns are added and the pass does not
resolve a target.

# Options
- `arch::String=""`: Target architecture, as in Clang, with optional target-ID modifiers (e.g. amdgpu9.42-amd-amdhsa, gfx942, gfx942:xnack-). If empty, no target-dependent patterns are added
- `chipset::String=""`: Deprecated alias for 'arch'.
"""
@kwdef struct ConvertMathToROCDL <: Pass
    arch::Union{Nothing,String} = nothing
    chipset::Union{Nothing,String} = nothing
end
argument(::ConvertMathToROCDL) = "convert-math-to-rocdl"
export ConvertMathToROCDL
options(pass::ConvertMathToROCDL) = ("arch" => pass.arch, "chipset" => pass.chipset)

"""
    ConvertMathToSPIRVPass(; kwargs...)

`convert-math-to-spirv`: Convert Math dialect to SPIR-V dialect
"""
@kwdef struct ConvertMathToSPIRVPass <: Pass end
argument(::ConvertMathToSPIRVPass) = "convert-math-to-spirv"
export ConvertMathToSPIRVPass

"""
    ConvertMathToXeVM(; kwargs...)

`convert-math-to-xevm`: Convert math operations to their XeVM/SPIRV OpenCL equivalents


This pass lowers supported math ops to OpenCL math intrinsic calls. The
fastmath flag on each op picks which intrinsic is used:

*   Ops marked `afn` or `fast` become calls to OpenCL `native_` intrinsics.
    Both work because `fast` is a group flag that expands to every fastmath
    bit, `afn` included. These intrinsics are typically mapped directly to
    native device instructions, often resulting in better performance. Their
    precision/error is implementation-defined, so `afn` is what opts in.
    Other flags on their own (`nnan`, `ninf`, ...) do not.
*   Every other op becomes a call to the precise OpenCL intrinsic from the
    `__spirv_ocl_` extended instruction set. Set the `convertToOCL` flag to
    `false` to leave these ops alone instead.

Algebraic simplifications run ahead of the lowering, so the cheaper form is
what reaches the intrinsics: `math.powf %x, 2.0` becomes a multiply instead
of a call to `__spirv_ocl_native_powr`, and `exp(a) / exp(b)` becomes a
single `exp(a - b)` when the division may be reassociated (`arcp` or
`reassoc`). Ops these simplifications cannot rewrite are left as they are.

# Options
- `convert_arith::Bool=true`: Convert supported Arith ops (e.g. arith.divf) as well.
- `convert_to_ocl::Bool=true`: Convert Math ops without `afn` fastmath to precise OCL intrinsics.
"""
@kwdef struct ConvertMathToXeVM <: Pass
    convert_arith::Union{Nothing,Bool} = nothing
    convert_to_ocl::Union{Nothing,Bool} = nothing
end
argument(::ConvertMathToXeVM) = "convert-math-to-xevm"
export ConvertMathToXeVM
function options(pass::ConvertMathToXeVM)
    return ("convert-arith" => pass.convert_arith, "convert-to-ocl" => pass.convert_to_ocl)
end

"""
    ConvertMemRefToEmitC(; kwargs...)

`convert-memref-to-emitc`: Convert MemRef dialect to EmitC dialect

# Options
- `lower_to_cpp::Bool=false`: Target C++ (true) instead of C (false)
"""
@kwdef struct ConvertMemRefToEmitC <: Pass
    lower_to_cpp::Union{Nothing,Bool} = nothing
end
argument(::ConvertMemRefToEmitC) = "convert-memref-to-emitc"
export ConvertMemRefToEmitC
options(pass::ConvertMemRefToEmitC) = ("lower-to-cpp" => pass.lower_to_cpp,)

"""
    ConvertMemRefToSPIRVPass(; kwargs...)

`convert-memref-to-spirv`: Convert MemRef dialect to SPIR-V dialect

# Options
- `bool_num_bits::Cint=8`: The number of bits to store a boolean value
- `use_64bit_index::Bool=false`: Use 64-bit integers to convert index types
"""
@kwdef struct ConvertMemRefToSPIRVPass <: Pass
    bool_num_bits::Union{Nothing,Cint} = nothing
    use_64bit_index::Union{Nothing,Bool} = nothing
end
argument(::ConvertMemRefToSPIRVPass) = "convert-memref-to-spirv"
export ConvertMemRefToSPIRVPass
function options(pass::ConvertMemRefToSPIRVPass)
    return (
        "bool-num-bits" => pass.bool_num_bits, "use-64bit-index" => pass.use_64bit_index
    )
end

"""
    ConvertNVGPUToNVVMPass(; kwargs...)

`convert-nvgpu-to-nvvm`: Convert NVGPU dialect to NVVM dialect


This pass converts supported NVGPU ops to NVVM dialect intrinsics.
"""
@kwdef struct ConvertNVGPUToNVVMPass <: Pass end
argument(::ConvertNVGPUToNVVMPass) = "convert-nvgpu-to-nvvm"
export ConvertNVGPUToNVVMPass

"""
    ConvertNVVMToLLVMPass(; kwargs...)

`convert-nvvm-to-llvm`: Convert NVVM to PTX with Inline Assembly in LLVM dialect


This pass generates PTX instructions using inline assembly for NVVM
operations implements `BasicPtxBuilderInterface`.
"""
@kwdef struct ConvertNVVMToLLVMPass <: Pass end
argument(::ConvertNVVMToLLVMPass) = "convert-nvvm-to-llvm"
export ConvertNVVMToLLVMPass

"""
    ConvertOpenACCToSCFPass(; kwargs...)

`convert-openacc-to-scf`: Convert the OpenACC ops to OpenACC with SCF dialect
"""
@kwdef struct ConvertOpenACCToSCFPass <: Pass end
argument(::ConvertOpenACCToSCFPass) = "convert-openacc-to-scf"
export ConvertOpenACCToSCFPass

"""
    ConvertOpenMPToLLVMPass(; kwargs...)

`convert-openmp-to-llvm`: Convert the OpenMP ops to OpenMP ops with LLVM dialect
"""
@kwdef struct ConvertOpenMPToLLVMPass <: Pass end
argument(::ConvertOpenMPToLLVMPass) = "convert-openmp-to-llvm"
export ConvertOpenMPToLLVMPass

"""
    ConvertPDLToPDLInterpPass(; kwargs...)

`convert-pdl-to-pdl-interp`: Convert PDL ops to PDL interpreter ops
"""
@kwdef struct ConvertPDLToPDLInterpPass <: Pass end
argument(::ConvertPDLToPDLInterpPass) = "convert-pdl-to-pdl-interp"
export ConvertPDLToPDLInterpPass

"""
    ConvertParallelLoopToGpuPass(; kwargs...)

`convert-parallel-loops-to-gpu`: Convert mapped scf.parallel ops to gpu launch operations


Creates a pass that converts scf.parallel operations into a gpu.launch
operation. The mapping of loop dimensions to launch dimensions is derived
from mapping attributes. See ParallelToGpuLaunchLowering::matchAndRewrite
for a description of the used attributes.
"""
@kwdef struct ConvertParallelLoopToGpuPass <: Pass end
argument(::ConvertParallelLoopToGpuPass) = "convert-parallel-loops-to-gpu"
export ConvertParallelLoopToGpuPass

"""
    ConvertSCFToOpenMPPass(; kwargs...)

`convert-scf-to-openmp`: Convert SCF parallel loop to OpenMP parallel + workshare constructs.

# Options
- `num_threads::Cuint=0`: Number of threads to use
"""
@kwdef struct ConvertSCFToOpenMPPass <: Pass
    num_threads::Union{Nothing,Cuint} = nothing
end
argument(::ConvertSCFToOpenMPPass) = "convert-scf-to-openmp"
export ConvertSCFToOpenMPPass
options(pass::ConvertSCFToOpenMPPass) = ("num-threads" => pass.num_threads,)

"""
    ConvertSPIRVToLLVMPass(; kwargs...)

`convert-spirv-to-llvm`: Convert SPIR-V dialect to LLVM dialect


See https://mlir.llvm.org/docs/SPIRVToLLVMDialectConversion/
for more details.

# Options
- `client_api::Any=::mlir::spirv::ClientAPI::Unknown`: Derive StorageClass to address space mapping from the client API
- `allow_pattern_rollback::Bool=true`: Experimental performance flag to disallow pattern rollback
"""
@kwdef struct ConvertSPIRVToLLVMPass <: Pass
    client_api::Union{Nothing,Any} = nothing
    allow_pattern_rollback::Union{Nothing,Bool} = nothing
end
argument(::ConvertSPIRVToLLVMPass) = "convert-spirv-to-llvm"
export ConvertSPIRVToLLVMPass
function options(pass::ConvertSPIRVToLLVMPass)
    return (
        "client-api" => pass.client_api,
        "allow-pattern-rollback" => pass.allow_pattern_rollback,
    )
end

"""
    ConvertShapeConstraintsPass(; kwargs...)

`convert-shape-constraints`: Convert shape constraint operations to the standard dialect


This pass eliminates shape constraints from the program, converting them to
eager (side-effecting) error handling code.

This pass is separate from the regular convert-shape-to-standard, despite
converting between the same dialects, because converting shape constraints
can happen at a different part of the program than general shape
computation lowering.
"""
@kwdef struct ConvertShapeConstraintsPass <: Pass end
argument(::ConvertShapeConstraintsPass) = "convert-shape-constraints"
export ConvertShapeConstraintsPass

"""
    ConvertShapeToStandardPass(; kwargs...)

`convert-shape-to-std`: Convert operations from the shape dialect into the standard dialect
"""
@kwdef struct ConvertShapeToStandardPass <: Pass end
argument(::ConvertShapeToStandardPass) = "convert-shape-to-std"
export ConvertShapeToStandardPass

"""
    ConvertShardToMPIPass(; kwargs...)

`convert-shard-to-mpi`: Convert Shard dialect to MPI dialect.


This pass lowers communication operations from the Shard dialect to the MPI dialect.
If the module contains the DLTI attribute \"MPI:comm_world-rank\", its integer value is
used as the rank instead of calling MPI_Comm_rank. This enables optimizations such as
constant shape propagation and fusion, since shard and partition sizes can be
determined from the rank.
For some operations the conversion may require intermediate memref allocations.
For compatibility with the buffer deallocation pipeline, these allocations are only
deallocated when the lowered operations return buffers. When the operation was
defined in tensor-land, no explicit deallocation is performed. This means that the
deallocation must be handled by different means, e.g. by the deallocation pipeline.
"""
@kwdef struct ConvertShardToMPIPass <: Pass end
argument(::ConvertShardToMPIPass) = "convert-shard-to-mpi"
export ConvertShardToMPIPass

"""
    ConvertTensorToLinalgPass(; kwargs...)

`convert-tensor-to-linalg`: Convert some Tensor dialect ops to Linalg dialect
"""
@kwdef struct ConvertTensorToLinalgPass <: Pass end
argument(::ConvertTensorToLinalgPass) = "convert-tensor-to-linalg"
export ConvertTensorToLinalgPass

"""
    ConvertTensorToSPIRVPass(; kwargs...)

`convert-tensor-to-spirv`: Convert Tensor dialect to SPIR-V dialect

# Options
- `emulate_lt_32_bit_scalar_types::Bool=true`: Emulate narrower scalar types with 32-bit ones if not supported by the target
- `emulate_unsupported_float_types::Bool=true`: Emulate unsupported float types by representing them with integer types of same bit width
"""
@kwdef struct ConvertTensorToSPIRVPass <: Pass
    emulate_lt_32_bit_scalar_types::Union{Nothing,Bool} = nothing
    emulate_unsupported_float_types::Union{Nothing,Bool} = nothing
end
argument(::ConvertTensorToSPIRVPass) = "convert-tensor-to-spirv"
export ConvertTensorToSPIRVPass
function options(pass::ConvertTensorToSPIRVPass)
    return (
        "emulate-lt-32-bit-scalar-types" => pass.emulate_lt_32_bit_scalar_types,
        "emulate-unsupported-float-types" => pass.emulate_unsupported_float_types,
    )
end

"""
    ConvertToEmitC(; kwargs...)

`convert-to-emitc`: Convert to EmitC dialect via dialect interfaces


This is a generic pass to convert to the EmitC dialect, it uses the
`ConvertToEmitCPatternInterface` dialect interface to delegate to dialects
the injection of conversion patterns.

# Options
- `filter_dialects::Vector{String}`: Test conversion patterns of only the specified dialects
- `lower_to_cpp::Bool`: Target C++ (true) instead of C (false)
"""
@kwdef struct ConvertToEmitC <: Pass
    filter_dialects::Union{Nothing,Vector{String}} = nothing
    lower_to_cpp::Union{Nothing,Bool} = nothing
end
argument(::ConvertToEmitC) = "convert-to-emitc"
export ConvertToEmitC
function options(pass::ConvertToEmitC)
    return ("filter-dialects" => pass.filter_dialects, "lower-to-cpp" => pass.lower_to_cpp)
end

"""
    ConvertToLLVMPass(; kwargs...)

`convert-to-llvm`: Convert to LLVM via dialect interfaces found in the input IR


This is a generic pass to convert to LLVM, it uses the
`ConvertToLLVMPatternInterface` dialect interface to delegate to dialects
the injection of conversion patterns.

If `dynamic` is set to `true`, the pass will look for
`ConvertToLLVMAttrInterface` attributes and use them to further configure
the conversion process. This option also uses the `DataLayoutAnalysis`
analysis to configure the type converter. Enabling this option incurs in
extra overhead.

# Options
- `filter_dialects::Vector{String}`: Test conversion patterns of only the specified dialects
- `dynamic::Bool=false`: Use op conversion attributes to configure the conversion
- `allow_pattern_rollback::Bool=true`: Experimental performance flag to disallow pattern rollback
"""
@kwdef struct ConvertToLLVMPass <: Pass
    filter_dialects::Union{Nothing,Vector{String}} = nothing
    dynamic::Union{Nothing,Bool} = nothing
    allow_pattern_rollback::Union{Nothing,Bool} = nothing
end
argument(::ConvertToLLVMPass) = "convert-to-llvm"
export ConvertToLLVMPass
function options(pass::ConvertToLLVMPass)
    return (
        "filter-dialects" => pass.filter_dialects,
        "dynamic" => pass.dynamic,
        "allow-pattern-rollback" => pass.allow_pattern_rollback,
    )
end

"""
    ConvertVectorToAMX(; kwargs...)

`convert-vector-to-amx`: Lower the operations from the vector dialect into the X86 dialect AMX operations
"""
@kwdef struct ConvertVectorToAMX <: Pass end
argument(::ConvertVectorToAMX) = "convert-vector-to-amx"
export ConvertVectorToAMX

"""
    ConvertVectorToArmSMEPass(; kwargs...)

`convert-vector-to-arm-sme`: Lower the operations from the vector dialect into the ArmSME dialect


Pass that converts vector dialect operations into equivalent ArmSME dialect
operations.
"""
@kwdef struct ConvertVectorToArmSMEPass <: Pass end
argument(::ConvertVectorToArmSMEPass) = "convert-vector-to-arm-sme"
export ConvertVectorToArmSMEPass

"""
    ConvertVectorToGPUPass(; kwargs...)

`convert-vector-to-gpu`: Lower the operations from the vector dialect into the GPU dialect
"""
@kwdef struct ConvertVectorToGPUPass <: Pass end
argument(::ConvertVectorToGPUPass) = "convert-vector-to-gpu"
export ConvertVectorToGPUPass

"""
    ConvertVectorToLLVMPass(; kwargs...)

`convert-vector-to-llvm`: Lower the operations from the vector dialect into the LLVM dialect



Convert operations from the vector dialect into the LLVM IR dialect
operations. The lowering pass provides several options to control
the kinds of optimizations that are allowed. It also provides options
that enable the use of one or more architectural-specific dialects
(X86, ArmNeon, ArmSVE, etc.) in combination with the architectural-neutral
vector dialect lowering.

# Options
- `reassociate_fp_reductions::Bool=false`: Allows llvm to reassociate floating-point reductions for speed
- `force_32bit_vector_indices::Bool=true`: Allows compiler to assume vector indices fit in 32-bit if that yields faster code
- `use_vector_alignment::Bool=false`: Use the preferred alignment of a vector type in load/store operations instead of the alignment of the element type of the memref. This flag is intended for use with hardware which requiresvector alignment, or in application contexts where it is known all vector access are naturally aligned. If operations have an alignment attribute set, the alignment attribute takes priority over this option 
- `enable_gep_inbounds_nuw::Bool=false`: Emit inbounds|nuw flags on GEPs generated by vector.load/store lowering. Assumes 0 <= idx < dim_size and non-negative strides for all dimensions. Setting this when those conditions do not hold is undefined behavior under the LLVM lowering.
- `enable_arm_neon::Bool=false`: Enables the use of ArmNeon dialect while lowering the vector dialect.
- `enable_arm_sve::Bool=false`: Enables the use of ArmSVE dialect while lowering the vector dialect.
- `enable_arm_i8mm::Bool=false`: Enables the use of Arm FEAT_I8MM instructions while lowering the vector dialect.
- `enable_arm_bf16::Bool=false`: Enables the use of Arm FEAT_BF16 instructions while lowering the vector dialect.
- `enable_x86::Bool=false`: Enables the use of X86 dialect while lowering the vector dialect.
- `vector_contract_lowering::Any=vector::VectorContractLowering::Dot`: control the lowering of `vector.contract` operations.
- `vector_transpose_lowering::Any=vector::VectorTransposeLowering::EltWise`: control the lowering of `vector.transpose` operations.
"""
@kwdef struct ConvertVectorToLLVMPass <: Pass
    reassociate_fp_reductions::Union{Nothing,Bool} = nothing
    force_32bit_vector_indices::Union{Nothing,Bool} = nothing
    use_vector_alignment::Union{Nothing,Bool} = nothing
    enable_gep_inbounds_nuw::Union{Nothing,Bool} = nothing
    enable_arm_neon::Union{Nothing,Bool} = nothing
    enable_arm_sve::Union{Nothing,Bool} = nothing
    enable_arm_i8mm::Union{Nothing,Bool} = nothing
    enable_arm_bf16::Union{Nothing,Bool} = nothing
    enable_x86::Union{Nothing,Bool} = nothing
    vector_contract_lowering::Union{Nothing,Any} = nothing
    vector_transpose_lowering::Union{Nothing,Any} = nothing
end
argument(::ConvertVectorToLLVMPass) = "convert-vector-to-llvm"
export ConvertVectorToLLVMPass
function options(pass::ConvertVectorToLLVMPass)
    return (
        "reassociate-fp-reductions" => pass.reassociate_fp_reductions,
        "force-32bit-vector-indices" => pass.force_32bit_vector_indices,
        "use-vector-alignment" => pass.use_vector_alignment,
        "enable-gep-inbounds-nuw" => pass.enable_gep_inbounds_nuw,
        "enable-arm-neon" => pass.enable_arm_neon,
        "enable-arm-sve" => pass.enable_arm_sve,
        "enable-arm-i8mm" => pass.enable_arm_i8mm,
        "enable-arm-bf16" => pass.enable_arm_bf16,
        "enable-x86" => pass.enable_x86,
        "vector-contract-lowering" => pass.vector_contract_lowering,
        "vector-transpose-lowering" => pass.vector_transpose_lowering,
    )
end

"""
    ConvertVectorToNVGPUPass(; kwargs...)

`convert-vector-to-nvgpu`: Lower the operations from the vector dialect into the NVGPU dialect
"""
@kwdef struct ConvertVectorToNVGPUPass <: Pass end
argument(::ConvertVectorToNVGPUPass) = "convert-vector-to-nvgpu"
export ConvertVectorToNVGPUPass

"""
    ConvertVectorToSCF(; kwargs...)

`convert-vector-to-scf`: Lower the operations from the vector dialect into the SCF dialect

# Options
- `full_unroll::Bool=false`: Perform full unrolling when converting vector transfers to SCF
- `target_rank::Cuint=1`: Target vector rank to which transfer ops should be lowered
- `lower_tensors::Bool=false`: Lower transfer ops that operate on tensors
- `lower_scalable::Bool=false`: Add scalable vector specific lowerings (that introduce loops)
"""
@kwdef struct ConvertVectorToSCF <: Pass
    full_unroll::Union{Nothing,Bool} = nothing
    target_rank::Union{Nothing,Cuint} = nothing
    lower_tensors::Union{Nothing,Bool} = nothing
    lower_scalable::Union{Nothing,Bool} = nothing
end
argument(::ConvertVectorToSCF) = "convert-vector-to-scf"
export ConvertVectorToSCF
function options(pass::ConvertVectorToSCF)
    return (
        "full-unroll" => pass.full_unroll,
        "target-rank" => pass.target_rank,
        "lower-tensors" => pass.lower_tensors,
        "lower-scalable" => pass.lower_scalable,
    )
end

"""
    ConvertVectorToSPIRVPass(; kwargs...)

`convert-vector-to-spirv`: Convert Vector dialect to SPIR-V dialect
"""
@kwdef struct ConvertVectorToSPIRVPass <: Pass end
argument(::ConvertVectorToSPIRVPass) = "convert-vector-to-spirv"
export ConvertVectorToSPIRVPass

"""
    ConvertVectorToXeGPU(; kwargs...)

`convert-vector-to-xegpu`: Lower the operations from the vector dialect into the XeGPU dialect
"""
@kwdef struct ConvertVectorToXeGPU <: Pass end
argument(::ConvertVectorToXeGPU) = "convert-vector-to-xegpu"
export ConvertVectorToXeGPU

"""
    ConvertXeGPUToXeVMPass(; kwargs...)

`convert-xegpu-to-xevm`: Convert XeGPU to XeVM dialect

# Options
- `use_64bit_index::Bool=true`: Use 64-bit integers to convert index types
"""
@kwdef struct ConvertXeGPUToXeVMPass <: Pass
    use_64bit_index::Union{Nothing,Bool} = nothing
end
argument(::ConvertXeGPUToXeVMPass) = "convert-xegpu-to-xevm"
export ConvertXeGPUToXeVMPass
options(pass::ConvertXeGPUToXeVMPass) = ("use-64bit-index" => pass.use_64bit_index,)

"""
    ConvertXeVMToLLVMPass(; kwargs...)

`convert-xevm-to-llvm`: Convert XeVM to LLVM dialect
"""
@kwdef struct ConvertXeVMToLLVMPass <: Pass end
argument(::ConvertXeVMToLLVMPass) = "convert-xevm-to-llvm"
export ConvertXeVMToLLVMPass

"""
    FinalizeMemRefToLLVMConversionPass(; kwargs...)

`finalize-memref-to-llvm`: Finalize MemRef dialect to LLVM dialect conversion


Finalize the conversion of the operations from the MemRef
dialect to the LLVM dialect.
This conversion will not convert some complex MemRef
operations. Make sure to run `expand-strided-metadata`
beforehand for these.

# Options
- `use_aligned_alloc::Bool=false`: Use aligned_alloc in place of malloc for heap allocations
- `index_bitwidth::Cuint=0`: Bitwidth of the index type, 0 to use size of machine word
- `use_generic_functions::Bool=false`: Use generic allocation and deallocation functions instead of the classic 'malloc', 'aligned_alloc' and 'free' functions
"""
@kwdef struct FinalizeMemRefToLLVMConversionPass <: Pass
    use_aligned_alloc::Union{Nothing,Bool} = nothing
    index_bitwidth::Union{Nothing,Cuint} = nothing
    use_generic_functions::Union{Nothing,Bool} = nothing
end
argument(::FinalizeMemRefToLLVMConversionPass) = "finalize-memref-to-llvm"
export FinalizeMemRefToLLVMConversionPass
function options(pass::FinalizeMemRefToLLVMConversionPass)
    return (
        "use-aligned-alloc" => pass.use_aligned_alloc,
        "index-bitwidth" => pass.index_bitwidth,
        "use-generic-functions" => pass.use_generic_functions,
    )
end

"""
    GpuToLLVMConversionPass(; kwargs...)

`gpu-to-llvm`: Convert GPU dialect to LLVM dialect with GPU runtime calls


Creates a pass to convert a GPU operations into a sequence of GPU runtime
calls.

This pass does not generate code to call GPU runtime APIs directly but
instead uses a small wrapper library that exports a stable and conveniently
typed ABI on top of GPU runtimes such as CUDA or ROCm (HIP).

# Options
- `use_bare_pointers_for_host::Bool=false`: Use bare pointers to pass memref arguments to host functions. All memrefs must have static shape.
- `use_bare_pointers_for_kernels::Bool=false`: Use bare pointers to pass memref arguments to kernels. The kernel must use the same setting for this option.
- `intersperse_sizes_for_kernels::Bool=false`: Inserts a size_t argument following each memref argument, containing the static size in bytes of the buffer. Incompatible arguments are rejected. This is intended for use by the Vulkan runtime with the kernel bare pointer calling convention, to enable dynamic binding of buffers as arguments without static type info.
"""
@kwdef struct GpuToLLVMConversionPass <: Pass
    use_bare_pointers_for_host::Union{Nothing,Bool} = nothing
    use_bare_pointers_for_kernels::Union{Nothing,Bool} = nothing
    intersperse_sizes_for_kernels::Union{Nothing,Bool} = nothing
end
argument(::GpuToLLVMConversionPass) = "gpu-to-llvm"
export GpuToLLVMConversionPass
function options(pass::GpuToLLVMConversionPass)
    return (
        "use-bare-pointers-for-host" => pass.use_bare_pointers_for_host,
        "use-bare-pointers-for-kernels" => pass.use_bare_pointers_for_kernels,
        "intersperse-sizes-for-kernels" => pass.intersperse_sizes_for_kernels,
    )
end

"""
    LiftControlFlowToSCFPass(; kwargs...)

`lift-cf-to-scf`: Lift ControlFlow dialect to SCF dialect


Lifts ControlFlow operations to SCF dialect operations.

This pass is prefixed with \"lift\" instead of \"convert\" as it is not always
guaranteed to replace all ControlFlow ops.
If a region contains only a single kind of return-like operation, all
ControlFlow operations will be replaced successfully.
Otherwise a single ControlFlow switch branching to one block per return-like
operation kind remains.

This pass may need to create `ub.unreachable` terminators in case of
statically known infinite loops.
"""
@kwdef struct LiftControlFlowToSCFPass <: Pass end
argument(::LiftControlFlowToSCFPass) = "lift-cf-to-scf"
export LiftControlFlowToSCFPass

"""
    LowerAffinePass(; kwargs...)

`lower-affine`: Lower Affine operations to a combination of Arith and SCF operations



Convert operations from the affine dialect into operations from the SCF and
standard dialects.

`affine.for` operations are converted to `scf.for` operations that are free
of certain structural restrictions (on their bounds and step). `affine.if`
is similarly converted to the `scf.if` operation. `affine.apply` operations
are converted into sequences of primitive arithmetic operations from the
arith dialect that have the same effect, using operands of the `index`
type. Consequently, named maps and sets thare are no longer in use may be
removed from the module.

For example, `%r = affine.apply affine_map<(d0, d1)[s0] -> (d0 + 2*d1 +
s0)>(%d0, %d1)[%s0]`
can be converted into:

```mlir
%d0 = <...>
%d1 = <...>
%s0 = <...>
%0 = arith.constant 2 : index
%1 = arith.muli %0, %d1
%2 = arith.addi %d0, %1
%r = arith.addi %2, %s0
```

#### Input invariant

-   no `Tensor` types;

These restrictions may be lifted in the future.

#### Output IR

Functions with `affine.for` and `affine.if` operations eliminated. These
functions may contain operations from the Standard dialect in addition to
those already present before the pass.

#### Invariants

-   Functions without a body are not modified.
-   The semantics of the other functions is preserved.
-   Individual operations other than those mentioned above are not modified
    if they do not depend on the loop iterator value or on the result of
    `affine.apply`.
"""
@kwdef struct LowerAffinePass <: Pass end
argument(::LowerAffinePass) = "lower-affine"
export LowerAffinePass

"""
    LowerHostCodeToLLVMPass(; kwargs...)

`lower-host-to-llvm`: Lowers the host module code and `gpu.launch_func` to LLVM


Creates a pass to emulate `gpu.launch_func` call in LLVM dialect and lower
the host module code to LLVM.

This transformation creates a sequence of global variables that are later
linked to the variables in the kernel module, and a series of copies to/from
them to emulate the memory transfer from the host or to the device sides. It
also converts the remaining Arithmetic, Func, and MemRef dialects into LLVM
dialect, emitting C wrappers.
"""
@kwdef struct LowerHostCodeToLLVMPass <: Pass end
argument(::LowerHostCodeToLLVMPass) = "lower-host-to-llvm"
export LowerHostCodeToLLVMPass

"""
    MapMemRefStorageClass(; kwargs...)

`map-memref-spirv-storage-class`: Map numeric MemRef memory spaces to SPIR-V storage classes

# Options
- `client_api::String="vulkan"`: The client API to use for populating mappings
"""
@kwdef struct MapMemRefStorageClass <: Pass
    client_api::Union{Nothing,String} = nothing
end
argument(::MapMemRefStorageClass) = "map-memref-spirv-storage-class"
export MapMemRefStorageClass
options(pass::MapMemRefStorageClass) = ("client-api" => pass.client_api,)

"""
    MathToAPFloatConversionPass(; kwargs...)

`convert-math-to-apfloat`: Convert Math ops to APFloat runtime library calls


This pass converts supported Math ops to APFloat-based runtime library
calls (APFloatWrappers.cpp). APFloat is a software implementation of
floating-point mathmetic operations.
"""
@kwdef struct MathToAPFloatConversionPass <: Pass end
argument(::MathToAPFloatConversionPass) = "convert-math-to-apfloat"
export MathToAPFloatConversionPass

"""
    RaiseSCFToAffinePass(; kwargs...)

`raise-scf-to-affine`: Raise SCF operations to affine operations (best effort)


Raising to the affine dialect enables affine analyses and transforms such
as loop tiling, unrolling, vectorization, and dependence analysis.
Currently only `scf.for` is handled; loops that cannot be raised are left
unchanged.

A `scf.for` is raised when its lower and upper bounds are valid affine
dimensions (or an `affine.max` / `affine.min` respectively) and its step
is a valid affine symbol. Two cases are handled:

  - Constant step: raised directly, preserving the step and any
    `affine.min` / `affine.max` bounds as the loop\'s bounds.
  - Dynamic (symbolic) step: the loop is normalized to unit step and the
    original induction variable is reconstructed in the body. An
    `affine.min` upper bound is supported here; an `affine.max` lower bound
    is not, as it cannot be raised soundly without a constant step.

Bounds and step of non-`index` type are cast to `index` first if the source
type allows lossless conversion (otherwise we do not touch the loop). In any
case we preserve semantics.

This pass does not modify memory accesses; use `--affine-raise-from-memref`
to convert `memref.load` / `memref.store`.
"""
@kwdef struct RaiseSCFToAffinePass <: Pass end
argument(::RaiseSCFToAffinePass) = "raise-scf-to-affine"
export RaiseSCFToAffinePass

"""
    RaiseWasmMLIR(; kwargs...)

`raise-wasm-mlir`: Convert Wasm dialect to a group of dialect as a bridge to LLVM MLIR conversion
"""
@kwdef struct RaiseWasmMLIR <: Pass end
argument(::RaiseWasmMLIR) = "raise-wasm-mlir"
export RaiseWasmMLIR

"""
    ReconcileUnrealizedCastsPass(; kwargs...)

`reconcile-unrealized-casts`: Simplify and eliminate unrealized conversion casts


Eliminate `unrealized_conversion_cast` operations, commonly introduced by
partial dialect conversions, that transitively convert a value to another
value of the same type, that is:

```
%0 = \"producer.op\"() : () -> !type.A
%1 = unrealized_conversion_cast %0 : !type.A to !type.B
%2 = unrealized_conversion_cast %1 : !type.B to !type.C
%3 = unrealized_conversion_cast %2 : !type.C to !type.A
\"consumer.op\"(%3) : (!type.A) -> ()
```

Such situations appear when the consumer operation is converted by one pass
and the producer operation is converted by another pass, each of which
produces an unrealized cast. This pass can be used to clean up the IR.
"""
@kwdef struct ReconcileUnrealizedCastsPass <: Pass end
argument(::ReconcileUnrealizedCastsPass) = "reconcile-unrealized-casts"
export ReconcileUnrealizedCastsPass

"""
    SCFToControlFlowPass(; kwargs...)

`convert-scf-to-cf`: Convert SCF dialect to ControlFlow dialect, replacing structured control flow with a CFG

# Options
- `allow_pattern_rollback::Bool=true`: Experimental performance flag to disallow pattern rollback
"""
@kwdef struct SCFToControlFlowPass <: Pass
    allow_pattern_rollback::Union{Nothing,Bool} = nothing
end
argument(::SCFToControlFlowPass) = "convert-scf-to-cf"
export SCFToControlFlowPass
function options(pass::SCFToControlFlowPass)
    return ("allow-pattern-rollback" => pass.allow_pattern_rollback,)
end

"""
    SCFToEmitC(; kwargs...)

`convert-scf-to-emitc`: Convert SCF dialect to EmitC dialect, maintaining structured control flow
"""
@kwdef struct SCFToEmitC <: Pass end
argument(::SCFToEmitC) = "convert-scf-to-emitc"
export SCFToEmitC

"""
    SCFToSPIRV(; kwargs...)

`convert-scf-to-spirv`: Convert SCF dialect to SPIR-V dialect.


Converts SCF ops into SPIR-V structured control flow ops.
SPIR-V structured control flow ops do not support yielding values.
So for SCF ops yielding values, SPIR-V variables are created for
holding the values and load/store operations are emitted for updating
them.
"""
@kwdef struct SCFToSPIRV <: Pass end
argument(::SCFToSPIRV) = "convert-scf-to-spirv"
export SCFToSPIRV

"""
    SetLLVMModuleDataLayoutPass(; kwargs...)

`set-llvm-module-datalayout`: Attach a datalayout string as a module attribute


Verify that the dataLayout string is a valid LLVM datalayout string and
attach it as an attribute `LLVMDialect::getDataLayoutAttrName()` to the
module, overriding the existing one.

# Options
- `data_layout::String=""`: String description (LLVM format) of the data layout that is expected on the produced module
"""
@kwdef struct SetLLVMModuleDataLayoutPass <: Pass
    data_layout::Union{Nothing,String} = nothing
end
argument(::SetLLVMModuleDataLayoutPass) = "set-llvm-module-datalayout"
export SetLLVMModuleDataLayoutPass
options(pass::SetLLVMModuleDataLayoutPass) = ("data-layout" => pass.data_layout,)

"""
    TosaToArithPass(; kwargs...)

`tosa-to-arith`: Lower TOSA to the Arith dialect


Pass that converts TOSA operations to the equivalent operations using the
operations in the Arith dialect. The ApplyScale operator is optionally
included as it is often preserved until the final invocation.

# Options
- `include_apply_rescale::Bool=false`: Whether to include the lowering for tosa.apply_rescale to arith
- `use_32_bit::Bool=false`: Whether to prioritze lowering to 32-bit operations
"""
@kwdef struct TosaToArithPass <: Pass
    include_apply_rescale::Union{Nothing,Bool} = nothing
    use_32_bit::Union{Nothing,Bool} = nothing
end
argument(::TosaToArithPass) = "tosa-to-arith"
export TosaToArithPass
function options(pass::TosaToArithPass)
    return (
        "include-apply-rescale" => pass.include_apply_rescale,
        "use-32-bit" => pass.use_32_bit,
    )
end

"""
    TosaToLinalg(; kwargs...)

`tosa-to-linalg`: Lower TOSA to LinAlg on tensors


Pass that converts TOSA operations to the equivalent operations using the
tensor operations in LinAlg.

# Options
- `disable_tosa_decompositions::Bool=false`: Disable tosa decompositions pass
- `aggressive_reduce_constant::Bool=false`: Always perform the reduce constant optimization
- `allow_non_finites::Bool=true`: When enabled, float min/max reductions are seeded with the infinite identity mandated by the TOSA specification. When disabled, the largest finite value is used instead. This controls only compiler-generated identity values; NaN results required by nan_mode are unaffected. Does not affect IGNORE-mode NaN seeds.
"""
@kwdef struct TosaToLinalg <: Pass
    disable_tosa_decompositions::Union{Nothing,Bool} = nothing
    aggressive_reduce_constant::Union{Nothing,Bool} = nothing
    allow_non_finites::Union{Nothing,Bool} = nothing
end
argument(::TosaToLinalg) = "tosa-to-linalg"
export TosaToLinalg
function options(pass::TosaToLinalg)
    return (
        "disable-tosa-decompositions" => pass.disable_tosa_decompositions,
        "aggressive-reduce-constant" => pass.aggressive_reduce_constant,
        "allow-non-finites" => pass.allow_non_finites,
    )
end

"""
    TosaToLinalgNamed(; kwargs...)

`tosa-to-linalg-named`: Lower TOSA to LinAlg named operations


Pass that converts TOSA operations to the equivalent operations using the
Linalg named operations.

# Options
- `prefer_conv2d_kernel_layout_hwcf::Bool=false`: Prefer generating linalg.conv_2d_nhwc_hwcf over linalg.conv_2d_nhwc_fhwc
- `allow_non_finites::Bool=true`: When enabled, float max pooling is seeded with the infinite identity mandated by the TOSA specification. When disabled, the largest finite value is used instead. This controls only compiler-generated identity values; NaN results required by nan_mode are unaffected.
"""
@kwdef struct TosaToLinalgNamed <: Pass
    prefer_conv2d_kernel_layout_hwcf::Union{Nothing,Bool} = nothing
    allow_non_finites::Union{Nothing,Bool} = nothing
end
argument(::TosaToLinalgNamed) = "tosa-to-linalg-named"
export TosaToLinalgNamed
function options(pass::TosaToLinalgNamed)
    return (
        "prefer-conv2d-kernel-layout-hwcf" => pass.prefer_conv2d_kernel_layout_hwcf,
        "allow-non-finites" => pass.allow_non_finites,
    )
end

"""
    TosaToMLProgram(; kwargs...)

`tosa-to-mlprogram`: Lower TOSA to the MLProgram dialect


Pass that converts TOSA\'s variable operator operations to the equivalent
MLProgram operations.
"""
@kwdef struct TosaToMLProgram <: Pass end
argument(::TosaToMLProgram) = "tosa-to-mlprogram"
export TosaToMLProgram

"""
    TosaToSCFPass(; kwargs...)

`tosa-to-scf`: Lower TOSA to the SCF dialect


Pass that converts TOSA\'s control flow operations to the equivalent SCF
operations.
"""
@kwdef struct TosaToSCFPass <: Pass end
argument(::TosaToSCFPass) = "tosa-to-scf"
export TosaToSCFPass

"""
    TosaToSPIRVTosa(; kwargs...)

`tosa-to-spirv-tosa`: Lower TOSA IR to SPIR-V Graph/TOSA operations


Converts TOSA programs to the SPIR-V Graph/TOSA representation by
wrapping converted functions in `spirv.module` and `spirv.ARM.Graph`,
lowering supported TOSA ops to `spirv.Tosa.*`, and rewriting TOSA tensor
and shape types to the corresponding SPIR-V ARM tensor types.

# Options
- `custom_op_domain_to_opcode::Vector{Any}`: Map TOSA custom op domains to spirv.ExperimentalML.Call opcodes. Entries use <domain>:<opcode>. The option can be specified multiple times; if a domain appears more than once, the last mapping wins.
"""
@kwdef struct TosaToSPIRVTosa <: Pass
    custom_op_domain_to_opcode::Union{Nothing,Vector{Any}} = nothing
end
argument(::TosaToSPIRVTosa) = "tosa-to-spirv-tosa"
export TosaToSPIRVTosa
function options(pass::TosaToSPIRVTosa)
    return ("custom-op-domain-to-opcode" => pass.custom_op_domain_to_opcode,)
end

"""
    TosaToSPIRVTosaMarkGraphConstants(; kwargs...)

`tosa-to-spirv-tosa-mark-graph-constants`: Mark large TOSA constants as SPIR-V Graph constants


Marks large `tosa.const` and `tosa.const_shape` operations so the
TOSA-to-SPIR-V Graph/TOSA conversion lowers them to
`spirv.ARM.GraphConstant` instead of inlining them as `spirv.Constant`.
"""
@kwdef struct TosaToSPIRVTosaMarkGraphConstants <: Pass end
argument(::TosaToSPIRVTosaMarkGraphConstants) = "tosa-to-spirv-tosa-mark-graph-constants"
export TosaToSPIRVTosaMarkGraphConstants

"""
    TosaToTensorPass(; kwargs...)

`tosa-to-tensor`: Lower TOSA to the Tensor dialect


Pass that converts TOSA operations to the equivalent operations using the
operations in the Tensor dialect.
"""
@kwdef struct TosaToTensorPass <: Pass end
argument(::TosaToTensorPass) = "tosa-to-tensor"
export TosaToTensorPass

"""
    UBToLLVMConversionPass(; kwargs...)

`convert-ub-to-llvm`: Convert UB dialect to LLVM dialect


This pass converts supported UB ops to LLVM dialect instructions.

# Options
- `index_bitwidth::Cuint=0`: Bitwidth of the index type, 0 to use size of machine word
"""
@kwdef struct UBToLLVMConversionPass <: Pass
    index_bitwidth::Union{Nothing,Cuint} = nothing
end
argument(::UBToLLVMConversionPass) = "convert-ub-to-llvm"
export UBToLLVMConversionPass
options(pass::UBToLLVMConversionPass) = ("index-bitwidth" => pass.index_bitwidth,)

"""
    UBToSPIRVConversionPass(; kwargs...)

`convert-ub-to-spirv`: Convert UB dialect to SPIR-V dialect


This pass converts supported UB ops to SPIR-V dialect ops.
"""
@kwdef struct UBToSPIRVConversionPass <: Pass end
argument(::UBToSPIRVConversionPass) = "convert-ub-to-spirv"
export UBToSPIRVConversionPass
