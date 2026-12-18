module Compiler

using Reactant_jll
using LinearAlgebra: BlasInt
import p7zip_jll: p7zip

import ..Reactant:
    Reactant,
    MLIR,
    XLA,
    Sharding,
    TracedRArray,
    TracedRNumber,
    RArray,
    OrderedIdDict,
    make_tracer,
    TracedToConcrete,
    append_path,
    TracedType,
    MPI_REQUEST_WIDTH
import Reactant: OptimizeCommunicationOptions, ShardyPropagationOptions, CompileOptions
using JSON: JSON
using ..Reactant.TracedUtils: get_mlir_data, get_paths
using Reactant_jll: Reactant_jll

include("Macros.jl")
include("CompilationError.jl")
include("OptimizationPasses.jl")
include("Codegen.jl")
include("Thunk.jl")
include("PoseidonReference.jl")

const DEBUG_PRINT_CODEGEN = Ref(false)

const __module_gc_vector = Dict{MLIR.IR.Module,Vector{Union{TracedRArray,TracedRNumber}}}()

function guard_from_gc_for_module(mod::MLIR.IR.Module, x)
    if !haskey(__module_gc_vector, mod)
        __module_gc_vector[mod] = Union{TracedRArray,TracedRNumber}[x]
    else
        push!(__module_gc_vector[mod], x)
    end
    @assert __module_gc_vector[mod][end] === x
    return nothing
end

function release_guard_from_gc_for_module(mod::MLIR.IR.Module)
    delete!(__module_gc_vector, mod)
    return nothing
end

function compile_mlir(
    ctx,
    f,
    args;
    client=nothing,
    drop_unsupported_attributes=false,
    try_zip_on_failure::Bool=true,
    kwargs...,
)
    client = client !== nothing ? client : XLA.default_backend()

    MLIR.IR.activate(ctx)
    try
        mod = MLIR.IR.Module(MLIR.IR.Location())

        compile_options, kwargs_inner = __get_compile_options_and_kwargs(; kwargs...)

        # Wrap compile_mlir! to catch pass pipeline failures
        mlir_fn_res = try
            compile_mlir!(
                mod,
                f,
                args,
                compile_options;
                runtime=XLA.runtime(client),
                client,
                kwargs_inner...,
            )
        catch e
            # Check if this is a pass pipeline failure
            error_msg = string(e)
            if contains(error_msg, "failed to run pass manager")
                # Prevent infinite recursion
                if !try_zip_on_failure
                    rethrow(
                        ErrorException(
                            "Compilation failed and we were unable to create a debug zip \
                            file.\nPlease report this issue at: \
                            https://github.com/EnzymeAD/Reactant.jl/issues\n\
                            Original error: $(error_msg)",
                        ),
                    )
                end

                # Create a debug zip file with the unoptimized IR
                zip_path = create_pass_failure_zip(f, args)
                if zip_path !== nothing
                    rethrow(
                        ErrorException(
                            "Compilation failed during pass pipeline execution.\n\
                            A debug zip file has been created at: $(zip_path)\n\
                            Please upload this file when reporting the issue at: \
                            https://github.com/EnzymeAD/Reactant.jl/issues\n\
                            Original error: $(error_msg)"
                        ),
                    )
                end
            end
            rethrow()
        end

        # Attach a name, and partitioning attributes to the module
        __add_mhlo_attributes_and_name!(
            mod, f; mlir_fn_res.num_partitions, mlir_fn_res.num_replicas
        )

        if drop_unsupported_attributes
            # Drop some of our attributes
            run_pass_pipeline!(
                mod, "drop-unsupported-attributes", "drop_enzymexla_attributes"
            )
        end

        return mod, mlir_fn_res
    finally
        MLIR.IR.deactivate(ctx)
    end

    return results
end

const PartitionKA = Ref{Bool}(true)

# Kernels are registered with the CUDA runtime, which expects a fat binary.
const cubinFormat = Ref{String}("fatbin")
const cuOptLevel = Ref{Int}(2)

# Whatever the relevant highest version from our LLVM is within NVPTX.td
# Or more specifically looking at clang/lib/Driver/ToolChains/Cuda.cpp:682
#  We see relevant ptx version is CUDA 13.2 -> 92
#                                      13.0 -> 90
#                                      12.9 -> 88
#                                      12.6 -> 85
#                                      12.2 -> 82
#                                      11.8 -> 78
function cubinFeatures()
    fallback = "+ptx80"
    ver = MLIR.API.ReactantCudaDriverGetVersion()
    # No cuda available
    if ver == 0
        return fallback
    end
    ver2 = MLIR.API.ReactantHermeticCudaGetVersion()
    ver = min(ver, ver2)
    major, ver = divrem(ver, 1000)
    minor, _ = divrem(ver, 10)
    cuver_map = Dict([
        # For CUDA 13+, you have to go through the documentation of each minor version
        # (https://developer.nvidia.com/cuda-toolkit-archive) and look at the PTX ISA page.
        (132, 92),
        (131, 91),
        (130, 90),
        # From https://github.com/llvm/llvm-project/blob/7d7cd745af221c8690ea6deb2dfbf232658158cd/clang/lib/Driver/ToolChains/Cuda.cpp#L682
        (129, 88),
        (128, 87),
        (126, 85),
        (125, 85),
        (124, 84),
        (123, 83),
        (122, 82),
        (121, 81),
        (120, 80),
        (118, 78),
        (117, 77),
        (116, 76),
        (115, 75),
        (114, 74),
        (113, 73),
        (112, 72),
        (111, 71),
        (110, 70),
        (102, 65),
        (101, 64),
        (100, 63),
        (92, 61),
        (91, 61),
        (90, 60),
    ])
    mver = major * 10 + minor
    if !in(mver, keys(cuver_map))
        return fallback
    end
    ptx = cuver_map[mver]
    return "+ptx$ptx"
end

function activate_raising!(is_raising::Bool)
    stack = get!(task_local_storage(), :reactant_is_raising) do
        return Bool[]
    end::Vector{Bool}
    push!(stack, is_raising)
    return nothing
end

function deactivate_raising!(is_raising::Bool)
    key = :reactant_is_raising
    is_raising === last(task_local_storage(key)::Vector{Bool}) ||
        error("Deactivating wrong Reactant raising context")
    return pop!(task_local_storage(key)::Vector{Bool})
end

function raising(; throw_error::Bool=true)
    key = :reactant_is_raising
    if !(
        haskey(task_local_storage(), key) &&
        !Base.isempty(task_local_storage(key)::Vector{Bool})
    )
        throw_error && error("No Reactant raising context")
    end
    return last(task_local_storage(key)::Vector{Bool})
end

function raising!(f, is_raising::Bool)
    activate_raising!(is_raising)
    try
        return f()
    finally
        deactivate_raising!(is_raising)
    end
end

# Whether kernels are traced for the `:kernelad` pipeline. Their bodies then go through the
# same affine conversion as when raising, so they must be compiled the same way.
function activate_kernelad!(is_kernelad::Bool)
    stack = get!(task_local_storage(), :reactant_is_kernelad) do
        Bool[]
    end::Vector{Bool}
    push!(stack, is_kernelad)
    return nothing
end

function deactivate_kernelad!(is_kernelad::Bool)
    key = :reactant_is_kernelad
    is_kernelad === last(task_local_storage(key)::Vector{Bool}) ||
        error("Deactivating wrong Reactant kernelad context")
    return pop!(task_local_storage(key)::Vector{Bool})
end

function kernelad()
    key = :reactant_is_kernelad
    haskey(task_local_storage(), key) || return false
    stack = task_local_storage(key)::Vector{Bool}
    return !Base.isempty(stack) && last(stack)
end

# The pass pipeline is independent of the model's Julia function and argument types.
Base.@nospecializeinfer function compile_mlir!(
    mod,
    @nospecialize(f),
    @nospecialize(args),
    compile_options::CompileOptions,
    debugcache=default_debugcache(),
    callcache=default_callcache(),
    sdycache=default_sdycache(),
    sdygroupidcache=default_sdygroupidcache();
    fn_kwargs=(),
    runtime::Union{Val{:PJRT},Val{:IFRT}},
    legalize_stablehlo_to_mhlo::Bool=false,
    client=nothing,
    backend=nothing,
    kwargs...,
)
    @assert MLIR.IR.current_context() == MLIR.IR.context(mod)
    client = @something(client, XLA.default_backend())
    backend = @something(backend, XLA.platform_name(client))::String
    @assert backend ∉ ("gpu", "GPU")

    @assert compile_options.optimization_passes !== :kernelad ||
        backend in ("cuda", "rocm", "cpu") "kernelad only supports the cuda, rocm and cpu backends right now"

    # Explicitly don't use with_block to avoid creating a closure, which creates
    # both compile-time and relocatability issues

    MLIR.IR.activate(mod)
    MLIR.IR.activate(MLIR.IR.body(mod))
    activate_callcache!(callcache)
    activate_debugcache!(debugcache)
    activate_sdycache!(sdycache)
    activate_sdygroupidcache!(sdygroupidcache)

    # Save in the TLS whether we are raising.  We identify that condition by
    # checking whether the user set an explicit list of passes, or chose
    # `raise=true` to use the default passes.
    raise = compile_options.raise
    if (backend == "tpu" || backend == "neuron" || backend == "trainium") && raise isa Bool
        raise = true
    end
    is_raising = raise isa String || raise
    activate_raising!(is_raising)
    is_kernelad = compile_options.optimization_passes === :kernelad
    activate_kernelad!(is_kernelad)

    fnname = string(f)
    mlir_fn_res = try
        Reactant.Profiler.@annotate "trace $fnname" begin
            Reactant.TracedUtils.make_mlir_fn(
                f,
                args,
                fn_kwargs,
                fnname,
                true;
                runtime,
                compile_options.optimize_then_pad,
                kwargs...,
            )
        end
    finally
        deactivate_kernelad!(is_kernelad)
        deactivate_raising!(is_raising)
        deactivate_sdycache!(sdycache)
        deactivate_sdygroupidcache!(sdygroupidcache)
        deactivate_callcache!(callcache)
        deactivate_debugcache!(debugcache)
        MLIR.IR.deactivate(MLIR.IR.body(mod))
        clear_llvm_compiler_cache!(mod)
        release_guard_from_gc_for_module(mod)
        MLIR.IR.deactivate(mod)
    end
    (;
        fnwrapped,
        traced_result,
        seen_args,
        linear_args,
        skipped_args,
        in_tys,
        linear_results,
        skipped_results,
        is_sharded,
    ) = mlir_fn_res
    compiled_f = mlir_fn_res.f

    # Custom Kernels without Raising will lead to suboptimal codegen for is_sharded, force
    # raising
    if is_sharded
        is_raising = true
        raise isa Bool && (raise = true)
    end

    toolkit = XLA.CUDA_DATA_DIR[]
    cuda_sm_major = 0
    cuda_sm_minor = 0

    if backend == "cpu" ||
        backend == "tpu" ||
        backend == "neuron" ||
        backend == "trainium" ||
        backend == "julia-cpu"
        kern = "lower-kernel{backend=cpu},canonicalize"
        if backend == "tpu" || backend == "neuron" || backend == "trainium"
            jit = "lower-affine,$(OpenMP[] ? "convert-scf-to-openmp" : "convert-scf-to-cf"),convert-polygeist-to-llvm{backend=cpu preserve-xla-funcs=true},lower-jit,symbol-dce,strip-debuginfo"
        else
            jit = "lower-affine,$(OpenMP[] ? "convert-scf-to-openmp" : "convert-scf-to-cf"),convert-polygeist-to-llvm{backend=cpu preserve-xla-funcs=true},lower-jit,symbol-dce"
        end
    elseif backend == "rocm"
        kern = if is_raising
            "lower-kernel{backend=cpu},symbol-dce,canonicalize"
        else
            "lower-kernel,canonicalize"
        end

        arch = XLA.rocm_gcn_arch_name(XLA.default_device(client))
        isempty(arch) && error("Could not determine the gfx target of the ROCm device")
        toolkit_option = isempty(XLA.ROCM_PATH[]) ? "" : " toolkit=$(XLA.ROCM_PATH[])"

        jit = "convert-polygeist-to-llvm{backend=rocm preserve-xla-funcs=true},strip-gpu-info,rocdl-attach-target{arch=$(arch) O=$(cuOptLevel[])},enzymexla-gpu-module-to-binary{format=fatbin$(toolkit_option) parallel=true},lower-jit,symbol-dce"
    else
        kern = if is_raising
            "lower-kernel{backend=cpu},symbol-dce,canonicalize"
        else
            "lower-kernel,canonicalize"
        end

        device_properties = XLA.device_properties(XLA.default_device(client))
        cuda_sm_major = device_properties.major
        cuda_sm_minor = device_properties.minor
        cubinChip = "sm_$(cuda_sm_major)$(cuda_sm_minor)"
        cuda_get_kernel = div(MLIR.API.ReactantHermeticCudaGetVersion(), 1000) == 12

        # `deduplicate-gpu-modules` merges structurally identical kernels before they are compiled to
        # binaries; the host wrappers that launch them then differ only in name, so
        # `remove-duplicate-func-def` merges those before `lower-jit` compiles each one.
        jit = "strip-gpu-info,deduplicate-gpu-modules,convert-polygeist-to-llvm{backend=cuda preserve-xla-funcs=true cuda-get-kernel=$(cuda_get_kernel)},nvvm-attach-target{chip=$(cubinChip) features=$(cubinFeatures()) O=$(cuOptLevel[])},enzymexla-gpu-module-to-binary{format=$(cubinFormat[]) toolkit=$toolkit parallel=true},remove-duplicate-func-def,lower-jit,symbol-dce"
    end

    recognize_comms = true
    lower_comms = true
    if is_sharded && (
        compile_options.shardy_passes == :to_mhlo_shardings ||
        compile_options.shardy_passes == :post_sdy_propagation ||
        compile_options.shardy_passes isa ShardyPropagationOptions
    )
        lower_comms = false
    end

    opt_passes = optimization_passes(
        compile_options;
        sroa=true,
        recognize_comms,
        lower_comms,
        is_sharded,
        hlo_opts=compile_options.optimization_passes !== :after_enzyme &&
                 compile_options.optimization_passes !== :only_enzyme,
    )
    opt_passes2 = optimization_passes(
        compile_options; sroa=false, recognize_comms, lower_comms, is_sharded
    )

    raise_passes = if raise isa String
        # Raising passes were specified
        raise
    elseif raise

        # Raise enabled but use default passes
        # TODO(#2240) remove redundant libdevice raise after fixing phase ordering
        result = "canonicalize,llvm-to-memref-access,canonicalize,convert-llvm-to-cf,canonicalize,enzyme-lift-cf-to-scf,canonicalize,func.func(canonicalize-loops{speculate_partial_if=$(compile_options.speculate_partial_ifs)}),canonicalize-scf-for,canonicalize,libdevice-funcs-raise,canonicalize,affine-cfg,canonicalize,func.func(canonicalize-loops{speculate_partial_if=$(compile_options.speculate_partial_ifs)}),canonicalize,llvm-to-affine-access,canonicalize,delinearize-indexing,canonicalize,simplify-affine-exprs,affine-cfg,canonicalize,func.func(affine-loop-invariant-code-motion),canonicalize,sort-memory,func.func(kernelcast),raise-affine-to-stablehlo{strip_llvm_debuginfo=$(compile_options.strip_llvm_debuginfo) prefer_while_raising=false dump_failed_lockstep=$(DUMP_FAILED_LOCKSTEP[])},canonicalize,arith-raise{stablehlo=true}"

        if compile_options.optimization_passes !== :after_enzyme &&
            compile_options.optimization_passes !== :only_enzyme
            result = result * "," * opt_passes2

            if DUS_TO_CONCAT[]
                opt_passes3 = optimization_passes(
                    compile_options;
                    sroa=false,
                    dus_to_concat=true,
                    recognize_comms,
                    lower_comms,
                    is_sharded,
                )
                result = result * "," * opt_passes3
            end
        end

        result
    else
        "canonicalize"
    end

    blas_int_width = sizeof(BlasInt) * 8
    lower_enzymexla_linalg_pass = let backend = backend == "julia-cpu" ? "cpu" : backend
        join(
            [
                "lower-enzymexla-linalg{backend=$backend blas_int_width=$blas_int_width}",
                "lower-enzymexla-blas{backend=$backend blas_int_width=$blas_int_width}",
                "lower-enzymexla-lapack{backend=$backend blas_int_width=$blas_int_width}",
            ],
            ",",
        )
    end
    # cuDNN fused SDPA (__cudnn$fmha*) requires SM80 (Ampere) or newer; fall back
    # to StableHLO decomposition on older CUDA architectures (e.g. V100/T4).
    math_backend = if backend == "cuda" && cuda_sm_major < 8
        "cuda_sm$(cuda_sm_major)$(cuda_sm_minor)"
    elseif backend == "julia-cpu"
        "cpu"
    else
        backend
    end
    lower_enzymexla_math_pass = "lower-enzymexla-math{backend=$math_backend}"
    lower_comm_pass = if compile_options.comm_options.lowering_target === :jit
        if backend == "cuda"
            "legalize-mpi-to-nccl,lower-comm-to-jit{mpi_request_width=$(MPI_REQUEST_WIDTH[])},reconcile-unrealized-casts"
        else
            "lower-comm-to-jit{mpi_request_width=$(MPI_REQUEST_WIDTH[])},reconcile-unrealized-casts"
        end
    elseif compile_options.comm_options.lowering_target === :ffi
        "lower-comm-to-stablehlo"
    else
        error("Unknown comm lowering target: $(compile_options.comm_options.lowering_target)")
    end
    lower_enzymexla_passes = join(
        [lower_enzymexla_linalg_pass, lower_enzymexla_math_pass, lower_comm_pass], ","
    )

    # Expose kernel_call bodies to Enzyme as affine.parallel loops, wrapped in gpu_wrapper
    # regions on GPU backends and run on the host otherwise. Each kernel_call becomes a
    # jit_call running the kernel body, fuse-jit merges dependent jit_calls (symbol-dce
    # erasing the functions it leaves uncalled), and each one is then inlined into a
    # jit_region so that no jit_call reaches Enzyme. This mirrors the default raising
    # sequence, stopping short of raise-affine-to-stablehlo so that the IR stays in
    # affine/memref form.
    kernelad_gpu = backend == "cuda" || backend == "rocm"
    kernelad_pre_enzyme_passes = "mark-func-memory-effects,canonicalize,lower-kernel-to-polygeist{gpu-wrapper=$(kernelad_gpu)},fuse-jit,symbol-dce,jit-call-to-jit-region,llvm-to-memref-access,canonicalize,convert-llvm-to-cf,canonicalize,enzyme-lift-cf-to-scf,canonicalize,func.func(canonicalize-loops{speculate_partial_if=$(compile_options.speculate_partial_ifs)}),canonicalize-scf-for,canonicalize,libdevice-funcs-raise{remove_freeze=true},canonicalize,affine-cfg,canonicalize,func.func(canonicalize-loops{speculate_partial_if=$(compile_options.speculate_partial_ifs)}),canonicalize,llvm-to-affine-access,canonicalize,delinearize-indexing,canonicalize,simplify-affine-exprs,affine-cfg,canonicalize,func.func(affine-loop-invariant-code-motion),canonicalize,sort-memory,func.func(kernelcast),canonicalize,inline{default-pipeline=canonicalize inlining-threshold=4294967295 max-iterations=4},canonicalize,cse"
    # Lower the affine atomics the reverse kernels accumulate with to enzyme atomics and
    # outline each (differentiated) jit_region into a jit_call. On GPU backends, its
    # gpu_wrappers run on XLA's stream and are lowered to kernel launches; on the host, the
    # jit lowering compiles its parallel loops directly.
    kernelad_post_enzyme_passes = if kernelad_gpu
        "lower-affine-atomic-rmw,canonicalize,jit-region-to-jit-call,lower-affine,convert-parallel-to-gpu1{block-size=256},symbol-dce,gpu-kernel-outlining,canonicalize,symbol-dce,convert-parallel-to-gpu2,lower-aligned-affine-accesses,lower-affine,parallel-serialization,symbol-dce,canonicalize,symbol-dce,arith-raise"
    else
        "lower-affine-atomic-rmw,canonicalize,jit-region-to-jit-call,symbol-dce,canonicalize,arith-raise"
    end

    legalize_chlo_to_stablehlo =
        if legalize_stablehlo_to_mhlo || compile_options.legalize_chlo_to_stablehlo
            get_stablehlo_to_hlo_passes(; stablehlo_to_mhlo=legalize_stablehlo_to_mhlo)
        else
            ()
        end

    # `:kernelad` is `:all` with extra passes to differentiate through kernel calls
    is_all = compile_options.optimization_passes === :all || is_kernelad

    legal_to_run_shardy_passes = is_all

    # Raise any triton kernel that might exist as a custom call
    # We will lower them back later on, but having the full triton IR enables
    # optimizations / differentiation, so we unconditionally do it
    if compile_options.raise_triton_custom_call
        run_pass_pipeline!(mod, "raise-triton-custom-call", "raise_triton_custom_call")
    end

    if is_all || compile_options.optimization_passes === :after_enzyme
        raise_pass_list = String[kern, raise_passes]
        run_pass_pipeline!(
            mod,
            join(
                vcat(
                    String["mark-func-memory-effects", opt_passes],
                    compile_options.raise_first ? raise_pass_list : String[],
                    String["enzyme-batch"],
                    if compile_options.optimization_passes === :after_enzyme
                        String[]
                    else
                        String[opt_passes2]
                    end,
                    is_kernelad ? String[kernelad_pre_enzyme_passes] : String[],
                    String[
                        enzyme_pass,
                        opt_passes2,
                        "canonicalize",
                        "remove-unnecessary-enzyme-ops",
                    ],
                    is_kernelad ? String[kernelad_post_enzyme_passes] : String[],
                    String[
                        "enzyme-simplify-math", legalize_chlo_to_stablehlo..., opt_passes2
                    ],
                    compile_options.raise_first ? String[] : raise_pass_list,
                    String[lower_enzymexla_passes, jit],
                ),
                ",",
            ),
            if compile_options.optimization_passes === :after_enzyme
                "after_enzyme"
            elseif is_kernelad
                "kernelad"
            else
                "all"
            end,
        )
    elseif compile_options.optimization_passes === :before_kernel
        run_pass_pipeline!(
            mod,
            join(
                if compile_options.raise_first
                    ["mark-func-memory-effects", opt_passes]
                else
                    [
                        "mark-func-memory-effects",
                        opt_passes,
                        "enzyme-batch",
                        opt_passes2,
                        enzyme_pass,
                        opt_passes2,
                        "canonicalize",
                        "remove-unnecessary-enzyme-ops",
                        "enzyme-simplify-math",
                        legalize_chlo_to_stablehlo...,
                        opt_passes2,
                    ]
                end,
                ',',
            ),
            "before_kernel",
        )
    elseif compile_options.optimization_passes === :before_jit
        run_pass_pipeline!(
            mod,
            join(
                if compile_options.raise_first
                    [
                        "mark-func-memory-effects",
                        opt_passes,
                        kern,
                        raise_passes,
                        "enzyme-batch",
                        opt_passes2,
                        enzyme_pass,
                        opt_passes2,
                        "canonicalize",
                        "remove-unnecessary-enzyme-ops",
                        "enzyme-simplify-math",
                        legalize_chlo_to_stablehlo...,
                        opt_passes2,
                    ]
                else
                    [
                        "mark-func-memory-effects",
                        opt_passes,
                        "enzyme-batch",
                        opt_passes2,
                        enzyme_pass,
                        opt_passes2,
                        "canonicalize",
                        "remove-unnecessary-enzyme-ops",
                        "enzyme-simplify-math",
                        legalize_chlo_to_stablehlo...,
                        opt_passes2,
                        kern,
                        raise_passes,
                    ]
                end,
                ',',
            ),
            "before_jit",
        )
    elseif compile_options.optimization_passes === :before_raise
        run_pass_pipeline!(
            mod,
            join(
                if compile_options.raise_first
                    ["mark-func-memory-effects", opt_passes]
                else
                    [
                        "mark-func-memory-effects",
                        opt_passes,
                        "enzyme-batch",
                        opt_passes2,
                        enzyme_pass,
                        opt_passes2,
                        "canonicalize",
                        "remove-unnecessary-enzyme-ops",
                        "enzyme-simplify-math",
                        legalize_chlo_to_stablehlo...,
                        opt_passes2,
                        kern,
                    ]
                end,
                ',',
            ),
            "before_raise",
        )
    elseif compile_options.optimization_passes === :no_enzyme
        run_pass_pipeline!(
            mod,
            join(
                [
                    "mark-func-memory-effects",
                    opt_passes,
                    "enzyme-batch",
                    opt_passes2,
                    enzyme_pass,
                    opt_passes2,
                    "canonicalize",
                    "remove-unnecessary-enzyme-ops",
                    "enzyme-simplify-math",
                    legalize_chlo_to_stablehlo...,
                    opt_passes2,
                ],
                ',',
            ),
            "no_enzyme",
        )
    elseif compile_options.optimization_passes === :probprog
        run_pass_pipeline!(
            mod,
            join(
                if compile_options.raise_first
                    [
                        "mark-func-memory-effects",
                        opt_passes,
                        kern,
                        raise_passes,
                        "enzyme-batch",
                        opt_passes2,
                        impulse_pass(),
                        "lower-impulse-to-stablehlo{backend=$backend}",
                        "outline-enzyme-regions",
                        enzyme_pass,
                        opt_passes2,
                        "canonicalize",
                        "remove-unnecessary-enzyme-ops",
                        "enzyme-simplify-math",
                        (
                            if compile_options.legalize_chlo_to_stablehlo
                                ["func.func(chlo-legalize-to-stablehlo)"]
                            else
                                []
                            end
                        )...,
                        opt_passes2,
                        lower_enzymexla_passes,
                        "lower-impulse-trace-ops{backend=$backend}",
                        jit,
                    ]
                else
                    [
                        "mark-func-memory-effects",
                        opt_passes,
                        "enzyme-batch",
                        opt_passes2,
                        impulse_pass(),
                        "lower-impulse-to-stablehlo{backend=$backend}",
                        "outline-enzyme-regions",
                        enzyme_pass,
                        opt_passes2,
                        "canonicalize",
                        "remove-unnecessary-enzyme-ops",
                        "enzyme-simplify-math",
                        (
                            if compile_options.legalize_chlo_to_stablehlo
                                ["func.func(chlo-legalize-to-stablehlo)"]
                            else
                                []
                            end
                        )...,
                        opt_passes2,
                        kern,
                        raise_passes,
                        lower_enzymexla_passes,
                        "lower-impulse-trace-ops{backend=$backend}",
                        jit,
                    ]
                end,
                ",",
            ),
            "impulse",
        )
    elseif compile_options.optimization_passes === :only_enzyme
        run_pass_pipeline!(
            mod,
            join(
                [
                    "mark-func-memory-effects",
                    "enzyme-batch",
                    enzyme_pass,
                    "canonicalize",
                    "remove-unnecessary-enzyme-ops",
                    "enzyme-simplify-math",
                ],
                ',',
            ),
            "only_enzyme",
        )
    elseif compile_options.optimization_passes === :noopt
        run_pass_pipeline!(
            mod,
            join(
                [
                    "mark-func-memory-effects",
                    "enzyme-batch",
                    enzyme_pass,
                    "canonicalize",
                    "remove-unnecessary-enzyme-ops",
                    "enzyme-simplify-math",
                    lower_enzymexla_passes,
                    jit,
                ],
                ',',
            ),
            "only_enzyme",
        )
    elseif compile_options.optimization_passes === :before_enzyme
        run_pass_pipeline!(
            mod,
            join(
                if compile_options.raise_first
                    [
                        "mark-func-memory-effects",
                        opt_passes,
                        kern,
                        raise_passes,
                        "enzyme-batch",
                        opt_passes2,
                        enzyme_pass,
                        "canonicalize,remove-unnecessary-enzyme-ops,enzyme-simplify-math",
                        lower_enzymexla_passes,
                        jit,
                    ]
                else
                    [
                        "mark-func-memory-effects",
                        opt_passes,
                        "enzyme-batch",
                        opt_passes2,
                        enzyme_pass,
                        "canonicalize,remove-unnecessary-enzyme-ops,enzyme-simplify-math",
                        kern,
                        raise_passes,
                        lower_enzymexla_passes,
                        jit,
                    ]
                end,
                ',',
            ),
            "before_enzyme",
        )
    elseif compile_options.optimization_passes === :canonicalize
        run_pass_pipeline!(mod, "mark-func-memory-effects,canonicalize", "canonicalize")
    elseif compile_options.optimization_passes === :just_batch
        run_pass_pipeline!(mod, "enzyme-batch", "enzyme-batch")
    elseif compile_options.optimization_passes isa String
        run_pass_pipeline!(mod, compile_options.optimization_passes, "custom_pass")
    end

    if is_all && (
        compile_options.transpose_propagate === :up ||
        compile_options.reshape_propagate === :up
    )
        # We tried propagating reshapes and transposes up. If at this point we are left
        # with them, we propagate them down to minimize the number of Ops in the IR.
        # Since this might enable certain raising, we do push down -> push up -> push down
        common_kwargs = (;
            recognize_comms, lower_comms, is_sharded, raise_shlo_to_blas_lapack=false
        )
        opt_passes_down = optimization_passes(
            Reactant.__compile_options_with_reversed_propagation(compile_options);
            common_kwargs...,
        )
        opt_passes_up = optimization_passes(compile_options; common_kwargs...)
        run_pass_pipeline!(
            mod,
            join([opt_passes_down, opt_passes_up, opt_passes_down], ","),
            "post_op_transpose_reshape",
        )
    end

    if backend == "cuda" && compile_options.cudnn_hlo_optimize
        run_pass_pipeline!(mod, "enzymexla-cudnn-hlo-opt", "cudnn-hlo-opt")
    end

    if compile_options.lower_triton
        run_pass_pipeline!(mod, "lower-triton", "lower_triton")
    end

    # Now we resolve paddings if `optimize_then_pad`
    if compile_options.optimize_then_pad
        padded_inputs = IdDict()
        has_padded_inputs = false
        for (k, v) in seen_args
            v isa Reactant.TracedType || continue
            if Reactant.has_padding(k)
                has_padded_inputs = true
                padded_inputs[v] = Reactant.get_padding(k)
            end
        end

        if has_padded_inputs
            MLIR.IR.DUMP_MLIR_ALWAYS[] && MLIR.IR.dump_mlir(mod, nothing, "pre_padding")

            in_tys_padded = Vector{MLIR.IR.Type}(undef, length(linear_args))
            input_arg_padded_idxs = Int[]
            for (i, arg) in enumerate(linear_args)
                if haskey(padded_inputs, arg)
                    push!(input_arg_padded_idxs, i)
                    in_tys_padded[i] = MLIR.IR.TensorType(
                        collect(Int, reverse(size(arg) .+ padded_inputs[arg])),
                        MLIR.IR.Type(Reactant.unwrapped_eltype(arg)),
                    )
                else
                    in_tys_padded[i] = in_tys[i]
                end
            end

            out_tys_padded = Vector{MLIR.IR.Type}(undef, length(linear_results))
            output_res_padded_idxs = Int[]
            for (i, res) in enumerate(linear_results)
                if haskey(padded_inputs, res)
                    push!(output_res_padded_idxs, i)
                    out_tys_padded[i] = MLIR.IR.TensorType(
                        collect(Int, reverse(size(res) .+ padded_inputs[res])),
                        MLIR.IR.Type(Reactant.unwrapped_eltype(res)),
                    )
                else
                    out_tys_padded[i] = Reactant.TracedUtils.transpose_ty(
                        Reactant.Ops.mlir_type(res)
                    )
                end
            end

            fnname_old = fnname
            fnname = string(f, "_padded")
            func_with_padding = MLIR.Dialects.func.func_(;
                sym_name=fnname,
                function_type=MLIR.IR.FunctionType(in_tys_padded, out_tys_padded),
                arg_attrs=MLIR.IR.getattr(compiled_f, "arg_attrs"),
                res_attrs=MLIR.IR.getattr(compiled_f, "res_attrs"),
                no_inline=MLIR.IR.getattr(compiled_f, "no_inline"),
                body=MLIR.IR.Region(),
                sym_visibility=MLIR.IR.getattr(compiled_f, "private"),
            )
            fnbody = MLIR.IR.Block(
                in_tys_padded,
                [
                    MLIR.IR.Location(
                        MLIR.API.mlirValueGetLocation(
                            MLIR.IR.argument(
                                MLIR.IR.first_block(MLIR.IR.region(compiled_f, 1)), i
                            ),
                        ),
                    ) for i in 1:length(linear_args)
                ],
            )
            push!(MLIR.IR.region(func_with_padding, 1), fnbody)
            MLIR.IR.activate(fnbody)
            push!(MLIR.IR.body(mod), func_with_padding)

            try
                call_args = MLIR.IR.Value[
                    MLIR.IR.argument(fnbody, i) for i in 1:length(linear_args)
                ]

                for i in input_arg_padded_idxs
                    arg = linear_args[i]
                    padding = padded_inputs[arg]

                    block_arg = MLIR.IR.argument(fnbody, i)
                    unpad_op = Reactant.TracedUtils.unpad_val_op(
                        block_arg, reverse(padding), reverse(size(arg) .+ padding)
                    )

                    call_args[i] = MLIR.IR.result(unpad_op, 1)
                end

                ftype = MLIR.IR.Type(MLIR.IR.getattr(compiled_f, "function_type"))
                call_op = MLIR.Dialects.func.call(
                    call_args;
                    result_0=[MLIR.IR.result(ftype, i) for i in 1:MLIR.IR.nresults(ftype)],
                    callee=MLIR.IR.FlatSymbolRefAttribute(fnname_old),
                )

                results = MLIR.IR.Value[
                    MLIR.IR.result(call_op, i) for i in 1:MLIR.IR.nresults(call_op)
                ]

                for i in output_res_padded_idxs
                    res = linear_results[i]
                    padding = padded_inputs[res]

                    pad_op = MLIR.Dialects.stablehlo.pad(
                        results[i],
                        get_mlir_data(
                            Reactant.TracedUtils.promote_to(
                                TracedRNumber{Reactant.unwrapped_eltype(res)}, 0
                            ),
                        );
                        edge_padding_low=MLIR.IR.DenseArrayAttribute(
                            fill(0, length(padding))
                        ),
                        edge_padding_high=MLIR.IR.DenseArrayAttribute(
                            collect(reverse(padding))
                        ),
                        interior_padding=MLIR.IR.DenseArrayAttribute(
                            fill(0, length(padding))
                        ),
                    )

                    results[i] = MLIR.IR.result(pad_op, 1)
                end

                MLIR.Dialects.func.return_(results)
            finally
                MLIR.IR.deactivate(fnbody)
            end

            # we just need the ops to potentially remove slices / paddings
            if is_all
                run_pass_pipeline!(
                    mod,
                    join(
                        [
                            opt_passes,
                            "canonicalize",
                            "cse",
                            "canonicalize",
                            opt_passes2,
                            lower_enzymexla_passes,
                            jit,
                        ],
                        ",",
                    ),
                    "mid_pad_opts",
                )
            end

            MLIR.IR.setattr!(compiled_f, "sym_visibility", MLIR.IR.Attribute("private"))
            run_pass_pipeline!(
                mod,
                "inline{default-pipeline=canonicalize max-iterations=4}",
                "inline_pad_opts",
            )

            compiled_f = func_with_padding
            in_tys = in_tys_padded
        end
    end

    # Before full optimization the elementwise chains are split across batched scalar
    # functions, where the rewrite finds nothing to do.
    if compile_options.poseidon !== nothing && compile_options.optimization_passes === :all
        poseidon = compile_options.poseidon
        measured = poseidon.choice == "measured"
        solve = poseidon.choice == "solve"
        poseidon.tolerance === nothing ||
            measured ||
            solve ||
            error("PoseidonOptions: a tolerance needs choice=\"measured\" or \"solve\"")
        solve &&
            poseidon.tolerance === nothing &&
            error("PoseidonOptions: choice=\"solve\" needs a tolerance")
        isempty(poseidon.choices) ||
            measured ||
            error("PoseidonOptions: choices needs choice=\"measured\"")
        call = if poseidon.profile || measured || solve
            poseidon_call(compiled_f, seen_args, linear_args, is_sharded, client)
        end
        profile = if solve
            poseidon_profile(
                mod, call; precision=true, pairs=poseidon.pairs, probes=poseidon.probes
            )
        elseif poseidon.profile
            poseidon_profile(mod, call)
        end
        profile_file = something(profile, poseidon.profile_file)
        try
            if solve
                poseidon_solve!(mod, poseidon, profile_file, call)
            elseif measured && !isempty(poseidon.choices)
                poseidon_build!(mod, poseidon.choices, call, poseidon)
            elseif measured
                poseidon_measure!(mod, poseidon, profile_file, call)
            else
                run_pass_pipeline!(mod, String(poseidon; profile_file), "poseidon_rewrite")
            end
        finally
            profile === nothing || rm(profile; force=true)
        end
    end

    if compile_options.multifloat !== nothing
        run_pass_pipeline!(mod, String(compile_options.multifloat), "multifloat")
    end

    # shardy passes
    use_shardy_partitioner = false
    result_shardings = missing
    if is_sharded && legal_to_run_shardy_passes
        mod_copied = copy(mod)

        if compile_options.shardy_passes isa ShardyPropagationOptions
            run_pass_pipeline!(mod_copied, compile_options.shardy_passes)
            run_pass_pipeline!(mod_copied, "sdy-close-shardings", "sdy_close_shardings")
        else
            run_pass_pipeline!(
                mod_copied,
                join(["sdy-propagation-pipeline", "sdy-close-shardings"], ","),
                "sdy_prop_capture_res_shardings",
            )
        end

        func_op_new_module = MLIR.IR.@dispose sym_table = MLIR.IR.SymbolTable(mod_copied) begin
            MLIR.IR.lookup(sym_table, fnname)
        end

        result_attrs = MLIR.IR.getattr(func_op_new_module, "res_attrs")
        if result_attrs !== nothing
            result_shardings = Vector{Union{Sharding.NamedSharding,Sharding.Replicated}}(
                undef, length(result_attrs)
            )
            for i in 1:length(result_attrs)
                result_shardings[i] = Sharding.sdy_sharding_to_reactant_sharding(
                    result_attrs[i - 1], mlir_fn_res.global_device_ids, mod_copied
                )
            end
        else
            result_shardings = [Sharding.Replicated() for _ in 1:length(linear_results)]
        end

        if compile_options.shardy_passes === :none
            use_shardy_partitioner = true
        elseif compile_options.shardy_passes === :post_sdy_propagation
            use_shardy_partitioner = true
            run_pass_pipeline!(
                mod,
                join(
                    [
                        "sdy-propagation-pipeline",
                        "sdy-close-shardings",
                        get_optimize_comms_passes(
                            compile_options.optimize_communications
                        )...,
                        "func.func(sdy-reshard-to-collectives)",
                    ],
                    ",",
                ),
                "post_sdy_propagation",
            )
        elseif compile_options.shardy_passes isa ShardyPropagationOptions
            run_pass_pipeline!(mod, compile_options.shardy_passes)
            # sdy passes are run deep inside the XLA compiler. So the only way to respect
            # the options is to export them to MHLO shardings
            run_pass_pipeline!(
                mod,
                join(
                    [
                        "sdy-close-shardings",
                        get_optimize_comms_passes(
                            compile_options.optimize_communications
                        )...,
                        "xla-sdy-stablehlo-export-pipeline",
                    ],
                    ",",
                ),
                "sdy_export",
            )
        elseif compile_options.shardy_passes === :to_mhlo_shardings
            run_pass_pipeline!(
                mod,
                join(
                    [
                        "sdy-propagation-pipeline",
                        "sdy-close-shardings",
                        get_optimize_comms_passes(
                            compile_options.optimize_communications
                        )...,
                        "func.func(sdy-reshard-to-collectives)",
                        "xla-sdy-stablehlo-export-pipeline",
                    ],
                    ",",
                ),
                "to_mhlo_shardings",
            )
        end
    end

    if compile_options.optimization_passes !== :none
        run_pass_pipeline!(mod, "mark-func-memory-effects", "mark-func-memory-effects")
    end

    if compile_options.strip === :all
        run_pass_pipeline!(mod, "strip-debuginfo", "strip-debuginfo")
    elseif compile_options.strip isa Vector && length(compile_options.strip) != 0
        run_pass_pipeline!(
            mod,
            "trim-callsites{to_trim=$(join(compile_options.strip, ";"))}",
            "trim-callsites",
        )
    else
        @assert compile_options.strip === :none
    end

    func_op = MLIR.IR.@dispose sym_table = MLIR.IR.SymbolTable(mod) begin
        MLIR.IR.lookup(sym_table, fnname)
    end
    fnbody = MLIR.IR.first_block(MLIR.IR.region(func_op, 1))::MLIR.IR.Block
    ret = MLIR.IR.terminator(fnbody)::MLIR.IR.Operation

    preserved_args = Tuple{TracedType,Int}[]
    results = [MLIR.IR.operand(ret, i) for i in 1:MLIR.IR.noperands(ret)]
    nresults = MLIR.IR.Value[]
    linear_results2 = TracedType[]
    results_mask = falses(length(results))

    for (i, op) in enumerate(results)
        if !MLIR.IR.is_block_arg(op) ||
            !Reactant.TracedUtils.has_idx(linear_results[i], :args) # new buffer
            push!(nresults, op)
            push!(linear_results2, linear_results[i])
            results_mask[i] = true
            continue
        end

        push!(preserved_args, (linear_results[i], MLIR.IR.block_arg_num(op)))
    end

    MLIR.IR.dispose(ret)

    MLIR.IR.@with_block fnbody begin
        MLIR.Dialects.func.return_(nresults)
    end

    out_tys2 = [MLIR.IR.type(a) for a in nresults]

    res_attrs = MLIR.IR.getattr(compiled_f, "res_attrs")
    if res_attrs isa MLIR.IR.Attribute
        res_attrs = MLIR.IR.Attribute[
            res_attrs[i - 1] for (i, present) in enumerate(results_mask) if present
        ]
    end

    if result_shardings !== missing
        result_shardings_after_masking = eltype(result_shardings)[]
        for (i, present) in enumerate(results_mask)
            if present
                push!(result_shardings_after_masking, result_shardings[i])
            end
        end
    else
        result_shardings_after_masking = missing
    end

    func3 = MLIR.Dialects.func.func_(;
        sym_name="main",
        function_type=MLIR.IR.FunctionType(in_tys, out_tys2),
        arg_attrs=MLIR.IR.getattr(compiled_f, "arg_attrs"),
        res_attrs,
        no_inline=MLIR.IR.getattr(compiled_f, "no_inline"),
        body=MLIR.IR.Region(),
    )
    MLIR.API.mlirRegionTakeBody(MLIR.IR.region(func3, 1), MLIR.IR.region(compiled_f, 1))

    push!(MLIR.IR.body(mod), func3)

    mem = MLIR.IR.getattr(compiled_f, "enzymexla.memory_effects")
    if !(mem isa Nothing)
        MLIR.IR.setattr!(func3, "enzymexla.memory_effects", mem)
    end

    MLIR.IR.dispose(compiled_f)

    # Add a `donated` attr to the function arguments. This doesn't affect XLA, but lets us
    # check which arguments were donated.
    preserved_args_idx = last.(preserved_args)
    donated_args_mask = Vector{Bool}(undef, length(linear_args))
    for (i, arg) in enumerate(linear_args)
        if compile_options.donated_args == :auto
            if (i - 1) ∉ preserved_args_idx
                donated_args_mask[i] = true

                residx = findfirst(Base.Fix1(===, arg), linear_results2)
                if residx !== nothing && in_tys[i] == out_tys2[residx]
                    MLIR.API.mlirFuncSetArgAttr(
                        func3,
                        i - 1,
                        "tf.aliasing_output",
                        MLIR.IR.Attribute(Int32(residx - 1)),
                    )
                end
            else
                donated_args_mask[i] = false
            end
        else # :none
            donated_args_mask[i] = false
        end
    end

    # drop certain operations from the module if using TPU or Trainium backend
    if backend == "tpu" || backend == "neuron" || backend == "trainium"
        for op in collect(MLIR.IR.body(mod))
            if MLIR.IR.dialect(op) == :llvm
                MLIR.IR.dispose(op)
            end
        end
    end

    if compile_options.assert_nonallocating
        if length(linear_args) - length(preserved_args_idx) != length(nresults)
            str = sprint() do io
                Base.show(IOContext(io, :debug => true), func3)
            end
            throw(
                AssertionError(
                    """length(preserved_args_idx) = $(length(preserved_args_idx))
             donated = length(linear_args) - length(preserved_args_idx) = $(length(linear_args) - length(preserved_args_idx))
                    length(nresults) = $(length(nresults))
                    linear_args = $linear_args
                    linear_results = $linear_results
                    $(join((MLIR.IR.argument(fnbody, i) for i in 1:length(in_tys)), ", "))
                    preserved_args = $(preserved_args_idx)
                    $str
                    """,
                ),
            )
        end
    end

    concrete_result = make_tracer(
        OrderedIdDict(), traced_result, ("result",), TracedToConcrete; runtime
    )

    return Reactant.TracedUtils.CompiledMlirFnResult(
        fnwrapped,
        func3,
        traced_result,
        mlir_fn_res.result,
        seen_args,
        ret,
        linear_args,
        skipped_args,
        in_tys,
        linear_results2,
        skipped_results,
        mlir_fn_res.num_partitions,
        mlir_fn_res.num_replicas,
        mlir_fn_res.is_sharded,
        preserved_args,
        concrete_result,
        mlir_fn_res.unique_meshes,
        mlir_fn_res.mutated_args,
        use_shardy_partitioner,
        result_shardings_after_masking,
        mlir_fn_res.global_device_ids,
        donated_args_mask,
        Reactant.TracedUtils.is_pure(func3),
    )
end

function __add_mhlo_attributes_and_name!(mod::MLIR.IR.Module, f; kwargs...)
    fname = string(f)
    length(fname) > 10 && (fname = fname[1:7] * "...")
    __add_mhlo_attributes_and_name!(mod, fname; kwargs...)
    return nothing
end

function __add_mhlo_attributes_and_name!(
    mod::MLIR.IR.Module, fname::String; num_partitions=1, num_replicas=1
)
    moduleop = MLIR.IR.Operation(mod)
    module_name = Reactant.TracedUtils.__lookup_unique_name_in_module(
        mod, "reactant_" * fname
    )
    module_name = MLIR.IR.Attribute(module_name)
    MLIR.IR.setattr!(moduleop, "mhlo.num_partitions", MLIR.IR.Attribute(num_partitions))
    MLIR.IR.setattr!(moduleop, "mhlo.num_replicas", MLIR.IR.Attribute(num_replicas))
    MLIR.IR.setattr!(
        moduleop, String(MLIR.API.mlirSymbolTableGetSymbolAttributeName()), module_name
    )
    return nothing
end

function __resolve_device_and_client(client, seen_args, linear_args, is_sharded)
    if is_sharded
        client === nothing && (client = XLA.default_backend())
        return client, nothing
    end

    device = nothing
    if length(linear_args) > 0
        devices_list = []
        for (k, v) in seen_args
            !(v isa TracedRArray || v isa TracedRNumber) && continue
            buffer = k.data isa Tuple ? only(k.data) : k.data
            push!(devices_list, XLA.device(buffer))
        end
        if !isempty(devices_list)
            if !allequal(devices_list)
                msg = "Expected all arguments to be on the same device, got:\n"
                for (i, device) in enumerate(unique(devices_list))
                    msg *= "    Device $(i): $(string(device))\n"
                end
                throw(ArgumentError(msg))
            end
            @assert allequal(devices_list) "All arguments must be on the same device: $(devices_list)"
            device = first(devices_list)
        end
    end

    if client === nothing
        if device !== nothing
            client = XLA.client(device)
        else
            client = XLA.default_backend()
            device = XLA.default_device(client)
        end
    else
        if device !== nothing
            @assert client == XLA.client(device) "client ($(client)) and XLA.client(device) ($(XLA.client(device))) must be the same"
        else
            device = XLA.default_device(client)
        end
    end

    return (client, device)
end

# What running the function being compiled on the arguments it is compiled for needs: its
# name and number of results, and the arguments' buffers on the device they are on.
function poseidon_call(compiled_f, seen_args, linear_args, is_sharded, client)
    if !(XLA.runtime(client) isa Val{:PJRT}) || is_sharded
        error("PoseidonOptions needs the PJRT runtime and unsharded arguments to run the \
               function")
    end
    concrete = IdDict(v => k for (k, v) in seen_args if v isa TracedType)
    buffers = map(linear_args) do arg
        carg = get(concrete, arg, nothing)
        if !(carg isa Union{Reactant.ConcretePJRTArray,Reactant.ConcretePJRTNumber})
            error("PoseidonOptions needs a concrete value for each argument to run the \
                   function")
        end
        return only(XLA.unsynced_buffer(carg.data))
    end
    device = isempty(buffers) ? XLA.default_device(client) : XLA.device(first(buffers))
    name = String(MLIR.IR.getattr(compiled_f, "sym_name"))
    nresults = MLIR.IR.nresults(MLIR.IR.Type(MLIR.IR.getattr(compiled_f, "function_type")))
    return (; name, nresults, buffers, device, client)
end

function poseidon_func(mod, name)
    MLIR.IR.@dispose sym_table = MLIR.IR.SymbolTable(mod) begin
        MLIR.IR.lookup(sym_table, "main") === nothing ||
            error("PoseidonOptions cannot run a module with a @main")
        return MLIR.IR.lookup(sym_table, name)
    end
end

# A host array of type `type` filled from `buffer`.
function poseidon_to_host(buffer, type)
    value = Array{MLIR.IR.julia_type(eltype(type))}(undef, reverse(size(type)))
    GC.@preserve value XLA.to_host(buffer, pointer(value), nothing)
    return value
end

# The arguments of `call` on the host, in the types of the function `func`.
function poseidon_arguments(call, func)
    ftype = MLIR.IR.Type(MLIR.IR.getattr(func, "function_type"))
    return [
        poseidon_to_host(buffer, MLIR.IR.input(ftype, i)) for
        (i, buffer) in enumerate(call.buffers)
    ]
end

# Which results of `func` are not one of its arguments returned as it is.
function poseidon_computed(func)
    ret = MLIR.IR.terminator(MLIR.IR.first_block(MLIR.IR.region(func, 1)))
    return [
        !MLIR.IR.is_block_arg(MLIR.IR.operand(ret, i)) for i in 1:MLIR.IR.noperands(ret)
    ]
end

# Drops the results of `func` that `keep` does not mark.
function poseidon_keep_results!(func, keep)
    block = MLIR.IR.first_block(MLIR.IR.region(func, 1))
    ret = MLIR.IR.terminator(block)
    values = [MLIR.IR.operand(ret, i) for i in 1:MLIR.IR.noperands(ret) if keep[i]]
    MLIR.IR.dispose(ret)
    MLIR.IR.@with_block block begin
        MLIR.Dialects.func.return_(values)
    end
    ftype = MLIR.IR.Type(MLIR.IR.getattr(func, "function_type"))
    inputs = [MLIR.IR.input(ftype, i) for i in 1:MLIR.IR.ninputs(ftype)]
    MLIR.IR.setattr!(
        func,
        "function_type",
        MLIR.IR.Attribute(MLIR.IR.FunctionType(inputs, MLIR.IR.type.(values))),
    )
    res_attrs = MLIR.IR.getattr(func, "res_attrs")
    if res_attrs isa MLIR.IR.Attribute
        MLIR.IR.setattr!(
            func,
            "res_attrs",
            MLIR.IR.Attribute([res_attrs[i - 1] for i in eachindex(keep) if keep[i]]),
        )
    end
    return nothing
end

# Compiles the function of `call` in `mod`, which this changes, as XLA's main, with only the
# results `keep` marks if given.
function poseidon_executable(mod, call; keep=nothing)
    func = poseidon_func(mod, call.name)
    keep === nothing || poseidon_keep_results!(func, keep)
    ftype = MLIR.IR.Type(MLIR.IR.getattr(func, "function_type"))
    nresults = MLIR.IR.nresults(ftype)
    MLIR.IR.setattr!(func, "sym_name", MLIR.IR.Attribute("main"))
    MLIR.IR.setattr!(func, "sym_visibility", MLIR.IR.Attribute("public"))
    run_pass_pipeline!(mod, "drop-unsupported-attributes", "drop_enzymexla_attributes")
    exec = XLA.compile(
        call.client,
        mod;
        compile_options=XLA.make_compile_options(;
            device_id=Int64(XLA.device_ordinal(call.device))
        ),
        num_parameters=length(call.buffers),
        num_outputs=nresults,
        is_sharded=false,
        num_replicas=1,
        num_partitions=1,
    )
    return (; exec, ftype, nresults)
end

function poseidon_execute(program, call)
    buffers = call.buffers
    return GC.@preserve buffers XLA.execute_sharded(
        program.exec,
        call.device,
        Tuple(buffer.buffer for buffer in buffers),
        ntuple(Returns(UInt8(0)), length(buffers)),
        Val(program.nresults),
    )
end

# Runs `program` on the call's arguments and returns its results on the host.
function poseidon_results(program, call)
    return [
        poseidon_to_host(only(output), MLIR.IR.result(program.ftype, i)) for
        (i, output) in enumerate(poseidon_execute(program, call))
    ]
end

poseidon_run(mod, call) = poseidon_results(poseidon_executable(mod, call), call)

# Timing of a compiled program for `choice="measured"` with a tolerance: a sample is the mean
# wall time of `k` calls in a row, each waiting for its results, with `k` such that a sample
# takes about POSEIDON_TIMING_SAMPLE_NS; a time is the median of POSEIDON_TIMING_SAMPLES
# samples.
const POSEIDON_TIMING_SAMPLES = 15
const POSEIDON_TIMING_SAMPLE_NS = 1_000_000
const POSEIDON_TIMING_MAX_CALLS = 1000

function poseidon_sample(program, call, k)
    t = time_ns()
    for _ in 1:k
        foreach(output -> wait(only(output)), poseidon_execute(program, call))
    end
    return (time_ns() - t) / k
end

function poseidon_median(x)
    s = sort(x)
    n = length(s)
    return (s[cld(n, 2)] + s[fld(n, 2) + 1]) / 2
end

# Calls per sample, from two warm-up calls, and the program's time in ns.
function poseidon_time(program, call)
    warm = minimum(poseidon_sample(program, call, 1) for _ in 1:2)
    k = clamp(ceil(Int, POSEIDON_TIMING_SAMPLE_NS / warm), 1, POSEIDON_TIMING_MAX_CALLS)
    ns = poseidon_median([
        poseidon_sample(program, call, k) for _ in 1:POSEIDON_TIMING_SAMPLES
    ])
    return k, ns
end

# The times of `programs` in ns, timed together: each round takes one sample of each, in an
# order rotated from round to round, so that a change of load on the machine falls on all.
function poseidon_time_together(programs, call)
    samples = [Float64[] for _ in programs]
    for r in 1:POSEIDON_TIMING_SAMPLES, i in circshift(eachindex(programs), r)
        push!(samples[i], poseidon_sample(programs[i].program, call, programs[i].k))
    end
    return map(poseidon_median, samples)
end

# Runs a copy of `mod` with `poseidon-profile`'s results added, differentiated as
# `Enzyme.autodiff` is, on the arguments of `call`, and writes the ranges and sensitivities
# it returns to a file in the format of `poseidon-rewrite`'s profile. Returns the file's
# path.
# With `precision`, the precision statistics of each precision unit instead.
function poseidon_profile(
    mod, call; precision=false, pairs=false, split="", ops_of=String[], probes=1
)
    profiled = copy(mod)
    try
        run_pass_pipeline!(
            profiled,
            join(
                [
                    if precision
                        "poseidon-profile{precision=true pairs=$pairs probes=$probes split=\"$split\"" *
                        (isempty(ops_of) ? "" : " ops-of=$(join(ops_of, ","))") * "}"
                    else
                        "poseidon-profile"
                    end,
                    enzyme_pass,
                    "canonicalize",
                    "remove-unnecessary-enzyme-ops",
                    "enzyme-simplify-math",
                ],
                ",",
            ),
            "poseidon_profile",
        )
        func = poseidon_func(profiled, call.name)
        ftype = MLIR.IR.Type(MLIR.IR.getattr(func, "function_type"))
        # Where each result goes: the core, then the input and which bound, or the
        # statistic.
        places = map((call.nresults + 1):MLIR.IR.nresults(ftype)) do i
            attrs = MLIR.IR.getattr(func, "res_attrs")[i - 1]
            core = String(attrs["poseidon.core"])
            precision &&
                return (core, "precision", String(attrs["poseidon.precision"]))
            bound = MLIR.API.mlirDictionaryAttrGetElementByName(attrs, "poseidon.bound")
            bound.ptr == C_NULL &&
                return (core, "sensitivity", String(attrs["poseidon.sensitivity"]))
            min = String(MLIR.IR.Attribute(bound)) == "min"
            return (core, String(attrs["poseidon.input"]), min ? 1 : 2)
        end
        outputs = poseidon_run(profiled, call)

        # JSON has no number for the values that are not finite.
        json_number(x) = if isfinite(x)
            Float64(x)
        elseif isnan(x)
            "nan"
        elseif x > 0
            "inf"
        else
            "-inf"
        end
        profile = Dict{String,Dict{String,Dict{String,Any}}}()
        for ((core, key, place), value) in zip(places, outputs[(call.nresults + 1):end])
            if key == "precision"
                get!(() -> Dict("precision" => Dict{String,Any}()), profile, core)["precision"][place] = json_number(
                    only(value)
                )
                continue
            end
            measured = get!(profile, core) do
                return Dict("ranges" => Dict{String,Any}(), "sensitivity" => Dict{String,Any}())
            end
            if key == "sensitivity"
                measured["sensitivity"][place] = json_number(only(value))
            else
                range = get!(() -> Any[nothing, nothing], measured["ranges"], key)
                range[place] = json_number(only(value))
            end
        end
        path, io = mktemp()
        JSON.print(io, profile)
        close(io)
        return path
    finally
        MLIR.IR.dispose(profiled)
    end
end

# What the last `choice="solve"` tried: the frontier file's and the profile's contents, the
# original program's time, and each combination compiled.
const poseidon_solve_log = Ref{Any}(nothing)

# The units of `frontier` to split, profiled op by op: those of at least
# `options.split_min_ops` operations that the cheapest combination predicted within the
# tolerance keeps in Float64 and whose Float32 error is predicted above a tenth of it, or
# none. Each is split at the smallest set of its operations whose own error holds
# `options.split_share` of the unit's sum: with `options.split_statistic` "projected",
# SignedErr%i^2, the square of the sum of the adjoint times the operation's own error in
# Float32; with "bound", SumSqBound%i, the adjoint-weighted size of its result;
# the function is then profiled with them split. Returns the split file, that profile, and
# what each pass took.
function poseidon_split(mod, call, options, frontier, dir)
    tolerance = options.tolerance
    points = frontier["frontier"]
    start = something(findfirst(p -> p["error"] <= tolerance, points), length(points))
    taken = points[start]["choices"]
    refine = sort!([
        k for (k, u) in frontier["units"] if !haskey(taken, k) &&
        u["ops"] >= options.split_min_ops &&
        (u["error"] === nothing || u["error"] > tolerance / 10)
    ])
    isempty(refine) && return nothing
    ops_seconds = @elapsed ops_file = poseidon_profile(
        mod, call; precision=true, pairs=options.pairs, probes=options.probes, ops_of=refine
    )
    ops = JSON.parsefile(ops_file)
    cuts = Dict{String,Vector{Int}}()
    for k in refine
        stats = ops[k]["precision"]
        n = frontier["units"][k]["ops"]
        e = if options.split_statistic == "bound"
            [Float64(stats["SumSqBound%$(i)"]) for i in 0:(n - 1)]
        elseif options.split_statistic == "projected"
            [Float64(stats["SignedErr%$(i)"])^2 for i in 0:(n - 1)]
        else
            error("split_statistic=$(options.split_statistic) is not bound or projected")
        end
        total = sum(e)
        (isfinite(total) && total > 0) || continue
        order = sortperm(e; rev=true)
        held, chosen = 0.0, Int[]
        for i in order
            held >= options.split_share * total && break
            push!(chosen, i - 1)
            held += e[i]
        end
        cuts[k] = sort!(chosen)
    end
    isempty(cuts) && return nothing
    file = joinpath(dir, "split.json")
    open(io -> JSON.print(io, cuts), file, "w")
    split_seconds = @elapsed profile_file = poseidon_profile(
        mod, call; precision=true, pairs=options.pairs, probes=options.probes, split=file
    )
    return (;
        file,
        profile_file,
        refined=refine,
        cuts,
        ops_profiled=sum(frontier["units"][k]["ops"] for k in refine),
        ops_seconds,
        split_seconds,
        ops_profile=ops,
    )
end

# For each floating-point result, over the elements of `refs` that are finite, the 2-norm of
# the difference between `outputs` and `refs` over the 2-norm of `refs`: Inf where an element
# of `refs` that is not finite differs (`isequal`), where an element of `outputs` is not
# finite where `refs` is, or where that norm is 0 and they differ. Other results are left
# out.
function poseidon_norm_errors(outputs, refs)
    errors = Float64[]
    for (y, r) in zip(outputs, refs)
        eltype(r) <: AbstractFloat || continue
        d2, n2, kept = 0.0, 0.0, true
        for (a, b) in zip(y, r)
            if isfinite(b)
                isfinite(a) || (kept = false; break)
                d2 += (Float64(a) - Float64(b))^2
                n2 += Float64(b)^2
            elseif !isequal(a, b)
                kept = false
                break
            end
        end
        push!(errors, !kept ? Inf : n2 == 0 ? (d2 == 0 ? 0.0 : Inf) : sqrt(d2 / n2))
    end
    return errors
end

# `choice="solve"`: the solver's frontier of precision units for the function of `call`,
# searched by measured error against the function as written, starting at the cheapest
# combination predicted within the tolerance. If it passes, the first jump goes to the
# cheapest combination predicted within the tolerance times the ratio of predicted to
# measured error there; then the search gallops, then bisects, toward the boundary between
# combinations that fail and pass. Of those that pass, the fastest as measured is built,
# unless the function as written is faster.
function poseidon_solve!(mod, options, profile_file, call)
    tolerance = options.tolerance
    dir = mktempdir()
    try
        # The solver's frontier of the precision units, with those `split` names split.
        function solve_frontier(profile_file, split_file, unit_costs=options.unit_costs)
            solved = copy(mod)
            try
                run_pass_pipeline!(
                    solved,
                    String(options; profile_file, frontier=dir, split=split_file, unit_costs),
                    "poseidon_rewrite",
                )
            finally
                MLIR.IR.dispose(solved)
            end
            file = joinpath(dir, call.name * ".json")
            return isfile(file) ? JSON.parsefile(file) : nothing
        end
        split_file = ""
        frontier = solve_frontier(profile_file, split_file)
        frontier === nothing && return nothing
        splitting = nothing
        if options.split_min_ops > 0
            splitting = poseidon_split(mod, call, options, frontier, dir)
            if splitting !== nothing
                split_file = splitting.file
                profile_file = splitting.profile_file
                if isempty(options.unit_costs)
                    frontier = solve_frontier(profile_file, split_file)
                else
                    # A unit split gives each part its cost by the table's ratio of the
                    # parts' costs.
                    given = JSON.parsefile(options.unit_costs)
                    kept = Dict(k => v for (k, v) in given if !haskey(splitting.cuts, k))
                    costs = joinpath(dir, "unit_costs.json")
                    open(io -> JSON.print(io, kept), costs, "w")
                    frontier = solve_frontier(profile_file, split_file, costs)
                    frontier === nothing && return nothing
                    for (k, v) in given
                        haskey(splitting.cuts, k) || continue
                        parts = [k * ".s", k * ".r"]
                        table = [frontier["units"][p]["cost"] for p in parts if haskey(frontier["units"], p)]
                        length(table) == 2 || (kept[k] = v; continue)
                        for (p, t) in zip(parts, table)
                            kept[p] = v * t / sum(table)
                        end
                    end
                    open(io -> JSON.print(io, kept), costs, "w")
                    frontier = solve_frontier(profile_file, split_file, costs)
                end
                frontier === nothing && return nothing
            end
        end
        points = frontier["frontier"]

        compiles = 0
        original = copy(mod)
        program = poseidon_executable(original, call)
        compiles += 1
        MLIR.IR.dispose(original)
        refs = poseidon_results(program, call)
        _, original_ns = poseidon_time(program, call)
        tried = Dict{Int,Any}()
        measure(i) = get!(tried, i) do
            chosen = Dict(
                last(split(k, "/")) => v for (k, v) in points[i]["choices"]
            )
            isempty(chosen) &&
                return (;
                    error=0.0, errors=Float64[], unbounded=[], ns=original_ns, compiled=false
                )
            m = copy(mod)
            try
                poseidon_build!(m, chosen, call, options; split=split_file)
                p = poseidon_executable(m, call)
                compiles += 1
                outputs = poseidon_results(p, call)
                errors = poseidon_norm_errors(outputs, refs)
                floats = [(y, r) for (y, r) in zip(outputs, refs) if eltype(r) <: AbstractFloat]
                # Of a result whose error is not finite: its position among the floating-point
                # results, the counts of elements that are not finite in the program as written
                # and in this one, and the largest difference where both are finite.
                unbounded = [
                    (
                        k,
                        count(!isfinite, r),
                        count(!isfinite, y),
                        maximum(
                            (abs(Float64(a) - Float64(b)) for
                             (a, b) in zip(y, r) if isfinite(a) && isfinite(b));
                            init=0.0,
                        ),
                    ) for (k, (y, r)) in enumerate(floats) if !isfinite(errors[k])
                ]
                _, ns = poseidon_time(p, call)
                return (; error=maximum(errors; init=0.0), errors, unbounded, ns, compiled=true)
            finally
                MLIR.IR.dispose(m)
            end
        end
        passes(i) = measure(i).error <= tolerance
        budget() = compiles < options.max_compiles

        # points are by increasing cost, to the most accurate.
        n = length(points)
        start = something(findfirst(p -> p["error"] <= tolerance, points), n)
        if passes(start)
            good, step = start, 1
            bad = nothing
            # The predicted error is an estimate: scaled by how far it was from the measured
            # one at the start, it gives the first jump toward cheaper combinations.
            ratio = points[start]["error"] / measure(start).error
            jump = something(findfirst(p -> p["error"] <= tolerance * ratio, points), start)
            if jump < start && budget()
                if passes(jump)
                    good = jump
                else
                    bad = jump
                end
            end
            while bad === nothing && good > 1 && budget()
                # The last compile the budget allows tries the cheapest combination.
                j = compiles + 1 == options.max_compiles ? 1 : max(good - step, 1)
                if passes(j)
                    good = j
                    step *= 2
                else
                    bad = j
                    break
                end
            end
        else
            bad, step = start, 1
            good = nothing
            while bad < n && budget()
                j = min(bad + step, n)
                if passes(j)
                    good = j
                    break
                end
                bad = j
                step *= 2
            end
        end
        while good !== nothing && bad !== nothing && good - bad > 1 && budget()
            mid = (good + bad) ÷ 2
            passes(mid) ? (good = mid) : (bad = mid)
        end
        # Of the combinations measured within the tolerance, the fastest, unless the function
        # as written is faster; `good` is the cheapest of them by the cost model.
        passing = [i for (i, t) in tried if t.error <= tolerance && t.compiled]
        fastest = isempty(passing) ? nothing : argmin(i -> tried[i].ns, passing)
        best = fastest !== nothing && tried[fastest].ns < original_ns ? fastest : nothing
        chosen = Dict{String,Any}(
            last(split(k, "/")) => v for
            (k, v) in (best === nothing ? Dict() : points[best]["choices"])
        )
        poseidon_solve_log[] = (;
            frontier,
            profile=JSON.parsefile(profile_file),
            splitting=something(splitting, (;)),
            tolerance,
            original_ns,
            compiles,
            chosen=something(best, 0),
            cheapest_passing=something(good, 0),
            tried=sort!([
                (;
                    index=i,
                    units=length(points[i]["choices"]),
                    predicted_cost=points[i]["cost"],
                    predicted_error=points[i]["error"],
                    measured_error=t.error,
                    measured_errors=t.errors,
                    unbounded=t.unbounded,
                    ns=t.ns,
                ) for (i, t) in tried
            ]; by=t -> t.index),
        )
        if n == 1
            @info "PoseidonOptions(choice=\"solve\"): no combination of precision units of \
                   @$(call.name) is cheaper by the cost model; kept as written"
        elseif isempty(passing)
            @warn "PoseidonOptions(choice=\"solve\"): no combination of precision units of \
                   @$(call.name) measured within the tolerance $tolerance; kept as written"
        elseif best === nothing
            @info "PoseidonOptions(choice=\"solve\"): no combination of precision units of \
                   @$(call.name) within the tolerance measured faster; kept as written"
        else
            poseidon_build!(mod, chosen, call, options; split=split_file)
        end
    finally
        rm(dir; recursive=true, force=true)
    end
    return nothing
end

# The candidates `choice="measured"` compiles for each core, at most: Herbie's most
# accurate distinct ones that can be built. A rule unit's are all compiled.
const POSEIDON_MEASURED_CANDIDATES = 3

# Builds into the function of `call` the candidates `choices` names, by core or unit name
# without the function's.
function poseidon_build!(mod, choices, call, options; split="")
    path, io = mktemp()
    try
        JSON.print(io, Dict("$(call.name)/$k" => v for (k, v) in choices))
        close(io)
        run_pass_pipeline!(
            mod,
            "func.func(poseidon-rewrite{choice=measured choices=\"$path\" " *
            "limb-product-max-terms=$(options.limb_product_max_terms)" *
            (options.precision_units ? " precision-units=true" : "") *
            (isempty(split) ? "" : " split=\"$split\"") * "})",
            "poseidon_rewrite",
        )
    finally
        rm(path; force=true)
    end
    return nothing
end

# For each floating-point result, against the reference `refs`: the relative error of each
# element whose reference is a normal number of its type, a value that is not finite
# counting as an infinite error, and whether it is finite wherever the reference is a
# finite number of its type.
function poseidon_errors(outputs, refs)
    errors = []
    for (y, ref) in zip(outputs, refs)
        T = eltype(y)
        T <: AbstractFloat || continue
        finite, relative = true, Float64[]
        for (yi, ri) in zip(y, ref)
            isfinite(ri) && abs(ri) <= floatmax(T) || continue
            isfinite(yi) || (finite = false)
            abs(ri) >= floatmin(T) || continue
            push!(relative, isfinite(yi) ? Float64(abs(big(yi) - ri) / abs(ri)) : Inf)
        end
        push!(errors, (; finite, relative))
    end
    return errors
end

# A variant is acceptable when each result is finite wherever the reference is, and its
# largest error over the elements the function itself gets finite is no larger than the
# function's; of acceptable variants, the one with the lowest largest error and then the
# lowest mean error is the most accurate.
function poseidon_acceptable(errors, original)
    return all(zip(errors, original)) do (e, o)
        kept = isfinite.(o.relative)
        return e.finite &&
               maximum(e.relative[kept]; init=0.0) <= maximum(o.relative[kept]; init=0.0)
    end
end
function poseidon_score(errors)
    largest = maximum((maximum(e.relative; init=0.0) for e in errors); init=0.0)
    mean = sum(
        (sum(e.relative; init=0.0) / max(length(e.relative), 1) for e in errors); init=0.0
    )
    return (largest, mean)
end

# `poseidon-rewrite` with `choice=measured`: the candidates Herbie gives for each core of the
# function of `call` are compiled into the function and run on the call's arguments, and a
# candidate is kept when it makes the results more accurate against the function evaluated
# in BigFloat (`poseidon_reference`) without making any of them less accurate. At most
# POSEIDON_MEASURED_CANDIDATES candidates of one core are tried at a time, the other cores
# as written; then the cores' winners together, and if that is not acceptable or not more
# accurate than the best winner alone, the winners added one at a time, best first, each
# kept if the whole stays acceptable and improves.
#
# With `options.tolerance`, every program compiled is also timed, and a program is eligible
# when each result is finite wherever the reference is and its largest error is within the
# tolerance. From the most accurate eligible program, each core in turn is given the first
# of its candidates, or the core as written, that is faster alone than its current choice
# alone and keeps the whole eligible, fastest first. The eligible programs are then timed
# together and the fastest is kept; if none is eligible, the most accurate is kept.
function poseidon_measure!(mod, options, profile_file, call)
    tolerance = options.tolerance
    func = poseidon_func(mod, call.name)
    refs = try
        poseidon_reference(func, poseidon_arguments(call, func))
    catch e
        e isa PoseidonNoReference || rethrow()
        error("PoseidonOptions(choice=\"measured\") cannot measure @$(call.name): \
               $(sprint(showerror, e))")
    end
    dir = mktempdir()
    try
        run_pass_pipeline!(
            mod, String(options; profile_file, candidates=dir), "poseidon_rewrite"
        )
        file = joinpath(dir, call.name * ".json")
        isfile(file) || return nothing
        cores = JSON.parsefile(file)
        build!(m, chosen) = begin
            path = joinpath(dir, "choices.json")
            open(io -> JSON.print(io, chosen), path, "w")
            run_pass_pipeline!(
                m,
                "func.func(poseidon-rewrite{choice=measured choices=\"$path\" " *
                "limb-product-max-terms=$(options.limb_product_max_terms)" *
                (options.precision_units ? " precision-units=true" : "") * "})",
                "poseidon_rewrite",
            )
        end
        # With a tolerance: each program measured, by its candidates. A result that is an
        # argument returned as it is would be timed as a copy, which the compiled function
        # does not make, and is exact: those results are left out.
        programs = Dict{Dict{String,String},Any}()
        keep = tolerance === nothing ? nothing : poseidon_computed(func)
        kept_refs = keep === nothing ? refs : refs[keep]
        # The errors of the function's results with the candidates `chosen` built in.
        variant(chosen) = begin
            m = copy(mod)
            program = try
                isempty(chosen) || build!(m, chosen)
                poseidon_executable(m, call; keep)
            finally
                MLIR.IR.dispose(m)
            end
            errors = poseidon_errors(poseidon_results(program, call), kept_refs)
            if tolerance !== nothing
                eligible =
                    all(e -> e.finite, errors) && poseidon_score(errors)[1] <= tolerance
                k, ns = poseidon_time(program, call)
                programs[chosen] = (;
                    chosen,
                    errors,
                    eligible,
                    k,
                    ns,
                    program=eligible ? program : nothing,
                )
            end
            errors
        end
        original = variant(Dict{String,String}())
        compiled = 1
        winners = Pair{String,Tuple}[]
        tried = Dict{String,Vector{String}}()
        for core in sort!(collect(keys(cores)))
            listed = sort(
                cores[core]["candidates"];
                by=c -> (something(c["error"], Inf), something(c["cost"], Inf)),
            )
            exprs = unique(c -> c["expr"], listed)
            # A rule unit lists its candidates rung by rung, and the stable sort keeps
            # that order: a later one is kept only if it measures strictly better.
            cores[core]["start"] === nothing ||
                (exprs = first(exprs, POSEIDON_MEASURED_CANDIDATES))
            tried[core] = [c["expr"] for c in exprs]
            best = nothing
            for c in exprs
                errors = variant(Dict(core => c["expr"]))
                compiled += 1
                acceptable, score = poseidon_acceptable(errors, original), poseidon_score(errors)
                @debug "poseidon-rewrite choice=measured" core c["expr"] acceptable score
                acceptable || continue
                if score < something(best, (; score=poseidon_score(original))).score
                    best = (; expr=c["expr"], score)
                end
            end
            best === nothing || push!(winners, core => (best.expr, best.score))
        end
        sort!(winners; by=w -> w.second[2])
        chosen = Dict(core => expr for (core, (expr, _)) in winners)
        if length(winners) > 1
            errors = variant(chosen)
            compiled += 1
            if !poseidon_acceptable(errors, original) ||
                !(poseidon_score(errors) < poseidon_score(original)) ||
                !(poseidon_score(errors) < winners[1].second[2])
                chosen, score = Dict{String,String}(), poseidon_score(original)
                for (core, (expr, _)) in winners
                    trial = merge(chosen, Dict(core => expr))
                    errors = variant(trial)
                    compiled += 1
                    if poseidon_acceptable(errors, original) &&
                        poseidon_score(errors) < score
                        chosen, score = trial, poseidon_score(errors)
                    end
                end
            end
        end
        if tolerance === nothing
            if options.remark_fpcore
                @info "poseidon-rewrite choice=measured" func = call.name compiled original = poseidon_score(
                    original
                ) kept = chosen
            end
        else
            chosen, timed =
                poseidon_fastest(programs, tried, chosen, call, tolerance) do trial
                    haskey(programs, trial) || (variant(trial); compiled += 1)
                    return programs[trial]
                end
            if options.remark_fpcore
                kept = programs[chosen]
                @info "poseidon-rewrite choice=measured" func = call.name compiled original = poseidon_score(
                    original
                ) tolerance kept = chosen error = poseidon_score(kept.errors)[1] ms =
                    something(get(timed, chosen, nothing), kept.ns) / 1e6 timed = Dict(
                    c => (poseidon_score(programs[c].errors)[1], ns / 1e6) for
                    (c, ns) in timed
                )
            end
        end
        isempty(chosen) || build!(mod, chosen)
        return nothing
    finally
        rm(dir; recursive=true, force=true)
    end
end

# The choice of `choice="measured"` with a tolerance, from the most accurate choice
# `accurate`, the programs measured (`programs`, by their choices) and the candidates of each
# core measured alone (`tried`); `measure(choice)` gives a program's record, measuring it if
# needed. Returns the choice and the times in ns of the programs timed together.
function poseidon_fastest(measure, programs, tried, accurate, call, tolerance)
    eligible = [p for p in values(programs) if p.eligible]
    if isempty(eligible)
        @warn "poseidon-rewrite choice=measured: no program measured for @$(call.name) \
               meets the tolerance; kept the most accurate" tolerance error = poseidon_score(
            programs[accurate].errors
        )[1]
        return accurate, Dict{Dict{String,String},Float64}()
    end
    current = if programs[accurate].eligible
        accurate
    else
        argmin(p -> poseidon_score(p.errors), eligible).chosen
    end
    for core in sort!(collect(keys(tried)))
        alone(expr) =
            programs[expr === nothing ? Dict{String,String}() : Dict(core => expr)].ns
        now = get(current, core, nothing)
        faster = filter(e -> e != now && alone(e) < alone(now), [nothing; tried[core]])
        for expr in sort!(faster; by=alone)
            trial = if expr === nothing
                delete!(Dict{String,String}(current), core)
            else
                merge(Dict{String,String}(current), Dict(core => expr))
            end
            measure(trial).eligible || continue
            current = trial
            break
        end
    end
    pool = [p for p in values(programs) if p.eligible]
    times = poseidon_time_together(pool, call)
    return pool[argmin(times)].chosen, Dict(p.chosen => t for (p, t) in zip(pool, times))
end

function compile_xla(f, args; kwargs...)
    MLIR.IR.@dispose ctx = initialize_reactant_context() begin
        compile_xla(ctx, f, args; kwargs...)
    end
end

Reactant.@annotate "compile $(string(f))" function compile_xla(
    ctx,
    f,
    args;
    before_xla_optimizations::Bool=false,
    client=nothing,
    serializable::Bool=false,
    kwargs...,
)
    client = client !== nothing ? client : XLA.default_backend()

    MLIR.IR.activate(ctx)
    try
        # compile function to MLIR module
        mod = MLIR.IR.Module(MLIR.IR.Location())

        compile_options, kwargs = __get_compile_options_and_kwargs(; kwargs...)

        mlir_fn_res = compile_mlir!(
            mod, f, args, compile_options; runtime=XLA.runtime(client), client, kwargs...
        )

        # Resolve client and device
        client, device = __resolve_device_and_client(
            client, mlir_fn_res.seen_args, mlir_fn_res.linear_args, mlir_fn_res.is_sharded
        )

        # Attach a name, and partitioning attributes to the module
        __add_mhlo_attributes_and_name!(
            mod, f; mlir_fn_res.num_partitions, mlir_fn_res.num_replicas
        )

        # Drop some of our attributes
        run_pass_pipeline!(mod, "drop-unsupported-attributes", "drop_enzymexla_attributes")

        # compile MLIR module to XLA executable
        global_device_ids = collect(Int64, mlir_fn_res.global_device_ids)
        mlir_fn_res.is_sharded && (device = nothing)

        # XLA.compile mutates the module, for serialization we need to keep a copy
        if serializable
            iobuffer = IOBuffer()
            show(IOContext(iobuffer, :debug => true), mod)
            module_string = String(take!(iobuffer))
        else
            module_string = ""
        end

        if before_xla_optimizations
            exec = nothing
            hlo_modules = XLA.HloModule(mod)
        else
            xla_compile_options = XLA.make_compile_options(;
                device_id=if mlir_fn_res.is_sharded
                    -1
                else
                    Int64(XLA.device_ordinal(device))
                end,
                xla_compile_options=compile_options.xla_compile_options,
                num_replicas=mlir_fn_res.num_replicas,
                num_partitions=mlir_fn_res.num_partitions,
                mesh_ids=mlir_fn_res.is_sharded ? global_device_ids : nothing,
                xla_debug_options=compile_options.xla_debug_options,
                xla_executable_build_options=merge(
                    (;
                        use_shardy_partitioner=mlir_fn_res.use_shardy_partitioner,
                        use_spmd_partitioning=mlir_fn_res.is_sharded,
                    ),
                    compile_options.xla_executable_build_options,
                ),
            )

            exec = Reactant.Profiler.@annotate "XLA compile $(string(f))" begin
                XLA.compile(
                    client,
                    mod;
                    compile_options=xla_compile_options,
                    num_outputs=length(mlir_fn_res.linear_results),
                    num_parameters=length(mlir_fn_res.linear_args),
                    mlir_fn_res.is_sharded,
                    mlir_fn_res.num_replicas,
                    mlir_fn_res.num_partitions,
                )
            end
            hlo_modules = XLA.get_hlo_modules(exec)
            hlo_modules = length(hlo_modules) == 1 ? only(hlo_modules) : hlo_modules
        end

        # `MLIR.IR.Module` has no finalizer and XLA doesn't take ownership of it: destroy it
        # explicitly, otherwise the whole module is leaked at every compilation.
        MLIR.IR.dispose(mod)

        return exec, hlo_modules, mlir_fn_res, device, client, module_string
    finally
        MLIR.IR.deactivate(ctx)
    end
end

function initialize_reactant_context()
    ctx = Reactant.ReactantContext()

    max_threads = PARALLEL_COMPILATION_MAX_THREADS[]
    if max_threads > 1
        tp = @something(PARALLEL_COMPILATION_POOL[], MLIR.IR.ThreadPool(; max_threads))
        MLIR.IR.set_thread_pool!(tp; context=ctx)
        PARALLEL_COMPILATION_POOL[] = tp
    end

    return ctx
end

function compile(f, args; kwargs...)
    MLIR.IR.@dispose ctx = initialize_reactant_context() begin
        compile(ctx, f, args; kwargs...)
    end
end

function compile(ctx, f, args; kwargs...)
    compile_options, kwargs = __get_compile_options_and_kwargs(; kwargs...)

    exec, _, mlir_fn_res, device, client, str = compile_xla(
        ctx, f, args; compile_options, kwargs...
    )
    (; linear_args, seen_args, linear_results, preserved_args, concrete_result) =
        mlir_fn_res

    result_stores = Dict{Tuple,Symbol}()
    path_to_shard_info = mlir_fn_res.is_sharded ? Dict{Tuple,Symbol}() : nothing

    global_mesh_expr = if mlir_fn_res.unique_meshes === nothing
        :()
    elseif length(mlir_fn_res.unique_meshes) == 1
        only_mesh = only(mlir_fn_res.unique_meshes)
        :(Sharding.Mesh(
            thunk.global_device_ids, # same as only_mesh.global_device_ids
            0:(length(thunk.global_device_ids) - 1), # same as only_mesh.logical_device_ids
            $(only_mesh.axis_names),
            $(only_mesh.axis_sizes),
        ))
    else
        :(Sharding.Mesh(
            thunk.global_device_ids,
            0:(length(thunk.global_device_ids) - 1),
            (:flat_mesh,),
            (length(thunk.global_device_ids),),
        ))
    end

    ndevices = mlir_fn_res.is_sharded ? length(mlir_fn_res.global_device_ids) : 1

    # generate Julia `Thunk` code
    flatten_arg_names, flatten_code, resharded_inputs = codegen_flatten!(
        linear_args,
        seen_args,
        mlir_fn_res.is_sharded,
        XLA.get_parameter_shardings(exec), # TODO(#2233): use the same workflow as output shardings to parse the tensor sharding attributes directly if possible
        client,
        ndevices,
    )

    concretized_res_names, xla_call_code = codegen_xla_call(
        flatten_arg_names,
        length(linear_results),
        mlir_fn_res.is_sharded,
        ndevices,
        mlir_fn_res.is_pure,
    )

    shard_info_code, optional_shard_info_code, linear_result_shard_info = codegen_shard_info(
        mlir_fn_res.is_sharded,
        length(linear_results),
        linear_results,
        mlir_fn_res.result_shardings,
        exec,
        ndevices,
    )

    unflatten_code, used_shardinfo = codegen_unflatten!(
        linear_args,
        preserved_args,
        concretized_res_names,
        linear_results,
        concrete_result,
        result_stores,
        path_to_shard_info,
        linear_result_shard_info,
        client,
        resharded_inputs;
        concrete_args=mlir_fn_res.fnwrapped ? (f, args...) : args,
    )

    for (i, name) in enumerate(linear_result_shard_info)
        if name in used_shardinfo
            push!(shard_info_code, optional_shard_info_code[i])
        end
    end

    sync_call = if compile_options.sync
        calls = []
        for name in concretized_res_names
            push!(calls, :(XLA.synced_buffer($(name))))
        end
        Expr(:block, calls...)
    else
        :()
    end

    donated_buffers_set = if XLA.runtime(client) isa Val{:PJRT}
        :(Base.IdSet{NTuple{<:Any,XLA.PJRT.Buffer}}())
    else
        :(Base.IdSet{XLA.IFRT.Array}())
    end

    body = quote
        global_mesh = $(global_mesh_expr)
        donated_buffers = $(donated_buffers_set)
        donated_args_mask = thunk.donated_args_mask
        $(flatten_code...)
        $(xla_call_code)
        $(sync_call)
        $(shard_info_code...)
        $(unflatten_code...)
        return result
    end

    if DEBUG_PRINT_CODEGEN[] && Reactant.Distributed.local_rank() == 0
        display(body)
        display(mlir_fn_res.donated_args_mask)
    end

    fname = if body in keys(__thunk_rev_body_cache)
        __thunk_rev_body_cache[body]
    else
        fname2 = gensym(Symbol(Symbol(f), :_reactant))
        __thunk_rev_body_cache[body] = fname2
        __thunk_fwd_body_cache[fname2] = body
        fname2
    end

    return register_thunk(
        f,
        Tuple{map(Core.Typeof, args)...},
        body,
        mlir_fn_res.fnwrapped,
        exec,
        mlir_fn_res.is_sharded ? nothing : device,
        str,
        client,
        mlir_fn_res.global_device_ids,
        mlir_fn_res.donated_args_mask,
        compile_options.sync,
    )
end

for cache_type in (:callcache, :sdycache, :sdygroupidcache, :debugcache)
    activate_fn = Symbol(:activate_, cache_type, :!)
    deactivate_fn = Symbol(:deactivate_, cache_type, :!)
    has_fn = Symbol(:_has_, cache_type)

    @eval begin
        function $(activate_fn)(cache)
            stack = get!(task_local_storage(), $(Meta.quot(cache_type))) do
                return []
            end::Vector
            push!(stack, cache)
            return nothing
        end

        function $(deactivate_fn)(cache)
            cache === last(task_local_storage($(Meta.quot(cache_type)))::Vector) ||
                error("Deactivating wrong cache")
            return pop!(task_local_storage($(Meta.quot(cache_type)))::Vector)
        end

        function $(has_fn)()
            return haskey(task_local_storage(), $(Meta.quot(cache_type))) &&
                   !Base.isempty(task_local_storage($(Meta.quot(cache_type)))::Vector)
        end

        function $(cache_type)(; throw_error::Bool=true)
            if !$(has_fn)()
                throw_error && error("No cache is active")
                return nothing
            end
            return last(task_local_storage($(Meta.quot(cache_type)))::Vector)
        end
    end
end

function default_sdycache()
    return Dict{
        Tuple{AbstractVector{Int},NTuple{<:Any,Symbol},Dims{<:Any}},
        @NamedTuple{
            sym_name::MLIR.IR.Attribute,
            mesh_attr::MLIR.IR.Attribute,
            mesh_op::MLIR.IR.Operation,
            mesh::Sharding.Mesh,
        }
    }()
end

mutable struct SdyGroupIDCounter{T}
    @atomic group_id::T
end

function default_sdygroupidcache()
    return SdyGroupIDCounter{Int}(0), Base.IdDict{Union{TracedRArray,TracedRNumber},Int}()
end

function default_callcache()
    return Dict{
        Vector,
        @NamedTuple{
            f_name::String,
            mlir_result_types::Vector{MLIR.IR.Type},
            traced_result::Any,
            mutated_args::Vector{Int},
            linear_results::Vector{Reactant.TracedType},
            fnwrapped::Bool,
            argprefix::Symbol,
            resprefix::Symbol,
            resargprefix::Symbol,
        }
    }()
end

function default_debugcache()
    return Vector{@NamedTuple{f_name::String, file::String, line::Int64}}(undef, 0)
end

struct LLVMFunc{F,tt}
    f::Union{F,Nothing}
    entry::String
end

function Base.getproperty(f::LLVMFunc{F,tt}, sym::Symbol) where {F,tt}
    if sym === :fun
        f
    else
        Base.getfield(f, sym)
    end
end

# cache of compilation caches, per module: maps compiled kernels (and their call wrappers)
# to the name of the corresponding function in the module
const _llvm_compiler_caches = Dict{MLIR.IR.Module,Dict{Any,String}}()
function llvm_compiler_cache(_mod::MLIR.IR.Module)
    cache = get(_llvm_compiler_caches, _mod, nothing)
    if cache === nothing
        cache = Dict{Any,String}()
        _llvm_compiler_caches[_mod] = cache
    end
    return cache
end

function clear_llvm_compiler_cache!(_mod::MLIR.IR.Module)
    delete!(_llvm_compiler_caches, _mod)
    return nothing
end

end
