# This file contains the MLIR optimization pass logic.

using ..Reactant:
    Reactant, MLIR, OptimizeCommunicationOptions, ShardyPropagationOptions, CompileOptions

const PARALLEL_COMPILATION_MAX_THREADS = Ref{Int}(1)
const PARALLEL_COMPILATION_POOL = Ref{Union{Nothing,MLIR.IR.ThreadPool}}(nothing)

const BFLOAT16_COMPILE_TYPE = Ref{DataType}(Float32)
const CONSTRAIN_LAYOUTS = Ref{Bool}(true)
const DUMP_LLVMIR = Ref{Bool}(false)
const DUMP_FAILED_LOCKSTEP = Ref{Bool}(false)
const OpenMP = Ref{Bool}(true)
const SROA_ATTRIBUTOR = Ref{Union{Bool,Symbol}}(true)
const DEBUG_PROBPROG_DUMP_VALUE = Ref(false)
const DEBUG_PROBPROG_DISABLE_OPT = Ref(true)
const DEBUG_MLIR_DIAGNOSTIC_LEVEL = Ref{MLIR.API.MlirDiagnosticSeverity}(
    MLIR.API.MlirDiagnosticError
)

const WHILE_CONCAT = Ref(false)
const DUS_TO_CONCAT = Ref(false)
const SUM_TO_REDUCEWINDOW = Ref(false)
const SUM_TO_CONV = Ref(false)
const AGGRESSIVE_SUM_TO_CONV = Ref(false)
const AGGRESSIVE_PROPAGATION = Ref(false)
const DUS_SLICE_SIMPLIFY = Ref(true)
const CONCATS_TO_DUS = Ref(false)
# When set, overrides the default `unroll_threshold` of `CompileOptions`
const WHILE_UNROLL_THRESHOLD = Ref{Union{Nothing,Int}}(nothing)
const INTERPRETER_MAX_NUM_REWRITES = Ref(-1)
const INTERPRETER_MAX_ITERATIONS = Ref(-1)

# -1 means unlimited / inherit from the driver, so the option is omitted
function generate_td_pass(patterns::AbstractString)
    opts = "patterns=" * patterns
    if INTERPRETER_MAX_NUM_REWRITES[] != -1
        opts *= " max-num-rewrites=$(INTERPRETER_MAX_NUM_REWRITES[])"
    end
    if INTERPRETER_MAX_ITERATIONS[] != -1
        opts *= " max-iterations=$(INTERPRETER_MAX_ITERATIONS[])"
    end
    return "enzyme-hlo-generate-td{" * opts * "}"
end

function _propagate_direction(sym::Symbol)
    sym === :up && return MLIR.API.ENZYMEXLA_PROPAGATE_UP
    sym === :down && return MLIR.API.ENZYMEXLA_PROPAGATE_DOWN
    return MLIR.API.ENZYMEXLA_PROPAGATE_NONE
end

function _precision_config(prec::Reactant.PrecisionConfig.T)
    prec === Reactant.PrecisionConfig.HIGH && return MLIR.API.ENZYMEXLA_PRECISION_HIGH
    prec === Reactant.PrecisionConfig.HIGHEST && return MLIR.API.ENZYMEXLA_PRECISION_HIGHEST
    return MLIR.API.ENZYMEXLA_PRECISION_DEFAULT
end

function _precision_config(
    prec::Tuple{Reactant.PrecisionConfig.T,Reactant.PrecisionConfig.T}
)
    return _precision_config(Int(prec[1]) >= Int(prec[2]) ? prec[1] : prec[2])
end

function _precision_config(::Nothing)
    return MLIR.API.ENZYMEXLA_PRECISION_DEFAULT
end

# Optimization passes via transform dialect
function optimization_passes(
    compile_options::CompileOptions;
    sroa::Bool=false,
    dus_to_concat::Bool=false,
    recognize_comms::Bool=true,
    lower_comms::Bool=true,
    is_sharded::Bool=false,
    raise_shlo_to_blas_lapack::Bool=true,
    self_to_convolution::Bool=false,
    hlo_opts::Bool=true,
)
    # Build the excluded-passes pointer array. Julia Strings are null-terminated,
    # so unsafe_convert(Cstring, s) gives a stable C pointer while the String is live.
    excl_strs = compile_options.excluded_passes
    excl_cstrs = Cstring[Base.unsafe_convert(Cstring, s) for s in excl_strs]
    excl_ptr = isempty(excl_cstrs) ? Ptr{Cstring}(C_NULL) : pointer(excl_cstrs)

    options = MLIR.API.EnzymeXLATransformPassesOptions(
        compile_options.max_constant_threshold,          # max_constant_threshold
        Int64(compile_options.unroll_threshold),         # while_unroll_threshold
        _propagate_direction(compile_options.reshape_propagate),   # reshape_propagate
        _propagate_direction(compile_options.transpose_propagate), # transpose_propagate
        compile_options.no_nan,                          # no_nan
        compile_options.all_finite,                      # all_finite
        dus_to_concat,                                   # dus_to_concat
        DUS_SLICE_SIMPLIFY[],                            # dus_slice_simplify
        SUM_TO_REDUCEWINDOW[],                           # sum_to_reducewindow
        SUM_TO_CONV[],                                   # sum_to_conv
        AGGRESSIVE_SUM_TO_CONV[],                        # aggressive_sum_to_conv
        _precision_config(Reactant.CONVOLUTION_PRECISION[]), # convolution_precision
        WHILE_CONCAT[],                                  # while_concat
        AGGRESSIVE_PROPAGATION[],                        # aggressive_propagation
        is_sharded,                                      # is_sharded
        raise_shlo_to_blas_lapack,                       # raise_shlo_to_blas_lapack
        recognize_comms,                                 # recognize_comms
        lower_comms,                                     # lower_comms
        self_to_convolution,                             # enable_self_to_convolution_like_passes
        !compile_options.disable_structured_tensors_detection_passes, # enable_structured_tensors_detection_passes
        !compile_options.disable_structured_tensors_passes,          # enable_structured_tensors_passes
        !compile_options.disable_scatter_gather_optimization_passes, # enable_scatter_gather_optimization_passes
        !compile_options.disable_slice_to_batch_passes,              # enable_slice_to_batch_passes
        !compile_options.disable_reduce_slice_fusion_passes,         # enable_reduce_slice_fusion_passes
        !compile_options.disable_concat_to_batch_passes,             # enable_concat_to_batch_passes
        !compile_options.disable_loop_raising_passes,                # enable_loop_raising_passes
        !compile_options.disable_licm_optimization_passes,           # enable_licm_optimization_passes
        Int64(compile_options.loop_unswitch_threshold),              # loop_unswitch_threshold
        !compile_options.disable_pad_optimization_passes,            # enable_pad_optimization_passes
        !compile_options.disable_dot_formation_passes,               # enable_dot_formation_passes
        _precision_config(Reactant.DOT_GENERAL_PRECISION[]),         # dot_general_precision
        Int64(compile_options.max_reused_const_prop_size),           # max_reused_const_prop_size
        excl_ptr,                                                    # excluded_passes
        Csize_t(length(excl_cstrs)),                                 # num_excluded_passes
    )

    main_passes_ptr = Ref{Cstring}()
    lower_passes_ptr = Ref{Cstring}()
    GC.@preserve options excl_strs excl_cstrs begin
        MLIR.API.enzymexlaGetTransformPassesList(
            Ref(options), main_passes_ptr, lower_passes_ptr
        )
    end
    main_passes_str = unsafe_string(main_passes_ptr[])
    lower_passes_str = unsafe_string(lower_passes_ptr[])
    MLIR.API.enzymexlaFreeTransformPassesList(main_passes_ptr[])
    MLIR.API.enzymexlaFreeTransformPassesList(lower_passes_ptr[])
    main_passes_str = replace(main_passes_str, "convert_mul_convert;" => "")
    lower_passes_str = replace(lower_passes_str, "convert_mul_convert;" => "")

    main_passes_str = replace(main_passes_str, "associative_binary_op_reordering<1>;" => "")
    lower_passes_str = replace(
        lower_passes_str, "associative_binary_op_reordering<1>;" => ""
    )

    transform_passes = join(
        [
            generate_td_pass(main_passes_str),
            "transform-interpreter",
            "enzyme-hlo-remove-transform",
        ],
        ",",
    )
    tocombine = ["canonicalize", "cse", "canonicalize"]
    if hlo_opts
        push!(tocombine, transform_passes)
    end
    func_passes = join(tocombine, ",")
    if lower_comms
        func_passes =
            func_passes *
            "," *
            generate_td_pass(lower_passes_str) *
            ",transform-interpreter,enzyme-hlo-remove-transform"
    end
    if CONCATS_TO_DUS[] && hlo_opts
        func_passes *=
            "," *
            generate_td_pass("concat_to_onedim_dus") *
            ",transform-interpreter,enzyme-hlo-remove-transform"
    end
    passes = String[]
    if compile_options.inline
        push!(passes, "inline{default-pipeline=canonicalize max-iterations=4}")
    end
    if sroa
        push!(passes, "propagate-constant-bounds")

        first_sroa_attributor =
            if SROA_ATTRIBUTOR[] === true || SROA_ATTRIBUTOR[] === :first_sroa_only
                "attributor=true"
            elseif SROA_ATTRIBUTOR[] === false
                "attributor=false"
            else
                error(
                    "invalid SROA_ATTRIBUTOR[] value. supported: true, false and :first_sroa_only (got $(SROA_ATTRIBUTOR[]))",
                )
            end

        second_sroa_attributor = if SROA_ATTRIBUTOR[] === true
            "attributor=true"
        else
            "attributor=false"
        end

        if DUMP_LLVMIR[]
            push!(
                passes,
                "sroa-wrappers{dump_prellvm=true dump_postllvm=true instcombine=false instsimplify=true $first_sroa_attributor}",
            )
        else
            push!(
                passes,
                "sroa-wrappers{instcombine=false instsimplify=true $first_sroa_attributor}",
            )
        end
        push!(passes, "canonicalize")
        push!(
            passes,
            "sroa-wrappers{instcombine=false instsimplify=true $second_sroa_attributor}",
        )
        push!(passes, "libdevice-funcs-raise")
        push!(passes, "canonicalize")
        push!(passes, "remove-duplicate-func-def")
    end
    push!(passes, func_passes)
    return join(passes, ',')
end

# TODO(#2251) we want to be able to run the more advanced passes via transform dialect as an enzyme intermediate
# However, this errs as we cannot attach the transform with to the funcop itself [as we run a functionpass].
const enzyme_pass::String = "enzyme{postpasses=\"arith-raise{stablehlo=true},enzyme-batch-to-stablehlo,canonicalize,cse,canonicalize,remove-unnecessary-enzyme-ops,enzyme-simplify-math,canonicalize,cse,canonicalize,arith-raise{stablehlo=true}\"}"

function impulse_pass(;
    debug_dump::Bool=DEBUG_PROBPROG_DUMP_VALUE[],
    disable_optimizations::Bool=DEBUG_PROBPROG_DISABLE_OPT[],
)
    if !disable_optimizations
        # TODO(#2063): Add impulse optimization passes
    end
    return "expand-impulse{debug-dump=$debug_dump postpasses=\"arith-raise{stablehlo=true}\"}"
end

# ── run! wrapper ─────────────────────────────────────────────────────────────

# Wraps MLIR.IR.run! to capture diagnostics.
# On failure: throws CompilationError containing all diagnostics.
# On success: prints any non-remark diagnostics to stderr using the same format.
function run!(pm::MLIR.IR.PassManager, op, key::String="")
    diagnostics = DiagnosticMessage[]
    handler =
        MLIR.IR.attach_diagnostic_handler!(; context=MLIR.IR.current_context()) do diag
            severity = MLIR.IR.severity(diag)
            severity > DEBUG_MLIR_DIAGNOSTIC_LEVEL[] && return false
            push!(
                diagnostics,
                DiagnosticMessage(
                    severity,
                    _sprint_diagnostic(diag),
                    _collect_location_frames(MLIR.IR.location(diag)),
                ),
            )
            return true  # consume the diagnostic
        end
    result = try
        MLIR.IR.run!(pm, op, key)
    catch
        throw(CompilationError(key, diagnostics))
    finally
        MLIR.IR.detach_diagnostic_handler!(handler)
    end
    isempty(diagnostics) || _print_diagnostics(stderr, diagnostics)
    return result
end

function run_pass_pipeline!(mod, pass_pipeline, key=""; enable_verifier=true)
    pm = MLIR.IR.PassManager()
    id = nothing
    try
        MLIR.API.mlirPassManagerEnableXLATraceTiming(pm)
        MLIR.IR.enable_verifier!(pm, enable_verifier)
        opm = MLIR.IR.OpPassManager(pm)
        MLIR.IR.add_pipeline!(opm, pass_pipeline)
        id = Reactant.Profiler.profiler_activity_start(
            "run_pass_pipeline! $key", Reactant.Profiler.TRACE_ME_LEVEL_CRITICAL
        )
        run!(pm, MLIR.IR.Operation(mod), key)
    finally
        !isnothing(id) && Reactant.Profiler.profiler_activity_end(id)
        MLIR.IR.dispose(pm)
    end
    return mod
end

function run_pass_pipeline!(
    mod, propagation_options::ShardyPropagationOptions; enable_verifier=true
)
    MLIR.IR.@dispose pm = MLIR.IR.PassManager() begin
        MLIR.IR.enable_verifier!(pm, enable_verifier)
        opm = MLIR.IR.OpPassManager(pm)
        MLIR.API.addSdyPropagationPipeline(
            opm,
            propagation_options.keep_sharding_rules,
            propagation_options.conservative_propagation,
            propagation_options.debug_sharding_origins,
            propagation_options.debug_propagation_edge_sharding,
            propagation_options.skip_convert_to_reshard,
            propagation_options.skip_inline,
            propagation_options.enable_insert_explicit_collectives,
        )
        run!(pm, mod, "sdy_prop")
    end
    return mod
end

function create_pass_failure_zip(f, args)
    try
        # Create a temporary directory for the files
        temp_dir = mktempdir(; prefix="reactant_failure_", cleanup=false)

        function_name = string(f)
        function_name = replace(function_name, "!" => "_")
        Reactant.Serialization.export_to_reactant_script(
            f,
            args...;
            function_name,
            output_dir=temp_dir,
            compile_options=Reactant.CompileOptions(; optimization_passes=:none),
            try_zip_on_failure=false,
        )

        # Create the zip file
        zip_path = temp_dir * ".zip"
        temp_files = readdir(temp_dir; join=true)
        run(pipeline(`$(p7zip()) a -tzip $zip_path $temp_files`, devnull))

        return zip_path
    catch e
        @error "Failed to create debug zip file" exception = e
        return nothing
    end
end

# helper for debug purposes: String -> Text
function run_pass_pipeline_on_source(source, pass_pipeline; enable_verifier=true)
    return MLIR.IR.@with_context Reactant.ReactantContext() begin
        mod = parse(MLIR.IR.Module, source)
        run_pass_pipeline!(mod, pass_pipeline; enable_verifier)
        MLIR.IR.verifyall(MLIR.IR.Operation(mod); debug=true)
        Text(repr(mod))
    end
end

function __get_compile_options_and_kwargs(;
    compile_options::Union{Missing,CompileOptions}=missing,
    optimize::Union{Bool,Symbol,String}=true,
    no_nan::Bool=false,
    all_finite::Bool=false,
    inline::Bool=true,
    transpose_propagate::Symbol=:up,
    reshape_propagate::Symbol=:up,
    max_constant_threshold::Int=1024,
    raise::Union{Bool,String}=false,
    raise_first::Bool=false,
    raise_options::Reactant.RaiseOptions=Reactant.RaiseOptions(),
    legalize_chlo_to_stablehlo::Bool=false,
    cudnn_hlo_optimize::Bool=false,
    shardy_passes::Union{Symbol,ShardyPropagationOptions}=:post_sdy_propagation,
    optimize_then_pad::Bool=true,
    optimize_communications::Union{Bool,OptimizeCommunicationOptions}=true,
    update_non_divisible_input_output_shardings::Union{Nothing,Bool}=nothing,
    assert_nonallocating::Bool=false,
    donated_args::Symbol=:auto,
    sync::Bool=false,
    xla_debug_options=(;),
    xla_executable_build_options=(;),
    xla_compile_options=(;),
    strip=:all,
    strip_llvm_debuginfo=false,
    speculate_partial_ifs=false,
    kwargs...,
)
    return (
        Reactant.__compile_options_from_kwargs(;
            compile_options,
            optimize,
            no_nan,
            all_finite,
            inline,
            transpose_propagate,
            reshape_propagate,
            max_constant_threshold,
            raise,
            raise_first,
            raise_options,
            legalize_chlo_to_stablehlo,
            cudnn_hlo_optimize,
            shardy_passes,
            optimize_then_pad,
            optimize_communications,
            update_non_divisible_input_output_shardings,
            assert_nonallocating,
            donated_args,
            sync,
            xla_debug_options,
            xla_executable_build_options,
            xla_compile_options,
            strip,
            strip_llvm_debuginfo,
            speculate_partial_ifs,
        ),
        kwargs,
    )
end

function get_optimize_comms_passes(options::Bool)
    if !options
        return [
            generate_td_pass(
                "lower_rotate;lower_wrap;lower_extend;lower_updatewithoutcorners"
            ),
            "transform-interpreter",
            "enzyme-hlo-remove-transform",
        ]
    end
    return get_optimize_comms_passes(OptimizeCommunicationOptions())
end

function get_optimize_comms_passes(options::OptimizeCommunicationOptions)
    options_str = String(options)
    res = [
        generate_td_pass(
            "concat_to_onedim_dus;concat_to_onedim_dusslice;concatreshape_to_onedim_dus"
        ),
        "transform-interpreter",
        "enzyme-hlo-remove-transform",
    ]
    if options.dus_sink_slices_comm > 0
        # Runs on the plain slices, before they are grouped into multislices: the slices
        # feeding the update of a DUS on a sharded dimension are moved down to the DUS.
        early = (:dus_sink_slices_comm, :dus_sink_slices_max_extra_percent)
        push!(
            res,
            "optimize-communication{" *
            join(
                [
                    "$(f)=$(f in early ? getfield(options, f) : 0)" for
                    f in fieldnames(OptimizeCommunicationOptions)
                ],
                " ",
            ) *
            " dus_of_concat_slices=0 reorder_associative=0}",
        )
    end
    append!(
        res,
        [
            # `slice_rotate` hoists a rotation above the slices of its operand, so that the
            # rotations of one field by several amounts, which the main pipeline's slice
            # propagation leaves on separate slices of it, are grouped by the recognizer
            # that follows into one exchange per field and direction.
            generate_td_pass(
                "slice_rotate;reshape_to_broadcast;recognize_multirotate;use_multirotate_neutral_result;recognize_multislice",
            ),
            "transform-interpreter",
            "enzyme-hlo-remove-transform",
            options_str,
            generate_td_pass(
                "lower_rotate;lower_wrap;lower_extend;lower_updatewithoutcorners;lower_multislice",
            ),
            "transform-interpreter",
            "enzyme-hlo-remove-transform",
            options_str,
        ],
    )
    return res
end

const SDY_COLLECTIVE_OPS = (
    "sdy.all_gather",
    "sdy.all_reduce",
    "sdy.all_slice",
    "sdy.all_to_all",
    "sdy.collective_permute",
    "sdy.reduce_scatter",
)

# Whether `op`, or an operation nested in it, is a Shardy collective.
function has_sdy_collectives(op::MLIR.IR.Operation)
    MLIR.IR.name(op) in SDY_COLLECTIVE_OPS && return true
    for region in op, block in region, nested in block
        has_sdy_collectives(nested) && return true
    end
    return false
end

function _sref_startswith(sref::MLIR.API.MlirStringRef, prefix::String)
    n = sizeof(prefix)
    sref.length < n && return false
    ptr = Ptr{UInt8}(pointer(sref.data))
    @inbounds for i in 1:n
        unsafe_load(ptr, i) == codeunit(prefix, i) || return false
    end
    return true
end

function _is_triton_custom_call(op::MLIR.IR.Operation)
    attr = MLIR.IR.getattr(op, "call_target_name")
    attr === nothing && return false
    MLIR.API.mlirAttributeIsAString(attr) || return false
    sref = MLIR.API.mlirStringAttrGetValue(attr)
    return (
        sref.length == sizeof("triton_kernel_call") &&
        _sref_startswith(sref, "triton_kernel_call")
    ) || (
        sref.length == sizeof("__gpu\$xla.gpu.triton") &&
        _sref_startswith(sref, "__gpu\$xla.gpu.triton")
    )
end

mutable struct PrePipelineOpFlags
    has_triton_custom_call::Bool
    has_enzyme_batch::Bool
    has_enzyme_ad::Bool
end

function _scan_pre_pipeline_ops!(
    flags::PrePipelineOpFlags,
    op::MLIR.IR.Operation,
    enzyme_batch_id::MLIR.API.MlirIdentifier,
    custom_call_id::MLIR.API.MlirIdentifier,
)
    id = MLIR.API.mlirOperationGetName(op)
    is_batch = MLIR.API.mlirIdentifierEqual(id, enzyme_batch_id)
    if is_batch
        flags.has_enzyme_batch = true
    elseif !flags.has_enzyme_ad &&
        _sref_startswith(MLIR.API.mlirIdentifierStr(id), "enzyme.")
        flags.has_enzyme_ad = true
    elseif !flags.has_triton_custom_call &&
        MLIR.API.mlirIdentifierEqual(id, custom_call_id) &&
        _is_triton_custom_call(op)
        flags.has_triton_custom_call = true
    end
    if flags.has_triton_custom_call && flags.has_enzyme_batch && flags.has_enzyme_ad
        return nothing
    end
    for region in op, block in region, nested in block
        _scan_pre_pipeline_ops!(flags, nested, enzyme_batch_id, custom_call_id)
        if flags.has_triton_custom_call && flags.has_enzyme_batch && flags.has_enzyme_ad
            return nothing
        end
    end
    return nothing
end

function scan_pre_pipeline_ops(root::MLIR.IR.Operation)
    ctx = MLIR.IR.context(root)
    enzyme_batch_id = MLIR.API.mlirIdentifierGet(ctx, "enzyme.batch")
    custom_call_id = MLIR.API.mlirIdentifierGet(ctx, "stablehlo.custom_call")
    flags = PrePipelineOpFlags(false, false, false)
    _scan_pre_pipeline_ops!(flags, root, enzyme_batch_id, custom_call_id)
    return flags
end

mutable struct PostPipelineOpFlags
    has_transpose::Bool
    has_reshape::Bool
    has_triton_ext::Bool
end

function _scan_post_pipeline_ops!(
    flags::PostPipelineOpFlags,
    op::MLIR.IR.Operation,
    transpose_id::MLIR.API.MlirIdentifier,
    reshape_id::MLIR.API.MlirIdentifier,
)
    id = MLIR.API.mlirOperationGetName(op)
    if !flags.has_transpose && MLIR.API.mlirIdentifierEqual(id, transpose_id)
        flags.has_transpose = true
    elseif !flags.has_reshape && MLIR.API.mlirIdentifierEqual(id, reshape_id)
        flags.has_reshape = true
    elseif !flags.has_triton_ext &&
        _sref_startswith(MLIR.API.mlirIdentifierStr(id), "triton_ext.")
        flags.has_triton_ext = true
    end
    if flags.has_transpose && flags.has_reshape && flags.has_triton_ext
        return nothing
    end
    for region in op, block in region, nested in block
        _scan_post_pipeline_ops!(flags, nested, transpose_id, reshape_id)
        if flags.has_transpose && flags.has_reshape && flags.has_triton_ext
            return nothing
        end
    end
    return nothing
end

function scan_post_pipeline_ops(root::MLIR.IR.Operation)
    ctx = MLIR.IR.context(root)
    transpose_id = MLIR.API.mlirIdentifierGet(ctx, "stablehlo.transpose")
    reshape_id = MLIR.API.mlirIdentifierGet(ctx, "stablehlo.reshape")
    flags = PostPipelineOpFlags(false, false, false)
    _scan_post_pipeline_ops!(flags, root, transpose_id, reshape_id)
    return flags
end

# Rewrites each `mhlo.copy` in `op` into the `stablehlo.custom_call @Sharding` that carries
# its sharding in StableHLO.
function replace_sharding_mhlo_copies!(op::MLIR.IR.Operation)
    for region in op, block in region, nested in collect(block)
        if MLIR.IR.name(nested) != "mhlo.copy"
            replace_sharding_mhlo_copies!(nested)
            continue
        end
        result = MLIR.IR.result(nested)
        custom_call = MLIR.IR.create_operation_common(
            "stablehlo.custom_call",
            MLIR.IR.location(nested);
            operands=[MLIR.IR.operand(nested)],
            results=[MLIR.IR.type(result)],
            attributes=[
                MLIR.IR.NamedAttribute("call_target_name", "Sharding")
                [MLIR.IR.getattr(nested, i) for i in 1:MLIR.IR.nattrs(nested)]
            ],
        )
        MLIR.IR.insert_before!(block, nested, custom_call)
        MLIR.API.mlirValueReplaceAllUsesOfWith(result, MLIR.IR.result(custom_call))
        MLIR.IR.dispose(nested)
    end
    return nothing
end

# Exports the Shardy shardings of `mod` to MHLO shardings. The export pipeline carries a
# sharding constraint, a reshard or a collective as an `mhlo.copy`, which a PJRT plugin
# that serializes the module to StableHLO (such as TPU) fails to legalize. Its
# `keep-hlo-sharding-constraints` option emits `@Sharding` custom calls instead, but not
# for collectives, so every copy is rewritten here.
function export_sdy_to_stablehlo!(mod::MLIR.IR.Module, name::AbstractString)
    run_pass_pipeline!(mod, "xla-sdy-stablehlo-export-pipeline", name)
    replace_sharding_mhlo_copies!(MLIR.IR.Operation(mod))
    return nothing
end

function get_stablehlo_to_hlo_passes(; stablehlo_to_mhlo::Bool=true)
    passes = (
        "func.func(stablehlo-ext-chlo-recompose-ops)",
        "symbol-dce",
        "func.func(chlo-legalize-to-high-level-mhlo)",
        "func.func(chlo-legalize-to-stablehlo)",
    )
    if stablehlo_to_mhlo
        passes = (passes..., "stablehlo-legalize-to-hlo")
    end
    passes = (
        passes..., "canonicalize", "func.func(stablehlo-ext-sink-constants-to-control-flow)"
    )
    return passes
end
