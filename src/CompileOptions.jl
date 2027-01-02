@kwdef struct MultiFloatOptions
    source::String = "f64"
    target::String = "f32"
    dimension::String = "first"
    limbs::Int = 2
end

function Base.String(options::MultiFloatOptions)
    return (
        "multi-float-conversion{source-type=$(options.source) target-type=$(options.target) concat-dimension=$(options.dimension) expansion-size=$(options.limbs)}"
    )
end

"""
    PoseidonOptions(; herbie_results="", run_herbie=false, profile=run_herbie, ...)

Options of Poseidon's `poseidon-rewrite` pass, which replaces chains of elementwise
floating-point ops with more accurate expressions found by Herbie. Herbie's answers are
read from `herbie_results`, a `results.json` of an earlier run, or Herbie is run when
`run_herbie` is set (`herbie_binary` names it).

With `profile`, the function is first run on the arguments it is compiled for, to measure
the range of each input of each chain and, by reverse-mode differentiation, the
sensitivity of the function's results to each chain output. Herbie is asked to be accurate
over those ranges, and a chain output that no result depends on is left as is
(`profile_file` names such a profile instead). `choice` is how a rewrite is chosen among
the candidates: `"most-accurate"` by Herbie's error estimate, or `"random"`, drawn from
`seed`. With `remark_fpcore`, each chain output's FPCore expression and sensitivity are
reported as MLIR remarks. The other fields are the pass's options of the same name. The
pass runs after full optimization (`optimize=:all`) and before any MultiFloat conversion.
"""
@kwdef struct PoseidonOptions
    herbie_results::String = ""
    run_herbie::Bool = false
    profile::Bool = run_herbie
    profile_file::String = ""
    choice::String = "most-accurate"
    remark_fpcore::Bool = false
    herbie_binary::String = ""
    herbie_platform::String = ""
    herbie_timeout::Int = 1800
    herbie_threads::Int = 8
    herbie_seed::Int = 239778888
    herbie_cache::String = "./.poseidon"
    seed::Int = 0
end

function Base.String(options::PoseidonOptions; profile_file::String=options.profile_file)
    return (
        "func.func(poseidon-rewrite{herbie-results=\"$(options.herbie_results)\" " *
        "run-herbie=$(options.run_herbie) profile=\"$(profile_file)\" " *
        "choice=$(options.choice) remark-fpcore=$(options.remark_fpcore) " *
        "herbie-binary=\"$(options.herbie_binary)\" " *
        "herbie-platform=\"$(options.herbie_platform)\" " *
        "herbie-timeout=$(options.herbie_timeout) " *
        "herbie-threads=$(options.herbie_threads) " *
        "herbie-seed=$(options.herbie_seed) herbie-cache=\"$(options.herbie_cache)\" " *
        "seed=$(options.seed)})"
    )
end

# TODO(#2265): document these options at some point
"""
    OptimizeCommunicationOptions

Fine-grained control over the optimization passes that rewrite ops to minimize collective
communication.
"""
@kwdef struct OptimizeCommunicationOptions
    periodic_concat::Int = 0
    rotate_comm::Int = 0
    rotate_to_pad_comm::Int = 0
    wrap_comm::Int = 0
    extend_comm::Int = 0
    dus_to_pad_manual_comp_comm::Int = 0 # 2
    dus_to_pad_comm::Int = 0
    # The slices feeding the update of a DUS on a sharded dimension are moved down to the
    # DUS: the update is recomputed at the full extent (the discarded part bounded by
    # `dus_sink_slices_max_extra_percent` of the window), leaving a DUS of a slice at its
    # own window, which XLA partitions without communication, instead of a halo exchange
    # per slice the update was narrowed to.
    dus_sink_slices_comm::Int = 1
    dus_sink_slices_max_extra_percent::Int = 100
    concat_two_operands_comm::Int = 0
    concat_to_pad_comm::Int = 0
    concat_to_dus::Int = 1
    extend_to_pad_comm::Int = 0
    extend_to_pad_comm2::Int = 1
    wrap_to_pad_comm::Int = 0
    rotate_spmd::Int = 1
    multirotate_spmd::Int = 0
    wrap_to_rotate::Int = 0
    updatewithoutcorners_to_select::Int = 1
    multirotate_custom_call::Int = 1
    multislice_custom_call::Int = 1
    wrap_custom_call::Int = 1
end

function Base.String(options::OptimizeCommunicationOptions)
    return (
        "optimize-communication{" *
        join(["$(f)=$(getfield(options, f))" for f in fieldnames(typeof(options))], " ") *
        "}"
    )
end

"""
    CommOptions

Fine-grained control over the optimization and lowering passes related to the `comm` dialect.

## Options

  - `lowering_target::Symbol`: the target backend for the communication operations. Valid values are `:jit` (default) and `:ffi`.
    `:jit` lowers ops to `enzymexla.jit_call` ops, while `:ffi` lowers ops to `stablehlo.custom_call` ops.
  - `legalize_mpi_to_nccl::Bool`: whether to legalize `comm.mpi` ops to `comm.nccl` ops when backend is CUDA.
    Defaults to `true`.
"""
@kwdef struct CommOptions
    lowering_target::Symbol = :jit
    legalize_mpi_to_nccl::Bool = true
end

"""
    ShardyPropagationOptions

Fine-grained control over the sharding propagation pipeline. For more information on
sharding propagation, see the
[Shardy Docs](https://openxla.org/shardy/sdy_propagation_passes).

## Options

  - `keep_sharding_rules::Bool`: whether to keep existing and created op sharding rules.
  - `conservative_propagation::Bool`: whether to disallow split axes and non-divisible
    sharding axes during propagation.
  - `debug_sharding_origins::Bool`: whether to save information about the origin of a
    sharding on the MLIR module. These would be the shardings on the function inputs,
    outputs, sharding constraints and manual computations before propagation.
  - `debug_propagation_edge_sharding::Bool`: whether to save information about the edge
    source of a sharding on the MLIR module. These are what operand/result introduced a
    sharding on some op result.
  - `skip_convert_to_reshard::Bool`
  - `skip_inline::Bool`
  - `enable_insert_explicit_collectives::Bool`: whether to insert explicit collectives
    for sharding propagation. This is useful for debugging and checking the location of
    the communication ops.
"""
@kwdef struct ShardyPropagationOptions
    keep_sharding_rules::Bool = false
    conservative_propagation::Bool = false
    debug_sharding_origins::Bool = false
    debug_propagation_edge_sharding::Bool = false
    skip_convert_to_reshard::Bool = false
    skip_inline::Bool = false
    enable_insert_explicit_collectives::Bool = false
end

"""
    RaiseOptions

Options forwarded to the `raise-affine-to-stablehlo` pass. They are only used by the
default raising pipeline, i.e. when `raise=true` (a custom pipeline given as a `String`
to `raise` ignores them).

## Options

  - `prefer_while_raising::Bool`: raise loops with a sequential dependence to
    `stablehlo.while` instead of unrolling them. Keeping the loop rolled makes the module
    size (and compile time) independent of the trip count, at the cost of possibly slower
    or more memory hungry code. (Default: `false`).
  - `unroll_budget::Int`: when `prefer_while_raising` is `false`, a loop with constant
    bounds is still raised to `stablehlo.while` instead of being unrolled if its unrolled
    op count would exceed this budget. `-1` disables the budget. (Default: `65536`).
  - `enable_lockstep_for::Bool`: whether to enable lockstep raising of `for` loops.
    (Default: `true`).
"""
@kwdef struct RaiseOptions
    prefer_while_raising::Bool = false
    unroll_budget::Int = 65536
    enable_lockstep_for::Bool = true
end

function raise_affine_to_stablehlo_options(options::RaiseOptions)
    return join(["$(f)=$(getfield(options, f))" for f in fieldnames(RaiseOptions)], " ")
end

"""
    CompileOptions

Fine-grained control over the compilation options for the Reactant compiler.

## Controlling Optimization Passes

  - `optimization_passes`: Optimizations passes to run on the traced MLIR code. Valid types
    of values are:
    - Bool (true/false): whether to run the optimization passes or not. Defaults to `true`.
    - String: a custom string with the passes to run. The string should be a comma-separated
      list of MLIR passes. For example, `"canonicalize,enzyme-hlo-opt"`.
    - Symbol: a predefined set of passes to run. Valid options are:
       1. `:all`: Default set of optimization passes. The exact set of passes are not fixed
          and may change in future versions of Reactant. It is recommended to use this
          option for most users.
       2. `:none`: No optimization passes will be run.
       3. `:kernelad`: Same as `:all`, but kernel calls are exposed to Enzyme as
          `gpu_wrapper` regions containing `affine.parallel` loops so that they can be
          differentiated, and compiled as JIT calls after differentiation.
       4.  Other predefined options are: `:before_kernel`, `:before_jit`, `:before_raise`,
          `:before_enzyme`, `:after_enzyme`, `:just_batch`, `:canonicalize`, `:only_enzyme`.
  - `no_nan`: If `true`, the optimization passes will assume that the function does not
    produce NaN values. This can lead to more aggressive optimizations **(and potentially
    incorrect results if the function does produce NaN values)**.
  - `all_finite`: If `true`, the optimization passes will assume that the function does not
    produce Inf or -Inf values. This can lead to more aggressive optimizations **(and
    potentially incorrect results if the function does produce Inf or -Inf values)**.
  - `transpose_propagate`: If `:up`, `stablehlo.transpose` operations will be
    propagated up the computation graph. If `:down`, they will be propagated down. Defaults
    to `:up`.
  - `reshape_propagate`: If `:up`, `stablehlo.reshape` operations will be propagated up
    the computation graph. If `:down`, they will be propagated down. Defaults to `:up`.
  - `max_constant_threshold`: If the number of elements in a constant is greater than this
    threshold (for a non-splatted constant), we will throw an error.
  - `inline`: If `true`, all functions will be inlined. (Default: `true`).

## Raising Options

  - `raise`: If `true`, the function will be compiled with the raising pass, which raises
    CUDA and KernelAbstractions kernels to HLO. Defaults to `false`, but is automatically
    activated if the inputs are sharded.
  - `raise_first`: If `true`, the raising pass will be run before the optimization passes.
    Defaults to `false`.
  - `raise_options`: [`RaiseOptions`](@ref) forwarded to the `raise-affine-to-stablehlo`
    pass. Only used when `raise=true`.

## Dialect Specific Options

  - `legalize_chlo_to_stablehlo`: If `true`, `chlo` dialect ops will be converted to
    `stablehlo` ops. (Default: `false`).

## Backend Specific Options

### Only for CUDA backend

  - `cudnn_hlo_optimize`: Run cuDNN specific HLO optimizations. This is only relevant for
    GPU backends and is `false` by default. **Experimental and not heavily tested.**

## Sharding Options

  - `shardy_passes`: Defaults to `:post_sdy_propagation`. Other options are:
    - `:none`: No sharding passes will be run. Shardy + MHLO shardings are handled by XLA.
    - `:post_sdy_propagation`: Runs the Shardy propagation passes. MHLO shardings are
      handled by XLA, unless propagation leaves a reshard in the module; the shardings
      are then exported to MHLO as with `:to_mhlo_shardings`.
    - [`ShardyPropagationOptions`](@ref): Custom sharding propagation options.
      MHLO shardings are handled by XLA.
    - `:to_mhlo_shardings`: Runs the Shardy propagation passes and then exports the
      shardings to MHLO. All passes are run via MLIR pass pipeline and don't involve XLA.
  - `optimize_then_pad`: If `true`, the function will be optimized before padding (for
    non-divisible sharding axes) is applied. Defaults to `true`. _(Only for Sharded Inputs)_
  - `optimize_communications`: If `true`, additional passes for optimizing communication
    in sharded computations will be run. Defaults to `true`. _(Only for Sharded Inputs)_
  - `update_non_divisible_input_output_shardings`: Whether Shardy's textual
    `sdy-propagation-pipeline` (`:post_sdy_propagation`, `:to_mhlo_shardings`) truncates
    non-divisible input and output shardings to evenly divisible sub-axes. Defaults to
    `nothing`, which disables truncation (`false`) on IFRT (where padded shards are
    supported) and keeps truncation enabled (`true`) on PJRT. Has no effect for
    `shardy_passes = :none` (where XLA runs propagation) or `ShardyPropagationOptions`
    (which delegates to `MLIR.API.addSdyPropagationPipeline` using Shardy's default
    `true`; explicitly passing `false` with `ShardyPropagationOptions` throws an
    `ArgumentError`). _(Only for Sharded Inputs)_

## Julia Codegen Options

  - `donated_args`: If `:auto`, the function will automatically donate the arguments that
    are not preserved in the function body. If `:none`, no arguments will be donated.
    Defaults to `:auto`.
  - `assert_nonallocating`: If `true`, we make sure that no new buffers are
    returned by the function. Any buffer returned must be donated from the inputs. Defaults
    to `false`.
  - `sync`: Reactant computations are asynchronous by default. If `true`, the computation
    will be executed synchronously, blocking till the computation is complete. This is
    recommended when benchmarking.

# Extended Help

## Internal XLA Options

!!! warning

    We have limited control over these options (in terms of semantic versioning) since
    they are tied to XLA upstream.

  - `xla_executable_build_options`: XLA executable build options. Additional options
    that are passed to ExecutableBuildOptionsProto.
  - `xla_compile_options`: XLA compile options. Additional options that are passed to
    CompileOptionsProto.
  - `xla_debug_options`: XLA debug options. Additional options that are passed to
    DebugOptionsProto.

## Private Options

!!! warning

    These options are not part of the public API and are subject to change without any
    notice or deprecation cycle.

  - `disable_scatter_gather_optimization_passes`: Disables the scatter-gather
    optimization passes. (Default: `false`).
  - `disable_pad_optimization_passes`: Disables the pad optimization passes. This is
    `false` by default.
  - `disable_dot_formation_passes`: Disables turning contractions written as
    `reduce(mul)` into `dot_general`. On GPU, small contractions can run faster as fused
    reductions. (Default: `false`).
  - `max_reused_const_prop_size`: Constant propagation folds an op whose non-splat
    constant operand has other users (so the folded constant is added beside it) only when
    the result has at most this many elements, e.g. small index and mask computations. `0`
    folds such an op only when a non-splat operand dies with it. (Default: `1024`).
  - `disable_licm_optimization_passes`: Disables the Loop Invariant Code Motion (LICM)
    optimization passes. (Default: `false`).
  - `unroll_threshold`: Maximum trip count of a `stablehlo.while` loop that will be
    fully unrolled by the `while_unroll` pattern. (Default:
    `Reactant.Compiler.WHILE_UNROLL_THRESHOLD[]` if set, otherwise `4`).
  - `loop_unswitch_threshold`: Threshold passed to the `loop_unswitch` pattern inside the
    LICM pass group. A negative value disables the pattern entirely. (Default: `10`).
  - `excluded_passes`: A list of pass base-names (e.g. `["loop_unswitch"]`) that should be
    omitted from the generated pass pipeline. (Default: `String[]`).
  - `disable_reduce_slice_fusion_passes`: Disables fusion of slice elementwise and reduce
    operations. (Default `false`).
  - `disable_slice_to_batch_passes`: Disables the slice to batch fusion optimization passes.
    (Default: `true`). _(Note that this is generally an expensive pass to run)_
  - `disable_concat_to_batch_passes`: Disables concatenate to batch fusion passes.
    (Default: `false`).
  - `disable_loop_raising_passes`: Disables raising passes for `stablehlo.while`.
    (Default: `false`).
  - `disable_structured_tensors_detection_passes`: Disables structured tensors detection
    passes. (Default `true`).
  - `disable_structured_tensors_passes`: Disables structured tensors optimization passes.
    (Default `false`).
  - `strip_llvm_debuginfo`: Removes LLVM debug info from the generated IR.
  - `speculate_partial_ifs`: Speculatively execute partial `if` conditions in the
    `canonicalize-loops` pass. (Default `false`).
"""
struct CompileOptions
    optimization_passes::Union{Symbol,String}
    no_nan::Bool
    all_finite::Bool
    inline::Bool
    transpose_propagate::Symbol
    reshape_propagate::Symbol
    max_constant_threshold::Int
    # Raising options
    raise::Union{Bool,String}
    raise_first::Bool
    raise_options::RaiseOptions
    # dialect specific options
    legalize_chlo_to_stablehlo::Bool
    # backend specific options
    cudnn_hlo_optimize::Bool
    # comm dialect (MPI, NCCL, etc.) options
    comm_options::CommOptions
    # sharding options
    shardy_passes::Union{Symbol,ShardyPropagationOptions}
    optimize_then_pad::Bool
    optimize_communications::Union{Bool,OptimizeCommunicationOptions}
    update_non_divisible_input_output_shardings::Union{Nothing,Bool}
    # triton_options
    raise_triton_custom_call::Bool
    lower_triton::Bool
    # julia codegen options
    assert_nonallocating::Bool
    donated_args::Symbol
    sync::Bool
    ## internal XLA options
    xla_executable_build_options::NamedTuple
    xla_compile_options::NamedTuple
    xla_debug_options::NamedTuple
    ## private options for ablation studies
    disable_scatter_gather_optimization_passes::Bool
    disable_pad_optimization_passes::Bool
    disable_dot_formation_passes::Bool
    max_reused_const_prop_size::Int
    disable_licm_optimization_passes::Bool
    unroll_threshold::Int
    loop_unswitch_threshold::Int
    excluded_passes::Vector{String}
    disable_reduce_slice_fusion_passes::Bool
    disable_slice_to_batch_passes::Bool
    disable_concat_to_batch_passes::Bool
    disable_loop_raising_passes::Bool
    disable_structured_tensors_detection_passes::Bool
    disable_structured_tensors_passes::Bool
    strip_llvm_debuginfo::Bool
    speculate_partial_ifs::Bool
    strip::Union{Symbol,Vector{String}}
    multifloat::Union{Nothing,MultiFloatOptions}
    poseidon::Union{Nothing,PoseidonOptions}
end

function CompileOptions(;
    optimization_passes::Union{Bool,Symbol,String}=:all,
    no_nan::Bool=false,
    all_finite::Bool=false,
    inline::Bool=true,
    transpose_propagate::Symbol=:up,
    reshape_propagate::Symbol=:up,
    max_constant_threshold::Int=1024,
    raise::Union{Bool,String}=false,
    raise_first::Bool=false,
    raise_options::RaiseOptions=RaiseOptions(),
    legalize_chlo_to_stablehlo::Bool=false,
    cudnn_hlo_optimize::Bool=false,
    comm_options::CommOptions=CommOptions(),
    shardy_passes::Union{Symbol,ShardyPropagationOptions}=:post_sdy_propagation,
    optimize_then_pad::Bool=true,
    optimize_communications::Union{Bool,OptimizeCommunicationOptions}=true,
    update_non_divisible_input_output_shardings::Union{Nothing,Bool}=nothing,
    assert_nonallocating::Bool=false,
    donated_args::Symbol=:auto,
    sync::Bool=false,
    xla_executable_build_options::NamedTuple=NamedTuple(),
    xla_compile_options::NamedTuple=NamedTuple(),
    xla_debug_options::NamedTuple=NamedTuple(),
    disable_scatter_gather_optimization_passes::Bool=false,
    disable_pad_optimization_passes::Bool=false,
    disable_dot_formation_passes::Bool=false,
    max_reused_const_prop_size::Int=1024,
    disable_licm_optimization_passes::Bool=false,
    unroll_threshold::Int=something(Compiler.WHILE_UNROLL_THRESHOLD[], 4),
    loop_unswitch_threshold::Int=10,
    excluded_passes::Vector{String}=String[],
    disable_reduce_slice_fusion_passes::Bool=false,
    disable_slice_to_batch_passes::Bool=true, # expensive + introduces all-to-all in GB25
    disable_concat_to_batch_passes::Bool=false,
    disable_loop_raising_passes::Bool=false,
    disable_structured_tensors_detection_passes::Bool=true,  # missing optimization passes currently
    disable_structured_tensors_passes::Bool=false,
    strip_llvm_debuginfo::Bool=false,
    speculate_partial_ifs::Bool=false,
    strip::Union{Symbol,Vector{String}}=:all,
    raise_triton_custom_call::Bool=true,
    lower_triton::Bool=true,
    multifloat::Union{Nothing,MultiFloatOptions}=nothing,
    poseidon::Union{Nothing,PoseidonOptions}=nothing,
)
    optimization_passes isa Bool &&
        (optimization_passes = ifelse(optimization_passes, :all, :none))

    if optimization_passes isa Symbol
        @assert optimization_passes in [
            :all,
            :kernelad,
            :before_kernel,
            :before_jit,
            :before_raise,
            :no_enzyme,
            :only_enzyme,
            :after_enzyme,
            :before_enzyme,
            :canonicalize,
            :just_batch,
            :none,
            :probprog,
            :noopt,
        ]
    end

    @assert transpose_propagate in [:up, :down, :none]
    @assert reshape_propagate in [:up, :down, :none]

    if shardy_passes isa Symbol
        @assert shardy_passes in [:none, :to_mhlo_shardings, :post_sdy_propagation]
    elseif shardy_passes isa ShardyPropagationOptions &&
        update_non_divisible_input_output_shardings === false
        throw(
            ArgumentError(
                "`update_non_divisible_input_output_shardings=false` is not supported " *
                "when `shardy_passes` is a `ShardyPropagationOptions` because " *
                "`MLIR.API.addSdyPropagationPipeline` does not expose this option.",
            ),
        )
    end

    return CompileOptions(
        optimization_passes,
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
        comm_options,
        shardy_passes,
        optimize_then_pad,
        optimize_communications,
        update_non_divisible_input_output_shardings,
        raise_triton_custom_call,
        lower_triton,
        assert_nonallocating,
        donated_args,
        sync,
        xla_executable_build_options,
        xla_compile_options,
        xla_debug_options,
        disable_scatter_gather_optimization_passes,
        disable_pad_optimization_passes,
        disable_dot_formation_passes,
        max_reused_const_prop_size,
        disable_licm_optimization_passes,
        unroll_threshold,
        loop_unswitch_threshold,
        excluded_passes,
        disable_reduce_slice_fusion_passes,
        disable_slice_to_batch_passes,
        disable_concat_to_batch_passes,
        disable_loop_raising_passes,
        disable_structured_tensors_detection_passes,
        disable_structured_tensors_passes,
        strip_llvm_debuginfo,
        speculate_partial_ifs,
        strip,
        multifloat,
        poseidon,
    )
end

function __compile_options_from_kwargs(;
    compile_options::Union{Missing,CompileOptions}=missing,
    optimize::Union{Bool,Symbol,String}=true,
    kwargs...,
)
    compile_options isa CompileOptions && return compile_options
    return CompileOptions(; optimization_passes=optimize, kwargs...)
end

function __reverse_propagation(sym::Symbol)
    sym == :up && return :down
    sym === :down && return :up
    sym == :none && return :none
    return error("Invalid value: $sym. Expected :up or :down or :none")
end

function __compile_options_with_reversed_propagation(compile_options::CompileOptions)
    return CompileOptions(
        compile_options.optimization_passes,
        compile_options.no_nan,
        compile_options.all_finite,
        compile_options.inline,
        __reverse_propagation(compile_options.transpose_propagate),
        __reverse_propagation(compile_options.reshape_propagate),
        compile_options.max_constant_threshold,
        compile_options.raise,
        compile_options.raise_first,
        compile_options.raise_options,
        compile_options.legalize_chlo_to_stablehlo,
        compile_options.cudnn_hlo_optimize,
        compile_options.comm_options,
        compile_options.shardy_passes,
        compile_options.optimize_then_pad,
        compile_options.optimize_communications,
        compile_options.update_non_divisible_input_output_shardings,
        compile_options.raise_triton_custom_call,
        compile_options.lower_triton,
        compile_options.assert_nonallocating,
        compile_options.donated_args,
        compile_options.sync,
        compile_options.xla_executable_build_options,
        compile_options.xla_compile_options,
        compile_options.xla_debug_options,
        compile_options.disable_scatter_gather_optimization_passes,
        compile_options.disable_pad_optimization_passes,
        compile_options.disable_dot_formation_passes,
        compile_options.max_reused_const_prop_size,
        compile_options.disable_licm_optimization_passes,
        compile_options.unroll_threshold,
        compile_options.loop_unswitch_threshold,
        compile_options.excluded_passes,
        compile_options.disable_reduce_slice_fusion_passes,
        compile_options.disable_slice_to_batch_passes,
        compile_options.disable_concat_to_batch_passes,
        compile_options.disable_loop_raising_passes,
        compile_options.disable_structured_tensors_detection_passes,
        compile_options.disable_structured_tensors_passes,
        compile_options.strip_llvm_debuginfo,
        compile_options.speculate_partial_ifs,
        compile_options.strip,
        compile_options.multifloat,
        compile_options.poseidon,
    )
end

function __compile_options_with_updated_sync(compile_options::CompileOptions, sync::Bool)
    if compile_options.sync == sync
        return compile_options
    end
    return CompileOptions(
        compile_options.optimization_passes,
        compile_options.no_nan,
        compile_options.all_finite,
        compile_options.inline,
        compile_options.transpose_propagate,
        compile_options.reshape_propagate,
        compile_options.max_constant_threshold,
        compile_options.raise,
        compile_options.raise_first,
        compile_options.raise_options,
        compile_options.legalize_chlo_to_stablehlo,
        compile_options.cudnn_hlo_optimize,
        compile_options.comm_options,
        compile_options.shardy_passes,
        compile_options.optimize_then_pad,
        compile_options.optimize_communications,
        compile_options.update_non_divisible_input_output_shardings,
        compile_options.raise_triton_custom_call,
        compile_options.lower_triton,
        compile_options.assert_nonallocating,
        compile_options.donated_args,
        sync,
        compile_options.xla_executable_build_options,
        compile_options.xla_compile_options,
        compile_options.xla_debug_options,
        compile_options.disable_scatter_gather_optimization_passes,
        compile_options.disable_pad_optimization_passes,
        compile_options.disable_dot_formation_passes,
        compile_options.max_reused_const_prop_size,
        compile_options.disable_licm_optimization_passes,
        compile_options.unroll_threshold,
        compile_options.loop_unswitch_threshold,
        compile_options.excluded_passes,
        compile_options.disable_reduce_slice_fusion_passes,
        compile_options.disable_slice_to_batch_passes,
        compile_options.disable_concat_to_batch_passes,
        compile_options.disable_loop_raising_passes,
        compile_options.disable_structured_tensors_detection_passes,
        compile_options.disable_structured_tensors_passes,
        compile_options.strip_llvm_debuginfo,
        compile_options.speculate_partial_ifs,
        compile_options.strip,
        compile_options.multifloat,
        compile_options.poseidon,
    )
end

"""
    DefaultXLACompileOptions(;
        donated_args=:auto, sync=false, optimize_then_pad=true, assert_nonallocating=false
    )

Runs specific Enzyme-JAX passes to ensure that the generated code is compatible with
XLA compilation. For the documentation of the allowed kwargs see [`CompileOptions`](@ref).

!!! warning

    This is mostly a benchmarking option, and the default [`CompileOptions`](@ref) is almost
    certainly a better option.
"""
function DefaultXLACompileOptions(;
    donated_args=:auto, sync=false, optimize_then_pad=true, assert_nonallocating=false
)
    return CompileOptions(;
        optimization_passes=:noopt,
        inline=false,
        donated_args,
        sync,
        optimize_then_pad,
        assert_nonallocating,
        optimize_communications=false,
    )
end
