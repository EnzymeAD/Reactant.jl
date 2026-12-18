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
the candidates: `"most-accurate"` by Herbie's error estimate, `"random"`, drawn from
`seed`, or `"measured"`, by compiling candidates into the function and running it on the
arguments it is compiled for, against the function evaluated in 256-bit BigFloat: a
candidate is kept only if it makes the results more accurate, makes none of them less
accurate, and gives no value that is not finite where the reference is finite. With a
`tolerance`, the largest relative error allowed in any result against that reference,
`"measured"` keeps instead the fastest of the programs it measured, the function as written
included, that give no value that is not finite where the reference is finite and meet the
tolerance, each timed on the same arguments: accuracy beyond the tolerance may be traded
for speed. If none meets it, the most accurate is kept and a warning says so. `"measured"`
tries at most three of Herbie's candidates for a chain output, and every candidate of a
rule unit (a sum, a product or a windowed sum, computed in a wider type or in limbs); of
candidates that measure equally, the one listed first, in a lower representation, is kept.
`choices`, with `"measured"`, names the candidate to build for each core or unit, by its
name without the function's (`"r0" => "wide-accumulator-2xf32"`), and nothing is measured.
With
`remark_fpcore`, each chain output's FPCore expression and sensitivity are reported as MLIR
remarks, and what `"measured"` kept is logged. `limb_product_max_terms` bounds the terms
(result elements times the contracted extent) of a contraction offered in limbs. The other
fields are the pass's options of the same name. The pass runs after full optimization
(`optimize=:all`) and before any MultiFloat conversion.

`choice="solve"` lowers chains of Float64 operations to Float32 (`precision_units`, implied),
and with `pairs` also to pairs of Float32 where those can compute a chain: the function is
profiled for the error each chain makes in each, Poseidon's solver gives
the cheapest combinations by `cost_model` (else the `POSEIDON_COST_MODEL` environment
variable) for each predicted error (`precision_error`: `"measured"`, `"projected"` (the
signed sum of each chain's error times the adjoint of a random projection of the results,
squared and averaged over `probes` projections), `"bound"` or `"coarse"`;
`error_sum`: `"rss"`, the chains' errors combined as independent, or `"linear"`, added up;
`solver`: `"pruned"`, or `"exact"`, whose state can grow beyond memory on a large function),
and from the cheapest whose predicted error is within
`tolerance` the combinations are compiled, run on the arguments the function is compiled
for and compared with the function as written: the error of a floating-point result is the
2-norm of the difference over the 2-norm of the result as written, both over the elements
that are finite as written, the others having to be the same; it must match exactly where
that norm is 0, and a combination passes when the largest error is within `tolerance`. The
search moves toward cheaper combinations while they pass and toward more accurate ones while
they fail, compiling at most `max_compiles` of them, the last the cheapest if none has
failed, and keeps the fastest that passes as
measured, or the function as written if none does or it is faster. `unit_costs` names a JSON
file of cost changes of chains in Float32, in the cost table's unit, that replace the
table's. With `split_min_ops` above 0, the units of at least that many operations that the
cheapest combination predicted within `tolerance` keeps in Float64 and whose error in Float32
is predicted above `tolerance / 10` are profiled again op by op, each split into the
smallest set of its operations whose own rounding holds `split_share` of the unit's
adjoint-weighted rounding error (`split_statistic`: `"projected"`, each operation's own
Float32 error projected on its adjoint, or `"bound"`, its result's size times its adjoint), with the operations computed from them, and the rest; the
function is then profiled and solved again with those units split. `Reactant.Compiler.poseidon_solve_log[]` holds what
was tried.
"""
@kwdef struct PoseidonOptions
    herbie_results::String = ""
    run_herbie::Bool = false
    profile::Bool = run_herbie
    profile_file::String = ""
    choice::String = "most-accurate"
    tolerance::Union{Nothing,Float64} = nothing
    choices::Dict{String,String} = Dict{String,String}()
    remark_fpcore::Bool = false
    herbie_binary::String = ""
    herbie_platform::String = ""
    herbie_timeout::Int = 1800
    herbie_threads::Int = 8
    herbie_seed::Int = 239778888
    herbie_cache::String = "./.poseidon"
    seed::Int = 0
    limb_product_max_terms::Int = 16777216
    precision_units::Bool = choice == "solve"
    cost_model::String = ""
    precision_error::String = "projected"
    solver::String = "pruned"
    error_sum::String = "rss"
    probes::Int = 3
    max_compiles::Int = 8
    pairs::Bool = false
    unit_costs::String = ""
    split_min_ops::Int = 0
    split_share::Float64 = 0.9
    split_statistic::String = "projected"
end

function Base.String(
    options::PoseidonOptions;
    profile_file::String=options.profile_file,
    candidates::String="",
    frontier::String="",
    split::String="",
    unit_costs::String=options.unit_costs,
)
    return (
        "func.func(poseidon-rewrite{herbie-results=\"$(options.herbie_results)\" " *
        "run-herbie=$(options.run_herbie) profile=\"$(profile_file)\" " *
        "choice=$(options.choice) candidates=\"$(candidates)\" " *
        "remark-fpcore=$(options.remark_fpcore) " *
        "herbie-binary=\"$(options.herbie_binary)\" " *
        "herbie-platform=\"$(options.herbie_platform)\" " *
        "herbie-timeout=$(options.herbie_timeout) " *
        "herbie-threads=$(options.herbie_threads) " *
        "herbie-seed=$(options.herbie_seed) herbie-cache=\"$(options.herbie_cache)\" " *
        "seed=$(options.seed) " *
        "limb-product-max-terms=$(options.limb_product_max_terms)" *
        (options.precision_units ? " precision-units=true" : "") *
        (isempty(split) ? "" : " split=\"$(split)\"") *
        (
            if options.choice == "solve"
                " tolerance=$(options.tolerance) cost-model=\"$(options.cost_model)\" " *
                "precision-error=$(options.precision_error) solver=$(options.solver) " *
                "error-sum=$(options.error_sum) " *
                "pairs=$(options.pairs) unit-costs=\"$(unit_costs)\" " *
                "frontier=\"$(frontier)\""
            else
                ""
            end
        ) *
        "})"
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
      handled by XLA.
    - [`ShardyPropagationOptions`](@ref): Custom sharding propagation options.
      MHLO shardings are handled by XLA.
    - `:to_mhlo_shardings`: Runs the Shardy propagation passes and then exports the
      shardings to MHLO. All passes are run via MLIR pass pipeline and don't involve XLA.
  - `optimize_then_pad`: If `true`, the function will be optimized before padding (for
    non-divisible sharding axes) is applied. Defaults to `true`. _(Only for Sharded Inputs)_
  - `optimize_communications`: If `true`, additional passes for optimizing communication
    in sharded computations will be run. Defaults to `true`. _(Only for Sharded Inputs)_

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
    legalize_chlo_to_stablehlo::Bool=false,
    cudnn_hlo_optimize::Bool=false,
    comm_options::CommOptions=CommOptions(),
    shardy_passes::Union{Symbol,ShardyPropagationOptions}=:post_sdy_propagation,
    optimize_then_pad::Bool=true,
    optimize_communications::Union{Bool,OptimizeCommunicationOptions}=true,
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
        legalize_chlo_to_stablehlo,
        cudnn_hlo_optimize,
        comm_options,
        shardy_passes,
        optimize_then_pad,
        optimize_communications,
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
        compile_options.legalize_chlo_to_stablehlo,
        compile_options.cudnn_hlo_optimize,
        compile_options.comm_options,
        compile_options.shardy_passes,
        compile_options.optimize_then_pad,
        compile_options.optimize_communications,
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
        compile_options.legalize_chlo_to_stablehlo,
        compile_options.cudnn_hlo_optimize,
        compile_options.comm_options,
        compile_options.shardy_passes,
        compile_options.optimize_then_pad,
        compile_options.optimize_communications,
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
