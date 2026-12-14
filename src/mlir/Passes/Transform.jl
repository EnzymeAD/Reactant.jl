
"""
    CheckUsesPass(; kwargs...)

`transform-dialect-check-uses`: warn about potential use-after-free in the transform dialect


This pass analyzes operations from the transform dialect and its extensions
and warns if a transform IR value may be used by an operation after it was
\"freed\" by some other operation, as described by side effects on the
`TransformMappingResource`. This statically detects situations that lead to
errors when interpreting the Transform IR.

The pass is capable of handling branching control flow and reports all
_potential_ use-after-free situations, e.g., a may-use-after-free is
reported if at least one of the control flow paths between the definition of
a value and its use contains an operation with a \"free\" effect on the
`TransformMappingResource`. It does not currently perform an SCCP-style data
flow analysis to prove that some branches are not taken, however, SCCP and
other control flow simplifications can be performed on the transform IR
prior to this pass provided that transform ops implement the relevant
control flow interfaces.
"""
@kwdef struct CheckUsesPass <: Pass end
argument(::CheckUsesPass) = "transform-dialect-check-uses"
export CheckUsesPass

"""
    InferEffectsPass(; kwargs...)

`transform-infer-effects`: infer transform side effects for symbols


This pass analyzes the definitions of transform dialect callable symbol
operations, such as `transform.named_sequence`, and annotates the symbol
arguments with attributes indicating the side effects that the nested
operations have on them.
"""
@kwdef struct InferEffectsPass <: Pass end
argument(::InferEffectsPass) = "transform-infer-effects"
export InferEffectsPass

"""
    InterpreterPass(; kwargs...)

`transform-interpreter`: transform dialect interpreter


This pass runs the transform dialect interpreter and applies the named
sequence transformation specified by the provided name (defaults to
`TransformDialect::kTransformEntryPointSymbolName`,
i.e. `__transform_main`).

Additional options can be used to narrow down the pass applicability for
debugging purposes:
  * `debugPayloadRootTag` makes the transform script apply to the payload
    operation that has a `transform.target_tag` string attribute with the
    given value, rather than to the anchor operation of the pass.
  * `debugBindTrailingArgs` allows one to bind values to trailing arguments
    of the transform entry point as follows:
    * arguments of `TransformHandleTypeInterface` type can be bound to all
      payload operations with the name provided as a simple string;
    * arguments of `TransformValueHandleTypeInterface` type can be bound to
      a flattened list of results of all operations with the name provided
      as a string prefixed with `^`;
    * arguments of `TransformParamTypeInterface` type can be bound to
      integer constants provided as `;`-separated list prefixed with `#`.
  * `entryPoint` specifies the name of the transform symbol to serve as the
    entry point.

# Options
- `debug_payload_root_tag::String=""`: Select the operation with 'transform.target_tag' attribute having the given value as payload IR root. If empty select the pass anchor operation as the payload IR root.
- `debug_bind_trailing_args::Vector{String}`: Binds trailing arguments of the entry point to the payload operations with specified names.
- `disable_expensive_checks::Bool=false`: Disable expensive checks in the interpreter for a faster run.
- `entry_point::String=
              TransformDialect::kTransformEntryPointSymbolName.str()
            `: Entry point of the pass pipeline.
"""
@kwdef struct InterpreterPass <: Pass
    debug_payload_root_tag::Union{Nothing,String} = nothing
    debug_bind_trailing_args::Union{Nothing,Vector{String}} = nothing
    disable_expensive_checks::Union{Nothing,Bool} = nothing
    entry_point::Union{Nothing,String} = nothing
end
argument(::InterpreterPass) = "transform-interpreter"
export InterpreterPass
function options(pass::InterpreterPass)
    return (
        "debug-payload-root-tag" => pass.debug_payload_root_tag,
        "debug-bind-trailing-args" => pass.debug_bind_trailing_args,
        "disable-expensive-checks" => pass.disable_expensive_checks,
        "entry-point" => pass.entry_point,
    )
end

"""
    PreloadLibraryPass(; kwargs...)

`transform-preload-library`: preload transform dialect library


This pass preloads a transform library and makes it available to subsequent
transform interpreter passes. The preloading occurs into the Transform
dialect and thus provides very limited functionality that does not scale.

Warning: Only a single such pass should exist for a given MLIR context.
This is a temporary solution until a resource-based solution is available.

# Options
- `transform_library_paths::Vector{String}`: Optional paths to files with modules that should be merged into the transform module to provide the definitions of external named sequences.
"""
@kwdef struct PreloadLibraryPass <: Pass
    transform_library_paths::Union{Nothing,Vector{String}} = nothing
end
argument(::PreloadLibraryPass) = "transform-preload-library"
export PreloadLibraryPass
function options(pass::PreloadLibraryPass)
    return ("transform-library-paths" => pass.transform_library_paths,)
end
