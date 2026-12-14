"""
    Pass

Supertype of MLIR passes. `print` and `string` give the textual form of a pass in a pass
pipeline (e.g. `"enzyme-hlo-opt{max_iterations=10}"`).
"""
abstract type Pass end

"""
    argument(pass::Pass)

Registered argument name of `pass` in a textual pass pipeline (e.g. `"enzyme-hlo-opt"`).
"""
function argument end

# maps the option fields of a pass to their names in the textual pass pipeline
options(::Pass) = (;)

# options left as `nothing` are omitted, so that the pass takes their default value
function Base.print(io::IO, pass::Pass)
    print(io, argument(pass))
    first = true
    for (field, name) in pairs(options(pass))
        value = getfield(pass, field)
        isnothing(value) && continue
        print(io, first ? "{" : " ", name, "=")
        value isa AbstractVector ? join(io, value, ",") : print(io, value)
        first = false
    end
    first || print(io, "}")
    return nothing
end

function pass_run(::Context, ::P, _) where {P<:Pass}
    return error("pass $P does not implement `MLIR.pass_run`")
end

function _pass_construct(::ExternalPassHandle)
    return nothing
end

function _pass_destruct(::ExternalPassHandle)
    return nothing
end

function _pass_initialize(ctx, handle::ExternalPassHandle)
    (; ref) = try
        handle.ctx = Context(ctx)
        success()
    catch
        failure()
    end
    return ref
end

function _pass_clone(handle::ExternalPassHandle)
    return ExternalPassHandle(handle.ctx, deepcopy(handle.pass))
end

function _pass_run(rawop, external_pass, handle::ExternalPassHandle)
    op = Operation(rawop)
    try
        pass_run(handle.ctx, handle.pass, op)
    catch ex
        @error "Something went wrong running pass" exception = (ex, catch_backtrace())
        API.mlirExternalPassSignalFailure(external_pass)
    end
    return nothing
end

function create_external_pass!(oppass::OpPassManager, args...)
    return create_external_pass!(oppass.ref, args...)
end

function create_external_pass!(
    manager,
    pass,
    name,
    argument,
    description,
    opname=opname(pass),
    dependent_dialects=API.MlirDialectHandle[],
)
    passid = TypeID(manager.allocator)
    callbacks = API.MlirExternalPassCallbacks(
        @cfunction(_pass_construct, Cvoid, (Any,)),
        @cfunction(_pass_destruct, Cvoid, (Any,)),
        @cfunction(_pass_initialize, API.MlirLogicalResult, (API.MlirContext, Any)),
        @cfunction(_pass_clone, Any, (Any,)),
        @cfunction(_pass_run, Cvoid, (API.MlirOperation, API.MlirExternalPass, Any))
    )
    pass_handle = manager.passes[passid] = ExternalPassHandle(nothing, pass)
    userdata = Base.pointer_from_objref(pass_handle)
    mlir_pass = API.mlirCreateExternalPass(
        passid,
        name,
        argument,
        description,
        opname,
        length(dependent_dialects),
        dependent_dialects,
        callbacks,
        userdata,
    )
    return mlir_pass
end
