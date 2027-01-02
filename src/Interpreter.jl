# Taken from https://github.com/JuliaLang/julia/pull/52964/files#diff-936d33e524bcd097015043bd6410824119be5c210d43185c4d19634eb4912708
# Other references:
# - https://github.com/JuliaLang/julia/blob/0fd1f04dc7d4b905b0172b7130e9b1beab9bc4c9/test/compiler/AbstractInterpreter.jl#L228-L234
# - https://github.com/JuliaLang/julia/blob/v1.10.4/test/compiler/newinterp.jl#L9

const CC = Core.Compiler

import Core.Compiler:
    AbstractInterpreter,
    abstract_call_known,
    ArgInfo,
    StmtInfo,
    AbsIntState,
    CallInfo,
    CallMeta,
    Effects,
    NoCallInfo,
    MethodResultPure

# Julia 1.14 adds `vtypes` after `si` in `abstract_call` and `abstract_call_known`,
# and parameterizes `InferenceState{I}` on the interpreter type `I`.
const HAS_CALL_VTYPES = hasmethod(
    Core.Compiler.abstract_call_known,
    Tuple{AbstractInterpreter,Any,ArgInfo,StmtInfo,Nothing,AbsIntState,Int},
)
const HAS_PARAMETERIZED_INFERENCESTATE = Core.Compiler.InferenceState isa UnionAll

@inline function _call_abstract_call(
    interp::AbstractInterpreter,
    arginfo::ArgInfo,
    si::StmtInfo,
    @nospecialize(vtypes),
    sv::AbsIntState,
    max_methods::Int,
)
    @static if HAS_CALL_VTYPES
        return Core.Compiler.abstract_call(interp, arginfo, si, vtypes, sv, max_methods)
    else
        return Core.Compiler.abstract_call(interp, arginfo, si, sv, max_methods)
    end
end

@inline function _invoke_abstract_call_known(
    interp::AbstractInterpreter,
    @nospecialize(f),
    arginfo::ArgInfo,
    si::StmtInfo,
    @nospecialize(vtypes),
    sv::AbsIntState,
    max_methods::Int,
)
    @static if HAS_CALL_VTYPES
        return Base.@invoke abstract_call_known(
            interp::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            vtypes::Union{Core.Compiler.VarTable,Nothing},
            sv::AbsIntState,
            max_methods::Int,
        )
    else
        return Base.@invoke abstract_call_known(
            interp::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            sv::AbsIntState,
            max_methods::Int,
        )
    end
end

@static if HAS_PARAMETERIZED_INFERENCESTATE
    const _NATIVE_CALL_STUB_MI = Base.method_instance(identity, Tuple{Nothing})

    function _match_raw_rt(info::Core.Compiler.MethodMatchInfo, idx::Int)
        cr = info.call_results[idx]
        if cr !== nothing
            if cr isa Core.Compiler.LocalInferenceResult
                return cr.result.result
            elseif cr isa Core.Compiler.ConcreteResult
                return isdefined(cr, :result) ? Core.Const(cr.result) : Union{}
            end
            return nothing
        end
        edge = info.edges[idx]
        if edge isa Core.CodeInstance
            return Core.Compiler.cached_return_type(edge)
        end
        return nothing
    end

    # Native inference ran on a detached stub frame without `sv`'s `fargs`, so
    # `from_interprocedural!` widened `InterConditional` / `InterMustAlias`.
    # Re-apply it on `sv` so `@skip_rewrite_func` calls like `Base.isnothing`
    # and `Base.getproperty` keep slot/field narrowing.
    function _reapply_interprocedural(
        interp::AbstractInterpreter,
        meta::CallMeta,
        sv::Core.Compiler.InferenceState,
        arginfo::ArgInfo,
        @nospecialize(vtypes),
    )
        if meta.rt === Union{} || meta.rt isa Core.Const
            return meta
        end
        info = meta.info
        if info isa Core.Compiler.MethodMatchInfo && length(info.results) == 1
            raw_rt = _match_raw_rt(info, 1)
            raw_rt === nothing && return meta
            raw_rt = Core.Compiler.ignorelimited(raw_rt)
            if raw_rt isa Core.InterConditional || raw_rt isa Core.InterMustAlias
                new_rt = Core.Compiler.from_interprocedural!(
                    interp, raw_rt, sv, arginfo, info.results[1].spec_types, vtypes
                )
                return CallMeta(
                    new_rt, meta.exct, meta.effects, meta.info, meta.refinements
                )
            end
        elseif (
                info isa Core.Compiler.MethodMatchInfo ||
                info isa Core.Compiler.UnionSplitInfo
            ) &&
            Core.Compiler.has_conditional(Core.Compiler.ipo_lattice(interp), sv) &&
            Core.Compiler.is_lattice_bool(Core.Compiler.ipo_lattice(interp), meta.rt)
            𝕃ᵢ = Core.Compiler.typeinf_lattice(interp)
            ⊔ᵢ = Core.Compiler.join(𝕃ᵢ)
            argtypes = arginfo.argtypes
            nargs = length(argtypes)
            conditionals = (Any[Union{} for _ in 1:nargs], Any[Union{} for _ in 1:nargs])
            mmis = info isa Core.Compiler.UnionSplitInfo ? info.split : (info,)
            for mmi in mmis
                for j in 1:length(mmi.results)
                    raw_rt = _match_raw_rt(mmi, j)
                    raw_rt === nothing && return meta
                    this_cond = Core.Compiler.ignorelimited(raw_rt)
                    this_cond === Union{} && continue
                    spec = mmi.results[j].spec_types
                    for i in 1:nargs
                        cnd = Core.Compiler.conditional_argtype(
                            𝕃ᵢ, this_cond, spec, argtypes, i
                        )
                        conditionals[1][i] = conditionals[1][i] ⊔ᵢ cnd.thentype
                        conditionals[2][i] = conditionals[2][i] ⊔ᵢ cnd.elsetype
                    end
                end
            end
            new_rt = Core.Compiler.from_interprocedural!(
                interp, meta.rt, sv, arginfo, conditionals, vtypes
            )
            return CallMeta(new_rt, meta.exct, meta.effects, meta.info, meta.refinements)
        end
        return meta
    end

    # On Julia 1.14+, `InferenceState{I}` enforces a single interpreter type per
    # callstack, so a `NativeInterpreter` child cannot be attached to `sv`. Run the
    # native call on a detached `:no`-cached frame and transfer its worlds/edges.
    function _native_abstract_call_known(
        interp::AbstractInterpreter,
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(vtypes),
        sv::AbsIntState,
        max_methods::Int,
    )
        ninterp = Core.Compiler.NativeInterpreter(interp.world)
        nsv = Core.Compiler.InferenceState(
            Core.Compiler.InferenceResult(_NATIVE_CALL_STUB_MI), :no, ninterp
        )
        empty!(nsv.ip)
        argtypes = arginfo.argtypes
        nargtypes = argtypes
        for i in eachindex(argtypes)
            t = argtypes[i]
            w = Core.Compiler.widenslotwrapper(t)
            if w !== t
                if nargtypes === argtypes
                    nargtypes = copy(argtypes)
                end
                nargtypes[i] = w
            end
        end
        fut = _invoke_abstract_call_known(
            ninterp, f, ArgInfo(nothing, nargtypes), si, nothing, nsv, max_methods
        )
        if !isready(fut) || !isempty(nsv.tasks) || !isempty(nsv.callstack)
            reverse!(nsv.tasks)
            Core.Compiler.typeinf(ninterp, nsv)
        end
        meta = fut[]::CallMeta
        Core.Compiler.update_valid_age!(sv, interp.world, nsv.valid_worlds)
        append!(sv.edges, nsv.edges)
        if sv isa Core.Compiler.InferenceState &&
            arginfo.fargs !== nothing &&
            vtypes !== nothing
            meta = _reapply_interprocedural(interp, meta, sv, arginfo, vtypes)
        end
        return Core.Compiler.Future{CallMeta}(meta)
    end
end

# Wraps the inner call's `CallInfo` on a `call_with_reactant(...)` statement so
# world-age invalidation edges to the inner method are preserved without letting
# the optimizer inline or devirtualize the inner method directly onto the
# `call_with_reactant` call site (whose arguments have `call_with_reactant` and
# optional `EnsureReturnType` / `InvokeSignature` markers prepended).
struct CallWithReactantInfo <: CallInfo
    info::CallInfo
end

@static if VERSION >= v"1.12.0-DEV.1531"
    #! explicit-imports: off
    function CC.add_edges_impl(edges::Vector{Any}, info::CallWithReactantInfo)
        CC.add_edges!(edges, info.info)
        return nothing
    end
    #! explicit-imports: on
end

function _wrap_call_with_reactant_info(@nospecialize(info::CallInfo))
    info === NoCallInfo() && return NoCallInfo()
    info isa MethodResultPure && return MethodResultPure(CallWithReactantInfo(info.info))
    return CallWithReactantInfo(info)
end

function _wrap_call_with_reactant_meta(
    ret::CallMeta, @nospecialize(_interp = nothing), @nospecialize(_sv = nothing)
)
    info = _wrap_call_with_reactant_info(ret.info)
    @static if VERSION < v"1.11.0-"
        return CallMeta(ret.rt, ret.effects, info)
    elseif VERSION < v"1.12.0-"
        return CallMeta(ret.rt, ret.exct, ret.effects, info)
    else
        return CallMeta(ret.rt, ret.exct, ret.effects, info, ret.refinements)
    end
end

Base.Experimental.@MethodTable(REACTANT_METHOD_TABLE)

macro reactant_overlay(def)
    def = Expr(:macrocall, Symbol("@noinline"), __source__, def)
    return Base.Experimental.var"@overlay"(
        __source__, __module__, :(Reactant.REACTANT_METHOD_TABLE), def
    )
end

function set_reactant_abi end

@static if HAS_CALL_VTYPES
    # `EnzymeInterpreter`'s `abstract_call_known` drops `vtypes` when calling
    # `interp.handler`. Intercept on `EnzymeInterpreter{typeof(set_reactant_abi)}`
    # so `set_reactant_abi` receives the real `vtypes`, forwarding Enzyme's two
    # non-AD rewrites (`FunctionWrappers.#do_ccall` and `MemoryRef` `unsafe_copyto!`).
    function abstract_call_known(
        interp::Enzyme.Compiler.Interpreter.EnzymeInterpreter{typeof(set_reactant_abi)},
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(vtypes::Union{Core.Compiler.VarTable,Nothing}),
        sv::AbsIntState,
        max_methods::Int=Core.Compiler.get_max_methods(interp, f, sv),
    )
        argtypes = arginfo.argtypes
        ft = Core.Compiler.widenconst(argtypes[1])
        if (
            ft isa DataType &&
            ft.name.name === Symbol("#do_ccall") &&
            nameof(ft.name.module) === :FunctionWrappers
        ) || (
            f === Base.unsafe_copyto! &&
            length(argtypes) == 4 &&
            Core.Compiler.widenconst(argtypes[2]) <: Core.MemoryRef
        )
            return Base.@invoke abstract_call_known(
                interp::Enzyme.Compiler.Interpreter.EnzymeInterpreter,
                f::Any,
                arginfo::ArgInfo,
                si::StmtInfo,
                vtypes::Union{Core.Compiler.VarTable,Nothing},
                sv::AbsIntState,
                max_methods::Int,
            )
        end
        return set_reactant_abi(interp, f, arginfo, si, vtypes, sv, max_methods)
    end
end

@inline function set_reactant_abi(
    interp::Enzyme.Compiler.Interpreter.EnzymeInterpreter{typeof(set_reactant_abi)},
    @nospecialize(f),
    arginfo::ArgInfo,
    si::StmtInfo,
    sv::AbsIntState,
    max_methods::Int,
)
    return set_reactant_abi(interp, f, arginfo, si, nothing, sv, max_methods)
end

@inline function set_reactant_abi(
    interp::Enzyme.Compiler.Interpreter.EnzymeInterpreter{typeof(set_reactant_abi)},
    @nospecialize(f),
    arginfo::ArgInfo,
    si::StmtInfo,
    @nospecialize(vtypes),
    sv::AbsIntState,
    max_methods::Int,
)
    (; fargs, argtypes) = arginfo
    if f === ReactantCore.within_compile
        if length(argtypes) != 1
            @static if VERSION < v"1.11.0-"
                return CallMeta(Union{}, Effects(), NoCallInfo())
            elseif VERSION < v"1.12.0-"
                return CallMeta(Union{}, Union{}, Effects(), NoCallInfo())
            else
                return Core.Compiler.Future{Core.Compiler.CallMeta}(
                    CallMeta(Union{}, Union{}, Effects(), NoCallInfo())
                )
            end
        end
        @static if VERSION < v"1.11.0-"
            return CallMeta(
                Core.Const(true), Core.Compiler.EFFECTS_TOTAL, MethodResultPure()
            )
        elseif VERSION < v"1.12.0-"
            return CallMeta(
                Core.Const(true), Union{}, Core.Compiler.EFFECTS_TOTAL, MethodResultPure()
            )
        else
            return Core.Compiler.Future{Core.Compiler.CallMeta}(
                CallMeta(
                    Core.Const(true),
                    Union{},
                    Core.Compiler.EFFECTS_TOTAL,
                    MethodResultPure(),
                ),
            )
        end
    end

    # Improve inference by considering call_with_reactant as having the same results as
    # the original call
    if f === call_with_reactant
        idx = 2
        if length(argtypes) >= idx &&
            Core.Compiler.widenconst(argtypes[idx]) <: EnsureReturnType
            idx += 1
        end
        invoke_sig = nothing
        if length(argtypes) >= idx &&
            Core.Compiler.widenconst(argtypes[idx]) <: InvokeSignature
            isig_t = Core.Compiler.widenconst(argtypes[idx])
            if isig_t isa DataType
                invoke_sig = isig_t.parameters[1]
            end
            idx += 1
        end
        if length(argtypes) >= idx
            arginfo2 =
                if invoke_sig !== nothing && invoke_sig isa Type && invoke_sig <: Tuple
                    ArgInfo(
                        if fargs isa Nothing
                            nothing
                        else
                            Any[nothing, fargs[idx], nothing, fargs[(idx + 1):end]...]
                        end,
                        Any[
                            Core.Const(Core.invoke),
                            argtypes[idx],
                            Core.Const(Base.tuple_type_tail(invoke_sig)),
                            argtypes[(idx + 1):end]...,
                        ],
                    )
                else
                    ArgInfo(fargs isa Nothing ? nothing : fargs[idx:end], argtypes[idx:end])
                end

            si2 = if VERSION < v"1.12"
                StmtInfo(true)
            else
                StmtInfo(true, false)
            end
            ret = _call_abstract_call(
                interp, arginfo2::ArgInfo, si2, vtypes, sv, max_methods
            )
            @static if isdefined(Core.Compiler, :Future)
                return Core.Compiler.Future{Core.Compiler.CallMeta}(
                    _wrap_call_with_reactant_meta, ret, interp, sv
                )
            else
                return _wrap_call_with_reactant_meta(ret)
            end
        end
    end

    # Keep the caller frame for Julia's local slot refinements. Splats use the
    # ordinary rewrite path below, and callback builtins use native inference.
    if f === Core.ifelse ||
        f === Core.getfield ||
        f === Core.isa ||
        f === (===) ||
        f === Core.Intrinsics.not_int ||
        f === Core.isdefined ||
        f === Core.typeassert ||
        f === Core.setfield!
        return _invoke_abstract_call_known(
            interp, f, arginfo::ArgInfo, si::StmtInfo, vtypes, sv, max_methods
        )
    end

    # `Core.invoke` is a builtin, but it calls the method it names, which has to be
    # inferred with Reactant's interpreter like any other call: inferring it natively
    # skips Reactant's overlays, and lets the optimizer inline that native code here.
    ft = if f === Core.invoke && length(argtypes) >= 2
        Core.Compiler.widenconst(argtypes[2])
    else
        Core.Typeof(f)
    end
    if !Core._call_in_world_total(interp.world, should_rewrite_call, ft)
        @static if HAS_PARAMETERIZED_INFERENCESTATE
            return _native_abstract_call_known(
                interp, f, arginfo::ArgInfo, si::StmtInfo, vtypes, sv, max_methods
            )
        else
            ninterp = Core.Compiler.NativeInterpreter(interp.world)
            # Note: mildly sus, but gabe said this was fine?
            @static if VERSION >= v"1.12"
                if hasproperty(sv, :interp)
                    sv.interp = ninterp
                    # sv2 = Compiler.OptimizationState(sv.result.linfo, ninterp)
                end
            end

            result = Base.@invoke abstract_call_known(
                ninterp::Core.Compiler.NativeInterpreter,
                f::Any,
                arginfo::ArgInfo,
                si::StmtInfo,
                sv::AbsIntState,
                max_methods::Int,
            )
            @static if VERSION >= v"1.12"
                if hasproperty(sv, :interp)
                    sv.interp = interp
                end
            end
            return result
        end
    else
        return _invoke_abstract_call_known(
            interp, f, arginfo::ArgInfo, si::StmtInfo, vtypes, sv, max_methods
        )
    end
end

@static if Enzyme.GPUCompiler.HAS_INTEGRATED_CACHE
    struct ReactantCacheToken end

    function ReactantInterpreter(; world::UInt=Base.get_world_counter())
        return Enzyme.Compiler.Interpreter.EnzymeInterpreter(
            ReactantCacheToken(),
            REACTANT_METHOD_TABLE,
            world,
            false,            #=forward_rules=#
            false,            #=reverse_rules=#
            false,            #=inactive_rules=#
            false,            #=broadcast_rewrite=#
            false,            #=within_autodiff_rewrite=#
            set_reactant_abi, #=handler=#
        )
    end
else
    const REACTANT_CACHE = Enzyme.GPUCompiler.CodeCache()

    function ReactantInterpreter(;
        world::UInt=Base.get_world_counter(), code_cache=REACTANT_CACHE
    )
        return Enzyme.Compiler.Interpreter.EnzymeInterpreter(
            REACTANT_CACHE,
            REACTANT_METHOD_TABLE,
            world,
            false,            #=forward_rules=#
            false,            #=reverse_rules=#
            false,            #=inactive_rules=#
            false,            #=broadcast_rewrite=#
            false,            #=within_autodiff_rewrite=#
            set_reactant_abi, #=handler=#
        )
    end
end

# Based on Enzyme.jl/src/typeutils/inference.jl
function return_type(interp::CC.AbstractInterpreter, mi::Core.MethodInstance)::Type
    @static if VERSION < v"1.11.0"
        #! explicit-imports: off
        code = CC.get(CC.code_cache(interp), mi, nothing)
        #! explicit-imports: on
        if code isa Core.CodeInstance
            return code.rettype
        end
        result = CC.InferenceResult(mi, CC.typeinf_lattice(interp))
        CC.typeinf(interp, result, :global)
        CC.is_inferred(result) || return Any
        CC.widenconst(CC.ignorelimited(result.result))
    else
        something(CC.typeinf_type(interp, mi), Any)
    end
end

function primal_interp_world(::Mode, world::UInt)
    return ReactantInterpreter(; world)
end

function primal_return_type_world(
    @nospecialize(mode::Mode), world::UInt, @nospecialize(TT::Type)
)
    return CC._return_type(primal_interp_world(mode, world), TT)
end

function primal_return_type_world(
    @nospecialize(mode::Mode), world::UInt, mi::Core.MethodInstance
)
    interp = primal_interp_world(mode, world)
    return return_type(interp, mi)
end

function primal_return_type_world(
    @nospecialize(mode::Mode), world::UInt, @nospecialize(FT::Type), @nospecialize(TT::Type)
)
    return primal_return_type_world(mode, world, Tuple{FT,TT.parameters...})
end

function primal_return_type end

function primal_return_type_generator(
    world::UInt,
    source,
    self,
    @nospecialize(mode::Type),
    @nospecialize(ft::Type),
    @nospecialize(tt::Type)
)
    @nospecialize
    @assert Base.isType(ft) && Base.isType(tt)
    @assert mode <: Mode
    mode = mode()
    ft = ft.parameters[1]
    tt = tt.parameters[1]

    # validation
    ft <: Core.Builtin &&
        error("$(GPUCompiler.unsafe_function_from_type(ft)) is not a generic function")

    # look up the method    
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))

    mi = Enzyme.my_methodinstance(mode, ft, tt, world, min_world, max_world)

    slotnames = Core.svec(Symbol("#self#"), :mode, :ft, :tt)
    stub = Core.GeneratedFunctionStub(primal_return_type, slotnames, Core.svec())
    mi === nothing && return stub(world, source, :(throw(MethodError(ft, tt, $world))))

    result = primal_return_type_world(mode, world, mi)
    code = Any[Core.ReturnNode(result)]
    # create an empty CodeInfo to return the result
    ci = Enzyme.create_fresh_codeinfo(primal_return_type, source, world, slotnames, code)
    ci.max_world = max_world[]

    ci.edges = Any[]
    # XXX: setting this edge does not give us proper method invalidation, see
    #      JuliaLang/julia#34962 which demonstrates we also need to "call" the kernel.
    #      invoking `code_llvm` also does the necessary codegen, as does calling the
    #      underlying C methods -- which GPUCompiler does, so everything Just Works.
    Enzyme.add_edge!(ci.edges, mi)

    return ci
end

@eval Base.@assume_effects :removable :foldable :nothrow @inline function primal_return_type(
    mode::Mode, ft::Type, tt::Type
)
    $(Expr(:meta, :generated_only))
    return $(Expr(:meta, :generated, primal_return_type_generator))
end
