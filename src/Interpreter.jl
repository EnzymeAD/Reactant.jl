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

# Julia 1.14 (JuliaLang/julia commit 62ca97f6) adds a `vtypes` argument after
# `si` to `abstract_call` and `abstract_call_known`. Follow Enzyme's flags
# (guarded by `isdefined` for older Enzyme releases):
# - `HAS_CALL_VTYPES`: whether `Core.Compiler.abstract_call*` takes `vtypes`.
# - `PASS_CALL_VTYPES`: whether `EnzymeInterpreter` forwards `vtypes` to `interp.handler`.
const HAS_CALL_VTYPES =
    isdefined(Enzyme.Compiler.Interpreter, :HAS_CALL_VTYPES) &&
    Enzyme.Compiler.Interpreter.HAS_CALL_VTYPES
const PASS_CALL_VTYPES =
    isdefined(Enzyme.Compiler.Interpreter, :PASS_CALL_VTYPES) &&
    Enzyme.Compiler.Interpreter.PASS_CALL_VTYPES

@static if CC.InferenceState isa UnionAll
    # On Julia 1.14+, `InferenceState{I}` and `IRInterpretationState{I}` parameterize
    # `callstack` by the interpreter type `I`, so `NativeInterpreter` cannot push frames
    # onto a `ReactantInterpreter`'s callstack via `assign_parentchild!`.
    # `ReactantNativeBridgeInterp` delegates to `NativeInterpreter`, resolving cache
    # misses and constant-propagation frames on `NativeInterpreter`'s own callstack so
    # every `Future` returned to `sv` is immediately ready and native `CodeInstance`s
    # remain cached under `cache_owner === nothing`.
    struct ReactantNativeBridgeInterp <: AbstractInterpreter
        ninterp::CC.NativeInterpreter
    end
    function CC.InferenceParams(interp::ReactantNativeBridgeInterp)
        return CC.InferenceParams(interp.ninterp)
    end
    function CC.OptimizationParams(interp::ReactantNativeBridgeInterp)
        return CC.OptimizationParams(interp.ninterp)
    end
    function CC.get_inference_world(interp::ReactantNativeBridgeInterp)
        return CC.get_inference_world(interp.ninterp)
    end
    function CC.get_inference_cache(interp::ReactantNativeBridgeInterp)
        return CC.get_inference_cache(interp.ninterp)
    end
    CC.cache_owner(interp::ReactantNativeBridgeInterp) = CC.cache_owner(interp.ninterp)
    function CC.may_discard_trees(interp::ReactantNativeBridgeInterp)
        return CC.may_discard_trees(interp.ninterp)
    end
    CC.method_table(interp::ReactantNativeBridgeInterp) = CC.method_table(interp.ninterp)
    CC.codegen_cache(interp::ReactantNativeBridgeInterp) = CC.codegen_cache(interp.ninterp)
    function CC.infer_compilation_signature(interp::ReactantNativeBridgeInterp)
        return CC.infer_compilation_signature(interp.ninterp)
    end
    CC.code_cache(interp::ReactantNativeBridgeInterp) = CC.code_cache(interp.ninterp)
    function CC.code_cache(
        interp::ReactantNativeBridgeInterp, extended_range::CC.WorldRange
    )
        return CC.code_cache(interp.ninterp, extended_range)
    end

    # `bridge` has `cache_owner === nothing` while frames on `sv`'s callstack belong to
    # `ReactantInterpreter`, so no cross-interpreter frame can match as a cycle.
    function CC.edge_matches_sv(
        ::ReactantNativeBridgeInterp,
        ::AbsIntState,
        ::Method,
        @nospecialize(sig),
        ::Core.SimpleVector,
        ::Bool,
        ::AbsIntState,
    )
        return false
    end

    function CC.abstract_eval_globalref(
        bridge::ReactantNativeBridgeInterp,
        g::GlobalRef,
        saw_latestworld::Bool,
        sv::AbsIntState,
    )
        if saw_latestworld
            return CC.RTEffects(Any, Any, CC.generic_getglobal_effects)
        end
        world = CC.get_inference_world(bridge.ninterp)
        valid_worlds, leaf = CC.binding_access_range(
            g, CC.binding_world_hints(world, sv), false
        )
        CC.update_valid_age!(sv, world, valid_worlds)
        return CC.abstract_eval_partition_load(bridge.ninterp, leaf)
    end

    function CC.abstract_call_gf_by_type(
        bridge::ReactantNativeBridgeInterp,
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(atype),
        @nospecialize(vtypes::Union{CC.VarTable,Nothing}),
        sv::AbsIntState,
        max_methods::Int,
    )
        ret = Base.@invoke CC.abstract_call_gf_by_type(
            bridge::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            atype::Any,
            vtypes::Union{CC.VarTable,Nothing},
            sv::AbsIntState,
            max_methods::Int,
        )
        # Convert an already-fulfilled `Future` (`later !== nothing` but assigned) into an
        # immediate `Future{CallMeta}` (`later === nothing`) so downstream `Future{CallMeta}`
        # continuations in `abstract_call_known` resolve eagerly without asserting
        # `sv.interp::typeof(bridge) === bridge`.
        return Base.isready(ret) ? CC.Future{CallMeta}(ret[]) : ret
    end

    function CC.typeinf_edge(
        bridge::ReactantNativeBridgeInterp,
        method::Method,
        @nospecialize(atype),
        sparams::Core.SimpleVector,
        caller::AbsIntState,
        edgecycle::Bool,
        edgelimited::Bool,
        edgerecursed::Bool,
    )
        ninterp = bridge.ninterp
        mi = Base.specialize_method(method, atype, sparams)
        force_inline = CC.is_stmt_inline(CC.get_curr_ssaflag(caller))
        cached, missing_source_edge = CC.lookup_cached_edge(
            ninterp, method, mi, caller, force_inline, edgecycle, edgelimited, edgerecursed
        )
        if cached !== nothing
            return cached
        end
        if missing_source_edge === nothing
            if !CC.InferenceParams(ninterp).force_enable_inference &&
                ccall(:jl_get_module_infer, Cint, (Any,), method.module) == 0
                CC.add_remark!(
                    ninterp,
                    caller,
                    "[typeinf_edge] Inference is disabled for the target module",
                )
                return CC.Future(
                    CC.MethodCallResult(
                        ninterp,
                        caller,
                        method,
                        Any,
                        Any,
                        Effects(),
                        nothing,
                        edgecycle,
                        edgelimited,
                        edgerecursed,
                    ),
                )
            end
            # Infer on `ninterp`'s own callstack to populate the global native cache.
            source_mode =
                force_inline ? CC.SOURCE_MODE_GET_SOURCE : CC.SOURCE_MODE_NOT_REQUIRED
            CC.typeinf_ext(ninterp, mi, source_mode)
            cached, missing_source_edge = CC.lookup_cached_edge(
                ninterp,
                method,
                mi,
                caller,
                force_inline,
                edgecycle,
                edgelimited,
                edgerecursed,
            )
            if cached !== nothing
                return cached
            end
        end
        # Recover local source (e.g. `force_inline` on a discarded-source CI) on
        # `ninterp`'s own callstack without touching `caller.callstack`.
        result = CC.InferenceResult(mi, CC.typeinf_lattice(ninterp))
        frame = CC.InferenceState(result, CC.CACHE_MODE_LOCAL, ninterp)
        if frame === nothing
            return CC.Future(
                CC.MethodCallResult(
                    ninterp,
                    caller,
                    method,
                    Any,
                    Any,
                    Effects(),
                    missing_source_edge,
                    edgecycle,
                    edgelimited,
                    edgerecursed,
                ),
            )
        end
        push!(frame.callstack, frame)
        frame.cycleid = frame.frameid = 1
        CC.typeinf(ninterp, frame)
        CC.update_valid_age!(caller, CC.get_inference_world(ninterp), frame.valid_worlds)
        call_result = nothing
        edge = missing_source_edge
        if CC.is_inferred(frame)
            if !result.tombstone
                call_result = CC.completed_inference_result(ninterp, frame)
                CC.update_valid_age!(
                    caller,
                    CC.get_inference_world(ninterp),
                    CC.proof_worlds(call_result.proof),
                )
            else
                proof = CC.LocalInferenceProof(
                    result.valid_worlds, Core.svec(CC.internal_result_edges(frame)...)
                )
                CC.add_inference_proof!(caller.edges, proof)
                CC.update_valid_age!(
                    caller, CC.get_inference_world(ninterp), CC.proof_worlds(proof)
                )
            end
            effects = result.ipo_effects
            if edge === nothing
                c = get(CC.code_cache(ninterp), mi, nothing)
                c isa Core.CodeInstance && (edge = c)
            end
        else
            effects = CC.effects_for_cycle(frame, method)
        end
        needs_mi_edge = edge === nothing && call_result === nothing
        if edge !== nothing
            CC.update_valid_age!(
                caller, CC.get_inference_world(ninterp), CC.proof_worlds(edge)
            )
        end
        return CC.Future(
            CC.MethodCallResult(
                ninterp,
                caller,
                method,
                frame.bestguess,
                CC.refine_exception_type(frame.exc_bestguess, effects),
                effects,
                edge,
                edgecycle,
                edgelimited,
                edgerecursed,
                call_result;
                force_edgecycle=false,
                needs_mi_edge,
            ),
        )
    end

    function CC.semi_concrete_eval_call(
        bridge::ReactantNativeBridgeInterp,
        mi::Core.MethodInstance,
        result::CC.MethodCallResult,
        arginfo::ArgInfo,
        sv::AbsIntState,
    )
        ninterp = bridge.ninterp
        call_result = result.call_result
        call_result isa CC.LocalInferenceResult || return nothing
        inf_result = call_result.result
        edge = result.edge
        edge isa Core.CodeInstance || return nothing
        proof = CC.inference_proof(call_result)
        inferred = inf_result.src
        CC.src_inlining_policy(ninterp, mi, inferred, NoCallInfo(), CC.IR_FLAG_NULL) ||
            return nothing
        irsv = CC.IRInterpretationState(
            ninterp, edge, mi, arginfo.argtypes, inferred, CC.proof_worlds(proof)
        )
        irsv === nothing && return nothing
        push!(irsv.callstack, irsv)
        irsv.frameid = 1
        rt, (nothrow, noub) = CC.ir_abstract_constant_propagation(ninterp, irsv)
        if !(isa(rt, Type) && Base.hasintersect(rt, Bool))
            ir = irsv.ir
            effects = result.effects
            if nothrow
                effects = Effects(effects; nothrow=true)
            end
            if noub
                effects = Effects(effects; noub=CC.ALWAYS_TRUE)
            end
            exct = CC.refine_exception_type(result.exct, effects)
            proof_edges = Any[]
            CC.add_inference_proof!(proof_edges, proof, edge)
            for info in ir.stmts.info
                CC.add_edges!(proof_edges, info)
            end
            append!(proof_edges, irsv.edges)
            semi_concrete_proof = CC.LocalInferenceProof(
                irsv.valid_worlds, Core.svec(proof_edges...)
            )
            semi_concrete_result = CC.SemiConcreteResult(
                edge, ir, effects, CC.spec_info(irsv); proof=semi_concrete_proof
            )
            return CC.ConstCallResult(rt, exct, semi_concrete_result, effects)
        end
        return nothing
    end

    function CC.const_prop_call(
        bridge::ReactantNativeBridgeInterp,
        mi::Core.MethodInstance,
        result::CC.MethodCallResult,
        arginfo::ArgInfo,
        sv::AbsIntState,
        concrete_eval_result::Union{Nothing,CC.ConstCallResult}=nothing,
    )
        ninterp = bridge.ninterp
        𝕃ᵢ = CC.typeinf_lattice(ninterp)
        forwarded_argtypes = CC.compute_forwarded_argtypes(ninterp, arginfo, sv)
        call_result = result.call_result
        if call_result isa CC.LocalInferenceResult
            cache_argtypes = call_result.result.argtypes
        else
            cache_argtypes = CC.matching_cache_argtypes(𝕃ᵢ, mi)
        end
        argtypes = CC.matching_cache_argtypes(𝕃ᵢ, mi, forwarded_argtypes, cache_argtypes)
        argtypes = CC.get_nospecializeinfer_argtypes(
            argtypes, cache_argtypes, mi.def::Method
        )
        inf_result = CC.constprop_cache_lookup(
            𝕃ᵢ,
            mi,
            argtypes,
            CC.get_inference_cache(ninterp),
            CC.get_inference_world(ninterp),
        )
        if inf_result === missing || inf_result isa CC.InferenceResult
            return nothing
        elseif inf_result isa CC.LocalInferenceResult
            return CC.return_localcache_result(ninterp, inf_result, sv)
        end
        overridden_by_const = falses(length(argtypes))
        for i in 1:length(argtypes)
            if argtypes[i] !== CC.argtype_by_index(cache_argtypes, i)
                overridden_by_const[i] = true
            end
        end
        if !any(overridden_by_const)
            return nothing
        end
        inf_result = CC.InferenceResult(mi, argtypes, overridden_by_const)
        frame = CC.InferenceState(inf_result, :local, ninterp)
        frame === nothing && return nothing
        push!(frame.callstack, frame)
        frame.cycleid = frame.frameid = 1
        if !CC.typeinf(ninterp, frame)
            sv.time_caches += frame.time_caches
            sv.time_paused += frame.time_paused
            inf_result.cache_world = CC.get_inference_world(ninterp)::UInt
            push!(CC.get_inference_cache(ninterp), inf_result)
            return nothing
        end
        if inf_result.tombstone
            return nothing
        end
        if concrete_eval_result !== nothing &&
            isa(forwarded_argtypes, Union{CC.SimpleArgtypes,CC.ForwardableArgtypes})
            inf_result.result = concrete_eval_result.rt
            inf_result.ipo_effects = concrete_eval_result.effects
        end
        proof = CC.const_prop_inference_proof(frame, result, concrete_eval_result)
        local_result = CC.LocalInferenceResult(
            inf_result, proof, CC.get_inference_world(ninterp)
        )
        push!(CC.get_inference_cache(ninterp), local_result)
        return CC.const_prop_result(local_result)
    end
end

@static if PASS_CALL_VTYPES
    @inline function set_reactant_abi(
        interp::Enzyme.Compiler.Interpreter.EnzymeInterpreter{typeof(set_reactant_abi)},
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(vtypes::Union{CC.VarTable,Nothing}),
        sv::AbsIntState,
        max_methods::Int,
    )
        return _set_reactant_abi(interp, f, arginfo, si, vtypes, sv, max_methods)
    end
else
    @inline function set_reactant_abi(
        interp::Enzyme.Compiler.Interpreter.EnzymeInterpreter{typeof(set_reactant_abi)},
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        sv::AbsIntState,
        max_methods::Int,
    )
        @static if HAS_CALL_VTYPES
            # Enzyme releases prior to EnzymeAD/Enzyme.jl#4475 omit `vtypes`;
            # Julia 1.14 asserts `vtypes !== nothing` whenever `fargs !== nothing`
            # on an `InferenceState`.
            arginfo = ArgInfo(nothing, arginfo.argtypes)
        end
        return _set_reactant_abi(interp, f, arginfo, si, nothing, sv, max_methods)
    end
end

@inline function _set_reactant_abi(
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
            ret = @static if HAS_CALL_VTYPES
                Core.Compiler.abstract_call(
                    interp, arginfo2::ArgInfo, si2, vtypes, sv, max_methods
                )
            else
                Core.Compiler.abstract_call(interp, arginfo2::ArgInfo, si2, sv, max_methods)
            end
            @static if isdefined(Core.Compiler, :Future)
                return Core.Compiler.Future{Core.Compiler.CallMeta}(
                    _wrap_call_with_reactant_meta, ret, interp, sv
                )
            else
                return _wrap_call_with_reactant_meta(ret)
            end
        end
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
        ninterp = Core.Compiler.NativeInterpreter(interp.world)
        @static if CC.InferenceState isa UnionAll
            bridge = ReactantNativeBridgeInterp(ninterp)
            return @static if HAS_CALL_VTYPES
                Base.@invoke abstract_call_known(
                    bridge::AbstractInterpreter,
                    f::Any,
                    arginfo::ArgInfo,
                    si::StmtInfo,
                    vtypes::Union{CC.VarTable,Nothing},
                    sv::AbsIntState,
                    max_methods::Int,
                )
            else
                Base.@invoke abstract_call_known(
                    bridge::AbstractInterpreter,
                    f::Any,
                    arginfo::ArgInfo,
                    si::StmtInfo,
                    sv::AbsIntState,
                    max_methods::Int,
                )
            end
        else
            # Note: mildly sus, but gabe said this was fine?
            @static if VERSION >= v"1.12"
                if hasproperty(sv, :interp)
                    sv.interp = ninterp
                    # sv2 = Compiler.OptimizationState(sv.result.linfo, ninterp)
                end
            end

            result = @static if HAS_CALL_VTYPES
                Base.@invoke abstract_call_known(
                    ninterp::Core.Compiler.NativeInterpreter,
                    f::Any,
                    arginfo::ArgInfo,
                    si::StmtInfo,
                    vtypes::Union{CC.VarTable,Nothing},
                    sv::AbsIntState,
                    max_methods::Int,
                )
            else
                Base.@invoke abstract_call_known(
                    ninterp::Core.Compiler.NativeInterpreter,
                    f::Any,
                    arginfo::ArgInfo,
                    si::StmtInfo,
                    sv::AbsIntState,
                    max_methods::Int,
                )
            end
            @static if VERSION >= v"1.12"
                if hasproperty(sv, :interp)
                    sv.interp = interp
                end
            end
            return result
        end
    else
        return @static if HAS_CALL_VTYPES
            Base.@invoke abstract_call_known(
                interp::AbstractInterpreter,
                f::Any,
                arginfo::ArgInfo,
                si::StmtInfo,
                vtypes::Union{CC.VarTable,Nothing},
                sv::AbsIntState,
                max_methods::Int,
            )
        else
            Base.@invoke abstract_call_known(
                interp::AbstractInterpreter,
                f::Any,
                arginfo::ArgInfo,
                si::StmtInfo,
                sv::AbsIntState,
                max_methods::Int,
            )
        end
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
