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
    _native_call_stub() = nothing
    const _NATIVE_CALL_STUB_MI = Base.method_instance(_native_call_stub, Tuple{})

    function _native_stub_state(ninterp::CC.NativeInterpreter, ssaflag::UInt32=UInt32(0))
        nsv = CC.InferenceState(CC.InferenceResult(_NATIVE_CALL_STUB_MI), :no, ninterp)
        empty!(nsv.ip)
        nsv.ssaflags[1] = ssaflag
        push!(nsv.callstack, nsv)
        nsv.cycleid = nsv.frameid = 1
        return nsv
    end

    # On Julia 1.14+ (JuliaLang/julia#61714), `InferenceState{I}` parameterizes
    # `callstack` by `I`, so `NativeInterpreter` cannot push child frames onto a
    # `ReactantInterpreter` callstack. `ReactantNativeBridgeInterp` delegates
    # child-frame creation (`typeinf_edge`, `semi_concrete_eval_call`,
    # `const_prop_call`) to a detached `NativeInterpreter` stub frame while keeping
    # `from_interprocedural!` and `vtypes` narrowing directly on `sv`.
    struct ReactantNativeBridgeInterp <: AbstractInterpreter
        ninterp::CC.NativeInterpreter
    end
    for f in (
        :InferenceParams,
        :OptimizationParams,
        :get_inference_world,
        :get_inference_cache,
        :cache_owner,
        :method_table,
        :codegen_cache,
        :infer_compilation_signature,
    )
        @eval CC.$f(b::ReactantNativeBridgeInterp) = CC.$f(b.ninterp)
    end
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

    function CC.abstract_call_gf_by_type(
        b::ReactantNativeBridgeInterp,
        @nospecialize(f),
        arginfo::ArgInfo,
        si::StmtInfo,
        @nospecialize(atype),
        @nospecialize(vtypes::Union{CC.VarTable,Nothing}),
        sv::AbsIntState,
        max_methods::Int,
    )
        ret = Base.@invoke CC.abstract_call_gf_by_type(
            b::AbstractInterpreter,
            f::Any,
            arginfo::ArgInfo,
            si::StmtInfo,
            atype::Any,
            vtypes::Union{CC.VarTable,Nothing},
            sv::AbsIntState,
            max_methods::Int,
        )
        return Base.isready(ret) ? CC.Future{CallMeta}(ret[]) : ret
    end

    function CC.typeinf_edge(
        b::ReactantNativeBridgeInterp,
        method::Method,
        @nospecialize(atype),
        sparams::Core.SimpleVector,
        caller::AbsIntState,
        ::Bool,
        ::Bool,
        ::Bool,
    )
        ninterp = b.ninterp
        nsv = _native_stub_state(ninterp, CC.get_curr_ssaflag(caller))
        fut = CC.typeinf_edge(ninterp, method, atype, sparams, nsv, false, false, false)
        if !Base.isready(fut) || !isempty(nsv.tasks) || length(nsv.callstack) > 1
            reverse!(nsv.tasks)
            while true
                if length(nsv.callstack) > 1
                    CC.typeinf(ninterp, nsv.callstack[2])
                elseif !CC.doworkloop(ninterp, nsv)
                    break
                end
            end
        end
        CC.update_valid_age!(caller, CC.get_inference_world(ninterp), nsv.valid_worlds)
        append!(caller.edges, nsv.edges)
        return CC.Future(fut[]::CC.MethodCallResult)
    end

    function CC.semi_concrete_eval_call(
        b::ReactantNativeBridgeInterp,
        mi::Core.MethodInstance,
        result::CC.MethodCallResult,
        arginfo::ArgInfo,
        ::AbsIntState,
    )
        return CC.semi_concrete_eval_call(
            b.ninterp, mi, result, arginfo, _native_stub_state(b.ninterp)
        )
    end

    function CC.const_prop_call(
        b::ReactantNativeBridgeInterp,
        mi::Core.MethodInstance,
        result::CC.MethodCallResult,
        arginfo::ArgInfo,
        ::AbsIntState,
        concrete_eval_result::Union{Nothing,CC.ConstCallResult}=nothing,
    )
        argtypes = Any[CC.widenslotwrapper(t) for t in arginfo.argtypes]
        return CC.const_prop_call(
            b.ninterp,
            mi,
            result,
            ArgInfo(nothing, argtypes),
            _native_stub_state(b.ninterp),
            concrete_eval_result,
        )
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
            vtypes::Union{CC.VarTable,Nothing},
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

    # Builtins other than `Core.invoke` don't consult `REACTANT_METHOD_TABLE` or cache
    # foreign frames, and need `sv`/`vtypes` directly (e.g. `===`, `isa`, `getfield`).
    if f isa Core.Builtin && f !== Core.invoke
        return _invoke_abstract_call_known(interp, f, arginfo, si, vtypes, sv, max_methods)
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
            return _invoke_abstract_call_known(
                ReactantNativeBridgeInterp(ninterp), f, arginfo, si, vtypes, sv, max_methods
            )
        else
            # Note: mildly sus, but gabe said this was fine?
            @static if VERSION >= v"1.12"
                if hasproperty(sv, :interp)
                    sv.interp = ninterp
                    # sv2 = Compiler.OptimizationState(sv.result.linfo, ninterp)
                end
            end

            result = _invoke_abstract_call_known(
                ninterp, f, arginfo, si, vtypes, sv, max_methods
            )
            @static if VERSION >= v"1.12"
                if hasproperty(sv, :interp)
                    sv.interp = interp
                end
            end
            return result
        end
    else
        return _invoke_abstract_call_known(interp, f, arginfo, si, vtypes, sv, max_methods)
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
