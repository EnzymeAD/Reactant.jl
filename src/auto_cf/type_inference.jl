const CC = Core.Compiler
using Reactant
include("type_inference_context.jl")

@noinline traced_protection(x::TracedRNumber{Bool}) = Base.inferencebarrier(x)::Bool
@skip_rewrite_func traced_protection

@noinline upgrade(x) = Ops.constant(x)
@noinline upgrade(x::Union{TracedRNumber,TracedRArray}) = x
@skip_rewrite_func upgrade

@enum UpgradeSlot NoUpgrade UpgradeLocally UpgradeDefinition UpgradeDefinitionGlobal

function protect_goto_if_not!(frame::CC.InferenceState, bb)
    goto_if_not_index = terminator_index(frame.cfg, bb)
    (; cond, dest::Int) = frame.src.code[goto_if_not_index]::Core.GotoIfNot
    ssa = add_instruction!(
        frame,
        goto_if_not_index - 1,
        Expr(:call, GlobalRef(@__MODULE__, :traced_protection), cond),
    )

    return modify_instruction!(frame, goto_if_not_index + 1, Core.GotoIfNot(ssa, dest + 1))
end

function reset_frame!(interp::CC.AbstractInterpreter, frame::CC.InferenceState)
    fill!(frame.src.ssavaluetypes, Union{})
    frame.currbb = frame.currpc = 1
    frame.ip = BitSet(1)
    frame.ssavalue_uses = CC.find_ssavalue_uses(frame.src.code, length(frame.ssavaluetypes))
    frame.bb_vartables[2:end] .= nothing
    empty!(frame.edges)
    frame.bestguess = Union{}
    argtypes = frame.linfo.specTypes.types
    nargtypes = length(argtypes)
    for i in 1:length(frame.slottypes)
        argtyp = (i > nargtypes) ? Union{} : argtypes[i]
        if argtyp === Bool && CC.has_conditional(CC.typeinf_lattice(interp))
            argtyp = CC.Conditional(i, Core.Const(true), Core.Const(false))
        end
        frame.slottypes[i] = argtyp
        (frame.bb_vartables[1]::Vector{CC.VarState})[i] = CC.VarState(argtyp, i > nargtypes)
    end
    return nothing
end

warnlength::Int = 2500
#TODO: back to previous way to do this
function CC.typeinf(interp::ReactantInterp, frame::CC.InferenceState)
    time_before = CC._time_ns()
    callstack = frame.callstack::Vector{CC.AbsIntState}
    nextstates = CC.CurrentState[]
    takenext = frame.frameid
    minwarn = warnlength
    while takenext >= frame.frameid
        callee = takenext == 0 ? frame : (callstack[takenext]::CC.InferenceState)
        #@error "vroum vroum" callee.linfo callee.frameid takenext
        if !isempty(callstack)
            if length(callstack) - frame.frameid >= minwarn
                topmethod = callstack[1].linfo
                topmethod.def isa Method || (topmethod = callstack[2].linfo)
                print(
                    Core.stderr,
                    "info: inference of ",
                    topmethod,
                    " exceeding ",
                    length(callstack),
                    " frames (may be slow).\n",
                )
                minwarn *= 2
            end
            topcallee = (callstack[end]::CC.InferenceState)
            if topcallee.cycleid != callee.cycleid
                callee = topcallee
                takenext = length(callstack)
            end
        end
        interp = callee.interp
        nextstateid = takenext + 1 - frame.frameid
        while length(nextstates) < nextstateid
            push!(nextstates, CC.CurrentState())
        end
        if CC.doworkloop(interp, callee)
            # First drain the workloop. Note that since some scheduled work doesn't
            # affect the result (e.g. cfunction or abstract_call_method on
            # get_compileable_sig), but still must be finished up since it may see and
            # change the local variables of the InferenceState at currpc, we do this
            # even if the nextresult status is already completed.
        elseif isdefined(nextstates[nextstateid], :result) || !isempty(callee.ip)
            # Next make progress on this frame
            prev = length(callee.tasks) + 1
            #CUSTOM TYPE INFERENCE
            begin
                current_state =
                    if true &&
                        (@static (VERSION < v"1.13" && VERSION > v"1.12")) &&
                        callee.mod == Main &&
                        is_traced(callee.linfo.specTypes) &&
                        (typeof(interp) == ReactantInterp)
                        meta = get_meta(interp)
                        AUTO_CF_LOG[] && (
                            haskey(meta.analysis_map, mi_key(callee.linfo)) ||
                            @info "auto control flow tracing enabled: $(callee.linfo)"
                        )
                        mi_analysis = get!(meta.analysis_map, mi_key(callee.linfo)) do
                            normalize_exit!(callee)
                            AUTO_CF_LOG[] && @error "callee" callee.cfg callee.src
                            cf_tree = control_flow_extraction(callee.cfg)
                            acf_propagation!(cf_tree)
                            return Analysis(; tree=cf_tree)
                        end

                        tmp = typeinf_local_traced(
                            interp, callee, nextstates[nextstateid], mi_analysis
                        )
                        if isnothing(tmp)
                            reset_frame!(interp, callee)
                            CC.CurrentState()
                        else
                            tmp
                        end
                    else
                        CC.typeinf_local(interp, callee, nextstates[nextstateid])
                    end
                nextstates[nextstateid] = current_state
                reverse!(callee.tasks, prev)
            end

        elseif callee.cycleid == length(callstack)
            # With no active ip's and no cycles, frame is done
            time_now = CC._time_ns()
            callee.time_self_ns += (time_now - time_before)
            time_before = time_now
            CC.finish_nocycle(interp, callee, time_before)
            callee.frameid == 0 && break
            takenext = length(callstack)
            nextstateid = takenext + 1 - frame.frameid
            #@assert length(nextstates) == nextstateid + 1
            #@assert all(i -> !isdefined(nextstates[i], :result), nextstateid+1:length(nextstates))
            resize!(nextstates, nextstateid)
            continue
        elseif callee.cycleid == callee.frameid
            # If the current frame is the top part of a cycle, check if the whole cycle
            # is done, and if not, pick the next item to work on.
            time_now = CC._time_ns()
            callee.time_self_ns += (time_now - time_before)
            time_before = time_now
            no_active_ips_in_cycle = true
            for i in callee.cycleid:length(callstack)
                caller = callstack[i]::CC.InferenceState
                @assert caller.cycleid == callee.cycleid
                if !isempty(caller.tasks) ||
                    isdefined(nextstates[i + 1 - frame.frameid], :result) ||
                    !isempty(caller.ip)
                    no_active_ips_in_cycle = false
                    break
                end
            end
            if no_active_ips_in_cycle
                CC.finish_cycle(interp, callstack, callee.cycleid, time_before)
            end
            takenext = length(callstack)
            nextstateid = takenext + 1 - frame.frameid
            if no_active_ips_in_cycle
                #@assert all(i -> !isdefined(nextstates[i], :result), nextstateid+1:length(nextstates))
                resize!(nextstates, nextstateid)
            else
                #@assert length(nextstates) == nextstateid
            end
            continue
        else
            # Continue to the next frame in this cycle
            takenext = takenext - 1
        end
        time_now = CC._time_ns()
        callee.time_self_ns += (time_now - time_before)
        time_before = time_now
    end
    #@assert all(nextresult -> !isdefined(nextresult, :result), nextstates)
    AUTO_CF_LOG[] &&
        haskey(get_meta(interp).analysis_map, mi_key(frame.linfo)) &&
        @error "end type inference:" frame.linfo frame.src
    return CC.is_inferred(frame)
end

function typeinf_local_traced(
    interp::CC.AbstractInterpreter,
    frame::CC.InferenceState,
    nextresult::CC.CurrentState,
    mi_analysis::Analysis,
)
    cf_tree = mi_analysis.tree
    @assert !CC.is_inferred(frame)
    W = frame.ip
    ssavaluetypes = frame.ssavaluetypes
    bbs = frame.cfg.blocks
    nbbs = length(bbs)
    𝕃ᵢ = CC.typeinf_lattice(interp)
    states = frame.bb_vartables
    saw_latestworld = frame.bb_saw_latestworld
    currbb = frame.currbb
    currpc = frame.currpc

    if isdefined(nextresult, :result)
        # for reasons that are fairly unclear, some state is arbitrarily on the stack instead in the InferenceState as normal
        bbstart = nextresult.bbstart
        bbend = nextresult.bbend
        currstate = nextresult.currstate
        currsaw_latestworld = nextresult.currsaw_latestworld
        stmt = frame.src.code[currpc]

        result = CC.abstract_eval_basic_statement(
            interp,
            stmt,
            CC.StatementState(currstate, currsaw_latestworld),
            frame,
            nextresult.result,
        )
        #@info "$stmt : $result"
        cf_tree = move_tree_position(cf_tree, currbb)
        traced_cf = current_tree_traced_cf(cf_tree)
        terminal_block_if = current_if_terminal(cf_tree, currbb)
        @goto injected_result
    end

    if currbb != 1
        currbb = frame.currbb = Base._bits_findnext(W.bits, 1)::Int # next basic block
    end
    currstate = Base.copy(states[currbb]::CC.VarTable)
    currsaw_latestworld = saw_latestworld[currbb]

    while currbb <= nbbs
        Base.delete!(W, currbb)
        bbstart = first(bbs[currbb].stmts)
        bbend = last(bbs[currbb].stmts)

        cf_tree = move_tree_position(cf_tree, currbb)
        traced_cf = current_tree_traced_cf(cf_tree)
        terminal_block_if = current_if_terminal(cf_tree, currbb)
        #@warn "current pos" currbb cf_tree traced_cf
        currpc = bbstart - 1
        while currpc < bbend
            currpc += 1
            frame.currpc = currpc
            stmt = frame.src.code[currpc]
            # If we're at the end of the basic block ...
            if currpc == bbend
                # Handle control flow
                if isa(stmt, Core.GotoNode)
                    succs = bbs[currbb].succs
                    @assert length(succs) == 1
                    nextbb = succs[1]
                    ssavaluetypes[currpc] = Any
                    CC.handle_control_backedge!(interp, frame, currpc, stmt.label)
                    CC.add_curr_ssaflag!(frame, CC.IR_FLAG_NOTHROW)
                    @goto branch
                elseif isa(stmt, Core.GotoIfNot)
                    condx = stmt.cond
                    condslot = CC.ssa_def_slot(condx, frame)
                    condt = CC.abstract_eval_value(
                        interp,
                        condx,
                        CC.StatementState(currstate, currsaw_latestworld),
                        frame,
                    )

                    #AutoCF: detect traced cf
                    begin
                        #@error "fi" cf_tree cf_tree.node cf_tree.children currbb
                        for child in cf_tree.children
                            #@info "fou" child.node.header_bb currbb condt
                            child.node.header_bb == currbb || continue
                            #NOTE: no traced control-flow can be made traced after an upgrade
                            (child.traced == Untyped || child.traced == No) || continue
                            child.traced = No
                            if (child.node isa LoopStructure) && (child.node.kind == For)
                                if is_traced(frame.src.ssavaluetypes[condx.id - 3])
                                    child.traced = Yes
                                    return nothing #TODO: suspicious
                                end
                            else
                                if condt == TracedRNumber{Bool}
                                    #@info "foufou"
                                    child.traced = Yes
                                    protect_goto_if_not!(frame, currbb)
                                    return nothing
                                end
                            end
                        end
                    end

                    if condt === Base.Bottom
                        ssavaluetypes[currpc] = Base.Bottom
                        empty!(frame.pclimitations)
                        @goto find_next_bb
                    end
                    orig_condt = condt
                    if !(isa(condt, Core.Const) || isa(condt, CC.Conditional)) &&
                        isa(condslot, Core.SlotNumber)
                        # if this non-`Conditional` object is a slot, we form and propagate
                        # the conditional constraint on it
                        condt = CC.Conditional(
                            condslot, Core.Const(true), Core.Const(false)
                        )
                    end
                    condval = CC.maybe_extract_const_bool(condt)
                    nothrow = (condval !== nothing) || CC.:(⊑)(𝕃ᵢ, orig_condt, Bool)
                    if nothrow
                        CC.add_curr_ssaflag!(frame, CC.IR_FLAG_NOTHROW)
                    else
                        CC.update_exc_bestguess!(interp, TypeError, frame)
                        CC.propagate_to_error_handler!(
                            currstate, currsaw_latestworld, frame, 𝕃ᵢ
                        )
                        CC.merge_effects!(interp, frame, CC.EFFECTS_THROWS)
                    end

                    if !Base.isempty(frame.pclimitations)
                        # we can't model the possible effect of control
                        # dependencies on the return
                        # directly to all the return values (unless we error first)
                        condval isa Bool || union!(frame.limitations, frame.pclimitations)
                        empty!(frame.pclimitations)
                    end

                    ssavaluetypes[currpc] = Any
                    if condval === true
                        @goto fallthrough
                    else
                        if !nothrow && !Base.hasintersect(CC.widenconst(orig_condt), Bool)
                            ssavaluetypes[currpc] = Base.Bottom
                            @goto find_next_bb
                        end

                        succs = bbs[currbb].succs
                        if length(succs) == 1
                            @assert condval === false || (stmt.dest === currpc + 1)
                            nextbb = succs[1]
                            @goto branch
                        end
                        @assert length(succs) == 2
                        truebb = currbb + 1
                        falsebb = succs[1] == truebb ? succs[2] : succs[1]
                        if condval === false
                            nextbb = falsebb
                            CC.handle_control_backedge!(interp, frame, currpc, stmt.dest)
                            @goto branch
                        end

                        # We continue with the true branch, but process the false
                        # branch here.
                        if isa(condt, CC.Conditional)
                            else_change = CC.conditional_change(
                                𝕃ᵢ,
                                currstate,
                                condt,
                                #=then_or_else=#
                                false,
                            )
                            if else_change !== nothing
                                elsestate = Base.copy(currstate)
                                CC.stoverwrite1!(elsestate, else_change)
                            elseif condslot isa Core.SlotNumber
                                elsestate = Base.copy(currstate)
                            else
                                elsestate = currstate
                            end
                            if condslot isa Core.SlotNumber # refine the type of this conditional object itself for this else branch
                                CC.stoverwrite1!(
                                    elsestate,
                                    CC.condition_object_change(
                                        currstate,
                                        condt,
                                        condslot,
                                        #=then_or_else=#
                                        false,
                                    ),
                                )
                            end
                            else_changed = CC.update_bbstate!(
                                𝕃ᵢ, frame, falsebb, elsestate, currsaw_latestworld
                            )
                            then_change = CC.conditional_change(
                                𝕃ᵢ,
                                currstate,
                                condt,
                                #=then_or_else=#
                                true,
                            )
                            thenstate = currstate
                            if then_change !== nothing
                                CC.stoverwrite1!(thenstate, then_change)
                            end
                            if condslot isa Core.SlotNumber # refine the type of this conditional object itself for this then branch
                                CC.stoverwrite1!(
                                    thenstate,
                                    CC.condition_object_change(
                                        currstate,
                                        condt,
                                        condslot,
                                        #=then_or_else=#
                                        true,
                                    ),
                                )
                            end
                        else
                            else_changed = CC.update_bbstate!(
                                𝕃ᵢ, frame, falsebb, currstate, currsaw_latestworld
                            )
                        end
                        if else_changed
                            CC.handle_control_backedge!(interp, frame, currpc, stmt.dest)
                            push!(W, falsebb)
                        end
                        @goto fallthrough
                    end
                elseif isa(stmt, Core.ReturnNode)
                    rt = CC.abstract_eval_value(
                        interp,
                        stmt.val,
                        CC.StatementState(currstate, currsaw_latestworld),
                        frame,
                    )
                    if CC.update_bestguess!(interp, frame, currstate, rt)
                        CC.update_cycle_worklists!(
                            frame
                        ) do caller::CC.InferenceState, caller_pc::Int
                            # no reason to revisit if that call-site doesn't affect the final result
                            return caller.ssavaluetypes[caller_pc] !== Any
                        end
                    end
                    ssavaluetypes[currpc] = Any
                    @goto find_next_bb
                elseif isa(stmt, Core.EnterNode)
                    ssavaluetypes[currpc] = Any
                    CC.add_curr_ssaflag!(frame, CC.IR_FLAG_NOTHROW)
                    if isdefined(stmt, :scope)
                        scopet = CC.abstract_eval_value(
                            interp,
                            stmt.scope,
                            CC.StatementState(currstate, currsaw_latestworld),
                            frame,
                        )
                        handler = CC.gethandler(frame, currpc + 1)::CC.TryCatchFrame
                        @assert handler.scopet !== nothing
                        if !CC.(:⊑)(𝕃ᵢ, scopet, handler.scopet)
                            handler.scopet = CC.tmerge(𝕃ᵢ, scopet, handler.scopet)
                            if isdefined(handler, :scope_uses)
                                for bb in handler.scope_uses
                                    push!(W, bb)
                                end
                            end
                        end
                    end
                    @goto fallthrough
                elseif Base.isexpr(stmt, :leave)
                    ssavaluetypes[currpc] = Any
                    @goto fallthrough
                end
                # Fall through terminator - treat as regular stmt
            end
            # Process non control-flow statements
            @assert isempty(frame.tasks)
            sstate = CC.StatementState(currstate, currsaw_latestworld)
            result = CC.abstract_eval_basic_statement(interp, stmt, sstate, frame)
            #@info "$stmt : $result"
            if result isa CC.Future{CC.RTEffects}
                return CC.CurrentState(
                    result, currstate, currsaw_latestworld, bbstart, bbend
                )
            else
                @label injected_result
                (; rt, exct, effects, changes, refinements, currsaw_latestworld) = result
            end
            effects === nothing || CC.merge_override_effects!(interp, effects, frame)
            if !CC.has_curr_ssaflag(frame, CC.IR_FLAG_NOTHROW)
                if exct !== Union{}
                    CC.update_exc_bestguess!(interp, exct, frame)
                    # TODO: assert that these conditions match. For now, we assume the `nothrow` flag
                    # to be correct, but allow the exct to be an over-approximation.
                end
                CC.propagate_to_error_handler!(currstate, currsaw_latestworld, frame, 𝕃ᵢ)
            end

            #AutoCF: upgrade slots
            begin
                if !isnothing(terminal_block_if)
                    if !(stmt isa Core.SlotNumber)
                        terminal_block_if = nothing
                    else
                        terminal_if_union_handling!(frame, rt, stmt, terminal_block_if) && (
                            invalidate_slot_definition_analysis!(mi_analysis);
                            return nothing
                        )
                    end
                end

                if !isnothing(traced_cf)
                    slot_state = check_and_upgrade_slot!(
                        mi_analysis, traced_cf::Tree, frame, stmt, rt, currstate
                    )
                    #TODO: inference doesn't need to be fully reset in every case: simpler for correctness to handle that this way for now.
                    #slot_state == NoUpgrade || @warn "Apply Rule" slot_state stmt
                    if slot_state === UpgradeDefinition #Slot Upgrade ...
                        return nothing
                    elseif slot_state === UpgradeDefinitionGlobal
                        return nothing
                    elseif slot_state === UpgradeLocally
                        return nothing
                    end
                end

                #NOTE: Slot upgrade must be placed before any slot/ssa table change
            end

            if rt === Base.Bottom
                ssavaluetypes[currpc] = Base.Bottom
                # Special case: Bottom-typed PhiNodes do not error (but must also be unused)
                if isa(stmt, Core.PhiNode)
                    continue
                end
                @goto find_next_bb
            end
            if changes !== nothing
                CC.stoverwrite1!(currstate, changes)
            end
            if refinements isa CC.SlotRefinement
                CC.apply_refinement!(
                    𝕃ᵢ, refinements.slot, refinements.typ, currstate, changes
                )
            elseif refinements isa Vector{Any}
                for i in 1:length(refinements)
                    newtyp = refinements[i]
                    newtyp === nothing && continue
                    CC.apply_refinement!(𝕃ᵢ, Core.SlotNumber(i), newtyp, currstate, changes)
                end
            end
            if rt === nothing
                ssavaluetypes[currpc] = Any
                continue
            end

            #AutoCF: Loops can be upgraded when the body contain a traced result
            begin
                if can_upgrade_loop(traced_cf, rt)
                    #NOTE: can rewrite the entire branch of control-flow structure to traced control-flow: reset the entire type inference
                    rewrite_loop_branch!(traced_cf, frame)
                    return nothing
                end
            end

            CC.record_ssa_assign!(𝕃ᵢ, currpc, rt, frame)
        end # for currpc in bbstart:bbend

        # Case 1: Fallthrough termination
        begin
            @label fallthrough
            nextbb = currbb + 1
        end

        # Case 2: Directly branch to a different BB
        begin
            @label branch
            if CC.update_bbstate!(𝕃ᵢ, frame, nextbb, currstate, currsaw_latestworld)
                push!(W, nextbb)
            end
        end

        # Case 3: Control flow ended along the current path (converged, return or throw)
        begin
            @label find_next_bb
            currbb = frame.currbb = Base._bits_findnext(W.bits, 1)::Int # next basic block
            currbb == -1 && break # the working set is empty
            currbb > nbbs && break

            nexttable = states[currbb]
            if nexttable === nothing
                CC.init_vartable!(currstate, frame)
            else
                CC.stoverwrite!(currstate, nexttable)
            end
        end

        #TODO: add to change No in the traced tree to Untyped
    end # while currbb <= nbbs

    return CC.CurrentState()
end

function move_tree_position(tree::Tree, currbb::Int)::Tree
    if !isnothing(tree.node) && !(currbb in tree.node)
        return move_tree_position(tree.parent[], currbb)
    end
    for child in tree.children
        if currbb in child.node
            return move_tree_position(child, currbb)
        end
    end
    return tree
end

function current_tree_traced_cf(tree::Tree)::Union{Nothing,Tree}
    isnothing(tree.node) && return nothing
    #NOTE: even non traced loop must be returned by this in order to upgrade control-flow
    tree.node isa LoopStructure && return tree
    (tree.traced == No || tree.traced == Untyped) || return tree
    return current_tree_traced_cf(tree.parent[])
end

function current_if_terminal(tree::Tree, currbb::Int)::Union{Nothing,IfStructure}
    for child in tree.children
        child.traced == Yes || continue
        node = child.node
        node isa IfStructure || continue
        node.terminal_bb == currbb || continue
        return node
    end
    return nothing
end

function terminal_if_union_handling!(
    frame::CC.InferenceState, rt::Type, stmt, terminal_block_if::IfStructure
)
    if rt isa Union
        union_types = Base.uniontypes(rt)
        if length(union_types) > 1
            #TODO: proper check: must change an union only in case like this: Union{Int, Traced{Int}}
            if length(is_traced.(union_types)) == 1
                if haskey(terminal_block_if.meta, :unbalanced_slots)
                    stmt in terminal_block_if.meta[:unbalanced_slots] &&
                        error("cannot support $stmt : $rt")
                else
                    terminal_block_if.meta[:unbalanced_slots] = Set{Core.SlotNumber}()
                end
                push!(terminal_block_if.meta[:unbalanced_slots], stmt)
                if_head_block = terminal_block_if.header_bb
                terminator_pos = terminator_index(frame.cfg, if_head_block)
                upgrade_pos = terminator_pos - 2
                add_instruction!(frame, upgrade_pos, stmt)
                #@error "missing slot in if branch: upgrade $stmt : $rt"
                #@error frame.src
                add_instruction!(
                    frame,
                    upgrade_pos + 1,
                    Expr(
                        :(=),
                        stmt,
                        Expr(
                            :call,
                            GlobalRef(@__MODULE__, :upgrade),
                            Core.SSAValue(upgrade_pos + 1),
                        ),
                    ),
                )
                return true
            end
        end
    end
    return false
end

#HACK: add a general T to Traced{T} conversion
function traced_iterator(::Type{Union{Nothing,Tuple{T,T}}}) where {T}
    is_traced(T) && return T
    Tout = TracedRNumber{T}
    return Union{Nothing,Tuple{Tout,Nothing}}
end

traced_iterator(t::Type{Tuple{T,T}}) where {T} = traced_iterator(Union{Nothing,t})

traced_iterator(t) = begin
    if !is_traced(t)
        error("fallback $t")
    end
    t
end

function can_upgrade_loop(traced_cf::Union{Nothing,Tree}, rt)
    !isnothing(traced_cf) || return false
    traced_cf.node isa LoopStructure || return false
    traced_cf.traced == No || return false
    is_traced(rt) || return false
    return true
end

#NOTE: for JETLS
can_upgrade_loop(::Nothing, ::Any) = false

# a = expr
# =>
# a = upgrade(expr)
# do nothing if expr is already an upgrade call
function apply_slot_upgrade!(frame::CC.InferenceState, pos::Int, rt)::Bool
    #@warn "upgrade slot $pos $rt"
    stmt = frame.src.code[pos]
    @assert Base.isexpr(stmt, :(=)) "$stmt"
    r = stmt.args[2]
    if Base.isexpr(r, :call)
        r.args[1] == GlobalRef(@__MODULE__, :upgrade) && return false
        if r.args[1] == GlobalRef(Base, :iterate)
            new_type = traced_iterator(rt)
            frame.src.code[pos] = Expr(
                :(=),
                stmt.args[1],
                Expr(:call, GlobalRef(Base, :iterate), new_type, r.args[2:end]...),
            )
            return true
        end
        frame.src.code[pos] = stmt.args[2]
        add_instruction!(
            frame,
            pos,
            Expr(
                :(=),
                stmt.args[1],
                Expr(:call, GlobalRef(@__MODULE__, :upgrade), Core.SSAValue(pos)),
            );
            next_bb=false,
        )
    elseif r isa Core.SlotNumber || r isa Core.SSAValue || true #TODO: for expr we must create a new call and the expr
        frame.src.code[pos] = Expr(
            :(=), stmt.args[1], Expr(:call, GlobalRef(@__MODULE__, :upgrade), stmt.args[2])
        )
    else
        error("unsupported slot upgrade $stmt")
    end
    return true
end

@inline function check_and_upgrade_slot!(
    an::Analysis, tree::Tree, frame::CC.InferenceState, stmt, rt, currstate
)
    stmt isa Expr || return NoUpgrade
    stmt.head == :(=) || return NoUpgrade
    rt_traced = is_traced(rt)::Bool
    slot = stmt.args[1].id
    slot_type::Type = CC.widenconst(currstate[slot].typ)
    #If the stmt is traced: if the slot is traced or not set, don't need to upgrade the slot
    rt_traced &&
        (is_traced(slot_type) || slot_type === Union{} || slot_type == Nothing) &&
        return NoUpgrade

    last_cf = tree.node
    if last_cf isa IfStructure
        (frame.currbb in last_cf.true_bbs || frame.currbb in last_cf.false_bbs) ||
            return NoUpgrade
        #inside a traced_if, slot must be upgraded to a traced type
        sa = get_slot_analysis(an, frame)::SlotAnalysis
        # if traced
        isempty(
            setdiff(sa.slot_bb_usage[slot], union(last_cf.true_bbs, last_cf.false_bbs))
        ) && return NoUpgrade

        return if apply_slot_upgrade!(frame, frame.currpc, rt)
            UpgradeLocally
        else
            NoUpgrade
        end

        #no need to change frame furthermore
    elseif last_cf isa LoopStructure
        (tree.traced == Yes || tree.traced == Upgraded) || return NoUpgrade
        if (!rt_traced && is_traced(slot_type))
            return if apply_slot_upgrade!(frame, frame.currpc, rt)
                UpgradeLocally
            else
                NoUpgrade
            end
        end
        sa = get_slot_analysis(an, frame)::SlotAnalysis
        slot_definition_pos = sa.slot_stmt_def[slot]
        slot_definition_bb = CC.block_for_inst(frame.cfg, slot_definition_pos)
        slot_definition_bb in last_cf.body_bbs && return NoUpgrade
        for_stack_cond =
            (last_cf.kind == For) && (
                slot_definition_bb == last_cf.header_bb ||
                in_branch(an.tree, slot_definition_bb)
            )
        while_stack_cond =
            (last_cf.kind == While) && (slot_definition_bb + 1 == last_cf.header_bb) #While loops to header block: slot upgrade must be done before this block
        if for_stack_cond || while_stack_cond
            #branch upgrade
            #the slot has been upgraded: find read of the slot inside the current traced stack: if any, we must restart the inference from there
            return if apply_slot_upgrade!(frame, slot_definition_pos, rt)
                UpgradeDefinition
            else
                NoUpgrade
            end
        else
            #global upgrade: add a new slot
            new_slot_def_pos = if last_cf.header_bb == 1
                #first block contains argument to slot write: new instructions must be placed after (otherwise all the IR is dead)
                new_index = 0
                for i in frame.cfg.blocks[1].stmts
                    local_stmt = frame.src.code[i]
                    local_stmt isa Expr &&
                        local_stmt.head == :(=) &&
                        typeof.(frame.src.code[i].args) ==
                        [Core.SlotNumber, Core.SlotNumber] &&
                        continue
                    local_stmt isa Core.NewvarNode && continue
                    new_index = i
                    break
                end
                new_index
            else
                frame.cfg.blocks[last_cf.header_bb].stmts.start - 1
            end
            slot = stmt.args[1]
            #CodeInfo: Cannot use a slot inside a call
            add_instruction!(frame, new_slot_def_pos, slot)
            add_instruction!(
                frame,
                new_slot_def_pos + 1,
                Expr(
                    :(=),
                    slot,
                    Expr(
                        :call,
                        GlobalRef(@__MODULE__, :upgrade),
                        Core.SSAValue(new_slot_def_pos + 1),
                    ),
                ),
            )
            invalidate_slot_definition_analysis!(an)
            return UpgradeDefinitionGlobal
        end
    end
    error("unreacheable")
end

#Upgrade the condition of the while loop
#Slots & SSA are traced if the condition is an expression
function while_cond_upgrade!(frame::CC.InferenceState, cfg, bb)
    src = frame.src
    terminator_pos = terminator_index(cfg, bb)
    (; cond) = src.code[terminator_pos]::Core.GotoIfNot
    to_upgrade_slots = Dict{Int,Core.SlotNumber}()
    to_visit = Any[cond]
    current_pos = terminator_pos
    while !isempty(to_visit)
        e = pop!(to_visit)
        if e isa Expr
            push!(to_visit, e.args[2:end]...)
        elseif e isa Core.SlotNumber
            to_upgrade_slots[current_pos] = e  #TODO: pos before header must be handled
        elseif e isa Core.SSAValue
            current_pos = e.id
            push!(to_visit, src.code[current_pos])
        end
    end

    for (pos, slot) in sort(to_upgrade_slots)
        frame.src.code[pos] = Expr(:call, GlobalRef(@__MODULE__, :upgrade), slot)
    end
    return protect_goto_if_not!(frame, bb)
end

function get_new_iterator_type(src::Core.CodeInfo, cfg::CC.CFG, bb::Int)
    terminator_pos = terminator_index(cfg, bb)
    iterator_index = src.code[terminator_pos].cond.id - 3
    iterator_type = src.ssavaluetypes[iterator_index]
    iterator_type = CC.widenconst(iterator_type)
    return traced_iterator(iterator_type)
end

#Replace the iterator by a traced iterator
function rewrite_iterator(src::Core.CodeInfo, cfg::CC.CFG, bb::Int, new_type::Type)
    terminator_pos = terminator_index(cfg, bb)
    iterator_index = src.code[terminator_pos].cond.id - 3
    iterator = src.code[iterator_index]
    iterator_arg = iterator.args[end].args[end]
    iterator.args[end] = Expr(:call, GlobalRef(Base, :iterate), new_type, iterator_arg)
    return iterator.args[1]
end

#Traced every loops in the branch of the current node of the tree
function rewrite_loop_branch!(tree::Tree, frame::CC.InferenceState)
    (; src::Core.CodeInfo, cfg::CC.CFG) = frame
    ct = tree
    top_loop_tcf = nothing
    while !isnothing(ct.node)
        node = ct.node
        if node isa LoopStructure && ct.traced == No
            if node.kind == For
                new_iterator_type = get_new_iterator_type(src, cfg, node.header_bb)
                rewrite_iterator(src, cfg, node.header_bb, new_iterator_type)
                last_for_bb = max(node.body_bbs...)
                rewrite_iterator(frame.src, frame.cfg, last_for_bb, new_iterator_type)
            else
                while_cond_upgrade!(frame, cfg, node.header_bb)
            end
            ct.traced = Upgraded
        end
        top_loop_tcf = ct = ct.parent[]
    end
    @assert(!isnothing(top_loop_tcf))
    return top_loop_tcf
    #restart type inference from: top_header_rewritten
end
