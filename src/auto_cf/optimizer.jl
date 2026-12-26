const CC = Core.Compiler
using Base.ScopedValues

include("mlir_utils.jl")

"""
    analysis_reassign_block_id!(tree::Tree, new_block_map::Union{Nothing, Vector{Int}})
    convert_to_ircode can change type infered CodeInfo CFG by removing non-reachable block,
    ControlFlow analysis use blocks information and must be shifted.
"""
function analysis_reassign_block_id!(tree::Tree, new_block_map::Union{Nothing,Vector{Int}})
    isempty(tree) && return false
    isnothing(new_block_map) && return false
    #@info "rewrite analysis blocks"

    function reassign_tree!(s::Set{Int})
        isempty(s) && return s
        n = [new_block_map[i] for i in s]
        empty!(s)
        return push!(s, n...)
    end

    function reassign_tree!(is::IfStructure)
        is.header_bb = new_block_map[is.header_bb]
        is.terminal_bb = new_block_map[is.terminal_bb]
        reassign_tree!(is.true_bbs)
        reassign_tree!(is.false_bbs)
        reassign_tree!(is.owned_true_bbs)
        return reassign_tree!(is.owned_false_bbs)
    end

    function reassign_tree!(fs::LoopStructure)
        fs.header_bb = new_block_map[fs.header_bb]
        if fs.kind == For
            fs.latch_bb = new_block_map[fs.latch_bb]
        end
        fs.terminal_bb = new_block_map[fs.terminal_bb]
        return reassign_tree!(fs.body_bbs)
    end

    function reassign_tree!(t::Tree)
        isnothing(t.node) || reassign_tree!(t.node)
        for c in t.children
            reassign_tree!(c)
        end
        return nothing
    end
    reassign_tree!(tree)
    return true
end

function remove_non_traced_control_flow_structure!(t::Tree)
    offset = 0
    for i in eachindex(t.children)
        ni = offset + i
        child = t.children[ni]
        remove_non_traced_control_flow_structure!(child)
        #NOTE: child can be non-traced or untyped when the structure is unreached during type inference
        if child.traced == No || child.traced == Untyped
            splice!(t.children, ni, child.children)
            offset += length(child.children) - 1 # -1 for the removed child
        end
    end
    return nothing
end

const env = ScopedValue{Union{Nothing,Dict{Symbol,Any}}}(nothing)
const mod = @__MODULE__
macro ctx(args...)
    exprs = []
    for arg in args
        key, value = hasfield(typeof(arg), :args) ? arg.args : (arg, true)
        push!(exprs, :($mod.env[][$(QuoteNode(key))] = $value))
    end

    return esc(quote
        if !isnothing($mod.env[])
            $(exprs...)
        end
    end)
end

function loop_attributes!(loop_op::MLIR.IR.Operation, env::Dict{Symbol,Any})
    mincut = get(env, :mincut, true)
    checkpointing = get(env, :checkpointing, false)
    mincut || MLIR.IR.setattr!(loop_op, "enzyme.disable_mincut", MLIR.IR.UnitAttribute())
    (checkpointing isa Bool && checkpointing) &&
        MLIR.IR.setattr!(loop_op, "enzyme.enable_checkpointing", MLIR.IR.Attribute(true))
    if checkpointing isa ReactantCore.Periodic
        MLIR.IR.setattr!(
            loop_op, "enzyme.checkpoint_period", MLIR.IR.Attribute(checkpointing.n)
        )
    elseif checkpointing isa ReactantCore.Binomial
        MLIR.IR.setattr!(loop_op, "enzyme.binomial_checkpointing", MLIR.IR.UnitAttribute())
        MLIR.IR.setattr!(
            loop_op, "enzyme.checkpoint_period", MLIR.IR.Attribute(checkpointing.budget)
        )
    end
    return nothing
end

function compute_new_block_map(sv::CC.OptimizationState, ir::CC.IRCode)
    new_block_map = Int[]
    contains_unreacheable = false
    i = 0
    for block in sv.cfg.blocks
        unreacheable_block = all(x -> sv.src.ssavaluetypes[x] === Union{}, block.stmts)
        contains_unreacheable |= unreacheable_block
        i = unreacheable_block ? i : i + 1
        push!(new_block_map, i)
    end
    return contains_unreacheable ? new_block_map : nothing
end

function run_passes_ipo_safe_auto_cf(
    interp::ReactantInterp, ci::Core.CodeInfo, sv::CC.OptimizationState, tree::Tree
)
    ir = CC.convert_to_ircode(ci, sv)
    new_block_map = compute_new_block_map(sv, ir)
    ir = CC.slot2reg(ir, ci, sv)
    remove_non_traced_control_flow_structure!(tree)
    AUTO_CF_LOG[] && @error "tree before" tree new_block_map
    analysis_reassign_block_id!(tree, new_block_map)
    AUTO_CF_LOG[] && @error "tree after" tree
    # TODO: Domsorting can produce an updated domtree - no need to recompute here
    ir = CC.compact!(ir)
    AUTO_CF_LOG[] && @error "before" ir
    ir = control_flow_transform!(interp, tree, ir)
    delete!(get_meta(interp).analysis_map, mi_key(ci.parent))
    AUTO_CF_LOG[] && @error "after" ir
    ir = CC.ssa_inlining_pass!(ir, sv.inlining, ci.propagate_inbounds)
    # @timeit "verify 2" verify_ir(ir)
    ir = CC.compact!(ir)
    ir = CC.sroa_pass!(ir, sv.inlining)
    AUTO_CF_LOG[] && @info sv.linfo
    (ir, made_changes) = CC.adce_pass!(ir, sv.inlining)
    if made_changes
        ir = CC.compact!(ir, true)
    end
    if CC.is_asserts()
        begin
            CC.verify_ir(ir, true, false, CC.optimizer_lattice(sv.inlining.interp))
            CC.verify_linetable(ir.debuginfo, length(ir.stmts.stmt))
        end
    end
    return ir
end

struct TStepRange{T}
    min::Union{T,TracedRNumber{T}}
    step::T #TODO:add support to traced step
    max::Union{T,TracedRNumber{T}}
end

@noinline Base.iterate(i::TracedUnitRange{T}, _::Nothing=nothing) where {T} =
    Base.inferencebarrier(i)::Union{Nothing,Tuple{T,Nothing}}

function (::Colon)(
    min::Union{T,TracedRNumber{T}}, step::T, max::Union{T,TracedRNumber{T}}
) where {T}
    return TStepRange(min, step, max)
end
Base.first(a::TStepRange) = a.min
Base.last(a::TStepRange) = a.max
@noinline Base.iterate(i::TStepRange{T}, _::Nothing=nothing) where {T} =
    Base.inferencebarrier(i)::Union{Nothing,Tuple{TracedRNumber{T},Nothing}}

#keep using the base iterate for upgraded loop.
Base.iterate(T::Type, args...) = Base.inferencebarrier(args)::T

"""
    Hidden

    struct to hide the default print of a type, use to show a CodeIR containing inlined CodeIR
    #TODO: add parametric
"""
struct Hidden
    value
end

function Base.show(io::IO, x::Hidden)
    return print(io, "<$(typeof(x.value))>")
end

"""
    execute_ir(ir::Core.Compiler.IRCode, args...) -> Vector

Execute the `ir` and add a MLIR `return` operation to the traced `ir` return variables. Return all `ir` return variable
`args` must follow types restriction in `ir.argtypes`, otherwise completely break Julia
"""
@noinline function execute_ir(ir::Core.Compiler.IRCode, args...)::Tuple
    #@warn typeof.(args)
    #@warn ir.argtypes[2:end]
    #Cannot use .<: -> dispatch to Reactant `materialize`
    equal = length(args) == length(ir.argtypes[2:end])
    for (a, b) in zip(typeof.(args), ir.argtypes[2:end])
        equal || break
        equal = a <: b
    end
    @assert equal "\n $(typeof.(args)) \n $(ir.argtypes[2:end])"
    AUTO_CF_LOG[] && @warn ir
    f = Core.OpaqueClosure(ir)
    result = f(args...)
    isnothing(result) && return ()
    result = result isa Tuple ? result : tuple(result)
    return result
end

@skip_rewrite_func execute_ir

function remove_phi_node_for_body!(ir::CC.IRCode, f::LoopStructure)
    first_bb = min(f.body_bbs...)
    traced_ssa = []
    type_traced_ssa = Type[]
    for index in ir.cfg.blocks[first_bb].stmts
        stmt = ir.stmts.stmt[index]
        isnothing(stmt) && continue #phi node can be simplified during IR compact
        stmt isa Core.PhiNode || break
        ir.stmts.stmt[index] = stmt.values[1]
        type = ir.stmts.type[index]
        is_traced(type) || continue
        push!(traced_ssa, stmt.values[1])
        push!(type_traced_ssa, type)
    end
    return traced_ssa, type_traced_ssa
end

"""
    apply_transformation!(ir::Core.Compiler.IRCode, if_::IfStructure)
    Apply static Julia IR change to `ir` in order to tracing the if defined in `if_`.
    Create a call to `jit_if_controlflow` which will during runtime trace the two branch of it following the two extracted IRCode.
"""
function apply_transformation!(
    interp::ReactantInterp, ir::Core.Compiler.IRCode, if_::IfStructure
)
    (;
        header_bb::Int,
        terminal_bb::Int,
        true_bbs::Set{Int},
        false_bbs::Set{Int},
        owned_true_bbs::Set{Int},
        owned_false_bbs::Set{Int},
        true_acf::ACF,
        false_acf::ACF,
        if_kind::IfKind,
        meta::Dict{Symbol,Any},
    ) = if_

    true_phi_ssa = []
    false_phi_ssa = []
    if_returned_types = Type[]
    phi_index = Int[]

    #ACF handling
    if contains_return(true_acf) || contains_return(false_acf)
        return_bb = length(ir.cfg.blocks)
        for index in ir.cfg.blocks[return_bb].stmts
            ir.stmts.stmt[index] isa Core.PhiNode || break
            push!(phi_index, index)
            phi = ir.stmts.stmt[index]::Core.PhiNode
            if_returned_type::Type = ir.stmts.type[index]
            push!(if_returned_types, if_returned_type)
            add_phi_value!(true_phi_ssa, phi, true_bbs, 0)
            add_phi_value!(false_phi_ssa, phi, false_bbs, 0)
        end
    end
    #In the last block of if, collect all phi_values
    for index in ir.cfg.blocks[terminal_bb].stmts
        ir.stmts.stmt[index] isa Core.PhiNode || break
        push!(phi_index, index)
        phi = ir.stmts.stmt[index]
        if_returned_type::Type = ir.stmts.type[index]
        push!(if_returned_types, if_returned_type)
        add_phi_value!(true_phi_ssa, phi, true_bbs, header_bb)
        add_phi_value!(false_phi_ssa, phi, false_bbs, header_bb)
    end
    #map the old argument with the new ones
    new_args_dict = Dict()
    #@warn "r1" ir true_bbs new_args_dict true_phi_ssa

    r1 = extract_multiple_block_ir(ir, true_bbs, new_args_dict, true_phi_ssa)
    clear_block_ir!(ir, owned_true_bbs)

    #@warn "r2" ir false_bbs new_args_dict false_phi_ssa
    r2 = extract_multiple_block_ir(ir, false_bbs, new_args_dict, false_phi_ssa)
    clear_block_ir!(ir, owned_false_bbs)

    #common arguments for both branch
    (value, new_args_v) = vec_args(ir, new_args_dict)

    r1 = finish(interp, r1, new_args_v)
    r2 = finish(interp, r2, new_args_v)

    #remove MethodInstance name (needed for OpaqueClosure)
    new_args_v = new_args_v[2:end]

    #header_bb == 0 => ACF take the Traced{Bool} during runtime
    cond = header_bb == 0 ? nothing : cond_ssa(ir, header_bb)
    owned_bbs = union(owned_true_bbs, owned_false_bbs)
    #Mutate IR
    #replace GotoIfNot -> GotoNode

    ssa_goto = terminator_index(
        ir, header_bb == 0 ? max(true_bbs..., false_bbs...) : header_bb
    )
    change_stmt!(
        ir, terminator_index(ir, max(owned_bbs...)), Core.GotoNode(terminal_bb), Any
    )

    change_stmt!(ir, ssa_goto, nothing, Nothing)
    if header_bb != 0
        #remove the traced_protection for standard traced if structure
        change_stmt!(ir, ssa_goto - 1, nothing, Nothing)
    end

    #PhiNodes simplifications:
    n_result = length(phi_index)

    new_phi = []
    for phi_i in phi_index
        removed_index = Int[]
        phi = ir.stmts.stmt[phi_i]
        for (i, edge) in enumerate(phi.edges)
            (edge in owned_bbs || edge == header_bb) || continue
            push!(removed_index, i)
        end
        push!(
            new_phi,
            length(phi.edges) - length(removed_index) == 0 ? nothing : removed_index,
        )
    end

    sign = (
        Tuple{ACF,ACF,IfKind},
        Union{Nothing,TracedRNumber{Bool}},
        Hidden,
        Hidden,
        new_args_v...,
    )
    #@error sign
    mi = method_instance(jit_if_controlflow, sign, CC.get_inference_world(interp))
    isnothing(mi) && error("invalid Method Instance")

    #TODO: add debug parameter with length(true_phi_ssa) and IRCode
    all_args = ((true_acf, false_acf, if_kind), cond, Hidden(r1), Hidden(r2), value...)
    expr = Expr(:invoke, mi, GlobalRef(@__MODULE__, :jit_if_controlflow), all_args...)

    #all phi nodes are replaced and return one result: special case: the if can be created in the final block
    if all((==).(new_phi, nothing)) && n_result == 1
        change_stmt!(ir, first(phi_index), expr, ir.stmts.type[first(phi_index)])
        @goto out
    end
    if_ssa = if n_result == 1
        ni = Core.Compiler.NewInstruction(expr, only(if_returned_types))
        Core.Compiler.insert_node!(ir, ssa_goto, ni, false)
    else
        tuple = Core.Compiler.NewInstruction(expr, Tuple{if_returned_types...})
        Core.Compiler.insert_node!(ir, ssa_goto, tuple, false)
    end

    for (i, removed_index_phi) in enumerate(new_phi)
        if isnothing(removed_index_phi)
            ir.stmts.stmt[phi_index[i]] = if n_result == 1
                if_ssa
            else
                Expr(:call, Core.GlobalRef(Base, :getindex), if_ssa, i)
            end
        else
            current_phi = ir.stmts.stmt[phi_index[i]]
            isempty(removed_index_phi) && continue
            deleteat!(current_phi.edges, removed_index_phi)
            deleteat!(current_phi.values, removed_index_phi)
            push!(
                current_phi.edges,
                header_bb == 0 ? max(true_bbs..., false_bbs...) : header_bb,
            )
            #modify phi branch: in the case of several result, get result_i in if definition block
            if n_result == 1
                push!(current_phi.values, if_ssa)
            else
                expr = Expr(:call, Core.GlobalRef(Base, :getindex), if_ssa, i)
                ni = Core.Compiler.NewInstruction(expr, Tuple{if_returned_types...})
                result_i = Core.Compiler.insert_node!(ir, ssa_goto, ni, false)
                push!(current_phi.values, result_i)
            end
        end
    end
    @label out
    return ir
end

function runtime_inner_type(e::Union{RArray,RNumber})
    return MLIR.IR.type(e.mlir_data)
end
runtime_inner_type(e) = typeof(e)

Base.getindex(::Tuple{}, ::Tuple{}) = ()

default_value(x) = begin
    if size(x) == ()
        zero(eltype(x))
    else
        zeros(eltype(x), size(x))
    end
end

#remove iterator usage in JuliaIR and keep branch
function remove_iterator(ir::CC.IRCode, bb::Int)
    terminator_pos = terminator_index(ir.cfg, bb)
    cond = ir.stmts.stmt[terminator_pos].cond
    cond isa Core.SSAValue || return nothing
    iterator_index = cond.id - 2
    iterator_expr = ir.stmts.stmt[iterator_index]
    @assert iterator_expr isa Expr &&
        iterator_expr.head == :call &&
        iterator_expr.args[1] == GlobalRef(Base, :iterate)

    iterator_def = iterator_expr.args[end]
    for i in iterator_index:(iterator_index + 2)
        change_stmt!(ir, i, nothing, Nothing)
    end
    return iterator_def
end

function list_phi_nodes_values(ir::CC.IRCode, in_bb::Int32, phi_bb::Int32)
    r = []
    for index in ir.cfg.blocks[in_bb].stmts
        stmt = ir.stmts.stmt[index]
        isnothing(stmt) && continue #phi node can be simplified during IR compact
        stmt isa Core.PhiNode || break
        index_phi = findfirst(x -> x == phi_bb, stmt.edges)
        isnothing(index_phi) && continue
        push!(r, stmt.values[index_phi])
    end
    return r
end

function apply_transformation!(interp::ReactantInterp, ir::CC.IRCode, f::LoopStructure)
    return if f.kind == While
        apply_transformation_while!(interp, ir, f)
    else
        apply_transformation_loop!(interp, ir, f)
    end
end

function remove_phi_node_while_body!(ir::CC.IRCode, f::LoopStructure)
    body_while_ssa = []
    type_traced_ssa = Type[]
    indexes = []
    for index in ir.cfg.blocks[f.header_bb].stmts
        stmt = ir.stmts.stmt[index]
        isnothing(stmt) && continue #phi node can be simplified during IR compact
        stmt isa Core.PhiNode || break
        ir.stmts.stmt[index] = stmt.values[1]
        type = ir.stmts.type[index]
        is_traced(type) || continue
        push!(body_while_ssa, stmt.values[2])
        push!(type_traced_ssa, type)
        push!(indexes, index)
    end
    return indexes, body_while_ssa, type_traced_ssa
end

function get_return_index_inside(ir::CC.IRCode, bbs::Set{Int})
    r_phi_pos = start_index(ir.cfg, length(ir.cfg.blocks))
    phi = ir.stmts.stmt[r_phi_pos]::Core.PhiNode
    type = ir.stmts.type[r_phi_pos]::Any
    for (i, bb) in enumerate(phi.edges)
        bb in bbs || continue
        return phi.values[i], type
    end
    return error("Invalid Phi Node")
end

function replace_ssa_in_return_phi_node(ir::CC.IRCode, bbs::Set{Int}, new_ssa)
    r_phi_pos = start_index(ir.cfg, length(ir.cfg.blocks))
    phi = ir.stmts.stmt[r_phi_pos]::Core.PhiNode
    for (i, bb) in enumerate(phi.edges)
        bb in bbs || continue
        phi.values[i] = new_ssa
        break
    end
end

"""
    apply_transformation_while!(ir::CC.IRCode, f::LoopStructure)

Modify the `IRCode` to enable the tracing of `LoopStructure` while.
"""
function apply_transformation_while!(
    interp::ReactantInterp, ir::CC.IRCode, f::LoopStructure
)
    (indexes, body_while_ssa, type_traced_ssa) = remove_phi_node_while_body!(ir, f)

    ssa_in_return::Union{Nothing,Tuple{Any,Any}} = nothing
    #=if f.advanced_cf.down_return
        ssa_in_return = get_return_index_inside(ir, f.body_bbs)
        push!(body_while_ssa, ssa_in_return[1])
    end=#

    new_args_dict = Dict()
    #Add accumulers defined in the header directly in the extraction dictionnary to simplify loop body order
    for (i, index) in enumerate(indexes)
        new_args_dict[Core.SSAValue(index)] = (Core.Argument(i + 1), type_traced_ssa[i])
    end

    goto_if_not_pos = terminator_index(ir, f.header_bb)
    cond_pos = goto_if_not_pos - 2
    change_stmt!(ir, goto_if_not_pos - 1, nothing, Nothing)
    loop_cond_wip = extract_multiple_block_ir(
        ir, Set(f.header_bb), new_args_dict, [Core.SSAValue(cond_pos)]
    )
    loop_body_wip = extract_multiple_block_ir(ir, f.body_bbs, new_args_dict, body_while_ssa)

    (value, new_args_v) = vec_args(ir, new_args_dict)

    loop_cond = finish(interp, loop_cond_wip, new_args_v)
    loop_body = finish(interp, loop_body_wip, new_args_v)

    n_accu = length(indexes)
    value = value[(1 + n_accu):end]
    new_args_v = new_args_v[(1 + n_accu):end]

    clear_block_ir!(ir, f.body_bbs)
    clear_block_ir!(ir, Set(f.header_bb))
    change_stmt!(ir, terminator_index(ir, f.header_bb), Core.GotoNode(f.terminal_bb), Any)
    change_stmt!(
        ir, terminator_index(ir, max(f.body_bbs...)), Core.GotoNode(f.terminal_bb), Any
    )

    sign = (ACF, Int, Hidden, Hidden, new_args_v[2:end]...)

    mi = method_instance(
        jit_while_controlflow, CC.widenconst.(sign), CC.get_inference_world(interp)
    )
    isnothing(mi) && error("invalid Method Instance")
    expr = Expr(
        :invoke,
        mi,
        GlobalRef(@__MODULE__, :jit_while_controlflow),
        f.advanced_cf,
        n_accu,
        Hidden(loop_cond),
        Hidden(loop_body),
        value...,
    )

    return if length(indexes) == 0
        CC.insert_node!(
            ir,
            Core.SSAValue(start_index(ir, f.terminal_bb)),
            Core.Compiler.NewInstruction(expr, Any),
            false,
        )
    elseif length(indexes) == 1
        change_stmt!(ir, only(indexes), expr, type_traced_ssa[1])
    else
        before_while_header_pos = terminator_index(ir, f.header_bb - 1)
        return_type = isnothing(ssa_in_return) ? () : (ssa_in_return[2],)
        ssa_while = CC.insert_node!(
            ir,
            Core.SSAValue(before_while_header_pos),
            Core.Compiler.NewInstruction(expr, Tuple{return_type...,type_traced_ssa...}),
            true,
        )
        for (i, index) in enumerate(indexes)
            expr = Expr(:call, Core.GlobalRef(Base, :getindex), ssa_while, i)
            change_stmt!(ir, index, expr, type_traced_ssa[i])
        end
    end
end

"""
    apply_transformation_loop!(interp::ReactantInterp, ir::CC.IRCode, f::LoopStructure)

Modify the `IRCode` to enable the tracing of `LoopStructure` for.
"""
function apply_transformation_loop!(interp::ReactantInterp, ir::CC.IRCode, f::LoopStructure)
    body_phi_ssa = list_phi_nodes_values(ir, Int32(min(f.body_bbs...)), Int32(f.header_bb))
    internal_accu_ssa = list_phi_nodes_values(
        ir, Int32(min(f.body_bbs...)), Int32(f.latch_bb)
    )
    terminal_phi_ssa = list_phi_nodes_values(ir, Int32(f.terminal_bb), Int32(f.header_bb))
    #check terminal block Phi nodes and find the different kinds of accumulators

    new_args_dict = Dict()
    (traced_ssa_for_bodies, traced_ssa_for_bodies_types) = remove_phi_node_for_body!(ir, f)

    ir_back = Base.copy(ir)
    last_bb = max(f.body_bbs...)

    results = []
    for index in ir.cfg.blocks[f.terminal_bb].stmts
        stmt = ir.stmts.stmt[index]
        stmt isa Core.PhiNode || break
        for (e_index, bb) in enumerate(stmt.edges)
            bb == last_bb || continue
            push!(results, stmt.values[e_index])
        end
    end

    n_accu = length(terminal_phi_ssa)
    n_accu_internal = 0
    #find all internal accumulators
    for (i, ssa) in enumerate(body_phi_ssa)
        (CC.argextype(ssa, ir)<:(Union{Tuple{T,Nothing},Nothing} where {T})) && continue
        ssa in terminal_phi_ssa && continue
        n_accu_internal += 1
        push!(results, internal_accu_ssa[i])
        push!(terminal_phi_ssa, ssa)
    end

    #iteration to reenter loop
    remove_iterator(ir, max(f.body_bbs...))

    body_bbs = f.body_bbs
    loop_body = extract_multiple_block_ir(ir, f.body_bbs, new_args_dict, results).ir
    #value doesn't contain the function name unlike new_args_v
    (value, new_args_v) = vec_args(ir, new_args_dict)
    iterator_index = 0
    for (i, t) in enumerate(new_args_v)
        (t isa Union && Nothing in Base.uniontypes(t)) || continue
        iterator_index = i - 1
        break
    end
    #iteration to enter the loop
    iterator_def = remove_iterator(ir, f.header_bb)
    #fix cfg

    change_stmt!(ir, terminator_index(ir, f.header_bb), Core.GotoNode(f.terminal_bb), Any)
    change_stmt!(ir, terminator_index(ir, last_bb), Core.GotoNode(f.terminal_bb), Any)
    clear_block_ir!(ir, f.body_bbs)

    t = if iterator_def isa QuoteNode #constant iterator:
        #IMPORTANT: object must be copied: QuoteNode.value cannot be reused in Opaque Closure
        iterator_def = copy(iterator_def.value)
        typeof(iterator_def)
    else
        ir.stmts.type[iterator_def.id]
    end

    while_output_type = (typeof_ir(ir, ssa) for ssa in terminal_phi_ssa)
    #first element in new_args_v/ value is the iterator first step: only the iterator definition is needed
    sign = (ACF, t, Hidden, Int, Tuple{Int,Int}, while_output_type..., new_args_v[2:end]...)
    mi = method_instance(
        jit_for_controlflow, CC.widenconst.(sign), CC.get_inference_world(interp)
    )
    isnothing(mi) && error("invalid Method Instance")
    expr = Expr(
        :invoke,
        mi,
        GlobalRef(@__MODULE__, :jit_for_controlflow),
        f.advanced_cf,
        iterator_def,
        Hidden(loop_body),
        iterator_index,
        (n_accu, n_accu_internal),
        terminal_phi_ssa...,
        value...,
    )
    phi_index = []
    #In the last block of for, collect all phi_values
    for index in ir.cfg.blocks[f.terminal_bb].stmts
        ir.stmts.stmt[index] isa Core.PhiNode || break
        push!(phi_index, index)
    end

    return if length(phi_index) == 0
        CC.insert_node!(
            ir,
            Core.SSAValue(start_index(ir, f.terminal_bb)),
            Core.Compiler.NewInstruction(expr, Any),
            false,
        )
    elseif length(phi_index) == 1
        phi = only(phi_index)
        change_stmt!(ir, phi, expr, ir.stmts.type[phi])
    else
        while_ssa = Core.SSAValue(terminator_index(ir, f.header_bb) - 1)
        change_stmt!(ir, while_ssa.id, expr, Tuple{while_output_type...})
        for (i, index) in enumerate(phi_index)
            ir.stmts.stmt[index] = Expr(
                :call, Core.GlobalRef(Base, :getindex), while_ssa, i
            )
        end
    end
end

function get_mlir_pointer_or_nothing(x::Union{TracedRNumber,TracedRArray})
    return TracedUtils.get_mlir_data(x).ref
end

get_mlir_pointer_or_nothing(_) = nothing

function post_order(tree::Tree)::Vector{Tree}
    v = Tree[]
    for c in Iterators.reverse(tree.children)
        push!(v, post_order(c)...)
    end
    return push!(v, tree)
end

"""
    control_flow_transform!(interp::ReactantInterp, tree::Tree, ir::CC.IRCode)::CC.IRCode
    Applies changes to traced control flow following context defined in `tree`. The `ir` argument is not valid anymore.
"""
function control_flow_transform!(
    interp::ReactantInterp, tree::Tree, ir::CC.IRCode
)::CC.IRCode
    for c_tree in post_order(tree)[1:(end - 1)]
        node = c_tree.node::Union{IfStructure,LoopStructure}
        apply_transformation!(interp, ir, node)
        begin #WIP support for early return & break
            #ACF: synthetic if handling
            if node isa LoopStructure
                if node.advanced_cf.down_return
                    if isnothing(c_tree.parent[].node)
                        last_bb = length(ir.cfg.blocks)
                        false_bbs = Set(node.terminal_bb:(last_bb - 1))
                        #TODO: add support of ACF in synthetic_if
                        meta = Dict{Symbol,Any}()
                        meta[:root] = ()
                        top_if = IfStructure(
                            0,
                            last_bb,
                            ACF(),
                            ACF(),
                            Set(),
                            false_bbs,
                            Set(),
                            false_bbs,
                            IfKind(Top),
                            meta,
                        )
                        ir = CC.compact!(ir, false)
                        @error "before synthetic if transformation" top_if ir
                        apply_transformation!(interp, ir, top_if)
                    else
                        error("TODO")
                    end
                end
            elseif node isa IfStructure
                if node.true_acf.current == Return ||
                    node.false_acf.current == Return ||
                    node.true_acf.down_return ||
                    node.false_acf.down_return
                    p_tree = (c_tree.parent[]::Tree).node
                    if isnothing(p_tree)
                        error("TODO") #TODO: how to properly handle the root?
                    else
                        meta = Dict{Symbol,Any}()
                        bbs = Set()
                        push!(bbs, node.terminal_bb)
                        synthetic_if = IfStructure(
                            0,
                            p_tree.header_bb,
                            ACF(),
                            ACF(),
                            Set(),
                            bbs,
                            Set(),
                            bbs,
                            IfKind(Synthetic),
                            meta,
                        )
                        ir = CC.compact!(ir, false)
                        apply_transformation!(interp, ir, synthetic_if)
                    end
                end
            end
        end
        ir = CC.compact!(ir, false)
        AUTO_CF_LOG[] && @warn "post transformation" ir
    end #= for c_tree in post_order(tree)[1:(end - 1)] =#
    return CC.compact!(ir, true)
end

#TODO: clean synthetic insertion in the tree

#Specialization to run the custom pass to rewrite the JuliaIR (after type inference) to enable tracing of control-flow structures
function auto_cf_optimize(interp::ReactantInterp, opt::CC.OptimizationState)
    analysis = get(get_meta(interp).analysis_map, mi_key(opt.linfo), nothing)
    standard_pipeline = isnothing(analysis) || isempty(analysis.tree)
    ir = if standard_pipeline
        CC.run_passes_ipo_safe(opt.src, opt)
    else
        AUTO_CF_LOG[] && @error "start custom optimizer: $(opt.linfo) \n $analysis.tree"
        run_passes_ipo_safe_auto_cf(interp, opt.src, opt, (analysis::Analysis).tree)
    end

    AUTO_CF_LOG[] && (standard_pipeline || @error "end custom optimizer: $(opt.linfo)")
    return ir
end

include("cf_runtime.jl")
