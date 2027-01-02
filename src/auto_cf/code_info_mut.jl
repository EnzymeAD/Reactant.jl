const CC = Core.Compiler
struct ShiftedSSA
    e::Int
end

struct ShiftedCF
    e::Int
end

"""
    offset_stmt!(stmt, index, next_bb=true)

Recursively offsets SSA and control flow references in a statement `stmt` by `index`.
Used to update SSA and control flow when inserting instructions.
"""
function offset_stmt!(stmt, index, next_bb=true)
    if stmt isa Expr
        Expr(stmt.head, (offset_stmt!(a, index) for a in stmt.args)...)
    elseif stmt isa Core.ReturnNode && isdefined(stmt, :val)
        Core.ReturnNode(offset_stmt!(stmt.val, index))
    elseif stmt isa Core.SSAValue
        Core.SSAValue(offset_stmt!(ShiftedSSA(stmt.id), index))
    elseif stmt isa Core.GotoIfNot
        Core.GotoIfNot(
            offset_stmt!(stmt.cond, index),
            offset_stmt!(ShiftedCF(stmt.dest), index, next_bb),
        )
    elseif stmt isa Core.GotoNode
        Core.GotoNode(offset_stmt!(ShiftedCF(stmt.label), index, next_bb))
    elseif stmt isa ShiftedSSA
        stmt.e + (stmt.e < index ? 0 : 1)
    elseif stmt isa ShiftedCF
        stmt.e + (stmt.e < index + (next_bb ? 1 : 0) ? 0 : 1)
    else
        stmt
    end
end

"""
    add_instruction!(frame::CC.InferenceState, index, stmt; type=CC.NotFound(), next_bb=true)

Insert `stmt` into `frame` after `index`, updating frame field accordingly
Returns the new SSAValue for the inserted instruction.
"""
function add_instruction!(
    frame::CC.InferenceState, index, stmt; type=CC.NotFound(), next_bb=true, heavy=true
)
    add_instruction!(frame.src, index, stmt; type, next_bb)
    heavy && (
        frame.ssavalue_uses = CC.find_ssavalue_uses(frame.src.code, length(frame.src.code))
    ) #TODO: more fine graine change here
    insert!(frame.stmt_info, index + 1, CC.NoCallInfo())
    insert!(frame.ssaflags, index + 1, 0x00000000)
    heavy && (frame.cfg = CC.compute_basic_blocks(frame.src.code))
    frame.bb_saw_latestworld = fill(false, length(frame.cfg.blocks))
    return Core.SSAValue(index + 1)
end

"""
    modify_instruction!(frame::CC.InferenceState, index, stmt)

Modify the instruction at `index` in `frame` to `stmt` and update `frame` SSA value uses.
"""
function modify_instruction!(frame::CC.InferenceState, index, stmt)
    frame.src.code[index] = stmt
    return frame.ssavalue_uses = CC.find_ssavalue_uses(
        frame.src.code, length(frame.src.code)
    ) #TODO: refine this
end

"""
    add_instruction!(ir::Core.CodeInfo, index, stmt; type=CC.NotFound(), next_bb=true)

Insert `stmt` into `ir.code` after `index`, offsetting SSA and control flow in all instructions after the insertion point.
"""
function add_instruction!(ir::Core.CodeInfo, index, stmt; type=CC.NotFound(), next_bb=true)
    for (i, c) in enumerate(ir.code)
        ir.code[i] = offset_stmt!(c, index + 1, next_bb)
    end
    nstmts = length(ir.code)
    insert!(ir.code, index + 1, stmt)
    begin
        di = ir.debuginfo
        codelocs = ccall(:jl_uncompress_codelocs, Any, (Any, Int), di.codelocs, nstmts)
        n_index = min(index, nstmts - 1)
        line_debug = [0, 0, 0] # TODO: add more interesting debuginfo codelocs[3*n_index+1:(3*n_index+3)]
        splice!(codelocs, ((3 * (n_index + 1)) + 1):0, line_debug)
        new_codelocs = ccall(
            :jl_compress_codelocs, Any, (Int32, Any, Int), 0, codelocs, nstmts + 1
        )::String
        ir.debuginfo = Core.DebugInfo(di.def, di.linetable, di.edges, new_codelocs)
    end
    insert!(ir.ssaflags, index + 1, 0x00000000)
    if ir.ssavaluetypes isa Int
        ir.ssavaluetypes = ir.ssavaluetypes + 1
    else
        insert!(ir.ssavaluetypes, index + 1, type)
    end
end

"""
    create_slot!(ir::Core.CodeInfo)::Core.SlotNumber

Create a new slot in `ir` and return its SlotNumber.
"""
function create_slot!(ir::Core.CodeInfo)::Core.SlotNumber
    push!(ir.slotflags, 0x00)
    push!(ir.slotnames, Symbol(""))
    return Core.SlotNumber(length(ir.slotflags))
end

"""
    create_slot!(frame::CC.InferenceState)::Core.SlotNumber

Create a new slot in `frame` and return its SlotNumber.
"""
function create_slot!(frame::CC.InferenceState)::Core.SlotNumber
    push!(frame.slottypes, Union{})
    for s in frame.bb_vartables
        isnothing(s) && continue
        push!(s, CC.VarState(Union{}, true))
    end
    return create_slot!(frame.src)
end

"""
    add_slot_change!(ir::Core.CodeInfo, index, old_slot::Int)
    add_slot_change!(ir::Core.CodeInfo, index, old_slot::Core.SlotNumber)

Add a slot change at `index` in `ir`, upgrading `old_slot` to a new slot and inserting the upgrade instruction.
"""
function add_slot_change!(ir::Core.CodeInfo, index, old_slot::Int)
    return add_slot_change!(ir, index, Core.SlotNumber(old_slot))
end

function add_slot_change!(ir::Core.CodeInfo, index, old_slot::Core.SlotNumber)
    push!(ir.slotflags, 0x00)
    push!(ir.slotnames, Symbol(""))
    new_slot = Core.SlotNumber(length(ir.slotflags))
    add_instruction!(
        ir,
        index,
        Expr(:(=), new_slot, Expr(:call, GlobalRef(@__MODULE__, :upgrade), old_slot)),
    )
    return update_ir_new_slot(ir, index, old_slot, new_slot)
end

"""
    update_ir_new_slot(ir, index, old_slot, new_slot)

Replace all occurrences of `old_slot` with `new_slot` in `ir.code` after `index`.
"""
function update_ir_new_slot(ir, index, old_slot::Core.SlotNumber, new_slot::Core.SlotNumber)
    for i in (index + 2):length(ir.code) #TODO: probably need to refine this
        ir.code[i] = replace_slot_stmt(ir.code[i], old_slot, new_slot)
    end
end

"""
    replace_slot_stmt(stmt, old_slot, new_slot)

Recursively replace `old_slot` with `new_slot` in a statement `stmt`.
"""
function replace_slot_stmt(stmt, old_slot::Core.SlotNumber, new_slot::Core.SlotNumber)
    if stmt isa Core.NewvarNode
        stmt
    elseif stmt isa Expr
        Expr(stmt.head, (replace_slot_stmt(e, old_slot, new_slot) for e in stmt.args)...)
    elseif stmt isa Core.SlotNumber
        stmt == old_slot ? new_slot : stmt
    else
        stmt
    end
end
