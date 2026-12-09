const CC = Core.Compiler

mutable struct SlotAnalysis
    slot_stmt_def::Vector{Int} #0 for argument
    slot_bb_usage::Vector{Set{Int}}
end


#simple version of `CC.scan_slot_def_use`
function fill_slot_definition_map(frame::CC.InferenceState)
    n_slot = length(frame.src.slotnames)
    n_args = length(frame.linfo.specTypes.types)
    v = [0 for _ in 1:n_slot]
    for (i, stmt) in enumerate(frame.src.code)
        stmt isa Expr || continue
        stmt.head == :(=) || continue
        slot = stmt.args[1]
        slot isa Core.SlotNumber || continue
        slot.id > n_args || continue
        v[slot.id] = v[slot.id] == 0 ? i : v[slot.id]
    end
    return v
end

function get_slot(vec::Vector{Set{Int}}, stmt, cfg::CC.CFG, pos::Int)
    if stmt isa Expr
        stmt.head == :(=) && return get_slot(vec, stmt.args[2], cfg, pos)
        for e in stmt.args
            get_slot(vec, e, cfg, pos)
        end
    elseif stmt isa Core.SlotNumber
        push!(vec[stmt.id], CC.block_for_inst(cfg, pos))
    else
        stmt
    end
end

function fill_slot_usage_map(frame::CC.InferenceState)
    n_slot = length(frame.src.slotnames)
    v = [Set{Int}() for _ in 1:n_slot]
    for (pos, stmt) in enumerate(frame.src.code)
        get_slot(v, stmt, frame.cfg, pos)
    end
    return v
end


