include("code_info_mut.jl")

#Exclude dead blocks (using only the CFG) successors from the CFG to refine detected structure
function cfg_normalization!(frame::CC.InferenceState)
    cfg = frame.cfg
    seen = Set{Int}()
    stack = Set{Int}(1)
    while !isempty(stack)
        b_i = pop!(stack)
        b_i in seen && continue
        push!(seen, b_i)
        succs = cfg.blocks[b_i].succs
        isempty(succs) || push!(stack, succs...)
    end
    length(seen) == length(cfg.blocks) && return nothing
    for i in 1:length(cfg.blocks)
        i in seen && continue
        bb = cfg.blocks[i]
        for s in bb.succs
            delete_value!(cfg.blocks[s].preds, i)
        end
        empty!(bb.succs)
        (; start, stop) = bb.stmts
        #NOTE: one instruction block (i.e goto) cannot be Union{} when preceded by a goto terminator: broke an assertion in CodeInfo to IRCode pass
        start == stop && (frame.src.code[start] = nothing)
    end
end

#Transform an n-terminator bb IR to an 1-terminator bb IR
#NOTE: cannot work on optimized frame
function normalize_exit!(frame::CC.InferenceState)
    terminator_bbs = findall(isempty.(getfield.(frame.cfg.blocks, :succs)))
    length(terminator_bbs) <= 1 && return nothing
    new_slot = create_slot!(frame)
    add_instruction!(frame, 0, Core.NewvarNode(new_slot))

    n = length(frame.src.code)
    add_instruction!(frame, n, new_slot)
    add_instruction!(frame, n + 1, Core.ReturnNode(Core.SSAValue(n + 1)))
    push!(frame.bb_vartables, nothing)
    offset = 0
    tis = [terminator_index(frame.cfg, tbb) for tbb in terminator_bbs]
    exit_bb_start_pos = terminator_index(frame.cfg, length(frame.cfg.blocks)) - 1
    for tbb in tis
        return_index = offset + tbb
        exit_bb_start_pos_fixed = offset + exit_bb_start_pos
        return_ = frame.src.code[return_index]
        @assert(return_ isa Core.ReturnNode)

        offset += if return_.val isa Core.SSAValue
            temp = frame.src.code[return_.val.id]
            frame.src.code[return_.val.id] = Expr(:(=), new_slot, temp)
            frame.src.code[return_index] = Core.GotoNode(exit_bb_start_pos_fixed)
            0
        else
            add_instruction!(
                frame,
                return_index,
                Core.GotoNode(exit_bb_start_pos_fixed + 1);
                next_bb=false,
                heavy=false,
            )
            frame.src.code[return_index] = Expr(:(=), new_slot, return_.val)
            1
        end
    end
    frame.ssavalue_uses = CC.find_ssavalue_uses(frame.src.code, length(frame.src.code))
    cfg_normalization!(frame)
    frame.cfg = CC.compute_basic_blocks(frame.src.code)
    return frame
end
