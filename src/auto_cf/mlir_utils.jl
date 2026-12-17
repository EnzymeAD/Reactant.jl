function change_value!(from::MLIR.IR.Value, to::MLIR.IR.Value, op::MLIR.IR.Operation)
    for i in 1:MLIR.IR.noperands(op)
        MLIR.IR.operand(op, i) == from || continue
        MLIR.IR.setoperand!(op, i, to)
    end

    for i in 1:MLIR.IR.nregions(op)
        r = MLIR.IR.region(op, i)
        change_value!(from, to, r)
    end
    return nothing
end

function change_value!(from::MLIR.IR.Value, to::MLIR.IR.Value, region::MLIR.IR.Region)
    for block in region
        change_value!(from, to, block)
    end
    return nothing
end

function change_value!(from::MLIR.IR.Value, to::MLIR.IR.Value, block::MLIR.IR.Block)
    for op in block
        change_value!(from, to, op)
    end
    return nothing
end

function value_to_tracedR(value::MLIR.IR.Value)::Union{TracedRNumber,TracedRArray}
    type = MLIR.IR.type(value)
    (T, N) = MLIR.IR.julia_type(type).parameters
    if N == 0
        TracedRNumber{T}((), value)
    else
        TracedRArray{T,N}((), value, MLIR.IR.size(value))
    end
end

function change_block_type!(block::MLIR.IR.Block, i, type::MLIR.IR.Type)
    arg = MLIR.IR.argument(block, i)
    return MLIR.IR.settype!(arg, type)
end
