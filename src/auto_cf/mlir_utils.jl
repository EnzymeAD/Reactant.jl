function change_value!(from::Reactant.MLIR.IR.Value, to::Reactant.MLIR.IR.Value, op::Reactant.MLIR.IR.Operation)
    for i in 1:Reactant.MLIR.IR.noperands(op)
        Reactant.MLIR.IR.operand(op, i) == from || continue
        Reactant.MLIR.IR.setoperand!(op, i, to)
    end

    for i in 1:Reactant.MLIR.IR.nregions(op)
        r = Reactant.MLIR.IR.region(op, i)
        change_value!(from, to, r)
    end
    return
end

function change_value!(from::Reactant.MLIR.IR.Value, to::Reactant.MLIR.IR.Value, region::Reactant.MLIR.IR.Region)
    for block in region
        change_value!(from, to, block)
    end
    return
end

function change_value!(from::Reactant.MLIR.IR.Value, to::Reactant.MLIR.IR.Value, block::Reactant.MLIR.IR.Block)
    for op in block
        change_value!(from, to, op)
    end
    return
end


function value_to_tracedR(value::Reactant.MLIR.IR.Value)::Union{Reactant.TracedRNumber, Reactant.TracedRArray}
    type = Reactant.MLIR.IR.type(value)
    (T, N) = Reactant.MLIR.IR.julia_type(type).parameters
    if N == 0
        Reactant.TracedRNumber{T}((), value)
    else
        Reactant.TracedRArray{T, N}((), value, Reactant.MLIR.IR.size(value))
    end
end

function change_block_type!(block::Reactant.MLIR.IR.Block, i, type::Reactant.MLIR.IR.Type)
    arg = Reactant.MLIR.IR.argument(block, i)
    Reactant.MLIR.IR.settype!(arg, type)
end
