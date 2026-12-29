# ---------------------------------------------------------------------------------------------
# cf emission: traced control flow becomes blocks with cf.br / cf.cond_br inside one
# scf.execute_region per outermost traced construct. A Julia goto on a traced condition is a
# cf.cond_br; `break`, `continue`, `return` and loops need no encoding.
# ---------------------------------------------------------------------------------------------

mutable struct CFScope
    region::IR.Region
    cur::IR.Block
    blocks::Vector{IR.Block}
    outer::Union{Nothing,IR.Block}      # (the block the region is placed in)
    fn::IR.API.MlirOperation            # (the `func.func` it is placed in; null if none)
    nvalues::Int                        # (`Interp.region_values` before it opened)
end

function mkop(
    name::String,
    operands::Vector{IR.Value};
    successors=IR.Block[],
    regions=IR.Region[],
    results=IR.Type[],
    attrs=IR.NamedAttribute[],
)
    return IR.create_operation(
        name,
        IR.Location();
        operands,
        successors,
        owned_regions=regions,
        attributes=attrs,
        results,
        result_inference=false,
    )
end
# (the branches the interpreter emits: their operands must be defined where they are, `emitted!`)
function cf_br(I::Interp, dest::IR.Block, vals::Vector{IR.Value})
    emitted!(I, vals)
    return mkop("cf.br", vals; successors=IR.Block[dest])
end
function cf_cond_br(
    I::Interp,
    c::TracedRNumber{Bool},
    a::IR.Block,
    va::Vector{IR.Value},
    b::IR.Block,
    vb::Vector{IR.Value},
)
    emitted!(I, IR.Value[c.mlir_data; va; vb])
    e = IR.result(
        MLIR.Dialects.tensor.extract(c.mlir_data, IR.Value[]; result=IR.Type(Bool))
    )
    seg = IR.NamedAttribute(
        "operandSegmentSizes", IR.Attribute(Int32[1, length(va), length(vb)])
    )
    return mkop(
        "cf.cond_br",
        IR.Value[e; va; vb];
        successors=IR.Block[a, b],
        attrs=IR.NamedAttribute[seg],
    )
end

# Is the innermost open region the one being emitted into? (Otherwise Reactant has moved to a
# block of its own, and control flow met now opens a new region.)
in_scope(I::Interp) = !isempty(I.scopes) && I.scopes[end].cur == IR.current_block()
# Is the interpreter on one of several paths of traced control flow?
speculative(I::Interp) = !isempty(I.scopes)

function open_scope!(I::Interp)
    outer = IR.current_block(; throw_error=false)
    region = IR.Region()
    entry = IR.Block(IR.Type[], IR.Location[])
    push!(region, entry)
    IR.activate(entry)
    push_constants!()
    fn = outer === nothing ? IR.API.MlirOperation(C_NULL) : function_of(I.scopes, outer.ref)
    push!(
        I.scopes,
        CFScope(region, entry, IR.Block[entry], outer, fn, length(I.region_values)),
    )
    return nothing
end

# The block that defines `v` (null for an operation no block holds). (The C API's: `IR.Block`
# refuses a null one.)
function defining_block(v::IR.Value)
    return if IR.is_block_arg(v)
        IR.API.mlirBlockArgumentGetOwner(v)
    else
        IR.API.mlirOperationGetBlock(IR.API.mlirOpResultGetOwner(v))
    end
end
holds_block(sc::CFScope, b::IR.API.MlirBlock) = any(y -> y.ref.ptr == b.ptr, sc.blocks)
# The values the blocks define, their nested regions' included, by pointer: what goes with
# them (`rollback!`), or what a region need not capture (`lower_scope!`). (Asked by identity: a
# value a record keeps may be of a region closed and freed since, and is not looked at.)
function defined_in(blocks::Vector{IR.API.MlirBlock})
    A = IR.API
    out = Set{Ptr{Cvoid}}()
    function block!(b::IR.API.MlirBlock)
        for i in 0:(A.mlirBlockGetNumArguments(b) - 1)
            push!(out, A.mlirBlockGetArgument(b, i).ptr)
        end
        op = A.mlirBlockGetFirstOperation(b)
        while op.ptr != C_NULL
            for i in 0:(A.mlirOperationGetNumResults(op) - 1)
                push!(out, A.mlirOperationGetResult(op, i).ptr)
            end
            for r in 0:(A.mlirOperationGetNumRegions(op) - 1)
                inner = A.mlirRegionGetFirstBlock(A.mlirOperationGetRegion(op, r))
                while inner.ptr != C_NULL
                    block!(inner)
                    inner = A.mlirBlockGetNextInRegion(inner)
                end
            end
            op = A.mlirOperationGetNextInBlock(op)
        end
    end
    foreach(block!, blocks)
    return out
end
# (the block holding the operation whose region holds `b`; null at the top)
function enclosing_block(b::IR.API.MlirBlock)
    return (op = IR.API.mlirBlockGetParentOperation(b);
    op.ptr == C_NULL ? op_block_null() : IR.API.mlirOperationGetBlock(op))
end
op_block_null() = IR.API.MlirBlock(C_NULL)
# (the `func.func` whose body holds block `b`; null for none. An open region is detached until it
# closes: a block of one is in its scope's function)
function function_of(scopes::Vector{Any}, b::IR.API.MlirBlock)
    while b.ptr != C_NULL
        k = findlast(sc -> holds_block(sc::CFScope, b), scopes)
        k === nothing || return (scopes[k]::CFScope).fn
        op = IR.API.mlirBlockGetParentOperation(b)
        op.ptr == C_NULL && return op
        IR.name(IR.Operation(op)) == "func.func" && return op
        b = IR.API.mlirOperationGetBlock(op)
    end
    return IR.API.MlirOperation(C_NULL)
end
# Is `v` defined where a branch out of `blk`, a block of the open region `scopes[k]`, is emitted?
# - In a block of the region: one every branch emitted so far from its entry to `blk` passes.
# - Outside it: in a block enclosing it (the block it is placed in, `outer`, or one holding the
#   region that holds that block, whose operations all precede it). Where the walk out meets a
#   block of the enclosing open region, defined there by the same rule.
# Not in a region nested in a block (an operation's body, a closed region): its values are not
# seen outside it.
function defined_at(scopes::Vector{Any}, k::Int, v::IR.Value, blk::IR.API.MlirBlock)
    sc = scopes[k]::CFScope
    b = defining_block(v)
    holds_block(sc, b) && return dominates(sc, b, blk)
    o = sc.outer === nothing ? op_block_null() : sc.outer.ref
    while o.ptr != C_NULL
        o.ptr == b.ptr && return true
        (k > 1 && holds_block(scopes[k - 1]::CFScope, o)) &&
            return defined_at(scopes, k - 1, v, o)
        o = enclosing_block(o)
    end
    return false
end
# Can a use in block `blk` of the innermost open region take `v`?
function available_at(scopes::Vector{Any}, v::IR.Value, blk::IR.API.MlirBlock)
    return defined_at(scopes, length(scopes), v, blk)
end
# Is the traced value `w` of the state the open region holds? Not where its data is of another
# function of the module: the state of the frames around a callback that compiled code traces
# into a function of its own (`map`'s). The region neither carries, merges nor exports such a
# value, and it must not change in the region: a loop of the region rejects a change to it
# (`inspect_edge!`), and a merge of a change finds the other side's value unavailable. (The
# callback reaches it through a global of the program; what it reaches through its arguments
# and captures, compiled code rebinds to its function's arguments.) A function taken out of the
# module, a closed region's, is not another function: its values are the region's to refuse
# (`defined_at`).
region_state(I::Interp, @nospecialize(w)) = region_data(I, w.mlir_data)
function region_data(I::Interp, d)
    d === nothing && return false
    (isempty(I.scopes) || (fn = (I.scopes[end]::CFScope).fn).ptr == C_NULL) && return true
    f = function_of(I.scopes, defining_block(d::IR.Value))
    return f.ptr == C_NULL ||
           IR.API.mlirOperationGetBlock(f).ptr == C_NULL ||
           f.ptr == fn.ptr
end
# Every value the interpreter hands an operation it emits (a branch's operands, the yield that
# ends a region) must be defined where the operation goes: one held only by state the
# interpreter restored or kept (a receipt, a root) may come from another path or a closed
# region. Rejected: emitted, it would not verify.
function emitted!(I::Interp, vals::Vector{IR.Value})
    blk = IR.current_block().ref
    seen = Dict{Ptr{Cvoid},Bool}()
    for v in vals
        get!(() -> available_at(I.scopes, v, blk), seen, defining_block(v).ptr) && continue
        throw(
            Unsupported("traced control flow would use a traced value where it is not \
          defined (made on another path, or in a closed region, and kept in storage the \
          interpreter restored or compiled code keeps)")
        )
    end
    return nothing
end
# (does block `b` of the region `sc` dominate its block `blk`, by the branches emitted so far?)
function dominates(sc::CFScope, b::IR.API.MlirBlock, blk::IR.API.MlirBlock)
    A = IR.API
    (b.ptr == blk.ptr || b.ptr == sc.blocks[1].ref.ptr) && return true
    seen = Set{Ptr{Cvoid}}()
    todo = [sc.blocks[1].ref]
    while !isempty(todo)
        x = pop!(todo)
        (x.ptr == b.ptr || x.ptr in seen) && continue
        x.ptr == blk.ptr && return false
        push!(seen, x.ptr)
        t = A.mlirBlockGetTerminator(x)
        t.ptr == C_NULL && continue
        for i in 0:(A.mlirOperationGetNumSuccessors(t) - 1)
            push!(todo, A.mlirOperationGetSuccessor(t, i))
        end
    end
    return true
end

function new_block!(I::Interp, types::Vector{IR.Type})
    sc = I.scopes[end]
    blk = IR.Block(types, IR.Location[IR.Location() for _ in types])
    push!(sc.region, blk)
    push!(sc.blocks, blk)
    return blk
end

function switch_block!(I::Interp, blk::IR.Block)
    sc = I.scopes[end]
    sc.cur == blk && return nothing
    pop_constants!()
    IR.deactivate(sc.cur)
    IR.activate(blk)
    push_constants!()
    sc.cur = blk
    return nothing
end

# Past the outermost scope, outside a rolled loop's attempt, no snapshot is restored again and
# no checkpoint is left: a global found later need not be added to them, and none is the
# history of a later root.
function retire_snapshots!(I::Interp)
    return (
        isempty(I.scopes) && I.strict == 0 && (empty!(I.snaps); empty!(I.origins)); nothing
    )
end
block_args(blk::IR.Block, n::Int) = IR.Value[IR.argument(blk, k) for k in 1:n]

# Ends the scope: the current block yields `vals`; returns the op's results.
function close_scope!(I::Interp, vals::Vector{IR.Value})
    emitted!(I, vals)
    sc = pop!(I.scopes)
    retire_snapshots!(I)
    types = IR.Type[IR.type(v) for v in vals]
    mkop("scf.yield", vals)
    pop_constants!()
    IR.deactivate(sc.cur)
    if LOWER[]
        I.nregion += 1
        return lower_scope!(sc.region, types, I.lowered)
    end
    op = mkop("scf.execute_region", IR.Value[]; regions=IR.Region[sc.region], results=types)
    I.nregion += 1
    return IR.Value[IR.result(op, k) for k in 1:length(vals)]
end

function with_end_block(f, blk::IR.Block)
    IR.activate(blk)
    push_constants!()
    try
        return f()
    finally
        pop_constants!()
        IR.deactivate(blk)
    end
end
