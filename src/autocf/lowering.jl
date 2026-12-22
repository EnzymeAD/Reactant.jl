# ---------------------------------------------------------------------------------------------
# scf -> stablehlo, in Julia (stand-in for a C++ pass). A finished cf region is moved into a
# temporary function, lifted with enzyme-lift-cf-to-scf, and the result is rebuilt in the
# current block with stablehlo.if / stablehlo.while. Scalars (i1/i32/index flags) become 0-d
# tensors.
# ---------------------------------------------------------------------------------------------

const LOWER = Ref(true)
const LIFT_PIPELINE = "enzyme-lift-cf-to-scf,canonicalize"
const REGION_COUNTER = Ref(0)
const VKey = IR.API.MlirValue
vkey(v::IR.Value) = v.ref

function walk_ops(f, region::IR.Region)
    for blk in region, op in blk
        f(op)
        for r in op
            walk_ops(f, r)
        end
    end
    return nothing
end

function only_block(region::IR.Region, what::String)
    blks = IR.Block[]
    for b in region
        push!(blks, b)
    end
    length(blks) == 1 ||
        throw(Unsupported("$what has $(length(blks)) blocks after lifting (irreducible?)"))
    return blks[1]
end
region_empty(region::IR.Region) = iterate(region) === nothing

function tens(t::IR.Type)
    IR.istensor(t) && return t
    return IR.TensorType(Int[], IR.isindex(t) ? IR.Type(Int64) : t)
end
function zero_value(t::IR.Type)
    T = IR.julia_type(eltype(t))
    return Reactant.Ops.fill(zero(T), Int[size(t)...]).mlir_data
end
scalar_const(x) = promote_number(x).mlir_data

function lower_scope!(region::IR.Region, types::Vector{IR.Type}, counts::Dict{String,Int})
    inside = defined_in(IR.API.MlirBlock[blk.ref for blk in region])
    caps = IR.Value[]
    capidx = Dict{VKey,Int}()
    uses = Tuple{IR.Operation,Int,Int}[]
    walk_ops(region) do op
        for i in 1:IR.noperands(op)
            v = IR.operand(op, i)
            vkey(v).ptr in inside && continue
            idx = get!(capidx, vkey(v)) do
                push!(caps, v)
                length(caps)
            end
            push!(uses, (op, i, idx))
        end
    end
    intys = IR.Type[IR.type(v) for v in caps]
    entry = IR.Block(intys, IR.Location[IR.Location() for _ in intys])
    for (op, i, idx) in uses
        IR.setoperand!(op, i, IR.argument(entry, idx))
    end
    body = IR.Region()
    push!(body, entry)
    in_block(entry) do
        op = mkop(
            "scf.execute_region", IR.Value[]; regions=IR.Region[region], results=types
        )
        MLIR.Dialects.func.return_(IR.Value[IR.result(op, k) for k in 1:length(types)])
    end
    mod = IR.current_module()
    REGION_COUNTER[] += 1
    fn = in_block(IR.body(mod)) do
        MLIR.Dialects.func.func_(;
            sym_name="__autocf_region_$(REGION_COUNTER[])",
            function_type=IR.FunctionType(intys, types),
            body,
        )
    end
    local outs
    try
        pm = IR.PassManager(
            IR.API.mlirPassManagerCreateOnOperation(IR.current_context(), "func.func")
        )
        IR.enable_verifier!(pm, true)
        IR.add_pipeline!(IR.OpPassManager(pm), LIFT_PIPELINE)
        @debug "AutoCF: a region before the lift" ir = string(fn)
        IR.run!(pm, fn)
        @debug "AutoCF: the region lifted" ir = string(fn)
        entry2 = only_block(IR.region(fn, 1), "a traced region")
        env = Lowering(Dict{VKey,IR.Value}(), counts)
        for (k, v) in enumerate(caps)
            env[vkey(IR.argument(entry2, k))] = v
        end
        outs = lower_block!(env, entry2)
    finally
        # (taken out of the module, not destroyed: `defined_at` and `region_state` find a value
        # of the closed region that storage compiled code keeps in no open region, and
        # refuse it, while canonicalize kept its operation. One it deleted is freed: using it
        # afterwards is outside the guarantee)
        IR.rmfromparent!(fn)
    end
    return outs
end

# What lowering a region needs: the value each lifted value stands for, and the conditions known
# to hold where the operation being lowered runs (the enclosing `if` branches entered).
struct Lowering
    vals::Dict{VKey,IR.Value}
    known::Vector{IR.Value}
    counts::Dict{String,Int}    # how each `scf` operation was lowered (shared by copies)
end
function Lowering(
    vals::Dict{VKey,IR.Value}=Dict{VKey,IR.Value}(), counts=Dict{String,Int}()
)
    return Lowering(vals, IR.Value[], counts)
end
function count!(env::Lowering, what::String)
    return (env.counts[what] = get(env.counts, what, 0) + 1; nothing)
end
Base.getindex(env::Lowering, k::VKey) = env.vals[k]
Base.setindex!(env::Lowering, v::IR.Value, k::VKey) = (env.vals[k] = v; env)
Base.get(env::Lowering, k::VKey, default) = get(env.vals, k, default)
Base.haskey(env::Lowering, k::VKey) = haskey(env.vals, k)
# (for the test of a loop: values of its own, the same known conditions)
Base.copy(env::Lowering) = Lowering(copy(env.vals), env.known, env.counts)

# (the lowered value standing for an scf value)
function lowered(env::Lowering, v::IR.Value)
    r = get(env, vkey(v), nothing)
    r === nothing && internal("unmapped value while lowering scf")
    return r
end

function sub_region(f, types::Vector{IR.Type})
    blk = IR.Block(types, IR.Location[IR.Location() for _ in types])
    with_end_block(blk) do
        MLIR.Dialects.stablehlo.return_(f(block_args(blk, length(types))))
    end
    reg = IR.Region()
    push!(reg, blk)
    return reg
end

function emit_if(env::Lowering, cond::IR.Value, rtypes::Vector{IR.Type}, fa, fb)
    ra = sub_region(_ -> fa(), IR.Type[])
    rb = sub_region(_ -> fb(), IR.Type[])
    op = MLIR.Dialects.stablehlo.if_(cond; result_0=rtypes, true_branch=ra, false_branch=rb)
    count!(env, "if")
    return IR.Value[IR.result(op, k) for k in 1:length(rtypes)]
end

function emit_while(inits::Vector{IR.Value}, fcond, fbody)
    types = IR.Type[IR.type(v) for v in inits]
    rc = sub_region(a -> IR.Value[fcond(a)], types)
    rb = sub_region(fbody, types)
    op = MLIR.Dialects.stablehlo.while_(inits; result_0=types, cond=rc, body=rb)
    return IR.Value[IR.result(op, k) for k in 1:length(types)]
end

# `arith.cmpi`'s predicates (eq ne slt sle sgt sge ult ule ugt uge) as the direction of a
# `stablehlo.compare`, which compares booleans unsigned and other integers signed. (On
# booleans, a signed order is the unsigned one reversed: `true` is -1.)
function compare_direction(p::Int, @nospecialize(t))
    et = IR.eltype(t)
    bool = IR.API.mlirTypeIsAInteger(et) && IR.API.mlirIntegerTypeGetWidth(et) == 1
    p <= 1 && return ("EQ", "NE")[p + 1]
    signed = p <= 5
    dir = ("LT", "LE", "GT", "GE")[(p - 2) % 4 + 1]
    bool == signed || return dir
    bool && return ("GT", "GE", "LT", "LE")[(p - 2) % 4 + 1]
    throw(
        Unsupported("lowering scf to stablehlo: an unsigned comparison of signed integers")
    )
end
const ARITH_BIN = Dict(
    "arith.xori" => "stablehlo.xor",
    "arith.andi" => "stablehlo.and",
    "arith.ori" => "stablehlo.or",
    "arith.addi" => "stablehlo.add",
    "arith.subi" => "stablehlo.subtract",
    "arith.muli" => "stablehlo.multiply",
)
const ARITH_CAST = (
    "arith.extui", "arith.extsi", "arith.trunci", "arith.index_cast", "arith.index_castui"
)
# Is an integer cast `stablehlo.convert`? That extends a signed integer by its sign, a boolean to
# 0 or 1, and truncates to a narrower integer, but turns an integer into a boolean by comparing
# it with zero (not by its low bit). Zero extension of a wider integer, sign extension of a
# boolean and truncation to a boolean are not it (`lower_cast`).
# (`a`, `b`: the widths in bits of the integer types cast from and to; an index has 64)
function cast_by_convert(name::String, a::Int, b::Int)
    a == b && return true
    unsigned = name == "arith.extui" || name == "arith.index_castui"
    a == 1 && return unsigned
    b == 1 && return false
    return b < a || !unsigned
end
# An integer cast of `x` (a scalar tensor) to the type `rt`, as stablehlo. Where it is not a
# `convert` alone: truncation to a boolean takes the low bit (`and` with 1 first), sign
# extension of a boolean gives 0 or -1 (`negate` after), and zero extension of a wider integer
# clears the bits its sign extended into (`and` with a mask after).
function lower_cast(name::String, x::IR.Value, a::Int, b::Int, rt::IR.Type)
    function convert_to(v)
        return if IR.type(v) == rt
            v
        else
            IR.result(mkop("stablehlo.convert", [v]; results=[rt]))
        end
    end
    function band(v, m)
        return IR.result(mkop("stablehlo.and", [v, scalar_const(m)]; results=[IR.type(v)]))
    end
    jtype(t) = IR.julia_type(IR.eltype(t))
    cast_by_convert(name, a, b) && return convert_to(x)
    b == 1 && return convert_to(band(x, one(jtype(IR.type(x)))))
    y = convert_to(x)
    a == 1 && return IR.result(mkop("stablehlo.negate", [y]; results=[rt]))
    T = jtype(rt)
    return band(y, (one(T) << a) - one(T))      # (in `T`: `1 << 64` of an `Int` is 0)
end

# Rebuilds the ops of `blk` in the current block; returns the terminator's (mapped) operands.
# (`only`: just these ops, and the value of the terminator's first operand)
function lower_block!(env::Lowering, blk::IR.Block, only=nothing)
    for op in blk
        name = IR.name(op)
        if only !== nothing
            op == IR.terminator(blk) && return IR.Value[lowered(env, IR.operand(op, 1))]
            any(o -> o == op, only) || continue
        end
        nres = IR.nresults(op)
        ins = IR.Value[]
        if IR.nregions(op) == 0
            ins = IR.Value[lowered(env, IR.operand(op, i)) for i in 1:IR.noperands(op)]
        end
        setres = function (vals::Vector{IR.Value})
            length(vals) == nres || internal("result count mismatch for $name")
            for k in 1:nres
                env[vkey(IR.result(op, k))] = vals[k]
            end
        end
        rtypes = IR.Type[tens(IR.type(IR.result(op, k))) for k in 1:nres]
        if name == "scf.yield" || name == "func.return" || name == "scf.condition"
            return ins
        elseif name == "scf.execute_region"
            setres(lower_block!(env, only_block(IR.region(op, 1), "an scf.execute_region")))
        elseif name == "scf.if"
            cond = lowered(env, IR.operand(op, 1))
            br = r -> () -> if region_empty(r)
                IR.Value[]
            else
                lower_block!(env, only_block(r, "an scf.if branch"))
            end
            thenbr = function ()
                push!(env.known, cond)
                try
                    return br(IR.region(op, 1))()
                finally
                    pop!(env.known)
                end
            end
            setres(emit_if(env, cond, rtypes, thenbr, br(IR.region(op, 2))))
        elseif name == "scf.while"
            setres(lower_while!(env, op))
        elseif name == "tensor.extract" && IR.noperands(op) == 1
            setres(IR.Value[ins[1]])
        elseif name == "tensor.from_elements" &&
            length(ins) == 1 &&
            ndims(IR.type(IR.result(op, 1))) == 0
            setres(IR.Value[ins[1]])
        elseif name == "ub.poison"
            setres(IR.Value[zero_value(rtypes[1])])
        elseif name == "arith.constant"
            t = IR.type(IR.result(op, 1))
            a = IR.getattr(op, "value")
            (IR.istensor(t) || !IR.API.mlirAttributeIsAInteger(a)) &&
                throw(Unsupported("lowering scf to stablehlo: an `arith.constant` of $(t)"))
            raw = IR.API.mlirIntegerAttrGetValueInt(a)
            T = IR.isindex(t) ? Int64 : IR.julia_type(t)
            setres(IR.Value[scalar_const(T === Bool ? raw != 0 : T(raw))])
        elseif haskey(ARITH_BIN, name)
            setres(IR.Value[IR.result(mkop(ARITH_BIN[name], ins; results=rtypes))])
        elseif name == "arith.select"
            setres(IR.Value[IR.result(mkop("stablehlo.select", ins; results=rtypes))])
        elseif name == "arith.cmpi"
            p = Int(IR.API.mlirIntegerAttrGetValueInt(IR.getattr(op, "predicate")))
            dir = IR.API.stablehloComparisonDirectionAttrGet(
                IR.current_context(), compare_direction(p, IR.type(ins[1]))
            )
            setres(
                IR.Value[IR.result(
                    MLIR.Dialects.stablehlo.compare(
                        ins[1], ins[2]; comparison_direction=dir
                    ),
                )],
            )
        elseif name in ARITH_CAST
            (from, to) = (IR.type(IR.operand(op, 1)), IR.type(IR.result(op, 1)))
            width(t) = IR.isindex(t) ? 64 : Int(IR.bitwidth(t))
            setres(IR.Value[lower_cast(name, ins[1], width(from), width(to), rtypes[1])])
        elseif startswith(name, "scf.") ||
            startswith(name, "cf.") ||
            startswith(name, "arith.") ||
            startswith(name, "ub.") ||
            startswith(name, "tensor.")     # (the forms handled are above)
            throw(Unsupported("lowering scf to stablehlo: unhandled op `$name`"))
        else
            c = copy(op)
            for i in 1:IR.noperands(op)
                IR.setoperand!(c, i, lowered(env, IR.operand(op, i)))
            end
            for r in c
                walk_ops(r) do o
                    for i in 1:IR.noperands(o)
                        v = get(env, vkey(IR.operand(o, i)), nothing)
                        v === nothing || IR.setoperand!(o, i, v)
                    end
                end
            end
            push!(IR.current_block(), c)
            setres(IR.Value[IR.result(c, k) for k in 1:nres])
        end
    end
    return internal("block without terminator while lowering scf")
end

# What a loop test may be made of for it to be evaluated again at the head of the loop.
const SLICE_OPS = Set([
    "tensor.extract",
    "stablehlo.constant",
    "stablehlo.compare",
    "stablehlo.convert",
    "stablehlo.add",
    "stablehlo.subtract",
    "stablehlo.multiply",
    "stablehlo.negate",
    "stablehlo.and",
    "stablehlo.or",
    "stablehlo.xor",
    "stablehlo.not",
    "stablehlo.minimum",
    "stablehlo.maximum",
    "stablehlo.select",
])

# The operations of `blk` that compute its continuation test from the values it hands on
# (`leaves`: which of them) and from values defined outside; `nothing` when the test depends on
# anything else, or on an operation that is not a plain computation.
function condition_slice(blk::IR.Block, condop::IR.Operation)
    handed = Dict{VKey,Int}(
        vkey(IR.operand(condop, k + 1)) => k for k in (IR.noperands(condop) - 1):-1:1
    )
    ops = IR.Operation[]
    leaves = Set{Int}()
    seen = Set{VKey}()
    function visit(v::IR.Value)
        vkey(v) in seen && return true
        push!(seen, vkey(v))
        k = get(handed, vkey(v), 0)
        k > 0 && (push!(leaves, k); return true)
        IR.is_op_res(v) || return !(IR.owner(v) == blk)    # an argument of the loop itself: no
        o = IR.op_owner(v)
        IR.block(o) == blk || return true                   # defined outside
        # (may be computed again, and elsewhere: deterministic, without effects, one result)
        (
            IR.name(o) in SLICE_OPS &&
            IR.nregions(o) == 0 &&
            IR.nresults(o) == 1 &&
            (IR.name(o) != "tensor.extract" || IR.noperands(o) == 1)
        ) || return false
        for i in 1:IR.noperands(o)
            visit(IR.operand(o, i)) || return false
        end
        push!(ops, o)
        return true
    end
    visit(IR.operand(condop, 1)) || return nothing
    return (; ops, leaves, handed)
end

# Is `v` (in the loop being lowered, with handed-on value `k` standing for the initial value
# `inits[k]`) the same computation as the already lowered value `g`?
function same_computation(env::Lowering, sl, v::IR.Value, g::IR.Value, inits)
    k = get(sl.handed, vkey(v), 0)
    k > 0 && return inits[k] !== nothing && same_value(inits[k], g)
    (IR.is_op_res(v) && any(o -> o == IR.op_owner(v), sl.ops)) ||
        return haskey(env, vkey(v)) && same_value(env[vkey(v)], g)
    o = IR.op_owner(v)
    IR.name(o) == "tensor.extract" &&
        return same_computation(env, sl, IR.operand(o, 1), g, inits)
    (IR.is_op_res(g) && same_operation(o, IR.op_owner(g)) && IR.type(v) == IR.type(g)) ||
        return false
    h = IR.op_owner(g)
    return all(
        i -> same_computation(env, sl, IR.operand(o, i), IR.operand(h, i), inits),
        1:IR.noperands(o),
    )
end

# The same operation applied to (possibly) other operands: name, attributes, shape.
function same_operation(o::IR.Operation, h::IR.Operation)
    (
        IR.name(o) == IR.name(h) &&
        IR.nresults(o) == 1 &&
        IR.nresults(h) == 1 &&
        IR.nregions(o) == 0 &&
        IR.nregions(h) == 0 &&
        IR.noperands(o) == IR.noperands(h) &&
        IR.nattrs(o) == IR.nattrs(h)
    ) || return false
    for i in 1:IR.nattrs(o)
        x = IR.API.mlirOperationGetAttribute(o, i - 1)
        y = IR.API.mlirOperationGetAttribute(h, i - 1)
        (
            IR.API.mlirIdentifierEqual(x.name, y.name) &&
            IR.API.mlirAttributeEqual(x.attribute, y.attribute)
        ) || return false
    end
    return true
end

# Two lowered values that are the same value: one value, or the same plain computation of
# the same values (two constants with one content, for instance).
function same_value(a::IR.Value, b::IR.Value)
    a == b && return true
    (IR.is_op_res(a) && IR.is_op_res(b) && IR.type(a) == IR.type(b)) || return false
    o, h = IR.op_owner(a), IR.op_owner(b)
    (IR.name(o) in SLICE_OPS && same_operation(o, h)) || return false
    return all(i -> same_value(IR.operand(o, i), IR.operand(h, i)), 1:IR.noperands(o))
end

# scf.while(init) { (c, fwd) = before(state) } do { state' = after(fwd) }; results are fwd.
function lower_while!(env::Lowering, op::IR.Operation)
    inits = IR.Value[lowered(env, IR.operand(op, i)) for i in 1:IR.noperands(op)]
    before = only_block(IR.region(op, 1), "a loop condition")
    after = only_block(IR.region(op, 2), "a loop body")
    nb = IR.nargs(before)
    na = IR.nargs(after)
    bind = function (blk, vals)
        for k in 1:IR.nargs(blk)
            env[vkey(IR.argument(blk, k))] = vals[k]
        end
    end
    condop = IR.terminator(before)
    aterm = IR.terminator(after)
    ftypes = IR.Type[tens(IR.type(IR.argument(after, k))) for k in 1:na]

    # (1) while form: the condition region forwards its own arguments
    if na == nb &&
        all(k -> vkey(IR.operand(condop, k + 1)) == vkey(IR.argument(before, k)), 1:nb)
        count!(env, "while")
        return emit_while(
            inits,
            a -> (bind(before, a); lower_block!(env, before)[1]),
            a -> (bind(after, a); lower_block!(env, after)),
        )
    end

    # (2) do-while form: the body region only forwards, so the first evaluation of `before`
    # can be the first trip of a loop that starts with a true flag
    f0 = Vector{Any}(nothing, na)
    ok = IR.first_op(after) == aterm
    src = zeros(Int, nb)
    if ok
        for j in 1:nb
            y = IR.operand(aterm, j)
            a = findfirst(k -> vkey(IR.argument(after, k)) == vkey(y), 1:na)
            if a === nothing || (f0[a] !== nothing && vkey(f0[a]) != vkey(inits[j]))
                ok = false
                break
            end
            f0[a] = inits[j]
            src[j] = a
        end
    end
    if ok
        sl = condition_slice(before, condop)
        if sl !== nothing &&
            all(k -> !(k in sl.leaves) || f0[k] !== nothing, 1:na) &&
            any(g -> same_computation(env, sl, IR.operand(condop, 1), g, f0), env.known)
            # The test at the end of a trip is a function of the values the trip hands on, and
            # the loop is entered only where that function is true of the initial values: it
            # is the loop `while test(state)`, the form loop raising recognises.
            count!(env, "while")
            count!(env, "derotated")
            start = IR.Value[
                f0[a] === nothing ? zero_value(ftypes[a]) : f0[a] for a in 1:na
            ]
            return emit_while(
                start,
                function (a)
                    # (its own env: what the test is made of here is not what the body sees)
                    cmap = copy(env)
                    for k in sl.leaves
                        cmap[vkey(IR.operand(condop, k + 1))] = a[k]
                    end
                    return lower_block!(cmap, before, sl.ops)[1]
                end,
                a -> (bind(before, IR.Value[a[src[j]] for j in 1:nb]);
                lower_block!(env, before)[2:end]),
            )
        end
        count!(env, "dowhile")
        start = IR.Value[scalar_const(true)]
        for a in 1:na
            push!(start, f0[a] === nothing ? zero_value(ftypes[a]) : f0[a])
        end
        res = emit_while(
            start,
            a -> a[1],
            a -> (
                bind(before, IR.Value[a[1 + src[j]] for j in 1:nb]); lower_block!(env, before)
            ),
        )
        return res[2:end]
    end

    # (any other form, where both regions do work, the lift does not make of what the interpreter
    # emits: a counted loop tests at its header, a `while` loop is emitted rotated)
    throw(
        Unsupported("lowering scf to stablehlo: an `scf.while` whose condition region and \
      body region both compute")
    )
end
