# ---------------------------------------------------------------------------------------------
# Traced control flow
# ---------------------------------------------------------------------------------------------

# A fresh constant cache for ops emitted into a detached block. Reactant's cache is keyed per
# "entry block" and requires that block to be attached, so the enclosing one is reused.
# (Reactant keeps these contexts on a stack of the task: `constant_depth`.)
function push_constants!()
    return Reactant.Ops.activate_constant_context!(Reactant.Ops.constant_context()[1])
end
function pop_constants!()
    return (
        Reactant.Ops.deactivate_constant_context!(Reactant.Ops.constant_context()[1]); nothing
    )
end
constant_depth() = length(get(task_local_storage(), :entry_block, ()))

# Control leaves the body of a traced loop at statement `pc` (break / return / goto).
struct Exit
    pc::Int
end
# The current path was handed to another block (loop back edge or loop exit).
struct Dead end

# The statements control reaches from `from` without entering `avoid` or `avoid2` and without
# going on past `upto` (which is included when reached).
function forward_set(code::Vector{Any}, from::Int, avoid::Int, avoid2::Int=0; upto::Int=0)
    n = length(code)
    seen = BitSet()
    work = Int[from]
    while !isempty(work)
        x = pop!(work)
        (x == avoid || x == avoid2 || x > n || x < 1 || x in seen) && continue
        push!(seen, x)
        x == upto && continue
        a, b = successors(code, x)
        push!(work, a)
        b != 0 && push!(work, b)
    end
    return seen
end
function cfg_reaches(code::Vector{Any}, from::Int, target::Int, avoid::Int, avoid2::Int=0)
    return target in forward_set(code, from, avoid, avoid2; upto=target)
end

# The body of the loop whose back edge leaves `p`: the statements reached from `start` from
# which `p` is reached again (avoiding `avoid` and `avoid2`), and `p`.
function loop_set(code::Vector{Any}, start::Int, p::Int, avoid::Int, avoid2::Int=0)
    fwd = forward_set(code, start, avoid, avoid2; upto=p)
    preds = Dict{Int,Vector{Int}}()
    for x in fwd
        x == p && continue
        a, b = successors(code, x)
        for y in (a, b)
            y in fwd && push!(get!(Vector{Int}, preds, y), x)
        end
    end
    set = BitSet()
    work = Int[p]
    while !isempty(work)
        x = pop!(work)
        x in set && continue
        push!(set, x)
        append!(work, get(preds, x, Int[]))
    end
    return set
end

# The function a statement calls, when it is named in the code.
function static_callee(code, @nospecialize(x))
    x isa Core.SSAValue && (x = code[x.id])
    return if (x isa GlobalRef && isdefined(x.mod, x.name))
        getglobal(x.mod, x.name)
    else
        nothing
    end
end
function is_call(code, p::Int, f, nargs::Int)
    return code[p] isa Expr &&
           code[p].head === :call &&
           length(code[p].args) == nargs + 1 &&
           static_callee(code, code[p].args[1]) === f
end

# `%a = slot; %b = %a === nothing; %c = not_int(%b); goto if not %c`
function is_iter_test(code, p::Int, slot::Int)
    return p + 3 <= length(code) &&
           code[p] == Core.SlotNumber(slot) &&
           is_call(code, p + 1, ===, 2) &&
           code[p + 1].args[2] == Core.SSAValue(p) &&
           code[p + 1].args[3] === nothing &&
           is_call(code, p + 2, Core.Intrinsics.not_int, 1) &&
           code[p + 2].args[2] == Core.SSAValue(p + 1) &&
           code[p + 3] isa Core.GotoIfNot &&
           code[p + 3].cond == Core.SSAValue(p + 2)
end

# `%s = getfield(%t, 2)` where `%t = slot`
function is_iter_state(code, @nospecialize(x), slot::Int)
    (x isa Core.SSAValue && is_call(code, x.id, getfield, 2)) || return false
    a = code[x.id].args
    return a[3] === 2 && a[2] isa Core.SSAValue && code[a[2].id] == Core.SlotNumber(slot)
end

function match_for(fr::Frame, pc::Int, slot::Int)
    code = fr.code
    is_iter_test(code, pc + 1, slot) || return nothing
    E = code[pc + 4].dest
    B = pc + 5
    rng = code[pc].args[2].args[2]
    q = 0
    for p in (pc + 1):length(code)
        st = code[p]
        if st isa Expr && st.head === :(=) && st.args[1] == Core.SlotNumber(slot)
            rhs = st.args[2]
            (
                rhs isa Expr &&
                rhs.head === :call &&
                length(rhs.args) == 3 &&
                static_callee(code, rhs.args[1]) === Base.iterate
            ) || return nothing
            (rhs.args[2] == rng && is_iter_state(code, rhs.args[3], slot)) || return nothing
            q == 0 || return nothing
            q = p
        end
    end
    q == 0 && return nothing
    is_iter_test(code, q + 1, slot) || return nothing
    code[q + 4].dest == E || return nothing
    (q + 5 <= length(code) && code[q + 5] isa Core.GotoNode && code[q + 5].label == B) ||
        return nothing
    return (; B, E, q)
end
