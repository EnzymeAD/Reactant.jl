# ---------------------------------------------------------------------------------------------
# Postdominators (statement level, computed only for methods that fork)
# ---------------------------------------------------------------------------------------------

function successors(code::Vector{Any}, i::Int)
    n = length(code)
    st = code[i]
    if st isa Core.GotoNode
        return (st.label, 0)
    elseif st isa Core.GotoIfNot
        return (i + 1, st.dest)
    elseif st isa Core.ReturnNode
        return (n + 1, 0)
    elseif st isa Core.EnterNode
        return (i + 1, st.catch_dest)
    end
    return (min(i + 1, n + 1), 0)
end

function postdoms(I::Interp, ci::Core.CodeInfo)
    return get!(I.pdom, ci) do
        code = ci.code
        n = length(code)
        all = BitSet(1:(n + 1))
        pd = BitSet[copy(all) for _ in 1:(n + 1)]
        pd[n + 1] = BitSet(n + 1)
        changed = true
        while changed
            changed = false
            for i in n:-1:1
                a, b = successors(code, i)
                new = copy(pd[a])
                b != 0 && intersect!(new, pd[b])
                push!(new, i)
                if new != pd[i]
                    pd[i] = new
                    changed = true
                end
            end
        end
        pd
    end::Vector{BitSet}
end

# The nearest statement that postdominates both `a` and `b` (postdominators form a chain: the
# common one with the most postdominators of its own); the exit, `length(pd)`, if none other.
function nearest_common_pdom(pd::Vector{BitSet}, a::Int, b::Int)
    J, best = length(pd), -1
    for d in intersect(pd[a], pd[b])
        length(pd[d]) > best && ((best, J) = (length(pd[d]), d))
    end
    return J
end
function ipdom(pd::Vector{BitSet}, p::Int)
    strict = length(pd[p]) - 1
    for d in pd[p]
        d == p && continue
        length(pd[d]) == strict && return d
    end
    return length(pd)
end
