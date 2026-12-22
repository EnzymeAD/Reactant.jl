# ---------------------------------------------------------------------------------------------
# Statements
# ---------------------------------------------------------------------------------------------

function lookup(I::Interp, fr::Frame, @nospecialize(x))
    if x isa Core.SSAValue
        v = fr.ssa[x.id]
        v === CONDUNDEF &&
            throw(Unsupported("a temporary in `$(fr.meth.name)` has different, \
unmergeable values on the paths of a traced branch"))
        return v
    elseif x isa Core.SlotNumber
        v = fr.slots[x.id]
        v === UNDEF && user_throw(UndefVarError(fr.ci.slotnames[x.id]))
        v === CONDUNDEF && throw(Unsupported("$(local_name(fr, x.id)) is read after traced \
            control flow in which it is assigned on only some paths, or has values that cannot \
            be merged"))
        return v
    elseif x isa GlobalRef
        return register_root!(I, user_call(getglobal, x.mod, x.name))
    elseif x isa QuoteNode
        return literal(I, x.value)
    elseif x isa Symbol
        return register_root!(I, user_call(getglobal, fr.mod, x))
    elseif x isa Expr
        return eval_expr(I, fr, x)
    end
    return literal(I, x)
end
# An object embedded in the code is storage the program can reach again, like a global. (A
# traced value counts; what the interpreter does not look into does not.)
literal(I::Interp, @nospecialize(v)) = holds_storage(v) ? register_root!(I, v) : v
function holds_storage(@nospecialize(v))
    return any_part(x -> !opaque(x) && (has_identity(x) || x isa Traced), v)
end

function new_struct(@nospecialize(T), vals::Vector{Any})
    return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, vals, length(vals))
end

function eval_expr(I::Interp, fr::Frame, ex::Expr)
    head = ex.head
    if head === :call
        f = lookup(I, fr, ex.args[1])
        n = length(ex.args)
        argv = Vector{Any}(undef, n - 1)
        for i in 2:n
            argv[i - 1] = lookup(I, fr, ex.args[i])
        end
        return do_call(I, f, argv, true)
    elseif head === :new
        T = lookup(I, fr, ex.args[1])
        n = length(ex.args)
        vals = Vector{Any}(undef, n - 1)
        for i in 2:n
            vals[i - 1] = lookup(I, fr, ex.args[i])
        end
        return user_call(new_struct, T, vals)
    elseif head === :splatnew
        T = lookup(I, fr, ex.args[1])
        tup = lookup(I, fr, ex.args[2])
        return user_call(
            (T, tup) -> ccall(:jl_new_structt, Any, (Any, Any), T, tup), T, tup
        )
    elseif head === :static_parameter
        v = fr.sparams[ex.args[1]::Int]
        v isa TypeVar && user_throw(UndefVarError(v.name))
        return v
    elseif head === :boundscheck
        return true
    elseif head === :isdefined
        a = ex.args[1]
        if a isa Core.SlotNumber
            v = fr.slots[a.id]
            v === CONDUNDEF && throw(Unsupported("`@isdefined` of $(local_name(fr, a.id)), \
                which is assigned on only some paths through traced control flow"))
            return v !== UNDEF
        elseif a isa GlobalRef
            return isdefined(a.mod, a.name)
        elseif a isa Symbol
            return isdefined(fr.mod, a)
        elseif a isa Expr && a.head === :static_parameter
            return !(fr.sparams[a.args[1]::Int] isa TypeVar)
        end
        throw(Unsupported("isdefined on $(describe(a))"))
    elseif head === :copyast
        return copy(lookup(I, fr, ex.args[1]))
    elseif head === :throw_undef_if_not
        lookup(I, fr, ex.args[2])::Bool || user_throw(UndefVarError(ex.args[1]::Symbol))
        return nothing
    elseif head === :(=)
        internal("an assignment nested in an expression (lowered code has none)")
    elseif head in (:the_exception, :pop_exception)
        internal("the handler of a `try` runs")
    end
    return nothing   # metadata
end

# (An error inside a `try` would run its handler, a `catch` or a `finally`: rejected. One of a
# `try` entered outside the arm or body being run leaves the arm first, `nested_run!`.)
function run!(I::Interp, fr::Frame, stop::Int, guard)
    try
        return run_inner!(I, fr, stop, guard)
    catch e
        (e isa UserThrow && !isempty(fr.handlers) && fr.handlers[end][2] == I.depth) &&
            throw(Unsupported("an error reaches the `catch` or `finally` of a `try` in \
                `$(fr.meth.name)`, which is not interpreted: $(describe(e.exc, 300))"))
        rethrow()
    end
end

# `run!` for an arm or a loop body. `I.depth` is lowered on normal exit only: an exception
# keeps the depth it was thrown at until the attempt is rolled back.
# An exception of the program that leaves an arm or a body is raised in Julia only for the inputs that take that path, which the trace cannot
# tell: rejected.
function nested_run!(I::Interp, fr::Frame, stop::Int, guard)
    I.depth += 1
    r = on_traced_path(() -> run!(I, fr, stop, guard), fr)
    I.depth -= 1
    return r
end
# Runs `f()`, part of a path of traced control flow: the arm or body itself, or what hands it to
# where it goes (the test of a traced `while` for the next iteration).
function on_traced_path(f, fr::Frame)
    try
        return f()
    catch e
        e isa UserThrow &&
            throw(Unsupported("`$(fr.meth.name)` raises an exception on a path \
of traced control flow, which Julia raises only for the inputs that take it \
($(describe(e.exc)))"))
        rethrow()
    end
end

# Runs `fr` from `fr.pc`. Returns `nothing` when `fr.pc == stop`, `Some(value)` on return.
function run_inner!(I::Interp, fr::Frame, stop::Int, guard)
    code = fr.code
    idle = 0        # statements since one that does anything (an expression)
    while true
        pc = fr.pc
        pc == stop && return nothing
        if guard !== nothing && !(pc in guard)
            return Exit(pc)
        end
        stmt = code[pc]
        # (more statements than the method has, none of them doing anything: a cycle of jumps
        # and values, which never ends; in Julia too, where this path is taken)
        if stmt isa Expr
            (idle = 0)
        else
            (idle += 1) > length(code) && throw(Unsupported("a cycle \
of jumps that never ends (`@goto`) in `$(fr.meth.name)`"))
        end
        if stmt isa Core.GotoNode
            fr.pc = stmt.label
            continue
        elseif stmt isa Core.GotoIfNot
            c = lookup(I, fr, stmt.cond)
            if c isa Bool
                fr.pc = c ? pc + 1 : stmt.dest
            elseif c isa TracedRNumber{Bool}
                r = fork!(I, fr, c, pc, stmt.dest, stop, guard)
                r === nothing || return r
            else
                user_throw(TypeError(:if, "", Bool, c))
            end
            continue
        elseif stmt isa Core.ReturnNode
            isdefined(stmt, :val) || internal("reached unreachable in $(describe(fr.meth))")
            stop == 0 ||
                stop == length(code) + 1 ||
                internal("return before reaching join $(stop) in $(describe(fr.meth))")
            return Some{Any}(lookup(I, fr, stmt.val))
        elseif stmt isa Core.EnterNode
            push!(fr.handlers, (stmt.catch_dest, I.depth))
        elseif stmt isa Core.NewvarNode
            fr.slots[stmt.slot.id] = UNDEF
        elseif stmt isa Expr
            head = stmt.head
            if head === :(=)
                lhs = stmt.args[1]
                rhs = stmt.args[2]
                if lhs isa Core.SlotNumber &&
                    rhs isa Expr &&
                    rhs.head === :call &&
                    length(rhs.args) == 2
                    # (`slot = iterate(r)`: the start of a `for` loop, which may be one loop)
                    f = lookup(I, fr, rhs.args[1])
                    r = lookup(I, fr, rhs.args[2])
                    done = if f === Base.iterate
                        for_entry!(I, fr, pc, lhs.id, r, stop, guard)
                    else
                        nothing
                    end
                    if done !== nothing
                        rr = something(done)
                        rr === nothing || return rr
                        continue
                    end
                    v = do_call(I, f, anys(r), true)
                else
                    v = lookup(I, fr, rhs)
                end
                if lhs isa Core.SlotNumber
                    fr.slots[lhs.id] = v
                elseif lhs isa GlobalRef
                    direct_call(I, Core.setglobal!, anys(lhs.mod, lhs.name, v))
                else
                    throw(Unsupported("assignment to $(describe(lhs))"))
                end
                fr.ssa[pc] = v
            elseif head === :leave
                for a in stmt.args
                    a === nothing && continue
                    isempty(fr.handlers) || pop!(fr.handlers)
                end
            else
                fr.ssa[pc] = eval_expr(I, fr, stmt)
            end
        else
            fr.ssa[pc] = lookup(I, fr, stmt)
        end
        fr.pc = pc + 1
    end
end
