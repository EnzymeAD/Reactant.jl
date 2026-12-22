# ---------------------------------------------------------------------------------------------
# Compiled code given the program's functions: the adapter, what must be seen, storage
# ---------------------------------------------------------------------------------------------

# Compiled code given the program's module inside traced control flow (as an argument, in what
# it is given: a tuple, a holder, a closure; or named by the type of one, `Val{M}`; by any
# route, `invoke` too) may write its globals, which the interpreter records when the program
# first reads them (`register_root!`): as they are then, which would be what that path wrote.
# Past the search's bound, rejected too. (A read or an assignment of a name of a module is the
# interpreter's own, `direct_call`.) Compiled code that writes a global of the program through a
# reference it took itself, outside the trace, before the program first reads the global inside
# traced control flow, is a stated boundary: nothing it is given tells.
function given_module(I::Interp, @nospecialize(f), args::Vector{Any})
    speculative(I) || return nothing
    found = program_module_given(I, f, args)
    found === false && return nothing
    throw(
        Unsupported("`$(describe(callee(f, args)))` is given $(found === nothing ?
      "what was not looked into whole" : "a module of the program") inside traced control \
      flow, and may write globals the interpreter has not recorded")
    )
end
# Is a module of the program among what a call is given (`nothing`: past the search's bound)?
function program_module_given(I::Interp, @nospecialize(f), args::Vector{Any})
    return reaches(
        (x, _) -> program_module(I, x),
        f,
        args;
        enter=(x, _) -> may_reach_module(typeof(x)),
        bits=may_reach_module,
        elements=may_reach_module,
        budget=SEARCH_BUDGET,
        past=nothing,
    )
end
# (a module, or one named by a type given as a value, or by the type of a value)
function program_module(I::Interp, @nospecialize(x))
    return if x isa Module
        of_program(I, x)
    else
        any(m -> of_program(I, m), modules_named(x isa Type ? x : typeof(x)))
    end
end
# May a value of type `T` reach a module, in its places or those of the objects they hold, or
# in the types of those?
const MAY_REACH_MODULE = IdDict{Any,Bool}()
function may_reach_module(@nospecialize(T))
    memo_by_type(MAY_REACH_MODULE, T, true) do
        !(T isa DataType && isconcretetype(T)) ||
            T <: Module ||
            T === Core.SimpleVector ||
            !isempty(modules_named(T)) ||
            (
                if T <: GenericMemory
                    may_reach_module(tparams(T)[2])
                else
                    fields_may(may_reach_module, T)
                end
            )
    end
end
# The modules a type names among its parameters, at any depth: in a union, a type variable's
# bounds, a vararg, and a value parameter (its fields, read by builtins, and its type).
const MODULES_NAMED = IdDict{Any,Vector{Module}}()
modules_named(@nospecialize(T)) = get!(() -> modules_named!(Module[], T), MODULES_NAMED, T)
function modules_named!(out::Vector{Module}, @nospecialize(p))
    if p isa Module
        any(m -> m === p, out) || push!(out, p)
    elseif p isa Union
        modules_named!(out, getfield(p, :a))
        modules_named!(out, getfield(p, :b))
    elseif p isa UnionAll
        modules_named!(out, getfield(p, :var))
        modules_named!(out, getfield(p, :body))
    elseif p isa TypeVar
        modules_named!(out, getfield(p, :lb))
        modules_named!(out, getfield(p, :ub))
    elseif p isa DataType
        for q in tparams(p)
            modules_named!(out, q)
        end
    elseif p isa Core.TypeofVararg
        isdefined(p, :T) && modules_named!(out, getfield(p, :T))
        isdefined(p, :N) && modules_named!(out, getfield(p, :N))
    elseif isbits(p) || p isa Tuple
        # (a tuple of symbols and plain values is a value parameter too)
        modules_named!(out, typeof(p))
        for i in 1:nfields(p)
            modules_named!(out, getfield(p, i))
        end
    end
    return out
end

# A method that runs as compiled code: another package's (`:leaf`, Reactant's overlays among
# them), the program's that cannot be interpreted (`:leaf_mine`), or Base's that `run_selected`
# left to compiled code (`:baseleaf`: given nothing the interpreter must see, `must_see`).
function leaf_call(I::Interp, @nospecialize(f), args::Vector{Any}, kind::Symbol)
    ft = Core.Typeof(f)
    if kind === :baseleaf
        # (plain data only, named functions included: nothing traced is reachable, so compiled
        # code that inspects a function it is given sees the function)
        # (given the program's module inside traced control flow, `given_module` decides)
        if all(isplain, args) &&
            (isplain(f) || issingletontype(ft)) &&
            !(speculative(I) && program_module_given(I, f, args) !== false)
            I.nnative += 1
            r = handed!(I, user_call(f, args...))     # (as `compiled_call` does)
            return check_compiled_result(callee(f, args), r)
        end
        return leaf_run(I, f, args, ft)
    end
    # What it is given that the interpreter must see goes through an adapter, which calls back
    # into the interpreter (another package's method traces what it is given its own way, so
    # its code is not interpreted in its place). A function of the program counts where it is
    # given as a function (`given_as_function`); inside a container it is data to the method,
    # and goes as it is, which compiled code then calls without the interpreter
    # (a stated limitation). One adapter per compiled call: what compiled code hands one callback is
    # translated for that callback's function only; a function of the program given with a
    # comparison may be what is compared (`adapted_function`).
    cb = adapted_function(I, f, args)
    cb === nothing && return leaf_run(I, f, args, ft)
    # (never for a method of the program: `run_selected` rejected it inside traced control flow
    # and where it is given what depends on the trace, and elsewhere nothing it is given is
    # what the interpreter must see)
    kind === :leaf_mine &&
        internal("a method of the program that cannot be interpreted is given \
$(describe(cb)), which the interpreter must see")
    # The function goes through the adapter in every place of this call that holds it, and is
    # taken out again of whatever the call returns or throws (`without_adapter`). Where the call cannot take the adapter (a mutable object already
    # holds the function; another method is selected), a function of the program goes as it
    # is, which compiled code then calls without the interpreter, except
    # inside traced control flow, where it is rejected, as is a checked function.
    w = adapter_for(cb)
    f2, args2 = swap_value(f, cb, w), Any[swap_value(a, cb, w) for a in args]
    # (what the call was given: the callable too, as a mutable one may store what it is given)
    ac = AdaptedCall(
        w, anys(f2, args2...), Any[], IdMap{Nothing}(), length(I.pending), I.callback_throws
    )
    held = storage_before(cb, ac, f, args)
    held === nothing && throw(
        Unsupported(
            "`$(describe(callee(f, args)))` is given $(describe(cb)), and whether \
mutable storage it is given already holds it was not looked into whole"
        ),
    )
    if held || !same_method(f, args, f2, args2)
        program_callable(I, cb) ||
            throw(Unsupported("`$(describe(callee(f, args)))` is given \
$(describe(cb)), which the interpreter must see (a comparison of values compared as \
represented, an identity, a reflection, a binding writer inside traced control flow), \
and cannot take the adapter in its place"))
        speculative(I) && throw(
            Unsupported(
                "`$(describe(callee(f, args)))` is given $(describe(cb)), a function \
of the program, inside traced control flow, and cannot take the adapter in its place"
            ),
        )
        return leaf_run(I, f, args, ft)
    end
    # What the adapter may be stored in that the program can reach (`storage_roots`): what the
    # call was given, and the storage the program can reach that compiled code was given or
    # handed and that could hold it (`ac.holders`: found before the call, which the call may
    # detach while the program still holds it, and at each exchange with a callback). The
    # callbacks check it (`adapter_call`), and so does the call's end.
    push!(I.adapters, ac)
    try
        r = leaf_run(I, f2, args2, Core.Typeof(f2))
        return without_adapter(r, w, callee(f, args), storage_roots(ac))
    catch e
        e isa UserThrow || rethrow()
        # (compiled code given the adapter failed with no exception of the program passing
        # through it: the adapter changed what the compiled code saw (it hides the type the
        # function returns), not a program error)
        I.callback_throws == ac.throws &&
            throw(Unsupported("`$(describe(callee(f, args)))`, given the \
program's function through the interpreter's adapter, raised an error no callback of \
the program raised, which Julia may not raise: $(describe(e.exc))"))
        throw(
            UserThrow(
                without_adapter(e.exc, w, callee(f, args), storage_roots(ac)), e.traced
            ),
        )
    finally
        resize!(I.pending, ac.npending)
        pop!(I.adapters)
    end
end
# What compiled code given this call may call that the interpreter must see (`callables_in`,
# anywhere in what the call is given, Base's values and storage looked into):
# - Base's comparisons, identities (`hash`, `objectid`), reflections (`nfields`) and fixed key
#   lookups, where what they may compare or reflect on may be compared as represented
#   (`checked_compares_represented`: plain data too, `(Tag{typeof(c)}(),)`; inside a `Ref` or
#   an array; through globals the program reached);
# - callables of the program, where anything the call can reach depends on the trace (globals
#   the program reached count: the function may read them); then the comparisons found as
#   well, as the function may be what they compare;
# - inside traced control flow, binding writers, callables of the program and what was not
#   looked into (`UNSEEN`), whatever the call depends on: run by compiled code, they may assign
#   a global binding or write storage of a global the snapshots do not hold yet.
# `UNSEEN` (past a search's budget) may be either. The call itself is not among what it is
# given where it is a comparison, an identity, a reflection or a binding writer: its own rules
# decide (`interpreted_base`, `identity_of_representation`, `direct_call`).
function call_roots(@nospecialize(f), args::Vector{Any})
    return (checked_function(f) || writes_binding(f)) ? args : anys(f, args...)
end
# For Base's method, a builtin that calls what it is given, and an invoked method: does compiled
# code given the call need the interpreter to see what it calls (Base's method is then
# interpreted; the others are rejected)? Past a search's bound, yes.
function must_see(I::Interp, @nospecialize(f), args::Vector{Any})
    (; found, unseen, progs, checked) = callables_given(I, f, args)
    isempty(found) && return false
    p = unseen || !isempty(progs)
    (speculative(I) && (p || any(writes_binding, found))) && return true
    (p && call_depends_on_trace(f, args)) && return true
    return !isempty(checked) && checked_compares_represented(f, args, checked)
end
# What compiled code given the call may call (`callables_in`), sorted: whether a search ran past
# its bound (`unseen`), the program's callables, and the rest, whose calls the interpreter checks.
function callables_given(I::Interp, @nospecialize(f), args::Vector{Any})
    found = callables_in(I, call_roots(f, args))
    unseen, progs, checked = false, Any[], Any[]
    for g in found
        g === UNSEEN ? (unseen = true) : push!(program_callable(I, g) ? progs : checked, g)
    end
    return (; found, unseen, progs, checked)
end
# For another package's method: which function it is given goes through the adapter (`nothing`:
# the call runs as it is)? A function of the program counts where it is given as a function
# (`given_as_function`). One adapter per call; a function of the program given with a checked
# function may be what it checks. Where none can stand in, or a search ran out (the adapter
# where nothing depends on the trace changes what compiled code infers), rejected.
function adapted_function(I::Interp, @nospecialize(f), args::Vector{Any})
    (; found, unseen, progs, checked) = callables_given(I, f, args)
    isempty(found) && return nothing
    filter!(g -> given_as_function(g, f, args), progs)
    refuse(why) = throw(Unsupported("`$(describe(callee(f, args)))` is given $why"))
    (speculative(I) && unseen) &&
        refuse("what was not looked into whole, inside traced control flow")
    need = Any[]
    if unseen || !isempty(progs)
        dep = call_depends_on_trace(f, args; past=nothing)
        dep === nothing &&
            refuse("a function of the program, and whether the call depends on the \
trace was not looked into whole")
        unseen && dep && refuse("what was not looked into whole, and depends on the trace")
        (speculative(I) && !dep && !isempty(progs)) &&
            refuse("$(describe(progs[1])), a function \
of the program, inside traced control flow, where nothing it is given depends on the \
trace (run as it is, the function may write what the snapshots do not hold; through \
the adapter, compiled code may infer differently)")
        dep && append!(need, checked, progs)
    end
    if isempty(need) && !isempty(checked)
        if any(writes_binding, checked)
            append!(need, checked)
        else
            cmp = checked_compares_represented(f, args, checked; past=nothing)
            cmp === nothing &&
                refuse("a function the interpreter must see where what it compares \
 is compared as represented, and that was not looked into whole")
            cmp && append!(need, checked)
        end
    end
    isempty(need) && return nothing
    length(need) > 1 &&
        refuse("more than one function whose calls the interpreter must see: \
$(join(String[describe(g) for g in need], ", "))")
    return need[1]
end
# A function that assigns a global binding (`setglobal!`, a module's `setproperty!`): inside
# traced control flow (where `callables_in` looks for it), what compiled code given it would do
# without the interpreter, which rejects it there (`direct_call`): the snapshots of the arms do
# not hold bindings.
function writes_binding(@nospecialize(x))
    return (t = get(TRAITS, x, nothing); t !== nothing && t.glob) ||
           haskey(NOT_INTERPRETED, x)
end
# Is `g` given to a call as a function: an argument or a keyword, or held by Base's wrappers and
# lazy values (`Fix1`, `∘`, a generator, a broadcast's function) given so? Not one inside a
# tuple, a named tuple, a pair or storage: another package's method takes that as data (a kernel
# launch given a named tuple of the program's functions). A callable that is not a `Function` (a
# callable struct) is mostly data (a field, a model): it counts as the first argument and as a
# keyword only. (A keyword call's named tuple is lowering's, not the program's: its values are
# the method's arguments.) Past the budget, yes.
function given_as_function(@nospecialize(g), @nospecialize(f), args::Vector{Any})
    kw = f === Core.kwcall && length(args) >= 2 && args[1] isa NamedTuple
    pos = kw ? args[3:end] : args
    roots = g isa Function ? copy(pos) : (isempty(pos) ? Any[] : anys(pos[1]))
    if kw       # (by the builtins: no method of the program's runs)
        nt = args[1]
        for i in 1:nfields(nt)
            push!(roots, getfield(nt, i))
        end
    end
    # (`base_holder` enters no storage)
    return reaches(
        (x, _) -> x === g,
        nothing,
        roots;
        budget=PRECALL_BUDGET,
        bits=may_call,
        enter=(x, _) -> base_holder(x),
    )
end
# Does anything the call can reach depend on the trace, globals the program reached included?
# (Past the search's bound: `past`.)
function call_depends_on_trace(
    @nospecialize(f), args::Vector{Any}; past::Union{Bool,Nothing}=true
)
    d = depends_on_trace(f, args; past)
    d === true && return true
    g = globals_traced(; past)
    g === true && return true
    return (d === nothing || g === nothing) ? past : false
end
# May a checked function (`checked`) given to a call compare what is compared as represented: what
# the call is given holds such a value (`held_compared_as_represented`), or globals the program
# reached do; or, for an identity comparison (`===`, `!==`), an identity (`hash`, `objectid`) or
# a reflection (`nfields`, `isdefined`), a traced value is given itself, which compiled code
# takes as its representation (`c === 2` is `false`, `nfields(c)` its fields), where a traced
# number is compared by value, and reflecting on it is rejected?
# (Past a search's bound: `past`.)
function checked_compares_represented(
    @nospecialize(f),
    args::Vector{Any},
    checked::Vector{Any};
    past::Union{Bool,Nothing}=true,
)
    (
        any(
            g -> g === (===) || g === (!==) || is_identity(g) || is_reflection(g), checked
        ) && any(a -> a isa Traced || value_wrapper(a), args)
    ) && return true
    unknown = false
    for v in anys(f, args...)
        h = held_compared_as_represented(v; past)
        h === true && return true
        h === nothing && (unknown = true)
    end
    g = globals_traced(; past)
    g === true && return true
    return (unknown || g === nothing) ? past : false
end
function unique_by_identity(xs::Vector{Any})
    return (out = Any[];
    for x in xs
        any(y -> y === x, out) || push!(out, x)
    end;
    out)
end
# A builtin that calls a function it is given itself (`finalizer`), which no
# adapter stands in for: rejected where it is given what the interpreter must see (entry
# points 3 and 5).
function check_calling(I::Interp, @nospecialize(f), args::Vector{Any})
    return !must_see(I, f, args) || throw(
        Unsupported(
            "`$(describe(f))` calls a function it is given (a comparison of values whose \
comparison depends on the trace's representation, a function of the program, or, inside \
traced control flow, a binding writer or what was not looked into whole) without the \
interpreter"
        ),
    )
end

# What compiled code given the adapter returned or threw (`r`), with the program's function in
# the adapter's place where values without identity hold it. Storage that holds the adapter, of
# `r` or that the program can reach (`args`, `storage_roots`): rejected.
function without_adapter(
    @nospecialize(r), w::Adapter, @nospecialize(leaf), args::Vector{Any}
)
    adapter_kept(w, r, args) &&
        throw(Unsupported("`$(describe(leaf))` stored the function it \
was given, which the interpreter passes as an adapter"))
    return swap_value(r, w, w.f)
end
# Does storage reachable from `r` or `args` hold the adapter `w`, or is it of a type made with
# the adapter's type (an array of it or of arrays of it, empty or not, cannot hold the
# function)?
function adapter_kept(
    w::Adapter, @nospecialize(r), args::Vector{Any}; past::Union{Bool,Nothing}=true
)
    let C = typeof(w), may = T -> value_may_hold(T, C)
        reaches(
            (x, inside) ->
                (x === w && inside) || (has_identity(x) && type_mentions(typeof(x), C)),
            r,
            args;
            next=through_identity,
            bits=may,
            elements=E -> !holds_none(may, E),
            budget=SEARCH_BUDGET,
            past,
        )
    end
end
# (the adapter's type reaches the type of storage only as a parameter: the program cannot name it)
function type_mentions(@nospecialize(T), @nospecialize(C))
    return type_any(S -> S === C, IdDict{Any,Bool}(), T)
end

function same_method(
    @nospecialize(f), args::Vector{Any}, @nospecialize(f2), args2::Vector{Any}
)
    m = selected_method(f, args)
    return m !== nothing && m === selected_method(f2, args2)
end
# The method a call selects (or a signature names); `nothing` where none or several.
function selected_method(@nospecialize(f), args::Vector{Any})
    r = Base._which(Tuple{Core.Typeof(f),Any[Core.Typeof(x) for x in args]...}; raise=false)
    return r === nothing ? nothing : r.method
end

# Does a mutable object reachable from the call hold `cb`? (A bounded search: past the bound
# `nothing`, not known. An array of plain data can hold the adapter of a function that is plain
# data; one whose element type cannot hold it is not looked into.) The mutable objects it reaches
# that could hold the adapter are recorded as `ac`'s holders.
function storage_before(
    @nospecialize(cb), ac::AdaptedCall, @nospecialize(f), args::Vector{Any}
)
    may = T -> value_may_hold(T, typeof(cb))
    function hit(@nospecialize(x), inside::Bool)
        return (x === cb && inside) || (add_holder!(ac, x); false)
    end
    return reaches(
        hit,
        f,
        args;
        next=through_identity,
        bits=may,
        elements=E -> !holds_none(may, E),
        budget=SEARCH_BUDGET,
        past=nothing,
    )
end
# Record what a callback exchanged with the compiled call running (`roots`: what it was given
# and handed back, or threw), and what it may have put into storage already recorded or given:
# the mutable objects reachable now that could hold the adapter. Past the bound, rejected.
function register_holders!(ac::AdaptedCall, roots::Vector{Any})
    hit(@nospecialize(x), _) = (add_holder!(ac, x); false)
    done = reaches(
        hit,
        nothing,
        anys(ac.given..., ac.holders..., roots...);
        elements=E -> !holds_none(never, E),
        budget=SEARCH_BUDGET,
        past=nothing,
    )
    done === nothing &&
        throw(Unsupported("what the program's function exchanged with compiled \
code given its adapter was not looked into whole"))
    return nothing
end
# The holders: mutable objects that could hold the adapter (not a traced value, nor what the
# interpreter does not look into), the memory of an array among them as `reaches` passes it
# (the program may keep a reference into it, past the array's range or after the array has
# taken other memory).
function add_holder!(ac::AdaptedCall, @nospecialize(x))
    (x isa Traced || opaque(x)) && return nothing
    (has_identity(x) && could_hold(x, typeof(ac.w)) && !haskey(ac.seen, x)) ||
        return nothing
    ac.seen[x] = nothing
    push!(ac.holders, x)
    return nothing
end
# What compiled code given `ac`'s adapter may have stored it in that the program can reach: what
# the call was given, and the holders.
storage_roots(ac::AdaptedCall) = anys(ac.given..., ac.holders...)
# Can mutable `x` be given, in one of its places, a value that holds a value of type `W`
# (`W` itself, `(W,)`, a holder of it)? Not where the place's type is plain data that cannot
# hold one, a string or a symbol; not a constant field.
function could_hold(@nospecialize(x), @nospecialize(W))
    may = T -> value_may_hold(T, W)
    x isa ArrayLike && return !holds_none(may, storage_eltype(x))
    T = typeof(x)
    Fs = tfieldtypes(T)
    return any(i -> !tisconst(T, i) && !holds_none(may, Fs[i]), 1:length(Fs))
end
function leaf_run(I::Interp, @nospecialize(f), args::Vector{Any}, @nospecialize(ft))
    if !Reactant.should_rewrite_call(ft)
        I.nnative += 1
        return compiled_call(I, f, args)
    end
    I.nleaf += 1
    return compiled_call(I, f, args, Reactant.call_with_reactant)
end
