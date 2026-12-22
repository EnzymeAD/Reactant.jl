# ---------------------------------------------------------------------------------------------
# Dispatch: primitives, calls, selection
# ---------------------------------------------------------------------------------------------

# Reactant's explicit control flow. `@trace` expands to "when compiling (`within_compile()`) with
# traced values, the primitive; otherwise the statement as written". Interpreted code takes the
# statement as written, which the interpreter traces itself: for it the answer is "no",
# whichever way Reactant would run the query. (Measured on Reactant's control-flow tests: the
# primitives' way of passing state, with placeholders for variables one branch does not define,
# is rejected far more often than the plain statements are.)
# A primitive that interpreted code calls itself is not emulated: its contract (state passed in
# `Ref`s and written back, the shape of its result) is Reactant's, not the program's.
# Decided on the method that was selected (whenever and in whichever table it was defined): a
# method of Reactant's own for one of the primitives, called as it is or with keywords.
const PRIMITIVES = let RC = Reactant.ReactantCore
    anys(RC.traced_if, RC.traced_call, RC.traced_while)
end
function refuse_primitive(m, @nospecialize(f), args::Vector{Any})
    (m isa Method && of_reactant(m.module)) || return nothing
    g = callee(f, args)
    any(p -> p === g, PRIMITIVES) &&
        throw(Unsupported("`$(describe(g))` called directly in \
interpreted code; write the control flow itself (or use `@trace`)"))
    return nothing
end
meaning_selected!((I, a, _) -> false, Tuple{typeof(Reactant.ReactantCore.within_compile)})

# The interpreter's own meaning of `f`, if it has one for these arguments (else `PASS`).
function intercept(I::Interp, @nospecialize(f), args::Vector{Any})
    h = get(INTERCEPTS, f, nothing)
    return h === nothing ? PASS : h(I, args)
end

# (`direct`: a statement of the top frame calls `f` with exactly its operands, `args`)
# (the function a keyword call calls)
function callee(@nospecialize(f), args::Vector{Any})
    return (f === Core.kwcall && length(args) >= 2) ? args[2] : f
end
function do_call(I::Interp, @nospecialize(f), args::Vector{Any}, direct::Bool=false)
    # The program never holds an adapter: one it reached is compiled code's, kept where the
    # interpreter did not put the function back (storage compiled code reaches by its own
    # means). Whatever the program does with a value it does by a call (dispatch, `isa`, `===`,
    # `typeof`, a field), so it is met here; one inside a value it compares, at `egal`.
    (f isa Adapter || any(a -> a isa Adapter, args)) &&
        throw(Unsupported("the program reached \
the interpreter's adapter of a function, which compiled code kept"))
    if f isa Core.Builtin
        check_memory_layout(f, args)
        r = intercept(I, f, args)
        return r === PASS ? direct_call(I, f, args) : r
    end
    tt = call_sig(f, args)
    return run_selected(I, select(I, tt), tt, f, args, nothing, direct)
end
function call_sig(@nospecialize(f), args::Vector{Any})
    return Tuple{Core.Typeof(f),Any[Core.Typeof(a) for a in args]...}
end
# What a signature selects (an `Entry`), resolved once per signature.
function select(I::Interp, @nospecialize(tt))
    entry = get(I.dispatch, tt, nothing)
    if entry === nothing
        entry = resolve(I, tt)
        I.dispatch[tt] = entry
    end
    return entry
end

# Executes the method that was selected: by the arguments (`sig === nothing`) or by the
# signature of an `invoke`. Everything that depends on which method it is happens here, so a
# call and an `invoke` of the same method cannot be treated differently.
function run_selected(
    I::Interp,
    entry::Entry,
    @nospecialize(tt),
    @nospecialize(f),
    args::Vector{Any},
    @nospecialize(sig),
    direct::Bool=false,
)
    (kind, m, sparams) = (entry.kind, entry.method, entry.sparams)
    replaced = base_in_place_of_overlay(I, entry, f, args, sig)
    replaced && ((kind, m, sparams) = (:baseleaf, entry.base.method, entry.base.sparams))
    check_effects(I, f, args, m, kind !== :interp)
    h = get(METHOD_MEANING, m, nothing)
    if h !== nothing
        r = h(I, args, sig)
        r === PASS || return r
    end
    if kind === :baseleaf
        # What Julia defines by a value's identity or hash, and a lookup by key, are rejected
        # where they depend on the representation, however the call would run: interpreted,
        # either reaches the hash of a traced number, which is Reactant's.
        identity_of_representation(f, args) &&
            throw(Unsupported("`$(describe(callee(f, args)))` of a value \
whose hash or identity depends on the trace's representation"))
        (lookup_roles(f, args) !== nothing && lookup_depends_on_trace(f, args)) &&
            throw(Unsupported(lookup_rejection(callee(f, args))))
        # Base's methods are compiled, except where compiled code would decide on, or call, what
        # the interpreter must see: a comparison of values compared as represented
        # (`interpreted_base`); a call of one of Base's callable values that holds what it calls
        # (`Base.Fix2(isdefined, 1)(c)` is `isdefined(c, 1)`, `(!p)(x)` is `!p(x)`), given what
        # depends on the trace; a call given a comparison or a function of the program, or,
        # inside traced control flow, a binding writer or what was not looked into whole
        # (`must_see`). Julia's code for it is then interpreted: its calls of what it was given
        # or holds are the interpreter's, with their meanings; what it stores is the function
        # itself; what it asks inference is answered by `inferred_return_type`.
        if replaced ||
            interpreted_base(f, args) ||
            (base_wrapper(f) && call_depends_on_trace(f, args)) ||
            must_see(I, f, args)
            get_code(I, m::Method, tt, sparams) === nothing &&
                throw(Unsupported("`$(describe(callee(f, args)))` \
would compare as represented, call what the interpreter must see (a comparison, \
an identity, a reflection, a function of the program, what a wrapper holds), or \
call a function it is given in a place's modification, and its code cannot be \
interpreted"))
            kind = :interp
        end
    end
    # (a compiled Base call given a dict or a set, other than a lookup: looked into whole)
    (
        kind === :baseleaf &&
        lookup_roles(f, args) === nothing &&
        any(base_collection, args) &&
        lookup_depends_on_trace(f, args)
    ) && throw(Unsupported(lookup_rejection(callee(f, args))))
    if kind !== :interp
        # A method of the program that cannot be interpreted would run as compiled code, with
        # that code's meaning of `===` and of conditions: only where nothing it can reach
        # depends on the trace, as for every native run of the program's code; and not inside
        # traced control flow, where it may assign a global binding or write storage the
        # snapshots do not hold. (However it is selected: by a call, or by an `invoke` of
        # another method than a call would select.)
        if kind === :leaf_mine
            speculative(I) &&
                throw(Unsupported("a method of `$(describe(callee(f, args)))` cannot be \
  interpreted (its code has a form AutoCF does not handle), inside traced \
  control flow"))
            call_depends_on_trace(f, args) &&
                throw(Unsupported("a method of `$(describe(callee(f, args)))` \
cannot be interpreted (its code has a form AutoCF does not handle) and is \
given what depends on the trace"))
        end
        if sig !== nothing
            # Compiled code: where the signature selects what a call would, it is that call.
            # Another method can only be entered as an `invoke`, which Reactant does not
            # rewrite: rejected.
            called = select(I, call_sig(f, args))
            if called.method !== m
                throw(
                    Unsupported(
                        "`invoke` of `$(describe(callee(f, args)))` with the signature \
          $(describe(sig)) selects, in code that is not interpreted, another method \
          than a call would"
                    ),
                )
            end
        end
        return leaf_call(I, f, args, kind)
    end
    sig === nothing && return interp_method(I, m::Method, sparams, tt, f, args, direct)
    # the signature selected the method; its static parameters come from the arguments
    # (and so does the code of a generated method). An argument that only matches as the
    # number it stands for counts as that number.
    ats = Any[Core.Typeof(a) for a in args]
    for attempt in 1:2
        at = Tuple{Core.Typeof(f),ats...}
        env = ccall(
            :jl_type_intersection_with_env, Any, (Any, Any), at, (m::Method).sig
        )::Core.SimpleVector
        env[1] === Union{} || return interp_method(I, m, env[2], at, f, args)
        ps = tparams(sig)
        for i in 1:min(length(ats), length(ps))
            (ps[i] isa Type && !(ats[i] <: ps[i])) && (ats[i] = represented_type(ats[i]))
        end
    end
    throw(
        Unsupported(
            "`invoke` of `$(describe(callee(f, args)))` with the signature $(describe(sig)): the arguments do not \
specialise the selected method",
        ),
    )
end
# Reactant's overlay of one of Base's methods runs Base's method where nothing it is given is
# traced (its test, `use_overlayed_version`, of what it is given). That is a property of each
# overlay, checked for those of Base's and Core's methods in Reactant 0.2.315: `mapreduce`,
# `map`, `map!`, `_all`, `_any` run it through `call_with_reactant`; `_stack`, `_unique_dims`,
# `_getindex` and `*` of 3 and 4 arguments call it; `return_type` has one meaning for both.
# Inside traced control flow, given what the interpreter must see (`must_see`: a function of
# the program, a binding writer, what was not looked into whole), which the adapter's route
# rejects there (`adapted_function`), and nothing that depends on the trace, Base's method is
# selected in its place and interpreted: compiled, Reactant's rewriting would select the
# overlay again. `sum(f, xs)`, `map(f, xs)`, `any(f, xs)` of host values in a traced branch.
function base_in_place_of_overlay(
    I::Interp, entry::Entry, @nospecialize(f), args::Vector{Any}, @nospecialize(sig)
)
    return entry.base !== nothing &&
           sig === nothing &&
           speculative(I) &&
           must_see(I, f, args) &&
           call_depends_on_trace(f, args; past=nothing) === false
end
function do_invoke(I::Interp, @nospecialize(f), @nospecialize(T), args::Vector{Any})
    (T isa DataType && T <: Tuple) || (
        if T isa Type && T <: Tuple
            throw(Unsupported("`invoke` with the signature $(describe(T))"))
        else
            return compiled_call(I, Core.invoke, anys(f, T, args...))
        end
    )
    # the arguments must match the signature (a traced number stands for its number)
    ok = try
        Tuple{Any[Core.Typeof(a) for a in args]...} <: T || Tuple{Any[represented_type(Core.Typeof(a)) for a in args]...} <: T
    catch
        false
    end
    ok || return compiled_call(I, Core.invoke, anys(f, T, args...))
    if f isa Core.Builtin
        # (a builtin has no methods: the signature selects nothing)
        return do_call(I, f, args)
    end
    tt = Tuple{Core.Typeof(f),tparams(T)...}
    return run_selected(I, select(I, tt), tt, f, args, T)
end

function interp_method(
    I::Interp,
    m::Method,
    sparams::Core.SimpleVector,
    @nospecialize(tt),
    @nospecialize(f),
    args::Vector{Any},
    direct::Bool=false,
)
    ci = get_code(I, m, tt, sparams)::Core.CodeInfo
    I.ninterp += 1
    nslots = length(ci.slotnames)
    slots = Vector{Any}(undef, nslots)
    fill!(slots, UNDEF)
    nargs = Int(m.nargs)
    slots[1] = f
    if m.isva
        for i in 2:(nargs - 1)
            slots[i] = args[i - 1]
        end
        slots[nargs] = Core.tuple(args[(nargs - 1):end]...)
    else
        length(args) == nargs - 1 ||
            internal("argument count mismatch calling $(describe(m))")
        for i in 2:nargs
            slots[i] = args[i - 1]
        end
    end
    code = ci.code
    fr = Frame(
        m,
        ci,
        code,
        slots,
        Vector{Any}(nothing, length(code)),
        sparams,
        m.module,
        1,
        Tuple{Int,Int}[],
        Set{Int}(),
        !direct,
        I.depth,
    )
    length(I.frames) > MAX_FRAMES && throw(Unsupported("interpreter stack depth exceeded"))
    # (a method called while traced control flow is open that an outer call of the same method
    # opened: both paths of each are traced, so a recursion whose end a traced value decides
    # does not end; one whose end a host value decides ends, below this bound)
    count(g -> g.meth === m && g.depth < I.depth, I.frames) >= RECURSION_UNDER_TRACE &&
        throw(
            Unsupported("`$(m.name)` is called $(RECURSION_UNDER_TRACE) times inside \
      traced control flow opened by calls of itself: a recursion whose depth may depend \
      on a traced value")
        )
    push!(I.frames, fr)
    try
        r = run!(I, fr, 0, nothing)
        isempty(I.frozen) || check_frozen(I)
        return something(r)
    catch e
        classified(e) && rethrow()
        # (the native stack: unwound to the outermost frame before anything is formatted)
        if e isa StackOverflowError
            length(I.frames) > 1 && rethrow()
            throw(
                Unsupported("the interpreter ran out of native stack (recursion too deep)")
            )
        end
        internal("$(describe(e, 300)) (while interpreting `$(m.name)`)")
    finally
        pop!(I.frames)
    end
end
