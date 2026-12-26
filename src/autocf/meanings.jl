# ---------------------------------------------------------------------------------------------
# Intercepted builtins and Base's meanings
# ---------------------------------------------------------------------------------------------

function apply_iterate(I::Interp, args::Vector{Any})
    flat = Any[]
    # the arguments collected so far are held by the program while `iterate` runs
    depth = length(I.pending)
    push!(I.pending, flat)
    try
        for i in 3:length(args)
            a = args[i]
            # (Julia's builtin reads a tuple, a named tuple, a `SimpleVector`, an `Array` and a
            # memory by their elements, whatever the iteration function: no `iterate` runs)
            if a isa Tuple || a isa Core.SimpleVector || a isa NamedTuple
                for k in 1:nplaces(a)
                    push!(flat, place(a, k))
                end
            elseif a isa Array || a isa GenericMemory
                for k in 1:storage_length(a)
                    v = storage_place(a, k)
                    # (an element of a kind the trace does not tell, which Julia may hold
                    # inline and always assigned: Julia may raise no error)
                    v === UNDEF && (
                        if place_in_doubt(storage_eltype(a))
                            throw(
                                Unsupported(
                                    "a splat of an unassigned element of a \
                      $(describe(typeof(a))), whose element type is made from a traced \
                      value's: in Julia it may be assigned"
                                ),
                            )
                        else
                            user_throw(UndefRefError())
                        end
                    )
                    # (read out of a place, as `memoryrefget` reads it: compiled code may have
                    # put it there)
                    push!(flat, handed!(I, v))
                end
            else
                # (the element and the state, by `getfield`: no method of the program runs)
                st = iterated(do_call(I, args[1], anys(a)))
                while st !== nothing
                    push!(flat, getfield(st, 1))
                    st = iterated(do_call(I, args[1], anys(a, getfield(st, 2))))
                end
            end
        end
        # an interpreted callee holds them in its frame; another handler of the interpreter
        # does not
        handled(I, args[2], flat) || resize!(I.pending, depth)
        return do_call(I, args[2], flat)
    finally
        resize!(I.pending, depth)
    end
end
# (a handler is not interpreted, `run!`: only the code after a `finally` block leads here)
const RETHROWS = "`rethrow` where no exception is being handled. A `return` from a traced branch \
    inside `try … finally` leads here: Julia's lowering selects how the `finally` block \
    continues by a flag, which depends on the branch"
call_latest(I::Interp, args::Vector{Any}) = do_call(I, args[1], args[2:end])
INTERCEPTS[Core._apply_iterate] = apply_iterate
function iterated(@nospecialize(st))
    return if (st === nothing || (st isa Tuple && nfields(st) == 2))
        st
    else
        throw(
            Unsupported(
                "`iterate` returned a $(describe(typeof(st))) to a splat, not an element and a state",
            ),
        )
    end
end
INTERCEPTS[Core.invoke] = (I, args) -> do_invoke(I, args[1], args[2], args[3:end])
# (an error the program throws itself is its own, whatever it holds)
INTERCEPTS[Core.throw] = (I, args) -> length(args) == 1 ? user_throw(args[1]) : PASS
# A union whose arms the trace and Julia simplify differently is another type in Julia: its arms
# merge in one and not the other. `Union{Int,typeof(c)}` is `Int` in Julia; `Union{typeof(A),
# typeof([1.0] .* c)}` is one type in the trace, two in Julia (and so is a parameter made from it:
# `Wrap{Union{T,S}}`). So is the type of anything holding it (`typeof((U,))` is `Tuple{Union}`,
# Julia's `Tuple{DataType}`). Such a union is not made: rejected where the program applies `Union`
# or an alias that makes one (`INTERCEPTS[Core.apply_type]`), and where compiled code hands one
# back through value aggregates (`check_compiled_result`).
# May two of these arms merge in one of the trace and Julia and not in the other? Arms the trace
# tells are compared as the Julia types they stand for; one it does not tell (`typeof(A)`) may be
# any type of its kind, and may be another than a type equal to it in the trace.
function arms_may_merge(arms::Vector{Any})
    for i in eachindex(arms), j in 1:(i - 1)
        a, b = arms[i], arms[j]
        (a isa Type && b isa Type) || return true
        ja, jb = type_stood_for(a), type_stood_for(b)
        if ja !== nothing && jb !== nothing
            ((ja <: jb) == (a <: b) && (jb <: ja) == (b <: a)) || return true
        else
            function kind(x, jx)
                return something(
                    jx,
                    x isa DataType ? something(kind_stood_for(x), tname(x).wrapper) : Any,
                )
            end
            (
                typeintersect(a, b) === Union{} &&
                typeintersect(kind(a, ja), kind(b, jb)) === Union{}
            ) || return true
        end
    end
    return false
end
function collapses(@nospecialize(x))
    return x isa Union && type_object_represented(x) && arms_may_merge(tunion_parts(x))
end
# (in a value, through value aggregates; in a type, anywhere in it: `Vector{Union{Int,R}}`)
holds_collapsing(@nospecialize(v)) = any_part(collapsing_inside, v)
function collapsing_inside(@nospecialize(T))
    return T isa Type &&
           type_object_represented(T) &&
           (collapses(T) || any(collapsing_inside, type_parts(T)))
end
# The unions an application makes from types the trace does not tell, as their arms: of `Union`
# itself, and of each union in an alias's body, with the arguments put in (`Either{T,S} =
# Union{Some{T},Some{S}}`). A union of known types is looked at in the result (`collapses`).
function applied_unions(args::Vector{Any})
    head, ps = args[1], args[2:end]
    # (an argument the trace does not tell: a type, or a value of a type it does not tell,
    # `ArrayTag{typeof(A)}()`)
    any(p -> !type_known(p isa Type ? p : typeof(p)), ps) || return Any[]
    flat(t) = tunion_parts(t)
    head === Union && return anys(Any[a for p in ps for a in flat(p)])
    head isa UnionAll || return Any[]
    vars, body = TypeVar[], head
    while body isa UnionAll
        push!(vars, getfield(body, :var))
        body = getfield(body, :body)
    end
    has(t, v) = ccall(:jl_has_typevar, Cint, (Any, Any), t, v) != 0
    # (an arm with the arguments put in: one that is an argument, or mentions none; `nothing`
    # for any other)
    function put_in(@nospecialize(t))
        k = findfirst(v -> v === t, vars)
        k === nothing && return any(v -> has(t, v), vars) ? nothing : t
        return k <= length(ps) ? ps[k] : nothing
    end
    out = Any[]
    function walk(@nospecialize(t))
        t isa TypeVar && return nothing
        if t isa Union && any(v -> has(t, v), vars)
            # (an arm that is a union once the arguments are in: its arms)
            push!(
                out,
                Any[
                    a for u in tunion_parts(t) for
                    a in (r = put_in(u); r === nothing ? anys(missing) : flat(r))
                ],
            )
        end
        return foreach(walk, type_parts(t))
    end
    walk(body)
    # (the variables the application leaves, `V<:Union{T,S}`: their bounds)
    for v in vars[(length(ps) + 1):end]
        walk(getfield(v, :lb))
        walk(getfield(v, :ub))
    end
    return out
end
const COLLAPSING = "a union made from a traced value's type whose arms Julia merges otherwise"
# What compiled code hands back, through value aggregates: not such a union. (What it computes
# from Reactant's types is Reactant's computation, as its dispatch is: a type relation such as
# `typejoin(typeof(c), Float64)`, `Number` where Julia has `Real`.)
function check_compiled_result(@nospecialize(f), @nospecialize(r))
    holds_collapsing(r) &&
        throw(Unsupported("compiled code `$(describe(f))` returned $(COLLAPSING)"))
    return r
end
# (any application: of `Union`, of a type, of an alias `Cross{T} = Union{Pair{T,Int},...}`)
INTERCEPTS[Core.apply_type] = function (I, args)
    r = user_call(Core.apply_type, args...)
    (
        collapsing_inside(r) ||
        any(a -> any(ismissing, a) || arms_may_merge(a), applied_unions(args))
    ) && throw(Unsupported("$(COLLAPSING): $(describe(r)) from $(describe(args))"))
    return r
end
# (and where such a union is looked at, as a second line: since none is made, these hold one only
# where it came another way)
INTERCEPTS[Core.typeof] = function (I, args)
    (length(args) == 1 && holds_collapsing(args[1])) &&
        throw(Unsupported("`typeof` of $(COLLAPSING), \
or of a value holding one"))
    return PASS
end
# Reflection, answered (or rejected) as on what the trace's values and types stand for:
# - On a value wrapper (traced number or enum), which stands for a value of its type, whose
#   structure (fields, which are defined, size, being bits or mutable) is that of any value of
#   the type, and Reactant's here: rejected.
# - On another value holding representations (a traced array too, which may stand for a range):
#   its size and whether it is bits are its representation's (rejected); a place in it (a field,
#   an element) whose type is made from a representation is a reference in the trace, unassigned
#   until written, where Julia's number or range is inline and always assigned (whether it is
#   assigned is answered only where it is). (A traced array's own structure is Reactant's.)
# - On a type made from a representation: answered on the Julia type it stands for, rejected
#   where that is not known (`typeof(A)` stands for some array type).
# (Code written for Reactant's types, a method whose signature names one as in a package's
# extension for Reactant, works on their representation: there reflection is Reactant's.)
# (`sig`: the signature of an `invoke`, whose method is the one run, on what is stood for too)
const VALUE_QUERIES = anys(
    Core.nfields,
    Core.isdefined,
    Core.getfield,
    Core.sizeof,
    Base.sizeof,
    Base.isbits,
    Base.ismutable,
)
const PLACE_QUERIES = anys(Core.isdefined, Base.isassigned, Core.memoryref_isassigned)
const TYPE_QUERIES = anys(
    Core.sizeof,
    Base.sizeof,
    Base.isbitstype,
    Base.ismutabletype,
    Base.isconcretetype,
    Base.isabstracttype,
    Base.isprimitivetype,
    Base.isstructtype,
    Base.issingletontype,
    Base.fieldcount,
    fieldnames,
    fieldtypes,
)
function reflection(I::Interp, g, args::Vector{Any}, @nospecialize(sig = nothing))
    isempty(args) && return PASS
    x = args[1]
    if x isa Type
        (g in TYPE_QUERIES && type_object_represented(x) && !written_for_reactant(I)) ||
            return PASS
        t = type_stood_for(x)
        t === nothing && throw(
            Unsupported(
                "`$(describe(g))` of $(describe(x)), which stands for a Julia type the \
trace does not tell"
            ),
        )
        sig === nothing ||
            throw(Unsupported("`invoke` of `$(describe(g))` on a type made from a \
traced value's"))
        return user_call(g, t, args[2:end]...)
    end
    if value_wrapper(x)
        (g in VALUE_QUERIES && !written_for_reactant(I)) || return PASS
        g === Core.getfield &&
            throw(Unsupported("a field of a traced $(describe(typeof(x)))"))
        throw(
            Unsupported(
                "`$(describe(g))` of a traced $(describe(typeof(x))), whose structure \
  is Reactant's"
            ),
        )
    end
    (x isa Module || x isa TracedRArray || written_for_reactant(I)) && return PASS
    # (a wrapper, a view or another kind reads storage by methods that may be the program's:
    # Base's method is interpreted, `interpreted_base`)
    g === Base.isassigned && !(x isa Storage) && return PASS
    type_object_represented(typeof(x)) || return PASS
    g in (Core.sizeof, Base.sizeof, Base.isbits) && throw(
        Unsupported(
            "`$(describe(g))` of a \
$(describe(typeof(x))), which holds traced values: in Julia it is that of what they stand for",
        ),
    )
    g in PLACE_QUERIES || return PASS
    # (any storage, Base's or a wrapper of it, a view: what it answers, unless it is "not
    # assigned" for a place whose type is made from a representation)
    r = sig === nothing ? user_call(g, args...) : user_call(Core.invoke, g, sig, args...)
    r === false || return r
    # (a place that does not exist is not assigned in Julia either)
    T = typeof(x)
    # (a memory reference: to an element of its memory)
    elT = if g === Core.isdefined
        k = args[2]
        (
            if k isa Symbol
                Base.fieldindex(T, k, false) != 0
            else
                k isa Int && 1 <= k <= tfieldcount(T)
            end
        ) || return r
        fieldtype(T, k)
    else
        place_eltype(x)
    end
    place_in_doubt(elT) && throw(Unsupported("whether a place of a $(describe(T)) is \
        assigned: one that holds plain data in Julia (a number, a range) is always assigned"))
    return r
end
# (Base's method of `isassigned` for a receiver that is not storage the interpreter knows: its
# calls of the program's methods are interpreted)
function wrapper_receiver(@nospecialize(x))
    return !(
        x isa Storage || x isa Traced || x isa Type || x isa Module || value_wrapper(x)
    )
end
of_base(m::Module) = (r = Base.moduleroot(m); r === Base || r === Core)
of_base(m::Method) = of_base(m.module)
# (builtins; every method of Base's of the others, called or `invoke`d: of `sizeof`, one for a
# vector computes the size of its storage, which is that of its representation; of the queries
# on one value or type, the one-argument forms)
const REFLECTIONS = unique_by_identity(
    anys(VALUE_QUERIES..., PLACE_QUERIES..., TYPE_QUERIES...)
)
for g in REFLECTIONS
    if g isa Core.Builtin
        INTERCEPTS[g] = (I, args) -> reflection(I, g, args)
    elseif g === Base.isassigned
        meaning!((I, args, sig) -> reflection(I, g, args, sig), g)
    else
        meaning!(
            (I, args, sig) -> length(args) == 1 ? reflection(I, g, args, sig) : PASS, g
        )
    end
end
# (given as a function to compiled code, `map(nfields, (c,))`, one answers on the representation)
is_reflection(@nospecialize(f)) = any(g -> g === f, REFLECTIONS)
# (a method naming any of Reactant's types: `TracedRNumber`, `RNumber`, a stand-in, an enum)
function written_for_reactant(I::Interp)
    return !isempty(I.frames) &&
           type_any(S -> of_reactant(tname(S).module), SIG_MENTIONS, I.frames[end].meth.sig)
end
const SIG_MENTIONS = IdDict{Any,Bool}()     # (a memo: looked up, never iterated)
isdefined(Core, :_call_latest) && (INTERCEPTS[Core._call_latest] = call_latest)
INTERCEPTS[Core.:(===)] =
    (I, args) -> length(args) == 2 ? egal(I, args[1], args[2]) : user_call(===, args...)
meaning!((I, a, _) -> !egal(I, a[1], a[2]), Base.:(!==))
meaning!(objectid) do I, a, _
    (length(a) == 1 && identity_traced(I, a[1])) && throw(
        Unsupported(
            "`objectid` of a traced number, or of an array that may be the same array as another, \
            depending on traced control flow",
        ),
    )
    return PASS
end
meaning!((_, _, _) -> throw(Unsupported(RETHROWS)), Base.rethrow)
# Core's constructors of types make types from types: run as they are (Reactant's rewriting of a
# call of `UnionAll` fails outside a compiled caller).
for T in (UnionAll, TypeVar)
    meaning!((I, a, _) -> user_call(T, a...), T)
end
# Base methods that are defined by `===` (or by one another): the interpreter's `===` applies.
meaning!((I, a, _) -> egal(I, a[1], a[2]), ==, Tuple{Any,Any})
