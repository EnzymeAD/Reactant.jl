# ---------------------------------------------------------------------------------------------
# What compiled code must not decide alone: comparisons, identities, reflections, lookups
# ---------------------------------------------------------------------------------------------

# Base's methods that are interpreted rather than compiled, because compiled code would decide
# on what it cannot see (`run_selected`; the other kind is a call given what the interpreter
# must see, `must_see`):
# - comparisons (`==`, `!=`, `isequal`, `in`, `∉`, `∋`) of values whose comparison depends on the
#   representation (`compared_as_represented`). Base's `_eq` of tuples tests what `==` of two
#   elements returns with `===`, which a traced comparison never is; a record's `==` is
#   `===`, which compiled code takes as the identity of the traced numbers it holds.
#   Interpreted, the elements are compared by the interpreter's operations, down to `===` and
#   `==` of types, and what is decided on a traced comparison is traced control flow.
#   (With the helpers Base defines them by, and `==(x)`, `isequal(x)` called.)
const COMPARISONS = (
    ==, !=, !==, isequal, in, ∉, ∋, Base._eq, Base._eq_missing, Base._isequal
)
is_comparison(@nospecialize(f)) = any(g -> g === f, COMPARISONS)
# Of Base's comparisons, those applied to values compared as represented are interpreted. So is
# Base's `invokelatest`, its keyword form too: its code decides how it forwards (keywords by
# their `isempty`), and the call it makes, `Core._call_latest`, is the interpreter's. And
# Base's `isassigned` of a wrapper, which reads storage by methods that may be the program's.
function interpreted_base(@nospecialize(f), args::Vector{Any})
    return (is_comparison(f) && any(compared_as_represented, args)) ||
           callee(f, args) === Base.invokelatest ||
           (f === Base.isassigned && !isempty(args) && wrapper_receiver(args[1]))
end
# What compiled code may call that the interpreter must see, held by `roots`: Base's comparisons
# (`===` too), identities (`hash`, `objectid`) and reflections (`nfields`, `isdefined`,
# `fieldcount`), key lookups fixed on a dict or set of Base's
# (`count(Fix1(haskey, d), xs)`), binding writers inside traced control flow (`setglobal!`, a
# module's `setproperty!`), and callables of the program. Each of Base's values and
# objects is looked into (a wrapper, `Fix2`, `∘`, `Splat`; a lazy iterator or broadcast; a
# tuple; an array, a `Ref`, a dict), where its type may hold a function (`may_call`; an array
# of plain data that cannot is not). Past `PRECALL_BUDGET` steps, `UNSEEN` is among them.
const UNSEEN = Symbol("a function not looked into")
function callables_in(I::Interp, roots::Vector{Any})
    out = Any[]
    add!(@nospecialize(g)) = (any(x -> x === g, out) || push!(out, g); false)
    function hit(@nospecialize(x), _)
        checked_function(x) && return add!(x)
        (speculative(I) && writes_binding(x)) && return add!(x)
        (
            x isa Union{Base.Fix1,Base.Fix2} &&
            any(g -> g === getfield(x, :f), KEY_LOOKUPS) &&
            base_collection(getfield(x, :x))
        ) && return add!(getfield(x, :f))
        program_callable(I, x) && return add!(x)
        return false
    end
    reaches(
        hit,
        nothing,
        roots;
        enter=(x, _) -> from_base(x),
        bits=may_call,
        elements=E -> !(E <: Traced) && !holds_none(may_call, E),
        budget=PRECALL_BUDGET,
    ) && add!(UNSEEN)
    return out
end
# A function or callable object of the program's (not a type; not the interpreter's adapter)
function program_callable(I::Interp, @nospecialize(x))
    return !(x isa Core.Builtin || x isa Type || x isa Adapter) &&
           of_program(I, tmodule(typeof(x))) &&
           (x isa Function || callable_type(typeof(x)))
end
function callable_type(@nospecialize(T))
    world_memo(CALLABLE, T) do
        ms = Base._methods_by_ftype(Tuple{T,Vararg{Any}}, -1, Base.get_world_counter())
        ms !== nothing && ms !== false && !isempty(ms)
    end
end
const CALLABLE = IdDict{Any,Tuple{UInt,Bool}}()
# Can plain data of type `T` hold a function, or a value of the program's (which may be callable)?
function may_call(@nospecialize(T))
    get!(MAY_CALL, T) do
        T <: Function || !of_base(tmodule(T)) || any(may_call, tfieldtypes(T))
    end
end
const MAY_CALL = IdDict{Any,Bool}()    # (a memo: looked up, never iterated)
# Functions of Base whose result is the identity of a value (its hash): of a value compared as
# represented, it is the representation's, not one interpreting could give (`objectid`). (The
# `objectid` of an object with identity is that object's; its `hash` may be of its contents.)
const IDENTITIES = (hash, objectid)
is_identity(@nospecialize(f)) = any(g -> g === f, IDENTITIES)
# (what compiled code given it would decide by the representation: `===`, a comparison, an
# identity, a reflection)
function checked_function(@nospecialize(f))
    return f === (===) || is_comparison(f) || is_identity(f) || is_reflection(f)
end
function identity_of_representation(@nospecialize(f), args::Vector{Any})
    return is_identity(f) && any(
        a -> !(f === objectid && has_identity(a)) && compared_as_represented(a), args
    )
end
# Does comparing `v` depend on what compiled code cannot see? A type made from a representation;
# a value without identity whose own type is made from one (`Tag{typeof(c)}()`, `(c, 1)`), or
# that holds, at any depth of such values, a traced number or enum or one of these
# (`Meta(c)`, `Meta(typeof(c))` with a field of type `Any`). A traced value or a value wrapper
# given itself is compared by Reactant's methods, and so is a stand-in, except by a comparison
# compiled code is given to apply (`held`: `===` of a traced range is not the range's).
# Host storage (an array, a memory) is compared by its elements in Base's `==`, `isequal` and
# `in`, and one of Base's dicts or sets by its keys and values: looked into, through its storage
# (its fields, so that no method of the program runs), where the element type is not plain data,
# `Any[Tag{typeof(c)}()]`. A traced array or a stand-in inside another value counts (the value's
# `==` is `===`, and two traced arrays may stand for one range). Another object with identity is
# looked into where Base does not compare it by identity (`by_identity`: a program's `==`, an
# array type of its own) or where it is held (`held`: `Ref{Any}(Tag{typeof(c)}())`, what a
# consumer given a comparison may take out of a value and compare). Each object once; past
# `SEARCH_BUDGET` steps, yes.
function compared_as_represented(@nospecialize(v))
    return !(v isa Traced || value_wrapper(v) || stands_in(v)) &&
           compared_parts(anys(v), false)
end
function held_compared_as_represented(@nospecialize(v); past::Union{Bool,Nothing}=true)
    return (v isa Traced || value_wrapper(v)) ? false : compared_parts(anys(v), true; past)
end
function compared_parts(roots::Vector{Any}, held::Bool; past::Union{Bool,Nothing}=true)
    return reaches(
        compared_hit,
        nothing,
        roots;
        s0=held,
        enter=compared_enter,
        next=compared_next,
        budget=SEARCH_BUDGET,
        past,
    )
end
function compared_hit(@nospecialize(x), held::Bool)
    return if x isa Type
        type_object_represented(x)
    else
        (
            value_wrapper(x) ||
            x isa TracedRArray ||
            stands_in(x) ||
            type_object_represented(typeof(x))
        )
    end
end
function compared_enter(@nospecialize(x), held::Bool)
    return !has_identity(x) ||
           x isa ArrayLike ||
           base_collection(x) ||
           held ||
           !by_identity(typeof(x))
end
# (a program's value compared by its contents may read them through any holder, a mutable cell
# of an array type of its own; Base's arrays, collections and tuples compare their elements)
function compared_next(@nospecialize(x), held::Bool)
    return held || (!from_base(x) && !by_identity(typeof(x)))
end
# Does Base compare and hash a `T` by identity: are `==`, `isequal` and `hash` for it Base's
# fallbacks? (A program's `AbstractArray` compares and hashes by its elements; a program's own
# `==` by whatever it reads.)
function by_identity(@nospecialize(T))
    world_memo(BY_IDENTITY, T) do
        all(
            ((g, F),) ->
                (m = Base._which(Tuple{typeof(g),T,F === Any ? T : F}; raise=false);
                m !== nothing && m.method === Base._which(Tuple{typeof(g),Any,F}).method),
            ((==, Any), (isequal, Any), (hash, UInt)),
        )
    end
end
const BY_IDENTITY = IdDict{Any,Tuple{UInt,Bool}}()
# (a memo of what methods decide, per world: methods may be added between traces)
function world_memo(f, memo::IdDict{Any,Tuple{UInt,Bool}}, @nospecialize(T))
    w = Base.get_world_counter()
    c = get(memo, T, nothing)
    (c !== nothing && c[1] == w) && return c[2]
    r = f()::Bool
    memo[T] = (w, r)
    return r
end
# One of Base's collections that find a key by its hash or its identity (a dict, a set), which
# the trace's representation changes (`hash` of a traced number is that of the box;
# `Tag{typeof(c)}()` is not `Tag{Int}()`). Looked into by its fields only: a view of Base's
# may iterate a collection of the program's.
function base_collection(@nospecialize(v))
    return v isa Union{AbstractDict,AbstractSet} &&
           from_base(v) &&
           !(v isa Base.Pairs && !(getfield(v, :data) isa AbstractDict))
end
# (a view of keyword arguments or of an array's indices, `pairs(v)`, finds no key by its hash)
# Compiled code of Base's given one of these may find keys by their hash or identity, or compare
# keys and values. What an operation compares is known for two kinds of Base's operations:
# - one that only walks the collection (`length`, `iterate`, `keys`) compares nothing;
# - a lookup by key (`get(d, k, default)`, `d[k] = v`), given a `Dict` first, compares the key
#   with the dict's stored keys only: the dict's values, a default and a value to store are
#   returned or stored, never compared, and are not looked into.
# Any other is looked into whole. Each argument is looked into by its fields (no method of it
# runs) for a traced value or one compared as represented. (A traced number given as an argument
# itself is hashed as Reactant hashes it.)
const WALKS = (length, isempty, iterate, keys, values, pairs, sizehint!, empty, copy)
const KEY_LOOKUPS = (get, getindex, haskey, get!, getkey, setindex!, delete!, pop!)
function lookup_rejection(@nospecialize(f))
    return "`$(describe(f))` of a dict or a set, given a value that \
holds a traced value or one whose hash or identity depends on the trace's representation"
end
# (one of Base's callable values that holds what it calls: a function wrapper, a composition)
base_wrapper(@nospecialize(f)) = base_holder(f) && nfields(f) > 0
# (one of Base's values without identity that may hold a function to call: not a type, and not
# a tuple, a named tuple or a pair, which hold data)
function base_holder(@nospecialize(x))
    return from_base(x) && !has_identity(x) && !(x isa Union{Type,Tuple,NamedTuple,Pair})
end
# The roles of a lookup's arguments: the position of the dict (first; second in `get(f, d, k)`
# and `get!(f, d, k)`) and those of the key (every index of `d[k1, k2]` and `d[k1, k2] = v`,
# which Base makes one tuple); `nothing` for another call.
function lookup_roles(@nospecialize(f), args::Vector{Any})
    any(g -> g === f, KEY_LOOKUPS) || return nothing
    n = length(args)
    di = if (n >= 1 && args[1] isa Union{Dict,IdDict})
        1
    elseif (
        (f === get || f === get!) &&
        n == 3 &&
        args[1] isa Base.Callable &&
        args[2] isa Union{Dict,IdDict}
    )
        2
    else
        0
    end
    di == 0 && return nothing
    return (
        di,
        if f === setindex!
            (3:n)
        elseif f === getindex
            (2:n)
        else
            ((di + 1):(di + 1))
        end,
    )
end
function lookup_depends_on_trace(@nospecialize(f), args::Vector{Any})
    any(g -> g === f, WALKS) && return false
    r = lookup_roles(f, args)
    for (k, a) in enumerate(args)
        # (a traced number given as the key itself is hashed as Reactant hashes it; one of
        # several indices is a part of the tuple Base makes the key, as in `d[(k1, k2)]`)
        (a isa Traced || value_wrapper(a)) &&
            !(r !== nothing && k in r[2] && length(r[2]) > 1) &&
            continue
        if r !== nothing && k == r[1]
            # (the key type from the dict's type, the keys from its storage: no method runs)
            (
                type_object_represented(tparams(typeof(a))[1]) ||
                compared_parts(stored_keys(a), false)
            ) && return true
        elseif r === nothing || k in r[2]
            # (a type object given itself, `haskey(d, typeof(c))`, too)
            (a isa Traced || value_wrapper(a) || compared_parts(anys(a), false)) &&
                return true
        end
    end
    return false
end
# Equality of types, as `===` compares them: by the Julia types they stand for.
meaning!((I, a, _) -> compare_types(==, a[1], a[2]), ==, Tuple{Type,Type})
meaning!(
    (I, a, _) -> do_call(I, !, anys(do_call(I, ==, a))),
    !=,
    Tuple{Any,Any},
    Tuple{Type,Type},
)
# What inference says a call returns, asked as a call (`@default_eltype` in an interpreted
# `collect`, which decides the element type of an empty result and the type a result is
# asserted to have): Julia's own inference, where the types asked about are the program's.
# Where they are made from the trace's (a closure that holds a traced number), inference is
# asked about Reactant's types, where a traced branch infers as `Union{}` and `typeof(c) === Int`
# as `false`. The answer there is inference's on Reactant's types (`TracedRNumber{Float64}`,
# as the values are) where it stands for Julia's on the types they stand for (a traced array taken
# as an array); otherwise `Any`, what compiled code given the adapter infers (boundary: an
# empty result's element type).
# (Reactant 0.2.315's overlay of `return_type` names `_return_type`, which
# its module does not define, and raises `UndefVarError`; it also passes the arguments as
# `Ptr{Ptr{Cvoid}}`, which converts each one, where Base passes `Ptr{Any}`; and on Julia 1.11
# Reactant's interpreter has no `get_inference_world`.)
function inferred_return_type(I, args, _)
    f, tt = args[1], args[2]
    rt = Core.Compiler.return_type(f, tt)
    F = Core.Typeof(f)
    (type_object_represented(F) || type_object_represented(tt)) || return rt
    # (where the trace does not tell which array a traced array stands for, on an array: what a
    # traced condition hid from the trace's inference is hidden whatever the array)
    F, tt, r = representative_type(F), representative_type(tt), representative_type(rt)
    (type_known(F) && type_known(tt)) || return Any
    rtt = represented_type(tt)
    rtt isa DataType || return Any
    jt = Core.Compiler.return_type(Tuple{represented_type(F),tparams(rtt)...})
    return represented_type(r) === jt ? rt : Any
end
# (the overlay is the method selected: the meaning is the overlay's)
meaning_selected!(
    inferred_return_type, Tuple{typeof(Core.Compiler.return_type),Any,DataType}
)
# (numbers whose `iszero` and `isnan` are Base's, not the program's)
const HOST_REALS = Union{
    Base.IEEEFloat,
    Base.BitInteger,
    Bool,
    Rational{<:Base.BitInteger},
    BigInt,
    BigFloat,
    AbstractIrrational,
}
const GENERIC_ISEQUAL = which(isequal, Tuple{Any,Any})
meaning!(isequal, Tuple{Any,Any}) do I, args, sig
    # (of traced numbers whose Julia `isequal` is not the generic one, `==`: floats and
    # complex numbers, where NaN is NaN and -0.0 is not 0.0. For real numbers it is `==` where
    # the other is a host number neither zero nor NaN. Otherwise it is not computed: Reactant's
    # `signbit` of a traced float reads the bits, but the sign of a computed zero is not always
    # kept (`-0.0 * c` of a traced integer `c` is compiled to `0.0`, Reactant 0.2.315 and 0.2.316).)
    if any(a -> a isa TracedRNumber, args)
        jt = Tuple{Any[represented_type(typeof(a)) for a in args]...}
        jm = get!(I.isequal_methods, jt) do
            r = Base._which(Tuple{typeof(isequal),tparams(jt)...}; raise=false)
            r === nothing ? nothing : r.method
        end
        if jm !== GENERIC_ISEQUAL
            (
                all(a -> represented_type(typeof(a)) <: Real, args) && any(
                    a ->
                        !(a isa TracedRNumber) &&
                            a isa HOST_REALS &&
                            !iszero(a) &&
                            !isnan(a),
                    args,
                )
            ) || throw(
                Unsupported(
                    "`isequal` of traced $(join(map(describe ∘ typeof, args), " and ")), \
      whose Julia `isequal` is not `==`",
                ),
            )
        end
    end
    r = do_call(I, ==, args)
    # (Base asserts a `Bool`; a traced one stands for it)
    (r isa Bool || r isa TracedRNumber{Bool}) ||
        user_throw(TypeError(:typeassert, "", Bool, r))
    return r
end
# The keyword forms Base defines of operations that have a handler.
#   `invoke(f, T, args...; kw...)` selects the keyword method of what `T` selects
meaning!(Core.kwcall, Tuple{NamedTuple,typeof(invoke),Any,Any}) do I, args, sig
    (args[4] isa DataType && args[4] <: Tuple) || return PASS
    return do_invoke(
        I,
        Core.kwcall,
        Tuple{Core.Typeof(args[1]),Core.Typeof(args[3]),tparams(args[4])...},
        anys(args[1], args[3], args[5:end]...),
    )
end

# Base's own methods that read or assign a name of a module are done directly. (A method the
# program adds for a module is a method like any other.)
for g in (getproperty, setproperty!)
    for m in methods(g)
        ps = tparams(tunwrap(m.sig))
        (length(ps) >= 3 && ps[2] === Module && ps[3] === Symbol && of_base(m)) || continue
        METHOD_MEANING[m] = (I, args, sig) -> direct_call(I, g, args, sig)
    end
end
