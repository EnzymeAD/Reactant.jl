
# Reflection by builtins. A program may define `getproperty` for its own type objects
# (`getproperty(::Type{<:P}, ::Symbol)`), and Base's reflection reads a type's fields through it
# (`fieldcount`, `fieldname`, `parentmodule`, `nameof`, `supertype`, `unwrap_unionall`,
# `isconst`, `aligned_sizeof`, `datatype_haspadding`). The interpreter reads types by these only,
# and takes values apart by `nfields`, `getfield`, `isdefined` and the storage layer, so that no
# method of the program runs for its own work (`test_review54` checks the source for the rest).
# Base's predicates on types read their fields so too where the type is not known to inference:
# the module's own, under Base's names, shadow them in all its code (defined before any use).
Base.@assume_effects :total isbitstype(@nospecialize(t)) =
    t isa DataType && (getfield(t, :flags)::UInt16 & 0x0008) == 0x0008
isbits(@nospecialize(x)) = isbitstype(typeof(x))
Base.@assume_effects :total isconcretetype(@nospecialize(t)) =
    t isa DataType && (getfield(t, :flags)::UInt16 & 0x0002) == 0x0002
Base.@assume_effects :total isprimitivetype(@nospecialize(t)) = (
    t = tunwrap(t); t isa DataType && (getfield(t, :flags)::UInt16 & 0x0080) == 0x0080
)
Base.@assume_effects :total ismutabletype(@nospecialize(t)) = (
    t = tunwrap(t); t isa DataType && (getfield(tname(t), :flags)::UInt8 & 0x2) == 0x2
)
Base.@assume_effects :total isabstracttype(@nospecialize(t)) = (
    t = tunwrap(t); t isa DataType && (getfield(tname(t), :flags)::UInt8 & 0x1) == 0x1
)
# (not called: it stands in for Base's, which reads a type's fields by property, as the others do)
function isstructtype(@nospecialize(t))
    return (t = tunwrap(t); t isa DataType && !isprimitivetype(t) && !isabstracttype(t))
end
ismutable(@nospecialize(x)) = ismutabletype(typeof(x))
Base.@assume_effects :total issingletontype(@nospecialize(t)) =
    t isa DataType &&
    isdefined(t, :instance) &&
    (l = tlayout(t); l.size == 0 && l.npointers == 0)
# A `Vector{Any}` of the values given (`arg_vector`). (Base's `Any[x, y]` takes the `length`
# of the tuple `(x, y)`, a method the program may define for tuples of its types: the
# interpreter's own work runs none of the program's methods. A comprehension iterates what it
# is given, which here is the interpreter's.)
anys(@nospecialize(xs...)) = arg_vector(xs)
tparams(@nospecialize(T)) = getfield(T, :parameters)::Core.SimpleVector
tname(@nospecialize(T)) = getfield(T, :name)::Core.TypeName
tunwrap(@nospecialize(T)) = (while T isa UnionAll
    T = getfield(T, :body)
end;
T)
tmodule(@nospecialize(T)) = getfield(tname(tunwrap(T)), :module)::Module
tsuper(@nospecialize(T)) = getfield(T, :super)
tinstance(@nospecialize(T)) = getfield(T, :instance)
# (of a data type: its field types, declared or, for a concrete one, as laid out)
tfieldtypes(@nospecialize(T)) = ccall(:jl_get_fieldtypes, Any, (Any,), T)::Core.SimpleVector
tfieldcount(@nospecialize(T)) = length(tfieldtypes(T))
thasfield(@nospecialize(T), k::Symbol) = Base.fieldindex(T, k, false) > 0
function tfieldname(@nospecialize(T), i::Int)
    return if tname(T) === tname(NamedTuple{(),Tuple{}})
        getfield(tparams(T)[1], i)::Symbol
    else
        getfield(tname(T), :names)[i]::Symbol
    end
end
function tunion_parts(@nospecialize(T))
    return if T isa Union
        anys(tunion_parts(getfield(T, :a))..., tunion_parts(getfield(T, :b))...)
    else
        anys(T)
    end
end
tisconst(@nospecialize(T), i::Int) = field_flag(T, i, :constfields, true)
tisatomic(@nospecialize(T), i::Int) = field_flag(T, i, :atomicfields, false)
# (a field's flag in its type name's bit set; an immutable type's fields, and those past its
# last, are `immutable`)
function field_flag(@nospecialize(T), i::Int, set::Symbol, immutable::Bool)
    T = tunwrap(T)
    T isa DataType || return false
    ismutabletype(T) || return immutable
    tn = tname(T)
    1 <= i <= length(getfield(tn, :names)) || return immutable
    bits = getfield(tn, set)
    bits === C_NULL && return false
    return unsafe_load(Ptr{UInt32}(bits), 1 + (i - 1) ÷ 32) &
           (UInt32(1) << ((i - 1) % 32)) != 0
end
# (Julia's layout: a place of type `T` is stored inline; by the runtime, as `Base.allocatedinline`
# is, which a program may give a method)
stored_inline(@nospecialize(T)) = ccall(:jl_stored_inline, Cint, (Any,), T) != Cint(0)
tlayout(@nospecialize(T)) = (l = getfield(T, :layout);
l == C_NULL && throw(UndefRefError());
unsafe_load(Ptr{Base.DataTypeLayout}(l)))
thaspadding(@nospecialize(T)) = tlayout(T).flags & 1 == 1
# (an element held inline: as Base lays out arrays of it)
function taligned_sizeof(@nospecialize(T))
    return if (stored_inline(T) && T isa DataType)
        (al = Int(tlayout(T).alignment); (Core.sizeof(T) + al - 1) & -al)
    else
        Core.sizeof(Ptr{Cvoid})
    end
end

# Runs `f` with `blk` as the block operations are appended to. (Reactant's own helper has been a
# function and a macro in different versions.)
function in_block(f, blk)
    IR.activate(blk)
    try
        return f()
    finally
        IR.deactivate(blk)
    end
end
# A dictionary keyed by identity that is iterated in insertion order. The order in which the
# interpreter visits values decides the order of block arguments and of emitted operations;
# an `IdDict`'s depends on addresses, which would make two traces of one program differ.
mutable struct IdMap{V} <: AbstractDict{Any,V}
    index::IdDict{Any,Int}
    ks::Vector{Any}
    vs::Vector{V}
    live::Int
    IdMap{V}() where {V} = new{V}(IdDict{Any,Int}(), Any[], V[], 0)
end
struct Gone end
const GONE = Gone()
# (the keys added after the first `n`, of a map nothing was deleted from)
function keys_after(d::IdMap, n::Int)
    length(d.ks) == d.live || internal("keys_after: a key was deleted")
    return @view d.ks[(n + 1):end]
end
# (is `k` one of the first `n` keys added to `d`, a map nothing was deleted from?)
function among_first(d::IdMap, n::Int, @nospecialize(k))
    length(d.ks) == d.live || internal("among_first: a key was deleted")
    return 0 < get(d.index, k, 0) <= n
end
Base.length(d::IdMap) = d.live
Base.haskey(d::IdMap, @nospecialize(k)) = haskey(d.index, k)
function Base.get(d::IdMap, @nospecialize(k), @nospecialize(default))
    i = get(d.index, k, 0)
    return i == 0 ? default : d.vs[i]
end
function Base.getindex(d::IdMap, @nospecialize(k))
    i = get(d.index, k, 0)
    i == 0 && throw(KeyError(k))
    return d.vs[i]
end
function Base.setindex!(d::IdMap{V}, @nospecialize(v), @nospecialize(k)) where {V}
    i = get(d.index, k, 0)
    if i == 0
        compact!(d)
        push!(d.ks, k)
        push!(d.vs, v)
        d.index[k] = length(d.ks)
        d.live += 1
    else
        d.vs[i] = v
    end
    return d
end
function Base.get!(d::IdMap, @nospecialize(k), @nospecialize(default))
    haskey(d.index, k) || (d[k] = default)
    return d[k]
end
function Base.get!(f::Base.Callable, d::IdMap, @nospecialize(k))
    haskey(d.index, k) || (d[k] = f())
    return d[k]
end
function Base.delete!(d::IdMap, @nospecialize(k))
    i = get(d.index, k, 0)
    i == 0 && return d
    delete!(d.index, k)
    d.ks[i] = GONE
    d.live -= 1
    return d
end
# Drops the gaps that deletions leave, when they are most of it: on insertion only, so that
# deleting while iterating is allowed, as with `Dict`.
function compact!(d::IdMap)
    (length(d.ks) > 32 && 2 * d.live < length(d.ks)) || return d
    keep = findall(x -> x !== GONE, d.ks)
    d.ks, d.vs = d.ks[keep], d.vs[keep]
    empty!(d.index)
    for (j, x) in enumerate(d.ks)
        d.index[x] = j
    end
    return d
end
function Base.empty!(d::IdMap)
    empty!(d.index)
    empty!(d.ks)
    empty!(d.vs)
    d.live = 0
    return d
end
function Base.iterate(d::IdMap, i::Int=1)
    while i <= length(d.ks)
        d.ks[i] === GONE || return (Pair{Any,eltype(d.vs)}(d.ks[i], d.vs[i]), i + 1)
        i += 1
    end
    return nothing
end
function Base.copy(d::IdMap{V}) where {V}
    c = IdMap{V}()
    for (k, v) in d
        c[k] = v
    end
    return c
end
Base.sizehint!(d::IdMap, n) = d
struct Undef end
const UNDEF = Undef()
# Frames' slot vectors hold the UNDEF marker; other arrays are really unassigned.
# A local variable that is defined on only some of the paths merged so far. Reading it is an error.
struct CondUndef end
const CONDUNDEF = CondUndef()
# A temporary or local that is dead at the point a snapshot was taken: neither saved nor restored.
struct Skip end
const SKIP = Skip()

"""
    AutoCF.Unsupported(msg)

Thrown at trace time by a function wrapped with [`autocf`](@ref) when the program does something
AutoCF cannot represent faithfully. `msg` says what.
"""
struct Unsupported <: Exception
    msg::String
end
Unsupported(msg::AbstractString) = Unsupported(String(msg))
Base.showerror(io::IO, e::Unsupported) = print(io, "AutoCF.Unsupported: ", e.msg)

# A broken invariant of the interpreter itself. Never treated as the traced program's error.
struct InternalError <: Exception
    msg::String
end
Base.showerror(io::IO, e::InternalError) = print(io, "AutoCF internal error: ", e.msg)
internal(msg) = throw(InternalError(String(msg)))

# An exception raised by the traced program (in a leaf, a builtin, or by the semantics of a
# statement). Only these can be caught by compiled code around a callback; these too make a rolled
# loop fall back to unrolling.
struct UserThrow <: Exception
    exc::Any
    # raised by compiled code given traced values: an error of the program, or what Reactant
    # cannot do with the values (with no way to tell them apart)
    traced::Bool
end
UserThrow(@nospecialize(exc)) = UserThrow(exc, false)
Base.showerror(io::IO, e::UserThrow) = showerror(io, e.exc)
function classified(@nospecialize(e))
    return e isa Unsupported ||
           e isa InternalError ||
           e isa UserThrow ||
           e isa InterruptException
end
# A value, a type or an exception, for a message, without any `show` or `showerror` (a
# program's could fail on a traced value, or change state): a type by its names, a number,
# string or symbol as it is, an exception by its type and message, anything else by its type.
function describe(@nospecialize(x), n::Int=200)
    s = if x isa Type
        type_text(x)
    elseif x isa SHOWN_SCALARS
        repr(x)
    elseif (x isa Tuple && nfields(x) <= 8)
        string("(", join(String[describe(getfield(x, i)) for i in 1:nfields(x)], ", "), ")")
    elseif (x isa ArrayLike && storage_eltype(x) <: SHOWN_SCALARS && storage_length(x) <= 8)
        string(
            "[",
            join(String[describe(storage_place(x, i)) for i in 1:storage_length(x)], ", "),
            "]",
        )
    elseif x isa Method
        string(getfield(x, :name))
    elseif x isa Function
        function_name(x)
    elseif x isa Exception
        exception_text(x)
    else
        string("a ", type_text(typeof(x)))
    end
    return first(s, n)
end
const SHOWN_SCALARS = Union{String,Symbol,Bool,Base.BitInteger,Base.IEEEFloat,Nothing}
# (a function's name from its type's method table, not by `nameof`, which a program may define)
function function_name(@nospecialize(f))
    return (mt = getfield(tname(typeof(f)), :mt);
    mt isa Core.MethodTable ? string(mt.name) : type_text(typeof(f)))
end
function type_text(@nospecialize(T), depth::Int=0)
    depth > 3 && return "…"
    T isa UnionAll && return type_text(tunwrap(T), depth)
    T isa Union && return "Union{…}"
    T isa DataType || return "…"
    (tname(T) === Base.typename(Array) && tparams(T)[2] isa Int && tparams(T)[2] <= 2) &&
        return string(
            tparams(T)[2] == 1 ? "Vector{" : "Matrix{",
            type_text(tparams(T)[1], depth + 1),
            "}",
        )
    name = string(tname(T).name)
    isempty(tparams(T)) && return name
    ps = String[
        if p isa Type
            type_text(p, depth + 1)
        elseif p isa Union{Symbol,Bool,Base.BitInteger}
            string(p)
        else
            "…"
        end for p in tparams(T)
    ]
    return string(name, "{", join(ps, ", "), "}")
end
function exception_text(@nospecialize(e))
    T = typeof(e)
    (e isa MethodError && e.args isa Tuple) && return string(
        "MethodError: no method matching ",
        describe(e.f),
        "(",
        join(String["::" * type_text(Core.Typeof(a)) for a in arg_vector(e.args)], ", "),
        ")",
    )
    e isa TypeError && return string(
        "TypeError: expected ",
        describe(e.expected),
        ", got a value of type ",
        type_text(Core.Typeof(e.got)),
    )
    e isa UndefVarError && return string("UndefVarError: `", e.var, "` not defined")
    e isa KeyError && return string("KeyError: key ", describe(e.key), " not found")
    e isa BoundsError && return string(
        "BoundsError: attempt to access ",
        isdefined(e, :a) ? describe(e.a) : "a value",
        isdefined(e, :i) ? " at index " * describe(e.i) : "",
    )
    (thasfield(T, :msg) && isdefined(e, :msg) && getfield(e, :msg) isa String) &&
        return string(type_text(T), ": ", getfield(e, :msg))
    return type_text(T)
end
# (one compiled code raised with traced values, and handed the program, stays one)
user_throw(@nospecialize(e)) = throw(UserThrow(e, raised_with_traced(e)))
function raised_with_traced(@nospecialize(e))
    return (I = running(); I !== nothing && haskey(I.traced_excs, e))
end
# Does what a call was given depend on the trace: a traced value, or a type made from one
# (`typeof(c)`), reachable from it?
# (not specialized on what the call was given: asked before every compiled call)
function depends_on_trace(
    @nospecialize(f),
    @nospecialize(args);
    budget::Int=SEARCH_BUDGET,
    past::Union{Bool,Nothing}=true,
)
    return reaches(of_trace, f, args; budget, past, elements=E -> !holds_nothing_traced(E))
end
const SEARCH_BUDGET = 50_000    # (steps of a bounded search of what a value reaches)
const PRECALL_BUDGET = 1_000    # (... asked before every compiled call)
const RECURSION_UNDER_TRACE = 32  # (frames of one method, each inside traced control flow an outer one opened)
const MAX_FRAMES = 2000            # (interpreted frames)
function of_trace(@nospecialize(x), _)
    return x isa Traced || type_object_represented(x isa Type ? x : typeof(x))     # (a tag, an empty array of them)
end     # (a tag, an empty array of them)
# Can no value of type `T` hold a traced value or a type object? Plain data whose type is not
# made from the trace, a string, a symbol, or an array of them: its elements need no search (a
# host table of vectors of numbers is one step, not one per vector).
holds_nothing_traced(@nospecialize(T)) = holds_none(type_object_represented, T)
# Can no value of type `T` hold what plain data of a type may hold where `bits_may(type)`? Plain
# data where it does not, a string, a symbol, or an array or a memory of them. (Of an abstract
# element type, no answer: anything may be stored.) Such storage's elements need no search.
function holds_none(bits_may::B, @nospecialize(T)) where {B}
    return T isa DataType && (
        if isbitstype(T)
            !bits_may(T)
        else
            (
                T === String ||
                T === Symbol ||
                (
                    (T <: Array || T <: GenericMemory) &&
                    holds_none(bits_may, tparams(T)[T <: Array ? 1 : 2])
                )
            )
        end
    )
end
# Can a value of type `T` hold a value of type `C` in its value, not inside an object: is it a
# `C`, or has it a field whose type is not concrete, or is a value type that can? (A memo of
# types. A simple vector is entered: `===` and substitution compare and rebuild it by element. A
# type met again while its answer is being found, one that holds itself, may.)
const VALUE_MAY_HOLD = IdDict{Any,Bool}()
function value_may_hold(@nospecialize(T), @nospecialize(C))
    memo_by_type(VALUE_MAY_HOLD, (T, C), true) do
        !(T isa DataType) ||
            T <: C ||
            T === Core.SimpleVector ||
            (!ismutabletype(T) && fields_may(F -> value_may_hold(F, C), T))
    end
end
# A question about a type answered from its field types, memoized in `memo` under `key`;
# `cycle` is the answer for a type met again while its own is being found (one that holds
# itself).
function memo_by_type(
    f::F, memo::IdDict{Any,Bool}, @nospecialize(key), cycle::Bool
) where {F}
    r = get(memo, key, nothing)
    r === nothing || return r::Bool
    memo[key] = cycle
    return memo[key] = f()::Bool
end
# May a field of `T` be what `p` asks of a type (a field whose type is not concrete may)?
function fields_may(p::P, @nospecialize(T)) where {P}
    return any(F -> !(F isa DataType && isconcretetype(F)) || p(F), tfieldtypes(T))
end
# A key missing from a dictionary, where neither the key looked up nor the dictionary's keys
# depend on the trace: decided by host data alone, as in Julia. (Known of the operation, not of
# the error's type: a `KeyError` may come from anything.)
function host_key_miss(@nospecialize(e), @nospecialize(f), args::Vector{Any})
    e isa KeyError || return false
    if f === Reactant.call_with_reactant && !isempty(args)
        f, args = args[1], args[2:end]
    end
    (f === getindex || f === pop!) || return false
    r = lookup_roles(f, args)
    r === nothing && return false
    m = Base._which(Tuple{Core.Typeof(f),Any[Core.Typeof(a) for a in args]...}; raise=false)
    # (the dict's keys from its storage: no method of the program runs)
    return m !== nothing &&
           of_base(m.method) &&
           !depends_on_trace(nothing, args[r[2]]) &&
           !depends_on_trace(nothing, stored_keys(args[r[1]]))
end
# ... or does what the program has reached through globals hold? Compiled code can read them
# (a global of its own module the program has reached; the program's code it calls). Searched
# before the call as well, as the call may clear them before failing.
function globals_traced(budget::Int=SEARCH_BUDGET; past::Union{Bool,Nothing}=true)
    return (I = running();
    if I === nothing
        false
    elseif I.globals_represented
        true
    else
        depends_on_trace(nothing, keys(I.globals); budget, past)
    end)
end
# Calls into the traced program's world.
function user_call(f::F, args...) where {F}
    # (asked before the call, since it may drop what it was given, or clear a global, before
    # failing; by a short search, since it is asked of every call: past it the answer is yes,
    # and a failure is rejected rather than raised as the program's)
    argv = arg_vector(args)
    # (a builtin that calls no function, nor a method (`invoke`), changes nothing when it
    # fails: asked after)
    held =
        (!(f isa Core.Builtin) || traits(f).calls || f === Core.invoke) &&
        (depends_on_trace(f, argv; budget=PRECALL_BUDGET) || globals_traced(PRECALL_BUDGET))
    try
        return f(args...)
    catch e
        classified(e) && rethrow()
        # what compiled code cannot do with a traced value is a limit of the trace, not an
        # error of the program (which could catch it)
        trace_limit(e) && throw(Unsupported("compiled code cannot do this with a traced \
            value: $(describe(e, 300))"))
        throw(
            UserThrow(
                e,
                raised_with_traced(e) ||
                    !host_key_miss(e, f, argv) &&
                        (held || depends_on_trace(f, argv) || globals_traced()),
            ),
        )
    end
end
function trace_limit(@nospecialize(e))
    return (e isa TypeError && e.got isa Traced) || (
        e isa MethodError && e.args isa Tuple && any(a -> a isa Traced, arg_vector(e.args))
    )
end
# A tuple of a call's arguments as a vector, by builtins (`length` or `iterate` of a tuple of the
# program's types may be the program's)
# (a tuple's elements, by builtins: not by its `length` or `iterate`, which may be the program's)
function arg_vector(@nospecialize(t::Tuple))
    v = Vector{Any}(undef, nfields(t))
    for i in 1:nfields(t)
        v[i] = getfield(t, i)
    end
    return v
end

const Traced = Union{TracedRNumber,TracedRArray}

# The interpreter is ordinary host code: Reactant must not rewrite it, whatever gets inlined
# into the code it does rewrite. Leaves are entered explicitly with `call_with_reactant`. (At
# load: a precompiled package keeps no change it made to Reactant's state.)
function __init__()
    any(m -> m === @__MODULE__, Reactant.no_rewrite_ancestor_modules) ||
        push!(Reactant.no_rewrite_ancestor_modules, @__MODULE__)
    return nothing
end

mutable struct Frame
    meth::Method
    ci::Core.CodeInfo
    code::Vector{Any}
    slots::Vector{Any}
    ssa::Vector{Any}
    sparams::Core.SimpleVector
    mod::Module
    pc::Int
    handlers::Vector{Tuple{Int,Int}}   # (catch statement, `I.depth` at the `try`)
    openforks::Set{Int}
    native::Bool                # not called by a statement of the frame below with exactly
    # its operands (`direct`): whoever is in between may hold more
    depth::Int                  # `I.depth` when the frame was entered
end

# (`Base.@kwdef`: each field's initial value is given here; `Interp(; modules, warn, verbose,
# roll, host_changes)` makes a fresh one)
# A compiled call given an adapter, while it runs (`leaf_call`): the adapter; what the call was
# given; the storage the program can reach that compiled code may store the adapter in
# (`holders`, by identity in `seen`, `add_holder!`), found before the call and again at each
# exchange with a callback, before it runs and when it returns or throws (`register_holders!`);
# the length of `pending` and the count of callback exceptions when the call began.
struct AdaptedCall
    w::Any
    given::Vector{Any}
    holders::Vector{Any}
    seen::IdMap{Nothing}
    npending::Int
    throws::Int
end

# What a signature selects (`resolve`): how the method runs (`kind`: `:interp`, `:baseleaf`,
# `:leaf`, `:leaf_mine`), the method and its static parameters, and, where Reactant's overlay
# of one of Base's methods is what runs, Base's method (`base`, `base_in_place_of_overlay`).
struct Entry
    kind::Symbol
    method::Union{Nothing,Method}
    sparams::Core.SimpleVector
    base::Union{Nothing,Core.MethodMatch}
end
Base.@kwdef mutable struct Interp
    modules::Set{Module}
    warn::Bool
    verbose::Bool
    roll::Int                   # roll host-counted loops with at least this many trips (0: never)
    host_changes::Symbol = :warn    # host state a traced loop body changes: `:warn` or `:error`
    frames::Vector{Frame} = Frame[]
    # signature type => (kind, method, static parameters, Base's method an overlay is selected
    # in place of)
    dispatch::IdMap{Entry} = IdMap{Entry}()
    code::IdMap{Union{Nothing,Core.CodeInfo}} = IdMap{Union{Nothing,Core.CodeInfo}}()  # Method / MethodInstance => code
    pdom::IdMap{Any} = IdMap{Any}()         # CodeInfo => post-dominators
    callback_throws::Int = 0                # exceptions that left an adapter into compiled code
    isequal_methods::IdMap{Any} = IdMap{Any}()  # argument types => Julia's `isequal` method
    live::IdMap{Any} = IdMap{Any}()         # CodeInfo => live temporaries before each statement
    nif::Int = 0
    nwhile::Int = 0
    ninterp::Int = 0
    nleaf::Int = 0
    nnative::Int = 0
    nregion::Int = 0
    nrolled::Int = 0
    nunrolled::Int = 0
    scopes::Vector{Any} = Any[]             # open regions (`CFScope`, defined later)
    # (in the order found; none is ever deleted, so a mark, its length, says which were found
    # since: `keys_after`)
    roots::IdMap{Nothing} = IdMap{Nothing}()
    globals::IdMap{Nothing} = IdMap{Nothing}()  # values read through globals (or literal)
    # storage a path changed that no name holds past a join, left out of it (`left_out!`):
    # reaching it again is rejected (`handed!`, `given!`)
    diverged::IdMap{Nothing} = IdMap{Nothing}()
    # traced values the interpreter gave a value of an open region (a join's, a loop header's,
    # an inner region's result), since the outermost opened (`CFScope.nvalues`; `close_live!`)
    region_values::Vector{Any} = Any[]
    # (a global the program reached held a value made from the trace that no storage holds: a
    # type object, a plain-data tag, `typeof(c)`)
    globals_represented::Bool = false
    # (the compiled calls given an adapter that have not returned, innermost last)
    adapters::Vector{AdaptedCall} = AdaptedCall[]
    snaps::Vector{Any} = Any[]              # every snapshot taken, so late-found globals can be added
    writes::Vector{IdMap{Nothing}} = IdMap{Nothing}[]   # per open loop attempt: number wrappers assigned in place
    frozen::IdMap{Any} = IdMap{Any}()       # wrapper that may not be updated in place => its value
    external::IdMap{Nothing} = IdMap{Nothing}() # traced wrappers the caller of the interpreter holds
    copies::IdMap{Any} = IdMap{Any}()       # latest recorded copy of each memory of plain data
    depth::Int = 0                          # arms and loop bodies of traced control flow being traced
    origins::Vector{Tuple{Any,Any}} = Tuple{Any,Any}[]  # (wrapper, wrapper it may stand for): joins and loops so far
    pending::Vector{Any} = Any[]    # program values the interpreter itself holds (arguments being collected)
    # (and those compiled code holds while it runs: what callbacks were given and handed back)
    autodiff::Bool = within_autodiff()   # (the trace began inside Reactant's autodiff)
    strict::Int = 0                 # rolled loops being attempted: their body must be exact
    lowered::Dict{String,Int} = Dict{String,Int}()  # how the regions' operations were lowered
    nundone::Int = 0                        # merges of a local undone part way (`merge_location!`)
    traced_excs::IdMap{Nothing} = IdMap{Nothing}()  # errors raised with traced values, given to compiled code
    failed::Union{Nothing,Exception} = nothing  # a rejection raised under compiled code, until that code returns
    # (what compiled code hands is recorded for, innermost last: `(starts, receipts)` of the
    # attempts that may still be dropped, `Checkpoint`, and of the path pairs being traced,
    # `run_both!`; `handed!`)
    receipts::Vector{Any} = Any[]
end

# A rejection raised under compiled code, which may catch it: kept until that code returns,
# which raises it again (`compiled_call`).
failed!(I::Interp, e::Exception) = (I.failed === nothing && (I.failed = e); e)

struct AutoCFFn{F} <: Function
    f::F
    modules::Set{Module}
    warn::Bool
    verbose::Bool
    stats::Base.RefValue{Any}
    roll::Int
    host_changes::Symbol
end

# (it holds only the function, in a field `f`: compiled code that reads it gets the function,
# and compiled code that asks for the adapter's type or fields sees the adapter's; the
# interpreter it calls back is the one that is running. One for a callable that is not a
# `Function`, a callable struct, is not a `Function` either: compiled code that asks `isa
# Function` gets Julia's answer.)
struct InterpCallback{F} <: Function
    f::F
end
struct InterpCallable{F}
    f::F
end
const Adapter = Union{InterpCallback,InterpCallable}
function adapter_for(@nospecialize(g))
    return g isa Function ? InterpCallback{typeof(g)}(g) : InterpCallable{typeof(g)}(g)
end
# The interpreters running on this task, innermost first: the one an adapter called back by
# compiled code belongs to. Kept with the task, like Reactant's own stacks of blocks and
# constant contexts (two copies of this module have two keys). A list of immutable links, not a
# vector: the overlays of `plain_places.jl` ask for the running interpreter while
# storage is read, which may be that vector growing.
const ACTIVE_KEY = gensym(:autocf_active)
struct Running
    I::Interp
    outer::Union{Nothing,Running}
end
function running()
    return (r = get(task_local_storage(), ACTIVE_KEY, nothing);
    if r === nothing
        nothing
    else
        (r::Running).I
    end)
end

"""
    autocf(f; modules=[], warn=true, verbose=false, roll=0, host_changes=:warn)

Wrap `f` so that, when traced by Reactant (`@compile autocf(f)(args...)`), it is interpreted with
automatic control flow. Methods defined in `Main`, in the module of `f` and in `modules` are
interpreted; all other calls are leaves. `roll=N` (N > 0) traces a `for` over a host `Int` range
of at least `N` trips as one loop when its body allows it (see `rolled_for!`); as with
`@trace for`, the counter is then a traced number (dispatch and `isa` on it see a traced type).
Host state (fields of objects, globals) that the body of a traced loop changes keeps its value
after the one trace of the body, as with `@trace`: `host_changes=:warn` warns,
`host_changes=:error` rejects such a loop with `AutoCF.Unsupported`. A local's numbers (a
captured local's too) are carried by the loop; a local that changes otherwise is not known after
it, and a captured local that does is rejected.

A number returned by the wrapped function is a value: it does not stay tied to an argument it
may have been taken from.
"""
function autocf(
    f::F;
    modules=Module[],
    warn::Bool=true,
    verbose::Bool=false,
    roll::Int=0,
    host_changes::Symbol=:warn,
) where {F}
    ms = Set{Module}(Base.moduleroot(m) for m in modules)
    push!(ms, Main)
    push!(ms, Base.moduleroot(tmodule(typeof(f))))
    # (never Base or Reactant itself: their code is what the trace is made of)
    for m in (Base, Core, Reactant, Reactant.ReactantCore)
        delete!(ms, m)
    end
    host_changes in (:warn, :error) ||
        throw(ArgumentError("AutoCF: `host_changes` is `:warn` or `:error`"))
    return AutoCFFn{F}(f, ms, warn, verbose, Ref{Any}(nothing), roll, host_changes)
end

# How the interpreter keeps the program's values: `Vector{Any}`s and `IdDict`s, and pairs it takes
# apart. A program may define these functions for values of its types there, and the
# interpreter's own work would run them (a known limit): such a program is rejected.
# (one function in each: Julia looks a union of functions up in its whole method table)
const CONTAINER_CALLS = Any[
    Tuple{typeof(setindex!),Vector{Any},Any,Int},
    (Tuple{typeof(g),Vector{Any},Any,Vararg{Any}} for g in (push!, pushfirst!))...,
    Tuple{typeof(setindex!),IdDict{Any},Any,Any},
    (Tuple{typeof(g),IdDict{Any},Any,Any} for g in (get, get!))...,
    (Tuple{typeof(g),Function,IdDict{Any},Any} for g in (get, get!))...,
    (Tuple{typeof(g),IdDict{Any},Any} for g in (haskey, getindex, delete!))...,
    Tuple{typeof(pop!),IdDict{Any},Any,Vararg{Any}},
    Tuple{typeof(push!),Base.IdSet{Any},Any,Vararg{Any}},
    Tuple{typeof(in),Any,Base.IdSet{Any}},
    Tuple{typeof(delete!),Base.IdSet{Any},Any},
    Tuple{typeof(Base.indexed_iterate),Union{Tuple,Pair},Int,Vararg{Any}},
]
# (in the world the interpreter itself runs in)
function container_methods()
    out = Method[]
    for tt in CONTAINER_CALLS
        ms = Base._methods_by_ftype(tt, -1, Base.tls_world_age())
        ms isa Vector || continue
        for m in ms
            of_base((m::Core.MethodMatch).method) || push!(out, m.method)
        end
    end
    return out
end
function check_containers(I::Interp)
    for m in container_methods()
        of_program(I, m.module) &&
            throw(Unsupported("the program defines a method of `$(m.name)` \
($(m.file):$(m.line)) for its values in Base's containers, or in a pair taken apart, \
which the interpreter's own work would run"))
    end
end

# One trace at a time: the tables that remember what a type or a method is (`IdDict`s) and the
# region counter are global, and a trace fills them. Reentrant: a trace may run another (a
# function `autocf` made, which the program calls).
const TRACE_LOCK = ReentrantLock()
(a::AutoCFFn)(args...) = @lock TRACE_LOCK trace_call(a, args)
function trace_call(a::AutoCFFn, args::Tuple)
    I = Interp(;
        modules=a.modules,
        warn=a.warn,
        verbose=a.verbose,
        roll=a.roll,
        host_changes=a.host_changes,
    )
    check_containers(I)
    tls = task_local_storage()
    nblk = length(get(tls, :mlir_block, ()))
    nctx = length(get(tls, :entry_block, ()))
    ext = Snapshot(I)
    walk!(ext, (a.f, args), false)
    for x in recorded_storage(ext)
        I.roots[x] = nothing
    end
    # What the caller holds stays reachable for it whatever the interpreted code drops.
    for w in ext.traced
        I.external[w] = nothing
    end
    for x in anys(a.f, args...)
        (isbits(x) || opaque(x)) || (I.roots[x] = nothing)
    end
    outer = get(tls, ACTIVE_KEY, nothing)::Union{Nothing,Running}
    tls[ACTIVE_KEY] = Running(I, outer)
    r = try
        do_call(I, a.f, arg_vector(args))
    catch e
        # leave Reactant's block stacks as we found them so the real error is reported
        haskey(tls, :mlir_block) && resize!(tls[:mlir_block], nblk)
        haskey(tls, :entry_block) && resize!(tls[:entry_block], nctx)
        # (an error compiled code raised with traced values, uncaught: Julia may not raise it)
        e isa UserThrow || rethrow()
        e.traced && throw(
            Unsupported("compiled code raised an error with traced values, which \
Julia may not raise: $(describe(e.exc, 300))")
        )
        throw(e.exc)
    finally
        inner = running()
        outer === nothing ? delete!(tls, ACTIVE_KEY) : (tls[ACTIVE_KEY] = outer)
        inner === I || internal("the running interpreters are out of step")
    end
    isempty(I.pending) || internal("pending arguments left registered")
    I.failed === nothing || throw(I.failed)
    # (the program never holds an adapter, `do_call`: here, one it returns, which is not a call)
    holds_adapter(r) &&
        throw(Unsupported("the program returned the interpreter's adapter of a \
function, which compiled code kept"))
    # a number handed back is a value: not tied to the wrapper it was read from (the same
    # number handed back in several places stays one number)
    copies = IdMap{Any}()
    r = rebuild(w -> get!(() -> copy(w), copies, w), r)
    a.stats[] = (;
        ifs=I.nif,
        whiles=I.nwhile,
        regions=I.nregion,
        interpreted=I.ninterp,
        leaves=I.nleaf,
        native=I.nnative,
        rolled=I.nrolled,
        unrolled=I.nunrolled,
        lowered=I.lowered,
        undone=I.nundone,
    )
    return r
end

# Is Reactant tracing a function for Enzyme's autodiff (its overlays of `autodiff` set this)?
function within_autodiff()
    return isdefined(Reactant, :WITHIN_AUTODIFF) && Reactant.WITHIN_AUTODIFF[]::Bool
end
# Compiled code calls the adapter as it would the function: with positional arguments
# (`nothing`), or with keywords (`Core.kwcall`, empty ones included: a method of `kwcall` may
# differ from the positional one), whose named tuple is taken as it is (no method of the
# program's runs to take it apart, as `values` or `isempty` of keyword pairs would).
(c::Adapter)(args...) = adapter_call(c, args, nothing)
Core.kwcall(kw::NamedTuple, c::Adapter, args...) = adapter_call(c, args, kw)
function adapter_call(c::Adapter, args::Tuple, kw0::Union{NamedTuple,Nothing})
    nokw = kw0 === nothing
    # (kept past the trace, e.g. as a host callback of the compiled program: the function)
    I = running()
    I === nothing && return nokw ? c.f(args...) : Core.kwcall(kw0, c.f, args...)
    # Called inside an autodiff compiled code began (`Enzyme.autodiff(Reverse, f, ...)`): Enzyme
    # differentiates the function traced for it, which the interpreter's own regions and their
    # lowering are not made for. The function runs as compiled code runs it, without the
    # interpreter.
    (within_autodiff() && !I.autodiff) && return if nokw
        Reactant.call_with_reactant(c.f, args...)
    else
        Reactant.call_with_reactant(Core.kwcall, kw0, c.f, args...)
    end
    depth = I.depth
    held = length(I.pending)
    k = findlast(ac -> ac.w === c, I.adapters)
    ac = k === nothing ? nothing : I.adapters[k]
    argv, kw = Any[], kw0
    try
        isempty(I.frozen) || check_frozen(I)    # what the compiled code did so far
        # (what compiled code hands back holds the program's function, not this adapter)
        argv = Any[swap_value(a, c, c.f) for a in arg_vector(args)]
        kw = swap_value(kw0, c, c.f)
        foreach(a -> handed!(I, a), argv)    # (not `argv`: the interpreter's own vector)
        handed!(I, kw)
        # The program must not see the adapter where compiled code stored it: in storage the
        # program can reach that the compiled call was given or handed, or storage it hands the callback.
        if ac !== nothing
            kept = adapter_kept(
                c, nothing, anys(storage_roots(ac)..., argv..., kw); past=nothing
            )
            kept === nothing &&
                throw(Unsupported("whether compiled code stored the adapter of the \
program's function where the function it calls back may read it was not looked \
into whole"))
            kept && throw(
                Unsupported("compiled code stored the adapter of the program's function \
      where the function it calls back may read it"),
            )
            # (what the callback is given, before it runs: it may keep storage it is given
            # elsewhere and detach it from what it was given, while compiled code holds it)
            register_holders!(ac, anys(argv..., kw))
        end
        # Compiled code holds what it gives the program and what it is handed back, and may
        # read it after the program has dropped it: part of the state (merged, carried, counted
        # as a second holder) until the compiled call returns.
        push!(I.pending, c.f, argv, kw)
        r = nokw ? do_call(I, c.f, argv) : do_call(I, Core.kwcall, anys(kw, c.f, argv...))
        push!(I.pending, r)
        # (what the callback hands back, or put where compiled code reaches, may hold storage
        # of the program's)
        ac === nothing || register_holders!(ac, anys(argv..., kw, r))
        return swap_value(r, c.f, c)
    catch e
        out = e
        I.callback_throws += 1
        if e isa UserThrow
            # (compiled code may catch it: one thrown in traced control flow the callback opened
            # was rejected where it left that control flow, `nested_run!`)
            I.depth == depth ||
                internal("an exception of the program left traced control flow")
            out = try
                ac === nothing || register_holders!(ac, anys(argv..., kw, e.exc))
                swap_value(e.exc, c.f, c)
            catch e2
                e2
            end
        end
        # (compiled code may catch anything: the call that entered it raises a rejection again)
        (out isa Unsupported || out isa InternalError) && failed!(I, out)
        (e isa UserThrow && e.traced && !classified(out)) && (I.traced_excs[out] = nothing)
        throw(out)
    finally
        # (called by compiled code that kept the adapter past its call: nothing outlives this)
        isempty(I.adapters) && resize!(I.pending, held)
    end
end
