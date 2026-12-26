# ---------------------------------------------------------------------------------------------
# Values: substitution, identity (`egal`), represented types, roots
# ---------------------------------------------------------------------------------------------

# `v` with the value `from` replaced by `to` wherever immutable values hold it. The type of a
# holder follows: a parameter that was the type of `from` becomes the type of `to`.
function swap_value(@nospecialize(v), @nospecialize(from), @nospecialize(to))
    v === from && return to
    # (a value, plain data included: the function may be a singleton)
    function holder(@nospecialize(x))
        return !(x isa Traced || x isa Adapter || opaque(x) || has_identity(x)) &&
               (x isa Core.SimpleVector || nfields(x) > 0)
    end
    function holds(@nospecialize(x))
        return x === from || (
            holder(x) &&
            value_may_hold(typeof(x), typeof(from)) &&
            any(v -> v !== UNDEF && holds(v), places(x))
        )
    end
    holds(v) || return v
    Tf, Tt = typeof(from), typeof(to)
    function subst(@nospecialize(T))
        return if T === Tf
            Tt
        elseif (T isa DataType && !isempty(tparams(T)))
            (
                if T <: Tuple
                    Tuple{map(subst, tparams(T))...}
                else
                    tname(T).wrapper{map(subst, tparams(T))...}
                end
            )
        else
            T
        end
    end
    function go(@nospecialize(x))
        x === from && return to
        holds(x) || return x
        # (a table that is a value: it may be indexed by its keys' hash)
        (x isa Union{AbstractDict,AbstractSet} && !(x isa Base.Pairs)) && throw(
            Unsupported(
                "a $(describe(typeof(x))) holding a function that compiled code is given or returns",
            ),
        )
        T = typeof(x)
        vals = Any[]
        for v in places(x)
            v === UNDEF && break
            push!(vals, go(v))
        end
        x isa Core.SimpleVector && return Core.svec(vals...)
        x isa Tuple && return Core.tuple(vals...)
        T2 = try
            subst(T)
        catch
            nothing
        end
        (
            T2 isa DataType &&
            isconcretetype(T2) &&
            all(i -> vals[i] isa fieldtype(T2, i), 1:length(vals))
        ) || throw(
            Unsupported(
                "a $(describe(T)) holding a function that compiled code is given or returns",
            ),
        )
        return new_struct(T2, vals)
    end
    return go(v)
end

# Does `x` hold an adapter where `===` compares: itself, or in a value it holds (not in an object,
# which `===` compares by identity)?
function holds_adapter(@nospecialize(x))
    x isa Adapter && return true
    (has_identity(x) || x isa Traced || opaque(x) || !value_may_hold(typeof(x), Adapter)) &&
        return false
    for i in 1:nplaces(x)
        v = place(x, i)
        (v !== UNDEF && holds_adapter(v)) && return true
    end
    return false
end
# `===` in interpreted code. A traced number stands for a Julia number (it may be a host number
# this interpreter promoted), so comparing it with a number of the same type compares values.
function egal(I::Interp, @nospecialize(a), @nospecialize(b))
    # (the program never holds an adapter, `do_call`: here, one inside a value compared, before
    # anything is decided)
    (holds_adapter(a) || holds_adapter(b)) && throw(Unsupported("the program reached the \
        interpreter's adapter of a function, which compiled code kept"))
    # One value of the trace is one Julia value, unless it is a type, or holds one, that stands
    # for a Julia type the trace does not tell (`typeof(A)` and `typeof([1.0] .* c)` are one
    # type in the trace, the caller's array type and `Vector{Float64}` in Julia).
    if a === b
        type_told(a) && return true
        throw(
            Unsupported(
                "`===` of a $(describe(typeof(a))) with itself, made from a traced value's type \
  that stands for a Julia type the trace does not tell",
            ),
        )
    end
    # A traced enum is a value of its enum type: identical to another value of that type when
    # their integers are.
    (a isa Reactant.TracedEnum || b isa Reactant.TracedEnum) && return enum_egal(I, a, b)
    if a isa Core.SimpleVector && b isa Core.SimpleVector
        # (a value like a tuple: identical when its elements are)
        ps = paired_parts(a, b)
        return ps === nothing ? false : all_egal(I, ps)
    end
    # A tuple's type is the types of its elements, so tuples are identical exactly when their
    # elements are, whatever the elements' types in the trace. (Not so a named tuple: its type is
    # declared, `NamedTuple{(:a,),Tuple{Any}}`.)
    if a isa Tuple && b isa Tuple
        nfields(a) == nfields(b) || return false
        return all_egal(
            I, Tuple{Any,Any}[(getfield(a, i), getfield(b, i)) for i in 1:nfields(a)]
        )
    end
    # Types as values: one made from a representation (`typeof(c)` of a traced number or range)
    # is compared as the Julia type it stands for.
    (a isa Type && b isa Type) && (r = compare_types(===, a, b)) !== PASS && return r
    num = a isa TracedRNumber || b isa TracedRNumber
    leaves = num || has_number_leaf(a) || has_number_leaf(b)
    # an object with identity, or plain data that the host has just compared
    if !num && (has_identity(a) || has_identity(b))
        why = may_be_one_object(I, a, b)
        why === nothing || throw(Unsupported("`===` between a $(describe(typeof(a))) and a \
            $(describe(typeof(b))): $(why)"))
        return false
    end
    # two values that hold, in one place, two different objects: never identical, whatever
    # their types stand for
    distinct_parts(I, a, b) && return false
    # A value in Reactant's representation of a Julia value (a traced range for a range):
    # answered only where the two cannot stand for one Julia value at all.
    if represented_differently(a) || represented_differently(b)
        may_be_one(typeof(a), typeof(b)) || return false
        throw(
            Unsupported(
                "`===` with a $(describe(typeof(a))) and a $(describe(typeof(b))): whether one of \
  Reactant's values is identical to the Julia value it stands for is not modelled",
            ),
        )
    end
    (typeof(a) === typeof(b) && !leaves && isbitstype(typeof(a))) && return false
    # values of different Julia types are never identical; types that differ only where one may
    # stand for the other (a tag made from a traced number's type) cannot be told apart
    Ta = represented_type(typeof(a))
    if Ta !== represented_type(typeof(b))
        # (values of two type constructors are never identical: what a representation changes
        # in a type is its parameters)
        (
            typeof(a) isa DataType &&
            typeof(b) isa DataType &&
            tname(typeof(a)) !== tname(typeof(b))
        ) && return false
        # (two types the trace tells, as different Julia types: `Union{Nothing,typeof(c)}` in a
        # field where the other has `Int`)
        (type_known(typeof(a)) && type_known(typeof(b))) && return false
        # (values holding types made from a representation: their own types may be of those,
        # and whether they differ in Julia cannot be told)
        (holds_represented_type(a) || holds_represented_type(b)) && throw(
            Unsupported(
                "`===` \
between a $(describe(typeof(a))) and a $(describe(typeof(b))), which hold types made from a traced \
value's type: whether their Julia types differ cannot be told",
            ),
        )
        may_be_one(typeof(a), typeof(b)) || return false
        throw(
            Unsupported(
                "`===` between a $(describe(typeof(a))) and a $(describe(typeof(b))): whether they are \
  the same Julia type cannot be told",
            ),
        )
    end
    # the Julia types are the same: that has to be what the values show, not a parameter the
    # program chose (equal types in the trace may stand for two: `Box{typeof(A)}` and
    # `Box{typeof([1.0] .* c)}`)
    (num || (type_told_by_parts(a) && type_told_by_parts(b))) || throw(
        Unsupported(
            "`===` between a $(describe(typeof(a))) and a $(describe(typeof(b))): whether they are \
the same Julia type cannot be told",
        ),
    )
    if num
        Ta <: Union{Bool,Integer} ||
            throw(Unsupported("`===` between traced numbers of type \
$(describe(Ta)) (identity of floating point values is not value equality)"))
        return a == b
    end
    # (a primitive value is its bits, which no field shows: `primitive type P{T} 8 end`)
    isprimitivetype(typeof(a)) &&
        throw(Unsupported("`===` of primitive values of a type made \
from a traced value's, $(describe(typeof(a)))"))
    # immutable values are identical when their parts are
    pa, pb = places(a), places(b)
    any(k -> (pa[k] === UNDEF) != (pb[k] === UNDEF), eachindex(pa)) && return false
    return all_egal(I, ((pa[k], pb[k]) for k in eachindex(pa) if pa[k] !== UNDEF))
end
# Is the Julia type of `v` (and of its parts without identity) told by the trace? Not where it
# is, or holds, a type that stands for a kind (`typeof(A)`), or a value whose type names one in
# a parameter nothing it holds decides (`Tag{typeof(A)}()`).
function type_told(@nospecialize(v))
    return !any_part(v) do x
        if x isa Type
            !type_known(x)
        else
            (
                !has_identity(x) &&
                type_object_represented(typeof(x)) &&
                !type_told_by_parts(x)
            )
        end
    end
end
# Two types compared by `op` (`===`, `==`) as the Julia types they stand for; where the trace
# does not tell one, answered only where they cannot be one type.
function compare_types(op, @nospecialize(a), @nospecialize(b))
    # (`PASS`: neither is made from a representation, and the types are compared as they are)
    (type_object_represented(a) || type_object_represented(b)) || return PASS
    ja, jb = type_stood_for(a), type_stood_for(b)
    (ja === nothing || jb === nothing) || return op(ja, jb)
    may_be_one(a, b, op) || return false
    throw(
        Unsupported(
            "`$(describe(op))` between the types $(describe(a)) and $(describe(b)): which Julia types they stand \
for cannot be told apart",
        ),
    )
end
# A traced array the caller gave is the caller's array, an object. Any other stands for what an
# operation made in Julia, which may be a value without identity (a range), identical to an
# equal one: `x` is such an array and `y` may be such a value.
function maybe_one_value(I::Interp, @nospecialize(x), @nospecialize(y))
    return x isa TracedRArray &&
           !haskey(I.external, x) &&
           (y isa TracedRArray ? !haskey(I.external, y) : !has_identity(y)) &&
           may_be_one(typeof(x), typeof(y))
end
# Why two different objects of the trace may be one in Julia, or `nothing`: two arrays that are
# one array on some path only (`I.frozen`), or a traced array that may be a value.
function may_be_one_object(I::Interp, @nospecialize(x), @nospecialize(y))
    (haskey(I.frozen, x) && haskey(I.frozen, y)) &&
        return "two arrays that may be the same array, depending on traced control flow"
    (maybe_one_value(I, x, y) || maybe_one_value(I, y, x)) && return "a traced array the \
        caller did not give may stand for a value without identity (`(1:3) .+ c` is a range)"
    return nothing
end
function enum_egal(I::Interp, @nospecialize(a), @nospecialize(b))
    enumtype(x) = x isa Reactant.TracedEnum ? tparams(typeof(x))[1] : typeof(x)
    enumtype(a) === enumtype(b) || return false
    payload(x) = x isa Reactant.TracedEnum ? getfield(x, :value) : Integer(x)
    return egal(I, payload(a), payload(b))
end
# Are the parts, pairwise, identical: `true`, `false`, or a traced condition (the conjunction of
# those that depend on traced numbers)?
function all_egal(I::Interp, pairs)
    r = true
    for (x, y) in pairs
        e = egal(I, x, y)
        e === false && return false
        e === true || (r = r === true ? e : (r & e))
    end
    return r
end

# Is the type of `x`, a value without identity, told by the trace, so that whether it is
# identical to another value is decided as in Julia (`egal`, `identity_traced`)? Its parts without
# identity must be such values too (looked at even when they are plain data: a tag in a tuple).
# A type made from traced number and enum types only is told by itself: it stands for one Julia
# type (`type_known`). One that mentions a traced array's or a stand-in's type stands for some
# type of a kind, and is told only where it is the very type of a value held:
# - a tuple's type is its elements' types;
# - a named tuple's field type must be the type of the value the field holds, or `Union{Nothing,T}`
#   of it;
# - another type's parameter must be the type of the value in a field declared with it (`a::T`) or
#   with `Union{Nothing,T}`. Julia's parameter is then that value's type (no union made from it
#   that the trace makes one type is made: `collapses`, `apply_type`). A parameter that is a union
#   (`Wrap{Union{F,Some{F}}}(A)`: nothing decides the other arm), a tag, an optional or empty
#   field (`Pending{typeof(A)}(nothing)`), a field of another declared type (`payload::Any`) or of
#   a type made from it (`Vector{T}`) does not.
function type_told_by_parts(@nospecialize(x))
    T = typeof(x)
    for i in 1:nfields(x)
        isdefined(x, i) || continue
        v = getfield(x, i)
        (
            has_identity(v) ||
            v isa Type ||
            !type_object_represented(typeof(v)) ||
            type_told_by_parts(v)
        ) || return false
    end
    T <: Tuple && return true
    held_type(i) = isdefined(x, i) ? typeof(getfield(x, i)) : nothing
    # (`D` is `P` or `Union{Nothing,P}`)
    function optional_of(@nospecialize(D), @nospecialize(P))
        return D === P || (
            D isa Union && (
                getfield(D, :a) === Nothing && getfield(D, :b) === P ||
                getfield(D, :b) === Nothing && getfield(D, :a) === P
            )
        )
    end
    T <: NamedTuple && return all(1:nfields(x)) do i
        F = fieldtype(T, i)
        type_known(F) || (P = held_type(i); P !== nothing && optional_of(F, P))
    end
    decl = tunwrap(tname(T).wrapper)
    return all(eachindex(tparams(T))) do k
        p = tparams(T)[k]
        p isa Type || return !type_object_represented(typeof(p))
        type_known(p) && return true
        tv = tparams(decl)[k]
        any(i -> held_type(i) === p && optional_of(tfieldtypes(decl)[i], tv), 1:nfields(x))
    end
end
# Does the trace tell which Julia type `T` stands for? (Every type that mentions no traced array
# or stand-in type; one made from traced numbers and enums stands for one, `type_stood_for`.)
type_known(@nospecialize(T)) = !type_object_represented(T) || type_stood_for(T) !== nothing
# The Julia type a value stands for, as far as the trace tells it: traced numbers and enums stand
# for numbers and enums (`type_stood_for`); a part that stands for some type of a kind (a traced
# array's type) is kept. (A type of Reactant's that the program names itself is taken as the type
# it stands for: a program asking whether it is traced gets the trace's answer.)
function represented_type(@nospecialize(T))
    t = type_stood_for(T)
    t === nothing || return t
    return map_type(represented_type, T)
end
# `T` made again of `g` of each type it is made of (a union's arms, the parameters)
function map_type(g::G, @nospecialize(T)) where {G}
    T isa Union && return Union{g(getfield(T, :a)),g(getfield(T, :b))}
    (T isa DataType && !isempty(tparams(T))) || return T
    ps = tparams(T)
    qs = Any[q isa Type ? g(q) : q for q in ps]
    all(k -> qs[k] === ps[k], eachindex(ps)) && return T
    return try
        T <: Tuple ? Tuple{qs...} : tname(T).wrapper{qs...}
    catch
        T
    end
end
# A type a value of `T` may stand for: a traced array taken as an array (it may stand for a range
# too). Not what it stands for: a representative, to check an answer on.
function representative_type(@nospecialize(T))
    return if (T isa DataType && T <: Reactant.TracedRArray && length(tparams(T)) == 2)
        Array{tparams(T)[1],tparams(T)[2]}
    else
        map_type(representative_type, T)
    end
end

# What the program is handed: a compiled call's result, a callback's arguments, what a builtin
# reads out of a place (`READS`: compiled code may have put storage there, in a holder the
# program gave it), an element a splat takes out of an array (`apply_iterate`), a
# global's value (`register_root!`, a root already too). Marked storage in it
# is rejected (`I.diverged`: a join left it out after one path changed it; its contents depend
# on the condition, which no merge decided). Storage in it (a traced value too) that the paths
# of a condition, or an attempt that may still be dropped, do not record is recorded for them
# as handed (`I.receipts`; the first record wins): a package's buffer, which the next path
# starts from as the first found it, and the join compares (`run_both!`, `omitted`); which
# dropping the attempt puts back (`Checkpoint.undo`).
# Every way the program reaches storage comes here, or to `given!`, before the program (or
# compiled code it gives the storage) can write what it reached: so the recording walk stops at
# storage that all of them record (`known`; what it holds, the program reaches by another read).
# (Storage compiled code puts in a holder it is given, and itself writes there, without the
# program reading it, is compiled code's own state.)
# While storage is marked, what is handed is walked whole: compiled code may hand marked storage
# inside a fresh object.
function handed!(I::Interp, @nospecialize(v))
    ((isempty(I.diverged) && isempty(I.receipts)) || !holds_storage(v)) && return v
    stop = isempty(I.diverged) ? (@nospecialize(x) -> known(I, x)) : nothing
    (stop !== nothing && has_identity(v) && stop(v)) && return v
    t = Snapshot(I)
    walk!(t, v, false, stop)
    any(x -> haskey(I.diverged, x), recorded_storage(t)) && throw(diverged_reached(v))
    receive!(I, t)
    return v
end
# What the program gives compiled code: its storage that no receipt records yet is recorded
# before the call writes it (an array whose memory compiled code replaced since: `known`). A
# marked argument (or an array viewing marked memory) is rejected; what marked storage it holds
# deeper, the program reached by a read, checked then.
function given!(I::Interp, args::Vector{Any})
    for a in args
        (has_identity(a) && marked(I, a)) && throw(diverged_reached(a))
    end
    isempty(I.receipts) && return nothing
    stop = @nospecialize(x) -> known(I, x)
    t = nothing
    for a in args
        (holds_storage(a) && !(has_identity(a) && stop(a))) || continue
        t === nothing && (t = Snapshot(I))
        walk!(t, a, false, stop)
    end
    t === nothing || receive!(I, t)
    return nothing
end
function receive!(I::Interp, t)
    return foreach(((starts, rc),) -> first_records!(rc, t, starts), I.receipts)
end
# (an array's mark may be its memory's: a path changed its elements, not its head)
function marked(I::Interp, @nospecialize(x))
    return haskey(I.diverged, x) || (x isa Array && haskey(I.diverged, memory_of(x)))
end
# (recorded by every open receipt or its starts; an array, with the memory it views now)
function known(I::Interp, @nospecialize(x))
    return known1(I, x) && !(x isa Array && !known1(I, memory_of(x)))
end
function known1(I::Interp, @nospecialize(x))
    return all(
        ((starts, rc),) -> recorded(rc.records, x) || any(s -> recorded(s, x), starts),
        I.receipts,
    )
end
# The values the names of the program's modules hold, their own or imported (submodules too;
# not a deprecated one).
function program_globals(I::Interp)
    vals = Any[]
    mods = collect(Module, I.modules)
    seen = IdMap{Nothing}()
    while !isempty(mods)
        M = pop!(mods)
        haskey(seen, M) && continue
        seen[M] = nothing
        for n in names(M; all=true, imported=true)
            (isdefined(M, n) && !Base.isdeprecated(M, n)) || continue
            v = getglobal(M, n)
            v isa Module ? (of_program(I, v) && push!(mods, v)) : push!(vals, v)
        end
    end
    return vals
end
# (`x` among `xs`: an array of plain data by itself or its memory, whose elements hold no
# storage)
function among(xs::IdMap, @nospecialize(x))
    return haskey(xs, x) || (x isa ArrayLike && haskey(xs, memory_of(x)))
end
# Does a global of the program reach storage among `xs`, walked whole?
function global_reaches(I::Interp, xs::IdMap{Nothing})
    return reaches((x, _) -> among(xs, x), nothing, program_globals(I); enter=may_lead(xs))
end
# Which of `xs` (traced values) a global of the program reaches, walked whole: a holder the
# interpreter has not seen (the program reached it through compiled code), which a snapshot's
# count of holders (`refs`) leaves out.
function globally_held(I::Interp, xs::IdMap{Nothing})
    found = IdMap{Nothing}()
    isempty(xs) && return found
    reaches(
        (x, _) ->
            (among(xs, x) && (found[haskey(xs, x) ? x : memory_of(x)] = nothing); false),
        nothing,
        program_globals(I);
        enter=may_lead(xs),
    )
    return found
end
# (a walk for `among(xs, _)` enters a value only if what its places are declared to hold may lead
# to one of `xs`: to a value of the type of one, or to an array of the element type of a memory
# among them. `place`'s places, as declared: an array's or a memory's elements, else the
# fields. A declaration that is not a concrete type, or a union of them, may lead anywhere; a
# traced value, plain data and what `opaque` names are not entered)
function may_lead(xs::IdMap{Nothing})
    kinds = IdSet{Any}(typeof(x) for (x, _) in xs)
    elts = IdSet{Any}(tparams(typeof(x))[2] for (x, _) in xs if x isa GenericMemory)
    memo = IdDict{Any,Bool}()
    return function (@nospecialize(x), s::Bool)
        T = typeof(x)
        r = get(memo, T, nothing)
        r === nothing || return r::Bool
        return memo[T] = leads(T, kinds, elts)
    end
end
function leads(@nospecialize(T), kinds::IdSet{Any}, elts::IdSet{Any})
    seen = IdSet{Any}()
    todo = declared_places(T)
    while !isempty(todo)
        D = pop!(todo)
        D in seen && continue
        push!(seen, D)
        D isa Union && (append!(todo, tunion_parts(D)); continue)
        D <: OpaqueType && continue
        (D isa DataType && isconcretetype(D)) || return true
        (D in kinds || (D <: ArrayLike && declared_places(D)[1] in elts)) && return true
        (isbitstype(D) || D <: Traced) && continue
        append!(todo, declared_places(D))
    end
    return false
end
function declared_places(T::DataType)
    return if T <: Array
        anys(tparams(T)[1])
    elseif T <: GenericMemory
        anys(tparams(T)[2])
    elseif T <: Core.SimpleVector
        anys(Any)
    else
        collect(Any, tfieldtypes(T))
    end
end
# (is a traced value defined in the block the outermost open region is placed in: made before
# the region, and so defined after it? One an arm made, or a closed region, is not. A rolled
# attempt's own values are in its region; what was emitted before it opened stays in place
# when the attempt is dropped, as `rollback!` erases no op of that block)
function defined_outside(I::Interp, @nospecialize(w))
    v = w.mlir_data
    (v isa IR.Value && I.scopes[1].outer !== nothing) || return false
    return defining_block(v).ptr == I.scopes[1].outer.ref.ptr
end
function diverged_reached(@nospecialize(v))
    return Unsupported("a $(describe(typeof(v))) reaches storage that \
one path of traced control flow changed and no name held past it; its contents after the \
join depend on the condition")
end
# A mutable value reached through a global is not reachable from the frames: it is recorded as
# a root, and so is what it reached as the first snapshot records it (one of them may be
# detached from it and reached again another way). Found only now, the interpreter has not
# written to them yet, so their present contents are what every earlier snapshot would have recorded
# (a memory by its data, `memory_of`: another name of memory a snapshot recorded is that record):
# inside traced control flow, the program's own code that could write them is interpreted or
# rejected (`must_see`, `adapted_function`, `:leaf_mine`), except functions of the program
# inside containers given to another package's method and methods compiled code
# dispatches to, which are compiled code's. Where the program wrote them before, through
# an alias that died or one compiled code handed it, an older record wins over this one: the
# path's (`Omitted`, `prefer!`), the receipts' (`Receipts`).
function register_root!(I::Interp, @nospecialize(v))
    if isbits(v) || opaque(v) || (v isa Function && issingletontype(typeof(v)))
        # (nothing to snapshot; what compiled code may read through it is still the trace's)
        of_trace(v, false) && (I.globals_represented = true)
        return v
    end
    # (what it reaches now, a root or not: compiled code may have put marked storage in it; what
    # the receipts do not record yet, as it is before the program writes it)
    handed!(I, v)
    if !haskey(I.roots, v)
        s1 = isempty(I.snaps) ? nothing : I.snaps[1]::Snapshot
        # (inside a region, a traced value that no earlier state recorded: compiled code put it
        # where the global holds it, made inside a condition or a loop perhaps, where it is not
        # defined after the join. Checked before any snapshot records it: a rejection, which a
        # rolled attempt recovers from, leaves the snapshots that outlive the attempt as they
        # were)
        if s1 !== nothing && !isempty(I.scopes)
            t = Snapshot(I)
            walk!(t, v, false, @nospecialize(x) -> recorded(s1, x))
            for w in t.traced
                defined_outside(I, w) ||
                    throw(Unsupported("a $(describe(typeof(v))) read from \
a global inside traced control flow reaches a traced value no earlier state \
of the program held (compiled code put it there; one made inside the \
condition or loop is not defined after it)"))
            end
        end
        # (a snapshot taken before records it as it is now: as it was, unless the path changed
        # what it reaches since (a traced value updated in place, compiled code's own write);
        # older records correct that where the path began (`prefer!`, `adopt_omitted!`). A
        # memory it recorded already, under another name, it keeps as it was)
        for s in I.snaps
            walk!(s::Snapshot, v, true)
        end
        # Its roots are what it reached then, as the first of those snapshots records it: what
        # the path wrote since into memory recorded under another name is the path's.
        found = IdMap{Nothing}()
        s = s1 === nothing ? (t = Snapshot(I); walk!(t, v, false); t) : s1
        recorded_reach!(found, s, v)
        for x in Iterators.flatten((anys(v), keys(found)))
            haskey(I.roots, x) || (I.roots[x] = nothing)
        end
    end
    I.globals[v] = nothing
    return v
end
