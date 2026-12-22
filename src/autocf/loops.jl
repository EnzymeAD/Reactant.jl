# ---------------------------------------------------------------------------------------------
# Traced loops
# ---------------------------------------------------------------------------------------------

# One attempt at tracing a loop: what it was entered with, the layout of its header, and what
# the body showed. The steps of `trace_loop_cf!` below all work on this.
mutable struct LoopTrace
    I::Interp
    fr::Frame
    kn::Knowledge
    cp::Checkpoint          # checkpoint taken at entry
    entry::PathState
    es::Snapshot            # the state at entry
    forinfo::Union{Nothing,NamedTuple}  # a counted `for`: its bounds and statements
    natural_exit::Int
    stop::Int               # where the enclosing path stops (a join)
    slots::Vector{Any}
    assigned::BitSet        # locals the loop assigns
    oid::Any                # object => stable id across attempts
    att::Union{Nothing,Attempt}     # the Attempt, once the layout is known
    hs::Union{Nothing,Snapshot}     # the state at the loop header, after `install!`
    # layout of the header
    arrs::Vector{Any}       # wrappers carried by identity (arrays, numbers updated in place)
    nlocs::Vector{Tuple{Any,Int}}       # reassigned places that hold numbers
    nlocset::Set{Tuple{UInt,Int}}
    candset::Set{Tuple{UInt,Int}}       # places that hold numbers, not (known to be) reassigned
    wgroups::IdMap{Vector{Int}}    # entry wrapper => the groups it was split into
    fresh::Vector{Any}      # per group: the wrapper its places hold at the header
    fgroup::IdMap{Int}
    ginit::Vector{IR.Value}
    leafgroup::Vector{Vector{Int}}
    gmembers::Vector{Vector{Tuple{Int,Int}}}
    inits::Vector{IR.Value}
    types::Vector{IR.Type}
    hargs::Vector{IR.Value}     # the header's values, in header order (`install!`)
    function LoopTrace(I, fr, kn, cp, entry, forinfo, natural_exit, stop, assigned, oid)
        return new(
            I,
            fr,
            kn,
            cp,
            entry,
            entry.sx,
            forinfo,
            natural_exit,
            stop,
            fr.slots,
            assigned,
            oid,
            nothing,
            nothing,
        )
    end
end

# Which wrappers and places the header carries, and how reassigned places are grouped.
function header_layout!(lt::LoopTrace)
    (; I, fr, kn, es, slots, assigned, oid) = lt
    arrs = Any[
        w for w in es.traced if
        region_state(I, w) && (w isa TracedRArray || haskey(kn.carried, w))
    ]
    nlocs = Tuple{Any,Int}[]
    nlocset = Set{Tuple{UInt,Int}}()
    candset = Set{Tuple{UInt,Int}}()        # hold numbers, not (known to be) reassigned
    for (x, saved) in es.objs
        (x isa Traced || haskey(es.ssaarrays, x)) && continue
        get(es.slotarrays, x, fr) === fr || continue      # callers' locals cannot change
        for i in 1:length(saved::Vector{Any})
            (has_number_leaf(saved[i]) && writable_location(x, i)) || continue
            key = (oid(x), i)
            if ((x === slots && i in assigned) || key in kn.rldyn)
                push!(nlocs, (x, i))
                push!(nlocset, key)
            else
                push!(candset, key)
            end
        end
    end
    # Reassigned locations that hold the same number at entry, and bring back equal values,
    # share one fresh wrapper and one carried value.
    groupof = Dict{Tuple{UInt,Any},Int}()
    wgroups = IdMap{Vector{Int}}()     # entry wrapper => the groups it was split into
    fresh = Any[]
    fgroup = IdMap{Int}()
    ginit = IR.Value[]
    leafgroup = Vector{Vector{Int}}(undef, length(nlocs))
    gmembers = Vector{Tuple{Int,Int}}[]
    for (k, (x, i)) in enumerate(nlocs)
        ws = leaf_wrappers(es.objs[x][i])
        leafgroup[k] = Int[]
        for (j, w) in enumerate(ws)
            # in the first iteration this location is the number `w` itself
            haskey(kn.carried, w) &&
                throw(Unsupported("$(location_name(es, x, i)): a traced \
number that is updated in place in a traced loop in `$(fr.meth.name)` is \
held in a place that the loop also reassigns"))
            gkey = (oid(w), get(kn.classes, (oid(x), i, j), 0))
            g = get!(groupof, gkey) do
                push!(ginit, w.mlir_data::IR.Value)
                push!(gmembers, Tuple{Int,Int}[])
                push!(get!(() -> Int[], wgroups, w), length(ginit))
                length(ginit)
            end
            push!(leafgroup[k], g)
            push!(gmembers[g], (k, j))
        end
    end
    inits = IR.Value[IR.Value[w.mlir_data for w in arrs]; ginit]
    types = IR.Type[IR.type(v) for v in inits]
    lt.arrs, lt.nlocs, lt.nlocset, lt.candset, lt.wgroups = arrs,
    nlocs, nlocset, candset,
    wgroups
    lt.fresh, lt.fgroup, lt.ginit, lt.leafgroup, lt.gmembers = fresh,
    fgroup, ginit, leafgroup,
    gmembers
    lt.inits, lt.types = inits, types
    return lt
end

# Puts the header's values into the program state: carried wrappers get the block arguments,
# reassigned places get fresh wrappers (one per group).
function install!(lt::LoopTrace, args::Vector{IR.Value})
    (; es, arrs, nlocs, fresh, fgroup, ginit, leafgroup) = lt
    lt.hargs = args
    for (k, w) in enumerate(arrs)
        # (a carried wrapper gets its header value: that is not an update in place)
        set_data!(lt.I, w, args[k])
    end
    resize!(fresh, length(ginit))
    fill!(fresh, nothing)
    empty!(fgroup)
    for (k, (x, i)) in enumerate(nlocs)
        j = Ref(0)
        write_at!(
            x,
            i,
            rebuild(es.objs[x][i]) do w
                g = leafgroup[k][j[] += 1]
                if fresh[g] === nothing
                    fresh[g] = typeof(w)((), args[length(arrs) + g])
                    fgroup[fresh[g]] = g
                    push!(lt.I.region_values, fresh[g])
                end
                fresh[g]
            end,
        )
    end
    return nothing
end

# Numbers assigned in place since the header: by interpreted code (recorded), or by compiled
# code (seen as a changed value).
function scan_inplace!(lt::LoopTrace, chs)
    (; kn, att, es, fgroup) = lt
    note = function (w)
        if haskey(kn.carried, w)
        elseif haskey(fgroup, w)
            att.fmut[fgroup[w]] = true
        elseif haskey(es.objs, w)
            kn.carried[w] = nothing
            att.resplit[] = true
        else
            att.wr[w] = nothing     # (made at the header: the index of a `for`)
        end
        return nothing
    end
    for c in chs
        (c.obj isa TracedRNumber && is_mlir_field(c)) && note(c.obj)
    end
    for (w, _) in att.wr
        note(w)
    end
    return nothing
end

# An array of the entry state that the body froze (a join in the body made it possibly the same
# array as another) may, in a later iteration, be updated in place by statements that this
# iteration ran before the join. The loop is traced again with it frozen from the start.
function body_frozen!(lt::LoopTrace)
    (; I, att, entry, hs) = lt
    check_frozen(I)
    for (w, _) in I.frozen
        (w isa TracedRArray && !haskey(entry.frozen, w) && haskey(hs.objs, w)) || continue
        freeze_at_entry!(att, w)
        att.resplit[] = true
    end
    return nothing
end

# Where a path that reaches statement `X` goes: past the jumps forward (a `break` is a jump to
# where the loop's test leads), so that the places a loop is left from are named alike; not
# past `stop`, where the enclosing path joins, nor back (a loop's own jump to its header).
function exit_stmt(code, X::Int, stop::Int)
    while X != stop && code[X] isa Core.GotoNode && code[X].label > X
        X = code[X].label
    end
    return X
end
# A path leaves the loop at statement `X`.
function arrive!(lt::LoopTrace, X::Int)
    (; I, fr, att, hs) = lt
    X = exit_stmt(fr.code, X, lt.stop)
    body_frozen!(lt)
    scan_inplace!(lt, changes(hs))
    haskey(att.arrivals, X) || (push!(att.exitorder, X); att.arrivals[X] = PathState[])
    push!(att.arrivals[X], arrival(lt, X))
    return nothing
end
# The state at an exit, with what the header held, or compiled code handed the attempt
# (`Checkpoint.undo`), that the exit does not (`omitted`): the exits' join treats it as a
# condition's does (`adopt_omitted!`).
function arrival(lt::LoopTrace, X::Int)
    p = capture(lt.I, lt.fr, X)
    return with_omits(p, omitted(lt.I, p.sx, lt.hs::Snapshot, nothing, lt.cp.undo))
end
# Storage compiled code first handed the body, which the body changed (`Attempt.recvchg`, seen
# at a back edge): the natural exit has it as handed after no trip, as the body left it after
# one. Where no name the exit holds reaches it, it is left out as dead storage is
# (`left_out!`).
function changed_receipts!(lt::LoopTrace)
    (; I, att, natural_exit) = lt
    nat = att.arrivals[natural_exit][1]
    dropped = IdMap{Nothing}()
    traced = IdMap{Nothing}()
    for (x, _) in att.recvchg
        recorded(nat.sx, x) || ((x isa Traced ? traced : dropped)[x] = nothing)
    end
    left_out!(I, dropped, traced)
    return nothing
end
# (the exit before any trip: what the body holds, at `pc`, that the exit does not, as it is)
function zero_trips(I::Interp, p::PathState, pc::Int, X::Int)
    return with_omits(p, omitted(I, p.sx, snapshot(I, pc, nothing, X)))
end

# What one back edge showed, while it is being looked at.
struct Rebinding
    new::Any                            # the array the places now hold
    places::Vector{Tuple{Any,Int,Bool}} # the places that rebind it: (x, i, top)
end
struct EdgeAnalysis
    lt::LoopTrace
    rebound::IdMap{Rebinding}   # array at the header => what the back edge brings instead
    rev::IdMap{Any}             # (and back)
    ys::Vector{Any}             # per group of carried numbers: the value it comes back with
    classes::Vector{Vector{Any}}  # per group: the distinct (value, wrapper) that came back
    hostchg::Vector{Change}     # host state that differs
end
function EdgeAnalysis(lt::LoopTrace)
    return EdgeAnalysis(
        lt,
        IdMap{Rebinding}(),
        IdMap{Any}(),
        Vector{Any}(nothing, length(lt.ginit)),
        [Any[] for _ in 1:length(lt.ginit)],
        Change[],
    )
end
# Has the attempt learnt that the entry state is too narrow (it is traced again)?
retry_needed(att::Attempt) = att.resplit[] || !isempty(att.widen) || !isempty(att.entryfill)
function widen!(att::Attempt, x, i, v)
    return any(w -> w[1] === x && w[2] == i, att.widen) || push!(att.widen, (x, i, v))
end
# A place whose value cannot be carried around the loop as it is: a local whose value after one
# iteration differs only in host numbers (at any depth of tuples, named tuples and structs) is
# traced again from an entry value with those numbers traced (`Promoted`); any other local
# as possibly undefined after the loop (defined on the paths that assign it); any other place
# is rejected, with the message `why()`.
function not_carried!(
    why,
    att::Attempt,
    x,
    i::Int,
    isslot::Bool,
    @nospecialize(old),
    @nospecialize(new)=nothing,
)
    # (a local captured by a closure, in a `Core.Box`, has its numbers promoted as a local's;
    # it cannot be left undefined)
    if (isslot || x isa Core.Box) &&
        new !== nothing &&
        promote_changed(old, new; promote=unbound_like) !== nothing
        widen!(att, x, i, Promoted(new))
        return nothing
    end
    isslot || throw(Unsupported(why()))
    old === CONDUNDEF || widen!(att, x, i, CONDUNDEF)
    return nothing
end
# (the entry value of a local is to become `promote_changed(entry value, new)`)
struct Promoted
    new::Any
end
# `old`, the value of a local at the loop header, with each host number that `new`, its value
# after one iteration, holds otherwise (a traced number, another number of its type) made a
# traced one; part by part through tuples, named tuples and structs, as a merge (a struct only
# where its field can hold the traced number). `nothing` when no number is promoted, or when a
# struct's field or a named tuple's declaration cannot hold the traced number. Other parts are
# kept: the next attempt looks at them again.
# (`promote`: what to make of a host number; `unbound_like`, to ask only whether it would work,
# without making operations.)
function promote_changed(@nospecialize(old), @nospecialize(new); promote=promote_number)
    (old === new || old === UNDEF) && return nothing
    promotes_with(old, new) && return promote(old)
    alike_values(old, new) || return nothing
    po, pn = places(old), places(new)
    same_places(po, pn) || return nothing
    vals = Any[
        (r = promote_changed(po[k], pn[k]; promote)) === nothing ? po[k] : r for
        k in eachindex(po)
    ]
    all(k -> vals[k] === po[k], eachindex(po)) && return nothing
    # (a named tuple keeps the Julia type of the entry value: each field is declared as it was,
    # or as a type that stands for that and holds the traced number, `TracedRNumber{Int}` for
    # `Int`; `NamedTuple{(:k,),Tuple{Any}}` stays one)
    if old isa NamedTuple
        fts = Any[
            field_type_holding(vals[k], fieldtype(typeof(old), k)) for k in eachindex(vals)
        ]
        any(isnothing, fts) && return nothing
        return new_struct(NamedTuple{tparams(typeof(old))[1],Tuple{fts...}}, vals)
    end
    (old isa Tuple || old isa Core.SimpleVector) ||
        all(
            k -> vals[k] === UNDEF || vals[k] isa fieldtype(typeof(old), k), eachindex(vals)
        ) ||
        return nothing
    return with_parts(old, vals)
end

# What a back edge brings to the header: the values of the carried wrappers and of the
# reassigned places, in header order; `nothing` when it showed the entry state was too narrow
# (recorded in the attempt). The phases are in this order because each needs the state the
# earlier ones accepted.
function back_edge_yields!(lt::LoopTrace)
    chs = inspect_edge!(lt)
    chs === nothing && return nothing
    ea = EdgeAnalysis(lt)
    record_group_yields!(ea)
    retry_needed(lt.att) && return nothing
    inspect_other_changes!(ea, chs)
    retry_needed(lt.att) && return nothing
    resolve_array_rebindings!(ea)
    retry_needed(lt.att) && return nothing
    ops = edge_operands(ea)
    host_edge!(ea, ops)
    return ops
end
# The host changes this back edge leaves, and what their new values reach that the header does
# not record, as the edge leaves it (storage the body made): the path through the loop test
# keeps them (`keep_host_changes!`), not what the last path traced left. The single trace
# leaves one host state (`@trace`): every back edge must leave the same, or there is none to
# keep.
#
# Kept storage that holds a header value this edge brings another value for is rejected: after
# the loop that value stands for the last one brought, and Julia's storage holds the one it
# saved. Found by identity where the body may have updated it in place first (an array a place
# was rebound to; the header's wrapper of a number the edge brings another wrapper for), else by
# its data (`moved`).
function host_edge!(ea::EdgeAnalysis, ops::Vector{IR.Value})
    lt = ea.lt
    (; I, att, fr, hs, hargs) = lt
    mine = ea.hostchg
    moved = Set{Ptr{Cvoid}}(hargs[k].ref.ptr for k in eachindex(ops) if ops[k] != hargs[k])
    t = Snapshot(I)
    for c in mine
        c.key === :contents && continue
        v = kept_value(c)
        walk!(t, v, false, @nospecialize(x) -> recorded(hs, x))
        reaches(
            (x, _) ->
                x isa Traced && (
                    haskey(ea.rebound, x) ||
                    replaced_number(ea, x) ||
                    (d = x.mlir_data) isa IR.Value && d.ref.ptr in moved
                ),
            v,
            (),
        ) && host_reject(
            lt,
            mine,
            "$(locname(hs, c)) changes in a traced loop and \
holds a value the loop carries, which the loop then changes (after the loop it \
would hold the last value)",
        )
    end
    att.host[] === nothing && (att.host[] = (mine, t); return nothing)
    (first, reach) = att.host[]
    (
        length(mine) == length(first) &&
        all(c -> any(d -> same_change(c, d), first), mine) &&
        same_records(t, reach)
    ) && return nothing
    return host_reject(
        lt,
        vcat(first, mine),
        "the back edges of a traced loop in `$(fr.meth.name)` \
leave different host state, and the loop is traced once: \
$(join(host_change_names(hs, vcat(first, mine)), ", "))",
    )
end
# (under `host_changes=:error` any host change is the reason)
function host_reject(lt::LoopTrace, chs, why::String)
    throw(lt.I.host_changes === :error ? host_changes_error(lt, chs) : Unsupported(why))
end
# (is `x` the header's wrapper of a group of numbers that this edge brings another wrapper for?)
function replaced_number(ea::EdgeAnalysis, @nospecialize(x))
    g = get(ea.lt.fgroup, x, 0)
    return g != 0 && any(q -> q[2] !== x, ea.classes[g])
end
# (the value a host change puts in place: of an array moved to other memory, the memory)
function kept_value(c::Change)
    return c.key === :storage ? memory_of(getfield(getfield(c.new, 1), :mem)) : c.new
end
function host_changes_error(lt::LoopTrace, chs)
    return Unsupported(
        "host state changes in the body of a \
traced loop in `$(lt.fr.meth.name)`, which is traced once: \
$(join(host_change_names(lt.hs, chs), ", ")) (`host_changes=:warn` keeps the values of the \
one trace, as `@trace` does)"
    )
end
function same_change(a::Change, b::Change)
    return a.obj === b.obj &&
           a.key == b.key &&
           (a.key === :contents ? same_array_bits(a.new, b.new) : a.new === b.new)
end
function same_records(a::Snapshot, b::Snapshot)
    all(RECORD_FIELDS) do field
        ra, rb = getfield(a, field), getfield(b, field)
        length(ra) == length(rb) &&
            all(((x, r),) -> haskey(rb, x) && same_record(field, r, rb[x]), ra)
    end
end

# The handlers, the wrappers written or frozen in the body: the changes since the header, or
# `nothing` when the attempt must be traced again.
function inspect_edge!(lt::LoopTrace)
    (; I, fr, att, entry, hs) = lt
    fr.handlers == entry.handlers || throw(
        Unsupported("a traced loop in `$(fr.meth.name)` changes the exception handlers")
    )
    body_frozen!(lt)
    att.resplit[] && return nothing
    chs = changes(hs)
    for c in chs        # (a value the header does not carry, `region_state`)
        (is_mlir_field(c) && !region_data(I, c.old)) &&
            throw(Unsupported("a traced loop in a \
callback that compiled code traces into a function of its own changes a traced \
value of the function around it (reached through a global of the program); the \
loop cannot carry it"))
    end
    scan_inplace!(lt, chs)
    rs = lt.cp.undo.records
    for field in RECORD_FIELDS, (x, r) in getfield(rs, field)
        unchanged(field, x, r) || (att.recvchg[x] = nothing)
    end
    for (w, _) in I.frozen
        haskey(entry.frozen, w) || (att.backfrozen[w] = nothing)
    end
    return chs
end

# A location without traced numbers: old value at the header, new value now.
function compare_other!(
    ea::EdgeAnalysis,
    x,
    i::Int,
    isslot::Bool,
    @nospecialize(old),
    @nospecialize(new),
    top::Bool,
)
    (; att, hs) = ea.lt
    old === new && return nothing
    what = location_name(hs, x, i)
    # (a traced number the body assigns first: Julia's place holds one before the loop too, not
    # specified. The storage gets zeros at entry.)
    if old === UNDEF && new isa TracedRNumber && !isslot && contents_for(x, i) !== nothing
        any(y -> y === x, att.entryfill) || push!(att.entryfill, x)
        return nothing
    end
    if old === UNDEF || old === CONDUNDEF || new === UNDEF || new === CONDUNDEF
        return not_carried!(att, x, i, isslot, old) do
            "$(what) is assigned or cleared in a traced loop (it would be defined only after \
            some iterations)"
        end
    end
    if old isa TracedRArray && new isa TracedRArray && same_traced_kind(old, new)
        rb = get(ea.rebound, old, nothing)
        if rb !== nothing && rb.new !== new
            throw(Unsupported("$(what): an array held in several places is \
                rebound differently in a traced loop"))
        end
        if haskey(ea.rev, new) && ea.rev[new] !== old
            throw(Unsupported("$(what): two loop-carried arrays become the same \
                array in a traced loop (aliasing cannot be represented)"))
        end
        if haskey(hs.objs, new)
            throw(Unsupported("$(what) is rebound in a traced loop to an array \
                that already existed before the loop (after the loop the two \
                would be the same array; aliasing cannot be represented)"))
        end
        rb === nothing && (rb = ea.rebound[old] = Rebinding(new, Tuple{Any,Int,Bool}[]))
        ea.rev[new] = old
        push!(rb.places, (x, i, top))
        return nothing
    end
    # A local whose numbers change (at any depth of tuples, named tuples and structs that can
    # hold traced numbers): carried with them traced. (What a part of a local's value does is
    # decided at the local: `Mismatch`.)
    if (isslot || x isa Core.Box) &&
        promote_changed(old, new; promote=unbound_like) !== nothing
        top || throw(Mismatch())
        widen!(att, x, i, Promoted(new))
        return nothing
    end
    # (a local captured by a closure, in a `Core.Box`, is a local: what it holds is not host
    # state, and it is not carried)
    (top && x isa Core.Box) && throw(Unsupported("$(what): a local captured by a closure \
        changes in a traced loop ($(describe(typeof(old))) before the loop, $(describe(typeof(new))) after one \
        iteration)"))
    if promotes_with(old, new) && !(new isa Traced)
        top || throw(Unsupported("$(what): a host number inside an immutable value changes \
            in a traced loop"))
        push!(ea.hostchg, Change(x, i, old, new))
        return nothing
    end
    To = typeof(old)
    if To === typeof(new) && value_aggregate(old)
        prs = paired_parts(old, new)
        if prs !== nothing
            for (o, n) in prs
                compare_other!(ea, x, i, isslot, o, n, false)
            end
            return nothing
        end
        (isslot && !top) && throw(Mismatch())
        return not_carried!(
            () -> "$(what): a field of $(describe(To)) becomes assigned in a traced loop",
            att,
            x,
            i,
            isslot,
            old,
        )
    end
    (isslot && !top) && throw(Mismatch())
    if contains_traced(new) || contains_traced(old)
        return not_carried!(att, x, i, isslot, old) do
            "$(what) changes representation in a traced loop ($(describe(typeof(old))) before the \
            loop, $(describe(typeof(new))) after one iteration)"
        end
    end
    top || throw(Unsupported("$(what): host value inside an immutable value \
        changes in a traced loop"))
    # (a local's value is the loop's, not host state: one that changes and was not carried
    # above is not known after the loop or in the next iteration, whatever `host_changes`. Only
    # host state, the fields of objects and globals, may keep it.)
    isslot && return not_carried!(att, x, i, isslot, old) do
        "$(what) changes in a traced loop in a way that cannot be carried ($(describe(typeof(old))) \
        before the loop, $(describe(typeof(new))) after one iteration)"
    end
    push!(ea.hostchg, Change(x, i, old, new))
    return nothing
end

# A location that holds traced numbers: the same shape must come back (`Mismatch` if not).
# Appends, in header order, each number's value to `out` and the wrapper it came in to `yo`
# (`nothing`: a host number, made a constant).
function compare_leaves!(
    ea::EdgeAnalysis,
    out::Vector{IR.Value},
    yo::Vector{Any},
    x,
    i::Int,
    isslot::Bool,
    @nospecialize(old),
    @nospecialize(new)
)
    if old isa TracedRNumber
        if new isa typeof(old)
            push!(yo, new)
            push!(out, new.mlir_data::IR.Value)
        elseif promotes_with(new, old)
            push!(yo, nothing)
            push!(out, promote_number(new).mlir_data)
        else
            throw(Mismatch())
        end
    elseif has_number_leaf(old)
        # (a tuple or named tuple whose type stands, exactly, for the same Julia type pairs too:
        # `(st[1] + i, 1)` brings a host number back to a place where the header holds a traced
        # one)
        prs = paired_parts(old, new)
        if prs === nothing &&
            (
                (old isa Tuple && new isa Tuple) ||
                (old isa NamedTuple && new isa NamedTuple)
            ) &&
            (t = type_stood_for(typeof(old))) !== nothing &&
            t === type_stood_for(typeof(new))
            pa, pb = places(old), places(new)
            prs = Tuple{Any,Any}[(pa[k], pb[k]) for k in eachindex(pa)]
        end
        prs === nothing && throw(Mismatch())
        for (o, n) in prs
            compare_leaves!(ea, out, yo, x, i, isslot, o, n)
        end
    else
        compare_other!(ea, x, i, isslot, old, new, false)
    end
    return nothing
end

# Is `x` the slots of the frame `fr` (the places of its locals), in the snapshot `s`? (`s` also
# holds the slots of the frames that called it.)
is_local(s::Snapshot, fr::Frame, @nospecialize(x)) = get(s.slotarrays, x, nothing) === fr

# The reassigned places that hold numbers: the value each group comes back with. Distinct
# (value, wrapper) yields per group: places that bring back different wrappers are different
# numbers afterwards, whatever their values (the group is split: `kn.classes`).
function record_group_yields!(ea::EdgeAnalysis)
    (; fr, kn, att, hs, oid, nlocs, leafgroup) = ea.lt
    (; ys, classes) = ea
    yo = Any[]
    for (k, (x, i)) in enumerate(nlocs)
        isslot = is_local(hs, fr, x)
        old = hs.objs[x][i]
        old === SKIP && internal("a reassigned place is not part of the loop header state")
        new = place(x, i)
        yk = IR.Value[]
        empty!(yo)
        try
            compare_leaves!(ea, yk, yo, x, i, isslot, old, new)
        catch e
            e isa Mismatch || rethrow()
            not_carried!(att, x, i, isslot, old, new) do
                "$(location_name(hs, x, i)) changes representation in a traced loop \
                ($(describe(typeof(old))) at the loop header, $(describe(typeof(new))) after one iteration)"
            end
            continue
        end
        # one value comes back for each number the header gave this place
        length(yk) == length(yo) == length(leafgroup[k]) || internal("a back edge brings \
            $(length(yk)) numbers to $(location_name(hs, x, i)), which has \
            $(length(leafgroup[k])) at the loop header")
        for (j, y) in enumerate(yk)
            g = leafgroup[k][j]
            yo[j] === nothing || (att.gy[g][yo[j]] = nothing)
            ys[g] === nothing && (ys[g] = y)
            c = findfirst(q -> q[1] == y && q[2] === yo[j], classes[g])
            c === nothing && (push!(classes[g], (y, yo[j])); c = length(classes[g]))
            if c > 1
                # this location no longer holds the same number as the first of its
                # group: carry it apart (with those that agree with it)
                key = (oid(x), i, j)
                kn.classes[key] = (get(kn.classes, key, 0), c)
                att.resplit[] = true
            end
        end
    end
    return nothing
end

# The other changes since the header: places not reassigned as numbers, contents of arrays of
# plain data; a place found to hold a number is carried from now on (`kn.rldyn`).
function inspect_other_changes!(ea::EdgeAnalysis, chs)
    (; fr, kn, att, hs, forinfo, slots, oid, nlocset, candset) = ea.lt
    for c in chs
        x = c.obj
        x isa Traced && continue
        if haskey(hs.ssaarrays, x)
            # a temporary computed before the loop test and used after it (an operand
            # of an unfinished call) would have to be carried like a local
            x === fr.ssa && throw(Unsupported("a traced loop in `$(fr.meth.name)` \
                tests its condition in the middle of an expression whose earlier \
                operands change from one iteration to the next"))
            continue
        end
        c.key === :length &&
            throw(Unsupported("$(locname(hs, c)) changes in a traced loop"))
        if c.key === :contents || c.key === :storage
            push!(ea.hostchg, c)
            continue
        end
        key = (oid(x), c.key)
        key in nlocset && continue
        # the loop's own iteration state is advanced by the back edge itself
        (forinfo !== nothing && x === slots && c.key == forinfo.slot) && continue
        if key in candset
            # a place that holds a number is reassigned: carry it as a value
            push!(kn.rldyn, key)
            att.resplit[] = true
            continue
        end
        isslot = is_local(hs, fr, x)
        try
            compare_other!(ea, x, c.key::Int, isslot, c.old, c.new, true)
        catch e
            (e isa Mismatch && isslot) || rethrow()    # (only a local's parts throw it)
            not_carried!(() -> "", att, x, c.key::Int, isslot, c.old, c.new)
        end
    end
    return nothing
end

# Arrays the back edge rebinds. One that gets an array that may be the same as another
# (frozen in the body): in the next iteration its array is that one, so it is frozen from the
# start (`entryfreeze`). One rebound in only some of the places that hold it: before the loop
# those places get an array of their own with the same contents (`unalias`); whether it is the
# same array as the original would depend on the trip count, so neither may be updated in place.
function resolve_array_rebindings!(ea::EdgeAnalysis)
    (; I, att, entry, hs) = ea.lt
    for (old, rb) in ea.rebound
        (haskey(I.frozen, rb.new) && !haskey(entry.frozen, old)) || continue
        freeze_at_entry!(att, old)
        att.resplit[] = true
    end
    att.resplit[] && return nothing
    # (a global of the program may hold an array no place the snapshot saw holds, through a
    # holder the program reached by compiled code only, `globally_held`: an old array, which then
    # keeps its contents (unaliased); an incoming one, which the places would share after some
    # trips only, as `compare_other!` rejects for one the header holds)
    alone = IdMap{Nothing}()
    cand = IdMap{Nothing}()
    for (old, rb) in ea.rebound
        get(hs.refs, old, 0) == length(rb.places) && (alone[old] = cand[old] = nothing)
        cand[rb.new] = nothing
    end
    held = globally_held(I, cand)
    for (old, rb) in ea.rebound
        haskey(held, rb.new) &&
            throw(Unsupported("an array is rebound in a traced loop to an \
array a global of the program holds (after the loop the two would be the same \
array after some trips only; aliasing cannot be represented)"))
    end
    for (old, rb) in ea.rebound
        (haskey(alone, old) && !haskey(held, old)) && continue
        all(p -> p[3], rb.places) || throw(Unsupported("an array that is rebound in \
            a traced loop is also held elsewhere, inside another value (aliasing cannot be \
            represented); type $(describe(typeof(old)))"))
        mine = fresh_like(old)
        push!(att.unalias, (old, mine))
        for (x, i, _) in rb.places
            widen!(att, x, i, mine)
        end
    end
    return nothing
end

# The operands of the back edge, in header order: the carried arrays (or what rebinds them),
# then one value per group of numbers.
function edge_operands(ea::EdgeAnalysis)
    arrs = ea.lt.arrs
    # (an array a place holds at the header that the back edge rebinds is carried, or the
    # rebinding is lost: one of another function, `region_state`, is not)
    if !isempty(ea.rebound)
        carried = IdMap{Nothing}()
        foreach(w -> carried[w] = nothing, arrs)
        for (old, _) in ea.rebound
            haskey(carried, old) || throw(Unsupported("a traced loop rebinds a place that \
                holds a traced array it cannot carry (one of the function around a callback \
                that compiled code traces into a function of its own)"))
        end
    end
    return IR.Value[
        IR.Value[
            (haskey(ea.rebound, w) ? ea.rebound[w].new : w).mlir_data::IR.Value for
            w in arrs
        ]
        IR.Value[y::IR.Value for y in ea.ys]
    ]
end

# Which wrappers may be one number on some iteration or on some path out of the loop.
# A header wrapper stands for the number its place held at entry or for one a back
# edge brought, which may itself stand for what another place held; the result of a
# join in the body stands for either input. Linked through any chain, alive or not.
function alias_links(lt::LoopTrace)
    (; I, att, cp, wgroups, fresh) = lt
    link = IdMap{Any}()
    find = function (a)
        while true
            b = get!(link, a, a)
            b === a && return a
            a = b
        end
    end
    join! = (a, b) -> (ra = find(a); rb = find(b); ra === rb || (link[ra] = rb); nothing)
    for (w, gs) in wgroups, g in gs
        join!(w, fresh[g])
    end
    for g in 1:length(att.gy), (o, _) in att.gy[g]
        join!(fresh[g], o)
        haskey(att.backfrozen, o) && foreach(b -> join!(o, b), keys(att.backfrozen))
    end
    for (r, o) in view(I.origins, (cp.logs.origins + 1):length(I.origins))
        join!(r, o)
    end
    return (link, find)
end

# Every number wrapper this attempt saw assigned in place must be one number on every
# iteration. Returns the written wrappers.
function check_writes!(lt::LoopTrace, link, find)
    (; fr, kn, att, entry, es, nlocs, hs, fresh, fgroup, gmembers) = lt
    for (w, _) in att.wr
        haskey(fgroup, w) && (att.fmut[fgroup[w]] = true)
    end
    written = Any[]
    append!(written, keys(att.wr), keys(kn.carried), fresh[findall(att.fmut)])
    # A number may be updated in place only if it is one number on every iteration:
    # nothing else that exists at the loop header (another place's wrapper, a number
    # held elsewhere, the caller's) may be the same number on some iteration, and it
    # was not already possibly-the-same as something when the loop was entered.
    foreach(find, written)
    headers = IdMap{Int}()
    unsure = IdMap{Nothing}()
    for (w, _) in link
        r = find(w)
        haskey(hs.objs, w) && (headers[r] = get(headers, r, 0) + 1)
        (haskey(entry.frozen, w) || haskey(att.backfrozen, w)) && (unsure[r] = nothing)
    end
    writable = w -> (r = find(w); get(headers, r, 0) <= 1 && !haskey(unsure, r))
    private = g -> writable(fresh[g])
    for g in findall(att.fmut)
        private(g) && continue
        (x, i) = nlocs[gmembers[g][1][1]]
        throw(
            Unsupported(
                "$(location_name(es, x, i)): a traced number that a traced loop in \
  `$(fr.meth.name)` reassigns is also updated in place"
            ),
        )
    end
    # the next iteration would update in place a number that some place may or may
    # not hold
    for w in written
        (haskey(fgroup, w) || writable(w)) && continue
        throw(Unsupported("a traced loop in `$(fr.meth.name)` updates in place a number \
            that may or may not be the one another place holds, depending on the \
            iteration (aliasing cannot be represented)"))
    end
    return written
end

# (for messages: at most `MAX_NAMED` places, each value shown in at most `MAX_SHOWN` characters)
const MAX_NAMED, MAX_SHOWN = 12, 60
function host_change_names(hs, chs)
    shown(v) = describe(v, MAX_SHOWN)
    names = unique!(
        String["$(locname(hs, c)) ($(shown(c.old)) -> $(shown(c.new)))" for c in chs]
    )
    return length(names) > MAX_NAMED ? vcat(names[1:MAX_NAMED], "...") : names
end
# The path through the loop test keeps the host changes seen on a back edge (`@trace`
# semantics: the body was traced once, with the first-iteration host values).
function keep_host_changes!(lt::LoopTrace, natural::PathState)
    (; I, fr, att, hs, forinfo, natural_exit) = lt
    (hostchg, reach) = att.host[] === nothing ? (Change[], nothing) : att.host[]
    if !isempty(hostchg) && I.strict > 0
        throw(
            Unsupported("host state changes in the body of a loop inside a rolled loop: \
          $(join(host_change_names(hs, hostchg), ", ")) (the rolled loop is unrolled)")
        )
    end
    (!isempty(hostchg) && I.host_changes === :error) &&
        throw(host_changes_error(lt, hostchg))
    if !isempty(hostchg)
        replay!(I, fr, natural)
        for c in hostchg
            put_place!(c.obj, c.key, c.new)
        end
        restore_all!(reach)
        # (an array moved to other memory in the body: the path through the loop test gets the
        # memory of the one trace, as just installed, and every traced value in it must be one
        # the zero-trip exit has; one made in the body would be used where it is not defined)
        # (found as the snapshots will find them: every place of every memory, `reaches`)
        for c in hostchg
            c.key === :storage || continue
            reaches(
                (v, _) -> v isa Traced && !haskey(natural.sx.objs, v), kept_value(c), ()
            ) && throw(
                Unsupported("$(locname(hs, c)) changes in a traced loop and holds traced \
              values the loop makes"),
            )
        end
        P = capture(I, fr, natural_exit; blk=natural.blk)
        # (taken again: what the old exit held or omitted that this one does not hold is
        # omitted, as a path's end omits what its start held, `omitted`)
        natural = with_omits(P, omitted(I, P.sx, natural.sx, natural.omits))
        if I.warn
            names = host_change_names(hs, hostchg)
            @warn "AutoCF: host state changed during the single trace of a traced loop \
                   body in `$(fr.meth.name)`; the loop was traced with the \
                   first-iteration values (`@trace` semantics)" changed = names
        end
    end
    haskey(att.arrivals, natural_exit) || (push!(att.exitorder, natural_exit);
    att.arrivals[natural_exit] = PathState[])
    pushfirst!(att.arrivals[natural_exit], natural)
    return nothing
end

# After the loop a fresh wrapper stands for the number its place held at entry (zero
# trips) or for one a back edge brought (one trip), which may itself stand for what
# another place held (more trips). Wrappers linked this way, through any chain of
# places whether or not those are still alive, may be one number on some paths only.
# On a path where two of them are still reachable, they are frozen; so is one that is
# linked to a number that was already frozen when the loop was entered.
# for an enclosing loop, this loop is one more source of such links
function freeze_exits!(lt::LoopTrace, link, find)
    (; I, att, entry) = lt
    for (w, _) in link
        find(w) === w || push!(I.origins, (w, find(w)))
    end
    tainted = IdMap{Nothing}()
    for (w, _) in link
        haskey(entry.frozen, w) && (tainted[find(w)] = nothing)
    end
    for ps in values(att.arrivals), p in ps
        there = IdMap{Vector{Any}}()
        for (w, _) in link
            haskey(p.sx.objs, w) && push!(get!(() -> Any[], there, find(w)), w)
        end
        for (root, ws) in there
            (length(ws) >= 2 || haskey(tainted, root)) || continue
            for w in ws
                p.frozen[w] = value_on(p.sx, w)
            end
        end
    end
    return nothing
end

# Paths that left at the same statement are unified; two exits continue to their common join.
# (Paths parked before compiled code first handed the attempt storage have it as handed,
# `received_since`; one exit alone continues as it was parked.)
function finish_exits!(lt::LoopTrace, stop::Int, guard, opened::Bool)
    (; I, fr, att) = lt
    undo = lt.cp.undo
    finals = PathState[]
    for X in att.exitorder
        ps = att.arrivals[X]
        p = ps[1]
        for q in ps[2:end]
            unify!(
                I,
                fr,
                received_since(I, p, undo),
                received_since(I, q, undo),
                X,
                false,
                History[lt.hs::Snapshot],
                undo,
            )
            p = arrival(lt, X)
        end
        push!(finals, p)
    end
    if length(att.exitorder) == 1
        replay!(I, fr, finals[1])
        fr.pc = att.exitorder[1]
        opened && close_live!(I)
        return nothing
    end
    length(att.exitorder) == 2 ||
        throw(Unsupported("a traced loop in `$(fr.meth.name)` has \
more than two exits; not supported by the prototype"))
    X1, X2 = att.exitorder
    jt = join_target(I, fr, nearest_common_pdom(postdoms(I, fr.ci), X1, X2), stop, guard)
    f1, f2 = received_since(I, finals[1], undo), received_since(I, finals[2], undo)
    # (what both exits' states record is put back before each continuation (`replay!`), as a
    # condition's start is: only that spares a receipt. What the first exit alone records, its
    # continuation may change, and the second's does not put back; what the
    # second alone records, its continuation's receipt completes the first's history with (a
    # global first read there walks it into the first's end as it is then))
    states(f) = f.omits === nothing ? Snapshot[f.sx] : Snapshot[f.sx, f.omits.records]
    starts = History[Both(states(f1), states(f2))]
    P1, P2, rc = run_both!(I, fr, jt, guard, (f1, X1, nothing), (f2, X2, nothing), starts)
    # (the common history the join compares with: the header, and what both exits record)
    return finish_paths!(I, fr, P1, P2, jt, opened, History[lt.hs::Snapshot, starts...], rc)
end

# Loop in cf form. `forinfo = (; first, ntrip, IT, slot, B)` or
# `whileinfo = (; pred0, bodystart)`.
#
# A traced wrapper is storage, known by its identity: the header carries, in the wrapper itself,
# every reachable traced array and every number wrapper that the body updates in place. A
# location (local, field, element) that the body reassigns holds a value: at the header it
# holds a fresh wrapper, carried per location. The two views of one number cannot both be
# kept, so a number that is reassigned in one place may not be updated in place.
# The body is traced once. A back edge yields the current contents of that storage and of
# those locations.
# When a back edge shows that the entry state was too narrow (a host number that changes, a
# local whose kind of value changes) the entry state is widened and the loop is traced again.
# A path that leaves the loop keeps its whole state and continues from its own block; paths
# arriving at the same statement are unified.
function trace_loop_cf!(
    I::Interp,
    fr::Frame,
    lg::LoopGuard,
    natural_exit::Int,
    stop::Int,
    guard,
    forinfo,
    whileinfo,
)
    opened = !in_scope(I)
    opened && open_scope!(I)
    pc0 = fr.pc
    nopen = length(I.receipts)
    try
        return attempts!(
            I, fr, lg, natural_exit, stop, guard, forinfo, whileinfo, opened, pc0
        )
    finally
        resize!(I.receipts, nopen)  # (an attempt left by an exception records nothing more)
    end
end
function attempts!(
    I::Interp,
    fr::Frame,
    lg::LoopGuard,
    natural_exit::Int,
    stop::Int,
    guard,
    forinfo,
    whileinfo,
    opened::Bool,
    pc0::Int,
)
    natural_exit = exit_stmt(fr.code, natural_exit, stop)
    assigned = prepare_loop_locals!(fr, lg)
    ids = IdMap{UInt}()
    oid(@nospecialize(x)) = get!(() -> UInt(length(ids) + 1), ids, x)
    kn = Knowledge()        # what attempts learn about the loop, kept across them
    lg.kn = kn
    why = ""
    for attempt in 1:attempt_limit(fr)
        nroots = length(I.roots)
        lt = begin_attempt!(I, fr, lg, kn, pc0, forinfo, natural_exit, stop, assigned, oid)
        natural = if forinfo !== nothing
            enter_counted!(lt, lg, forinfo)
        else
            enter_conditional!(lt, lg, whileinfo)
        end
        trace_body!(I, fr, lg)
        links = assess_attempt!(lt, nroots)
        if links === nothing
            why = restart!(lt, nroots)
            continue
        end
        # the attempt stands
        checkpoint_done!(I, lt.cp)
        keep_host_changes!(lt, natural)
        changed_receipts!(lt)
        freeze_exits!(lt, links...)
        I.nwhile += 1
        return finish_exits!(lt, stop, guard, opened)
    end
    throw(
        Unsupported("the entry state of a traced loop in `$(fr.meth.name)` did not settle \
      (the last attempt: $(why))")
    )
end

# Every attempt but the last learns something that later attempts keep (a widened place, a
# split group, a number found to be carried or reassigned, a new root, an array frozen or
# copied at entry), so attempts are bounded by the state the loop can reach; this limit only
# guards against a loop whose entry state does not settle for another reason (with a margin
# for the places other than locals that an attempt may learn about).
const ATTEMPT_MARGIN = 64
attempt_limit(fr::Frame) = length(fr.slots) + ATTEMPT_MARGIN

# A local assigned or re-declared inside the loop is, at the loop header, defined only after
# some iterations. Returns the slots the loop assigns.
function prepare_loop_locals!(fr::Frame, lg::LoopGuard)
    slots, code = fr.slots, fr.code
    assigned = BitSet()
    for pc in lg.set
        st = code[pc]
        if st isa Expr && st.head === :(=) && st.args[1] isa Core.SlotNumber
            push!(assigned, st.args[1].id)
            slots[st.args[1].id] === UNDEF && (slots[st.args[1].id] = CONDUNDEF)
        elseif st isa Core.NewvarNode
            slots[st.slot.id] = CONDUNDEF
        end
    end
    return assigned
end

# A checkpoint, the header layout and a fresh attempt (whose writes are recorded).
function begin_attempt!(
    I::Interp,
    fr::Frame,
    lg::LoopGuard,
    kn::Knowledge,
    pc0::Int,
    forinfo,
    natural_exit::Int,
    stop::Int,
    assigned::BitSet,
    oid,
)
    cp = checkpoint(I, fr, pc0, nothing)
    lt = LoopTrace(I, fr, kn, cp, cp.ps, forinfo, natural_exit, stop, assigned, oid)
    header_layout!(lt)
    att = Attempt(I, length(lt.ginit))
    lt.att = att
    lg.att = att
    push!(I.writes, att.wr)
    lg.sink_exit = X -> arrive!(lt, X)
    return lt
end

# Entering the loop: the header block with the carried values installed, the current block the
# body's first; returns the state of the path that leaves through the loop test.
#   counted (`for i in a:b`): a counter from zero against the trip count, index = first +
#   counter, the shape `@trace for` emits, which the loop-raising passes recognise (it also
#   cannot wrap). The test is at the header; the natural exit is captured after the header
#   values are installed.
function enter_counted!(lt::LoopTrace, lg::LoopGuard, forinfo)
    (; I, fr, inits, types, natural_exit) = lt
    (; first, ntrip, IT, slot, B) = forinfo
    slots = fr.slots
    k0 = promote_number(zero(tparams(IT)[1]))
    H = new_block!(I, IR.Type[IR.type(k0.mlir_data); types])
    cf_br(I, H, IR.Value[k0.mlir_data; inits])
    switch_block!(I, H)
    install!(lt, IR.Value[IR.argument(H, k + 1) for k in 1:length(types)])
    kw = IT((), IR.argument(H, 1))
    cnd = kw < ntrip
    bodyblk = new_block!(I, IR.Type[])
    natblk = new_block!(I, IR.Type[])
    cf_cond_br(I, cnd, bodyblk, IR.Value[], natblk, IR.Value[])
    slots[slot] = nothing
    natural = zero_trips(I, capture(I, fr, natural_exit; blk=natblk), B, natural_exit)
    switch_block!(I, bodyblk)
    slots[slot] = (first + kw, nothing)
    fr.pc = B
    lt.hs = snapshot(I, B, nothing, natural_exit)
    lg.sink_back = function ()
        ys = back_edge_yields!(lt)
        ys === nothing && return nothing
        knext = kw + one(tparams(IT)[1])
        cf_br(I, H, IR.Value[knext.mlir_data; ys])
        return nothing
    end
    return natural
end
#   conditional (`while`): the first test was traced before the loop (`pred0`); the zero-trip
#   exit is captured before the header values are installed; each back edge tests again.
function enter_conditional!(lt::LoopTrace, lg::LoopGuard, whileinfo)
    (; I, fr, inits, types, natural_exit) = lt
    (; pred0, bodystart) = whileinfo
    natblk = new_block!(I, IR.Type[])
    natural = zero_trips(
        I, capture(I, fr, natural_exit; blk=natblk), bodystart, natural_exit
    )
    L = new_block!(I, types)
    cf_cond_br(I, pred0, L, inits, natblk, IR.Value[])
    switch_block!(I, L)
    install!(lt, block_args(L, length(types)))
    fr.pc = bodystart
    lt.hs = snapshot(I, bodystart, nothing, natural_exit)
    lg.sink_back = function ()
        v = lg.endvalue(fr)
        ys = back_edge_yields!(lt)
        ys === nothing && return nothing
        T = new_block!(I, IR.Type[])
        cf_cond_br(I, v, L, ys, T, IR.Value[])
        switch_block!(I, T)
        arrive!(lt, natural_exit)
        return nothing
    end
    return natural
end

# Runs the body once; where it ends (the back edge, a jump out of the loop, a dead end) goes
# to the loop's handlers.
function trace_body!(I::Interp, fr::Frame, lg::LoopGuard)
    r = nested_run!(I, fr, lg.stop, lg)
    if r === nothing
        on_traced_path(lg.sink_back, fr)
    elseif r isa Exit
        on_traced_path(() -> lg.sink_exit(r.pc), fr)
    elseif !(r isa Dead)
        internal("unexpected end of a traced loop body")
    end
    return nothing
end

# Does the attempt stand? `nothing` when it must be traced again (it learnt that the entry
# state was too narrow or a new root appeared); else the alias
# relation of its wrappers. Its writes go to the enclosing attempt only if it stands.
function assess_attempt!(lt::LoopTrace, nroots::Int)
    (; I, att) = lt
    retrace = retry_needed(att) || length(I.roots) != nroots
    written = Any[]
    links = nothing
    if !retrace
        links = alias_links(lt)
        written = check_writes!(lt, links...)
    end
    pop!(I.writes)
    if !retrace && !isempty(I.writes)
        for w in written
            I.writes[end][w] = nothing
        end
    end
    return retrace ? nothing : links
end

# Drops the attempt and applies what it learnt to the entry state: arrays frozen from the
# start, arrays given a copy of their own, places widened. Returns why, for messages.
function restart!(lt::LoopTrace, nroots::Int)
    (; I, fr, cp, att, kn, es) = lt
    wd = copy(att.widen)
    ua = copy(att.unalias)
    ef = copy(att.entryfreeze)
    fl = copy(att.entryfill)
    why = join(
        filter(
            !isempty,
            [
                isempty(fl) ? "" : "$(length(fl)) storage filled at entry",
                if isempty(wd)
                    ""
                else
                    "widened " * join((location_name(es, x, i) for (x, i, _) in wd), ", ")
                end,
                att.resplit[] ? "carried numbers regrouped" : "",
                length(I.roots) != nroots ? "new globals reached" : "",
                isempty(ef) ? "" : "$(length(ef)) arrays frozen at entry",
                isempty(ua) ? "" : "$(length(ua)) arrays copied at entry",
            ],
        ),
        "; ",
    )
    rollback!(I, fr, cp)
    foreach(w -> freeze!(I, w), ef)
    for x in fl, i in 1:nplaces(x)
        place(x, i) === UNDEF && (v = contents_for(x, i)) !== nothing && write_at!(x, i, v)
    end
    for (old, mine) in ua
        mine.mlir_data = old.mlir_data
        freeze!(I, old)
        freeze!(I, mine)
    end
    for (x, i, v) in wd
        if v isa Promoted
            v = promote_changed(es.objs[x][i], v.new)
            v === nothing &&
                internal("a local to be traced with its changed numbers cannot be")
        end
        write_at!(x, i, v, true)
    end
    I.verbose &&
        @info "AutoCF: widening the entry state of a traced loop" locations = String[
            location_name(es, x, i) for (x, i, _) in wd
        ] inplace = length(kn.carried) reassigned = length(kn.rldyn)
    return why
end

# Blocks of an abandoned attempt, and the terminator that led into them, are destroyed together
# so that no operation in them is left as a user of a live value.
function discard_blocks!(blocks, term)
    region = IR.API.mlirRegionCreate()
    for blk in blocks
        IR.API.mlirBlockDetach(blk)
        IR.API.mlirRegionAppendOwnedBlock(region, blk)
    end
    if term !== nothing
        IR.API.mlirOperationRemoveFromParent(term)
        b = IR.API.mlirBlockCreate(0, C_NULL, C_NULL)
        IR.API.mlirRegionAppendOwnedBlock(region, b)
        IR.API.mlirBlockAppendOwnedOperation(b, term)
    end
    IR.API.mlirRegionDestroy(region)
    return nothing
end

# A rolled host loop is `@trace` semantics for its counter: the counter, and host numbers
# the body changes, are traced, so dispatch, `isa` and `typeof` on them see traced types. Host
# state the body changes otherwise (a field, a global) must be as the unrolled loop leaves it;
# when the single trace of the body cannot guarantee that (a rejection, `keep_host_changes!`,
# which reaches the attempt through any interpreted or compiled call between), the attempt is
# dropped and the loop is unrolled.

# At `slot = iterate(r)` (statement `pc`), the start of a `for` loop: over a traced unit range,
# or over a host range long enough to roll (`I.roll`), traced as one loop. `Some(rr)` where it
# was, `rr` being what `run_inner!` returns (`nothing`: go on after the loop); `nothing` where
# the loop is run as the code is.
function for_entry!(
    I::Interp, fr::Frame, pc::Int, slot::Int, @nospecialize(r), stop::Int, guard
)
    r isa Reactant.TracedUnitRange{<:TracedRNumber} &&
        return Some{Any}(traced_for!(I, fr, pc, slot, r, stop, guard))
    (
        I.roll > 0 &&
        r isa Union{UnitRange{Int},Base.OneTo{Int}} &&
        length(r) >= I.roll &&
        match_for(fr, pc, slot) !== nothing
    ) || return nothing
    return rolled_for!(I, fr, pc, slot, r, stop, guard)
end

# `for i in a:b` over a host range, traced as one loop with a traced counter. Returns
# `Some(result of the loop)` or `nothing` when the loop has to be unrolled instead; then the
# state is as before the attempt.
function rolled_for!(I::Interp, fr::Frame, pc::Int, slot::Int, r, stop::Int, guard)
    cp = checkpoint(I, fr, pc, guard)
    # (loops nested in the body, traced because the counter is, are held to the same rule)
    I.strict += 1
    try
        rr = traced_for!(I, fr, pc, slot, (; start=first(r), stop=last(r)), stop, guard)
        I.nrolled += 1
        return Some{Any}(rr)
    catch e
        # the traced program, or the limits of the single trace: unroll. Anything else is a
        # defect of the interpreter and is not hidden.
        (e isa Unsupported || e isa UserThrow) || rethrow()
        rollback!(I, fr, cp)
        I.nunrolled += 1
        I.verbose &&
            @info "AutoCF: host loop in `$(fr.meth.name)` unrolled ($(length(r)) trips)" reason = describe(
                e, 300
            )
        return nothing
    finally
        checkpoint_done!(I, cp)
        I.strict -= 1
        retire_snapshots!(I)
    end
end

# `for i in a:b` over a traced unit range, entered at `slot = iterate(r)` (statement `pc`).
function traced_for!(I::Interp, fr::Frame, pc::Int, slot::Int, r, stop::Int, guard)
    pat = match_for(fr, pc, slot)
    pat === nothing &&
        throw(Unsupported("iteration over a traced range in `$(fr.meth.name)` \
does not have the shape of a plain `for` loop"))
    (; B, E, q) = pat
    # (the bounds are values taken when the range was made: not the wrappers the program may
    # go on updating in place)
    first = r.start isa TracedRNumber ? copy(r.start) : promote_number(r.start)
    last = r.stop isa TracedRNumber ? copy(r.stop) : promote_number(r.stop)
    IT = typeof(first)
    typeof(last) === IT || throw(Unsupported("traced range with mixed bound types"))
    # the trip count `last - first + 1` is computed in the bound type
    IT === TracedRNumber{Int} || throw(Unsupported("`for` over a traced range of \
        $(describe(tparams(IT)[1])) in `$(fr.meth.name)` (only Int ranges are supported)"))
    # more trips than `typemax(Int)` (the difference overflows) count as `typemax(Int)`
    ntrip = if r.start isa TracedRNumber || r.stop isa TracedRNumber
        # (tested without arithmetic that overflows: the optimiser may assume it does not)
        big = promote_number(typemax(Int))
        over = (first <= 0) & (last >= ifelse(first <= 0, first + big, big))
        ifelse(
            last < first,
            promote_number(0),
            ifelse(over, big, last - first + one(tparams(IT)[1])),
        )
    else
        promote_number(
            if r.stop < r.start
                0
            else
                (n1 = r.stop - r.start + 1; n1 <= 0 ? typemax(Int) : n1)
            end,
        )
    end
    fr.slots[slot] = UNDEF
    lg = LoopGuard(
        loop_set(fr.code, B, q, E, stop),
        q,
        fr -> nothing,
        nothing,
        nothing,
        nothing,
        nothing,
    )
    return trace_loop_cf!(I, fr, lg, E, stop, guard, (; first, ntrip, IT, slot, B), nothing)
end

# Loop whose test at statement `p` is a traced condition; `c0` is its first value.
function traced_while!(
    I::Interp,
    fr::Frame,
    c0::TracedRNumber{Bool},
    p::Int,
    bodystart::Int,
    exitstart::Int,
    Jraw::Int,
    body_on_true::Bool,
    stop::Int,
    guard,
)
    set = loop_set(fr.code, bodystart, p, Jraw, stop)
    condarg = fr.code[p].cond
    endvalue = function (fr)
        v = lookup(I, fr, condarg)
        v isa Bool && (v = promote_number(v))
        v isa TracedRNumber{Bool} || user_throw(TypeError(:if, "", Bool, v))
        return body_on_true ? v : !v
    end
    lg = LoopGuard(set, p, endvalue, nothing, nothing, nothing, nothing)
    push!(fr.openforks, p)
    pred0 = body_on_true ? c0 : !c0
    try
        return trace_loop_cf!(
            I, fr, lg, exitstart, stop, guard, nothing, (; pred0, bodystart)
        )
    finally
        delete!(fr.openforks, p)
    end
end
