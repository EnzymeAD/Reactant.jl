# ---------------------------------------------------------------------------------------------
# Paths and their unification
#
# The state of a path is everything reachable from the frames (locals, live temporaries),
# from globals the interpreter has touched, and the block the path is emitting into. A
# `PathState` is a complete, replayable record of it. One operation, `unify!`, merges two of
# them; it is used for the arms of an `if`, for paths leaving a loop at the same statement, and
# for the continuations of two different loop exits.
#
# Traced arrays are storage: the wrapper object is the array, and its value changes in place.
# Traced numbers are values: a location that needs a new value gets a new wrapper, so a number
# read earlier keeps its value. (A number the program itself updates in place, through its
# wrapper, is the exception: see `note_write!` and, in loops, `Knowledge.carried`.)
# ---------------------------------------------------------------------------------------------

# (storage a path's end omits, `omitted`: what its start recorded, or what compiled code first
# handed the paths, each one's record as the path left it (taken at the end where the path
# changed it, `changed`, else the older one), and storage made on the path that such a record
# taken at the end reaches (`record_reached!`); `received`: how many receipts of the
# `Receipts` the path was last completed from the records cover, `received_since`)
struct Omitted
    records::Snapshot
    changed::IdMap{Nothing}
    received::Int
end
struct PathState
    sx::Snapshot
    blk::IR.Block
    handlers::Vector{Tuple{Int,Int}}
    ret::Any                    # Some(value) when the path ended at a `return`
    frozen::IdMap{Any}
    omits::Union{Nothing,Omitted}   # storage the start recorded that the end omits (`omitted`)
end

function capture(
    I::Interp, fr::Frame, pc::Int=fr.pc; blk::IR.Block=IR.current_block(), ret=nothing
)
    return PathState(
        snapshot(I, pc, ret), blk, copy(fr.handlers), ret, copy(I.frozen), nothing
    )
end
function with_omits(p::PathState, d::Union{Nothing,Omitted})
    return PathState(p.sx, p.blk, p.handlers, p.ret, p.frozen, d)
end

# A wrapper in `I.frozen` stands, on some path, for a number or an array that other places hold
# too (a traced condition or loop reassigned only some of those places). Updating it in place
# would have to show through them on that path only.
# Is the traced value `w` (number or array), held in `n` of the places under consideration,
# held anywhere else, or already possibly the same as another value?
# (`made`: values that are in no place yet; any other value has a count)
function held_elsewhere(I::Interp, refs, @nospecialize(w), n::Int, made)
    return (haskey(made, w) ? false : get(refs, w, -1) != n) ||
           haskey(I.external, w) ||
           haskey(I.frozen, w)
end

function frozen_error(w)
    throw(
        Unsupported(
            "a traced value ($(describe(typeof(w)))) is updated in place after \
traced control flow that reassigned only some of the places holding it (aliasing cannot be \
represented)"
        ),
    )
end
function check_frozen(I::Interp)
    for (w, v) in I.frozen
        now = w.mlir_data
        now == v && continue
        passed_through(now, v) || frozen_error(w)
        I.frozen[w] = now       # the same contents under another name: what paths record
    end
    return nothing
end

# Is `now` the value `was`, unchanged? Reactant's broadcast hands every array argument back as
# a result of the batched call and stores that in the argument (the scalar function might have
# updated it), and stores each result in the wrapper the scalar function returned. Where the
# batched function, a single block, returns that argument as it got it, or `was` itself as its
# result, nothing was updated. Anything that does not have exactly this shape is an update.
function passed_through(now::IR.Value, was::IR.Value)
    while now != was
        IR.is_op_res(now) || return false
        op = IR.op_owner(now)
        IR.name(op) == "enzyme.batch" || return false
        ref = IR.getattr(op, "fn")
        (ref !== nothing && IR.isflatsymbolref(ref)) || return false
        fn = IR.lookup(IR.SymbolTable(IR.current_module()), IR.flatsymbol(ref))
        (fn !== nothing && IR.name(fn) == "func.func" && IR.nregions(fn) == 1) ||
            return false
        blk = IR.first_block(IR.region(fn, 1))
        (blk !== nothing && IR.next(blk) === nothing) || return false
        ret = IR.terminator(blk)
        (ret !== nothing && IR.name(ret) == "func.return") || return false
        (IR.noperands(ret) == IR.nresults(op) && IR.nargs(blk) == IR.noperands(op)) ||
            return false
        r = IR.operand(ret, IR.op_res_num(now) + 1)
        r == was && return true
        (IR.is_block_arg(r) && IR.owner(r) == blk) || return false
        now = IR.operand(op, IR.block_arg_num(r) + 1)
    end
    return true
end
# The interpreter's own assignments of what a wrapper stands for (a block argument for the same
# value, the header value of a loop) are not updates in place: they move the record along.
function set_data!(I::Interp, @nospecialize(w), v)
    w.mlir_data = v
    haskey(I.frozen, w) && (I.frozen[w] = v)
    isempty(I.scopes) || push!(I.region_values, w)
    return nothing
end
freeze!(I::Interp, @nospecialize(w)) = (I.frozen[w] = w.mlir_data; nothing)

# A place given back a value it held: the contents of plain-data memory (`:contents`), the
# head of an array (`:storage`; a `:length` change carries counts and is not put back), or a
# field or element (`markers`: of a frame's locals or temporaries, whose markers are values
# there).
function put_place!(@nospecialize(x), key, @nospecialize(v), markers::Bool=false)
    return if key === :contents
        restore_bits!(x, v)
    elseif key === :storage
        restore_head!(x, v)
    else
        write_at!(x, key::Int, v, markers)
    end
end
function restore_all!(s::Snapshot)
    for (x, h) in s.heads
        put_place!(x, :storage, h)
    end
    for (x, saved) in s.objs
        saved = saved::Vector{Any}
        markers = haskey(s.slotarrays, x) || haskey(s.ssaarrays, x)
        for i in 1:length(saved)
            v = saved[i]
            v === SKIP && continue
            place(x, i) === v || put_place!(x, i, v, markers)
        end
    end
    for (x, c) in s.bits
        put_place!(x, :contents, c)
    end
    return nothing
end

# `s` takes the records of `older` for the storage both record: records taken before `s`'s of
# the same storage (`s` records a global first read as it is when read, `register_root!`).
function prefer!(s::Snapshot, older::Snapshot)
    for field in RECORD_FIELDS
        mine = getfield(s, field)
        for (x, r) in getfield(older, field)
            haskey(mine, x) && (mine[x] = r)
        end
    end
    return nothing
end

# Debugging aid: after a replay nothing may differ from the recorded state.
const CHECK_RESTORE = Ref(false)

function replay!(I::Interp, fr::Frame, p::PathState)
    restore_state!(I, fr, p)
    switch_block!(I, p.blk)
    return nothing
end

function restore_state!(I::Interp, fr::Frame, p::PathState)
    # (storage the path left dead, as it left it: a loop's parked exit continues from there.
    # Its record wins over one `p.sx` got since, as another path left it: a global first read
    # there, `register_root!`)
    if p.omits !== nothing
        prefer!(p.sx, p.omits.records)
        restore_all!(p.sx)
        restore_all!(p.omits.records)
    else
        restore_all!(p.sx)
    end
    I.frozen = copy(p.frozen)
    for (w, v) in I.frozen
        w.mlir_data = v
    end
    if CHECK_RESTORE[]
        p.omits === nothing ||
            isempty(changes(p.omits.records)) ||
            internal("replay left storage the path left dead otherwise")
        left = changes(p.sx)
        isempty(left) || internal("replay left $(length(left)) differences, \
            first at $(locname(p.sx, left[1]))")
    end
    fr.handlers = copy(p.handlers)
    return nothing
end

# What one attempt at tracing a loop has parked and observed so far.
struct Attempt
    arrivals::Dict{Int,Vector{PathState}}   # exit statement => paths that left the loop there
    exitorder::Vector{Int}
    widen::Vector{Any}          # (obj, key, value or `Promoted`) that the entry state lacks
    resplit::Base.RefValue{Bool}        # the layout of the header has to change
    fmut::BitVector             # per group: was the fresh wrapper updated in place?
    gy::Vector{IdMap{Nothing}}     # per group: the wrappers back edges bring
    backfrozen::IdMap{Nothing}     # wrappers the body froze, seen at a back edge
    wr::IdMap{Nothing}     # number wrappers assigned in place by interpreted code
    unalias::Vector{Any}        # (array, copy): places the body rebinds get the copy at entry
    entryfreeze::Vector{Any}    # arrays of the entry state that the body froze
    entryfill::Vector{Any}      # storage whose traced numbers the body assigns first: given zeros at entry
    recvchg::IdMap{Nothing}     # storage compiled code first handed the body, changed at a back edge
    # (the host changes every back edge leaves, and what their new values reach that the header
    # does not record, as the edges leave it: `nothing` before the first back edge)
    host::Base.RefValue{Any}
end
# an array of the entry state frozen from the start of the next attempt
function freeze_at_entry!(att::Attempt, @nospecialize(w))
    return (any(x -> x === w, att.entryfreeze) || push!(att.entryfreeze, w); nothing)
end
function Attempt(I, ngroups::Int)
    return Attempt(
        Dict{Int,Vector{PathState}}(),
        Int[],
        Any[],
        Ref(false),
        falses(ngroups),
        [IdMap{Nothing}() for _ in 1:ngroups],
        IdMap{Nothing}(),
        IdMap{Nothing}(),
        Any[],
        Any[],
        Any[],
        IdMap{Nothing}(),
        Base.RefValue{Any}(nothing),
    )
end

# What the attempts have learned about the loop's entry state.
struct Knowledge
    classes::Dict{Tuple{UInt,Int,Int},Any}  # reassigned leaf => class of equal values
    carried::IdMap{Nothing}            # number wrappers the body updates in place
    rldyn::Set{Tuple{UInt,Int}}             # fields and elements the body reassigns
end
function Knowledge()
    return Knowledge(
        Dict{Tuple{UInt,Int,Int},Any}(), IdMap{Nothing}(), Set{Tuple{UInt,Int}}()
    )
end

# Saving and restoring them (a checkpoint inside the loop body keeps the enclosing loop's): a
# copy one level deeper than the containers, whose elements are never changed in place. Each
# field type is listed: a new one has to say how it is copied (checked below).
function deepish(
    x::Union{
        Vector{Any},
        Vector{Int},
        Vector{Change},
        BitVector,
        IdMap{Nothing},
        Set{Tuple{UInt,Int}},
        Dict{Tuple{UInt,Int,Int},Any},
    },
)
    return copy(x)
end
function deepish(x::Dict{Int,Vector{PathState}})
    return Dict{Int,Vector{PathState}}(k => copy(v) for (k, v) in x)
end
deepish(x::Vector{IdMap{Nothing}}) = map(copy, x)
deepish(x::Base.RefValue{T}) where {T} = Base.RefValue{T}(x[])
function Base.copy(a::T) where {T<:Union{Attempt,Knowledge}}
    return T((deepish(getfield(a, k)) for k in 1:tfieldcount(T))...)
end
# Put the contents of `src` back into the containers of `dst` (which others hold on to).
refill!(dst::AbstractDict, src) = merge!(empty!(dst), src)
refill!(dst::AbstractSet, src) = union!(empty!(dst), src)
refill!(dst::Base.RefValue, src) = (dst[] = src[]; dst)
refill!(dst::AbstractVector, src) = copyto!(resize!(dst, length(src)), src)
refill!(dst::Vector{IdMap{Nothing}}, src) = (foreach(refill!, dst, src); dst)
function refill!(dst::T, src::T) where {T<:Union{Attempt,Knowledge}}
    for k in 1:tfieldcount(T)
        refill!(getfield(dst, k), getfield(src, k))
    end
    return dst
end
for T in (Attempt, Knowledge), F in tfieldtypes(T)
    (hasmethod(deepish, Tuple{F}) && hasmethod(refill!, Tuple{F,F})) || error(
        "AutoCF: no way to save and restore a field of type $(describe(F)) of $(describe(T))",
    )
end

mutable struct LoopGuard
    set::BitSet                 # statements that belong to the loop
    stop::Int                   # statement at which one iteration ends
    endvalue::Any               # fr -> the next predicate at a normal end (traced `while`)
    sink_back::Any              # hand the current path to the loop's back edge
    sink_exit::Any              # park the current path at an exit statement
    att::Union{Nothing,Attempt}     # the Attempt in progress
    kn::Union{Nothing,Knowledge}    # the Knowledge of the loop
end

Base.in(pc::Int, g::LoopGuard) = pc in g.set

# Everything needed to drop an attempt (a loop traced with too narrow an entry state, a rolled
# loop that has to be unrolled) as if it had not been started.
# The interpreter's logs that a dropped attempt cuts back to their lengths before it
# (`rollback!`): snapshots taken, aliasing origins, values given a region, write records.
# (`I.roots` is kept: a global first read stays read; `I.receipts` is cut when the attempt is
# done, `checkpoint_done!`.)
const LOGS = (:snaps, :origins, :region_values, :writes)
marks(I::Interp) = NamedTuple{LOGS}(map(f -> length(getfield(I, f)), LOGS))
function cut!(I::Interp, m::NamedTuple{LOGS})
    return (foreach(f -> resize!(getfield(I, f), m[f]), LOGS); nothing)
end
struct Checkpoint
    ps::PathState
    pc::Int
    nscopes::Int
    blk::Union{Nothing,IR.Block}    # the block being emitted into, when inside a region
    nblocks::Int
    openforks::Set{Int}
    nconst::Int
    depth::Int
    wr::Union{Nothing,IdMap{Nothing}}  # the write record of the enclosing attempt, if any
    guard::Union{Nothing,LoopGuard} # the enclosing loop, whose parked paths the attempt may add to
    gstate::Union{Nothing,Tuple{Attempt,Knowledge}}     # (as they were)
    # Host storage compiled code handed the attempt that `ps` does not record (a package's
    # buffer), as first handed (`handed!`). Apart from `ps`, whose records a retried loop lays
    # its header out from.
    undo::Receipts
    diverged::IdMap{Nothing}        # (the marks the attempt's joins add are the attempt's)
    nreceipts::Int                  # (the receipts open around it, `I.receipts`)
    nroots::Int                     # (the roots registered before it, `I.roots`)
    logs::NamedTuple{LOGS,NTuple{4,Int}}    # (`marks`)
end

function checkpoint(I::Interp, fr::Frame, pc::Int, guard)
    inside = in_scope(I)
    cp = Checkpoint(
        capture(I, fr, pc),
        pc,
        length(I.scopes),
        inside ? I.scopes[end].cur : nothing,
        inside ? length(I.scopes[end].blocks) : 0,
        copy(fr.openforks),
        constant_depth(),
        I.depth,
        isempty(I.writes) ? nothing : copy(I.writes[end]),
        guard,
        guard === nothing ? nothing : (copy(guard.att), copy(guard.kn)),
        Receipts(I),
        copy(I.diverged),
        length(I.receipts),
        length(I.roots),
        marks(I),
    )
    push!(I.receipts, (History[cp.ps.sx], cp.undo))
    return cp
end
# (the attempt stands, or is dropped: it records nothing more)
checkpoint_done!(I::Interp, cp::Checkpoint) = (resize!(I.receipts, cp.nreceipts); nothing)

function rollback!(I::Interp, fr::Frame, cp::Checkpoint)
    # (what goes: the regions opened since, and the blocks added since to the region it was in)
    added =
        cp.blk === nothing ? IR.Block[] : I.scopes[cp.nscopes].blocks[(cp.nblocks + 1):end]
    opened = I.scopes[(cp.nscopes + 1):end]
    gone = IR.API.MlirBlock[b.ref for b in added]
    for sc in opened, b in (sc::CFScope).blocks
        push!(gone, b.ref)
    end
    check_kept!(I, cp, defined_in(gone))
    for _ in opened
        inner = pop!(I.scopes)
        pop_constants!()
        IR.deactivate(inner.cur)
        IR.API.mlirRegionDestroy(inner.region.ref)
    end
    if cp.blk !== nothing
        sc = I.scopes[end]
        switch_block!(I, cp.blk)
        t = IR.API.mlirBlockGetTerminator(cp.blk)
        discard_blocks!(added, t.ptr == C_NULL ? nothing : t)
        resize!(sc.blocks, cp.nblocks)
    end
    # (with what compiled code first handed the attempt, as handed: older than a record `ps`
    # took since, of a global first read)
    restore_state!(I, fr, received_since(I, cp.ps, cp.undo, 0))
    I.diverged = copy(cp.diverged)
    checkpoint_done!(I, cp)
    cut!(I, cp.logs)                    # the records of the attempt are of no further use
    cp.wr === nothing || refill!(I.writes[end], cp.wr)
    I.depth = cp.depth
    if cp.guard !== nothing
        refill!(cp.guard.att, cp.gstate[1])
        refill!(cp.guard.kn, cp.gstate[2])
    end
    fr.pc = cp.pc
    fr.openforks = copy(cp.openforks)
    constant_depth() == cp.nconst ||
        internal("constant contexts out of step after dropping an \
attempt")
    return nothing
end

# A rollback leaves storage the attempt reached as the records older than the attempt say (what
# compiled code first handed it, `cp.undo`; the checkpoint's state), or as it is. Storage that
# outlives the attempt must not then reach a traced value the attempt made (`gone`), whose code
# is dropped:
# - what the receipts of the paths around the attempt first received in it, which the sibling
#   path is put back to (a global the attempt first read stays there: older records correct
#   it, `prefer!`);
# - roots the attempt added (a restarted loop keeps them: a holder made in the attempt and put
#   in a global, which its first record puts back).
# Rejected. (Compiled code put the value there, or the program did and a receipt puts it back.)
function check_kept!(I::Interp, cp::Checkpoint, gone::Set{Ptr{Cvoid}})
    undo, ps = cp.undo.records, cp.ps.sx
    made(d) = d isa IR.Value && d.ref.ptr in gone
    function kept()
        throw(
            Unsupported("storage that outlives an attempt to trace or roll a loop would \
 hold a traced value made in the attempt (compiled code put it there, or a receipt puts \
 it back), whose code is dropped")
        )
    end
    # (every record of each receipt, not only those taken since the checkpoint: an older record
    # can hold a wrapper no record covers, whose current data the attempt may have changed. A
    # record keyed by a traced value alone is not walked: what holds it is, and one only
    # compiled code holds is its own. Storage a receipt does not record is put back to its
    # starts on the sibling, not to `undo` or `ps`; those starts are older than the attempt and
    # hold none of its values (a global it first reads is checked before old snapshots take it,
    # `register_root!`; storage compiled code first hands in it, every open receipt records),
    # so reading `undo`, `ps` or the current places there can only reject more)
    for k in 1:(cp.nreceipts)
        rs = I.receipts[k][2].records
        xs = Any[x for (x, _) in rs.objs if !(x isa Traced)]
        restored_reaches(made, Snapshot[rs, undo, ps], xs) && kept()
    end
    restored_reaches(made, Snapshot[undo, ps], keys_after(I.roots, cp.nroots)) && kept()
    return nothing
end
# Does storage reached from `xs`, as records leave it, hold a traced value whose data `hit`
# holds of? Each storage is as the first of `recs` that records it says, else as it is; the walk
# is a snapshot's (`walk!`).
function restored_reaches(hit, recs::Vector{Snapshot}, xs)
    seen = IdMap{Nothing}()
    function record(field::Symbol, @nospecialize(x))
        for r in recs
            v = get(getfield(r, field), x, nothing)
            v === nothing || return v
        end
        return nothing
    end
    function go(@nospecialize(x))
        opaque(x) && return false
        if x isa Traced
            saved = record(:objs, x)
            return hit(
                if saved === nothing
                    x.mlir_data
                else
                    (saved::Vector{Any})[Base.fieldindex(typeof(x), :mlir_data)]
                end,
            )
        end
        isbitstype(typeof(x)) && return false
        has_identity(x) || return any(go, children(x))
        haskey(seen, x) && return false
        seen[x] = nothing
        if x isa Array
            h = record(:heads, x)
            h === nothing && (h = head_of(x))
            return go(memory_of(getfield(getfield(h, 1), :mem)))
        elseif x isa GenericMemory && (o = data_owner(x)) !== x
            return go(o)
        elseif x isa ArrayLike && isbitstype(storage_eltype(x))
            return false
        end
        saved = record(:objs, x)
        return any(go, saved === nothing ? places(x) : saved::Vector{Any})
    end
    return any(go, xs)
end

mutable struct Merger
    s1::Snapshot
    s2::Snapshot
    va::Vector{IR.Value}
    vb::Vector{IR.Value}
    results::Vector{Any}        # the wrapper each merged value is for
    memo::IdMap{Any}
    memokeys::Vector{Any}
    uses::IdMap{Int}       # (a, b) => number of places merged
    log::Vector{Any}            # the pairs counted, in order (to undo a failed merge)
    ends::NTuple{2,IR.Block}    # the blocks the two paths ended in
    made::IdMap{Nothing}   # numbers the merge made itself (constants of one side)
    fills::NTuple{2,IdMap{Any}}     # per side: storage (and field) => the zero made there (`contents_for`)
    scopes::Vector{Any}             # the open regions (`CFScope`): the paths ended in the last
    avail::Dict{Tuple{Ptr{Cvoid},Int},Bool}    # (defining block, side) => defined at its end
    function Merger(
        s1::Snapshot, s2::Snapshot, ends::NTuple{2,IR.Block}, scopes::Vector{Any}
    )
        return new(
            s1,
            s2,
            IR.Value[],
            IR.Value[],
            Any[],
            IdMap{Any}(),
            Any[],
            IdMap{Int}(),
            Any[],
            ends,
            IdMap{Nothing}(),
            (IdMap{Any}(), IdMap{Any}()),
            scopes,
            Dict{Tuple{Ptr{Cvoid},Int},Bool}(),
        )
    end
end
# A merge that fails part way is undone to a mark: its results, memo entries and counted pairs.
# (What stays: constants promoted for one side, which nothing then uses, and their entries in
# `made`.)
mark(m::Merger) = (length(m.va), length(m.memokeys), length(m.log))
function rollback!(m::Merger, (nres, nmemo, nlog)::NTuple{3,Int})
    resize!(m.va, nres)
    resize!(m.vb, nres)
    resize!(m.results, nres)
    for key in m.log[(nlog + 1):end]
        m.uses[key] -= 1
    end
    resize!(m.log, nlog)
    for key in m.memokeys[(nmemo + 1):end]
        delete!(m.memo, key)
    end
    resize!(m.memokeys, nmemo)
    return m
end

# Constants for one side of a merge must be defined on that side's path.
function side_promote(m::Merger, @nospecialize(x), side::Int)
    w = with_end_block(() -> promote_number(x), m.ends[side])
    m.made[w] = nothing
    return w
end

# The MLIR value a traced wrapper had on one of the paths.
function value_on(s::Snapshot, @nospecialize(w))
    saved = get(s.objs, w, nothing)
    saved === nothing && return w.mlir_data::IR.Value
    return (saved::Vector{Any})[Base.fieldindex(typeof(w), :mlir_data)]::IR.Value
end

# (side 1's value of a traced wrapper: its record, or the merge made it. Else its data, as side 2
# was replayed last: side 1's where it is defined only there (side 2 could not have set it: a
# value side 1 made, which storage only side 1's omitted records hold reaches). Data side 2's
# end also sees may be what side 2 left, rejected)
function side1_value(m::Merger, @nospecialize(w))
    (haskey(m.s1.objs, w) || haskey(m.made, w)) && return value_on(m.s1, w)
    d = w.mlir_data::IR.Value
    available(m, d, 2) &&
        throw(Unsupported("a traced value one path of traced control flow \
holds was not recorded on it (reached through storage put back after that path ended); \
it cannot be merged"))
    return d
end

function add_result!(m::Merger, a::IR.Value, b::IR.Value, @nospecialize(w))
    IR.type(a) == IR.type(b) ||
        throw(Unsupported("branches produce different MLIR types: $(IR.type(a)) vs \
                           $(IR.type(b))"))
    # (each side's value must be defined where that side ended. One that is not came from the
    # other path, or from a closed region, through storage compiled code made or kept (a record
    # of it a receipt put back, or a global's walk recorded))
    (available(m, a, 1) && available(m, b, 2)) ||
        throw(Unsupported("a traced value one path \
of traced control flow holds is not defined on that path (made on the other path, or in \
a closed region, and kept in storage compiled code made or keeps); it cannot be merged"))
    push!(m.va, a)
    push!(m.vb, b)
    push!(m.results, w)
    return nothing
end

# (checked here as well as where the join is emitted, `emitted!`: a local whose merge fails
# becomes possibly undefined, `merge_location!`)
function available(m::Merger, v::IR.Value, side::Int)
    get!(m.avail, (defining_block(v).ptr, side)) do
        available_at(m.scopes, v, m.ends[side].ref)
    end
end

function merge_values(m::Merger, @nospecialize(a), @nospecialize(b), what::String)
    a === b && return a
    (isundef(a) || isundef(b)) && return CONDUNDEF
    # (two types that stand for one Julia type, `typeof(c)` and `Int`, merge to that type; two
    # values of singleton types that stand for one, `Tag{typeof(c)}()` and `Tag{Int}()`, to its
    # instance)
    (
        a isa Type &&
        b isa Type &&
        (t = type_stood_for(a)) !== nothing &&
        t === type_stood_for(b)
    ) && return t
    (
        issingletontype(typeof(a)) &&
        issingletontype(typeof(b)) &&
        (t = type_stood_for(typeof(a))) !== nothing &&
        t === type_stood_for(typeof(b)) &&
        issingletontype(t)
    ) && return tinstance(t)
    if a isa Traced && b isa Traced && same_traced_kind(a, b)
        key = (a, b)
        m.uses[key] = get(m.uses, key, 0) + 1
        push!(m.log, key)
        haskey(m.memo, key) && return m.memo[key]
        r = fresh_like(a)
        add_result!(m, side1_value(m, a), value_on(m.s2, b), r)
        m.memo[key] = r
        push!(m.memokeys, key)
        return r
    end
    if promotes_with(a, b) || promotes_with(b, a)
        return merge_values(
            m,
            promotable_number(a) ? side_promote(m, a, 1) : a,
            promotable_number(b) ? side_promote(m, b, 2) : b,
            what,
        )
    end
    # Two values of the same kind made of other values: merged place by place (`places`). A
    # tuple or named tuple may come back with other field types (a number of one path merged
    # with a traced one of the other); a struct keeps its type. (A tuple of plain numbers too:
    # its numbers may differ and become traced.)
    Ta = typeof(a)
    if alike_values(a, b)
        (
            a isa NamedTuple &&
            Ta !== typeof(b) &&
            represented_type(Ta) !== represented_type(typeof(b))
        ) && throw(
            Unsupported("$(what): named tuples of different types ($(describe(Ta)) and \
          $(describe(typeof(b)))) on the two paths of a traced condition"),
        )
        pa, pb = places(a), places(b)
        same_places(pa, pb) || throw(
            Unsupported(
                "$(what): a place of $(describe(Ta)) is assigned on only one path of a \
traced condition"
            ),
        )
        vals = Any[
            pa[k] === UNDEF ? UNDEF : merge_values(m, pa[k], pb[k], what) for
            k in eachindex(pa)
        ]
        all(k -> vals[k] === pa[k], eachindex(pa)) && return a
        a isa NamedTuple && return named_like(a, b, vals)
        if !(a isa Tuple || a isa Core.SimpleVector)
            for k in eachindex(vals)
                (vals[k] === UNDEF || vals[k] isa fieldtype(Ta, k)) || throw(
                    Unsupported(
                        "$(what): field $(tfieldname(Ta, k)) of $(describe(Ta)) differs \
          between branches and cannot hold a traced value",
                    ),
                )
            end
        end
        return with_parts(a, vals)
    end
    throw(
        Unsupported(
            "$(what): cannot merge a $(describe(typeof(a))) with a $(describe(typeof(b))) on the two \
             paths of a traced condition",
        ),
    )
end

# Storage both paths hold at their ends that neither their common history (`common`: the
# condition's start; for a loop's exits, the header's snapshot and what both exits record,
# `Both`) nor what the program first reached in them
# (`receipts`) records: no record says what it held before either path, and what the first path
# did to it the second saw. Rejected.
function check_common_history(
    s1::Snapshot, s2::Snapshot, common::Vector{History}, receipts::Union{Nothing,Receipts}
)
    for field in RECORD_FIELDS, (x, _) in getfield(s1, field)
        (
            haskey(getfield(s2, field), x) &&
            !any(c -> recorded(c, x), common) &&
            (receipts === nothing || !recorded(receipts.records, x))
        ) || continue
        throw(
            Unsupported(
                "both paths of traced control flow hold storage that compiled code \
  handed to each, which no name held where they began: what one path did to it the \
  other saw"
            ),
        )
    end
    return nothing
end

# Merges two finished paths into a new block, which becomes the current one; the merged state
# is live afterwards. Returns the merged return value when both paths returned.
function unify!(
    I::Interp,
    fr::Frame,
    P1::PathState,
    P2::PathState,
    J::Int,
    closing::Bool,
    common::Vector{History},
    receipts::Union{Nothing,Receipts}=nothing,
)
    replay!(I, fr, P2)
    s1 = P1.sx
    s2 = P2.sx
    check_common_history(s1, s2, common, receipts)
    adopt_omitted!(I, P1, P2)
    m = Merger(s1, s2, (P1.blk, P2.blk), I.scopes)
    for (w, _) in P1.frozen     # (what was checked when that path ended; now on this one)
        freeze!(I, w)
    end
    check_shared_state(fr, P1, P2)
    merge_places!(I, m, s1, s2)
    ret = nothing
    if P1.ret isa Some && P2.ret isa Some
        ret = Some{Any}(
            merge_values(
                m, something(P1.ret), something(P2.ret), "return value of `$(fr.meth.name)`"
            ),
        )
    end
    # the result of a join stands for either input: an enclosing loop needs to know
    for key in m.memokeys
        r = m.memo[key]
        r isa TracedRNumber && push!(I.origins, (r, key[1]), (r, key[2]))
    end
    emit_join!(I, m, P1.blk, P2.blk)
    freeze_split_values!(I, m, s1, s2)
    fr.pc = J
    closing && close_live!(I, ret)
    return ret
end

# Every place the two paths both hold gets the merge of its two values (a traced wrapper: of its
# data). The merged values are written into the places on the current path.
function merge_places!(I::Interp, m::Merger, s1::Snapshot, s2::Snapshot)
    for (x, sv2) in s2.objs
        sv1 = get(s1.objs, x, nothing)
        sv1 === nothing && continue
        sv1 = sv1::Vector{Any}
        sv2 = sv2::Vector{Any}
        if x isa Traced
            k = Base.fieldindex(typeof(x), :mlir_data)
            a = sv1[k]
            b = sv2[k]
            (a === b || !(a isa IR.Value) || !(b isa IR.Value)) && continue
            add_result!(m, a, b, x)
            continue
        end
        local_like = haskey(s2.slotarrays, x) || haskey(s2.ssaarrays, x)
        for i in 1:length(sv2)
            a = sv1[i]
            b = sv2[i]
            (a === b || a === SKIP || b === SKIP) && continue
            merge_location!(I, m, x, i, a, b, local_like, location_name(s2, x, i))
        end
    end
    return nothing
end

# One place: a local whose two values cannot be merged is fine as long as nobody reads it
# afterwards (it becomes possibly undefined, and what the failed merge did is undone).
function merge_location!(
    I::Interp,
    m::Merger,
    x,
    i::Int,
    @nospecialize(a),
    @nospecialize(b),
    local_like::Bool,
    what::String,
)
    # (a traced number only one path assigned: Julia's place holds one on both, not specified on
    # the other, which gets a zero, made at its end: one per storage)
    if !local_like && (a === UNDEF) != (b === UNDEF)
        side = a === UNDEF ? 1 : 2
        f = get!(m.fills[side], (x, x isa ArrayLike ? 0 : i)) do
            w = with_end_block(() -> contents_for(x, i), m.ends[side])
            w === nothing || (m.made[w] = nothing)
            w
        end
        f === nothing || (side == 1 ? (a = f) : (b = f))
    end
    mk = mark(m)
    v = try
        merge_values(m, a, b, what)
    catch e
        (e isa Unsupported && local_like) || rethrow()
        rollback!(m, mk)
        I.nundone += 1
        CONDUNDEF
    end
    if v === CONDUNDEF && !local_like
        throw(
            Unsupported(
                "$(what) is assigned on only some paths through traced control flow"
            ),
        )
    end
    try
        write_at!(x, i, v, local_like)
    catch e
        e isa Unsupported && rethrow()
        throw(
            Unsupported(
                "$(what) differs between the paths of a traced condition and cannot \
  hold a traced value ($(describe(typeof(a))) vs $(describe(typeof(b))))"
            ),
        )
    end
    return nothing
end

# What cannot be merged must be the same on both paths: where arrays keep their elements, the
# exception handlers, the contents of arrays of plain data.
function check_shared_state(fr::Frame, P1::PathState, P2::PathState)
    (s1, s2) = (P1.sx, P2.sx)
    for (x, h2) in s2.heads
        h1 = get(s1.heads, x, h2)
        h1 === h2 && continue
        throw(Unsupported(
            if prod(getfield(h1, 2)) == prod(getfield(h2, 2))
                "a $(describe(typeof(x))) is moved to other \
memory or reshaped on one path of a traced condition"
            else
                "the length of a \
$(describe(typeof(x))) differs between the paths of a traced condition"
            end,
        ))
    end
    P1.handlers == P2.handlers || throw(
        Unsupported(
            "the paths of a traced condition in `$(fr.meth.name)` join with different exception \
            handlers",
        ),
    )
    for (x, c2) in s2.bits
        c1 = get(s1.bits, x, c2)
        (c1 === c2 || same_array_bits(c1, c2)) || throw(Unsupported("the \
            $(location_name(s2, x, :contents)) differ between the paths of a traced condition"))
    end
    return nothing
end

# The join block: each path branches to it with its values of the merged results, which become
# the block's arguments; it is the current block afterwards.
function emit_join!(I::Interp, m::Merger, b1::IR.Block, b2::IR.Block)
    jblk = new_block!(I, IR.Type[IR.type(v) for v in m.va])
    with_end_block(() -> cf_br(I, jblk, m.va), b1)
    with_end_block(() -> cf_br(I, jblk, m.vb), b2)
    switch_block!(I, jblk)
    for (i, w) in enumerate(m.results)
        set_data!(I, w, IR.argument(jblk, i))
    end
    return nothing
end

# A place that holds different traced values (numbers or arrays) on the two paths now holds a
# new one. Where one of the two is also held elsewhere (by compiled code too), that sharing
# exists on one path only. The same holds where one value of a path meets several values of the
# other: the places it was in are one value on that path and several on the other. Those
# values are frozen (`freeze!`).
function freeze_split_values!(I::Interp, m::Merger, s1::Snapshot, s2::Snapshot)
    partners = (IdMap{Int}(), IdMap{Int}())
    for key in m.memokeys, side in 1:2
        partners[side][key[side]] = get(partners[side], key[side], 0) + 1
    end
    rest = Any[]
    for key in m.memokeys
        (a, b) = key
        n = get(m.uses, key, 1)
        if partners[1][a] > 1 ||
            partners[2][b] > 1 ||
            haskey(s2.objs, a) ||
            haskey(s1.objs, b) ||
            held_elsewhere(I, s1.refs, a, n, m.made) ||
            held_elsewhere(I, s2.refs, b, n, m.made)
            freeze_key!(I, m, key)
        else
            push!(rest, key)
        end
    end
    # (the others are held by no other place the snapshots saw: a global of the program may
    # hold one, through a holder the program reached by compiled code only, `globally_held`)
    isempty(rest) && return nothing
    cand = IdMap{Nothing}()
    for (a, b) in rest
        cand[a] = nothing
        cand[b] = nothing
    end
    held = globally_held(I, cand)
    for key in rest
        (haskey(held, key[1]) || haskey(held, key[2])) && freeze_key!(I, m, key)
    end
    return nothing
end
freeze_key!(I::Interp, m::Merger, key) = (freeze!(I, key[1]);
freeze!(I, key[2]);
freeze!(I, m.memo[key]);
nothing)

# A number that an arm updated in place (seen by comparison: compiled code may have done it)
# is written, for an enclosing loop, even if the other path or the join then drops it. Every
# path that is run and then left for another one ends with this.
function note_arm_writes!(I::Interp, start::PathState)
    isempty(I.writes) && return nothing
    for w in start.sx.traced
        (w isa TracedRNumber && w.mlir_data !== nothing) || continue
        w.mlir_data == value_on(start.sx, w) || note_write!(I, w)
    end
    return nothing
end

# Ends the open region on the current path: every reachable traced value leaves through it. So
# does one the interpreter gave a value of the region (a join's, a loop header's) that no name
# reaches now but a global of the program holds, which the program may read after the region
# (a local that held it could not be merged; a carried array whose local died). A value a
# Reactant operation made in the region and the program stored where a global of the program
# holds it needs no note: storage changed in the region that no name holds past a join or a
# loop's exit is checked there (`left_out!`), and a global that holds it rejects it.
function close_live!(I::Interp, @nospecialize(extra = nothing))
    sn = snapshot(I, -1, extra)
    ws = Any[w for w in sn.traced if region_state(I, w)]
    sc = I.scopes[end]::CFScope
    cand = IdMap{Nothing}()
    for w in @view I.region_values[(sc.nvalues + 1):end]
        haskey(sn.objs, w) || (cand[w] = nothing)
    end
    isempty(cand) || for (w, _) in globally_held(I, cand)
        region_state(I, w) && push!(ws, w)
    end
    resize!(I.region_values, sc.nvalues)
    vals = close_scope!(I, IR.Value[w.mlir_data for w in ws])
    for (k, w) in enumerate(ws)
        set_data!(I, w, vals[k])  # the same value, now visible outside the region
    end
    return nothing
end

# Where the paths starting at a branch (or at two loop exits) meet.
function join_target(I::Interp, fr::Frame, Jraw::Int, stop::Int, guard)
    pd = postdoms(I, fr.ci)
    exit = length(pd)
    S = stop == 0 ? exit : stop
    J = (S in pd[Jraw]) ? Jraw : S          # nearer of this join and the enclosing stop
    armstop = J == exit ? 0 : J
    toloopend = guard !== nothing && armstop == guard.stop
    return (; J, armstop, toloopend)
end

# Runs the current path from statement `pc` to the join; returns its state, or `nothing` when
# the path was handed to an enclosing loop.
function run_path!(
    I::Interp,
    fr::Frame,
    pc::Int,
    jt,
    guard,
    start::PathState,
    receipts::Union{Nothing,Receipts}=nothing,
)
    fr.pc = pc
    ret = nested_run!(I, fr, jt.armstop, guard)
    note_arm_writes!(I, start)
    if ret isa Dead
        return nothing
    elseif ret isa Exit
        on_traced_path(() -> guard.sink_exit(ret.pc), fr)
        return nothing
    elseif ret === nothing && jt.toloopend
        on_traced_path(guard.sink_back, fr)
        return nothing
    end
    P = capture(I, fr, ret === nothing ? jt.J : fr.pc; ret)
    return with_omits(P, omitted(I, P.sx, start.sx, start.omits, receipts))
end

# Storage the path's end omits (a local alias died) that its start recorded, that a start before
# it omitted (`before`, a loop's parked exit), or that compiled code first handed the paths
# (`receipts`): another name the interpreter does not know yet may show it later (a global the
# program first reads, what compiled code hands back), after another path ran. Its record as
# this path left it is kept apart: the older record where the path did not change it, else taken
# at the end (`changed`). With receipts, the result says how many it covers (`received_since`).
function omitted(
    I::Interp,
    s::Snapshot,
    start::Snapshot,
    before::Union{Nothing,Omitted}=nothing,
    receipts::Union{Nothing,Receipts}=nothing,
)
    n = receipts === nothing ? 0 : length(receipts.order)
    o = receipts === nothing ? nothing : Omitted(Snapshot(I), IdMap{Nothing}(), n)
    # (storage some other record covers)
    function covered(@nospecialize(x))
        return recorded(s, x) ||
               recorded(start, x) ||
               (before !== nothing && recorded(before.records, x)) ||
               (receipts !== nothing && recorded(receipts.records, x))
    end
    function rec!(field::Symbol, @nospecialize(x), @nospecialize(r), changed::Bool, views)
        o === nothing && (o = Omitted(Snapshot(I), IdMap{Nothing}(), n))
        haskey(getfield(o.records, field), x) && return nothing
        fresh = false
        if !unchanged(field, x, r)
            changed = fresh = true
            r = record_now(o.records, field, x)
        end
        changed && (o.changed[x] = nothing)
        getfield(o.records, field)[x] = r
        # (a memory is named by an array that views it, in messages)
        haskey(views, x) && (o.records.views[x] = views[x])
        return fresh && record_reached!(o, field, r, covered)
    end
    function older!(rs::Snapshot, changed)
        for field in RECORD_FIELDS, (x, r) in getfield(rs, field)
            haskey(getfield(s, field), x) ||
                rec!(field, x, r, changed !== nothing && haskey(changed, x), rs.views)
        end
    end
    # (older records first, as they win over one the start's snapshot took since, of a global
    # first read: a start's that omitted storage already, as the path changed it since or not;
    # what compiled code first handed the paths, as handed)
    before === nothing || older!(before.records, before.changed)
    receipts === nothing || older!(receipts.records, nothing)
    for field in RECORD_FIELDS, (x, r) in getfield(start, field)
        haskey(getfield(s, field), x) && continue
        (field === :objs && (haskey(start.slotarrays, x) || haskey(start.ssaarrays, x))) &&
            continue
        rec!(field, x, r, false, start.views)
    end
    return o
end
# A record taken now may hold storage no other record covers (made on the path): it is
# recorded too, as the path left it, as replaying the record brings it back, and a later path
# may change it (an object a loop's exit parked holds, which a sibling path writes). At a join
# it is decided as any omitted storage (`adopt_omitted!`).
function record_reached!(o::Omitted, field::Symbol, @nospecialize(r), covered)
    field === :bits && return nothing
    vals = field === :heads ? anys(memory_of(getfield(getfield(r, 1), :mem))) : r
    for v in vals
        walk!(o.records, v, false, covered)
    end
    return nothing
end
# (the record of storage `x`, of the kind `field`, as it is now; a memory's bits copied for `s`)
function record_now(s::Snapshot, field::Symbol, @nospecialize(x))
    return if field === :heads
        head_of(x)
    elseif field === :bits
        bits_copy(s, x)
    else
        places(x)
    end
end
# Does storage `x` still hold what its record `r` (of the kind `field`) says? (`changes` lists
# what differs, place by place.)
function unchanged(field::Symbol, @nospecialize(x), @nospecialize(r))
    return if field === :heads
        head_of(x) === r
    elseif field === :bits
        same_array_bits(x, r)
    else
        !any(i -> place(x, i) !== r[i], eachindex(r::Vector{Any}))
    end
end
# At a join, storage a path's end omitted (`P.omits`): no name the program holds there reaches
# it.
# - A path's record replaces one its snapshot got after the path ended: a late root the other
#   path found records its storage as it was there (`register_root!`), not as this path left it.
# - Host storage the other path's end holds: this path's record joins its snapshot, where it
#   left it otherwise or changed it, and the merge (or `check_shared_state`) decides as for any
#   storage. Where it left it otherwise, no name reaches it after the join either (the name
#   that held it on one path cannot merge with the other path's value), and what the merge put
#   in it is no value once the region closes (`close_live!` exports what names reach): it is
#   left out as dead storage is (`left_out!`).
# - Elsewhere it is dead, as any dead value, and stays out of the merge. Host storage a path
#   changed, or both paths omitted, which the paths did not leave the same (`dropped`), holds
#   the last path's contents now (`left_out!`). (Storage made on a path has no older record:
#   records of it differ where the paths left it otherwise, `record_reached!`, as two exits
#   that leave the same new object with other contents.)
# - A traced value is not adopted (a place that holds it at the other end merges to a new
#   value), except that its record replaces a later one, and joins the snapshot with an adopted
#   record that holds it: the merge reads what this path left in it (`value_on`), where the
#   current data are the last path's. Where the paths leave it differently (`traced`; a
#   reduction hands its argument a new value, which counts), a global of the program that
#   reaches it is rejected (it may hold it through a holder no snapshot walked); no name the
#   interpreter knows reaches it after the join otherwise.
function adopt_omitted!(I::Interp, P1::PathState, P2::PathState)
    dropped = IdMap{Nothing}()
    traced = IdMap{Nothing}()
    for (P, Q) in ((P1, P2), (P2, P1))
        o = P.omits
        o === nothing && continue
        s = P.sx
        for field in RECORD_FIELDS
            mine, theirs = getfield(s, field), getfield(Q.sx, field)
            for (x, r) in getfield(o.records, field)
                changed = haskey(o.changed, x)
                if x isa Traced
                    haskey(mine, x) && (mine[x] = r)
                    q = other_record(Q, field, x)
                    q === nothing && haskey(theirs, x) && (q = theirs[x])
                    (q === nothing ? !changed : same_record(field, r, q)) ||
                        (traced[x] = nothing)
                    continue
                end
                split =
                    !haskey(mine, x) &&
                    haskey(theirs, x) &&
                    !same_record(field, r, theirs[x])
                split && (dropped[x] = nothing)
                if haskey(mine, x) || split || (changed && haskey(theirs, x))
                    mine[x] = r
                    haskey(o.records.views, x) && (s.views[x] = o.records.views[x])
                    field === :objs && with_held_records!(s.objs, o.records.objs, r)
                elseif !haskey(theirs, x)
                    q = other_record(Q, field, x)
                    (q === nothing ? !changed : same_record(field, r, q)) ||
                        (dropped[x] = nothing)
                end
            end
        end
    end
    left_out!(I, dropped, traced)
    return nothing
end
# (the records `from` has of traced values the places `saved` hold, for `objs` that has none.
# Host storage they hold is decided by its own record, above: one adopted here would answer
# whether this path's end held it.)
function with_held_records!(objs::IdMap{Any}, from::IdMap{Any}, saved::Vector{Any})
    for p in saved
        any_part(p) do t
            (t isa Traced && !haskey(objs, t) && haskey(from, t)) && (objs[t] = from[t])
            return false
        end
    end
    return nothing
end
function other_record(Q::PathState, field::Symbol, @nospecialize(x))
    return Q.omits === nothing ? nothing : get(getfield(Q.omits.records, field), x, nothing)
end
# Storage a path changed that no name of the program holds past a join, or past a loop's exits
# (an alias died; the merge split it; compiled code handed it to the body and the body changed
# it): what it holds after the join is unspecified. A global of the program that reaches it is
# rejected (compiled code given the program's module may read it after the join): one walk for
# host storage (`dropped`) and traced values (`traced`). Host storage is then marked
# (`I.diverged`), and the program reaching it again, or giving it to compiled code, is rejected
# (`handed!`, `given!`); a traced value the program reaches again only where compiled code kept
# it. Code that keeps storage the trace does not see (a package's buffer) and reads it after the
# join is outside the guarantee.
function left_out!(
    I::Interp, dropped::IdMap{Nothing}, traced::IdMap{Nothing}=IdMap{Nothing}()
)
    # (storage marked already was checked when it was marked: the program has not reached it
    # since, or it would have been rejected)
    foreach(x -> delete!(dropped, x), [x for (x, _) in dropped if haskey(I.diverged, x)])
    isempty(dropped) && isempty(traced) && return nothing
    xs = isempty(traced) ? dropped : merge!(copy(dropped), traced)
    global_reaches(I, xs) && throw(Unsupported("storage one path of traced control flow \
        changed, which no name holds past it, is held by a global of the program; its contents \
        after the join depend on the condition"))
    merge!(I.diverged, dropped)
    return nothing
end
# (records of one storage, of the kind `field`, that say the same)
function same_record(field::Symbol, @nospecialize(a), @nospecialize(b))
    return a === b || (
        if field === :bits
            same_array_bits(a, b)
        else
            field === :objs &&
                length(a) == length(b) &&
                all(i -> a[i] === b[i], eachindex(a))
        end
    )
end
function finish_paths!(
    I::Interp,
    fr::Frame,
    P1,
    P2,
    jt,
    closing::Bool,
    common::Vector{History},
    receipts::Union{Nothing,Receipts}=nothing,
)
    if P1 === nothing && P2 === nothing
        closing && internal("all paths left a region that must be closed")
        return Dead()
    end
    if P1 === nothing || P2 === nothing
        closing && internal("a path left a region that must be closed")
        live = P1 === nothing ? P2 : P1
        replay!(I, fr, live)
        live.ret isa Some && return live.ret
        fr.pc = jt.J
        return nothing
    end
    return unify!(I, fr, P1, P2, jt.J, closing, common, receipts)     # (which sets `fr.pc`)
end

# Branch at statement `pc` on a traced condition.
function fork!(
    I::Interp, fr::Frame, c::TracedRNumber{Bool}, pc::Int, dest::Int, stop::Int, guard
)
    pd = postdoms(I, fr.ci)
    Jraw = ipdom(pd, pc)
    pc in fr.openforks && throw(Unsupported("a traced loop condition is reached again from \
        its own body in `$(fr.meth.name)` in a way the prototype cannot represent"))
    backA = cfg_reaches(fr.code, pc + 1, pc, Jraw, stop)
    backB = cfg_reaches(fr.code, dest, pc, Jraw, stop)
    if backA || backB
        (backA && backB) && throw(Unsupported("both arms of a traced condition loop back \
            in `$(fr.meth.name)`"))
        return traced_while!(
            I,
            fr,
            c,
            pc,
            backA ? pc + 1 : dest,
            backA ? dest : pc + 1,
            Jraw,
            backA,
            stop,
            guard,
        )
    end
    jt = join_target(I, fr, Jraw, stop, guard)
    closing = !in_scope(I)
    closing && open_scope!(I)
    blks = (new_block!(I, IR.Type[]), new_block!(I, IR.Type[]))
    cf_cond_br(I, c, blks[1], IR.Value[], blks[2], IR.Value[])
    start = capture(I, fr, pc)
    push!(fr.openforks, pc)
    local P1, P2, rc
    try
        P1, P2, rc = run_both!(
            I,
            fr,
            jt,
            guard,
            (start, pc + 1, blks[1]),
            (start, dest, blks[2]),
            History[start.sx],
        )
    finally
        delete!(fr.openforks, pc)
    end
    I.nif += 1
    return finish_paths!(I, fr, P1, P2, jt, closing, History[start.sx], rc)
end

# Runs two paths to their join, each from its state (`(state, pc, block)`; the block to emit
# into, or `nothing`: the state's own): a condition's arms from its start, a loop's two exits
# from where each left. What compiled code first hands either (`handed!`) that `starts` do not
# record is recorded (`rc`): the second path starts from it as first handed (older than a
# record its state took since), and the first, which ended before, has it as handed
# (`received_since`).
function run_both!(
    I::Interp, fr::Frame, jt, guard, first::Tuple, second::Tuple, starts::Vector{History}
)
    rc = Receipts(I)
    nopen = length(I.receipts)
    push!(I.receipts, (starts, rc))
    local P1, P2
    try
        s1, pc1, b1 = first
        b1 === nothing ? replay!(I, fr, s1) : switch_block!(I, b1)
        P1 = run_path!(I, fr, pc1, jt, guard, s1, rc)
        s2, pc2, b2 = second
        # (as the first path's history is completed, `received_since`: what it took when
        # parked, or left dead, stands)
        replay!(I, fr, received_since(I, s2, rc, 0))
        b2 === nothing || switch_block!(I, b2)
        P2 = run_path!(I, fr, pc2, jt, guard, s2, rc)
    finally
        resize!(I.receipts, nopen)
    end
    return received_since(I, P1, rc), P2, rc
end
# A path that ended before compiled code first handed storage to a later one (`rc`, in the
# order handed) and did not hold it then: its record of it is the receipt. (Its snapshot may
# record it since, as the later path left it: a global the program read there,
# `register_root!`.) Storage it held when it ended, its snapshot recorded then (`taken_with`):
# that record stands (a loop's exit parked before a sibling path wrote what it holds, and handed
# it to compiled code, or read it through a holder).
function received_since(I::Interp, P, rc::Receipts, from::Union{Nothing,Int}=nothing)
    P === nothing && return P
    o = P.omits
    n0 = if from !== nothing
        from
    elseif o === nothing
        0
    else
        o.received
    end
    n0 == length(rc.order) && return P
    # (a new set of records: `P`'s stays as it was, for another join that parked it)
    rs, from = Snapshot(I), rc.records
    if o !== nothing
        for field in (:heads, :bits, :objs, :views)
            merge!(getfield(rs, field), getfield(o.records, field))
        end
    end
    for k in (n0 + 1):length(rc.order)
        x = rc.order[k]
        for field in RECORD_FIELDS
            haskey(getfield(from, field), x) || continue
            (haskey(getfield(rs, field), x) || taken_with(P.sx, field, x)) && continue
            getfield(rs, field)[x] = getfield(from, field)[x]
        end
        haskey(from.views, x) && (rs.views[x] = from.views[x])
    end
    return with_omits(
        P, Omitted(rs, o === nothing ? IdMap{Nothing}() : copy(o.changed), length(rc.order))
    )
end

# --- values inside a location --------------------------------------------------------------

function immutable_aggregate(@nospecialize(v))
    return !opaque(v) &&
           !(v isa Traced) &&
           !ismutabletype(typeof(v)) &&
           !isbitstype(typeof(v)) &&
           nfields(v) > 0 &&
           !(v isa ArrayLike)
end

# A value that is nothing but the values it holds (a tuple, an immutable struct, a simple
# vector): it has no identity and cannot be assigned into. Whatever takes such values apart
# (finding numbers, rebuilding, comparing two of them place by place, merging) uses `places`.
value_aggregate(@nospecialize(v)) = v isa Core.SimpleVector || immutable_aggregate(v)
# the same kind of value holding `vals` in those places
function with_parts(@nospecialize(v), vals::Vector{Any})
    n = something(findfirst(x -> x === UNDEF, vals), length(vals) + 1) - 1
    all(x -> x === UNDEF, view(vals, (n + 1):length(vals))) || throw(Unsupported("a \
        $(describe(typeof(v))) with a place that is not assigned before one that is"))
    if v isa Core.SimpleVector
        n == length(vals) ||
            throw(Unsupported("a simple vector with an element that is not \
assigned holds a traced value"))
        return Core.svec(vals...)
    end
    v isa Tuple && return Core.tuple(vals...)
    v isa NamedTuple && return named_like(v, v, vals)
    return new_struct(typeof(v), vals[1:n])
end
# Two values taken apart place by place in parallel, as a merge and a loop's promotion do: two
# tuples of one length, two named tuples with the same names (their field types may differ),
# or two values of one type made of other values. Not two functions: two closures are two
# functions, whatever they capture.
function alike_values(@nospecialize(a), @nospecialize(b))
    return (a isa Tuple && b isa Tuple && nfields(a) == nfields(b)) ||
           (
               a isa NamedTuple &&
               b isa NamedTuple &&
               tparams(typeof(a))[1] === tparams(typeof(b))[1]
           ) ||
           (typeof(a) === typeof(b) && value_aggregate(a) && !(a isa Function))
end
# Two of the same type with the same places assigned: the pairs of corresponding places.
function paired_parts(@nospecialize(a), @nospecialize(b))
    typeof(a) === typeof(b) || return nothing
    pa, pb = places(a), places(b)
    same_places(pa, pb) || return nothing
    return Tuple{Any,Any}[(pa[k], pb[k]) for k in eachindex(pa) if pa[k] !== UNDEF]
end
function same_places(pa, pb)
    return length(pa) == length(pb) &&
           all(k -> (pa[k] === UNDEF) == (pb[k] === UNDEF), eachindex(pa))
end

# Does the value contain a traced number, looking through value aggregates only?
has_number_leaf(@nospecialize(v)) = any_part(x -> x isa TracedRNumber, v)
# Does `pred` hold of the value or of a part of it, looking through value aggregates only?
function any_part(pred, @nospecialize(v))
    pred(v) && return true
    value_aggregate(v) || return false
    return any(x -> any_part(pred, x), places(v))
end
# A value of one of Reactant's own immutable types that stands for a value of a Julia type
# (a traced range for a range): whether it is identical to a Julia value, which is laid out
# and normalised differently, is not modelled.
function stands_in(@nospecialize(v))
    return (
        T = typeof(v);
        stand_in_kind(T) !== nothing &&
            (v isa Union{Number,AbstractArray} || contains_traced(v))
    )
end
# The kind of Julia value a type of such values stands for: its nearest supertype that is not
# Reactant's (a traced unit range: `AbstractUnitRange`; Reactant's RNG: `AbstractRNG`; `Any`
# if none). `nothing` for a type that is not one. Every immutable Reactant type with fields
# counts, and every abstract one (`RNumber`, `RArray`), whether or not it stands for a Julia
# value (an MLIR value is `Any`): conservative, as such a value is never compared or searched
# as the program's own.
function stand_in_kind(@nospecialize(T))
    get!(STAND_IN_KINDS, T) do
        (
            T isa DataType &&
            !ismutabletype(T) &&
            !issingletontype(T) &&
            !(T <: Type) &&
            !isprimitivetype(T) &&
            of_reactant(tname(T).module)
        ) || return nothing
        S = tsuper(T)
        while S !== Any && of_reactant(tname(S).module)
            S = tsuper(S)
        end
        return tname(S).wrapper
    end
end
const STAND_IN_KINDS = IdDict{Any,Any}()    # (a memo: looked up, never iterated)
# The parts of a type that the walks of types look into: the arms of a union; the bounds and
# body of a `UnionAll`; the element type of a `Vararg`; the parameters of a data type, one that
# is a value (`Val{x}`) by its type. A value's type can carry a type without the value holding
# one (an optional field that is `nothing`; `Tag{typeof(r)}()`; `Val(Tag{typeof(r)}())`).
function type_parts(@nospecialize(T))
    return if T isa Union
        anys(getfield(T, :a), getfield(T, :b))
    elseif T isa UnionAll
        anys(
            getfield(getfield(T, :var), :lb),
            getfield(getfield(T, :var), :ub),
            getfield(T, :body),
        )
    elseif T isa Core.TypeofVararg
        (isdefined(T, :T) ? anys(T.T) : Any[])
    elseif T isa DataType
        Any[p isa Union{Type,TypeVar,Core.TypeofVararg} ? p : typeof(p) for p in tparams(T)]
    else
        Any[]
    end
end
# Is the type, or a part of it at any depth, a data type for which `pred` holds? (`mentions`:
# a part of it.) A type variable is no type in particular.
function type_any(pred, memo::IdDict{Any,Bool}, @nospecialize(T))
    return T isa TypeVar ? false : ((T isa DataType && pred(T)) || mentions(pred, memo, T))
end
function mentions(pred, memo::IdDict{Any,Bool}, @nospecialize(T))
    return get!(() -> any(p -> type_any(pred, memo, p), type_parts(T)), memo, T)
end
# Reactant's types that stand for others. A value wrapper stands for exactly one Julia type and
# its values are compared by value: a traced number (`TracedRNumber{T}` for `T`), a traced enum
# (`TracedEnum{E}` for `E`). A stand-in stands for some value of its kind. A traced array's type
# stands for some array type too (`type_object_represented`): the caller's, or that of what an
# operation made (`[1.0] .* c` is a `Vector`, `(1:3) .+ c` a range).
value_wrapper_type(@nospecialize(S)) = S <: TracedRNumber || S <: Reactant.TracedEnum
value_wrapper(@nospecialize(x)) = x isa TracedRNumber || x isa Reactant.TracedEnum
is_representation(@nospecialize(S)) = value_wrapper_type(S) || stand_in_kind(S) !== nothing
function mentions_stand_in(@nospecialize(T))
    return mentions(S -> stand_in_kind(S) !== nothing, STAND_IN_MENTIONS, T)
end
const STAND_IN_MENTIONS = IdDict{Any,Bool}()    # (memos: looked up, never iterated)
const REPR_MENTIONS = IdDict{Any,Bool}()
# A module of Reactant's package: Reactant's own or one of its extensions' (whose types stand
# for the types of the package they extend for).
function of_reactant(m::Module)
    return (
        r = Base.moduleroot(m);
        r === Reactant ||
            r === Reactant.ReactantCore ||
            Base.get_extension(Reactant, nameof(r)) === r
    )
end
# The Julia type that a type made from traced number types stands for: `TracedRNumber{T}` is `T`
# wherever it appears (parameters, the arms of a union, `Vararg`, the body of a `UnionAll`).
# `nothing` where that is not known: a type that stands for any of a kind (a stand-in's, which
# Julia value it stands for is the value's; a traced array's: the caller's array type, or that of
# what an operation made), a bound of a `UnionAll`, a parameter that is a value.
function type_stood_for(@nospecialize(T))
    if T isa Union
        a, b = type_stood_for(getfield(T, :a)), type_stood_for(getfield(T, :b))
        return (a === nothing || b === nothing) ? nothing : Union{a,b}
    elseif T isa UnionAll
        v, b0 = getfield(T, :var), getfield(T, :body)
        (
            type_object_represented(getfield(v, :lb)) ||
            type_object_represented(getfield(v, :ub))
        ) && return nothing
        body = type_stood_for(b0)
        return if body === nothing
            nothing
        elseif body === b0
            T
        else
            UnionAll(v, body)
        end
    end
    (T isa DataType && type_object_represented(T)) || return T
    value_wrapper_type(T) && return tparams(T)[1]
    kind_stood_for(T) === nothing || return nothing
    ps = Any[param_stood_for(p) for p in tparams(T)]
    any(p -> p === NOT_TOLD, ps) && return nothing
    return try
        T <: Tuple ? Tuple{ps...} : tname(T).wrapper{ps...}
    catch
        nothing
    end
end
# (`NOT_TOLD` where the trace does not tell: `nothing` is a parameter a type may have)
function param_stood_for(@nospecialize(p))
    if p isa Type
        t = type_stood_for(p)
        return t === nothing ? NOT_TOLD : t
    end
    if p isa Core.TypeofVararg
        isdefined(p, :T) || return p
        t = type_stood_for(p.T)
        return if t === nothing
            NOT_TOLD
        elseif isdefined(p, :N)
            Vararg{t,p.N}
        else
            Vararg{t}
        end
    end
    (p isa TypeVar || !type_object_represented(typeof(p))) && return p
    # (a value of plain data of a type the trace tells, `Tag{typeof(c)}()`, `Tag{typeof(c)}(1)`,
    # `(Tag{typeof(c)}(1),)`: the value of the type it stands for, field by field; not a
    # primitive's bits)
    isbits(p) || return NOT_TOLD
    t = type_stood_for(typeof(p))
    (t isa DataType && isbitstype(t)) || return NOT_TOLD
    issingletontype(t) && return tinstance(t)
    n = nfields(p)
    (n == 0 || tfieldcount(t) != n) && return NOT_TOLD
    vals = Any[]
    for i in 1:n
        v = param_stood_for(getfield(p, i))
        (v === NOT_TOLD || v isa Type || !(v isa fieldtype(t, i))) && return NOT_TOLD
        push!(vals, v)
    end
    return new_struct(t, vals)
end
struct NotTold end
const NOT_TOLD = NotTold()
# Is the type a value wrapper's or a stand-in's, or made from one? (Not a traced array's: as a
# value it is an object, identical to another by being it, `identity_traced`.)
function mentions_wrapper_or_stand_in(@nospecialize(T))
    return type_any(is_representation, REPR_MENTIONS, T)
end
# Is the type made from any of Reactant's types that stand for others: a traced array's too,
# whose type stands for some array type (the caller's, a `Vector`, a range).
function type_object_represented(@nospecialize(T))
    return type_any(S -> S <: TracedRArray || is_representation(S), OBJECT_MENTIONS, T)
end
const OBJECT_MENTIONS = IdDict{Any,Bool}()      # (a memo: looked up, never iterated)
# The kind of Julia value a type stands for, where it stands for any of a kind: a stand-in's, or
# a traced array's (`AbstractArray`); `nothing` for other types.
function kind_stood_for(@nospecialize(T))
    return (T isa DataType && T <: TracedRArray) ? AbstractArray : stand_in_kind(T)
end
# Do two values without identity hold, at one place (at any depth through such values), two
# different objects with identity (not two arrays that may be one, depending on the path; not
# traced numbers, which are compared by value; not types, which may stand for other types)?
function distinct_parts(I::Interp, @nospecialize(a), @nospecialize(b))
    (value_aggregate(a) && value_aggregate(b)) || return false
    pa, pb = places(a), places(b)
    length(pa) == length(pb) || return false
    for (x, y) in zip(pa, pb)
        (x === UNDEF || y === UNDEF || x === y) && continue
        (value_wrapper(x) || value_wrapper(y)) && continue      # (numbers, enums: by value)
        (x isa Type || y isa Type) && continue      # (types: by what they stand for, `egal`)
        if has_identity(x) && has_identity(y)
            may_be_one_object(I, x, y) === nothing && return true
        elseif distinct_parts(I, x, y)
            return true
        end
    end
    return false
end
# Is identity with `v` a question about Reactant's representation of a Julia value?
# (a part with identity is identical by being the same object, whatever its type mentions)
function represented_differently(@nospecialize(v))
    return any_part(
        x -> !has_identity(x) && (stands_in(x) || mentions_stand_in(typeof(x))), v
    )
end
# Could a value of type `Ta` and one of type `Tb`, in the trace's representation, stand for one
# Julia value? A stand-in may stand for any Julia value of its kind; a traced number for a number
# of its type; anything else for a value of its own type constructor, with parameters that
# could stand for each other. With `eq` `==`: could the two types stand for equal types? (Two
# of one constructor are equal where their parameters are: invariant, or a tuple's covariant
# ones; of two constructors, never.)
function may_be_one(@nospecialize(Ta), @nospecialize(Tb), eq=(===))
    Ta === Tb && return true
    # (two types with nothing of a representation are the types they are)
    (type_object_represented(Ta) || type_object_represented(Tb)) || return eq(Ta, Tb)
    (Ta isa DataType && Tb isa DataType) || return true     # (unions, variables: not known)
    ka, kb = kind_stood_for(Ta), kind_stood_for(Tb)
    ka === nothing ||
        return kb !== nothing ? typeintersect(ka, kb) !== Union{} : of_kind(Tb, ka)
    kb === nothing || return of_kind(Ta, kb)
    (value_wrapper_type(Ta) || value_wrapper_type(Tb)) &&
        return represented_type(Ta) === represented_type(Tb)
    (tname(Ta) === tname(Tb) && length(tparams(Ta)) == length(tparams(Tb))) || return false
    return all(
        k -> param_may_be_one(tparams(Ta)[k], tparams(Tb)[k], eq), eachindex(tparams(Ta))
    )
end
# Two type parameters: types as above; values (plain data, symbols) are different unless their
# types may stand for one type and one of them is made from a representation.
function param_may_be_one(@nospecialize(p), @nospecialize(q), eq=(===))
    p === q && return true
    p isa Type && q isa Type && return may_be_one(p, q, eq)
    if p isa Core.TypeofVararg && q isa Core.TypeofVararg
        function same(f, g)
            return if isdefined(p, f)
                (isdefined(q, f) && g(getfield(p, f), getfield(q, f)))
            else
                !isdefined(q, f)
            end
        end
        return same(:N, ===) && same(:T, (x, y) -> may_be_one(x, y, eq))
    end
    (p isa Type || q isa Type) && return false
    return may_be_one(typeof(p), typeof(q)) &&
           (type_object_represented(typeof(p)) || type_object_represented(typeof(q)))
end
# Can a type constructor make values of the kind `K`?
function of_kind(@nospecialize(T), @nospecialize(K))
    return K === Any || T <: K || represented_type(T) <: K || tunwrap(tname(T).wrapper) <: K
end

# A named tuple of `vals` standing for `a` (and `b`): each field keeps the declared type it has
# in `a` or in `b` when that type can hold the value (a declared field type is part of the
# value's type), and takes the type of the value otherwise.
function named_like(a::NamedTuple, b::NamedTuple, vals::Vector{Any})
    fts = Any[
        field_type_holding(vals[i], fieldtype(typeof(a), i), fieldtype(typeof(b), i)) for
        i in eachindex(vals)
    ]
    k = findfirst(isnothing, fts)
    k === nothing ||
        throw(Unsupported("a named tuple field `$(tfieldname(typeof(a), k))` declared \
$(describe(fieldtype(typeof(a), k))) cannot hold a $(describe(typeof(vals[k])))"))
    return new_struct(NamedTuple{tparams(typeof(a))[1],Tuple{fts...}}, vals)
end
# The declared type of a field holding `v` where it was declared `ds[1]` (or one of `ds`): the
# first of `ds`, the type of `v`, and the union of `ds[1]` with it, that holds `v` and stands for
# the Julia type `ds[1]` stands for (`TracedRNumber{Int}` for `Int`; `nothing`: none). A
# declared field type is part of the value's type, so the Julia type is kept.
function field_type_holding(@nospecialize(v), ds...)
    for ft in (ds..., typeof(v), Union{ds[1],typeof(v)})
        (v isa ft && represented_type(ft) === represented_type(ds[1])) && return ft
    end
    return nothing
end

# The same value with every traced number replaced by `leaf(number)`. This is the one
# traversal of the number leaves of a value; its order is the order of the leaves.
function rebuild(leaf, @nospecialize(v))
    v isa TracedRNumber && return leaf(v)
    has_number_leaf(v) || return v
    return with_parts(v, Any[x === UNDEF ? x : rebuild(leaf, x) for x in places(v)])
end
# the numbers of a value, in the order `rebuild` visits them
function leaf_wrappers(@nospecialize(v))
    out = Any[]
    any_part(x -> (x isa TracedRNumber && push!(out, x); false), v)
    return out
end

writable_location(@nospecialize(x), i::Int) = x isa ArrayLike || !tisconst(typeof(x), i)

struct Mismatch <: Exception end
