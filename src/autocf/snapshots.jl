# ---------------------------------------------------------------------------------------------
# Snapshots of reachable mutable state
# ---------------------------------------------------------------------------------------------

struct Snapshot
    objs::IdMap{Any}       # mutable object => saved contents (Vector{Any})
    refs::IdMap{Int}       # traced wrapper => number of references seen
    traced::Vector{Any}         # traced wrappers in discovery order
    slotarrays::IdMap{Any} # slots vector => Frame
    bits::IdMap{Any}       # memory of plain data => a copy of it
    ssaarrays::IdMap{Any}  # temporaries vector => Frame
    copies::IdMap{Any}     # the interpreter's latest copy of each such memory
    heads::IdMap{Any}      # Array => (memory reference, size): which places of which memory
    views::IdMap{Any}      # memory => an array viewing it (to name its places)
    # (how many records of `heads`, `bits` and `objs` it had when `snapshot` took it; records
    # added since are a global's walk, `register_root!`. Empty for other snapshots)
    taken::Vector{Int}
end
function Snapshot(I)
    return Snapshot(
        IdMap{Any}(),
        IdMap{Int}(),
        Any[],
        IdMap{Any}(),
        IdMap{Any}(),
        IdMap{Any}(),
        I.copies,
        IdMap{Any}(),
        IdMap{Any}(),
        Int[],
    )
end
const RECORD_FIELDS = (:heads, :bits, :objs)
# (did `s` record storage `x` in `field` when it was taken?)
function taken_with(s::Snapshot, field::Symbol, @nospecialize(x))
    return !isempty(s.taken) &&
           among_first(getfield(s, field), s.taken[findfirst(==(field), RECORD_FIELDS)], x)
end
# What the program first reached in paths that may still be compared or undone (`handed!`,
# `given!`): storage their starts do not record (a traced value too), as first reached, in the
# order reached (a path that ended before a receipt never reached that storage,
# `received_since`).
struct Receipts
    records::Snapshot
    order::Vector{Any}
end
Receipts(I) = Receipts(Snapshot(I), Any[])

fieldnames(Array) == (:ref, :size) ||
    error("AutoCF: unexpected layout of Array in this Julia version")
# An `Array` is a head over a block of memory that other arrays may share (`reshape`, a global
# met late), and that holds places past its elements (`sizehint!`, `pop!`, `popfirst!`), which
# the program may show again (`resize!`, its head, a memory reference). A snapshot records the
# array's head, and the memory once, as the object it is: all its places.
head_of(x::Array) = (getfield(x, :ref), getfield(x, :size))
function restore_head!(x::Array, h)
    head_of(x) === h && return nothing
    setfield!(x, :ref, getfield(h, 1))
    setfield!(x, :size, getfield(h, 2))
    return nothing
end
# The memory whose data an array or a memory views: for a slice (Julia 1.11's `reshape` of a
# vector that does not fill its memory, `Base.wrap`), the memory it was cut from, as Base's
# `dataids` has it (a string's memory: itself). Two memory objects over the same data are one
# record. `slice_start`: where a slice starts in it, in places.
function memory_of(@nospecialize(x))
    return if x isa Array
        data_owner(getfield(getfield(x, :ref), :mem))
    elseif x isa GenericMemory
        data_owner(x)
    else
        x
    end
end
data_owner(m::GenericMemory) = (o = ccall(:jl_genericmemory_owner, Any, (Any,), m);
o isa typeof(m) ? o : m)     # (as Base's `dataids`: only a memory of its type)
# The memory whose places an array or a memory slice shows, where it is another object (a
# traversal goes on there: every place of the memory, past the array's elements too), else
# `nothing`.
owner_step(@nospecialize(x)) = (x isa ArrayLike && (m = memory_of(x)) !== x) ? m : nothing
function slice_start(m::GenericMemory)
    o = data_owner(m)
    z = taligned_sizeof(storage_eltype(m))
    (o === m || z == 0) && return 0
    return Int((UInt(getfield(m, :ptr)) - UInt(getfield(o, :ptr))) ÷ UInt(z))
end

# Not part of the state: code, types, tasks, and the operating-system resources and locks of
# Base (buffers, IO wrappers and channels are ordinary data).
const OPAQUE_TYPES = (
    Type,
    Module,
    Symbol,
    String,
    Core.TypeName,
    Method,
    Core.MethodInstance,
    Core.CodeInfo,
    Core.CodeInstance,
    Task,
    Ptr,
    Regex,
    Core.MethodTable,
    Interp,
    Frame,
    Undef,
    CondUndef,
    Skip,
    Core.Builtin,
    Core.IntrinsicFunction,
    Base.Condition,
)
const OpaqueType = Union{OPAQUE_TYPES...}
# (one `isa` a type: an `isa` of their union is a subtype query, on every value a walk meets)
@eval of_opaque_type(@nospecialize(x)) =
    $(foldr((T, e) -> :(x isa $T || $e), OPAQUE_TYPES; init=false))
function opaque(@nospecialize(x))
    return of_opaque_type(x) ||
           task_storage(x) ||
           mlir_handle(x) ||
           (
               (x isa IO || x isa Base.AbstractLock) &&
               from_base(x) &&
               !(x isa Base.GenericIOBuffer || x isa IOContext)
           )
end
from_base(@nospecialize(x)) = of_base(tmodule(typeof(x)))
# (the task's local storage, `task_local_storage()`, as a task is: Reactant keeps the state of the
# trace there, its stacks of MLIR blocks and contexts and its caches, which the interpreter must
# neither record nor put back)
task_storage(@nospecialize(x)) = x isa IdDict{Any,Any} && x === current_task().storage
# (handles into the IR being built: values of the types of `Reactant.MLIR` and its submodules)
function mlir_handle(@nospecialize(x))
    M = tmodule(typeof(x))
    while true
        M === Reactant.MLIR && return true
        P = parentmodule(M)
        P === M && return false
        M = P
    end
end

# The places of a value or an object, in order (`UNDEF`: not assigned): the elements of an
# array, a memory or a simple vector, else the fields. Whatever takes program values apart
# (snapshots, merges, comparisons, searches, rebuilding, `===`, splatting) uses these (`place`
# and `nplaces` one at a time), so all agree on what the places are, and no method of the
# program runs (no `length` or `iterate` of a tuple of its types).
places(@nospecialize(x)) = Any[place(x, i) for i in 1:nplaces(x)]
# the place `i` of `x` as it is now, of `nplaces(x)`
function place(@nospecialize(x), i::Int)
    x isa ArrayLike && return i <= storage_length(x) ? storage_place(x, i) : UNDEF
    x isa Core.SimpleVector && return isassigned(x, i) ? x[i] : UNDEF
    return isdefined(x, i) ? getfield(x, i) : UNDEF
end
function nplaces(@nospecialize(x))
    return if x isa ArrayLike
        storage_length(x)
    elseif x isa Core.SimpleVector
        length(x)
    else
        nfields(x)
    end
end
# what the assigned places hold (an array of plain data holds no value to look into)
function children(@nospecialize(x))
    return if (x isa ArrayLike && isbitstype(storage_eltype(x)))
        ()
    else
        (v for v in places(x) if v !== UNDEF)
    end
end
# An array's or a memory's elements, by builtins: no method a program may define for its own
# element type (`eltype`, `getindex`, `isassigned`, `length`) runs.
function storage_eltype(@nospecialize(x))
    return x isa Array ? tparams(typeof(x))[1] : tparams(typeof(x))[2]
end
function storage_length(@nospecialize(x))
    return x isa Array ? (n = 1;
    for d in getfield(x, :size)
        n *= d
    end;
    n) : getfield(x, :length)
end
function storage_ref(@nospecialize(x), i::Int)
    return Core.memoryrefnew(
        x isa Array ? getfield(x, :ref) : Core.memoryrefnew(x), i, true
    )
end
function storage_order(@nospecialize(x))
    return if (x isa GenericMemory && tparams(typeof(x))[1] === :atomic)
        (check_atomic_layout(typeof(x)); :sequentially_consistent)
    else
        :not_atomic
    end
end
# Julia 1.11's runtime places an atomic memory's inline element of a size other than 1, 2, 4
# or 8 bytes differently from compiled code: 3, 5, 6 and 7 bytes are read and written at other
# bytes, and past 8 the runtime takes a lock compiled code does not (fixed in 1.12). The
# interpreter's builtin calls, and its snapshots, are the runtime's, so such a memory is
# rejected where the interpreter makes a reference into it or reads it.
function check_atomic_layout(@nospecialize(M))
    (VERSION >= v"1.12" || tparams(M)[1] !== :atomic) && return nothing
    T = tparams(M)[2]
    (!stored_inline(T) || (T isa DataType && Core.sizeof(T) in (0, 1, 2, 4, 8))) &&
        return nothing
    throw(
        Unsupported(
            "an atomic memory of `$(describe(T))`, whose elements Julia $(VERSION)'s \
runtime does not place as compiled code does"
        ),
    )
end
function storage_place(@nospecialize(x), i::Int)
    ref, o = storage_ref(x, i), storage_order(x)
    return if Core.memoryref_isassigned(ref, o, false)
        Core.memoryrefget(ref, o, false)
    else
        UNDEF
    end
end
function storage_set!(@nospecialize(x), i::Int, @nospecialize(v))
    return (Core.memoryrefset!(storage_ref(x, i), v, storage_order(x), false); v)
end
function storage_unset!(@nospecialize(x), i::Int)
    ref = storage_ref(x, i)
    GC.@preserve x unset_at!(
        getfield(ref, :ptr_or_offset)::Ptr{Cvoid},
        storage_eltype(x),
        storage_order(x) !== :not_atomic,
        "an element of $(describe(typeof(x)))",
    )
    return nothing
end
# A place made unassigned again, at `p`, holding a `T`: as Julia allocates it, zeros (a
# reference cleared; an inline value that holds references zeroed, its first one null). An
# atomic place, one word at most (a larger inline value is guarded by a lock).
function unset_at!(p::Ptr{Cvoid}, @nospecialize(T), atomic::Bool, what::String)
    if !stored_inline(T)
        Core.Intrinsics.atomic_pointerset(
            Ptr{Ptr{Cvoid}}(p), C_NULL, atomic ? :sequentially_consistent : :monotonic
        )
    elseif !atomic
        ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), p, 0, Core.sizeof(T))
    elseif Core.sizeof(T) == sizeof(UInt)
        Core.Intrinsics.atomic_pointerset(Ptr{UInt}(p), UInt(0), :sequentially_consistent)
    else
        throw(Unsupported("cannot make $(what) unassigned again"))
    end
    return nothing
end
# Plain data as bytes (not for an atomic memory, whose layout may differ: element by element)
storage_ptr(@nospecialize(x)) = getfield(storage_ref(x, 1), :ptr_or_offset)::Ptr{Cvoid}
storage_bytes(@nospecialize(x)) = storage_length(x) * taligned_sizeof(storage_eltype(x))
function by_bytes(@nospecialize(a), @nospecialize(b))
    return storage_order(a) === :not_atomic && storage_order(b) === :not_atomic
end
function new_memory(@nospecialize(T), n::Int)
    return ccall(:jl_alloc_genericmemory, Any, (Any, Int), Memory{T}, n)
end
function copy_bits!(dst, src)
    n = storage_length(src)
    n == 0 && return dst
    if by_bytes(dst, src)
        GC.@preserve dst src ccall(
            :memmove,
            Ptr{Cvoid},
            (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
            storage_ptr(dst),
            storage_ptr(src),
            storage_bytes(src),
        )
    else
        for i in 1:n
            storage_set!(dst, i, storage_place(src, i))
        end
    end
    return dst
end
# The type of what a reference, an array or a memory reference holds, from its type
function place_eltype(@nospecialize(x))
    return if x isa Base.RefValue
        tparams(typeof(x))[1]
    elseif x isa Core.GenericMemoryRef
        tparams(typeof(x))[2]
    else
        storage_eltype(x::ArrayLike)
    end
end
# A dict's keys, from its storage (an `IdDict` keeps each key before its value)
function stored_keys(@nospecialize(d))
    d isa Dict && return anys(getfield(d, :keys))
    ht = getfield(d, :ht)
    return Any[storage_place(ht, i) for i in 1:2:storage_length(ht)]
end

const ArrayLike = Union{Array,GenericMemory}
# Unassigned places. A place whose declared type is made from a traced value's, and stands for
# plain data in Julia (`Vector{typeof(c)}(undef, n)`), is always assigned in Julia, with contents
# that are not specified. The trace's holds a reference and is not assigned. It stays so until
# the program assigns it: reading it is an error, which is rejected (it is given what depends on
# the trace), and so is asking whether it is assigned (`reflection`; in compiled code, the
# overlays of `plain_places.jl`). Where only one path of a condition, or a loop's body, assigns
# a traced number, the other gets a zero (`contents_for`): any number may be there in Julia.

# What an unassigned place of declared type `E` is in Julia: `:same` (a type not made from a
# traced value's, laid out as Julia's), `:plain` (plain data Julia keeps inline: always
# assigned, with contents not specified), `:object` (Julia's holds a reference: not assigned
# either) or `:unknown` (the trace does not tell which: a traced array may stand for a range).
function place_kind(@nospecialize(E))
    r = get(PLACE_KIND, E, nothing)
    r === nothing || return r::Symbol
    r = if !type_object_represented(E)
        :same
    else
        t = type_stood_for(E)
        if t === nothing
            :unknown
        elseif inline_plain(t)
            :plain
        else
            :object
        end
    end
    return PLACE_KIND[E] = r
end
const PLACE_KIND = IdDict{Any,Symbol}()
# (Julia's place of type `t` is stored inline and holds no reference, which alone may be unset:
# a union of plain data, a struct of plain data and such unions)
function inline_plain(@nospecialize(t))
    return stored_inline(t) &&
           (t isa Union || (t isa DataType && tlayout(t).npointers == 0))
end
# May a place of declared type `E` that is not assigned be assigned in Julia?
place_in_doubt(@nospecialize(E)) = (k = place_kind(E); k === :plain || k === :unknown)
# A value for a place `i` of `x` that is not assigned, where Julia's holds a number that is not
# specified; `nothing` for any other place.
function contents_for(@nospecialize(x), i::Int)
    (x isa ArrayLike || (has_identity(x) && !(x isa Core.SimpleVector))) || return nothing
    x isa ArrayLike || !tisconst(typeof(x), i) || return nothing
    E = x isa ArrayLike ? storage_eltype(x) : fieldtype(typeof(x), i)
    return if E isa DataType && E <: TracedRNumber
        promote_number(zero(tparams(E)[1]))
    else
        nothing
    end
end

# Storage the interpreter knows the places of, and their element type from its type
const Storage = Union{ArrayLike,Base.RefValue,Core.GenericMemoryRef}
# The order in which the interpreter itself reads or assigns field `k` of a `T` (an atomic
# field cannot be assigned without one).
function field_order(@nospecialize(T), k)
    return if tisatomic(T, k isa Symbol ? Base.fieldindex(T, k) : k)
        :sequentially_consistent
    else
        :not_atomic
    end
end
# Is the object storage (it has an identity and can be assigned into)?
# (a simple vector cannot be assigned into: it is a value, whatever `ismutabletype` says)
function has_identity(@nospecialize(x))
    return x isa ArrayLike || (ismutabletype(typeof(x)) && !(x isa Core.SimpleVector))
end

# A memory of plain data is recorded as a copy. Snapshots taken while it does not change share
# the copy.
# (as bytes, by the runtime: no method of the program runs. A copy is a `Memory` of the same
# element type.)
function same_array_bits(a, b)
    n = storage_length(a)
    n == storage_length(b) || return false
    n == 0 && return true
    (thaspadding(storage_eltype(a)) || !by_bytes(a, b)) &&
        return all(i -> storage_place(a, i) === storage_place(b, i), 1:n)
    return GC.@preserve a b (
        ccall(
            :memcmp,
            Cint,
            (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t),
            storage_ptr(a),
            storage_ptr(b),
            storage_bytes(a),
        ) == 0
    )
end
function bits_copy(s::Snapshot, x)
    c = get(s.copies, x, nothing)
    (c !== nothing && same_array_bits(x, c)) && return c
    return s.copies[x] = copy_bits!(new_memory(storage_eltype(x), storage_length(x)), x)
end
# (of a memory, whose length is fixed)
restore_bits!(x, c) = (same_array_bits(x, c) || copy_bits!(x, c); nothing)

# (`stop(x)`: storage not to walk into, as every receipt records it, `handed!`)
function walk!(s::Snapshot, @nospecialize(x), count::Bool, stop=nothing)
    opaque(x) && return nothing
    T = typeof(x)
    has_identity(x) && stop !== nothing && stop(x) && return nothing
    if x isa Traced
        count && (s.refs[x] = get(s.refs, x, 0) + 1)
        if !haskey(s.objs, x)
            push!(s.traced, x)
            s.objs[x] = places(x)
        end
        return nothing
    end
    isbitstype(T) && return nothing
    if !has_identity(x)                 # a value: what it holds, wherever it is held
        foreach(v -> walk!(s, v, count, stop), children(x))
        return nothing
    end
    if x isa Array
        # (the memory of the head recorded: a late walk, `register_root!`, keeps an earlier one)
        h = get(s.heads, x, nothing)
        h === nothing && (h = s.heads[x] = head_of(x))
        m = memory_of(getfield(getfield(h, 1), :mem))
        haskey(s.views, m) || (s.views[m] = x)
        return walk!(s, m, count, stop)
    elseif x isa GenericMemory && (o = data_owner(x)) !== x
        return walk!(s, o, count, stop)
    elseif x isa ArrayLike && isbitstype(storage_eltype(x))
        haskey(s.bits, x) || (s.bits[x] = bits_copy(s, x))
        return nothing
    end
    haskey(s.objs, x) && return nothing
    saved = places(x)
    s.objs[x] = saved
    for v in saved
        walk!(s, v, count, stop)
    end
    return nothing
end

# Temporaries and locals that may still be read, before each statement (backward dataflow).
# What is dead is not part of the state: it is neither recorded, restored, merged nor carried.
function liveness(I::Interp, ci::Core.CodeInfo)
    return get!(I.live, ci) do
        code = ci.code
        n = length(code)
        ssause = [BitSet() for _ in 1:n]
        slotuse = [BitSet() for _ in 1:n]
        slotdef = zeros(Int, n)
        function scan(pc::Int, @nospecialize(x))
            if x isa Core.SSAValue
                push!(ssause[pc], x.id)
            elseif x isa Core.SlotNumber
                push!(slotuse[pc], x.id)
            elseif x isa Expr
                for a in x.args
                    scan(pc, a)
                end
            elseif x isa Core.GotoIfNot
                scan(pc, x.cond)
            elseif x isa Core.ReturnNode
                isdefined(x, :val) && scan(pc, x.val)
            end
            return nothing
        end
        for pc in 1:n
            st = code[pc]
            if st isa Expr && st.head === :(=) && st.args[1] isa Core.SlotNumber
                slotdef[pc] = st.args[1].id
                scan(pc, st.args[2])
            elseif st isa Core.NewvarNode
                slotdef[pc] = st.slot.id
            else
                scan(pc, st)
            end
        end
        ssa = [BitSet() for _ in 1:(n + 1)]
        slots = [BitSet() for _ in 1:(n + 1)]
        changed = true
        while changed
            changed = false
            for pc in n:-1:1
                a = copy(ssause[pc])
                b = BitSet()
                for nx in successors(code, pc)
                    1 <= nx <= n || continue
                    union!(a, ssa[nx])
                    union!(b, slots[nx])
                end
                delete!(a, pc)
                slotdef[pc] == 0 || delete!(b, slotdef[pc])
                union!(b, slotuse[pc])
                if a != ssa[pc] || b != slots[pc]
                    ssa[pc] = a
                    slots[pc] = b
                    changed = true
                end
            end
        end
        (; ssa, slots)
    end
end

# What a frame still holds of its own while the method called by its statement `p` runs: what
# is live after it, but for the slot the statement assigns (which has its old value until
# then).
function after_call(fr::Frame, p::Int, set, slots::Bool)
    here = copy(set[p + 1])
    st = fr.code[p]
    slots &&
        st isa Expr &&
        st.head === :(=) &&
        st.args[1] isa Core.SlotNumber &&
        delete!(here, st.args[1].id)
    slots || delete!(here, p)
    return here
end

# Everything reachable from the frames (locals and the temporaries live at each frame's current
# statement; `pc` overrides it for the innermost frame), from touched globals and from `extra`.
# `also`: a second statement the innermost frame may continue at (a loop header leads both
# into the body and to the exit).
function snapshot(I::Interp, pc::Int=-1, @nospecialize(extra = nothing), also::Int=0)
    s = Snapshot(I)
    for (x, _) in I.roots
        walk!(s, x, true)
    end
    for x in I.pending
        walk!(s, x, true)
    end
    top = isempty(I.frames) ? nothing : I.frames[end]
    for (depth, fr) in enumerate(I.frames)
        p = (fr === top && pc > 0) ? pc : fr.pc
        live = liveness(I, fr.ci)
        inside = 1 <= p <= length(fr.code)
        # A frame waiting for a method it called itself: the operands of that call are the
        # callee's now, so what the frame holds is what is live after the call. Where compiled code is in between, it holds them: before.
        waiting = fr !== top && inside && p < length(fr.code) && !I.frames[depth + 1].native
        for (vals, table, set) in
            ((fr.slots, s.slotarrays, live.slots), (fr.ssa, s.ssaarrays, live.ssa))
            saved = Vector{Any}(undef, length(vals))
            fill!(saved, SKIP)
            if inside
                here = if (fr === top && 1 <= also <= length(fr.code))
                    union(set[p], set[also])
                elseif waiting
                    after_call(fr, p, set, vals === fr.slots)
                else
                    set[p]
                end
                for id in here
                    v = isassigned(vals, id) ? vals[id] : UNDEF
                    saved[id] = v
                    walk!(s, v, true)
                end
            end
            s.objs[vals] = saved
            table[vals] = fr
        end
    end
    # what is being returned holds its numbers like any place; at the `return` statement
    # itself the operand is still a live local and has been counted there
    extra isa Some && walk!(
        s,
        something(extra),
        top === nothing || !(1 <= ((pc > 0) ? pc : top.pc) <= length(top.code)),
    )
    check_frozen(I)
    append!(s.taken, (length(getfield(s, f)) for f in RECORD_FIELDS))
    push!(I.snaps, s)
    return s
end

struct Change
    obj::Any
    key::Any        # field or element index; or, of an Array, :length (its number of
    # elements) or :storage (its head); of a memory of plain data, :contents
    old::Any
    new::Any
end

isundef(@nospecialize(v)) = v === UNDEF || v === CONDUNDEF

# `markers`: `x` is a frame's vector of locals or temporaries, where "unassigned" is a value.
function write_at!(@nospecialize(x), i::Int, @nospecialize(v), markers::Bool=false)
    if x isa ArrayLike
        if isundef(v)
            if markers
                storage_set!(x, i, v)
            elseif storage_place(x, i) !== UNDEF
                storage_unset!(x, i)
            end
        else
            storage_set!(x, i, v)
        end
    else
        T = typeof(x)
        if isundef(v)
            isdefined(x, i) || return nothing
            what = "field $(tfieldname(T, i)) of $(describe(T))"
            ismutable(x) || throw(Unsupported("cannot make $(what) unassigned again"))
            GC.@preserve x unset_at!(
                pointer_from_objref(x) + fieldoffset(T, i),
                fieldtype(T, i),
                tisatomic(T, i),
                what,
            )
            return nothing
        end
        tisconst(T, i) &&
            internal("write to const field $(tfieldname(T, i)) of $(describe(T))")
        setfield!(x, i, v, field_order(T, i))
    end
    return nothing
end

function changes(s::Snapshot)
    out = Change[]
    for (x, h) in s.heads
        cur = head_of(x)
        cur === h && continue
        push!(
            out,
            if prod(getfield(cur, 2)) == prod(getfield(h, 2))
                Change(x, :storage, h, cur)
            else
                Change(x, :length, prod(getfield(h, 2)), prod(getfield(cur, 2)))
            end,
        )
    end
    for (x, c) in s.bits
        same_array_bits(x, c) || push!(out, Change(x, :contents, c, bits_copy(s, x)))
    end
    for (x, saved) in s.objs
        saved = saved::Vector{Any}
        for i in 1:length(saved)
            saved[i] === SKIP && continue
            cur = place(x, i)
            cur === saved[i] || push!(out, Change(x, i, saved[i], cur))
        end
    end
    return out
end

# A local of the frame, as messages name it (one the lowering made has no name of the program's)
function local_name(fr::Frame, id::Int)
    nm = fr.ci.slotnames[id]
    return (
        if nm === Symbol("") || startswith(string(nm), "#")
            "a local the compiler made"
        else
            "local variable `$(nm)`"
        end
    ) * " in `$(fr.meth.name)`"
end
# The place `key` of `x` (a field, an element, a local, a temporary) as the program names it.
function location_name(s::Snapshot, @nospecialize(x), key)
    fr = get(s.slotarrays, x, nothing)
    fr === nothing || return local_name(fr, key)
    haskey(s.ssaarrays, x) && return "a temporary in `$(s.ssaarrays[x].meth.name)`"
    key === :length && return "length of $(describe(typeof(x)))"
    key === :storage && return "memory of a $(describe(typeof(x)))"
    a = x isa GenericMemory ? get(s.views, x, nothing) : nothing
    if a !== nothing        # (a memory: by an array viewing it)
        key === :contents && return "contents of a $(describe(typeof(a)))"
        h = get(s.heads, a, nothing)
        h === nothing && return "an element of a $(describe(typeof(a)))"
        i =
            key - Core.memoryrefoffset(getfield(h, 1)) -
            slice_start(getfield(getfield(h, 1), :mem)) + 1
        return if 1 <= i <= prod(getfield(h, 2))
            "$(describe(typeof(a)))[$(i)]"
        else
            "the memory of a $(describe(typeof(a))) past its elements"
        end
    end
    key === :contents && return "contents of a $(describe(typeof(x)))"
    x isa ArrayLike && return "$(describe(typeof(x)))[$(key)]"
    return "$(tname(typeof(x)).name).$(tfieldname(typeof(x), key))"
end
locname(s::Snapshot, c::Change) = location_name(s, c.obj, c.key)

# Does anything reachable from `x` hold a traced value? (from a call: its function or arguments)
contains_traced(@nospecialize(x)) = reaches(is_traced, x, ())
is_traced(@nospecialize(x), _) = x isa Traced

# Does the snapshot `s` record storage `x` (an array's head, an object's places, a memory's
# bits)? And every storage it records.
function recorded(s::Snapshot, @nospecialize(x))
    return haskey(s.heads, x) || haskey(s.objs, x) || haskey(s.bits, x)
end
function recorded_storage(s::Snapshot)
    return Iterators.flatten((keys(s.objs), keys(s.bits), keys(s.heads)))
end
# What two states both record (a loop's two exits, each with its omitted records). What each
# exit records, its replay puts back; what only one records, the receipts record as the first
# continuation reaches it, and the second gets back as received before it continues
# (`received_since`), unless it recorded it itself.
struct Both
    a::Vector{Snapshot}
    b::Vector{Snapshot}
end
function recorded(s::Both, @nospecialize(x))
    return any(t -> recorded(t, x), s.a) && any(t -> recorded(t, x), s.b)
end
# (a snapshot, or what states have in common: the starts of paths and their common history)
const History = Union{Snapshot,Both}
# (into `into`, the records of `t` of storage that neither it nor a snapshot of `starts`
# records: a traced value's too, which the program may update in place)
function first_records!(into::Receipts, t::Snapshot, starts)
    r = into.records
    for field in RECORD_FIELDS, (x, rec) in getfield(t, field)
        (recorded(r, x) || any(s -> recorded(s, x), starts)) && continue
        getfield(r, field)[x] = rec
        push!(into.order, x)
        haskey(t.views, x) && (r.views[x] = t.views[x])
    end
    return nothing
end
# What `x` reaches as the snapshot `s` records it (its objects, traced values, arrays and
# their memory), into `out`.
function recorded_reach!(out::IdMap{Nothing}, s::Snapshot, @nospecialize(x))
    (opaque(x) || isbitstype(typeof(x))) && return nothing
    if !has_identity(x) && !(x isa Traced)
        foreach(c -> recorded_reach!(out, s, c), children(x))
        return nothing
    end
    haskey(out, x) && return nothing
    out[x] = nothing
    if x isa Array
        h = get(s.heads, x, nothing)
        h === nothing || recorded_reach!(out, s, memory_of(getfield(getfield(h, 1), :mem)))
    elseif (m = owner_step(x)) !== nothing
        recorded_reach!(out, s, m)
    elseif !(x isa Traced)
        saved = get(s.objs, x, nothing)
        saved === nothing || foreach(c -> recorded_reach!(out, s, c), saved)
    end
    return nothing
end

# The search of what values reach, the one every question of the kind asks: is there, among the
# values reachable from `f` and `args` through their places, one where `hit(x, s)` holds? `s`
# is a state passed from a value to its places by `next` (`s0` at `f` and each argument;
# `through_identity`: whether the value was reached through an object with identity), `true`
# the stronger: an object is looked into once in each state it is reached in, `false` first,
# and not again in `false` once looked into in `true`. A value is looked into where it is not
# traced or opaque, `enter(x, s)` holds, and it is not plain data whose type `bits` says holds
# nothing sought (a plain value's type is made from its parts' types, which `hit` sees); the
# elements of an array or a memory are looked into where `elements` holds of their type; an
# array's are those of its whole memory (its data owner's), as a snapshot records them. Each
# place looked at is a step; past `budget` steps the answer is `past`: yes, unless the caller
# reads "not known" its own way (`past = nothing`).
function reaches(
    hit::H,
    @nospecialize(f),
    @nospecialize(args);
    s0::Bool=false,
    enter::E=always,
    next::N=same_state,
    bits::B=never,
    elements::L=always1,
    budget::Int=typemax(Int),
    past::Union{Bool,Nothing}=true,
) where {H,E,N,B,L}
    seen = IdMap{Bool}()
    left = Ref(budget)
    function go(@nospecialize(x), s::Bool)
        (left[] -= 1) < 0 && return true
        hit(x, s) && return true
        (x isa Traced || opaque(x)) && return false
        T = x isa ArrayLike ? storage_eltype(x) : typeof(x)
        (isbitstype(T) && !bits(T)) && return false
        enter(x, s) || return false
        if has_identity(x)
            prev = get(seen, x, nothing)
            (prev !== nothing && (prev || !s)) && return false
            seen[x] = s
        end
        (x isa ArrayLike && !elements(T)) && return false
        s2 = next(x, s)
        (m = owner_step(x)) === nothing || return go(m, s2)
        for i in 1:nplaces(x)
            c = place(x, i)
            # (an unassigned place costs no step: a memory's spare capacity is cheap to pass)
            c === UNDEF || go(c, s2) && return true
        end
        return false
    end
    found = go(f, s0) || any(a -> go(a, s0), args)
    return left[] < 0 ? past : found
end
always(@nospecialize(x), s::Bool) = true
always1(@nospecialize(T)) = true
never(@nospecialize(T)) = false
same_state(@nospecialize(x), s::Bool) = s
through_identity(@nospecialize(x), s::Bool) = s || has_identity(x)

is_mlir_field(c::Change) = c.obj isa Traced && is_data_field(c.obj, c.key)

# (a host number of a type Reactant traces and makes constants of: it can become a traced number)
function promotable_number(@nospecialize(x))
    return x isa Union{Bool,Reactant.ReactantFloatInt,Reactant.ReactantComplexFloat}
end
# Is `h` a host number that `x`, a host or traced number of its type, may be promoted with?
function promotes_with(@nospecialize(h), @nospecialize(x))
    return promotable_number(h) &&
           (typeof(x) === typeof(h) || x isa TracedRNumber{typeof(h)})
end

function promote_number(@nospecialize(x))
    return Reactant.promote_to(TracedRNumber{typeof(x)}, x)
end

same_traced_kind(a::TracedRNumber{T}, b::TracedRNumber{T}) where {T} = true
function same_traced_kind(a::TracedRArray{T,N}, b::TracedRArray{T,N}) where {T,N}
    return size(a) == size(b)
end
same_traced_kind(@nospecialize(a), @nospecialize(b)) = false

fresh_like(a::TracedRNumber{T}) where {T} = TracedRNumber{T}((), nothing)
# a traced number of a host number's type, bound to no value (for asking what a value would be)
unbound_like(@nospecialize(h)) = TracedRNumber{typeof(h)}((), nothing)
fresh_like(a::TracedRArray{T,N}) where {T,N} = TracedRArray{T,N}((), nothing, size(a))
