# ---------------------------------------------------------------------------------------------
# Builtins: what each does, and the meanings of calls
# ---------------------------------------------------------------------------------------------

# What the interpreter has to know about a builtin, and about the functions of Base that are
# another spelling of one (`setproperty!` and its relatives). Every builtin is listed: one that
# is not (a later Julia's) is not run.
struct Traits
    field::Bool         # assigns a field
    glob::Bool          # assigns a global binding
    calls::Bool         # calls a function it is given: compiled code as far as writes go
end
const PLAIN = Traits(false, false, false)
const TRAITS = IdMap{Traits}()
function classify!(mod::Module, names; field=false, glob=false, calls=false)
    for n in names
        isdefined(mod, n) || continue
        f = getfield(mod, n)
        t = get(TRAITS, f, PLAIN)
        TRAITS[f] = Traits(t.field | field, t.glob | glob, t.calls | calls)
    end
end
classify!(Core, (:setfield!,); field=true)
classify!(Core, (:setglobal!,); glob=true)
classify!(Core, (:finalizer,); calls=true)
classify!(Base, (:setproperty!,); field=true, glob=true)
classify!(
    Core,
    (
        :<:,
        :(===),
        :_abstracttype,
        :_apply_iterate,
        :_call_latest,
        :_compute_sparams,
        :_equiv_typedef,
        :_expr,
        :_primitivetype,
        :_setsuper!,
        :_structtype,
        :_svec_ref,
        :_typebody!,
        :_typevar,
        :applicable,
        :apply_type,
        :compilerbarrier,
        :current_scope,
        :donotdelete,
        :fieldtype,
        :get_binding_type,
        :getfield,
        :getglobal,
        :ifelse,
        :invoke,
        :isa,
        :isdefined,
        :memoryref_isassigned,
        :memoryrefget,
        :memoryrefnew,
        :memoryrefoffset,
        :memoryrefset!,
        :nfields,
        :set_binding_type!,
        :sizeof,
        :svec,
        :throw,
        :tuple,
        :typeassert,
        :typeof,
    ),
)
# Not interpreted: what assigns a place depending on what it holds (atomic modifications, swaps
# and replacements, `@atomic x.n += 1`), or calls a function outside Reactant's method table.
# (Builtins, and Base's methods of the property forms. Compiled code uses them as it does.)
const NOT_INTERPRETED = IdMap{Nothing}()
for (mod, names) in (
        (
            Core,
            (
                :swapfield!,
                :modifyfield!,
                :replacefield!,
                :setfieldonce!,
                :swapglobal!,
                :modifyglobal!,
                :replaceglobal!,
                :setglobalonce!,
                :memoryrefswap!,
                :memoryrefmodify!,
                :memoryrefreplace!,
                :memoryrefsetonce!,
                :_call_in_world,
                :_call_in_world_total,
                :_apply_pure,
            ),
        ),
        (Base, (:swapproperty!, :modifyproperty!, :replaceproperty!, :setpropertyonce!)),
    ),
    n in names

    isdefined(mod, n) && (NOT_INTERPRETED[getfield(mod, n)] = nothing)
end
function not_interpreted(@nospecialize(f))
    throw(Unsupported("`$(describe(f))` is not interpreted (an \
atomic modification, swap or replacement, or a call in another world)"))
end
function traits(@nospecialize(f))
    t = get(TRAITS, f, nothing)
    t === nothing || return t
    haskey(NOT_INTERPRETED, f) && not_interpreted(f)
    # (an intrinsic computes on bits; a function of Base that got here is a module method)
    (f isa Core.IntrinsicFunction || !(f isa Core.Builtin)) && return PLAIN
    throw(Unsupported("the builtin `$(describe(f))` is not known to the interpreter"))
end
# Is whether `v` is identical to another value something the trace decides, directly or in a
# part without identity (which is identical to another when its parts are)? A traced number or
# enum is identical to another by value; a frozen array is one on some paths only; a traced
# array the caller did not give may be a value (`maybe_one_value`); a type made from a
# representation, or a value whose type is, stands for another.
function identity_traced(I::Interp, @nospecialize(v))
    any_part(v) do x
        value_wrapper(x) ||
            (x isa TracedRArray && (haskey(I.frozen, x) || !haskey(I.external, x))) ||
            (
                if x isa Type
                    type_object_represented(x)
                else
                    !has_identity(x) && (
                        mentions_wrapper_or_stand_in(typeof(x)) ||
                        (type_object_represented(typeof(x)) && !type_told_by_parts(x))
                    )
                end
            )
    end
end
function holds_represented_type(@nospecialize(v))
    return any_part(x -> x isa Type && type_object_represented(x), v)
end
# (a field's index is an `Int`; another integer's `==` may be the program's)
function is_data_field(@nospecialize(w), @nospecialize(k))
    return k === :mlir_data || k === Base.fieldindex(typeof(w), :mlir_data)
end

# A reference into a memory that compiled code made reaches the builtins without the
# interpreter's `memoryrefnew`: each memory builtin checks the layout of the memory it is given
# (Julia 1.11, `check_atomic_layout`), before any handler of it runs.
const MEMORY_BUILTINS = Tuple(
    getfield(Core, n) for
    n in (:memoryrefnew, :memoryrefget, :memoryrefset!, :memoryref_isassigned) if
    isdefined(Core, n)
)
function check_memory_layout(@nospecialize(f), args::Vector{Any})
    (isempty(args) || !any(g -> g === f, MEMORY_BUILTINS)) && return nothing
    m = args[1] isa Core.GenericMemoryRef ? getfield(args[1], :mem) : args[1]
    m isa GenericMemory && check_atomic_layout(typeof(m))
    return nothing
end

# A number wrapper is assigned in place: the innermost loop being traced has to know.
function note_write!(I::Interp, w::TracedRNumber)
    haskey(I.frozen, w) && frozen_error(w)
    isempty(I.writes) || (I.writes[end][w] = nothing)
    return nothing
end

# A range is a value made of numbers: its bounds are the values its arguments had when it was
# made, not the places they came from (which the program may go on updating in place).
function range_value(@nospecialize(r))
    return (r isa AbstractRange && has_number_leaf(r)) ? rebuild(copy, r) : r
end

# Calls compiled code. A number handed to it (directly or inside immutable values) that holds
# another value afterwards was assigned in place by it.
# (`known`: the interpreter's own route for a name of a module, `direct_call`)
function compiled_call(
    I::Interp, @nospecialize(f), args::Vector{Any}, through...; known::Bool=false
)
    known || given_module(I, f, args)
    given!(I, args)
    nums = Any[]
    for a in args
        has_number_leaf(a) && append!(nums, leaf_wrappers(a))
    end
    has_number_leaf(f) && append!(nums, leaf_wrappers(f))
    before = Any[w.mlir_data for w in nums]
    try
        r = handed!(I, range_value(user_call(through..., f, args...)))
        # (compiled code, or a builtin that calls a function, handing back such a union: any
        # route into compiled code comes here, but the plain one of `leaf_call`, which checks it)
        return check_compiled_result(callee(f, args), r)
    finally
        # (a callback's rejection first, whatever the checks find)
        e = I.failed
        I.failed = nothing
        try
            # (also when it throws: what it assigned before throwing stays assigned)
            for (w, v) in zip(nums, before)
                w.mlir_data === v || note_write!(I, w)
            end
            isempty(I.frozen) || check_frozen(I)
        finally
            e === nothing || throw(e)
        end
    end
end

# What a call may do that the interpreter has to see before it runs, checked on every path a
# call takes (a builtin through `direct_call`; a generic function through `run_selected`, as a
# call or as an `invoke`): an assignment of the data of a traced wrapper (the `field` trait), a
# primitive of Reactant's called directly (`m`: the method selected, if any), what is not
# interpreted (`NOT_INTERPRETED`).
function check_effects(
    I::Interp, @nospecialize(f), args::Vector{Any}, @nospecialize(m), compiled::Bool
)
    # (a method the program defines is interpreted, down to the builtin)
    (compiled && haskey(NOT_INTERPRETED, f)) && not_interpreted(f)
    t = get(TRAITS, f, PLAIN)
    t.field && observe_write(I, args)
    refuse_primitive(m, f, args)
    return nothing
end

# An assignment, by interpreted code, of the data of a traced wrapper: a number updated in place.
function observe_write(I::Interp, args::Vector{Any})
    (length(args) >= 2 && args[1] isa Traced && is_data_field(args[1], args[2])) ||
        return nothing
    if args[1] isa TracedRNumber
        note_write!(I, args[1])
    else
        # (any assignment: one that puts an earlier value back hides what was read in between)
        haskey(I.frozen, args[1]) && frozen_error(args[1])
    end
    return nothing
end

# A builtin, or one of Base's own methods on a name of a module: done directly (`sig`: as the
# `invoke` it was). A value that comes out of a global, or goes into one, becomes a root.
function direct_call(
    I::Interp, @nospecialize(f), args::Vector{Any}, @nospecialize(sig)=nothing
)
    t = traits(f)
    check_effects(I, f, args, nothing, true)
    onmod = length(args) >= 2 && args[1] isa Module && args[2] isa Symbol
    wrote = onmod && t.glob
    # (a read or an assignment of a name of a module: the interpreter's own operation)
    binding = wrote || (onmod && (f === getglobal || f === getfield || f === getproperty))
    # (a write to a global binding is allowed only outside traced control flow)
    wrote &&
        speculative(I) &&
        throw(Unsupported("assignment to the global `$(describe(args[2]))` inside \
traced control flow"))
    t.calls && check_calling(I, f, args)
    # (Base's module methods can call a function they are given, as the calling builtins do)
    r = if sig !== nothing
        compiled_call(I, Core.invoke, anys(f, sig, args...); known=binding)
    elseif (t.calls || !(f isa Core.Builtin))
        compiled_call(I, f, args; known=binding)
    else
        user_call(f, args...)
    end
    # (what a read hands back was held by the global)
    wrote && isdefined(args[1], args[2]) && register_root!(I, getglobal(args[1], args[2]))
    binding && register_root!(I, r)
    (onmod || !any(g -> g === f, READS)) || handed!(I, r)
    return r
end
# Builtins that hand back what a place held, other than a global's (`handed!`).
const READS = Tuple(
    getfield(Core, n) for n in (:getfield, :memoryrefget) if isdefined(Core, n)
)

# Operations the interpreter gives its own meaning to, whether called or `invoke`d. (Base is
# compiled, except where it would decide on or call what the interpreter must see
# (`run_selected`), so a Base function that reaches one of these natively, such as
# `findfirst` reaching `===`, keeps the native meaning; one with a meaning here has it where
# the program, or interpreted code of Base's, calls it.)
# A builtin has no methods: builtin => handler(I, args).
const INTERCEPTS = IdMap{Any}()
# A generic function is whatever method was selected: the handler belongs to Base's methods of
# it (method => handler(I, args)) and is applied by `run_selected`; a method the program adds
# is a method like any other.
const METHOD_MEANING = IdMap{Any}()
# (`tts`: the methods these argument types select; none given: all of Base's methods of `f`)
function meaning!(handler, @nospecialize(f), tts...)
    for m in (isempty(tts) ? methods(f) : Method[which(f, tt) for tt in tts])
        of_base(m) && (METHOD_MEANING[m] = handler)
    end
    return nothing
end
# (the method `tt` selects, in Julia's table and in Reactant's: the overlay where one is selected)
function meaning_selected!(handler, @nospecialize(tt))
    for mt in (nothing, Reactant.REACTANT_METHOD_TABLE)
        r = Base._which(tt; method_table=mt, raise=false)
        r === nothing || (METHOD_MEANING[r.method] = handler)
    end
end
# Will this call be answered by a handler of the interpreter rather than by an interpreted
# frame, which would hold its arguments? (A handler that only checks and passes lets the call run
# natively, which holds nothing the interpreter snapshots either.) For a generic function that
# is a property of the method the arguments select. (Where an overlay is selected and
# `run_selected` puts Base's method in its place, the answer is the overlay's: `meaning_selected!`
# registers both, as for `return_type`.)
function handled(I::Interp, @nospecialize(f), args::Vector{Any})
    f isa Core.Builtin && return haskey(INTERCEPTS, f)
    entry = select(I, call_sig(f, args))
    return haskey(METHOD_MEANING, entry.method)
end
struct Pass end
const PASS = Pass()             # a handler's answer for "not my case"
