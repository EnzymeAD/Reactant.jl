# ---------------------------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------------------------

@inline isplain(@nospecialize(x)) =
    x isa Type ||
    x isa Symbol ||
    x isa String ||
    x isa Module ||
    x === nothing ||
    (isbits(x) && !(x isa Ptr))

const ALLOWED_HEADS = Set{Symbol}([
    :call,
    :(=),
    :new,
    :splatnew,
    :static_parameter,
    :boundscheck,
    :the_exception,
    :isdefined,
    :copyast,
    :meta,
    :inbounds,
    :loopinfo,
    :gc_preserve_begin,
    :gc_preserve_end,
    :throw_undef_if_not,
    :leave,
    :pop_exception,
    :aliasscope,
    :popaliasscope,
    :inline,
    :noinline,
    :coverage,
    :code_coverage_effect,
    :nospecialize,
    :specialize,
])

function interpretable_expr(@nospecialize(x))
    # (`llvmcall` exists only as compiled code, under whatever name: `Base.llvmcall` too)
    (
        x === Core.Intrinsics.llvmcall || (
            x isa GlobalRef &&
            isdefined(x.mod, x.name) &&
            isconst(x.mod, x.name) &&
            getglobal(x.mod, x.name) === Core.Intrinsics.llvmcall
        )
    ) && return false
    x isa Expr || return true
    x.head in ALLOWED_HEADS || return false
    for a in x.args
        interpretable_expr(a) || return false
    end
    return true
end

function interpretable(ci::Core.CodeInfo)
    for st in ci.code
        if st isa Core.EnterNode
            (isdefined(st, :scope) || st.catch_dest == 0) && return false
        elseif st isa Core.PhiNode ||
            st isa Core.PiNode ||
            st isa Core.UpsilonNode ||
            st isa Core.PhiCNode
            return false
        else
            interpretable_expr(st) || return false
        end
    end
    return true
end

function get_code(I::Interp, m::Method, @nospecialize(tt), sparams::Core.SimpleVector)
    if isdefined(m, :generator)
        mi = Core.Compiler.specialize_method(m, tt, sparams)
        return get!(I.code, mi) do
            ci = try
                Core.Compiler.get_staged(mi, Base.get_world_counter())
            catch
                nothing
            end
            (ci isa Core.CodeInfo && interpretable(ci)) ? ci : nothing
        end
    end
    return get!(I.code, m) do
        isdefined(m, :source) || return nothing
        src = m.source
        src === nothing && return nothing
        ci = src isa Core.CodeInfo ? src : Base.uncompressed_ast(m)
        (ci isa Core.CodeInfo && interpretable(ci)) ? ci : nothing
    end
end

# Is code of this module the program's? Not the interpreter's own, wherever it was loaded (a
# script that includes it makes `Main` its root). (Its submodule `Workload` is a program.)
of_program(I::Interp, m::Module) = m !== (@__MODULE__) && Base.moduleroot(m) in I.modules

function resolve(I::Interp, @nospecialize(tt))
    world = Base.get_world_counter()
    match = Base._which(tt; world, raise=false)
    ov = Base._which(tt; method_table=Reactant.REACTANT_METHOD_TABLE, world, raise=false)
    # (the method that will run is whatever compiled code selects: with the overlays)
    match === nothing && return if ov === nothing
        Entry(:leaf, nothing, Core.svec(), nothing)
    else
        Entry(:leaf, ov.method, ov.sparams, nothing)
    end
    m = match.method
    mine = of_program(I, m.module)
    # Reactant's overlay table answers with its own method wherever one matches, even where
    # Julia selects a more specific one. A method the program defines is Julia's selection and is
    # interpreted (`rand(::MyRNG, Float64)`, a field's `dot`). Elsewhere the method that will run
    # is the overlay: no meaning of the ordinary one applies; Base's method is kept
    # (`base_in_place_of_overlay`).
    overlaid = !(ov === nothing || ov.method === m)
    (overlaid && !mine) &&
        return Entry(:leaf, ov.method, ov.sparams, of_base(m) ? match : nothing)
    if mine
        ci = get_code(I, m, tt, match.sparams)
        if ci === nothing
            # (compiled, Reactant's rewriting would select the overlay again)
            overlaid &&
                throw(Unsupported("$(describe(m)), a method of the program, cannot be \
        interpreted, and Reactant's overlay would run in its place"))
            return Entry(:leaf_mine, m, match.sparams, nothing)
        end
        return Entry(:interp, m, match.sparams, nothing)
    end
    return Entry(of_base(m) ? :baseleaf : :leaf, m, match.sparams, nothing)
end
