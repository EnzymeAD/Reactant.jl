# Storage that the paths of traced control flow, or compiled code, see differently.
# - A: a record only the first of a loop's two exits has must not stand for the second exit's
#   start (`exit_attached92`, with a program global or a private sibling read; both arm orders).
# - B: a rebinding in a traced loop brings in an array a global of the program holds
#   (`hidden_incoming92`).
# - C1: a global first read in a rolled attempt, rejected there, inside a traced condition
#   (`rolled_late_root92`).
# - C2: a fresh holder compiled code hands an arm with the arm's traced value in it
#   (`receipt_field92`, both orders, a `Ref{Any}` and a `Vector{Any}`); one holding a value
#   made before the condition is merged (`receipt_pre92`).
using Reactant, Test
using Reactant.AutoCF
Reactant.allowscalar(true)
R(x) = x isa AbstractArray ? Reactant.to_rarray(x) : ConcreteRNumber(x)
J(x) = x isa AbstractArray ? copy(x) : x
const RESET = Ref{Any}(() -> nothing)
reset!() = RESET[]()
const LASTWHY = Ref("")
const LASTSTATS = Ref{Any}(nothing)
const TTRACE = Ref(0.0)
function run_case(f, jargs, rargs; roll=0, opts...)
    LASTWHY[] = ""
    reset!()
    expect = try
        f(map(J, jargs)...)
    catch e
        (:throws, typeof(e))
    end
    reset!()
    g = autocf(f; warn=false, roll, opts...)
    try
        t0 = time()
        c = Reactant.@compile g(rargs...)
        TTRACE[] = time() - t0
        LASTSTATS[] = g.stats[]
        reset!()
        got = Reactant.to_number(c(rargs...))
        return if (expect isa Number && isapprox(got, expect; rtol=1e-10))
            :correct
        else
            (:wrong, got, expect)
        end
    catch e
        if e isa AutoCF.Unsupported
            LASTWHY[] = sprint(showerror, e)
            get(ENV, "WHY", "") == "1" && println("      ", first(LASTWHY[], 300))
            if get(ENV, "BT", "") == "1"
                fr = [
                    sf for sf in stacktrace(catch_backtrace()) if
                    occursin("AutoCF", string(sf.file)) ||
                    occursin("/src/", string(sf.file))
                ]
                println(
                    "        at: ",
                    join(
                        [
                            "$(sf.func):$(basename(string(sf.file))):$(sf.line)" for
                            sf in fr[1:min(8, end)]
                        ],
                        " <- ",
                    ),
                )
            end
            return :rejected
        end
        (expect isa Tuple && e isa expect[2]) && return :raised
        return (:error, first(sprint(showerror, e), 400))
    finally
        reset!()
    end
end
function outcome(f, args...; jargs=args, rargs=map(R, args), opts...)
    t = time()
    LASTSTATS[] = nothing
    isdefined(AutoCF, :ISTATS) && empty!(AutoCF.ISTATS)
    o = run_case(f, jargs, rargs; opts...)
    st = LASTSTATS[]
    extra = st === nothing ? "" : "  [ifs=$(st.ifs) whiles=$(st.whiles)]"
    if isdefined(AutoCF, :ISTATS) && !isempty(AutoCF.ISTATS)
        extra *=
            "  " * join(
                [
                    "$k=$(round(v; digits=3))" for
                    (k, v) in sort(collect(AutoCF.ISTATS); by=first)
                ],
                " ",
            )
    end
    println(
        "  ",
        rpad(string(nameof(f), args, isempty(opts) ? "" : " $(values(opts))"), 60),
        o,
        "   (",
        round(time() - t; digits=1),
        " s)",
        extra,
    )
    flush(stdout)
    return o
end
sound(o) = o === :correct || o === :rejected || o === :raised
const A, B = [1.0], [5.0]
Core.eval(Test, :(module AutoCFOther92
mutable struct Holder
    x::Any
end
const BUF = [2.0]
const BUFP = [2.0]
attach!(h) = (h.x = BUF; nothing)
attachp!(h) = (h.x = BUFP; nothing)
readbufp() = BUFP[1]
const STOREA = Any[2.0]
fetcha() = STOREA
makeholder(x) = Holder(x)
makeref(x) = Ref{Any}(x)
makevec(x) = Any[x]
reset!() = (BUF[1] = 2.0; BUFP[1] = 2.0; STOREA[1] = 2.0; nothing)
end))
const O = Test.AutoCFOther92
global PUBLIC92 = O.BUF
global PUBLICA92 = O.STOREA
RESET[] = O.reset!

# --- A: a record only the first exit has
function exit_attached92(A, B, n)
    h = O.Holder(nothing)
    for i in 1:n
        O.attach!(h)
        if i > 1
            v = getfield(h, :x)
            v[1] = 7.0
            return sum(A) + 10.0 + getglobal(@__MODULE__, :PUBLIC92)[1]
        end
        setfield!(h, :x, nothing)
    end
    return sum(A) + getglobal(@__MODULE__, :PUBLIC92)[1]
end
function exit_attached_priv92(A, B, n)
    h = O.Holder(nothing)
    for i in 1:n
        O.attachp!(h)
        if i > 1
            v = getfield(h, :x)
            v[1] = 7.0
            return sum(A) + 10.0
        end
        setfield!(h, :x, nothing)
    end
    return sum(A) + O.readbufp()
end
# (the arms of the condition in the other order)
function exit_attached_rev92(A, B, n)
    h = O.Holder(nothing)
    for i in 1:n
        O.attach!(h)
        if i <= 1
            setfield!(h, :x, nothing)
        else
            v = getfield(h, :x)
            v[1] = 7.0
            return sum(A) + 10.0 + getglobal(@__MODULE__, :PUBLIC92)[1]
        end
    end
    return sum(A) + getglobal(@__MODULE__, :PUBLIC92)[1]
end
function exit_attached_priv_rev92(A, B, n)
    h = O.Holder(nothing)
    for i in 1:n
        O.attachp!(h)
        if i <= 1
            setfield!(h, :x, nothing)
        else
            v = getfield(h, :x)
            v[1] = 7.0
            return sum(A) + 10.0
        end
    end
    return sum(A) + O.readbufp()
end

# --- B: the incoming array of a rebinding is held by a global
function hidden_incoming92(A, B, n)
    p = O.fetcha()
    p[1] = A .* 3.0
    t = A .* 4.0
    for i in 1:n
        t = O.fetcha()[1]
    end
    t .+= 1.0
    return sum(PUBLICA92[1]) + n
end

# --- C1: a late registration rejected in a rolled attempt, inside a condition
function rolled_late_root92(A, B, c)
    x = c
    if c > 1
        for i in 1:2
            p = O.fetcha()
            p[1] = c + i
            x = PUBLICA92[1]
            p[1] = 2.0
        end
    end
    return sum(A) + x
end

# --- C2: a fresh holder first handed with an arm's traced value in it
function receipt_field92(A, B, c)
    if c > 1
        h = O.makeholder(c + 1.0)
        setfield!(h, :x, c + 2.0)
    else
        h = nothing
    end
    length(A) > 5 && return getfield(h, :x)
    return sum(A) + c
end
function receipt_field_rev92(A, B, c)
    if c <= 1
        h = nothing
    else
        h = O.makeholder(c + 1.0)
        setfield!(h, :x, c + 2.0)
    end
    length(A) > 5 && return getfield(h, :x)
    return sum(A) + c
end
function receipt_ref92(A, B, c)
    if c > 1
        h = O.makeref(c + 1.0)
        h[] = c + 2.0
    else
        h = nothing
    end
    length(A) > 5 && return h[]
    return sum(A) + c
end
function receipt_vec92(A, B, c)
    if c > 1
        h = O.makevec(c + 1.0)
        h[1] = c + 2.0
    else
        h = nothing
    end
    length(A) > 5 && return h[1]
    return sum(A) + c
end

function receipt_pre92(A, B, c)
    d = c + 1.0
    if c > 1
        h = O.makeholder(d)
        setfield!(h, :x, c + 2.0)
    else
        h = nothing
    end
    length(A) > 5 && return getfield(h, :x)
    return sum(A) + c
end

const NS92 = (0, 1, 2, 3)
const CS92 = (0.0, 2.0)
const CASES92 = Any[
    (receipt_pre92, CS92),
    (exit_attached92, NS92),
    (exit_attached_priv92, NS92),
    (exit_attached_rev92, NS92),
    (exit_attached_priv_rev92, NS92),
    (hidden_incoming92, NS92),
    (rolled_late_root92, CS92),
    (receipt_field92, CS92),
    (receipt_field_rev92, CS92),
    (receipt_ref92, CS92),
    (receipt_vec92, CS92),
]
if get(ENV, "SURVEY", "") == "1"
    for (f, cs) in CASES92, c in cs, opts in ((;), (; host_changes=:error))
        outcome(f, A, B, c; opts...)
    end
    for c in CS92
        outcome(rolled_late_root92, A, B, c; roll=2)
    end
end
sound(o) = o === :correct || o === :rejected || o === :raised
detected(o, why) = o === :correct || (o === :rejected && occursin(why, LASTWHY[]))
const STRICT92 = Any[exit_attached_priv92, exit_attached_priv_rev92]
const STRICTC92 = Any[receipt_pre92]
const DETECTED92 = Any[
    (exit_attached92, NS92, "differ between the paths"),
    (exit_attached_rev92, NS92, "differ between the paths"),
    (hidden_incoming92, NS92, "a global of the program holds"),
    (rolled_late_root92, CS92, "no earlier state"),
    (receipt_field92, CS92, "cannot be merged"),
    (receipt_field_rev92, CS92, "cannot be merged"),
    (receipt_ref92, CS92, "cannot be merged"),
    (receipt_vec92, CS92, "cannot be merged"),
]

@testset "Julia's own results" begin
    for (f, cs) in CASES92, c in cs
        RESET[]()
        @test f(A, B, c) isa Number
        RESET[]()
    end
end

@testset "storage two paths see differently" begin
    old = AutoCF.CHECK_RESTORE[]
    try
        for check in (false, true)
            AutoCF.CHECK_RESTORE[] = check
            for policy in (:warn, :error)
                for f in STRICT92, n in NS92
                    @test outcome(f, A, B, n; host_changes=policy) === :correct
                end
                for f in STRICTC92, c in CS92
                    @test outcome(f, A, B, c; host_changes=policy) === :correct
                end
                for (f, cs, why) in DETECTED92, c in cs
                    @test detected(outcome(f, A, B, c; host_changes=policy), why)
                end
            end
            for c in CS92
                @test detected(
                    outcome(rolled_late_root92, A, B, c; roll=2), "no earlier state"
                )
            end
        end
    finally
        AutoCF.CHECK_RESTORE[] = old
    end
end

# (the worker may run other test files next)
Reactant.allowscalar(false)
