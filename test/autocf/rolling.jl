# Rolling of host-counted loops: cases that must fall back to unrolling, and mixes.
using Reactant, Test
Reactant.allowscalar(true)
using Reactant.AutoCF
const CHECK_BEFORE = AutoCF.CHECK_RESTORE[]
AutoCF.CHECK_RESTORE[] = true

function plain_sum(a)                  # rolls
    s = zero(eltype(a))
    for i in 1:length(a)
        s += a[i]
    end
    return s
end
function needs_val(a)                  # counter used as a type parameter
    s = zero(eltype(a))
    for i in 1:4
        s += a[i] * length(ntuple(identity, Val(i)))
    end
    return s
end
function tuple_index(a)                # counter indexes a heterogeneous tuple
    t = (1, 2.0f0, 3, 4.0f0)
    s = zero(eltype(a))
    for i in 1:4
        s += a[i] * t[i]
    end
    return s
end
function host_push(a)                  # host state built up in the loop
    v = Int[]
    s = zero(eltype(a))
    for i in 1:4
        push!(v, i)
        s += a[i]
    end
    return s * length(v)
end
function host_flag(a)                  # host value changes in the loop
    r = Ref(0)
    s = zero(eltype(a))
    for i in 1:4
        r[] = i
        s += a[i]
    end
    return s * r[]
end
function nested_mixed(A)               # inner rolls, outer needs the host counter
    s = zero(eltype(A))
    t = (1, 2.0f0, 3)
    for i in 1:3
        for j in 1:size(A, 2)
            s += A[i, j] * t[i]
        end
    end
    return s
end
function inner_needs_host(A)           # outer could roll, inner cannot
    s = zero(eltype(A))
    t = (1, 2.0f0, 3, 4.0f0)
    for i in 1:size(A, 1)
        for j in 1:4
            s += A[i, j] * t[j]
        end
    end
    return s
end
function with_break(a, x)              # traced break out of a host-counted loop
    s = zero(eltype(a))
    for i in 1:length(a)
        a[i] > x && break
        s += a[i]
    end
    return s
end
function after_loop(a)                 # counter read after the loop
    k = 0
    for i in 1:length(a)
        k = i
    end
    return a[1] * k
end

function run(f, args...; roll=2)
    g = autocf(f; warn=false, roll)
    ra = map(x -> x isa Array ? Reactant.to_rarray(x) : ConcreteRNumber(x), args)
    c = Reactant.@compile g(ra...)
    return Reactant.to_number(c(ra...)), g.stats[]
end
a = Float32[1, 2, 3, 4]
A = Float32[1 2 3 4; 5 6 7 8; 9 10 11 12]
@testset "rolling host loops" begin
    for (f, args, rolled, unrolled) in (
        (plain_sum, (a,), 1, 0),
        (needs_val, (a,), 0, 1),
        (tuple_index, (a,), 0, 1),
        (host_push, (a,), 0, 1),
        (host_flag, (a,), 0, 1),
        (nested_mixed, (A,), nothing, nothing),
        (inner_needs_host, (A,), 1, 1),
        (with_break, (a, 2.5f0), 1, 0),
        (with_break, (a, 9.0f0), 1, 0),
        (after_loop, (a,), nothing, nothing),
    )
        v, st = run(f, args...)
        @test v ≈ f(map(copy, args)...)
        rolled === nothing || @test st.rolled == rolled
        unrolled === nothing || @test st.unrolled == unrolled
    end
    v, st = run(plain_sum, a; roll=0)
    @test v ≈ 10 && st.rolled == 0
    v, st = run(plain_sum, a; roll=5)       # below the threshold
    @test v ≈ 10 && st.rolled == 0
end
# (the worker may run other test files next)
AutoCF.CHECK_RESTORE[] = CHECK_BEFORE
Reactant.allowscalar(false)
