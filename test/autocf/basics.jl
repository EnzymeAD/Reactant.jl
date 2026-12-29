using Reactant, Test
using Reactant.AutoCF
const CHECK_BEFORE = AutoCF.CHECK_RESTORE[]
AutoCF.CHECK_RESTORE[] = true

const EMIT = Symbol(get(ENV, "AUTOCF_EMIT", "cf"))
count_ops(s, name) = length(collect(eachmatch(Regex("stablehlo\\." * name * "\\b"), s)))
function hlo(f, args...)
    g = autocf(f; warn=false)
    ir = string(Reactant.@code_hlo optimize = false g(args...))
    return ir, g.stats[]
end
function run(f, args...)
    g = autocf(f; warn=false)
    c = Reactant.@compile g(args...)
    return c(args...)
end
R(x) = x isa AbstractArray ? Reactant.to_rarray(x) : ConcreteRNumber(x)
function J(x)
    return if x isa Tuple
        map(J, x)
    else
        (
            if x isa Reactant.ConcreteRNumber
                Reactant.to_number(x)
            else
                (x isa AbstractArray ? Array(x) : x)
            end
        )
    end
end

include("programs.jl")

@testset "AutoCF prototype" begin
    @testset "diamond" begin
        ir, st = hlo(diamond, R(1.0), R(2.0))
        @test count_ops(ir, "if") == 1
        @test J(run(diamond, R(1.0), R(2.0))) == diamond(1.0, 2.0)
        @test J(run(diamond, R(-1.0), R(2.0))) == diamond(-1.0, 2.0)
    end
    @testset "early return" begin
        @test J(run(early, R(5.0), R(2.0))) == early(5.0, 2.0)
        @test J(run(early, R(1.0), R(2.0))) == early(1.0, 2.0)
    end
    @testset "in-place" begin
        for c in (1.0, -1.0)
            a = [1.0, 2.0, 3.0]
            ra = R(copy(a))
            @test J(run(inplace, ra, R(c))) == inplace(copy(a), c)
        end
    end
    @testset "counted loop" begin
        ir, st = hlo(acc, R(1.0), R(3))
        @test count_ops(ir, "while") == 1
        g = autocf(acc; warn=false)
        c = Reactant.@compile g(R(1.0), R(3))
        for n in (0, 1, 2, 7)
            @test J(c(R(1.0), R(n))) == acc(1.0, n)
        end
    end
    @testset "promotion of host literals" begin
        g = autocf(acc_lit; warn=false)
        c = Reactant.@compile g(R(1.5), R(3))
        for n in (0, 1, 2, 7)
            @test J(c(R(1.5), R(n))) == acc_lit(1.5, n)
        end
    end
    @testset "9.1 prototype function" begin
        A = [1.0 2.0; 3.0 4.0]
        ir, st = hlo(proto, R(copy(A)), R(3), R(1.0))
        @test count_ops(ir, "while") == 1
        @test count_ops(ir, "if") == 1
        g = autocf(proto; warn=false)
        c = Reactant.@compile g(R(copy(A)), R(3), R(1.0))
        for n in (0, 1, 2, 9), t in (1.0, -2.5)
            rA = R(copy(A))
            @test J(c(rA, R(n), R(t))) ≈ proto_ref(A, n, t)
        end
    end
    @testset "callee with traced branch inside loop" begin
        g = autocf(callee_loop; warn=false)
        c = Reactant.@compile g(R(10.0), R(3))
        for n in (0, 1, 4, 6)
            @test J(c(R(10.0), R(n))) == callee_loop(10.0, n)
        end
    end
    @testset "traced while / break / return" begin
        ir, st = hlo(w_simple, R(1.0))
        @test count_ops(ir, "while") == 1
        c = Reactant.@compile autocf(w_simple; warn=false)(R(1.0))
        for x in (1.0, 4.5, 5.0, 9.0)
            @test J(c(R(x))) == w_simple(x)
        end
        c = Reactant.@compile autocf(w_count; warn=false)(R(1.0), R(0.1))
        for x in (0.05, 1.0, 37.0)
            @test J(c(R(x), R(0.1))) == w_count(x, 0.1)
        end
        c = Reactant.@compile autocf(w_condeffect; warn=false)(R(1), R(3))
        for n in (0, 1, 5)
            @test J(c(R(1), R(n))) == w_condeffect(1, n)
        end
        c = Reactant.@compile autocf(f_break; warn=false)(R(1.0), R(3))
        for (x, n) in ((1.0, 0), (1.0, 3), (1.0, 10), (11.0, 4), (8.0, 6))
            @test J(c(R(x), R(n))) == f_break(x, n)
        end
        c = Reactant.@compile autocf(w_break; warn=false)(R(1.0))
        for x in (1.0, 30.0, 60.0, 200.0)
            @test J(c(R(x))) == w_break(x)
        end
        c = Reactant.@compile autocf(basic_return4; warn=false)(R(1))
        for x in (-3, 0, 1, 2, 4, 5, 9)
            @test J(c(R(x))) == basic_return4(x)
        end
        c = Reactant.@compile autocf(f_return; warn=false)(R(1.0), R(3))
        for (x, n) in ((1.0, 0), (1.0, 3), (1.0, 10), (7.0, 4), (5.0, 2))
            @test J(c(R(x), R(n))) == f_return(x, n)
        end
        c = Reactant.@compile autocf(w_nested; warn=false)(R(1.0), R(3))
        for (x, n) in ((1.0, 0), (3.0, 1), (5.0, 4))
            @test J(c(R(x), R(n))) == w_nested(x, n)
        end
    end
    @testset "rejections" begin
        @test_throws AutoCF.Unsupported hlo(neg_alias, R([1.0, 2.0]), R(3))
        @test_throws AutoCF.Unsupported hlo(neg_repr, R(1.0), R(3))
        @test_throws AutoCF.Unsupported hlo(neg_merge, R(1.0))
    end
end
# (the worker may run other test files next)
AutoCF.CHECK_RESTORE[] = CHECK_BEFORE
