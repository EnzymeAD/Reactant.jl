# cf emission mode: trace, verify, and lift with the existing enzyme-lift-cf-to-scf pass.
using Reactant, Test
using Reactant.AutoCF
const LOWER_BEFORE = AutoCF.LOWER[]
AutoCF.LOWER[] = false
R(x) = x isa AbstractArray ? Reactant.to_rarray(x) : ConcreteRNumber(x)
cnt(s, pat) = length(collect(eachmatch(pat, s)))
include("programs.jl")

cases = [
    ("diamond", diamond, (R(1.0), R(2.0))),
    ("early", early, (R(5.0), R(2.0))),
    ("inplace", inplace, (R([1.0, 2.0, 3.0]), R(1.0))),
    ("acc", acc, (R(1.0), R(3))),
    ("acc_lit", acc_lit, (R(1.5), R(3))),
    ("proto", proto, (R([1.0 2.0; 3.0 4.0]), R(3), R(1.0))),
    ("callee_loop", callee_loop, (R(10.0), R(3))),
    ("w_simple", w_simple, (R(1.0),)),
    ("w_count", w_count, (R(1.0), R(0.1))),
    ("w_condeffect", w_condeffect, (R(1), R(3))),
    ("f_break", f_break, (R(1.0), R(3))),
    ("w_break", w_break, (R(1.0),)),
    ("basic_return4", basic_return4, (R(1),)),
    ("f_return", f_return, (R(1.0), R(3))),
    ("w_nested", w_nested, (R(1.0), R(3))),
]
show_ir = Set(split(get(ENV, "AUTOCF_SHOW", "basic_return4"), ","))
@testset "AutoCF cf emission" begin
    for (name, f, args) in cases
        @testset "$name" begin
            g = autocf(f; warn=false)
            raw = string(Reactant.@code_hlo optimize = false g(args...))
            st = g.stats[]
            lifted = string(
                Reactant.@code_hlo optimize = "enzyme-lift-cf-to-scf,canonicalize" g(
                    args...
                )
            )
            println(
                rpad(name, 14),
                " raw: regions=",
                cnt(raw, r"scf\.execute_region"),
                " cf.br=",
                cnt(raw, r"cf\.br\b"),
                " cf.cond_br=",
                cnt(raw, r"cf\.cond_br"),
                " | lifted: scf.while=",
                cnt(lifted, r"scf\.while"),
                " scf.if=",
                cnt(lifted, r"scf\.if"),
                " index_switch=",
                cnt(lifted, r"scf\.index_switch"),
                " poison=",
                cnt(lifted, r"ub\.poison"),
                " cf left=",
                cnt(lifted, r"cf\.(br|cond_br)"),
            )
            @test cnt(raw, r"scf\.execute_region") >= 1
            @test cnt(raw, r"stablehlo\.(if|while)") == 0
            @test cnt(lifted, r"cf\.(br|cond_br)") == 0
            if name in show_ir
                println("---- raw ", name)
                println(raw)
                println("---- lifted ", name)
                println(lifted)
            end
        end
    end
    @testset "rejections" begin
        for (f, args) in (
            (neg_alias, (R([1.0, 2.0]), R(3))),
            (neg_repr, (R(1.0), R(3))),
            (neg_merge, (R(1.0),)),
        )
            g = autocf(f; warn=false)
            @test_throws AutoCF.Unsupported Reactant.@code_hlo optimize = false g(args...)
        end
    end
end

# (the worker may run other test files next)
AutoCF.LOWER[] = LOWER_BEFORE
