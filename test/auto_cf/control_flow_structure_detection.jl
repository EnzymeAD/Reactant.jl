using Test
using .Reactant: Tree, IfStructure, LoopStructure, LoopKind, While, For

function cfs(f::Function)
    return Reactant.control_flow_extraction(
        Core.Compiler.compute_basic_blocks(Base.code_lowered(f)[1].code)
    )
end

@kwdef struct IfCheck
    header_bb::Union{Nothing,Int} = nothing
    terminal_bb::Union{Nothing,Int} = nothing
end

@kwdef struct LoopCheck
    kind::Union{Nothing,LoopKind} = nothing
    header_bb::Union{Nothing,Int} = nothing
    terminal_bb::Union{Nothing,Int} = nothing
end

function compare(t::Tree, ref::Tuple)
    length(t.children) == length(ref) - 1 || return false
    compare(t.node, ref[1]) || return false
    return all(compare.(t.children, ref[2:end]))
end

function compare(t::Tree, ref::Union{IfCheck,LoopCheck})
    length(t.children) == 0 || return false
    compare(t.node, ref) || return false
end

compare(::Nothing, ::Nothing) = true

function compare(is::IfStructure, ic::IfCheck)
    isnothing(ic.header_bb) || is.header_bb == ic.header_bb || return false
    isnothing(ic.terminal_bb) || is.terminal_bb == ic.terminal_bb || return false
end

function compare(is::LoopStructure, lc::LoopCheck)
    isnothing(lc.header_bb) || is.header_bb == lc.header_bb || return false
    isnothing(lc.terminal_bb) || is.terminal_bb == lc.terminal_bb || return false
    isnothing(lc.kind) || is.kind == lc.kind || return false
end

macro check_cfs(f, ref)
    quote
        cf = cfs($f)
        r = compare(cf, (nothing, $ref...))
        r || println(cf)
        @test r
    end
end

function simple_ifs(x)
    p = if true
        5
    else
        6
    end
    if x > 8
        x = 10
    else
        x += 1
    end
    return x + p
end

function simple_nested(x)
    if x < 10
        if x > 20
            x += 1
        end
    else
        x > 4 ? x : -x
    end
    return x
end

@testset "simple if" begin
    @check_cfs simple_ifs (
        IfCheck(header_bb=1, terminal_bb=4), IfCheck(header_bb=4, terminal_bb=7)
    )

    @check_cfs simple_nested ((
        IfCheck(header_bb=1, terminal_bb=8),
        IfCheck(header_bb=2, terminal_bb=4),
        IfCheck(header_bb=5, terminal_bb=8),
    ),)
end

function simple_while(x)
    while x < 5
        x += 1
    end
    while x < 20
        x -= 1
    end
    return x
end

function simple_for(x)
    for i in 1:64
        for j in 1:32
            x += i * j
        end
    end
    return x
end

@testset "simple loop" begin
    @check_cfs simple_while (
        LoopCheck(kind=While, header_bb=2, terminal_bb=4),
        LoopCheck(kind=While, header_bb=4, terminal_bb=6),
    )

    @check_cfs simple_for ((
        LoopCheck(kind=For, header_bb=1, terminal_bb=7),
        LoopCheck(kind=For, header_bb=2, terminal_bb=5),
    ),)

    @check_cfs simple_nested ((
        IfCheck(header_bb=1, terminal_bb=8),
        IfCheck(header_bb=2, terminal_bb=4),
        IfCheck(header_bb=5, terminal_bb=8),
    ),)
end

function simple_mixed_nested(x)
    p = if true
        5
    else
        6
    end
    for i in 1:10
        if x > 8
            x += 10
        else
            x += i
        end
    end
    return i + p
end

function nested_mixed_loop(x)
    for i in 1:10
        while i < 4
            i += 1
        end
    end
    return i + p
end

@testset "mixed nested" begin
    @check_cfs simple_mixed_nested (
        IfCheck(header_bb=1, terminal_bb=4),
        (
            LoopCheck(kind=For, header_bb=4, terminal_bb=10),
            IfCheck(header_bb=5, terminal_bb=8),
        ),
    )

    @check_cfs nested_mixed_loop ((
        LoopCheck(kind=For, header_bb=1, terminal_bb=7),
        LoopCheck(kind=While, header_bb=3, terminal_bb=5),
    ),)
end

function basic_return(x)
    while x < 5
        x += 1
        x < 2 && return x
    end
    x *= 2
    return x
end
