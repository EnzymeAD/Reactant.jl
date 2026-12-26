function promote_loop(a)
    for j in 1:2
        a += 5
    end
    return a
end

function promote_loop_twin(a)
    for j in 1:2
        a += 5
    end

    for j in 1:2
        a += 5
    end
    return a
end

function promote_loop_slot_write(a)
    for j in 1:2
        a += 5 + j
    end
    return a
end

function double_promote_loop_slot_write(a)
    for i in 1:5
        for j in 1:2
            a += i + j
        end
    end
    return a
end

function simple_promote_loop_mutable(A)
    for i in 1:10
        A[i, 1] = A[1, i]
    end
    return A
end

function simple_promote_loop_mutable_repeated(A)
    for j in 1:10
        A[2, 1] = A[1, 2]
    end
    return A
end

function simple_promote_loop_mutable_repeated_twin(A)
    for j in 1:10
        A[2, 1] = A[1, 2]
    end
    for j in 1:10
        A[2, 1] = A[1, 2]
    end
    return A
end

function simple_promote_loop_mutable_twin(A)
    for k in 1:10
        A[2, k] = A[1, k]
    end
    for j in 1:10
        A[j, 1] = A[1, j]
    end
    return A
end

function promote_loop_non_upgraded_slot(A, x)
    p = 1
    for i in axes(A, 1)
        p = A[i, 1] + x
    end
    return p
end

function double_loop_traced_iterator(A)
    p = 0
    for i in axes(A, 1)
        for j in 1:i
            p += A[i, j]
        end
    end
    return p
end

@testset "basic promotion" begin
    a = Reactant.ConcreteRNumber(64)
    @test @jit(promote_loop(a)) == promote_loop(a)
    @test count("stablehlo.while", (@code_hlo optimize = false promote_loop(a)).ir) == 1
    @test @jit(promote_loop_twin(a)) == promote_loop_twin(a)
    @test count("stablehlo.while", (@code_hlo optimize = false promote_loop_twin(a)).ir) ==
        2
    @test @jit(promote_loop_slot_write(a)) == promote_loop_slot_write(a)
    @test count(
        "stablehlo.while", (@code_hlo optimize = false promote_loop_slot_write(a)).ir
    ) == 1
    @test @jit(double_promote_loop_slot_write(a)) == double_promote_loop_slot_write(a)
    @test count(
        "stablehlo.while", (@code_hlo optimize = false double_promote_loop_slot_write(a)).ir
    ) == 2

    A = collect(reshape(1:100, 10, 10))
    tA = Reactant.to_rarray(A)
    @test @jit(simple_promote_loop_mutable(tA)) == simple_promote_loop_mutable(A)
    @test count(
        "stablehlo.while", (@code_hlo optimize = false simple_promote_loop_mutable(tA)).ir
    ) == 1
    @test @jit(simple_promote_loop_mutable_repeated(tA)) ==
        simple_promote_loop_mutable_repeated(A)
    @test count(
        "stablehlo.while",
        (@code_hlo optimize = false simple_promote_loop_mutable_repeated(tA)).ir,
    ) == 1
    @test @jit(simple_promote_loop_mutable_repeated_twin(tA)) ==
        simple_promote_loop_mutable_repeated_twin(A)
    @test count(
        "stablehlo.while",
        (@code_hlo optimize = false simple_promote_loop_mutable_repeated_twin(tA)).ir,
    ) == 2
    @test @jit(simple_promote_loop_mutable_twin(tA)) == simple_promote_loop_mutable_twin(A)
    @test count(
        "stablehlo.while",
        (@code_hlo optimize = false simple_promote_loop_mutable_twin(tA)).ir,
    ) == 2
    @test @jit(promote_loop_non_upgraded_slot(tA, a)) ==
        promote_loop_non_upgraded_slot(A, a)
    @test count(
        "stablehlo.while",
        (@code_hlo optimize = false promote_loop_non_upgraded_slot(tA, a)).ir,
    ) == 1

    @test @jit(double_loop_traced_iterator(tA)) == double_loop_traced_iterator(A)
end

function internal_accu(a)
    p = 0
    q = 0
    for i in 0:a
        p += 1 + i
        q += p * 2
    end
    return q
end

function simple_branch_for(A)
    p = 1
    x = Int32(0)
    for _ in axes(A, 2)
        p = A[1, 1]
        x += Int32(1)
    end
    return p, x
end

function simple_traced_iterator(A)
    a = A[1, 1]
    p = 0
    for i in 1:a
        p = i
    end
    return p
end

function simple_reverse_iterator(a)
    p = 0
    for i in a:-1:1
        p += i
    end
    return p
end

@testset "basic traced iterator" begin
    n = 32
    a = Reactant.ConcreteRNumber(n)
    A = collect(reshape(1:4, 2, 2))
    tA = Reactant.to_rarray(A)
    @test @jit(internal_accu(a)) == internal_accu(n)
    @test @jit(simple_branch_for(tA)) == simple_branch_for(A)
    @test @jit(simple_traced_iterator(tA)) == simple_traced_iterator(A)
    @test @jit(simple_reverse_iterator(a)) == simple_reverse_iterator(n)
end

function basic_if(c)
    r = c ? 1 : 0
    return r
end

function normalized_if(c)
    return c ? 1 : 0
end

function ifelse(c)
    if c > 5
        10
    elseif c < 10
        15
    else
        20
    end
end

function slot_if(c)
    a = 0
    if c
        a += 1
    else
        a -= 1
    end
    return a
end

function partial_if(c)
    a1 = a2 = a3 = a4 = 0
    if c
        a1 = 1
        a2 = 2
    else
        a3 = 3
        a4 = 4
    end
    return a1 + a2 + a3 + a4
end

function asymetric_slot_if(c)
    a = 0
    if c
        a += 1
    end
    return a
end

function asymetric_slot__argument_if(c, b)
    a = 0
    if c
        a += 1
        b = 2
    else
        a -= 1
    end
    return a + b
end

function mutable_if(c, A)
    if c
        A[1] += 1
    end
    return A
end

function mutable_both_if(c, A)
    if c
        A[1] += 1
    else
        A[2] -= 1
    end
    return A
end

function multiple_layer(x)
    if x > 10
        x > 15 ? 5 : 17
    else
        34
    end
end

@testset "basic if" begin
    v = true
    a = Reactant.ConcreteRNumber(v)
    k = 16
    n = Reactant.ConcreteRNumber(k)
    A = collect(reshape(1:4, 4))
    tA = Reactant.to_rarray(A)
    @test @jit(basic_if(a)) == basic_if(v)
    @test @jit(normalized_if(a)) == normalized_if(v)
    @test @jit(ifelse(n)) == ifelse(n)
    @test @jit(slot_if(a)) == slot_if(v)
    @test @jit(partial_if(a)) == partial_if(v)
    @test @jit(asymetric_slot_if(a)) == asymetric_slot_if(v)
    @test @jit(asymetric_slot__argument_if(a, n)) == asymetric_slot__argument_if(v, n)
    @test @jit(mutable_if(a, tA)) == mutable_if(v, A)
    @test @jit(mutable_both_if(a, tA)) == mutable_both_if(v, A)
    @test @jit(multiple_layer(n)) == multiple_layer(k)
end

function simple_while(k, i)
    while k - i > 0
        k -= i
    end
    return k
end

function double_while(a)
    while a > 50
        while a > 0
            a -= 1
        end
    end
    return a
end

function internal_accu_while(a)
    b = 0
    while a > 0
        b += 1
        a -= b + 1
    end
    return a
end

function multi_cond(k, i)
    while (k - i > 0) & (k > 8)
        k -= i
    end
    return k
end

@testset "basic while" begin
    a = Reactant.ConcreteRNumber(true)
    n = Reactant.ConcreteRNumber(16)
    i = 12
    @test @jit(simple_while(n, i)) == simple_while(n, i)
    @test @jit(double_while(n)) == double_while(n)
    @test @jit(internal_accu_while(n)) == internal_accu_while(n)
    @test @jit(multi_cond(n, i)) == multi_cond(n, i)
end

function multiple_upgrade(a)
    r = 0
    for i in 1:64
        for j in 1:64
            r *= 16
        end
        for k in 1:64
            for j in 1:64
                r += 64 * i * j + a
            end
        end
    end
    return r
end

function trace_macro(x)
    @trace if x > 0
        x = x + 1
    elseif x < 0
        x = x - 1
    elseif x == 0
        x = x
    end
    return x
end

function structure_metamorphosis(x)
    while x < 5
        x += 1
        return x
    end
    x *= 2
    return x
end

@testset "fancy" begin
    n = Reactant.ConcreteRNumber(16)
    @test @jit(multiple_upgrade(n)) == multiple_upgrade(n)
    @test count("stablehlo.while", (@code_hlo optimize = false multiple_upgrade(n)).ir) == 4
    @test @jit(trace_macro(n)) == trace_macro(n)
    @test (@jit(structure_metamorphosis(n)) == structure_metamorphosis(n)) && (
        count("stablehlo.if", (@code_hlo optimize = false structure_metamorphosis(n)).ir) ==
        1
    )
end

function basic_return(x)
    while x < 5
        x += 1
        x < 2 && return x
    end
    x *= 2
    return x
end

function basic_return4(x)
    while x < 5
        x += 1
        if x == 2
            return x + 3
        else
            x *= 3
        end
        x -= 1
    end
    x *= 2
    return x
end

@testset "advanced control-flow" begin
    n = Reactant.ConcreteRNumber(16)
    #@code_hlo optimize=false basic_return(n)
end

using Reactant.ReactantCore
using Reactant: @ctx

function while_disable_mincut(a)
    while a < 10
        @ctx mincut = false
        a += 1
    end
    return a
end

function while_checkpoints(a)
    while a < 5
        @ctx checkpointing
        a += 1
    end

    while a < 10
        @ctx checkpointing = Periodic(3) mincut = false
        a += 1
    end

    while a < 20
        a += 1
        @ctx checkpointing = Binomial(3)
    end

    return a
end

function nested_while_checkpoint(a)
    while a < 5
        @ctx checkpointing
        while a < 10
            @ctx mincut = false
            a += 1
        end
        a += 1
    end
    return a
end

function nested_for_checkpoint(a)
    for i in 1:10
        @ctx checkpointing
        for i in 1:10
            @ctx mincut = false
            a += 1
        end
        a += 1
    end
    return a
end

@testset "checkpointing" begin
    n = Reactant.ConcreteRNumber(16)
    @test count(
        "enzyme.disable_mincut", (@code_hlo optimize = false while_disable_mincut(n)).ir
    ) == 1
    while_c = (@code_hlo optimize = false while_checkpoints(n)).ir
    @test count("enzyme.disable_mincut", while_c) == 1
    @test count("enzyme.enable_checkpointing = true", while_c) == 1
    @test count("enzyme.checkpoint_period = 3", while_c) == 2
    @test count("enzyme.binomial_checkpointing", while_c) == 1
    nested_while_c = (@code_hlo optimize = false nested_while_checkpoint(n)).ir
    @test count("enzyme.disable_mincut", nested_while_c) == 1
    @test count("enzyme.enable_checkpointing = true", nested_while_c) == 1
    nested_for_c = (@code_hlo optimize = false nested_for_checkpoint(n)).ir
    @test count("enzyme.disable_mincut", nested_for_c) == 1
    @test count("enzyme.enable_checkpointing = true", nested_for_c) == 1
end

#TODO: mixed stuff with traced and non traced CFG structure
