using Reactant, Test, Serialization
using Reactant: MLIR

const IR = MLIR.IR

const MODULE_STR = """
module {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.sine %arg0 : tensor<4xf32>
    %1 = stablehlo.add %0, %arg0 : tensor<4xf32>
    return %1 : tensor<4xf32>
  }
}
"""

const FUNC_STR = """
func.func @f(%arg0: f32) -> f32 {
  return %arg0 : f32
}
"""

const MLIR_BYTECODE_MAGIC = UInt8['M', 'L', 0xef, 'R']

@testset "parse from string" begin
    IR.@dispose ctx = Reactant.ReactantContext() begin
        IR.@with_context ctx begin
            mod = parse(IR.Module, MODULE_STR)
            @test IR.name(IR.Operation(mod)) == "builtin.module"
            @test length(collect(IR.body(mod))) == 1
            @test IR.name(first(IR.body(mod))) == "func.func"

            op = parse(IR.Operation, FUNC_STR)
            @test IR.name(op) == "func.func"

            # a non-module top-level op gets wrapped into a module
            mod = parse(IR.Module, FUNC_STR)
            @test IR.name(IR.Operation(mod)) == "builtin.module"
            @test IR.name(first(IR.body(mod))) == "func.func"

            # `source` is used as the file name of unlocated ops
            op = parse(IR.Operation, FUNC_STR; source="foo.mlir")
            @test occursin("foo.mlir", string(IR.location(op)))

            @test_throws ErrorException parse(IR.Module, "this is not mlir")
            @test_throws ErrorException parse(IR.Operation, "this is not mlir")

            # `parse(Operation, ...)` requires exactly one top-level op
            @test_throws ErrorException parse(IR.Operation, "")
            @test_throws ErrorException parse(IR.Operation, FUNC_STR * FUNC_STR)
        end
    end
end

@testset "write bytecode" begin
    IR.@dispose ctx = Reactant.ReactantContext() begin
        IR.@with_context ctx begin
            mod = parse(IR.Module, MODULE_STR)
            bc = IR.bytecode(mod)
            @test bc[1:4] == MLIR_BYTECODE_MAGIC

            op = parse(IR.Operation, FUNC_STR)
            bc = IR.bytecode(op)
            @test bc[1:4] == MLIR_BYTECODE_MAGIC
        end
    end
end

@testset "parse from bytecode" begin
    IR.@dispose ctx = Reactant.ReactantContext() begin
        IR.@with_context ctx begin
            mod = parse(IR.Module, MODULE_STR)
            bc = IR.bytecode(mod)
            @test string(parse(IR.Module, bc)) == string(mod)
            @test string(parse(IR.Module, String(copy(bc)))) == string(mod)
            @test string(parse(IR.Operation, bc)) == string(IR.Operation(mod))

            op = parse(IR.Operation, FUNC_STR)
            @test string(parse(IR.Operation, IR.bytecode(op))) == string(op)

            @test_throws ErrorException parse(IR.Module, MLIR_BYTECODE_MAGIC)
        end
    end
end

@testset "Serialization" begin
    IR.@dispose ctx = Reactant.ReactantContext() begin
        IR.@with_context ctx begin
            mod = parse(IR.Module, MODULE_STR)
            io = IOBuffer()
            serialize(io, mod)
            seekstart(io)
            mod2 = deserialize(io)
            @test mod2 isa IR.Module
            @test string(mod2) == string(mod)

            op = parse(IR.Operation, FUNC_STR)
            io = IOBuffer()
            serialize(io, op)
            seekstart(io)
            op2 = deserialize(io)
            @test op2 isa IR.Operation
            @test string(op2) == string(op)

            # op nested in a module comes back as a standalone op
            fn = first(IR.body(mod))
            io = IOBuffer()
            serialize(io, fn)
            seekstart(io)
            fn2 = deserialize(io)
            @test fn2 isa IR.Operation
            @test string(fn2) == string(fn)

            io = IOBuffer()
            serialize(io, [mod, op])
            seekstart(io)
            v = deserialize(io)
            @test string(v[1]) == string(mod)
            @test string(v[2]) == string(op)

            mktempdir() do dir
                path = joinpath(dir, "mod.jls")
                serialize(path, mod)
                @test string(deserialize(path)) == string(mod)
            end
        end
    end
end
