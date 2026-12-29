using Reactant, Test

@testset "abstract_call dispatch compatibility" begin
    # The interpreter handler must work whether or not Base's
    # `abstract_call`/`abstract_call_known` take a `vtypes` argument
    # (Julia 1.14) and must not hand a foreign inference state to the
    # native interpreter on versions requiring a shared one.
    @test Reactant.HAS_CALL_VTYPES == hasmethod(
        Core.Compiler.abstract_call_known,
        Tuple{
            Core.Compiler.AbstractInterpreter,
            Any,
            Core.Compiler.ArgInfo,
            Core.Compiler.StmtInfo,
            Nothing,
            Core.Compiler.AbsIntState,
            Int,
        },
    )
    f(x) = x + 1
    @test @jit(f(2.0)) == 3.0
end

@testset "generated call with type-valued arguments" begin
    # `call_llvm_generator` receives the call's argument types as a tuple.
    # On Julia 1.14 and later the argument type of a `Type` value is the
    # singleton `Core.TypeEgal{T}` instead of `Type{T}`, so the generator
    # must accept every `Type`, not only `DataType`. Without this the
    # `MLIR.IR.Type(T)` call inside `Reactant.Ops.mlir_type` (used by
    # sin/cos) fails to dispatch during precompilation on 1.14.
    f(x) = x + 1
    @test @jit(f(2.0)) == 3.0
    # sin/cos lower through `Reactant.Ops.mlir_type` -> `MLIR.IR.Type(T)` with
    # a type-valued argument: the exact path that hit the generator.
    @test @jit((x -> sin(x) + cos(x))(0.5)) ≈ sin(0.5) + cos(0.5)
    # Direct type-valued arguments to traced functions.
    g(a, ::Type{T}) where {T} = a + one(T)
    @test @jit(g(2.0, Float64)) == 3.0
    h(::Type{T}, x) where {T} = T(x)
    @test @jit(h(Float32, 2.0)) == 2.0f0
end
