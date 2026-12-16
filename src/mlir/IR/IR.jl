module IR

using ..Reactant
using ..API

using BFloat16s: BFloat16s, BFloat16
using LLVM: LLVM, @checked, mark_alloc, mark_use, mark_dispose
import LLVM: activate, deactivate, dispose, @dispose, refcheck

mark_donate(x) = (mark_dispose(x); x)

# fix for `@checked` on MLIR.API types
for AT in [
    :MlirDialect,
    :MlirDialectHandle,
    :MlirDialectRegistry,
    :MlirContext,
    :MlirLocation,
    :MlirType,
    :MlirTypeID,
    :MlirTypeIDAllocator,
    :MlirModule,
    :MlirOperation,
    :MlirOpOperand,
    :MlirBlock,
    :MlirRegion,
    :MlirValue,
    # :MlirLogicalResult,
    :MlirAffineExpr,
    :MlirAffineMap,
    # :MlirAttribute,
    # :MlirNamedAttribute,
    :MlirIntegerSet,
    :MlirIdentifier,
    :MlirSymbolTable,
    :MlirExecutionEngine,
    :MlirPassManager,
    :MlirOpPassManager,
    :MlirLlvmThreadPool,
]
    @eval refcheck(T::Core.Type, ref::API.$AT) = refcheck(T, ref.ptr)
end

# WARN do not export `Type` nor `Module` as they are already defined in Core
# also, use `Core.Type` and `Core.Module` inside this module to avoid clash with
# MLIR `Type` and `Module`
export Attribute,
    Block,
    Context,
    Dialect,
    Diagnostic,
    DiagnosticHandler,
    Location,
    Operation,
    Region,
    Value
export activate, deactivate, dispose, enable_multithreading!
export context, current_context, has_context, @with_context
export severity,
    nnotes, note, attach_diagnostic_handler!, detach_diagnostic_handler!, emit_error
export block, current_block, has_block, @with_block
export current_module, has_module, @with_module
export type, settype!, location, typeid, dialect
export nattrs, getattr, setattr!, rmattr!
export nregions, region
export nresults, result, noperands, operand, setoperand!
export nsuccessors, successor
export @affinemap

using Random: randstring

include("Utils.jl")

include("LogicalResult.jl")
include("Context.jl")
include("ThreadPool.jl")
include("Dialect.jl")
include("Location.jl")
include("DiagnosticHandler.jl")
include("Type.jl")
include("TypeID.jl")
include("Operation.jl")
include("Module.jl")
include("Block.jl")
include("Region.jl")
include("Value.jl")
include("OpOperand.jl")
include("Identifier.jl")
include("SymbolTable.jl")
include("AffineExpr.jl")
include("AffineMap.jl")
include("Attribute.jl")
include("IntegerSet.jl")

include("ExecutionEngine.jl")
include("Pass.jl")
include("PassManager.jl")

end # module IR
