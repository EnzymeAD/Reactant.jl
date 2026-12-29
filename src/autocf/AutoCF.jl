# Automatic control flow: trace a function by interpreting its lowered Julia code, so that
# branches and loops on traced values need no `@trace`.
#
#   * methods of the modules in `modules` are interpreted; everything else is a leaf, entered
#     through `Reactant.call_with_reactant`
#   * a branch or loop on a traced value is emitted as `cf` blocks inside an
#     `scf.execute_region`; a finished region is lifted and rebuilt with `stablehlo.if` /
#     `stablehlo.while` (`lowering.jl`)
#   * a loop body is traced once (`@trace` semantics)
# What cannot be represented is rejected with `AutoCF.Unsupported`.
module AutoCF

using ..Reactant
using ..Reactant: TracedRNumber, TracedRArray, MLIR
const IR = MLIR.IR

export autocf, Unsupported

include("core.jl")
include("calls.jl")
include("compiled_code.jl")
include("values.jl")
include("builtins.jl")
include("meanings.jl")
include("must_see.jl")
include("dispatch.jl")
include("statements.jl")
include("postdominators.jl")
include("snapshots.jl")
include("traced_control_flow.jl")
include("cf_emission.jl")
include("paths.jl")
include("loops.jl")
include("lowering.jl")
include("plain_places.jl")

end # module
