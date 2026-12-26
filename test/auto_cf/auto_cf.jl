using Reactant
using Test
Reactant.allowscalar(true)

include("./normalization.jl")
include("./control_flow_structure_detection.jl")
include("./exec_codeinfo.jl")
include("./basic.jl")
include("./polybench.jl")

Reactant.allowscalar(false)
