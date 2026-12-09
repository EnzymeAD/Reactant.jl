using Reactant
using Test
Reactant.set_default_backend("cpu")
Reactant.allowscalar(true)

include("./normalization.jl")
include("./control_flow_structure_detection.jl")
include("./exec_codeinfo.jl")
include("./basic.jl")
include("./polybench.jl")
