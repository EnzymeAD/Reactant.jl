module Passes

import ..IR: Pass, argument, options

#! explicit-imports: off
for file in readdir(joinpath(@__DIR__, "Passes"))
    endswith(file, ".jl") || continue
    include(joinpath(@__DIR__, "Passes", file))
end
#! explicit-imports: on

end # module Passes
