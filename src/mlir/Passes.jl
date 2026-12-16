module Passes

import ..IR: Pass, argument, options

#! explicit-imports: off
for file in readdir(joinpath(@__DIR__, "Passes"))
    endswith(file, ".jl") || continue
    include(joinpath(@__DIR__, "Passes", file))
end
#! explicit-imports: on

include("ManualPasses.jl")

"""
    NestedPass(op, passes...)

Pass pipeline anchored on the operations named `op`, e.g.
`NestedPass("func.func", CSEPass())` prints as `"func.func(cse)"`.
"""
struct NestedPass <: Pass
    op::String
    passes::Vector{Pass}
end
NestedPass(op::AbstractString, passes::Pass...) = NestedPass(op, Pass[passes...])
export NestedPass

function Base.print(io::IO, pass::NestedPass)
    print(io, pass.op, "(")
    join(io, pass.passes, ",")
    print(io, ")")
    return nothing
end

"""
    CustomPass(pipeline)

Textual pass pipeline given by the user, e.g. `CustomPass("canonicalize,cse")`.
"""
struct CustomPass <: Pass
    pipeline::String
end
export CustomPass

Base.print(io::IO, pass::CustomPass) = print(io, pass.pipeline)

end # module Passes
