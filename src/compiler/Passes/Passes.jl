module Passes

import ..MLIR.IR: pass_pipeline

"""
    Pass

Supertype of the MLIR passes, whose bindings in this folder are generated from their
TableGen definitions by `deps/ReactantExtra/make-pass-bindings.jl`. Options left as
`nothing` take the default value of the pass.
"""
abstract type Pass end

"""
    pass_name(pass::Pass)

Name of `pass` in a textual pass pipeline (e.g. `"enzyme-hlo-opt"`).
"""
function pass_name end

# maps the option fields of a pass to their names in the textual pass pipeline
options(::Pass) = (;)

"""
    pass_pipeline(pass::Pass) -> String

Textual form of `pass` in a pass pipeline (e.g. `"enzyme-hlo-opt{max_iterations=10}"`).
"""
function pass_pipeline(pass::Pass)
    opts = String[]
    for (field, name) in pairs(options(pass))
        value = getfield(pass, field)
        isnothing(value) && continue
        value isa AbstractVector && (value = join(value, ","))
        push!(opts, "$name=$value")
    end
    return isempty(opts) ? pass_name(pass) : "$(pass_name(pass)){$(join(opts, " "))}"
end

#! explicit-imports: off
for file in readdir(@__DIR__)
    (endswith(file, ".jl") && file != "Passes.jl") || continue
    include(joinpath(@__DIR__, file))
end
#! explicit-imports: on

end
