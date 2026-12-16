"""
    Pass

Supertype of MLIR passes. `print` and `string` give the textual form of a pass in a pass
pipeline (e.g. `"enzyme-hlo-opt{max_iterations=10}"`).
"""
abstract type Pass end

"""
    argument(pass::Pass)

Registered argument name of `pass` in a textual pass pipeline (e.g. `"enzyme-hlo-opt"`).
"""
function argument end

# options of a pass as `name => value` pairs, with `name` as in the textual pass pipeline
options(::Pass) = ()

# options left as `nothing` are omitted, so that the pass takes their default value
function Base.print(io::IO, pass::Pass)
    print(io, argument(pass))
    first = true
    for (name, value) in options(pass)
        isnothing(value) && continue
        print(io, first ? "{" : " ", name, "=")
        if value isa AbstractVector
            join(io, value, ",")
        elseif value isa AbstractString
            # quoted so that it can hold spaces, commas or a nested pass pipeline
            print(io, '"', value, '"')
        else
            print(io, value)
        end
        first = false
    end
    first || print(io, "}")
    return nothing
end
