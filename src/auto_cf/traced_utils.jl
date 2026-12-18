using Reactant
const CC = Core.Compiler

is_traced(t::Type) = parentmodule(t) == Reactant
is_traced(t::UnionAll) = is_traced(Base.unwrap_unionall(t))
is_traced(u::Union) = (|)(is_traced.(Base.uniontypes(u))...)

function is_traced(t::Type{<:Tuple})
    t isa Union && return @invoke is_traced(t::Union)
    t = Base.unwrap_unionall(t)
    t isa UnionAll && return is_traced(Base.unwrap_unionall(t))
    if typeof(t) == UnionAll
        t = t.body
    end
    return (|)(is_traced.(t.types)...)
end
is_traced(::Type{Tuple{}}) = false
is_traced(::Core.TypeofBottom) = false
is_traced(_) = false
