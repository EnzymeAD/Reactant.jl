# `Reactant.AutoCF` on Julia versions it does not support (`src/autocf/AutoCF.jl` is the module).
module AutoCF

export autocf, Unsupported

"""
    AutoCF.Unsupported(msg)

Thrown by [`autocf`](@ref) when automatic control flow is not available.
"""
struct Unsupported <: Exception
    msg::String
end
Base.showerror(io::IO, e::Unsupported) = print(io, "AutoCF.Unsupported: ", e.msg)

"""
    autocf(f; kwargs...)

Automatic control flow. Available on Julia 1.11 only; here it throws [`Unsupported`](@ref).
"""
function autocf(f; kwargs...)
    throw(
        Unsupported("Reactant.AutoCF supports Julia 1.11 only (this is Julia $(VERSION))")
    )
end

end # module
