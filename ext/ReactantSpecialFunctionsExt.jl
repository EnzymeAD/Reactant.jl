module ReactantSpecialFunctionsExt

using SpecialFunctions: SpecialFunctions
using Reactant:
    Ops,
    Reactant,
    TracedRNumber,
    ReactantFloat,
    ReactantInt,
    ReactantFloatInt,
    ErrorFunctionImpls
using Reactant.Ops: @opcall

function SpecialFunctions.digamma(x::TracedRNumber{<:ReactantFloatInt})
    return @opcall digamma(float(x))
end

function SpecialFunctions.loggamma(x::TracedRNumber{<:ReactantFloatInt})
    return @opcall lgamma(float(x))
end

function SpecialFunctions.gamma(x::TracedRNumber{<:ReactantFloat})
    return exp(@opcall(lgamma(float(x))))
end

function SpecialFunctions.gamma(n::TracedRNumber{<:ReactantInt})
    return round(SpecialFunctions.gamma(float(n)))
end

function SpecialFunctions.loggamma1p(x::TracedRNumber{<:ReactantFloat})
    return SpecialFunctions.loggamma(one(x) + x)
end

function SpecialFunctions.logfactorial(x::TracedRNumber{<:ReactantInt})
    return SpecialFunctions.loggamma(one(x) + x)
end

# SpecialFunctions.invdigamma

function SpecialFunctions.trigamma(x::TracedRNumber{<:ReactantFloatInt})
    #TODO(#2262): change Ops definition
    return @opcall(polygamma(@opcall(constant(Float64(1))), float(x)))
end

function SpecialFunctions.polygamma(
    n::TracedRNumber{<:ReactantFloatInt}, x::TracedRNumber{<:ReactantFloatInt}
)
    return @opcall polygamma(float(n), float(x))
end

# SpecialFunctions.gamma_inc

# SpecialFunctions.gamma_inc_inv

function SpecialFunctions.loggammadiv(
    a::TracedRNumber{T}, b::TracedRNumber{T}
) where {T<:ReactantFloat}
    return log(SpecialFunctions.gamma(b) / SpecialFunctions.gamma(a + b))
end

#SpecialFunctions.gamma ...

function SpecialFunctions.beta(
    x::TracedRNumber{T}, y::TracedRNumber{T}
) where {T<:ReactantFloatInt}
    return SpecialFunctions.gamma(x) * SpecialFunctions.gamma(y) /
           SpecialFunctions.gamma(x + y)
end

function SpecialFunctions.logbeta(
    x::TracedRNumber{T}, y::TracedRNumber{T}
) where {T<:ReactantFloatInt}
    return log(abs(SpecialFunctions.beta(x, y)))
end

#TODO(#2262): sign function
#SpecialFunctions.logabsbeta
#SpecialFunctions.logabsbinomial

#SpecialFunctions.beta...

#utilities...

for f in (:erf, :erfc, :erfinv, :erfcinv, :erfcx, :logerfc, :logerfcx)
    @eval function SpecialFunctions.$f(x::TracedRNumber{<:ReactantFloatInt})
        return ErrorFunctionImpls.$f(x)
    end
end

for f in (:erf, :logerf)
    @eval function SpecialFunctions.$f(
        x::TracedRNumber{T}, y::TracedRNumber{T}
    ) where {T<:ReactantFloatInt}
        return ErrorFunctionImpls.$f(x, y)
    end
end

#Unsupported complex
#SpecialFunctions.erfi

#SpecialFunctions.dawson
#SpecialFunctions.faddeeva

#Airy and Related Functions

#Bessel ...

#Elliptic Integrals

function SpecialFunctions.zeta(
    z::TracedRNumber{T}, s::TracedRNumber{T}
) where {T<:ReactantFloatInt}
    return @opcall zeta(z, s)
end

end # module ReactantSpecialFunctionsExt
