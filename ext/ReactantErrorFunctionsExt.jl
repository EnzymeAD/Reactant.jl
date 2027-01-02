module ReactantErrorFunctionsExt

using ErrorFunctions: ErrorFunctions
using Reactant: Reactant, TracedRNumber, ReactantFloatInt
using Reactant.Ops: @opcall

# TODO: The following are not yet supported:
# - ErrorFunctions.erfi
# - ErrorFunctions.dawson
# - ErrorFunctions.faddeeva
# - complex arguments, for any of the functions (erf, erfc, erfcx, erfi, dawson, faddeeva)

# TODO: The formulas below for erfcinv, erfcx, logerfc, logerfcx, and the two-argument
# functions are inaccurate, or give NaN or Inf, for more extreme arguments.

for (fn, op) in ((:erf, :erf), (:erfc, :erfc), (:erfinv, :erf_inv))
    @eval function ErrorFunctions.$fn(x::TracedRNumber{<:ReactantFloatInt})
        return @opcall $op(float(x))
    end
end

function ErrorFunctions.erfcinv(x::TracedRNumber{<:ReactantFloatInt})
    return ErrorFunctions.erfinv(one(x) - x)
end

function ErrorFunctions.erfcx(x::TracedRNumber{<:ReactantFloatInt})
    return exp(float(x^2)) * ErrorFunctions.erfc(x)
end

function ErrorFunctions.logerfc(x::TracedRNumber{<:ReactantFloatInt})
    return log(ErrorFunctions.erfc(x))
end

function ErrorFunctions.logerfcx(x::TracedRNumber{<:ReactantFloatInt})
    return log(ErrorFunctions.erfcx(x))
end

function ErrorFunctions.erf(
    x::TracedRNumber{T}, y::TracedRNumber{T}
) where {T<:ReactantFloatInt}
    return ErrorFunctions.erf(y) - ErrorFunctions.erf(x)
end

function ErrorFunctions.logerf(
    x::TracedRNumber{T}, y::TracedRNumber{T}
) where {T<:ReactantFloatInt}
    return log(ErrorFunctions.erf(x, y))
end

end # module ReactantErrorFunctionsExt
