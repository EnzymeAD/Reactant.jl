module ReactantErrorFunctionsExt

using ErrorFunctions: ErrorFunctions
using Reactant: TracedRNumber, ReactantFloatInt, ErrorFunctionImpls

# TODO: The following are not yet supported:
# - ErrorFunctions.erfi
# - ErrorFunctions.dawson
# - ErrorFunctions.faddeeva
# - complex arguments, for any of the functions (erf, erfc, erfcx, erfi, dawson, faddeeva)

for f in (:erf, :erfc, :erfinv, :erfcinv, :erfcx, :logerfc, :logerfcx)
    @eval function ErrorFunctions.$f(x::TracedRNumber{<:ReactantFloatInt})
        return ErrorFunctionImpls.$f(x)
    end
end

for f in (:erf, :logerf)
    @eval function ErrorFunctions.$f(
        x::TracedRNumber{T}, y::TracedRNumber{T}
    ) where {T<:ReactantFloatInt}
        return ErrorFunctionImpls.$f(x, y)
    end
end

end # module ReactantErrorFunctionsExt
