# Implementations of error functions, shared by the SpecialFunctions and ErrorFunctions
# extensions.
module ErrorFunctionImpls

using ..Reactant: TracedRNumber
using ..Ops: @opcall

# TODO: The formulas below for erfcinv, erfcx, logerfc, logerfcx, and the two-argument
# functions are inaccurate, or give NaN or Inf, for more extreme arguments.

erf(x::TracedRNumber) = @opcall erf(float(x))
erfc(x::TracedRNumber) = @opcall erfc(float(x))
erfinv(x::TracedRNumber) = @opcall erf_inv(float(x))
erfcinv(x::TracedRNumber) = erfinv(one(x) - x)
erfcx(x::TracedRNumber) = exp(float(x^2)) * erfc(x)
logerfc(x::TracedRNumber) = log(erfc(x))
logerfcx(x::TracedRNumber) = log(erfcx(x))

erf(x::TracedRNumber{T}, y::TracedRNumber{T}) where {T} = erf(y) - erf(x)
logerf(x::TracedRNumber{T}, y::TracedRNumber{T}) where {T} = log(erf(x, y))

end # module ErrorFunctionImpls
