module TracedRNumberOverrides

using ..Reactant: Reactant, TracedRNumber, TracedRArray, MLIR, Ops, unwrapped_eltype
using ..Ops: @opcall
using ..TracedUtils: get_mlir_data, get_paths
using ReactantCore: ReactantCore, @trace
using Adapt: Adapt
using GPUArraysCore: @allowscalar

# This isn't technically necessary in this module, but this type used to be
# defined in this module so we keep this alias here for compatibility.  TODO(#2236):
# can be removed in future breaking version of Reactant.
const TracedStepRangeLen = Reactant.TracedStepRangeLen

import Base.TwicePrecision

ReactantCore.is_traced(::TracedRNumber, seen) = true
ReactantCore.is_traced(::TracedRNumber) = true

Base.to_index(x::TracedRNumber{<:Integer}) = x

Base.precision(x::TracedRNumber{T}; kwargs...) where {T} = precision(T; kwargs...)

Base.zero(::TracedRNumber{T}) where {T} = Reactant.promote_to(TracedRNumber{T}, zero(T))
Base.one(::TracedRNumber{T}) where {T} = Reactant.promote_to(TracedRNumber{T}, one(T))
Base.collect(x::TracedRNumber{T}) where {T} = TracedRArray{T,0}((), get_mlir_data(x), ())

Base.copy(x::TracedRNumber{T}) where {T} = TracedRNumber{T}((), get_mlir_data(x))

function Base.deepcopy_internal(x::TracedRNumber, stackdict::IdDict)
    if haskey(stackdict, x)
        return stackdict[x]::typeof(x)
    end
    y = copy(x)
    stackdict[x] = y
    return y
end

Base.eps(::Type{TracedRNumber{T}}) where {T} = eps(T)
Base.eps(x::TracedRNumber{T}) where {T} = eps(typeof(x))

function Base.typemin(::Type{<:TracedRNumber{T}}) where {T}
    return Reactant.promote_to(TracedRNumber{T}, typemin(T))
end
Base.typemin(x::TracedRNumber{T}) where {T} = typemin(typeof(x))

function Base.typemax(::Type{<:TracedRNumber{T}}) where {T}
    return Reactant.promote_to(TracedRNumber{T}, typemax(T))
end
Base.typemax(x::TracedRNumber{T}) where {T} = typemax(typeof(x))

Base.floatmin(::Type{Reactant.TracedRNumber{T}}) where {T} = floatmin(T)
Base.floatmax(::Type{Reactant.TracedRNumber{T}}) where {T} = floatmax(T)

function Base.nextfloat(x::TracedRNumber{T}) where {T<:AbstractFloat}
    return @opcall next_after(x, typemax(x))
end

function Base.prevfloat(x::TracedRNumber{T}) where {T<:AbstractFloat}
    return @opcall next_after(x, typemin(x))
end

function Base.rtoldefault(T::Type{<:TracedRNumber})
    return T(Base.rtoldefault(unwrapped_eltype(T)))
end

function Base.isfinite(x::TracedRNumber{<:Complex})
    return isfinite(real(x)) & isfinite(imag(x))
end
Base.isfinite(x::TracedRNumber{<:AbstractFloat}) = @opcall is_finite(x)

function Base.isnan(x::TracedRNumber{<:Complex})
    return isnan(real(x)) | isnan(imag(x))
end
function Base.isnan(x::TracedRNumber{T}) where {T<:AbstractFloat}
    return !isfinite(x) & (x != typemax(T)) & (x != typemin(T))
end

Base.isinf(x::TracedRNumber{<:Complex}) = isinf(real(x)) | isinf(imag(x))
Base.isinf(x::TracedRNumber{<:AbstractFloat}) = @opcall is_inf(x)
Base.isinf(::TracedRNumber{<:Integer}) = false

# Base's generic `isapprox` requires both arguments to be `Real`, which
# `TracedRNumber` (<: RNumber, not Real) never satisfies -- dispatch falls
# through with no matching method. Reimplement the same algorithm here using
# `&`/`|` instead of `&&`/`||`, since traced comparisons return a traced
# boolean rather than a native `Bool` usable in short-circuiting control flow.
function Base.isapprox(
    x::TracedRNumber{T},
    y::Union{Real,TracedRNumber{<:AbstractFloat}};
    atol::Real=0,
    rtol::Real=(atol > 0 ? zero(T) : sqrt(eps(T))),
    nans::Bool=false,
    norm::Function=abs,
) where {T<:AbstractFloat}
    return (x == y) |
           (
               isfinite(x) &
               isfinite(y) &
               (norm(x - y) <= max(atol, rtol * max(norm(x), norm(y))))
           ) |
           (nans & isnan(x) & isnan(y))
end
function Base.isapprox(x::Real, y::TracedRNumber{<:AbstractFloat}; kwargs...)
    return isapprox(y, x; kwargs...)
end

function Base.show(io::IOty, X::TracedRNumber{T}) where {T,IOty<:Union{IO,IOContext}}
    return print(io, "TracedRNumber{", T, "}(", get_paths(X), ")")
end

Base.only(A::TracedRNumber{T}) where {T} = A

function Base.promote_rule(::Type{TracedRNumber{T}}, ::Type{TracedRNumber{S}}) where {T,S}
    return TracedRNumber{Base.promote_type(T, S)}
end

# Bool has special promotion rules in Base
function Base.promote_rule(::Type{Bool}, ::Type{TracedRNumber{T}}) where {T}
    return TracedRNumber{T}
end

function Base.promote_rule(::Type{TracedRNumber{T}}, ::Type{Bool}) where {T}
    return TracedRNumber{T}
end

function Base.promote_rule(::Type{T}, ::Type{TracedRNumber{S}}) where {T<:Number,S}
    return TracedRNumber{Base.promote_type(T, S)}
end

function Base.promote_rule(::Type{TracedRNumber{T}}, ::Type{S}) where {T,S<:Number}
    return TracedRNumber{Base.promote_type(T, S)}
end

function Base.promote_rule(
    T::Type{<:AbstractIrrational}, ::Type{Reactant.TracedRNumber{S}}
) where {S}
    return TracedRNumber{Base.promote_type(T, S)}
end

function Base.promote_rule(
    ::Type{Reactant.TracedRNumber{S}}, T::Type{<:AbstractIrrational}
) where {S}
    return TracedRNumber{Base.promote_type(T, S)}
end

function Base.promote_rule(::Type{Nothing}, ::Type{TracedRNumber{S}}) where {S}
    return Union{Nothing,TracedRNumber{S}}
end

function Base.promote_rule(::Type{TracedRNumber{T}}, ::Type{Nothing}) where {T}
    return Union{Nothing,TracedRNumber{T}}
end

function Base.promote_rule(::Type{Missing}, ::Type{TracedRNumber{S}}) where {S}
    return Union{Missing,TracedRNumber{S}}
end

function Base.promote_rule(::Type{TracedRNumber{T}}, ::Type{Missing}) where {T}
    return Union{Missing,TracedRNumber{T}}
end

function Base.promote_rule(
    ::Type{Union{Nothing,Missing}}, ::Type{TracedRNumber{S}}
) where {S}
    return Union{Nothing,Missing,TracedRNumber{S}}
end

function Base.promote_rule(
    ::Type{TracedRNumber{T}}, ::Type{Union{Nothing,Missing}}
) where {T}
    return Union{Nothing,Missing,TracedRNumber{T}}
end

function Base.promote_rule(
    T::Type{>:Union{Nothing,Missing}}, ::Type{TracedRNumber{S}}
) where {S}
    T2 = nonmissingtype(Base.nonnothingtype(promote_rule(T, S)))
    return Union{Nothing,Missing,TracedRNumber{T2}}
end

function Base.promote_rule(
    ::Type{TracedRNumber{T}}, S::Type{>:Union{Nothing,Missing}}
) where {T}
    T2 = nonmissingtype(Base.nonnothingtype(promote_rule(T, S)))
    return Union{Nothing,Missing,TracedRNumber{T2}}
end

function Base.promote_rule(T::Type{>:Missing}, ::Type{TracedRNumber{S}}) where {S}
    return Union{Missing,TracedRNumber{nonmissingtype(promote_type(S, T))}}
end

function Base.promote_rule(::Type{TracedRNumber{T}}, S::Type{>:Missing}) where {T}
    return Union{Missing,TracedRNumber{nonmissingtype(promote_type(T, S))}}
end

function Base.promote_rule(T::Type{>:Nothing}, ::Type{TracedRNumber{S}}) where {S}
    return Union{Nothing,TracedRNumber{Base.nonnothingtype(promote_type(S, T))}}
end

function Base.promote_rule(::Type{TracedRNumber{T}}, S::Type{>:Nothing}) where {T}
    return Union{Nothing,TracedRNumber{Base.nonnothingtype(promote_type(T, S))}}
end

function Base.promote_rule(::Type{TwicePrecision{T}}, ::Type{TracedRNumber{S}}) where {T,S}
    return TwicePrecision{Base.promote_type(T, TracedRNumber{S})}
end

function Base.promote_rule(::Type{TracedRNumber{T}}, ::Type{TwicePrecision{S}}) where {T,S}
    return TwicePrecision{Base.promote_type(TracedRNumber{T}, S)}
end

# NOTE: This is inconsistent with the behavior of `convert` but we do it since it is a very
#       common usecase
TracedRNumber{T}(x::TracedRNumber{T}) where {T} = x
function TracedRNumber{T}(x::TracedRNumber) where {T}
    return Reactant.promote_to(TracedRNumber{unwrapped_eltype(T)}, x)
end
function TracedRNumber{T}(x::Number) where {T}
    return Reactant.promote_to(TracedRNumber{unwrapped_eltype(T)}, x)
end

for T in Base.uniontypes(Reactant.ReactantFloat8)
    @eval TracedRNumber{T}(x::$T) where {T} = Reactant.promote_to(TracedRNumber{T}, x)
end

for (aT, bT) in (
    (TracedRNumber{<:Real}, Real),
    (Real, TracedRNumber{<:Real}),
    (TracedRNumber{<:Real}, TracedRNumber{<:Real}),
)
    @eval function Base.Complex(a::$aT, b::$bT)
        T = promote_type(unwrapped_eltype(a), unwrapped_eltype(b))
        a = Reactant.promote_to(TracedRNumber{T}, a)
        b = Reactant.promote_to(TracedRNumber{T}, b)
        return @opcall complex(a, b)
    end
end

Base.Complex(x::TracedRNumber{<:Real}) = @opcall complex(x, zero(x))
Base.Complex(x::TracedRNumber{<:Complex}) = x

# Base.complex
Base.complex(::Type{TracedRNumber{T}}) where {T} = TracedRNumber{complex(T)}
Base.complex(x::TracedRNumber{<:Real}) = complex(x, zero(x))
function Base.complex(x::TracedRNumber{<:Real}, y::TracedRNumber{<:Real})
    T = promote_type(unwrapped_eltype(x), unwrapped_eltype(y))
    return complex(
        Reactant.promote_to(TracedRNumber{T}, x), Reactant.promote_to(TracedRNumber{T}, y)
    )
end
function Base.complex(x::TracedRNumber{<:Real}, y::Real)
    T = promote_type(unwrapped_eltype(x), typeof(y))
    return complex(
        Reactant.promote_to(TracedRNumber{T}, x), Reactant.promote_to(TracedRNumber{T}, y)
    )
end
function Base.complex(x::Real, y::TracedRNumber{<:Real})
    T = promote_type(typeof(x), unwrapped_eltype(y))
    return complex(
        Reactant.promote_to(TracedRNumber{T}, x), Reactant.promote_to(TracedRNumber{T}, y)
    )
end
function Base.complex(x::TracedRNumber{T}, y::TracedRNumber{T}) where {T<:Real}
    return @opcall complex(x, y)
end
Base.complex(x::TracedRNumber{T}) where {T<:Complex} = x

for (jlop, hloop) in (
    (:(Base.min), :minimum),
    (:(Base.max), :maximum),
    (:(Base.:+), :add),
    (:(Base.:-), :subtract),
    (:(Base.:*), :multiply),
    (:(Base.:/), :divide),
    (:(Base.:^), :power),
    (:(Base.rem), :remainder),
)
    @eval function $(jlop)(lhs::TracedRNumber{T}, rhs::TracedRNumber{T}) where {T}
        return @opcall $(hloop)(lhs, rhs)
    end
end

for jlop in (:(Base.:+), :(Base.:-))
    @eval function $(jlop)(x::TracedRNumber{Bool}, y::TracedRNumber{Bool})
        return $(jlop)(
            Reactant.promote_to(TracedRNumber{Int}, x),
            Reactant.promote_to(TracedRNumber{Int}, y),
        )
    end
    @eval $(jlop)(x::TracedRNumber{Bool}) =
        $(jlop)(Reactant.promote_to(TracedRNumber{Int}, x))
end

for (wrapop, jlop) in ((Symbol("+%"), :+), (Symbol("-%"), :-))
    isdefined(Base, wrapop) || continue
    @eval Base.$(wrapop)(x::TracedRNumber{Bool}, y::TracedRNumber{Bool}) = $(jlop)(x, y)
    @eval Base.$(wrapop)(x::TracedRNumber{Bool}) = $(jlop)(x)
end

function Base.rem(x::TracedRNumber, y::TracedRNumber, ::typeof(Base.RoundFromZero))
    return ifelse(
        signbit(x) == signbit(y), rem(x, y, Base.RoundUp), rem(x, y, Base.RoundDown)
    )
end

function Base.:*(x::TracedRNumber{T}, z::Complex{Bool}) where {T<:Real}
    # this is to support multiplication by im (Complex{Bool}(false, true))
    z_re, z_im = real(z), imag(z)
    res_re = z_re ? x : zero(x)
    res_im = z_im ? x : zero(x)
    return Complex(res_re, res_im)
end
Base.:*(z::Complex{Bool}, x::TracedRNumber{T}) where {T<:Real} = x * z

# Based on https://github.com/JuliaLang/julia/blob/39255d47db7657950ff1c82137ecec5a70bae622/base/float.jl#L608-L617
function Base.mod(
    @nospecialize(x::Reactant.TracedRNumber{T}), @nospecialize(y::Reactant.TracedRNumber{T})
) where {T}
    r = rem(x, y)
    return ifelse(r == 0, copysign(r, y), ifelse((r > 0) ⊻ (y > 0), r + y, r))
end

function Base.mod1(
    @nospecialize(x::Reactant.TracedRNumber{T}), @nospecialize(y::Reactant.TracedRNumber{T})
) where {T}
    m = mod(x, y)
    return ifelse(m == 0, y, m)
end

for op in (:mod, :mod1, :rem)
    @eval begin
        function Base.$op(
            @nospecialize(lhs::TracedRNumber{T}), @nospecialize(rhs::Number)
        ) where {T}
            return $(op)(lhs, Reactant.promote_to(TracedRNumber{T}, rhs))
        end
        function Base.$op(
            @nospecialize(lhs::Number), @nospecialize(rhs::TracedRNumber{T})
        ) where {T}
            return $(op)(Reactant.promote_to(TracedRNumber{T}, lhs), rhs)
        end
    end
end

Base.flipsign(x::TracedRNumber, y::TracedRNumber) = ifelse(y < 0, -x, x)

function Base.div(
    x::TracedRNumber{<:Reactant.ReactantSInt}, y::TracedRNumber{<:Reactant.ReactantUInt}
)
    return div(x, y, RoundDown)
end
function Base.div(
    x::TracedRNumber{<:Reactant.ReactantSInt},
    y::TracedRNumber{<:Reactant.ReactantUInt},
    ::typeof(RoundToZero),
)
    return flipsign(signed(div(unsigned(abs(x)), y)), x)
end
function Base.div(
    x::TracedRNumber{<:Reactant.ReactantSInt},
    y::TracedRNumber{<:Reactant.ReactantUInt},
    ::typeof(RoundDown),
)
    ax = unsigned(abs(x))
    q = signed(div(ax, y))
    has_rem = !iszero(rem(ax, y))
    result = flipsign(q, x)
    return ifelse(signbit(x) & has_rem, result - one(result), result)
end
function Base.div(
    x::TracedRNumber{<:Reactant.ReactantSInt},
    y::TracedRNumber{<:Reactant.ReactantUInt},
    ::typeof(RoundUp),
)
    ax = unsigned(abs(x))
    q = signed(div(ax, y))
    has_rem = !iszero(rem(ax, y))
    result = flipsign(q, x)
    return ifelse(!signbit(x) & has_rem, result + one(result), result)
end
function Base.div(
    x::TracedRNumber{<:Reactant.ReactantSInt},
    y::TracedRNumber{<:Reactant.ReactantUInt},
    ::typeof(RoundFromZero),
)
    ax = unsigned(abs(x))
    q = signed(div(ax, y))
    has_rem = !iszero(rem(ax, y))
    q_adj = q + ifelse(has_rem, one(q), zero(q))
    return flipsign(q_adj, x)
end
function Base.div(
    x::TracedRNumber{<:Reactant.ReactantUInt}, y::TracedRNumber{<:Reactant.ReactantSInt}
)
    return unsigned(flipsign(signed(div(x, unsigned(abs(y)))), y))
end

function Base.div(
    @nospecialize(lhs::TracedRNumber{T}), rhs, r::Base.RoundingMode
) where {T<:Integer}
    return div(lhs, Reactant.promote_to(TracedRNumber{T}, rhs), r)
end
function Base.div(
    lhs, @nospecialize(rhs::TracedRNumber{T}), r::Base.RoundingMode
) where {T<:Integer}
    return div(Reactant.promote_to(TracedRNumber{T}, lhs), rhs, r)
end
function Base.div(
    @nospecialize(lhs::TracedRNumber{T1}),
    @nospecialize(rhs::TracedRNumber{T2}),
    r::Base.RoundingMode,
) where {T1<:Integer,T2<:Integer}
    T = promote_type(T1, T2)
    return div(
        Reactant.promote_to(TracedRNumber{T}, lhs),
        Reactant.promote_to(TracedRNumber{T}, rhs),
        r,
    )
end

function Base.div(@nospecialize(lhs::TracedRNumber{T}), rhs) where {T}
    return @opcall divide(lhs, Reactant.promote_to(TracedRNumber{T}, rhs))
end
function Base.div(lhs, @nospecialize(rhs::TracedRNumber{T})) where {T}
    return @opcall divide(Reactant.promote_to(TracedRNumber{T}, lhs), rhs)
end
function Base.div(
    @nospecialize(lhs::TracedRNumber{T1}), @nospecialize(rhs::TracedRNumber{T2})
) where {T1,T2}
    T = promote_type(T1, T2)
    return @opcall divide(
        Reactant.promote_to(TracedRNumber{T}, lhs),
        Reactant.promote_to(TracedRNumber{T}, rhs),
    )
end

function Base.div(
    @nospecialize(lhs::TracedRNumber{T}),
    @nospecialize(rhs::TracedRNumber{T}),
    ::typeof(RoundToZero),
) where {T<:Integer}
    return @opcall divide(lhs, rhs)
end
function Base.div(
    @nospecialize(lhs::TracedRNumber{T}),
    @nospecialize(rhs::TracedRNumber{T}),
    ::typeof(RoundDown),
) where {T<:Integer}
    q = div(lhs, rhs)  # truncation (RoundToZero)
    T <: Signed || return q
    return q - (sign(rem(lhs, rhs)) == -sign(rhs))
end
function Base.div(
    @nospecialize(lhs::TracedRNumber{T}),
    @nospecialize(rhs::TracedRNumber{T}),
    ::typeof(RoundUp),
) where {T<:Integer}
    q = div(lhs, rhs)  # truncation (RoundToZero)
    return q + (!iszero(rem(lhs, rhs)) & (signbit(lhs) == signbit(rhs)))
end
function Base.div(
    @nospecialize(lhs::TracedRNumber{T}),
    @nospecialize(rhs::TracedRNumber{T}),
    ::typeof(RoundFromZero),
) where {T<:Integer}
    return ifelse(
        signbit(lhs) == signbit(rhs), div(lhs, rhs, RoundUp), div(lhs, rhs, RoundDown)
    )
end
function Base.div(
    @nospecialize(lhs::TracedRNumber{T}),
    @nospecialize(rhs::TracedRNumber{T}),
    r::Union{typeof(RoundNearest),typeof(RoundNearestTiesAway),typeof(RoundNearestTiesUp)},
) where {T<:Integer}
    return divrem(lhs, rhs, r)[1]
end

function Base.div(
    @nospecialize(x::TracedRNumber{T}), @nospecialize(y::TracedRNumber{T}), r::RoundingMode
) where {T<:AbstractFloat}
    return round(div(x, y), r)
end

Base.div(@nospecialize(lhs::TracedRNumber{<:Integer}), ::Missing, ::RoundingMode) = missing
Base.div(::Missing, @nospecialize(rhs::TracedRNumber{<:Integer}), ::RoundingMode) = missing

function Base.divrem(
    @nospecialize(a::TracedRNumber{T}),
    @nospecialize(b::TracedRNumber{T}),
    r::Union{typeof(RoundUp),typeof(RoundDown),typeof(RoundToZero)},
) where {T<:Integer}
    if r === RoundToZero
        d = div(a, b)
        return (d, a - d * b)
    elseif r === RoundDown
        d = fld(a, b)
        return (d, a - d * b)
    elseif r === RoundUp
        d = div(a, b, r)
        return (d, a - d * b)
    end
end

function Base.divrem(
    @nospecialize(x::TracedRNumber{T}),
    @nospecialize(y::TracedRNumber{T}),
    ::typeof(RoundNearest),
) where {T<:Integer}
    (q, r) = divrem(x, y)
    threshold = isodd(y) | iseven(q)
    half_y = y ÷ 2
    # x >= 0, y >= 0
    q1, r1 = ifelse(r >= half_y + threshold, (q + true, r - y), (q, r))
    # x >= 0, y < 0
    q2, r2 = ifelse(r >= -half_y + threshold, (q - true, r + y), (q, r))
    # x < 0, y >= 0
    q3, r3 = ifelse(r <= -half_y - threshold, (q - true, r + y), (q, r))
    # x < 0, y < 0
    q4, r4 = ifelse(r <= half_y - threshold, (q + true, r - y), (q, r))
    # Combine with ifelse based on signs
    q_pos_y, r_pos_y = ifelse(y >= 0, (q1, r1), (q2, r2))
    q_neg_y, r_neg_y = ifelse(y >= 0, (q3, r3), (q4, r4))
    return ifelse(x >= 0, (q_pos_y, r_pos_y), (q_neg_y, r_neg_y))
end

function Base.divrem(
    @nospecialize(x::TracedRNumber{T}),
    @nospecialize(y::TracedRNumber{T}),
    ::typeof(RoundNearestTiesAway),
) where {T<:Integer}
    (q, r) = divrem(x, y)
    threshold = isodd(y)
    half_y = y ÷ 2
    # x >= 0, y >= 0
    q1, r1 = ifelse(r >= half_y + threshold, (q + true, r - y), (q, r))
    # x >= 0, y < 0
    q2, r2 = ifelse(r >= -half_y + threshold, (q - true, r + y), (q, r))
    # x < 0, y >= 0
    q3, r3 = ifelse(r <= -half_y - threshold, (q - true, r + y), (q, r))
    # x < 0, y < 0
    q4, r4 = ifelse(r <= half_y - threshold, (q + true, r - y), (q, r))
    # Combine with ifelse based on signs
    q_pos_y, r_pos_y = ifelse(y >= 0, (q1, r1), (q2, r2))
    q_neg_y, r_neg_y = ifelse(y >= 0, (q3, r3), (q4, r4))
    return ifelse(x >= 0, (q_pos_y, r_pos_y), (q_neg_y, r_neg_y))
end

function Base.divrem(
    @nospecialize(x::TracedRNumber{T}),
    @nospecialize(y::TracedRNumber{T}),
    ::typeof(RoundNearestTiesUp),
) where {T<:Integer}
    (q, r) = divrem(x, y)
    half_y = y ÷ 2
    # x >= 0, y >= 0
    q1, r1 = ifelse(r >= half_y + isodd(y), (q + true, r - y), (q, r))
    # x >= 0, y < 0
    q2, r2 = ifelse(r >= -half_y + true, (q - true, r + y), (q, r))
    # x < 0, y >= 0
    q3, r3 = ifelse(r <= -half_y - true, (q - true, r + y), (q, r))
    # x < 0, y < 0
    q4, r4 = ifelse(r <= half_y - isodd(y), (q + true, r - y), (q, r))
    # Combine with ifelse based on signs
    q_pos_y, r_pos_y = ifelse(y >= 0, (q1, r1), (q2, r2))
    q_neg_y, r_neg_y = ifelse(y >= 0, (q3, r3), (q4, r4))
    return ifelse(x >= 0, (q_pos_y, r_pos_y), (q_neg_y, r_neg_y))
end

function Base.divrem(
    @nospecialize(x::TracedRNumber{T}),
    @nospecialize(y::TracedRNumber{T}),
    ::typeof(RoundFromZero),
) where {T<:Integer}
    q_up, r_up = divrem(x, y, RoundUp)
    q_down, r_down = divrem(x, y, RoundDown)
    return ifelse(signbit(x) == signbit(y), (q_up, r_up), (q_down, r_down))
end

function Base.:/(
    @nospecialize(lhs::TracedRNumber{T}), @nospecialize(rhs::TracedRNumber{T})
) where {T<:Integer}
    return float(lhs) / float(rhs)
end

for (jlop, hloop, hlocomp) in (
    (:(Base.:(==)), :compare, "EQ"),
    (:(Base.:(!=)), :compare, "NE"),
    (:(Base.:(>=)), :compare, "GE"),
    (:(Base.:(>)), :compare, "GT"),
    (:(Base.:(<=)), :compare, "LE"),
    (:(Base.:(<)), :compare, "LT"),
    (:(Base.isless), :compare, "LT"),
)
    @eval begin
        function $(jlop)(
            @nospecialize(lhs::TracedRNumber{T}), @nospecialize(rhs::TracedRNumber{T})
        ) where {T}
            return @opcall compare(lhs, rhs; comparison_direction=$(hlocomp))
        end

        function $(jlop)(
            @nospecialize(lhs::TracedRNumber{T}), @nospecialize(rhs::Number)
        ) where {T}
            return $(jlop)(lhs, Reactant.promote_to(lhs, rhs))
        end

        function $(jlop)(
            @nospecialize(lhs::Number), @nospecialize(rhs::TracedRNumber{T})
        ) where {T}
            return $(jlop)(Reactant.promote_to(rhs, lhs), rhs)
        end

        function $(jlop)(
            @nospecialize(lhs::TracedRNumber{T1}), @nospecialize(rhs::TracedRNumber{T2})
        ) where {T1,T2}
            commonTy = TracedRNumber{Base.promote_type(T1, T2)}
            lhs = Reactant.promote_to(commonTy, lhs)
            rhs = Reactant.promote_to(commonTy, rhs)
            return $(jlop)(lhs, rhs)
        end
    end
end

function Base.ifelse(@nospecialize(pred::TracedRNumber{Bool}), x::Number, y::Number)
    T1 = unwrapped_eltype(x)
    T2 = unwrapped_eltype(y)
    if T1 != T2
        @warn "`ifelse` with different element-types in Reactant works by promoting the \
                element-type to the common type. This is semantically different from the \
                behavior of `ifelse` in Base. Use with caution" maxlog = 1
    end
    T = promote_type(T1, T2)
    return ifelse(
        pred,
        Reactant.promote_to(TracedRNumber{T}, x),
        Reactant.promote_to(TracedRNumber{T}, y),
    )
end

function Base.ifelse(
    @nospecialize(pred::TracedRNumber{Bool}),
    @nospecialize(x::TracedRNumber{T1}),
    @nospecialize(y::TracedRNumber{T2})
) where {T1,T2}
    @warn "`ifelse` with different element-types in Reactant works by promoting the \
            element-type to the common type. This is semantically different from the \
            behavior of `ifelse` in Base. Use with caution" maxlog = 1
    T = promote_type(T1, T2)
    return ifelse(
        pred,
        Reactant.promote_to(TracedRNumber{T}, x),
        Reactant.promote_to(TracedRNumber{T}, y),
    )
end

function Base.ifelse(
    @nospecialize(pred::TracedRNumber{Bool}),
    @nospecialize(x::TracedRNumber{T}),
    @nospecialize(y::TracedRNumber{T})
) where {T}
    return @opcall select(pred, x, y)
end

function Base.ifelse(
    @nospecialize(pred::TracedRNumber{Bool}),
    @nospecialize(x::Tuple),
    @nospecialize(y::Tuple)
)
    @assert length(x) == length(y)
    ntuple(Val(length(x))) do i
        Base.ifelse(pred, x[i], y[i])
    end
end

function Base.:*(
    x::Base.TwicePrecision{T}, y::Base.TwicePrecision{T}
) where {T<:TracedRNumber}
    zh, zl = Base.mul12(x.hi, y.hi)
    hi, lo = Base.canonicalize2(zh, (x.hi * y.lo + x.lo * y.hi) + zl)
    hi = ifelse(iszero(zh) | !isfinite(zh), zh, hi)
    lo = ifelse(iszero(zl) | !isfinite(zl), zl, lo)

    return Base.TwicePrecision{T}(hi, lo)
end

function Base.:+(
    x::Base.TwicePrecision{T}, y::Base.TwicePrecision{T}
) where {T<:TracedRNumber}
    r = x.hi + y.hi
    @trace s = if abs(x.hi) > abs(y.hi)
        begin
            (((x.hi - r) + y.hi) + y.lo) + x.lo
        end
    else
        begin
            (((y.hi - r) + x.hi) + x.lo) + y.lo
        end
    end
    return Base.TwicePrecision(Base.canonicalize2(r, s)...)
end

function Base.:*(x::TwicePrecision, v::TracedRNumber)
    @trace result = if v == 0
        TwicePrecision(x.hi * v, x.lo * v)
    else
        x * TwicePrecision(oftype(x.hi * v, v))
    end
    return result
end

for (T1, T2) in Iterators.product((Bool, Integer), (Bool, Integer))
    @eval begin
        function Base.:&(x::TracedRNumber{A}, y::TracedRNumber{B}) where {A<:$(T1),B<:$(T2)}
            C = promote_type(A, B)
            return @opcall and(
                Reactant.promote_to(TracedRNumber{C}, x),
                Reactant.promote_to(TracedRNumber{C}, y),
            )
        end
        function Base.:&(x::TracedRNumber{A}, y::B) where {A<:$(T1),B<:$(T2)}
            C = promote_type(A, B)
            return @opcall and(
                Reactant.promote_to(TracedRNumber{C}, x),
                Reactant.promote_to(TracedRNumber{C}, y),
            )
        end
        function Base.:&(x::A, y::TracedRNumber{B}) where {A<:$(T1),B<:$(T2)}
            C = promote_type(A, B)
            return @opcall and(
                Reactant.promote_to(TracedRNumber{C}, x),
                Reactant.promote_to(TracedRNumber{C}, y),
            )
        end
        function Base.:|(x::TracedRNumber{A}, y::TracedRNumber{B}) where {A<:$(T1),B<:$(T2)}
            C = promote_type(A, B)
            return @opcall or(
                Reactant.promote_to(TracedRNumber{C}, x),
                Reactant.promote_to(TracedRNumber{C}, y),
            )
        end
        function Base.:|(x::TracedRNumber{A}, y::B) where {A<:$(T1),B<:$(T2)}
            C = promote_type(A, B)
            return @opcall or(
                Reactant.promote_to(TracedRNumber{C}, x),
                Reactant.promote_to(TracedRNumber{C}, y),
            )
        end
        function Base.:|(x::A, y::TracedRNumber{B}) where {A<:$(T1),B<:$(T2)}
            C = promote_type(A, B)
            return @opcall or(
                Reactant.promote_to(TracedRNumber{C}, x),
                Reactant.promote_to(TracedRNumber{C}, y),
            )
        end
        function Base.xor(
            x::TracedRNumber{A}, y::TracedRNumber{B}
        ) where {A<:$(T1),B<:$(T2)}
            C = promote_type(A, B)
            return @opcall xor(
                Reactant.promote_to(TracedRNumber{C}, x),
                Reactant.promote_to(TracedRNumber{C}, y),
            )
        end
        function Base.xor(x::TracedRNumber{A}, y::B) where {A<:$(T1),B<:$(T2)}
            C = promote_type(A, B)
            return @opcall xor(
                Reactant.promote_to(TracedRNumber{C}, x),
                Reactant.promote_to(TracedRNumber{C}, y),
            )
        end
        function Base.xor(x::A, y::TracedRNumber{B}) where {A<:$(T1),B<:$(T2)}
            C = promote_type(A, B)
            return @opcall xor(
                Reactant.promote_to(TracedRNumber{C}, x),
                Reactant.promote_to(TracedRNumber{C}, y),
            )
        end
    end
end
Base.:!(x::TracedRNumber{<:Union{Bool,Integer}}) = @opcall not(x)

__shift_left(x, n) = @opcall shift_left(x, n)
__shift_right(x::TracedRNumber{<:Signed}, n) = @opcall shift_right_arithmetic(x, n)
__shift_right(x::TracedRNumber{<:Unsigned}, n) = @opcall shift_right_logical(x, n)
__shift_right_logical(x, n) = @opcall shift_right_logical(x, n)

# As in Base, a negative `n` shifts the other way, and an `n` of at least the number of bits
# shifts them all out. `n` is limited to that number first, so that it fits the type of `x`.
function __shift(
    shift, opposite, x::TracedRNumber{T}, n::TracedRNumber{S}
) where {T<:Integer,S<:Integer}
    T === Bool &&
        return __shift(shift, opposite, Reactant.promote_to(TracedRNumber{Int}, x), n)
    S === Bool &&
        return __shift(shift, opposite, x, Reactant.promote_to(TracedRNumber{Int}, n))
    nbits = S(8 * sizeof(T))
    count(n) = Reactant.promote_to(TracedRNumber{T}, n)
    S <: Unsigned && return shift(x, count(min(n, nbits)))
    n = clamp(n, -nbits, nbits)
    return ifelse(n < zero(S), opposite(x, count(-n)), shift(x, count(n)))
end

for (jlop, shift, opposite) in (
    (:<<, :__shift_left, :__shift_right),
    (:>>, :__shift_right, :__shift_left),
    (:>>>, :__shift_right_logical, :__shift_left),
)
    @eval begin
        function Base.$(jlop)(x::TracedRNumber{<:Integer}, n::TracedRNumber{<:Integer})
            return __shift($(shift), $(opposite), x, n)
        end
        function Base.$(jlop)(x::TracedRNumber{<:Integer}, n::Integer)
            return $(jlop)(x, Reactant.promote_to(TracedRNumber{typeof(n)}, n))
        end
        function Base.$(jlop)(x::Integer, n::TracedRNumber{<:Integer})
            return $(jlop)(Reactant.promote_to(TracedRNumber{typeof(x)}, x), n)
        end
    end
end

function Base.reinterpret(::Type{T}, x::TracedRNumber{S}) where {T,S}
    U = Reactant.reactant_primitive(T <: TracedRNumber ? unwrapped_eltype(T) : T)
    U === S && return x
    # XLA stores a `Bool` as one bit
    supported = U !== nothing && sizeof(U) == sizeof(S) && !(Bool in (U, S))
    supported || throw(ArgumentError("cannot reinterpret a traced `$S` as `$T`"))
    # XLA can't bitcast complex numbers, but it can bitcast a vector of the two parts
    if S <: Complex
        parts = Reactant.promote_to(TracedRArray{real(S),1}, [real(x), imag(x)])
        return TracedRNumber{U}((), __bitcast(TracedRArray{U,0}, parts, ()))
    elseif U <: Complex
        R = real(U)
        parts = TracedRArray{R,1}((), __bitcast(TracedRArray{R,1}, x, (2,)), (2,))
        return @allowscalar complex(parts[1], parts[2])
    end
    return @opcall bitcast_convert(U, x)
end

function __bitcast(::Type{A}, x, shape) where {A<:TracedRArray}
    type = Ops.mlir_type(A, shape)
    return MLIR.IR.result(
        MLIR.Dialects.stablehlo.bitcast_convert(get_mlir_data(x); result_0=type)
    )
end

function Base.literal_pow(
    ::Base.RefValue{typeof(^)}, x::TracedRNumber{T}, ::Base.RefValue{Val{P}}
) where {T,P}
    return Base.literal_pow(^, x, Val(P))
end

for (jlop, hloop) in (
    (:(Base.abs), :abs),
    (:(Base.:-), :negate),
    (:(Base.sin), :sine),
    (:(Base.sinh), :sinh),
    (:(Base.cos), :cosine),
    (:(Base.cosh), :cosh),
    (:(Base.tan), :tan),
    (:(Base.tanh), :tanh),
    (:(Base.FastMath.tanh_fast), :tanh),
    (:(Base.exp), :exponential),
    (:(Base.FastMath.exp_fast), :exponential),
    (:(Base.expm1), :exponential_minus_one),
    (:(Base.log), :log),
    (:(Base.log1p), :log_plus_one),
    (:(Base.sqrt), :sqrt),
    (:(Base.cbrt), :cbrt),
    (:(Base.acos), :acos),
    (:(Base.acosh), :acosh),
    (:(Base.asin), :asin),
    (:(Base.asinh), :asinh),
    (:(Base.atan), :atan),
    (:(Base.atanh), :atanh),
    (:(Base.sign), :sign),
    (:(Base.conj), :conj),
    (:(Base.real), :real),
    (:(Base.imag), :imag),
)
    @eval $(jlop)(@nospecialize(lhs::TracedRNumber)) = @opcall $(hloop)(lhs)
end

# `Base.abs2(::Number)` is `abs(x)^2`, which differs from `Base.abs2(::Complex)`
# in two ways: its derivative divides by `abs(x)`, so the gradient at zero is
# NaN, and `abs` is Inf for an infinite part with the other NaN, where Julia's
# `abs2` is NaN.
function Base.abs2(x::TracedRNumber{<:Complex})
    re, im = real(x), imag(x)
    return re * re + im * im
end

# Degree-based trigonometric wrappers for TracedRNumber
# These convert to radians internally so Reactant can lower to
# StableHLO-supported radian trigonometric operations.

Base.sind(x::TracedRNumber) = sin(deg2rad(x))
Base.cosd(x::TracedRNumber) = cos(deg2rad(x))
Base.tand(x::TracedRNumber) = tan(deg2rad(x))
Base.cscd(x::TracedRNumber) = 1 / sind(x)
Base.secd(x::TracedRNumber) = 1 / cosd(x)
Base.cotd(x::TracedRNumber) = 1 / tand(x)

Base.asind(x::TracedRNumber) = rad2deg(asin(x))
Base.acosd(x::TracedRNumber) = rad2deg(acos(x))
Base.atand(x::TracedRNumber) = rad2deg(atan(x))

Base.atan(y::TracedRNumber, x::TracedRNumber) = @opcall atan2(y, x)
Base.atand(y::TracedRNumber, x::TracedRNumber) = rad2deg(atan(y, x))

Base.angle(z::TracedRNumber{<:Complex}) = atan(imag(z), real(z))
Base.angle(x::TracedRNumber{<:Real}) = atan(zero(x), x)

Base.hypot(x::TracedRNumber{T}, y::TracedRNumber{T}) where {T} = @opcall hypot(x, y)
Base.hypot(x::TracedRNumber{T}, y) where {T} = Base.hypot(x, Reactant.promote_to(x, y))
function Base.hypot(x::TracedRNumber{T}, y::Number) where {T}
    return Base.hypot(x, Reactant.promote_to(x, y))
end
Base.hypot(x, y::TracedRNumber{T}) where {T} = Base.hypot(Reactant.promote_to(y, x), y)
function Base.hypot(x::Number, y::TracedRNumber{T}) where {T}
    return Base.hypot(Reactant.promote_to(y, x), y)
end

function Base.hypot(x::TracedRNumber{T1}, y::TracedRNumber{T2}) where {T1,T2}
    commonTy = TracedRNumber{Base.promote_type(T1, T2)}
    return Base.hypot(Reactant.promote_to(commonTy, x), Reactant.promote_to(commonTy, y))
end

Base.hypot(::Missing, ::TracedRNumber) = missing
Base.hypot(::TracedRNumber, ::Missing) = missing

Base.acscd(x::TracedRNumber) = rad2deg(asin(1 / x))
Base.asecd(x::TracedRNumber) = rad2deg(acos(1 / x))
Base.acotd(x::TracedRNumber) = rad2deg(atan(1 / x))

for (jlop, hloop) in (
    (:(Base.sin), :sine),
    (:(Base.sinh), :sinh),
    (:(Base.cos), :cosine),
    (:(Base.cosh), :cosh),
    (:(Base.tan), :tan),
    (:(Base.tanh), :tanh),
    (:(Base.FastMath.tanh_fast), :tanh),
    (:(Base.exp), :exponential),
    (:(Base.FastMath.exp_fast), :exponential),
    (:(Base.expm1), :exponential_minus_one),
    (:(Base.log), :log),
    (:(Base.log1p), :log_plus_one),
    (:(Base.sqrt), :sqrt),
    (:(Base.acos), :acos),
    (:(Base.acosh), :acosh),
    (:(Base.asin), :asin),
    (:(Base.asinh), :asinh),
    (:(Base.atan), :atan),
    (:(Base.atanh), :atanh),
)
    @eval $(jlop)(@nospecialize(lhs::TracedRNumber{<:Integer})) =
        @opcall $(hloop)(float(lhs))
end

for (jlop, hloop) in
    ((:(Base.sinpi), :sine), (:(Base.cospi), :cosine), (:(Base.tanpi), :tan))
    @eval $(jlop)(@nospecialize(lhs::TracedRNumber{T})) where {T} =
        @opcall $(hloop)(T(π) * lhs)
end

function Base.sincospi(x::TracedRNumber{T}) where {T}
    return @opcall(sine(T(π) * x)), @opcall(cosine(T(π) * x))
end

function Base.cispi(x::TracedRNumber)
    s, c = sincospi(x)
    return complex(c, s)
end

function Base.cis(x::TracedRNumber)
    s, c = sincos(x)
    return complex(c, s)
end

function Base.sinc(x::TracedRNumber)
    r = ifelse(iszero(x), one(x), sinpi(x) / (pi * x))
    return ifelse(isinf(x), zero(x), r)
end

function Base.sinc(x::TracedRNumber{<:Complex{T}}) where {T}
    r1 = ifelse(
        abs(x) < Base.Math._sinc_threshold(T),
        evalpoly(x^2, (T(1), -T(pi)^2 / 6, T(pi)^4 / 120)),
        sinpi(x) / (pi * x),
    )
    return ifelse(isinf(real(x)), zero(x), r1)
end

@noinline Base.Math.log10(x::TracedRNumber) = Base.Math._log(x, Val(10), :log10)
@noinline Base.Math.log2(x::TracedRNumber) = Base.Math._log(x, Val(2), :log2)
Base.Math._log(x::TracedRNumber, base, ::Symbol) = log(x) / log(Reactant._unwrap_val(base))

Base.isreal(x::TracedRNumber) = iszero(imag(x))
Base.isreal(::TracedRNumber{<:Real}) = true

Base.isinteger(x::TracedRNumber{<:Integer}) = true
Base.isinteger(x::TracedRNumber{<:AbstractFloat}) = x - trunc(x) == zero(x)

Base.isodd(x::TracedRNumber) = isodd(real(x))
function Base.isodd(x::TracedRNumber{<:Real})
    return (
        isinteger(x) &
        !iszero(
            rem(
                Reactant.promote_to(TracedRNumber{Int}, x),
                Reactant.promote_to(TracedRNumber{Int}, 2),
            ),
        )
    )
end

Base.iseven(x::TracedRNumber) = iseven(real(x))
function Base.iseven(x::TracedRNumber{<:Real})
    return (
        isinteger(x) & iszero(
            rem(
                Reactant.promote_to(TracedRNumber{Int}, x),
                Reactant.promote_to(TracedRNumber{Int}, 2),
            ),
        )
    )
end

for (minT, maxT) in Iterators.product((Number, TracedRNumber), (Number, TracedRNumber))
    @eval function Base.clamp(x::TracedRNumber, min::$(minT), max::$(maxT))
        T = promote_type(unwrapped_eltype(x), unwrapped_eltype(min), unwrapped_eltype(max))
        return @opcall clamp(
            Reactant.promote_to(TracedRNumber{T}, min),
            Reactant.promote_to(TracedRNumber{T}, x),
            Reactant.promote_to(TracedRNumber{T}, max),
        )
    end
end

function Base.float(x::TracedRNumber{T}) where {T}
    return Reactant.promote_to(TracedRNumber{float(T)}, x)
end

using Reactant: ReactantFloat, ReactantInt

function Base.fma(
    x::TracedRNumber{T}, y::TracedRNumber{T}, z::TracedRNumber{T}
) where {T<:ReactantFloat}
    return @opcall fma(x, y, z)
end
function Base.fma(
    x::TracedRNumber{T}, y::TracedRNumber{T}, z::TracedRNumber{T}
) where {T<:Union{Bool,ReactantInt}}
    return x * y + z
end

Base.round(A::TracedRNumber{<:ReactantFloat}) = @opcall round_nearest_even(A)
Base.round(A::TracedRNumber{<:ReactantInt}) = A
function Base.round(A::TracedRNumber{<:ReactantFloat}, ::typeof(RoundNearest))
    return @opcall round_nearest_even(A)
end
function Base.round(A::TracedRNumber{<:ReactantFloat}, ::typeof(RoundNearestTiesAway))
    return @opcall round_nearest_afz(A)
end
Base.round(A::TracedRNumber{<:ReactantFloat}, ::typeof(RoundUp)) = ceil(A)
Base.round(A::TracedRNumber{<:ReactantFloat}, ::typeof(RoundDown)) = floor(A)
function Base.round(A::TracedRNumber{<:ReactantFloat}, ::typeof(RoundToZero))
    A_truncated = @opcall convert(TracedRNumber{Int}, A)
    return copysign(
        @opcall(convert(TracedRNumber{Reactant.unwrapped_eltype(A)}, A_truncated)), A
    )
end

Base.floor(A::TracedRNumber{<:ReactantFloat}) = @opcall floor(A)
Base.floor(A::TracedRNumber{<:ReactantInt}) = A
Base.ceil(A::TracedRNumber{<:ReactantFloat}) = @opcall ceil(A)
Base.ceil(A::TracedRNumber{<:ReactantInt}) = A

function Base.unsafe_trunc(
    T::Type{<:Reactant.ReactantInt}, x::TracedRNumber{<:Reactant.ReactantFloat}
)
    return @opcall convert(TracedRNumber{T}, x)
end

for Ti in (Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32, UInt64, UInt128)
    for Tf in (Float16, Float32, Float64)
        if Ti <: Unsigned || sizeof(Ti) < sizeof(Tf)
            # Here `Tf(typemin(Ti))-1` is exact, so we can compare the lower-bound
            # directly. `Tf(typemax(Ti))+1` is either always exactly representable, or
            # rounded to `Inf` (e.g. when `Ti==UInt128 && Tf==Float32`).
            @eval begin
                function Base.trunc(::Type{$Ti}, x::TracedRNumber{$Tf})
                    # TODO(#2236) throw error within traced
                    # if $(Tf(typemin(Ti))-one(Tf)) < x < $(Tf(typemax(Ti))+one(Tf))
                    return Base.unsafe_trunc($Ti, x)
                    # else
                    #     throw(Base.InexactError(:trunc, $Ti, x))
                    # end
                end
            end
        else
            # Here `eps(Tf(typemin(Ti))) > 1`, so the only value which can be truncated to
            # `Tf(typemin(Ti)` is itself. Similarly, `Tf(typemax(Ti))` is inexact and will
            # be rounded up. This assumes that `Tf(typemin(Ti)) > -Inf`, which is true for
            # these types, but not for `Float16` or larger integer types.
            @eval begin
                function Base.trunc(::Type{$Ti}, x::TracedRNumber{$Tf})
                    # TODO(#2236) throw error within traced
                    # if $(Tf(typemin(Ti))) <= x < $(Tf(typemax(Ti)))
                    return Base.unsafe_trunc($Ti, x)
                    # else
                    #     throw(Base.InexactError(:trunc, $Ti, x))
                    # end
                end
            end
        end
    end
end

# matches convert methods
# also determines floor, ceil, round
Base.trunc(::Type{Signed}, x::TracedRNumber{<:Base.IEEEFloat}) = Base.trunc(Int, x)
Base.trunc(::Type{Unsigned}, x::TracedRNumber{<:Base.IEEEFloat}) = Base.trunc(UInt, x)
Base.trunc(::Type{Integer}, x::TracedRNumber{<:Base.IEEEFloat}) = Base.trunc(Int, x)

function (::Type{T})(x::TwicePrecision) where {T<:Reactant.TracedRNumber}
    return (T(x.hi) + T(x.lo))::T
end

function (::Type{T})(x::TwicePrecision) where {T<:Reactant.ConcreteRNumber}
    return Reactant.ConcreteRNumber(T(x.hi) + T(x.lo))::T
end

function Base.round(::Type{T}, x::TracedRNumber{<:AbstractFloat}) where {T<:Integer}
    return trunc(T, round(x))
end
function Base.floor(::Type{T}, x::TracedRNumber{<:AbstractFloat}) where {T<:Integer}
    return trunc(T, floor(x))
end
function Base.ceil(::Type{T}, x::TracedRNumber{<:AbstractFloat}) where {T<:Integer}
    return trunc(T, ceil(x))
end
function Base.ceil(::Type{T}, x::TracedRNumber{<:AbstractFloat}) where {T<:AbstractFloat}
    return @opcall convert(TracedRNumber{T}, ceil(x))
end
function Base.ceil(::Type{T}, x::TracedRNumber{<:Integer}) where {T<:Real}
    return @opcall convert(TracedRNumber{T}, x)
end

# Concatenation. Numbers in Julia are handled in a much less generic fashion than arrays
Base.vcat(x::TracedRNumber...) = Base.typed_vcat(Base.promote_eltypeof(x...), x...)
function Base.typed_vcat(::Type{T}, x::TracedRNumber...) where {T}
    return Base.typed_vcat(T, map(Base.Fix2(Reactant.broadcast_to_size, (1,)), x)...)
end

Base.hcat(x::TracedRNumber...) = Base.typed_hcat(Base.promote_eltypeof(x...), x...)
function Base.typed_hcat(::Type{T}, x::TracedRNumber...) where {T}
    return Base.typed_hcat(T, map(Base.Fix2(Reactant.broadcast_to_size, (1, 1)), x)...)
end

function Base.hvcat(rows::Tuple{Vararg{Int}}, xs::TracedRNumber...)
    return Base.typed_hvcat(Base.promote_eltypeof(xs...), rows, xs...)
end
function Base.typed_hvcat(
    ::Type{T}, rows::Tuple{Vararg{Int}}, xs::TracedRNumber...
) where {T}
    xs = map(Base.Fix2(Reactant.broadcast_to_size, (1, 1)), xs)
    return Base.typed_hvcat(T, rows, xs...)
end

function Base.hvncat(dims::Tuple{Vararg{Int}}, row_first::Bool, xs::TracedRNumber...)
    return Base.typed_hvncat(Base.promote_eltypeof(xs...), dims, row_first, xs...)
end
function Base.typed_hvncat(
    ::Type{T}, dims::Tuple{Vararg{Int}}, row_first::Bool, xs::TracedRNumber...
) where {T}
    xs = map(Base.Fix2(Reactant.broadcast_to_size, (1, 1)), xs)
    return Base.typed_hvncat(T, dims, row_first, xs...)
end

for (Ti, Tf) in ((Int16, Float16), (Int32, Float32), (Int64, Float64))
    @eval begin
        Base.signbit(x::TracedRNumber{$(Ti)}) = x < 0
        Base.signbit(x::TracedRNumber{$(Tf)}) = signbit(@opcall(bitcast_convert($(Ti), x)))
    end
end
Base.signbit(::TracedRNumber{<:Unsigned}) = Reactant.promote_to(TracedRNumber{Bool}, false)

function Base.copysign(x::TracedRNumber, y::TracedRNumber)
    return ifelse(signbit(y), -one(x), one(x)) * abs(x)
end
function Base.copysign(x::TracedRNumber{T}, y::S) where {T,S<:Number}
    return copysign(x, Reactant.promote_to(TracedRNumber{S}, y))
end
function Base.copysign(x::S, y::TracedRNumber{T}) where {S<:Number,T}
    return copysign(Reactant.promote_to(TracedRNumber{S}, x), y)
end

function Base.zeros(::Type{<:TracedRNumber{T}}, dims::Dims{N}) where {T,N}
    return @opcall fill(zero(T), dims)
end
function Base.zeros(::Type{<:TracedRNumber{T}}, ::Tuple{}) where {T}
    return @opcall fill(zero(T), ())
end

function Base.ones(::Type{<:TracedRNumber{T}}, dims::Dims{N}) where {T,N}
    return @opcall fill(one(T), dims)
end
function Base.ones(::Type{<:TracedRNumber{T}}, ::Tuple{}) where {T}
    return @opcall fill(one(T), ())
end

function Base.fill(v::TracedRNumber{T}, dims::Dims{N}) where {T,N}
    return @opcall fill(v, dims)
end
function Base.fill(v::TracedRNumber{T}, ::Tuple{}) where {T}
    return @opcall fill(v, ())
end

# TODO(#2236): actually perform bounds checking
function Base.checkindex(::Type{Bool}, _inds, ::TracedRNumber)
    @warn "Currently we don't perform bounds checking for TracedRNumber. This will be \
           fixed in a future version of Reactant." maxlog = 1
    return true
end

function Base.checkindex(::Type{Bool}, ::AbstractUnitRange, ::TracedRNumber)
    @warn "Currently we don't perform bounds checking for TracedRNumber. This will be \
           fixed in a future version of Reactant." maxlog = 1
    return true
end

# rem2pi: fallback to rem for now.
# TODO(#2259): we should replace with the more numerically stable version.
# https://github.com/JuliaLang/julia/blob/4d04bb6b3b1b879f4dbb918d194c5c939a1e7f3c/base/special/rem2pi.jl#L133
Base.rem2pi(x::TracedRNumber, r::Base.RoundingMode) = rem(x, typeof(x)(2π), r)

function Base.rem2pi(
    x::T, r::Base.RoundingMode
) where {T<:TracedRNumber{<:Union{Float16,Float32}}}
    return T(rem2pi(TracedRNumber{Float64}(x), r))
end
Base.rem2pi(x::TracedRNumber{<:Integer}, r::Base.RoundingMode) = rem2pi(float(x), r)

@static if isdefined(Base, :unchecked_oneto)
    function Base.unchecked_oneto(x::TracedRNumber{<:Integer})
        return Reactant.TracedUnitRange(one(x), x)
    end
end

Base.unsigned(x::TracedRNumber{T}) where {T<:Reactant.ReactantUInt} = x
function Base.unsigned(x::TracedRNumber{T}) where {T<:Reactant.ReactantSInt}
    return convert(TracedRNumber{unsigned(T)}, x)
end

function Base.signed(x::TracedRNumber{T}) where {T<:Reactant.ReactantUInt}
    return convert(TracedRNumber{signed(T)}, x)
end
Base.signed(x::TracedRNumber{T}) where {T<:Reactant.ReactantSInt} = x

Base.uabs(x::TracedRNumber{<:Integer}) = abs(x)
Base.uabs(x::TracedRNumber{<:Reactant.ReactantSInt}) = unsigned(abs(x))

function Base.divgcd(
    x::TracedRNumber{TX}, y::TracedRNumber{TY}
) where {TX<:Integer,TY<:Integer}
    g = gcd(Base.uabs(x), Base.uabs(y))
    return div(x, g), div(y, g)
end

# See https://github.com/EnzymeAD/Reactant.jl/issues/2476 for why this is
# implemented this way.
function Base.gcd(a::TracedRNumber{T}, b::TracedRNumber{T}) where {T<:Integer}
    a_tmp = copy(a)
    b_tmp = copy(b)
    @trace while b_tmp != 0
        t = b_tmp
        b_tmp = rem(a_tmp, b_tmp)
        a_tmp = t
    end
    return abs(a_tmp)
end

end # module TracedRNumberOverrides
