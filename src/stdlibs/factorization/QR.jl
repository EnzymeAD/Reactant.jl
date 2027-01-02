# Unlike `LinearAlgebra.qr`, `Q` is the thin factor and not a square `AbstractQ`.
struct BatchedQR{T,M<:AbstractArray} <: BatchedFactorization{T}
    Q::M
    R::M
end

function BatchedQR(Q::M, R::M) where {M}
    @assert size(Q, 2) == size(R, 1)
    @assert size(Q)[3:end] == size(R)[3:end]
    return BatchedQR{eltype(Q),M}(Q, R)
end

Base.size(qr::BatchedQR) = (size(qr.Q, 1), size(qr.R, 2), size(qr.Q)[3:end]...)
Base.size(qr::BatchedQR, i::Integer) = i == 2 ? size(qr.R, 2) : size(qr.Q, i)
Base.ndims(qr::BatchedQR) = ndims(qr.Q)

Base.iterate(F::BatchedQR) = (F.Q, Val(:R))
Base.iterate(F::BatchedQR, ::Val{:R}) = (F.R, Val(:done))
Base.iterate(::BatchedQR, ::Val{:done}) = nothing

function overloaded_qr(A::AbstractArray, args...; kwargs...)
    return overloaded_qr(Reactant.promote_to(TracedRArray, A), args...; kwargs...)
end

function overloaded_qr(A::AnyTracedRArray{T,N}, ::NoPivot) where {T,N}
    # Batching here is in the last dimensions. `Ops.qr` expects the last dimensions
    permdims = vcat(collect(Int64, 3:N), 1, 2)
    A = @opcall transpose(materialize_traced_array(A), permdims)

    Q, R, _ = @opcall qr(A)

    # Permute back to the original dimensions
    Q = @opcall transpose(Q, invperm(permdims))
    R = @opcall transpose(R, invperm(permdims))

    return BatchedQR(Q, R)
end

# For wide matrices this is the basic solution, whose trailing entries are zero
function _qr_solve_core(Q::AbstractMatrix, R::AbstractMatrix, B::AbstractMatrix)
    m, k = size(Q)
    return UpperTriangular(R[:, 1:k]) \ (Q' * LinearAlgebra._cut_B(B, 1:m))
end

function LinearAlgebra.ldiv!(
    qr::BatchedQR{T,<:AbstractArray{T,N}}, B::AbstractArray{T,M}
) where {T,N,M}
    @assert N == M + 1
    ldiv!(qr, reshape(B, size(B, 1), 1, size(B)[2:end]...))
    return B
end

function LinearAlgebra.ldiv!(
    qr::BatchedQR{T,<:AbstractArray{T,2}}, B::AbstractArray{T,2}
) where {T}
    k = size(qr.Q, 2)
    B[1:k, :] .= _qr_solve_core(qr.Q, qr.R, B)
    B[(k + 1):end, :] .= zero(T)
    return B
end

function LinearAlgebra.ldiv!(
    qr::BatchedQR{T,<:AbstractArray{T,N}}, B::AbstractArray{T,N}
) where {T,N}
    batch_shape = size(qr.Q)[3:end]
    @assert batch_shape == size(B)[3:end]

    k = size(qr.Q, 2)
    permutation = vcat(collect(Int64, 3:N), 1, 2)

    Q = @opcall transpose(materialize_traced_array(qr.Q), permutation)
    R = @opcall transpose(materialize_traced_array(qr.R), permutation)
    B_permuted = @opcall transpose(materialize_traced_array(B), permutation)

    res = @opcall transpose(
        only(
            @opcall(batch(_qr_solve_core, [Q, R, B_permuted], collect(Int64, batch_shape)))
        ),
        invperm(permutation),
    )
    colons = ntuple(Returns(Colon()), N - 1)
    B[1:k, colons...] .= res
    B[(k + 1):end, colons...] .= zero(T)
    return B
end
