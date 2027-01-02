struct BatchedEigen{T,V,S<:AbstractArray,U<:AbstractArray} <: BatchedFactorization{T}
    values::U
    vectors::S

    function BatchedEigen{T,V,S,U}(values::U, vectors::S) where {T,V,S,U}
        @assert ndims(values) == ndims(vectors) - 1
        return new{T,V,S,U}(values, vectors)
    end
end

function BatchedEigen(values::U, vectors::S) where {S,U}
    return BatchedEigen{eltype(vectors),eltype(values),S,U}(values, vectors)
end

Base.size(F::BatchedEigen) = size(F.vectors)
Base.size(F::BatchedEigen, i::Integer) = size(F.vectors, i)
Base.ndims(F::BatchedEigen) = ndims(F.vectors)

Base.iterate(F::BatchedEigen) = (F.values, Val(:vectors))
Base.iterate(F::BatchedEigen, ::Val{:vectors}) = (F.vectors, Val(:done))
Base.iterate(::BatchedEigen, ::Val{:done}) = nothing

LinearAlgebra.eigvals(F::BatchedEigen) = F.values
LinearAlgebra.eigvecs(F::BatchedEigen) = F.vectors

# `&` instead of `&&`, because the operands are traced
function LinearAlgebra.isposdef(F::BatchedEigen)
    return all(λ -> isreal(λ) & (real(λ) > 0), F.values)
end

# inv(A) = V * inv(D) * inv(V)
function Base.inv(F::BatchedEigen)
    V = F.vectors
    VDinv = V ./ reshape(F.values, 1, size(F.values)...)

    # the eigenvalues are only real if the matrix is Hermitian, so `V` is unitary
    unwrapped_eltype(F.values) <: Real && return VDinv * V'

    # solve X * V = VDinv as V' * X' = VDinv', over the batch dimensions
    perm = (2, 1, 3:ndims(V)...)
    lu_Vt = overloaded_lu(@opcall(conj(permutedims(V, perm))), RowMaximum())
    Xt = lu_Vt \ @opcall(conj(permutedims(VDinv, perm)))
    return @opcall conj(permutedims(Xt, perm))
end

function overloaded_eigen(
    A::Union{
        Symmetric{<:TracedRNumber{<:Real}},
        Hermitian{<:TracedRNumber{<:Real}},
        Hermitian{<:TracedRNumber{<:Complex}},
    },
)
    data = Reactant.promote_to(TracedRArray, parent(A))
    values, _, vectors, _ = @opcall eig(data; hermitian=true, uplo=A.uplo)
    return BatchedEigen(values, vectors)
end

function overloaded_eigen(A::AbstractArray)
    return overloaded_eigen(Reactant.promote_to(TracedRArray, A))
end

# Unlike `LinearAlgebra.eigen`, the results are always complex, because whether all of the
# eigenvalues are real is not known while tracing.
function overloaded_eigen(A::TracedRArray{T,N}) where {T,N}
    # Batching here is in the last dimensions. `Ops.eig` expects the last dimensions
    permdims = vcat(collect(Int64, 3:N), 1, 2)
    values, _, vectors, _ = @opcall eig(@opcall(transpose(A, permdims)))

    # Permute back to the original dimensions
    values = @opcall transpose(values, vcat(N - 1, collect(Int64, 1:(N - 2))))
    vectors = @opcall transpose(vectors, invperm(permdims))

    # `Ops.eig` returns them in no particular order. Sort by (real, imag) as LinearAlgebra
    _, _, perm = @opcall sort(
        @opcall(real(values)),
        @opcall(imag(values)),
        @opcall(constant(collect(LinearIndices(size(values)))));
        comparator=(ra, rb, ia, ib, _, _) -> (ra < rb) | ((ra == rb) & (ia < ib)),
        dimension=1,
    )

    # With the batch dimensions flattened, column `i` of `vectors` belongs to `values[i]`
    columns = @opcall reshape(vectors, size(vectors, 1), length(values))
    columns = columns[:, @opcall(reshape(perm, length(perm)))]
    vectors = @opcall reshape(columns, size(vectors)...)

    return BatchedEigen(values[perm], vectors)
end

# the eigenvectors are not computed if they are unused
overloaded_eigvals(A::AbstractArray) = overloaded_eigen(A).values
# the eigenvalues are the diagonal
function overloaded_eigvals(A::Union{Diagonal,Bidiagonal,LinearAlgebra.AbstractTriangular})
    return LinearAlgebra.eigvals(A)
end
