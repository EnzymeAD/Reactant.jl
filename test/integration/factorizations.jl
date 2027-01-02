using LinearAlgebra, Reactant, Test

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"

solve_with_fact(f::F, A, b) where {F} = f(A) \ b
function solve_with_fact_batched(
    f::F, A::AbstractArray{T,N}, B::AbstractArray{T,N}
) where {F,T,N}
    A2 = reshape(A, size(A, 1), size(A, 2), prod(size(A)[3:end]))
    B2 = reshape(B, size(B, 1), size(B, 2), prod(size(B)[3:end]))
    @assert size(A2, 3) == size(B2, 3)
    return reshape(
        stack(f(view(A2, :, :, i)) \ view(B2, :, :, i) for i in axes(A2, 3)),
        size(A2, 1),
        size(B2, 2),
        size(A)[3:end]...,
    )
end
function solve_with_fact_batched(
    f::F, A::AbstractArray{T,N}, b::AbstractArray{T,M}
) where {F,T,N,M}
    @assert N == M + 1
    B = reshape(b, size(b, 1), 1, size(b)[2:end]...)
    return dropdims(solve_with_fact_batched(f, A, B); dims=2)
end

solve_with_lu(A, b) = solve_with_fact(lu, A, b)
solve_with_lu_batched(A, b) = solve_with_fact_batched(lu, A, b)

@testset "LU Factorization" begin
    @testset "Un-batched" begin
        @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
            (T == ComplexF64 || T == Float64) && RunningOnTPU && continue

            A = rand(T, 4, 4)
            A_ra = Reactant.to_rarray(A)

            b = rand(T, 4)
            b_ra = Reactant.to_rarray(b)

            B = rand(T, 4, 3)
            B_ra = Reactant.to_rarray(B)

            @test @jit(solve_with_lu(A_ra, b_ra)) ≈ solve_with_lu(A, b) atol = 1e-4 rtol =
                1e-2
            @test @jit(solve_with_lu(A_ra, B_ra)) ≈ solve_with_lu(A, B) atol = 1e-4 rtol =
                1e-2
        end
    end

    @testset "Batched" begin
        @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
            (T == ComplexF64 || T == Float64) && RunningOnTPU && continue

            A = rand(T, 4, 4, 3, 2)
            A_ra = Reactant.to_rarray(A)

            b = rand(T, 4, 3, 2)
            b_ra = Reactant.to_rarray(b)

            B = rand(T, 4, 5, 3, 2)
            B_ra = Reactant.to_rarray(B)

            @test @jit(solve_with_lu(A_ra, b_ra)) ≈ solve_with_lu_batched(A, b) atol = 1e-4 rtol =
                1e-2
            @test @jit(solve_with_lu(A_ra, B_ra)) ≈ solve_with_lu_batched(A, B) atol = 1e-4 rtol =
                1e-2
        end
    end

    @testset "transpose! and adjoint!" begin
        A = Reactant.TestUtils.construct_test_array(Complex{Float32}, 7, 13)
        B = similar(A')::Matrix
        A_ra = Reactant.to_rarray(A)

        B_ra = Reactant.to_rarray(B)
        @test Array(@jit(transpose!(B_ra, A_ra))) ≈ transpose(A)

        B_ra = Reactant.to_rarray(B)
        @test Array(@jit(adjoint!(B_ra, A_ra))) ≈ adjoint(A)
    end

    @testset "Input Permutation" begin
        A = rand(Float32, 10, 10, 32)
        B = rand(Float32, 10, 32)
        A_ra = Reactant.to_rarray(A)
        B_ra = Reactant.to_rarray(B)

        @test @jit(solve_with_lu(A_ra, B_ra)) ≈ solve_with_lu_batched(A, B) atol = 1e-4 rtol =
            1e-2
    end

    @testset "issuccess" begin
        for T in (Float32, Float64)
            T == Float64 && RunningOnTPU && continue
            A_ok = T[2 1; 1 3]
            A_sing = T[1 2; 2 4]
            fn = A -> issuccess(lu(A; check=false))
            @test Bool(@jit(fn(Reactant.to_rarray(A_ok))))
            @test !Bool(@jit(fn(Reactant.to_rarray(A_sing))))

            A_batch_ok = cat(A_ok, A_ok; dims=3)
            A_batch_mix = cat(A_ok, A_sing; dims=3)
            @test Bool(@jit(fn(Reactant.to_rarray(A_batch_ok))))
            @test !Bool(@jit(fn(Reactant.to_rarray(A_batch_mix))))
        end
    end
end

solve_with_cholesky(A, b) = solve_with_fact(cholesky, A, b)
solve_with_cholesky_batched(A, b) = solve_with_fact_batched(cholesky, A, b)

function random_matrix_with_cond(
    ::Type{T}, rows::Int, cols::Int, cond_number::Float64
) where {T}
    # Generate random orthogonal matrices U and V
    U = (
        LinearAlgebra.qr(randn(rows, rows)).Q *
        Diagonal(sign.(diag(LinearAlgebra.qr(randn(rows, rows)).R)))
    )
    V = (
        LinearAlgebra.qr(randn(cols, cols)).Q *
        Diagonal(sign.(diag(LinearAlgebra.qr(randn(cols, cols)).R)))
    )

    min_dim = min(rows, cols)
    singular_values = exp.(range(log(1.0), log(1.0 / cond_number); length=min_dim))

    S = zeros(Float64, rows, cols)
    @inbounds for i in 1:min_dim
        S[i, i] = singular_values[i]
    end

    return T.(U * S * V')
end

@testset "Cholesky Factorization" begin
    @testset "Un-batched" begin
        @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
            (T == ComplexF64 || T == Float64) && RunningOnTPU && continue

            A = random_matrix_with_cond(T, 4, 4, 1.001) # avoid ill conditioned
            A = A * A'
            A_ra = Reactant.to_rarray(A)

            b = rand(T, 4)
            b_ra = Reactant.to_rarray(b)

            B = rand(T, 4, 3)
            B_ra = Reactant.to_rarray(B)

            @test @jit(solve_with_cholesky(A_ra, b_ra)) ≈ solve_with_cholesky(A, b) atol =
                1e-4 rtol = 1e-2
            @test @jit(solve_with_cholesky(A_ra, B_ra)) ≈ solve_with_cholesky(A, B) atol =
                1e-4 rtol = 1e-2
        end
    end

    @testset "Batched" begin
        @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
            (T == ComplexF64 || T == Float64) && RunningOnTPU && continue

            A = stack(random_matrix_with_cond(T, 4, 4, 1.001) for _ in 1:6)
            A = reshape(stack((r * r' for r in eachslice(A; dims=3))), 4, 4, 3, 2)
            A_ra = Reactant.to_rarray(A)

            b = rand(T, 4, 3, 2)
            b_ra = Reactant.to_rarray(b)

            B = rand(T, 4, 5, 3, 2)
            B_ra = Reactant.to_rarray(B)

            @test @jit(solve_with_cholesky(A_ra, b_ra)) ≈ solve_with_cholesky_batched(A, b) atol =
                1e-4 rtol = 1e-2
            @test @jit(solve_with_cholesky(A_ra, B_ra)) ≈ solve_with_cholesky_batched(A, B) atol =
                1e-4 rtol = 1e-2
        end
    end
end

@testset "General Eigendecomposition" begin
    @testset "$T" for T in (Float32, Float64, ComplexF32, ComplexF64)
        RunningOnTPU && continue

        # not symmetric, with both real and complex eigenvalues if `T` is real
        A = Reactant.TestUtils.construct_test_array(T, 5, 5)
        A = A - 2 * transpose(A) + Diagonal(T.(1:5))
        A_ra = Reactant.to_rarray(A)

        values, vectors = @jit eigen(A_ra)
        values, vectors = Array(values), Array(vectors)
        @test eltype(values) == eltype(vectors) == complex(T)
        @test values ≈ eigvals(A) atol = 1e-4 rtol = 1e-2
        @test A * vectors ≈ vectors * Diagonal(values) atol = 1e-4 rtol = 1e-2
        @test all(≈(1), sqrt.(sum(abs2, vectors; dims=1)))

        @test @jit(eigvals(A_ra)) ≈ values atol = 1e-4 rtol = 1e-2
        @test @jit(eigvals(A_ra')) ≈ eigvals(A') atol = 1e-4 rtol = 1e-2

        f = x -> isposdef(eigen(x))
        @test !Bool(@jit(f(A_ra))) # has complex eigenvalues
        @test Bool(@jit(f(Reactant.to_rarray(Matrix(Diagonal(T.(1:5)))))))

        g = x -> inv(eigen(x))
        @test @jit(g(A_ra)) ≈ inv(A) atol = 1e-4 rtol = 1e-2
    end

    @testset "Batched: $T" for T in (Float32, Float64, ComplexF32, ComplexF64)
        RunningOnTPU && continue

        M = Reactant.TestUtils.construct_test_array(T, 5, 5)
        M = M - 2 * transpose(M) + Diagonal(T.(1:5))
        A = stack(i -> i .* M, reshape(1:6, 3, 2))
        A_ra = Reactant.to_rarray(A)

        values, vectors = @jit eigen(A_ra)
        values, vectors = Array(values), Array(vectors)
        values_only = Array(@jit(eigvals(A_ra)))
        f = x -> inv(eigen(x))
        A_inv = Array(@jit(f(A_ra)))

        @testset for i in CartesianIndices((3, 2))
            λ, V = values[:, i], vectors[:, :, i]
            @test λ ≈ eigvals(A[:, :, i]) atol = 1e-4 rtol = 1e-2
            @test A[:, :, i] * V ≈ V * Diagonal(λ) atol = 1e-4 rtol = 1e-2
            @test values_only[:, i] ≈ λ atol = 1e-4 rtol = 1e-2
            @test A_inv[:, :, i] ≈ inv(A[:, :, i]) atol = 1e-4 rtol = 1e-2
        end
    end

    @testset "$wrapper keeps the eigenvalues on the diagonal" for wrapper in (
        Diagonal, UpperTriangular, LowerTriangular
    )
        A = Reactant.TestUtils.construct_test_array(Float32, 5, 5)
        @test @jit(eigvals(wrapper(Reactant.to_rarray(A)))) ≈ diag(A)
    end

    @testset "Batched Ops.eig: $T" for T in (Float32, ComplexF32)
        RunningOnTPU && continue

        M = Reactant.TestUtils.construct_test_array(T, 5, 5)
        M = M - 2 * transpose(M) + Diagonal(T.(1:5))
        A = stack(i -> i .* M, 1:3; dims=1)
        values, left, right, info = @jit Reactant.Ops.eig(Reactant.to_rarray(A))
        values, left, right = Array(values), Array(left), Array(right)
        @test all(iszero, Array(info))
        @testset for i in 1:3
            D = Diagonal(values[i, :])
            U, V = left[i, :, :], right[i, :, :]
            @test A[i, :, :] * V ≈ V * D atol = 1e-4 rtol = 1e-2
            @test U' * A[i, :, :] ≈ D * U' atol = 1e-4 rtol = 1e-2
        end
    end
end

@testset "Symmetric / Hermitian Eigendecomposition" begin
    @testset "$T $wrapper $uplo" for T in (Float32, Float64, ComplexF32, ComplexF64),
        wrapper in (Symmetric, Hermitian),
        uplo in (:U, :L)

        (T == ComplexF64 || T == Float64) && RunningOnTPU && continue
        T <: Complex && wrapper === Symmetric && continue

        # not symmetric, so that reading the wrong triangle is an error
        A = Reactant.TestUtils.construct_test_array(T, 5, 5)
        A_ra = Reactant.to_rarray(A)
        H = Matrix(wrapper(A, uplo))

        f = x -> eigen(wrapper(x, uplo))
        values, vectors = @jit f(A_ra)
        values, vectors = Array(values), Array(vectors)
        @test eltype(values) == real(T)
        @test values ≈ eigvals(wrapper(A, uplo)) atol = 1e-4 rtol = 1e-2
        @test H * vectors ≈ vectors * Diagonal(values) atol = 1e-4 rtol = 1e-2
        @test vectors' * vectors ≈ I atol = 1e-4 rtol = 1e-2

        g = x -> eigvals(wrapper(x, uplo))
        @test @jit(g(A_ra)) ≈ values atol = 1e-4 rtol = 1e-2

        h = x -> isposdef(eigen(wrapper(x, uplo)))
        @test Bool(@jit(h(Reactant.to_rarray(A + 10I))))
        @test !Bool(@jit(h(Reactant.to_rarray(A - 10I))))

        k = x -> inv(eigen(wrapper(x, uplo)))
        @test @jit(k(Reactant.to_rarray(A + 10I))) ≈ inv(H + 10I) atol = 1e-4 rtol = 1e-2
    end

    @testset "Batched Ops.eig: $T" for T in (Float32, ComplexF32)
        A = Reactant.TestUtils.construct_test_array(T, 3, 5, 5)
        values, _, vectors, info = @jit Reactant.Ops.eig(
            Reactant.to_rarray(A); hermitian=true, uplo='U'
        )
        values, vectors = Array(values), Array(vectors)
        @test all(iszero, Array(info))
        @test all(1:3) do i
            H = Matrix(Hermitian(A[i, :, :], :U))
            V = vectors[i, :, :]
            isapprox(H * V, V * Diagonal(values[i, :]); atol=1e-4, rtol=1e-2)
        end
    end
end

function get_svd_algorithms(backend::String, size=nothing)
    backend = lowercase(backend)
    algorithms = ["DEFAULT"]
    if occursin("cpu", backend)
        append!(algorithms, ["QRIteration", "DivideAndConquer"])
    elseif occursin("cuda", backend)
        if size === nothing || size[1] ≥ size[2]
            append!(algorithms, ["QRIteration", "Jacobi"])
        else
            append!(algorithms, ["Jacobi"])
        end
    elseif occursin("tpu", backend)
        append!(algorithms, ["Jacobi"])
    end
    return algorithms
end

least_squares_with_svd(A, b, full, alg) = svd(A; full, alg) \ b

function compute_ls_solution_error(A, sol, b, bsize)
    b = reshape(b, size(b, 1), bsize, :)
    A = reshape(A, size(A, 1), size(A, 2), :)
    sol = reshape(sol, size(sol, 1), bsize, :)
    mul = stack((A[:, :, i] * sol[:, :, i] for i in axes(A, 3)); dims=3)
    return maximum(abs, mul .- b)
end

@testset "svd factorization ($T)" for T in (Float32, ComplexF32)
    A = Reactant.TestUtils.construct_test_array(T, 4, 8)

    algs = get_svd_algorithms(string(Reactant.devices()[1]), size(A))

    tmp = rand(T, 8, 5)
    B = A * tmp
    b = B[:, 1]

    A_ra = Reactant.to_rarray(A)
    B_ra = Reactant.to_rarray(B)
    b_ra = Reactant.to_rarray(b)

    # test least squares error
    @testset "least squares error: $(alg) | full=$(full)" for alg in algs,
        full in (true, false)

        # FIXME(#2314): fix TPU lowering
        @test begin
            sol1 = @jit least_squares_with_svd(A_ra, b_ra, full, alg)
            err1 = maximum(abs, A * Array(sol1) .- b)
            err1 < 1e-3
        end broken = RunningOnTPU

        # FIXME(#2314): fix TPU lowering
        @test begin
            sol2 = @jit least_squares_with_svd(A_ra, B_ra, full, alg)
            err2 = maximum(abs, A * Array(sol2) .- B)
            err2 < 1e-3
        end broken = RunningOnTPU
    end

    A = Reactant.TestUtils.construct_test_array(T, 4, 8, 3, 2)
    A_ra = Reactant.to_rarray(A)

    tmp = rand(T, 8, 5, 3, 2)
    B = similar(A, T, 4, 5, 3, 2)
    for i in 1:3, j in 1:2
        B[:, :, i, j] = A[:, :, i, j] * tmp[:, :, i, j]
    end
    B_ra = Reactant.to_rarray(B)
    b = B[:, 1, :, :]
    b_ra = Reactant.to_rarray(b)

    @testset "[batched] least squares error: $(alg) | full=$(full)" for alg in algs,
        full in (true, false)

        # FIXME(#2314): fix TPU lowering
        @test begin
            sol1 = @jit least_squares_with_svd(A_ra, b_ra, full, alg)
            err1 = compute_ls_solution_error(A, Array(sol1), b, 1)
            err1 < 1e-3
        end broken = RunningOnTPU

        # FIXME(#2314): fix TPU lowering
        @test begin
            sol2 = @jit least_squares_with_svd(A_ra, B_ra, full, alg)
            err2 = compute_ls_solution_error(A, Array(sol2), B, 5)
            err2 < 1e-3
        end broken = RunningOnTPU
    end
end

@testset "svdvals" begin
    algs = get_svd_algorithms(string(Reactant.devices()[1]))

    @testset "Un-batched: $(alg) - $T" for alg in algs, T in (Float32, ComplexF32)
        A = Reactant.TestUtils.construct_test_array(T, 4, 4)
        _svdvals = svdvals(A)
        A_ra = Reactant.to_rarray(A)

        # FIXME(#2314): fix TPU lowering
        @test begin
            _svdvals_ra = @jit svdvals(A_ra; alg=alg)
            _svdvals_ra ≈ _svdvals
        end broken = RunningOnTPU
    end

    @testset "Batched: $(alg) - $T" for alg in algs, T in (Float32, ComplexF32)
        A = Reactant.TestUtils.construct_test_array(T, 4, 4, 3, 2)
        _svdvals = reshape(mapslices(svdvals, A; dims=(1, 2)), 4, 3, 2)
        A_ra = Reactant.to_rarray(A)

        # FIXME(#2314): fix TPU lowering
        @test begin
            _svdvals_ra = @jit svdvals(A_ra; alg=alg)
            _svdvals_ra ≈ _svdvals
        end broken = RunningOnTPU
    end
end
