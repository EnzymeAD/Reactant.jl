using LinearAlgebra, Reactant, Test, FileCheck

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"

function muladd2(A, x, b)
    C = similar(A, promote_type(eltype(A), eltype(b)), size(A, 1), size(x, 2))
    mul!(C, A, x)
    C .+= b
    return C
end

function muladd_5arg(A, x, b)
    C = similar(A, promote_type(eltype(A), eltype(b)), size(A, 1), size(x, 2))
    C .= b
    mul!(C, A, x, 1, 1)
    return C
end

function muladd_5arg2(A, x, b)
    C = similar(A, promote_type(eltype(A), eltype(b)), size(A, 1), size(x, 2))
    C .= b
    mul!(C, A, x, 2.0f0, 1)
    return C
end

function mul_with_view1(A, x)
    B = view(A, 1:2, 1:2)
    x = view(x, 1:2, :)
    C = similar(B, promote_type(eltype(A), eltype(x)), size(B, 1), size(x, 2))
    mul!(C, B, x)
    return C
end

function mul_with_view2(A, x)
    B = view(A, 1:2, 1:2)
    x = view(x, 1:2)
    C = similar(B, promote_type(eltype(A), eltype(x)), size(B, 1), size(x, 2))
    mul!(C, B, x)
    return C
end

function mul_with_view3(A, x)
    B = view(A, 1:2, 1:2)
    x = view(x, 1:2)
    C = similar(B, promote_type(eltype(A), eltype(x)), size(B, 1))
    mul!(C, B, x)
    return C
end

@testset "Matrix Multiplication" begin
    A = Reactant.TestUtils.construct_test_array(Float32, 4, 4)
    x = Reactant.TestUtils.construct_test_array(Float32, 4, 2)
    b = Reactant.TestUtils.construct_test_array(Float32, 4)

    A_ra = Reactant.to_rarray(A)
    x_ra = Reactant.to_rarray(x)
    b_ra = Reactant.to_rarray(b)

    @test @jit(muladd2(A_ra, x_ra, b_ra)) ≈ muladd2(A, x, b)
    @test @jit(muladd_5arg(A_ra, x_ra, b_ra)) ≈ muladd2(A, x, b)
    @test @jit(muladd_5arg2(A_ra, x_ra, b_ra)) ≈ 2 .* A * x .+ b
    @test @jit(A_ra * x) ≈ A * x

    @test @jit(mul_with_view1(A_ra, x_ra)) ≈ mul_with_view1(A, x)

    x2 = Reactant.TestUtils.construct_test_array(Float32, 4)
    x2_ra = Reactant.to_rarray(x2)

    @test @jit(mul_with_view2(A_ra, x2_ra)) ≈ mul_with_view2(A, x2)
    @test @jit(mul_with_view3(A_ra, x2_ra)) ≈ mul_with_view3(A, x2)

    # Mixed Precision
    x = Reactant.TestUtils.construct_test_array(Float32, 4, 2)
    x_ra = Reactant.to_rarray(x)

    @test @jit(muladd2(A_ra, x_ra, b_ra)) ≈ muladd2(A, x, b)
    @test @jit(muladd_5arg(A_ra, x_ra, b_ra)) ≈ muladd2(A, x, b)

    C_ra = similar(A_ra, Float32, size(A, 1), size(x, 2))
    C = similar(A, Float32, size(A, 1), size(x, 2))
    @jit(mul!(C_ra, A_ra, x_ra))
    mul!(C, A, x)
    @test C_ra ≈ C atol = 1e-3 rtol = 1e-2
end

mat_exp_1565(A) = exp(A)
function mat_exp_inplace_1565(A)
    B = copy(A)
    LinearAlgebra.exp!(B)
    return B
end
mat_exp_adj_1565(A) = exp(A')
mat_exp_trans_1565(A) = exp(transpose(A))
mat_exp_sym_1565(A) = parent(exp(Symmetric(A)))
mat_exp_herm_1565(A) = parent(exp(Hermitian(A)))
mat_cis_1565(A) = cis(A)
mat_pow_e_1565(A) = ℯ^A

@testset "Matrix Exponential (#1565)" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        (T == Float64 || T == ComplexF64) && RunningOnTPU && continue
        rtol = real(T) == Float32 ? 1.0f-3 : 1e-10

        # Zero, small-norm, moderate-norm, and large-norm (requires scaling & squaring)
        for scale in (0.0, 0.2, 1.5, 12.0)
            base_re = reshape(
                real(T)[0.3, -0.4, 0.2, 0.1, -0.5, 0.6, -0.2, 0.3, -0.1], 3, 3
            )
            A = if T <: Real
                base_re .* real(T)(scale)
            else
                base_im = reshape(
                    real(T)[-0.2, 0.1, 0.5, -0.3, 0.2, -0.4, 0.3, -0.1, 0.2], 3, 3
                )
                (base_re .+ im .* base_im) .* real(T)(scale)
            end
            A_ra = Reactant.to_rarray(A)
            @test Array(@jit(mat_exp_1565(A_ra))) ≈ exp(A) rtol = rtol atol = 1e-5
            @test Array(@jit(mat_exp_inplace_1565(A_ra))) ≈ exp(A) rtol = rtol atol = 1e-5
        end

        A1 = fill(T(0.75), 1, 1)
        @test Array(@jit(mat_exp_1565(Reactant.to_rarray(A1)))) ≈ exp(A1) rtol = rtol

        A3 = if T <: Real
            reshape(T[0.2, -0.3, 0.1, 0.4, -0.1, 0.5, -0.2, 0.3, 0.1], 3, 3)
        else
            reshape(
                T[
                    0.2 + 0.1im,
                    -0.3 + 0.2im,
                    0.1 - 0.1im,
                    0.4 - 0.2im,
                    -0.1 + 0.3im,
                    0.5 + 0.1im,
                    -0.2 - 0.1im,
                    0.3 + 0.2im,
                    0.1 - 0.3im,
                ],
                3,
                3,
            )
        end
        A3_ra = Reactant.to_rarray(A3)
        @test Array(@jit(mat_exp_adj_1565(A3_ra))) ≈ exp(A3') rtol = rtol atol = 1e-5
        @test Array(@jit(mat_exp_trans_1565(A3_ra))) ≈ exp(transpose(A3)) rtol = rtol atol =
            1e-5
        if T <: Real
            @test Array(@jit(mat_exp_sym_1565(A3_ra))) ≈ Matrix(exp(Symmetric(A3))) rtol =
                rtol atol = 1e-5
        end
        @test Array(@jit(mat_exp_herm_1565(A3_ra))) ≈ Matrix(exp(Hermitian(A3))) rtol = rtol atol =
            1e-5
    end

    # Integer matrix input, cis(A), and ℯ^A
    A_int = [1 2; 0 -1]
    @test Array(@jit(mat_exp_1565(Reactant.to_rarray(A_int)))) ≈ exp(A_int) rtol = 1e-5
    A_f32 = Float32[0.2 -0.3; 0.4 0.1]
    A_f32_ra = Reactant.to_rarray(A_f32)
    @test Array(@jit(mat_cis_1565(A_f32_ra))) ≈ cis(A_f32) rtol = 1.0f-3 atol = 1e-5
    @test Array(@jit(mat_pow_e_1565(A_f32_ra))) ≈ (ℯ^A_f32) rtol = 1.0f-3 atol = 1e-5
end

function do_mul_view!(data_3d, A, B)
    C = view(data_3d, :, :, 1)
    mul!(C, A, B)
    return nothing
end

function do_mul_view_5arg!(data_3d, A, B, α, β)
    C = view(data_3d, :, :, 1)
    mul!(C, A, B, α, β)
    return nothing
end

@testset "Matrix Multiplication with Views" begin
    C = Reactant.TestUtils.construct_test_array(ComplexF32, 100, 8, 2)
    A = Reactant.TestUtils.construct_test_array(ComplexF32, 100, 200)
    B = Reactant.TestUtils.construct_test_array(ComplexF32, 200, 8)

    C_ra = Reactant.to_rarray(C)
    A_ra = Reactant.to_rarray(A)
    B_ra = Reactant.to_rarray(B)

    do_mul_view!(C, A, B)

    @jit(do_mul_view!(C_ra, A_ra, B_ra))

    @test C_ra ≈ C atol = 1e-3 rtol = 1e-2

    C5 = Reactant.TestUtils.construct_test_array(ComplexF32, 100, 8, 2)
    C5_ra = Reactant.to_rarray(C5)

    do_mul_view_5arg!(C5, A, B, -1.0f0 + 0.0f0im, 1.0f0 + 0.0f0im)
    @jit(do_mul_view_5arg!(C5_ra, A_ra, B_ra, -1.0f0 + 0.0f0im, 1.0f0 + 0.0f0im))

    @test C5_ra ≈ C5 atol = 1e-3 rtol = 1e-2
end

# A traced operand multiplied by an ordinary array used to allocate its destination via
# `similar(::Matrix, TracedRNumber, ...)`, i.e. an array-of-structs, and then fill it one
# traced op per element. Big enough outputs overflowed inference's const-prop stack.
struct ConstMatMul{X}
    X::X
end
(m::ConstMatMul)(W) = sum(W * m.X)

@testset "Multiplication with an untraced operand (#3167)" begin
    A, B, C = 9, 40, 50
    X = Reactant.TestUtils.construct_test_array(Float32, B, C)
    W = Reactant.TestUtils.construct_test_array(Float32, A, B)
    W_ra = Reactant.to_rarray(W)

    m = ConstMatMul(X)
    @test @jit(m(W_ra)) ≈ m(W) rtol = 1e-3

    mul_const_rhs(w) = w * X
    @test Array(@jit(mul_const_rhs(W_ra))) ≈ W * X rtol = 1e-3

    # the untraced operand on the left, and the matrix-vector case
    X_ra = Reactant.to_rarray(X)
    mul_const_lhs(x) = W * x
    @test Array(@jit(mul_const_lhs(X_ra))) ≈ W * X rtol = 1e-3

    # matrix-vector allocates its destination separately from matrix-matrix (and does not
    # go through `matprod_dest`), so exercise it with an output big enough to have blown
    # the const-prop stack too
    v = Reactant.TestUtils.construct_test_array(Float32, B)
    mul_const_vec(w) = w * v
    @test Array(@jit(mul_const_vec(W_ra))) ≈ W * v rtol = 1e-3

    tall = Reactant.TestUtils.construct_test_array(Float32, 600, B)
    tall_ra = Reactant.to_rarray(tall)
    @test Array(@jit(mul_const_vec(tall_ra))) ≈ tall * v rtol = 1e-3

    # one `dot_general`, not one op per output element
    hlo = repr(@code_hlo(optimize = false, mul_const_rhs(W_ra)))
    @test count("stablehlo.dot_general", hlo) == 1
    @test count("stablehlo.concatenate", hlo) == 0

    # `x' * y` is a scalar dot product, not a matmul; it must not be diverted
    u = Reactant.TestUtils.construct_test_array(Float32, B)
    u_ra = Reactant.to_rarray(u)
    dot_prod(x) = x' * x
    @test Reactant.to_number(@jit(dot_prod(u_ra))) ≈ u' * u rtol = 1e-3
end

@testset "triu & tril" begin
    A = Reactant.TestUtils.construct_test_array(Float32, 4, 6)
    A_ra = Reactant.to_rarray(A)

    @test @jit(triu(A_ra)) ≈ triu(A)
    @test @jit(tril(A_ra)) ≈ tril(A)
    @test @jit(triu(A_ra, 2)) ≈ triu(A, 2)
    @test @jit(tril(A_ra, 2)) ≈ tril(A, 2)
    @test @jit(triu(A_ra, -1)) ≈ triu(A, -1)
    @test @jit(tril(A_ra, -1)) ≈ tril(A, -1)

    A_ra = Reactant.to_rarray(A)
    @jit(triu!(A_ra))
    @test A_ra ≈ triu(A)

    A_ra = Reactant.to_rarray(A)
    @jit(tril!(A_ra))
    @test A_ra ≈ tril(A)

    A_ra = Reactant.to_rarray(A)
    @jit(triu!(A_ra, 2))
    @test A_ra ≈ triu(A, 2)

    A_ra = Reactant.to_rarray(A)
    @jit(tril!(A_ra, 2))
    @test A_ra ≈ tril(A, 2)

    A_ra = Reactant.to_rarray(A)
    @jit(triu!(A_ra, -1))
    @test A_ra ≈ triu(A, -1)

    A_ra = Reactant.to_rarray(A)
    @jit(tril!(A_ra, -1))
    @test A_ra ≈ tril(A, -1)
end

@testset "diag / diagm" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 2, 4)
    x_ra = Reactant.to_rarray(x)

    @testset for k in (-size(x, 1) + 1):(size(x, 1) - 1)
        @test @jit(diag(x_ra, k)) ≈ diag(x, k)
    end

    x = Reactant.TestUtils.construct_test_array(Float32, 4)
    x_ra = Reactant.to_rarray(x)

    @test @jit(diagm(x_ra)) ≈ diagm(x)
    @test @jit(diagm(5, 4, x_ra)) ≈ diagm(5, 4, x)
    @test @jit(diagm(4, 5, x_ra)) ≈ diagm(4, 5, x)
    @test @jit(diagm(6, 6, x_ra)) ≈ diagm(6, 6, x)
    @test_throws DimensionMismatch @jit(diagm(3, 3, x_ra))

    x1 = Reactant.TestUtils.construct_test_array(Float32, 3)
    x2 = Reactant.TestUtils.construct_test_array(Float32, 3)
    x3 = Reactant.TestUtils.construct_test_array(Float32, 2)
    x_ra1 = Reactant.to_rarray(x1)
    x_ra2 = Reactant.to_rarray(x2)
    x_ra3 = Reactant.to_rarray(x3)

    @test @jit(diagm(1 => x_ra1)) ≈ diagm(1 => x1)
    @test @jit(diagm(1 => x_ra1, -1 => x_ra3)) ≈ diagm(1 => x1, -1 => x3)
    @test @jit(diagm(1 => x_ra1, 1 => x_ra2)) ≈ diagm(1 => x1, 1 => x2)
end

# TODO(#2253): Currently <Wrapper Type>(x) * x goes down the generic matmul path but it should
#       clearly be optimized
mul_diagonal(x) = Diagonal(x) * x
mul_tridiagonal(x) = Tridiagonal(x) * x
mul_unit_lower_triangular(x) = UnitLowerTriangular(x) * x
mul_unit_upper_triangular(x) = UnitUpperTriangular(x) * x
mul_lower_triangular(x) = LowerTriangular(x) * x
mul_upper_triangular(x) = UpperTriangular(x) * x
mul_symmetric(x) = Symmetric(x) * x

@testset "Wrapper Types Matrix Multiplication" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 4, 4)
    x_ra = Reactant.to_rarray(x)

    @testset "$(wrapper_type)" for (wrapper_type, fn) in [
        (Diagonal, mul_diagonal),
        (Tridiagonal, mul_tridiagonal),
        (UnitLowerTriangular, mul_unit_lower_triangular),
        (UnitUpperTriangular, mul_unit_upper_triangular),
        (LowerTriangular, mul_lower_triangular),
        (UpperTriangular, mul_upper_triangular),
        (Symmetric, mul_symmetric),
    ]
        @test @jit(fn(x_ra)) ≈ fn(x)
    end
end

@testset "kron" begin
    @testset for T in (Int64, Float32, ComplexF32)
        @testset for (x_sz, y_sz) in [
            ((3, 4), (2, 5)), ((3, 4), (2,)), ((3,), (2, 5)), ((3,), (5,)), ((10,), ())
        ]
            x = x_sz == () ? one(T) : Reactant.TestUtils.construct_test_array(T, x_sz...)
            y = y_sz == () ? one(T) : Reactant.TestUtils.construct_test_array(T, y_sz...)
            x_ra = Reactant.to_rarray(x; track_numbers=Number)
            y_ra = Reactant.to_rarray(y; track_numbers=Number)
            @test @jit(kron(x_ra, y_ra)) ≈ kron(x, y)
        end
    end
end

@testset "axpy!" begin
    α = 3
    x = Reactant.TestUtils.construct_test_array(Int64, 4)
    x_ra = Reactant.to_rarray(x)
    y = Reactant.TestUtils.construct_test_array(Int64, 4)
    y_ra = Reactant.to_rarray(y)

    @jit axpy!(α, x_ra, y_ra)
    @test y_ra ≈ axpy!(α, x, y)

    α = 2
    x = Reactant.TestUtils.construct_test_array(Float32, 4)
    y = Reactant.TestUtils.construct_test_array(Float32, 4)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @jit axpy!(α, x_ra, y_ra)
    @test y_ra ≈ axpy!(α, x, y)

    α = 4.12
    X = Reactant.TestUtils.construct_test_array(Float32, 3, 5)
    Y = Reactant.TestUtils.construct_test_array(Float32, 3, 5)
    X_ra = Reactant.to_rarray(X)
    Y_ra = Reactant.to_rarray(Y)

    @jit axpy!(α, X_ra, Y_ra)
    @test Y_ra ≈ axpy!(α, X, Y)

    α = 3.2 + 1im
    x = Reactant.TestUtils.construct_test_array(Complex{Float32}, 4)
    y = Reactant.TestUtils.construct_test_array(Complex{Float32}, 4)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @jit axpy!(α, x_ra, y_ra)
    @test y_ra ≈ axpy!(α, x, y)

    α = Reactant.ConcreteRNumber(3)
    x = Reactant.TestUtils.construct_test_array(Int64, 4)
    x_ra = Reactant.to_rarray(x)
    y = Reactant.TestUtils.construct_test_array(Int64, 4)
    y_ra = Reactant.to_rarray(y)

    @jit axpy!(α, x_ra, y_ra)
    @test y_ra ≈ axpy!(Reactant.to_number(α), x, y)
end

@testset "axpby!" begin
    α = 3
    β = 2
    x = Reactant.TestUtils.construct_test_array(Int64, 4)
    y = Reactant.TestUtils.construct_test_array(Int64, 4)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @jit axpby!(α, x_ra, β, y_ra)
    @test y_ra ≈ axpby!(α, x, β, y)

    α = 2
    β = 3
    x = Reactant.TestUtils.construct_test_array(Float32, 4)
    y = Reactant.TestUtils.construct_test_array(Float32, 4)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @jit axpby!(α, x_ra, β, y_ra)
    @test y_ra ≈ axpby!(α, x, β, y)

    α = 4.12
    X = Reactant.TestUtils.construct_test_array(Float32, 3, 5)
    Y = Reactant.TestUtils.construct_test_array(Float32, 3, 5)
    X_ra = Reactant.to_rarray(X)
    Y_ra = Reactant.to_rarray(Y)

    @jit axpby!(α, X_ra, β, Y_ra)
    @test Y_ra ≈ axpby!(α, X, β, Y)

    α = 3.2 + 1im
    β = 2.1 - 4.2im
    x = Reactant.TestUtils.construct_test_array(Complex{Float32}, 4)
    y = Reactant.TestUtils.construct_test_array(Complex{Float32}, 4)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @jit axpby!(α, x_ra, β, y_ra)
    @test y_ra ≈ axpby!(α, x, β, y)

    α = Reactant.ConcreteRNumber(3)
    β = Reactant.ConcreteRNumber(2)
    x = Reactant.TestUtils.construct_test_array(Int64, 4)
    y = Reactant.TestUtils.construct_test_array(Int64, 4)
    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @jit axpby!(α, x_ra, β, y_ra)
    @test y_ra ≈ axpby!(Reactant.to_number(α), x, Reactant.to_number(β), y)
end

@testset "Dot" begin
    @testset "2-arg real" begin
        x = collect(Float32, 1:10)
        y = collect(Float32, 10:-1:1)
        x_ra = Reactant.to_rarray(x)
        y_ra = Reactant.to_rarray(y)

        @test @jit(dot(x_ra, y_ra)) ≈ dot(x, y)

        x = reshape(collect(Float32, 1:10), 2, 5)
        x_ra = Reactant.to_rarray(x)

        @test @jit(dot(x_ra, x_ra)) ≈ dot(x, x)
    end

    @testset "2-arg complex" begin
        x = Reactant.TestUtils.construct_test_array(Complex{Float32}, 4)
        y = Reactant.TestUtils.construct_test_array(Complex{Float32}, 4)
        x_ra = Reactant.to_rarray(x)
        y_ra = Reactant.to_rarray(y)

        @test @jit(dot(x_ra, y_ra)) ≈ dot(x, y)

        x = Reactant.TestUtils.construct_test_array(Complex{Float32}, 2, 2)
        x_ra = Reactant.to_rarray(x)

        @test @jit(dot(x_ra, x_ra)) ≈ dot(x, x)
    end

    @testset "3-arg" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 2, 2)
        y = Reactant.TestUtils.construct_test_array(Float32, 4, 5)
        z = Reactant.TestUtils.construct_test_array(Float32, 5)
        x_ra = Reactant.to_rarray(x)
        y_ra = Reactant.to_rarray(y)
        z_ra = Reactant.to_rarray(z)

        @test @jit(dot(x_ra, y_ra, z_ra)) ≈ dot(x, y, z)
    end
end

@testset "Triangular ldiv and rdiv" begin
    fn1(A, b) = A \ b
    fn2(A, b) = A' \ b
    fn3(A, b) = transpose(A) \ b

    fn4(A, B) = B / A
    fn5(A, B) = B / A'
    fn6(A, B) = B / transpose(A)

    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        T == ComplexF64 && RunningOnTPU && continue

        A = Reactant.TestUtils.construct_test_array(T, 6, 6)
        B = Reactant.TestUtils.construct_test_array(T, 6, 6)
        b = Reactant.TestUtils.construct_test_array(T, 6)
        b_ra = Reactant.to_rarray(b)
        B_ra = Reactant.to_rarray(B)

        @testset for wT in (
            UnitLowerTriangular, UnitUpperTriangular, LowerTriangular, UpperTriangular
        )
            A_wrapped = wT(A)
            A_ra = Reactant.to_rarray(A_wrapped)

            @testset "no_tranpose" begin
                @test @jit(fn1(A_ra, b_ra)) ≈ fn1(A_wrapped, b)
                @test @jit(fn4(A_ra, B_ra)) ≈ fn4(A_wrapped, B)
            end

            @testset "adjoint" begin
                @test @jit(fn2(A_ra, b_ra)) ≈ fn2(A_wrapped, b)
                @test @jit(fn5(A_ra, B_ra)) ≈ fn5(A_wrapped, B)
            end

            @testset "transpose" begin
                @test @jit(fn3(A_ra, b_ra)) ≈ fn3(A_wrapped, b)
                @test @jit(fn6(A_ra, B_ra)) ≈ fn6(A_wrapped, B)
            end
        end
    end
end

@testset "structure check" begin
    @testset "istriu" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 8, 8)
        x_triu = triu(x, 4)
        x_triu_ra = Reactant.to_rarray(x_triu)
        @test Bool(@jit(LinearAlgebra.istriu(x_triu_ra, 4)))
        @test Bool(@jit(LinearAlgebra.istriu(x_triu_ra, 3)))
        @test !Bool(@jit(LinearAlgebra.istriu(x_triu_ra, 5)))
    end

    @testset "istril" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 8, 8)
        x_tril = tril(x, -4)
        x_tril_ra = Reactant.to_rarray(x_tril)
        @test Bool(@jit(LinearAlgebra.istril(x_tril_ra, -4)))
        @test Bool(@jit(LinearAlgebra.istril(x_tril_ra, -3)))
        @test !Bool(@jit(LinearAlgebra.istril(x_tril_ra, -5)))
    end

    @testset "banded" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 8, 8)
        x = tril(triu(x, -3), 4)
        x_ra = Reactant.to_rarray(x)

        @test Bool(@jit(LinearAlgebra.isbanded(x_ra, -3, 4)))
        @test Bool(@jit(LinearAlgebra.isbanded(x_ra, -3, 5)))
        @test Bool(@jit(LinearAlgebra.isbanded(x_ra, -4, 4)))
        @test !Bool(@jit(LinearAlgebra.isbanded(x_ra, -2, 4)))
        @test !Bool(@jit(LinearAlgebra.isbanded(x_ra, -3, 3)))
    end

    @testset "issymmetric/ishermitian" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 8, 8)
        x2 = x .+ x'
        x_ra = Reactant.to_rarray(x)
        x2_ra = Reactant.to_rarray(x2)
        @test Bool(@jit(LinearAlgebra.issymmetric(x2_ra)))
        @test Bool(@jit(LinearAlgebra.ishermitian(x2_ra)))
        @test !Bool(@jit(LinearAlgebra.issymmetric(x_ra)))
        @test !Bool(@jit(LinearAlgebra.ishermitian(x_ra)))

        x = Reactant.TestUtils.construct_test_array(ComplexF32, 8, 8)
        x2 = x .+ x'
        x_ra = Reactant.to_rarray(x)
        x2_ra = Reactant.to_rarray(x2)
        @test !Bool(@jit(LinearAlgebra.issymmetric(x2_ra)))
        @test Bool(@jit(LinearAlgebra.ishermitian(x2_ra)))
        @test !Bool(@jit(LinearAlgebra.issymmetric(x_ra)))
        @test !Bool(@jit(LinearAlgebra.ishermitian(x_ra)))
    end
end

@testset "det" begin
    x_lowtri = Float32[1 0; 2 2]
    x_reg = Float32[1 -1; 2 2]
    x_uptri = Float32[1 2; 0 2]

    for x in (x_lowtri, x_reg, x_uptri)
        x_ra = Reactant.to_rarray(x)

        res_ra = @jit LinearAlgebra.logabsdet(x_ra)
        res = LinearAlgebra.logabsdet(x)
        @test res_ra[1] ≈ res[1]
        @test res_ra[2] ≈ res[2]

        res_ra = @jit LinearAlgebra.det(x_ra)
        res = LinearAlgebra.det(x)
        @test res_ra ≈ res
    end
end

@testset "inv" begin
    x_lowtri = Float32[1 0; 2 2]
    x_reg = Float32[1 -1; 2 2]
    x_uptri = Float32[1 2; 0 2]

    for x in (x_lowtri, x_reg, x_uptri)
        x_ra = Reactant.to_rarray(x)

        res_ra = @jit inv(x_ra)
        res = inv(x)
        @test res_ra ≈ res
    end
end

@testset "norm accidental promotion" begin
    x_ra = Reactant.to_rarray(rand(Float32, 4, 4))
    @test @jit(norm(x_ra)) isa ConcreteRNumber{Float32}
end

@testset "norm $T p=$p" for T in (Float32, ComplexF32), p in (1, 2, 3, Inf, -Inf)
    x = Reactant.TestUtils.construct_test_array(T, 6) .- 3
    x_ra = Reactant.to_rarray(x)
    @test @jit(norm(x_ra, p)) ≈ norm(x, p)

    A = Reactant.TestUtils.construct_test_array(T, 3, 4) .- 6
    @test @jit(norm(Reactant.to_rarray(A), p)) ≈ norm(A, p)

    # off-diagonal zeros make a norm with p < 0 vanish
    @test @jit((x -> norm(Diagonal(x), p))(x_ra)) ≈ norm(Diagonal(x), p)
    @test @jit((x -> norm(Diagonal(view(x, 2:5)), p))(x_ra)) ≈
        norm(Diagonal(view(x, 2:5)), p)
end

@testset "cross" begin
    x = Float32[0; 1; 0]
    x_ra = Reactant.to_rarray(x)
    y = Float32[0; 0; 1]
    y_ra = Reactant.to_rarray(y)

    @test @jit(LinearAlgebra.cross(x_ra, y_ra)) ≈ LinearAlgebra.cross(x, y)
    @test @jit(LinearAlgebra.cross(x_ra, y)) ≈ LinearAlgebra.cross(x, y)
    @test @jit(LinearAlgebra.cross(x, y_ra)) ≈ LinearAlgebra.cross(x, y)
end

@testset "normalize/normalize!" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 4, 4)
    x_ra = Reactant.to_rarray(x)

    @test @jit(LinearAlgebra.normalize(x_ra)) ≈ LinearAlgebra.normalize(x)

    LinearAlgebra.normalize!(x)
    @jit LinearAlgebra.normalize!(x_ra)
    @test x_ra ≈ x
end

@testset "uniform scaling" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 4, 4)
    x_ra = Reactant.to_rarray(x)

    y = 3.0f0
    y_ra = Reactant.to_rarray(y; track_numbers=true)

    @testset for op in (+, -, *)
        uscale1(x, y) = op(x, y * I)
        uscale2(x, y) = op(y * I, x)

        @test @jit(uscale1(x_ra, y_ra)) ≈ uscale1(x, y)
        @test @jit(uscale2(x_ra, y_ra)) ≈ uscale2(x, y)
    end
end

# See https://github.com/EnzymeAD/Reactant.jl/issues/2130
diagonal_3_arg_mul(x, y) = y' * Diagonal(x) * y

@testset "diagonal 3 arg matmul" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 2)
    y = Reactant.TestUtils.construct_test_array(Float32, 2, 2)

    x_ra = Reactant.to_rarray(x)
    y_ra = Reactant.to_rarray(y)

    @test @jit(diagonal_3_arg_mul(x_ra, y_ra)) ≈ diagonal_3_arg_mul(x, y)
end

@testset "Triangular solve with captured concrete RHS" begin
    M = collect(reshape(1.0:9.0, 3, 3)) + 10.0 * I
    b = [1.0, 2.0, 3.0]
    M_ra = Reactant.to_rarray(M)
    b_ra = Reactant.to_rarray(b)
    # `b_ra` is captured (concrete); the solve allocates its output via
    # `similar(b_ra, <traced eltype>, ...)`, which must yield a traced array
    # rather than hit `primitive_type` on the wrapped element type.
    @test Array(@jit((m -> UpperTriangular(m) \ b_ra)(M_ra))) ≈ UpperTriangular(M) \ b
    @test Array(@jit(((m, v) -> LowerTriangular(m) \ v)(M_ra, b_ra))) ≈
        LowerTriangular(M) \ b
end
