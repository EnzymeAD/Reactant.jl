module enzymexla
using ...IR
import ...IR:
    NamedAttribute,
    Value,
    Location,
    Block,
    Region,
    Attribute,
    create_operation,
    context,
    IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes
import ...API

function scope(
    operands::Vector{Value}; results::Vector{IR.Type}, region::Region, location=Location()
)
    op_ty_results = IR.Type[results...,]
    operands = Value[operands...,]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.scope",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function store_var(variables::Vector{Value}; type, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[variables...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("type", type),]

    return create_operation(
        "enzymexla.store_var",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function alternatives(; regions::Vector{Region}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[regions...,]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.alternatives",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ml_attention_grad`

Computes gradients of scaled dot-product attention in BTNH layout given the
forward inputs, forward output, log-sum-exp (lse), and output cotangent (d_output).
"""
function ml_attention_grad(
    query::Value,
    key::Value,
    value::Value,
    output::Value,
    lse::Value,
    d_output::Value,
    bias=nothing::Union{Nothing,Value};
    mask=nothing::Union{Nothing,Value},
    q_lengths=nothing::Union{Nothing,Value},
    kv_lengths=nothing::Union{Nothing,Value},
    d_query::IR.Type,
    d_key::IR.Type,
    d_value::IR.Type,
    d_bias=nothing::Union{Nothing,IR.Type},
    scale,
    is_causal=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[d_query, d_key, d_value]
    operands = Value[query, key, value, output, lse, d_output]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scale", scale),]
    !isnothing(bias) && push!(operands, bias)
    !isnothing(mask) && push!(operands, mask)
    !isnothing(q_lengths) && push!(operands, q_lengths)
    !isnothing(kv_lengths) && push!(operands, kv_lengths)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            1,
            1,
            1,
            1,
            Int(!isnothing(bias)),
            Int(!isnothing(mask)),
            Int(!isnothing(q_lengths)),
            Int(!isnothing(kv_lengths)),
        ]),
    )
    !isnothing(d_bias) && push!(op_ty_results, d_bias)
    !isnothing(is_causal) && push!(attributes, NamedAttribute("is_causal", is_causal))

    return create_operation(
        "enzymexla.ml.attention_grad",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ml_attention`

Computes scaled dot-product attention in BTNH layout:
- query: (B, T, N_q, D_qk)
- key: (B, S, N_kv, D_qk)
- value: (B, S, N_kv, D_v)
- bias (optional): broadcastable to (B, N_q, T, S)
- mask (optional): boolean tensor (i1) broadcastable to (B, N_q, T, S), where true means attend and false means mask out (-inf)
- q_lengths (optional): (B,) integer tensor of valid query sequence lengths
- kv_lengths (optional): (B,) integer tensor of valid key/value sequence lengths

Returns:
- output: (B, T, N_q, D_v)
- lse: (B, N_q, T) log-sum-exp of attention scores per query
"""
function ml_attention(
    query::Value,
    key::Value,
    value::Value,
    bias=nothing::Union{Nothing,Value};
    mask=nothing::Union{Nothing,Value},
    q_lengths=nothing::Union{Nothing,Value},
    kv_lengths=nothing::Union{Nothing,Value},
    output::IR.Type,
    lse::IR.Type,
    scale,
    is_causal=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[output, lse]
    operands = Value[query, key, value]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scale", scale),]
    !isnothing(bias) && push!(operands, bias)
    !isnothing(mask) && push!(operands, mask)
    !isnothing(q_lengths) && push!(operands, q_lengths)
    !isnothing(kv_lengths) && push!(operands, kv_lengths)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            1,
            Int(!isnothing(bias)),
            Int(!isnothing(mask)),
            Int(!isnothing(q_lengths)),
            Int(!isnothing(kv_lengths)),
        ]),
    )
    !isnothing(is_causal) && push!(attributes, NamedAttribute("is_causal", is_causal))

    return create_operation(
        "enzymexla.ml.attention",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function barrier(indices::Vector{Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[indices...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`special_besselh`

Computes the Bessel function of the third kind, also known as the Hankel
function. The parameter k must be either 1 or 2, selecting between Hankel
functions of the first kind (H1) and second kind (H2).
"""
function special_besselh(
    nu::Value, k::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, k, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.besselh",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_besseli(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.besseli",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_besselix(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.besselix",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_besselj(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.besselj",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_besseljx(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.besseljx",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_besselk(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.besselk",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_besselkx(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.besselkx",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_bessely(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.bessely",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_besselyx(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.besselyx",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function cacheload(
    memref::Value, indices::Vector{Value}; result::IR.Type, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[memref, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.cacheload",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`math_celu`

Continuously differentiable exponential linear unit (Barron, 2017):

  celu(x) = x                            if x > 0
          = alpha * (exp(x / alpha) - 1) otherwise
"""
function math_celu(
    input::Value; result=nothing::Union{Nothing,IR.Type}, alpha, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("alpha", alpha),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.celu",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function comm_region(; result_0::Vector{IR.Type}, body::Region, location=Location())
    op_ty_results = IR.Type[result_0...,]
    operands = Value[]
    owned_regions = Region[body,]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.comm_region",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function math_cosc(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.cosc",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`linalg_eig`

This operation computes the eigenvalues W, the left eigenvectors U and the
right eigenvectors V of a square matrix A of shape [..., n, n], such that
U^H * A = diag(W) * U^H and A * V = V * diag(W).

`hermitian` states that A is Hermitian, or symmetric if A is real. The
results are unspecified if that is not the case. It determines the element
types of the results:

- If set, `eigenvalues` is real and the eigenvectors have the element type
  of `input`. The eigenvalues are in ascending order, the eigenvectors are
  orthonormal and U = V, such that A = V * diag(W) * V^H.
- Otherwise, all of them are complex, because a real matrix can have complex
  eigenvalues. The eigenvalues are in no particular order and the
  eigenvectors have unit norm.

`uplo` is only valid if `hermitian` is set. `U` or `L` selects the triangle
of `input` that defines A; the other triangle is not read and can hold any
values. If it is `F` or not set, `input` must hold all of A.

`eigenvalues` has shape [..., n]. The columns of `left_eigenvectors` and
`right_eigenvectors` are the eigenvectors. `info` has shape [...] and is
non-zero for the matrices whose decomposition failed.

WARNING If `hermitian` is not set, `left_eigenvectors` can be inaccurate on
CUDA, where they are computed by inverting V. See `enzymexla.lapack.geev`.
"""
function linalg_eig(
    input::Value;
    eigenvalues::IR.Type,
    left_eigenvectors::IR.Type,
    right_eigenvectors::IR.Type,
    info::IR.Type,
    hermitian=nothing,
    uplo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[eigenvalues, left_eigenvectors, right_eigenvectors, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(hermitian) && push!(attributes, NamedAttribute("hermitian", hermitian))
    !isnothing(uplo) && push!(attributes, NamedAttribute("uplo", uplo))

    return create_operation(
        "enzymexla.linalg.eig",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`math_elu`

Exponential linear unit:

  elu(x) = x                    if x > 0
         = alpha * (exp(x) - 1) otherwise

Keeping this as a single op (rather than a select over an exponential)
lets the derivative avoid evaluating exp on the positive branch, where it
would overflow and poison the gradient with 0 * inf = NaN.
"""
function math_elu(
    input::Value; result=nothing::Union{Nothing,IR.Type}, alpha, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("alpha", alpha),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.elu",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function extend(
    operand::Value;
    result=nothing::Union{Nothing,IR.Type},
    lhs,
    rhs,
    dimension,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[operand,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("lhs", lhs),
        NamedAttribute("rhs", rhs),
        NamedAttribute("dimension", dimension),
    ]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.extend",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`math_fmuladd`

Carries the semantics of the `llvm.fmuladd` intrinsic through the round
trip: compute `a * b + c`, fused into a single rounding only when the
target can do so profitably, otherwise as an ordinary multiply and add.
This is a *permission* to fuse, unlike `math.fma`, whose single rounding
is required and whose honest lowering on a target without FMA units is a
libm call. Raised from `llvm.intr.fmuladd`; lowered back to the same.
"""
function math_fmuladd(
    a::Value,
    b::Value,
    c::Value;
    result=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.fmuladd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function gpu_block(
    blockIndexX::Value,
    blockIndexY::Value,
    blockIndexZ::Value;
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[blockIndexX, blockIndexY, blockIndexZ]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.gpu_block",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function gpu_error(; result::IR.Type, region::Region, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.gpu_error",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function gpu_kernel_address(; result::IR.Type, fn, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("fn", fn),]

    return create_operation(
        "enzymexla.gpu_kernel_address",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function gpu_occupancy(
    blockSize::Value,
    dynamicSMemSize::Value,
    flags::Value;
    result::IR.Type,
    fn,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[blockSize, dynamicSMemSize, flags]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("fn", fn),]

    return create_operation(
        "enzymexla.gpu_occupancy",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function gpu_thread(
    threadIndexX::Value,
    threadIndexY::Value,
    threadIndexZ::Value;
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[threadIndexX, threadIndexY, threadIndexZ]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.gpu_thread",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`gpu_wrapper`

The optional arguments to this operation are suggestions about what block
dimensions this gpu kernel should have - usually taken f rom kernel
  launch params
"""
function gpu_wrapper(
    blockDims::Vector{Value}; result::IR.Type, region::Region, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[blockDims...,]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.gpu_wrapper",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function math_gelu(
    input::Value;
    result=nothing::Union{Nothing,IR.Type},
    gelu_approximation,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("gelu_approximation", gelu_approximation),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.gelu",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`blas_gemm`

C := alpha*op(A)*op(B) + beta*C\"
"""
function blas_gemm(
    alpha::Value,
    A::Value,
    B::Value,
    beta::Value,
    C::Value;
    output::IR.Type,
    transa=nothing,
    transb=nothing,
    precision_config=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[output,]
    operands = Value[alpha, A, B, beta, C]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(transa) && push!(attributes, NamedAttribute("transa", transa))
    !isnothing(transb) && push!(attributes, NamedAttribute("transb", transb))
    !isnothing(precision_config) &&
        push!(attributes, NamedAttribute("precision_config", precision_config))

    return create_operation(
        "enzymexla.blas.gemm",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_geev`

This operation is modeled after LAPACK\'s *GEEV routines. It computes the
eigenvalues W, the left eigenvectors U and the right eigenvectors V of a
square matrix A of shape [..., n, n], such that U^H * A = diag(W) * U^H and
A * V = V * diag(W).

The results are complex for any A. For a real A, LAPACK returns the real and
imaginary parts of the eigenvalues separately and packs each conjugate pair
of eigenvectors into two real columns; this operation returns them unpacked.

`eigenvalues` has shape [..., n], in no particular order. The columns of
`left_eigenvectors` and `right_eigenvectors` are the eigenvectors, with unit
norm; their contents are unspecified if `compute_left_eigenvectors` or
`compute_right_eigenvectors`, respectively, is false. `info` has shape [...]
and is non-zero for the matrices whose decomposition failed.

**Numerical accuracy of the left eigenvectors on CUDA:** cuSOLVER only
computes V, so this operation is lowered to U = inv(V)^H, with the columns
scaled to unit norm. This is a possible source of numerical errors:

- The error in U grows with the condition number of V, which is large if A
  is far from normal or has close eigenvalues.
- If A is defective, V is singular up to rounding and U can lose most of its
  accuracy.
- `info` does not report this loss of accuracy.

If this matters, compute the right eigenvectors of A^H instead, which are
the left eigenvectors of A. Their eigenvalues are conj(W), but can be in a
different order. The other results, and the CPU backend, are not affected.
"""
function lapack_geev(
    input::Value;
    eigenvalues::IR.Type,
    left_eigenvectors::IR.Type,
    right_eigenvectors::IR.Type,
    info::IR.Type,
    compute_left_eigenvectors=nothing,
    compute_right_eigenvectors=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[eigenvalues, left_eigenvectors, right_eigenvectors, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(compute_left_eigenvectors) && push!(
        attributes,
        NamedAttribute("compute_left_eigenvectors", compute_left_eigenvectors),
    )
    !isnothing(compute_right_eigenvectors) && push!(
        attributes,
        NamedAttribute("compute_right_eigenvectors", compute_right_eigenvectors),
    )

    return create_operation(
        "enzymexla.lapack.geev",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_gemqrt`

This operation is modeled after LAPACK\'s *GEMQR routines.
"""
function lapack_gemqrt(
    V::Value,
    T::Value,
    C::Value;
    output::IR.Type,
    side,
    transpose=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[output,]
    operands = Value[V, T, C]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("side", side),]
    !isnothing(transpose) && push!(attributes, NamedAttribute("transpose", transpose))

    return create_operation(
        "enzymexla.lapack.gemqrt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_geqrf`

This operation computes the QR factorization of a matrix using Householder
reflections. Mathematically, it decomposes A into the product of an
orthogonal matri x Q and an upper triangular matrix R,
such that A = QR.

This operation is modeled after LAPACK\'s *GEQRF routines, which returns the
result in the QR packed format.

`input` has shape [..., m, n] and `info` has shape [...], with the status of
each matrix. It is zero on backends that do not report it.
"""
function lapack_geqrf(
    input::Value; output::IR.Type, tau::IR.Type, info::IR.Type, location=Location()
)
    op_ty_results = IR.Type[output, tau, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.lapack.geqrf",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_geqrt`

This operation computes the QR factorization of a matrix using Householder
reflections. Mathematically, it decomposes A into the product of an
orthogonal matrix Q and an upper triangular matrix R, such that A = QR.

This operation is modeled after LAPACK\'s *GEQRT routines, which returns the
result in the QR CompactWY format.

`input` has shape [..., m, n] and `info` has shape [...], with the status of
each matrix.
"""
function lapack_geqrt(
    input::Value;
    output::IR.Type,
    T::IR.Type,
    info::IR.Type,
    blocksize=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[output, T, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(blocksize) && push!(attributes, NamedAttribute("blocksize", blocksize))

    return create_operation(
        "enzymexla.lapack.geqrt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_gesdd`

`input` has shape [..., m, n] and `info` has shape [...], with the status of
each matrix.
"""
function lapack_gesdd(
    input::Value;
    U::IR.Type,
    S::IR.Type,
    Vt::IR.Type,
    info::IR.Type,
    full=nothing,
    compute_uv=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[U, S, Vt, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(full) && push!(attributes, NamedAttribute("full", full))
    !isnothing(compute_uv) && push!(attributes, NamedAttribute("compute_uv", compute_uv))

    return create_operation(
        "enzymexla.lapack.gesdd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_gesvd`

`input` has shape [..., m, n] and `info` has shape [...], with the status of
each matrix.
"""
function lapack_gesvd(
    input::Value;
    U::IR.Type,
    S::IR.Type,
    Vt::IR.Type,
    info::IR.Type,
    full=nothing,
    compute_uv=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[U, S, Vt, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(full) && push!(attributes, NamedAttribute("full", full))
    !isnothing(compute_uv) && push!(attributes, NamedAttribute("compute_uv", compute_uv))

    return create_operation(
        "enzymexla.lapack.gesvd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_gesvj`

`input` has shape [..., m, n] and `info` has shape [...], with the status of
each matrix.
"""
function lapack_gesvj(
    input::Value;
    U::IR.Type,
    S::IR.Type,
    Vt::IR.Type,
    info::IR.Type,
    full=nothing,
    compute_uv=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[U, S, Vt, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(full) && push!(attributes, NamedAttribute("full", full))
    !isnothing(compute_uv) && push!(attributes, NamedAttribute("compute_uv", compute_uv))

    return create_operation(
        "enzymexla.lapack.gesvj",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`get_global_temp`

Returns the storage owned by a `temp_alloc` declaration. Repeated accesses
to the same symbol alias the same allocation; this operation is not an
allocation. The returned reference is borrowed and must not be freed or
used beyond the lifetime of the owning module\'s XLA runtime.

The allocation handle is stable even when the XLA runtime replaces the
underlying PJRT buffer after execution. Its contents are not constant.
"""
function get_global_temp(; result::IR.Type, name, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("name", name),]

    return create_operation(
        "enzymexla.get_global_temp",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function get_stream(; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.get_stream",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_getrf`

`input` has shape [..., m, n] and `info` has shape [...], with the status of
each matrix.
"""
function lapack_getrf(
    input::Value;
    output::IR.Type,
    pivots::IR.Type,
    permutation::IR.Type,
    info::IR.Type,
    location=Location(),
)
    op_ty_results = IR.Type[output, pivots, permutation, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.lapack.getrf",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function lapack_getri(input::Value, ipiv::Value; output::IR.Type, location=Location())
    op_ty_results = IR.Type[output,]
    operands = Value[input, ipiv]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.lapack.getri",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_gtsv`

This operation is modeled after LAPACK\'s *GTSV routines. Unlike LAPACK,
all three diagonals have the same length m as the system: dl[0] and
du[m-1] are ignored.

`dl`, `d` and `du` have shape [..., m] and `B` has shape [..., m, nrhs].
`info` has shape [...] and is non-zero for the systems that could not be
solved.
"""
function lapack_gtsv(
    dl::Value, d::Value, du::Value, B::Value; X::IR.Type, info::IR.Type, location=Location()
)
    op_ty_results = IR.Type[X, info]
    operands = Value[dl, d, du, B]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.lapack.gtsv",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function special_hankelh1x(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.hankelh1x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_hankelh2x(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.hankelh2x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`lapack_heevd`

This operation is modeled after LAPACK\'s *HEEVD routines. It is the complex
counterpart of `enzymexla.lapack.syevd`: it decomposes a Hermitian matrix A
as A = V * diag(W) * V^H, where the eigenvalues W are real.
"""
function lapack_heevd(
    input::Value;
    eigenvalues::IR.Type,
    eigenvectors::IR.Type,
    info::IR.Type,
    uplo,
    compute_eigenvectors=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[eigenvalues, eigenvectors, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("uplo", uplo),]
    !isnothing(compute_eigenvectors) &&
        push!(attributes, NamedAttribute("compute_eigenvectors", compute_eigenvectors))

    return create_operation(
        "enzymexla.lapack.heevd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function math_hypot(
    lhs::Value, rhs::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.hypot",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function jit_call(
    inputs::Vector{Value};
    result_0::Vector{IR.Type},
    fn,
    backend_config=nothing,
    operand_layouts=nothing,
    arg_attrs=nothing,
    res_attrs=nothing,
    output_operand_aliases=nothing,
    xla_side_effect_free=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result_0...,]
    operands = Value[inputs...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("fn", fn),]
    !isnothing(backend_config) &&
        push!(attributes, NamedAttribute("backend_config", backend_config))
    !isnothing(operand_layouts) &&
        push!(attributes, NamedAttribute("operand_layouts", operand_layouts))
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(res_attrs) && push!(attributes, NamedAttribute("res_attrs", res_attrs))
    !isnothing(output_operand_aliases) &&
        push!(attributes, NamedAttribute("output_operand_aliases", output_operand_aliases))
    !isnothing(xla_side_effect_free) &&
        push!(attributes, NamedAttribute("xla_side_effect_free", xla_side_effect_free))

    return create_operation(
        "enzymexla.jit_call",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`jit_region`

Runs its single block on mutable buffers holding the values of its tensor
inputs. The block has one memref argument per input, with the input\'s
shape and element type; on entry it holds the input\'s contents. The block
may read and write these buffers freely: the input tensors are values and
are never modified.

Each result holds the contents of one of the buffers when the block exits,
and has the type of the corresponding input. As for `jit_call`, every
result maps to an input through an entry of `output_operand_aliases`: the
result `output_tuple_indices[0]` (or the only result, with empty
`output_tuple_indices`) is read from the buffer of the input
`operand_index`. The buffer of an input is read by at most one result.

`operand_attrs` and `result_attrs`, if present, hold one dictionary of
attributes per input and per result respectively. `arg_attrs`, if present,
holds one dictionary of attributes per block argument, like the argument
attributes of a function: e.g. `llvm.readonly` states that the block never
writes the buffer.

The body is an affine scope and an automatic allocation scope, as the body
of a function is: its arguments are valid affine symbols, and its allocas
are freed when it exits.

# Example

```mlir
%r:2 = \"enzymexla.jit_region\"(%a, %b) <{
  output_operand_aliases = [
    #stablehlo.output_operand_alias<output_tuple_indices = [0],
                                    operand_index = 0,
                                    operand_tuple_indices = []>,
    #stablehlo.output_operand_alias<output_tuple_indices = [1],
                                    operand_index = 1,
                                    operand_tuple_indices = []>
  ]
}> ({
^bb0(%ma: memref<4xf32, 1>, %mb: memref<4xf32, 1>):
  ...
  \"enzymexla.jit_region_yield\"() : () -> ()
}) : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
```
"""
function jit_region(
    inputs::Vector{Value};
    result_0::Vector{IR.Type},
    operand_layouts=nothing,
    operand_attrs=nothing,
    arg_attrs=nothing,
    result_attrs=nothing,
    output_operand_aliases=nothing,
    xla_side_effect_free=nothing,
    body::Region,
    location=Location(),
)
    op_ty_results = IR.Type[result_0...,]
    operands = Value[inputs...,]
    owned_regions = Region[body,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(operand_layouts) &&
        push!(attributes, NamedAttribute("operand_layouts", operand_layouts))
    !isnothing(operand_attrs) &&
        push!(attributes, NamedAttribute("operand_attrs", operand_attrs))
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(result_attrs) &&
        push!(attributes, NamedAttribute("result_attrs", result_attrs))
    !isnothing(output_operand_aliases) &&
        push!(attributes, NamedAttribute("output_operand_aliases", output_operand_aliases))
    !isnothing(xla_side_effect_free) &&
        push!(attributes, NamedAttribute("xla_side_effect_free", xla_side_effect_free))

    return create_operation(
        "enzymexla.jit_region",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function jit_region_yield(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.jit_region_yield",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`special_jinc`

Computes the jinc function, also known as the sombrero or besinc function.
It is defined as J1(pi*x) / (2*x) where J1 is the Bessel function of the
first kind of order 1. At x=0, the function evaluates to pi/4.
"""
function special_jinc(x::Value; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[x,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.jinc",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function kernel_call(
    gridx::Value,
    gridy::Value,
    gridz::Value,
    blockx::Value,
    blocky::Value,
    blockz::Value,
    shmem::Value,
    clusterx=nothing::Union{Nothing,Value};
    clustery=nothing::Union{Nothing,Value},
    clusterz=nothing::Union{Nothing,Value},
    inputs::Vector{Value},
    result_0::Vector{IR.Type},
    fn,
    backend_config=nothing,
    operand_layouts=nothing,
    arg_attrs=nothing,
    res_attrs=nothing,
    output_operand_aliases=nothing,
    xla_side_effect_free=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result_0...,]
    operands = Value[gridx, gridy, gridz, blockx, blocky, blockz, shmem, inputs...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("fn", fn),]
    !isnothing(clusterx) && push!(operands, clusterx)
    !isnothing(clustery) && push!(operands, clustery)
    !isnothing(clusterz) && push!(operands, clusterz)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            Int(!isnothing(clusterx)),
            Int(!isnothing(clustery)),
            Int(!isnothing(clusterz)),
            length(inputs),
        ]),
    )
    !isnothing(backend_config) &&
        push!(attributes, NamedAttribute("backend_config", backend_config))
    !isnothing(operand_layouts) &&
        push!(attributes, NamedAttribute("operand_layouts", operand_layouts))
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(res_attrs) && push!(attributes, NamedAttribute("res_attrs", res_attrs))
    !isnothing(output_operand_aliases) &&
        push!(attributes, NamedAttribute("output_operand_aliases", output_operand_aliases))
    !isnothing(xla_side_effect_free) &&
        push!(attributes, NamedAttribute("xla_side_effect_free", xla_side_effect_free))

    return create_operation(
        "enzymexla.kernel_call",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function math_lgamma(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.lgamma",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function linalg_lu(
    input::Value;
    output::IR.Type,
    pivots::IR.Type,
    permutation::IR.Type,
    info::IR.Type,
    location=Location(),
)
    op_ty_results = IR.Type[output, pivots, permutation, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.linalg.lu",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_allreduce(
    sendbuf::Value,
    inbuf::Value,
    count::Value;
    outbuf::IR.Type,
    datatype,
    op,
    location=Location(),
)
    op_ty_results = IR.Type[outbuf,]
    operands = Value[sendbuf, inbuf, count]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("datatype", datatype), NamedAttribute("op", op)
    ]

    return create_operation(
        "enzymexla.mpi.allreduce",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_barrier(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.mpi.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_bcast(
    inbuf::Value, count::Value, root::Value; outbuf::IR.Type, datatype, location=Location()
)
    op_ty_results = IR.Type[outbuf,]
    operands = Value[inbuf, count, root]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("datatype", datatype),]

    return create_operation(
        "enzymexla.mpi.bcast",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_comm_rank(; rank::IR.Type, location=Location())
    op_ty_results = IR.Type[rank,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.mpi.comm_rank",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_comm_size(; size::IR.Type, location=Location())
    op_ty_results = IR.Type[size,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.mpi.comm_size",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_irecv(
    inbuf::Value,
    count::Value,
    source::Value,
    tag::Value;
    outbuf::IR.Type,
    request::IR.Type,
    datatype,
    location=Location(),
)
    op_ty_results = IR.Type[outbuf, request]
    operands = Value[inbuf, count, source, tag]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("datatype", datatype),]

    return create_operation(
        "enzymexla.mpi.irecv",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_isend(
    buf::Value,
    count::Value,
    dest::Value,
    tag::Value;
    request::IR.Type,
    datatype,
    location=Location(),
)
    op_ty_results = IR.Type[request,]
    operands = Value[buf, count, dest, tag]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("datatype", datatype),]

    return create_operation(
        "enzymexla.mpi.isend",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_recv(
    inbuf::Value,
    count::Value,
    source::Value,
    tag::Value;
    outbuf::IR.Type,
    datatype,
    location=Location(),
)
    op_ty_results = IR.Type[outbuf,]
    operands = Value[inbuf, count, source, tag]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("datatype", datatype),]

    return create_operation(
        "enzymexla.mpi.recv",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_send(
    buf::Value, count::Value, dest::Value, tag::Value; datatype, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[buf, count, dest, tag]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("datatype", datatype),]

    return create_operation(
        "enzymexla.mpi.send",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_wait(request::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[request,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.mpi.wait",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mpi_waitall(count::Value, request::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[count, request]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.mpi.waitall",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`memcpy2d`

The `enzymexla.memcpy2d` operation copies a 2D region from one memref to another.
"""
function memcpy2d(
    asyncDependencies::Vector{Value},
    target::Value,
    dpitch::Value,
    source::Value,
    spitch::Value,
    width::Value,
    height::Value;
    asyncToken=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[asyncDependencies..., target, dpitch, source, spitch, width, height]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(asyncToken) && push!(op_ty_results, asyncToken)

    return create_operation(
        "enzymexla.memcpy2d",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`memcpy`

The `gpu.memcpy` operation copies the content of one memref to another.

The op does not execute before all async dependencies have finished
executing.

If the `async` keyword is present, the op is executed asynchronously (i.e.
it does not block until the execution has finished on the device). In
that case, it returns a !gpu.async.token.

# Example

```mlir
%token = gpu.memcpy async [%dep] %dst, %src : memref<?xf32, 1>, memref<?xf32>
```
"""
function memcpy(
    asyncDependencies::Vector{Value},
    target::Value,
    source::Value,
    size::Value;
    asyncToken=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[asyncDependencies..., target, source, size]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(asyncToken) && push!(op_ty_results, asyncToken)

    return create_operation(
        "enzymexla.memcpy",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function memref2pointer(source::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.memref2pointer",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`memset`

The `enzymexla.memset` operation fills the content of a memref with a value.
"""
function memset(
    asyncDependencies::Vector{Value},
    target::Value,
    value::Value,
    count::Value;
    asyncToken=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[asyncDependencies..., target, value, count]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(asyncToken) && push!(op_ty_results, asyncToken)

    return create_operation(
        "enzymexla.memset",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`multi_pad`

MultiPad operation produces multiple padded versions of the input tensor.
Given dimension=D and amount=A, it produces A + 1 results.
The i-th result corresponds to padding along dimension D by:
- Low side: i
- High side: A - i
Other dimensions are not padded.
"""
function multi_pad(
    operand::Value,
    padding_value::Value;
    results::Vector{IR.Type},
    dimension,
    amount,
    location=Location(),
)
    op_ty_results = IR.Type[results...,]
    operands = Value[operand, padding_value]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("dimension", dimension), NamedAttribute("amount", amount)
    ]

    return create_operation(
        "enzymexla.multi_pad",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`multi_rotate`

MultiRotate operation produces multiple rotated versions of the input tensor.
Given left_amount=L and right_amount=R, it produces L+R+1 results:
- L results for left rotations (from L to 1)
- 1 result for no rotation (amount=0)
- R results for right rotations (from 1 to R)

For example, with left_amount=2 and right_amount=2:
results[0] = rotate left by 2
results[1] = rotate left by 1
results[2] = no rotation (amount=0)
results[3] = rotate right by 1
results[4] = rotate right by 2
"""
function multi_rotate(
    operand::Value;
    results::Vector{IR.Type},
    dimension,
    left_amount,
    right_amount,
    location=Location(),
)
    op_ty_results = IR.Type[results...,]
    operands = Value[operand,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("dimension", dimension),
        NamedAttribute("left_amount", left_amount),
        NamedAttribute("right_amount", right_amount),
    ]

    return create_operation(
        "enzymexla.multi_rotate",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`multi_slice`

MultiSlice operation produces multiple slice versions of the input tensor.
Given amount=N, it produces N+1 results:
- Result 0 is the slice at the base start/limit indices
- Result i is the slice shifted by i along the specified dimension

The slice parameters (start_indices, limit_indices, strides) define the first slice.
Each subsequent result is offset by +1 along the specified dimension.

To achieve the old left/right semantics: if you previously had left_amount=L and
right_amount=R, set amount=L+R and shift start_indices[dim] left by L.
"""
function multi_slice(
    operand::Value;
    results::Vector{IR.Type},
    start_indices,
    limit_indices,
    strides,
    dimension,
    amount,
    location=Location(),
)
    op_ty_results = IR.Type[results...,]
    operands = Value[operand,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("start_indices", start_indices),
        NamedAttribute("limit_indices", limit_indices),
        NamedAttribute("strides", strides),
        NamedAttribute("dimension", dimension),
        NamedAttribute("amount", amount),
    ]

    return create_operation(
        "enzymexla.multi_slice",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function noop(blockDims::Vector{Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[blockDims...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.noop",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_orgqr`

This operation is modeled after LAPACK\'s *ORGQR/*UNGQR routines.
"""
function lapack_orgqr(input::Value, tau::Value; output::IR.Type, location=Location())
    op_ty_results = IR.Type[output,]
    operands = Value[input, tau]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.lapack.orgqr",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_ormqr`

This operation is modeled after LAPACK\'s *ORMQR routines.
"""
function lapack_ormqr(
    A::Value,
    tau::Value,
    C::Value;
    output::IR.Type,
    side,
    transpose=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[output,]
    operands = Value[A, tau, C]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("side", side),]
    !isnothing(transpose) && push!(attributes, NamedAttribute("transpose", transpose))

    return create_operation(
        "enzymexla.lapack.ormqr",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`piecewise_select`

For coordinates that fit inside any of the boxes defined by the attribute,
the result contains the element from the first operand, for other coordinates,
it contains the element from the second operand.
"""
function piecewise_select(
    whenInBox::Value,
    whenOutOfBox::Value;
    result=nothing::Union{Nothing,IR.Type},
    boxes,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[whenInBox, whenOutOfBox]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("boxes", boxes),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.piecewise_select",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function pointer2memref(source::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.pointer2memref",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function polygeist_yield(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.polygeist_yield",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_potrf`

`input` has shape [..., n, n] and `info` has shape [...], with the status of
each matrix.
"""
function lapack_potrf(
    input::Value; output::IR.Type, info::IR.Type, uplo, location=Location()
)
    op_ty_results = IR.Type[output, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("uplo", uplo),]

    return create_operation(
        "enzymexla.lapack.potrf",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`linalg_qr`

This operation computes the QR factorization of a matrix using Householder
reflections. Mathematically, it decomposes A into the product of an
orthogonal (unitary if complex) matrix Q and an upper triangular matrix R,
such that A = QR.

If A has size m x n and m > n, Q is an m x n isometric matrix. If m < n, R
will be a m x n trapezoidal matrix.

This operation is modeled after the mathematical formulation of the QR
factorization, and not after LAPACK\'s compact formats.
"""
function linalg_qr(input::Value; Q::IR.Type, R::IR.Type, info::IR.Type, location=Location())
    op_ty_results = IR.Type[Q, R, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.linalg.qr",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`math_rcp_approx_ftz`

Carries the semantics of `llvm.nvvm.rcp.approx.ftz.f` and
`llvm.nvvm.rcp.approx.ftz.d`.
"""
function math_rcp_approx_ftz(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.rcp_approx_ftz",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function math_relu(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.relu",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`rotate`

Performs a left rotation (circular shift) along `dimension` by `amount` elements.
Elements are shifted left, with the first `amount` elements wrapping around to the end.

i.e.:
```
rotate([a, b, c, d, e], amount=2, dimension=0) → [c, d, e, a, b]
```
"""
function rotate(
    operand::Value;
    result=nothing::Union{Nothing,IR.Type},
    amount,
    dimension,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[operand,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("amount", amount), NamedAttribute("dimension", dimension)
    ]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.rotate",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function linalg_svd(
    input::Value;
    U::IR.Type,
    S::IR.Type,
    Vt::IR.Type,
    info::IR.Type,
    full=nothing,
    algorithm=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[U, S, Vt, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(full) && push!(attributes, NamedAttribute("full", full))
    !isnothing(algorithm) && push!(attributes, NamedAttribute("algorithm", algorithm))

    return create_operation(
        "enzymexla.linalg.svd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`math_selu`

Scaled exponential linear unit, with the self-normalizing constants of
Klambauer et al. (2017):

  selu(x) = lambda * x                    if x > 0
          = lambda * alpha * (exp(x) - 1) otherwise

where lambda = 1.0507009873554805 and alpha = 1.6732632423543772.
"""
function math_selu(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.selu",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function math_sinc(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.sinc",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function math_softplus(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.softplus",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_sphericalbesselj(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.sphericalbesselj",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function special_sphericalbessely(
    nu::Value, z::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[nu, z]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "enzymexla.special.sphericalbessely",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function stream2token(source::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.stream2token",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function subindex(source::Value, index::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[source, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.subindex",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lapack_syevd`

This operation is modeled after LAPACK\'s *SYEVD routines. It decomposes a
symmetric matrix A of shape [..., n, n] as A = V * diag(W) * V^T.

`eigenvalues` has shape [..., n], in ascending order. The columns of
`eigenvectors` are the orthonormal eigenvectors; its contents are
unspecified if `compute_eigenvectors` is false. `info` has shape [...] and
is non-zero for the matrices whose decomposition failed.

Only the triangle of `input` selected by `uplo` is read.
"""
function lapack_syevd(
    input::Value;
    eigenvalues::IR.Type,
    eigenvectors::IR.Type,
    info::IR.Type,
    uplo,
    compute_eigenvectors=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[eigenvalues, eigenvectors, info]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("uplo", uplo),]
    !isnothing(compute_eigenvectors) &&
        push!(attributes, NamedAttribute("compute_eigenvectors", compute_eigenvectors))

    return create_operation(
        "enzymexla.lapack.syevd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`blas_symm`

C := alpha*A*B + beta*C, or C := alpha*B*A + beta*C, where alpha and beta are scalars,  A is a symmetric matrix\"
"""
function blas_symm(
    A::Value,
    B::Value,
    C::Value,
    alpha::Value,
    beta::Value;
    output::IR.Type,
    side,
    uplo,
    precision_config=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[output,]
    operands = Value[A, B, C, alpha, beta]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("side", side), NamedAttribute("uplo", uplo)]
    !isnothing(precision_config) &&
        push!(attributes, NamedAttribute("precision_config", precision_config))

    return create_operation(
        "enzymexla.blas.symm",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`blas_syrk`

C_out := alpha*A*A^T + beta*C, or C_out := alpha*A^T*A + beta*C, where alpha and beta
are scalars. C must be a n x n symmetric matrix.

`output_uplo` determines which part of `C_out` is populated. Accessing the values in
the non-`output_uplo` part of the matrix is undefined behavior.

LAPACK/BLAS routines typically require a single `uplo` attribute and it is implicitly
assumed that the output `uplo` corresponds to the input `uplo`. This means the burden
lies on the user to manually copy data if they need to access the other half of the
matrix. By specifying the `output_uplo` we can perform transformations that analyze the
entire dataflow, and avoid computing/copying half of the tensor all together. Generally,
it is recommended to set this attribute to `enzymexla::LapackUplo::F`, and our passes
will automatically refine this to minimize data copies.
"""
function blas_syrk(
    A::Value,
    C::Value,
    alpha::Value,
    beta::Value;
    output::IR.Type,
    uplo,
    output_uplo,
    transpose=nothing,
    precision_config=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[output,]
    operands = Value[A, C, alpha, beta]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("uplo", uplo), NamedAttribute("output_uplo", output_uplo)
    ]
    !isnothing(transpose) && push!(attributes, NamedAttribute("transpose", transpose))
    !isnothing(precision_config) &&
        push!(attributes, NamedAttribute("precision_config", precision_config))

    return create_operation(
        "enzymexla.blas.syrk",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function math_tgamma(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.math.tgamma",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`temp_alloc`

Declares uninitialized, statically shaped device storage allocated when
the module is initialized and freed when it is finalized. The declaration
must be private. Uses retrieve the allocation with `get_global_temp`;
accessing it does not allocate new storage.

The allocation belongs to the module\'s XLA runtime. Its contents are
mutable and shared by all uses, so callers must synchronize overlapping
accesses. The first write and subsequent updates remain explicit copies.
This operation does not move copies or computations across calls or loops.
Lowering currently requires an XLA backend and C-style memrefs.

# Example
```mlir
enzymexla.temp_alloc \"private\" @bound : memref<i32, 1>
```
"""
function temp_alloc(; sym_name, sym_visibility=nothing, type, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name), NamedAttribute("type", type)
    ]
    !isnothing(sym_visibility) &&
        push!(attributes, NamedAttribute("sym_visibility", sym_visibility))

    return create_operation(
        "enzymexla.temp_alloc",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`linalg_tridiagonal_solve`
Computes the solution of a tridiagonal linear system.
  Parameters:
  dl: A batch of vectors with shape [..., m]. The lower diagonal of A:
    dl[i] := A[i, i-1] for i in [0,m). Note that dl[0] = 0.
  d: A batch of vectors with shape [..., m]. The middle diagonal of A:
    d[i]  := A[i, i] for i in [0,m).
  du: A batch of vectors with shape [..., m]. The upper diagonal of A:
    du[i] := A[i, i+1] for i in [0,m). Note that du[m-1] = 0.
  b: Right hand side matrix with shape [..., m, nrhs].

  Returns the solution X with the same shape as b, and info with shape [...],
  which is non-zero for the systems that could not be solved.
"""
function linalg_tridiagonal_solve(
    dl::Value, d::Value, du::Value, B::Value; X::IR.Type, info::IR.Type, location=Location()
)
    op_ty_results = IR.Type[X, info]
    operands = Value[dl, d, du, B]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "enzymexla.linalg.tridiagonal_solve",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`blas_trmm`

B := alpha * op(A) x B, or B := alpha * B x op(A), where alpha is a scalar,
B is a m x n matrix, A is a unit, or non-unit, upper or lower triangular
matrix, and op(A) is one of op(A) = A, or op(A) = A^T or A^H.
"""
function blas_trmm(
    A::Value,
    B::Value,
    alpha::Value;
    output::IR.Type,
    side,
    uplo,
    transpose,
    unit_diagonal=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[output,]
    operands = Value[A, B, alpha]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("side", side),
        NamedAttribute("uplo", uplo),
        NamedAttribute("transpose", transpose),
    ]
    !isnothing(unit_diagonal) &&
        push!(attributes, NamedAttribute("unit_diagonal", unit_diagonal))

    return create_operation(
        "enzymexla.blas.trmm",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`blas_trsm`

Solves op(A) * X = alpha * B, or X * op(A) = alpha * B, where alpha is a scalar,
X and B are m x n matrices, A is a unit, or non-unit, upper or lower triangular
matrix, and op(A) is one of op(A) = A, or op(A) = A^T or A^H.
"""
function blas_trsm(
    alpha::Value,
    A::Value,
    B::Value;
    output::IR.Type,
    side,
    uplo,
    transa,
    unit_diagonal=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[output,]
    operands = Value[alpha, A, B]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("side", side),
        NamedAttribute("uplo", uplo),
        NamedAttribute("transa", transa),
    ]
    !isnothing(unit_diagonal) &&
        push!(attributes, NamedAttribute("unit_diagonal", unit_diagonal))

    return create_operation(
        "enzymexla.blas.trsm",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function typeAlign(; result::IR.Type, source, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("source", source),]

    return create_operation(
        "enzymexla.typeAlign",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function update_without_corners(
    operand::Value,
    update::Value;
    result=nothing::Union{Nothing,IR.Type},
    dimensionX,
    x1,
    x2,
    dimensionY,
    y1,
    y2,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[operand, update]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("dimensionX", dimensionX),
        NamedAttribute("x1", x1),
        NamedAttribute("x2", x2),
        NamedAttribute("dimensionY", dimensionY),
        NamedAttribute("y1", y1),
        NamedAttribute("y2", y2),
    ]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.update_without_corners",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function wrap(
    operand::Value;
    result=nothing::Union{Nothing,IR.Type},
    lhs,
    rhs,
    dimension,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[operand,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("lhs", lhs),
        NamedAttribute("rhs", rhs),
        NamedAttribute("dimension", dimension),
    ]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "enzymexla.wrap",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`xla_wrapper`

Calls a raised function whose input/output pairs represent device buffers.
The corresponding function result replaces each buffer\'s contents. Trailing
specialized scalar inputs are compile-time values rather than device buffers.
"""
function xla_wrapper(
    inputs::Vector{Value};
    fn,
    arg_attrs=nothing,
    res_attrs=nothing,
    num_specialized=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[inputs...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("fn", fn),]
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(res_attrs) && push!(attributes, NamedAttribute("res_attrs", res_attrs))
    !isnothing(num_specialized) &&
        push!(attributes, NamedAttribute("num_specialized", num_specialized))

    return create_operation(
        "enzymexla.xla_wrapper",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

end # enzymexla
