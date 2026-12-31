function reduce_window(
    f, x::AnyTracedRArray{T,N}; init, dilation, kernel_size, padding, stride
) where {T,N}
    output_spatial_shapes = map(1:(N - 2)) do i
        K = kernel_size[i]
        pl, pr = padding[2i - 1], padding[2i]
        d = dilation[i]
        s = stride[i]

        return (size(x, i) + pl + pr - d * (K - 1) - 1) ÷ s + 1
    end

    padding = collect(Int64, reshape([padding..., 0, 0, 0, 0], (2, N))')

    return @opcall(
        reduce_window(
            f,
            [materialize_traced_array(x)],
            [@opcall(constant(T(init)))];
            window_dimensions=[kernel_size..., 1, 1],
            window_strides=[stride..., 1, 1],
            window_dilations=[dilation..., 1, 1],
            padding_low=padding[:, 1],
            padding_high=padding[:, 2],
            output_shape=Int[output_spatial_shapes..., size(x, N - 1), size(x, N)],
            base_dilations=ones(Int, N),
        )
    )[1]
end

function upsample_linear(
    x::AnyTracedRArray{T,3}, out_size::Tuple{Int}, rwidth, align_corners::Bool
) where {T}
    W, _, _ = size(x)

    out_idxs = @opcall iota(Int32, [out_size[1]]; iota_dimension=1)
    iw0, iw1, w0_λ, w1_λ = source_idx_and_λ(rwidth, out_idxs, align_corners, W)

    x0 = x[iw0, :, :]
    x1 = x[iw1, :, :]

    return w0_λ .* x0 .+ w1_λ .* x1
end

function upsample_linear(
    x::AnyTracedRArray{T,4}, out_size::Tuple{Int,Int}, rwidth, rheight, align_corners::Bool
) where {T}
    W, H, _, _ = size(x)

    out_width = @opcall iota(Int32, [out_size[1]]; iota_dimension=1)
    out_height = @opcall iota(Int32, [out_size[2]]; iota_dimension=1)

    iw0, iw1, w0_λ, w1_λ = source_idx_and_λ(rwidth, out_width, align_corners, W)
    ih0, ih1, h0_λ, h1_λ = source_idx_and_λ(rheight, out_height, align_corners, H)

    w0_λ, w1_λ = reshape(w0_λ, (:, 1, 1, 1)), reshape(w1_λ, (:, 1, 1, 1))
    h0_λ, h1_λ = reshape(h0_λ, (1, :, 1, 1)), reshape(h1_λ, (1, :, 1, 1))

    x00 = x[iw0, ih0, :, :]
    x10 = x[iw1, ih0, :, :]
    x01 = x[iw0, ih1, :, :]
    x11 = x[iw1, ih1, :, :]

    return h0_λ .* (w0_λ .* x00 .+ w1_λ .* x10) .+ h1_λ .* (w0_λ .* x01 .+ w1_λ .* x11)
end

function upsample_linear(
    x::AnyTracedRArray{T,5},
    out_size::Tuple{Int,Int,Int},
    rwidth,
    rheight,
    rdepth,
    align_corners::Bool,
) where {T}
    W, H, D, _, _ = size(x)

    out_width = @opcall iota(Int32, [out_size[1]]; iota_dimension=1)
    out_height = @opcall iota(Int32, [out_size[2]]; iota_dimension=1)
    out_depth = @opcall iota(Int32, [out_size[3]]; iota_dimension=1)

    iw0, iw1, w0_λ, w1_λ = source_idx_and_λ(rwidth, out_width, align_corners, W)
    ih0, ih1, h0_λ, h1_λ = source_idx_and_λ(rheight, out_height, align_corners, H)
    id0, id1, d0_λ, d1_λ = source_idx_and_λ(rdepth, out_depth, align_corners, D)

    w0_λ = reshape(w0_λ, (:, 1, 1, 1))
    w1_λ = reshape(w1_λ, (:, 1, 1, 1))
    h0_λ = reshape(h0_λ, (1, :, 1, 1))
    h1_λ = reshape(h1_λ, (1, :, 1, 1))
    d0_λ = reshape(d0_λ, (1, 1, :, 1))
    d1_λ = reshape(d1_λ, (1, 1, :, 1))

    x000 = x[iw0, ih0, id0, :, :]
    x100 = x[iw1, ih0, id0, :, :]
    x010 = x[iw0, ih1, id0, :, :]
    x110 = x[iw1, ih1, id0, :, :]

    x001 = x[iw0, ih0, id1, :, :]
    x101 = x[iw1, ih0, id1, :, :]
    x011 = x[iw0, ih1, id1, :, :]
    x111 = x[iw1, ih1, id1, :, :]

    return (
        (
            d0_λ .* (
                h0_λ .* (w0_λ .* x000 .+ w1_λ .* x100) .+
                h1_λ .* (w0_λ .* x010 .+ w1_λ .* x110)
            )
        ) .+ (
            d1_λ .* (
                h0_λ .* (w0_λ .* x001 .+ w1_λ .* x101) .+
                h1_λ .* (w0_λ .* x011 .+ w1_λ .* x111)
            )
        )
    )
end

@inline function source_idx_and_λ(
    ratio::T, out_idx::AbstractVector, align::Bool, in_width::Int
) where {T}
    real_index = ifelse(
        align, ratio .* out_idx, max.(zero(T), ratio .* (out_idx .+ T(0.5)) .- T(0.5))
    )

    iw0 = Base.Fix1(floor, Int).(real_index)
    offset = ifelse.(iw0 .< in_width - 1, 1, 0)
    iw1 = iw0 .+ offset .+ 1

    w1lambda = real_index .- iw0
    w0lambda = one(T) .- w1lambda
    return iw0 .+ 1, iw1, w0lambda, w1lambda
end

# Below `RESAMPLE_DENSE_THRESHOLD` elements in the `m × n` weight matrix, lowering
# `NNlib._resample` to a single `dot_general` avoids `stablehlo.scatter` in reverse-mode AD
# and runs on matrix units. Above the threshold, sparse `stablehlo.gather` keeps constants
# and FLOPs linear in the number of taps instead of `O(m * n)`.
const RESAMPLE_DENSE_THRESHOLD = 65_536
const RESAMPLE_PERTAP_MAX_TAPS = 8

function _resample_dense(
    xm::TracedRArray{T,N}, d::Int, index, len, weight, ::Type{accT}
) where {T,N,accT}
    m = length(len)
    Wmat = zeros(eltype(weight), m, size(xm, d))
    @inbounds for i in 1:m, t in 1:len[i]
        Wmat[i, index[t, i]] += weight[t, i]
    end
    if accT !== T
        xm = @opcall convert(TracedRArray{accT,N}, xm)
    end
    W_traced = Reactant.promote_to(TracedRArray{accT,2}, Wmat)
    res = @opcall dot_general(
        xm,
        W_traced;
        contracting_dimensions=(Int64[d], Int64[2]),
        precision_config=Reactant.PrecisionConfig.HIGHEST,
        algorithm=nothing,
    )
    if d != N
        res = @opcall transpose(res, Int64[1:(d - 1)..., N, d:(N - 1)...])
    end
    return res
end

function _sanitize_resample_weights(index, len, weight, K::Int, n::Int)
    m = length(len)
    idxT = n <= typemax(Int32) ? Int32 : Int64
    idx = Matrix{idxT}(undef, K, m)
    w = zeros(eltype(weight), K, m)
    @inbounds for i in 1:m
        li = len[i]
        fallback = li > 0 ? index[1, i] : 1
        for t in 1:K
            if t <= li
                idx[t, i] = index[t, i]
                w[t, i] = weight[t, i]
            else
                idx[t, i] = fallback
            end
        end
    end
    return idx, w
end

function _resample_gather_pertap(
    xm::TracedRArray{T,N}, d::Int, idx::Matrix{idxT}, w::Matrix, ::Type{accT}
) where {T,N,idxT,accT}
    sz = size(xm)
    K, m = size(idx)
    out_sz_vec = Int64[i == d ? m : sz[i] for i in 1:N]
    offset_dims = Int64[1:(d - 1)..., (d + 1):N...]
    slice_sizes = Int64[i == d ? 1 : sz[i] for i in 1:N]

    acc = nothing
    for t in 1:K
        g = @opcall gather(
            xm,
            Reactant.promote_to(TracedRArray{idxT,1}, idx[t, :]);
            offset_dims,
            collapsed_slice_dims=Int64[d],
            operand_batching_dims=Int64[],
            start_indices_batching_dims=Int64[],
            start_index_map=Int64[d],
            index_vector_dim=Int64(2),
            slice_sizes,
        )
        if accT !== T
            g = @opcall convert(TracedRArray{accT,N}, g)
        end
        wt = @opcall broadcast_in_dim(
            Reactant.promote_to(TracedRArray{accT,1}, w[t, :]), Int64[d], out_sz_vec
        )
        term = @opcall multiply(g, wt)
        acc = acc === nothing ? term : @opcall add(acc, term)
    end
    return acc
end

function _resample_gather_2d(
    xm::TracedRArray{T,N}, d::Int, idx::Matrix{idxT}, w::Matrix, ::Type{accT}
) where {T,N,idxT,accT}
    sz = size(xm)
    offset_dims = Int64[1:(d - 1)..., (d + 2):(N + 1)...]
    slice_sizes = Int64[i == d ? 1 : sz[i] for i in 1:N]
    gathered = @opcall gather(
        xm,
        Reactant.promote_to(TracedRArray{idxT,2}, idx);
        offset_dims,
        collapsed_slice_dims=Int64[d],
        operand_batching_dims=Int64[],
        start_indices_batching_dims=Int64[],
        start_index_map=Int64[d],
        index_vector_dim=Int64(3),
        slice_sizes,
    )
    if accT !== T
        gathered = @opcall convert(TracedRArray{accT,N + 1}, gathered)
    end
    w_traced = Reactant.promote_to(TracedRArray{accT,2}, w)
    w_bcast = @opcall broadcast_in_dim(
        w_traced, Int64[d, d + 1], collect(Int64, size(gathered))
    )
    prod_arr = @opcall multiply(gathered, w_bcast)
    return @opcall reduce(prod_arr, @opcall(constant(zero(accT))), Int64[d], +)
end

function resample(x::AnyTracedRArray{T,N}, d::Int, index, len, weight) where {T,N}
    sz = size(x)
    m = length(len)
    out_sz = ntuple(i -> i == d ? m : sz[i], N)
    K = maximum(len; init=0)
    if any(iszero, out_sz) || K == 0
        return @opcall fill(zero(T), out_sz)
    end

    accT = promote_type(T, eltype(weight))
    xm = materialize_traced_array(x)
    use_dense = Int64(m) * Int64(sz[d]) <= RESAMPLE_DENSE_THRESHOLD

    res = if use_dense
        _resample_dense(xm, d, index, len, weight, accT)
    else
        idx, w = _sanitize_resample_weights(index, len, weight, K, sz[d])
        if K <= RESAMPLE_PERTAP_MAX_TAPS
            _resample_gather_pertap(xm, d, idx, w, accT)
        else
            _resample_gather_2d(xm, d, idx, w, accT)
        end
    end

    if !use_dense && any(iszero, len)
        nonzero = Reactant.promote_to(TracedRArray{Bool,1}, len .> 0)
        nonzero_bcast = @opcall broadcast_in_dim(nonzero, Int64[d], collect(Int64, out_sz))
        res = @opcall select(nonzero_bcast, res, @opcall(fill(zero(accT), out_sz)))
    end

    if accT !== T
        res = @opcall convert(TracedRArray{T,N}, res)
    end
    return res
end
