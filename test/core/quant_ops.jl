using Reactant, Test
using Reactant: MLIR, Ops, Enzyme

function ref_uniform_quant_dequant(
    x::AbstractArray{T}, scale, zero_point, bits::Int, signed::Bool; axis=nothing
) where {T}
    qmin = MLIR.IR.default_quant_min(signed, bits)
    qmax = MLIR.IR.default_quant_max(signed, bits)
    xf = Float32.(x)
    if axis === nothing
        s = Float32(scale)
        zp = Int32(zero_point)
        q = clamp.(round.(Int32, xf ./ s) .+ zp, qmin, qmax)
        return T.((Float32.(q .- zp)) .* s)
    else
        shape = ntuple(d -> d == axis ? size(x, axis) : 1, ndims(x))
        s = reshape(Float32.(scale isa Real ? fill(scale, size(x, axis)) : scale), shape)
        zp = reshape(
            Int32.(zero_point isa Integer ? fill(zero_point, size(x, axis)) : zero_point),
            shape,
        )
        q = clamp.(round.(Int32, xf ./ s) .+ zp, qmin, qmax)
        return T.((Float32.(q .- zp)) .* s)
    end
end

function ref_group_quantize(
    x::AbstractArray{T}, scale::AbstractArray, zero_point, axis::Int, group_size::Int,
    bits::Int, signed::Bool,
) where {T}
    qmin = MLIR.IR.default_quant_min(signed, bits)
    qmax = MLIR.IR.default_quant_max(signed, bits)
    n_groups = div(size(x, axis), group_size)
    gshape = (size(x)[1:(axis - 1)]..., group_size, n_groups, size(x)[(axis + 1):end]...)
    sshape = (size(x)[1:(axis - 1)]..., 1, n_groups, size(x)[(axis + 1):end]...)
    xg = reshape(x, gshape)
    sg = reshape(T.(scale), sshape)
    scaled = xg ./ sg
    if zero_point !== nothing
        zpg = reshape(T.(zero_point), sshape)
        scaled = scaled .+ zpg
    end
    q = clamp.(round.(Int32, scaled, RoundNearest), qmin, qmax)
    storageT = (bits == 8 && !signed) ? UInt8 : Int8
    return reshape(storageT.(q), size(x))
end

function ref_group_dequantize(
    q::AbstractArray{<:Integer}, scale::AbstractArray, zero_point, axis::Int,
    group_size::Int, output_type::Type,
)
    n_groups = div(size(q, axis), group_size)
    gshape = (size(q)[1:(axis - 1)]..., group_size, n_groups, size(q)[(axis + 1):end]...)
    sshape = (size(q)[1:(axis - 1)]..., 1, n_groups, size(q)[(axis + 1):end]...)
    qg = reshape(output_type.(q), gshape)
    if zero_point !== nothing
        zpg = reshape(output_type.(zero_point), sshape)
        qg = qg .- zpg
    end
    sg = reshape(output_type.(scale), sshape)
    return reshape(qg .* sg, size(q))
end

function ref_conv2d_nhwc(x, w; stride=(1, 1), pad=((0, 0), (0, 0)))
    N, H, W, Cin = size(x)
    KH, KW, KCin, Cout = size(w)
    @assert Cin == KCin
    OH = div(H + pad[1][1] + pad[1][2] - KH, stride[1]) + 1
    OW = div(W + pad[2][1] + pad[2][2] - KW, stride[2]) + 1
    y = zeros(Float32, N, OH, OW, Cout)
    for n in 1:N, oh in 1:OH, ow in 1:OW, oc in 1:Cout
        acc = 0.0f0
        for kh in 1:KH, kw in 1:KW, ic in 1:Cin
            ih = (oh - 1) * stride[1] + kh - pad[1][1]
            iw = (ow - 1) * stride[2] + kw - pad[2][1]
            if 1 <= ih <= H && 1 <= iw <= W
                acc += Float32(x[n, ih, iw, ic]) * Float32(w[kh, kw, ic, oc])
            end
        end
        y[n, oh, ow, oc] = acc
    end
    return y
end

function ref_conv2d_nchw(x, w; stride=(1, 1), pad=((0, 0), (0, 0)))
    x_nhwc = permutedims(x, (1, 3, 4, 2))
    w_hwio = permutedims(w, (3, 4, 2, 1))
    y_nhwc = ref_conv2d_nhwc(x_nhwc, w_hwio; stride, pad)
    return permutedims(y_nhwc, (1, 4, 2, 3))
end

@testset "Quantization Ops" begin
    @testset "uniform_quantize + uniform_dequantize roundtrip" begin
        # Non-square array to verify Julia dim indexing vs MLIR dim indexing
        x = Float32[
            0.12 -0.34 1.25 -2.41 0.87
            -0.56 0.78 -1.92 0.03 3.14
            1.67 -0.99 0.44 -1.11 0.21
        ]
        x_ra = Reactant.to_rarray(x)

        @testset "INT8 per-tensor symmetric & asymmetric" begin
            qdq_sym(x) = Ops.uniform_dequantize(Ops.uniform_quantize(x; scale=0.1, zero_point=0, bits=8, signed=true))
            @test Array(@jit(qdq_sym(x_ra))) ≈
                ref_uniform_quant_dequant(x, 0.1, 0, 8, true) atol = 1e-5

            qdq_asym(x) = Ops.uniform_dequantize(Ops.uniform_quantize(x; scale=0.05, zero_point=12, bits=8, signed=true))
            @test Array(@jit(qdq_asym(x_ra))) ≈
                ref_uniform_quant_dequant(x, 0.05, 12, 8, true) atol = 1e-5

            qdq_u8(x) = Ops.uniform_dequantize(Ops.uniform_quantize(x; scale=0.05, zero_point=40, bits=8, signed=false))
            @test Array(@jit(qdq_u8(x_ra))) ≈
                ref_uniform_quant_dequant(x, 0.05, 40, 8, false) atol = 1e-5
        end

        @testset "INT4 per-tensor symmetric & asymmetric" begin
            qdq_i4_sym(x) = Ops.uniform_dequantize(Ops.uniform_quantize(x; scale=0.25, zero_point=0, bits=4, signed=true))
            @test Array(@jit(qdq_i4_sym(x_ra))) ≈
                ref_uniform_quant_dequant(x, 0.25, 0, 4, true) atol = 1e-5

            qdq_u4_asym(x) = Ops.uniform_dequantize(Ops.uniform_quantize(x; scale=0.25, zero_point=3, bits=4, signed=false))
            @test Array(@jit(qdq_u4_asym(x_ra))) ≈
                ref_uniform_quant_dequant(x, 0.25, 3, 4, false) atol = 1e-5
        end

        @testset "Per-axis INT8 & INT4 (axis=1 and axis=2, scalar & vector)" begin
            scales_ax1 = [0.1, 0.2, 0.05]
            zps_ax1 = [-2, 0, 3]
            qdq_pa1(x) = Ops.uniform_dequantize(
                Ops.uniform_quantize(x; scale=scales_ax1, zero_point=zps_ax1, bits=8, signed=true, axis=1)
            )
            @test Array(@jit(qdq_pa1(x_ra))) ≈
                ref_uniform_quant_dequant(x, scales_ax1, zps_ax1, 8, true; axis=1) atol = 1e-5

            scales_ax2 = [0.25, 0.5, 0.125, 0.25, 0.5]
            zps_ax2 = [0, 1, -1, 2, 0]
            qdq_pa2(x) = Ops.uniform_dequantize(
                Ops.uniform_quantize(x; scale=scales_ax2, zero_point=zps_ax2, bits=4, signed=true, axis=2)
            )
            @test Array(@jit(qdq_pa2(x_ra))) ≈
                ref_uniform_quant_dequant(x, scales_ax2, zps_ax2, 4, true; axis=2) atol = 1e-5

            # Scalar scale / zero_point expanded along axis
            qdq_pa_scalar(x) = Ops.uniform_dequantize(
                Ops.uniform_quantize(x; scale=0.25, zero_point=1, bits=4, signed=true, axis=1)
            )
            @test Array(@jit(qdq_pa_scalar(x_ra))) ≈
                ref_uniform_quant_dequant(x, 0.25, 1, 4, true; axis=1) atol = 1e-5
        end

        @testset "Low-level MLIR.IR.Type overload & Float16 conversion" begin
            function qdq_lowlevel(x::Reactant.TracedRArray{Float32,N}) where {N}
                uq = MLIR.IR.UniformQuantizedType(
                    MLIR.IR.IntegerType(8), MLIR.IR.Type(Float32), 0.125, 0
                )
                return Ops.uniform_dequantize(Ops.uniform_quantize(x, uq))
            end
            @test Array(@jit(qdq_lowlevel(x_ra))) ≈
                ref_uniform_quant_dequant(x, 0.125, 0, 8, true) atol = 1e-5

            x_f16 = Float16.(x)
            x_f16_ra = Reactant.to_rarray(x_f16)
            qdq_f16(x) = Ops.uniform_dequantize(
                Ops.uniform_quantize(x; scale=0.125, zero_point=0, bits=8, signed=true);
                result_type=Float16,
            )
            res_f16 = Array(@jit(qdq_f16(x_f16_ra)))
            @test eltype(res_f16) == Float16
            @test Float32.(res_f16) ≈
                Float32.(ref_uniform_quant_dequant(Float32.(x_f16), 0.125, 0, 8, true)) atol = 1e-2
        end
    end

    @testset "Hybrid (weight-only) dot_general & quantized_matmul" begin
        a = Float32[
            0.5 -1.0 0.25 1.5
            -0.75 0.5 1.25 -0.25
            1.0 0.0 -0.5 0.75
        ]
        w = Float32[
            0.2 -0.4 0.6 -0.8 0.1
            -0.3 0.5 -0.1 0.4 0.7
            0.8 -0.2 0.3 -0.6 -0.5
            0.1 0.7 -0.9 0.2 0.3
        ]
        a_ra = Reactant.to_rarray(a)
        w_ra = Reactant.to_rarray(w)

        # INT8 per-tensor
        function hybrid_i8_pt(a, w)
            wq = Ops.uniform_quantize(w; scale=0.05, zero_point=0, bits=8, signed=true)
            return Ops.dot_general(a, wq; contracting_dimensions=([2], [1]))
        end
        w_i8_pt = ref_uniform_quant_dequant(w, 0.05, 0, 8, true)
        @test Array(@jit(hybrid_i8_pt(a_ra, w_ra))) ≈ a * w_i8_pt atol = 1e-4

        # INT8 per-axis along output cols (axis=2)
        w_scales = [0.02, 0.05, 0.04, 0.03, 0.06]
        function hybrid_i8_pa(a, w)
            wq = Ops.uniform_quantize(
                w; scale=w_scales, zero_point=0, bits=8, signed=true, axis=2
            )
            return Ops.dot_general(a, wq; contracting_dimensions=([2], [1]))
        end
        w_i8_pa = ref_uniform_quant_dequant(w, w_scales, 0, 8, true; axis=2)
        @test Array(@jit(hybrid_i8_pa(a_ra, w_ra))) ≈ a * w_i8_pa atol = 1e-4

        # INT4 per-tensor & per-axis
        function hybrid_i4_pt(a, w)
            wq = Ops.uniform_quantize(w; scale=0.125, zero_point=0, bits=4, signed=true)
            return Ops.dot_general(a, wq; contracting_dimensions=([2], [1]))
        end
        w_i4_pt = ref_uniform_quant_dequant(w, 0.125, 0, 4, true)
        @test Array(@jit(hybrid_i4_pt(a_ra, w_ra))) ≈ a * w_i4_pt atol = 1e-4

        w_scales_i4 = [0.125, 0.25, 0.125, 0.25, 0.125]
        function hybrid_i4_pa(a, w)
            return Ops.quantized_matmul(
                a, w; rhs_scale=w_scales_i4, rhs_zero_point=0, rhs_bits=4, rhs_axis=2
            )
        end
        w_i4_pa = ref_uniform_quant_dequant(w, w_scales_i4, 0, 4, true; axis=2)
        @test Array(@jit(hybrid_i4_pa(a_ra, w_ra))) ≈ a * w_i4_pa atol = 1e-4

        # Batched 3D quantized_matmul
        a3 = cat(a, 0.5f0 .* a; dims=3)
        w3 = cat(w, -w; dims=3)
        a3_ra = Reactant.to_rarray(a3)
        w3_ra = Reactant.to_rarray(w3)
        batched_hybrid(x, y) = Ops.quantized_matmul(x, y; rhs_scale=0.05, rhs_bits=8)
        res3 = Array(@jit(batched_hybrid(a3_ra, w3_ra)))
        @test size(res3) == (3, 5, 2)
        @test res3[:, :, 1] ≈ a * ref_uniform_quant_dequant(w, 0.05, 0, 8, true) atol = 1e-4
        @test res3[:, :, 2] ≈ (0.5f0 .* a) * ref_uniform_quant_dequant(-w, 0.05, 0, 8, true) atol = 1e-4
    end

    @testset "Full-quantized W8A8 & W4A4 dot_general" begin
        # Exact power-of-2 scales and small integers so quantized arithmetic is exact
        a = Float32[
            1.0 -2.0 3.0 -1.0
            0.5 1.5 -0.5 2.0
            -1.5 0.5 1.0 -0.5
        ]
        w = Float32[
            1.0 0.5 -1.0 0.0 0.5
            -0.5 1.0 0.5 -1.0 0.5
            0.5 -0.5 1.0 0.5 -1.0
            1.0 0.0 -0.5 1.0 0.5
        ]
        a_ra = Reactant.to_rarray(a)
        w_ra = Reactant.to_rarray(w)

        # W8A8 per-tensor
        function w8a8_pt(a, w)
            aq = Ops.uniform_quantize(a; scale=0.5, zero_point=0, bits=8, signed=true)
            wq = Ops.uniform_quantize(w; scale=0.5, zero_point=0, bits=8, signed=true)
            out_ty = MLIR.IR.UniformQuantizedType(
                MLIR.IR.IntegerType(8), MLIR.IR.Type(Float32), 0.25, 0
            )
            outq = Ops.dot_general(
                aq, wq; contracting_dimensions=([2], [1]), output_type=out_ty
            )
            return Ops.uniform_dequantize(outq)
        end
        @test Array(@jit(w8a8_pt(a_ra, w_ra))) ≈ a * w atol = 1e-4

        # W8A8 per-axis (rhs axis=2, output axis=2)
        w_scales = [0.5, 0.25, 0.5, 0.25, 0.5]
        out_scales = [0.25, 0.125, 0.25, 0.125, 0.25]
        function w8a8_pa(a, w)
            return Ops.quantized_dot_general(
                a,
                w;
                contracting_dimensions=([2], [1]),
                lhs_scale=0.5,
                lhs_bits=8,
                rhs_scale=w_scales,
                rhs_bits=8,
                rhs_axis=2,
                output_scale=out_scales,
                output_bits=8,
                output_axis=2,
                dequantize_output=true,
            )
        end
        @test Array(@jit(w8a8_pa(a_ra, w_ra))) ≈ a * w atol = 1e-4

        # W4A4 per-tensor & per-axis
        a4 = Float32[
            1.0 -1.0 0.5 0.0
            0.5 1.0 -0.5 0.5
        ]
        w4 = Float32[
            1.0 0.5 -0.5
            0.5 -1.0 0.5
            -0.5 0.5 1.0
            0.0 0.5 -0.5
        ]
        a4_ra = Reactant.to_rarray(a4)
        w4_ra = Reactant.to_rarray(w4)

        function w4a4_pt(a, w)
            aq = Ops.uniform_quantize(a; scale=0.5, zero_point=0, bits=4, signed=true)
            wq = Ops.uniform_quantize(w; scale=0.5, zero_point=0, bits=4, signed=true)
            out_ty = MLIR.IR.UniformQuantizedType(
                MLIR.IR.IntegerType(4), MLIR.IR.Type(Float32), 0.25, 0
            )
            outq = Ops.dot_general(
                aq, wq; contracting_dimensions=([2], [1]), output_type=out_ty
            )
            return Ops.uniform_dequantize(outq)
        end
        expected_w4a4_pt = ref_uniform_quant_dequant(a4 * w4, 0.25, 0, 4, true)
        @test Array(@jit(w4a4_pt(a4_ra, w4_ra))) ≈ expected_w4a4_pt atol = 1e-4

        a4_pa = Float32[
            1.0 -1.0 0.0 0.0
            0.5 1.0 -0.5 0.0
        ]
        w4_pa = Float32[
            0.5 0.25 -0.5
            -0.5 -0.25 0.5
            0.5 0.25 0.5
            0.0 0.0 0.0
        ]
        a4_pa_ra = Reactant.to_rarray(a4_pa)
        w4_pa_ra = Reactant.to_rarray(w4_pa)
        w4_scales = [0.5, 0.25, 0.5]
        out4_scales = [0.5, 0.25, 0.5]
        function w4a4_pa(a, w)
            return Ops.quantized_matmul(
                a,
                w;
                lhs_scale=0.5,
                lhs_bits=4,
                rhs_scale=w4_scales,
                rhs_bits=4,
                rhs_axis=2,
                output_scale=out4_scales,
                output_bits=4,
                output_axis=2,
                dequantize_output=true,
            )
        end
        expected_w4a4_pa = ref_uniform_quant_dequant(
            a4_pa * w4_pa, out4_scales, 0, 4, true; axis=2
        )
        @test Array(@jit(w4a4_pa(a4_pa_ra, w4_pa_ra))) ≈ expected_w4a4_pa atol = 1e-4
    end

    @testset "Hybrid & Full-quantized convolution (NHWC & NCHW)" begin
        # NHWC: input (1, 4, 4, 2), kernel (2, 2, 2, 3) -> output (1, 3, 3, 3)
        x_nhwc = Float32[
            0.25 * ((n + h + w + c) % 5 - 2)
            for n in 1:1, h in 1:4, w in 1:4, c in 1:2
        ]
        k_hwio = Float32[
            0.5 * ((kh + kw + ic + oc) % 3 - 1)
            for kh in 1:2, kw in 1:2, ic in 1:2, oc in 1:3
        ]
        x_nhwc_ra = Reactant.to_rarray(x_nhwc)
        k_hwio_ra = Reactant.to_rarray(k_hwio)

        k_scales = [0.05, 0.1, 0.25]
        function conv_hybrid_nhwc(x, k)
            kq = Ops.uniform_quantize(
                k; scale=k_scales, zero_point=0, bits=8, signed=true, axis=4
            )
            return Ops.convolution(
                Int64[1, 3, 3, 3],
                x,
                kq;
                input_batch_dim=1,
                input_feature_dim=4,
                input_spatial_dims=[2, 3],
                kernel_input_dim=3,
                kernel_output_dim=4,
                kernel_spatial_dims=[1, 2],
                output_batch_dim=1,
                output_feature_dim=4,
                output_spatial_dims=[2, 3],
                padding=Int64[0 0; 0 0],
                feature_group_count=1,
                batch_group_count=1,
            )
        end
        k_deq = ref_uniform_quant_dequant(k_hwio, k_scales, 0, 8, true; axis=4)
        @test Array(@jit(conv_hybrid_nhwc(x_nhwc_ra, k_hwio_ra))) ≈
            ref_conv2d_nhwc(x_nhwc, k_deq) atol = 1e-4

        function conv_full_nhwc(x, k)
            xq = Ops.uniform_quantize(x; scale=0.25, zero_point=0, bits=8, signed=true)
            kq = Ops.uniform_quantize(k; scale=0.25, zero_point=0, bits=8, signed=true)
            out_ty = MLIR.IR.UniformQuantizedType(
                MLIR.IR.IntegerType(8), MLIR.IR.Type(Float32), 0.125, 0
            )
            yq = Ops.convolution(
                Int64[1, 3, 3, 3],
                xq,
                kq;
                input_batch_dim=1,
                input_feature_dim=4,
                input_spatial_dims=[2, 3],
                kernel_input_dim=3,
                kernel_output_dim=4,
                kernel_spatial_dims=[1, 2],
                output_batch_dim=1,
                output_feature_dim=4,
                output_spatial_dims=[2, 3],
                padding=Int64[0 0; 0 0],
                feature_group_count=1,
                batch_group_count=1,
                output_type=out_ty,
            )
            return Ops.uniform_dequantize(yq)
        end
        @test Array(@jit(conv_full_nhwc(x_nhwc_ra, k_hwio_ra))) ≈
            ref_conv2d_nhwc(x_nhwc, k_hwio) atol = 1e-4

        # NCHW: input (1, 2, 4, 4), kernel OIHW (3, 2, 2, 2) -> output (1, 3, 3, 3)
        x_nchw = permutedims(x_nhwc, (1, 4, 2, 3))
        k_oihw = permutedims(k_hwio, (4, 3, 1, 2))
        x_nchw_ra = Reactant.to_rarray(x_nchw)
        k_oihw_ra = Reactant.to_rarray(k_oihw)

        function conv_hybrid_nchw(x, k)
            kq = Ops.uniform_quantize(
                k; scale=k_scales, zero_point=0, bits=8, signed=true, axis=1
            )
            return Ops.convolution(
                Int64[1, 3, 3, 3],
                x,
                kq;
                input_batch_dim=1,
                input_feature_dim=2,
                input_spatial_dims=[3, 4],
                kernel_input_dim=2,
                kernel_output_dim=1,
                kernel_spatial_dims=[3, 4],
                output_batch_dim=1,
                output_feature_dim=2,
                output_spatial_dims=[3, 4],
                padding=Int64[0 0; 0 0],
                feature_group_count=1,
                batch_group_count=1,
            )
        end
        @test Array(@jit(conv_hybrid_nchw(x_nchw_ra, k_oihw_ra))) ≈
            ref_conv2d_nchw(x_nchw, permutedims(k_deq, (4, 3, 1, 2))) atol = 1e-4

        function conv_full_nchw(x, k)
            xq = Ops.uniform_quantize(x; scale=0.25, zero_point=0, bits=8, signed=true)
            kq = Ops.uniform_quantize(k; scale=0.25, zero_point=0, bits=8, signed=true)
            out_ty = MLIR.IR.UniformQuantizedType(
                MLIR.IR.IntegerType(8), MLIR.IR.Type(Float32), 0.125, 0
            )
            yq = Ops.convolution(
                Int64[1, 3, 3, 3],
                xq,
                kq;
                input_batch_dim=1,
                input_feature_dim=2,
                input_spatial_dims=[3, 4],
                kernel_input_dim=2,
                kernel_output_dim=1,
                kernel_spatial_dims=[3, 4],
                output_batch_dim=1,
                output_feature_dim=2,
                output_spatial_dims=[3, 4],
                padding=Int64[0 0; 0 0],
                feature_group_count=1,
                batch_group_count=1,
                output_type=out_ty,
            )
            return Ops.uniform_dequantize(yq)
        end
        @test Array(@jit(conv_full_nchw(x_nchw_ra, k_oihw_ra))) ≈
            ref_conv2d_nchw(x_nchw, k_oihw) atol = 1e-4
    end

    @testset "Group-wise INT4 & INT8 quantize / dequantize / quantized_matmul" begin
        # K=64 (2 groups of group_size=32), N_out=8, M=4
        w = Float32[0.2 * sin(0.3 * i + 0.7 * j) for i in 1:64, j in 1:8]
        x = Float32[0.1 * cos(0.5 * i - 0.2 * j) for i in 1:4, j in 1:64]
        scale = Float32[0.05 + 0.01 * g + 0.005 * j for g in 1:2, j in 1:8]
        zp_i4 = Int8[g - 2 for g in 1:2, j in 1:8]
        zp_i8 = Int8[3 * g - 4 for g in 1:2, j in 1:8]

        w_ra = Reactant.to_rarray(w)
        x_ra = Reactant.to_rarray(x)
        scale_ra = Reactant.to_rarray(scale)
        zp_i4_ra = Reactant.to_rarray(zp_i4)
        zp_i8_ra = Reactant.to_rarray(zp_i8)

        # INT4 symmetric group_quantize + group_dequantize (group_size=32, axis=1)
        gq_i4_sym(w, s) = Ops.group_quantize(w, s, nothing; axis=1, group_size=32, bits=4, signed=true)
        gdq(q, s) = Ops.group_dequantize(q, s, nothing; axis=1, group_size=32, output_type=Float32)

        q_i4_sym_ra = @jit gq_i4_sym(w_ra, scale_ra)
        q_i4_sym_ref = ref_group_quantize(w, scale, nothing, 1, 32, 4, true)
        @test eltype(Array(q_i4_sym_ra)) == Int8
        @test Array(q_i4_sym_ra) == q_i4_sym_ref

        deq_i4_sym = Array(@jit(gdq(q_i4_sym_ra, scale_ra)))
        deq_i4_sym_ref = ref_group_dequantize(q_i4_sym_ref, scale, nothing, 1, 32, Float32)
        @test deq_i4_sym ≈ deq_i4_sym_ref atol = 1e-5

        # INT4 asymmetric group_quantize + group_dequantize + quantized_matmul
        gq_i4_asym(w, s, zp) = Ops.group_quantize(w, s, zp; axis=1, group_size=32, bits=4, signed=true)
        gdq_asym(q, s, zp) = Ops.group_dequantize(q, s, zp; axis=1, group_size=32, output_type=Float32)

        q_i4_asym_ra = @jit gq_i4_asym(w_ra, scale_ra, zp_i4_ra)
        q_i4_asym_ref = ref_group_quantize(w, scale, zp_i4, 1, 32, 4, true)
        @test Array(q_i4_asym_ra) == q_i4_asym_ref

        deq_i4_asym_ref = ref_group_dequantize(q_i4_asym_ref, scale, zp_i4, 1, 32, Float32)
        @test Array(@jit(gdq_asym(q_i4_asym_ra, scale_ra, zp_i4_ra))) ≈ deq_i4_asym_ref atol = 1e-5

        gmm_i4(x, q, s, zp) = Ops.quantized_matmul(
            x,
            q;
            rhs_scale=s,
            rhs_zero_point=zp,
            group_size=32,
            axis=1,
            precision_config=Reactant.PrecisionConfig.HIGHEST,
        )
        @test Array(@jit(gmm_i4(x_ra, q_i4_asym_ra, scale_ra, zp_i4_ra))) ≈
            x * deq_i4_asym_ref atol = 1e-4

        # INT8 group-wise along axis=2 (e.g. weight shaped (N_out=8, K=64))
        wt = permutedims(w)
        scale_t = permutedims(scale)
        zp_i8_t = permutedims(zp_i8)
        wt_ra = Reactant.to_rarray(wt)
        scale_t_ra = Reactant.to_rarray(scale_t)
        zp_i8_t_ra = Reactant.to_rarray(zp_i8_t)

        gq_i8_ax2(w, s, zp) = Ops.group_quantize(w, s, zp; axis=2, group_size=32, bits=8, signed=true)
        q_i8_ra = @jit gq_i8_ax2(wt_ra, scale_t_ra, zp_i8_t_ra)
        q_i8_ref = ref_group_quantize(wt, scale_t, zp_i8_t, 2, 32, 8, true)
        @test Array(q_i8_ra) == q_i8_ref

        deq_i8_ref = ref_group_dequantize(q_i8_ref, scale_t, zp_i8_t, 2, 32, Float32)
        gmm_i8_ax2(x, q, s, zp) = Ops.quantized_dot_general(
            x,
            q;
            contracting_dimensions=([2], [2]),
            rhs_scale=s,
            rhs_zero_point=zp,
            group_size=32,
            axis=2,
            precision_config=Reactant.PrecisionConfig.HIGHEST,
        )
        @test Array(@jit(gmm_i8_ax2(x_ra, q_i8_ra, scale_t_ra, zp_i8_t_ra))) ≈
            x * permutedims(deq_i8_ref) atol = 1e-4
    end

    @testset "fake_quantize primal & Clipped-STE autodiff (Reverse & Forward)" begin
        # Per-tensor INT4: range [-0.8, 0.7]
        x_pt = Float32[-1.5 -0.35; 0.24 1.2; -0.8 0.7]
        x_pt_ra = Reactant.to_rarray(x_pt)

        fq_pt(x) = Ops.fake_quantize(x; scale=0.1, zero_point=0, bits=4, signed=true, ste=true)
        fq_pt_noste(x) = Ops.fake_quantize(x; scale=0.1, zero_point=0, bits=4, signed=true, ste=false)

        expected_fq_pt = ref_uniform_quant_dequant(x_pt, 0.1, 0, 4, true)
        @test Array(@jit(fq_pt(x_pt_ra))) ≈ expected_fq_pt atol = 1e-5
        @test Array(@jit(fq_pt_noste(x_pt_ra))) ≈ expected_fq_pt atol = 1e-5

        # Inside (-0.8, 0.7) -> grad = 1.0; outside -> grad = 0.0
        # At boundary (-0.8, 0.7), stablehlo.clamp derivative is 0 or 1 depending on strict vs non-strict compare;
        # test strictly interior vs strictly exterior points cleanly:
        x_ad = Float32[-1.5 -0.35; 0.24 1.2]
        x_ad_ra = Reactant.to_rarray(x_ad)
        expected_grad = Float32[0.0 1.0; 1.0 0.0]

        loss_pt(x) = sum(fq_pt(x))
        grad_rev_pt = @jit Enzyme.gradient(Enzyme.Reverse, loss_pt, x_ad_ra)
        @test Array(grad_rev_pt[1]) ≈ expected_grad atol = 1e-5

        dx_ra = Reactant.to_rarray(ones(Float32, size(x_ad)))
        grad_fwd_pt = @jit Enzyme.autodiff(Enzyme.Forward, fq_pt, Enzyme.Duplicated(x_ad_ra, dx_ra))
        @test Array(grad_fwd_pt[1]) ≈ expected_grad atol = 1e-5

        # Per-axis fake_quantize along axis=1 (asymmetric INT4)
        # Row 1: scale=0.1, zp=2 -> qmin_f = (-8-2)*0.1 = -1.0, qmax_f = (7-2)*0.1 = 0.5
        # Row 2: scale=0.2, zp=-1 -> qmin_f = (-8+1)*0.2 = -1.4, qmax_f = (7+1)*0.2 = 1.6
        scales_pa = [0.1, 0.2]
        zps_pa = [2, -1]
        x_pa = Float32[
            -1.2 -0.33 0.75
            -1.6 1.15 2.0
        ]
        x_pa_ra = Reactant.to_rarray(x_pa)

        fq_pa(x) = Ops.fake_quantize(
            x; scale=scales_pa, zero_point=zps_pa, bits=4, signed=true, axis=1, ste=true
        )
        expected_fq_pa = ref_uniform_quant_dequant(x_pa, scales_pa, zps_pa, 4, true; axis=1)
        @test Array(@jit(fq_pa(x_pa_ra))) ≈ expected_fq_pa atol = 1e-5

        expected_grad_pa = Float32[
            0.0 1.0 0.0
            0.0 1.0 0.0
        ]
        loss_pa(x) = sum(fq_pa(x))
        grad_rev_pa = @jit Enzyme.gradient(Enzyme.Reverse, loss_pa, x_pa_ra)
        @test Array(grad_rev_pa[1]) ≈ expected_grad_pa atol = 1e-5

        dx_pa_ra = Reactant.to_rarray(ones(Float32, size(x_pa)))
        grad_fwd_pa = @jit Enzyme.autodiff(
            Enzyme.Forward, fq_pa, Enzyme.Duplicated(x_pa_ra, dx_pa_ra)
        )
        @test Array(grad_fwd_pa[1]) ≈ expected_grad_pa atol = 1e-5
    end

    orig_backend = Reactant.XLA.default_backend()
    if Reactant.XLA.platform_name(orig_backend) != "cpu"
        @testset "CPU backend verification" begin
            try
                Reactant.set_default_backend("cpu")

                x = Float32[0.12 -0.34 1.25; -0.56 0.78 -1.92]
                x_ra = Reactant.to_rarray(x)
                qdq_cpu(x) = Ops.uniform_dequantize(
                    Ops.uniform_quantize(x; scale=0.25, zero_point=1, bits=4, signed=true)
                )
                @test Array(@jit(qdq_cpu(x_ra))) ≈
                    ref_uniform_quant_dequant(x, 0.25, 1, 4, true) atol = 1e-5

                fq_cpu(x) = Ops.fake_quantize(x; scale=0.1, zero_point=0, bits=4, signed=true)
                loss_cpu(x) = sum(fq_cpu(x))
                x_ad = Reactant.to_rarray(Float32[-1.5 -0.35; 0.24 1.2])
                grad_cpu = @jit Enzyme.gradient(Enzyme.Reverse, loss_cpu, x_ad)
                @test Array(grad_cpu[1]) ≈ Float32[0.0 1.0; 1.0 0.0] atol = 1e-5
            finally
                Reactant.set_default_backend(orig_backend)
            end
        end
    end
end
