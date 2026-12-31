using LuxLib, Reactant, Enzyme, NNlib, Test, Statistics

@testset "Fused Conv" begin
    @testset for groups in (1, 2), has_bias in (true, false), act in (identity, relu, tanh)
        weight = Reactant.TestUtils.construct_test_array(Float32, 4, 4, 8 ÷ groups, 4)
        x = Reactant.TestUtils.construct_test_array(Float32, 16, 16, 8, 2)
        bias = has_bias ? Reactant.TestUtils.construct_test_array(Float32, 4) : nothing

        weight_reactant = Reactant.to_rarray(weight)
        x_reactant = Reactant.to_rarray(x)
        bias_reactant = Reactant.to_rarray(bias)

        @testset for stride in ((1, 1), (3, 3)),
            padding in ((0, 0), (2, 2), (2, 0)),
            dilation in ((1, 1), (1, 2))

            conv_dims = DenseConvDims(x, weight; stride, padding, dilation, groups)

            reactant_res = @jit fused_conv_bias_activation(
                act, weight_reactant, x_reactant, bias_reactant, conv_dims
            )

            luxlib_res = fused_conv_bias_activation(act, weight, x, bias, conv_dims)

            @test reactant_res ≈ luxlib_res atol = 1e-5 rtol = 1e-2
        end

        # TODO(#2253): test for gradients
    end
end

@testset "unfold/fold" begin
    @testset "unfold wrapper" begin
        x = Reactant.to_rarray(
            Reactant.TestUtils.construct_test_array(Float32, 16, 16, 3, 10)
        )
        w = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float32, 5, 5, 3, 2))
        @test size(@jit(NNlib.unfold(x, size(w)))) == (144, 75, 10)
        @test size(@jit(NNlib.unfold(x, size(w); pad=2))) == (256, 75, 10)
        @test size(@jit(NNlib.unfold(x, size(w); stride=2))) == (36, 75, 10)
        @test size(@jit(NNlib.unfold(x, size(w); dilation=2))) == (64, 75, 10)
    end

    @testset "spatial_rank=$spatial_rank" for spatial_rank in (1, 2, 3)
        x = Reactant.TestUtils.construct_test_array(
            Float32, repeat([8], spatial_rank)..., 3, 2
        )
        x_ra = Reactant.to_rarray(x)
        w = Reactant.TestUtils.construct_test_array(
            Float32, repeat([3], spatial_rank)..., 3, 3
        )
        w_ra = Reactant.to_rarray(w)

        cdims = DenseConvDims(x, w; padding=1)
        y = NNlib.unfold(x, cdims)
        z = NNlib.fold(y, size(x), cdims)

        y_ra = @jit NNlib.unfold(x_ra, cdims)
        z_ra = @jit NNlib.fold(y_ra, size(x_ra), cdims)

        @test y ≈ y_ra atol = 1e-5 rtol = 1e-2
        @test z ≈ z_ra atol = 1e-5 rtol = 1e-2

        # introduce stride
        cdims = DenseConvDims(x, w; padding=1, stride=2)
        y = NNlib.unfold(x, cdims)
        z = NNlib.fold(y, size(x), cdims)

        y_ra = @jit NNlib.unfold(x_ra, cdims)
        z_ra = @jit NNlib.fold(y_ra, size(x_ra), cdims)

        @test y ≈ y_ra atol = 1e-5 rtol = 1e-2
        @test z ≈ z_ra atol = 1e-5 rtol = 1e-2
    end
end

@testset "Upsampling" begin
    x = Reactant.TestUtils.construct_test_array(Float32, 4, 4, 3, 2)
    x_ra = Reactant.to_rarray(x)

    @testset "Nearest" begin
        @test @jit(NNlib.upsample_nearest(x_ra, (2, 2))) ≈ NNlib.upsample_nearest(x, (2, 2))
    end

    @testset "Linear" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 4, 3, 2)
        x_ra = Reactant.to_rarray(x)

        @test @jit(NNlib.upsample_linear(x_ra, (2,))) ≈ NNlib.upsample_linear(x, (2,))

        @test @jit(NNlib.upsample_linear(x_ra, (2,); align_corners=false)) ≈
            NNlib.upsample_linear(x, (2,); align_corners=false)
    end

    @testset "Bi-Linear" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 4, 4, 3, 2)
        x_ra = Reactant.to_rarray(x)

        @test @jit(NNlib.upsample_bilinear(x_ra, (2, 2))) ≈
            NNlib.upsample_bilinear(x, (2, 2))

        @test @jit(NNlib.upsample_bilinear(x_ra, (2, 2); align_corners=false)) ≈
            NNlib.upsample_bilinear(x, (2, 2); align_corners=false)
    end

    @testset "Tri-Linear" begin
        x = Reactant.TestUtils.construct_test_array(Float32, 4, 4, 4, 3, 2)
        x_ra = Reactant.to_rarray(x)

        @test @jit(NNlib.upsample_trilinear(x_ra, (2, 2, 2))) ≈
            NNlib.upsample_trilinear(x, (2, 2, 2))

        @test @jit(NNlib.upsample_trilinear(x_ra, (2, 2, 2); align_corners=false)) ≈
            NNlib.upsample_trilinear(x, (2, 2, 2); align_corners=false)
    end

    if pkgversion(NNlib) ≥ v"0.9.55"
        @testset "Bicubic and antialiased resizing" begin
            @testset for (insize, outsize) in (
                    ((4, 4), (8, 8)),
                    ((6, 5), (3, 7)),
                    ((7, 6), (2, 3)),
                    ((1, 1), (3, 2)),
                    ((3, 2), (1, 1)),
                    ((4, 4), (4, 4)),
                ),
                align_corners in (false, true),
                antialias in (false, true)

                x = Reactant.TestUtils.construct_test_array(Float32, insize..., 3, 2)
                x_ra = Reactant.to_rarray(x)

                @test @jit(
                    NNlib.upsample_bicubic(x_ra; size=outsize, align_corners, antialias)
                ) ≈ NNlib.upsample_bicubic(x; size=outsize, align_corners, antialias)

                Δ = Reactant.TestUtils.construct_test_array(Float32, outsize..., 3, 2)
                Δ_ra = Reactant.to_rarray(Δ)
                @test @jit(
                    NNlib.∇upsample_bicubic(Δ_ra; size=insize, align_corners, antialias)
                ) ≈ NNlib.∇upsample_bicubic(Δ; size=insize, align_corners, antialias)

                if antialias
                    @test @jit(
                        NNlib.upsample_bilinear(
                            x_ra; size=outsize, align_corners, antialias=true
                        )
                    ) ≈ NNlib.upsample_bilinear(
                        x; size=outsize, align_corners, antialias=true
                    )
                    @test @jit(
                        NNlib.∇upsample_bilinear(
                            Δ_ra; size=insize, align_corners, antialias=true
                        )
                    ) ≈ NNlib.∇upsample_bilinear(
                        Δ; size=insize, align_corners, antialias=true
                    )
                end
            end

            @testset "Element types" begin
                @testset for T in (Float16, Float32, Float64, ComplexF32)
                    x = if T <: Complex
                        ComplexF32.(
                            Reactant.TestUtils.construct_test_array(Float32, 5, 4, 2, 1),
                            Reactant.TestUtils.construct_test_array(Float32, 5, 4, 2, 1),
                        )
                    else
                        T.(Reactant.TestUtils.construct_test_array(Float32, 5, 4, 2, 1))
                    end
                    x_ra = Reactant.to_rarray(x)
                    rtol = T == Float16 ? 1e-2 : 1e-5

                    y_bic = @jit NNlib.upsample_bicubic(x_ra; size=(8, 6))
                    @test eltype(y_bic) == T
                    @test Array(y_bic) ≈ NNlib.upsample_bicubic(x; size=(8, 6)) rtol = rtol

                    y_aa = @jit NNlib.upsample_bicubic(x_ra; size=(3, 2), antialias=true)
                    @test eltype(y_aa) == T
                    @test Array(y_aa) ≈
                        NNlib.upsample_bicubic(x; size=(3, 2), antialias=true) rtol = rtol
                end

                # Convert Float32 <-> BFloat16 inside @jit to avoid host AVX-512 BF16
                # codegen crashes (JuliaLang/julia#62666).
                to_bf16(a) = Reactant.BFloat16.(a)
                to_f32(a) = Float32.(a)
                x_f32 = Reactant.TestUtils.construct_test_array(Float32, 5, 4, 2, 1)
                x_bf16_ra = @jit to_bf16(Reactant.to_rarray(x_f32))

                y_bf16_bic = @jit NNlib.upsample_bicubic(x_bf16_ra; size=(8, 6))
                @test eltype(y_bf16_bic) == Reactant.BFloat16
                @test Array(@jit to_f32(y_bf16_bic)) ≈
                    NNlib.upsample_bicubic(x_f32; size=(8, 6)) rtol = 2e-2

                y_bf16_aa = @jit NNlib.upsample_bicubic(
                    x_bf16_ra; size=(3, 2), antialias=true
                )
                @test eltype(y_bf16_aa) == Reactant.BFloat16
                @test Array(@jit to_f32(y_bf16_aa)) ≈
                    NNlib.upsample_bicubic(x_f32; size=(3, 2), antialias=true) rtol = 2e-2
            end

            @testset "Views and empty arrays" begin
                x = Reactant.TestUtils.construct_test_array(Float32, 6, 6, 2, 1)
                x_ra = Reactant.to_rarray(x)
                @test @jit(
                    NNlib.upsample_bicubic(view(x_ra, 2:5, 1:4, :, :); size=(8, 6))
                ) ≈ NNlib.upsample_bicubic(view(x, 2:5, 1:4, :, :); size=(8, 6))

                x_empty = zeros(Float32, 4, 4, 0, 1)
                y_empty = @jit NNlib.upsample_bicubic(
                    Reactant.to_rarray(x_empty); size=(8, 8)
                )
                @test size(y_empty) == (8, 8, 0, 1)
            end

            @testset "Large-axis sparse paths" begin
                # Exercises per-tap gather (m * n > 65_536, K <= 8)
                x_up = Reactant.TestUtils.construct_test_array(Float32, 300, 3, 2, 1)
                x_up_ra = Reactant.to_rarray(x_up)
                @test @jit(NNlib.upsample_bicubic(x_up_ra; size=(350, 3))) ≈
                    NNlib.upsample_bicubic(x_up; size=(350, 3))

                # Exercises 2-D gather + reduce (m * n > 65_536, K > 8)
                x_dn = Reactant.TestUtils.construct_test_array(Float32, 800, 3, 2, 1)
                x_dn_ra = Reactant.to_rarray(x_dn)
                @test @jit(NNlib.upsample_bicubic(x_dn_ra; size=(100, 3), antialias=true)) ≈
                    NNlib.upsample_bicubic(x_dn; size=(100, 3), antialias=true)

                # Exercises sparse path with zero-length stencils (`any(iszero, len)`)
                Δ_dn = Reactant.TestUtils.construct_test_array(Float32, 100, 3, 2, 1)
                Δ_dn_ra = Reactant.to_rarray(Δ_dn)
                @test @jit(
                    NNlib.∇upsample_bicubic(Δ_dn_ra; size=(800, 3), antialias=false)
                ) ≈ NNlib.∇upsample_bicubic(Δ_dn; size=(800, 3), antialias=false)

                # Long Float16 axis preserves Float32 weight precision
                x16 = Float16.(x_up)
                y16 = @jit NNlib.upsample_bicubic(Reactant.to_rarray(x16); size=(350, 3))
                @test eltype(y16) == Float16
                @test Float32.(Array(y16)) ≈
                    Float32.(NNlib.upsample_bicubic(x16; size=(350, 3))) rtol = 1e-2
            end

            @testset "Enzyme AD" begin
                x = Reactant.TestUtils.construct_test_array(Float32, 6, 5, 2, 2)
                x_ra = Reactant.to_rarray(x)
                for (name, f, ∇f) in (
                    (
                        "bicubic",
                        a -> NNlib.upsample_bicubic(a; size=(9, 7)),
                        Δ -> NNlib.∇upsample_bicubic(Δ; size=(6, 5)),
                    ),
                    (
                        "bicubic aa",
                        a -> NNlib.upsample_bicubic(a; size=(3, 2), antialias=true),
                        Δ -> NNlib.∇upsample_bicubic(Δ; size=(6, 5), antialias=true),
                    ),
                    (
                        "bilinear aa",
                        a -> NNlib.upsample_bilinear(
                            a; size=(3, 7), align_corners=false, antialias=true
                        ),
                        Δ -> NNlib.∇upsample_bilinear(
                            Δ; size=(6, 5), align_corners=false, antialias=true
                        ),
                    ),
                )
                    loss(a) = sum(abs2, f(a))
                    y = f(x)
                    dx_ref = ∇f(2 .* y)
                    dx_ra = @jit Enzyme.gradient(Reverse, loss, x_ra)
                    @test Array(dx_ra[1]) ≈ dx_ref

                    # Also verify sparse-path reverse AD
                    if name == "bicubic"
                        xs = Reactant.TestUtils.construct_test_array(Float32, 300, 3, 2, 1)
                        xs_ra = Reactant.to_rarray(xs)
                        loss_s(a) = sum(abs2, NNlib.upsample_bicubic(a; size=(350, 3)))
                        ys = NNlib.upsample_bicubic(xs; size=(350, 3))
                        dxs_ref = NNlib.∇upsample_bicubic(2 .* ys; size=(300, 3))
                        dxs_ra = @jit Enzyme.gradient(Reverse, loss_s, xs_ra)
                        @test Array(dxs_ra[1]) ≈ dxs_ref
                    end
                end
            end
        end
    end
end

@testset "Pixel shuffle" begin
    x = [10i + j + channel / 10 for i in 1:2, j in 1:3, channel in 1:4, batch in 1:1]
    x_ra = Reactant.to_rarray(x)

    @test @jit(NNlib.pixel_shuffle(x_ra, 2)) ≈ NNlib.pixel_shuffle(x, 2)

    y = [i + channel / 10 for i in 1:3, channel in 1:6, batch in 1:1]
    y_ra = Reactant.to_rarray(y)

    @test @jit(NNlib.pixel_shuffle(y_ra, 2)) ≈ NNlib.pixel_shuffle(y, 2)
end

@testset "Pooling" begin
    @testset for f in (NNlib.meanpool, NNlib.maxpool)
        x = Reactant.TestUtils.construct_test_array(Float32, 32, 32, 3, 2)
        x_reactant = Reactant.to_rarray(x)

        @testset for window in ((2, 2), (3, 3), (4, 4)),
            stride in ((1, 1), (2, 2)),
            padding in ((0, 0), (1, 1), (2, 2), (0, 2), (2, 0))

            pool_dims = PoolDims(x, window; stride, padding)

            f_reactant = Reactant.compile(f, (x_reactant, pool_dims))

            broken = any(==(2), padding) && f === NNlib.maxpool && window == (2, 2)
            @test f_reactant(x_reactant, pool_dims) ≈ f(x, pool_dims) broken = broken
        end

        # TODO(#2253): test for gradients
    end

    x = Reactant.TestUtils.construct_test_array(Float32, 7, 6, 3, 2)
    x_reactant = Reactant.to_rarray(x)

    @test @jit(NNlib.meanpool(x_reactant, (2, 2))) ≈ NNlib.meanpool(x, (2, 2))

    if pkgversion(NNlib) ≥ v"0.9.36"
        @testset "count_include_pad=$count_include_pad" for count_include_pad in
                                                            (true, false),
            padding in ((0, 0), (1, 1), (0, 1, 2, 0))

            @test @jit(NNlib.meanpool(x_reactant, (3, 3); pad=padding, count_include_pad)) ≈
                NNlib.meanpool(x, (3, 3); pad=padding, count_include_pad)
        end
    end

    if pkgversion(NNlib) ≥ v"0.9.53"
        @testset "ceil_mode $f" for f in (NNlib.meanpool, NNlib.maxpool),
            window in ((2, 2), (3, 3)),
            stride in ((2, 2), (3, 2)),
            padding in ((0, 0), (1, 1))

            pool_dims = PoolDims(x, window; stride, padding, ceil_mode=true)
            @test @jit(f(x_reactant, pool_dims)) ≈ f(x, pool_dims)
        end

        @testset "ceil_mode count_include_pad=false" for padding in ((0, 0), (1, 1))
            pool_dims = PoolDims(x, (2, 2); padding, ceil_mode=true)
            @test @jit(NNlib.meanpool(x_reactant, pool_dims; count_include_pad=false)) ≈
                NNlib.meanpool(x, pool_dims; count_include_pad=false)
        end
    end
end

function ∇conv_data_filter(x, weight, conv_dims)
    dx, dweight = Enzyme.make_zero(x), Enzyme.make_zero(weight)
    Enzyme.autodiff(
        Reverse,
        NNlib.conv,
        Duplicated(x, dx),
        Duplicated(weight, dweight),
        Const(conv_dims),
    )
    return dx, dweight
end

@testset "Convolution" begin
    @testset for groups in (1, 2, 4)
        weight = Reactant.TestUtils.construct_test_array(Float32, 4, 4, 8 ÷ groups, 4)
        x = Reactant.TestUtils.construct_test_array(Float32, 16, 16, 8, 2)

        weight_reactant = Reactant.to_rarray(weight)
        x_reactant = Reactant.to_rarray(x)

        @testset for stride in ((1, 1), (2, 2), (3, 3)),
            padding in ((0, 0), (2, 2), (0, 2), (2, 0)),
            dilation in ((1, 1), (1, 2))

            conv_dims = DenseConvDims(x, weight; stride, padding, dilation, groups)

            output_size = (
                NNlib.output_size(conv_dims)...,
                size(weight, ndims(weight)),
                size(x, ndims(x)),
            )
            dy = ones(Float32, output_size)
            dy_reactant = Reactant.to_rarray(dy)

            Reactant.with_config(; convolution_precision=PrecisionConfig.HIGH) do
                @test @jit(NNlib.conv(x_reactant, weight_reactant, conv_dims)) ≈
                    NNlib.conv(x, weight, conv_dims)

                ∇data = NNlib.∇conv_data(dy, weight, conv_dims)
                @test @jit(NNlib.∇conv_data(dy_reactant, weight_reactant, conv_dims)) ≈
                    ∇data

                ∇filter = NNlib.∇conv_filter(x, dy, conv_dims)
                @test @jit(NNlib.∇conv_filter(x_reactant, dy_reactant, conv_dims)) ≈ ∇filter

                ∇data_enzyme, ∇filter_enzyme = @jit ∇conv_data_filter(
                    x_reactant, weight_reactant, conv_dims
                )
                @test ∇data_enzyme ≈ ∇data
                @test ∇filter_enzyme ≈ ∇filter
            end
        end
    end

    @testset "conv 1d: flip" begin
        x = [1.0f0; 2.0f0; 3.0f0;;;]
        W = [1.0f0; 2.0f0; 3.0f0;;;]
        xx = Reactant.to_rarray(x)
        WW = Reactant.to_rarray(W)
        conv_noflip(x, W) = NNlib.conv(x, W; pad=1, flipped=true)
        conv_flip(x, W) = NNlib.conv(x, W; pad=1, flipped=false)
        @test Reactant.compile(conv_noflip, (xx, WW))(xx, WW) ==
            [0*1+1*2+2*3; 1*1+2*2+3*3; 1*2+2*3+3*0;;;]
        @test Reactant.compile(conv_flip, (xx, WW))(xx, WW) ==
            [3*0+2*1+1*2; 3*1+2*2+1*3; 3*2+2*3+1*0;;;]
    end
end
