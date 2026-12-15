using Reactant, Test
using Reactant: MLIR

@testset "MLIR Quant IR Types" begin
    MLIR.IR.@with_context Reactant.ReactantContext() begin
        @testset "IntegerType" begin
            i4 = MLIR.IR.IntegerType(4)
            @test MLIR.IR.isinteger(i4)
            @test MLIR.IR.bitwidth(i4) == 4
            @test MLIR.IR.issignless(i4)
            @test !MLIR.IR.issigned(i4)
            @test !MLIR.IR.isunsigned(i4)
            @test sprint(print, i4) == "i4"

            si4 = MLIR.IR.IntegerType(4; signed=true)
            @test MLIR.IR.isinteger(si4)
            @test MLIR.IR.bitwidth(si4) == 4
            @test MLIR.IR.issigned(si4)
            @test !MLIR.IR.issignless(si4)
            @test sprint(print, si4) == "si4"

            ui4 = MLIR.IR.IntegerType(4; signed=false)
            @test MLIR.IR.isinteger(ui4)
            @test MLIR.IR.bitwidth(ui4) == 4
            @test MLIR.IR.isunsigned(ui4)
            @test !MLIR.IR.issigned(ui4)
            @test sprint(print, ui4) == "ui4"

            @test MLIR.IR.IntegerType(8) == MLIR.IR.Type(Int8)
        end

        @testset "Default quant bounds" begin
            @test MLIR.IR.default_quant_min(true, 8) == -128
            @test MLIR.IR.default_quant_max(true, 8) == 127
            @test MLIR.IR.default_quant_min(false, 8) == 0
            @test MLIR.IR.default_quant_max(false, 8) == 255
            @test MLIR.IR.default_quant_min(true, 4) == -8
            @test MLIR.IR.default_quant_max(true, 4) == 7
            @test MLIR.IR.default_quant_min(false, 4) == 0
            @test MLIR.IR.default_quant_max(false, 4) == 15
        end

        i8 = MLIR.IR.IntegerType(8)
        i4 = MLIR.IR.IntegerType(4)
        f32 = MLIR.IR.Type(Float32)

        @testset "UniformQuantizedType" begin
            # i8 symmetric
            uq_i8_sym = MLIR.IR.UniformQuantizedType(i8, f32, 0.25, 0)
            @test MLIR.IR.isquantized(uq_i8_sym)
            @test MLIR.IR.isuniformquantized(uq_i8_sym)
            @test !MLIR.IR.isuniformquantizedperaxis(uq_i8_sym)
            @test !MLIR.IR.isuniformquantizedsubchannel(uq_i8_sym)
            @test !MLIR.IR.isanyquantized(uq_i8_sym)
            @test !MLIR.IR.iscalibratedquantized(uq_i8_sym)
            @test MLIR.IR.issigned(uq_i8_sym)
            @test MLIR.IR.quant_flags(uq_i8_sym) ==
                MLIR.API.mlirQuantizedTypeGetSignedFlag()
            @test MLIR.IR.storage_type(uq_i8_sym) == i8
            @test MLIR.IR.expressed_type(uq_i8_sym) == f32
            @test MLIR.IR.storage_type_min(uq_i8_sym) == -128
            @test MLIR.IR.storage_type_max(uq_i8_sym) == 127
            @test MLIR.IR.storage_integral_width(uq_i8_sym) == 8
            @test MLIR.IR.scale(uq_i8_sym) ≈ 0.25
            @test MLIR.IR.zero_point(uq_i8_sym) == 0
            @test MLIR.IR.isfixedpoint(uq_i8_sym)
            @test parse(MLIR.IR.Type, sprint(print, uq_i8_sym)) == uq_i8_sym

            # i8 asymmetric
            uq_i8_asym = MLIR.IR.UniformQuantizedType(i8, f32, 0.5, 10)
            @test MLIR.IR.scale(uq_i8_asym) ≈ 0.5
            @test MLIR.IR.zero_point(uq_i8_asym) == 10
            @test !MLIR.IR.isfixedpoint(uq_i8_asym)
            @test parse(MLIR.IR.Type, sprint(print, uq_i8_asym)) == uq_i8_asym

            # i4 symmetric & asymmetric + unsigned
            uq_i4_sym = MLIR.IR.UniformQuantizedType(i4, f32, 0.125, 0)
            @test MLIR.IR.issigned(uq_i4_sym)
            @test MLIR.IR.storage_type(uq_i4_sym) == i4
            @test MLIR.IR.storage_type_min(uq_i4_sym) == -8
            @test MLIR.IR.storage_type_max(uq_i4_sym) == 7
            @test MLIR.IR.storage_integral_width(uq_i4_sym) == 4
            @test MLIR.IR.isfixedpoint(uq_i4_sym)
            @test parse(MLIR.IR.Type, sprint(print, uq_i4_sym)) == uq_i4_sym

            uq_i4_asym = MLIR.IR.UniformQuantizedType(
                i4, f32, 0.1, 3; signed=false, storage_type_min=0, storage_type_max=15
            )
            @test !MLIR.IR.issigned(uq_i4_asym)
            @test MLIR.IR.quant_flags(uq_i4_asym) == 0
            @test MLIR.IR.storage_type_min(uq_i4_asym) == 0
            @test MLIR.IR.storage_type_max(uq_i4_asym) == 15
            @test MLIR.IR.zero_point(uq_i4_asym) == 3
            @test !MLIR.IR.isfixedpoint(uq_i4_asym)
            @test parse(MLIR.IR.Type, sprint(print, uq_i4_asym)) == uq_i4_asym

            # Quantized TensorType and casting helpers
            qt = MLIR.IR.TensorType([4, 8], uq_i8_asym)
            @test MLIR.IR.isrankedtensor(qt)
            @test MLIR.IR.size(qt) == (4, 8)
            @test eltype(qt) == uq_i8_asym
            @test parse(MLIR.IR.Type, sprint(print, qt)) == qt

            t_i8 = MLIR.IR.TensorType([4, 8], i8)
            t_f32 = MLIR.IR.TensorType([4, 8], f32)
            @test MLIR.IR.cast_to_storage_type(uq_i8_asym) == i8
            @test MLIR.IR.cast_to_storage_type(qt) == t_i8
            @test MLIR.IR.cast_to_expressed_type(uq_i8_asym) == f32
            @test MLIR.IR.cast_to_expressed_type(qt) == t_f32
            @test MLIR.IR.cast_from_storage_type(uq_i8_asym, i8) == uq_i8_asym
            @test MLIR.IR.cast_from_storage_type(uq_i8_asym, f32) === nothing
            @test MLIR.IR.cast_from_expressed_type(uq_i8_asym, f32) == uq_i8_asym
            @test MLIR.IR.cast_from_expressed_type(uq_i8_asym, t_f32) == qt
            @test MLIR.IR.cast_expressed_to_storage_type(uq_i8_asym, f32) == i8
            @test MLIR.IR.cast_expressed_to_storage_type(uq_i8_asym, t_f32) == t_i8
        end

        @testset "UniformQuantizedPerAxisType" begin
            uq_pa_i8 = MLIR.IR.UniformQuantizedPerAxisType(
                i8, f32, [0.1, 0.2, 0.3], [-5, 0, 5], 2
            )
            @test MLIR.IR.isquantized(uq_pa_i8)
            @test MLIR.IR.isuniformquantizedperaxis(uq_pa_i8)
            @test !MLIR.IR.isuniformquantized(uq_pa_i8)
            @test MLIR.IR.issigned(uq_pa_i8)
            @test MLIR.IR.storage_type(uq_pa_i8) == i8
            @test MLIR.IR.expressed_type(uq_pa_i8) == f32
            @test MLIR.IR.storage_type_min(uq_pa_i8) == -128
            @test MLIR.IR.storage_type_max(uq_pa_i8) == 127
            @test MLIR.IR.scales(uq_pa_i8) ≈ [0.1, 0.2, 0.3]
            @test MLIR.IR.zero_points(uq_pa_i8) == [-5, 0, 5]
            @test MLIR.IR.quantized_dimension(uq_pa_i8) == 2
            @test !MLIR.IR.isfixedpoint(uq_pa_i8)
            @test occursin(":1,", sprint(print, uq_pa_i8))
            @test parse(MLIR.IR.Type, sprint(print, uq_pa_i8)) == uq_pa_i8

            uq_pa_i4 = MLIR.IR.UniformQuantizedPerAxisType(
                i4, f32, [0.25, 0.5], [0, 0], 1
            )
            @test MLIR.IR.storage_type(uq_pa_i4) == i4
            @test MLIR.IR.storage_type_min(uq_pa_i4) == -8
            @test MLIR.IR.storage_type_max(uq_pa_i4) == 7
            @test MLIR.IR.quantized_dimension(uq_pa_i4) == 1
            @test MLIR.IR.isfixedpoint(uq_pa_i4) ==
                MLIR.API.mlirUniformQuantizedPerAxisTypeIsFixedPoint(uq_pa_i4)
            @test parse(MLIR.IR.Type, sprint(print, uq_pa_i4)) == uq_pa_i4

            qt_pa = MLIR.IR.TensorType([2, 3], uq_pa_i4)
            @test eltype(qt_pa) == uq_pa_i4
            @test MLIR.IR.cast_to_storage_type(qt_pa) == MLIR.IR.TensorType([2, 3], i4)
            @test MLIR.IR.cast_to_expressed_type(qt_pa) == MLIR.IR.TensorType([2, 3], f32)
        end

        @testset "UniformQuantizedSubChannelType" begin
            scales_attr = MLIR.IR.DenseElementsAttribute(Float32[0.1 0.2])
            zps_attr = MLIR.IR.DenseElementsAttribute(Int8[0 1])
            sub_t = MLIR.IR.UniformQuantizedSubChannelType(
                i8, f32, scales_attr, zps_attr, [1, 2], [2, 4]
            )
            @test MLIR.IR.isquantized(sub_t)
            @test MLIR.IR.isuniformquantizedsubchannel(sub_t)
            @test MLIR.IR.issigned(sub_t)
            @test MLIR.IR.storage_type(sub_t) == i8
            @test MLIR.IR.expressed_type(sub_t) == f32
            @test MLIR.IR.storage_type_min(sub_t) == -128
            @test MLIR.IR.storage_type_max(sub_t) == 127
            @test MLIR.IR.quantized_dimensions(sub_t) == [1, 2]
            @test MLIR.IR.block_sizes(sub_t) == [2, 4]
            @test MLIR.IR.scales_attr(sub_t) == scales_attr
            @test MLIR.IR.zero_points_attr(sub_t) == zps_attr
            @test parse(MLIR.IR.Type, sprint(print, sub_t)) == sub_t

            zps_attr_i4 = parse(MLIR.IR.Attribute, "dense<[[0, 1]]> : tensor<1x2xi4>")
            sub_i4 = MLIR.IR.UniformQuantizedSubChannelType(
                i4, f32, scales_attr, zps_attr_i4, [1, 2], [2, 4]
            )
            @test MLIR.IR.storage_type(sub_i4) == i4
            @test MLIR.IR.storage_type_min(sub_i4) == -8
            @test MLIR.IR.storage_type_max(sub_i4) == 7
            @test MLIR.IR.quantized_dimensions(sub_i4) == [1, 2]
            @test MLIR.IR.block_sizes(sub_i4) == [2, 4]
            @test MLIR.IR.scales_attr(sub_i4) == scales_attr
            @test MLIR.IR.zero_points_attr(sub_i4) == zps_attr_i4
            @test parse(MLIR.IR.Type, sprint(print, sub_i4)) == sub_i4
        end

        @testset "AnyQuantizedType & CalibratedQuantizedType" begin
            any_t = MLIR.IR.AnyQuantizedType(i8, f32)
            @test MLIR.IR.isquantized(any_t)
            @test MLIR.IR.isanyquantized(any_t)
            @test MLIR.IR.issigned(any_t)
            @test MLIR.IR.storage_type(any_t) == i8
            @test MLIR.IR.expressed_type(any_t) == f32
            @test MLIR.IR.storage_type_min(any_t) == -128
            @test MLIR.IR.storage_type_max(any_t) == 127
            @test parse(MLIR.IR.Type, sprint(print, any_t)) == any_t

            cal_t = MLIR.IR.CalibratedQuantizedType(f32, -1.5, 2.5)
            @test MLIR.IR.isquantized(cal_t)
            @test MLIR.IR.iscalibratedquantized(cal_t)
            @test MLIR.IR.expressed_type(cal_t) == f32
            @test MLIR.IR.min_val(cal_t) ≈ -1.5
            @test MLIR.IR.max_val(cal_t) ≈ 2.5
            @test parse(MLIR.IR.Type, sprint(print, cal_t)) == cal_t
        end
    end
end

@testset "StableHLO Quant Legalization Passes" begin
    pipeline = "func.func(stablehlo-legalize-qdq-to-quantized-op),func.func(stablehlo-legalize-quant-to-math),func.func(chlo-legalize-to-stablehlo),canonicalize"
    @test pipeline == Reactant.Compiler.STABLEHLO_QUANT_LEGALIZATION_PASSES

    src_i8_qdq = """
    module {
      func.func @main(%arg0: tensor<4x8xf32>, %arg1: tensor<8x16xf32>) -> tensor<4x16xf32> {
        %0 = stablehlo.uniform_quantize %arg0 : (tensor<4x8xf32>) -> tensor<4x8x!quant.uniform<i8:f32, 0.1:0>>
        %1 = stablehlo.uniform_dequantize %0 : (tensor<4x8x!quant.uniform<i8:f32, 0.1:0>>) -> tensor<4x8xf32>
        %2 = stablehlo.uniform_quantize %arg1 : (tensor<8x16xf32>) -> tensor<8x16x!quant.uniform<i8:f32, 0.2:0>>
        %3 = stablehlo.uniform_dequantize %2 : (tensor<8x16x!quant.uniform<i8:f32, 0.2:0>>) -> tensor<8x16xf32>
        %4 = stablehlo.dot_general %1, %3, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
        %5 = stablehlo.uniform_quantize %4 : (tensor<4x16xf32>) -> tensor<4x16x!quant.uniform<i8:f32, 0.05:0>>
        %6 = stablehlo.uniform_dequantize %5 : (tensor<4x16x!quant.uniform<i8:f32, 0.05:0>>) -> tensor<4x16xf32>
        return %6 : tensor<4x16xf32>
      }
    }
    """

    src_i4_per_axis = """
    module {
      func.func @main(%arg0: tensor<4x8xf32>, %arg1: tensor<8x4x!quant.uniform<i4:f32:1, {0.1:0, 0.2:0, 0.3:0, 0.4:0}>>) -> tensor<4x4xf32> {
        %0 = stablehlo.uniform_quantize %arg0 : (tensor<4x8xf32>) -> tensor<4x8x!quant.uniform<i8:f32, 0.1:0>>
        %1 = stablehlo.uniform_dequantize %0 : (tensor<4x8x!quant.uniform<i8:f32, 0.1:0>>) -> tensor<4x8xf32>
        %2 = stablehlo.uniform_dequantize %arg1 : (tensor<8x4x!quant.uniform<i4:f32:1, {0.1:0, 0.2:0, 0.3:0, 0.4:0}>>) -> tensor<8x4xf32>
        %3 = stablehlo.dot_general %1, %2, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x4xf32>) -> tensor<4x4xf32>
        return %3 : tensor<4x4xf32>
      }
    }
    """

    src_plain = """
    module {
      func.func @main(%arg0: tensor<4x8xf32>, %arg1: tensor<8x4xf32>) -> tensor<4x4xf32> {
        %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x4xf32>) -> tensor<4x4xf32>
        return %0 : tensor<4x4xf32>
      }
    }
    """

    @testset "run_pass_pipeline_on_source" begin
        out_i8 = string(Reactant.Compiler.run_pass_pipeline_on_source(src_i8_qdq, pipeline))
        @test !occursin("!quant.", out_i8)
        @test !occursin("uniform_quantize", out_i8)
        @test !occursin("uniform_dequantize", out_i8)
        @test occursin("tensor<4x8xi8>, tensor<8x16xi8>", out_i8)

        out_i4 = string(
            Reactant.Compiler.run_pass_pipeline_on_source(src_i4_per_axis, pipeline)
        )
        @test !occursin("!quant.", out_i4)
        @test !occursin("uniform_quantize", out_i4)
        @test !occursin("uniform_dequantize", out_i4)
        @test occursin("xi4", out_i4)
    end

    @testset "has_quantized_types_or_ops & run_pass_pipeline!" begin
        MLIR.IR.@with_context Reactant.ReactantContext() begin
            mod_plain = parse(MLIR.IR.Module, src_plain)
            @test !Reactant.Compiler.has_quantized_types_or_ops(mod_plain)
            MLIR.IR.dispose(mod_plain)

            mod_i8 = parse(MLIR.IR.Module, src_i8_qdq)
            @test Reactant.Compiler.has_quantized_types_or_ops(mod_i8)
            Reactant.Compiler.run_pass_pipeline!(mod_i8, pipeline, "test_quant_i8")
            MLIR.IR.verifyall(MLIR.IR.Operation(mod_i8); debug=true)
            @test !Reactant.Compiler.has_quantized_types_or_ops(mod_i8)
            @test !occursin("!quant.", repr(mod_i8))
            MLIR.IR.dispose(mod_i8)

            mod_i4 = parse(MLIR.IR.Module, src_i4_per_axis)
            @test Reactant.Compiler.has_quantized_types_or_ops(mod_i4)
            Reactant.Compiler.run_pass_pipeline!(mod_i4, pipeline, "test_quant_i4")
            MLIR.IR.verifyall(MLIR.IR.Operation(mod_i4); debug=true)
            @test !Reactant.Compiler.has_quantized_types_or_ops(mod_i4)
            @test !occursin("!quant.", repr(mod_i4))
            MLIR.IR.dispose(mod_i4)
        end
    end

    @testset "End-to-end compile_mlir! / @jit with optimize=true and optimize=false" begin
        function fake_quant_i8(x::Reactant.TracedRArray{Float32,N}) where {N}
            i8 = MLIR.IR.IntegerType(8)
            f32 = MLIR.IR.Type(Float32)
            uq = MLIR.IR.UniformQuantizedType(i8, f32, 0.1, 0)
            q_tensor_ty = MLIR.IR.TensorType(collect(Int, reverse(size(x))), uq)
            f_tensor_ty = MLIR.IR.type(x.mlir_data)
            q_val = MLIR.IR.result(
                MLIR.Dialects.stablehlo.uniform_quantize(x.mlir_data; result=q_tensor_ty),
                1,
            )
            dq_val = MLIR.IR.result(
                MLIR.Dialects.stablehlo.uniform_dequantize(q_val; result=f_tensor_ty), 1
            )
            return Reactant.TracedRArray{Float32,N}((), dq_val, size(x))
        end

        x = Float32[0.12 -0.34; 0.56 -0.78]
        x_ra = Reactant.to_rarray(x)
        expected = Float32[0.1 -0.3; 0.6 -0.8]

        @test Array(@jit(fake_quant_i8(x_ra))) ≈ expected atol = 1e-5
        @test Array(@jit(optimize=false, fake_quant_i8(x_ra))) ≈ expected atol = 1e-5
    end
end
