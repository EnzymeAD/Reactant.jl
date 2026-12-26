using Reactant, Test, FileCheck

@testset "Dot General Config" begin
    x_ra = Reactant.to_rarray(ones(Float32, 4, 4))
    y_ra = Reactant.to_rarray(ones(Float32, 4, 4))

    @testset "Precision" begin
        hlo = @code_hlo *(x_ra, y_ra)
        @test @filecheck begin
            @check_not "algorithm"
            @check "precision = [DEFAULT, DEFAULT]"
            repr(hlo)
        end

        hlo = with_config(; dot_general_precision=PrecisionConfig.HIGH) do
            @code_hlo *(x_ra, y_ra)
        end
        @test @filecheck begin
            @check_not "algorithm"
            @check "precision = [HIGH, HIGH]"
            repr(hlo)
        end

        hlo = with_config(; dot_general_precision=PrecisionConfig.HIGHEST) do
            @code_hlo *(x_ra, y_ra)
        end
        @test @filecheck begin
            @check_not "algorithm"
            @check "precision = [HIGHEST, HIGHEST]"
            repr(hlo)
        end

        hlo = with_config(;
            dot_general_precision=(PrecisionConfig.HIGH, PrecisionConfig.DEFAULT)
        ) do
            @code_hlo *(x_ra, y_ra)
        end
        # Column-major transpose folding swaps operands to (%arg1, %arg0), so
        # precision_config swaps accordingly to keep HIGH on %arg0 and DEFAULT on %arg1.
        @test @filecheck begin
            @check_not "algorithm"
            @check "stablehlo.dot_general %arg1, %arg0"
            @check_same "precision = [DEFAULT, HIGH]"
            repr(hlo)
        end

        a_ra = Reactant.to_rarray(ones(Float32, 16))
        b_ra = Reactant.to_rarray(ones(Float32, 16))
        reduce_mul(a, b) = sum(a .* b)

        hlo = @code_hlo reduce_mul(a_ra, b_ra)
        @test @filecheck begin
            @check "stablehlo.dot_general"
            @check_not "HIGHEST"
            repr(hlo)
        end

        hlo = with_config(; dot_general_precision=PrecisionConfig.HIGH) do
            @code_hlo reduce_mul(a_ra, b_ra)
        end
        @test @filecheck begin
            @check "stablehlo.dot_general"
            @check "precision = [HIGH, HIGH]"
            repr(hlo)
        end

        hlo = with_config(; dot_general_precision=PrecisionConfig.HIGHEST) do
            @code_hlo reduce_mul(a_ra, b_ra)
        end
        @test @filecheck begin
            @check "stablehlo.dot_general"
            @check "precision = [HIGHEST, HIGHEST]"
            repr(hlo)
        end
    end

    @testset "Algorithm" begin
        @test_throws ErrorException with_config(;
            dot_general_algorithm=DotGeneralAlgorithmPreset.ANY_F8_ANY_F8_F32
        ) do
            @code_hlo *(x_ra, y_ra)
        end

        hlo = with_config(; dot_general_algorithm=DotGeneralAlgorithmPreset.F32_F32_F32) do
            @code_hlo *(x_ra, y_ra)
        end
        @test @filecheck begin
            @check "algorithm ="
            repr(hlo)
        end

        @test_throws AssertionError with_config(;
            dot_general_algorithm=DotGeneralAlgorithmPreset.F64_F64_F64
        ) do
            @code_hlo *(x_ra, y_ra)
        end

        x_ra = Reactant.to_rarray(ones(Float16, 4, 4))
        y_ra = Reactant.to_rarray(ones(Float16, 4, 4))

        hlo = with_config(;
            dot_general_algorithm=DotGeneralAlgorithm(
                Float16, Float16, Float32, 1, 1, 1, false
            ),
        ) do
            @code_hlo *(x_ra, y_ra)
        end

        @test @filecheck begin
            @check "algorithm = <lhs_precision_type = f16, rhs_precision_type = f16, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false>"
            repr(hlo)
        end
    end
end

@testset "Convolution Config" begin
    opts = Reactant.CompileOptions()
    default_passes = Reactant.Compiler.optimization_passes(opts; self_to_convolution=true)
    @test occursin("self_subtract_to_convolution_like(0)", default_passes)

    high_passes = with_config(; convolution_precision=PrecisionConfig.HIGH) do
        Reactant.Compiler.optimization_passes(opts; self_to_convolution=true)
    end
    @test occursin("self_subtract_to_convolution_like(0,1)", high_passes)

    highest_passes = with_config(; convolution_precision=PrecisionConfig.HIGHEST) do
        Reactant.Compiler.optimization_passes(opts; self_to_convolution=true)
    end
    @test occursin("self_subtract_to_convolution_like(0,2)", highest_passes)

    prev_sum_to_conv = Reactant.Compiler.SUM_TO_CONV[]
    try
        Reactant.Compiler.SUM_TO_CONV[] = true
        c_ra = Reactant.to_rarray(ones(Float32, 1095))
        sum_slices(x) = @views (x[1:1092] .+ x[2:1093]) .- x[3:1094]

        hlo = @code_hlo sum_slices(c_ra)
        @test @filecheck begin
            @check "stablehlo.convolution"
            @check_not "precision_config"
            repr(hlo)
        end

        hlo = with_config(; convolution_precision=PrecisionConfig.HIGH) do
            @code_hlo sum_slices(c_ra)
        end
        @test @filecheck begin
            @check "stablehlo.convolution"
            @check_same "precision_config = [#stablehlo<precision HIGH>, #stablehlo<precision HIGH>]"
            repr(hlo)
        end

        hlo = with_config(; convolution_precision=PrecisionConfig.HIGHEST) do
            @code_hlo sum_slices(c_ra)
        end
        @test @filecheck begin
            @check "stablehlo.convolution"
            @check_same "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
            repr(hlo)
        end
    finally
        Reactant.Compiler.SUM_TO_CONV[] = prev_sum_to_conv
    end
end
