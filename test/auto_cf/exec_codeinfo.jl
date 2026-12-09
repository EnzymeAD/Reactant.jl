
#TODO: integrate this
#=
@testset "simple execution" begin
    ir = Base.code_ircode(+, (Int,Int))[1].first
    Reactant.register_ircode(ir)
    @test Reactant.r(Val{1}(),2,2) == 4
end
=#
