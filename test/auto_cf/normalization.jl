using Test, .Reactant
const CC = Core.Compiler

function get_frame(mi::CC.MethodInstance)
    interp = Reactant.ReactantInterpreter()
    world = Base.get_world_counter()
    resul = CC.InferenceResult(mi, CC.typeinf_lattice(interp))
    src = CC.retrieve_code_info(resul.linfo, world)
    frame = CC.InferenceState(resul, src, :no, interp)
    return frame
end

function simple(x)
    if x > 2
        3
    else
        4
    end
end

function simple_ssa(k)
  i = 0
  if k > 0
    i += k
  else
    i -= k
  end
end

function complex(k)
    for i in 0:k
        if i>50
            return i
        end
        return k
    end
    if k > 8
        return k
    else
        return 4
    end
end

function normalized_if(c)
    return c ? 1 : 0
end

@testset "CFG normalization" begin
        frame = get_frame(Base.method_instance(simple_ssa, (Int,)))
        Reactant.normalize_exit!(frame)
        @test all(getfield.(frame.cfg.blocks, :succs) == [[3,2], [4], [4], []])
        frame = get_frame(Base.method_instance(simple, (Int,)))
        Reactant.normalize_exit!(frame)
        @test all(getfield.(frame.cfg.blocks, :succs) == [[3,2], [4], [4], []])
        frame = get_frame(Base.method_instance(complex, (Int,)))
        Reactant.normalize_exit!(frame)
        @test length(frame.cfg.blocks) == 10 && frame.cfg.blocks[end].preds == [3,4,8,9]
        frame = get_frame(Base.method_instance(normalized_if, (Int,)))
        Reactant.normalize_exit!(frame)
        @test all(getfield.(frame.cfg.blocks, :succs) == [[3,2], [4], [4], []])
end
