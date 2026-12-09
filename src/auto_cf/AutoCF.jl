macro lk(args...)
    return quote
        $(
            [
                :(
                        let val = $(esc(p))
                            global $(esc(p)) = val
                    end
                    ) for p in args
            ]...
        )
    end
end

const AUTO_CF_LOG = Ref(false)

include("code_info_normalization.jl")
include("code_ir_utils.jl")
include("structure_detection.jl")
include("traced_utils.jl")
include("type_inference.jl")
include("optimizer.jl")

#TODO: Set{Int} -> BitSet
