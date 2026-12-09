include("code_info_analysis.jl")

function mi_key(mi::Core.MethodInstance)::Core.MethodInstance
    return mi
end

@kwdef mutable struct Analysis
    tree::Tree = Tree()
    slotanalysis::Union{Nothing,SlotAnalysis} = nothing
end

function get_slot_analysis(an::Analysis, frame::CC.InferenceState)::SlotAnalysis
    if an.slotanalysis === nothing
        an.slotanalysis = SlotAnalysis(
            fill_slot_definition_map(frame), fill_slot_usage_map(frame)
        )
    end
    return an.slotanalysis::SlotAnalysis
end

invalidate_slot_definition_analysis!(an) = an.slotanalysis = nothing

@kwdef struct MetaData
    analysis_map::Dict{Core.MethodInstance,Analysis} = Dict()
end

const meta = Ref(MetaData())
function get_meta(_::Reactant.ReactantInterp)::MetaData
    meta[]
end

