import ProtoBuf as PB
using ProtoBuf: OneOf
using ProtoBuf.EnumX: @enumx

export GpuComputeCapabilityProto


struct GpuComputeCapabilityProto
    compute_capability::Union{Nothing,OneOf{<:Union{CudaComputeCapabilityProto,RocmComputeCapabilityProto,OneAPIComputeCapabilityProto}}}
end
PB.oneof_field_types(::Type{GpuComputeCapabilityProto}) = (;
    compute_capability = (;cuda_compute_capability=CudaComputeCapabilityProto, rocm_compute_capability=RocmComputeCapabilityProto, oneapi_compute_capability=OneAPIComputeCapabilityProto),
)
PB.default_values(::Type{GpuComputeCapabilityProto}) = (;cuda_compute_capability = nothing, rocm_compute_capability = nothing, oneapi_compute_capability = nothing)
PB.field_numbers(::Type{GpuComputeCapabilityProto}) = (;cuda_compute_capability = 1, rocm_compute_capability = 2, oneapi_compute_capability = 3)

function PB.decode(d::PB.AbstractProtoDecoder, ::Type{<:GpuComputeCapabilityProto}, _endpos::Int=0, _group::Bool=false)
    compute_capability = nothing
    while !PB.message_done(d, _endpos, _group)
        field_number, wire_type = PB.decode_tag(d)
        if field_number == 1
            compute_capability = OneOf(:cuda_compute_capability, PB.decode(d, Ref{CudaComputeCapabilityProto}))
        elseif field_number == 2
            compute_capability = OneOf(:rocm_compute_capability, PB.decode(d, Ref{RocmComputeCapabilityProto}))
        elseif field_number == 3
            compute_capability = OneOf(:oneapi_compute_capability, PB.decode(d, Ref{OneAPIComputeCapabilityProto}))
        else
            Base.skip(d, wire_type)
        end
    end
    return GpuComputeCapabilityProto(compute_capability)
end

function PB.encode(e::PB.AbstractProtoEncoder, x::GpuComputeCapabilityProto)
    initpos = position(e.io)
    if isnothing(x.compute_capability);
    elseif x.compute_capability.name === :cuda_compute_capability
        PB.encode(e, 1, x.compute_capability[]::CudaComputeCapabilityProto)
    elseif x.compute_capability.name === :rocm_compute_capability
        PB.encode(e, 2, x.compute_capability[]::RocmComputeCapabilityProto)
    elseif x.compute_capability.name === :oneapi_compute_capability
        PB.encode(e, 3, x.compute_capability[]::OneAPIComputeCapabilityProto)
    end
    return position(e.io) - initpos
end
function PB._encoded_size(x::GpuComputeCapabilityProto)
    encoded_size = 0
    if isnothing(x.compute_capability);
    elseif x.compute_capability.name === :cuda_compute_capability
        encoded_size += PB._encoded_size(x.compute_capability[]::CudaComputeCapabilityProto, 1)
    elseif x.compute_capability.name === :rocm_compute_capability
        encoded_size += PB._encoded_size(x.compute_capability[]::RocmComputeCapabilityProto, 2)
    elseif x.compute_capability.name === :oneapi_compute_capability
        encoded_size += PB._encoded_size(x.compute_capability[]::OneAPIComputeCapabilityProto, 3)
    end
    return encoded_size
end
