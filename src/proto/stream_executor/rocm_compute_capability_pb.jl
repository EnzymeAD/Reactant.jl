import ProtoBuf as PB
using ProtoBuf: OneOf
using ProtoBuf.EnumX: @enumx

export RocmComputeCapabilityProto


struct RocmComputeCapabilityProto
    gcn_arch_name::String
end
PB.default_values(::Type{RocmComputeCapabilityProto}) = (;gcn_arch_name = "")
PB.field_numbers(::Type{RocmComputeCapabilityProto}) = (;gcn_arch_name = 1)

function PB.decode(d::PB.AbstractProtoDecoder, ::Type{<:RocmComputeCapabilityProto}, _endpos::Int=0, _group::Bool=false)
    gcn_arch_name = ""
    while !PB.message_done(d, _endpos, _group)
        field_number, wire_type = PB.decode_tag(d)
        if field_number == 1
            gcn_arch_name = PB.decode(d, String)
        else
            Base.skip(d, wire_type)
        end
    end
    return RocmComputeCapabilityProto(gcn_arch_name)
end

function PB.encode(e::PB.AbstractProtoEncoder, x::RocmComputeCapabilityProto)
    initpos = position(e.io)
    !isempty(x.gcn_arch_name) && PB.encode(e, 1, x.gcn_arch_name)
    return position(e.io) - initpos
end
function PB._encoded_size(x::RocmComputeCapabilityProto)
    encoded_size = 0
    !isempty(x.gcn_arch_name) && (encoded_size += PB._encoded_size(x.gcn_arch_name, 1))
    return encoded_size
end
