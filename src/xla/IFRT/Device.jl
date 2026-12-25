struct Device <: XLA.AbstractDevice
    device::Ptr{Cvoid}
end

function XLA.client(device::Device)
    GC.@preserve device begin
        client_ptr = MLIR.API.ifrt_DeviceToClient(device.device)
        return Client(client_ptr)
    end
end

function XLA.device_ordinal(device::Device)
    GC.@preserve device begin
        return MLIR.API.ifrt_DeviceGetGlobalDeviceId(device.device)
    end
end

function XLA.device_kind(device::Device)
    GC.@preserve device begin
        str = MLIR.API.ifrt_DeviceGetKind(device.device)
    end
    return XLA.unsafe_string_and_free(str)
end

function XLA.get_local_device_id(::Device)
    return error("Not implemented for ifrt devices")
end

function XLA.get_local_hardware_id(device::Device)
    GC.@preserve device begin
        return MLIR.API.ifrt_DeviceGetLocalHardwareId(device.device)
    end
end

function XLA.default_memory(device::Device)
    GC.@preserve device begin
        return Memory(MLIR.API.ifrt_DeviceGetDefaultMemory(device.device))
    end
end

function XLA.memories(device::Device)
    memories_size = Ref{Int32}(0)
    GC.@preserve device memories_size begin
        ptr = MLIR.API.ifrt_DeviceGetMemories(device.device, memories_size)
    end
    return [Memory(unsafe_load(ptr, i)) for i in 1:memories_size[]]
end

# TODO(#2235): https://github.com/openxla/xla/blob/ad0814d221883609f784e57dd26914b17f92fbbc/xla/python/ifrt/sharding.cc#L60
function XLA.default_memory(device_list::AbstractVector{Device})
    default_memories = XLA.default_memory.(device_list)
    default_memory_kinds = convert.(MemoryKind, default_memories)
    @assert allequal(default_memory_kinds) "All devices must have the same default memory"
    return first(default_memories)
end

function XLA.client(device_list::AbstractVector{Device})
    clients = XLA.client.(device_list)
    @assert allequal(clients) "All devices must have the same client"
    return first(clients)
end

function XLA.is_addressable(device::Device)
    GC.@preserve device begin
        return MLIR.API.ifrt_DeviceIsAddressable(device.device)
    end
end

function XLA.process_index(device::Device)
    GC.@preserve device begin
        return Int(MLIR.API.ifrt_DeviceGetProcessIndex(device.device))
    end
end

function XLA._num_device_attributes(device::Device)
    GC.@preserve device begin
        return Int(MLIR.API.ifrt_DeviceGetAttributesSize(device.device))
    end
end

function XLA._get_device_attributes!(
    device::Device, attributes::Vector{XLA.CAPI.PJRT_NamedValue}
)
    GC.@preserve device attributes begin
        return Int(
            MLIR.API.ifrt_DeviceGetAttributes(
                device.device, pointer(attributes), Csize_t(length(attributes))
            ),
        )
    end
end

function XLA._get_device_attribute(device::Device, name::String, out::Ptr)
    GC.@preserve device name begin
        return MLIR.API.ifrt_DeviceGetAttribute(
            device.device, pointer(name), Csize_t(ncodeunits(name)), out
        )
    end
end

function XLA.allocatorstats_internal(device::Device)
    ref = Ref{MLIR.API.JLAllocatorStats}()
    GC.@preserve device begin
        MLIR.API.ifrt_device_get_allocator_stats(device.device, ref)
    end
    return ref[]
end
