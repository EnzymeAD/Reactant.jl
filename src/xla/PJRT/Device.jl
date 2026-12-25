struct Device <: XLA.AbstractDevice
    device::Ptr{Cvoid}
end

function XLA.client(device::Device)
    GC.@preserve device begin
        return Client(MLIR.API.DeviceToClient(device.device))
    end
end

function XLA.device_ordinal(device::Device)
    GC.@preserve device begin
        return MLIR.API.PjRtDeviceGetGlobalDeviceId(device.device)
    end
end

function XLA.device_kind(device::Device)
    GC.@preserve device begin
        str = MLIR.API.DeviceGetKind(device.device)
    end
    return XLA.unsafe_string_and_free(str)
end

function XLA.get_local_device_id(device::Device)
    GC.@preserve device begin
        return MLIR.API.PjRtDeviceGetLocalDeviceId(device.device)
    end
end

function XLA.get_local_hardware_id(device::Device)
    GC.@preserve device begin
        return MLIR.API.PjRtDeviceGetLocalHardwareId(device.device)
    end
end

function XLA.is_addressable(device::Device)
    GC.@preserve device begin
        return MLIR.API.pjrt_device_is_addressable(device.device)
    end
end

function XLA.process_index(device::Device)
    GC.@preserve device begin
        return Int(MLIR.API.pjrt_device_process_index(device.device))
    end
end

function XLA._num_device_attributes(device::Device)
    GC.@preserve device begin
        return Int(MLIR.API.pjrt_device_get_attributes_size(device.device))
    end
end

function XLA._get_device_attributes!(
    device::Device, attributes::Vector{XLA.CAPI.PJRT_NamedValue}
)
    GC.@preserve device attributes begin
        return Int(
            MLIR.API.pjrt_device_get_attributes(
                device.device, pointer(attributes), Csize_t(length(attributes))
            ),
        )
    end
end

function XLA._get_device_attribute(device::Device, name::String, out::Ptr)
    GC.@preserve device name begin
        return MLIR.API.pjrt_device_get_attribute(
            device.device, pointer(name), Csize_t(ncodeunits(name)), out
        )
    end
end

function XLA.allocatorstats_internal(device::Device)
    ref = Ref{MLIR.API.JLAllocatorStats}()
    GC.@preserve device begin
        MLIR.API.PjRtDeviceGetAllocatorStats(device.device, ref)
    end
    return ref[]
end
