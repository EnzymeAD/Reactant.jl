abstract type AbstractDevice end

function Base.show(io::IO, ::MIME"text/plain", device::D) where {D<:AbstractDevice}
    print(io, "$(parentmodule(D)).Device($(device.device), \"$(string(device))\")")
    return nothing
end

function device end
function get_local_device_id end
function device_kind end
function default_memory end
function memories end
function is_addressable end
function get_local_hardware_id end

"""
    device_attributes(device::AbstractDevice) -> Dict{String,Any}

Return the static vendor-specific PJRT/IFRT attribute map for `device`
(for example, `"coords"`, `"core_on_chip"`, and `"slice_index"` on TPUs).
"""
function device_attributes end

function _unpack_device_attributes(
    ptr::Ptr{MLIR.API.JLDeviceAttribute}, count::Int64
)::Dict{String,Any}
    attrs = Dict{String,Any}()
    (ptr == C_NULL || count <= 0) && return attrs
    try
        for i in 1:count
            entry = unsafe_load(ptr, i)
            name = unsafe_string(entry.name)
            if entry.kind == MLIR.API.kJLDeviceAttributeString
                attrs[name] = if entry.size > 0
                    unsafe_string(Ptr{UInt8}(entry.string_value), entry.size)
                else
                    ""
                end
            elseif entry.kind == MLIR.API.kJLDeviceAttributeBool
                attrs[name] = entry.int64_value != 0
            elseif entry.kind == MLIR.API.kJLDeviceAttributeInt64
                attrs[name] = entry.int64_value
            elseif entry.kind == MLIR.API.kJLDeviceAttributeInt64List
                attrs[name] = if entry.size > 0
                    copy(unsafe_wrap(Array, entry.int64_list_value, entry.size))
                else
                    Int64[]
                end
            elseif entry.kind == MLIR.API.kJLDeviceAttributeFloat
                attrs[name] = entry.float_value
            else
                error("Unknown device attribute kind $(entry.kind) for $(name)")
            end
        end
    finally
        MLIR.API.reactant_free_device_attributes(ptr, count)
    end
    return attrs
end

"""
    device_ordinal(device::Device)

Given the device, return the corresponding global device ordinal in the client.
"""
function device_ordinal end

function Base.string(device::AbstractDevice)
    _client = client(device)
    pname = platform_name(_client)
    return "$(uppercase(pname)):$(device_ordinal(device)) $(device_kind(device))"
end

# Fallback method, preferably all device implementations overload this
function is_addressable(device::AbstractDevice)
    return device ∈ addressable_devices(client(device))
end

const DEVICE_PROPERTIES_CACHE = Dict{Tuple{Int,String},MLIR.API.DeviceProperties}()

"""
    device_properties(device::AbstractDevice)

Get a struct containing device properties. Which exact fields are populated relies on the
underlying device implementation.
"""
function device_properties(device::AbstractDevice)
    pname = platform_name(client(device))
    local_hardware_id = get_local_hardware_id(device)

    if haskey(DEVICE_PROPERTIES_CACHE, (local_hardware_id, pname))
        return DEVICE_PROPERTIES_CACHE[(local_hardware_id, pname)]
    end

    jldevprops = Ref{MLIR.API.DeviceProperties}()
    if pname == "cuda"
        GC.@preserve jldevprops begin
            MLIR.API.ReactantCudaDeviceGetProperties(jldevprops, local_hardware_id)
        end
    elseif pname == "rocm"
        GC.@preserve jldevprops begin
            MLIR.API.ReactantRocmDeviceGetProperties(jldevprops, local_hardware_id)
        end
    else
        @warn "`get_properties` not implemented for platform: $(pname)" maxlog = 1
    end
    DEVICE_PROPERTIES_CACHE[(local_hardware_id, pname)] = jldevprops[]
    return jldevprops[]
end

"""
    rocm_gcn_arch_name(device::AbstractDevice)

The target ID of a ROCm device, e.g. `"gfx942:sramecc+:xnack-"`, as
`rocdl-attach-target` takes it.
"""
function rocm_gcn_arch_name(device::AbstractDevice)
    buffer = zeros(UInt8, 256)
    GC.@preserve buffer begin
        MLIR.API.ReactantRocmDeviceGetGcnArchName(
            pointer(buffer), length(buffer), get_local_hardware_id(device)
        )
        return unsafe_string(pointer(buffer))
    end
end

function Base.show(io::IO, ::MIME"text/plain", props::MLIR.API.DeviceProperties)
    return print(
        io,
        """
        DeviceProperties
        ----------------
        Total Global Mem: $(_format_bytes(props.totalGlobalMem))
        Shared Mem Per Block: $(_format_bytes(props.sharedMemPerBlock))
        Regs Per Block: $(props.regsPerBlock)
        Warp Size: $(props.warpSize)
        Max Threads Per Block: $(props.maxThreadsPerBlock)
        Max Threads Dim: $(props.maxThreadsDim)
        Max Grid Size: $(props.maxGridSize)
        Total Const Mem: $(_format_bytes(props.totalConstMem))
        Version: $(VersionNumber(props.major, props.minor))
        Multi Processor Count: $(props.multiProcessorCount)
        Can Map Host Memory: $(props.canMapHostMemory)
        L2 Cache Size: $(props.l2CacheSize)
        Max Threads Per Multiprocessor: $(props.maxThreadsPerMultiProcessor)
        """,
    )
end

# only for streaming executors like CUDA / ROCM
mutable struct StreamExecutorDeviceDescription
    ptr::Ptr{Cvoid}

    function StreamExecutorDeviceDescription(ptr::Ptr{Cvoid})
        @assert ptr != C_NULL
        return new(ptr)
    end
end

function StreamExecutorDeviceDescription(device::AbstractDevice)
    panme = platform_name(client(device))
    local_hardware_id = get_local_hardware_id(device)

    if panme == "cuda"
        return StreamExecutorDeviceDescription(
            MLIR.API.CudaGetStreamExecutorDeviceDescription(local_hardware_id)
        )
    else
        error("Unsupported platform: $(panme)")
    end
end

function Base.show(io::IO, ::MIME"text/plain", props::StreamExecutorDeviceDescription)
    GC.@preserve props begin
        str = MLIR.API.deviceDescriptionToString(props.ptr)
    end
    print(io, unsafe_string_and_free(str))
    return nothing
end
