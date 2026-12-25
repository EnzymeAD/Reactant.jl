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

function _num_device_attributes end
function _get_device_attributes! end
function _get_device_attribute end

"""
    DeviceAttributes{D<:AbstractDevice} <: AbstractDict{String,Any}

Read-only view of the vendor-specific PJRT/IFRT attributes on a device
(for example, `"coords"`, `"core_on_chip"`, and `"slice_index"` on TPUs).
"""
struct DeviceAttributes{D<:AbstractDevice} <: AbstractDict{String,Any}
    device::D
end

"""
    device_attributes(device::AbstractDevice) -> DeviceAttributes

Return a read-only [`DeviceAttributes`](@ref) view over the static vendor-specific
PJRT/IFRT attributes of `device` (for example, `"coords"`, `"core_on_chip"`, and
`"slice_index"` on TPUs).
"""
device_attributes(device::AbstractDevice) = DeviceAttributes(device)

function _unpack_pjrt_named_value_name(nv::Ptr{CAPI.PJRT_NamedValue})::String
    name_size = unsafe_load(nv.name_size)
    return name_size > 0 ? unsafe_string(Ptr{UInt8}(unsafe_load(nv.name)), name_size) : ""
end

function _unpack_pjrt_named_value_data(nv::Ptr{CAPI.PJRT_NamedValue})
    type = unsafe_load(nv.type)
    size = unsafe_load(nv.value_size)
    if type == CAPI.PJRT_NamedValue_kString
        return if size > 0
            unsafe_string(Ptr{UInt8}(unsafe_load(nv.string_value)), size)
        else
            ""
        end
    elseif type == CAPI.PJRT_NamedValue_kBool
        return unsafe_load(nv.bool_value)
    elseif type == CAPI.PJRT_NamedValue_kInt64
        return unsafe_load(nv.int64_value)
    elseif type == CAPI.PJRT_NamedValue_kInt64List
        return if size > 0
            copy(unsafe_wrap(Array, unsafe_load(nv.int64_array_value), size))
        else
            Int64[]
        end
    elseif type == CAPI.PJRT_NamedValue_kFloat
        return unsafe_load(nv.float_value)
    else
        name = _unpack_pjrt_named_value_name(nv)
        error("Unknown device attribute kind $(type) for $(name)")
    end
end

Base.length(attrs::DeviceAttributes) = _num_device_attributes(attrs.device)
Base.isempty(attrs::DeviceAttributes) = length(attrs) == 0

function Base.haskey(attrs::DeviceAttributes, key::AbstractString)
    return _get_device_attribute(attrs.device, String(key), C_NULL)
end
Base.haskey(::DeviceAttributes, key) = false

struct _AttrNotFound end
const _ATTR_NOT_FOUND = _AttrNotFound()

function _lookup_device_attribute(attrs::DeviceAttributes, key::AbstractString)
    name = String(key)
    ref = Ref{CAPI.PJRT_NamedValue}()
    GC.@preserve attrs ref begin
        ptr = Base.unsafe_convert(Ptr{CAPI.PJRT_NamedValue}, ref)
        found = _get_device_attribute(attrs.device, name, ptr)
        found || return _ATTR_NOT_FOUND
        return _unpack_pjrt_named_value_data(ptr)
    end
end

function Base.get(attrs::DeviceAttributes, key::AbstractString, default)
    val = _lookup_device_attribute(attrs, key)
    return val === _ATTR_NOT_FOUND ? default : val
end
Base.get(::DeviceAttributes, key, default) = default

function Base.get(f::Base.Callable, attrs::DeviceAttributes, key::AbstractString)
    val = _lookup_device_attribute(attrs, key)
    return val === _ATTR_NOT_FOUND ? f() : val
end
Base.get(f::Base.Callable, ::DeviceAttributes, key) = f()

function Base.getindex(attrs::DeviceAttributes, key::AbstractString)
    val = _lookup_device_attribute(attrs, key)
    val === _ATTR_NOT_FOUND && throw(KeyError(key))
    return val
end
Base.getindex(::DeviceAttributes, key) = throw(KeyError(key))

function Base.collect(attrs::DeviceAttributes)
    n = length(attrs)
    n == 0 && return Pair{String,Any}[]
    raw = Vector{CAPI.PJRT_NamedValue}(undef, n)
    GC.@preserve attrs raw begin
        actual = _get_device_attributes!(attrs.device, raw)
        while actual > length(raw)
            resize!(raw, actual)
            actual = _get_device_attributes!(attrs.device, raw)
        end
        entries = Vector{Pair{String,Any}}(undef, actual)
        base = pointer(raw)
        stride = sizeof(CAPI.PJRT_NamedValue)
        for i in 1:actual
            nv = base + (i - 1) * stride
            entries[i] =
                _unpack_pjrt_named_value_name(nv) => _unpack_pjrt_named_value_data(nv)
        end
        return entries
    end
end

function Base.iterate(attrs::DeviceAttributes)
    entries = collect(attrs)
    return isempty(entries) ? nothing : (entries[1], (entries, 2))
end

function Base.iterate(::DeviceAttributes, (entries, i)::Tuple{Vector{Pair{String,Any}},Int})
    return i > length(entries) ? nothing : (entries[i], (entries, i + 1))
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
