mutable struct Array <: XLA.AbstractBuffer
    buffer::Ptr{Cvoid}

    function Array(buffer::Ptr{Cvoid}, owned::Bool=true)
        !owned && return new(buffer)
        return finalizer(XLA.free_buffer, new(buffer))
    end
end

function Array(
    client::Client,
    array::Reactant.ReactantPrimitive,
    device::Device=XLA.default_device(client),
    memory_kind::Union{AbstractString,MemoryKind}=convert(
        MemoryKind, XLA.default_memory(device)
    ),
)
    return Array(client, fill(array), device, memory_kind)
end

function Array(
    client::Client,
    array::Base.Array{T,N},
    device::Device=XLA.default_device(client),
    memory_kind::Union{AbstractString,MemoryKind}=convert(
        MemoryKind, XLA.default_memory(device)
    ),
) where {T<:Reactant.ReactantPrimitive,N}
    !(memory_kind isa MemoryKind) && (memory_kind = MemoryKind(memory_kind))
    GC.@preserve client device memory_kind begin
        buffer = MLIR.API.ifrt_client_make_single_shard_array_from_host_buffer(
            client.client,
            array,
            XLA.primitive_type(T),
            N,
            collect(Int64, reverse(size(array))),
            0,
            device.device,
            memory_kind.ptr,
        )
    end
    return Array(buffer)
end

function Array(
    client::Client, array::Base.Array{T,N}, sharding::Sharding
) where {T<:Reactant.ReactantPrimitive,N}
    all_devices = XLA.devices(sharding)
    all_logical_device_ids = collect(Int64, 0:(length(all_devices) - 1))
    hlo_sharding = convert(XLA.HloSharding, sharding)

    slices, _ = XLA.sharding_to_concrete_array_indices(
        hlo_sharding, size(array), all_logical_device_ids
    )

    seen_slice = Dict{NTuple{N,UnitRange{Int64}},Int}()
    host_buffers = Base.Array{T,N}[]
    addressable_shard_indices = Vector{Int64}[]

    cur_shard = 0
    for (slice, device) in zip(slices, all_devices)
        XLA.is_addressable(device) || continue

        if haskey(seen_slice, slice)
            idx = seen_slice[slice]
            push!(addressable_shard_indices[idx], cur_shard)
        else
            host_buffer = let slice = array[slice...]
                slice isa Number ? collect(slice) : slice
            end
            push!(host_buffers, host_buffer)
            push!(addressable_shard_indices, Int64[cur_shard])
            seen_slice[slice] = length(host_buffers)
        end

        cur_shard += 1
    end

    return Array(client, host_buffers, addressable_shard_indices, size(array), sharding)
end

function Array(
    client::Client,
    host_buffers::Vector{Base.Array{T,N}},
    addressable_shard_indices::Vector{Vector{Int64}},
    array_shape,
    sharding::Sharding,
) where {T<:Reactant.ReactantPrimitive,N}
    # Construct using the slower path, the faster path is only implemented for IFRT-Proxy
    # and seems to cause issues with IFRT-PJRT
    all_addressable_devices = filter(XLA.is_addressable, XLA.devices(sharding))

    @assert !isempty(all_addressable_devices) "`IFRT.Array` requires atleast one \
                                               addressable device per process."

    # The single-shard arrays have to stay reachable until they are assembled: each
    # one frees its buffer when it is collected.
    single_device_arrays = Vector{Array}(undef, sum(length, addressable_shard_indices))
    for (i, addr_shard_idxs) in enumerate(addressable_shard_indices)
        for addr_shard_idx in addr_shard_idxs
            idx = addr_shard_idx + 1
            device = all_addressable_devices[idx]
            single_device_arrays[idx] = Array(client, host_buffers[i], device)
        end
    end
    single_device_buffers = Ptr{Cvoid}[array.buffer for array in single_device_arrays]

    array_shape = collect(Int64, reverse(array_shape))

    GC.@preserve client sharding single_device_arrays begin
        buffer = MLIR.API.ifrt_client_assemble_array_from_single_shards(
            client.client,
            length(array_shape),
            array_shape,
            sharding.ptr,
            length(single_device_buffers),
            single_device_buffers,
            2, # kDonateInput
        )
    end

    return Array(buffer)
end

function Array(
    client::Client, array::Base.Array{T,N}, sharding
) where {T<:Reactant.ReactantPrimitive,N}
    @assert sharding isa Reactant.Sharding.AbstractSharding
    if !(sharding isa Reactant.Sharding.HloSharding)
        sharding = Reactant.Sharding.HloSharding(sharding, size(array))
    end

    (; hlo_sharding, mesh) = sharding
    devices = XLA.get_device.((client,), mesh.device_ids)
    ifrt_sharding = Sharding([devices...], hlo_sharding)

    return Array(client, array, ifrt_sharding)
end

@inline function XLA.free_buffer(buffer::Array)
    if buffer.buffer != C_NULL && XLA.is_live[]
        GC.@preserve buffer begin
            MLIR.API.ifrt_free_array(buffer.buffer)
        end
    end
end

Base.ndims(buffer::Array) = GC.@preserve buffer begin
    MLIR.API.ifrt_array_ndims(buffer.buffer)
end

function Base.size(buffer::Array)
    GC.@preserve buffer begin
        sz = MLIR.API.ifrt_array_shape(buffer.buffer)
    end
    return Tuple(unsafe_wrap(Base.Array, sz, ndims(buffer)))
end

function Base.eltype(buffer::Array)
    GC.@preserve buffer begin
        _elt = MLIR.API.ifrt_array_eltype(buffer.buffer)
    end
    return XLA.julia_type(_elt)
end

function XLA.device(buffer::Array)
    devices = XLA.devices(XLA.sharding(buffer))
    length(devices) == 1 && return only(devices)
    return nothing
end

function XLA.client(buffer::Array)
    GC.@preserve buffer begin
        client_ptr = MLIR.API.ifrt_array_to_client(buffer.buffer)
    end
    return Client(client_ptr)
end

XLA.synced_buffer(buffer::Array) = buffer
XLA.unsynced_buffer(buffer::Array) = buffer

function XLA.buffer_on_cpu(::Array)
    return error("IFRT.Array does not support `XLA.buffer_on_cpu`")
end

function XLA.to_host(buffer::Array, data, reactant_sharding)
    reactant_sharding = Reactant.Sharding.unwrap_shardinfo(reactant_sharding)

    if reactant_sharding isa Reactant.Sharding.NoSharding
        # While some client implementations might support directly copying to host, we
        # avoid the complexity of supporting that for now.
        single_device_arrays = disassemble_into_single_device_arrays(buffer, true)
        data_buffer = first(single_device_arrays)
        data_buffer_shape = reverse(size(data_buffer))
        @assert size(data) == data_buffer_shape "Expected data to be of size \
                                                 $(size(data)), got $(data_buffer_shape)"
        GC.@preserve data_buffer begin
            MLIR.API.ifrt_array_copy_to_host_buffer(data_buffer.buffer, data)
        end
        return data
    end

    if reactant_sharding isa Reactant.Sharding.HloSharding
        (; hlo_sharding) = reactant_sharding
    else
        (; hlo_sharding) = Reactant.Sharding.HloSharding(reactant_sharding, size(data))
    end

    client = XLA.client(buffer)
    all_devices = XLA.get_device.((client,), reactant_sharding.mesh.device_ids)

    if all(XLA.is_addressable, all_devices)
        # Take a fast path if all devices are addressable
        if data isa Base.RefValue || ndims(data) == 0
            single_device_arrays = disassemble_into_single_device_arrays(buffer, true)
            XLA.to_host(first(single_device_arrays), data, Reactant.Sharding.NoSharding())
            return nothing
        end

        array_slices, needs_padding = XLA.sharding_to_concrete_array_indices(
            convert(XLA.CondensedOpSharding, hlo_sharding),
            size(data),
            0:(length(all_devices) - 1),
        )

        # For non-divisible shardings (`needs_padding`), XLA SPMD produces uniformly padded
        # `TileShape` buffers on device while IFRT's `HloSharding::Disassemble` attaches
        # unpadded per-shard shapes, causing `PjRtBuffer::ToLiteral` to reject the shape
        # mismatch. Fall through to `replicate_array_to_all_devices` so XLA unpads and
        # replicates the array before copying to host.
        if !needs_padding
            single_device_arrays = disassemble_into_single_device_arrays(buffer, true)
            @assert length(array_slices) == length(single_device_arrays)

            completed = Set{eltype(array_slices)}()
            shard_buf = nothing
            for (slice, arr) in zip(array_slices, single_device_arrays)
                slice ∈ completed && continue
                push!(completed, slice)
                buf_shape = reverse(size(arr))
                if shard_buf === nothing || size(shard_buf) != buf_shape
                    shard_buf = Base.Array{eltype(data)}(undef, buf_shape...)
                end
                XLA.to_host(arr, shard_buf, Reactant.Sharding.NoSharding())
                data[slice...] .= shard_buf
            end
            return nothing
        end
    end

    # Here we need to copy data from all the processes to the host (or unpad a
    # non-divisibly sharded array whose device shards have padded TileShape)
    arr = replicate_array_to_all_devices(
        buffer, reactant_sharding, reactant_sharding.mesh, size(data)
    )
    XLA.to_host(arr, data, Reactant.Sharding.NoSharding())

    return nothing
end

function disassemble_into_single_device_arrays(array::Array, only_addressable_devices::Bool)
    c_single_device_shard_semantics = Int32(!only_addressable_devices)
    narrays = Ref{Int32}(0)
    GC.@preserve array begin
        arrays = MLIR.API.ifrt_array_disassemble_into_single_device_arrays(
            array.buffer, 0, c_single_device_shard_semantics, narrays
        )
    end
    return [Array(unsafe_load(arrays, i)) for i in 1:narrays[]]
end

function replicate_array_to_all_devices(array::Array, sharding, mesh, size_arr)
    is_fully_replicated(XLA.sharding(array)) && return array

    if sharding isa Reactant.Sharding.AbstractSharding
        (; hlo_sharding) = Reactant.Sharding.HloSharding(sharding, size_arr)
        reactant_sharding = sharding
    else
        hlo_sharding = convert(XLA.HloSharding, sharding)
        reactant_sharding = Reactant.Sharding.HloSharding(
            hlo_sharding,
            mesh,
            ntuple(Returns(1), length(size_arr)),
            ntuple(Returns(-1), length(size_arr)),
        )
    end

    XLA.is_replicated(hlo_sharding) && return array

    output_sharding = Reactant.Sharding.NamedSharding(
        mesh, ntuple(Returns(nothing), length(size_arr))
    )

    # Manually write the MLIR for resharding resharding
    ctx = Reactant.ReactantContext()
    MLIR.IR.activate(ctx)

    sdycache = Reactant.Compiler.default_sdycache()
    Reactant.Compiler.activate_sdycache!(sdycache)

    mod = MLIR.IR.Module(MLIR.IR.Location(; context=ctx))

    output_buffer = try
        data_mlir_type = [
            MLIR.IR.TensorType(
                collect(Int, reverse(size_arr)), MLIR.IR.Type(eltype(array))
            ),
        ]

        (; sym_name, mesh_attr) = Reactant.Ops.mesh(mesh; mod)
        common_args = (ctx, sym_name, mesh_attr, size_arr)
        common_kwargs = (; dialect=:sdy, do_transpose=true)
        input_tensor_sharding_attr, _ = Reactant.Sharding.get_tensor_sharding_attribute(
            reactant_sharding, common_args...; common_kwargs...
        )
        output_tensor_sharding_attr, _ = Reactant.Sharding.get_tensor_sharding_attribute(
            output_sharding, common_args...; common_kwargs...
        )

        func = MLIR.Dialects.func.func_(;
            sym_name="main",
            function_type=MLIR.IR.FunctionType(data_mlir_type, data_mlir_type),
            no_inline=true,
            body=MLIR.IR.Region(),
        )
        fnbody = MLIR.IR.Block(data_mlir_type, [MLIR.IR.Location()])
        push!(MLIR.IR.region(func, 1), fnbody)
        MLIR.IR.activate(fnbody)
        try
            MLIR.Dialects.func.return_([MLIR.IR.argument(fnbody, 1)])
        finally
            MLIR.IR.deactivate(fnbody)
        end
        push!(MLIR.IR.body(mod), func)

        MLIR.API.mlirFuncSetArgAttr(func, 0, "sdy.sharding", input_tensor_sharding_attr)
        MLIR.API.mlirFuncSetResultAttr(func, 0, "sdy.sharding", output_tensor_sharding_attr)

        Reactant.Compiler.run_pass_pipeline!(
            mod,
            join(
                [
                    "sdy-propagation-pipeline{update-non-divisible-input-output-shardings=false}",
                    "sdy-close-shardings",
                    "canonicalize",
                    "cse",
                    "xla-sdy-stablehlo-export-pipeline",
                ],
                ",",
            ),
        )

        compile_options = XLA.make_compile_options(;
            device_id=-1,
            num_partitions=length(mesh.device_ids),
            mesh_ids=vec(mesh.device_ids),
            xla_executable_build_options=(;
                use_shardy_partitioner=false, use_spmd_partitioning=true
            ),
        )

        exec = XLA.compile(
            XLA.client(array),
            mod;
            compile_options,
            num_outputs=1,                # unused
            num_parameters=1,             # unused
            is_sharded=true,
            num_replicas=1,
            num_partitions=length(mesh.device_ids),
        )

        only(XLA.execute(exec, (array.buffer,), (UInt8(0),), Val(1)))
    finally
        Reactant.Compiler.release_guard_from_gc_for_module(mod)
        Reactant.Compiler.deactivate_sdycache!(sdycache)
        MLIR.IR.deactivate(ctx)
        MLIR.IR.dispose(ctx)
    end

    return output_buffer
end

function XLA.unsafe_buffer_pointer(::Array)
    return error("IFRT.Array does not support `XLA.unsafe_buffer_pointer`")
end

function XLA.copy_buffer_to_device(::Array, ::Device)
    return error("IFRT.Array does not support `XLA.copy_buffer_to_device`")
end

function XLA.sharding(buffer::Array)
    GC.@preserve buffer begin
        sharding_ptr = MLIR.API.ifrt_array_to_sharding(buffer.buffer)
    end
    return Sharding(sharding_ptr)
end

function copy_arrays_to_device_with_sharding(buffers::Vector{Array}, sharding::Sharding)
    ifrt_client = XLA.client(first(buffers)) # TODO(#2235): check all clients are the same?
    src_buffers = [buffer.buffer for buffer in buffers]
    GC.@preserve ifrt_client sharding begin
        dst_buffers = MLIR.API.ifrt_copy_arrays_to_device_with_sharding(
            ifrt_client.client,
            src_buffers,
            length(buffers),
            sharding.ptr,
            0, # kAlwaysCopy
        )
    end
    dst_arrays = Vector{Array}(undef, length(buffers))
    for i in 1:length(buffers)
        dst_arrays[i] = Array(unsafe_load(dst_buffers, i))
    end
    return dst_arrays
end

function Base.copy(b::Array)
    sharding = XLA.sharding(b)
    if all(XLA.is_addressable, XLA.devices(sharding))
        return Array(GC.@preserve b begin
            MLIR.API.ifrt_copy_array(b.buffer)
        end)
    end

    # Multi-process: `ifrt_copy_array` cannot copy a buffer that spans
    # non-addressable devices.  Copy this process's addressable shards
    # individually, then reassemble using the original sharding.
    client = XLA.client(b)
    sdas = disassemble_into_single_device_arrays(b, true)
    copied_ptrs = Vector{Ptr{Nothing}}(undef, length(sdas))
    for (i, sda) in enumerate(sdas)
        copied_ptrs[i] = GC.@preserve sda begin
            MLIR.API.ifrt_copy_array(sda.buffer)
        end
    end
    arr_shape = collect(Int64, reverse(size(b)))
    buf = GC.@preserve b client sharding begin
        MLIR.API.ifrt_client_assemble_array_from_single_shards(
            client.client,
            length(arr_shape),
            arr_shape,
            sharding.ptr,
            length(copied_ptrs),
            copied_ptrs,
            2, # kDonateInput — donates the per-shard copies, not `b`
        )
    end
    return Array(buf)
end
