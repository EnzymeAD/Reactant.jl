abstract type RNumber{T<:ReactantPrimitive} <: Number end

abstract type AbstractConcreteNumber{T} <: RNumber{T} end

abstract type RArray{T,N} <: DenseArray{T,N} end

abstract type AbstractConcreteArray{T,N} <: RArray{T,N} end

function Base.getproperty(x::Union{AbstractConcreteArray,AbstractConcreteNumber}, f::Symbol)
    f === :data && x.donated && error("$(typeof(x)) has already been donated!")
    return getfield(x, f)
end

function Base.setproperty!(
    x::Union{AbstractConcreteArray,AbstractConcreteNumber}, f::Symbol, v
)
    f === :data && (x.donated = false)
    return setfield!(x, f, v)
end

function mark_donated!(x::Union{AbstractConcreteArray,AbstractConcreteNumber})
    x.donated && error("Can't donate an already-donated object")
    setfield!(x, :donated, true)
    return nothing
end

has_padding(_) = false
function get_padding(x)
    if hasfield(typeof(x), :padding)
        x.padding !== nothing && return x.padding
    end
    return ntuple(Returns(0), ndims(x))
end

# Traced Types

## MissingTracedValue -- defined in ReactantCore
@leaf MissingTracedValue

## TracedRNumber
mutable struct TracedRNumber{T} <: RNumber{T}
    paths::Tuple
    mlir_data::Union{Nothing,MLIR.IR.Value}

    function TracedRNumber{T}(
        paths::Tuple, mlir_data::Union{Nothing,MLIR.IR.Value}
    ) where {T}
        if !isnothing(mlir_data)
            @assert size(MLIR.IR.type(mlir_data)) == ()
        end
        return new{T}(paths, mlir_data)
    end
end

Base.elsize(::Type{TracedRNumber{T}}) where {T} = sizeof(T)
Base.elsize(::Type{RNumber{T}}) where {T} = sizeof(T)
Base.elsize(::Type{<:AbstractConcreteNumber{T}}) where {T} = sizeof(T)
Base.elsize(::Type{<:AbstractConcreteArray{T}}) where {T} = sizeof(T)

function repath(x::TracedRNumber{T}, paths) where {T}
    return TracedRNumber{T}(paths, TracedUtils.get_mlir_data(x))
end

@leaf TracedRNumber

## TracedRArray
mutable struct TracedRArray{T,N} <: RArray{TracedRNumber{T},N}
    paths::Tuple
    mlir_data::Union{Nothing,MLIR.IR.Value}
    shape::NTuple{N,Int}

    function TracedRArray{T,N}(
        paths::Tuple, mlir_data::Union{Nothing,MLIR.IR.Value}, shape
    ) where {T,N}
        shape = Tuple(shape)
        if !isnothing(mlir_data)
            @assert size(MLIR.IR.type(mlir_data)) == shape "Expected: $(shape), got: $(size(MLIR.IR.type(mlir_data)))"
        end
        return new{T,N}(paths, mlir_data, shape)
    end

    function TracedRArray{T,N}(::UndefInitializer, shape::Vararg{Integer,N}) where {T,N}
        return similar(TracedRArray{T,N}, shape...)
    end

    function TracedRArray{T,N}(::UndefInitializer, shape::NTuple{N,Int}) where {T,N}
        return similar(TracedRArray{T,N}, shape)
    end
end

function repath(x::TracedRArray{T,N}, paths) where {T,N}
    return TracedRArray{T,N}(paths, TracedUtils.get_mlir_data(x), x.shape)
end

@leaf TracedRArray
Adapt.parent_type(::Type{TracedRArray{T,N}}) where {T,N} = TracedRArray{T,N}

## TracedStepRangeLen
struct TracedStepRangeLen{T,R,S,L} <: AbstractRange{T}
    ref::R
    step::S
    len::L
    offset::L
end

@leaf TracedStepRangeLen
function Adapt.parent_type(::Type{TracedStepRangeLen{T,R,S,L}}) where {T,R,S,L}
    return TracedStepRangeLen{T,R,S,L}
end

## TracedUnitRange
## NOTE(#461): we are currently storing the size as a temporary fix to avoid
## dynamic shapes. Once we support that, we can remove the size field
struct TracedUnitRange{T} <: AbstractUnitRange{T}
    start::T
    stop::T
    length::Int  # If < 0, then we need to compute it
    function TracedUnitRange{T}(start::T, stop::T, length::Int=-1) where {T}
        return new(start, unitrange_last(start, stop), length)
    end
end

function unitrange_last(start::Integer, stop::Integer)
    return ifelse(stop >= start, stop, convert(typeof(stop), start - oneunit(start - stop)))
end
function unitrange_last(start, stop)
    return ifelse(
        stop >= start,
        convert(typeof(stop), start + floor(stop - start)),
        convert(typeof(stop), start - oneunit(start - stop)),
    )
end

@leaf TracedUnitRange
Adapt.parent_type(::Type{TracedUnitRange{T}}) where {T} = TracedUnitRange{T}

## TracedRational
struct TracedRational{
    T<:Union{<:Integer,<:AbstractConcreteNumber{<:Integer},TracedRNumber{<:Integer}}
} <: Real
    num::T
    den::T
end

@leaf TracedRational
Adapt.parent_type(::Type{TracedRational{T}}) where {T} = TracedRational{T}

const AnyTracedRArray{T,N} = AbstractArray{TracedRNumber{T},N}
const AnyTracedRVector{T} = AnyTracedRArray{T,1}
const AnyTracedRMatrix{T} = AnyTracedRArray{T,2}
const AnyTracedRVecOrMat{T} = Union{AnyTracedRVector{T},AnyTracedRMatrix{T}}

# Concrete Types
## ConcretePJRTNumber
mutable struct ConcretePJRTNumber{T,D} <: AbstractConcreteNumber{T}
    data::NTuple{D,XLA.PJRT.AsyncBuffer}
    sharding::Sharding.ShardInfo
    donated::Bool

    function ConcretePJRTNumber{T,D}(
        data::NTuple{D,XLA.PJRT.AsyncBuffer}, sharding::Sharding.ShardInfo
    ) where {T,D}
        return new{T,D}(data, sharding, false)
    end
end

ConcretePJRTNumber{T,1}(x::Number) where {T} = ConcretePJRTNumber{T}(x)

function ConcretePJRTNumber{T}(data::Tuple{XLA.PJRT.AsyncBuffer}) where {T}
    return ConcretePJRTNumber{T,1}(data, Sharding.NoShardInfo())
end

function ConcretePJRTNumber{T}(data::NTuple{D,XLA.PJRT.AsyncBuffer}, sharding) where {T,D}
    return ConcretePJRTNumber{T,D}(data, sharding)
end

@leaf ConcretePJRTNumber

function ConcretePJRTNumber{T}(data::T2; kwargs...) where {T<:Number,T2<:Number}
    carray = ConcretePJRTArray(fill(convert(T, data)); kwargs...)
    if !Sharding.is_sharded(carray.sharding)
        return ConcretePJRTNumber{T,1}((carray.data[1],), carray.sharding)
    end
    @assert all(isnothing, carray.sharding.partition_spec) "ConcretePJRTNumber cannot be \
                                                            sharded"
    return ConcretePJRTNumber{T,length(carray.data)}(carray.data, carray.sharding)
end
function ConcretePJRTNumber{T}(
    data::ConcretePJRTNumber{T2}; kwargs...
) where {T<:Number,T2<:Number}
    return ConcretePJRTNumber{T}(
        convert(T, data);
        client=XLA.client(data),
        device=XLA.device(data),
        data.sharding,
        kwargs...,
    )
end
function ConcretePJRTNumber(data::T; kwargs...) where {T<:Number}
    return ConcretePJRTNumber{T}(data; kwargs...)
end

function ConcretePJRTNumber(data::ConcretePJRTNumber; kwargs...)
    return ConcretePJRTNumber(
        to_number(data);
        client=XLA.client(data),
        device=XLA.device(data),
        data.sharding,
        kwargs...,
    )
end

## ConcretePJRTArray
mutable struct ConcretePJRTArray{T,N,D} <: AbstractConcreteArray{T,N}
    data::NTuple{D,XLA.PJRT.AsyncBuffer}
    shape::NTuple{N,Int}
    sharding::Sharding.ShardInfo
    donated::Bool

    function ConcretePJRTArray{T,N,D}(
        data::NTuple{D,XLA.PJRT.AsyncBuffer},
        shape::NTuple{N,Int},
        sharding::Sharding.ShardInfo,
    ) where {T,N,D}
        return new{T,N,D}(data, shape, sharding, false)
    end
end

@leaf ConcretePJRTArray
Adapt.parent_type(::Type{<:ConcretePJRTArray{T,N}}) where {T,N} = ConcretePJRTArray{T,N}
function Adapt.parent_type(::Type{ConcretePJRTArray{T,N,D}}) where {T,N,D}
    return ConcretePJRTArray{T,N,D}
end

# TODO(#2229): (Deprecated): remove in v0.3
Base.@deprecate ConcretePJRTArray(data::Number; kwargs...) ConcretePJRTNumber(
    data; kwargs...
)

function ConcretePJRTArray{T,N}(
    data::Tuple{XLA.PJRT.AsyncBuffer}, shape::NTuple{N,Int}
) where {T,N}
    return ConcretePJRTArray{T,N,1}(data, shape, Sharding.NoShardInfo())
end
function ConcretePJRTArray{T,N}(
    data::NTuple{D,XLA.PJRT.AsyncBuffer}, shape::NTuple{N,Int}, sharding
) where {T,N,D}
    return ConcretePJRTArray{T,N,D}(data, shape, sharding)
end

function ConcretePJRTArray(
    data::Array{T,N};
    client::Union{Nothing,XLA.PJRT.Client}=nothing,
    idx::Union{Int,Nothing}=nothing,
    device::Union{Nothing,XLA.PJRT.Device}=nothing,
    sharding::Sharding.AbstractSharding=Sharding.NoSharding(),
) where {T,N}
    theclient, thedevice = _select_client_and_device(
        client, idx, device, sharding, Val(:PJRT)
    )
    sharded_data, shardinfo = sharding(theclient, thedevice, data)
    shape = size(data)
    nsharded = length(sharded_data)
    return ConcretePJRTArray{T,N,nsharded}(sharded_data, shape, shardinfo)
end

Base.wait(x::Union{ConcretePJRTArray,ConcretePJRTNumber}) = foreach(wait, x.data)
XLA.client(x::Union{ConcretePJRTArray,ConcretePJRTNumber}) = XLA.client(x.data)
function XLA.device(x::Union{ConcretePJRTArray,ConcretePJRTNumber})
    x.sharding isa Sharding.NoShardInfo && return XLA.device(only(x.data))
    return nothing # This is intentional to make constructing ConcretePJRTArrays easier
end

const ConcretePJRTScalar{T} = Union{ConcretePJRTArray{T,0},ConcretePJRTNumber{T}}
const WrappedConcretePJRTArray{T,N,D} = WrappedArray{
    T,N,ConcretePJRTArray,ConcretePJRTArray{T,N,D}
}
const AnyConcretePJRTArray{T,N,D} = Union{
    ConcretePJRTArray{T,N,D},WrappedConcretePJRTArray{T,N,D}
}

function ConcretePJRTArray(x::AnyConcretePJRTArray; kwargs...)
    return ConcretePJRTArray{eltype(x),ndims(x)}(x; kwargs...)
end
function ConcretePJRTArray{T}(x::AnyConcretePJRTArray; kwargs...) where {T}
    return ConcretePJRTArray{T,ndims(x)}(x; kwargs...)
end
function ConcretePJRTArray{T,N}(x::AnyConcretePJRTArray; kwargs...) where {T,N}
    ancestor_x = ancestor(x)
    return ConcretePJRTArray(
        convert(Array{T,N}, x);
        client=XLA.client(ancestor_x),
        device=XLA.device(ancestor_x),
        sharding=ancestor_x.sharding,
        kwargs...,
    )
end

# While sharding is part of IFRT.Array, we still need to carry it around for compiling the
# MLIR module.
## ConcreteIFRTNumber
mutable struct ConcreteIFRTNumber{T} <: AbstractConcreteNumber{T}
    data::XLA.IFRT.AsyncArray
    sharding::Sharding.ShardInfo
    donated::Bool

    function ConcreteIFRTNumber{T}(
        data::XLA.IFRT.AsyncArray, sharding::Sharding.ShardInfo
    ) where {T}
        return new{T}(data, sharding, false)
    end
end

function ConcreteIFRTNumber{T}(data::XLA.IFRT.AsyncArray) where {T}
    return ConcreteIFRTNumber{T}(data, Sharding.NoShardInfo())
end

@leaf ConcreteIFRTNumber

function ConcreteIFRTNumber{T}(data::T2; kwargs...) where {T<:Number,T2<:Number}
    carray = ConcreteIFRTArray(fill(convert(T, data)); kwargs...)
    return ConcreteIFRTNumber{T}(carray.data, carray.sharding)
end
function ConcreteIFRTNumber{T}(
    data::ConcreteIFRTNumber{T2}; kwargs...
) where {T<:Number,T2<:Number}
    return ConcreteIFRTNumber{T}(
        convert(T, data);
        client=XLA.client(data),
        device=XLA.device(data),
        data.sharding,
        kwargs...,
    )
end
function ConcreteIFRTNumber(data::T; kwargs...) where {T<:Number}
    return ConcreteIFRTNumber{T}(data; kwargs...)
end

function ConcreteIFRTNumber(data::ConcreteIFRTNumber; kwargs...)
    return ConcreteIFRTNumber(
        to_number(data);
        client=XLA.client(data),
        device=XLA.device(data),
        data.sharding,
        kwargs...,
    )
end

## ConcreteIFRTArray
mutable struct ConcreteIFRTArray{T,N,P<:Union{Nothing,NTuple{N,Int}}} <:
               AbstractConcreteArray{T,N}
    data::XLA.IFRT.AsyncArray
    shape::NTuple{N,Int}
    sharding::Sharding.ShardInfo
    donated::Bool
    padding::P

    function ConcreteIFRTArray{T,N}(
        data::XLA.IFRT.AsyncArray,
        shape::NTuple{N,Int},
        sharding::Sharding.ShardInfo,
        padding::Union{Nothing,NTuple{N,Int}}=nothing,
    ) where {T,N}
        return new{T,N,typeof(padding)}(data, shape, sharding, false, padding)
    end
end

has_padding(::ConcreteIFRTArray{T,N,Nothing}) where {T,N} = false
has_padding(x::ConcreteIFRTArray{T,N,P}) where {T,N,P} = !all(iszero, x.padding)

@leaf ConcreteIFRTArray

Adapt.parent_type(::Type{<:ConcreteIFRTArray{T,N}}) where {T,N} = ConcreteIFRTArray{T,N}

function ConcreteIFRTArray{T,N}(data::XLA.IFRT.AsyncArray, shape::NTuple{N,Int}) where {T,N}
    return ConcreteIFRTArray{T,N}(data, shape, Sharding.NoShardInfo())
end
function ConcreteIFRTArray{T,N}(
    data::XLA.IFRT.AsyncArray, shape::NTuple{N,Int}, sharding
) where {T,N}
    return ConcreteIFRTArray{T,N}(data, shape, sharding)
end

function ConcreteIFRTArray(
    data::Array{T,N};
    client::Union{Nothing,XLA.IFRT.Client}=nothing,
    idx::Union{Int,Nothing}=nothing,
    device::Union{Nothing,XLA.IFRT.Device}=nothing,
    sharding::Sharding.AbstractSharding=Sharding.NoSharding(),
) where {T,N}
    theclient, thedevice = _select_client_and_device(
        client, idx, device, sharding, Val(:IFRT)
    )
    shape = size(data)
    sharded_data, shardinfo, padding = sharding(theclient, thedevice, data)
    return ConcreteIFRTArray{T,N}(sharded_data, shape, shardinfo, padding)
end

# Assemble data from multiple arrays. Needed in distributed setting where each process wont
# have enough host memory to hold all the arrays. We assume that the data is only provided
# for all of the addressable devices.
# TODO(#2257): Implement Padding for this version. A bit more finicky that the above case
function ConcreteIFRTArray(
    data::Vector{Array{T,N}},
    array_size::Dims{N},
    data_to_addressable_shard::Vector{Vector{Int64}}=[[i] for i in 1:length(data)];
    client::Union{Nothing,XLA.IFRT.Client}=nothing,
    sharding::Sharding.AbstractSharding,
) where {T,N}
    @assert Sharding.is_sharded(sharding)
    @assert length(data) == length(data_to_addressable_shard)

    client = client === nothing ? XLA.default_backend(Val(:IFRT)) : client

    sharding = Sharding.replicate_singleton_dims(sharding, array_size)
    (; hlo_sharding) = Sharding.HloSharding(sharding, array_size)
    all_devices = XLA.get_device.((client,), sharding.mesh.device_ids)
    ifrt_sharding = XLA.IFRT.Sharding(all_devices, hlo_sharding)

    # Validate that all the slices are as we expected them to be
    slices, _ = XLA.sharding_to_concrete_array_indices(
        hlo_sharding, array_size, 0:(length(all_devices) - 1)
    )
    addressable_slices = [
        slice for (slice, device) in zip(slices, all_devices) if XLA.is_addressable(device)
    ]
    for (i, slice) in enumerate(addressable_slices)
        idx = findfirst(Base.Fix1(in, i), data_to_addressable_shard)
        @assert idx !== nothing
        @assert size(data[idx]) == length.(slice) "Expected data[$idx] to be at \
                                                   $(slice), but got size \
                                                   $(size(data[idx]))"
    end

    # Make the mapping 0-indexed
    @inbounds for shard_idxs in data_to_addressable_shard
        shard_idxs .-= 1
    end
    ifrt_array = XLA.IFRT.AsyncArray(
        XLA.IFRT.Array(client, data, data_to_addressable_shard, array_size, ifrt_sharding),
        nothing,
    )
    return ConcreteIFRTArray{T,N}(
        ifrt_array, array_size, Sharding.ShardInfo(sharding, slices)
    )
end

@enumx InterpolationType begin
    Nearest
    Linear
end

function InterpolateArray(
    local_cpu_array::AbstractArray{T,N},
    final_grid_size::Dims{N},
    sharding::Sharding.AbstractSharding,
    interpolation::InterpolationType.T,
    halo::Dims{N}=ntuple(_ -> 0, N);
    client=nothing,
) where {T,N}
    @assert Sharding.is_sharded(sharding)
    client = client === nothing ? XLA.default_backend(Val(:IFRT)) : client
    @assert client isa XLA.IFRT.Client "InterpolateArray currently only supports IFRT client"
    (; hlo_sharding) = Sharding.HloSharding(sharding, final_grid_size)
    all_devices = XLA.get_device.((client,), sharding.mesh.device_ids)

    addressable_device_indices = [
        i - 1 for (i, device) in enumerate(all_devices) if XLA.is_addressable(device)
    ]

    addressable_slices, _ = XLA.sharding_to_concrete_array_indices(
        hlo_sharding, final_grid_size, addressable_device_indices
    )
    src_size = size(local_cpu_array)
    ordered_buffers = Vector{Array{T,N}}(undef, length(addressable_slices))
    for (buf_idx, slice) in enumerate(addressable_slices)
        shard_shape = length.(slice)
        if interpolation == InterpolationType.Nearest
            src_idx_ranges = ntuple(N) do dim
                I_range = slice[dim]
                N_dim, M_dim = final_grid_size[dim], src_size[dim]
                H = halo[dim]

                [
                    begin
                        if I <= H
                            clamp(I, 1, M_dim)
                        elseif I >= N_dim - H + 1
                            clamp(M_dim - N_dim + I, 1, M_dim)
                        else
                            I_shifted = I - H
                            N_dim_shifted = N_dim - 2 * H
                            M_dim_shifted = M_dim - 2 * H

                            if N_dim_shifted <= 0 || M_dim_shifted <= 0
                                clamp(I, 1, M_dim)
                            else
                                idx_shifted =
                                    (I_shifted * M_dim_shifted + N_dim_shifted - 1) ÷
                                    N_dim_shifted
                                clamp(idx_shifted + H, 1, M_dim)
                            end
                        end
                    end for I in I_range
                ]
            end
            buf = Array{T,N}(undef, shard_shape)
            for I in CartesianIndices(shard_shape)
                idx = ntuple(dim -> src_idx_ranges[dim][I.I[dim]], N)
                buf[I] = local_cpu_array[CartesianIndex(idx)]
            end
        elseif interpolation == InterpolationType.Linear
            # We use cell-centered interpolation to map target grid indices to source grid indices.
            # A point at target index `I` maps to `(I - 0.5) * (M_dim / N_dim) + 0.5` in the source grid.
            # This ensures that we match Oceananigans' interpolation behavior.
            # We compute this mapping using pure integers to avoid floating-point inaccuracies.
            # If halo > 0, the mapping is applied to the region between halos.
            lows = ntuple(N) do dim
                I_range = slice[dim]
                N_dim, M_dim = final_grid_size[dim], src_size[dim]
                H = halo[dim]

                [
                    begin
                        if I <= H
                            clamp(I, 1, M_dim)
                        elseif I >= N_dim - H + 1
                            clamp(M_dim - N_dim + I, 1, M_dim)
                        else
                            I_shifted = I - H
                            N_dim_shifted = N_dim - 2 * H
                            M_dim_shifted = M_dim - 2 * H

                            a = (2 * I_shifted - 1) * M_dim_shifted + N_dim_shifted
                            b = 2 * N_dim_shifted
                            low_shifted = a ÷ b
                            clamp(low_shifted + H, 1, M_dim)
                        end
                    end for I in I_range
                ]
            end

            highs = ntuple(N) do dim
                I_range = slice[dim]
                N_dim, M_dim = final_grid_size[dim], src_size[dim]
                H = halo[dim]

                [
                    begin
                        if I <= H
                            clamp(I, 1, M_dim)
                        elseif I >= N_dim - H + 1
                            clamp(M_dim - N_dim + I, 1, M_dim)
                        else
                            I_shifted = I - H
                            N_dim_shifted = N_dim - 2 * H
                            M_dim_shifted = M_dim - 2 * H

                            a = (2 * I_shifted - 1) * M_dim_shifted + N_dim_shifted
                            b = 2 * N_dim_shifted
                            low_shifted = a ÷ b
                            clamp(low_shifted + 1 + H, 1, M_dim)
                        end
                    end for I in I_range
                ]
            end

            dens = ntuple(N) do dim
                H = halo[dim]
                2 * max(1, final_grid_size[dim] - 2 * H)
            end
            total_den = prod(dens)

            rems = ntuple(N) do dim
                I_range = slice[dim]
                N_dim, M_dim = final_grid_size[dim], src_size[dim]
                H = halo[dim]

                [
                    begin
                        if I <= H || I >= N_dim - H + 1
                            0
                        else
                            I_shifted = I - H
                            N_dim_shifted = N_dim - 2 * H
                            M_dim_shifted = M_dim - 2 * H

                            a = (2 * I_shifted - 1) * M_dim_shifted + N_dim_shifted
                            b = 2 * N_dim_shifted
                            a % b
                        end
                    end for I in I_range
                ]
            end
            buf = Array{T,N}(undef, shard_shape)
            corner_space = CartesianIndices(ntuple(_ -> 2, N))
            for I in CartesianIndices(shard_shape)
                sum_val = zero(T)
                for c in corner_space
                    idx = ntuple(
                        dim -> c[dim] == 1 ? lows[dim][I.I[dim]] : highs[dim][I.I[dim]], N
                    )

                    w_int = prod(
                        ntuple(dim -> if c[dim] == 1
                            (dens[dim] - rems[dim][I.I[dim]])
                        else
                            rems[dim][I.I[dim]]
                        end, N)
                    )

                    sum_val += w_int * local_cpu_array[CartesianIndex(idx)]
                end
                buf[I] = sum_val / total_den
            end
        else
            error("Unsupported interpolation type")
        end
        ordered_buffers[buf_idx] = buf
    end
    return ConcreteIFRTArray(ordered_buffers, final_grid_size; client, sharding)
end

Base.wait(x::Union{ConcreteIFRTArray,ConcreteIFRTNumber}) = wait(x.data)
XLA.client(x::Union{ConcreteIFRTArray,ConcreteIFRTNumber}) = XLA.client(x.data)
function XLA.device(x::Union{ConcreteIFRTArray,ConcreteIFRTNumber})
    return XLA.device(x.data)
end

const ConcreteIFRTScalar{T} = Union{ConcreteIFRTArray{T,0},ConcreteIFRTNumber{T}}
const WrappedConcreteIFRTArray{T,N,S} = WrappedArray{
    T,N,ConcreteIFRTArray,ConcreteIFRTArray{T,N,S}
}
const AnyConcreteIFRTArray{T,N,S} = Union{
    ConcreteIFRTArray{T,N,S},WrappedConcreteIFRTArray{T,N,S}
}

function ConcreteIFRTArray(x::AnyConcreteIFRTArray; kwargs...)
    return ConcreteIFRTArray{eltype(x),ndims(x)}(x; kwargs...)
end
function ConcreteIFRTArray{T}(x::AnyConcreteIFRTArray; kwargs...) where {T}
    return ConcreteIFRTArray{T,ndims(x)}(x; kwargs...)
end
function ConcreteIFRTArray{T,N}(x::AnyConcreteIFRTArray; kwargs...) where {T,N}
    ancestor_x = ancestor(x)
    return ConcreteIFRTArray(
        convert(Array{T,N}, x);
        client=XLA.client(ancestor_x),
        device=XLA.device(ancestor_x),
        sharding=ancestor_x.sharding,
        kwargs...,
    )
end

# RNGs
struct ReactantRNG{S<:Union{<:AbstractConcreteArray{UInt64,1},TracedRArray{UInt64,1}}} <:
       Random.AbstractRNG
    seed::S
    algorithm::String
end

Base.@deprecate_binding ConcreteRNG ReactantRNG
Base.@deprecate_binding TracedRNG ReactantRNG

"""
    ConcreteRArray{T}(
        undef, shape::Dims;
        client::Union{Nothing,XLA.AbstractClient} = nothing,
        device::Union{Nothing,XLA.AbstractDevice} = nothing,
        sharding::Sharding.AbstractSharding = Sharding.NoSharding(),
    )

    ConcretePJRTArray{T}(undef, shape::Integer...; kwargs...)

    ConcreteRArray(data::AbstractArray; kwargs...)

    ConcreteRArray{T}(data::AbstractArray; kwargs...)

    ConcreteRArray{T,N}(data::AbstractArray; kwargs...)

Allocate an uninitialized `ConcreteRArray` of element type `T` and size
`shape` or convert an `AbstractArray` to a `ConcreteRArray`. In the parametric
forms the data is converted to element type `T` (and must have `N` dimensions
when `N` is given), mirroring `Array{T,N}(data)`.

# Implementation

Depending on the Reactant `xla_runtime` preference setting, `ConcreteRArray`
is an alias for `ConcretePJRTArray` or `ConcreteIFRTArray`. User code should
use `ConcreteRArray`.
"""
const ConcreteRArray = @static if XLA.REACTANT_XLA_RUNTIME == "PJRT"
    ConcretePJRTArray
elseif XLA.REACTANT_XLA_RUNTIME == "IFRT"
    ConcreteIFRTArray
end

"""
    ConcreteRNumber(
        x::Number;
        client::Union{Nothing,XLA.AbstractClient} = nothing,
        device::Union{Nothing,XLA.AbstractDevice} = nothing,
        sharding::Sharding.AbstractSharding = Sharding.NoSharding(),
    )

    ConcreteRNumber{T<:Number}(x; kwargs...)

Wrap a `Number` in a `ConcreteRNumber`.

# Implementation

Depending on the Reactant `xla_runtime` preference setting, `ConcreteRArray`
is an alias for `ConcretePJRTNumber` or `ConcreteIFRTNumber`. User code should
use `ConcreteRNumber`.
"""
const ConcreteRNumber = @static if XLA.REACTANT_XLA_RUNTIME == "PJRT"
    ConcretePJRTNumber
elseif XLA.REACTANT_XLA_RUNTIME == "IFRT"
    ConcreteIFRTNumber
end

## Other Aliases based on the set preferences
@static if XLA.REACTANT_XLA_RUNTIME == "PJRT"
    const AnyConcreteRArray = AnyConcretePJRTArray
elseif XLA.REACTANT_XLA_RUNTIME == "IFRT"
    const AnyConcreteRArray = AnyConcreteIFRTArray
end

const UnionAnyConcreteRArray{T,N,S} = Union{
    AnyConcreteIFRTArray{T,N,S},AnyConcretePJRTArray{T,N,S}
}

for aType in (:ConcretePJRTArray, :ConcreteIFRTArray)
    @eval begin
        function $(aType){T}(
            ::UndefInitializer, shape::Vararg{Integer,N}; kwargs...
        ) where {T,N}
            return $(aType){T,N}(undef, Dims(shape); kwargs...)
        end

        function $(aType){T}(
            ::UndefInitializer, shape::NTuple{N,Integer}; kwargs...
        ) where {T,N}
            return $(aType){T,N}(undef, Dims(shape); kwargs...)
        end

        function $(aType){T,N}(
            ::UndefInitializer, shape::Vararg{Integer,N}; kwargs...
        ) where {T,N}
            return $(aType){T,N}(undef, Dims(shape); kwargs...)
        end

        function $(aType)(data::AbstractArray; kwargs...)
            return $(aType){eltype(data),ndims(data)}(data; kwargs...)
        end

        function $(aType){T}(data::AbstractArray; kwargs...) where {T}
            return $(aType){T,ndims(data)}(data; kwargs...)
        end

        function $(aType){T,N}(data::AbstractArray; kwargs...) where {T,N}
            return $(aType)(convert(Array{T,N}, data); kwargs...)
        end
    end
end

function ConcretePJRTArray{T,N}(
    ::UndefInitializer,
    shape::Dims{N};
    client::Union{Nothing,XLA.AbstractClient}=nothing,
    idx::Union{Int,Nothing}=nothing,
    device::Union{Nothing,XLA.AbstractDevice}=nothing,
    sharding::Sharding.AbstractSharding=Sharding.NoSharding(),
) where {T,N}
    theclient, thedevice = _select_client_and_device(
        client, idx, device, sharding, Val(:PJRT)
    )
    sharded_data, shardinfo = sharding(theclient, thedevice, T, shape)
    nsharded = length(sharded_data)
    return ConcretePJRTArray{T,N,nsharded}(sharded_data, shape, shardinfo)
end

function ConcreteIFRTArray{T,N}(
    ::UndefInitializer,
    shape::Dims{N};
    client::Union{Nothing,XLA.AbstractClient}=nothing,
    idx::Union{Int,Nothing}=nothing,
    device::Union{Nothing,XLA.AbstractDevice}=nothing,
    sharding::Sharding.AbstractSharding=Sharding.NoSharding(),
) where {T,N}
    theclient, thedevice = _select_client_and_device(
        client, idx, device, sharding, Val(:IFRT)
    )
    # ToDo: How to avoid allocating dummy array on host?
    dummy_array = Array{T}(undef, shape)
    sharded_data, shardinfo, padding = sharding(theclient, thedevice, dummy_array)
    return ConcreteIFRTArray{T,N}(sharded_data, shape, shardinfo, padding)
end

for aType in (:ConcretePJRTArray, :ConcreteIFRTArray)
    @eval begin
        function $(aType){T,N,P}(::UndefInitializer, shape...; kwargs...) where {T,N,P}
            return _check_concrete_type(
                $(aType){T,N,P}, $(aType){T,N}(undef, shape...; kwargs...)
            )
        end

        function $(aType){T,N,P}(data::AbstractArray; kwargs...) where {T,N,P}
            return _check_concrete_type($(aType){T,N,P}, $(aType){T,N}(data; kwargs...))
        end
    end
end

function _check_concrete_type(::Type{A}, x) where {A}
    x isa A || throw(
        ArgumentError(
            "Cannot construct a `$(A)`: the given sharding produces a `$(typeof(x))`. \
             Use `$(Base.typename(A).wrapper){$(eltype(x)),$(ndims(x))}` or pass a \
             matching `sharding` keyword."
        ),
    )
    return x
end

@inline function _merge_inferred_client(
    prev_client::Union{Nothing,XLA.AbstractClient},
    new_client::Union{Nothing,XLA.AbstractClient},
    throw_on_conflict::Bool,
)
    new_client === nothing && return prev_client, false
    prev_client === nothing && return new_client, false
    prev_client == new_client && return prev_client, false
    if throw_on_conflict
        throw(
            ArgumentError(
                "Expected all arguments to use the same XLA client, got $(prev_client) and $(new_client)",
            ),
        )
    end
    return nothing, true
end

function _infer_client_from_args(
    @nospecialize(x); throw_on_conflict::Bool=true
)::Union{Nothing,XLA.AbstractClient}
    c, conflict = _infer_client_from_args_inner(x, nothing, nothing, throw_on_conflict)
    return conflict ? nothing : c
end

Base.@nospecializeinfer function _infer_client_from_args_inner(
    @nospecialize(x),
    seen::Union{Nothing,Base.IdSet{Any}},
    prev_client::Union{Nothing,XLA.AbstractClient},
    throw_on_conflict::Bool,
)
    if x isa
        Union{ConcretePJRTArray,ConcretePJRTNumber,ConcreteIFRTArray,ConcreteIFRTNumber}
        return _merge_inferred_client(prev_client, XLA.client(x), throw_on_conflict)
    end
    if (
        x isa Number ||
        x isa Type ||
        x isa Module ||
        x isa Symbol ||
        x isa AbstractString ||
        x isa Ptr ||
        x isa XLA.AbstractClient ||
        x isa XLA.AbstractDevice ||
        x isa Sharding.AbstractSharding
    )
        return prev_client, false
    end
    if x isa Tuple || x isa NamedTuple
        isbitstype(Core.Typeof(x)) && return prev_client, false
        for i in 1:nfields(x)
            prev_client, conflict = _infer_client_from_args_inner(
                getfield(x, i), seen, prev_client, throw_on_conflict
            )
            conflict && return nothing, true
        end
        return prev_client, false
    end
    if x isa AbstractArray
        ax = ancestor(x)
        if ax !== x
            return _infer_client_from_args_inner(ax, seen, prev_client, throw_on_conflict)
        elseif x isa Array
            isbitstype(eltype(x)) && return prev_client, false
            seen === nothing && (seen = Base.IdSet{Any}())
            x in seen && return prev_client, false
            push!(seen, x)
            for i in eachindex(x)
                isassigned(x, i) || continue
                prev_client, conflict = _infer_client_from_args_inner(
                    @inbounds(x[i]), seen, prev_client, throw_on_conflict
                )
                conflict && return nothing, true
            end
            return prev_client, false
        end
    end
    if x isa AbstractDict
        seen === nothing && (seen = Base.IdSet{Any}())
        x in seen && return prev_client, false
        push!(seen, x)
        for (k, v) in pairs(x)
            prev_client, conflict = _infer_client_from_args_inner(
                k, seen, prev_client, throw_on_conflict
            )
            conflict && return nothing, true
            prev_client, conflict = _infer_client_from_args_inner(
                v, seen, prev_client, throw_on_conflict
            )
            conflict && return nothing, true
        end
        return prev_client, false
    end
    T = Core.Typeof(x)
    nf = nfields(x)
    (nf == 0 || isbitstype(T)) && return prev_client, false
    if ismutable(x)
        seen === nothing && (seen = Base.IdSet{Any}())
        x in seen && return prev_client, false
        push!(seen, x)
    end
    for i in 1:nf
        isdefined(x, i) || continue
        prev_client, conflict = _infer_client_from_args_inner(
            getfield(x, i), seen, prev_client, throw_on_conflict
        )
        conflict && return nothing, true
    end
    return prev_client, false
end

function _default_backend_for_runtime(runtime::Union{Nothing,Val{:PJRT},Val{:IFRT}})
    runtime === nothing && return XLA.default_backend()
    return XLA.default_backend(runtime)
end

function _select_client_and_device(
    client::Union{Nothing,XLA.AbstractClient},
    idx::Union{Int,Nothing},
    device::Union{Nothing,XLA.AbstractDevice},
    sharding::Sharding.AbstractSharding,
    runtime::Union{Nothing,Val{:PJRT},Val{:IFRT}}=nothing,
)
    if Sharding.is_sharded(sharding)
        # ToDo: Throw ArgumentError instead of just warning?
        idx isa Nothing ||
            @warn "device index should not be specified for sharded XLA arrays, ignoring it."
        device isa Nothing ||
            @warn "device should not be specified for sharded XLA arrays, ignoring it."
        theclient = client isa Nothing ? _default_backend_for_runtime(runtime) : client
        thedevice = nothing
    else
        if device isa Nothing
            theclient = client isa Nothing ? _default_backend_for_runtime(runtime) : client
            if idx isa Nothing
                thedevice = XLA.default_device(theclient)
            else
                thedevice = XLA.get_device(theclient, idx)
            end
        else
            thedevice = device
            if client isa Nothing
                theclient = XLA.client(thedevice)
            else
                theclient = client
                XLA.client(thedevice) == theclient ||
                    throw(ArgumentError("XLA device does not match XLA client"))
            end
            if !(idx isa Nothing)
                XLA.get_device(theclient, idx) === thedevice || throw(
                    ArgumentError("XLA device does not match XLA client and device index"),
                )
            end
        end
    end

    if runtime !== nothing && XLA.runtime(theclient) !== runtime
        throw(
            ArgumentError(
                "XLA client runtime $(XLA.runtime(theclient)) does not match requested runtime $(runtime)",
            ),
        )
    end

    return theclient, thedevice
end
