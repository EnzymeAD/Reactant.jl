@checked struct Type
    ref::API.MlirType
end

Base.cconvert(::Core.Type{API.MlirType}, type::Type) = type
Base.unsafe_convert(::Core.Type{API.MlirType}, type::Type) = type.ref

"""
    Base.parse(type; context=current_context())

Parses a type. The type is owned by the context.
"""
function Base.parse(::Core.Type{Type}, s; context::Context=current_context())
    return Type(API.mlirTypeParseGet(context, s))
end

"""
    ==(t1, t2)

Checks if two types are equal.
"""
Base.:(==)(a::Type, b::Type) = API.mlirTypeEqual(a, b)

"""
    context(type)

Gets the context that a type was created with.
"""
context(type::Type) = Context(API.mlirTypeGetContext(type))

"""
    typeid(type)

Gets the type ID of the type.
"""
typeid(type::Type) = TypeID(API.mlirTypeGetTypeID(type))

# None type
"""
    Type(::Core.Type{Nothing}; context=current_context())

Creates a None type in the given context. The type is owned by the context.
"""
Type(::Core.Type{Nothing}; context::Context=current_context()) =
    Type(API.mlirNoneTypeGet(context))

"""
    mlirTypeIsANone(type)

Checks whether the given type is a None type.
"""
isnone(type::Type) = API.mlirTypeIsANone(type)

# Index type
"""
    IndexType(; context=current_context())

Creates an index type in the given context. The type is owned by the context.
"""
IndexType(; context::Context=current_context()) = Type(API.mlirIndexTypeGet(context))

"""
    isindex(type)

Checks whether the given type is an index type.
"""
isindex(type::Type) = API.mlirTypeIsAIndex(type)

"""
    Type(T::Core.Type{Bool}; context=current_context()

Creates a 1-bit signless integer type in the context. The type is owned by the context.
"""
function Type(::Core.Type{Bool}; context::Context=current_context())
    return Type(API.mlirIntegerTypeGet(context, 1))
end

# Integer types
"""
    Type(T::Core.Type{<:Integer}; context=current_context()

Creates a signless integer type of the given bitwidth in the context. The type is owned by the context.
"""
function Type(T::Core.Type{<:Integer}; context::Context=current_context())
    return Type(API.mlirIntegerTypeGet(context, sizeof(T) * 8))
end

"""
    Type(T::Core.Type{<:Signed}; context=current_context()

Creates a signed integer type of the given bitwidth in the context. The type is owned by the context.
"""
function Type(T::Core.Type{<:Signed}; context::Context=current_context())
    return Type(API.mlirIntegerTypeGet(context, sizeof(T) * 8))
end

"""
    Type(T::Core.Type{<:Unsigned}; context=current_context()

Creates an unsigned integer type of the given bitwidth in the context. The type is owned by the context.
"""
function Type(T::Core.Type{<:Unsigned}; context::Context=current_context())
    return Type(API.mlirIntegerTypeUnsignedGet(context, sizeof(T) * 8))
end

"""
    IntegerType(width::Integer; signed::Union{Nothing,Bool}=nothing, context::Context=current_context())

Creates an integer type of the given bitwidth in `context`. The type is owned by the context.
- If `signed === nothing` (default), creates a signless integer type (e.g., `i4`, `i8`).
- If `signed === true`, creates a signed integer type (e.g., `si4`, `si8`).
- If `signed === false`, creates an unsigned integer type (e.g., `ui4`, `ui8`).
"""
function IntegerType(
    width::Integer; signed::Union{Nothing,Bool}=nothing, context::Context=current_context()
)
    @assert width >= 0 "expected non-negative bitwidth, got $width"
    if signed === nothing
        return Type(API.mlirIntegerTypeGet(context, width))
    elseif signed
        return Type(API.mlirIntegerTypeSignedGet(context, width))
    else
        return Type(API.mlirIntegerTypeUnsignedGet(context, width))
    end
end

"""
    isinteger(type)

Checks whether the given type is an integer type.
"""
isinteger(type::Type) = API.mlirTypeIsAInteger(type)

"""
    issigned(type)

Checks whether the given integer or quantized type is signed.
"""
function issigned(type::Type)
    if isquantized(type)
        return API.mlirQuantizedTypeIsSigned(type)
    else
        return API.mlirIntegerTypeIsSigned(type)
    end
end

"""
    issignless(type)

Checks whether the given integer type is signless.
"""
issignless(type::Type) = API.mlirIntegerTypeIsSignless(type)

"""
    isunsigned(type)

Checks whether the given integer type is unsigned.
"""
isunsigned(type::Type) = API.mlirIntegerTypeIsUnsigned(type)

"""
    bitwidth(type)

Returns the bitwidth of an integer type.
"""
function bitwidth(type::Type)
    @assert isinteger(type) "expected an integer type"
    return API.mlirIntegerTypeGetWidth(type)
end

# Floating point types
"""
    Float8E5M2(; context=current_context())

Creates an f8E5M2 type in the given context. The type is owned by the context.
"""
Float8E5M2(; context::Context=current_context()) = Type(API.mlirFloat8E5M2TypeGet(context))

"""
    Float8E4M3FN(; context=current_context())

Creates an f8E4M3FN type in the given context. The type is owned by the context.
"""
Float8E4M3FN(; context::Context=current_context()) =
    Type(API.mlirFloat8E4M3FNTypeGet(context))

"""
BFloat16Type(; context=current_context())

Creates a bf16 type in the given context. The type is owned by the context.
"""
BFloat16Type(; context::Context=current_context()) = Type(API.mlirBF16TypeGet(context))

"""
    Type(::Core.Type{Float16}; context=current_context())

Creates an f16 type in the given context. The type is owned by the context.
"""
Type(::Core.Type{Float16}; context::Context=current_context()) =
    Type(API.mlirF16TypeGet(context))

"""
    Type(::Core.Type{BFloat16}; context=current_context())

Creates an bf16 type in the given context. The type is owned by the context.
"""
function Type(::Core.Type{BFloat16}; context::Context=current_context())
    return BFloat16Type(; context)
end

"""
    Type(Core.Type{Float32}; context=current_context())

Creates an f32 type in the given context. The type is owned by the context.
"""
Type(::Core.Type{Float32}; context::Context=current_context()) =
    Type(API.mlirF32TypeGet(context))

"""
    Type(Core.Type{Float64}; context=current_context())

Creates a f64 type in the given context. The type is owned by the context.
"""
Type(::Core.Type{Float64}; context::Context=current_context()) =
    Type(API.mlirF64TypeGet(context))

"""
    Type(::Core.Type{Reactant.F8E5M2}; context=current_context())

Creates a f8e5m2 type in the given context. The type is owned by the context.
"""
function Type(::Core.Type{<:Reactant.F8E5M2}; context::Context=current_context())
    return Type(API.mlirFloat8E5M2TypeGet(context))
end

"""
    Type(::Core.Type{Reactant.F8E4M3FN}; context=current_context())

Creates a f8e4m3fn type in the given context. The type is owned by the context.
"""
function Type(::Core.Type{<:Reactant.F8E4M3FN}; context::Context=current_context())
    return Type(API.mlirFloat8E4M3FNTypeGet(context))
end

"""
    Type(::Core.Type{Reactant.F8E4M3B11FNUZ}; context=current_context())

Creates a f8e4m3b11fnuz type in the given context. The type is owned by the context.
"""
function Type(::Core.Type{<:Reactant.F8E4M3B11FNUZ}; context::Context=current_context())
    return Type(API.mlirFloat8E4M3B11FNUZTypeGet(context))
end

"""
    Type(::Core.Type{Reactant.F8E5M2FNUZ}; context=current_context())

Creates a f8e5m2fnuz type in the given context. The type is owned by the context.
"""
function Type(::Core.Type{<:Reactant.F8E5M2FNUZ}; context::Context=current_context())
    return Type(API.mlirFloat8E5M2FNUZTypeGet(context))
end

"""
    Type(::Core.Type{Reactant.F8E4M3FNUZ}; context=current_context())

Creates a f8e4m3fnuz type in the given context. The type is owned by the context.
"""
function Type(::Core.Type{<:Reactant.F8E4M3FNUZ}; context::Context=current_context())
    return Type(API.mlirFloat8E4M3FNUZTypeGet(context))
end

"""
    Type(::Core.Type{Reactant.TF32}; context=current_context())

Creates a tf32 type in the given context. The type is owned by the context.
"""
function Type(::Core.Type{<:Reactant.TF32}; context::Context=current_context())
    return Type(API.mlirTF32TypeGet(context))
end

"""
    isf8e5m2(type)

Checks whether the given type is an f8E5M2 type.
"""
isf8e5m2(type::Type) = API.mlirTypeIsAFloat8E5M2(type)

"""
    isf8e4m3fn(type)

Checks whether the given type is an f8E4M3FN type.
"""
isf8e4m3fn(type::Type) = API.mlirTypeIsAFloat8E4M3FN(type)

"""
    isf8e4m3b11fnuz(type)

Checks whether the given type is an f8E4M3B11FNUZ type.
"""
isf8e4m3b11fnuz(type::Type) = API.mlirTypeIsAFloat8E4M3B11FNUZ(type)

"""
    isf8e5m2fnuz(type)

Checks whether the given type is an f8E5M2FNUZ type.
"""
isf8e5m2fnuz(type::Type) = API.mlirTypeIsAFloat8E5M2FNUZ(type)

"""
    isf8e4m3fnuz(type)

Checks whether the given type is an f8E4M3FNUZ type.
"""
isf8e4m3fnuz(type::Type) = API.mlirTypeIsAFloat8E4M3FNUZ(type)

"""
    isbf16(type)

Checks whether the given type is a bf16 type.
"""
isbf16(type::Type) = API.mlirTypeIsABF16(type)

"""
    isf16(type)

Checks whether the given type is an f16 type.
"""
isf16(type::Type) = API.mlirTypeIsAF16(type)

"""
    isf32(type)

Checks whether the given type is an f32 type.
"""
isf32(type::Type) = API.mlirTypeIsAF32(type)

"""
    isf64(type)

Checks whether the given type is an f64 type.
"""
isf64(type::Type) = API.mlirTypeIsAF64(type)

"""
    istf32(type)

Checks whether the given type is an tf32 type.
"""
istf32(type::Type) = API.mlirTypeIsATF32(type)

# Complex types
"""
    Type(Complex{T}) where {T}

Creates a complex type with the given element type in the same context as the element type. The type is owned by the context.
"""
Type(::Core.Type{Complex{T}}) where {T} = Type(API.mlirComplexTypeGet(Type(T)))

"""
    iscomplex(type)

Checks whether the given type is a Complex type.
"""
iscomplex(type::Type) = API.mlirTypeIsAComplex(type)

# Shaped types
"""
    isshaped(type)

Checks whether the given type is a Shaped type.
"""
isshaped(type::Type) = API.mlirTypeIsAShaped(type)

"""
    hasrank(type)

Checks whether the given shaped type is ranked.
"""
hasrank(type::Type) = API.mlirShapedTypeHasRank(type)

"""
    ndims(type)

Returns the rank of the given ranked shaped type.
"""
function Base.ndims(type::Type)
    @assert isshaped(type) && hasrank(type) "expected a ranked shaped type"
    return API.mlirShapedTypeGetRank(type)
end

"""
    hasstaticshape(type)

Checks whether the given shaped type has a static shape.
"""
hasstaticshape(type::Type) = API.mlirShapedTypeHasStaticShape(type)

"""
    isdyndim(type, i)

Checks wither the `i`-th dimension of the given shaped type is dynamic.
"""
isdyndim(type::Type, i::Int) = API.mlirShapedTypeIsDynamicDim(type, i - 1)

"""
    size(type, i)

Returns the `i`-th dimension of the given ranked shaped type.
"""
function Base.size(type::Type, i::Int)
    @assert isshaped(type) "expected a shaped type"
    return API.mlirShapedTypeGetDimSize(type, i - 1)
end

Base.size(type::Type) = Tuple(size(type, i) for i in 1:ndims(type))

"""
    isdynsize(size)

Checks whether the given value is used as a placeholder for dynamic sizes in shaped types.
"""
isdynsize(size) = API.mlirShapedTypeIsDynamicSize(size)

"""
    dynsize()

Returns the value indicating a dynamic size in a shaped type. Prefer [`isdynsize`](@ref) to direct comparisons with this value.
"""
dynsize() = API.mlirShapedTypeGetDynamicSize()

"""
    mlirShapedTypeIsDynamicStrideOrOffset(val)

Checks whether the given value is used as a placeholder for dynamic strides and offsets in shaped types.
"""
isdynstrideoroffset(val) = API.mlirShapedTypeIsDynamicStrideOrOffset(val)

"""
    mlirShapedTypeGetDynamicStrideOrOffset()

Returns the value indicating a dynamic stride or offset in a shaped type. Prefer [`isdynstrideoroffset`](@ref) to direct comparisons with this value.
"""
dynstrideoroffset() = API.mlirShapedTypeGetDynamicStrideOrOffset()

# Vector type
"""
    VectorType(rank, shape, elementType; location=Location(), check=false)

Creates a vector type of the shape identified by its rank and dimensions, with the given element type in the same context as the element type.
The type is owned by the context. If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function VectorType(
    rank, shape, elem_type; location::Location=Location(), check::Bool=false
)
    return Type(
        if check
            API.mlirVectorTypeGetChecked(location, rank, shape, elem_type)
        else
            API.mlirVectorTypeGet(rank, shape, elem_type)
        end,
    )
end

"""
    isvector(type)

Checks whether the given type is a Vector type.
"""
isvector(type::Type) = API.mlirTypeIsAVector(type)

# Tensor type
"""
    TensorType(shape, elementType, encoding=Attribute(); location=Location(), check=false)

Creates a tensor type of a fixed rank with the given shape, element type, and optional encoding in the same context as the element type.
The type is owned by the context. Tensor types without any specific encoding field should assign [`Reactant.MLIR.API.mlirAttributeGetNull`](@ref) to this parameter.
If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
Base.@nospecializeinfer function TensorType(
    shape::Vector{Int},
    @nospecialize(elem_type::Type),
    encoding=Attribute();
    location::Location=Location(),
    check::Bool=false,
)
    rank = length(shape)
    return Type(
        if check
            API.mlirRankedTensorTypeGetChecked(location, rank, shape, elem_type, encoding)
        else
            API.mlirRankedTensorTypeGet(rank, shape, elem_type, encoding)
        end,
    )
end

"""
    TensorType(elementType)

Creates an unranked tensor type with the given element type in the same context as the element type. The type is owned by the context.
If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function TensorType(elem_type::Type; location::Location=Location(), check::Bool=false)
    return Type(
        if check
            API.mlirUnrankedTensorTypeGetChecked(location, elem_type)
        else
            API.mlirUnrankedTensorTypeGet(elem_type)
        end,
    )
end

# TODO(#2245) maybe add these helper methods?
# Type(a::AbstractArray{T}) where {T} = Type(Type(T), size(a))
# Type(::Core.Type{<:AbstractArray{T,N}}, dims) where {T,N} =
#     Type(API.mlirRankedTensorTypeGetChecked(
#         Location(),
#         N, collect(dims),
#         Type(T),
#         Attribute(),
#     ))
# Type(element_type::Type, dims) =
#     Type(API.mlirRankedTensorTypeGetChecked(
#         Location(),
#         length(dims), collect(dims),
#         element_type,
#         Attribute(),
#     ))

"""
    istensor(type)

Checks whether the given type is a Tensor type.
"""
istensor(type::Type) = API.mlirTypeIsATensor(type)

"""
    isrankedtensor(type)

Checks whether the given type is a ranked tensor type.
"""
isrankedtensor(type::Type) = API.mlirTypeIsARankedTensor(type)

"""
    isunrankedtensor(type)

Checks whether the given type is an unranked tensor type.
"""
isunrankedtensor(type::Type) = API.mlirTypeIsAUnrankedTensor(type)

"""
    encoding(type)

Gets the 'encoding' attribute from the ranked tensor type, returning a `nothing` if none.
"""
function encoding(type::Type)
    @assert isrankedtensor(type) "expected a ranked tensor type"
    attr = API.mlirRankedTensorTypeGetEncoding(type)
    return mlirIsNull(attr) ? nothing : Attribute(attr)
end

# Memref type
"""
    MemRefType(elementType, rank, shape, layout, memorySpace; location=Location(), check=false)

Creates a MemRef type with the given rank and shape, a potentially empty list of affine layout maps, the given memory space and element type, in the same context as element type.
The type is owned by the context. If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function MemRefType(
    elem_type::Type,
    shape,
    layout,
    memspace;
    location::Location=Location(),
    check::Bool=false,
)
    if check
        Type(
            API.mlirMemRefTypeGetChecked(
                location, elem_type, length(shape), shape, layout, memspace
            ),
        )
    else
        Type(API.mlirMemRefTypeGet(elem_type, length(shape), shape, layout, memspace))
    end
end

"""
    MemRefType(elementType, rank, shape, memorySpace; location=Location(), check=false)

Creates a MemRef type with the given rank, shape, memory space and element type in the same context as the element type.
The type has no affine maps, i.e. represents a default row-major contiguous memref. The type is owned by the context.
If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function MemRefType(
    elem_type::Type, shape, memspace; location::Location=Location(), check::Bool=false
)
    if check
        Type(
            API.mlirMemRefTypeContiguousGetChecked(
                location, elem_type, length(shape), shape, memspace
            ),
        )
    else
        Type(API.mlirMemRefTypeContiguousGet(elem_type, length(shape), shape, memspace))
    end
end

"""
    MemRefType(elementType, memorySpace)

Creates an Unranked MemRef type with the given element type and in the given memory space. The type is owned by the context of element type.
If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function MemRefType(
    elem_type::Type, memspace; location::Location=Location(), check::Bool=false
)
    if check
        Type(API.mlirUnrankedMemRefTypeGetChecked(location, elem_type, memspace))
    else
        Type(API.mlirUnrankedMemRefTypeGet(elem_type, memspace))
    end
end

MemRefType(T::Core.Type, args...; kwargs...) = MemRefType(Type(T), args...; kwargs)

"""
    ismemref(type)

Checks whether the given type is a MemRef type.
"""
ismemref(type::Type) = API.mlirTypeIsAMemRef(type)

"""
    mlirTypeIsAUnrankedMemRef(type)

Checks whether the given type is an UnrankedMemRef type.
"""
isunrankedmemref(type::Type) = API.mlirTypeIsAUnrankedMemRef(type)

"""
    layout(type)

Returns the layout of the given MemRef type.
"""
function layout(type::Type)
    @assert ismemref(type) "expected a MemRef type"
    return Attribute(API.mlirMemRefTypeGetLayout(type))
end

"""
    affinemap(type)

Returns the affine map of the given MemRef type.
"""
function affinemap(type::Type)
    @assert ismemref(type) "expected a MemRef type"
    return AffineMap(API.mlirMemRefTypeGetAffineMap(type))
end

"""
    mlirMemRefTypeGetMemorySpace(type)

Returns the memory space of the given MemRef type.
"""
function memspace(type::Type)
    @assert ismemref(type) "expected a MemRef type"
    if isunrankedmemref(type)
        Attribute(API.mlirUnrankedMemrefGetMemorySpace(type))
    else
        Attribute(API.mlirMemRefTypeGetMemorySpace(type))
    end
end

# Tuple type
"""
    Type(elements; context=current_context())
    Type(::Core.Type{<:Tuple{T...}}; context=current_context())

Creates a tuple type that consists of the given list of elemental types. The type is owned by the context.
"""
Type(elements::Vector{Type}; context::Context=current_context()) =
    Type(API.mlirTupleTypeGet(context, length(elements), elements))
function Type(
    @nospecialize(elements::NTuple{N,Type}); context::Context=current_context()
) where {N}
    return Type(collect(elements); context)
end
function Type(T::Core.Type{<:Tuple}; context::Context=current_context())
    return Type(map(Type, T.parameters); context)
end

"""
    istuple(type)

Checks whether the given type is a tuple type.
"""
istuple(type::Type) = API.mlirTypeIsATuple(type)

# Function type
"""
    isfunction(type)

Checks whether the given type is a function type.
"""
isfunction(type::Type) = API.mlirTypeIsAFunction(type)

"""
    FunctionType(inputs, results; context=current_context())

Creates a function type, mapping a list of input types to result types.
"""
function FunctionType(inputs, results; context::Context=current_context())
    return Type(
        API.mlirFunctionTypeGet(context, length(inputs), inputs, length(results), results)
    )
end

# TODO(#2245) maybe add this helper method?
# Type(ft::Pair) = Type(API.mlirFunctionTypeGet(context(),
#     length(ft.first), [Type(t) for t in ft.first],
#     length(ft.second), [Type(t) for t in ft.second]))

"""
    ninputs(type)

Returns the number of input types.
"""
function ninputs(type::Type)
    @assert isfunction(type) "cannot get the number of inputs on type $(type), expected a function type"
    return API.mlirFunctionTypeGetNumInputs(type)
end

"""
    nresults(type)

Returns the number of result types.
"""
function nresults(type::Type)
    @assert isfunction(type) "cannot get the number of results on type $(type), expected a function type"
    return API.mlirFunctionTypeGetNumResults(type)
end

"""
    input(type, i)

Returns the `i`-th input type.
"""
function input(type::Type, i)
    @assert isfunction(type) "cannot get input on type $(type), expected a function type"
    return Type(API.mlirFunctionTypeGetInput(type, i - 1))
end

"""
    result(type, i)

Returns the `i`-th result type.
"""
function result(type::Type, i=1)
    @assert isfunction(type) "cannot get result on type $(type), expected a function type"
    return Type(API.mlirFunctionTypeGetResult(type, i - 1))
end

# Opaque type
"""
    OpaqueType(dialectNamespace, typeData; context=current_context())

Creates an opaque type in the given context associated with the dialect identified by its namespace. The type contains opaque byte data of the specified length (data need not be null-terminated).
"""
OpaqueType(namespace, data; context::Context=current_context()) =
    Type(API.mlirOpaqueTypeGet(context, namespace, data))

"""
    isopaque(type)

Checks whether the given type is an opaque type.
"""
isopaque(type::Type) = API.mlirTypeIsAOpaque(type)

"""
    mlirOpaqueTypeGetDialectNamespace(type)

Returns the namespace of the dialect with which the given opaque type is associated. The namespace string is owned by the context.
"""
namespace(type::Type) = String(API.mlirOpaqueTypeGetDialectNamespace(type))

"""
    mlirOpaqueTypeGetData(type)

Returns the raw data as a string reference. The data remains live as long as the context in which the type lives.
"""
data(type::Type) = String(API.mlirOpaqueTypeGetData(type))

# Quantized types
"""
    isquantized(type)

Checks whether the given type is a Quant dialect type (`!quant.*`).
"""
isquantized(type::Type) = API.mlirTypeIsAQuantizedType(type)

"""
    isanyquantized(type)

Checks whether the given type is an `AnyQuantizedType` (`!quant.any<...>`).
"""
isanyquantized(type::Type) = API.mlirTypeIsAAnyQuantizedType(type)

"""
    isuniformquantized(type)

Checks whether the given type is a `UniformQuantizedType` (`!quant.uniform<...>` without per-axis or sub-channel parameters).
"""
isuniformquantized(type::Type) = API.mlirTypeIsAUniformQuantizedType(type)

"""
    isuniformquantizedperaxis(type)

Checks whether the given type is a `UniformQuantizedPerAxisType`.
"""
isuniformquantizedperaxis(type::Type) = API.mlirTypeIsAUniformQuantizedPerAxisType(type)

"""
    isuniformquantizedsubchannel(type)

Checks whether the given type is a `UniformQuantizedSubChannelType`.
"""
function isuniformquantizedsubchannel(type::Type)
    return API.mlirTypeIsAUniformQuantizedSubChannelType(type)
end

"""
    iscalibratedquantized(type)

Checks whether the given type is a `CalibratedQuantizedType` (`!quant.calibrated<...>`).
"""
iscalibratedquantized(type::Type) = API.mlirTypeIsACalibratedQuantizedType(type)

_quant_flags(signed::Bool) = signed ? API.mlirQuantizedTypeGetSignedFlag() : Cuint(0)

"""
    default_quant_min(signed::Bool, width::Integer)

Returns the default minimum storage value for an integer quantized type with the given
`signed`ness and bit `width`.
"""
function default_quant_min(signed::Bool, width::Integer)
    @assert width >= 0 "expected non-negative bitwidth, got $width"
    return API.mlirQuantizedTypeGetDefaultMinimumForInteger(signed, Cuint(width))
end

"""
    default_quant_max(signed::Bool, width::Integer)

Returns the default maximum storage value for an integer quantized type with the given
`signed`ness and bit `width`.
"""
function default_quant_max(signed::Bool, width::Integer)
    @assert width >= 0 "expected non-negative bitwidth, got $width"
    return API.mlirQuantizedTypeGetDefaultMaximumForInteger(signed, Cuint(width))
end

"""
    storage_type(type)

Returns the underlying storage type of the given quantized type.
"""
function storage_type(type::Type)
    @assert isquantized(type) "expected a quantized type, got $type"
    return Type(API.mlirQuantizedTypeGetStorageType(type))
end

"""
    expressed_type(type)

Returns the expressed (original floating-point) type approximated by the given quantized type.
"""
function expressed_type(type::Type)
    @assert isquantized(type) "expected a quantized type, got $type"
    return Type(API.mlirQuantizedTypeGetExpressedType(type))
end

"""
    storage_type_min(type)

Returns the minimum value that the storage type of the given quantized type can take.
"""
function storage_type_min(type::Type)
    @assert isquantized(type) "expected a quantized type, got $type"
    return API.mlirQuantizedTypeGetStorageTypeMin(type)
end

"""
    storage_type_max(type)

Returns the maximum value that the storage type of the given quantized type can take.
"""
function storage_type_max(type::Type)
    @assert isquantized(type) "expected a quantized type, got $type"
    return API.mlirQuantizedTypeGetStorageTypeMax(type)
end

"""
    storage_integral_width(type)

Returns the integral bitwidth that the storage type of the given quantized type can represent
exactly.
"""
function storage_integral_width(type::Type)
    @assert isquantized(type) "expected a quantized type, got $type"
    return API.mlirQuantizedTypeGetStorageTypeIntegralWidth(type)
end

"""
    quant_flags(type)

Returns the raw flags associated with the given quantized type.
"""
function quant_flags(type::Type)
    @assert isquantized(type) "expected a quantized type, got $type"
    return API.mlirQuantizedTypeGetFlags(type)
end

"""
    cast_from_storage_type(type, candidate)

Casts from a `candidate` type based on the storage type of `type` to a corresponding type
based on `type`. Returns `nothing` if the cast is not valid.
"""
function cast_from_storage_type(type::Type, candidate::Type)
    @assert isquantized(type) "expected a quantized type, got $type"
    res = API.mlirQuantizedTypeCastFromStorageType(type, candidate)
    return mlirIsNull(res) ? nothing : Type(res)
end

"""
    cast_to_storage_type(type)

Casts from a quantized type (or shaped type with quantized element type) `type` to a
corresponding type based on its storage type. Returns `nothing` if the cast is not valid.
"""
function cast_to_storage_type(type::Type)
    res = API.mlirQuantizedTypeCastToStorageType(type)
    return mlirIsNull(res) ? nothing : Type(res)
end

"""
    cast_from_expressed_type(type, candidate)

Casts from a `candidate` type based on the expressed type of `type` to a corresponding type
based on `type`. Returns `nothing` if the cast is not valid.
"""
function cast_from_expressed_type(type::Type, candidate::Type)
    @assert isquantized(type) "expected a quantized type, got $type"
    res = API.mlirQuantizedTypeCastFromExpressedType(type, candidate)
    return mlirIsNull(res) ? nothing : Type(res)
end

"""
    cast_to_expressed_type(type)

Casts from a quantized type (or shaped type with quantized element type) `type` to a
corresponding type based on its expressed type. Returns `nothing` if the cast is not valid.
"""
function cast_to_expressed_type(type::Type)
    res = API.mlirQuantizedTypeCastToExpressedType(type)
    return mlirIsNull(res) ? nothing : Type(res)
end

"""
    cast_expressed_to_storage_type(type, candidate)

Casts from a `candidate` type based on the expressed type of `type` to an equivalent type
based on the storage type of `type`. Returns `nothing` if the cast is not valid.
"""
function cast_expressed_to_storage_type(type::Type, candidate::Type)
    @assert isquantized(type) "expected a quantized type, got $type"
    res = API.mlirQuantizedTypeCastExpressedToStorageType(type, candidate)
    return mlirIsNull(res) ? nothing : Type(res)
end

"""
    UniformQuantizedType(
        storage_type::Type,
        expressed_type::Type,
        scale::Real,
        zero_point::Integer;
        signed::Bool=true,
        storage_type_min=default_quant_min(signed, bitwidth(storage_type)),
        storage_type_max=default_quant_max(signed, bitwidth(storage_type)),
    )

Creates a per-tensor `UniformQuantizedType` in the same context as `storage_type`.
`signed` defaults to `true` because MLIR `quant` uses signless integer storage types
(e.g. `i8`, `i4`) where signedness of the quantized range is controlled by the quant signed
flag rather than `issigned(storage_type)`.
"""
function UniformQuantizedType(
    storage_type::Type,
    expressed_type::Type,
    scale::Real,
    zero_point::Integer;
    signed::Bool=true,
    storage_type_min::Integer=default_quant_min(signed, bitwidth(storage_type)),
    storage_type_max::Integer=default_quant_max(signed, bitwidth(storage_type)),
)
    return Type(
        API.mlirUniformQuantizedTypeGet(
            _quant_flags(signed),
            storage_type,
            expressed_type,
            Float64(scale),
            Int64(zero_point),
            Int64(storage_type_min),
            Int64(storage_type_max),
        ),
    )
end

"""
    scale(type)

Returns the scale of a `UniformQuantizedType`.
"""
function scale(type::Type)
    @assert isuniformquantized(type) "expected a UniformQuantizedType, got $type"
    return API.mlirUniformQuantizedTypeGetScale(type)
end

"""
    zero_point(type)

Returns the zero point of a `UniformQuantizedType`.
"""
function zero_point(type::Type)
    @assert isuniformquantized(type) "expected a UniformQuantizedType, got $type"
    return API.mlirUniformQuantizedTypeGetZeroPoint(type)
end

"""
    isfixedpoint(type)

Returns `true` if the given `UniformQuantizedType` or `UniformQuantizedPerAxisType` is
fixed-point (i.e., zero point is 0).
"""
function isfixedpoint(type::Type)
    if isuniformquantized(type)
        return API.mlirUniformQuantizedTypeIsFixedPoint(type)
    elseif isuniformquantizedperaxis(type)
        return API.mlirUniformQuantizedPerAxisTypeIsFixedPoint(type)
    else
        throw(
            ArgumentError(
                "expected a UniformQuantizedType or UniformQuantizedPerAxisType, got $type",
            ),
        )
    end
end

"""
    UniformQuantizedPerAxisType(
        storage_type::Type,
        expressed_type::Type,
        scales::AbstractVector{<:Real},
        zero_points::AbstractVector{<:Integer},
        quantized_dim::Integer;
        signed::Bool=true,
        storage_type_min=default_quant_min(signed, bitwidth(storage_type)),
        storage_type_max=default_quant_max(signed, bitwidth(storage_type)),
    )

Creates a per-axis `UniformQuantizedPerAxisType` in the same context as `storage_type`.
Following the 1-indexed `MLIR.IR.Type` convention (consistent with `size(type, i)` and
`isdyndim(type, i)`), `quantized_dim` is 1-indexed and converted to MLIR's 0-indexed axis
(`quantized_dim - 1`).
"""
function UniformQuantizedPerAxisType(
    storage_type::Type,
    expressed_type::Type,
    scales::AbstractVector{<:Real},
    zero_points::AbstractVector{<:Integer},
    quantized_dim::Integer;
    signed::Bool=true,
    storage_type_min::Integer=default_quant_min(signed, bitwidth(storage_type)),
    storage_type_max::Integer=default_quant_max(signed, bitwidth(storage_type)),
)
    @assert length(scales) == length(zero_points) "scales and zero_points must have the same length (got $(length(scales)) and $(length(zero_points)))"
    @assert quantized_dim >= 1 "quantized_dim is 1-indexed and must be >= 1, got $quantized_dim"
    scales_f64 = Float64[Float64(s) for s in scales]
    zps_i64 = Int64[Int64(zp) for zp in zero_points]
    return GC.@preserve scales_f64 zps_i64 begin
        scales_ptr = isempty(scales_f64) ? Ptr{Cdouble}(C_NULL) : pointer(scales_f64)
        zps_ptr = isempty(zps_i64) ? Ptr{Int64}(C_NULL) : pointer(zps_i64)
        Type(
            API.mlirUniformQuantizedPerAxisTypeGet(
                _quant_flags(signed),
                storage_type,
                expressed_type,
                length(scales_f64),
                scales_ptr,
                zps_ptr,
                Int32(quantized_dim - 1),
                Int64(storage_type_min),
                Int64(storage_type_max),
            ),
        )
    end
end

"""
    scales(type)

Returns a 1-indexed `Vector{Float64}` of per-axis scales for a `UniformQuantizedPerAxisType`.
"""
function scales(type::Type)
    @assert isuniformquantizedperaxis(type) "expected a UniformQuantizedPerAxisType, got $type"
    n = API.mlirUniformQuantizedPerAxisTypeGetNumDims(type)
    return Float64[API.mlirUniformQuantizedPerAxisTypeGetScale(type, i - 1) for i in 1:n]
end

"""
    zero_points(type)

Returns a 1-indexed `Vector{Int64}` of per-axis zero points for a
`UniformQuantizedPerAxisType`.
"""
function zero_points(type::Type)
    @assert isuniformquantizedperaxis(type) "expected a UniformQuantizedPerAxisType, got $type"
    n = API.mlirUniformQuantizedPerAxisTypeGetNumDims(type)
    return Int64[API.mlirUniformQuantizedPerAxisTypeGetZeroPoint(type, i - 1) for i in 1:n]
end

"""
    quantized_dimension(type)

Returns the 1-indexed quantized dimension axis for a `UniformQuantizedPerAxisType`
(following the 1-indexed `MLIR.IR.Type` convention, i.e., MLIR 0-indexed axis `+ 1`).
"""
function quantized_dimension(type::Type)
    @assert isuniformquantizedperaxis(type) "expected a UniformQuantizedPerAxisType, got $type"
    return Int(API.mlirUniformQuantizedPerAxisTypeGetQuantizedDimension(type)) + 1
end

"""
    UniformQuantizedSubChannelType(
        storage_type::Type,
        expressed_type::Type,
        scales::Attribute,
        zero_points::Attribute,
        quantized_dims::AbstractVector{<:Integer},
        block_sizes::AbstractVector{<:Integer};
        signed::Bool=true,
        storage_type_min=default_quant_min(signed, bitwidth(storage_type)),
        storage_type_max=default_quant_max(signed, bitwidth(storage_type)),
    )

Creates a sub-channel `UniformQuantizedSubChannelType` in the same context as
`storage_type`. `scales` and `zero_points` must be `DenseElementsAttribute`s. Following the
1-indexed `MLIR.IR.Type` convention, entries in `quantized_dims` are 1-indexed and converted
to MLIR's 0-indexed axes (`d - 1`).
"""
function UniformQuantizedSubChannelType(
    storage_type::Type,
    expressed_type::Type,
    scales,
    zero_points,
    quantized_dims::AbstractVector{<:Integer},
    block_sizes::AbstractVector{<:Integer};
    signed::Bool=true,
    storage_type_min::Integer=default_quant_min(signed, bitwidth(storage_type)),
    storage_type_max::Integer=default_quant_max(signed, bitwidth(storage_type)),
)
    @assert scales isa Attribute && isdenseelements(scales) "expected scales to be a DenseElementsAttribute"
    @assert zero_points isa Attribute && isdenseelements(zero_points) "expected zero_points to be a DenseElementsAttribute"
    @assert length(quantized_dims) == length(block_sizes) "quantized_dims and block_sizes must have the same length (got $(length(quantized_dims)) and $(length(block_sizes)))"
    @assert all(>=(1), quantized_dims) "quantized_dims are 1-indexed and must all be >= 1, got $quantized_dims"
    qdims_i32 = Int32[Int32(d - 1) for d in quantized_dims]
    bsizes_i64 = Int64[Int64(b) for b in block_sizes]
    return GC.@preserve qdims_i32 bsizes_i64 begin
        qdims_ptr = isempty(qdims_i32) ? Ptr{Int32}(C_NULL) : pointer(qdims_i32)
        bsizes_ptr = isempty(bsizes_i64) ? Ptr{Int64}(C_NULL) : pointer(bsizes_i64)
        Type(
            API.mlirUniformQuantizedSubChannelTypeGet(
                _quant_flags(signed),
                storage_type,
                expressed_type,
                scales,
                zero_points,
                length(qdims_i32),
                qdims_ptr,
                bsizes_ptr,
                Int64(storage_type_min),
                Int64(storage_type_max),
            ),
        )
    end
end

"""
    quantized_dimensions(type)

Returns a `Vector{Int}` of 1-indexed quantized dimensions for a
`UniformQuantizedSubChannelType` (following the 1-indexed `MLIR.IR.Type` convention, i.e.,
MLIR 0-indexed axes `+ 1`).
"""
function quantized_dimensions(type::Type)
    @assert isuniformquantizedsubchannel(type) "expected a UniformQuantizedSubChannelType, got $type"
    n = API.mlirUniformQuantizedSubChannelTypeGetNumBlockSizes(type)
    return Int[
        Int(API.mlirUniformQuantizedSubChannelTypeGetQuantizedDimension(type, i - 1)) + 1 for
        i in 1:n
    ]
end

"""
    block_sizes(type)

Returns a `Vector{Int64}` of block sizes for a `UniformQuantizedSubChannelType`.
"""
function block_sizes(type::Type)
    @assert isuniformquantizedsubchannel(type) "expected a UniformQuantizedSubChannelType, got $type"
    n = API.mlirUniformQuantizedSubChannelTypeGetNumBlockSizes(type)
    return Int64[
        API.mlirUniformQuantizedSubChannelTypeGetBlockSize(type, i - 1) for i in 1:n
    ]
end

"""
    scales_attr(type)

Returns the `DenseElementsAttribute` storing the scales of a
`UniformQuantizedSubChannelType`.
"""
function scales_attr(type::Type)
    @assert isuniformquantizedsubchannel(type) "expected a UniformQuantizedSubChannelType, got $type"
    return Attribute(API.mlirUniformQuantizedSubChannelTypeGetScales(type))
end

"""
    zero_points_attr(type)

Returns the `DenseElementsAttribute` storing the zero points of a
`UniformQuantizedSubChannelType`.
"""
function zero_points_attr(type::Type)
    @assert isuniformquantizedsubchannel(type) "expected a UniformQuantizedSubChannelType, got $type"
    return Attribute(API.mlirUniformQuantizedSubChannelTypeGetZeroPoints(type))
end

"""
    AnyQuantizedType(
        storage_type::Type,
        expressed_type::Type;
        signed::Bool=true,
        storage_type_min=default_quant_min(signed, bitwidth(storage_type)),
        storage_type_max=default_quant_max(signed, bitwidth(storage_type)),
    )

Creates an `AnyQuantizedType` (`!quant.any<...>`) in the same context as `storage_type`.
"""
function AnyQuantizedType(
    storage_type::Type,
    expressed_type::Type;
    signed::Bool=true,
    storage_type_min::Integer=default_quant_min(signed, bitwidth(storage_type)),
    storage_type_max::Integer=default_quant_max(signed, bitwidth(storage_type)),
)
    return Type(
        API.mlirAnyQuantizedTypeGet(
            _quant_flags(signed),
            storage_type,
            expressed_type,
            Int64(storage_type_min),
            Int64(storage_type_max),
        ),
    )
end

"""
    CalibratedQuantizedType(expressed_type::Type, min_val::Real, max_val::Real)

Creates a `CalibratedQuantizedType` (`!quant.calibrated<...>`) in the same context as
`expressed_type`.
"""
function CalibratedQuantizedType(expressed_type::Type, min_val::Real, max_val::Real)
    return Type(
        API.mlirCalibratedQuantizedTypeGet(
            expressed_type, Float64(min_val), Float64(max_val)
        ),
    )
end

"""
    min_val(type)

Returns the minimum calibrated value of a `CalibratedQuantizedType`.
"""
function min_val(type::Type)
    @assert iscalibratedquantized(type) "expected a CalibratedQuantizedType, got $type"
    return API.mlirCalibratedQuantizedTypeGetMin(type)
end

"""
    max_val(type)

Returns the maximum calibrated value of a `CalibratedQuantizedType`.
"""
function max_val(type::Type)
    @assert iscalibratedquantized(type) "expected a CalibratedQuantizedType, got $type"
    return API.mlirCalibratedQuantizedTypeGetMax(type)
end

function Base.eltype(type::Type)
    if isshaped(type)
        Type(API.mlirShapedTypeGetElementType(type))
    elseif iscomplex(type)
        Type(API.mlirComplexTypeGetElementType(type))
    else
        type
    end
end

function Base.length(type::Type)
    if istuple(type)
        API.mlirTupleTypeGetNumTypes(type)
    else
        nothing
    end
end

function Base.getindex(type::Type, i)
    if istuple(type)
        Type(API.mlirTupleTypeGetType(type, i - 1))
    else
        nothing
    end
end

function julia_type(type::Type)
    if isinteger(type)
        width = bitwidth(type)
        if issignless(type) || issigned(type)
            if width == 1
                return Bool
            elseif width == 8
                return Int8
            elseif width == 16
                return Int16
            elseif width == 32
                return Int32
            elseif width == 64
                return Int64
            elseif width == 128
                return Int128
            else
                throw("could not convert signed $width-bit integer type to julia")
            end
        else
            if width == 8
                return UInt8
            elseif width == 16
                return UInt16
            elseif width == 32
                return UInt32
            elseif width == 64
                return UInt64
            elseif width == 128
                return UInt128
            else
                throw("could not convert unsigned $width-bit integer type to julia")
            end
        end
    elseif istf32(type)
        Reactant.TF32
    elseif isbf16(type)
        BFloat16
    elseif isf16(type)
        Float16
    elseif isf32(type)
        Float32
    elseif isf64(type)
        Float64
    elseif isf8e5m2(type)
        Reactant.F8E5M2
    elseif isf8e4m3fn(type)
        Reactant.F8E4M3FN
    elseif isf8e4m3b11fnuz(type)
        Reactant.F8E4M3B11FNUZ
    elseif isf8e5m2fnuz(type)
        Reactant.F8E5M2FNUZ
    elseif isf8e4m3fnuz(type)
        Reactant.F8E4M3FNUZ
    elseif isnone(type)
        Nothing
    elseif iscomplex(type)
        Complex{julia_type(eltype(type))}
    elseif isshaped(type)
        if !hasrank(type)
            throw("don't know yet how to convert unranked tensor type to julia")
        end
        T = julia_type(eltype(type))
        N = ndims(type)
        AbstractArray{T,N}
    elseif istuple(type)
        Tuple{[julia_type(type[i]) for i in 1:length(type)]...}
    else
        throw("could not convert type $type to julia")
    end
end

"""
    print(io, type)

Print `type` in MLIR's textual form, e.g. `memref<1024xi32>`. Unlike [`show`](@ref),
this emits just the type, which is what you want when interpolating it into MLIR
source text.
"""
function Base.print(io::IO, type::Type)
    c_print_callback = @cfunction(print_callback, Cvoid, (API.MlirStringRef, Any))
    ref = Ref(io)
    API.mlirTypePrint(type, c_print_callback, ref)
    return nothing
end

function Base.show(io::IO, type::Type)
    print(io, "Type(#= ")
    print(io, type)
    return print(io, " =#)")
end
