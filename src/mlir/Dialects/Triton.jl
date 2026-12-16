module tt
using ...IR
import ...IR:
    NamedAttribute,
    Value,
    Location,
    Block,
    Region,
    Attribute,
    create_operation,
    context,
    IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes
import ...API

"""
`call`

The `tt.call` operation represents a direct call to a function that is
within the same symbol scope as the call. The operands and result types of
the call must match the specified function type. The callee is encoded as a
symbol reference attribute named \"callee\".

# Example

```mlir
%2 = tt.call @my_add(%0, %1) : (f32, f32) -> f32
```
"""
function call(
    operands::Vector{Value};
    result_0::Vector{IR.Type},
    callee,
    arg_attrs=nothing,
    res_attrs=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result_0...,]
    operands = Value[operands...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("callee", callee),]
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(res_attrs) && push!(attributes, NamedAttribute("res_attrs", res_attrs))

    return create_operation(
        "tt.call",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`func`

Operations within the function cannot implicitly capture values defined
outside of the function, i.e. Functions are `IsolatedFromAbove`. All
external references must use function arguments or attributes that establish
a symbolic connection (e.g. symbols referenced by name via a string
attribute like SymbolRefAttr). An external function declaration (used when
referring to a function declared in some other module) has no body. While
the MLIR textual form provides a nice inline syntax for function arguments,
they are internally represented as “block arguments” to the first block in
the region.

Only dialect attribute names may be specified in the attribute dictionaries
for function arguments, results, or the function itself.

# Example

```mlir
// External function definitions.
tt.func @abort()
tt.func @scribble(i32, i64, memref<? x 128 x f32, #layout_map0>) -> f64

// A function that returns its argument twice:
tt.func @count(%x: i64) -> (i64, i64)
  attributes {fruit: \"banana\"} {
  return %x, %x: i64, i64
}

// A function with an argument attribute
tt.func @example_fn_arg(%x: i32 {swift.self = unit})

// A function with a result attribute
tt.func @example_fn_result() -> (f64 {dialectName.attrName = 0 : i64})

// A function with an attribute
tt.func @example_fn_attr() attributes {dialectName.attrName = false}
```
"""
function func(;
    sym_name,
    function_type,
    sym_visibility=nothing,
    arg_attrs=nothing,
    res_attrs=nothing,
    body::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[body,]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name), NamedAttribute("function_type", function_type)
    ]
    !isnothing(sym_visibility) &&
        push!(attributes, NamedAttribute("sym_visibility", sym_visibility))
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(res_attrs) && push!(attributes, NamedAttribute("res_attrs", res_attrs))

    return create_operation(
        "tt.func",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`return_`

The `tt.return` operation represents a return operation within a function.
The operation takes variable number of operands and produces no results.
The operand number and types must match the signature of the function
that contains the operation.

# Example

```mlir
tt.func @foo() : (i32, f8) {
  ...
  tt.return %0, %1 : i32, f8
}
```
"""
function return_(srcs::Vector{Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[srcs...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.return",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function addptr(ptr::Value, offset::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[ptr, offset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.addptr",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`annotate`

Returns its operand unchanged. Attributes on this operation describe
only its result, allowing compiler hints to be attached independently
to each result of a multi-result operation, such as a function call.
When the operand has a single-result defining operation, the hints can
be folded into that operation. Otherwise, the annotation is preserved
until lowering to LLVM.
"""
function annotate(src::Value; result=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.annotate",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`approx_divf`

Divides x by y with approximate accuracy. On NVIDIA, this lowers to
div.approx.f32, with a maximum error of 2 ULP for denominators whose
magnitude is in [2^-126, 2^126]. Results outside this range may differ
from full-range division. On AMD, this lowers to llvm.amdgcn.fdiv.fast,
with a maximum error of 2.5 ULP and no support for denormal inputs or
results.
"""
function approx_divf(
    x::Value, y::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[x, y]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.approx_divf",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`assert`

`tt.assert` takes a condition tensor and a message string.
If the condition is false, the message is printed, and the program is aborted.
"""
function assert(condition::Value; message, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[condition,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("message", message),]

    return create_operation(
        "tt.assert",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`atomic_cas`

compare \$cmp with data \$old at location \$ptr,

if \$old == \$cmp, store \$val to \$ptr,

else store \$old to \$ptr,

return \$old
"""
function atomic_cas(
    ptr::Value, cmp::Value, val::Value; result::IR.Type, sem, scope, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[ptr, cmp, val]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("sem", sem), NamedAttribute("scope", scope)]

    return create_operation(
        "tt.atomic_cas",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function atomic_load(
    ptr::Value,
    mask=nothing::Union{Nothing,Value};
    result=nothing::Union{Nothing,IR.Type},
    sem,
    scope,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("sem", sem), NamedAttribute("scope", scope)]
    !isnothing(mask) && push!(operands, mask)
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.atomic_load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`atomic_poll`

Repeatedly load each logical element of \$ptr with relaxed semantics
until it equals \$expected or the operation\'s timeout expires. One thread polls
each element; threads replicating that element wait for its result.
For acquire semantics, issue an acquire fence after each successful
poll. The block waits for all elements to finish. The result has the
same shape and encoding as \$ptr. All elements share one timeout budget,
and each element is loaded at least once, even with a zero timeout.
"""
function atomic_poll(
    ptr::Value,
    expected::Value,
    timeout=nothing::Union{Nothing,Value};
    result=nothing::Union{Nothing,IR.Type},
    sem,
    scope,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[ptr, expected]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("sem", sem), NamedAttribute("scope", scope)]
    !isnothing(timeout) && push!(operands, timeout)
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.atomic_poll",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`atomic_rmw`

load data at \$ptr, do \$rmw_op with \$val, and store result to \$ptr.

return old value at \$ptr
"""
function atomic_rmw(
    ptr::Value,
    val::Value,
    mask=nothing::Union{Nothing,Value};
    result::IR.Type,
    atomic_rmw_op,
    sem,
    scope,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[ptr, val]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("atomic_rmw_op", atomic_rmw_op),
        NamedAttribute("sem", sem),
        NamedAttribute("scope", scope),
    ]
    !isnothing(mask) && push!(operands, mask)

    return create_operation(
        "tt.atomic_rmw",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function atomic_store(
    ptr::Value,
    value::Value,
    mask=nothing::Union{Nothing,Value};
    sem,
    scope,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[ptr, value]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("sem", sem), NamedAttribute("scope", scope)]
    !isnothing(mask) && push!(operands, mask)

    return create_operation(
        "tt.atomic_store",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function bitcast(src::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.bitcast",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`broadcast`

For a given tensor, broadcast changes one or more dimensions with size 1
to a new size, e.g. tensor<1x32x1xf32> -> tensor<2x32x4xf32>.  You cannot
change the size of a non-1 dimension.
After projecting the result layout onto the source shape, the layouts
must match up to repeated registers. Broadcasting cannot permute registers
or move data between threads.
"""
function broadcast(src::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.broadcast",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`clmul`

Multiplies the operands as binary polynomials over GF(2), replacing
addition with XOR, and returns the low N bits. Signed operands are
interpreted by their bit patterns. Tensor operands operate elementwise.
"""
function clmul(
    x::Value, y::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[x, y]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.clmul",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`clampf`

Clamp operation for floating point types.

The operation takes three arguments: x, min, and max. It returns a tensor of the same shape as x with its values clamped to the range [min, max].
"""
function clampf(
    x::Value,
    min::Value,
    max::Value;
    result=nothing::Union{Nothing,IR.Type},
    propagateNan,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[x, min, max]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("propagateNan", propagateNan),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.clampf",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`descriptor_gather`

The `tt.descriptor_gather` op will be lowered to NVIDIA TMA
gather operations on targets that support it.

`desc_ptr` is a pointer to the TMA descriptor allocated in global memory.
The descriptor block must have 1 row and the indices must be a 1D tensor.
Accordingly, the result is a 2D tensor multiple rows.
"""
function descriptor_gather(
    desc::Value, x_offsets::Value, y_offset::Value; result::IR.Type, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[desc, x_offsets, y_offset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.descriptor_gather",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`descriptor_load`

This operation will be lowered to Nvidia TMA load operation on targets supporting it.
`desc` is a tensor descriptor object.
The destination tensor type and shape must match the descriptor otherwise the result is undefined.
"""
function descriptor_load(
    desc::Value,
    indices::Vector{Value};
    result::IR.Type,
    cachePolicy=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[desc, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(cachePolicy) && push!(attributes, NamedAttribute("cachePolicy", cachePolicy))

    return create_operation(
        "tt.descriptor_load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`descriptor_reduce`

This operation will be lowered to Nvidia TMA store operation on targets supporting it.
`desc` is a tensor descriptor object.
The shape and types of `src` must match the descriptor otherwise the result is undefined.
"""
function descriptor_reduce(
    desc::Value, src::Value, indices::Vector{Value}; kind, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[desc, src, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]

    return create_operation(
        "tt.descriptor_reduce",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`descriptor_scatter`

The `tt.descriptor_scatter` op will be lowered to NVIDIA TMA
scatter operations on targets that support it.

`desc_ptr` is a pointer to the TMA descriptor allocated in global memory.
The descriptor block must have 1 row and the indices must be a 1D tensor.
Accordingly, the result is a 2D tensor multiple rows.
"""
function descriptor_scatter(
    desc::Value, x_offsets::Value, y_offset::Value, src::Value; location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[desc, x_offsets, y_offset, src]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.descriptor_scatter",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`descriptor_store`

This operation will be lowered to Nvidia TMA store operation on targets supporting it.
`desc` is a tensor descriptor object.
The shape and types of `src` must match the descriptor otherwise the result is undefined.
"""
function descriptor_store(
    desc::Value, src::Value, indices::Vector{Value}; location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[desc, src, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.descriptor_store",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`dot`

\$d = matrix_multiply(\$a, \$b) + \$c. \$inputPrecision describes how to exercise the TC
when the inputs are f32. It can be one of: tf32, tf32x3, ieee, bf16x3, bf16x6.
tf32: use TC with tf32 ops.
tf32x3: implement the 3xTF32 trick. For more info see the pass in F32DotTC.cpp
bf16x3: implement the 3xBF16 trick. For more info see the pass in F32DotTC.cpp
bf16x6: implement the 6xBF16 trick. For more info see the pass in F32DotTC.cpp
ieee: don\'t use TC, implement dot in software.
If the GPU does not have Tensor cores or the inputs are not f32, this flag is ignored.
"""
function dot(
    a::Value,
    b::Value,
    c::Value;
    d=nothing::Union{Nothing,IR.Type},
    inputPrecision=nothing,
    maxNumImpreciseAcc=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(d) && push!(op_ty_results, d)
    !isnothing(inputPrecision) &&
        push!(attributes, NamedAttribute("inputPrecision", inputPrecision))
    !isnothing(maxNumImpreciseAcc) &&
        push!(attributes, NamedAttribute("maxNumImpreciseAcc", maxNumImpreciseAcc))

    return create_operation(
        "tt.dot",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`dot_scaled`

\$d = matrix_multiply(scale(\$a, \$a_scale), scale(\$b, \$b_scale)) + \$c.
Where scale(x, s) is a function that applies the scale per block following microscaling spec.
"""
function dot_scaled(
    a::Value,
    b::Value,
    c::Value,
    a_scale=nothing::Union{Nothing,Value};
    b_scale=nothing::Union{Nothing,Value},
    d::IR.Type,
    a_elem_type,
    b_elem_type,
    fastMath,
    lhs_k_pack=nothing,
    rhs_k_pack=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[d,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("a_elem_type", a_elem_type),
        NamedAttribute("b_elem_type", b_elem_type),
        NamedAttribute("fastMath", fastMath),
    ]
    !isnothing(a_scale) && push!(operands, a_scale)
    !isnothing(b_scale) && push!(operands, b_scale)
    push!(
        attributes,
        operandsegmentsizes([1, 1, 1, Int(!isnothing(a_scale)), Int(!isnothing(b_scale))]),
    )
    !isnothing(lhs_k_pack) && push!(attributes, NamedAttribute("lhs_k_pack", lhs_k_pack))
    !isnothing(rhs_k_pack) && push!(attributes, NamedAttribute("rhs_k_pack", rhs_k_pack))

    return create_operation(
        "tt.dot_scaled",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`elementwise_inline_asm`

Runs an inline asm block to generate one or more tensors.

The asm block is given `packed_element` elements at a time.  Exactly which
elems it receives is unspecified.
"""
function elementwise_inline_asm(
    args::Vector{Value};
    result::Vector{IR.Type},
    asm_string,
    constraints,
    pure,
    packed_element,
    location=Location(),
)
    op_ty_results = IR.Type[result...,]
    operands = Value[args...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("asm_string", asm_string),
        NamedAttribute("constraints", constraints),
        NamedAttribute("pure", pure),
        NamedAttribute("packed_element", packed_element),
    ]

    return create_operation(
        "tt.elementwise_inline_asm",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function expand_dims(
    src::Value; result=nothing::Union{Nothing,IR.Type}, axis, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("axis", axis),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.expand_dims",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`extern_elementwise`

call an external function \$symbol implemented in \$libpath/\$libname with \$args
return \$libpath/\$libname:\$symbol(\$args...)
"""
function extern_elementwise(
    srcs::Vector{Value};
    result::IR.Type,
    libname,
    libpath,
    symbol,
    pure,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[srcs...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("libname", libname),
        NamedAttribute("libpath", libpath),
        NamedAttribute("symbol", symbol),
        NamedAttribute("pure", pure),
    ]

    return create_operation(
        "tt.extern_elementwise",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`fpsan_barrier`

Apply a deterministic, non-homomorphic transformation to the input\'s
FPSan payload. This makes the placement of the boundary observable
without changing the input\'s shape, element type, or layout.

The frontend emits this operation only when FPSan is enabled. It is
neither a synchronization barrier nor a floating-point rounding mode.
"""
function fpsan_barrier(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.fpsan_barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`fpsan_compact_exp2`

Raise 1 + 2^25 to the input payload modulo 2^32. The 128 powers
can be encoded exactly by an FPSan probability cast.
"""
function fpsan_compact_exp2(
    input::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.fpsan_compact_exp2",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`fpsan_homomorphic_cast`

Preserve the low bits of the input\'s FPSan payload in the destination
floating-point type. Unlike an ordinary FPSan downcast, this operation
preserves addition and multiplication. Widening is not supported.

The frontend emits this operation only when FPSan is enabled.
"""
function fpsan_homomorphic_cast(input::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.fpsan_homomorphic_cast",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`fp_to_fp`

Floating point casting for custom types (F8), and non-default rounding modes.

F8 <-> FP16, BF16, FP32, FP64
"""
function fp_to_fp(src::Value; result::IR.Type, rounding=nothing, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(rounding) && push!(attributes, NamedAttribute("rounding", rounding))

    return create_operation(
        "tt.fp_to_fp",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`gather`

Gather elements from the input tensor using the indices tensor along a
single specified axis. The output tensor has the same shape as the indices
tensor. The input and indices tensors must have the same number of
dimension, and each dimension of the indices tensor that is not the gather
dimension cannot be greater than the corresponding dimension in the input
tensor.

The `efficient_layout` attribute is set when the compiler has determined an
optimized layout for the operation, indicating that it should not be
changed.
"""
function gather(
    src::Value,
    indices::Value;
    result=nothing::Union{Nothing,IR.Type},
    axis,
    efficient_layout=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src, indices]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("axis", axis),]
    !isnothing(result) && push!(op_ty_results, result)
    !isnothing(efficient_layout) &&
        push!(attributes, NamedAttribute("efficient_layout", efficient_layout))

    return create_operation(
        "tt.gather",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function get_num_programs(;
    result=nothing::Union{Nothing,IR.Type}, axis, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("axis", axis),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.get_num_programs",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function get_program_id(; result=nothing::Union{Nothing,IR.Type}, axis, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("axis", axis),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.get_program_id",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function grid_dependency_launch_dependents(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.grid_dependency_launch_dependents",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function grid_dependency_wait(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.grid_dependency_wait",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`histogram`

Return the histogram of the input tensor. The number of bins is equal to
the dimension of the output tensor. Each bins has a width of 1 and bins
start at 0.
"""
function histogram(
    src::Value, mask=nothing::Union{Nothing,Value}; result::IR.Type, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(mask) && push!(operands, mask)

    return create_operation(
        "tt.histogram",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function int_to_ptr(src::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.int_to_ptr",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`join`

For example, if the two input tensors are 4x8xf32, returns a tensor of
shape 4x8x2xf32.

Because Triton tensors always have a power-of-two number of elements,
the two input tensors must have the same shape.
"""
function join(lhs::Value, rhs::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.join",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function load(
    ptr::Value,
    mask=nothing::Union{Nothing,Value};
    other=nothing::Union{Nothing,Value},
    result=nothing::Union{Nothing,IR.Type},
    cachePolicy=nothing,
    isVolatile=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(mask) && push!(operands, mask)
    !isnothing(other) && push!(operands, other)
    push!(
        attributes, operandsegmentsizes([1, Int(!isnothing(mask)), Int(!isnothing(other))])
    )
    !isnothing(result) && push!(op_ty_results, result)
    !isnothing(cachePolicy) && push!(attributes, NamedAttribute("cachePolicy", cachePolicy))
    !isnothing(isVolatile) && push!(attributes, NamedAttribute("isVolatile", isVolatile))

    return create_operation(
        "tt.load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`make_range`

Returns an 1D int32 tensor.

Values span from \$start to \$end (exclusive), with step = 1
"""
function make_range(; result::IR.Type, start, end_, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("start", start), NamedAttribute("end", end_)]

    return create_operation(
        "tt.make_range",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`make_tensor_descriptor`

`tt.make_tensor_descriptor` takes both meta information of the parent tensor and the block size,
and returns a descriptor object which can be used to load/store from the tensor in global memory.
"""
function make_tensor_descriptor(
    base::Value,
    shape::Vector{Value},
    strides::Vector{Value};
    result::IR.Type,
    padding=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[base, shape..., strides...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(padding) && push!(attributes, NamedAttribute("padding", padding))

    return create_operation(
        "tt.make_tensor_descriptor",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`map_elementwise`

The scalar function and its callees may contain memory-effect-free
operations, `llvm.intr.assume`, `tt.assert`, and `tt.print`.
These operations must lower without shared-memory scratch.
"""
function map_elementwise(
    srcs::Vector{Value};
    result::Vector{IR.Type},
    pack,
    scalarOp::Region,
    location=Location(),
)
    op_ty_results = IR.Type[result...,]
    operands = Value[srcs...,]
    owned_regions = Region[scalarOp,]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("pack", pack),]

    return create_operation(
        "tt.map_elementwise",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function map_elementwise_return(result::Vector{Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[result...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.map_elementwise.return",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mulhiui`

Most significant N bits of the 2N-bit product of two integers.
"""
function mulhiui(
    x::Value, y::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[x, y]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.mulhiui",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`precise_divf`

Precise div for floating point types.
"""
function precise_divf(
    x::Value, y::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[x, y]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.precise_divf",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`precise_sqrt`

Precise sqrt for floating point types.
"""
function precise_sqrt(x::Value; result=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[x,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.precise_sqrt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`print`

`tt.print` takes a literal string prefix and an arbitrary number of scalar or tensor arguments that should be printed.
format are generated automatically from the arguments.
"""
function print(args::Vector{Value}; prefix, hex, isSigned, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[args...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("prefix", prefix),
        NamedAttribute("hex", hex),
        NamedAttribute("isSigned", isSigned),
    ]

    return create_operation(
        "tt.print",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function ptr_to_int(src::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.ptr_to_int",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reduce`

The combiner and its callees may contain memory-effect-free operations,
`llvm.intr.assume`, `tt.assert`, and `tt.print`.
These operations must lower without shared-memory scratch.

`in_thread_reduction` selects how register-resident values are combined
for each independent result during lowering. `tree` (the default)
preserves the target\'s existing tree-based lowering; `sequential` uses
one accumulator chain.
"""
function reduce(
    srcs::Vector{Value};
    result::Vector{IR.Type},
    axis,
    in_thread_reduction=nothing,
    combineOp::Region,
    location=Location(),
)
    op_ty_results = IR.Type[result...,]
    operands = Value[srcs...,]
    owned_regions = Region[combineOp,]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("axis", axis),]
    !isnothing(in_thread_reduction) &&
        push!(attributes, NamedAttribute("in_thread_reduction", in_thread_reduction))

    return create_operation(
        "tt.reduce",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function reduce_return(result::Vector{Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[result...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.reduce.return",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reshape`

reinterpret a tensor to a different shape.

If efficient_layout is set, this is a hint that the destination layout should be kept for performance reason.
The compiler is still free to change it for better performance.
"""
function reshape(src::Value; result::IR.Type, efficient_layout=nothing, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(efficient_layout) &&
        push!(attributes, NamedAttribute("efficient_layout", efficient_layout))

    return create_operation(
        "tt.reshape",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`scan`

The combiner and its callees may contain memory-effect-free operations,
`llvm.intr.assume`, `tt.assert`, and `tt.print`.
These operations must lower without shared-memory scratch.
"""
function scan(
    srcs::Vector{Value};
    result::Vector{IR.Type},
    axis,
    reverse,
    combineOp::Region,
    location=Location(),
)
    op_ty_results = IR.Type[result...,]
    operands = Value[srcs...,]
    owned_regions = Region[combineOp,]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("axis", axis), NamedAttribute("reverse", reverse)
    ]

    return create_operation(
        "tt.scan",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function scan_return(result::Vector{Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[result...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.scan.return",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function splat(src::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "tt.splat",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`split`

The input must be a tensor whose last dimension has size 2.  Returns two
tensors, src[..., 0] and src[..., 1].

For example, if the input shape is 4x8x2xf32, returns two tensors of
shape 4x8xf32.
"""
function split(
    src::Value;
    outLHS=nothing::Union{Nothing,IR.Type},
    outRHS=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(outLHS) && push!(op_ty_results, outLHS)
    !isnothing(outRHS) && push!(op_ty_results, outRHS)

    return create_operation(
        "tt.split",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function store(
    ptr::Value,
    value::Value,
    mask=nothing::Union{Nothing,Value};
    cachePolicy=nothing,
    ignore_cta=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[ptr, value]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(mask) && push!(operands, mask)
    !isnothing(cachePolicy) && push!(attributes, NamedAttribute("cachePolicy", cachePolicy))
    !isnothing(ignore_cta) && push!(attributes, NamedAttribute("ignore_cta", ignore_cta))

    return create_operation(
        "tt.store",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`trans`

For example, given a tensor x with shape [1,2,4], transpose(x) with
order=[2,0,1] rearranges the tensor to have shape [4,1,2].

Although this op is called \"trans\", it implements both tl.trans() and
tl.permute().  (\"permute\" might be a better name, but it\'s called \"trans\"
because originally it only supported 2D tensors.)

## Implementation note on encodings:

In the TritonGPU dialect (and probably others), an encoding is chosen for
this op\'s output so it\'s a nop from the perspective of code generation.

For example, suppose tensor x has an encoding such that GPU thread [i,j,k]
has a register containing element [i,j,k] of the tensor.  Now we transpose
x with order [2,1,0], i.e. we reverse the order of its dimensions.  In
TritonGPU, we will choose a layout for the output of the transpose so that
GPU thread [i,j,k] has element [k,j,i] of transpose(x).  But this is the
same element it had before!  All we\'ve done is \"rename\" the element that
thread [i,j,k] has.

The \"real\" transpose -- i.e. moving data between GPU threads -- occurs in
convertLayout ops that appear before and/or after the operation.

We do this so that you can chain multiple data-movement ops (e.g.
transpose+reshape+concat) without going to shared memory after each one.
"""
function trans(
    src::Value; result=nothing::Union{Nothing,IR.Type}, order, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("order", order),]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.trans",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function unsplat(src::Value; result=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return create_operation(
        "tt.unsplat",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

end # tt
