module nvvm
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
`addf`

The `nvvm.addf` operation performs floating point addition of two floating 
point operands of the same type.

The rounding mode is specified by the `rnd` attribute, saturation mode by 
the `sat` attribute, and flush-to-zero by the `ftz` attribute.

For more information, see PTX ISA:
- [floating point addition](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-add)
- [half-precision floating point addition](https://docs.nvidia.com/cuda/parallel-thread-execution/#half-precision-floating-point-instructions-add)
"""
function addf(
    lhs::Value,
    rhs::Value;
    res=nothing::Union{Nothing,IR.Type},
    rnd=nothing,
    sat=nothing,
    ftz=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.addf",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_aggr_smem_size(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.aggr.smem.size",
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
`applypriority_async_bulk`

Applies the `evict_normal` L2 cache eviction priority
to the address range `[ptr, ptr + size)`.
Cache lines in that range that are present in L2
and were previously marked `evict_last` are re-marked `evict_normal`;
other L2 cache lines in the range are unaffected.
The operation does not fetch data into L2.

`ptr` must be a global pointer aligned to 128 bytes.
`size` is the length of the range in bytes;
it may be a runtime value and must be a multiple of 16.

`evictPriority` defaults to `evict_normal` when omitted, which is the only
legal value.

The instruction completes as part of the bulk async-group;
use the existing bulk-group commit and wait operations
to synchronize with it.

# Example
```mlir
nvvm.applypriority.async.bulk %ptr, %size
nvvm.applypriority.async.bulk %ptr, %size evict_priority = evict_normal
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-applypriority)
"""
function applypriority_async_bulk(
    ptr::Value, size::Value; evictPriority=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[ptr, size]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(evictPriority) &&
        push!(attributes, NamedAttribute("evictPriority", evictPriority))

    return create_operation(
        "nvvm.applypriority.async.bulk",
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
`applypriority_async_bulk_tensor`

Applies the `evict_normal` L2 cache eviction priority
to the tensor region of the tensor map `tmaDescriptor`
selected by `coordinates` and `mode`.
Cache lines in that region that are present in L2
and were previously marked `evict_last` are re-marked `evict_normal`;
other L2 cache lines in the region are unaffected.
The operation does not fetch data into L2.

`tmaDescriptor` must be a generic pointer to the tensor map.
`mode` selects how the region is described:

- `tile`: 1 to 5 `i32` coordinates, no `im2colOffsets`.
- `im2col`: 3 to 5 `i32` coordinates and `dims - 2` `i16` `im2colOffsets`.
- `im2col_w` and `im2col_w_128`: 3 to 5 `i32` coordinates
  and exactly two `i16` `im2colOffsets`, the `wHalo` and `wOffset`.
- `tile_gather4`: exactly five `i32` coordinates describing a 2D tensor:
  the column index `x0` followed by the four row indices `y0` to `y3`.

`evictPriority` defaults to `evict_normal` when omitted, which is the only
legal value.

The instruction completes as part of the bulk async-group;
use the existing bulk-group commit and wait operations
to synchronize with it.

Examples:
```mlir
nvvm.applypriority.async.bulk.tensor %desc, box[%x] : !llvm.ptr
nvvm.applypriority.async.bulk.tensor %desc, box[%x, %y, %z] im2col[%off] mode = im2col : !llvm.ptr
nvvm.applypriority.async.bulk.tensor %desc, box[%x, %y0, %y1, %y2, %y3] mode = tile_gather4 : !llvm.ptr
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-applypriority)
"""
function applypriority_async_bulk_tensor(
    tmaDescriptor::Value,
    coordinates::Vector{Value},
    im2colOffsets::Vector{Value};
    mode=nothing,
    evictPriority=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[tmaDescriptor, coordinates..., im2colOffsets...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    push!(attributes, operandsegmentsizes([1, length(coordinates), length(im2colOffsets)]))
    !isnothing(mode) && push!(attributes, NamedAttribute("mode", mode))
    !isnothing(evictPriority) &&
        push!(attributes, NamedAttribute("evictPriority", evictPriority))

    return create_operation(
        "nvvm.applypriority.async.bulk.tensor",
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
`applypriority_async_bulk_tensor_override`

Applies the `evict_normal` L2 cache eviction priority
to the tensor region of the tensor map `tmaDescriptor`
while overriding fields of the tensor map with explicit operands.
Cache lines in that region that are present in L2
and were previously marked `evict_last` are re-marked `evict_normal`;
other L2 cache lines in the region are unaffected.
The operation does not fetch data into L2.

`tmaDescriptor` must be a generic pointer to the tensor map
and `overrideAddr` must be a global pointer.
The override variant is selected by which optional operands are provided:

- Address-only: only `overrideAddr` is given;
  the global base address of the tensor map is replaced.
  Supported in `tile` (1D to 5D),
  `im2col` and `im2col_w`/`im2col_w_128` (3D to 5D),
  and `tile_gather4` (2D, requires five coordinates).
- Dimension override (`tile`, 1D only):
  `overrideAddr` plus one `tensorSize` element;
  the global dimension is replaced too.
- Dimension and stride override (`tile`, 2D to 5D only):
  `overrideAddr` plus `tensorSize`, `lowerStride`, and `upperStride`;
  the global dimensions and strides are replaced too.

Each `i16` `tensorSize` element carries an 8-bit dimension value
in its low eight bits;
the high eight bits must be zero.

`lowerStride` contains one `i32` element per stride.
`upperStride` is a single `i16` packing one 4-bit upper field per stride,
starting with stride 0 in the least significant nibble.
For a tensor with `dims` dimensions, there are `dims - 1` stride fields;
any unused bits of `upperStride` must be zero.
For zero-based stride index `i`, the byte stride is computed as:
```text
upper_i = (zext(upperStride) >> (4 * i)) & 0xf
stride_i = ((upper_i << 32) | zext(lowerStride[i])) << 4
```
For example, for a 3D tensor, `upperStride = 0x21` supplies
upper fields 1 and 2 for strides 0 and 1, respectively.

`overrideAddr` must be 16-byte aligned,
and the 128 KiB range beginning at that address
must be allocated and accessible while the instruction executes.
When dimensions or strides are overridden,
the tensor start coordinates must be zero at execution time.

`coordinates`, `im2colOffsets`, and `mode` follow the same rules as
`nvvm.applypriority.async.bulk.tensor`.

`evictPriority` defaults to `evict_normal` when omitted, which is the only
legal value.

The instruction completes as part of the bulk async-group;
use the existing bulk-group commit and wait operations
to synchronize with it.

Examples:
```mlir
nvvm.applypriority.async.bulk.tensor.override %desc, %addr, box[%x] : !llvm.ptr, !llvm.ptr<1>
nvvm.applypriority.async.bulk.tensor.override %desc, %addr, box[%zero] tensor_size[%ts] : !llvm.ptr, !llvm.ptr<1>
nvvm.applypriority.async.bulk.tensor.override %desc, %addr, box[%zero, %zero] tensor_size[%ts0, %ts1] lower_stride[%stride] upper_stride[%upper] : !llvm.ptr, !llvm.ptr<1>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-applypriority)
"""
function applypriority_async_bulk_tensor_override(
    tmaDescriptor::Value,
    overrideAddr::Value,
    coordinates::Vector{Value},
    tensorSize::Vector{Value},
    lowerStride::Vector{Value},
    upperStride=nothing::Union{Nothing,Value};
    im2colOffsets::Vector{Value},
    mode=nothing,
    evictPriority=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        tmaDescriptor,
        overrideAddr,
        coordinates...,
        tensorSize...,
        lowerStride...,
        im2colOffsets...,
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(upperStride) && push!(operands, upperStride)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            length(coordinates),
            length(tensorSize),
            length(lowerStride),
            Int(!isnothing(upperStride)),
            length(im2colOffsets),
        ]),
    )
    !isnothing(mode) && push!(attributes, NamedAttribute("mode", mode))
    !isnothing(evictPriority) &&
        push!(attributes, NamedAttribute("evictPriority", evictPriority))

    return create_operation(
        "nvvm.applypriority.async.bulk.tensor.override",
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
`store_async_global`

Performs an asynchronous store to global memory to the address given by 
`addr`.
The `value` operand specifies the value to store.
The `scope` operand specifies the scope of the store and must be one of the 
following:
- `sys`: Synchronization with all threads in the system.
- `gpu`: Synchronization with all threads in the same GPU.
The `multimem` operand specifies whether the store is performed on a 
multimem address.
The `mmio` operand specifies whether this is an MMIO operation.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-st-async)
"""
function store_async_global(
    addr::Value, value::Value; scope, multimem=nothing, mmio=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[addr, value]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scope", scope),]
    !isnothing(multimem) && push!(attributes, NamedAttribute("multimem", multimem))
    !isnothing(mmio) && push!(attributes, NamedAttribute("mmio", mmio))

    return create_operation(
        "nvvm.store.async.global",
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
`store_async_shared`

Performs an asynchronous store to shared cluster memory to the address 
given by `addr`.
The `value` operand specifies the value to store.
The `mbarrier` operand specifies the mbarrier object which signals the 
completion of the store.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-st-async)
"""
function store_async_shared(addr::Value, value::Value, mbarrier::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[addr, value, mbarrier]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.store.async.shared",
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
`barrier_arrive`

Thread that executes this op announces their arrival at the barrier with 
given id and continue their execution.

The default barrier id is 0 that is similar to `nvvm.barrier` Op. When 
`barrierId` is not present, the default barrier id is used. 

The `aligned` attribute, which defaults to `true`, generates the aligned
form of the barrier (all threads in the CTA execute the same barrier
instruction). When set to `false`, the unaligned form is generated.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar)
"""
function barrier_arrive(
    barrierId=nothing::Union{Nothing,Value};
    numberOfThreads::Value,
    aligned=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[numberOfThreads,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(barrierId) && push!(operands, barrierId)
    !isnothing(aligned) && push!(attributes, NamedAttribute("aligned", aligned))

    return create_operation(
        "nvvm.barrier.arrive",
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
`barrier`

The `nvvm.barrier` operation performs barrier synchronization and communication 
within a CTA (Cooperative Thread Array). It causes executing threads to wait for 
all non-exited threads participating in the barrier to arrive.

The operation takes the following optional operands and attributes:

- `barrierId`: Specifies a logical barrier resource with value 0 through 15. 
  Each CTA instance has sixteen barriers numbered 0..15. Defaults to 0 if not specified.
- `numberOfThreads`: Specifies the number of threads participating in the barrier. 
  When specified, the value must be a multiple of the warp size. If not specified, 
  all threads in the CTA participate in the barrier.
- `aligned`: Selects between the `.aligned` and non-`.aligned` forms of the
  underlying `@llvm.nvvm.barrier.cta.*` intrinsic family. Defaults to true,
  which requires every thread in the CTA to reach this same barrier
  instruction, otherwise the behavior is undefined. Set it to false to emit
  the non-`.aligned` form.

Reduction variants of the barrier instruction are modeled by the
`nvvm.barrier.reduction` op.

The barrier operation guarantees that when the barrier completes, prior memory 
accesses requested by participating threads are performed relative to all threads 
participating in the barrier. It also ensures that no new memory access is 
requested by participating threads before the barrier completes.

When a barrier completes, the waiting threads are restarted without delay, and
the barrier is reinitialized so that it can be immediately reused.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar)
"""
function barrier(
    barrierId=nothing::Union{Nothing,Value};
    numberOfThreads=nothing::Union{Nothing,Value},
    aligned=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(barrierId) && push!(operands, barrierId)
    !isnothing(numberOfThreads) && push!(operands, numberOfThreads)
    push!(
        attributes,
        operandsegmentsizes([Int(!isnothing(barrierId)), Int(!isnothing(numberOfThreads))]),
    )
    !isnothing(aligned) && push!(attributes, NamedAttribute("aligned", aligned))

    return create_operation(
        "nvvm.barrier",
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
`barrier_reduction`

The `nvvm.barrier.reduction` operation performs barrier synchronization with a
reduction across the per-thread predicates contributed by participating threads
in a CTA.

- `barrierId`: Specifies a logical barrier resource with value 0 through 15.
  Optional; defaults to barrier id 0 when not specified.
- `reductionOp`: The reduction kind (`popc`, `and`, `or`) applied across the
  per-thread predicates.
- `reductionPredicate`: The per-thread i32 predicate. It is compared against
  zero to form the i1 value fed into the reduction.
- `aligned`: Selects between the `.aligned` and non-`.aligned` forms of the
  underlying `@llvm.nvvm.barrier.cta.red.*` intrinsic family. Defaults to
  true, which requires every thread in the CTA to reach this same barrier
  instruction, otherwise the behavior is undefined. Set it to false to emit
  the non-`.aligned` form.

The result is the i32 reduction value computed across all threads
participating in the barrier.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar)
"""
function barrier_reduction(
    barrierId=nothing::Union{Nothing,Value};
    reductionPredicate::Value,
    res=nothing::Union{Nothing,IR.Type},
    reductionOp,
    aligned=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[reductionPredicate,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("reductionOp", reductionOp),]
    !isnothing(barrierId) && push!(operands, barrierId)
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(aligned) && push!(attributes, NamedAttribute("aligned", aligned))

    return create_operation(
        "nvvm.barrier.reduction",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_ntid_x(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.ntid.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_ntid_y(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.ntid.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_ntid_z(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.ntid.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_ctaid_x(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.ctaid.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_ctaid_y(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.ctaid.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_ctaid_z(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.ctaid.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_cluster_ctaid_x(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.cluster.ctaid.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_cluster_ctaid_y(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.cluster.ctaid.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_cluster_ctaid_z(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.cluster.ctaid.z",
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
`breakpoint`

Breakpoint suspends execution of the program for debugging.
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-brkpt)
"""
function breakpoint(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.breakpoint",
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
`st_bulk`

Initializes a region of shared memory at the address given by `addr`.
The `size` operand specifies the number of bytes to initialize and must be 
a multiple of 8.
The `initVal` operand specifies the value to initialize the memory to. The 
only supported value is 0.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-st-bulk)
"""
function st_bulk(addr::Value, size::Value; initVal=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[addr, size]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(initVal) && push!(attributes, NamedAttribute("initVal", initVal))

    return create_operation(
        "nvvm.st.bulk",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function read_ptx_sreg_clock64(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.clock64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_clock(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.clock",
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
`cluster_arrive`

The `cluster.arrive` can be used by the threads within the cluster for synchronization and
communication. The `cluster.arrive` instruction marks the warps\' arrival at the barrier
without causing the executing thread to wait for other participating threads.

The `aligned` attribute, when provided, generates the .aligned version of the PTX instruction.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-barrier-cluster)
"""
function cluster_arrive(; aligned=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aligned) && push!(attributes, NamedAttribute("aligned", aligned))

    return create_operation(
        "nvvm.cluster.arrive",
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
`cluster_arrive_relaxed`

The `cluster.arrive` can be used by the threads within the cluster for synchronization and
communication. The `cluster.arrive` instruction marks the warps\' arrival at the barrier
without causing the executing thread to wait for other participating threads.

The `aligned` attribute, when provided, generates the .aligned version of the PTX instruction.
The .relaxed qualifier on `cluster.arrive` specifies that there are no memory
ordering and visibility guarantees provided for the memory accesses performed prior to
`cluster.arrive`.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-barrier-cluster)
"""
function cluster_arrive_relaxed(; aligned=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aligned) && push!(attributes, NamedAttribute("aligned", aligned))

    return create_operation(
        "nvvm.cluster.arrive.relaxed",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function read_ptx_sreg_cluster_nctarank(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.cluster.nctarank",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_cluster_nctaid_x(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.cluster.nctaid.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_cluster_nctaid_y(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.cluster.nctaid.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_cluster_nctaid_z(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.cluster.nctaid.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_nclusterid_x(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.nclusterid.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_nclusterid_y(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.nclusterid.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_nclusterid_z(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.nclusterid.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_cluster_ctarank(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.cluster.ctarank",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_clusterid_x(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.clusterid.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_clusterid_y(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.clusterid.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_clusterid_z(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.clusterid.z",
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
`clusterlaunchcontrol_query_cancel`

`clusterlaunchcontrol.query.cancel` queries the response of a 
`clusterlaunchcontrol.try.cancel` operation specified by operand 
`try_cancel_response`.

Operand `query_type` specifies the type of query to perform and can be one 
of the following:
- `is_canceled` : Returns true if the try cancel request succeeded, 
and false otherwise.
- `get_first_cta_id_{x/y/z}` : Returns the x, y, or z coordinate of the 
first CTA in the canceled cluster. Behaviour is defined only if the try 
cancel request succeeded. 

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-query-cancel)
"""
function clusterlaunchcontrol_query_cancel(
    try_cancel_response::Value;
    res=nothing::Union{Nothing,IR.Type},
    query_type,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[try_cancel_response,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("query_type", query_type),]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.clusterlaunchcontrol.query.cancel",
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
`clusterlaunchcontrol_try_cancel`

`clusterlaunchcontrol.try.cancel` requests atomically canceling the launch 
of a cluster that has not started running yet. It asynchronously writes an 
opaque response to shared memory indicating whether the operation succeeded 
or failed.

Operand `smemAddress` specifies the naturally aligned address of the 
16-byte wide shared memory location where the request\'s response is written.

Operand `mbarrier` specifies the mbarrier object used to track the 
completion of the asynchronous operation.

If `multicast` is specified, the response is asynchronously written to the 
corresponding local shared memory location (specifed by `addr`) of each CTA 
in the requesting cluster.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-try-cancel)
"""
function clusterlaunchcontrol_try_cancel(
    smemAddress::Value, mbarrier::Value; multicast=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[smemAddress, mbarrier]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(multicast) && push!(attributes, NamedAttribute("multicast", multicast))

    return create_operation(
        "nvvm.clusterlaunchcontrol.try.cancel",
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
`cluster_wait`

The `cluster.wait` causes the executing thread to wait for all non-exited threads
of the cluster to perform `cluster.arrive`. The `aligned` attribute, when provided,
generates the .aligned version of the PTX instruction.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-barrier-cluster)
"""
function cluster_wait(; aligned=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aligned) && push!(attributes, NamedAttribute("aligned", aligned))

    return create_operation(
        "nvvm.cluster.wait",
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
`compare_and_set`

The `nvvm.compare.and.set` operation compares the packed integer elements
of `a` and `b` using the comparison operator specified by `cmpOp`. Each
element of the result is set to all ones if the comparison is true for the
corresponding elements of `a` and `b`, and to zero otherwise.

The operands and the result are of the same type, either `vector<4xi8>` or
`vector<2xi16>`.

The `cmpOp` attribute specifies both the comparison and whether the
elements are treated as unsigned (`ueq`, `une`, `ugt`, `uge`, `ult`, `ule`)
or signed (`seq`, `sne`, `sgt`, `sge`, `slt`, `sle`) integers.

# Example
```mlir
%res = nvvm.compare.and.set <ugt> %a, %b : vector<4xi8>
%res = nvvm.compare.and.set <slt> %a, %b : vector<2xi16>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#comparison-and-selection-instructions-set)
"""
function compare_and_set(
    a::Value, b::Value; res=nothing::Union{Nothing,IR.Type}, cmpOp, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[a, b]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cmpOp", cmpOp),]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.compare.and.set",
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
`convert_bf16x2_to_f4x2`

This Op converts each of the given BF16 inputs in an bf16x2 vector to the specified fp4 type.
The result `dst` is returned as an i8 type where the converted values are 
packed such that the value converted from the first element of `a` is 
stored in the lower 4 bits of `dst` and the value converted from the second 
element of `a` is stored in the upper 4 bits of `dst`.
The `rnd` attribute specifies the rounding mode (`rn` or `rz`).
The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `pzo` attribute, when set, lowers to the
\'.pzo\' variant of the cvt instruction.
The optional `scale_factor` operand is an i8 `ue8m0` scale.
"""
function convert_bf16x2_to_f4x2(
    src::Value,
    scale_factor=nothing::Union{Nothing,Value};
    dst=nothing::Union{Nothing,IR.Type},
    relu=nothing,
    dstTy,
    rnd=nothing,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(scale_factor) && push!(operands, scale_factor)
    !isnothing(dst) && push!(op_ty_results, dst)
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.bf16x2.to.f4x2",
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
`convert_bf16x2_to_f6x2`

This Op converts each of the given BF16 inputs in an bf16x2 vector to the specified fp6 type. The result `dst` is 
represented either as an i16 type or as a vector of two i8 types.
If `dst` is returned as an i16 type, the converted values are packed such 
that the value converted from the first element of `a` is stored in the 
lower 8 bits of `dst` with 2 MSB bits padded with zeros and the value 
converted from the second element of `a` is stored in the upper 8 bits of 
`dst` with 2 MSB bits padded with zeros.
If `dst` is returned as a vector type, each converted value is stored as an 
i8 element in the vector with 2 MSB bits padded with zeros.
The `rnd` attribute specifies the rounding mode (`rn` or `rz`).
The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `pzo` attribute, when set, lowers to the
\'.pzo\' variant of the cvt instruction.
The optional `scale_factor` operand is an i8 `ue8m0` scale.
"""
function convert_bf16x2_to_f6x2(
    src::Value,
    scale_factor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    relu=nothing,
    dstTy,
    rnd=nothing,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(scale_factor) && push!(operands, scale_factor)
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.bf16x2.to.f6x2",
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
`convert_bf16x2_to_f8x2`

This Op converts the given bf16 inputs in a bf16x2 vector to the specified 
f8 type. The result `dst` is represented either as a packed i16 type or as 
a vector of two i8 types.
If `dst` is returned as an i16 type, the converted values are packed such 
that the value converted from the first element of `a` is stored in the 
lower 8 bits of `dst` and the value converted from the second element of 
`a` is stored in the upper 8 bits of `dst`.
If `dst` is returned as a vector type, each converted value is stored as an 
i8 element in the vector.
The `rnd` and `sat` attributes specify the rounding and saturation modes 
respectively. Conversions to `f8E4M3FN` and `f8E5M2` support `rn` and `rz`
rounding. The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `pzo` attribute, when set, lowers to the \'.pzo\'
variant of the cvt instruction. `pzo` is not supported for conversions to
`f8E8M0FNU` or `f8E5M3FNU`.
The optional `scale_factor` operand is an i8 `ue8m0` scale.
Scaled conversions to `f8E5M3FNU` support `rn` and `rz` only.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_bf16x2_to_f8x2(
    src::Value,
    scale_factor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    rnd=nothing,
    sat=nothing,
    relu=nothing,
    dstTy,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(scale_factor) && push!(operands, scale_factor)
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.bf16x2.to.f8x2",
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
`convert_bf16x2_to_s2f6x2`

This Op converts each of the given BF16 inputs in a bf16x2 vector to the
S2F6x2 type. The result `dst` can be either a packed i16 type or a vector
of two i8 types.
If `dst` is returned as an i16 type, the converted values are packed such 
that the value converted from the first element of `a` is stored in the 
lower 8 bits of `dst` and the value converted from the second element of 
`a` is stored in the upper 8 bits of `dst`.
If `dst` is returned as a vector type, each converted value is stored as an 
i8 element in the vector.
The `relu` attribute, when set, lowers to the \'.relu\' variant
of the cvt instruction.
The optional scaling-factors for each of the inputs are provided through 
the operand `scaleFactor` as a packed i16 type. Only `ue8m0` is supported 
as the type of the scale-factor currently.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_bf16x2_to_s2f6x2(
    src::Value,
    scaleFactor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    relu=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(scaleFactor) && push!(operands, scaleFactor)
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.bf16x2.to.s2f6x2",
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
`convert_f4x2_to_bf16x2`

This Op converts the given f4 inputs in a packed i8 to bf16.

The result `dst` is represented as a vector of bf16 elements.

The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction.

The `sat` attribute specifies the saturation mode.

The optional scaling-factors for each of the inputs are provided through
the operand `scaleFactor` as a packed i16 type. Only `ue8m0` is supported
as the type of the scale-factor currently.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
  

# Example

```mlir
// Basic conversion; the f4x2 source is packed in a single i8.
%res1 = nvvm.convert.f4x2.to.bf16x2 %src
    : i8 (f4E2M1FN) -> vector<2xbf16>

// Conversion with relu and saturation.
%res2 = nvvm.convert.f4x2.to.bf16x2 %src
    sat = <satfinite> relu = true
    : i8 (f4E2M1FN) -> vector<2xbf16>

// Conversion with a packed ue8m0 scale-factor.
%res3 = nvvm.convert.f4x2.to.bf16x2 %src
    scale_factor = %scaleFactor
    : i8 (f4E2M1FN) -> vector<2xbf16>
```
"""
function convert_f4x2_to_bf16x2(
    src::Value,
    scaleFactor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    srcType,
    sat=nothing,
    relu=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcType", srcType),]
    !isnothing(scaleFactor) && push!(operands, scaleFactor)
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f4x2.to.bf16x2",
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
`convert_f4x2_to_f16x2`

This Op converts the given f4 inputs in a packed i8 to f16.

The result `dst` is represented as a vector of f16 elements.

The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f4x2_to_f16x2(
    src::Value; dst::IR.Type, srcType, relu=nothing, location=Location()
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcType", srcType),]
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f4x2.to.f16x2",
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
`convert_f6x2_to_bf16x2`

This Op converts the given f6 inputs in a i8x2 vector to bf16.

The result `dst` is represented as a vector of bf16 elements.

The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction.

The `sat` attribute specifies the saturation mode.

The optional scaling-factors for each of the inputs are provided through
the operand `scaleFactor` as a packed i16 type. Only `ue8m0` is supported
as the type of the scale-factor currently.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
  

# Example

```mlir
// Basic conversion from f6E2M3FN.
%res1 = nvvm.convert.f6x2.to.bf16x2 %src
    : vector<2xi8> (f6E2M3FN) -> vector<2xbf16>

// Conversion from f6E3M2FN with relu and saturation.
%res2 = nvvm.convert.f6x2.to.bf16x2 %src
    sat = <satfinite> relu = true
    : vector<2xi8> (f6E3M2FN) -> vector<2xbf16>

// Conversion with a packed ue8m0 scale-factor.
%res3 = nvvm.convert.f6x2.to.bf16x2 %src
    scale_factor = %scaleFactor
    : vector<2xi8> (f6E2M3FN) -> vector<2xbf16>
```
"""
function convert_f6x2_to_bf16x2(
    src::Value,
    scaleFactor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    srcType,
    sat=nothing,
    relu=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcType", srcType),]
    !isnothing(scaleFactor) && push!(operands, scaleFactor)
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f6x2.to.bf16x2",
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
`convert_f6x2_to_f16x2`

This Op converts the given f6 inputs in a i8x2 vector to f16.

The result `dst` is represented as a vector of f16 elements.

The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f6x2_to_f16x2(
    src::Value; dst::IR.Type, srcType, relu=nothing, location=Location()
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcType", srcType),]
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f6x2.to.f16x2",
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
`convert_f8x2_to_bf16x2`

This Op converts the given f8 inputs in a i8x2 vector to bf16.

The result `dst` is represented as a vector of bf16 elements.

The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction.

The `sat` attribute specifies the saturation mode.

The optional scaling-factors for each of the inputs are provided through
the operand `scaleFactor` as a packed i16 type. Only `ue8m0` is supported
as the type of the scale-factor currently.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
  

# Example

```mlir
// Basic conversion from f8E4M3FN.
%res1 = nvvm.convert.f8x2.to.bf16x2 %src
    : vector<2xi8> (f8E4M3FN) -> vector<2xbf16>

// Conversion from f8E5M2 with relu and saturation.
%res2 = nvvm.convert.f8x2.to.bf16x2 %src
    sat = <satfinite> relu = true
    : vector<2xi8> (f8E5M2) -> vector<2xbf16>

// Conversion with a packed ue8m0 scale-factor.
%res3 = nvvm.convert.f8x2.to.bf16x2 %src
    scale_factor = %scaleFactor
    : vector<2xi8> (f8E4M3FN) -> vector<2xbf16>
```
"""
function convert_f8x2_to_bf16x2(
    src::Value,
    scaleFactor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    srcType,
    sat=nothing,
    relu=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcType", srcType),]
    !isnothing(scaleFactor) && push!(operands, scaleFactor)
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f8x2.to.bf16x2",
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
`convert_f8x2_to_f16x2`

This Op converts the given f8 inputs in a i8x2 vector to f16.

The result `dst` is represented as a vector of f16 elements.

The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f8x2_to_f16x2(
    src::Value; dst::IR.Type, srcType, relu=nothing, location=Location()
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcType", srcType),]
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f8x2.to.f16x2",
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
`convert_f16x2_to_f4x2`

This Op converts each of the given F16 inputs in an f16x2 vector to the specified fp4 type.
The result `dst` is returned as an i8 type where the converted values are 
packed such that the value converted from the first element of `a` is 
stored in the lower 4 bits of `dst` and the value converted from the second 
element of `a` is stored in the upper 4 bits of `dst`.
The `rnd` attribute specifies the rounding mode (`rn` or `rz`).
The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `pzo` attribute, when set, lowers to the
\'.pzo\' variant of the cvt instruction.
The optional `scale_factor` operand is an i8 `ue8m0` scale.
"""
function convert_f16x2_to_f4x2(
    src::Value,
    scale_factor=nothing::Union{Nothing,Value};
    dst=nothing::Union{Nothing,IR.Type},
    relu=nothing,
    dstTy,
    rnd=nothing,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(scale_factor) && push!(operands, scale_factor)
    !isnothing(dst) && push!(op_ty_results, dst)
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.f16x2.to.f4x2",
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
`convert_f16x2_to_f6x2`

This Op converts each of the given F16 inputs in an f16x2 vector to the specified fp6 type. The result `dst` is 
represented either as an i16 type or as a vector of two i8 types.
If `dst` is returned as an i16 type, the converted values are packed such 
that the value converted from the first element of `a` is stored in the 
lower 8 bits of `dst` with 2 MSB bits padded with zeros and the value 
converted from the second element of `a` is stored in the upper 8 bits of 
`dst` with 2 MSB bits padded with zeros.
If `dst` is returned as a vector type, each converted value is stored as an 
i8 element in the vector with 2 MSB bits padded with zeros.
The `rnd` attribute specifies the rounding mode (`rn` or `rz`).
The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `pzo` attribute, when set, lowers to the
\'.pzo\' variant of the cvt instruction.
The optional `scale_factor` operand is an i8 `ue8m0` scale.
"""
function convert_f16x2_to_f6x2(
    src::Value,
    scale_factor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    relu=nothing,
    dstTy,
    rnd=nothing,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(scale_factor) && push!(operands, scale_factor)
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.f16x2.to.f6x2",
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
`convert_f16x2_to_f8x2`

This Op converts the given f16 inputs in an f16x2 vector to the specified 
f8 type.
The result `dst` is represented as an i16 type or as a vector
of two i8 types.
If `dst` is returned as an i16 type, the converted values from `a`
are packed such that the value converted from the first element of `a`
is stored in the upper 8 bits of `dst` and the value converted from the
second element of `a` is stored in the lower 8 bits of `dst`.
If `dst` is returned as a vector type, each converted value is stored as an 
i8 element in the vector.
The `rnd` attribute specifies the rounding mode. Conversions to
`f8E4M3FN` and `f8E5M2` support `rn` and `rz`. Conversions to
`f8E5M3FNU` also support `rp`, except when a scale factor is present.
The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `pzo` attribute, when set, lowers to the
\'.pzo\' variant of the cvt instruction. `relu` and `pzo` are not
supported for conversions to `f8E5M3FNU`.
The optional `scale_factor` operand is an i8 `ue8m0` scale.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f16x2_to_f8x2(
    a::Value,
    scale_factor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    sat=nothing,
    relu=nothing,
    dstTy,
    rnd=nothing,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[a,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(scale_factor) && push!(operands, scale_factor)
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.f16x2.to.f8x2",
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
`convert_f32x2_to_bf16x2`

Converts two F32 values to packed bf16x2 format with 
the specified rounding mode. The `src_hi` and `src_lo` parameters 
correspond to operands `a` and `b` in the PTX ISA, respectively.

The `random_bits` parameter is required for stochastic rounding and 
provides the [random bits](https://docs.nvidia.com/cuda/parallel-thread-execution/#cvt-rs-rbits-layout-bf16) to be used for the conversion.

The `relu` attribute clamps negative results to 0.

The `sat` attribute determines saturation behavior.

The `pzo` attribute, when set, lowers to the \'.pzo\' variant of the cvt
instruction. `pzo` is not supported with the RS rounding mode.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f32x2_to_bf16x2(
    src_hi::Value,
    src_lo::Value,
    random_bits=nothing::Union{Nothing,Value};
    dst::IR.Type,
    rnd=nothing,
    sat=nothing,
    relu=nothing,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src_hi, src_lo]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(random_bits) && push!(operands, random_bits)
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.f32x2.to.bf16x2",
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
`convert_f32x2_to_f4x2`

This Op converts each of the given float inputs to the specified fp4 type.
The result `dst` is returned as an i8 type where the converted values are 
packed such that the value converted from `a` is stored in the upper 4 bits 
of `dst` and the value converted from `b` is stored in the lower 4 bits of 
`dst`.
The `rnd` attribute specifies the rounding mode (`rn` or `rz`).
The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `pzo` attribute, when set, lowers to the
\'.pzo\' variant of the cvt instruction.
The optional `scale_factor` operand is an i8 `ue8m0` scale.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f32x2_to_f4x2(
    a::Value,
    b::Value,
    scale_factor=nothing::Union{Nothing,Value};
    dst=nothing::Union{Nothing,IR.Type},
    relu=nothing,
    dstTy,
    rnd=nothing,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[a, b]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(scale_factor) && push!(operands, scale_factor)
    !isnothing(dst) && push!(op_ty_results, dst)
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.f32x2.to.f4x2",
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
`convert_f32x2_to_f6x2`

This Op converts each of the given float inputs to the specified fp6 type.
The result `dst` is represented either as an i16 type or as a vector
of two i8 types.
If `dst` is returned as an i16 type, the converted values are packed such 
that the value converted from `a` is stored in the upper 8 bits of `dst` 
with 2 MSB bits padded with zeros and the value converted from `b` is 
stored in the lower 8 bits of `dst` with 2 MSB bits padded with zeros.
If `dst` is returned as a vector type, each converted value is stored as an 
i8 element in the vector.
The `rnd` attribute specifies the rounding mode (`rn` or `rz`).
The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `pzo` attribute, when set, lowers to the
\'.pzo\' variant of the cvt instruction.
The optional `scale_factor` operand is an i8 `ue8m0` scale.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f32x2_to_f6x2(
    a::Value,
    b::Value,
    scale_factor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    relu=nothing,
    dstTy,
    rnd=nothing,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[a, b]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(scale_factor) && push!(operands, scale_factor)
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.f32x2.to.f6x2",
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
`convert_f32x2_to_f8x2`

This Op converts each of the given float inputs to the specified fp8 type.
The result `dst` is represented as an i16 type or as a vector
of two i8 types.
If `dst` is returned as an i16 type, the converted values are packed such 
that the value converted from `a` is stored in the upper 8 bits of `dst` 
and the value converted from `b` is stored in the lower 8 bits of `dst`.
If `dst` is returned as a vector type, each converted value is stored as an 
i8 element in the vector.
The `rnd` and `sat` attributes specify the rounding and saturation modes respectively.
Conversions to `f8E4M3FN` and `f8E5M2` support `rn` and `rz` rounding.
The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `pzo` attribute, when set, lowers to the
\'.pzo\' variant of the cvt instruction. `pzo` is not supported for
conversions to `f8E8M0FNU` or `f8E5M3FNU`.
The optional `scale_factor` operand is an i8 `ue8m0` scale.
Scaled conversions to `f8E5M3FNU` support `rn` and `rz` only.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f32x2_to_f8x2(
    a::Value,
    b::Value,
    scale_factor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    rnd=nothing,
    sat=nothing,
    relu=nothing,
    dstTy,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[a, b]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(scale_factor) && push!(operands, scale_factor)
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.f32x2.to.f8x2",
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
`convert_f32x2_to_f16x2`

Converts two F32 values to packed f16x2 format with 
the specified rounding mode. The `src_hi` and `src_lo` parameters 
correspond to operands `a` and `b` in the PTX ISA, respectively.

The `random_bits` parameter is required for stochastic rounding and 
provides the [random bits](https://docs.nvidia.com/cuda/parallel-thread-execution/#cvt-rs-rbits-layout-f16) to be used for the conversion.

The `relu` attribute clamps negative results to 0.

The `sat` attribute determines saturation behavior.

The `pzo` attribute, when set, lowers to the \'.pzo\' variant of the cvt
instruction. `pzo` is not supported with the RS rounding mode.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f32x2_to_f16x2(
    src_hi::Value,
    src_lo::Value,
    random_bits=nothing::Union{Nothing,Value};
    dst::IR.Type,
    rnd=nothing,
    sat=nothing,
    relu=nothing,
    pzo=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src_hi, src_lo]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(random_bits) && push!(operands, random_bits)
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(pzo) && push!(attributes, NamedAttribute("pzo", pzo))

    return create_operation(
        "nvvm.convert.f32x2.to.f16x2",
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
`convert_f32x2_to_s2f6x2`

This Op converts each of the given f32 inputs to the
S2F6x2 type. The result `dst` can be either a packed i16 type or a vector
of two i8 types.
If `dst` is returned as an i16 type, the converted values are packed such 
that the value converted from `a` is stored in the upper 8 bits of `dst` 
and the value converted from `b` is stored in the lower 8 bits of `dst`.
If `dst` is returned as a vector type, each converted value is stored as an 
i8 element in the vector.
The `relu` attribute, when set, lowers to the \'.relu\' variant
of the cvt instruction.
The optional scaling-factors for each of the inputs are provided through 
the operand `scaleFactor` as a packed i16 type. Only `ue8m0` is supported 
as the type of the scale-factor currently.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f32x2_to_s2f6x2(
    a::Value,
    b::Value,
    scaleFactor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    relu=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[a, b]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(scaleFactor) && push!(operands, scaleFactor)
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f32x2.to.s2f6x2",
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
`convert_f32x4_to_f4x4`

Converts a vector<4xf32> to packed f4x4 format using 
stochastic rounding (.rs) mode with SATFINITE saturation. Randomness is 
provided by the `rbits` parameter. The `dstTy` attribute specifies the 
target floating-point format. The `relu` attribute clamps negative results to 0.

Note: These operations always use RS rounding mode and SATFINITE saturation mode.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f32x4_to_f4x4(
    src::Value,
    rbits::Value;
    dst=nothing::Union{Nothing,IR.Type},
    relu=nothing,
    dstTy,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src, rbits]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(dst) && push!(op_ty_results, dst)
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f32x4.to.f4x4",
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
`convert_f32x4_to_f6x4`

Converts a vector<4xf32> to packed f6x4 format using 
stochastic rounding (.rs) mode with SATFINITE saturation. Randomness is 
provided by the `rbits` parameter. The `dstTy` attribute specifies the 
target floating-point format. The `relu` attribute clamps negative results to 0.

Note: These operations always use RS rounding mode and SATFINITE saturation mode.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f32x4_to_f6x4(
    src::Value, rbits::Value; dst::IR.Type, relu=nothing, dstTy, location=Location()
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src, rbits]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f32x4.to.f6x4",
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
`convert_f32x4_to_f8x4`

Converts a vector<4xf32> to packed f8x4 format using 
stochastic rounding (.rs) mode with SATFINITE saturation. Randomness is 
provided by the `rbits` parameter. The `dstTy` attribute specifies the 
target floating-point format. The `relu` attribute clamps negative results to 0.

Note: These operations always use RS rounding mode and SATFINITE saturation mode.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_f32x4_to_f8x4(
    src::Value, rbits::Value; dst::IR.Type, relu=nothing, dstTy, location=Location()
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src, rbits]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstTy", dstTy),]
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.f32x4.to.f8x4",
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
`convert_float_to_tf32`

This Op converts the given f32 input to tf32.
The result `res` is represented as an i32 type.
The `relu` attribute, when set, lowers to the \'.relu\' variant of
the cvt instruction. The `rnd` and `sat` attributes specify the
the rounding and saturation modes respectively.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_float_to_tf32(
    src::Value;
    res=nothing::Union{Nothing,IR.Type},
    rnd=nothing,
    sat=nothing,
    relu=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.float.to.tf32",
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
`convert_s2f6x2_to_bf16x2`

This Op converts a pair of s2f6x2 inputs to bf16x2 type. The result `dst` 
is represented as a vector of two bf16 elements.

The `relu` attribute, when set, lowers to the \'.relu\' variant
of the cvt instruction.

The optional scaling-factors for each of the inputs are provided through 
the operand `scaleFactor` as a packed i16 type. Only `ue8m0` is supported 
as the type of the scale-factor currently.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
"""
function convert_s2f6x2_to_bf16x2(
    src::Value,
    scaleFactor=nothing::Union{Nothing,Value};
    dst::IR.Type,
    sat=nothing,
    relu=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[dst,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(scaleFactor) && push!(operands, scaleFactor)
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))

    return create_operation(
        "nvvm.convert.s2f6x2.to.bf16x2",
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
`cos`

Computes a fast approximation of the cosine of the input value (in
radians). The `ftz` attribute, when set, flushes subnormal inputs
and results to sign-preserving zero.
"""
function cos(
    src::Value; res=nothing::Union{Nothing,IR.Type}, ftz=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.cos",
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
`cp_async_bulk_commit_group`

This Op commits all prior initiated but uncommitted cp.async.bulk
instructions into a cp.async.bulk-group.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-commit-group)
"""
function cp_async_bulk_commit_group(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.cp.async.bulk.commit.group",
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
`cp_async_bulk_shared_cluster_global`

Initiates an asynchronous copy operation from global memory to shared
memory or shared_cluster memory.

The `multicastMask` operand is optional and can be used only when the
destination is shared::cluster memory. When it is present, this Op copies
data from global memory to shared memory of multiple CTAs in the cluster.
Operand `multicastMask` specifies the destination CTAs in the cluster such
that each bit position in the 16-bit or 32-bit `multicastMask` operand
corresponds to the `nvvm.read.ptx.sreg.ctaid` of the destination CTA.

The `l2CacheHint` operand is optional, and it is used to specify cache
eviction policy that may be used during the memory access.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk)
"""
function cp_async_bulk_shared_cluster_global(
    dstMem::Value,
    srcMem::Value,
    mbar::Value,
    size::Value,
    multicastMask=nothing::Union{Nothing,Value};
    l2CacheHint=nothing::Union{Nothing,Value},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dstMem, srcMem, mbar, size]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(multicastMask) && push!(operands, multicastMask)
    !isnothing(l2CacheHint) && push!(operands, l2CacheHint)
    push!(
        attributes,
        operandsegmentsizes([
            1, 1, 1, 1, Int(!isnothing(multicastMask)), Int(!isnothing(l2CacheHint))
        ]),
    )

    return create_operation(
        "nvvm.cp.async.bulk.shared.cluster.global",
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
`cp_async_bulk_prefetch`

Initiates an asynchronous prefetch of data from the location
specified by `srcMem` to the L2 cache.

The `l2CacheHint` operand is optional, and it is used to specify cache
eviction policy that may be used during the memory access.

# Example
```mlir
  nvvm.cp.async.bulk.prefetch %src, %size : !llvm.ptr<1>

  // with l2_cache_hint
  nvvm.cp.async.bulk.prefetch %src, %size l2_cache_hint = %ch : !llvm.ptr<1>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-prefetch)
"""
function cp_async_bulk_prefetch(
    srcMem::Value,
    size::Value,
    l2CacheHint=nothing::Union{Nothing,Value};
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[srcMem, size]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(l2CacheHint) && push!(operands, l2CacheHint)

    return create_operation(
        "nvvm.cp.async.bulk.prefetch",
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
`cp_async_bulk_global_shared_cta`

Initiates an asynchronous copy operation from Shared CTA memory to
global memory. The 32-bit operand `size` specifies the amount of
memory to be copied, in terms of number of bytes. `size` must be a
multiple of 16. The `l2CacheHint` operand is optional, and it is used
to specify cache eviction policy that may be used during the memory
access. The `byteMask` operand is optional. The i-th bit in the 16-bit
wide `byteMask` specifies whether the i-th byte of each 16-byte wide
chunk of source data is copied to the destination. If the bit is set,
the byte is copied.

# Example
```mlir
  nvvm.cp.async.bulk.global.shared.cta %dst, %src, %size
      : !llvm.ptr<1>, !llvm.ptr<3>

  // with l2_cache_hint
  nvvm.cp.async.bulk.global.shared.cta %dst, %src, %size l2_cache_hint = %ch
      : !llvm.ptr<1>, !llvm.ptr<3>

  // with byte_mask
  nvvm.cp.async.bulk.global.shared.cta %dst, %src, %size byte_mask = %mask
      : !llvm.ptr<1>, !llvm.ptr<3>

  // with both l2_cache_hint and byte_mask
  nvvm.cp.async.bulk.global.shared.cta %dst, %src, %size l2_cache_hint = %ch byte_mask = %mask
      : !llvm.ptr<1>, !llvm.ptr<3>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk)
"""
function cp_async_bulk_global_shared_cta(
    dstMem::Value,
    srcMem::Value,
    size::Value,
    l2CacheHint=nothing::Union{Nothing,Value};
    byteMask=nothing::Union{Nothing,Value},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dstMem, srcMem, size]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(l2CacheHint) && push!(operands, l2CacheHint)
    !isnothing(byteMask) && push!(operands, byteMask)
    push!(
        attributes,
        operandsegmentsizes([
            1, 1, 1, Int(!isnothing(l2CacheHint)), Int(!isnothing(byteMask))
        ]),
    )

    return create_operation(
        "nvvm.cp.async.bulk.global.shared.cta",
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
`cp_async_bulk_shared_cluster_shared_cta`

Initiates an asynchronous copy operation from Shared CTA memory to Shared
cluster memory.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk)
"""
function cp_async_bulk_shared_cluster_shared_cta(
    dstMem::Value, srcMem::Value, mbar::Value, size::Value; location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[dstMem, srcMem, mbar, size]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.cp.async.bulk.shared.cluster.shared.cta",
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
`cp_async_bulk_tensor_shared_cluster_global`

Initiates an asynchronous copy operation on the tensor data from global 
memory to shared::cluster (or) shared::cta memory. This Op supports all
the load modes specified in `TMALoadMode`.

The `multicastMask` operand is optional. When it is present, the Op copies
data from global memory to shared memory of multiple CTAs in the cluster.
Operand `multicastMask` specifies the destination CTAs in the cluster such 
that each bit position in the 16-bit or 32-bit `multicastMask` operand
corresponds to the `nvvm.read.ptx.sreg.ctaid` of the destination CTA.

The `l2CacheHint` operand is optional, and it is used to specify cache 
eviction policy that may be used during the memory access.

When the `isCTAOnly` attribute is set to true, the destination is
shared::cta only. Hence, `multicastMask` and `CTAGroup` are not applicable
when `isCTAOnly` is true.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor)
"""
function cp_async_bulk_tensor_shared_cluster_global(
    dstMem::Value,
    tmaDescriptor::Value,
    coordinates::Vector{Value},
    mbar::Value,
    im2colOffsets::Vector{Value},
    multicastMask=nothing::Union{Nothing,Value};
    l2CacheHint=nothing::Union{Nothing,Value},
    predicate=nothing::Union{Nothing,Value},
    mode=nothing,
    isCTAOnly=nothing,
    group=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dstMem, tmaDescriptor, coordinates..., mbar, im2colOffsets...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(multicastMask) && push!(operands, multicastMask)
    !isnothing(l2CacheHint) && push!(operands, l2CacheHint)
    !isnothing(predicate) && push!(operands, predicate)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            length(coordinates),
            1,
            length(im2colOffsets),
            Int(!isnothing(multicastMask)),
            Int(!isnothing(l2CacheHint)),
            Int(!isnothing(predicate)),
        ]),
    )
    !isnothing(mode) && push!(attributes, NamedAttribute("mode", mode))
    !isnothing(isCTAOnly) && push!(attributes, NamedAttribute("isCTAOnly", isCTAOnly))
    !isnothing(group) && push!(attributes, NamedAttribute("group", group))

    return create_operation(
        "nvvm.cp.async.bulk.tensor.shared.cluster.global",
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
`cp_async_bulk_tensor_prefetch`

Initiates an asynchronous prefetch operation on the tensor data from global
memory to L2 cache. This Op supports all the load modes specified in
`TMALoadMode`.

The `l2CacheHint` operand is optional, and it is used to specify cache
eviction policy that may be used during the memory access.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-prefetch-tensor)
"""
function cp_async_bulk_tensor_prefetch(
    tmaDescriptor::Value,
    coordinates::Vector{Value},
    im2colOffsets::Vector{Value},
    l2CacheHint=nothing::Union{Nothing,Value};
    mode=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[tmaDescriptor, coordinates..., im2colOffsets...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(l2CacheHint) && push!(operands, l2CacheHint)
    push!(
        attributes,
        operandsegmentsizes([
            1, length(coordinates), length(im2colOffsets), Int(!isnothing(l2CacheHint))
        ]),
    )
    !isnothing(mode) && push!(attributes, NamedAttribute("mode", mode))

    return create_operation(
        "nvvm.cp.async.bulk.tensor.prefetch",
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
`cp_async_bulk_tensor_reduce`

Initiates an asynchronous reduction operation of tensor data in
global memory with tensor data in shared memory.

The `mode` attribute indicates whether the copy mode is tile or im2col.
The `redOp` attribute specifies the reduction operations applied.
The supported reduction operations are:
{add, min, max, inc, dec, and, or, xor}

The `l2CacheHint` operand is optional, and it is used to specify cache
eviction policy that may be used during the memory access.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-reduce-async-bulk-tensor)
"""
function cp_async_bulk_tensor_reduce(
    tmaDescriptor::Value,
    srcMem::Value,
    coordinates::Vector{Value},
    l2CacheHint=nothing::Union{Nothing,Value};
    redKind,
    mode=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[tmaDescriptor, srcMem, coordinates...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("redKind", redKind),]
    !isnothing(l2CacheHint) && push!(operands, l2CacheHint)
    push!(
        attributes,
        operandsegmentsizes([1, 1, length(coordinates), Int(!isnothing(l2CacheHint))]),
    )
    !isnothing(mode) && push!(attributes, NamedAttribute("mode", mode))

    return create_operation(
        "nvvm.cp.async.bulk.tensor.reduce",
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
`cp_async_bulk_tensor_reduce_override`

Initiates an asynchronous reduction of tensor data in global memory with the tensor
data in shared::cta memory, while overriding specific fields of the opaque tensor-map
object with explicit operands. It corresponds to the
`cp.reduce.async.bulk.tensor.[1-5]d.global.shared::cta.*` PTX instructions qualified
with `.override::*`.

The `mode` attribute selects the store mode and `redKind` selects the reduction
operation (`ADD`, `MIN`, `MAX`, `INC`, `DEC`, `AND`, `OR`, `XOR`) that combines the
source data in shared memory with the destination data in global memory. The override
variant is similar to the `cp.async.bulk.tensor.global.shared.cta.override` op described above.

The optional `l2CacheHint` specifies a cache-eviction policy for the access.

Examples:

// override.addr (TILE, 1D) with ADD reduction
```mlir
nvvm.cp.async.bulk.tensor.reduce.override %tma_desc, %src, %override_addr, box[%d0], reduction = add : !llvm.ptr, !llvm.ptr<3>, !llvm.ptr<1>
```

// override.addr (IM2COL, 3D) with L2 cache hint and MIN reduction
```mlir
nvvm.cp.async.bulk.tensor.reduce.override %tma_desc, %src, %override_addr, box[%d0, %d1, %d2]
  l2_cache_hint = %ch, reduction = min mode = im2col : !llvm.ptr, !llvm.ptr<3>, !llvm.ptr<1>
```

// override.addr.dim (TILE, 1D)
```mlir
nvvm.cp.async.bulk.tensor.reduce.override %tma_desc, %src, %override_addr,
  box[%d0] tensor_size[%ts0], reduction = add : !llvm.ptr, !llvm.ptr<3>, !llvm.ptr<1>
```

// override.addr.dim.stride (TILE, 2D)
```mlir
nvvm.cp.async.bulk.tensor.reduce.override %tma_desc, %src, %override_addr,
  box[%d0, %d1] tensor_size[%ts0, %ts1] lower_stride[%lstrd0] upper_stride[%ustrd], reduction = and : !llvm.ptr, !llvm.ptr<3>, !llvm.ptr<1>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-reduce-async-bulk-tensor)
"""
function cp_async_bulk_tensor_reduce_override(
    tmaDescriptor::Value,
    srcMem::Value,
    overrideAddr::Value,
    coordinates::Vector{Value},
    tensorSize::Vector{Value},
    lowerStride::Vector{Value},
    upperStride=nothing::Union{Nothing,Value};
    l2CacheHint=nothing::Union{Nothing,Value},
    redKind,
    mode=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        tmaDescriptor, srcMem, overrideAddr, coordinates..., tensorSize..., lowerStride...
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("redKind", redKind),]
    !isnothing(upperStride) && push!(operands, upperStride)
    !isnothing(l2CacheHint) && push!(operands, l2CacheHint)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            1,
            length(coordinates),
            length(tensorSize),
            length(lowerStride),
            Int(!isnothing(upperStride)),
            Int(!isnothing(l2CacheHint)),
        ]),
    )
    !isnothing(mode) && push!(attributes, NamedAttribute("mode", mode))

    return create_operation(
        "nvvm.cp.async.bulk.tensor.reduce.override",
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
`cp_async_bulk_tensor_global_shared_cta`

Initiates an asynchronous copy of the tensor data from shared::cta
memory to global memory. This Op supports all the store modes specified in
`TMAStoreMode`.

The `l2CacheHint` operand is optional, and it is used to specify cache
eviction policy that may be used during the memory access.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-bulk-tensor)
"""
function cp_async_bulk_tensor_global_shared_cta(
    tmaDescriptor::Value,
    srcMem::Value,
    coordinates::Vector{Value},
    l2CacheHint=nothing::Union{Nothing,Value};
    predicate=nothing::Union{Nothing,Value},
    mode=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[tmaDescriptor, srcMem, coordinates...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(l2CacheHint) && push!(operands, l2CacheHint)
    !isnothing(predicate) && push!(operands, predicate)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            length(coordinates),
            Int(!isnothing(l2CacheHint)),
            Int(!isnothing(predicate)),
        ]),
    )
    !isnothing(mode) && push!(attributes, NamedAttribute("mode", mode))

    return create_operation(
        "nvvm.cp.async.bulk.tensor.global.shared.cta",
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
`cp_async_bulk_tensor_global_shared_cta_override`

Initiates an asynchronous copy of tensor data from shared::cta memory to global
memory while overriding specific fields of the opaque tensor-map object with
explicit operands. It corresponds to the `cp.async.bulk.tensor.[1-5]d.*` PTX
instructions qualified with `.override::*`.

The `mode` attribute selects the store mode. The override variant is selected by
which optional operands are provided:

- `override.addr` (`.override::global_address`): only `overrideAddr` is given; the
  global base address from the tensor-map is replaced. Supported in `TILE` (1D–5D),
  `IM2COL`/`IM2COL_W` (3D–5D), and `TILE_SCATTER4` (2D, requires 5 coordinates).
- `override.addr.dim` (1D, `TILE` only): `overrideAddr` plus `tensorSize` (one
  element); also overrides the tensor global dimension.
- `override.addr.dim.stride` (2D–5D, `TILE` only): `overrideAddr` plus `tensorSize`,
  `lowerStride`, and `upperStride`; also overrides the global dimensions and strides.
  The effective global stride is
  `global_stride[i] = ((%stride{i} + (%upper_stride{i} << 32)) << 4)`.

`overrideAddr` must be 16B aligned (a runtime error is raised otherwise) and the
memory range `[%override_addr, %override_addr + 128 KiB)` must be allocated and
accessible during execution. When overriding dimensions/strides, the base-address
override is mandatory and the tensor start coordinates must be zero; otherwise the
behavior is undefined.

The optional `l2CacheHint` specifies a cache-eviction policy for the access.

Examples:

// override.addr (TILE, 1D)
```mlir
nvvm.cp.async.bulk.tensor.global.shared.cta.override %tma_desc, %src, %override_addr, box[%d0] : !llvm.ptr, !llvm.ptr<3>, !llvm.ptr<1>
```

// override.addr (IM2COL, 3D) with L2 cache hint
```mlir
nvvm.cp.async.bulk.tensor.global.shared.cta.override %tma_desc, %src, %override_addr, box[%d0, %d1, %d2]
  l2_cache_hint = %ch mode = im2col : !llvm.ptr, !llvm.ptr<3>, !llvm.ptr<1>
```

// override.addr (TILE_SCATTER4, 2D) — 5 coordinates: x0, y0, y1, y2, y3
```mlir
nvvm.cp.async.bulk.tensor.global.shared.cta.override %tma_desc, %src, %override_addr, box[%x0, %y0, %y1, %y2, %y3]
  mode = tile_scatter4 : !llvm.ptr, !llvm.ptr<3>, !llvm.ptr<1>
```

// override.addr.dim (TILE, 1D)
```mlir
nvvm.cp.async.bulk.tensor.global.shared.cta.override %tma_desc, %src, %override_addr,
  box[%d0] tensor_size[%ts0] : !llvm.ptr, !llvm.ptr<3>, !llvm.ptr<1>
```

// override.addr.dim.stride (TILE, 2D)
```mlir
nvvm.cp.async.bulk.tensor.global.shared.cta.override %tma_desc, %src, %override_addr,
  box[%d0, %d1] tensor_size[%ts0, %ts1] lower_stride[%lstrd0] upper_stride[%ustrd] : !llvm.ptr, !llvm.ptr<3>, !llvm.ptr<1>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor)
"""
function cp_async_bulk_tensor_global_shared_cta_override(
    tmaDescriptor::Value,
    srcMem::Value,
    overrideAddr::Value,
    coordinates::Vector{Value},
    tensorSize::Vector{Value},
    lowerStride::Vector{Value},
    upperStride=nothing::Union{Nothing,Value};
    l2CacheHint=nothing::Union{Nothing,Value},
    mode=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        tmaDescriptor, srcMem, overrideAddr, coordinates..., tensorSize..., lowerStride...
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(upperStride) && push!(operands, upperStride)
    !isnothing(l2CacheHint) && push!(operands, l2CacheHint)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            1,
            length(coordinates),
            length(tensorSize),
            length(lowerStride),
            Int(!isnothing(upperStride)),
            Int(!isnothing(l2CacheHint)),
        ]),
    )
    !isnothing(mode) && push!(attributes, NamedAttribute("mode", mode))

    return create_operation(
        "nvvm.cp.async.bulk.tensor.global.shared.cta.override",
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
`cp_async_bulk_wait_group`

Op waits for completion of the most recent bulk async-groups.

The `\$group` operand tells waiting has to be done until for \$group or fewer
of the most recent bulk async-groups. If `\$group` is 0, the op wait until 
all the most recent bulk async-groups have completed.

The `\$read` indicates that the waiting has to be done until all the bulk 
async operations in the specified bulk async-group have completed reading 
from their source locations.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-wait-group)
"""
function cp_async_bulk_wait_group(; group, read=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("group", group),]
    !isnothing(read) && push!(attributes, NamedAttribute("read", read))

    return create_operation(
        "nvvm.cp.async.bulk.wait_group",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function cp_async_commit_group(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.cp.async.commit.group",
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
`cp_async_mbarrier_arrive`

The `cp.async.mbarrier.arrive` Op makes the *mbarrier object* track
all prior cp.async operations initiated by the executing thread.
The `addr` operand specifies the address of the *mbarrier object*
in generic or shared::cta address space. When it is generic, the
underlying memory should fall within the shared::cta space;
otherwise the behavior is undefined. The `noinc` attr impacts
how the mbarrier\'s state is updated.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-cp-async-mbarrier-arrive)
"""
function cp_async_mbarrier_arrive(addr::Value; noinc=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(noinc) && push!(attributes, NamedAttribute("noinc", noinc))

    return create_operation(
        "nvvm.cp.async.mbarrier.arrive",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function cp_async_shared_global(
    dst::Value,
    src::Value,
    cpSize=nothing::Union{Nothing,Value};
    size,
    modifier,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dst, src]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("size", size), NamedAttribute("modifier", modifier)
    ]
    !isnothing(cpSize) && push!(operands, cpSize)

    return create_operation(
        "nvvm.cp.async.shared.global",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function cp_async_wait_group(; n, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("n", n),]

    return create_operation(
        "nvvm.cp.async.wait.group",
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
`divf`

Divides lhs by rhs, stores result in res (`res = lhs / rhs`).

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-div)
"""
function divf(
    lhs::Value,
    rhs::Value;
    res=nothing::Union{Nothing,IR.Type},
    rnd=nothing,
    ftz=nothing,
    approx=nothing,
    full=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))
    !isnothing(approx) && push!(attributes, NamedAttribute("approx", approx))
    !isnothing(full) && push!(attributes, NamedAttribute("full", full))

    return create_operation(
        "nvvm.divf",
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
`dot_accumulate_2way`

Performs a two-way 16-bit to 8-bit dot-product which is accumulated in a 
32-bit result.
Operand `a` is a vector of two 16-bit elements and operand `b` a vector 
of four 8-bit elements between which the dot product is computed.

The `a_type` and `b_type` attributes specify the type of the elements in `a`
and `b` respectively.
If `a_type` or `b_type` is `s`, then the elements in the corresponding 
vector are sign-extended to 32-bit before the dot product is computed.
If `a_type` or `b_type` is `u`, then the elements in the corresponding 
vector are zero-extended to 32-bit instead.

The `b_hi` boolean attribute specifies which two bytes of `b` are used for 
the dot product. If `b_hi` is true, then the dot product is computed 
between  `a` and elements at indices 2 and 3 of `b`. If `b_hi` is false, 
then the dot product is computed between `a` and elements at indices 0 and 
1 of `b`.

Operand `c` is a 32-bit integer to which the result is accumulated. It is
treated as holding a signed integer if any of `a_type` or `b_type` is 
signed.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#integer-arithmetic-instructions-dp2a)
"""
function dot_accumulate_2way(
    a::Value,
    b::Value,
    c::Value;
    res=nothing::Union{Nothing,IR.Type},
    a_type,
    b_type,
    b_hi,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("a_type", a_type),
        NamedAttribute("b_type", b_type),
        NamedAttribute("b_hi", b_hi),
    ]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.dot.accumulate.2way",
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
`dot_accumulate_4way`

Performs a four-way byte dot-product which is accumulated in a 32-bit
result.
Operand `a` and `b` are vectors of 4 bytes between which the dot product is 
computed.

The `a_type` and `b_type` attributes specify the type of the elements in `a`
and `b` respectively.
If `a_type` or `b_type` is `signed`, then the elements in the corresponding 
vector are sign-extended to 32-bit before the dot product is computed.
If `a_type` or `b_type` is `unsigned`, then the elements in the 
corresponding vector are zero-extended to 32-bit instead.

Operand `c` is a 32-bit integer to which the result is accumulated. It is
treated as holding a signed integer if any of `a_type` or `b_type` is `s8`.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#integer-arithmetic-instructions-dp4a)
"""
function dot_accumulate_4way(
    a::Value,
    b::Value,
    c::Value;
    res=nothing::Union{Nothing,IR.Type},
    a_type,
    b_type,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("a_type", a_type), NamedAttribute("b_type", b_type)
    ]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.dot.accumulate.4way",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_dynamic_smem_size(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.dynamic.smem.size",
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
`elect_sync`

The `elect.sync` instruction elects one predicated active leader
thread from among a set of threads specified in the `membermask`.
When the `membermask` is not provided explicitly, a default value
of `0xFFFFFFFF` is used. The predicate result is set to `True` for
the leader thread, and `False` for all other threads.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-elect-sync)
"""
function elect_sync(
    membermask=nothing::Union{Nothing,Value};
    pred=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(membermask) && push!(operands, membermask)
    !isnothing(pred) && push!(op_ty_results, pred)

    return create_operation(
        "nvvm.elect.sync",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg0(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg0",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg1(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg1",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg2(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg2",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg3(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg3",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg4(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg5(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg5",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg6(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg7(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg7",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg8(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg9(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg9",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg10(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg10",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg11(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg11",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg12(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg12",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg13(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg13",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg14(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg14",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg15(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg15",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg16(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg17(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg17",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg18(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg18",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg19(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg19",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg20(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg20",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg21(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg21",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg22(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg22",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg23(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg23",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg24(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg24",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg25(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg25",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg26(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg26",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg27(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg27",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg28(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg28",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg29(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg29",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg30(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg30",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_envreg31(; res=nothing::Union{Nothing,IR.Type}, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.envreg31",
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
`ex2`

Computes a fast approximation of 2 raised to the power of the input value.
Supports f32, vector<1xf32>, and packed f16x2 and bf16x2 values. The `ftz`
attribute is optional for f32 and vector<1xf32>, unavailable for f16x2,
and required for bf16x2.
"""
function ex2(
    src::Value; res=nothing::Union{Nothing,IR.Type}, ftz=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.ex2",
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
`exit`

Ends execution of a thread.
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#control-flow-instructions-exit)
"""
function exit(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.exit",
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
`fence_mbarrier_init`

Fence operation that applies on the prior nvvm.mbarrier.init

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar)
"""
function fence_mbarrier_init(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.fence.mbarrier.init",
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
`fence_proxy_acquire`

`fence.proxy.acquire` is a uni-directional fence used to establish ordering
between a prior memory access performed via the generic proxy and a
subsequent memory access performed via the tensormap proxy

The address operand `addr` and the operand `size` together specify the
memory range `[addr, addr+size)` on which the ordering guarantees on the
memory accesses across the proxies is to be provided. The only supported
value for the `size` operand is 128 and must be an immediate. Generic Addressing
is used unconditionally, and the address specified by the operand `addr` must
fall within the `.global` state space. Otherwise, the behavior is undefined

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar)
"""
function fence_proxy_acquire(
    addr::Value, size::Value; scope, fromProxy=nothing, toProxy=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[addr, size]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scope", scope),]
    !isnothing(fromProxy) && push!(attributes, NamedAttribute("fromProxy", fromProxy))
    !isnothing(toProxy) && push!(attributes, NamedAttribute("toProxy", toProxy))

    return create_operation(
        "nvvm.fence.proxy.acquire",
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
`fence_proxy`

Fence operation with proxy to establish an ordering between memory accesses
that may happen through different proxies.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar)
"""
function fence_proxy(; kind, space=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]
    !isnothing(space) && push!(attributes, NamedAttribute("space", space))

    return create_operation(
        "nvvm.fence.proxy",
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
`fence_proxy_release`

`fence.proxy.release` is a uni-directional fence used to establish ordering
between a prior memory access performed via the generic proxy and a
subsequent memory access performed via the tensormap proxy. `fence.proxy.release`
operation can form a release sequence that synchronizes with an acquire
sequence that contains the fence.proxy.acquire proxy fence operation

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar)
"""
function fence_proxy_release(;
    scope, fromProxy=nothing, toProxy=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scope", scope),]
    !isnothing(fromProxy) && push!(attributes, NamedAttribute("fromProxy", fromProxy))
    !isnothing(toProxy) && push!(attributes, NamedAttribute("toProxy", toProxy))

    return create_operation(
        "nvvm.fence.proxy.release",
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
`fence_proxy_sync_restrict`

The `nvvm.fence.proxy.sync_restrict` Op used to establish
ordering between a prior memory access performed between proxies. Currently,
the ordering is only supported between async and generic proxies. `sync_restrict`
restricts `acquire` memory semantics to `shared_cluster` and `release` memory
semantics to `shared_cta` with cluster scope.
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar)
"""
function fence_proxy_sync_restrict(;
    order, fromProxy=nothing, toProxy=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("order", order),]
    !isnothing(fromProxy) && push!(attributes, NamedAttribute("fromProxy", fromProxy))
    !isnothing(toProxy) && push!(attributes, NamedAttribute("toProxy", toProxy))

    return create_operation(
        "nvvm.fence.proxy.sync_restrict",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function fence_sc_cluster(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.fence.sc.cluster",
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
`fence_sync_restrict`

The `nvvm.fence.sync_restrict` Op restricts the class of memory
operations for which the fence instruction provides the memory ordering guarantees.
`sync_restrict` restricts `acquire` memory semantics to `shared_cluster` and
`release` memory semantics to `shared_cta` with cluster scope.
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar)
"""
function fence_sync_restrict(; order, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("order", order),]

    return create_operation(
        "nvvm.fence.sync_restrict",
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
`fma`

The `nvvm.fma` operation performs floating point fused multiply-add of 
three operands of the same type.

The rounding mode is specified by the `rnd` attribute, saturation mode by 
the `sat` attribute, flush-to-zero by the `ftz` attribute, and ReLU by the 
`relu` attribute.

Out-of-bounds (OOB) behavior is controlled by the `oob` attribute. `oob` 
clamps the result to 0 if either of the operands is `OOB NaN` (see [Tensors](https://docs.nvidia.com/cuda/parallel-thread-execution/#tensors)).

For more information, see PTX ISA:
- [floating point fused multiply-add](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-fma)
- [half-precision floating point fused multiply-add](https://docs.nvidia.com/cuda/parallel-thread-execution/#half-precision-floating-point-instructions-fma)
"""
function fma(
    a::Value,
    b::Value,
    c::Value;
    res=nothing::Union{Nothing,IR.Type},
    rnd,
    sat=nothing,
    ftz=nothing,
    relu=nothing,
    oob=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("rnd", rnd),]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))
    !isnothing(relu) && push!(attributes, NamedAttribute("relu", relu))
    !isnothing(oob) && push!(attributes, NamedAttribute("oob", oob))

    return create_operation(
        "nvvm.fma",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_globaltimer_lo(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.globaltimer.lo",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_globaltimer(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.globaltimer",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_nctaid_x(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.nctaid.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_nctaid_y(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.nctaid.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_nctaid_z(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.nctaid.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_gridid(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.gridid",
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
`griddepcontrol`

If the \$kind attribute is set to `wait`, it causes the 
executing thread to wait until all prerequisite grids in flight 
have completed and all the memory operations from the prerequisite grids 
are performed and made visible to the current grid.

When the \$kind is launch_dependents, it signals that specific dependents 
the runtime system designated to react to this instruction can be scheduled 
as soon as all other CTAs in the grid issue the same instruction or have 
completed.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-griddepcontrol)
"""
function griddepcontrol(; kind, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]

    return create_operation(
        "nvvm.griddepcontrol",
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
`inline_ptx`
This op allows using PTX directly within the NVVM 
    dialect, while greatly simplifying llvm.inline_asm generation. It 
    automatically handles register size selection and sets the correct 
    read/write access for each operand. The operation leverages the 
    `BasicPtxBuilderInterface` to abstract away low-level details of 
    PTX assembly formatting.

    The `predicate` attribute is used to specify a predicate for the
    PTX instruction.

    The `memory_clobber` attribute appends a \"~{memory}\" clobber to the
    constraints of the generated inline assembly. Set it when the PTX reads
    or writes memory beyond its listed operands (e.g. stores, atomics, or
    instructions with acquire/release semantics such as mbarrier), so that
    LLVM does not reorder memory accesses across the inline assembly.

    Example 1: Read-only Parameters
    ```mlir
    nvvm.inline_ptx \"mbarrier.init.b64 [\$0], \$1;\" ro(%barrier_gen, %count : !llvm.ptr, i32) memory_clobber = true

    // Lowers to:
    llvm.inline_asm has_side_effects asm_dialect = att
      \"mbarrier.init.b64 [\$0], \$1;\", \"l,r,~{memory}\" %arg0, %arg2 : (!llvm.ptr, i32) -> ()
    ```

    Example 2: Read-only and Write-only Parameters
    ```mlir
    %0 = nvvm.inline_ptx \"ex2.approx.ftz.f32 \$0, \$1;\" (%input) : f32 -> f32

    // Lowers to:
    %0 = llvm.inline_asm has_side_effects asm_dialect = att 
      \"ex2.approx.ftz.f32 \$0, \$1;\", \"=f,f\" %arg0 : (f32) -> f32
    ```

    Example 3: Predicate Usage
    ```mlir
    nvvm.inline_ptx \"mbarrier.init.b64 [\$0], \$1;\" (%barrier_gen, %count), 
      predicate = %pred : !llvm.ptr, i32, i1

    // Lowers to:
    llvm.inline_asm has_side_effects asm_dialect = att 
      \"@\$2 mbarrier.init.b64 [\$0], \$1;\", \"l,r,b\" %arg0, %arg2, %arg3 
      : (!llvm.ptr, i32, i1) -> ()
    ```
"""
function inline_ptx(
    readOnlyArgs::Vector{Value},
    readWriteArgs::Vector{Value},
    predicate=nothing::Union{Nothing,Value};
    writeOnlyArgs::Vector{IR.Type},
    ptxCode,
    memoryClobber=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[writeOnlyArgs...,]
    operands = Value[readOnlyArgs..., readWriteArgs...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("ptxCode", ptxCode),]
    !isnothing(predicate) && push!(operands, predicate)
    push!(
        attributes,
        operandsegmentsizes([
            length(readOnlyArgs), length(readWriteArgs), Int(!isnothing(predicate))
        ]),
    )
    !isnothing(memoryClobber) &&
        push!(attributes, NamedAttribute("memoryClobber", memoryClobber))

    return create_operation(
        "nvvm.inline_ptx",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function read_ptx_sreg_laneid(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.laneid",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_lanemask_eq(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.lanemask.eq",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_lanemask_ge(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.lanemask.ge",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_lanemask_gt(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.lanemask.gt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_lanemask_le(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.lanemask.le",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_lanemask_lt(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.lanemask.lt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function ldmatrix(
    ptr::Value;
    res=nothing::Union{Nothing,IR.Type},
    num,
    layout,
    shape,
    eltType,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("num", num),
        NamedAttribute("layout", layout),
        NamedAttribute("shape", shape),
        NamedAttribute("eltType", eltType),
    ]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.ldmatrix",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_locality_domain_id(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.locality.domain.id",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_locality_domain_supplemental_sm(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.locality.domain.supplemental.sm",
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
`log2`

Computes a fast approximation of the base-2 logarithm of the input
value. The `ftz` attribute, when set, flushes subnormal inputs and
results to sign-preserving zero.
"""
function log2(
    src::Value; res=nothing::Union{Nothing,IR.Type}, ftz=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.log2",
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
`mbarrier_arrive_drop_expect_tx`

The `nvvm.mbarrier.arrive_drop.expect_tx` operation is similar to the
`nvvm.mbarrier.arrive.expect_tx` operation except that it performs an
`arrive_drop` operation instead of only an `arrive` operation.

When `multicastMask` is present, the operation updates the barrier at the
same shared-memory offset in each CTA selected by the 32-bit mask. The
`addr` must be in shared::cluster space. Both CTA and cluster scopes are
supported. Omitting the mask preserves the non-multicast behavior.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive-drop)
"""
function mbarrier_arrive_drop_expect_tx(
    addr::Value,
    txcount::Value,
    multicastMask=nothing::Union{Nothing,Value};
    res=nothing::Union{Nothing,IR.Type},
    scope=nothing,
    relaxed=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr, txcount]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(multicastMask) && push!(operands, multicastMask)
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(scope) && push!(attributes, NamedAttribute("scope", scope))
    !isnothing(relaxed) && push!(attributes, NamedAttribute("relaxed", relaxed))

    return create_operation(
        "nvvm.mbarrier.arrive_drop.expect_tx",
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
`mbarrier_arrive_drop_nocomplete`

The `nvvm.mbarrier.arrive_drop.nocomplete` operation decrements the expected
arrival count of the *mbarrier object* by the amount `count` and then performs
an arrive-on operation on the *mbarrier object* with the guarantee that it
will not cause the barrier to complete its current phase.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive-drop)
"""
function mbarrier_arrive_drop_nocomplete(
    addr::Value, count::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[addr, count]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.mbarrier.arrive_drop.nocomplete",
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
`mbarrier_arrive_drop`

The `nvvm.mbarrier.arrive_drop` operation decrements the expected arrival
count of the *mbarrier object* by `count` and then performs an arrive-on
operation. When `count` is not specified, it defaults to 1. The decrement
of the expected arrival count applies to all the subsequent phases of the
*mbarrier object*. The remaining semantics are identical to those of the
`nvvm.mbarrier.arrive` operation.

When `multicastMask` is present, the operation updates the barrier at the
same shared-memory offset in each CTA selected by the 32-bit mask. The
`addr` must be in shared::cluster space. Both CTA and cluster scopes are
supported. Omitting the mask preserves the non-multicast behavior.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive-drop)
"""
function mbarrier_arrive_drop(
    addr::Value,
    count=nothing::Union{Nothing,Value};
    multicastMask=nothing::Union{Nothing,Value},
    res=nothing::Union{Nothing,IR.Type},
    scope=nothing,
    relaxed=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(count) && push!(operands, count)
    !isnothing(multicastMask) && push!(operands, multicastMask)
    push!(
        attributes,
        operandsegmentsizes([1, Int(!isnothing(count)), Int(!isnothing(multicastMask))]),
    )
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(scope) && push!(attributes, NamedAttribute("scope", scope))
    !isnothing(relaxed) && push!(attributes, NamedAttribute("relaxed", relaxed))

    return create_operation(
        "nvvm.mbarrier.arrive_drop",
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
`mbarrier_arrive_expect_tx`

The `nvvm.mbarrier.arrive.expect_tx` operation performs an expect-tx operation 
followed by an arrive-on operation on the *mbarrier object*. Uses the default 
`.release.cta` semantics. This release pattern establishes memory ordering for 
operations occurring in program order before this arrive instruction by making 
operations from the current thread visible to subsequent operations in other 
threads within the CTA. When other threads perform corresponding acquire operations 
(like \'mbarrier.test.wait\'), they synchronize with this release pattern.

This operation first performs an expect-tx operation with the specified transaction
count, then performs an arrive-on operation with an implicit count of 1. The
expect-tx operation increases the expect-count of the *mbarrier object* by the
specified value (i.e. `txcount`), setting the current phase to expect and track
the completion of additional asynchronous transactions.

The operation takes the following operands:
- `addr`: A pointer to the memory location of the *mbarrier object*. Uses generic 
  addressing, but the address must still be in the shared memory space.
- `txcount`: An unsigned integer specifying the expected transaction count 
  for the expect-tx operation. This represents the number of asynchronous transactions 
  expected to complete before the barrier phase completes.
- `scope`: This specifies the set of threads that directly observe the memory
  synchronizing effect of the `mbarrier.test.wait` operation.
- `relaxed`: When set to true, the `arrive` operation has relaxed memory semantics
  and does not provide any ordering or visibility guarantees.
- `predicate`: Optional predicate for conditional execution used only when lowering to
  inline-ptx.

When `multicastMask` is present, the operation updates the barrier at the
same shared-memory offset in each CTA selected by the 32-bit mask. The
`addr` must be in shared::cluster space. Both CTA and cluster scopes are
supported. Omitting the mask preserves the non-multicast behavior.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive-drop)
"""
function mbarrier_arrive_expect_tx(
    addr::Value,
    txcount::Value,
    multicastMask=nothing::Union{Nothing,Value};
    predicate=nothing::Union{Nothing,Value},
    res=nothing::Union{Nothing,IR.Type},
    scope=nothing,
    relaxed=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr, txcount]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(multicastMask) && push!(operands, multicastMask)
    !isnothing(predicate) && push!(operands, predicate)
    push!(
        attributes,
        operandsegmentsizes([
            1, 1, Int(!isnothing(multicastMask)), Int(!isnothing(predicate))
        ]),
    )
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(scope) && push!(attributes, NamedAttribute("scope", scope))
    !isnothing(relaxed) && push!(attributes, NamedAttribute("relaxed", relaxed))

    return create_operation(
        "nvvm.mbarrier.arrive.expect_tx",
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
`mbarrier_arrive_nocomplete`

The `nvvm.mbarrier.arrive.nocomplete` operation performs an arrive-on operation 
on the *mbarrier object* with the guarantee that it will not cause the barrier to 
complete its current phase. Uses the default `.release.cta` semantics. This release 
pattern establishes memory ordering for operations occurring in program order before 
this arrive instruction by making operations from the current thread visible to 
subsequent operations in other threads within the CTA. When other threads perform 
corresponding acquire operations (like \'mbarrier.test.wait\'), they synchronize with 
this release pattern.

This operation causes the executing thread to signal its arrival at the barrier 
with a specified count, but ensures that the barrier phase will not complete as 
a result of this operation. The operation returns an opaque value that 
captures the phase of the *mbarrier object* prior to the arrive-on operation.

The operation takes the following operands:
- `addr`: A pointer to the memory location of the *mbarrier object*. The `addr`
  must be a pointer to generic or shared::cta memory. When it is generic, the
  underlying address must be within the shared::cta memory space; otherwise
  the behavior is undefined.
- `count`: Integer specifying the count argument to the arrive-on operation. 
  Must be in the valid range as specified in the *mbarrier object* contents.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive)
"""
function mbarrier_arrive_nocomplete(
    addr::Value, count::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[addr, count]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.mbarrier.arrive.nocomplete",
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
`mbarrier_arrive`

The `nvvm.mbarrier.arrive` operation performs an arrive-on operation on the 
*mbarrier object* at the specified address. Uses the default `.release.cta` semantics. 
This release pattern establishes memory ordering for operations occurring in program 
order before this arrive instruction by making operations from the current thread 
visible to subsequent operations in other threads within the CTA. When other threads 
perform corresponding acquire operations (like \'mbarrier.test.wait\'), they synchronize 
with this release pattern.

This operation causes the executing thread to signal its arrival at the barrier.

- `res`: When the `space` is not shared_cluster, this operation returns an
  opaque 64-bit value capturing the phase of the *mbarrier object* prior to
  the arrive-on operation. The contents of this return value are
  implementation-specific. An *mbarrier object* located in the shared_cluster
  space cannot return a value.

The operation takes the following operands:
- `addr`: A pointer to the memory location of the *mbarrier object*. The `addr`
  must be a pointer to generic or shared_cta or shared_cluster memory. When it
  is generic, the underlying address must be within the shared_cta memory space;
  otherwise the behavior is undefined.
- `count`: This specifies the amount by which the pending arrival count is
  decremented. If the `count` argument is not specified, the pending arrival
  count is decremented by 1.
- `scope`: This specifies the set of threads that directly observe the memory
  synchronizing effect of the `mbarrier.arrive` operation.
- `space`: This indicates the memory space where the mbarrier object resides.
- `relaxed`: When set to true, the `arrive` operation has relaxed memory semantics
  and does not provide any ordering or visibility guarantees.

When `multicastMask` is present, the operation updates the barrier at the
same shared-memory offset in each CTA selected by the 32-bit mask. The
`addr` must be in shared::cluster space. Both CTA and cluster scopes are
supported. Omitting the mask preserves the non-multicast behavior.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive)
"""
function mbarrier_arrive(
    addr::Value,
    count=nothing::Union{Nothing,Value};
    multicastMask=nothing::Union{Nothing,Value},
    res=nothing::Union{Nothing,IR.Type},
    scope=nothing,
    relaxed=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(count) && push!(operands, count)
    !isnothing(multicastMask) && push!(operands, multicastMask)
    push!(
        attributes,
        operandsegmentsizes([1, Int(!isnothing(count)), Int(!isnothing(multicastMask))]),
    )
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(scope) && push!(attributes, NamedAttribute("scope", scope))
    !isnothing(relaxed) && push!(attributes, NamedAttribute("relaxed", relaxed))

    return create_operation(
        "nvvm.mbarrier.arrive",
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
`mbarrier_check_layout`

The `nvvm.mbarrier.check_layout` operation tests whether the *mbarrier
object* at `addr` was initialized with the layout named by `layout`.

- `res`: An `i1` that is `true` when the *mbarrier object* has the queried
  layout and `false` otherwise.

The operation takes the following operand and attribute:
- `addr`: A pointer to the memory location of the *mbarrier object*. The
  `addr` must be a pointer to generic or shared::cta memory. When it is
  generic, the underlying address must be within the shared::cta memory
  space; otherwise the behavior is undefined.
- `layout`: The mbarrier layout version to test for. Only `0`
  (`layout::v0`) and `1` (`layout::v1`) are valid values. When it is
  omitted, it defaults to `0`.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-check-layout)
"""
function mbarrier_check_layout(
    addr::Value; res=nothing::Union{Nothing,IR.Type}, layout=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return create_operation(
        "nvvm.mbarrier.check_layout",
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
`mbarrier_complete_tx`

The `nvvm.mbarrier.complete_tx` operation decrements the transaction
count of the *mbarrier object* at `addr` by `txcount`. It also signals
the completion of asynchronous transactions that were tracked by the
current phase. The `scope` specifies the set of threads that can directly
observe the memory synchronizing effect of the `mbarrier.complete_tx`
operation. `CTA` and `CLUSTER` are the only allowed values for `scope`.

When `multicastMask` is present, the operation updates the barrier at the
same shared-memory offset in each CTA selected by the 32-bit mask. The
`addr` must be in shared::cluster space. Both CTA and cluster scopes are
supported. Omitting the mask preserves the non-multicast behavior.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-complete-tx)
"""
function mbarrier_complete_tx(
    addr::Value,
    txcount::Value,
    multicastMask=nothing::Union{Nothing,Value};
    scope=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr, txcount]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(multicastMask) && push!(operands, multicastMask)
    !isnothing(scope) && push!(attributes, NamedAttribute("scope", scope))

    return create_operation(
        "nvvm.mbarrier.complete_tx",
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
`mbarrier_expect_tx`

The `nvvm.mbarrier.expect_tx` operation increases the transaction count
of the mbarrier located at `addr` by `txcount` amount. The `scope`
specifies the set of threads that can directly observe the memory
synchronizing effect of the `mbarrier.expect_tx` operation. `CTA`
and `CLUSTER` are the only allowed values for `scope`.

When `multicastMask` is present, the operation updates the barrier at the
same shared-memory offset in each CTA selected by the 32-bit mask. The
`addr` must be in shared::cluster space. Both CTA and cluster scopes are
supported. Omitting the mask preserves the non-multicast behavior.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-expect-tx)
"""
function mbarrier_expect_tx(
    addr::Value,
    txcount::Value,
    multicastMask=nothing::Union{Nothing,Value};
    scope=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr, txcount]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(multicastMask) && push!(operands, multicastMask)
    !isnothing(scope) && push!(attributes, NamedAttribute("scope", scope))

    return create_operation(
        "nvvm.mbarrier.expect_tx",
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
`mbarrier_init`

The `nvvm.mbarrier.init` operation initializes an *mbarrier object* at the specified 
memory location. 

This operation initializes the *mbarrier object* with the following state:
- Current phase: 0
- Expected arrival count: `count`
- Pending arrival count: `count`  
- Transaction count (tx-count): 0

The operation takes the following operands:
- `addr`: A pointer to the memory location of the *mbarrier object*. The `addr`
  must be a pointer to generic or shared::cta memory. When it is generic, the
  underlying address must be within the shared::cta memory space; otherwise
  the behavior is undefined.
- `count`: Integer specifying the number of threads that will participate in barrier
  synchronization. Must be in the range [1, 2²⁰ - 1].
- `layout`: Optional in-memory layout to initialize the *mbarrier object*
  with. Only `0` (`layout::v0`) and `1` (`layout::v1`) are valid values.
  When it is omitted, it defaults to `0`. The layout of an existing
  *mbarrier object* can be queried with `nvvm.mbarrier.check_layout`.
- `predicate`: Optional predicate for conditional execution.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-init)
"""
function mbarrier_init(
    addr::Value,
    count::Value,
    predicate=nothing::Union{Nothing,Value};
    layout=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr, count]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(predicate) && push!(operands, predicate)
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return create_operation(
        "nvvm.mbarrier.init",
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
`mbarrier_inval`

The `nvvm.mbarrier.inval` operation invalidates an *mbarrier object* at the 
specified memory location. 

This operation marks the *mbarrier object* as invalid, making it safe to repurpose 
the memory location for other uses or to reinitialize it as a new *mbarrier object*.
It is undefined behavior if the *mbarrier object* is already invalid.

The operation takes the following operand:
- `addr`: A pointer to the memory location of the *mbarrier object*. The `addr`
  must be a pointer to generic or shared::cta memory. When it is generic, the
  underlying address must be within the shared::cta memory space; otherwise
  the behavior is undefined.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-inval)
"""
function mbarrier_inval(addr::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.mbarrier.inval",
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
`mbarrier_test_wait`

The `nvvm.mbarrier.test.wait` operation performs a non-blocking test for the
completion of a specific phase of an *mbarrier object*. It uses the default
`.acquire.cta` semantics. This acquire pattern establishes memory ordering for
operations occurring in program order after this wait instruction by making
operations from other threads in the CTA visible to subsequent operations in the current
thread. When this wait completes, it synchronizes with the corresponding release
pattern from the `mbarrier.arrive` operation, establishing memory ordering within
the CTA.

This operation tests whether the mbarrier phase specified by the state operand
has completed. It is a non-blocking instruction that immediately returns the
completion status without suspending the executing thread.

The operation takes the following operands:
- `addr`: A pointer to the memory location of the *mbarrier object*. Uses generic
  addressing, but the address must still be in the shared memory space.
- `stateOrPhase`: This argument represents a `state` when it is a 64-bit value
  and represents a `phase` when it is a 32-bit value. The `state` is an opaque
  value returned by a previous `mbarrier.arrive` operation on the same
  *mbarrier object* during the current or immediately preceding phase.
  The `phase` is an integer specifying the phase parity (0 or 1).
  Even phases have parity 0, odd phases have parity 1.
- `scope`: This specifies the set of threads that directly observe the memory
  synchronizing effect of the `mbarrier.test.wait` operation.
- `relaxed`: When set to true, the `wait` operation has relaxed memory semantics
  and does not provide any ordering or visibility guarantees.
- `phase`: Selects the PTX `.phase_type` qualifier. `none` (the default)
  omits the qualifier and checks completion of the primary phase without
  report results. `primary` checks completion of the primary phase and
  enables the report result described below. `conditional` requires an
  `i32` phase parity operand and checks completion of the conditional
  phase, which can complete independently from the primary phase; it does
  not produce report results. For `.layout::v0` mbarrier objects, the
  primary and conditional phases complete in unison and `reportPredicate`
  and `reportValue` are always zero.

The operation returns a boolean value indicating whether the specified phase 
has completed:
- `true`: The immediately preceding phase has completed
- `false`: The phase is still incomplete (current phase)

With `phase = primary`, the result may alternatively be a
`!llvm.struct<(i1, i1)>` containing the completion result and
`reportPredicate`, or a `!llvm.struct<(i1, i1, i32)>` that also contains
`reportValue` (a `.b8` value in PTX represented in the `i32` field). The
`reportPredicate` and `reportValue` are undefined when completion is
`false`. For `.layout::v1` mbarrier objects, the conditional phase advances
only if the payload report is zero; if `reportPredicate` is zero,
`reportValue` is guaranteed to be zero.

**Memory ordering guarantees**: When this wait returns true, the following 
ordering guarantees hold:

1. All memory accesses (except async operations) requested prior to
   `mbarrier.arrive` having release semantics by participating CTA threads
   are visible to the executing thread.
2. All `cp.async` operations requested prior to `cp.async.mbarrier.arrive`
   by participating CTA threads are visible to the executing thread.
3. All `cp.async.bulk` operations using the same *mbarrier object* requested
   prior to `mbarrier.arrive` having release semantics by participating CTA
   threads are visible to the executing thread.
4. Memory accesses requested after this wait are not visible to memory
   accesses performed prior to `mbarrier.arrive` by other participating
   threads.
5. No ordering guarantee exists for memory accesses by the same thread
   between `mbarrier.arrive` and this wait.

The phase selection and report results require `sm_90` or higher. Similarly, cluster scope and relaxed semantics
also require `sm_90` or higher.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait)
"""
function mbarrier_test_wait(
    addr::Value,
    stateOrPhase::Value;
    res=nothing::Union{Nothing,IR.Type},
    scope=nothing,
    relaxed=nothing,
    mbarrierPhase=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr, stateOrPhase]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(scope) && push!(attributes, NamedAttribute("scope", scope))
    !isnothing(relaxed) && push!(attributes, NamedAttribute("relaxed", relaxed))
    !isnothing(mbarrierPhase) &&
        push!(attributes, NamedAttribute("mbarrierPhase", mbarrierPhase))

    return create_operation(
        "nvvm.mbarrier.test.wait",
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
`mbarrier_try_wait`

The `nvvm.mbarrier.try_wait` operation checks whether the specified
*mbarrier object* at `addr` has completed the given phase. Note that
unlike the `nvvm.mbarrier.test.wait` operation, the try_wait operation
is a potentially-blocking one. If the phase is not yet complete, the
calling thread may be suspended. A suspended thread resumes execution
once the phase completes or when a system-defined timeout occurs.
Optionally, the `ticks` operand can be used to provide a custom timeout
(in nanoseconds), overriding the system-defined one. The semantics of
this operation and its operands are otherwise similar to those of the
`nvvm.mbarrier.test.wait` Op.

The `phase` attribute selects the PTX `.phase_type` qualifier using the
same rules as the `nvvm.mbarrier.test.wait` operation mentioned above.

The phase selection and report results require `sm_90` or higher.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait)
"""
function mbarrier_try_wait(
    addr::Value,
    stateOrPhase::Value,
    ticks=nothing::Union{Nothing,Value};
    res=nothing::Union{Nothing,IR.Type},
    scope=nothing,
    relaxed=nothing,
    mbarrierPhase=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr, stateOrPhase]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ticks) && push!(operands, ticks)
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(scope) && push!(attributes, NamedAttribute("scope", scope))
    !isnothing(relaxed) && push!(attributes, NamedAttribute("relaxed", relaxed))
    !isnothing(mbarrierPhase) &&
        push!(attributes, NamedAttribute("mbarrierPhase", mbarrierPhase))

    return create_operation(
        "nvvm.mbarrier.try_wait",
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
`mbarrier_try_wait_parity`

The `nvvm.mbarrier.try_wait.parity` operation performs a potentially-blocking 
test for the completion of a specific phase of an *mbarrier object* using phase 
parity. It uses the default `.acquire.cta` semantics. This acquire pattern 
establishes memory ordering for operations occurring in program order after this 
wait instruction by making operations from other threads in the CTA visible to subsequent 
operations in the current thread. When this wait completes, it synchronizes with 
the corresponding release pattern from the `mbarrier.arrive` operation, establishing 
memory ordering within the CTA.

This operation waits for the completion of the mbarrier phase indicated by the 
phase parity. While it uses the underlying PTX `mbarrier.try_wait.parity` 
instruction, this MLIR operation generates a loop that enforces the test to 
complete before continuing execution, ensuring the barrier phase is actually 
completed rather than potentially timing out.

The operation takes the following operands:
- `addr`: A pointer to the memory location of the *mbarrier object*. Uses generic 
  addressing, but the address must still be in the shared memory space.
- `phase`: An integer specifying the phase parity (0 or 1). Even phases 
  have parity 0, odd phases have parity 1.
- `ticks`: An unsigned integer specifying the suspend time hint in 
  nanoseconds. This may be used instead of the system-dependent time limit.

**Memory ordering guarantees**: When this wait returns true, the following 
ordering guarantees hold:

1. All memory accesses (except async operations) requested prior to
   `mbarrier.arrive` having release semantics by participating CTA threads
   are visible to the executing thread.
2. All `cp.async` operations requested prior to `cp.async.mbarrier.arrive`
   by participating CTA threads are visible to the executing thread.
3. All `cp.async.bulk` operations using the same *mbarrier object* requested
   prior to `mbarrier.arrive` having release semantics by participating CTA
   threads are visible to the executing thread.
4. Memory accesses requested after this wait are not visible to memory
   accesses performed prior to `mbarrier.arrive` by other participating
   threads.
5. No ordering guarantee exists for memory accesses by the same thread
   between `mbarrier.arrive` and this wait.

**Implementation behavior**:
This operation generates a PTX loop that repeatedly calls the underlying 
`mbarrier.try_wait.parity` instruction until the barrier phase completes. 
Unlike the raw PTX instruction which may return without completion after a 
timeout, this MLIR operation guarantees completion by continuing to loop until 
the specified phase is reached.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait)
"""
function mbarrier_try_wait_parity(
    addr::Value, phase::Value, ticks::Value; location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[addr, phase, ticks]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.mbarrier.try_wait.parity",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function mapa(a::Value, b::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[a, b]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.mapa",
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
`match_sync`

The `match.sync` op performs broadcast and compare of operand `val` across 
all non-exited threads in `thread_mask` and returns a mask depending on the 
kind and an optional predicate.

The matching operation kinds are:
- `any`: Returns a mask corresponding to the non-exited threads in the 
`thread_mask` that have the same value of operand `val`.
- `all`: Returns a mask and a predicate. If all non-exited threads in the 
`thread_mask` have the same value of operand `val`, the predicate is set to 
true and the mask corresponds to the non-exited threads in the 
`thread_mask`. Otherwise, the predicate is set to false and the mask is 0.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-match-sync)
"""
function match_sync(
    thread_mask::Value,
    val::Value;
    res=nothing::Union{Nothing,IR.Type},
    kind,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[thread_mask, val]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.match.sync",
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
`memory_barrier`

`membar` operation guarantees that prior memory accesses requested by this
thread are performed at the specified `scope`, before later memory
operations requested by this thread following the membar instruction.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar)
"""
function memory_barrier(; scope, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scope", scope),]

    return create_operation(
        "nvvm.memory.barrier",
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
`mma_block_scale`

The `nvvm.mma.block_scale` operation collectively performs the operation
`D = matmul(A * SF_A, B * SF_B) + C` using all threads in a warp.

A, B, C and D are dense matrices and SF_A and SF_B are scaling factors.
Dimensions of SF_A and SF_B are based on scale vector sizes (x1, x2, x4),
and the data type must be either ue8m0 or ue4m3.

All the threads in the warp must execute the same `mma.block_scale` operation.

This operation follows the same design pattern as `nvvm.mma.sync`, with additional
scaling operands for both A and B matrices.

# Example
```mlir
%d = nvvm.mma.block_scale A[%a0, %a1] B[%b0, %b1] C[%c0, %c1]
                          scaleA[%scaleAData, %byteIdA, %threadIdA]
                          scaleB[%scaleBData, %byteIdB, %threadIdB]
                          shape = <m = 16, n = 8, k = 64>,
                          multiplicand_a_ptx_type = e2m1,
                          multiplicand_b_ptx_type = e2m1,
                          scale_vec_size = x2,
                          block_scale_format = ue8m0,
                          kind = mxf4nvf4
    : (vector<4xf16>, vector<2xf16>, vector<2xf32>) -> !llvm.struct<(f32, f32)>
```
"""
function mma_block_scale(
    operandA::Vector{Value},
    operandB::Vector{Value},
    operandC::Vector{Value},
    scaleAData::Value,
    byteIdA::Value,
    threadIdA::Value,
    scaleBData::Value,
    byteIdB::Value,
    threadIdB::Value;
    res::IR.Type,
    shape,
    multiplicandAPtxType=nothing,
    multiplicandBPtxType=nothing,
    scaleVecSize,
    blockScaleFormat,
    kind,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[
        operandA...,
        operandB...,
        operandC...,
        scaleAData,
        byteIdA,
        threadIdA,
        scaleBData,
        byteIdB,
        threadIdB,
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("shape", shape),
        NamedAttribute("scaleVecSize", scaleVecSize),
        NamedAttribute("blockScaleFormat", blockScaleFormat),
        NamedAttribute("kind", kind),
    ]
    push!(
        attributes,
        operandsegmentsizes([
            length(operandA), length(operandB), length(operandC), 1, 1, 1, 1, 1, 1
        ]),
    )
    !isnothing(multiplicandAPtxType) &&
        push!(attributes, NamedAttribute("multiplicandAPtxType", multiplicandAPtxType))
    !isnothing(multiplicandBPtxType) &&
        push!(attributes, NamedAttribute("multiplicandBPtxType", multiplicandBPtxType))

    return create_operation(
        "nvvm.mma.block_scale",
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
`mma_sync`

The `nvvm.mma.sync` operation collectively performs the operation
`D = matmul(A, B) + C` using all threads in a warp.

All the threads in the warp must execute the same `mma.sync` operation.

For each possible multiplicand PTX data type, there are one or more possible
instruction shapes given as \"mMnNkK\". The below table describes the posssibilities
as well as the types required for the operands. C (the accumulator) and D
(the result) must have the same type, with one exception: f16 m8n8k4 also
allows an f16 accumulator with an f32 result (but not the reverse).

When an optional attribute cannot be immediately inferred from the types of
the operands and the result during parsing or validation, an error will be
raised.

`b1Op` is required when the binary (b1) multiplicand type is used and is
rejected otherwise. It specifies how the multiply-and-accumulate is
performed and must be either `xor_popc` or `and_popc`.

`intOverflowBehavior` is only relevant when the `multiplicandType` attribute
is one of `u8, s8, u4, s4`, this attribute describes how overflow is handled
in the accumulator. When the attribute is `satfinite`, the accumulator values
are clamped in the int32 range on overflow. Alternatively, accumulator
behavior `wrapped` can be specified (this is the default), in which case
overflow wraps from one end of the range to the other.

`layoutA` and `layoutB` are required and should generally be set to
`#nvvm.mma_layout<row>` and `#nvvm.mma_layout<col>` respectively, but other
combinations are possible for certain layouts according to the table below.

The optional `kind` attribute selects the `kind::f8f6f4` variant (PTX ISA
8.7+, SM 12.x family-specific targets such as sm_120f, sm_120a, sm_121f
and sm_121a). It is only valid for the m16n8k32 shape with FP8/FP6/FP4
(`e4m3`, `e5m2`, `e3m2`, `e2m3`, `e2m1`) multiplicands, which may be mixed
freely. Without `kind`, `e4m3`/`e5m2` select the plain FP8 variant, while
`e3m2`/`e2m3`/`e2m1` (which only exist with `kind::f8f6f4`) infer it.

```
| A/B Type | Shape     | ALayout | BLayout | A Type   | B Type   | C/D Type          |
|----------|-----------|---------|---------|----------|----------|-------------------|
| f64      | .m8n8k4   | row     | col     | 1x f64   | 1x f64   | 2x f64            |
|          | .m16n8k4  | row     | col     | 2x f64   | 1x f64   | 4x f64            |
|          | .m16n8k8  | row     | col     | 4x f64   | 2x f64   | 4x f64            |
|          | .m16n8k16 | row     | col     | 8x f64   | 4x f64   | 4x f64            |
| f16      | .m8n8k4   | row/col | row/col | 2x f16x2 | 2x f16x2 | 4x f16x2 or 8xf32 |
|          | .m16n8k8  | row     | col     | 2x f16x2 | 1x f16x2 | 2x f16x2 or 4 f32 |
|          | .m16n8k16 | row     | col     | 4x f16x2 | 2x f16x2 | 2x f16x2 or 4 f32 |
| bf16     | .m16n8k8  | row     | col     | 2x i32   | 1x i32   | 4x f32            |
|          | .m16n8k16 | row     | col     | 4x i32   | 2x i32   | 4x f32            |
| tf32     | .m16n8k4  | row     | col     | 2x i32   | 1x i32   | 4x f32            |
|          | .m16n8k8  | row     | col     | 4x i32   | 2x i32   | 4x f32            |
| u8/s8    | .m8n8k16  | row     | col     | 1x i32   | 1x i32   | 2x i32            |
|          | .m16n8k16 | row     | col     | 2x i32   | 1x i32   | 4x i32            |
|          | .m16n8k32 | row     | col     | 4x i32   | 2x i32   | 4x i32            |
| u4/s4    | .m8n8k32  | row     | col     | 1x i32   | 1x i32   | 2x i32            |
|          | m16n8k32  | row     | col     | 2x i32   | 1x i32   | 4x i32            |
|          | m16n8k64  | row     | col     | 4x i32   | 2x i32   | 4x i32            |
| b1       | m8n8k128  | row     | col     | 1x i32   | 1x i32   | 2x i32            |
|          | m16n8k128 | row     | col     | 2x i32   | 1x i32   | 4x i32            |
|          | m16n8k256 | row     | col     | 4x i32   | 2x i32   | 4x i32            |
| e4m3/e5m2| m16n8k16  | row     | col     | 2x i32   | 1x i32   | 2x f16x2 or 4 f32 |
| e4m3/e5m2| m16n8k32  | row     | col     | 4x i32   | 2x i32   | 2x f16x2 or 4 f32 |
| /e3m2/   |           |         |         |          |          |                   |
| e2m3/e2m1|           |         |         |          |          |                   |
```


# Example
```mlir

%128 = nvvm.mma.sync A[%120, %121, %122, %123]
                     B[%124, %125]
                     C[%126, %127]
                     shape = <m = 16, n = 8, k = 16>,
                     layout_a = row, layout_b = col
    : (vector<2xf16>, vector<2xf16>, vector<2xf16>)
       -> !llvm.struct<(vector<2xf16>, vector<2xf16>)>
```
"""
function mma_sync(
    operandA::Vector{Value},
    operandB::Vector{Value},
    operandC::Vector{Value};
    res::IR.Type,
    shape,
    b1Op=nothing,
    intOverflowBehavior=nothing,
    layoutA,
    layoutB,
    multiplicandAPtxType=nothing,
    multiplicandBPtxType=nothing,
    kind=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[operandA..., operandB..., operandC...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("shape", shape),
        NamedAttribute("layoutA", layoutA),
        NamedAttribute("layoutB", layoutB),
    ]
    push!(
        attributes,
        operandsegmentsizes([length(operandA), length(operandB), length(operandC)]),
    )
    !isnothing(b1Op) && push!(attributes, NamedAttribute("b1Op", b1Op))
    !isnothing(intOverflowBehavior) &&
        push!(attributes, NamedAttribute("intOverflowBehavior", intOverflowBehavior))
    !isnothing(multiplicandAPtxType) &&
        push!(attributes, NamedAttribute("multiplicandAPtxType", multiplicandAPtxType))
    !isnothing(multiplicandBPtxType) &&
        push!(attributes, NamedAttribute("multiplicandBPtxType", multiplicandBPtxType))
    !isnothing(kind) && push!(attributes, NamedAttribute("kind", kind))

    return create_operation(
        "nvvm.mma.sync",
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
`mma_sp_block_scale`

The `nvvm.mma.sp.block_scale` operation collectively performs the operation
`D = matmul(A_sparse * SF_A, B * SF_B) + C` using all threads in a warp.

A is a sparse matrix, and B, C and D are dense matrices.
SF_A and SF_B are scaling factors.
Dimensions of SF_A and SF_B are based on scale vector sizes (x1, x2, x4),
and the data type must be either ue8m0 or ue4m3.

This operation is similar to `nvvm.mma.block_scale` but with structured sparsity
in the A operand. The sparsity follows the 2:4 structured sparse pattern
where 2 out of every 4 elements are non-zero.

All the threads in the warp must execute the same `mma.sp.block_scale` operation.

The `sparseMetadata` operand provides the sparsity indices that indicate
which elements in the A operand are non-zero. The `sparsitySelector`
controls how the indices are distributed among threads in the warp and
should typically be 0 or 1.

This operation follows the same design pattern as `nvvm.mma.sp.sync`, with additional
scaling operands for both A and B matrices. Note that sparse block scale operations
always use ordered metadata (sm_90+).

# Example
```mlir
%d = nvvm.mma.sp.block_scale A[%a0, %a1] B[%b0, %b1] C[%c0, %c1]
                             sparseMetadata[%meta] selector[%sel]
                             scaleA[%scaleAData, %byteIdA, %threadIdA]
                             scaleB[%scaleBData, %byteIdB, %threadIdB]
                             shape = <m = 16, n = 8, k = 128>,
                             multiplicand_a_ptx_type = e2m1,
                             multiplicand_b_ptx_type = e2m1,
                             ordered_metadata, scale_vec_size = x2,
                             block_scale_format = ue8m0,
                             kind = mxf4
    : (vector<2xf16>, vector<2xf16>, vector<2xf32>) -> !llvm.struct<(f32, f32)>
```
"""
function mma_sp_block_scale(
    operandA::Vector{Value},
    operandB::Vector{Value},
    operandC::Vector{Value},
    sparseMetadata::Value,
    sparsitySelector::Value,
    scaleAData::Value,
    byteIdA::Value,
    threadIdA::Value,
    scaleBData::Value,
    byteIdB::Value,
    threadIdB::Value;
    res::IR.Type,
    shape,
    multiplicandAPtxType=nothing,
    multiplicandBPtxType=nothing,
    scaleVecSize,
    blockScaleFormat,
    kind,
    orderedMetadata=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[
        operandA...,
        operandB...,
        operandC...,
        sparseMetadata,
        sparsitySelector,
        scaleAData,
        byteIdA,
        threadIdA,
        scaleBData,
        byteIdB,
        threadIdB,
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("shape", shape),
        NamedAttribute("scaleVecSize", scaleVecSize),
        NamedAttribute("blockScaleFormat", blockScaleFormat),
        NamedAttribute("kind", kind),
    ]
    push!(
        attributes,
        operandsegmentsizes([
            length(operandA), length(operandB), length(operandC), 1, 1, 1, 1, 1, 1, 1, 1
        ]),
    )
    !isnothing(multiplicandAPtxType) &&
        push!(attributes, NamedAttribute("multiplicandAPtxType", multiplicandAPtxType))
    !isnothing(multiplicandBPtxType) &&
        push!(attributes, NamedAttribute("multiplicandBPtxType", multiplicandBPtxType))
    !isnothing(orderedMetadata) &&
        push!(attributes, NamedAttribute("orderedMetadata", orderedMetadata))

    return create_operation(
        "nvvm.mma.sp.block_scale",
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
`mma_sp_sync`

The `nvvm.mma.sp.sync` operation collectively performs the sparse operation
`D = matmul(A_sparse, B) + C` using all threads in a warp.

This operation is similar to `nvvm.mma.sync` but with structured sparsity
in the A operand. The sparsity follows the 2:4 structured sparse pattern
where 2 out of every 4 elements are non-zero.

All the threads in the warp must execute the same `mma.sp.sync` operation.

The `sparseMetadata` operand provides the sparsity indices that indicate
which elements in the A operand are non-zero. The `sparsitySelector`
controls how the indices are distributed among threads in the warp. It
must be an immediate in the range `[0, N)` (checked when it is defined by a
constant), where N is 4 for m16n8k16
f16/bf16 and m16n8k8 tf32; 2 for m16n8k32 f16/bf16/s8/u8, m16n8k16 tf32
and m16n8k64 s4/u4; and 1 for m16n8k64 s8/u8/FP8/FP6/FP4 and m16n8k128
s4/u4.

`intOverflowBehavior` is only relevant for `u8, s8, u4, s4` multiplicands
and defaults to `wrapped` when omitted.

The optional `orderedMetadata` attribute specifies the metadata ordering:
- Absence (default): Uses standard sparse metadata ordering
- Presence: Uses ordered metadata (PTX ISA 8.5+, sm_90+)

The optional `kind` attribute selects the `kind::f8f6f4` variant (PTX ISA
8.7+, SM 12.x family-specific targets such as sm_120f, sm_120a, sm_121f
and sm_121a), which supports e4m3/e5m2/e3m2/e2m3/e2m1
multiplicands with an f16 or f32 accumulator:
- Only valid with ordered metadata, the m16n8k64 shape and FP8/FP6/FP4
  multiplicands.
- When given, the `kind::f8f6f4` variant is always selected. When omitted,
  the plain variant is selected if one exists (e4m3/e5m2 with an f32
  accumulator, which is also available on sm_89 and later); otherwise
  `kind::f8f6f4` is inferred (FP6/FP4 multiplicands, or FP8 with an f16
  accumulator).

The A operand contains only the non-zero elements in compressed format
(half the registers of the corresponding dense A fragment). Only M = 16
and the row/col layout are supported; C and D must have the same type.
The supported shapes differ from `nvvm.mma.sync`:

```
| A/B Type             | Shapes               | C/D Type            |
|----------------------|----------------------|---------------------|
| f16                  | m16n8k16, m16n8k32   | f16x2 or f32        |
| bf16                 | m16n8k16, m16n8k32   | f32                 |
| tf32                 | m16n8k8, m16n8k16    | f32                 |
| u8/s8                | m16n8k32, m16n8k64   | s32                 |
| u4/s4                | m16n8k64, m16n8k128  | s32                 |
| e4m3/e5m2/e3m2/      | m16n8k64             | f16x2 or f32        |
| e2m3/e2m1            |                      |                     |
```

# Example
```mlir
%d = nvvm.mma.sp.sync A[%a0, %a1] B[%b0, %b1] C[%c0, %c1]
                      sparseMetadata[%meta] selector[%sel]
                      shape = <m = 16, n = 8, k = 16>
    : (vector<2xf16>, vector<2xf16>, vector<2xf16>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)>

// With ordered metadata:
%d = nvvm.mma.sp.sync A[%a0, %a1] B[%b0, %b1] C[%c0, %c1]
                      sparseMetadata[%meta] selector[%sel]
                      shape = <m = 16, n = 8, k = 16>, ordered_metadata
    : (vector<2xf16>, vector<2xf16>, vector<2xf16>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)>
```
"""
function mma_sp_sync(
    operandA::Vector{Value},
    operandB::Vector{Value},
    operandC::Vector{Value},
    sparseMetadata::Value,
    sparsitySelector::Value;
    res::IR.Type,
    shape,
    intOverflowBehavior=nothing,
    multiplicandAPtxType=nothing,
    multiplicandBPtxType=nothing,
    orderedMetadata=nothing,
    kind=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[
        operandA..., operandB..., operandC..., sparseMetadata, sparsitySelector
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("shape", shape),]
    push!(
        attributes,
        operandsegmentsizes([length(operandA), length(operandB), length(operandC), 1, 1]),
    )
    !isnothing(intOverflowBehavior) &&
        push!(attributes, NamedAttribute("intOverflowBehavior", intOverflowBehavior))
    !isnothing(multiplicandAPtxType) &&
        push!(attributes, NamedAttribute("multiplicandAPtxType", multiplicandAPtxType))
    !isnothing(multiplicandBPtxType) &&
        push!(attributes, NamedAttribute("multiplicandBPtxType", multiplicandBPtxType))
    !isnothing(orderedMetadata) &&
        push!(attributes, NamedAttribute("orderedMetadata", orderedMetadata))
    !isnothing(kind) && push!(attributes, NamedAttribute("kind", kind))

    return create_operation(
        "nvvm.mma.sp.sync",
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
`movmatrix`

Moves a row-major matrix across all threads in a warp, reading elements
from source `\$src`, and writing the transposed elements to destination
`\$dst`.

The `shape` attribute indicates the dimensions of the matrix being
transposed. Each matrix element holds 16-bit data as indicated by the
`eltType` attribute.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-movmatrix-instruction)

# Example
```mlir
%dst = nvvm.movmatrix %src, shape = <m = 8, n = 8>,
                      element_type = <b16> : i32
```
"""
function movmatrix(
    src::Value;
    dst=nothing::Union{Nothing,IR.Type},
    shape,
    layout=nothing,
    eltType,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("shape", shape), NamedAttribute("eltType", eltType)
    ]
    !isnothing(dst) && push!(op_ty_results, dst)
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return create_operation(
        "nvvm.movmatrix",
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
`mulf`

The `nvvm.mulf` operation performs floating point multiplication of two 
floating point operands of the same type.

The rounding mode is specified by the `rnd` attribute, saturation mode by 
the `sat` attribute, and flush-to-zero by the `ftz` attribute.

For more information, see PTX ISA:
- [floating point multiplication](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-mul)
- [half-precision floating point multiplication](https://docs.nvidia.com/cuda/parallel-thread-execution/#half-precision-floating-point-instructions-mul)
"""
function mulf(
    lhs::Value,
    rhs::Value;
    res=nothing::Union{Nothing,IR.Type},
    rnd=nothing,
    sat=nothing,
    ftz=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.mulf",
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
`nanosleep`

The op suspends the thread for a sleep duration approximately close to the 
delay `\$duration`, specified in nanoseconds. 

The sleep duration is approximated, but guaranteed to be in the 
interval [0, 2*t]. The maximum sleep duration is 1 millisecond. 
The implementation may reduce the sleep duration for individual threads 
within a warp such that all sleeping threads in the warp wake up together.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-nanosleep)
"""
function nanosleep(duration::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[duration,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.nanosleep",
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
`pmevent`

Triggers one or more of a fixed number of performance monitor events, with
event index or mask specified by immediate operand.

Without `mask` it triggers a single performance monitor event indexed by
immediate operand a, in the range 0..15.

With `mask` it triggers one or more of the performance monitor events. Each
bit in the 16-bit immediate operand controls an event.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-pmevent)
"""
function pmevent(; maskedEventId=nothing, eventId=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(maskedEventId) &&
        push!(attributes, NamedAttribute("maskedEventId", maskedEventId))
    !isnothing(eventId) && push!(attributes, NamedAttribute("eventId", eventId))

    return create_operation(
        "nvvm.pmevent",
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
`prmt`

The `nvvm.prmt` operation constructs a permutation of the
bytes of the first one or two operands, selecting based on 
the 2 least significant bits of the final operand.

The bytes in the first one or two source operands are numbered. 
The first source operand (%lo) is numbered {b3, b2, b1, b0}, 
in the case of the \'``default``\', \'``f4e``\' and \'``b4e``\' variants, 
the second source operand (%hi) is numbered {b7, b6, b5, b4}.

Modes:
- `default`: Index mode         - each nibble in `selector` selects a byte from the 8-byte pool
- `f4e`    : Forward 4 extract  - extracts 4 contiguous bytes starting from position in `selector`
- `b4e`    : Backward 4 extract - extracts 4 contiguous bytes in reverse order
- `rc8`    : Replicate 8        - replicates the lower 8 bits across the 32-bit result
- `ecl`    : Edge clamp left    - clamps out-of-range indices to the leftmost valid byte
- `ecr`    : Edge clamp right   - clamps out-of-range indices to the rightmost valid byte  
- `rc16`   : Replicate 16       - replicates the lower 16 bits across the 32-bit result

Depending on the 2 least significant bits of the %selector operand, the result
of the permutation is defined as follows:

+------------+----------------+--------------+
|    Mode    | %selector[1:0] |    Output    |
+------------+----------------+--------------+
| \'``f4e``\'  | 0              | {3, 2, 1, 0} |
|            +----------------+--------------+
|            | 1              | {4, 3, 2, 1} |
|            +----------------+--------------+
|            | 2              | {5, 4, 3, 2} |
|            +----------------+--------------+
|            | 3              | {6, 5, 4, 3} |
+------------+----------------+--------------+
| \'``b4e``\'  | 0              | {5, 6, 7, 0} |
|            +----------------+--------------+
|            | 1              | {6, 7, 0, 1} |
|            +----------------+--------------+
|            | 2              | {7, 0, 1, 2} |
|            +----------------+--------------+
|            | 3              | {0, 1, 2, 3} |
+------------+----------------+--------------+
| \'``rc8``\'  | 0              | {0, 0, 0, 0} |
|            +----------------+--------------+
|            | 1              | {1, 1, 1, 1} |
|            +----------------+--------------+
|            | 2              | {2, 2, 2, 2} |
|            +----------------+--------------+
|            | 3              | {3, 3, 3, 3} |
+------------+----------------+--------------+
| \'``ecl``\'  | 0              | {3, 2, 1, 0} |
|            +----------------+--------------+
|            | 1              | {3, 2, 1, 1} |
|            +----------------+--------------+
|            | 2              | {3, 2, 2, 2} |
|            +----------------+--------------+
|            | 3              | {3, 3, 3, 3} |
+------------+----------------+--------------+
| \'``ecr``\'  | 0              | {0, 0, 0, 0} |
|            +----------------+--------------+
|            | 1              | {1, 1, 1, 0} |
|            +----------------+--------------+
|            | 2              | {2, 2, 1, 0} |
|            +----------------+--------------+
|            | 3              | {3, 2, 1, 0} |
+------------+----------------+--------------+
| \'``rc16``\' | 0              | {1, 0, 1, 0} |
|            +----------------+--------------+
|            | 1              | {3, 2, 3, 2} |
|            +----------------+--------------+
|            | 2              | {1, 0, 1, 0} |
|            +----------------+--------------+
|            | 3              | {3, 2, 3, 2} |
+------------+----------------+--------------+

[For more information, see PTX ISA]
(https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-prmt)
"""
function prmt(
    lo::Value,
    hi=nothing::Union{Nothing,Value};
    selector::Value,
    res=nothing::Union{Nothing,IR.Type},
    mode,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[lo, selector]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("mode", mode),]
    !isnothing(hi) && push!(operands, hi)
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.prmt",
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
`prefetch`

Prefetches the cache line containing the address given by `addr`. The 
operand may be a global, local, or generic pointer. When `tensormap` is 
specified, the operand may instead be a constant or generic pointer. If the 
address maps to shared memory, the operation has no effect.

At most one of `cacheLevel` or `tensormap` may be present. The `cacheLevel` 
attribute selects the target cache level. When combined with `uniform`, the 
prefetch is performed to the uniform cache, in which case `addr` must be a 
generic pointer.

When `tensormap` is used, the line containing `addr` is brought from the 
constant or parameter state space for later use by `cp.async.bulk.tensor`. 
If `in_param_space` is specified, the generic pointer is interpreted as 
referring to the parameter state space.

`uniform` can be specified after the `cacheLevel` to indicate that the 
prefetch is performed to the specified uniform cache level. If `uniform` is 
specified, `addr` must be a generic address pointer and no operation is 
performed if `addr` maps to a `const`, `local`, or `shared` memory location.

The `evictPriority` attribute is optional and specifies the cache eviction
priority when `cacheLevel` is L2.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-prefetch-prefetchu)
"""
function prefetch(
    addr::Value,
    predicate=nothing::Union{Nothing,Value};
    cacheLevel=nothing,
    evictPriority=nothing,
    tensormap=nothing,
    uniform=nothing,
    in_param_space=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(predicate) && push!(operands, predicate)
    !isnothing(cacheLevel) && push!(attributes, NamedAttribute("cacheLevel", cacheLevel))
    !isnothing(evictPriority) &&
        push!(attributes, NamedAttribute("evictPriority", evictPriority))
    !isnothing(tensormap) && push!(attributes, NamedAttribute("tensormap", tensormap))
    !isnothing(uniform) && push!(attributes, NamedAttribute("uniform", uniform))
    !isnothing(in_param_space) &&
        push!(attributes, NamedAttribute("in_param_space", in_param_space))

    return create_operation(
        "nvvm.prefetch",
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
`prefetch_valid_addr`

Prefetches data from the address given by `addr` into the cache selected by
`cacheLevel`. Currently, only L1 is supported and the operation requests a
prefetch of at least 32 bytes.

The operand must be a global or generic pointer. A generic address must
refer to the global state space. At least one byte at `addr` must be valid
and accessible for this access; otherwise, behavior is undefined and the
instruction may fault.

Examples:
```mlir
nvvm.prefetch.valid_addr level = L1, %global_ptr : !llvm.ptr<1>
nvvm.prefetch.valid_addr level = L1, %generic_ptr : !llvm.ptr
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-prefetch-prefetchu)
"""
function prefetch_valid_addr(addr::Value; cacheLevel, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cacheLevel", cacheLevel),]

    return create_operation(
        "nvvm.prefetch.valid_addr",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function rcp_approx_ftz_f(
    arg::Value; res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.rcp.approx.ftz.f",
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
`redux_sync`

`redux.sync` performs a reduction operation `kind` of the 32 bit source 
register across all non-exited threads in the membermask.

The `abs` and `nan` attributes can be used in the case of f32 input type, 
where the `abs` attribute causes the absolute value of the input to be used 
in the reduction operation, and the `nan` attribute causes the reduction 
operation to return NaN if any of the inputs to participating threads are 
NaN.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-redux-sync)
"""
function redux_sync(
    val::Value,
    mask_and_clamp::Value;
    res=nothing::Union{Nothing,IR.Type},
    kind,
    abs=nothing,
    nan=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[val, mask_and_clamp]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(abs) && push!(attributes, NamedAttribute("abs", abs))
    !isnothing(nan) && push!(attributes, NamedAttribute("nan", nan))

    return create_operation(
        "nvvm.redux.sync",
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
`rsqrt`

Computes an approximation of the reciprocal of the square root of the
input value: `d = 1 / sqrt(a)`. Supports both f32 and f64. The maximum
relative error for the f32 form over the entire positive finite range
is 2^-22.9.

The `ftz` attribute, when set, flushes subnormal inputs and results to
sign-preserving zero. For f64 inputs, `ftz=true` selects a coarser
approximation that uses only the upper 32 bits of the input (the lower
32 bits of the result are zeroed).

For more information, see PTX ISA:
[rsqrt](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-rsqrt)
"""
function rsqrt(
    src::Value; res=nothing::Union{Nothing,IR.Type}, ftz=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.rsqrt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function setmaxregister(; regCount, action, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("regCount", regCount), NamedAttribute("action", action)
    ]

    return create_operation(
        "nvvm.setmaxregister",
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
`shfl_sync`

The `shfl.sync` Op implements data shuffle within threads of a warp.
The `thread_mask` denotes the threads participating in the Op where
the bit position corresponds to a particular thread\'s laneid.
The `offset` specifies a source lane or source lane offset
(depending on `kind`). The `val` is the input value to be copied from
the source. The `mask_and_clamp` contains two packed values specifying
a mask for logically splitting warps into sub-segments and an upper bound
for clamping the source lane index.

The `return_value_and_is_valid` unit attribute can be specified to indicate 
that the return value is a two-element struct, where the first element is 
the result value and the second element is a predicate indicating if the 
computed source lane index is valid.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-shfl-sync)
"""
function shfl_sync(
    thread_mask::Value,
    val::Value,
    offset::Value,
    mask_and_clamp::Value;
    res=nothing::Union{Nothing,IR.Type},
    kind,
    return_value_and_is_valid=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[thread_mask, val, offset, mask_and_clamp]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(return_value_and_is_valid) && push!(
        attributes,
        NamedAttribute("return_value_and_is_valid", return_value_and_is_valid),
    )

    return create_operation(
        "nvvm.shfl.sync",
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
`sin`

Computes a fast approximation of the sine of the input value (in radians).
The `ftz` attribute, when set, flushes subnormal inputs and results to
sign-preserving zero.

For more information, see PTX ISA:
[sin](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-sin)
"""
function sin(
    src::Value; res=nothing::Union{Nothing,IR.Type}, ftz=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.sin",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_nsmid(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.nsmid",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_smid(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.smid",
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
`sparse_compress`

Compresses elements from a dense vector `data` into a structured sparse
vector `compressed_data` using the 2:4 sparsity pattern: 2 out of every
4 elements of `data` are selected. The indices of the selected elements
are returned in `metadata`.

The element size (8 or 16 bits) is given by the element type of `data`
and `compressed_data`. `data` must occupy `2 * repFactor` 32-bit
registers, where the repeat factor `repFactor` is a power of two from 1
to 64.

Arguments:
- `spDesc`: Sparsity descriptor specifying the selection operation and the
  element data type.
- `data`: Dense vector containing the elements to be compressed.
- `idxSize`: Size in bits of each metadata index (2 or 4).

Results:
- `metadata`: Indices of the selected elements, stored in
  `ceil(repFactor * idxSize / elemSize)` 32-bit registers. A single
  register may be either `i32` or `vector<1xi32>`.
- `compressed_data`: Selected elements; half as many as in `data`.

Examples:
```mlir
// 8-bit elements, 2-bit indices, repeat factor of 1.
%metadata, %compressed_data = nvvm.sparse.compress %spdesc, %data
    idx_size = 2
    : i32, vector<8xi8> -> i32, vector<4xi8>

// 16-bit elements, 4-bit indices, repeat factor of 8.
%metadata, %compressed_data = nvvm.sparse.compress %spdesc, %data
    idx_size = 4
    : i32, vector<32xi16> -> vector<2xi32>, vector<16xi16>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-spcompress)
"""
function sparse_compress(
    spDesc::Value,
    data::Value;
    metadata::IR.Type,
    compressed_data::IR.Type,
    idxSize,
    location=Location(),
)
    op_ty_results = IR.Type[metadata, compressed_data]
    operands = Value[spDesc, data]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("idxSize", idxSize),]

    return create_operation(
        "nvvm.sparse.compress",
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
`sparse_decompress`

Decompresses elements from a structured sparse vector `compressed_data`
into a dense vector `data`, using the indices stored in `metadata`. Dense
positions not selected by `metadata` are set to zero.

`data` consists of `repFactor` groups of `numTgt` elements, and
`compressed_data` holds `numSrc` elements for each group, i.e. the
sparsity factor is `numSrc:numTgt`. Both `numSrc` and the repeat factor
`repFactor` are derived from the vector lengths. The element size
`elemSize` (8 or 16 bits) is given by the element type of `data` and
`compressed_data`.

The following conditions must hold:
- `numSrc:numTgt` is one of 1:2, 1:4, 1:8, 1:16, 2:4, 2:8, 2:16, 4:8, or
  4:16.
- `repFactor` is a power of two from 1 to 64.
- `numTgt * elemSize * repFactor` is between 32 and 4096.
- `numSrc * elemSize` is at most 32.
- `idxSize` is 2 only if `numTgt` is at most 4.
- `metadata` occupies `ceil(numSrc * idxSize * repFactor / 32)` 32-bit
  registers. A single register may be either `i32` or `vector<1xi32>`.

Arguments:
- `metadata`: Indices of the selected elements.
- `compressed_data`: Compressed vector containing the selected elements.
- `idxSize`: Size in bits of each metadata index (2 or 4).
- `numTgt`: Size of each group in `data` (2, 4, 8, or 16).

Results:
- `data`: Dense vector containing the decompressed elements.

Examples:
```mlir
// 2:4 sparsity, 8-bit elements, 2-bit indices, repeat factor of 1.
%res = nvvm.sparse.decompress %metadata, %compdata idx_size = 2 num_tgt = 4
    : i32, vector<2xi8> -> vector<4xi8>

// 2:4 sparsity, 16-bit elements, 4-bit indices, repeat factor of 64.
%res = nvvm.sparse.decompress %metadata, %compdata idx_size = 4 num_tgt = 4
    : vector<16xi32>, vector<128xi16> -> vector<256xi16>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-spdecompress)
"""
function sparse_decompress(
    metadata::Value,
    compressed_data::Value;
    data::IR.Type,
    idxSize,
    numTgt,
    location=Location(),
)
    op_ty_results = IR.Type[data,]
    operands = Value[metadata, compressed_data]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("idxSize", idxSize), NamedAttribute("numTgt", numTgt)
    ]

    return create_operation(
        "nvvm.sparse.decompress",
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
`sqrt_approx`

Computes a fast approximation of the square root of the input value
(`res = sqrt(src)`). The maximum relative error over the entire positive
finite range is 2^-23.

The `ftz` attribute, when set, flushes subnormal inputs and results to
sign-preserving zero.

For more information, see PTX ISA:
[sqrt](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-sqrt)
"""
function sqrt_approx(
    src::Value; res=nothing::Union{Nothing,IR.Type}, ftz=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.sqrt.approx",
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
`sqrt`

Compute sqrt(src) and store the result in res.

For more information, see PTX ISA:
[sqrt](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-sqrt)
"""
function sqrt(
    src::Value; res=nothing::Union{Nothing,IR.Type}, rnd, ftz=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("rnd", rnd),]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.sqrt",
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
`stmatrix`

Collectively store one or more matrices across all threads in a warp to the
location indicated by the address operand \$ptr in shared memory.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-store-instruction-stmatrix)
"""
function stmatrix(
    ptr::Value, sources::Vector{Value}; layout, shape, eltType, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[ptr, sources...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("layout", layout),
        NamedAttribute("shape", shape),
        NamedAttribute("eltType", eltType),
    ]

    return create_operation(
        "nvvm.stmatrix",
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
`subf`

The `nvvm.subf` operation performs floating point subtraction of two 
operands.

It supports the same type combinations and modifiers as `nvvm.addf`.
This is equivalent to `nvvm.addf(lhs, -rhs)`.

For more information, see PTX ISA:
- [floating point subtraction](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-sub) 
- [half-precision floating point subtraction](https://docs.nvidia.com/cuda/parallel-thread-execution/#half-precision-floating-point-instructions-sub)
"""
function subf(
    lhs::Value,
    rhs::Value;
    res=nothing::Union{Nothing,IR.Type},
    rnd=nothing,
    sat=nothing,
    ftz=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(rnd) && push!(attributes, NamedAttribute("rnd", rnd))
    !isnothing(sat) && push!(attributes, NamedAttribute("sat", sat))
    !isnothing(ftz) && push!(attributes, NamedAttribute("ftz", ftz))

    return create_operation(
        "nvvm.subf",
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
`bar_warp_sync`

The `nvvm.bar.warp.sync` operation performs barrier synchronization for threads 
within a warp. 

This operation causes the executing thread to wait until all threads corresponding 
to the `mask` operand have executed a `bar.warp.sync` with the same mask value 
before resuming execution.

The `mask` operand specifies the threads participating in the barrier, where each 
bit position corresponds to the thread\'s lane ID within the warp. Only threads with 
their corresponding bit set in the mask participate in the barrier synchronization.

**Important constraints**:
- The behavior is undefined if the executing thread is not included in the mask 
  (i.e., the bit corresponding to the thread\'s lane ID is not set)
- For compute capability sm_6x or below, all threads in the mask must execute 
  the same `bar.warp.sync` instruction in convergence

This operation also guarantees memory ordering among participating threads. 
Threads within the warp that wish to communicate via memory can store to memory, 
execute `bar.warp.sync`, and then safely read values stored by other threads 
in the warp.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar-warp-sync)
"""
function bar_warp_sync(mask::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[mask,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.bar.warp.sync",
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
`tcgen05_alloc`

The `tcgen05.alloc` Op allocates tensor core memory for
the amount specified by `nCols` and writes the destination
address to the `addr` argument. The `nCols` operand specifies the
number of columns to be allocated and it must be a power-of-two
for non-exclusive allocations and a multiple of 32 for exclusive
allocations. The `exclusive` attribute requests an exclusive
allocation and defaults to `false`. When `exclusive` is `true`, the
`.exclusive` variant is emitted, which claims ownership of the
allocation permit. No other allocation may exist at the same time
as an exclusive allocation.
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-alloc-manage-instructions)
"""
function tcgen05_alloc(
    addr::Value, nCols::Value; group=nothing, isExclusive=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[addr, nCols]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(group) && push!(attributes, NamedAttribute("group", group))
    !isnothing(isExclusive) && push!(attributes, NamedAttribute("isExclusive", isExclusive))

    return create_operation(
        "nvvm.tcgen05.alloc",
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
`tcgen05_commit`

The `tcgen05.commit` makes the *mbarrier object*, specified by
the operand `addr`, track the completion of all the prior
async-tcgen05 operations initiated by the executing thread.
The multicast variants allow signaling on the *mbarrier objects*
of multiple CTAs within the cluster. Operand `multicastMask`,
when present, specifies the destination CTAs in the cluster such
that each bit position in the 16-bit or 32-bit `multicastMask` operand
corresponds to the `nvvm.read.ptx.sreg.ctaid` of the destination CTA.
When present, the `smem_a_read` attribute restricts tracking to
shared-memory reads of matrix A performed by prior `tcgen05.mma`
operations.
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen-async-sync-operations-commit)
"""
function tcgen05_commit(
    addr::Value,
    multicastMask=nothing::Union{Nothing,Value};
    group=nothing,
    smem_a_read=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(multicastMask) && push!(operands, multicastMask)
    !isnothing(group) && push!(attributes, NamedAttribute("group", group))
    !isnothing(smem_a_read) && push!(attributes, NamedAttribute("smem_a_read", smem_a_read))

    return create_operation(
        "nvvm.tcgen05.commit",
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
`tcgen05_cp`

Instruction tcgen05.cp initiates an asynchronous copy operation from
shared memory to the location specified by the address operand `taddr`
in the Tensor Memory. The 64-bit register operand `smem_desc` specifies
the matrix descriptor representing the source matrix in the shared memory
that needs to be copied.

# Example
```mlir
  nvvm.tcgen05.cp %taddr, %smem_desc, shape = shape_64x128b
    group = <cta_2> multicast = warpx2_01_23
    source_format = #nvvm.tcgen05_cp_src_fmt<b6x16_p32>
```
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tensorcore-5th-generation-instructions-tcgen05-cp)
"""
function tcgen05_cp(
    taddr::Value,
    smem_desc::Value;
    shape,
    group=nothing,
    multicast=nothing,
    srcFormat=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[taddr, smem_desc]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("shape", shape),]
    !isnothing(group) && push!(attributes, NamedAttribute("group", group))
    !isnothing(multicast) && push!(attributes, NamedAttribute("multicast", multicast))
    !isnothing(srcFormat) && push!(attributes, NamedAttribute("srcFormat", srcFormat))

    return create_operation(
        "nvvm.tcgen05.cp",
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
`tcgen05_dealloc`

The `tcgen05.dealloc` Op de-allocates the tensor core memory
specified by `tmemAddr`, which must be from a previous tensor
memory allocation. The `nCols` operand specifies the number
of columns to be de-allocated, and it must be a power-of-two
for non-exclusive deallocations and a multiple of 32 for exclusive
deallocations. The `exclusive` attribute defaults to `false`. When
`exclusive` is `true`, the `.exclusive` variant is emitted. Memory
must be deallocated with `exclusive` if and only if it was allocated
with `exclusive`.
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-alloc-manage-instructions)
"""
function tcgen05_dealloc(
    taddr::Value, nCols::Value; group=nothing, isExclusive=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[taddr, nCols]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(group) && push!(attributes, NamedAttribute("group", group))
    !isnothing(isExclusive) && push!(attributes, NamedAttribute("isExclusive", isExclusive))

    return create_operation(
        "nvvm.tcgen05.dealloc",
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
`tcgen05_fence`

The `tcgen05.fence<before>` orders all prior async tcgen05 operations
with respect to the subsequent tcgen05 and execution ordering operations.
The `tcgen05.fence<after>` orders all subsequent async tcgen05 operations
with respect to the prior tcgen05 and execution ordering operations.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tensorcore-5th-generation-instructions-tcgen05-fence)
"""
function tcgen05_fence(; kind, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]

    return create_operation(
        "nvvm.tcgen05.fence",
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
`tcgen05_ld`

Instruction `tcgen05.ld` asynchronously loads data from the Tensor Memory at
the location specified by the 32-bit address operand `tmemAddr` into the
destination register `res`, collectively across all threads of the warps.

The `shape` and the `num` attribute together determines the total
dimension of the data which is loaded from the Tensor Memory. The `shape`
attribute indicates the base dimension of data to be accessed as described
in the Data Movement Shape. The `num` attribute indicates the repeat
factor on the base dimension resulting in the total dimension of the data
that is accessed.

The shape `16x32bx2` performs two accesses into Tensor Memory of the shape
`16x32b`. The base address of the first access is specified by `tmemAddr`
and the base address of the second access is specified by
`tmemAddr + offset`, where `offset` is an immediate argument.

The unit attribute `pack` can be used to pack two 16-bit
elements from adjacent columns into a single 32-bit element during the load.

The following table describes the size of the vector for various combinations
of `num` and `shape` attributes:
```
|=====================================================================|
| num/shape      |     16x32bx2/16x64b/32x32b |  16x128b   | 16x256b  |
|=====================================================================|
| x1             |          1                 |    2       |    4     |
| x2             |          2                 |    4       |    8     |
| x4             |          4                 |    8       |    16    |
| x8             |          8                 |    16      |    32    |
| x16            |          16                |    32      |    64    |
| x32            |          32                |    64      |    128   |
| x64            |          64                |    128     |    NA    |
| x128           |          128               |    NA      |    NA    |
|=====================================================================|
```

# Example
```mlir
  nvvm.tcgen05.ld %tmemAddr, %offset pack
    shape = shape_16x32bx2 : vector<2xi32>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions-tcgen05-st)
"""
function tcgen05_ld(
    tmemAddr::Value,
    offset=nothing::Union{Nothing,Value};
    res::IR.Type,
    pack=nothing,
    shape,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[tmemAddr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("shape", shape),]
    !isnothing(offset) && push!(operands, offset)
    !isnothing(pack) && push!(attributes, NamedAttribute("pack", pack))

    return create_operation(
        "nvvm.tcgen05.ld",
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
`tcgen05_ld_red`

Instruction `tcgen05.ld.red` asynchronously loads data from the Tensor
Memory at the location specified by the 32-bit address operand `addr` into
the destination register `data`, collectively across all threads of the
warp. The operation also performs reduction operation specified by `op` on
the loaded data across columns in each lane and stored into `redVal`

The `shape` and the `num` attribute together determines the total
dimension of the data which is loaded from the Tensor Memory. The `shape`
attribute indicates the base dimension of data to be accessed as described
in the Data Movement Shape. The `num` attribute indicates the repeat
factor on the base dimension resulting in the total dimension of the data
that is accessed.

The shape `16x32bx2` performs two accesses into Tensor Memory of the shape
`16x32b`. The base address of the first access is specified by `addr`
and the base address of the second access is specified by
`addr + offset`, where `offset` is an immediate argument.

The following table describes the size of the vector for various combinations
of `num` and `shape` attributes:
```
|=============================================|
| num/shape      |     16x32bx2/32x32b        |
|=============================================|
| x2             |             2              |
| x4             |             4              |
| x8             |             8              |
| x16            |             16             |
| x32            |             32             |
| x64            |             64             |
| x128           |             128            |
|=============================================|
```

# Example
```mlir
  %data, %redval = nvvm.tcgen05.ld.red min %addr, %offset
    shape = shape_16x32bx2 : vector<2xi32>, i32

  %data, %redval = nvvm.tcgen05.ld.red min %addr
    shape = shape_32x32b : vector<2xf32>, f32
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions-tcgen05-ld)
"""
function tcgen05_ld_red(
    addr::Value,
    offset=nothing::Union{Nothing,Value};
    data::IR.Type,
    redVal::IR.Type,
    shape,
    op,
    abs=nothing,
    nan=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[data, redVal]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("shape", shape), NamedAttribute("op", op)]
    !isnothing(offset) && push!(operands, offset)
    !isnothing(abs) && push!(attributes, NamedAttribute("abs", abs))
    !isnothing(nan) && push!(attributes, NamedAttribute("nan", nan))

    return create_operation(
        "nvvm.tcgen05.ld.red",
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
`tcgen05_ld_red_spcompress`

The `nvvm.tcgen05.ld.red.spcompress` op models both the
`tcgen05.ld.spcompress` and the `tcgen05.ld.red.spcompress` instructions.
It asynchronously loads `32x32b.num` f32 elements from the Tensor Memory at
the location specified by the 32-bit address operand `addr`, collectively
across all threads of the warp, and compresses them in-line using the 2:4
structured sparsity pattern: two out of every four loaded elements are
returned in `data`, and their 2-bit indices are returned in `metadata`.

The two elements kept from each group of four are selected by the row
operation `op` (`min` or `max`). If `abs` is true, the elements are compared
by their absolute values. NaN elements are always preserved.

If the optional result `redVal` is present, the op lowers to
`tcgen05.ld.red.spcompress`: the loaded elements are additionally reduced
across columns in each lane with the same operation `op`, and the result is
returned in `redVal`. If `abs` is true, the absolute values are used for the
reduction as well. `nan` only applies to the reduction, so it requires
`redVal`; the compression always preserves NaN elements.

The repeat factor `num` is inferred from the length of `data`, and
`metadata` must occupy `ceil(num / 32)` 32-bit registers. A single register
may be either `i32` or `vector<1xi32>`:
```
|==============================================|
| num   |  data            |  metadata         |
|==============================================|
| x4    |  vector<2xf32>   |  i32              |
| x8    |  vector<4xf32>   |  i32              |
| x16   |  vector<8xf32>   |  i32              |
| x32   |  vector<16xf32>  |  i32              |
| x64   |  vector<32xf32>  |  vector<2xi32>    |
| x128  |  vector<64xf32>  |  vector<4xi32>    |
|==============================================|
```

All the threads in the warp must specify the same value of `addr`, which
must be the base address of the collective load operation.

# Example
```mlir
  // tcgen05.ld.spcompress
  %metadata, %data = nvvm.tcgen05.ld.red.spcompress max %addr abs = true
    : i32, vector<2xf32>

  // tcgen05.ld.red.spcompress
  %metadata, %data, %redval = nvvm.tcgen05.ld.red.spcompress min %addr
    abs = true nan = true : vector<2xi32>, vector<32xf32>, f32
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions-tcgen05-ld)
"""
function tcgen05_ld_red_spcompress(
    addr::Value;
    metadata::IR.Type,
    data::IR.Type,
    redVal=nothing::Union{Nothing,IR.Type},
    op,
    abs=nothing,
    nan=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[metadata, data]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("op", op),]
    !isnothing(redVal) && push!(op_ty_results, redVal)
    !isnothing(abs) && push!(attributes, NamedAttribute("abs", abs))
    !isnothing(nan) && push!(attributes, NamedAttribute("nan", nan))

    return create_operation(
        "nvvm.tcgen05.ld.red.spcompress",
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
`tcgen05_mma_block_scale_decompress_b`

The `tcgen05.mma.block_scale.decompress_b` operation is similar to
`tcgen05.mma.decompress_b`, but with block scaling support for the A and B
matrices.

```
D = (A * scale_a)  * (B * scale_b)`      // if `enableInputD` is false
D = (A * scale_a)  * (B * scale_b) + D`
```

where:
- A is an M x (K / 2) matrix in tensor memory or described using shared memory descriptor
- B is a `K x N` matrix described using shared memory descriptor
- D is an `M x N` accumulator matrix in tensor memory
- `scale_a` and `scale_b` are matrices in tensor memory used to scale `A` and `B` respectively

The `shared memory descriptor` can be generated using `tcgen05.mma_smem_desc` Op

- `idesc` is a 32-bit value representing the [Instruction Descriptor](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instruction-descriptor)

- `decompressBMetadata` is a decompress metadata of B matrix

Default Attributes:
- `blockScale` specifies the block scaling granularity

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma)
"""
function tcgen05_mma_block_scale_decompress_b(
    matrixD::Value,
    matrixA::Value,
    matrixB::Value,
    idesc::Value,
    enableInputD::Value,
    scaleA::Value,
    scaleB::Value,
    decompressBMetadata::Value;
    ctaGroup,
    blockScale=nothing,
    collectorOpA=nothing,
    collectorOpB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        matrixD, matrixA, matrixB, idesc, enableInputD, scaleA, scaleB, decompressBMetadata
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("ctaGroup", ctaGroup),]
    !isnothing(blockScale) && push!(attributes, NamedAttribute("blockScale", blockScale))
    !isnothing(collectorOpA) &&
        push!(attributes, NamedAttribute("collectorOpA", collectorOpA))
    !isnothing(collectorOpB) &&
        push!(attributes, NamedAttribute("collectorOpB", collectorOpB))

    return create_operation(
        "nvvm.tcgen05.mma.block_scale.decompress_b",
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
`tcgen05_mma_block_scale`

The `tcgen05.mma.block_scale` operation is an asynchronous tensor core instruction
that performs matrix multiplication, accumulation with block scaling in a
single fused operation. It targets 5th-generation tensor cores, providing
developers with fine-grained control over execution and scheduling.

```
D = (A * scale_a)  * (B * scale_b)`      // if `enableInputD` is false
D = (A * scale_a)  * (B * scale_b) + D`
```

where:
- A is an M x (K / 2) matrix in tensor memory or described using shared memory descriptor
- B is a K x N matrix described using shared memory descriptor
- D is an M x N accumulator matrix in tensor memory
- `scale_a` and `scale_b` are matrices in tensor memory used to scale `A` and `B` respectively

The `shared memory descriptor` can be generated using `tcgen05.mma_smem_desc` Op

- `idesc` is a 32 bit value representing the [Instruction Descriptor](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instruction-descriptor)

Required Attributes:
- `kind` is a Tcgen05MMAKind attribute restricted to mxf8f6f4, mxf4, or mxf4nvf4

- `ctaGroup` specifies CTA group configuration
  * cta_1: MMA will be performed on the current thread\'s CTA
  * cta_2: MMA will be performed on the current thread and it\'s peer CTA

Default Attributes:
- collectorOp is a Tcgen05MMACollectorOp attribute with matrix A as the collector buffer
- collectorOpB is a Tcgen05MMACollectorOp attribute with matrix B as the collector buffer

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma)
"""
function tcgen05_mma_block_scale(
    matrixD::Value,
    matrixA::Value,
    matrixB::Value,
    idesc::Value,
    enableInputD::Value,
    scaleA::Value,
    scaleB::Value;
    kind,
    ctaGroup,
    blockScale=nothing,
    collectorOp=nothing,
    collectorOpB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[matrixD, matrixA, matrixB, idesc, enableInputD, scaleA, scaleB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("kind", kind), NamedAttribute("ctaGroup", ctaGroup)
    ]
    !isnothing(blockScale) && push!(attributes, NamedAttribute("blockScale", blockScale))
    !isnothing(collectorOp) && push!(attributes, NamedAttribute("collectorOp", collectorOp))
    !isnothing(collectorOpB) &&
        push!(attributes, NamedAttribute("collectorOpB", collectorOpB))

    return create_operation(
        "nvvm.tcgen05.mma.block_scale",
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
`tcgen05_mma_decompress_b`

The `tcgen05.mma.decompress_b` operation is an asynchronous tensor core
instruction that decompresses the B matrix and performs matrix
multiplication, accumulation in a single fused operation. It targets
5th-generation tensor cores, providing developers with fine-grained
control over execution and scheduling.

```
D = A * B                            // if `enableInputD` is false
D = A * B + D                        // otherwise
```

where:
- A is an `M x K` matrix in tensor memory or described using shared memory descriptor
- B is a `K x N` matrix described using shared memory descriptor
- D is an `M x N` accumulator matrix in tensor memory

The `shared memory descriptor` can be generated using `tcgen05.mma_smem_desc` Op

- `idesc` is a 32-bit value representing the [Instruction Descriptor](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instruction-descriptor)

- `decompressBMetadata` is a decompress metadata of B matrix

Optional Operands:
- `disableOutputLane` is a vector mask for selective output
  * vector<4 x i32> when ctaGroup is CTA_1
  * vector<8 x i32> when ctaGroup is CTA_2

Required Attributes:
- `ctaGroup` specifies CTA group configuration
  * cta_1: MMA will be performed on the current thread\'s CTA
  * cta_2: MMA will be performed on the current thread and it\'s peer CTA

Default Attributes:
- collectorOpA is a Tcgen05MMACollectorOp attribute with matrix A as the collector buffer
- collectorOpB is a Tcgen05MMACollectorOp attribute with matrix B as the collector buffer

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma)
"""
function tcgen05_mma_decompress_b(
    matrixD::Value,
    matrixA::Value,
    matrixB::Value,
    idesc::Value,
    enableInputD::Value,
    decompressBMetadata::Value,
    disableOutputLane=nothing::Union{Nothing,Value};
    ctaGroup,
    collectorOpA=nothing,
    collectorOpB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[matrixD, matrixA, matrixB, idesc, enableInputD, decompressBMetadata]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("ctaGroup", ctaGroup),]
    !isnothing(disableOutputLane) && push!(operands, disableOutputLane)
    !isnothing(collectorOpA) &&
        push!(attributes, NamedAttribute("collectorOpA", collectorOpA))
    !isnothing(collectorOpB) &&
        push!(attributes, NamedAttribute("collectorOpB", collectorOpB))

    return create_operation(
        "nvvm.tcgen05.mma.decompress_b",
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
`tcgen05_mma`

The `tcgen05.mma` operation is an asynchronous tensor core instruction that
performs matrix multiplication, accumulation in a single fused operation. It
targets 5th-generation tensor cores, providing developers with fine-grained
control over execution and scheduling.

```
D = A * B + (D * 2^ -scaleInputD)    // if `scaleInputD` is provided
D = A * B                            // if `enableInputD` is false
D = A * B + D                        // otherwise
```

where:
- A is an `M x K` matrix in tensor memory or described using shared memory descriptor
- B is a `K x N` matrix described using shared memory descriptor
- D is an `M x N` accumulator matrix in tensor memory

The `shared memory descriptor` can be generated using `tcgen05.mma_smem_desc` Op

- idesc is a 32-bit value representing the [Instruction Descriptor](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instruction-descriptor)

Optional Operands:
- `scaleInputD` is an Immediate value operand used for scaling D matrix by 2 ^ (-scaleInputD). The valid range is [0, 15]

- `disableOutputLane` is a vector mask for selective output
  * vector<4 x i32> when ctaGroup is CTA_1
  * vector<8 x i32> when ctaGroup is CTA_2

Required Attributes:
- `kind` is a Tcgen05MMAKind attribute

- `ctaGroup` specifies CTA group configuration
  * cta_1: MMA will be performed on the current thread\'s CTA
  * cta_2: MMA will be performed on the current thread and it\'s peer CTA

Default Attributes:
- collectorOp is a Tcgen05MMACollectorOp attribute with matrix A as the collector buffer
- collectorOpB is a Tcgen05MMACollectorOp attribute with matrix B as the collector buffer

- `aShift` shifts the rows of the A matrix down by one row and can only be
   applied if A is in tensor memory

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma)
"""
function tcgen05_mma(
    matrixD::Value,
    matrixA::Value,
    matrixB::Value,
    idesc::Value,
    enableInputD::Value,
    scaleInputD=nothing::Union{Nothing,Value};
    disableOutputLane=nothing::Union{Nothing,Value},
    kind,
    ctaGroup,
    collectorOp=nothing,
    collectorOpB=nothing,
    aShift=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[matrixD, matrixA, matrixB, idesc, enableInputD]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("kind", kind), NamedAttribute("ctaGroup", ctaGroup)
    ]
    !isnothing(scaleInputD) && push!(operands, scaleInputD)
    !isnothing(disableOutputLane) && push!(operands, disableOutputLane)
    push!(
        attributes,
        operandsegmentsizes([
            1, 1, 1, 1, 1, Int(!isnothing(scaleInputD)), Int(!isnothing(disableOutputLane))
        ]),
    )
    !isnothing(collectorOp) && push!(attributes, NamedAttribute("collectorOp", collectorOp))
    !isnothing(collectorOpB) &&
        push!(attributes, NamedAttribute("collectorOpB", collectorOpB))
    !isnothing(aShift) && push!(attributes, NamedAttribute("aShift", aShift))

    return create_operation(
        "nvvm.tcgen05.mma",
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
`tcgen05_mma_sp_block_scale`

The `tcgen05.mma.sp.block_scale` operation is an asynchronous tensor core
instruction that performs matrix multiplication, accumulation with block
scaling, and sparse `A` matrix in a single fused operation. It targets
5th-generation tensor cores, providing developers with fine-grained control
over execution, and scheduling.

```
D = (A * scale_a)  * (B * scale_b)      // if `enableInputD` is specified
D = (A * scale_a)  * (B * scale_b) + D  // otherwise
```

where:
- A is an M x (K / 2) matrix in tensor memory or described using shared memory descriptor
- B is a K x N matrix described using shared memory descriptor
- D is an M x N accumulator matrix in tensor memory
- `scale_a` and `scale_b` are matrices in tensor memory used to scale `A` and `B` respectively

Other attributes and operands are similar to that of tcgen05.mma.block_scale Op

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma-sp)
"""
function tcgen05_mma_sp_block_scale(
    matrixD::Value,
    matrixA::Value,
    matrixB::Value,
    idesc::Value,
    enableInputD::Value,
    sparseMetadata::Value,
    scaleA::Value,
    scaleB::Value;
    kind,
    ctaGroup,
    blockScale=nothing,
    collectorOp=nothing,
    collectorOpB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        matrixD, matrixA, matrixB, idesc, enableInputD, sparseMetadata, scaleA, scaleB
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("kind", kind), NamedAttribute("ctaGroup", ctaGroup)
    ]
    !isnothing(blockScale) && push!(attributes, NamedAttribute("blockScale", blockScale))
    !isnothing(collectorOp) && push!(attributes, NamedAttribute("collectorOp", collectorOp))
    !isnothing(collectorOpB) &&
        push!(attributes, NamedAttribute("collectorOpB", collectorOpB))

    return create_operation(
        "nvvm.tcgen05.mma.sp.block_scale",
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
`tcgen05_mma_sp`

The `tcgen05.mma.sp` operation is an asynchronous tensor core instruction
that performs matrix multiplication, accumulation with sparse `A` matrix in
a single fused operation. It targets 5th-generation tensor cores, providing
developers with fine-grained control over execution and scheduling.

```
D = A * B + (D * 2^ -scaleInputD)    // if `scaleInputD` is provided
D = A * B                            // if `enableInputD` is false
D = A * B + D                        // otherwise
```

where:
- A is an `M x (K / 2)` matrix in tensor memory or described using shared memory descriptor
- B is a `K x N` matrix described using shared memory descriptor
- D is an `M x N` accumulator matrix in tensor memory
- sparseMetadata located in tensor memory specifies the mapping of the `K / 2`
non-zero elements to the K elements before performing the MMA operation

Other attributes and operands are similar to that of tcgen05.mma Op

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma-sp)
"""
function tcgen05_mma_sp(
    matrixD::Value,
    matrixA::Value,
    matrixB::Value,
    idesc::Value,
    enableInputD::Value,
    sparseMetadata::Value,
    scaleInputD=nothing::Union{Nothing,Value};
    disableOutputLane=nothing::Union{Nothing,Value},
    kind,
    ctaGroup,
    collectorOp=nothing,
    collectorOpB=nothing,
    aShift=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[matrixD, matrixA, matrixB, idesc, enableInputD, sparseMetadata]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("kind", kind), NamedAttribute("ctaGroup", ctaGroup)
    ]
    !isnothing(scaleInputD) && push!(operands, scaleInputD)
    !isnothing(disableOutputLane) && push!(operands, disableOutputLane)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            1,
            1,
            1,
            1,
            Int(!isnothing(scaleInputD)),
            Int(!isnothing(disableOutputLane)),
        ]),
    )
    !isnothing(collectorOp) && push!(attributes, NamedAttribute("collectorOp", collectorOp))
    !isnothing(collectorOpB) &&
        push!(attributes, NamedAttribute("collectorOpB", collectorOpB))
    !isnothing(aShift) && push!(attributes, NamedAttribute("aShift", aShift))

    return create_operation(
        "nvvm.tcgen05.mma.sp",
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
`tcgen05_mma_ws`

The `tcgen05.mma.ws` operation is an asynchronous tensor core instruction
that performs weight stationary convolution matrix multiplication, accumulation
in a single fused operation. It targets 5th-generation tensor cores, providing
developers with fine-grained control over execution, and scheduling.

```
D = A * B`      // if `enableInputD` is false
D = A * B + D`  // otherwise
```

where:
- A is an `M x K` matrix in tensor memory or described using shared memory descriptor
- B is a `K x N` matrix described using shared memory descriptor
- D is an `M x N` accumulator matrix in tensor memory

The `shared memory descriptor` can be generated using `tcgen05.mma_smem_desc` Op

- idesc is a 32-bit value representing the [Instruction Descriptor](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instruction-descriptor)

Optional Operands:
- zeroColMask is a 64 bit value representing the [Zero-column mask descriptor](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-zero-column-mask-descriptor)

Required Attributes:
- `kind` is a Tcgen05MMAKind attribute

Default Valued Attributes:
- collectorBBuffer specifies collector buffer for matrix B: b0 (default), b1, b2, b3

- collectorOp is a Tcgen05MMACollectorOp attribute with matrix B as the collector buffer

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma-ws)
"""
function tcgen05_mma_ws(
    matrixD::Value,
    matrixA::Value,
    matrixB::Value,
    idesc::Value,
    enableInputD::Value,
    zeroColMask=nothing::Union{Nothing,Value};
    kind,
    collectorBBuffer=nothing,
    collectorOp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[matrixD, matrixA, matrixB, idesc, enableInputD]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]
    !isnothing(zeroColMask) && push!(operands, zeroColMask)
    !isnothing(collectorBBuffer) &&
        push!(attributes, NamedAttribute("collectorBBuffer", collectorBBuffer))
    !isnothing(collectorOp) && push!(attributes, NamedAttribute("collectorOp", collectorOp))

    return create_operation(
        "nvvm.tcgen05.mma.ws",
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
`tcgen05_mma_ws_sp`

The `tcgen05.mma.ws.sp` operation is an asynchronous tensor core instruction
that performs weight stationary convolution matrix multiplication, accumulation
with sparse `A` matrix in a single fused operation. It targets 5th-generation
tensor cores, providing developers with fine-grained control over execution,
and scheduling.

```
D = A * B`      // if `enableInputD` is false
D = A * B + D`  // otherwise
```

where:
- A is an M x (K / 2) matrix in memory or descriptor format
- B is a K x N matrix
- D is an M x N accumulator matrix
- sparseMetadata located in tensor memory specifies the mapping of the `K / 2`
non-zero elements to the K elements before performing the MMA operation

Other attributes and operands are similar to that of tcgen05.mma.ws Op

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-mma-instructions-mma-ws-sp)
"""
function tcgen05_mma_ws_sp(
    matrixD::Value,
    matrixA::Value,
    matrixB::Value,
    idesc::Value,
    enableInputD::Value,
    sparseMetadata::Value,
    zeroColMask=nothing::Union{Nothing,Value};
    kind,
    collectorBBuffer=nothing,
    collectorOp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[matrixD, matrixA, matrixB, idesc, enableInputD, sparseMetadata]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]
    !isnothing(zeroColMask) && push!(operands, zeroColMask)
    !isnothing(collectorBBuffer) &&
        push!(attributes, NamedAttribute("collectorBBuffer", collectorBBuffer))
    !isnothing(collectorOp) && push!(attributes, NamedAttribute("collectorOp", collectorOp))

    return create_operation(
        "nvvm.tcgen05.mma.ws.sp",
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
`tcgen05_mma_smem_desc`

The `nvvm.tcgen05.mma_smem_desc` constructs a Shared Memory descriptor
for tcgen05.mma. This descriptor is a 64-bit value which describes the
properties of multiplicand matrix in shared memory including its location
in the shared memory of the current CTA.

```
+-----------+------+------------------------------------------------------+
| Bit-field | Size | Description                                          |
+-----------+------+------------------------------------------------------+
| 0-14      | 15   | Matrix start address                                 |
| 15        | 1    | Reserved                                             |
| 16-30     | 15   | Leading dim relative-offset (or) absolute-address    |
| 31        | 1    | Reserved                                             |
| 32-45     | 14   | Stride dimension byte offset                         |
| 46-48     | 3    | Fixed constant value of 0b001                        |
| 49-51     | 3    | Matrix base offset                                   |
| 52        | 1    | Leading dimension stride mode:                       |
|           |      |   0: byte offset relative                            |
|           |      |   1: byte address absolute                           |
| 53-60     | 8    | Fixed constant value of 0xb00000000                  |
| 61-63     | 3    | Swizzling mode:                                      |
|           |      |   0: No swizzling                                    |
|           |      |   1: 128-Byte with 32B atomic swizzling              |
|           |      |   2: 128-Byte swizzling                              |
|           |      |   4: 64-Byte swizzling                               |
|           |      |   6: 32-Byte swizzling                               |
|           |      |   (Values 3, 5 and 7 are invalid)                    |
+-----------+------+------------------------------------------------------+    
```

The start, leading, and stride operands are encoded values in 16-byte
units; the four lowest bits of the byte address are omitted. The two
address-bearing fields preserve 15 bits independently of the
compilation target for family portability across targets with more
than 256 KiB of shared memory. On Blackwell, bits 14 and 30 are
reserved, but valid addresses leave them clear, so the emitted
descriptors are unchanged.

# Example
```mlir
  %desc = nvvm.tcgen05.mma_smem_desc (%startAddr, %leadingDimOffset, %strideDimOffset,
                                      %baseOffset, %leadingDimMode, %swizzleMode) : (i32, i32, i32, i8, i1, i8) -> i64
```
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-shared-memory-descriptor)
"""
function tcgen05_mma_smem_desc(
    startAddr::Value,
    leadingDimOffset::Value,
    strideDimOffset::Value,
    baseOffset::Value,
    leadingDimMode::Value,
    swizzleMode::Value;
    res=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        startAddr,
        leadingDimOffset,
        strideDimOffset,
        baseOffset,
        leadingDimMode,
        swizzleMode,
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.tcgen05.mma_smem_desc",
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
`tcgen05_relinquish_alloc_permit`

The `tcgen05.relinquish_alloc_permit` Op specifies that the CTA
of the executing thread is relinquishing the right to allocate
Tensor Memory. So, it is illegal for a CTA to perform `tcgen05.alloc`
after any of its constituent threads execute `tcgen05.relinquish_alloc_permit`.
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-alloc-manage-instructions)
"""
function tcgen05_relinquish_alloc_permit(; group=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(group) && push!(attributes, NamedAttribute("group", group))

    return create_operation(
        "nvvm.tcgen05.relinquish_alloc_permit",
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
`tcgen05_shift`

The `tcgen05.shift` is an asynchronous instruction which initiates
the shifting of 32-byte elements downwards across all the rows,
except the last, by one row. The operand `taddr` specifies the base
address of the matrix in Tensor Memory whose rows must be down shifted.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions-tcgen05-shift)
"""
function tcgen05_shift(taddr::Value; group=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[taddr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(group) && push!(attributes, NamedAttribute("group", group))

    return create_operation(
        "nvvm.tcgen05.shift",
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
`tcgen05_st`

Instruction `tcgen05.st` asynchronously stores data from the source register `r`
into the Tensor Memory at the location specified by the 32-bit address operand
`tmemAddr`, collectively across all threads of the warps.

The `shape` and the `num` attribute together determines the total dimension of
the data which is stored to the Tensor Memory. The `shape` indicates the base
dimension of data to be accessed. The `num` attribute indicates the repeat
factor on the base dimension resulting in the total dimension of the data that
is accessed.

The shape `16x32bx2` performs two accesses into Tensor Memory of the shape
`16x32b`. The base address of the first access is specified by `tmemAddr`
and the base address of the second access is specified by
`tmemAddr + offset`, where `offset` is an immediate argument.

The unit attribute `unpack` can be used to unpack a 32-bit element
in the register into two 16-bit elements and store them in adjacent columns.

The following table describes the size of the vector for various combinations
of `num` and `shape` attributes:
```
|=====================================================================|
| num/shape      |     16x32bx2/16x64b/32x32b |  16x128b   | 16x256b  |
|=====================================================================|
| x1             |          1                 |    2       |    4     |
| x2             |          2                 |    4       |    8     |
| x4             |          4                 |    8       |    16    |
| x8             |          8                 |    16      |    32    |
| x16            |          16                |    32      |    64    |
| x32            |          32                |    64      |    128   |
| x64            |          64                |    128     |    NA    |
| x128           |          128               |    NA      |    NA    |
|=====================================================================|
```

# Example
```mlir
  nvvm.tcgen05.st %tmemAddr, %val, %offset unpack
    shape = shape_16x32bx2 : vector<2xi32>
```

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions-tcgen05-st)
"""
function tcgen05_st(
    tmemAddr::Value,
    val::Value,
    offset=nothing::Union{Nothing,Value};
    unpack=nothing,
    shape,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[tmemAddr, val]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("shape", shape),]
    !isnothing(offset) && push!(operands, offset)
    !isnothing(unpack) && push!(attributes, NamedAttribute("unpack", unpack))

    return create_operation(
        "nvvm.tcgen05.st",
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
`tcgen05_wait`

The `tcgen05.wait<load>` causes the executing thread to block until
all prior `tcgen05.ld` operations issued by the executing thread
have completed. Similarly, the `tcgen05.wait<store>` causes the executing
thread to block until all prior `tcgen05.st` operations issued by the
executing thread have completed.
[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions-tcgen05-wait)
"""
function tcgen05_wait(; kind, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]

    return create_operation(
        "nvvm.tcgen05.wait",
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
`tensormap_query_alloc_class_large`

The `nvvm.tensormap.query.alloc_class_large` operation queries whether the
tensor allocation class of the tensor-map object at the location specified
by `addr` has been set to `large` (see `nvvm.tensormap.replace`).

- `res`: An `i1` that is `true` only if the allocation class of the
  tensor-map object has been set to `large`.
- `addr`: A pointer to the tensor-map object. It must be a generic, global,
  shared::cta, or const pointer. If `in_param_space` is specified, `addr`
  must be a generic pointer and is interpreted as referring to the
  parameter state space.

[For more information, see PTX ISA.](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-tensormap-query-alloc-class-large)
"""
function tensormap_query_alloc_class_large(
    addr::Value;
    res=nothing::Union{Nothing,IR.Type},
    in_param_space=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(in_param_space) &&
        push!(attributes, NamedAttribute("in_param_space", in_param_space))

    return create_operation(
        "nvvm.tensormap.query.alloc_class_large",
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
`tensormap_replace_alloc_class`

The `nvvm.tensormap.replace.alloc_class` operation sets the tensor
allocation class of the tensor-map object at the location specified by
`addr` to `alloc_class`, without modifying any other field of the
tensor-map object.

- `alloc_class`: The new allocation class of the tensor-map object. It must
  be either `small` or `large`.
- `addr`: A pointer to the tensor-map object. It must be a global or
  shared::cta pointer.

To set the allocation class along with a new global address, use
`nvvm.tensormap.replace` with the `global_address` field instead.

[For more information, see PTX ISA.](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-tensormap-replace)
"""
function tensormap_replace_alloc_class(addr::Value; alloc_class, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("alloc_class", alloc_class),]

    return create_operation(
        "nvvm.tensormap.replace.alloc_class",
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
`tensormap_replace`

The `nvvm.tensormap.replace` replaces the specified field of the tensor-map 
object at the location specified by `addr` with a new value (specified by 
`new_value` or `new_value_attr`).

The `field` argument specifies the field of the tensor-map object to 
replace.

`new_value` is an `i32`/`i64` argument that specifies the new value to 
replace the `field` with for the `global_address`, `rank`, `box_dim`, 
`global_dim`, `global_stride`, and `element_stride` fields. It must be an 
`i64` for the `global_address` and `global_stride` fields and `i32` for the 
remaining fields.

For `rank`, `new_value` must be one less than the desired tensor rank as 
this field uses zero-based numbering.

`new_value_attr` is an attribute that specifies the new value to replace 
the `field` with for the `elemtype`, `interleave_layout`, `swizzle_mode`, 
`swizzle_atomicity`, and `fill_mode` fields. It takes the place of 
`new_value` for these fields. It must be a valid attribute corresponding to 
the `field` type.

The ordinal `ord` is an immediate integer argument that specifies the 
ordinal of the `field` across the tensor which needs to be replaced and is 
required only for the `box_dim`, `global_dim`, `global_stride`, and 
`element_stride` fields.

The optional `alloc_class` modifier specifies the tensor allocation class
of the tensor-map object to be set along with the new address and is
supported only for the `global_address` field. When it is omitted, the
allocation class is set to `small`. To set only the allocation class, use
`nvvm.tensormap.replace.alloc_class`.

[For more information, see PTX ISA.](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-tensormap-replace)
"""
function tensormap_replace(
    addr::Value,
    new_value=nothing::Union{Nothing,Value};
    field,
    ord=nothing,
    new_value_attr=nothing,
    alloc_class=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[addr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("field", field),]
    !isnothing(new_value) && push!(operands, new_value)
    !isnothing(ord) && push!(attributes, NamedAttribute("ord", ord))
    !isnothing(new_value_attr) &&
        push!(attributes, NamedAttribute("new_value_attr", new_value_attr))
    !isnothing(alloc_class) && push!(attributes, NamedAttribute("alloc_class", alloc_class))

    return create_operation(
        "nvvm.tensormap.replace",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function read_ptx_sreg_tid_x(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.tid.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_tid_y(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.tid.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_tid_z(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.tid.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_total_smem_size(;
    res=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.read.ptx.sreg.total.smem.size",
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
`vote_sync`

The `vote.sync` op will cause executing thread to wait until all non-exited
threads corresponding to membermask have executed `vote.sync` with the same
qualifiers and same membermask value before resuming execution.

The vote operation kinds are:
- `any`: True if source predicate is True for some thread in membermask.
- `all`: True if source predicate is True for all non-exited threads in
  membermask. 
- `uni`: True if source predicate has the same value in all non-exited
  threads in membermask.
- `ballot`: In the ballot form, the destination result is a 32 bit integer.
  In this form, the predicate from each thread in membermask are copied into
  the corresponding bit position of the result, where the bit position
  corresponds to the thread\'s lane id.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-vote-sync)
"""
function vote_sync(
    mask::Value, pred::Value; res=nothing::Union{Nothing,IR.Type}, kind, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[mask, pred]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]
    !isnothing(res) && push!(op_ty_results, res)

    return create_operation(
        "nvvm.vote.sync",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function wmma_load(
    ptr::Value,
    stride::Value;
    res::IR.Type,
    m,
    n,
    k,
    layout,
    eltype,
    frag,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr, stride]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("m", m),
        NamedAttribute("n", n),
        NamedAttribute("k", k),
        NamedAttribute("layout", layout),
        NamedAttribute("eltype", eltype),
        NamedAttribute("frag", frag),
    ]

    return create_operation(
        "nvvm.wmma.load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function wmma_mma(
    args::Vector{Value};
    res::IR.Type,
    m,
    n,
    k,
    layoutA,
    layoutB,
    eltypeA,
    eltypeB,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[args...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("m", m),
        NamedAttribute("n", n),
        NamedAttribute("k", k),
        NamedAttribute("layoutA", layoutA),
        NamedAttribute("layoutB", layoutB),
        NamedAttribute("eltypeA", eltypeA),
        NamedAttribute("eltypeB", eltypeB),
    ]

    return create_operation(
        "nvvm.wmma.mma",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function wmma_store(
    ptr::Value,
    args::Vector{Value},
    stride::Value;
    m,
    n,
    k,
    layout,
    eltype,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[ptr, args..., stride]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("m", m),
        NamedAttribute("n", n),
        NamedAttribute("k", k),
        NamedAttribute("layout", layout),
        NamedAttribute("eltype", eltype),
    ]

    return create_operation(
        "nvvm.wmma.store",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function read_ptx_sreg_nwarpid(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.nwarpid",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_warpid(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.warpid",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

function read_ptx_sreg_warpsize(;
    res=nothing::Union{Nothing,IR.Type}, range=nothing, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(res) && push!(op_ty_results, res)
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return create_operation(
        "nvvm.read.ptx.sreg.warpsize",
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
`wgmma_fence_aligned`

Enforce an ordering of register accesses between warpgroup level matrix 
multiplication and other operations. 

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-fence)
"""
function wgmma_fence_aligned(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.wgmma.fence.aligned",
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
`wgmma_commit_group_sync_aligned`

Commits all prior uncommitted warpgroup level matrix multiplication operations.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-commit-group)
"""
function wgmma_commit_group_sync_aligned(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return create_operation(
        "nvvm.wgmma.commit.group.sync.aligned",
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
`wgmma_mma_async`

The warpgroup (128 threads) level matrix multiply and accumulate operation 
has either of the following forms, where matrix D is called accumulator:
  D = A * B + D
  D = A * B, where the input from accumulator D is disabled.

Supported shapes:  
```
|--------------|--------------|------------|--------------|---------------|
|              |              |            |              |f16+=e4m3*e4m3 |
|              |              |            |              |f16+=e5m2*e5m2 |
|f32+=tf32*tf32|f16+=f16 *f16 | s32+=s8*s8 |s32 += b1 * b1|f16+=e5m2*e4m3 |
|              |f32+=f16 *f16 | s32+=u8*u8 |              |f16+=e4m3*e5m2 |
|              |f32+=bf16*bf16| s32+=u8*u8 |              |f16+=e4m3*e5m2 |
|              |f32+=bf16*bf16| s32+=s8*u8 |              |f32+=e4m3*e4m3 |
|              |              | s32+=u8*s8 |              |f32+=e5m2*e5m2 |
|              |              |            |              |f32+=e4m3*e5m2 |
|              |              |            |              |f32+=e4m3*e5m2 |
|--------------|--------------|------------|--------------|---------------|
|   .m64n8k8   |  .m64n8k16   | .m64n8k32  | .m64n8k256   | .m64n8k32     |
|   .m64n16k8  |  .m64n16k16  | .m64n16k32 | .m64n16k256  | .m64n16k32    |
|   .m64n24k8  |  .m64n24k16  | .m64n24k32 | .m64n24k256  | .m64n24k32    |
|   .m64n32k8  |  .m64n32k16  | .m64n32k32 | .m64n32k256  | .m64n32k32    |
|   .m64n40k8  |  .m64n40k16  | .m64n48k32 | .m64n48k256  | .m64n40k32    |
|   .m64n48k8  |  .m64n48k16  | .m64n64k32 | .m64n64k256  | .m64n48k32    |
|   .m64n56k8  |  .m64n56k16  | .m64n80k32 | .m64n80k256  | .m64n56k32    |
|   .m64n64k8  |  .m64n64k16  | .m64n96k32 | .m64n96k256  | .m64n64k32    |
|   .m64n72k8  |  .m64n72k16  | .m64n112k32| .m64n112k256 | .m64n72k32    |
|   .m64n80k8  |  .m64n80k16  | .m64n128k32| .m64n128k256 | .m64n80k32    |
|   .m64n88k8  |  .m64n88k16  | .m64n144k32| .m64n144k256 | .m64n88k32    |
|   .m64n96k8  |  .m64n96k16  | .m64n160k32| .m64n160k256 | .m64n96k32    |
|   .m64n104k8 |  .m64n104k16 | .m64n176k32| .m64n176k256 | .m64n104k32   |
|   .m64n112k8 |  .m64n112k16 | .m64n192k32| .m64n192k256 | .m64n112k32   |
|   .m64n120k8 |  .m64n120k16 | .m64n208k32| .m64n208k256 | .m64n120k32   |
|   .m64n128k8 |  .m64n128k16 | .m64n224k32| .m64n224k256 | .m64n128k32   |
|   .m64n136k8 |  .m64n136k16 | .m64n240k32| .m64n240k256 | .m64n136k32   |
|   .m64n144k8 |  .m64n144k16 | .m64n256k32| .m64n256k256 | .m64n144k32   |
|   .m64n152k8 |  .m64n152k16 |            |              | .m64n152k32   |
|   .m64n160k8 |  .m64n160k16 |            |              | .m64n160k32   |
|   .m64n168k8 |  .m64n168k16 |            |              | .m64n168k32   |
|   .m64n176k8 |  .m64n176k16 |            |              | .m64n176k32   |
|   .m64n184k8 |  .m64n184k16 |            |              | .m64n184k32   |
|   .m64n192k8 |  .m64n192k16 |            |              | .m64n192k32   |
|   .m64n200k8 |  .m64n200k16 |            |              | .m64n200k32   |
|   .m64n208k8 |  .m64n208k16 |            |              | .m64n208k32   |
|   .m64n216k8 |  .m64n216k16 |            |              | .m64n216k32   |
|   .m64n224k8 |  .m64n224k16 |            |              | .m64n224k32   |
|   .m64n232k8 |  .m64n232k16 |            |              | .m64n232k32   |
|   .m64n240k8 |  .m64n240k16 |            |              | .m64n240k32   |
|   .m64n248k8 |  .m64n248k16 |            |              | .m64n248k32   |
|   .m64n256k8 |  .m64n256k16 |            |              | .m64n256k32   |
|--------------|--------------|------------|--------------|---------------|
```


[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions)
"""
function wgmma_mma_async(
    inouts::Value,
    descriptorA::Value,
    descriptorB::Value;
    results::IR.Type,
    shape,
    typeA,
    typeB,
    typeD,
    scaleD,
    scaleA,
    scaleB,
    layoutA,
    layoutB,
    satfinite=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[results,]
    operands = Value[inouts, descriptorA, descriptorB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("shape", shape),
        NamedAttribute("typeA", typeA),
        NamedAttribute("typeB", typeB),
        NamedAttribute("typeD", typeD),
        NamedAttribute("scaleD", scaleD),
        NamedAttribute("scaleA", scaleA),
        NamedAttribute("scaleB", scaleB),
        NamedAttribute("layoutA", layoutA),
        NamedAttribute("layoutB", layoutB),
    ]
    !isnothing(satfinite) && push!(attributes, NamedAttribute("satfinite", satfinite))

    return create_operation(
        "nvvm.wgmma.mma_async",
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
`wgmma_wait_group_sync_aligned`

Signal the completion of a preceding warpgroup operation.

[For more information, see PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group)
"""
function wgmma_wait_group_sync_aligned(; group, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("group", group),]

    return create_operation(
        "nvvm.wgmma.wait.group.sync.aligned",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

end # nvvm
