# A reference for `PoseidonOptions(choice="measured")`: the results of a function of
# StableHLO ops evaluated on concrete arguments by the StableHLO interpreter of Reactant's
# Julia backend (`Accelerators.JuliaCPU.handle`), with every floating-point value a BigFloat,
# so that each operation is rounded to `POSEIDON_REFERENCE_BITS` bits instead of to its own
# precision and a convert between floating-point types is exact. A tensor of shape
# (d1, ..., dn) is held as a Julia array of size (dn, ..., d1), the layout of the buffer it is
# copied from, so MLIR dimension k of a rank-n tensor is Julia dimension n - k.

const POSEIDON_REFERENCE_BITS = 256

struct PoseidonNoReference <: Exception
    op::String
end

function Base.showerror(io::IO, e::PoseidonNoReference)
    return print(io, "Poseidon has no high-precision evaluation of ", e.op)
end

# The ops whose handler computes in the element types of its operands and results, and so in
# BigFloat. Any other op is refused: some handlers compute in a fixed precision
# (`triangular_solve` calls BLAS) or read the bits of their operands (`reduce_precision`,
# `bitcast_convert`).
const POSEIDON_REFERENCE_OPS = Set([
    "stablehlo.abs",
    "stablehlo.add",
    "stablehlo.and",
    "stablehlo.atan2",
    "stablehlo.broadcast_in_dim",
    "stablehlo.cbrt",
    "stablehlo.ceil",
    "stablehlo.clamp",
    "stablehlo.compare",
    "stablehlo.concatenate",
    "stablehlo.constant",
    "stablehlo.convert",
    "stablehlo.cosine",
    "stablehlo.divide",
    "stablehlo.dot_general",
    "stablehlo.dynamic_update_slice",
    "stablehlo.exponential",
    "stablehlo.exponential_minus_one",
    "stablehlo.floor",
    "stablehlo.fma",
    "stablehlo.iota",
    "stablehlo.is_finite",
    "stablehlo.log",
    "stablehlo.log_plus_one",
    "stablehlo.logistic",
    "stablehlo.maximum",
    "stablehlo.minimum",
    "stablehlo.multiply",
    "stablehlo.negate",
    "stablehlo.not",
    "stablehlo.or",
    "stablehlo.pad",
    "stablehlo.power",
    "stablehlo.reduce",
    "stablehlo.reduce_window",
    "stablehlo.remainder",
    "stablehlo.reshape",
    "stablehlo.reverse",
    "stablehlo.round_nearest_afz",
    "stablehlo.round_nearest_even",
    "stablehlo.rsqrt",
    "stablehlo.select",
    "stablehlo.sign",
    "stablehlo.sine",
    "stablehlo.slice",
    "stablehlo.sqrt",
    "stablehlo.subtract",
    "stablehlo.tan",
    "stablehlo.tanh",
    "stablehlo.transpose",
    "stablehlo.xor",
])

# An op ready to run: its handler's arguments that do not depend on its operands, and the
# slots of its operands and results in the environment.
struct PoseidonStep
    op::Val
    name::String
    operands::Vector{Int}
    attributes::NamedTuple
    results::Tuple
    slots::Vector{Int}
    regions::Vector{Any}
end

struct PoseidonBlock
    arguments::Vector{Int}
    steps::Vector{PoseidonStep}
    returns::Vector{Int}
end

# The type of a result as the handlers take it, `(; eltype, size)`, with BigFloat for a
# floating-point element type.
function poseidon_result(type, name)
    MLIR.IR.istensor(type) || throw(PoseidonNoReference("$name returning $type"))
    T = MLIR.IR.julia_type(eltype(type))
    T <: Union{Bool,Integer,AbstractFloat} ||
        throw(PoseidonNoReference("$name returning $type"))
    S = T <: AbstractFloat ? BigFloat : T
    dims = reverse(size(type))
    return NamedTuple{(:eltype, :size),Tuple{Type{S},typeof(dims)}}((S, dims))
end

function poseidon_attributes(op, name)
    JuliaCPU = Reactant.Accelerators.JuliaCPU
    attributes = (;
        (
            Symbol(String(MLIR.API.mlirIdentifierStr(na.ref.name))) =>
                JuliaCPU.decode_attribute(MLIR.IR.Attribute(na.ref.attribute)) for
            na in (MLIR.IR.getattr(op, i) for i in 1:MLIR.IR.nattrs(op))
        )...
    )
    if name == "stablehlo.compare" &&
        get(attributes, :compare_type, nothing) === :TOTALORDER
        throw(PoseidonNoReference("stablehlo.compare TOTALORDER"))
    elseif name == "stablehlo.constant" && eltype(attributes.value) <: AbstractFloat
        attributes = merge(attributes, (; value=map(BigFloat, attributes.value)))
    end
    return attributes
end

# The steps of `block`, giving each value a slot in `slots`. Throws PoseidonNoReference naming
# the first op that is not in POSEIDON_REFERENCE_OPS.
function poseidon_block(block, slots)
    slot!(value) = get!(slots, value.ref.ptr, length(slots) + 1)
    arguments = [slot!(MLIR.IR.argument(block, i)) for i in 1:MLIR.IR.nargs(block)]
    steps = PoseidonStep[]
    for op in block
        name = MLIR.IR.name(op)
        operands = [slots[MLIR.IR.operand(op, i).ref.ptr] for i in 1:MLIR.IR.noperands(op)]
        if name in ("func.return", "stablehlo.return")
            return PoseidonBlock(arguments, steps, operands)
        end
        name in POSEIDON_REFERENCE_OPS || throw(PoseidonNoReference(name))
        n = MLIR.IR.nresults(op)
        results = Tuple(
            poseidon_result(MLIR.IR.type(MLIR.IR.result(op, i)), name) for i in 1:n
        )
        regions = Any[
            poseidon_block(MLIR.IR.first_block(MLIR.IR.region(op, r)), slots) for
            r in 1:MLIR.IR.nregions(op)
        ]
        push!(
            steps,
            PoseidonStep(
                Val(Symbol(name)),
                name,
                operands,
                poseidon_attributes(op, name),
                results,
                [slot!(MLIR.IR.result(op, i)) for i in 1:n],
                regions,
            ),
        )
    end
    throw(PoseidonNoReference("a block without a terminator"))
end

# `stablehlo.reduce_window` as StableHLO defines it: each input padded with its init value
# (`padding`, and `base_dilations - 1` between elements), then reduced window by window. The
# interpreter's handler skips the padding instead, which is the same only when the init value
# is an identity of the body.
function poseidon_reduce_window(step, operands, regions)
    handle = Reactant.Accelerators.JuliaCPU.handle
    attributes = step.attributes
    n = length(step.results)
    N = ndims(first(operands))
    padding = get(attributes, :padding, zeros(Int, 2, N))
    dilations = get(attributes, :base_dilations, ones(Int, N))
    if any(!iszero, padding) || any(!isone, dilations)
        pad = (;
            edge_padding_low=padding[1, :],
            edge_padding_high=padding[2, :],
            interior_padding=dilations .- 1,
        )
        padded = map(1:n) do i
            x = operands[i]
            dims = ntuple(N) do j
                d = N - j + 1
                s = size(x, j)
                return padding[1, d] +
                       padding[2, d] +
                       (s == 0 ? 0 : (s - 1) * dilations[d] + 1)
            end
            return handle(
                Val(Symbol("stablehlo.pad")),
                (x, operands[n + i]),
                pad,
                ((; eltype=eltype(x), size=dims),),
            )
        end
        operands = (padded..., operands[(n + 1):end]...)
        attributes = merge(
            attributes, (; padding=zeros(Int, 2, N), base_dilations=ones(Int, N))
        )
    end
    return handle(step.op, operands, attributes, step.results, regions)
end

function poseidon_evaluate(block::PoseidonBlock, env, arguments)
    handle = Reactant.Accelerators.JuliaCPU.handle
    foreach((slot, x) -> env[slot] = x, block.arguments, arguments)
    for step in block.steps
        operands = Tuple(env[i] for i in step.operands)
        outs = if isempty(step.regions)
            handle(step.op, operands, step.attributes, step.results)
        else
            regions = Tuple((args...) -> poseidon_evaluate(r, env, args) for r in step.regions)
            if step.name == "stablehlo.reduce_window"
                poseidon_reduce_window(step, operands, regions)
            else
                handle(step.op, operands, step.attributes, step.results, regions)
            end
        end
        outs = length(step.results) == 1 ? (outs,) : outs
        for (slot, value, result) in zip(step.slots, outs, step.results)
            if !(value isa Array{result.eltype} && size(value) == result.size)
                error("$(step.name) gave a $(typeof(value)) of size $(size(value)) for \
                       $(result.eltype) of size $(result.size)")
            end
            env[slot] = value
        end
    end
    return Tuple(env[i] for i in block.returns)
end

# The results of `func`, a func.func, on `args`, arrays of its arguments' types: those of a
# floating-point type in BigFloat. Throws PoseidonNoReference naming the first operation it
# cannot evaluate, before evaluating any.
function poseidon_reference(func, args)
    return setprecision(BigFloat, POSEIDON_REFERENCE_BITS) do
        slots = Dict{Ptr{Cvoid},Int}()
        block = poseidon_block(MLIR.IR.first_block(MLIR.IR.region(func, 1)), slots)
        env = Vector{Any}(undef, length(slots))
        arguments = [
            eltype(arg) <: AbstractFloat ? map(BigFloat, arg) : arg for arg in args
        ]
        return collect(Any, poseidon_evaluate(block, env, arguments))
    end
end
