# Topology-aware device mesh placement using PJRT/IFRT device attributes
# (`coords`, `core_on_chip`, `slice_index`, and `process_index`).

struct _DeviceTopologyInfo
    id::Int64
    coords::Union{Nothing,Vector{Int64}}
    core_on_chip::Int64
    slice_index::Int64
    process_index::Int64
end

function _device_topology_info(device::XLA.AbstractDevice)::_DeviceTopologyInfo
    attrs = XLA.device_attributes(device)
    raw_coords = get(attrs, "coords", nothing)
    coords = raw_coords isa Vector{Int64} ? raw_coords : nothing
    raw_core = get(attrs, "core_on_chip", 0)
    core = raw_core isa Integer ? Int64(raw_core) : Int64(0)
    raw_slice = get(attrs, "slice_index", 0)
    slice = raw_slice isa Integer ? Int64(raw_slice) : Int64(0)
    return _DeviceTopologyInfo(
        Int64(XLA.device_ordinal(device)),
        coords,
        core,
        slice,
        Int64(XLA.process_index(device)),
    )
end

@inline _gray_c4(u::Int, v::Int)::Int = 2 * u + xor(u, v)

"""
    _open_2d_hamiltonian_cycle(rows::Int, cols::Int) -> Vector{Tuple{Int,Int}}

Return a 0-indexed, 1-hop Hamiltonian cycle on an open `rows x cols` grid with
no wrap-around edges. Requires `rows * cols` even when both `rows > 1` and
`cols > 1`.
"""
function _open_2d_hamiltonian_cycle(rows::Int, cols::Int)::Vector{Tuple{Int,Int}}
    rows == 1 && return [(0, c) for c in 0:(cols - 1)]
    cols == 1 && return [(r, 0) for r in 0:(rows - 1)]
    if iseven(cols)
        path = Tuple{Int,Int}[]
        sizehint!(path, rows * cols)
        for r in 0:(rows - 1)
            push!(path, (r, 0))
        end
        for c in 1:(cols - 1)
            if isodd(c)
                for r in (rows - 1):-1:1
                    push!(path, (r, c))
                end
            else
                for r in 1:(rows - 1)
                    push!(path, (r, c))
                end
            end
        end
        for c in (cols - 1):-1:1
            push!(path, (0, c))
        end
        return path
    elseif iseven(rows)
        return [(c, r) for (r, c) in _open_2d_hamiltonian_cycle(cols, rows)]
    else
        throw(ArgumentError("Odd-by-odd $(rows)x$(cols) grid has no Hamiltonian cycle"))
    end
end

function _make_axis_cycle(
    factors::NTuple{3,Int}, num_cores::Int, has_core::Bool
)::Vector{Tuple{NTuple{3,Int},Int}}
    nz = [(d, factors[d]) for d in 1:3 if factors[d] > 1]
    if isempty(nz)
        return has_core ? [((0, 0, 0), c) for c in 0:(num_cores - 1)] : [((0, 0, 0), 0)]
    elseif length(nz) == 1
        d, len = nz[1]
        out = Tuple{NTuple{3,Int},Int}[]
        sizehint!(out, len * (has_core ? num_cores : 1))
        for i in 0:(len - 1)
            coord = ntuple(k -> k == d ? i : 0, 3)
            if has_core
                for c in 0:(num_cores - 1)
                    push!(out, (coord, c))
                end
            else
                push!(out, (coord, 0))
            end
        end
        return out
    elseif length(nz) == 2
        (d0, a), (d1, b) = nz
        out = Tuple{NTuple{3,Int},Int}[]
        sizehint!(out, a * b * (has_core ? num_cores : 1))
        for (u, v) in _open_2d_hamiltonian_cycle(a, b)
            coord = ntuple(k -> k == d0 ? u : (k == d1 ? v : 0), 3)
            if has_core
                for c in 0:(num_cores - 1)
                    push!(out, (coord, c))
                end
            else
                push!(out, (coord, 0))
            end
        end
        return out
    else
        throw(ArgumentError("Expected at most 2 nontrivial physical axes, got $nz"))
    end
end

function _compose_coord(vx::Int, vy::Int, fx::Int, fy::Int, wrap_safe::Bool)::Int
    fx == 1 && return vy
    fy == 1 && return vx
    if fx == 2 && fy == 2 && wrap_safe
        return _gray_c4(vx, vy)
    end
    return fy == 2 ? (vx * 2 + vy) : (vy * 2 + vx)
end

function _divisors(n::Int)::Vector{Int}
    divs = Int[]
    for d in 1:n
        n % d == 0 && push!(divs, d)
    end
    return divs
end

function _infer_wrap_safety(dims::NTuple{3,Int})::NTuple{3,Bool}
    # Heuristic for 2D/3D torus TPU slices (see Jouppi et al., "TPU v4: An
    # Optically Reconfigurable Supercomputer for Machine Learning with Hardware
    # Support for Embeddings", ISCA 2023, arXiv:2304.01433): axes with extent >=
    # 4 form wrapped rings, and 2:1 non-cubic 3D tori (A x A x 2A or A x 2A x
    # 2A) may use twisted wrap-around links on their shorter axes while the
    # longer axis wraps untwisted.
    wrap = ntuple(d -> dims[d] >= 4, 3)
    if all(wrap)
        min_d = minimum(dims)
        max_d = maximum(dims)
        if max_d == 2 * min_d
            return ntuple(d -> dims[d] != min_d, 3)
        end
    end
    return wrap
end

function _chip_step_cost(
    p1::NTuple{3,Int}, p2::NTuple{3,Int}, dims::NTuple{3,Int}, wrap_safe::NTuple{3,Bool}
)::Tuple{Int,Int}
    hops = 0
    unsafe_wraps = 0
    for d in 1:3
        delta = abs(p1[d] - p2[d])
        delta == 0 && continue
        if wrap_safe[d]
            hops += min(delta, dims[d] - delta)
        else
            if delta > 2 && dims[d] - delta <= 2
                unsafe_wraps += 1
            end
            hops += delta
        end
    end
    return hops, unsafe_wraps
end

function _build_coord_grid(
    num_cores::Int,
    xf::NTuple{3,Int},
    yf::NTuple{3,Int},
    core_axis::Int,
    wrap_safe::NTuple{3,Bool},
)::Matrix{NTuple{4,Int}}
    cx_seq = _make_axis_cycle(xf, num_cores, core_axis == 1)
    cy_seq = _make_axis_cycle(yf, num_cores, core_axis == 2)
    rx = length(cx_seq)
    ry = length(cy_seq)
    grid = Matrix{NTuple{4,Int}}(undef, rx, ry)
    @inbounds for ix in 1:rx
        vx, cx = cx_seq[ix]
        for iy in 1:ry
            vy, cy = cy_seq[iy]
            c = core_axis == 1 ? cx : (core_axis == 2 ? cy : 0)
            px = _compose_coord(vx[1], vy[1], xf[1], yf[1], wrap_safe[1])
            py = _compose_coord(vx[2], vy[2], xf[2], yf[2], wrap_safe[2])
            pz = _compose_coord(vx[3], vy[3], xf[3], yf[3], wrap_safe[3])
            grid[ix, iy] = (px, py, pz, c)
        end
    end
    return grid
end

function _axis_hop_stats(
    grid::Matrix{NTuple{4,Int}}, dims::NTuple{3,Int}, wrap_safe::NTuple{3,Bool}, axis::Int
)::Tuple{Int,Int,Int}
    rx, ry = size(grid)
    (axis == 1 ? rx : ry) <= 1 && return (0, 0, 0)
    unsafe_wraps = 0
    max_hop = 0
    sum_hop = 0
    for iy in 1:ry, ix in 1:rx
        nx = axis == 1 ? (ix == rx ? 1 : ix + 1) : ix
        ny = axis == 2 ? (iy == ry ? 1 : iy + 1) : iy
        g1 = grid[ix, iy]
        g2 = grid[nx, ny]
        h, uw = _chip_step_cost(
            (g1[1], g1[2], g1[3]), (g2[1], g2[2], g2[3]), dims, wrap_safe
        )
        unsafe_wraps += uw
        h > max_hop && (max_hop = h)
        sum_hop += h
    end
    return (unsafe_wraps, max_hop, sum_hop)
end

function _score_candidate(
    grid::Matrix{NTuple{4,Int}},
    dims::NTuple{3,Int},
    wrap_safe::NTuple{3,Bool},
    proc_by_coord::Dict{NTuple{4,Int},Int64},
    heavy_idx::Int,
    spread_axis::Int,
)
    rx, ry = size(grid)
    uw_x, max_hop_x, sum_hop_x = _axis_hop_stats(grid, dims, wrap_safe, 1)
    uw_y, max_hop_y, sum_hop_y = _axis_hop_stats(grid, dims, wrap_safe, 2)
    unsafe_wraps = uw_x + uw_y

    # For single-axis multi-slice cuts, count distinct host processes
    # (trays) on the two cut faces: union_trays measures bidirectional NIC
    # spread and min_face_trays measures single-face spread.
    union_trays = 0
    min_face_trays = 0
    if spread_axis == 1 || spread_axis == 2
        t0 = Set{Int64}()
        t1 = Set{Int64}()
        if spread_axis == 1
            for ix in 1:rx
                push!(t0, proc_by_coord[grid[ix, 1]])
                push!(t1, proc_by_coord[grid[ix, ry]])
            end
        else
            for iy in 1:ry
                push!(t0, proc_by_coord[grid[1, iy]])
                push!(t1, proc_by_coord[grid[rx, iy]])
            end
        end
        union_trays = length(union(t0, t1))
        min_face_trays = min(length(t0), length(t1))
    end

    sum_hop_heavy = heavy_idx == 1 ? sum_hop_x : sum_hop_y
    return (
        unsafe_wraps,
        max(max_hop_x, max_hop_y),
        -union_trays,
        -min_face_trays,
        sum_hop_x + sum_hop_y,
        sum_hop_heavy,
    )
end

function _solve_single_slice_2d(
    dims::NTuple{3,Int},
    num_cores::Int,
    rx::Int,
    ry::Int,
    proc_by_coord::Dict{NTuple{4,Int},Int64},
    heavy_idx::Int,
    spread_axis::Int,
)::Union{Nothing,Matrix{NTuple{4,Int}}}
    wrap_safe = _infer_wrap_safety(dims)
    divs = ntuple(d -> _divisors(dims[d]), 3)
    core_axes = num_cores == 1 ? (0,) : (1, 2)

    best_score = nothing
    best_grid = nothing

    for fx1 in divs[1], fx2 in divs[2], fx3 in divs[3]
        xf = (fx1, fx2, fx3)
        yf = (dims[1] ÷ fx1, dims[2] ÷ fx2, dims[3] ÷ fx3)

        nz_x = [xf[d] for d in 1:3 if xf[d] > 1]
        nz_y = [yf[d] for d in 1:3 if yf[d] > 1]
        (length(nz_x) > 2 || length(nz_y) > 2) && continue
        (length(nz_x) == 2 && isodd(nz_x[1] * nz_x[2])) && continue
        (length(nz_y) == 2 && isodd(nz_y[1] * nz_y[2])) && continue

        split_dims = [d for d in 1:3 if xf[d] > 1 && yf[d] > 1]
        length(split_dims) > 1 && continue
        if length(split_dims) == 1
            sd = split_dims[1]
            min(xf[sd], yf[sd]) == 2 || continue
        end

        px_chips = fx1 * fx2 * fx3
        py_chips = yf[1] * yf[2] * yf[3]

        for core_axis in core_axes
            cand_rx = px_chips * (core_axis == 1 ? num_cores : 1)
            cand_ry = py_chips * (core_axis == 2 ? num_cores : 1)
            (cand_rx == rx && cand_ry == ry) || continue

            grid = _build_coord_grid(num_cores, xf, yf, core_axis, wrap_safe)
            score = _score_candidate(
                grid, dims, wrap_safe, proc_by_coord, heavy_idx, spread_axis
            )
            if best_score === nothing || score < best_score
                best_score = score
                best_grid = grid
            end
        end
    end

    return best_grid
end

function _parse_slice_grid(slice_infos::Vector{_DeviceTopologyInfo})
    n = length(slice_infos)
    n > 0 || return nothing
    coord_len = length(slice_infos[1].coords)
    (coord_len == 2 || coord_len == 3) || return nothing
    all(info -> length(info.coords) == coord_len, slice_infos) || return nothing

    function c3(info)
        return if coord_len == 3
            (Int(info.coords[1]), Int(info.coords[2]), Int(info.coords[3]))
        else
            (Int(info.coords[1]), Int(info.coords[2]), 0)
        end
    end

    xs = [c3(info)[1] for info in slice_infos]
    ys = [c3(info)[2] for info in slice_infos]
    zs = [c3(info)[3] for info in slice_infos]
    cs = [Int(info.core_on_chip) for info in slice_infos]

    min_x, max_x = extrema(xs)
    min_y, max_y = extrema(ys)
    min_z, max_z = extrema(zs)
    min_c, max_c = extrema(cs)

    dims = (max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1)
    num_cores = max_c - min_c + 1
    dims[1] * dims[2] * dims[3] * num_cores == n || return nothing

    id_table = Dict{NTuple{4,Int},Int64}()
    proc_by_coord = Dict{NTuple{4,Int},Int64}()
    sizehint!(id_table, n)
    sizehint!(proc_by_coord, n)
    for info in slice_infos
        x, y, z = c3(info)
        key = (x - min_x, y - min_y, z - min_z, Int(info.core_on_chip) - min_c)
        haskey(id_table, key) && return nothing
        id_table[key] = info.id
        proc_by_coord[key] = info.process_index
    end

    return (; dims, num_cores, id_table, proc_by_coord)
end

function _default_dcn_mesh_shape(
    num_slices::Int, rx::Int, ry::Int, heavy_idx::Int
)::Tuple{Int,Int}
    # Prefer splitting across the lighter logical axis to minimize cross-slice
    # halo volume, spilling remaining slice factors onto the heavy axis.
    light_dim = heavy_idx == 1 ? ry : rx
    heavy_dim = heavy_idx == 1 ? rx : ry
    d_light = gcd(num_slices, light_dim)
    d_heavy = num_slices ÷ d_light
    (heavy_dim % d_heavy == 0) || throw(
        ArgumentError("Cannot factor num_slices=$num_slices across mesh_shape=($rx, $ry)"),
    )
    return heavy_idx == 1 ? (d_heavy, d_light) : (d_light, d_heavy)
end

function _order_devices_by_topology(
    infos::AbstractVector{_DeviceTopologyInfo},
    mesh_shape::Dims{D};
    heavy_axis::Int=1,
    dcn_mesh_shape::Union{Nothing,Dims{D}}=nothing,
)::Vector{Int64} where {D}
    n = length(infos)
    prod(mesh_shape) == n || throw(
        ArgumentError("mesh_shape $mesh_shape product $(prod(mesh_shape)) != $n devices"),
    )
    1 <= heavy_axis <= D ||
        throw(ArgumentError("heavy_axis must be in 1:$D, got $heavy_axis"))

    slices_map = Dict{Int64,Vector{_DeviceTopologyInfo}}()
    for info in infos
        push!(get!(slices_map, info.slice_index, _DeviceTopologyInfo[]), info)
    end
    slice_keys = sort!(collect(keys(slices_map)))
    num_slices = length(slice_keys)

    if dcn_mesh_shape !== nothing
        (
            all(>(0), dcn_mesh_shape) &&
            prod(dcn_mesh_shape) == num_slices &&
            all(d -> mesh_shape[d] % dcn_mesh_shape[d] == 0, 1:D)
        ) || throw(
            ArgumentError(
                "dcn_mesh_shape=$dcn_mesh_shape incompatible with " *
                "num_slices=$num_slices and mesh_shape=$mesh_shape",
            ),
        )
    end

    fallback_ids = Int64[info.id for info in infos]
    if D != 2 || any(info -> info.coords === nothing, infos)
        return fallback_ids
    end

    rx, ry = mesh_shape
    dx, dy = if dcn_mesh_shape !== nothing
        dcn_mesh_shape
    elseif num_slices == 1
        (1, 1)
    else
        _default_dcn_mesh_shape(num_slices, rx, ry, heavy_axis)
    end

    s_rx = rx ÷ dx
    s_ry = ry ÷ dy
    parsed_slices = [_parse_slice_grid(slices_map[k]) for k in slice_keys]
    if any(isnothing, parsed_slices)
        @warn "Falling back to input device order: device coordinates do not form a dense 2D/3D grid"
        return fallback_ids
    end

    ref = parsed_slices[1]
    if !all(p -> p.dims == ref.dims && p.num_cores == ref.num_cores, parsed_slices)
        @warn "Falling back to input device order: multi-slice topologies do not match"
        return fallback_ids
    end

    spread_axis = if dy > 1 && dx == 1
        1
    elseif dx > 1 && dy == 1
        2
    else
        0
    end

    coord_grid = _solve_single_slice_2d(
        ref.dims, ref.num_cores, s_rx, s_ry, ref.proc_by_coord, heavy_axis, spread_axis
    )
    if coord_grid === nothing
        @warn "Falling back to input device order: could not factor slice topology $(ref.dims) ($(ref.num_cores) cores/chip) onto per-slice mesh ($s_rx, $s_ry)"
        return fallback_ids
    end

    # Assemble row-major global partition order p = gx * ry + gy (0-indexed).
    ordered = Vector{Int64}(undef, n)
    for gx in 0:(rx - 1)
        sx = gx ÷ s_rx
        lx = (gx % s_rx) + 1
        for gy in 0:(ry - 1)
            sy = gy ÷ s_ry
            ly = (gy % s_ry) + 1
            slice_idx = sx * dy + sy + 1
            coord = coord_grid[lx, ly]
            ordered[gx * ry + gy + 1] = parsed_slices[slice_idx].id_table[coord]
        end
    end
    return ordered
end

"""
    create_device_mesh(
        devices::AbstractVector{<:XLA.AbstractDevice},
        mesh_shape::Dims{D},
        axis_names::NTuple{D,Union{String,Symbol}};
        heavy_axis::Symbol=Symbol(axis_names[1]),
        dcn_mesh_shape::Union{Nothing,Dims{D}}=nothing,
    ) -> Mesh{D}

Construct a topology-aware [`Sharding.Mesh`](@ref) from PJRT/IFRT device
attributes (`coords`, `core_on_chip`, `slice_index`, and `process_index`).

For 2D meshes on 2D/3D torus accelerators, factors each slice's chip grid into
open Hamiltonian cycles and ranks candidates by avoiding inferred twisted-torus
seams, minimizing maximum inter-chip hops, preferring higher host-process (tray)
coverage across single-axis multi-slice cut faces, and preferring fewer total
and `heavy_axis` hops. Wrap-around safety is inferred from slice extents: axes
with extent >= 4 are treated as wrapped rings, and 2:1 non-cubic 3D tori treat
their shorter axes as twisted.

`heavy_axis` names the logical axis with heavier halo traffic (defaulting to
the first axis in `axis_names`). `dcn_mesh_shape` optionally specifies how
slices are tiled across the logical mesh; when omitted on multi-slice topologies
it defaults to splitting slices across the lighter axis first.

Keeps `logical_device_ids` as compact iota `0:(N - 1)` and records the physical
device order in `device_ids`. A mesh returned by `create_device_mesh` cannot be
mixed with a sorted `Mesh(...)` over the same devices in one compiled function,
because Reactant requires equal `device_ids` across meshes in a compilation.

Returns the input device order silently when `mesh_shape` is not 2D or when the
backend does not expose `"coords"` attributes (such as CPU or GPU). When
`"coords"` attributes are present on a 2D mesh, emits a warning and falls back
to input order if coordinates do not form a dense 2D/3D grid, if slices have
mismatched topologies, or if no valid factorization exists for the per-slice
mesh shape.
"""
function create_device_mesh(
    devices::AbstractVector{<:XLA.AbstractDevice},
    mesh_shape::Dims{D},
    axis_names::NTuple{D,Union{String,Symbol}};
    heavy_axis::Symbol=Symbol(axis_names[1]),
    dcn_mesh_shape::Union{Nothing,Dims{D}}=nothing,
) where {D}
    heavy_idx = findfirst(==(heavy_axis), Symbol.(axis_names))
    heavy_idx === nothing &&
        throw(ArgumentError("heavy_axis=$heavy_axis not found in axis_names=$axis_names"))
    infos = [_device_topology_info(d) for d in devices]
    ordered_ids = _order_devices_by_topology(
        infos, mesh_shape; heavy_axis=heavy_idx, dcn_mesh_shape=dcn_mesh_shape
    )
    return Mesh(
        ordered_ids, Int64(0):Int64(length(ordered_ids) - 1), axis_names, mesh_shape
    )
end
