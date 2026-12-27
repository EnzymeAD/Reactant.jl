module Profiler

using ..Reactant: Reactant, Proto
using ReactantCore: ReactantCore, annotate, @annotate
using Sockets: Sockets
using JSON: JSON
using PrettyTables: PrettyTables, pretty_table
using Crayons: Crayon
using Scratch: @get_scratch!
using ProtoBuf: ProtoBuf

const PROFILING_DIR = Ref{Union{Nothing,String}}(nothing)
const GRPC_SERVER_STARTED = Ref{Bool}(false)

function __init__()
    GRPC_SERVER_STARTED[] = false
    PROFILING_DIR[] = @get_scratch!("reactant_profiling")
    return nothing
end

"""
    with_profiler(f, trace_output_dir::String; trace_device=true, trace_host=true, create_perfetto_link=false)

Runs the provided function under a profiler for XLA (similar to [JAX's profiler](https://jax.readthedocs.io/en/latest/profiling.html)).
The traces will be exported in the provided folder and can be seen
using tools like [perfetto.dev](https://ui.perfetto.dev). It will return the return values
from the function. The `create_perfetto_link` parameter can be used
to automatically generate a perfetto url to visualize the trace.

```julia
compiled_func = with_profiler("./traces") do
    @compile sync=true myfunc(x, y, z)
end

with_profiler("./traces/") do
    compiled_func(x, y, z)
end
```

!!! note
    When profiling compiled functions make sure to [`Reactant.Compiler.@compile`](@ref) with the `sync=true` option so that the compiled execution is captured by the profiler.

"""

"""
    PM_COUNTERS

Named CUPTI PM sampling counters for GPU kernel analysis. Keys are human-readable
names, values are the CUPTI metric strings. Most bare metric names work across
architectures (Turing through Blackwell); L2 cache metrics may require
architecture-specific Triage-namespaced prefixes.

Use [`default_pm_counters`](@ref) to get a default set, or pick specific counters:

```julia
using Reactant.Profiler: PM_COUNTERS
counters = join([PM_COUNTERS[:dram_read_throughput], PM_COUNTERS[:sm_ipc]], ",")
with_profiler("./traces"; pm_counters=counters) do
    compiled_fn(args...)
end
```
"""
const PM_COUNTERS = Dict{Symbol,String}(
    # DRAM bandwidth
    :dram_read_throughput => "dramc__read_throughput.avg.pct_of_peak_sustained_elapsed",
    :dram_write_throughput => "dramc__write_throughput.avg.pct_of_peak_sustained_elapsed",
    :dram_throughput => "dramc__throughput.avg.pct_of_peak_sustained_elapsed",
    # L2 cache
    :l2_throughput => "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    :l2_hit_rate => "lts__t_sector_hit_rate.pct",
    # SM compute
    :sm_ipc => "sm__inst_executed_realtime.avg.per_cycle_active",
    :sm_active => "sm__cycles_active.avg",
    :sm_throughput => "sm__inst_executed_realtime.avg.pct_of_peak_sustained_elapsed",
)

"""
    default_pm_counters() -> String

Return a comma-separated string of CUPTI PM sampling counters suitable for
profiling GPU kernels. The returned set covers DRAM throughput, L2 cache, and
SM compute utilization. Counter names are architecture-independent bare names
that work across Turing, Ampere, Ada, Hopper, and Blackwell GPUs.

To list all available PM sampling counters for your specific GPU, run:
  `ncu --query-metrics-collection pmsampling --chip <chip>`

!!! note
    PM counter collection requires profiling permissions on NVIDIA GPUs.
    Set `NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/nvidia-profiler.conf`
    and reload the nvidia kernel module.
"""
function default_pm_counters()
    return join(values(PM_COUNTERS), ",")
end

"""
    with_profiler(f, trace_output_dir; trace_device=true, trace_host=true,
                  create_perfetto_link=false, pm_counters=nothing, advanced_config=Dict())

Runs the provided function under a profiler for XLA. The `pm_counters` keyword
enables CUPTI hardware counter collection via the PM sampling API. Pass a
comma-separated string of CUPTI metric names, or use `default_pm_counters()`
for a standard set.

With PM counters enabled, `get_framework_op_stats()` returns per-kernel metrics
including `measured_memory_bw`, `operational_intensity`, and `bound_by`.

```julia
with_profiler("./traces"; pm_counters=Profiler.default_pm_counters()) do
    compiled_fn(args...)
end
```
"""
function with_profiler(
    f,
    trace_output_dir::String;
    trace_device=true,
    trace_host=true,
    create_perfetto_link=false,
    pm_counters::Union{String,Nothing}=nothing,
    advanced_config::Dict{String,String}=Dict{String,String}(),
)
    device_tracer_level =
        trace_device isa Bool ? UInt32(trace_device ? 1 : 0) : UInt32(trace_device)
    host_tracer_level =
        trace_host isa Bool ? UInt32(trace_host ? 2 : 0) : UInt32(trace_host)

    config = copy(advanced_config)
    # Allow enabling PM counters via environment variable
    if pm_counters === nothing
        pm_counters = get(ENV, "REACTANT_PM_COUNTERS", nothing)
    end
    if pm_counters !== nothing
        # Check if CUPTI profiling is likely to work on this system
        nvidia_params = "/proc/driver/nvidia/params"
        if isfile(nvidia_params)
            params_content = read(nvidia_params, String)
            if contains(params_content, "RmProfilingAdminOnly: 1")
                @warn "CUPTI PM counter collection requires profiling permissions. " *
                    "Set NVreg_RestrictProfilingToAdminUsers=0 in " *
                    "/etc/modprobe.d/nvidia-profiler.conf and reload the nvidia module. " *
                    "Continuing without PM counters."
                pm_counters = nothing
            end
        elseif !Sys.islinux()
            @warn "PM counter collection is only supported on Linux with NVIDIA GPUs. " *
                "Continuing without PM counters."
            pm_counters = nothing
        end
        if pm_counters !== nothing
            config["gpu_pm_sample_counters"] = pm_counters
        end
    end

    config_keys = collect(keys(config))
    config_values = collect(values(config))
    profiler = GC.@preserve config_keys config_values begin
        key_ptrs =
            isempty(config_keys) ? C_NULL : Base.unsafe_convert.(Cstring, config_keys)
        val_ptrs =
            isempty(config_values) ? C_NULL : Base.unsafe_convert.(Cstring, config_values)
        Reactant.MLIR.API.CreateProfilerSession(
            device_tracer_level,
            host_tracer_level,
            isempty(config_keys) ? C_NULL : key_ptrs,
            isempty(config_values) ? C_NULL : val_ptrs,
            Cint(length(config_keys)),
        )
    end

    results = try
        f()
    finally
        Reactant.MLIR.API.ProfilerSessionCollectData(profiler, trace_output_dir)
        Reactant.MLIR.API.ProfilerSessionDelete(profiler)
    end

    if create_perfetto_link
        traces_path = joinpath(trace_output_dir, "plugins", "profile")
        date = maximum(readdir(traces_path))
        traces_path = joinpath(traces_path, date)

        filename = first(f for f in readdir(traces_path) if endswith(f, ".trace.json.gz"))
        serve_to_perfetto(joinpath(traces_path, filename))
    end

    return results
end

function load_xspace(path)
    return open(
        io -> ProtoBuf.decode(ProtoBuf.ProtoDecoder(io), Proto.tensorflow.profiler.XSpace),
        path,
    )
end

struct TraceNode
    name::String
    start_ps::Int64
    duration_ps::Int64
    stats::Dict{String,Any}
    children::Vector{TraceNode}
end

function _stats(plane, stats)
    d = Dict{String,Any}()
    for s in stats
        s.value === nothing && continue
        key = plane.stat_metadata[s.metadata_id].name
        v = s.value[]
        # ref_value points at another stat_metadata entry that holds the string
        d[key] = s.value.name === :ref_value ? plane.stat_metadata[Int64(v)].name : v
    end
    return d
end

function line_tree(
    plane::Proto.tensorflow.profiler.XPlane, line::Proto.tensorflow.profiler.XLine
)
    evs = [e for e in line.events if e.data !== nothing && e.data.name === :offset_ps]
    # parents first: sort by start, and by longer duration when starts tie
    sort!(evs; by=e -> (e.data[], -e.duration_ps))
    roots = TraceNode[]
    stack = TraceNode[]
    for e in evs
        md = plane.event_metadata[e.metadata_id]
        node = TraceNode(
            isempty(md.display_name) ? md.name : md.display_name,
            line.timestamp_ns * 1000 + e.data[],
            e.duration_ps,
            merge(_stats(plane, md.stats), _stats(plane, e.stats)),
            TraceNode[],
        )
        while !isempty(stack) &&
            node.start_ps >= stack[end].start_ps + stack[end].duration_ps
            pop!(stack)
        end
        push!(isempty(stack) ? roots : stack[end].children, node)
        push!(stack, node)
    end
    return roots
end

# Dict of plane => line => roots
function trace_trees(xspace::Proto.tensorflow.profiler.XSpace)
    return Dict(
        p.name => Dict(l.id => line_tree(p, l) for l in p.lines) for p in xspace.planes
    )
end

"""
    CompileTimings

Compilation timings extracted from the host traces recorded by
[`@timed_compile`](@ref). Each time is the sum of the durations of the outermost
trace events of that kind, in microseconds:

  - `total_compile_time_μs`: `compile <fn>` events (the whole Reactant compilation)
  - `tracing_time_μs`: `trace <fn>` events (tracing the Julia function into MLIR)
  - `mlir_time_μs`: `run_pass_pipeline!` events (MLIR pass pipelines)
  - `xla_time_μs`: `XLA compile <fn>` events (compiling the MLIR module with XLA)

`traces` holds the reconstructed trace trees as a `Dict` mapping each plane name (e.g.
`"/host:CPU"`) to a `Dict` mapping each line (thread or stream) id to its root
`TraceNode`s. Each `TraceNode` has a `name`, a `start_ps` and `duration_ps` in picoseconds,
its `stats`, and its nested `children`.
"""
struct CompileTimings
    total_compile_time_μs::Int64
    tracing_time_μs::Int64
    mlir_time_μs::Int64
    xla_time_μs::Int64

    traces::Dict{String,Any}
end

function _μsstr(t::Integer)
    t < 1_000 && return "$t μs"
    t < 1_000_000 && return "$(round(t / 1e3; digits=3)) ms"
    return "$(round(t / 1e6; digits=3)) s"
end

function Base.show(io::IO, summary::CompileTimings)
    println(io, "CompileTimings(")
    println(io, "    total_compile_time_μs = $(_μsstr(summary.total_compile_time_μs)),")
    println(io, "    tracing_time_μs = $(_μsstr(summary.tracing_time_μs)),")
    println(io, "    mlir_time_μs = $(_μsstr(summary.mlir_time_μs)),")
    println(io, "    xla_time_μs = $(_μsstr(summary.xla_time_μs)),")
    print(io, ")")
    return nothing
end

function find_xplane_file(profile_dir::String)
    trace_output_dir = joinpath(profile_dir, "plugins", "profile")
    date = maximum(readdir(trace_output_dir))
    traces_path = joinpath(trace_output_dir, date)
    filename = findfirst(endswith(".xplane.pb"), readdir(traces_path))
    @assert filename !== nothing "No xplane file found in $traces_path"
    return joinpath(traces_path, readdir(traces_path)[filename])
end

# Sum the durations (in ps) of the outermost events whose name starts with `prefix`, so
# that nested events of the same kind are not counted twice.
function _outermost_duration_ps(nodes::Vector{TraceNode}, prefix::String)
    total = Int64(0)
    for node in nodes
        if startswith(node.name, prefix)
            total += node.duration_ps
        else
            total += _outermost_duration_ps(node.children, prefix)
        end
    end
    return total
end

function _total_duration(traces, prefix::String)
    total_ps = sum(
        _outermost_duration_ps(roots, prefix) for lines in values(traces) for
        roots in values(lines);
        init=Int64(0),
    )
    return total_ps ÷ 1_000_000
end

"""
    profile_compile_timings(f, [trace_output_dir]; kwargs...)

Run `f()` under [`with_profiler`](@ref) (same arguments and keyword arguments; host
tracing only by default) and return `(result, timings)` where `timings` is a
[`CompileTimings`](@ref) summarizing the time spent in the different stages of
compilation. If `trace_output_dir` is omitted, a temporary directory is used.

```julia-repl
julia> myfunc_compiled, summary = Profiler.profile_compile_timings() do
         @compile sync=true myfunc(x, y, z)
       end;

julia> summary
CompileTimings(
    total_compile_time_μs = 1.027 s,
    tracing_time_μs = 659.928 ms,
    mlir_time_μs = 18.385 ms,
    xla_time_μs = 9.431 ms,
)
```
"""
function profile_compile_timings(f, args...; kwargs...)
    if isempty(args)
        return mktempdir(PROFILING_DIR[]) do trace_output_dir
            return _profile_compile_timings(f, trace_output_dir; kwargs...)
        end
    end
    return _profile_compile_timings(f, args...; kwargs...)
end

function _profile_compile_timings(f, trace_output_dir, rest...; kwargs...)
    result = with_profiler(
        f,
        trace_output_dir,
        rest...;
        trace_device=false,
        create_perfetto_link=false,
        kwargs...,
    )

    traces = trace_trees(load_xspace(find_xplane_file(trace_output_dir)))
    return result,
    CompileTimings(
        _total_duration(traces, "compile "),
        _total_duration(traces, "trace "),
        _total_duration(traces, "run_pass_pipeline!"),
        _total_duration(traces, "XLA compile "),
        traces,
    )
end

"""
    @timed_compile [options...] f(args...)

Like [`@compile`](@ref) (and accepting the same options), but records host traces while
compiling and returns `(compiled, timings)` where `compiled` is the compiled function
and `timings` is a [`CompileTimings`](@ref) of the time spent in the different stages of
compilation.

```julia-repl
julia> myfunc_compiled, summary = Profiler.@timed_compile myfunc(x, y, z);

julia> summary
CompileTimings(
    total_compile_time_μs = 1.027 s,
    tracing_time_μs = 659.928 ms,
    mlir_time_μs = 18.385 ms,
    xla_time_μs = 9.431 ms,
)
```
"""
macro timed_compile(args...)
    compile_expr = Expr(
        :macrocall, GlobalRef(Reactant.Compiler, Symbol("@compile")), __source__, args...
    )
    return esc(:($(profile_compile_timings)(() -> $compile_expr)))
end

# https://github.com/google/tsl/blob/ffeadbc9111309a845ab07df3ff41d59cb005afb/tsl/profiler/lib/traceme.h#L49-L53
const TRACE_ME_LEVEL_CRITICAL = Cint(1)
const TRACE_ME_LEVEL_INFO = Cint(2)
const TRACE_ME_LEVEL_VERBOSE = Cint(3)

function traceme_encode(name::String, metadata::Dict{String,<:Any})
    isempty(metadata) && return name
    encoded = IOBuffer()
    print(encoded, name, '#')
    first = true
    for (k, v) in metadata
        first || print(encoded, ',')
        print(encoded, k, '=', string(v))
        first = false
    end
    print(encoded, '#')
    return String(take!(encoded))
end

"""
    profiler_activity_start(name::String, level::Cint[, metadata::Dict{String, <:Any}])
    profiler_activity_start(name::String, level::Cint[, metadata::Pair{String, <:Any}...])

Start a profiler activity with metadata (key-value pairs). The metadata will be encoded
into the trace event and can be viewed in profiling tools like Perfetto.

Returns an activity ID that should be passed to `profiler_activity_end` when the activity ends.

# Example
```julia
id = profiler_activity_start("my_operation", TRACE_ME_LEVEL_INFO,
                             "key1" => "value1", "key2" => 42)
# ... do work ...
profiler_activity_end(id)
```
"""
function profiler_activity_start(name::String, level::Cint)
    return Reactant.MLIR.API.ProfilerActivityStart(name, level)
end

function profiler_activity_start(name::String, level::Cint, ::Nothing)
    return profiler_activity_start(name, level)
end

function profiler_activity_start(name::String, level::Cint, metadata::Dict{String,<:Any})
    return profiler_activity_start(traceme_encode(name, metadata), level)
end

function profiler_activity_start(name::String, level::Cint, metadata::Pair{String,<:Any}...)
    return profiler_activity_start(name, level, Dict(metadata...))
end

"""
    profiler_activity_end(id::Int64)

End a profiler activity. See [`profiler_activity_start`](@ref) for more information.
"""
function profiler_activity_end(id::Int64)
    return Reactant.MLIR.API.ProfilerActivityEnd(id)
end

"""
    annotate(f, name, [level=TRACE_ME_LEVEL_CRITICAL]; [metadata])

Generate an annotation in the current trace. Optionally include metadata as key-value pairs.

# Example
```julia
annotate("my_operation") do
    # ... do work ...
end

annotate("my_operation"; metadata=Dict("key1" => "value1", "key2" => 42)) do
    # ... do work ...
end
```
"""
function ReactantCore.annotate(
    f,
    name,
    level=TRACE_ME_LEVEL_CRITICAL;
    metadata::Union{Dict{String,<:Any},Nothing}=nothing,
)
    id = profiler_activity_start(name, level, metadata)
    try
        f()
    finally
        profiler_activity_end(id)
    end
end

function ReactantCore.annotate_start(
    name, level=TRACE_ME_LEVEL_CRITICAL; metadata::Union{Dict{String,<:Any},Nothing}=nothing
)
    return profiler_activity_start(name, level, metadata)
end

ReactantCore.annotate_end(id::Int64) = profiler_activity_end(id)

function serve_to_perfetto(path_to_trace_file)
    port_hint = 9001
    port, server = Sockets.listenany(port_hint)

    try
        url = "https://ui.perfetto.dev/#!/?url=http://127.0.0.1:$(port)/$(basename(path_to_trace_file))"
        @info "Open $url"
        # open_in_default_browser(url)

        while true
            isopen(server) || break

            io = Sockets.accept(server)
            @debug "Got connection"
            msg = String(readuntil(io, UInt8['\r', '\n', '\r', '\n']))
            @debug "Got request" msg
            if startswith(msg, "OPTIONS")
                isopen(io) || continue
                write(
                    io,
                    """
          HTTP/1.1 501
          Server: Reactant.jl
          Access-Control-Allow-Origin: *
          Content-Length: 0

          """,
                )
                close(io)
                continue
            end
            if startswith(msg, "POST")
                isopen(io) || continue
                write(
                    io,
                    """
          HTTP/1.1 404
          Server: Reactant.jl
          Access-Control-Allow-Origin: *
          Content-Length: 0

          """,
                )
                close(io)
                continue
            end

            file = read(path_to_trace_file)
            file_size = length(file)

            isopen(io) || continue
            write(
                io,
                """
      HTTP/1.1 200
      Server: Reactant.jl
      Access-Control-Allow-Origin: *
      Content-Length: $(file_size)
      Content-Type: application/gzip

      """,
            )

            write(io, file)
            break
        end
    finally
        isopen(server) && close(server)
    end
end

@inline function free_profiler(exec)
    return Reactant.MLIR.API.ProfilerServerStop(exec.exec)
end

mutable struct ProfileServer
    exec::Ptr{Cvoid}

    function ProfileServer(port)
        exec = Reactant.MLIR.API.ProfilerServerStart(port)
        @assert exec != C_NULL
        return finalizer(free_profiler, new(exec))
    end
end

"""
    initialize_xprof_stubs(worker_service_address::String)

Initialize XProf stubs for remote profiling. This sets up the worker service address
for connecting to the XProf profiler service.

# Arguments

  - `worker_service_address`: The address of the worker service (e.g., "localhost:9001")
"""
function initialize_xprof_stubs(worker_service_address::String)
    @debug "Initializing XProf stubs for worker service at $(worker_service_address)"
    Reactant.MLIR.API.InitializeXProfStubs(worker_service_address)
    return nothing
end

"""
    start_xprof_grpc_server(port::Integer)

Start an XProf GRPC server on the specified port. This allows remote profiling
connections from tools like TensorBoard.

# Arguments

  - `port`: The port number to start the GRPC server on
"""
function start_xprof_grpc_server(port::Integer)
    @debug "Starting XProf gRPC server on port $(port)"
    Reactant.MLIR.API.StartGrpcServer(port)
    return nothing
end

"""
    xspace_to_tools_data(
        xspace_paths::Vector{String}, tool_name::String; options::Dict=Dict()
    )

Convert XSpace profile data to a specific tool format.

# Arguments

  - `xspace_paths`: Vector of paths to XSpace profile directories
  - `tool_name`: Name of the tool to convert to (e.g., "trace_viewer", "tensorflow_stats",
    "overview_page")
  - `options`: Optional dictionary of tool-specific options. Values can be Bool, Int, or
    String.

# Returns

  - `Tuple{Vector{UInt8}, Bool}`: A tuple of (data, is_binary) where data is the converted
    profile data and is_binary indicates whether the data is in binary format.

# Example

```julia
data, is_binary = xspace_to_tools_data(["/path/to/xspace"], "trace_viewer")
```
"""
function xspace_to_tools_data(
    xspace_paths::Vector{String}, tool_name::String; options::Dict=Dict()
)
    # we need to initialize this before using any xprof apis
    initialize_xprof_stubs_and_server()

    # Separate options by type
    bool_keys = String[]
    bool_values = Bool[]
    int_keys = String[]
    int_values = Cint[]
    str_keys = String[]
    str_values = String[]

    for (k, v) in options
        key = string(k)
        if v isa Bool
            push!(bool_keys, key)
            push!(bool_values, v)
        elseif v isa Integer
            push!(int_keys, key)
            push!(int_values, Cint(v))
        elseif v isa AbstractString
            push!(str_keys, key)
            push!(str_values, string(v))
        else
            error("Only Bool/Int/String values are supported. Got $(typeof(v))")
        end
    end

    # Prepare output parameters
    result_data = Ref{Ptr{Cchar}}(C_NULL)
    result_size = Ref{Int64}(0)
    is_binary = Ref{Bool}(false)
    error_ptr = Ref{Ptr{Cchar}}(C_NULL)

    # Convert string arrays to pointer arrays
    xspace_paths_ptrs = Base.unsafe_convert.(Cstring, xspace_paths)
    bool_keys_ptrs =
        isempty(bool_keys) ? Ptr{Cstring}(C_NULL) : Base.unsafe_convert.(Cstring, bool_keys)
    int_keys_ptrs =
        isempty(int_keys) ? Ptr{Cstring}(C_NULL) : Base.unsafe_convert.(Cstring, int_keys)
    str_keys_ptrs =
        isempty(str_keys) ? Ptr{Cstring}(C_NULL) : Base.unsafe_convert.(Cstring, str_keys)
    str_values_ptrs = if isempty(str_values)
        Ptr{Cstring}(C_NULL)
    else
        Base.unsafe_convert.(Cstring, str_values)
    end

    GC.@preserve xspace_paths bool_keys bool_values int_keys int_values str_keys str_values begin
        ret = Reactant.MLIR.API.XSpaceToToolsData(
            xspace_paths_ptrs,
            length(xspace_paths),
            tool_name,
            (isempty(bool_keys) ? Ptr{Cstring}(C_NULL) : bool_keys_ptrs),
            (isempty(bool_values) ? Ptr{Bool}(C_NULL) : bool_values),
            length(bool_keys),
            (isempty(int_keys) ? Ptr{Cstring}(C_NULL) : int_keys_ptrs),
            (isempty(int_values) ? Ptr{Cint}(C_NULL) : int_values),
            length(int_keys),
            (isempty(str_keys) ? Ptr{Cstring}(C_NULL) : str_keys_ptrs),
            (isempty(str_values) ? Ptr{Cstring}(C_NULL) : str_values_ptrs),
            length(str_keys),
            Base.unsafe_convert(Ptr{Ptr{Cchar}}, result_data),
            result_size,
            is_binary,
            Base.unsafe_convert(Ptr{Ptr{Cchar}}, error_ptr),
        )
    end

    if ret != 0
        if error_ptr[] != C_NULL
            error_msg = unsafe_string(error_ptr[])
            Libc.free(error_ptr[])
            error(error_msg)
        else
            error("XSpaceToToolsData failed with unknown error")
        end
    end

    # Copy data and free C memory
    data = Vector{UInt8}(undef, result_size[])
    if result_size[] > 0 && result_data[] != C_NULL
        unsafe_copyto!(pointer(data), Ptr{UInt8}(result_data[]), result_size[])
        Libc.free(result_data[])
    end
    return data, is_binary[]
end

# Internal APIs to query XProf
function extract_mean_step_time(xplane_file::String, nrepeat::Int)
    @assert ispath(xplane_file) "xplane_file $xplane_file does not exist."

    # try from overview_page first
    try
        res = extract_mean_step_time_from_overview_page(xplane_file, nrepeat)
        res !== nothing && return res
    catch
    end
    @debug "Failed to extract mean step time from overview_page"
    try
        res = extract_mean_step_time_from_hlo_op_profile(xplane_file, nrepeat)
        res !== nothing && return res
    catch
    end
    @debug "Failed to extract mean step time from hlo_op_profile"
    return -1
end

function extract_mean_step_time_from_overview_page(xplane_file::String, ::Int)
    overview_data = JSON.parse(xspace_to_tools_data([xplane_file], "overview_page")[1])
    step_table = overview_data[2]
    cols = step_table["cols"]
    rows = step_table["rows"]

    col_indices = Dict{String,Int}(col["id"] => i for (i, col) in enumerate(cols))
    step_time_idx = get(col_indices, "stepTimeMs", nothing)

    (step_time_idx === nothing || length(rows) == 0) && return nothing

    step_times_ms = Float64[]
    for row in rows
        cells = get(row, "c", [])
        if step_time_idx <= length(cells)
            step_time = get(cells[step_time_idx], "v", 0.0)
            if step_time > 0
                push!(step_times_ms, step_time)
            end
        end
    end

    length(step_times_ms) == 0 && return nothing
    time_nanosec = (sum(step_times_ms) * 1_000_000) / length(step_times_ms)
    return ceil(Int64, time_nanosec)
end

function extract_mean_step_time_from_hlo_op_profile(xplane_file::String, nrepeat::Int)
    metrics = get_aggregate_metrics(xplane_file, nrepeat)
    (metrics === nothing || metrics.normalized_time_ps <= 0) && return nothing
    return (round(Int64, metrics.normalized_time_ps) ÷ 1000) ÷ nrepeat
end

# Bind to port 0 to let the OS assign a free port
function get_free_port()
    server = Sockets.listen(Sockets.IPv4(0), 0)
    _, port = Sockets.getsockname(server)
    close(server)
    return port
end

function initialize_xprof_stubs_and_server()
    GRPC_SERVER_STARTED[] && return nothing

    @debug "Starting XProf gRPC server..."
    grpc_port = get_free_port()
    initialize_xprof_stubs("0.0.0.0:$(grpc_port)")
    start_xprof_grpc_server(grpc_port)
    GRPC_SERVER_STARTED[] = true
    return nothing
end

function profile_and_get_xplane_file(
    fn::F,
    args...;
    nrepeat::Int=1,
    warmup::Int=1,
    profile_dir::Union{String,Nothing}=nothing,
    pm_counters::Union{String,Nothing}=nothing,
    advanced_config::Dict{String,String}=Dict{String,String}(),
    kwargs...,
) where {F}
    @assert warmup >= 1 "Warmup must be non-negative."
    @assert nrepeat >= 1 "Nrepeat must be non-negative."
    @assert fn isa Reactant.Compiler.Thunk "Input function was not a compiled thunk."
    @assert fn.compiled_with_sync "Input function was not compiled with `sync=true`. This \
                                   will produce incorrect profiling results, and hence is \
                                   disable."

    if profile_dir === nothing
        @assert PROFILING_DIR[] !== nothing "Profiling directory not set. Open an issue!"
        profile_dir = mktempdir(PROFILING_DIR[])
        @debug "Profiling directory: $(profile_dir)"
    else
        mkpath(profile_dir)
    end

    # warmup
    val = fn(args...; kwargs...)
    for _ in 1:(warmup - 1)
        fn(args...; kwargs...)
    end

    # profile
    with_profiler(profile_dir; pm_counters, advanced_config) do
        for i in 1:nrepeat
            @annotate "bench" metadata = Dict("step_num" => i, "_r" => 1) begin
                fn(args...; kwargs...)
            end
        end
    end

    return (; val=val, xplane_file=find_xplane_file(profile_dir))
end

function _show_with_indent(
    io, stats::Proto.tensorflow.profiler.MemoryAggregationStats, indent=0
)
    print(
        io,
        "    "^indent *
        "stack_reserved_bytes = $(Base.format_bytes(stats.stack_reserved_bytes)), ",
    )
    Base.printstyled(" # memory usage by stack reservation\n"; color=:light_black)
    print(
        io,
        "    "^indent *
        "heap_allocated_bytes = $(Base.format_bytes(stats.heap_allocated_bytes)), ",
    )
    Base.printstyled(" # memory usage by heap allocation\n"; color=:light_black)
    print(
        io,
        "    "^indent *
        "free_memory_bytes = $(Base.format_bytes(stats.free_memory_bytes)), ",
    )
    Base.printstyled(
        " # free memory available for allocation or reservation\n"; color=:light_black
    )
    print(io, "    "^indent * "fragmentation = $(stats.fragmentation), ")
    Base.printstyled(" # fragmentation of memory within [0, 1]\n"; color=:light_black)
    print(
        io,
        "    "^indent * "peak_bytes_in_use = $(Base.format_bytes(stats.peak_bytes_in_use))",
    )
    Base.printstyled(
        " # The peak memory usage over the entire program\n"; color=:light_black
    )
    return nothing
end

function Base.show(io::IO, stats::Proto.tensorflow.profiler.MemoryAggregationStats)
    println(io, "MemoryAggregationStats(")
    _show_with_indent(io, stats, 1)
    print(io, ")")
    return nothing
end

function _show_with_indent(
    io, summary::Proto.tensorflow.profiler.MemoryProfileSummary, indent=0
)
    print(
        io,
        "    "^indent *
        "peak_bytes_usage_lifetime = $(Base.format_bytes(summary.peak_bytes_usage_lifetime)), ",
    )
    Base.printstyled(
        " # peak memory usage over the entire program (lifetime of memory allocator)\n";
        color=:light_black,
    )
    println(io, "    "^indent * "peak_stats = MemoryAggregationStats(")
    _show_with_indent(io, summary.peak_stats, indent + 1)
    println(io, "    "^indent * ")")
    println(
        io,
        "    "^indent *
        "peak_stats_time = $(_timestr(summary.peak_stats_time_ps * 1e-3))s, ",
    )
    print(
        io,
        "    "^indent * "memory_capacity = $(Base.format_bytes(summary.memory_capacity))",
    )
    Base.printstyled(" # memory capacity of the allocator\n"; color=:light_black)
    return nothing
end

function Base.show(io::IO, summary::Proto.tensorflow.profiler.MemoryProfileSummary)
    println(io, "MemoryProfileSummary(")
    _show_with_indent(io, summary, 1)
    println(io, ")")
    return nothing
end

function get_aggregate_memory_statistics(xplane_file::String)
    raw_data = xspace_to_tools_data([xplane_file], "memory_profile")[1]
    memory_data = Dict{String,Proto.tensorflow.profiler.MemoryProfileSummary}()
    if isempty(raw_data)
        # A program that doesn't allocate (e.g. one compiled with
        # `assert_nonallocating`) records no memory events at all.
        @debug "`memory_profile` returned no data" xplane_file
        return memory_data
    end
    data = JSON.parse(raw_data)
    for (k, v) in data[:memoryProfilePerAllocator]
        profile_summary = v[:profileSummary]
        memory_data[k] = Proto.tensorflow.profiler.MemoryProfileSummary(
            parse(Int64, profile_summary[:peakBytesUsageLifetime]),
            Proto.tensorflow.profiler.MemoryAggregationStats(
                parse(Int64, profile_summary[:peakStats][:stackReservedBytes]),
                parse(Int64, profile_summary[:peakStats][:heapAllocatedBytes]),
                parse(Int64, profile_summary[:peakStats][:freeMemoryBytes]),
                let fragmentation = profile_summary[:peakStats][:fragmentation]
                    if fragmentation isa AbstractString
                        parse(Float64, fragmentation)
                    else
                        Float64(fragmentation)
                    end
                end,
                parse(Int64, profile_summary[:peakStats][:peakBytesInUse]),
            ),
            parse(Int64, profile_summary[:peakStatsTimePs]),
            parse(Int64, profile_summary[:memoryCapacity]),
        )
    end
    return memory_data
end

function Base.getproperty(
    summary::Proto.tensorflow.profiler.op_profile.Metrics, name::Symbol
)
    if name == :raw_flops_rate || name == :bf16_flops_rate
        rawtime_s = getfield(summary, :raw_time) * 1e-12
        iszero(rawtime_s) && return 0.0
        name_sym = name == :raw_flops_rate ? :raw_flops : :bf16_flops
        return getfield(summary, name_sym) / rawtime_s
    end
    return getfield(summary, name)
end

function _show_with_indent(
    io, summary::Proto.tensorflow.profiler.op_profile.Metrics, indent=0
)
    rawtime_s = summary.raw_time * 1e-12

    print(io, "    "^indent * "flops = $(summary.flops), ")
    Base.printstyled(
        " # [flops / (peak flops * program time)], capped at 1.0\n"; color=:light_black
    )

    println(io, "    "^indent * "bandwidth_utils = $(summary.bandwidth_utils),")

    println(io, "    "^indent * "uncapped_flops = $(summary.uncapped_flops), ")

    print(io, "    "^indent * "raw_time = $(_timestr(rawtime_s * 1e9))s, ")
    Base.printstyled(" # Raw time in seconds\n"; color=:light_black)

    print(io, "    "^indent * "raw_flops = $(summary.raw_flops), ")
    Base.printstyled(" # Total FLOPs performed\n"; color=:light_black)

    print(io, "    "^indent * "bf16_flops = $(summary.bf16_flops), ")
    Base.printstyled(
        " # Total FLOPs Normalized to the bf16 (default) devices peak bandwidth\n";
        color=:light_black,
    )

    println(io, "    "^indent * "raw_bytes_accessed = $(summary.raw_bytes_accessed_array),")

    println(io, "    "^indent * "occurrences = $(summary.occurrences),")

    print(io, "    "^indent * "raw_flops_rate = $(summary.raw_flops_rate), ")
    Base.printstyled(" # Raw FLOPs rate in FLOPs/seconds\n"; color=:light_black)

    print(io, "    "^indent * "bf16_flops_rate = $(summary.bf16_flops_rate), ")
    Base.printstyled(" # BF16 FLOPs rate in FLOPs/seconds\n"; color=:light_black)
    return nothing
end

function Base.show(io::IO, flops::Proto.tensorflow.profiler.op_profile.Metrics)
    println(io, "Metrics(")
    _show_with_indent(io, flops, 1)
    println(io, ")")
    return nothing
end

const _HLO_CONTAINER_OPCODES = Set{String}([
    "while", "conditional", "call", "async-start", "async-update", "async-done"
])

const _HLO_ELEMENTWISE_FLOP_OPCODES = Set{String}([
    "abs",
    "add",
    "and",
    "ceil",
    "clamp",
    "clz",
    "compare",
    "complex",
    "convert",
    "divide",
    "floor",
    "fma",
    "imag",
    "is-finite",
    "maximum",
    "minimum",
    "multiply",
    "negate",
    "not",
    "or",
    "population-count",
    "real",
    "reduce-precision",
    "rem",
    "round-nearest-afz",
    "round-nearest-even",
    "select",
    "shift-left",
    "shift-right-arithmetic",
    "shift-right-logical",
    "sign",
    "stochastic-convert",
    "subtract",
    "xor",
])

const _EMPTY_DESCENDANT_NAMES = Set{String}()

struct _HloInstCost
    opcode::String
    flops::Int64
    bf16_flops::Float64
    bytes_accessed::Int64
    is_container::Bool
    descendant_names::Set{String}
end

function _instruction_backend_config_bytes(
    ins::Proto.xla.HloInstructionProto, hm::Proto.xla.HloModuleProto
)
    payload = ins.backend_config_payload
    if payload !== nothing && payload.payload_source !== nothing
        src = payload.payload_source
        if src.name === :value
            return src[]::Vector{UInt8}
        elseif src.name === :id
            idx = (src[]::Int64) + 1
            if 1 <= idx <= length(hm.payloads)
                return hm.payloads[idx]
            end
        end
    end
    return ins.backend_config
end

function _while_known_trip_count(
    ins::Proto.xla.HloInstructionProto, hm::Proto.xla.HloModuleProto
)
    raw = _instruction_backend_config_bytes(ins, hm)
    isempty(raw) && return nothing
    parsed = try
        JSON.parse(String(copy(raw)))
    catch
        nothing
    end
    parsed isa AbstractDict || return nothing
    for cfg in (
        parsed,
        get(parsed, "while_backend_config", nothing),
        get(parsed, "whileBackendConfig", nothing),
    )
        cfg isa AbstractDict || continue
        ktc = get(cfg, "known_trip_count", get(cfg, "knownTripCount", nothing))
        if ktc isa AbstractDict && haskey(ktc, "n")
            return _to_int64_stat(ktc["n"])
        end
    end
    return nothing
end

function _primitive_type_bits(t::Proto.xla.PrimitiveType.T)
    PT = Proto.xla.PrimitiveType
    (t == PT.S1 || t == PT.U1) && return Int64(1)
    (t == PT.S2 || t == PT.U2) && return Int64(2)
    (t == PT.S4 || t == PT.U4 || t == PT.F4E2M1FN) && return Int64(4)
    (t == PT.F6E3M2FN || t == PT.F6E2M3FN) && return Int64(6)
    if (
        t == PT.PRED ||
        t == PT.S8 ||
        t == PT.U8 ||
        t == PT.F8E5M2 ||
        t == PT.F8E4M3 ||
        t == PT.F8E4M3FN ||
        t == PT.F8E4M3B11FNUZ ||
        t == PT.F8E3M4 ||
        t == PT.F8E5M2FNUZ ||
        t == PT.F8E4M3FNUZ ||
        t == PT.F8E8M0FNU
    )
        return Int64(8)
    end
    (t == PT.S16 || t == PT.U16 || t == PT.F16 || t == PT.BF16) && return Int64(16)
    (t == PT.S32 || t == PT.U32 || t == PT.F32) && return Int64(32)
    (t == PT.S64 || t == PT.U64 || t == PT.F64 || t == PT.C64) && return Int64(64)
    t == PT.C128 && return Int64(128)
    return Int64(0)
end

function _bf16_flop_scale(bits::Int64)
    bits <= 0 && return 1.0
    return bits < 16 ? bits / 16.0 : 1.0
end

function _shape_elements(shape::Union{Nothing,Proto.xla.ShapeProto})
    shape === nothing && return Int64(0)
    _primitive_type_bits(shape.element_type) == 0 && return Int64(0)
    return prod(shape.dimensions; init=Int64(1))
end

function _leaf_array_elements(shape::Union{Nothing,Proto.xla.ShapeProto})
    shape === nothing && return Int64(0)
    if shape.element_type == Proto.xla.PrimitiveType.TUPLE
        return sum(_leaf_array_elements(s) for s in shape.tuple_shapes; init=Int64(0))
    end
    return _shape_elements(shape)
end

function _shape_byte_size(shape::Union{Nothing,Proto.xla.ShapeProto})
    shape === nothing && return Int64(0)
    if shape.element_type == Proto.xla.PrimitiveType.TUPLE
        return sum(_shape_byte_size(s) for s in shape.tuple_shapes; init=Int64(0))
    end
    bits = _primitive_type_bits(shape.element_type)
    bits == 0 && return Int64(0)
    return cld(_shape_elements(shape) * bits, Int64(8))
end

function _dot_flops(
    lhs_shape::Union{Nothing,Proto.xla.ShapeProto},
    out_elems::Int64,
    dnums::Union{Nothing,Proto.xla.DotDimensionNumbers},
)
    (lhs_shape === nothing || dnums === nothing || out_elems == 0) && return Int64(0)
    reduction_width = Int64(1)
    for d in dnums.lhs_contracting_dimensions
        idx = d + 1
        (1 <= idx <= length(lhs_shape.dimensions)) || continue
        reduction_width *= lhs_shape.dimensions[idx]
    end
    return Int64(2) * out_elems * reduction_width
end

function _convolution_flops(
    ins::Proto.xla.HloInstructionProto,
    lhs_shape::Union{Nothing,Proto.xla.ShapeProto},
    rhs_shape::Union{Nothing,Proto.xla.ShapeProto},
    res_shape::Union{Nothing,Proto.xla.ShapeProto},
)
    dnums = ins.convolution_dimension_numbers
    (lhs_shape === nothing || rhs_shape === nothing || res_shape === nothing) &&
        return Int64(0)
    dnums === nothing && return Int64(0)

    in_feat = lhs_shape.dimensions[dnums.input_feature_dimension + 1]
    out_feat = res_shape.dimensions[dnums.output_feature_dimension + 1]
    batch = lhs_shape.dimensions[dnums.input_batch_dimension + 1]

    wdims = ins.window === nothing ? Proto.xla.WindowDimension[] : ins.window.dimensions
    valid_product = Int64(1)
    if !isempty(wdims)
        for (sdim, wdim) in enumerate(wdims)
            in_lim = lhs_shape.dimensions[dnums.input_spatial_dimensions[sdim] + 1]
            ker_lim = rhs_shape.dimensions[dnums.kernel_spatial_dimensions[sdim] + 1]
            out_lim = res_shape.dimensions[dnums.output_spatial_dimensions[sdim] + 1]
            stride = max(Int64(1), wdim.stride)
            wdil = max(Int64(1), wdim.window_dilation)
            bdil = max(Int64(1), wdim.base_dilation)
            pad_low = wdim.padding_low

            valid_count = Int64(0)
            for kidx in 0:(ker_lim - 1)
                if stride == 1 && bdil == 1
                    base = pad_low - kidx * wdil
                    valid_count += max(
                        Int64(0), min(in_lim + base, out_lim) - max(base, Int64(0))
                    )
                else
                    for oidx in 0:(out_lim - 1)
                        undil = oidx * stride - pad_low + kidx * wdil
                        undil < 0 && continue
                        rem(undil, bdil) != 0 && continue
                        lidx = div(undil, bdil)
                        (0 <= lidx < in_lim) && (valid_count += 1)
                    end
                end
            end
            valid_product *= valid_count
        end
    end

    fg = max(Int64(1), ins.feature_group_count)
    bg = max(Int64(1), ins.batch_group_count)
    fma_count = div(in_feat, fg) * out_feat * div(batch, bg) * valid_product
    return Int64(2) * fma_count
end

function _hlo_module_instruction_costs(hm::Proto.xla.HloModuleProto)
    comp_by_id = Dict{Int64,Proto.xla.HloComputationProto}(
        c.id => c for c in hm.computations
    )
    comp_flops_cache = Dict{Int64,Tuple{Int64,Float64}}()
    visiting = Set{Int64}()
    desc_names_cache = Dict{Int64,Set{String}}()
    desc_visiting = Set{Int64}()

    function subcomp_descendant_names(comp_id::Int64)
        haskey(desc_names_cache, comp_id) && return desc_names_cache[comp_id]
        if !haskey(comp_by_id, comp_id) || comp_id in desc_visiting
            return _EMPTY_DESCENDANT_NAMES
        end
        push!(desc_visiting, comp_id)
        comp = comp_by_id[comp_id]
        names = Set{String}()
        if !comp.is_fusion_computation
            for child in comp.instructions
                !isempty(child.name) && push!(names, child.name)
                for cid in child.called_computation_ids
                    union!(names, subcomp_descendant_names(cid))
                end
            end
        end
        delete!(desc_visiting, comp_id)
        desc_names_cache[comp_id] = names
        return names
    end

    function subcomp_flops(comp_id::Int64)
        haskey(comp_flops_cache, comp_id) && return comp_flops_cache[comp_id]
        (!haskey(comp_by_id, comp_id) || comp_id in visiting) && return (Int64(0), 0.0)
        push!(visiting, comp_id)
        comp = comp_by_id[comp_id]
        ins_by_id = Dict{Int64,Proto.xla.HloInstructionProto}(
            ins.id => ins for ins in comp.instructions
        )
        total_f = Int64(0)
        total_bf16 = 0.0
        for ins in comp.instructions
            c = inst_cost(ins, ins_by_id)
            total_f += c.flops
            total_bf16 += c.bf16_flops
        end
        delete!(visiting, comp_id)
        comp_flops_cache[comp_id] = (total_f, total_bf16)
        return (total_f, total_bf16)
    end

    function operand_shape(
        ins::Proto.xla.HloInstructionProto,
        idx::Int,
        ins_by_id::Dict{Int64,Proto.xla.HloInstructionProto},
    )
        idx <= length(ins.operand_ids) || return nothing
        op_ins = get(ins_by_id, ins.operand_ids[idx], nothing)
        return op_ins === nothing ? nothing : op_ins.shape
    end

    function default_bytes(
        ins::Proto.xla.HloInstructionProto,
        ins_by_id::Dict{Int64,Proto.xla.HloInstructionProto},
    )
        op = ins.opcode
        if (
            op == "parameter" ||
            op == "constant" ||
            op == "bitcast" ||
            op == "get-tuple-element" ||
            op == "after-all" ||
            op == "add-dependency"
        )
            return Int64(0)
        elseif op == "slice"
            return Int64(2) * _shape_byte_size(ins.shape)
        elseif op == "infeed"
            return _shape_byte_size(ins.shape)
        elseif op == "outfeed"
            total = Int64(0)
            for i in 1:length(ins.operand_ids)
                total += _shape_byte_size(operand_shape(ins, i, ins_by_id))
            end
            return total
        end
        bytes = _shape_byte_size(ins.shape)
        for i in 1:length(ins.operand_ids)
            bytes += _shape_byte_size(operand_shape(ins, i, ins_by_id))
        end
        return bytes
    end

    function inst_cost(
        ins::Proto.xla.HloInstructionProto,
        ins_by_id::Dict{Int64,Proto.xla.HloInstructionProto},
    )
        op = ins.opcode
        if op in _HLO_CONTAINER_OPCODES
            dnames = Set{String}()
            for cid in ins.called_computation_ids
                union!(dnames, subcomp_descendant_names(cid))
            end
            c_flops = Int64(0)
            c_bf16 = 0.0
            c_bytes = default_bytes(ins, ins_by_id)
            if (op == "call" || op == "async-start") && !isempty(ins.called_computation_ids)
                (c_flops, c_bf16) = subcomp_flops(ins.called_computation_ids[1])
            elseif op == "while" && length(ins.called_computation_ids) >= 2
                (body_f, body_bf16) = subcomp_flops(ins.called_computation_ids[1])
                (cond_f, cond_bf16) = subcomp_flops(ins.called_computation_ids[2])
                trip = _while_known_trip_count(ins, hm)
                if trip !== nothing && trip >= 0
                    c_flops = trip * body_f + (trip + 1) * cond_f
                    c_bf16 = trip * body_bf16 + (trip + 1) * cond_bf16
                else
                    c_flops = body_f + cond_f
                    c_bf16 = body_bf16 + cond_bf16
                end
            elseif op == "conditional" && !isempty(ins.called_computation_ids)
                for cid in ins.called_computation_ids
                    (bf, bbf16) = subcomp_flops(cid)
                    c_flops = max(c_flops, bf)
                    c_bf16 = max(c_bf16, bbf16)
                end
            elseif op == "async-update" || op == "async-done"
                c_bytes = Int64(0)
            end
            return _HloInstCost(op, c_flops, c_bf16, c_bytes, true, dnames)
        elseif op == "fusion"
            (f, bf16) = if isempty(ins.called_computation_ids)
                (Int64(0), 0.0)
            else
                subcomp_flops(ins.called_computation_ids[1])
            end
            return _HloInstCost(
                op, f, bf16, default_bytes(ins, ins_by_id), false, _EMPTY_DESCENDANT_NAMES
            )
        end

        out_bits =
            ins.shape === nothing ? Int64(0) : _primitive_type_bits(ins.shape.element_type)
        scale = _bf16_flop_scale(out_bits)
        flops = Int64(0)
        bf16 = 0.0

        if op in _HLO_ELEMENTWISE_FLOP_OPCODES
            elems = _shape_elements(ins.shape)
            flops = op == "fma" ? Int64(2) * elems : elems
            bf16 = flops * scale
        elseif op == "dot" || op == "dot-general" || op == "scaled-dot"
            lhs = operand_shape(ins, 1, ins_by_id)
            rhs = operand_shape(ins, 2, ins_by_id)
            flops = _dot_flops(lhs, _shape_elements(ins.shape), ins.dot_dimension_numbers)
            lhs_bits = lhs === nothing ? out_bits : _primitive_type_bits(lhs.element_type)
            rhs_bits = rhs === nothing ? out_bits : _primitive_type_bits(rhs.element_type)
            bf16 = flops * _bf16_flop_scale(min(lhs_bits, rhs_bits))
        elseif op == "ragged-dot"
            lhs = operand_shape(ins, 1, ins_by_id)
            rhs = operand_shape(ins, 2, ins_by_id)
            rdnums = ins.ragged_dot_dimension_numbers
            if rdnums !== nothing && ins.shape !== nothing
                dims = copy(ins.shape.dimensions)
                for i in 0:(length(rdnums.rhs_group_dimensions) - 1)
                    (i + 1 <= length(dims)) && deleteat!(dims, i + 1)
                end
                out_elems = if _primitive_type_bits(ins.shape.element_type) == 0
                    Int64(0)
                else
                    prod(dims; init=Int64(1))
                end
                flops = _dot_flops(lhs, out_elems, rdnums.dot_dimension_numbers)
            end
            lhs_bits = lhs === nothing ? out_bits : _primitive_type_bits(lhs.element_type)
            rhs_bits = rhs === nothing ? out_bits : _primitive_type_bits(rhs.element_type)
            bf16 = flops * _bf16_flop_scale(min(lhs_bits, rhs_bits))
        elseif op == "convolution"
            lhs = operand_shape(ins, 1, ins_by_id)
            rhs = operand_shape(ins, 2, ins_by_id)
            flops = _convolution_flops(ins, lhs, rhs, ins.shape)
            lhs_bits = lhs === nothing ? out_bits : _primitive_type_bits(lhs.element_type)
            rhs_bits = rhs === nothing ? out_bits : _primitive_type_bits(rhs.element_type)
            bf16 = flops * _bf16_flop_scale(min(lhs_bits, rhs_bits))
        elseif op == "fft"
            real_shape = if ins.fft_type == Proto.xla.FftType.IRFFT
                ins.shape
            else
                operand_shape(ins, 1, ins_by_id)
            end
            log_factors = prod(
                floor(Int64, log2(max(d, Int64(1)))) for d in ins.fft_length; init=Int64(1)
            )
            flops = Int64(8) * log_factors * _shape_elements(real_shape)
            bf16 = flops * scale
        elseif op == "triangular-solve"
            lhs = operand_shape(ins, 1, ins_by_id)
            rhs = operand_shape(ins, 2, ins_by_id)
            if lhs !== nothing && !isempty(lhs.dimensions)
                flops = Int64(2) * lhs.dimensions[end] * _shape_elements(rhs)
                bf16 = flops * scale
            end
        elseif op == "cholesky"
            lhs = operand_shape(ins, 1, ins_by_id)
            if lhs !== nothing && !isempty(lhs.dimensions)
                flops = div(lhs.dimensions[end] * _shape_elements(lhs), Int64(3))
                bf16 = flops * scale
            end
        elseif op == "sort"
            op0 = operand_shape(ins, 1, ins_by_id)
            n = _shape_elements(op0)
            flops = n * ceil(Int64, log2(max(n, Int64(1))))
            bf16 = flops * scale
        elseif op == "all-reduce" || op == "all-reduce-start"
            flops = _leaf_array_elements(ins.shape)
            bf16 = Float64(flops)
        elseif op == "reduce" && !isempty(ins.called_computation_ids)
            arg0 = operand_shape(ins, 1, ins_by_id)
            out0 =
                if ins.shape !== nothing &&
                    ins.shape.element_type == Proto.xla.PrimitiveType.TUPLE &&
                    !isempty(ins.shape.tuple_shapes)
                    ins.shape.tuple_shapes[1]
                else
                    ins.shape
                end
            rcount = max(Int64(0), _shape_elements(arg0) - _shape_elements(out0))
            (sf, sbf16) = subcomp_flops(ins.called_computation_ids[1])
            flops = rcount * sf
            bf16 = rcount * sbf16
        elseif op == "reduce-window" && !isempty(ins.called_computation_ids)
            out0 =
                if ins.shape !== nothing &&
                    ins.shape.element_type == Proto.xla.PrimitiveType.TUPLE &&
                    !isempty(ins.shape.tuple_shapes)
                    ins.shape.tuple_shapes[1]
                else
                    ins.shape
                end
            wdims =
                ins.window === nothing ? Proto.xla.WindowDimension[] : ins.window.dimensions
            welems = prod(d.size for d in wdims; init=Int64(1))
            rcount = max(Int64(0), welems - 1) * _shape_elements(out0)
            (sf, sbf16) = subcomp_flops(ins.called_computation_ids[1])
            flops = rcount * sf
            bf16 = rcount * sbf16
        elseif op == "select-and-scatter" && length(ins.called_computation_ids) >= 2
            src = operand_shape(ins, 2, ins_by_id)
            src_elems = _shape_elements(src)
            wdims =
                ins.window === nothing ? Proto.xla.WindowDimension[] : ins.window.dimensions
            welems = prod(d.size for d in wdims; init=Int64(1))
            (sel_f, sel_bf16) = subcomp_flops(ins.called_computation_ids[1])
            (sca_f, sca_bf16) = subcomp_flops(ins.called_computation_ids[2])
            flops = src_elems * (max(Int64(0), welems - 1) * sel_f + sca_f)
            bf16 = src_elems * (max(Int64(0), welems - 1) * sel_bf16 + sca_bf16)
        elseif op == "scatter" && !isempty(ins.called_computation_ids)
            num_inputs = max(1, fld(length(ins.operand_ids), 2))
            upd_elems = _shape_elements(operand_shape(ins, num_inputs + 2, ins_by_id))
            (sf, sbf16) = subcomp_flops(ins.called_computation_ids[1])
            flops = upd_elems * sf
            bf16 = upd_elems * sbf16
        elseif (op == "map" || op == "scan") && !isempty(ins.called_computation_ids)
            elems = if op == "map"
                _shape_elements(ins.shape)
            else
                _shape_elements(operand_shape(ins, 1, ins_by_id))
            end
            (sf, sbf16) = subcomp_flops(ins.called_computation_ids[1])
            flops = elems * sf
            bf16 = elems * sbf16
        end

        return _HloInstCost(
            op, flops, bf16, default_bytes(ins, ins_by_id), false, _EMPTY_DESCENDANT_NAMES
        )
    end

    costs = Dict{String,_HloInstCost}()
    for comp in hm.computations
        #Fused sub-computations do not emit standalone CPU thunk events; if an instruction
        #shares a short name across fused and unfused computations, prefer the unfused one.
        ins_by_id = Dict{Int64,Proto.xla.HloInstructionProto}(
            ins.id => ins for ins in comp.instructions
        )
        for ins in comp.instructions
            c = inst_cost(ins, ins_by_id)
            if !comp.is_fusion_computation || !haskey(costs, ins.name)
                costs[ins.name] = c
            end
        end
    end
    return costs
end

function _to_int64_stat(v)
    v isa Signed && return Int64(v)
    v isa Unsigned && return reinterpret(Int64, UInt64(v))
    if v isa AbstractString
        parsed = tryparse(Int64, v)
        parsed !== nothing && return parsed
        uparsed = tryparse(UInt64, v)
        uparsed !== nothing && return reinterpret(Int64, uparsed)
    end
    return nothing
end

function _merge_intervals_ps!(intervals::Vector{Tuple{Int64,Int64}})
    isempty(intervals) && return Int64(0)
    sort!(intervals; by=first)
    total_ps = Int64(0)
    cur_s, cur_e = intervals[1]
    for i in 2:length(intervals)
        s, e = intervals[i]
        if s <= cur_e
            cur_e = max(cur_e, e)
        else
            total_ps += max(Int64(0), cur_e - cur_s)
            cur_s, cur_e = s, e
        end
    end
    total_ps += max(Int64(0), cur_e - cur_s)
    return total_ps
end

mutable struct _CpuOpAccum
    op_name::String
    op_type::String
    occurrences::Int64
    time_ps::Int64
    flops::Int64
    bf16_flops::Float64
    bytes_accessed::Int64
end

function _cpu_analyze_xspace(xspace::Proto.tensorflow.profiler.XSpace, nrepeat::Int)
    cpu_plane = nothing
    meta_plane = nothing
    for p in xspace.planes
        if p.name == "/host:CPU"
            cpu_plane = p
        elseif p.name == "/host:metadata"
            meta_plane = p
        end
    end
    cpu_plane === nothing && return nothing

    modules_by_id = Dict{Int64,Dict{String,_HloInstCost}}()
    modules_by_name = Dict{String,Dict{String,_HloInstCost}}()
    if meta_plane !== nothing
        for (_, emd) in meta_plane.event_metadata
            st = _stats(meta_plane, emd.stats)
            hlo_bytes = get(st, "Hlo Proto", nothing)
            hlo_bytes isa Vector{UInt8} || continue
            hp = try
                ProtoBuf.decode(ProtoBuf.ProtoDecoder(IOBuffer(hlo_bytes)), Proto.xla.HloProto)
            catch
                nothing
            end
            (hp === nothing || hp.hlo_module === nothing) && continue
            hm = hp.hlo_module
            icosts = _hlo_module_instruction_costs(hm)
            pid = _to_int64_stat(get(st, "program_id", nothing))
            pid !== nothing && (modules_by_id[pid] = icosts)
            modules_by_id[hm.id] = icosts
            !isempty(hm.name) && (modules_by_name[hm.name] = icosts)
            !isempty(emd.name) && (modules_by_name[emd.name] = icosts)
        end
    end

    consumer_end_ps = Dict{Tuple{Int64,Int64},Int64}()
    hlo_events = NamedTuple{
        (:op_name, :mod_name, :prog_id, :run_id, :start_ps, :sync_end_ps, :ctx),
        Tuple{
            String,
            String,
            Union{Nothing,Int64},
            Union{Nothing,Int64},
            Int64,
            Int64,
            Union{Nothing,Tuple{Int64,Int64}},
        },
    }[]
    exec_intervals = Tuple{Int64,Int64}[]
    bench_intervals = Tuple{Int64,Int64}[]

    for line in cpu_plane.lines
        base_ps = line.timestamp_ns * 1000
        for ev in line.events
            (ev.data !== nothing && ev.data.name === :offset_ps) || continue
            md = cpu_plane.event_metadata[ev.metadata_id]
            ev_name = isempty(md.display_name) ? md.name : md.display_name
            start_ps = base_ps + ev.data[]
            end_ps = start_ps + ev.duration_ps
            st = if isempty(md.stats)
                _stats(cpu_plane, ev.stats)
            else
                merge(_stats(cpu_plane, md.stats), _stats(cpu_plane, ev.stats))
            end

            if startswith(ev_name, "end: ") && haskey(st, "_c")
                cid = _to_int64_stat(st["_c"])
                ct = something(_to_int64_stat(get(st, "_ct", Int64(0))), Int64(0))
                if cid !== nothing
                    key = (ct, cid)
                    consumer_end_ps[key] = max(get(consumer_end_ps, key, end_ps), end_ps)
                end
            elseif haskey(st, "hlo_op")
                op_name = string(st["hlo_op"])
                mod_name = string(get(st, "hlo_module", ""))
                prog_id = _to_int64_stat(get(st, "program_id", nothing))
                run_id = _to_int64_stat(get(st, "run_id", nothing))
                ctx = if haskey(st, "_p")
                    pid = _to_int64_stat(st["_p"])
                    pt = something(_to_int64_stat(get(st, "_pt", Int64(0))), Int64(0))
                    pid === nothing ? nothing : (pt, pid)
                else
                    nothing
                end
                push!(
                    hlo_events,
                    (;
                        op_name,
                        mod_name,
                        prog_id,
                        run_id,
                        start_ps,
                        sync_end_ps=end_ps,
                        ctx,
                    ),
                )
            elseif (
                startswith(ev_name, "PjRtCpuExecutable::Execute") ||
                startswith(ev_name, "CommonPjRtLoadedExecutable::Execute")
            )
                push!(exec_intervals, (start_ps, end_ps))
            elseif ev_name == "bench" && haskey(st, "step_num")
                push!(bench_intervals, (start_ps, end_ps))
            end
        end
    end

    function resolve_module_costs(hev)
        if hev.prog_id !== nothing && haskey(modules_by_id, hev.prog_id)
            return modules_by_id[hev.prog_id]
        elseif !isempty(hev.mod_name) && haskey(modules_by_name, hev.mod_name)
            return modules_by_name[hev.mod_name]
        elseif length(modules_by_id) == 1
            return first(values(modules_by_id))
        else
            return nothing
        end
    end

    observed_ops_by_module = IdDict{Dict{String,_HloInstCost},Set{String}}()
    for hev in hlo_events
        icosts = resolve_module_costs(hev)
        icosts === nothing && continue
        mod_obs = get!(observed_ops_by_module, icosts) do
            Set{String}()
        end
        push!(mod_obs, hev.op_name)
    end

    leaf_intervals = Tuple{Int64,Int64}[]
    run_ids = Set{Int64}()
    total_flops = Int64(0)
    total_bf16_flops = 0.0
    total_bytes = Int64(0)
    op_accums = Dict{String,_CpuOpAccum}()

    for hev in hlo_events
        hev.run_id !== nothing && push!(run_ids, hev.run_id)
        end_ps = if hev.ctx !== nothing && haskey(consumer_end_ps, hev.ctx)
            max(hev.sync_end_ps, consumer_end_ps[hev.ctx])
        else
            hev.sync_end_ps
        end
        dur_ps = max(Int64(0), end_ps - hev.start_ps)

        icosts = resolve_module_costs(hev)

        cost = if icosts !== nothing && haskey(icosts, hev.op_name)
            icosts[hev.op_name]
        else
            _HloInstCost("unknown", Int64(0), 0.0, Int64(0), false, _EMPTY_DESCENDANT_NAMES)
        end

        if cost.is_container
            (cost.opcode == "async-update" || cost.opcode == "async-done") && continue
            mod_obs =
                icosts === nothing ? nothing : get(observed_ops_by_module, icosts, nothing)
            if mod_obs !== nothing &&
                !isempty(cost.descendant_names) &&
                !isdisjoint(cost.descendant_names, mod_obs)
                continue
            end
        end

        push!(leaf_intervals, (hev.start_ps, end_ps))
        total_flops += cost.flops
        total_bf16_flops += cost.bf16_flops
        total_bytes += cost.bytes_accessed

        acc = get!(op_accums, hev.op_name) do
            _CpuOpAccum(hev.op_name, cost.opcode, 0, 0, 0, 0.0, 0)
        end
        acc.occurrences += 1
        acc.time_ps += dur_ps
        acc.flops += cost.flops
        acc.bf16_flops += cost.bf16_flops
        acc.bytes_accessed += cost.bytes_accessed
    end

    active_time_ps = if !isempty(leaf_intervals)
        _merge_intervals_ps!(leaf_intervals)
    elseif !isempty(exec_intervals)
        _merge_intervals_ps!(exec_intervals)
    elseif !isempty(bench_intervals)
        _merge_intervals_ps!(bench_intervals)
    else
        Int64(0)
    end

    (active_time_ps == 0 && isempty(hlo_events)) && return nothing

    occurrences = if !isempty(run_ids)
        length(run_ids)
    elseif !isempty(exec_intervals)
        length(exec_intervals)
    else
        max(1, nrepeat)
    end

    return (;
        active_time_ps, total_flops, total_bf16_flops, total_bytes, occurrences, op_accums
    )
end

function _cpu_aggregate_metrics(xplane_file::String, nrepeat::Int)
    xspace = load_xspace(xplane_file)
    analyzed = _cpu_analyze_xspace(xspace, nrepeat)
    analyzed === nothing && return nothing
    raw_time_ps = Float64(analyzed.active_time_ps)
    occ = UInt32(analyzed.occurrences)
    avg_time_ps = occ > 0 ? raw_time_ps / occ : 0.0
    return Proto.tensorflow.profiler.op_profile.Metrics(
        0.0,
        0.0,
        Float64[0.0, 0.0, 0.0],
        raw_time_ps,
        Float64(analyzed.total_flops),
        analyzed.total_bf16_flops,
        raw_time_ps,
        Float64[Float64(analyzed.total_bytes), 0.0, 0.0],
        occ,
        avg_time_ps,
    )
end

function _cpu_framework_op_stats(xplane_file::String)
    xspace = load_xspace(xplane_file)
    analyzed = _cpu_analyze_xspace(xspace, 1)
    (analyzed === nothing || isempty(analyzed.op_accums)) &&
        return Proto.tensorflow.profiler.TfStatsRecord[]

    sorted_ops = collect(values(analyzed.op_accums))
    sort!(sorted_ops; by=a -> (-a.time_ps, a.op_name))

    total_self_ps = sum(a.time_ps for a in sorted_ops; init=Int64(0))
    cum_frac = 0.0
    records = Vector{Proto.tensorflow.profiler.TfStatsRecord}(undef, length(sorted_ops))
    for (i, a) in enumerate(sorted_ops)
        time_us = a.time_ps * 1e-6
        avg_us = a.occurrences > 0 ? time_us / a.occurrences : 0.0
        frac = total_self_ps > 0 ? a.time_ps / total_self_ps : 0.0
        cum_frac += frac
        time_ns = a.time_ps * 1e-3
        measured_gflops = time_ns > 0 ? a.bf16_flops / time_ns : 0.0
        model_gflops = time_ns > 0 ? a.flops / time_ns : 0.0
        mem_bw_gibs = time_ns > 0 ? (a.bytes_accessed / time_ns) * (1e9 / (1024.0^3)) : 0.0
        oi = a.bytes_accessed > 0 ? a.bf16_flops / a.bytes_accessed : 0.0
        records[i] = Proto.tensorflow.profiler.TfStatsRecord(
            UInt64(i),
            "Host",
            a.op_type,
            a.op_name,
            a.occurrences,
            time_us,
            avg_us,
            time_us,
            avg_us,
            0.0,
            0.0,
            frac,
            cum_frac,
            measured_gflops,
            model_gflops,
            mem_bw_gibs,
            oi,
            "Unknown",
            false,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            UInt64(max(0, a.flops)),
            a.bf16_flops,
            UInt64(max(0, a.bytes_accessed)),
        )
    end
    return records
end

function get_aggregate_metrics(xplane_file::String, nrepeat::Int)
    raw_data = xspace_to_tools_data([xplane_file], "op_profile")[1]
    if isempty(raw_data)
        @debug "`op_profile` returned no data" xplane_file
        return _cpu_aggregate_metrics(xplane_file, nrepeat)
    end
    data = JSON.parse(raw_data)
    if !haskey(data, :byProgram) || !haskey(data[:byProgram], :metrics)
        data_available_keys = keys(data)
        by_program_available_keys =
            haskey(data, :byProgram) ? keys(data[:byProgram]) : nothing
        @debug(
            "`op_profile` data missing keys for metrics",
            data_available_keys,
            by_program_available_keys
        )
        return _cpu_aggregate_metrics(xplane_file, nrepeat)
    end

    m = data[:byProgram][:metrics]
    if (
        get(data, :deviceType, "") == "CPU_ONLY" ||
        (iszero(m[:rawTime]) && iszero(m[:rawFlops]) && iszero(m[:occurrences]))
    )
        cpu_metrics = _cpu_aggregate_metrics(xplane_file, nrepeat)
        cpu_metrics !== nothing && return cpu_metrics
    end

    return Proto.tensorflow.profiler.op_profile.Metrics(
        m[:flops],
        m[:uncappedFlops],
        Float64.(m[:bandwidthUtils]),
        m[:rawTime],
        m[:rawFlops],
        m[:bf16Flops],
        m[:normalizedTimePs],
        Float64.(m[:rawBytesAccessedArray]),
        m[:occurrences],
        m[:avgTimePs],
    )
end

struct AggregateProfilingResult
    runtime_ns::Int64
    compile_time_ns::Int64
    memory_data::Dict{String,Proto.tensorflow.profiler.MemoryProfileSummary}
    metrics_data::Union{Nothing,Proto.tensorflow.profiler.op_profile.Metrics}
end

_timestr(time_ns) = Base.Ryu.writefixed(Float64(time_ns / 1e9), 8)

function Base.show(io::IO, result::AggregateProfilingResult)
    println(io, "AggregateProfilingResult(")
    println(io, "    runtime = $(_timestr(result.runtime_ns))s, ")
    if !iszero(result.compile_time_ns)
        print(io, "    compile_time = $(_timestr(result.compile_time_ns))s, ")
        Base.printstyled(" # time spent compiling by Reactant\n"; color=:light_black)
    end
    for (k, v) in result.memory_data
        println(io, "    $k = MemoryProfileSummary(")
        _show_with_indent(io, v, 2)
        println(io, "    )")
    end
    if result.metrics_data !== nothing
        println(io, "    metrics = Metrics(")
        _show_with_indent(io, result.metrics_data, 2)
        println(io, "    )")
    end
    print(io, ")")
    return nothing
end

function profile_with_xprof(
    fn::F,
    args...;
    nrepeat::Int=1,
    warmup::Int=1,
    profile_dir::Union{String,Nothing}=nothing,
    compile_options=nothing,
    kwargs...,
) where {F}
    if fn isa Reactant.Compiler.Thunk
        return profile_thunk_with_xprof(
            fn, args...; nrepeat, warmup, profile_dir, compile_time_ns=0, kwargs...
        )
    end

    compile_options === nothing && (compile_options = Reactant.Compiler.CompileOptions())
    compile_options = Reactant.__compile_options_with_updated_sync(compile_options, true)
    time_start = time_ns()
    compiled_fn = Reactant.compile(fn, args; fn_kwargs=(; kwargs...), compile_options)
    compile_time_ns = Int64(time_ns() - time_start)
    return profile_thunk_with_xprof(
        compiled_fn, args...; nrepeat, warmup, profile_dir, compile_time_ns
    )
end

function profile_thunk_with_xprof(
    fn,
    args...;
    nrepeat::Int=1,
    warmup::Int=1,
    profile_dir::Union{String,Nothing}=nothing,
    compile_time_ns::Int64=0,
    pm_counters::Union{String,Nothing}=nothing,
    advanced_config::Dict{String,String}=Dict{String,String}(),
    kwargs...,
)
    (; val, xplane_file) = profile_and_get_xplane_file(
        fn, args...; nrepeat, warmup, profile_dir, pm_counters, advanced_config, kwargs...
    )
    memory_data = get_aggregate_memory_statistics(xplane_file)
    metrics_data = get_aggregate_metrics(xplane_file, nrepeat)
    runtime_ns = extract_mean_step_time(xplane_file, nrepeat)
    return (;
        val,
        profiling_result=AggregateProfilingResult(
            runtime_ns, compile_time_ns, memory_data, metrics_data
        ),
        xplane_file,
    )
end

function load_xplane_file(xplane_file::String; nrepeat::Int=1, compile_time_ns::Int64=0)
    memory_data = get_aggregate_memory_statistics(xplane_file)
    metrics_data = get_aggregate_metrics(xplane_file, nrepeat)
    runtime_ns = extract_mean_step_time(xplane_file, nrepeat)
    return AggregateProfilingResult(runtime_ns, compile_time_ns, memory_data, metrics_data)
end

"""
    get_total_program_roofline(xplane_file_path::String)

Extract the total program roofline model information from an XSpace profile file (.xplane.pb).
Returns a Dictionary with the extracted metrics.

This function uses Reactant's `xspace_to_tools_data` with the `"roofline_model"` tool,
passing the path to the file.

# Arguments
- `xplane_file_path`: The path to the `.xplane.pb` file.

# Returns
- `Dict{String, Any}`: A dictionary containing the roofline metrics, or an empty dict if no data is found.
"""
function get_total_program_roofline(xplane_file_path::String)
    @assert isfile(xplane_file_path) "File not found: $xplane_file_path"

    try
        # Pass the file path directly to xspace_to_tools_data
        data, is_binary = xspace_to_tools_data([xplane_file_path], "roofline_model")

        s = String(data)
        j = JSON.parse(s)

        if j isa Vector && length(j) > 0
            table = j[1]
            cols = table["cols"]
            rows = table["rows"]

            if length(rows) > 0
                col_ids = [c["id"] for c in cols]
                op_idx = findfirst(==("operation"), col_ids)

                for row in rows
                    cells = row["c"]
                    if op_idx !== nothing && op_idx <= length(cells)
                        op_name = cells[op_idx]["v"]
                        # Look for the aggregate row
                        if op_name == "Program" || op_name == "Total"
                            res = Dict{String,Any}()
                            for (i, col) in enumerate(cols)
                                if i <= length(cells)
                                    res[col["id"]] = cells[i]["v"]
                                end
                            end
                            return res
                        end
                    end
                end
            end
        end
    catch e
        @debug "Error calling roofline_model tool: $e"
    end

    @warn "Roofline tool returned no data or failed. This may happen if the profile lacks step markers."
    return Dict{String,Any}()
end

function _extract_kwargs_from_expr(args...)
    nrepeat = 1
    warmup = 1
    compile_options = nothing
    profile_dir = nothing
    while length(args) > 1
        if Meta.isexpr(args[1], :(=))
            tn_expr = args[1]
            key, val = tn_expr.args
            key ∈ (:nrepeat, :warmup, :compile_options, :profile_dir) || error(
                "@timed supports setting nrepeat, warmup, or compile_options, but got $(tn_expr)",
            )

            if key === :nrepeat
                nrepeat = val
            elseif key === :warmup
                warmup = val
            elseif key === :compile_options
                compile_options = val
            elseif key === :profile_dir
                profile_dir = val
            end
            args = args[2:end]
        else
            break
        end
    end

    expr = only(args)
    @assert Meta.isexpr(expr, :call)

    fname = expr.args[1]
    args = expr.args[2:end]
    kwargs = []
    if length(args) ≥ 1 && Meta.isexpr(args[1], :parameters)
        kwargs = args[1].args
        args = args[2:end]
    end
    kw_idxs = findall(Base.Fix2(Meta.isexpr, :kw), args)
    arg_idxs = setdiff(1:length(args), kw_idxs)

    kwargs = (kwargs..., args[kw_idxs]...)
    args = args[arg_idxs]

    return fname, args, kwargs, nrepeat, warmup, compile_options, profile_dir
end

"""
    @timed [nrepeat=1] [warmup=1] [compile_options=nothing] [profile_dir=nothing] fn(args...; kwargs...)

Profiles the given function and returns the runtime, compile time, and memory data.
`fn` will be compiled with `compile_options` if it is not already a reactant
compiled function.
"""
macro timed(args...)
    fname, args, kwargs, nrepeat, warmup, compile_options, profile_dir = _extract_kwargs_from_expr(
        args...
    )

    return esc(
        quote
            $(profile_with_xprof)(
                $(fname),
                $(args...);
                nrepeat=$(nrepeat),
                warmup=$(warmup),
                compile_options=$(compile_options),
                profile_dir=$(profile_dir),
                $(kwargs...),
            ).profiling_result
        end,
    )
end

"""
    @time [nrepeat=1] [warmup=1] [compile_options=nothing] [profile_dir=nothing] fn(args...; kwargs...)

Profiles the given function and prints the runtime and compile time.
`fn` will be compiled with `compile_options` if it is not already a reactant
compiled function.
"""
macro time(args...)
    fname, args, kwargs, nrepeat, warmup, compile_options, profile_dir = _extract_kwargs_from_expr(
        args...
    )

    return esc(
        quote
            local timed_data = $(profile_with_xprof)(
                $(fname),
                $(args...);
                nrepeat=$(nrepeat),
                warmup=$(warmup),
                compile_options=$(compile_options),
                profile_dir=$(profile_dir),
                $(kwargs...),
            )
            println("  runtime: $($(_timestr)(timed_data.profiling_result.runtime_ns))s")
            if !iszero(timed_data.profiling_result.compile_time_ns)
                println("  compile time: \
                         $($(_timestr)(timed_data.profiling_result.compile_time_ns))s")
            end
            timed_data.val
        end,
    )
end

function get_kernel_stats(xplane_file::String)
    data = JSON.parse(xspace_to_tools_data([xplane_file], "kernel_stats")[1])

    cols = data[:cols]
    rows = data[:rows]

    # Build column index mapping: column_id => position (1-indexed)
    col_indices = Dict{String,Int}(col[:id] => i for (i, col) in enumerate(cols))

    # Helper to parse "x,y,z" dim strings into Vector{UInt32}
    function parse_dim(dim_str::String)
        parts = split(dim_str, ',')
        return UInt32[parse(UInt32, strip(p)) for p in parts]
    end

    # Helper to get value with fallback column ID
    function get_val_with_fallback(cells, primary_id, fallback_id)
        if haskey(col_indices, primary_id)
            return cells[col_indices[primary_id]][:v]
        elseif haskey(col_indices, fallback_id)
            return cells[col_indices[fallback_id]][:v]
        else
            error("Neither $primary_id nor $fallback_id found in columns")
        end
    end

    # Helper to get duration in ns (check _ns first, then _us with conversion)
    function get_duration_ns(cells, base_name)
        ns_id = "$(base_name)_ns"
        us_id = "$(base_name)_us"
        if haskey(col_indices, ns_id)
            return UInt64(round(cells[col_indices[ns_id]][:v]))
        elseif haskey(col_indices, us_id)
            return UInt64(round(cells[col_indices[us_id]][:v] * 1000))
        else
            error("Neither $ns_id nor $us_id found in columns")
        end
    end

    reports = Proto.tensorflow.profiler.KernelReport[]
    for row in rows
        cells = row[:c]
        # Extract values by column ID
        get_val(id) = cells[col_indices[id]][:v]

        push!(
            reports,
            Proto.tensorflow.profiler.KernelReport(
                String(get_val("kernel_name")),
                UInt32(get_val("registers_per_thread")),
                UInt32(get_val_with_fallback(cells, "static_shmem_bytes", "shmem_bytes")),
                UInt32(
                    if get(col_indices, "dynamic_shmem_bytes", 0) != 0
                        get_val("dynamic_shmem_bytes")
                    else
                        0
                    end,
                ),
                parse_dim(String(get_val("block_dim"))),
                parse_dim(String(get_val("grid_dim"))),
                get_duration_ns(cells, "total_duration"),
                get_duration_ns(cells, "min_duration"),
                get_duration_ns(cells, "max_duration"),
                Bool(get_val("is_kernel_using_tensor_core")),
                Bool(get_val("is_op_tensor_core_eligible")),
                String(get_val("op_name")),
                UInt32(get_val("occurrences")),
                Float32(get_val("occupancy_pct")),
            ),
        )
    end

    return Proto.tensorflow.profiler.KernelStatsDb(reports)
end

_clip_str(x, N::Int=50) = length(x) > N ? first(x, N) * "..." : x

function print_kernel_report(db::Proto.tensorflow.profiler.KernelStatsDb; io::IO=stdout)
    return print_kernel_report(db.reports; io=io)
end

function print_kernel_report(
    reports::Vector{Proto.tensorflow.profiler.KernelReport}; io::IO=stdout
)
    isempty(reports) && return nothing

    # Calculate quantiles based on total_duration_ns
    durations = [r.total_duration_ns for r in reports]
    sorted_durations = sort(durations)
    n = length(sorted_durations)
    q90 = sorted_durations[max(1, ceil(Int, 0.90 * n))]
    q75 = sorted_durations[max(1, ceil(Int, 0.75 * n))]

    # Check which optional columns have data
    has_static_shmem = any(r -> r.static_shmem_bytes > 0, reports)
    has_dynamic_shmem = any(r -> r.dynamic_shmem_bytes > 0, reports)

    # Build column definitions: (header, extractor, is_duration)
    columns = Tuple{String,Function,Bool}[]
    push!(columns, ("Kernel Name", r -> _clip_str(r.name), false))
    push!(columns, ("Occurrences", r -> string(r.occurrences), false))
    push!(columns, ("Total Duration", r -> _timestr(r.total_duration_ns) * "s", true))
    push!(
        columns,
        (
            "Avg Duration",
            r -> begin
                avg = r.occurrences > 0 ? r.total_duration_ns ÷ r.occurrences : UInt64(0)
                _timestr(avg) * "s"
            end,
            true,
        ),
    )
    push!(columns, ("Min Duration", r -> _timestr(r.min_duration_ns) * "s", true))
    push!(columns, ("Max Duration", r -> _timestr(r.max_duration_ns) * "s", true))
    if has_static_shmem
        push!(
            columns, ("Static Shmem", r -> Base.format_bytes(r.static_shmem_bytes), false)
        )
    end
    if has_dynamic_shmem
        push!(
            columns, ("Dynamic Shmem", r -> Base.format_bytes(r.dynamic_shmem_bytes), false)
        )
    end
    push!(columns, ("Block Dim", r -> join(r.block_dim, ","), false))
    push!(columns, ("Grid Dim", r -> join(r.grid_dim, ","), false))
    push!(columns, ("TensorCore", r -> r.is_kernel_using_tensor_core ? "✓" : "✗", false))
    push!(
        columns, ("Occupancy %", r -> string(round(r.occupancy_pct; digits=1)) * "%", false)
    )

    header = [c[1] for c in columns]
    duration_cols = findall(c -> c[3], columns)

    # Build data matrix
    data = Matrix{String}(undef, length(reports), length(columns))
    raw_durations = Matrix{UInt64}(undef, length(reports), 4)

    for (i, r) in enumerate(reports)
        avg_dur_ns = r.occurrences > 0 ? r.total_duration_ns ÷ r.occurrences : UInt64(0)
        raw_durations[i, 1] = r.total_duration_ns
        raw_durations[i, 2] = avg_dur_ns
        raw_durations[i, 3] = r.min_duration_ns
        raw_durations[i, 4] = r.max_duration_ns

        for (j, (_, extractor, _)) in enumerate(columns)
            data[i, j] = extractor(r)
        end
    end

    # Map duration column indices to raw_durations indices
    dur_col_to_raw = Dict(zip(duration_cols, 1:4))

    # Create highlighters using PrettyTables
    hl_top90 = PrettyTables.TextHighlighter(
        (_, i, j) -> j in duration_cols && raw_durations[i, dur_col_to_raw[j]] >= q90,
        Crayon(; foreground=:red, bold=true),
    )
    hl_top75 = PrettyTables.TextHighlighter(
        (_, i, j) ->
            j in duration_cols &&
                raw_durations[i, dur_col_to_raw[j]] >= q75 &&
                raw_durations[i, dur_col_to_raw[j]] < q90,
        Crayon(; foreground=:yellow),
    )

    pretty_table(io, data; column_labels=[header], highlighters=[hl_top90, hl_top75])
    return nothing
end

function get_framework_op_stats(xplane_file::String; include_idle::Bool=false)
    raw_bytes = xspace_to_tools_data([xplane_file], "framework_op_stats")[1]
    isempty(raw_bytes) && return _cpu_framework_op_stats(xplane_file)
    raw_data = JSON.parse(raw_bytes)
    length(raw_data) == 2 || return _cpu_framework_op_stats(xplane_file)

    data = include_idle ? raw_data[1] : raw_data[2]

    cols = data[:cols]
    rows = data[:rows]

    # Build column index mapping: column_id => position (1-indexed)
    col_indices = Dict{String,Int}(col[:id] => i for (i, col) in enumerate(cols))

    reports = Proto.tensorflow.profiler.TfStatsRecord[]
    for row in rows
        cells = row[:c]
        function get_val(id, allowmissing=false)
            allowmissing && !haskey(col_indices, id) && return 0
            return cells[col_indices[id]][:v]
        end

        push!(
            reports,
            Proto.tensorflow.profiler.TfStatsRecord(
                UInt64(get_val("rank")),
                String(get_val("host_or_device")),
                String(get_val("type")),
                String(get_val("operation")),
                UInt32(get_val("occurrences")),
                Float64(round(get_val("total_time"))),
                Float64(round(get_val("avg_time"))),
                Float64(round(get_val("total_self_time"))),
                Float64(round(get_val("avg_self_time"))),
                Float64(get_val("device_total_self_time_percent")),
                Float64(get_val("device_cumulative_total_self_time_percent")),
                Float64(get_val("host_total_self_time_percent")),
                Float64(get_val("Host_cumulative_total_self_time_percent")),
                Float64(get_val("measured_flop_rate")),
                Float64(get_val("model_flop_rate")),
                Float64(get_val("measured_memory_bw")),
                Float64(get_val("operational_intensity")),
                String(get_val("bound_by")),
                false, # Bool(get_val("eager")) <-- returns a string "Function"
                Float64(get_val("gpu_tensorcore_utilization", true)),
                Float64(get_val("hbm_bw", true)),
                Float64(get_val("cmem_read_bw", true)),
                Float64(get_val("cmem_write_bw", true)),
                Float64(get_val("vmem_read_bw", true)),
                Float64(get_val("vmem_write_bw", true)),
                Float64(get_val("hbm_operational_intensity", true)),
                Float64(get_val("cmem_read_operational_intensity", true)),
                Float64(get_val("cmem_write_operational_intensity", true)),
                Float64(get_val("vmem_read_operational_intensity", true)),
                Float64(get_val("vmem_write_operational_intensity", true)),
                Float64(get_val("bottleneck_operational_intensity", true)),
                UInt64(get_val("flops", true)),
                Float64(get_val("flops_v2", true)),
                UInt64(get_val("bytes_accessed", true)),
            ),
        )
    end

    isempty(reports) && return _cpu_framework_op_stats(xplane_file)
    return reports
end

function print_framework_op_stats(
    reports::Vector{Proto.tensorflow.profiler.TfStatsRecord}; io::IO=stdout
)
    isempty(reports) && return nothing

    # Calculate quantiles based on total_self_time_ns
    durations = [r.total_self_time_in_us * 1000 for r in reports]
    sorted_durations = sort(durations)
    n = length(sorted_durations)
    q90 = sorted_durations[max(1, ceil(Int, 0.90 * n))]
    q75 = sorted_durations[max(1, ceil(Int, 0.75 * n))]

    # Check which optional columns have data
    has_host_stats = any(r -> r.host_total_self_time_as_fraction > 0, reports)
    has_tensorcore = any(r -> r.gpu_tensorcore_utilization > 0, reports)
    has_tpu_stats = any(r -> r.hbm_bw > 0, reports)
    has_bytes_accessed = any(r -> r.bytes_accessed > 0, reports)

    # Build column definitions: (header, extractor, is_duration)
    columns = Tuple{String,Function,Bool}[]

    function data_entry!(header::String, extractor, is_duration::Bool)
        return push!(columns, (header, extractor, is_duration))
    end

    data_entry!("Operation", r -> _clip_str(r.op_name), false)
    data_entry!("Type", r -> r.op_type, false)
    data_entry!("Host/Device", r -> r.host_or_device, false)
    data_entry!("Occurrences", r -> string(r.occurrences), false)
    data_entry!("Total Self-Time (s)", r -> _timestr(r.total_self_time_in_us * 1000), true)
    data_entry!("Avg Self-Time (s)", r -> _timestr(r.avg_self_time_in_us * 1000), true)
    data_entry!(
        "Device (%)",
        r -> string(round(r.device_total_self_time_as_fraction * 100; digits=2)),
        false,
    )
    if has_host_stats
        data_entry!(
            "Host (%)",
            r -> string(round(r.host_total_self_time_as_fraction * 100; digits=2)),
            false,
        )
    end
    data_entry!(
        "Memory BW (GB/s)", r -> string(round(r.measured_memory_bw; digits=2)), false
    )
    data_entry!(
        "FLOP Rate (GFLOP/s)", r -> string(round(r.model_flop_rate; digits=2)), false
    )
    if has_tensorcore
        data_entry!(
            "TensorCore (%)",
            r -> string(round(r.gpu_tensorcore_utilization * 100; digits=1)),
            false,
        )
    end
    data_entry!("Bound By", r -> r.bound_by, false)
    if has_tpu_stats
        data_entry!("HBM BW (GB/s)", r -> string(round(r.hbm_bw; digits=2)), false)
        data_entry!(
            "CMEM Read BW (GB/s)", r -> string(round(r.cmem_read_bw; digits=2)), false
        )
        data_entry!(
            "CMEM Write BW (GB/s)", r -> string(round(r.cmem_write_bw; digits=2)), false
        )
        data_entry!(
            "VMEM Read BW (GB/s)", r -> string(round(r.vmem_read_bw; digits=2)), false
        )
        data_entry!(
            "VMEM Write BW (GB/s)", r -> string(round(r.vmem_write_bw; digits=2)), false
        )
        data_entry!(
            "HBM Operational Intensity (FLOPs/byte)",
            r -> string(round(r.hbm_operational_intensity; digits=2)),
            false,
        )
        data_entry!(
            "CMEM Read Operational Intensity (FLOPs/byte)",
            r -> string(round(r.cmem_read_operational_intensity; digits=2)),
            false,
        )
        data_entry!(
            "CMEM Write Operational Intensity (FLOPs/byte)",
            r -> string(round(r.cmem_write_operational_intensity; digits=2)),
            false,
        )
        data_entry!(
            "VMEM Read Operational Intensity (FLOPs/byte)",
            r -> string(round(r.vmem_read_operational_intensity; digits=2)),
            false,
        )
        data_entry!(
            "VMEM Write Operational Intensity (FLOPs/byte)",
            r -> string(round(r.vmem_write_operational_intensity; digits=2)),
            false,
        )
        data_entry!(
            "Bottleneck Operational Intensity (FLOPs/byte)",
            r -> string(round(r.bottleneck_operational_intensity; digits=2)),
            false,
        )
    end
    if has_bytes_accessed
        data_entry!(
            "Bytes Accessed (bytes)", r -> string(round(r.bytes_accessed; digits=2)), false
        )
    end

    header = [c[1] for c in columns]
    duration_cols = findall(c -> c[3], columns)

    # Build data matrix
    data = Matrix{String}(undef, length(reports), length(columns))
    raw_durations = Matrix{UInt64}(undef, length(reports), 2)

    for (i, r) in enumerate(reports)
        raw_durations[i, 1] = round(UInt64, max(0.0, r.total_self_time_in_us * 1000))
        raw_durations[i, 2] = round(UInt64, max(0.0, r.avg_self_time_in_us * 1000))

        for (j, (_, extractor, _)) in enumerate(columns)
            data[i, j] = extractor(r)
        end
    end

    # Map duration column indices to raw_durations indices
    dur_col_to_raw = Dict(zip(duration_cols, 1:2))

    # Create highlighters using PrettyTables
    hl_top90 = PrettyTables.TextHighlighter(
        (_, i, j) -> j in duration_cols && raw_durations[i, dur_col_to_raw[j]] >= q90,
        Crayon(; foreground=:red, bold=true),
    )
    hl_top75 = PrettyTables.TextHighlighter(
        (_, i, j) ->
            j in duration_cols &&
                raw_durations[i, dur_col_to_raw[j]] >= q75 &&
                raw_durations[i, dur_col_to_raw[j]] < q90,
        Crayon(; foreground=:yellow),
    )

    pretty_table(io, data; column_labels=[header], highlighters=[hl_top90, hl_top75])
    return nothing
end

function _print_summary_header(header::String)
    println("\n╔", "="^80 * "╗")
    println("║ " * header * " "^(79 - length(header)) * "║")
    return println("╚" * "="^80 * "╝")
end

"""
    @profile [nrepeat=1] [warmup=1] [compile_options=nothing] [profile_dir=nothing] fn(args...; kwargs...)

Profiles the given function and prints detailed kernel and framework op statistics.
`fn` will be compiled with `compile_options` if it is not already a reactant
compiled function.

Returns the result of the function call.
"""
macro profile(args...)
    fname, args, kwargs, nrepeat, warmup, compile_options, profile_dir = _extract_kwargs_from_expr(
        args...
    )

    return esc(
        quote
            local profile_result = $(profile_with_xprof)(
                $(fname),
                $(args...);
                nrepeat=$(nrepeat),
                warmup=$(warmup),
                compile_options=$(compile_options),
                profile_dir=$(profile_dir),
                $(kwargs...),
            )

            # Get the xplane file for detailed stats
            local xplane_file = profile_result.xplane_file
            local kernel_stats = $(get_kernel_stats)(xplane_file)
            local framework_stats = $(get_framework_op_stats)(xplane_file)

            if !isempty(kernel_stats.reports)
                $(_print_summary_header)("KERNEL STATISTICS")
                println()
                $(print_kernel_report)(kernel_stats)
            end

            if !isempty(framework_stats)
                $(_print_summary_header)("FRAMEWORK OP STATISTICS")
                println()
                $(print_framework_op_stats)(framework_stats)
            end

            $(_print_summary_header)("SUMMARY")
            println()
            println(profile_result.profiling_result)
            println()

            profile_result.val
        end,
    )
end

export with_profiler,
    annotate, @annotate, @time, @timed, @profile, @timed_compile, profile_compile_timings

end # module Profiler
