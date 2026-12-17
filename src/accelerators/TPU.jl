module TPU

using Reactant: Reactant
using EnumX: @enumx
using Scratch: @get_scratch!
using Downloads: Downloads
using p7zip_jll: p7zip
using FileWatching: mkpidlock

using ..Registration: register_backend

const libtpu_dir = Ref{Union{Nothing,String}}(nothing)
const RUNNING_IN_CLOUD_TPU_VM = Ref{Union{Nothing,Bool}}(nothing)

# Check https://storage.googleapis.com/libtpu-wheels/index.html for latest
const LIBTPU_VERSION = "0.0.53.dev20261114"
const LIBTPU_SO = "libtpu-$(replace(string(LIBTPU_VERSION), '.' => '_')).so"

function setup_correct_env_vars!()
    # LIBTPU_INIT_ARGS are somewhat different from XLA_FLAGS. See
    # https://github.com/EnzymeAD/Reactant.jl/actions/runs/22545998508/job/65308441694?pr=2571#step:22:1919
    # │ ERROR: Unknown command line flag 'xla_enable_enzyme_comms_opt'
    # └ ERROR: Unknown command line flag 'xla_force_host_platform_device_count'

    # LibTPU has its own internal copy of XLA which does not read the regular XLA flags
    # if !haskey(ENV, "LIBTPU_INIT_ARGS")
    #     xla_flags = "--xla_enable_enzyme_comms_opt=true"
    #     if haskey(ENV, "XLA_FLAGS")
    #         xla_flags = xla_flags * " " * ENV["XLA_FLAGS"]
    #     end
    #     ENV["LIBTPU_INIT_ARGS"] = xla_flags
    # end
end

function make_pjrt_client(;
    node_id::Integer=0,
    num_nodes::Integer=1,
    distributed_runtime_client=nothing,
    allowed_devices::Union{Nothing,Vector{Int}}=nothing,
)
    @assert node_id == 0 "`make_pjrt_client` does not support node_id"
    @assert num_nodes == 1 "`make_pjrt_client` does not support num_nodes > 1"
    @assert distributed_runtime_client === nothing "`make_pjrt_client` does not \
                                                    support distributed_runtime_client"

    if allowed_devices !== nothing
        @debug "TPUClient doesn't support allowed_devices. Ignoring the kwarg."
    end

    return Reactant.XLA.PJRT.MakeClientUsingPluginAPI(get_libtpu_path(), "tpu", "TPU")
end

function make_ifrt_client(;
    node_id::Integer=0,
    num_nodes::Integer=1,
    distributed_runtime_client=nothing,
    allowed_devices::Union{Nothing,Vector{Int}}=nothing,
)
    if allowed_devices !== nothing
        @debug "TPUClient doesn't support allowed_devices. Ignoring the kwarg."
    end

    return Reactant.XLA.IFRT.MakeIFRTPJRTClientViaPluginAPI(
        get_libtpu_path(), "tpu", "TPU"; node_id, num_nodes, distributed_runtime_client
    )
end

function __init__()
    if !Sys.isapple() && has_tpu() && !Reactant.precompiling()
        register_backend(
            "tpu";
            priority=1000,
            pjrt_initialize_function=make_pjrt_client,
            ifrt_initialize_function=make_ifrt_client,
            preinitialize_setup_function=() -> begin
                setup_correct_env_vars!() # important to do this first before cloud_tpu_init!
                setup_libtpu!()
                cloud_tpu_init!()
                nothing
            end,
        )
    end
end

function setup_libtpu!()
    path_from_env = get(ENV, "TPU_LIBRARY_PATH", nothing)
    if path_from_env !== nothing
        @assert ispath(path_from_env) "TPU_LIBRARY_PATH is not a valid path!"
        libtpu_dir[] = dirname(path_from_env)
    else
        libtpu_dir[] = @get_scratch!("libtpu")
        @debug "TPU_LIBRARY_PATH not set. Manually setting up libtpu at $(libtpu_dir[])"
        download_libtpu_if_needed(libtpu_dir[])
    end
    return nothing
end

get_libtpu_dir() = libtpu_dir[]

function get_libtpu_path()
    path_from_env = get(ENV, "TPU_LIBRARY_PATH", nothing)
    # Don't override libtpu if manually set
    if path_from_env !== nothing
        @assert ispath(path_from_env) "TPU_LIBRARY_PATH is not a valid path!"
        return path_from_env
    end

    return joinpath(get_libtpu_dir(), LIBTPU_SO)
end

function download_libtpu_if_needed(path=nothing)
    if path === nothing
        # Don't override libtpu if manually set
        get(ENV, "TPU_LIBRARY_PATH", nothing) !== nothing && return nothing
        path = get_libtpu_dir()
    end
    @assert path !== nothing "libtpu_dir is not set!"

    libtpu_path = joinpath(path, LIBTPU_SO)
    if !isfile(libtpu_path)
        # Ensure path exists before creating lock file
        !isdir(path) && mkpath(path)
        mkpidlock(joinpath(path, "download_libtpu.lock")) do
            if !isfile(libtpu_path)
                @debug "Downloading libtpu: $(LIBTPU_VERSION)"
                tmp_dir = mktempdir(path)
                zip_file_path = joinpath(tmp_dir, "tpu.zip")
                Downloads.download(
                    "https://storage.googleapis.com/libtpu-nightly-releases/wheels/libtpu/libtpu-$(LIBTPU_VERSION)+nightly-cp314-cp314-manylinux_2_31_x86_64.whl",
                    zip_file_path,
                )
                run(
                    pipeline(`$(p7zip()) x -tzip -o$(tmp_dir) -- $(zip_file_path)`, devnull)
                )
                mv(joinpath(tmp_dir, "libtpu", "libtpu.so"), libtpu_path)
                rm(tmp_dir; recursive=true)
            end
        end
    end
end

force_tpu_init() = haskey(ENV, "REACTANT_FORCE_TPU_INIT")

# https://github.com/jax-ml/jax/blob/152099ee0ef31119f16f4c2dac50d84fcb1575ef/jax/_src/hardware_utils.py#L19-L55
const _GOOGLE_PCI_VENDOR_ID = "0x1ae0"

@enumx TPUVersion begin
    Unknown
    v2
    v3
    plc
    v4
    v5p
    v5e
    v6e
    tpu7x
end

const _TPU_PCI_DEVICE_IDS = Dict(
    "0x0027" => TPUVersion.v2,
    "0x0056" => TPUVersion.plc,
    "0x005e" => TPUVersion.v4,
    "0x0062" => TPUVersion.v5p,
    "0x0063" => TPUVersion.v5e,
    "0x006f" => TPUVersion.v6e,
    "0x0076" => TPUVersion.tpu7x,
)

const NUM_AVAILABLE_TPU_CHIPS_AND_DEVICE_ID = Ref{Union{Nothing,Tuple{Int,TPUVersion.T}}}(
    nothing
)

function has_tpu()
    if RUNNING_IN_CLOUD_TPU_VM[] !== nothing
        return RUNNING_IN_CLOUD_TPU_VM[]
    end
    num_tpu_chips, _ = num_available_tpu_chips_and_device_id()
    RUNNING_IN_CLOUD_TPU_VM[] = num_tpu_chips > 0
    return RUNNING_IN_CLOUD_TPU_VM[]
end

function num_available_tpu_chips_and_device_id()
    if NUM_AVAILABLE_TPU_CHIPS_AND_DEVICE_ID[] !== nothing
        return NUM_AVAILABLE_TPU_CHIPS_AND_DEVICE_ID[]
    end

    NUM_AVAILABLE_TPU_CHIPS_AND_DEVICE_ID[] = _num_available_tpu_chips_and_device_id()
    return NUM_AVAILABLE_TPU_CHIPS_AND_DEVICE_ID[]
end

function _num_available_tpu_chips_and_device_id()
    Sys.islinux() || return 0, TPUVersion.Unknown

    devices_dir = "/sys/bus/pci/devices/"
    isdir(devices_dir) || return 0, TPUVersion.Unknown

    try
        num_chips = 0
        tpu_version = TPUVersion.Unknown
        for path in readdir(devices_dir; join=true, sort=false)
            if strip(read(joinpath(path, "vendor"), String)) != _GOOGLE_PCI_VENDOR_ID
                continue
            end

            device_id = strip(read(joinpath(path, "device"), String))
            if haskey(_TPU_PCI_DEVICE_IDS, device_id)
                num_chips += 1
                tpu_version = _TPU_PCI_DEVICE_IDS[device_id]
            end
        end
        return num_chips, tpu_version
    catch ex
        @warn "failed to query PCI device information" maxlog = 1 exception = (
            ex, catch_backtrace()
        )
    end

    return 0, TPUVersion.Unknown
end

function transparent_hugepages_enabled()
    # See https://docs.kernel.org/admin-guide/mm/transhuge.html for more
    # information about transparent huge pages.
    path = "/sys/kernel/mm/transparent_hugepage/enabled"
    return ispath(path) && strip(read(path, String)) == "[always] madvise never"
end

function cloud_tpu_init!()
    libtpu_dir = get_libtpu_dir()
    num_tpu_chips, tpu_version = num_available_tpu_chips_and_device_id()
    if num_tpu_chips == 0
        ENV["TPU_SKIP_MDS_QUERY"] = "1"
    end

    if (
        tpu_version != TPUVersion.Unknown &&
        tpu_version ≥ TPUVersion.v5e &&
        !transparent_hugepages_enabled()
    )
        @warn "Transparent hugepages are not enabled. TPU runtime startup and \
               shutdown time should be significantly improved on TPU v5e and newer. \
               If not already set, you may need to enable transparent hugepages in \
               your VM image (sudo sh -c \"echo always > \
               /sys/kernel/mm/transparent_hugepage/enabled\")"
    end

    if (libtpu_dir === nothing || num_tpu_chips == 0) && !force_tpu_init()
        return nothing
    end

    # Set environment variables
    ENV["GRPC_VERBOSITY"] = get(ENV, "GRPC_VERBOSITY", "ERROR")
    ENV["TPU_ML_PLATFORM"] = get(ENV, "TPU_ML_PLATFORM", "Reactant")
    ENV["TPU_ML_PLATFORM_VERSION"] = get(
        ENV, "TPU_ML_PLATFORM_VERSION", pkgversion(Reactant)
    )
    ENV["ENABLE_RUNTIME_UPTIME_TELEMETRY"] = get(
        ENV, "ENABLE_RUNTIME_UPTIME_TELEMETRY", "1"
    )

    # Check and update LIBTPU_INIT_ARGS
    if !occursin("--xla_tpu_use_enhanced_launch_barrier", get(ENV, "LIBTPU_INIT_ARGS", ""))
        ENV["LIBTPU_INIT_ARGS"] =
            get(ENV, "LIBTPU_INIT_ARGS", "") * " --xla_tpu_use_enhanced_launch_barrier=true"
    end
    # Raise the fusion instruction limit (default 1000) to avoid performance
    # degradation on large fused kernels.
    if !occursin(
        r"(?:^|\s)--?xla_jf_fusion_max_instruction_count_for_window_config(?:=|\s|$)",
        get(ENV, "LIBTPU_INIT_ARGS", ""),
    )
        ENV["LIBTPU_INIT_ARGS"] =
            get(ENV, "LIBTPU_INIT_ARGS", "") *
            " --xla_jf_fusion_max_instruction_count_for_window_config=4000"
    end

    # Set tensorstore variables
    ENV["TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS"] = get(
        ENV, "TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS", "60"
    )
    ENV["TENSORSTORE_CURL_LOW_SPEED_LIMIT_BYTES"] = get(
        ENV, "TENSORSTORE_CURL_LOW_SPEED_LIMIT_BYTES", "256"
    )
    return nothing
end

const _TPU_METADATA_RESPONSE_CODE_SUCCESS = 200

function skip_mds_query()
    return haskey(ENV, "TPU_SKIP_MDS_QUERY") && parse(Bool, ENV["TPU_SKIP_MDS_QUERY"])
end

function get_metadata(key)
    # Based on https://github.com/tensorflow/tensorflow/pull/40317
    gce_metadata_endpoint =
        "http://" * get(ENV, "GCE_METADATA_IP", "metadata.google.internal")
    @debug "Getting metadata for key: $(key)" gce_metadata_endpoint
    retry_count = 0
    retry_seconds = parse(Float64, get(ENV, "REACTANT_GCE_METADATA_RETRY_SECONDS", "0.5"))
    @debug "Retry seconds: $(retry_seconds)"
    api_resp = nothing

    body = nothing

    while retry_count < 6
        try
            buf = IOBuffer()
            api_resp = Downloads.request(
                "$(gce_metadata_endpoint)/computeMetadata/v1/instance/attributes/$(key)";
                headers=["Metadata-Flavor" => "Google"],
                output=buf,
                timeout=60,
            )
            body = String(take!(buf))

            api_resp.status == _TPU_METADATA_RESPONSE_CODE_SUCCESS && break
        catch err
            @warn "Error while trying to get metadata['$(key)']. Tried \
                   [$(retry_count) / 6] times" err
        end

        retry_count += 1
        sleep(retry_seconds)
    end

    if api_resp === nothing
        throw(ErrorException("Getting metadata['$(key)'] failed for 6 tries"))
    end

    return body, api_resp.status
end

function get_tpu_env_value(key)
    haskey(ENV, key) && return ENV[key]

    skip_mds_query() && return nothing

    tpu_env_data = first(get_metadata("tpu-env"))
    key_value_pairs = split(tpu_env_data, "\n")
    for key_value_pair in key_value_pairs
        # Typical line is MEGASCALE_NUM_SLICES: '2'
        if contains(key_value_pair, ':')
            row_key, value = split(key_value_pair, ':'; limit=2)
            strip(row_key) == key && return strip(strip(value), '\'')
        end
    end
    return nothing
end

has_megascale_address() = get_tpu_env_value("MEGASCALE_COORDINATOR_ADDRESS") !== nothing

end
