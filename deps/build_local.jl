# Invoke with
# `julia --project=deps deps/build_local.jl [--debug] [--backend=auto/cpu/cuda/rocm]`

# the pre-built ReactantExtra_jll might not be loadable on this platform
Reactant_jll = Base.UUID("0192cb87-2b54-54ad-80e0-3be72ad8a3c0")

using ArgParse

using Libdl

using Preferences

# adapted from `cudaRuntimeGetVersion` in CUDA_Runtime_jll
function cuDriverGetVersion(library_handle)
    function_handle = Libdl.dlsym(library_handle, "cuDriverGetVersion"; throw_error=false)
    if function_handle === nothing
        @debug "CUDA Driver library seems invalid (does not contain 'cuDriverGetVersion')"
        return nothing
    end
    version_ref = Ref{Cint}()
    status = ccall(function_handle, Cint, (Ptr{Cint},), version_ref)
    if status != 0
        @debug "Call to 'cuDriverGetVersion' failed with status $(status)"
        return nothing
    end
    major, ver = divrem(version_ref[], 1000)
    minor, patch = divrem(ver, 10)
    version = VersionNumber(major, minor, patch)
    @debug "Detected CUDA Driver version $(version)"
    return version
end

function get_cuda_version()
    cuname = if Sys.iswindows()
        Libdl.find_library("nvcuda")
    else
        Libdl.find_library(["libcuda.so.1", "libcuda.so"])
    end

    if cuname == ""
        return nothing
    end

    handle = Libdl.dlopen(cuname)
    current_cuda_version = cuDriverGetVersion(handle)
    path = Libdl.dlpath(handle)
    Libdl.dlclose(handle)
    return current_cuda_version
end

function amdDriverInitialized()::Bool
    amdgpu_module_path = "/sys/module/amdgpu"

    # First, check if the driver's module directory exists.
    if isdir(amdgpu_module_path)
        initstate_path = joinpath(amdgpu_module_path, "initstate")

        if isfile(initstate_path)
            # Case 1: The driver is a loadable module.
            # We need to read its state to see if it's 'live'.
            # The `open...do` block ensures the file is closed automatically.
            found = open(initstate_path) do file
                contains(read(file, String), "live")
            end
            if found
                @debug "Detected AMD live driver"
            end
            return true
        else
            # Case 2: The directory exists but `initstate` does not.
            # This implies the driver is built into the kernel and is active.
            @debug "Detected AMD driver built into kernel"
            return true
        end
    end

    # If the directory doesn't exist, the driver isn't available.
    return false
end

s = ArgParseSettings()
#! format: off
@add_arg_table! s begin
    "--debug"
        help = "Build with debug mode (-c dbg)."
        action = :store_true
    "--backend"
        help = "Build with the specified backend (auto, cpu, cuda, rocm). A ROCm build uses the installation at ROCM_PATH, or else the distribution that ROCm_Runtime provides for the GPUs of this machine."
        default = "auto"
        arg_type = String
    "--gcc_host_compiler_path"
        help = "Path to the gcc host compiler."
        default = something(Sys.which("gcc"), "/usr/bin/gcc")
        arg_type = String
    "--cc"
        default = something(Sys.which("clang"), Sys.which("cc"), Sys.which("gcc"), "/usr/bin/cc")
        arg_type = String
    "--hermetic_python_version"
        help = "Hermetic Python version."
        default = "3.12"
        arg_type = String
    "--jobs"
        help = "Number of parallel jobs."
        default = Sys.CPU_THREADS
        arg_type = Int
    "--copt"
        help = "Options to be passed to the C compiler.  Can be used multiple times."
        action = :append_arg
        arg_type = String
    "--cxxopt"
        help = "Options to be passed to the C++ compiler.  Can be used multiple times."
        action = :append_arg
        arg_type = String
    "--extraopt"
        help = "Extra options to be passed to Bazel.  Can be used multiple times."
        action = :append_arg
        arg_type = String
    "--color"
        help = "Set to `yes` to enable color output, or `no` to disable it. Defaults to same color setting as the Julia process."
        default = something(Base.have_color, false) ? "yes" : "no"
        arg_type = String
    "--cache"
        help = "Build with bazel cache."
        action = :store_true
    "--push-cache"
        help = "Build and store to bazel cache."
        action = :store_true
    "--test"
        help = "Build and run the ReactantExtra C++ unit tests."
        action = :store_true
end
#! format: on
parsed_args = parse_args(ARGS, s)

println("Parsed args:")
for (k, v) in parsed_args
    println("  $k = $v")
end
println()

source_dir = joinpath(@__DIR__, "ReactantExtra")

#--repo_env TF_NEED_ROCM=1
#--define=using_rocm=true --define=using_rocm_hipcc=true
#--action_env TF_ROCM_AMDGPU_TARGETS="gfx900,gfx906,gfx908,gfx90a,gfx1030"

# --repo_env TF_NEED_CUDA=1
# --repo_env TF_NVCC_CLANG=1
# --repo_env TF_NCCL_USE_STUB=1
# --repo_env HERMETIC_CUDA_COMPUTE_CAPABILITIES="sm_60,sm_70,sm_80,compute_90"
# --@xla//xla/python:jax_cuda_pip_rpaths=true
# --repo_env=HERMETIC_CUDA_VERSION="12.3.2"
# --repo_env=HERMETIC_CUDNN_VERSION="9.1.1"
# --@local_config_cuda//cuda:include_cuda_libs=true
# --@local_config_cuda//:enable_cuda
# --@local_config_cuda//:cuda_compiler=nvcc
# --crosstool_top="@local_config_cuda//crosstool:toolchain"

abstract type AbstractBackend end
struct CPUBackend <: AbstractBackend end
struct CUDABackend <: AbstractBackend
    version::VersionNumber
    CUDABackend(ver::VersionNumber) = new(VersionNumber(ver.major))
end

struct ROCMBackend <: AbstractBackend end

function parse_build_backend(str::String)::AbstractBackend
    if str == "cpu"
        return CPUBackend()
    elseif str == "cuda12"
        return CUDABackend(v"12")
    elseif str == "cuda13"
        return CUDABackend(v"13")
    elseif str == "rocm"
        return ROCMBackend()
    end

    if str in ("auto", "cuda", "rocm")
        cuda_ver = get_cuda_version()
        if !isnothing(cuda_ver)
            return CUDABackend(get_cuda_version())
        else
            if str == "cuda"
                throw(
                    AssertionError(
                        "Could not detect cuda version, but requested cuda with auto version build",
                    ),
                )
            end
        end
        if amdDriverInitialized()
            return ROCMBackend()
        else
            if str == "rocm"
                throw(
                    AssertionError(
                        "Could not detect ROCm device, but requested ROCm with auto version build",
                    ),
                )
            end
        end
        return CPUBackend()
    else
        error("Unknown backend '$(str)'")
    end
end

build_kind = parsed_args["debug"] ? "dbg" : "opt"

build_backend = parse_build_backend(parsed_args["backend"])

arg = if build_backend == CUDABackend(v"12")
    "--config=cuda12"
elseif build_backend == CUDABackend(v"13")
    "--config=cuda13"
elseif build_backend == ROCMBackend()
    "--config=rocm"
elseif build_backend == CPUBackend()
    ""
else
    throw(AssertionError("Unknown backend `$build_backend`"))
end

bazel_cmd = if !isnothing(Sys.which("bazelisk"))
    "bazelisk"
elseif !isnothing(Sys.which("bazel"))
    "bazel"
else
    error("Could not find `bazel` or `bazelisk` in PATH!")
end

@info "Building JLL with $(bazel_cmd)"

gcc_host_compiler_path = parsed_args["gcc_host_compiler_path"]
cc = parsed_args["cc"]
hermetic_python_version = parsed_args["hermetic_python_version"]

# Try to guess if `cc` is GCC and get its version number.
cc_is_gcc, gcc_version = let
    io = IOBuffer()
    run(pipeline(ignorestatus(`$(cc) --version`); stdout=io))
    version_string = String(take!(io))
    # Detecing GCC is hard, the name "gcc" may not appear anywhere in the
    # version string, but on the second line there should be FSF.
    m = match(
        r"\([^)]+\) (\d+\.\d+\.\d+).*\n.*Free Software Foundation, Inc\.",
        version_string,
    )
    if !isnothing(m)
        true, VersionNumber(m[1])
    else
        false, v"0"
    end
end

build_cmd_list = [bazel_cmd, "build"]
if !isempty(arg)
    push!(build_cmd_list, arg)
    push!(build_cmd_list, "--config=cuda_static")
end
if build_backend isa ROCMBackend
    # With its "local" preference set, ROCm_Runtime detects the GPUs of this
    # machine without downloading the ROCm distribution for them.
    use_local_rocm = haskey(ENV, "ROCM_PATH")
    set_preferences!(
        Base.UUID("3129f4d2-de71-4ff3-9833-76037e3ea355"),
        "local" => use_local_rocm;
        force=true,
    )
    @eval using ROCm_Runtime
    rocm_archs = Base.invokelatest(ROCm_Runtime.rocm_arch)

    if !use_local_rocm
        Base.invokelatest(ROCm_Runtime.is_available) || error(
            "ROCm_Runtime provides no ROCm distribution for this machine (detected GPU " *
            "architectures: $(join(rocm_archs, ", "))). Point ROCM_PATH at a ROCm " *
            "installation to build against it instead.",
        )
        rocm_path = ROCm_Runtime.artifact_dir
        @info "Building against the ROCm distribution of ROCm_Runtime" rocm_path
        push!(build_cmd_list, "--repo_env=ROCM_PATH=$(rocm_path)")
        # hipcc reads these to find its clang and the device libraries.
        push!(build_cmd_list, "--repo_env=HIP_CLANG_PATH=$(rocm_path)/lib/llvm/bin")
        push!(build_cmd_list, "--repo_env=DEVICE_LIB_PATH=$(rocm_path)/amdgcn/bitcode")
    end

    # Compile device code for the GPUs of this machine, e.g. "gfx1100".
    amdgpu_targets = [first(split(arch, r"[_-]")) for arch in rocm_archs]
    if !isempty(amdgpu_targets)
        push!(
            build_cmd_list,
            "--action_env=TF_ROCM_AMDGPU_TARGETS=$(join(amdgpu_targets, ","))",
        )
    end
end
if parsed_args["cache"]
    push!(build_cmd_list, "--config=public_cache")
end
if parsed_args["push-cache"]
    push!(build_cmd_list, "--config=public_cache_push")
end
append!(build_cmd_list, ["-c", "$(build_kind)"])
push!(build_cmd_list, "--action_env=JULIA=$(Base.julia_cmd().exec[1])")
push!(build_cmd_list, "--repo_env=HERMETIC_PYTHON_VERSION=$(hermetic_python_version)")
if !isempty(gcc_host_compiler_path)
    push!(build_cmd_list, "--repo_env=GCC_HOST_COMPILER_PATH=$(gcc_host_compiler_path)")
end
push!(build_cmd_list, "--repo_env=CC=$(cc)")
push!(build_cmd_list, "--check_visibility=false")
push!(build_cmd_list, "--verbose_failures")
push!(build_cmd_list, "--jobs=$(parsed_args["jobs"])")
push!(build_cmd_list, "--experimental_ui_max_stdouterr_bytes=-1")
push!(build_cmd_list, "--spawn_strategy=local")

# Many deps require C++17 aligned allocation which is not available on
# old macOS libc++
if Sys.isapple()
    push!(build_cmd_list, "--macos_minimum_os=13.3")
    push!(build_cmd_list, "--host_macos_minimum_os=13.3")
end

for opt in parsed_args["copt"]
    push!(build_cmd_list, "--copt=$(opt)")
end
for opt in parsed_args["cxxopt"]
    push!(build_cmd_list, "--cxxopt=$(opt)")
end
for opt in parsed_args["extraopt"]
    push!(build_cmd_list, opt)
end
# Some versions of GCC can't deal with some components of XLA, disable them if necessary.
if cc_is_gcc
    arch = Base.BinaryPlatforms.arch(Base.BinaryPlatforms.HostPlatform())
    if arch == "x86_64"
        if gcc_version < v"13"
            push!(build_cmd_list, "--define=xnn_enable_avxvnniint8=false")
        end
        if gcc_version < v"12"
            push!(build_cmd_list, "--define=xnn_enable_avx512fp16=false")
        end
        if gcc_version < v"11"
            # TODO(#2247): this is not sufficient to complete a build with GCC 10.
            push!(build_cmd_list, "--define=xnn_enable_avxvnni=false")
        end
    end
else
    push!(build_cmd_list, "--copt=-Wno-unused-command-line-argument")
end

if Sys.isapple()
    # Native macOS build: use the local Apple toolchain. The jll builds cross-compile
    # from Linux with `--config=macos` instead, so keep these flags out of that config.
    push!(build_cmd_list, "--config=macos_local")

    # With only the Command Line Tools installed (no Xcode.app), Bazel can't detect any
    # Xcode version and falls back to its default macOS SDK (10.11), which `xcrun` can't
    # find. Pass the SDK version actually available on this machine.
    macos_sdk_version = strip(read(`xcrun --sdk macosx --show-sdk-version`, String))
    push!(build_cmd_list, "--macos_sdk_version=$(macos_sdk_version)")
end

if !isnothing(Sys.which("lld"))
    push!(build_cmd_list, "--linkopt=-fuse-ld=lld")
end

push!(build_cmd_list, "--copt=-Wno-private-header")
push!(build_cmd_list, "--color=$(parsed_args["color"])")
push!(build_cmd_list, "@enzyme_ad//src/enzyme_ad/jax/ReactantExtra:libReactantExtra.so")

@info "About to run Bazel\n" * join(build_cmd_list, " \\\n  ")
run(Cmd(Cmd(build_cmd_list); dir=source_dir))

if parsed_args["test"]
    test_cmd_list = copy(build_cmd_list)
    test_cmd_list[2] = "test"
    test_cmd_list[end] = "@enzyme_ad//src/enzyme_ad/jax/ReactantExtra/test:all"
    push!(test_cmd_list, "--test_output=errors")
    @info "About to run Bazel tests\n" * join(test_cmd_list, " \\\n  ")
    run(Cmd(Cmd(test_cmd_list); dir=source_dir))
end

build_dir = joinpath(
    source_dir,
    "bazel-bin",
    "external",
    "enzyme_ad",
    "src",
    "enzyme_ad",
    "jax",
    "ReactantExtra",
)

# Discover built libraries
built_libs = filter(readdir(build_dir)) do file
    return endswith(file, "Extra.so") && startswith(file, "lib")
end

lib_path = joinpath(build_dir, only(built_libs))
isfile(lib_path) || error("Could not find library $lib_path in build directory")

if build_backend isa CUDABackend
    for path in (
        joinpath("bin", "ptxas"),
        joinpath("bin", "fatbinary"),
        joinpath("nvvm", "libdevice", "libdevice.10.bc"),
    )
        full_path = joinpath(build_dir, "cuda", path)
        if !Base.Filesystem.ispath(full_path)
            source = joinpath(
                build_dir,
                "libReactantExtra.so.runfiles",
                # libdevice's directory was moved in CUDA 13, before was in same
                # dir as ptxas and fatbinary
                if contains(basename(path), "libdevice") && build_backend.version >= v"13"
                    "cuda_nvvm"
                else
                    "cuda_nvcc"
                end,
                path,
            )
            if !Base.Filesystem.ispath(source)
                error(
                    "File $(source) does not exist, are you sure it is where you expect it to be?",
                )
            end
            Base.Filesystem.mkpath(dirname(full_path))
            @info "Symlinking $(full_path) -> $(source)"
            Base.Filesystem.symlink(source, full_path)
        end
    end
end

# Tell ReactantExtra_jll to load our library instead of the default artifact one
set_preferences!(
    joinpath(dirname(@__DIR__), "LocalPreferences.toml"),
    "Reactant_jll",
    "libReactantExtra_path" => lib_path;
    force=true,
)
