const bazel_cmd = if !isnothing(Sys.which("bazelisk"))
    "bazelisk"
elseif !isnothing(Sys.which("bazel"))
    "bazel"
else
    error("Could not find `bazel` or `bazelisk` in PATH!")
end

pass_files = [
    "Transforms.jl",
    "Enzyme.jl",
    "EnzymeXLA.jl",
    "Comm.jl",
    "Conversion.jl",
    "Affine.jl",
    "GPU.jl",
    "GPUNVVM.jl",
    "GPUROCDL.jl",
    "Transform.jl",
    "Mhlo.jl",
    "StablehloExt.jl",
    "Stablehlo.jl",
    "SdyExport.jl",
]
bazel_targets = ["//:Passes/$f" for f in pass_files]

# Same flags as `make-bindings.jl`, so that its Bazel cache is reused
run(
    Cmd(
        `$(bazel_cmd) build --action_env=JULIA=$(Base.julia_cmd().exec[1]) --jobs=$(Threads.nthreads()) --action_env=JULIA_DEPOT_PATH=$(join(Base.DEPOT_PATH, ':')) --strategy=Genrule=local --repo_env HERMETIC_PYTHON_VERSION="3.12" --check_visibility=false --verbose_failures $bazel_targets`;
        dir=@__DIR__,
    ),
)

dst_dir = joinpath(dirname(dirname(@__DIR__)), "src", "mlir", "Passes")
mkpath(dst_dir)
for file in pass_files
    Base.Filesystem.cp(
        joinpath(@__DIR__, "bazel-bin", "Passes", file), joinpath(dst_dir, file); force=true
    )
end
