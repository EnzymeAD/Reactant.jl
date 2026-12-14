
"""
    LegalizeMpiToNcclPass(; kwargs...)

`legalize-mpi-to-nccl`: Lower comm.mpi ops to comm.nccl ops
"""
@kwdef struct LegalizeMpiToNcclPass <: Pass end
argument(::LegalizeMpiToNcclPass) = "legalize-mpi-to-nccl"
export LegalizeMpiToNcclPass

"""
    LowerCommToJITPass(; kwargs...)

`lower-comm-to-jit`: Lower Comm ops to `enzymexla.jit_call`

# Options
- `mpi_request_width::Cuint=64`: Bit width of `MPI_Request` in the target MPI implementation (e.g. 32 for MPICH, 64 for Open MPI on 64-bit platforms)
"""
@kwdef struct LowerCommToJITPass <: Pass
    mpi_request_width::Union{Nothing,Cuint} = nothing
end
argument(::LowerCommToJITPass) = "lower-comm-to-jit"
export LowerCommToJITPass
options(pass::LowerCommToJITPass) = ("mpi_request_width" => pass.mpi_request_width,)

"""
    LowerCommToStablehloPass(; kwargs...)

`lower-comm-to-stablehlo`: Lower Comm ops to `stablehlo.custom_call`
"""
@kwdef struct LowerCommToStablehloPass <: Pass end
argument(::LowerCommToStablehloPass) = "lower-comm-to-stablehlo"
export LowerCommToStablehloPass
