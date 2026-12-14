module Comm
import ..Passes: Pass, pass_name, options

"""
    LegalizeMpiToNcclPass(; kwargs...)

`legalize-mpi-to-nccl`: Lower comm.mpi ops to comm.nccl ops
"""
@kwdef struct LegalizeMpiToNcclPass <: Pass
end
pass_name(::LegalizeMpiToNcclPass) = "legalize-mpi-to-nccl"

"""
    LowerCommToJITPass(; kwargs...)

`lower-comm-to-jit`: Lower Comm ops to `enzymexla.jit_call`

# Options
- `mpi_request_width::UInt32=64`: Bit width of `MPI_Request` in the target MPI implementation (e.g. 32 for MPICH, 64 for Open MPI on 64-bit platforms)
"""
@kwdef struct LowerCommToJITPass <: Pass
    mpi_request_width::Union{Nothing,UInt32} = nothing
end
pass_name(::LowerCommToJITPass) = "lower-comm-to-jit"
options(::LowerCommToJITPass) = (; mpi_request_width="mpi_request_width", )

"""
    LowerCommToStablehloPass(; kwargs...)

`lower-comm-to-stablehlo`: Lower Comm ops to `stablehlo.custom_call`
"""
@kwdef struct LowerCommToStablehloPass <: Pass
end
pass_name(::LowerCommToStablehloPass) = "lower-comm-to-stablehlo"

end # Comm
