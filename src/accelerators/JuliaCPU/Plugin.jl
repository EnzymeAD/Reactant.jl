struct JuliaPlugin <: AbstractPlugin end

create_client(::JuliaPlugin, ::Dict{String,Any}) = JuliaClient()

function attributes(::JuliaPlugin)
    current = let io = IOBuffer()
        cb, data = IR.c_print_callback(io)
        API.stablehloGetCurrentVersion(cb, data)
        parse.(Int64, split(String(take!(io)), '.'))
    end
    minimum = let io = IOBuffer()
        cb, data = IR.c_print_callback(io)
        API.stablehloGetMinimumVersion(cb, data)
        parse.(Int64, split(String(take!(io)), '.'))
    end
    return ("stablehlo_current_version" => current, "stablehlo_minimum_version" => minimum)
end
