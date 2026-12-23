"""
    SetLogLevel(level::Integer)

Set the least severe XLA (and other C++ runtime) log messages printed to
stderr: `0` for INFO, `1` for WARNING (the default), `2` for ERROR and `3` for
FATAL. It can be called at any time after loading Reactant. The initial level
can also be chosen by setting the `TF_CPP_MIN_LOG_LEVEL` environment variable
before loading Reactant.
"""
SetLogLevel(x) = MLIR.API.SetLogLevel(x)

struct ReactantInternalError <: Base.Exception
    msg::String
end

function Base.showerror(io::IO, ece::ReactantInternalError)
    print(io, ece.msg, '\n')
    Base.Experimental.show_error_hints(io, ece)
    return nothing
end

function reactant_err(msg::Cstring)::Cvoid
    throw(ReactantInternalError(Base.unsafe_string(msg)))
end

# https://github.com/openxla/xla/blob/4bfb5c82a427151d6fe5acad8ebe12cee403036a/xla/xla_data.proto#L29
primitive_types_list = [
    (1, Bool),
    (2, Int8),
    (6, UInt8),
    (3, Int16),
    (7, UInt16),
    (4, Int32),
    (8, UInt32),
    (5, Int64),
    (9, UInt64),
    (10, Float16),
    (11, Float32),
    (19, Reactant.F8E5M2),
    (20, Reactant.F8E4M3FN),
    (23, Reactant.F8E4M3B11FNUZ),
    (24, Reactant.F8E5M2FNUZ),
    (25, Reactant.F8E4M3FNUZ),
    (12, Float64),
    (15, Complex{Float32}),
    (18, Complex{Float64}),
]

push!(primitive_types_list, (16, Reactant.BFloat16))

for (int_val, jl_type) in primitive_types_list
    @eval begin
        @inline primitive_type(::Type{$(jl_type)}) = $(int_val)
        @inline julia_type(::Val{$(int_val)}) = $(jl_type)
    end
end

@inline julia_type(@nospecialize(x::Integer)) = julia_type(Val(Int64(x)))

function unsafe_string_and_free(str::Cstring, args...)
    str_jl = unsafe_string(str, args...)
    @ccall free(str::Cstring)::Cvoid
    return str_jl
end

# Read `n` C-owned `PJRT_NamedValue` entries into a `Dict`, copying strings and arrays into
# Julia-owned memory. Callers must keep the backing C buffers alive across this call.
function unsafe_load_pjrt_named_values(
    ptr::Ptr{CAPI.PJRT_NamedValue}, n::Integer; invalid_argument_error=ArgumentError
)
    values = Dict{String,Any}()
    n <= 0 && return values
    ptr == C_NULL && throw(
        invalid_argument_error(
            "cannot load $n PJRT_NamedValue entries from null pointer"
        ),
    )
    sizehint!(values, Int(n))
    for i in 1:n
        nv = ptr + (i - 1) * sizeof(CAPI.PJRT_NamedValue)
        name_size = unsafe_load(nv.name_size)
        name = if name_size == 0
            ""
        else
            unsafe_string(Ptr{UInt8}(unsafe_load(nv.name)), name_size)
        end
        type = unsafe_load(nv.type)
        size = unsafe_load(nv.value_size)
        values[name] = if type == CAPI.PJRT_NamedValue_kString
            size == 0 ? "" : unsafe_string(Ptr{UInt8}(unsafe_load(nv.string_value)), size)
        elseif type == CAPI.PJRT_NamedValue_kInt64
            unsafe_load(nv.int64_value)
        elseif type == CAPI.PJRT_NamedValue_kInt64List
            if size == 0
                Int64[]
            else
                copy(unsafe_wrap(Vector{Int64}, unsafe_load(nv.int64_array_value), size))
            end
        elseif type == CAPI.PJRT_NamedValue_kFloat
            unsafe_load(nv.float_value)
        elseif type == CAPI.PJRT_NamedValue_kBool
            unsafe_load(nv.bool_value)
        else
            throw(invalid_argument_error("named value `$name` has unknown type $type"))
        end
    end
    return values
end
