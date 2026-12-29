using .TracedUtils: get_mlir_data, get_paths, set_paths!

@enum TraceMode begin
    ConcreteToTraced = 1
    TracedTrack = 2
    TracedToConcrete = 3
    ArrayToConcrete = 4
    TracedSetPath = 5
    TracedToTypes = 6
    NoStopTracedTrack = 7
    TracedToJAX = 8
end

function convert_to_jax_dtype_struct end
function jax_dtype_struct_type end

struct VisitedObject
    id::Int
end

is_traced_number(x::Type) = false
Base.@nospecializeinfer is_traced_number(@nospecialize(T::Type{<:TracedRNumber})) = true

function traced_type_inner end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{Union{}}), @nospecialize(args...)
)
    return T
end

for T in (
    DataType,
    Module,
    Nothing,
    Symbol,
    AbstractChar,
    AbstractString,
    AbstractFloat,
    Integer,
    RNumber,
    Val,
    VersionNumber,
    Sharding.Mesh,
)
    @eval Base.@nospecializeinfer function traced_type_inner(
        @nospecialize(T::Type{<:$T}),
        seen,
        @nospecialize(mode::TraceMode),
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
        return T
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{<:ReactantPrimitive}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == ArrayToConcrete && T <: track_numbers
        if runtime isa Val{:PJRT}
            return ConcretePJRTNumber{T,_unwrap_val(ndevices)}
        elseif runtime isa Val{:IFRT}
            return ConcreteIFRTNumber{T}
        else
            error("Unsupported runtime $runtime")
        end
    elseif (mode == NoStopTracedTrack || mode == TracedTrack || mode == TracedSetPath) &&
        T <: track_numbers
        return TracedRNumber{T}
    end
    return T
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(C::Type{<:Complex}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    C isa UnionAll || return Complex{
        traced_type_inner(C.parameters[1], seen, mode, track_numbers, ndevices, runtime)
    }
    return C
end

Base.@nospecializeinfer function traced_tuple_type_inner(
    @nospecialize(T::Type{<:Tuple}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if T === Tuple
        return T
    end
    if T isa UnionAll
        if T.var.lb === Union{} && T.var.ub === Any
            return UnionAll(
                T.var,
                traced_type_inner(T.body, seen, mode, track_numbers, ndevices, runtime),
            )
        end
        throw(AssertionError(lazy"Type $T is not concrete type or concrete tuple"))
    end
    TT = Union{Type,Core.TypeofVararg,TypeVar}[]
    params = (T::DataType).parameters::Core.SimpleVector
    for i in 1:length(params)
        st = traced_type_inner(params[i], seen, mode, track_numbers, ndevices, runtime)
        push!(TT, st)
    end
    return Tuple{TT...}
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{<:Tuple}),
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    return traced_tuple_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Core.TypeofVararg),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    return Vararg{traced_type_inner(T.T, seen, mode, track_numbers, ndevices, runtime),T.N}
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::TypeVar),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if T.lb === Union{} && T.ub === Any
        return T
    else
        lb = traced_type_inner(T.lb, seen, mode, track_numbers, ndevices, runtime)
        ub = traced_type_inner(T.ub, seen, mode, track_numbers, ndevices, runtime)
        if lb === T.lb && ub === T.ub
            return T
        end
        return TypeVar(T.name, lb, ub)
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{<:NamedTuple}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if T isa UnionAll
        v = traced_type_inner(T.var, seen, mode, track_numbers, ndevices, runtime)
        if v === T.var
            body = traced_type_inner(T.body, seen, mode, track_numbers, ndevices, runtime)
            return body === T.body ? T : UnionAll(T.var, body)
        elseif T.body isa DataType && T.body.parameters[2] === T.var
            return UnionAll(v, NamedTuple{T.body.parameters[1],v})
        end
        return T
    end
    N = T.parameters[1]
    V = T.parameters[2]
    return NamedTuple{N,traced_type_inner(V, seen, mode, track_numbers, ndevices, runtime)}
end

Base.@nospecializeinfer @inline dict_key(::Type{<:AbstractDict}) = nothing
Base.@nospecializeinfer @inline dict_key(::Type{<:AbstractDict{K}}) where {K} = K
Base.@nospecializeinfer @inline dict_value(::Type{<:AbstractDict}) = nothing
Base.@nospecializeinfer @inline function dict_value(
    T::Type{<:(AbstractDict{K,V} where {K})}
) where {V}
    if @isdefined(V)
        V
    elseif T <: UnionAll
        dict_value(T.body)
    elseif T <: Dict && length(T.parameters) >= 2
        T.parameters[2]
    else
        error(lazy"Could not get element type of $T")
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{<:AbstractDict}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    V = dict_value(T)
    if V === nothing
        return T
    else
        K = dict_key(T)
        V2 = traced_type_inner(V, seen, mode, track_numbers, ndevices, runtime)
        if V == V2
            return T
        end
        dictty = if T isa UnionAll
            T.body.name.wrapper
        else
            T.name.wrapper
        end
        if K !== nothing
            return dictty{K,V2}
        else
            return (dictty{KT,V2} where {KT})
        end
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(PT::Type{<:Base.Pairs}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime),
)
    if PT isa UnionAll
        if PT.var.lb === Union{} && PT.var.ub === Any
            body = traced_type_inner(PT.body, seen, mode, track_numbers, ndevices, runtime)
            return body === PT.body ? PT : UnionAll(PT.var, body)
        end
        return PT
    end
    K, V, I, A = PT.parameters
    I2 = traced_type_inner(I, seen, mode, track_numbers, ndevices, runtime)
    A2 = traced_type_inner(A, seen, mode, track_numbers, ndevices, runtime)
    A_closed =
        A isa Type &&
        !Base.has_free_typevars(A) &&
        A2 isa Type &&
        !Base.has_free_typevars(A2)
    I_closed =
        I isa Type &&
        !Base.has_free_typevars(I) &&
        I2 isa Type &&
        !Base.has_free_typevars(I2)
    V2 = if A_closed && V === eltype(A)
        eltype(A2)
    else
        traced_type_inner(V, seen, mode, track_numbers, ndevices, runtime)
    end
    K2 = if I_closed && I !== Nothing && K === eltype(I)
        eltype(I2)
    elseif I === Nothing &&
        I2 === Nothing &&
        A_closed &&
        A !== Union{} &&
        A2 !== Union{} &&
        K === keytype(A)
        keytype(A2)
    else
        traced_type_inner(K, seen, mode, track_numbers, ndevices, runtime)
    end
    if K2 === K && V2 === V && I2 === I && A2 === A
        return PT
    end
    return Base.Pairs{K2,V2,I2,A2}
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T0::Type{<:ConcretePJRTNumber}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    T = Base.unwrap_unionall(T0).parameters[1]

    if mode == ConcreteToTraced
        return T0 isa UnionAll ? TracedRNumber : TracedRNumber{T}
    elseif mode == TracedToConcrete
        return T0
    elseif mode == ArrayToConcrete
        @assert runtime isa Val{:PJRT}
        if T0 isa UnionAll
            return ConcretePJRTNumber{T,_unwrap_val(ndevices)} where {T}
        else
            return ConcretePJRTNumber{T,_unwrap_val(ndevices)}
        end
    else
        throw("Unsupported mode: $mode")
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T0::Type{<:ConcreteIFRTNumber}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    T = Base.unwrap_unionall(T0).parameters[1]

    if mode == ConcreteToTraced
        return T0 isa UnionAll ? TracedRNumber : TracedRNumber{T}
    elseif mode == TracedToConcrete
        return T0
    elseif mode == ArrayToConcrete
        @assert runtime isa Val{:IFRT}
        return T0 isa UnionAll ? ConcreteIFRTNumber : ConcreteIFRTNumber{T}
    else
        throw("Unsupported mode: $mode")
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(A::Type{<:ConcretePJRTArray}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == ConcreteToTraced
        A´ = Base.unwrap_unionall(A)
        T, N, _ = A´.parameters
        A´´ = TracedRArray{T,N}
        A_ret = N isa Core.TypeVar ? UnionAll(N, A´´) : A´´
        A_ret2 = T isa Core.TypeVar ? UnionAll(T, A_ret) : A_ret
        return A_ret2
    elseif mode == TracedToConcrete
        return T
    elseif mode == ArrayToConcrete
        @assert runtime isa Val{:PJRT}
        A´ = Base.unwrap_unionall(A)
        T, N, _ = A´.parameters
        A´´ = ConcretePJRTArray{T,N,_unwrap_val(ndevices)}
        A_ret = N isa Core.TypeVar ? UnionAll(N, A´´) : A´´
        A_ret2 = T isa Core.TypeVar ? UnionAll(T, A_ret) : A_ret
        return A_ret2
    else
        throw("Unsupported mode: $mode")
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(A::Type{<:ConcreteIFRTArray}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == ConcreteToTraced
        A´ = Base.unwrap_unionall(A)
        T, N = A´.parameters
        A´´ = TracedRArray{T,N}
        A_ret = N isa Core.TypeVar ? UnionAll(N, A´´) : A´´
        A_ret2 = T isa Core.TypeVar ? UnionAll(T, A_ret) : A_ret
        return A_ret2
    elseif mode == TracedToConcrete
        return T
    elseif mode == ArrayToConcrete
        @assert runtime isa Val{:PJRT}
        A´ = Base.unwrap_unionall(A)
        T, N = A´.parameters
        A´´ = ConcreteIFRTArray{T,N}
        A_ret = N isa Core.TypeVar ? UnionAll(N, A´´) : A´´
        A_ret2 = T isa Core.TypeVar ? UnionAll(T, A_ret) : A_ret
        return A_ret2
    else
        throw("Unsupported mode: $mode")
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{MissingTracedValue}),
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    return error("This should not happen")
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{<:TracedRArray}),
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == ConcreteToTraced
        throw("TracedRArray cannot be traced")
    elseif mode == TracedToConcrete
        T´ = Base.unwrap_unionall(T)
        ElT, N = T´.parameters
        if runtime isa Val{:PJRT}
            A = ConcretePJRTArray{ElT,N,_unwrap_val(ndevices)}
        elseif runtime isa Val{:IFRT}
            A = ConcreteIFRTArray{
                ElT,
                N,
                Nothing, # TODO(#2251): check if we can ensure no padding??
            }
        else
            error("Unsupported runtime $runtime")
        end
        return Base.rewrap_unionall(A, T)
    elseif mode == TracedToJAX
        return jax_dtype_struct_type(T)
    elseif mode == TracedTrack || mode == NoStopTracedTrack || mode == TracedSetPath
        return T
    else
        throw("Abstract RArray cannot be made concrete in mode $mode")
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{<:TracedRNumber}),
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == ConcreteToTraced
        throw("TracedRNumber cannot be traced")
    elseif mode == TracedToConcrete
        if runtime isa Val{:PJRT}
            if T isa UnionAll
                return UnionAll(T.var, ConcretePJRTNumber{T.var,_unwrap_val(ndevices)})
            end
            return ConcretePJRTNumber{T.parameters[1],_unwrap_val(ndevices)}
        elseif runtime isa Val{:IFRT}
            if T isa UnionAll
                return UnionAll(T.var, ConcreteIFRTNumber{T.var})
            end
            return ConcreteIFRTNumber{T.parameters[1]}
        end
        error("Unsupported runtime $runtime")
    elseif mode == TracedToJAX
        return jax_dtype_struct_type(T)
    elseif mode == TracedTrack || mode == NoStopTracedTrack || mode == TracedSetPath
        return T
    else
        throw("Abstract RNumber cannot be made concrete in mode $mode")
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(A::Type{AbstractArray}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    return A
end

Base.@nospecializeinfer function traced_type_inner(
    A::Type{AbstractArray{T}},
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {T}
    if mode == ConcreteToTraced
        return AbstractArray{
            traced_type_inner(eltype(A), seen, mode, track_numbers, ndevices, runtime)
        }
    elseif mode == TracedToConcrete
        if T !== Union{} && T <: TracedRNumber
            return AbstractArray
        end
        return AbstractArray{
            traced_type_inner(eltype(A), seen, mode, track_numbers, ndevices, runtime)
        }
    else
        return A
    end
end

Base.@nospecializeinfer function traced_type_inner(
    A::Type{AbstractArray{T,N} where {T}},
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {N}
    return A
end

Base.@nospecializeinfer function traced_type_inner(
    A::Type{AbstractArray{T,N}},
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {T,N}
    if mode == ConcreteToTraced
        return AbstractArray{
            traced_type_inner(eltype(A), seen, mode, track_numbers, ndevices, runtime),
            ndims(A),
        }
    elseif mode == TracedToConcrete
        if T !== Union{} && T <: TracedRNumber
            return AbstractArray{S,N} where {S}
        end
        return AbstractArray{
            traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime),N
        }
    else
        return A
    end
end

Base.@nospecializeinfer function traced_type_inner(
    A::Type{AbstractArray{<:T,N}},
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {T,N}
    T2 = A.var.ub
    T´ = traced_type_inner(T2, seen, mode, track_numbers, ndevices, runtime)
    T´var = Core.TypeVar(gensym(), T´)
    typ = Core.apply_type(AbstractArray, T´var, N)
    return Core.UnionAll(T´var, typ)
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(A::Type{<:Array}),
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    T = eltype(A)
    if A isa UnionAll
        A´ = Base.unwrap_unionall(A)
        T, N = A´.parameters
        traced_T = traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime)

        A_wrapper = A´.name.wrapper
        if mode == ArrayToConcrete && T <: ReactantPrimitive
            if runtime isa Val{:PJRT}
                A_wrapper = ConcretePJRTArray
            elseif runtime isa Val{:IFRT}
                A_wrapper = ConcreteIFRTArray
            else
                error("Unsupported runtime $runtime")
            end
        end

        # WARN replacing typevars first is required to construct the UnionAlls correctly
        A´´ = A_wrapper{traced_T,N}

        # WARN application order is important for egality between UnionAlls! start from the end
        A_ret = N isa Core.TypeVar ? UnionAll(N, A´´) : A´´
        A_ret2 = T isa Core.TypeVar ? UnionAll(traced_T, A_ret) : A_ret
        return A_ret2
    else
        N = ndims(A)
        if mode == ArrayToConcrete && T <: ReactantPrimitive
            runtime isa Val{:PJRT} && return ConcretePJRTArray{T,N,_unwrap_val(ndevices)}
            if runtime isa Val{:IFRT}
                # For IFRT, when ndevices is 1, it's not sharded
                if ndevices isa Val{1}
                    return ConcreteIFRTArray{T,N,Nothing}
                else
                    return ConcreteIFRTArray{T,N}
                end
            end
            error("Unsupported runtime $runtime")
        else
            return Array{
                traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime),N
            }
        end
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(A::Type{<:BitArray}),
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == ArrayToConcrete
        A´ = A isa UnionAll ? Array{Bool} : Array{Bool,ndims(A)}
        return traced_type_inner(A´, seen, mode, track_numbers, ndevices, runtime)
    else
        return A
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(RA::Type{<:Base.ReshapedArray}),
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if RA isa UnionAll
        u = Base.unwrap_unionall(RA)::DataType
        v = if RA.var === u.parameters[4]
            RA.var
        else
            traced_type_inner(RA.var, seen, mode, track_numbers, ndevices, runtime)
        end
        if v === RA.var
            body = traced_type_inner(RA.body, seen, mode, track_numbers, ndevices, runtime)
            return body === RA.body ? RA : UnionAll(RA.var, body)
        end
        return RA
    end
    T, N, P, MI = (RA::DataType).parameters
    P2 = traced_type_inner(P, seen, mode, track_numbers, ndevices, runtime)
    P_closed =
        P isa Type &&
        !Base.has_free_typevars(P) &&
        P2 isa Type &&
        !Base.has_free_typevars(P2)
    T2 = if P_closed && T === eltype(P)
        eltype(P2)
    elseif !P_closed &&
        mode == TracedToConcrete &&
        T isa Type &&
        T !== Union{} &&
        T <: TracedRNumber
        S = TypeVar(:S)
        return UnionAll(S, Base.ReshapedArray{S,N,P2,MI})
    else
        traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
    end
    if T2 === T && P2 === P
        return RA
    end
    return Base.ReshapedArray{T2,N,P2,MI}
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(OA::Type{<:SubArray}),
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if OA isa UnionAll
        u = Base.unwrap_unionall(OA)::DataType
        var_track_numbers = OA.var === u.parameters[4] ? Union{} : track_numbers
        v = traced_type_inner(OA.var, seen, mode, var_track_numbers, ndevices, runtime)
        if v === OA.var
            body = traced_type_inner(OA.body, seen, mode, track_numbers, ndevices, runtime)
            return body === OA.body ? OA : UnionAll(OA.var, body)
        end
        return OA
    end
    T, N, P, I, L = (OA::DataType).parameters
    P2 = traced_type_inner(P, seen, mode, track_numbers, ndevices, runtime)
    I2 = traced_type_inner(I, seen, mode, Union{}, ndevices, runtime)
    P_closed =
        P isa Type &&
        !Base.has_free_typevars(P) &&
        P2 isa Type &&
        !Base.has_free_typevars(P2)
    T2 = if P_closed && T === eltype(P)
        eltype(P2)
    elseif !P_closed &&
        mode == TracedToConcrete &&
        T isa Type &&
        T !== Union{} &&
        T <: TracedRNumber
        S = TypeVar(:S)
        return UnionAll(S, SubArray{S,N,P2,I2,L})
    else
        traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
    end
    if T2 === T && P2 === P && I2 === I
        return OA
    end
    return SubArray{T2,N,P2,I2,L}
end

for P in (Ptr, Core.LLVMPtr, Base.RefValue, Ref)
    @eval Base.@nospecializeinfer function traced_type_inner(
        @nospecialize(PT::Type{$P}),
        seen,
        @nospecialize(mode::TraceMode),
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    )
        return $(P)
    end
end
for P in (Ptr, Base.RefValue, Ref)
    @eval Base.@nospecializeinfer function traced_type_inner(
        @nospecialize(PT::Type{$P{T}}),
        seen,
        @nospecialize(mode::TraceMode),
        @nospecialize(track_numbers::Type),
        @nospecialize(ndevices),
        @nospecialize(runtime)
    ) where {T}
        return $P{
            traced_type_inner(
                PT.parameters[1], seen, mode, track_numbers, ndevices, runtime
            ),
        }
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(PT::Type{Core.LLVMPtr{T}}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {T}
    return Core.LLVMPtr{
        traced_type_inner(
            PT.body.parameters[1], seen, mode, track_numbers, ndevices, runtime
        ),
    }
end
Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(PT::Type{Core.LLVMPtr{T,A}}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {T,A}
    return Core.LLVMPtr{
        traced_type_inner(PT.parameters[1], seen, mode, track_numbers, ndevices, runtime),A
    }
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(PT::Type{ReactantRNG{S}}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {S}
    return ReactantRNG{traced_type_inner(S, seen, mode, track_numbers, ndevices, runtime)}
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(PT::Type{<:Random.AbstractRNG}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if mode == ArrayToConcrete
        return ReactantRNG{
            traced_type_inner(Array{UInt64,1}, seen, mode, track_numbers, ndevices, runtime)
        }
    end
    return PT
end

function collect_tvars_in_type!(dependencies, @nospecialize(t))
    if t isa TypeVar
        push!(dependencies, t)
        return nothing
    end
    if t isa DataType
        for p in t.parameters
            collect_tvars_in_type!(dependencies, p)
        end
    elseif t isa Union
        collect_tvars_in_type!(dependencies, t.a)
        collect_tvars_in_type!(dependencies, t.b)
    elseif t isa UnionAll
        collect_tvars_in_type!(dependencies, t.var.lb)
        collect_tvars_in_type!(dependencies, t.var.ub)
        collect_tvars_in_type!(dependencies, t.body)
    elseif t isa Core.TypeofVararg
        collect_tvars_in_type!(dependencies, t.T)
        collect_tvars_in_type!(dependencies, t.N)
    end
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type),
    seen,
    mode::TraceMode,
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    if T === Any
        return T
    end

    if T === Union{}
        return T
    end

    if Enzyme.Compiler.isghostty(T) || Core.Compiler.isconstType(T)
        return T
    end

    if T == Type || T == DataType
        return T
    end

    if T <: Tuple
        return traced_tuple_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
    end

    # unknown number of fields
    if Base.inferencebarrier(T) isa UnionAll
        if T.var.lb === Union{} && T.var.ub === Any || T <: Type
            return UnionAll(
                T.var,
                traced_type_inner(T.body, seen, mode, track_numbers, ndevices, runtime),
            )
        end
        aT = Base.argument_datatype(T)
        if isnothing(aT)
            throw(TracedTypeError(lazy"Unhandled type $T"))
        end
        if isnothing(Base.datatype_fieldcount(aT))
            throw(TracedTypeError(lazy"Unhandled type $T, aT=$aT"))
        end
        return T
    end

    if T isa Union
        return Union{
            traced_type_inner(T.a, seen, mode, track_numbers, ndevices, runtime),
            traced_type_inner(T.b, seen, mode, track_numbers, ndevices, runtime),
        }
    end

    # if abstract it must be by reference
    if Base.isabstracttype(T)
        if T isa DataType && length(T.parameters::Core.SimpleVector) == 0 || T <: Type
            return T
        end
        throw(TracedTypeError(lazy"Unhandled abstract type $T"))
    end

    if T <: Tuple
        return traced_tuple_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
    end

    if haskey(seen, T)
        return seen[T]
    end

    seen2 = copy(seen)
    seen2[T] = T

    changed = false
    subTys = Union{Type,TypeVar}[]
    for f in 1:fieldcount(T)
        subT = fieldtype(T, f)
        subTT = traced_type_inner(subT, seen2, mode, track_numbers, ndevices, runtime)
        changed |= subT != subTT
        push!(subTys, subTT)
    end

    if !changed
        for (k, v) in seen2
            seen[k] = v
        end
        return T
    end

    wrapped_cpjrt_array = T <: AbstractArray && ancestor(T) <: ConcretePJRTArray
    wrapped_cifrt_array = T <: AbstractArray && ancestor(T) <: ConcreteIFRTArray
    wrapped_tracedarray = T <: AbstractArray && ancestor(T) <: TracedRArray

    subParms = Any[]
    for (i, SST) in enumerate((T::DataType).parameters::Core.SimpleVector)
        if wrapped_cpjrt_array && i == 1 && SST isa Type && SST <: ReactantPrimitive
            TrT = traced_type_inner(
                ConcretePJRTNumber{SST,_unwrap_val(ndevices)},
                seen,
                mode,
                track_numbers,
                ndevices,
                runtime,
            )
            push!(subParms, TrT)
        elseif wrapped_cifrt_array && i == 1 && SST isa Type && SST <: ReactantPrimitive
            TrT = traced_type_inner(
                ConcreteIFRTNumber{SST}, seen, mode, track_numbers, ndevices, runtime
            )
            push!(subParms, TrT)
        elseif wrapped_tracedarray && i == 1 && SST isa Type && SST <: TracedRNumber
            TrT = traced_type_inner(
                unwrapped_eltype(SST), seen, mode, track_numbers, ndevices, runtime
            )
            push!(subParms, TrT)
        else
            if SST isa Type
                TrT = traced_type_inner(SST, seen, mode, track_numbers, ndevices, runtime)
                push!(subParms, TrT)
            else
                push!(subParms, SST)
            end
        end
    end

    if !isempty(subParms)
        TT2, changed_params = apply_type_with_promotion(T.name.wrapper, subParms)
    else
        TT2, changed_params = T, nothing
    end
    seen3 = copy(seen)
    seen3[T] = TT2

    generic_T = Base.unwrap_unionall(T.name.wrapper)
    param_map = typevar_dict(T.name.wrapper)

    if fieldcount(T) == fieldcount(TT2)
        legal = true

        skipfield = false
        for f in 1:fieldcount(T)
            def_ft = fieldtype(generic_T, f)
            field_tvars = Base.IdSet{TypeVar}()
            collect_tvars_in_type!(field_tvars, def_ft)
            # field_tvars now contains all typevars the field type directly depends on.
            for tvar in field_tvars
                idx = get(param_map, tvar, nothing)
                isnothing(idx) && continue
                if changed_params[idx]
                    skipfield = true
                    break
                end
            end
            skipfield && continue

            subT = fieldtype(T, f)
            subT2 = fieldtype(TT2, f)
            subTT = traced_type_inner(subT, seen3, mode, track_numbers, ndevices, runtime)
            if subT2 != subTT
                legal = false
                break
            end
        end
        if legal
            for (k, v) in seen3
                seen[k] = v
            end
            return TT2
        end
    end

    throw(NoFieldMatchError(T, TT2, subTys))
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{ConcreteEnum{E,N}}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {E,N}
    mode == ConcreteToTraced && return TracedEnum{E}
    if mode == ArrayToConcrete
        N2 = traced_type_inner(N, seen, mode, track_numbers, ndevices, runtime)
        return ConcreteEnum{E,N2}
    end
    return T
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{TracedEnum{E}}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
) where {E}
    if mode == TracedToConcrete
        N = traced_type_inner(
            TracedRNumber{enum_basetype(E)}, seen, mode, track_numbers, ndevices, runtime
        )
        return ConcreteEnum{E,N}
    end
    mode == ConcreteToTraced && error("Cannot trace an existing TracedEnum")
    return T
end

Base.@nospecializeinfer function should_track_enum(
    @nospecialize(E::Type{<:Base.Enum}), @nospecialize(track_numbers::Type)
)
    return E <: track_numbers || enum_basetype(E) <: track_numbers
end

Base.@nospecializeinfer function traced_type_inner(
    @nospecialize(T::Type{<:Base.Enum}),
    seen,
    @nospecialize(mode::TraceMode),
    @nospecialize(track_numbers::Type),
    @nospecialize(ndevices),
    @nospecialize(runtime)
)
    should_track_enum(T, track_numbers) || return T
    if mode == ArrayToConcrete
        N = traced_type_inner(
            enum_basetype(T), seen, mode, track_numbers, ndevices, runtime
        )
        return ConcreteEnum{T,N}
    elseif mode == NoStopTracedTrack
        return TracedEnum{T}
    end
    return T
end

const traced_type_cache = Dict{Tuple{TraceMode,Type,Any},Dict{Type,Type}}()

# function traced_type_generator(world::UInt, source, self, @nospecialize(T::Type), @nospecialize(mode::Type{<:Val}), @nospecialize(track_numbers::Type))
#     @nospecialize
#     T = T.parameters[1]
#     mode = mode.parameters[1]::TraceMode
#     track_numbers = track_numbers.parameters[1]
#
#
#     min_world = Ref{UInt}(typemin(UInt))
#     max_world = Ref{UInt}(typemax(UInt))
#
#     sig = Tuple{typeof(traced_type_inner), Type{T}, Dict{Type, Type}, TraceMode, Type{track_numbers}}
#
#     lookup_result = lookup_world(
#         sig, world, nothing, min_world, max_world
#     )
#     if lookup_result === nothing
#         stub = Core.GeneratedFunctionStub(identity, Core.svec(:traced_type, :T, :mode, :track_numbers), Core.svec())
#         return stub(world, source, method_error)
#     end
#     match = lookup_result::Core.MethodMatch
#
#     mi = ccall(:jl_specializations_get_linfo, Ref{Core.MethodInstance},
#                (Any, Any, Any), match.method, match.spec_types, match.sparams)::Core.MethodInstance
#
#     ci = Core.Compiler.retrieve_code_info(mi, world)::Core.Compiler.CodeInfo
#
#     cache = nothing
#     cache_key = (mode, track_numbers)
#     if haskey(traced_type_cache, cache_key)
#         cache = traced_type_cache[cache_key]
#     else
#         cache = Dict{Type, Type}()
#         traced_type_cache[cache_key] = cache
#     end
#
#
#     # prepare a new code info
#     new_ci = copy(ci)
#     empty!(new_ci.code)
#     @static if isdefined(Core, :DebugInfo)
#       new_ci.debuginfo = Core.DebugInfo(:none)
#     else
#       empty!(new_ci.codelocs)
#       resize!(new_ci.linetable, 1)                # see note below
#     end
#     empty!(new_ci.ssaflags)
#     new_ci.ssavaluetypes = 0
#     new_ci.min_world = min_world[]
#     new_ci.max_world = max_world[]
#     edges = Any[mi]
#     gensig = Tuple{typeof(traced_type_inner), Type, Dict{Type, Type}, TraceMode, Type{track_numbers}}
#     push!(edges, ccall(:jl_method_table_for, Any, (Any,), gensig))
#     push!(edges, gensig)
#
#     new_ci.edges = edges
#
#     # XXX: setting this edge does not give us proper method invalidation, see
#     #      JuliaLang/julia#34962 which demonstrates we also need to "call" the kernel.
#     #      invoking `code_llvm` also does the necessary codegen, as does calling the
#     #      underlying C methods -- which GPUCompiler does, so everything Just Works.
#
#     # prepare the slots
#     new_ci.slotnames = Symbol[Symbol("#self#"), :T, :mode, :track_numbers]
#     new_ci.slotflags = UInt8[0x00 for i = 1:4]
#
#     # return the codegen world age
#     res1 = call_with_reactant(traced_type_inner, T, cache, mode, track_numbers)
#
#     res0 = Base.invoke_in_world(world, traced_type_inner, T, cache, mode, track_numbers)
#     res = Base.invokelatest(traced_type_inner, T, cache, mode, track_numbers)
#     push!(new_ci.code, Core.Compiler.ReturnNode(res))
#     push!(new_ci.ssaflags, 0x00)   # Julia's native compilation pipeline (and its verifier) expects `ssaflags` to be the same length as `code`
#     @static if isdefined(Core, :DebugInfo)
#     else
#       push!(new_ci.codelocs, 1)   # see note below
#     end
#     new_ci.ssavaluetypes += 1
#
#     # NOTE: we keep the first entry of the original linetable, and use it for location info
#     #       on the call to check_cache. we can't not have a codeloc (using 0 causes
#     #       corruption of the back trace), and reusing the target function's info
#     #       has as advantage that we see the name of the kernel in the backtraces.
#
#     return new_ci
# end
#
# @eval Base.@assume_effects :removable :foldable :nothrow @inline function traced_type_old(T::Type, mode::Val, track_numbers::Type)
#     $(Expr(:meta, :generated_only))
#     $(Expr(:meta, :generated, traced_type_generator))
# end

resolve_conflict(t1::Type{<:AbstractConcreteNumber{T}}, t2::Type{T}) where {T} = T
resolve_conflict(t1::Type{T}, t2::Type{<:AbstractConcreteNumber{T}}) where {T} = T
resolve_conflict(t1, t2) = promote_type(t1, t2)

"""
This function tries to apply the param types to the wrapper type.
When there's a constraint conflict, it tries to resolve it:
* ConcreteRNumber{T} vs T: resolves to T
* other cases: resolve by `promote_type`
The new param type is then propagated in any param type that depends on it.
Apart from the applied type, it also returns a boolean array indicating which of the param types were changed.

For example:
```jl
using Reactant
struct Foo{T, A<:AbstractArray{T}}
    a::A
end
Reactant.apply_type_with_promotion(Foo, (Int, TracedRArray{Int, 1}))
```
returns
```jl
(Foo{Reactant.TracedRNumber{Int64}, Reactant.TracedRArray{Int64, 1}}, Bool[1, 0])
```

The first type parameter has been promoted to satisfy to be in agreement with the second parameter.
"""
function apply_type_with_promotion(wrapper, params, relevant_typevars=typevar_dict(wrapper))
    unwrapped = Base.unwrap_unionall(wrapper) # remove all the typevars
    original_params = copy(params)
    params = Any[params...]

    changed = true
    iter = 0
    while changed && iter < 100
        changed = false
        for (i, param) in enumerate(params)
            # Add back the typevars to only one of the parameters:
            rewrapped = Base.rewrap_unionall(unwrapped.parameters[i], wrapper)

            sz = @ccall jl_subtype_env_size(rewrapped::Any)::Cint
            arr = Array{Any}(undef, sz)

            # Verify that the currently selected parameter subtypes the param in the wrapper type.
            # In the process, `arr` is filled with with the required types for each parameter used by the current parameter:
            is_subtype =
                (@ccall jl_subtype_env(
                    params[i]::Any, rewrapped::Any, arr::Ptr{Any}, sz::Cint
                )::Cint) == 1
            !is_subtype && error(
                "Failed to find a valid type for typevar $i ($(params[i]) <: $(rewrapped) == false) in wrapper $wrapper",
            )

            # Check whether the required types are supertypes of all the parameter types we currently have:
            current_unionall = rewrapped
            for value in arr
                # Peel open the unionall to figure out which typevar each `value` corresponds to:
                typevar = current_unionall.var
                current_unionall = current_unionall.body

                # `param` might have other typevars that don't occur in `wrapper`,
                # here we first check if the typevar is actually relevant:
                if haskey(relevant_typevars, typevar)
                    param_i = relevant_typevars[typevar]
                    (!(value isa Type) || value <: params[param_i]) && continue

                    # Found a conflict! Figure out a new param type by promoting:
                    resolved = resolve_conflict(value, params[param_i])
                    params[param_i] = resolved

                    if value != resolved
                        # This happens when `value` lost the promotion battle.
                        # At this point, we need to update the problematic parameter in `param`.
                        params[i] = repromote_parameter_with_bound(
                            param, rewrapped, typevar, resolved
                        )
                    end
                    changed = true
                end
            end
        end
        iter += 1
    end
    changed_params = original_params .!= params
    return Core.apply_type(wrapper, params...), changed_params
end

"""
Rebuild `param` so that it satisfies `bound` (a `UnionAll` over the wrapper typevars) once `typevar` is fixed
to `resolved`. `bound` may be a parametric type (e.g. `A<:AbstractArray{T}`), the typevar itself (e.g. `S<:T`)
or a `Union` of those (e.g. `S<:Union{T,AbstractVector{T}}`).
"""
function repromote_parameter_with_bound(
    param, bound, typevar, resolved, body=Base.unwrap_unionall(bound)
)
    # NOTE `body` is matched unwrapped because rewrapping a bare typevar collapses it to its upper bound
    if body === typevar
        return resolved
    end

    if body isa Union
        # pick the branch matched by `param`, preferring structural matches over the bare typevar
        branches = sort!(Base.uniontypes(body); by=b -> b === typevar)
        for branch in branches
            param <: Base.rewrap_unionall(branch, bound) || continue
            return repromote_parameter_with_bound(param, bound, typevar, resolved, branch)
        end
        error(lazy"$param does not match any branch of $bound")
    end

    d = typevar_dict(body)
    v = Any[param.parameters...]
    v[d[typevar]] = resolved
    return first(apply_type_with_promotion(param.name.wrapper, v))
end

function typevar_dict(t)
    d = Dict()
    for (i, name) in enumerate(Base.unwrap_unionall(t).parameters)
        d[name] = i
    end
    return d
end

Base.@assume_effects :total @inline function traced_type(
    T::Type, ::Val{mode}, track_numbers::Type, sharding, runtime, ndevices=nothing
) where {mode}
    if mode == TracedSetPath || mode == TracedTrack || mode == TracedToTypes
        return T
    end

    ndev = ndevices === nothing ? Sharding.ndevices(sharding) : _unwrap_val(ndevices)
    cache = nothing
    cache_key = (mode, track_numbers, (ndev, runtime))
    if haskey(traced_type_cache, cache_key)
        cache = traced_type_cache[cache_key]
    else
        cache = Dict{Type,Type}()
        traced_type_cache[cache_key] = cache
    end
    return traced_type_inner(T, cache, mode, track_numbers, Val(ndev), runtime)
end

abstract type TracedTypeException <: Exception end

struct TracedTypeError <: TracedTypeException
    msg::Union{String,LazyString}
end
function Base.showerror(io::IO, err::TracedTypeError)
    print(io, "TracedTypeError: ")
    return print(io, err.msg)
end

struct NoFieldMatchError <: TracedTypeException
    origty
    besteffort
    subTys
end
function Base.showerror(io::IO, err::NoFieldMatchError)
    println(io, "NoFieldMatchError: ")
    println(
        io,
        "Cannot convert type $(err.origty), best attempt $(err.besteffort) failed.\nThis could be because the type does not capture the fieldtypes that should be converted in its type parameters.",
    )
    for (i, subty) in zip(1:fieldcount(err.origty), err.subTys)
        origty = fieldtype(err.origty, i)
        name = fieldname(err.origty, i)
        attemptty = fieldtype(err.besteffort, i)
        println(
            io,
            "name=",
            name,
            " idx=",
            i,
            " Derived: ",
            subty,
            " Existing: ",
            origty,
            " Best Attempt: ",
            attemptty,
        )
    end
end

function make_tracer(
    seen,
    @nospecialize(prev::Union{Base.ExceptionStack,Core.MethodInstance}),
    @nospecialize(path),
    mode;
    kwargs...,
)
    return prev
end
append_path(@nospecialize(path), i) = (path..., i)

function _is_pjrt_ndevices_mismatch(@nospecialize(Actual), @nospecialize(Expected))
    if Actual <: ConcretePJRTArray && Expected <: ConcretePJRTArray
        return Actual.parameters[1] === Expected.parameters[1] &&
               Actual.parameters[2] === Expected.parameters[2]
    elseif Actual <: ConcretePJRTNumber && Expected <: ConcretePJRTNumber
        return Actual.parameters[1] === Expected.parameters[1]
    end
    return false
end

function _recompute_concrete_struct_type(@nospecialize(TT), flds::Vector{Any}, nf::Int)
    wrapper = TT.name.wrapper
    unwrapped = Base.unwrap_unionall(wrapper)
    params = Any[TT.parameters...]
    tvars = typevar_dict(wrapper)
    for i in 1:nf
        def_ft = fieldtype(unwrapped, i)
        if def_ft isa TypeVar && haskey(tvars, def_ft)
            params[tvars[def_ft]] = Core.Typeof(flds[i])
        end
    end
    return first(apply_type_with_promotion(wrapper, params, tvars))
end

Base.@nospecializeinfer function make_tracer_via_immutable_constructor(
    seen,
    @nospecialize(prev),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(ndevices = nothing),
    kwargs...,
)
    RT = Core.Typeof(prev)
    if haskey(seen, prev)
        if mode == TracedToTypes
            id = seen[prev]
            push!(path, id)
            return nothing
        elseif mode != NoStopTracedTrack && haskey(seen, prev)
            return seen[prev]
        end
    elseif mode == TracedToTypes
        push!(path, RT)
        seen[prev] = VisitedObject(length(seen) + 1)
    end
    TT = traced_type(RT, Val(mode), track_numbers, sharding, runtime, ndevices)
    @assert !Base.isabstracttype(RT)
    @assert Base.isconcretetype(RT)
    nf = fieldcount(RT)

    @assert !ismutabletype(TT)

    if nf == 0
        if mode == TracedToTypes
            push!(path, prev)
            return nothing
        end
        return prev
    end

    flds = Vector{Any}(undef, nf)
    changed = false
    for i in 1:nf
        if isdefined(prev, i)
            newpath = mode == TracedToTypes ? path : append_path(path, i)
            xi = Base.getfield(prev, i)
            xi2 = make_tracer(
                seen,
                xi,
                newpath,
                mode;
                track_numbers,
                sharding=Base.getproperty(sharding, i),
                runtime,
                ndevices,
                kwargs...,
            )
            if xi !== xi2
                changed = true
            end
            FT = fieldtype(TT, i)
            if mode != TracedToTypes && !(Core.Typeof(xi2) <: FT)
                if is_traced_number(FT) && xi2 isa unwrapped_eltype(FT)
                    xi2 = FT(xi2)
                    xi2 = Core.Typeof(xi2)((newpath,), get_mlir_data(xi2))
                    seen[xi2] = xi2
                    changed = true
                end
            end
            flds[i] = xi2
        else
            nf = i - 1 # rest of tail must be undefined values
            break
        end
    end
    if mode == TracedToTypes
        return nothing
    end
    if !changed
        seen[prev] = prev
        return prev
    end
    y = TT(flds...)
    seen[prev] = y
    return y
end

@noinline function _make_tracer_mismatch_error(
    @nospecialize(RT), @nospecialize(TT), i::Int, @nospecialize(FT), @nospecialize(xi2)
)
    name = Base.invokelatest(fieldname, TT, i)
    throw(
        AssertionError(
            lazy"Could not recursively make tracer of object of type $RT into $TT at field $i (named $name), need object of type $FT found object of type $(Core.Typeof(xi2)) ",
        ),
    )
end

Base.@nospecializeinfer function make_tracer_unknown(
    seen,
    @nospecialize(prev),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(ndevices = nothing),
    kwargs...,
)
    RT = Core.Typeof(prev)
    if haskey(seen, prev)
        if mode == TracedToTypes
            id = seen[prev]
            push!(path, id)
            return nothing
        elseif mode != NoStopTracedTrack && haskey(seen, prev)
            return seen[prev]
        end
    elseif mode == TracedToTypes
        push!(path, RT)
        seen[prev] = VisitedObject(length(seen) + 1)
    end
    TT = traced_type(RT, Val(mode), track_numbers, sharding, runtime, ndevices)
    @assert !Base.isabstracttype(RT)
    @assert Base.isconcretetype(RT)
    nf = fieldcount(RT)

    if TT === Module || TT === String
        if mode == TracedToTypes
            push!(path, prev)
            return nothing
        end
        return prev
    end

    if ismutabletype(TT)
        y = ccall(:jl_new_struct_uninit, Any, (Any,), TT)
        seen[prev] = y
        changed = false
        for i in 1:nf
            if isdefined(prev, i)
                newpath = mode == TracedToTypes ? path : append_path(path, i)
                xi = Base.getfield(prev, i)
                xi2 = make_tracer(
                    seen,
                    xi,
                    newpath,
                    mode;
                    track_numbers,
                    sharding=Base.getproperty(sharding, i),
                    runtime,
                    ndevices,
                    kwargs...,
                )
                if xi !== xi2
                    changed = true
                end
                ccall(:jl_set_nth_field, Cvoid, (Any, Csize_t, Any), y, i - 1, xi2)
            end
        end
        if !changed
            seen[prev] = prev
            return prev
        end
        return y
    end

    if nf == 0
        if mode == TracedToTypes
            push!(path, prev)
            return nothing
        end
        return prev
    end

    flds = Vector{Any}(undef, nf)
    changed = false
    recompute_tt = false
    for i in 1:nf
        if isdefined(prev, i)
            newpath = mode == TracedToTypes ? path : append_path(path, i)
            xi = Base.getfield(prev, i)
            xi2 = make_tracer(
                seen,
                xi,
                newpath,
                mode;
                track_numbers,
                sharding=getproperty(sharding, i),
                runtime,
                ndevices,
                kwargs...,
            )
            if xi !== xi2
                changed = true
            end
            FT = fieldtype(TT, i)
            if mode != TracedToTypes && !(Core.Typeof(xi2) <: FT)
                if is_traced_number(FT) && xi2 isa unwrapped_eltype(FT)
                    xi2 = FT(xi2)
                    xi2 = Core.Typeof(xi2)((newpath,), get_mlir_data(xi2))
                    seen[xi2] = xi2
                    changed = true
                elseif mode == TracedToConcrete &&
                    _is_pjrt_ndevices_mismatch(Core.Typeof(xi2), FT)
                    recompute_tt = true
                elseif !ismutabletype(FT) &&
                    !ismutabletype(Core.Typeof(xi2)) &&
                    fieldcount(FT) == fieldcount(Core.Typeof(xi2))
                    # Attempt to reconcile struct mismatch (e.g. Foo{Float64} -> Foo{TracedRNumber})
                    # arising from parent type constraints overriding local inference.
                    local flds_sub = Vector{Any}(undef, fieldcount(FT))
                    local success = true
                    for j in 1:fieldcount(FT)
                        val_j = getfield(xi2, j)
                        ft_j = fieldtype(FT, j)
                        if val_j isa ft_j
                            flds_sub[j] = val_j
                        elseif is_traced_number(ft_j) && val_j isa unwrapped_eltype(ft_j)
                            val_wrapped = ft_j(val_j)
                            # Correct the path for the wrapped scalar
                            sub_path = append_path(newpath, j)
                            val_wrapped = Core.Typeof(val_wrapped)(
                                (sub_path,), get_mlir_data(val_wrapped)
                            )
                            seen[val_wrapped] = val_wrapped
                            flds_sub[j] = val_wrapped
                        else
                            success = false
                            break
                        end
                    end

                    if success
                        xi2 = ccall(
                            :jl_new_structv,
                            Any,
                            (Any, Ptr{Any}, UInt32),
                            FT,
                            flds_sub,
                            fieldcount(FT),
                        )
                        changed = true
                    else
                        _make_tracer_mismatch_error(RT, TT, i, FT, xi2)
                    end
                else
                    _make_tracer_mismatch_error(RT, TT, i, FT, xi2)
                end
            end
            flds[i] = xi2
        else
            nf = i - 1 # rest of tail must be undefined values
            break
        end
    end
    if mode == TracedToTypes
        return nothing
    end
    if !changed
        seen[prev] = prev
        return prev
    end
    if recompute_tt
        TT = _recompute_concrete_struct_type(TT, flds, nf)
    end
    y = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), TT, flds, nf)
    seen[prev] = y
    return y
end

function make_tracer(
    seen,
    @nospecialize(prev),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    kwargs...,
)
    return make_tracer_unknown(
        seen, prev, path, mode; track_numbers, sharding, runtime, kwargs...
    )
end

function make_tracer(
    seen,
    @nospecialize(prev::Base.RefValue),
    @nospecialize(path),
    mode;
    @nospecialize(toscalar = false),
    kwargs...,
)
    if toscalar && mode == TracedSetPath
        return make_tracer(seen, prev[], append_path(path, :x), mode; toscalar=false)
    end
    @assert !toscalar
    return make_tracer_unknown(seen, prev, path, mode; toscalar, kwargs...)
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::ConcretePJRTArray{T,N}),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(device = nothing),
    @nospecialize(client = nothing),
    kwargs...,
) where {T,N}
    if mode == TracedToTypes
        throw("Cannot have ConcretePJRTArray as function call argument.")
    end
    mode == ArrayToConcrete && return ConcretePJRTArray(prev; sharding, device, client)
    mode != ConcreteToTraced && throw("Cannot trace concrete")
    haskey(seen, prev) && return seen[prev]::TracedRArray{T,N}
    res = TracedRArray{T,N}((path,), nothing, size(prev))
    seen[prev] = res
    return res
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::ConcreteIFRTArray{T,N}),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(device = nothing),
    @nospecialize(client = nothing),
    kwargs...,
) where {T,N}
    if mode == TracedToTypes
        throw("Cannot have ConcreteIFRTArray as function call argument.")
    end
    mode == ArrayToConcrete && return ConcreteIFRTArray(prev; sharding, device, client)
    mode != ConcreteToTraced && throw("Cannot trace concrete")
    haskey(seen, prev) && return seen[prev]::TracedRArray{T,N}
    res = TracedRArray{T,N}((path,), nothing, size(prev))
    seen[prev] = res
    return res
end

Base.@nospecializeinfer function make_tracer(
    seen,
    prev::ConcretePJRTNumber{T},
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(device = nothing),
    @nospecialize(client = nothing),
    kwargs...,
) where {T}
    if mode == TracedToTypes
        throw("Cannot have ConcretePJRTNumber as function call argument.")
    end
    mode == ArrayToConcrete && return ConcretePJRTNumber(prev; sharding, device, client)
    mode != ConcreteToTraced && throw("Cannot trace existing trace type")
    haskey(seen, prev) && return seen[prev]::TracedRNumber{T}
    res = TracedRNumber{T}((path,), nothing)
    seen[prev] = res
    return res
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::ConcreteIFRTNumber{T}),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(device = nothing),
    @nospecialize(client = nothing),
    kwargs...,
) where {T}
    if mode == TracedToTypes
        throw("Cannot have ConcreteIFRTNumber as function call argument.")
    end
    mode == ArrayToConcrete && return ConcreteIFRTNumber(prev; sharding, device, client)
    mode != ConcreteToTraced && throw("Cannot trace existing trace type")
    haskey(seen, prev) && return seen[prev]::TracedRNumber{T}
    res = TracedRNumber{T}((path,), nothing)
    seen[prev] = res
    return res
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::TracedRArray{T,N}),
    @nospecialize(path),
    mode;
    toscalar=false,
    tobatch=nothing,
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(ndevices = nothing),
    @nospecialize(preserved_ndevices = nothing),
    kwargs...,
) where {T,N}
    if mode == ConcreteToTraced
        throw("Cannot trace existing trace type")
    end
    if mode == TracedToTypes
        push!(path, MLIR.IR.type(get_mlir_data(prev)))
        return nothing
    end
    if mode == TracedTrack
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            return seen[prev] = prev
        end
        return prev
    end
    if mode == NoStopTracedTrack
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            seen[prev] = prev # don't return!
        end
        return prev
    end
    if mode == TracedSetPath
        set_paths!(prev, (get_paths(prev)..., path))
        if haskey(seen, prev)
            return seen[prev]
        end
        res = if toscalar
            TracedRNumber{T}((path,), nothing)
        elseif tobatch !== nothing
            error("This should not happen...")
        else
            TracedRArray{T,N}((path,), get_mlir_data(prev), size(prev))
        end
        seen[prev] = res
        return res
    end

    if mode == TracedToConcrete
        if runtime isa Val{:PJRT}
            haskey(seen, prev) && return seen[prev]::ConcretePJRTArray{T,N}
            if !Sharding.is_sharded(sharding)
                D = if preserved_ndevices !== nothing && haskey(preserved_ndevices, prev)
                    preserved_ndevices[prev]::Int
                elseif ndevices === nothing
                    1
                else
                    _unwrap_val(ndevices)
                end
                res = ConcretePJRTArray{T,N,D}(
                    ntuple(Returns(XLA.PJRT.AsyncEmptyBuffer), Val(D)),
                    size(prev),
                    Sharding.NoShardInfo(),
                )
            else
                error("TODO(#2230): implement sharding")
            end
            seen[prev] = res
            return res
        elseif runtime isa Val{:IFRT}
            haskey(seen, prev) && return seen[prev]::ConcreteIFRTArray{T,N}
            if !Sharding.is_sharded(sharding)
                res = ConcreteIFRTArray{T,N}(
                    XLA.IFRT.AsyncEmptyArray, size(prev), Sharding.NoShardInfo()
                )
            else
                error("TODO(#2230): implement sharding")
            end
            seen[prev] = res
            return res
        end
        error("Unsupported runtime $runtime")
    end

    if mode == TracedToJAX
        haskey(seen, prev) && return seen[prev]
        if !Sharding.is_sharded(sharding)
            res = convert_to_jax_dtype_struct(prev)
        else
            error("TODO(#2230): implement sharding")
        end
        seen[prev] = res
        return res
    end

    throw("Cannot Unknown trace mode $mode")
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::TracedRNumber{T}),
    @nospecialize(path),
    mode;
    tobatch=nothing,
    toscalar=false,
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(ndevices = nothing),
    @nospecialize(preserved_ndevices = nothing),
    kwargs...,
) where {T}
    if mode == ConcreteToTraced
        throw("Cannot trace existing trace type")
    end
    if mode == TracedToTypes
        push!(path, MLIR.IR.type(get_mlir_data(prev)))
        return nothing
    end
    if mode == TracedTrack
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            return seen[prev] = prev
        end
        return prev
    end
    if mode == NoStopTracedTrack
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            seen[prev] = prev # don't return!
        end
        return prev
    end
    if mode == TracedSetPath
        set_paths!(prev, (get_paths(prev)..., path))
        if haskey(seen, prev)
            return seen[prev]
        end
        res = if toscalar
            TracedRNumber{T}((path,), nothing)
        elseif tobatch !== nothing
            TracedRArray{T,length(tobatch)}((path,), get_mlir_data(prev), tobatch)
        else
            TracedRNumber{T}((path,), get_mlir_data(prev))
        end
        seen[prev] = res
        return res
    end

    if mode == TracedToConcrete
        if runtime isa Val{:PJRT}
            haskey(seen, prev) && return seen[prev]::ConcretePJRTNumber{T}
            if !Sharding.is_sharded(sharding)
                D = if preserved_ndevices !== nothing && haskey(preserved_ndevices, prev)
                    preserved_ndevices[prev]::Int
                elseif ndevices === nothing
                    1
                else
                    _unwrap_val(ndevices)
                end
                res = ConcretePJRTNumber{T,D}(
                    ntuple(Returns(XLA.PJRT.AsyncEmptyBuffer), Val(D)),
                    Sharding.NoShardInfo(),
                )
            else
                error("TODO(#2230): implement sharding")
            end
            seen[prev] = res
            return res
        elseif runtime isa Val{:IFRT}
            haskey(seen, prev) && return seen[prev]::ConcreteIFRTNumber{T}
            if !Sharding.is_sharded(sharding)
                res = ConcreteIFRTNumber{T}(
                    XLA.IFRT.AsyncEmptyArray, Sharding.NoShardInfo()
                )
            else
                error("TODO(#2230): implement sharding")
            end
            seen[prev] = res
            return res
        end
        error("Unsupported runtime $runtime")
    end

    if mode == TracedToJAX
        haskey(seen, prev) && return seen[prev]
        if !Sharding.is_sharded(sharding)
            res = convert_to_jax_dtype_struct(prev)
        else
            error("TODO(#2230): implement sharding")
        end
        seen[prev] = res
        return res
    end

    throw("Cannot Unknown trace mode $mode")
end

Base.@nospecializeinfer function make_tracer(
    seen, @nospecialize(prev::MissingTracedValue), @nospecialize(path), mode; kwargs...
)
    if mode == ConcreteToTraced
        throw("Cannot trace existing trace type")
    end
    if mode == TracedToTypes
        throw("Cannot have MissingTracedValue as function call argument.")
    end
    if mode == TracedTrack
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            return seen[prev] = prev
        end
        return prev
    end
    if mode == NoStopTracedTrack
        set_paths!(prev, (get_paths(prev)..., path))
        if !haskey(seen, prev)
            seen[prev] = prev # don't return!
        end
        return prev
    end
    if mode == TracedSetPath
        set_paths!(prev, (get_paths(prev)..., path))
        haskey(seen, prev) && return seen[prev]
        res = MissingTracedValue((path,))
        seen[res] = res
        return res
    end
    if mode == TracedToConcrete
        error("Cannot convert MissingTracedValue to Concrete. This is meant to be an \
               internal implementation detail not exposed to the user.")
    end
    throw("Cannot Unknown trace mode $mode")
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::Number),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(device = nothing),
    @nospecialize(client = nothing),
    kwargs...,
)
    if mode == TracedToTypes
        push!(path, prev)
        return nothing
    end
    RT = Core.Typeof(prev)
    if RT <: track_numbers &&
        RT <: ReactantPrimitive &&
        mode != TracedSetPath &&
        mode != TracedTrack
        if mode == ArrayToConcrete
            runtime isa Val{:PJRT} &&
                return ConcretePJRTNumber(prev; sharding, device, client)
            runtime isa Val{:IFRT} &&
                return ConcreteIFRTNumber(prev; sharding, device, client)
            error("Unsupported runtime $runtime")
        else
            if mode == TracedTrack || mode == NoStopTracedTrack
                res = TracedRNumber{RT}((path,), get_mlir_data(broadcast_to_size(prev, ())))
                if Base.ismutable(prev) && !haskey(seen, prev)
                    return seen[prev] = res
                end
                seen[gensym("number")] = res
                return res
            elseif mode == TracedSetPath
                haskey(seen, prev) && return seen[prev]
                res = TracedRNumber{RT}((path,), get_mlir_data(broadcast_to_size(prev, ())))
                seen[prev] = res
                return res
            elseif mode == TracedToConcrete
                throw("Input is not a traced-type: $(RT)")
            end
        end
    end
    return prev
end

# avoid the real fallback
Base.@nospecializeinfer function make_tracer(
    seen, @nospecialize(prev::TracedRational), @nospecialize(path), mode; kwargs...
)
    return make_tracer_via_immutable_constructor(seen, prev, path, mode; kwargs...)
end

Base.@nospecializeinfer function make_tracer(
    seen, @nospecialize(prev::Type), @nospecialize(path), mode; kwargs...
)
    if mode == TracedToTypes
        push!(path, prev)
        return nothing
    end
    return prev
end

Base.@nospecializeinfer function make_tracer(
    seen, @nospecialize(prev::Symbol), @nospecialize(path), mode; kwargs...
)
    if mode == TracedToTypes
        push!(path, prev)
        return nothing
    end
    return prev
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::Complex),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    kwargs...,
)
    Sharding.is_sharded(sharding) && error("Cannot specify sharding for Complex")
    if mode == TracedToTypes
        push!(path, Core.Typeof(prev))
        make_tracer(seen, prev.re, path, mode; kwargs...)
        make_tracer(seen, prev.im, path, mode; kwargs...)
        return nothing
    end
    return Complex(
        make_tracer(seen, prev.re, append_path(path, :re), mode; kwargs...),
        make_tracer(seen, prev.im, append_path(path, :im), mode; kwargs...),
    )
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::Array),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(device = nothing),
    @nospecialize(client = nothing),
    @nospecialize(ndevices = nothing),
    kwargs...,
)
    RT = Core.Typeof(prev)
    # TODO(#2231): If someone wants to shard the same array with different shardings, we need to
    #      somehow handle this correctly... Right now we just use the first sharding.
    if mode != NoStopTracedTrack && haskey(seen, prev)
        if mode == TracedToTypes
            visited = seen[prev]
            push!(path, visited)
            return nothing
        end
        return seen[prev]
    end
    if eltype(RT) <: ReactantPrimitive
        if mode == ArrayToConcrete
            runtime isa Val{:PJRT} &&
                (return seen[prev] = ConcretePJRTArray(prev; sharding, device, client))
            runtime isa Val{:IFRT} &&
                (return seen[prev] = ConcreteIFRTArray(prev; sharding, device, client))
            error("Unsupported runtime $runtime")
        elseif mode == TracedToTypes
            # Original array can get mutated so we store a copy:
            push!(path, copy(prev))
            seen[prev] = VisitedObject(length(seen) + 1)
            return nothing
        end
    elseif mode == TracedToTypes
        push!(path, RT)
        for I in eachindex(prev)
            if isassigned(prev, I)
                pv = prev[I]
                make_tracer(
                    seen,
                    pv,
                    path,
                    mode;
                    track_numbers,
                    sharding,
                    runtime,
                    device,
                    client,
                    ndevices,
                    kwargs...,
                )
            end
        end
        return nothing
    end
    TT = traced_type(eltype(RT), Val(mode), track_numbers, sharding, runtime, ndevices)
    newa = Array{TT,ndims(RT)}(undef, size(prev))
    seen[prev] = newa
    same = true
    for I in eachindex(prev)
        if isassigned(prev, I)
            pv = prev[I]
            nv = make_tracer(
                seen,
                pv,
                append_path(path, I),
                mode;
                track_numbers,
                sharding=Base.getproperty(sharding, I),
                runtime,
                device,
                client,
                ndevices,
                kwargs...,
            )
            if pv !== nv
                same = false
            end
            @inbounds newa[I] = nv
        end
    end
    if same
        seen[prev] = prev
        return prev
    end
    return newa
end

Base.@nospecializeinfer function make_tracer(
    seen, @nospecialize(prev::BitArray), @nospecialize(path), mode; kwargs...
)
    if mode == ArrayToConcrete
        return make_tracer(seen, Array(prev), path, mode; kwargs...)
    else
        return prev
    end
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::Base.ReshapedArray),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    kwargs...,
)
    RT = Core.Typeof(prev)
    if haskey(seen, prev)
        if mode == TracedToTypes
            push!(path, seen[prev])
            return nothing
        elseif mode != NoStopTracedTrack
            return seen[prev]
        end
    elseif mode == TracedToTypes
        push!(path, RT)
        seen[prev] = VisitedObject(length(seen) + 1)
        make_tracer(
            seen,
            prev.parent,
            path,
            mode;
            track_numbers,
            sharding=Base.getproperty(sharding, 1),
            runtime,
            kwargs...,
        )
        push!(path, prev.dims, prev.mi)
        return nothing
    end
    parent2 = make_tracer(
        seen,
        prev.parent,
        append_path(path, 1),
        mode;
        track_numbers,
        sharding=Base.getproperty(sharding, 1),
        runtime,
        kwargs...,
    )
    if parent2 === prev.parent
        seen[prev] = prev
        return prev
    end
    T = RT.parameters[1]
    N = RT.parameters[2]
    res = if T === eltype(prev.parent)
        Base.ReshapedArray(parent2, prev.dims, prev.mi)
    else
        T2 = traced_type(T, Val(mode), track_numbers, sharding, runtime)
        Base.ReshapedArray{T2,N,Core.Typeof(parent2),Core.Typeof(prev.mi)}(
            parent2, prev.dims, prev.mi
        )
    end
    seen[prev] = res
    return res
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::SubArray),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    kwargs...,
)
    RT = Core.Typeof(prev)
    if haskey(seen, prev)
        if mode == TracedToTypes
            push!(path, seen[prev])
            return nothing
        elseif mode != NoStopTracedTrack
            return seen[prev]
        end
    elseif mode == TracedToTypes
        push!(path, RT)
        seen[prev] = VisitedObject(length(seen) + 1)
        make_tracer(
            seen,
            prev.parent,
            path,
            mode;
            track_numbers,
            sharding=Base.getproperty(sharding, 1),
            runtime,
            kwargs...,
        )
        make_tracer(
            seen,
            prev.indices,
            path,
            mode;
            track_numbers=Union{},
            sharding=Base.getproperty(sharding, 2),
            runtime,
            kwargs...,
        )
        push!(path, prev.offset1, prev.stride1)
        return nothing
    end
    parent2 = make_tracer(
        seen,
        prev.parent,
        append_path(path, 1),
        mode;
        track_numbers,
        sharding=Base.getproperty(sharding, 1),
        runtime,
        kwargs...,
    )
    indices2 = make_tracer(
        seen,
        prev.indices,
        append_path(path, 2),
        mode;
        track_numbers=Union{},
        sharding=Base.getproperty(sharding, 2),
        runtime,
        kwargs...,
    )
    if parent2 === prev.parent && indices2 === prev.indices
        seen[prev] = prev
        return prev
    end
    T = RT.parameters[1]
    N = RT.parameters[2]
    L = RT.parameters[5]
    T2 = if T === eltype(prev.parent)
        eltype(parent2)
    else
        traced_type(T, Val(mode), track_numbers, sharding, runtime)
    end
    res = SubArray{T2,N,Core.Typeof(parent2),Core.Typeof(indices2),L}(
        parent2, indices2, prev.offset1, prev.stride1
    )
    seen[prev] = res
    return res
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::Dict{Key,Value}),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(device = nothing),
    @nospecialize(client = nothing),
    @nospecialize(ndevices = nothing),
    kwargs...,
) where {Key,Value}
    RT = Core.Typeof(prev)
    if mode != NoStopTracedTrack && haskey(seen, prev)
        if mode == TracedToTypes
            visited = seen[prev]
            push!(path, visited)
            return nothing
        end
        return seen[prev]
    end
    if eltype(RT) <: ReactantPrimitive
        if mode == ArrayToConcrete
            runtime isa Val{:PJRT} &&
                (return seen[prev] = ConcretePJRTArray(prev; sharding, device, client))
            runtime isa Val{:IFRT} &&
                (return seen[prev] = ConcreteIFRTArray(prev; sharding, device, client))
            error("Unsupported runtime $runtime")
        elseif mode == TracedToTypes
            # Original array can get mutated so we store a copy:
            push!(path, copy(prev))
            seen[prev] = VisitedObject(length(seen) + 1)
            return nothing
        end
    elseif mode == TracedToTypes
        push!(path, RT)
        for (k, v) in prev
            make_tracer(
                seen,
                k,
                path,
                mode;
                track_numbers,
                sharding,
                runtime,
                device,
                client,
                ndevices,
                kwargs...,
            )
            make_tracer(
                seen,
                v,
                path,
                mode;
                track_numbers,
                sharding,
                runtime,
                device,
                client,
                ndevices,
                kwargs...,
            )
        end
        return nothing
    end
    Value2 = traced_type(Value, Val(mode), track_numbers, sharding, runtime, ndevices)
    newa = Dict{Key,Value2}()
    seen[prev] = newa
    same = true
    for (k, v) in prev
        nv = make_tracer(
            seen,
            v,
            append_path(path, k),
            mode;
            track_numbers,
            sharding=Base.getproperty(sharding, k),
            runtime,
            ndevices,
            kwargs...,
        )
        if v !== nv
            same = false
        end
        newa[k] = nv
    end
    if same
        seen[prev] = prev
        return prev
    end
    return newa
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::Tuple),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    kwargs...,
)
    RT = Core.Typeof(prev)
    if mode == TracedToTypes
        push!(path, RT)
        for (i, v) in enumerate(prev)
            make_tracer(
                seen, v, path, mode; sharding=Base.getproperty(sharding, i), kwargs...
            )
        end
        return nothing
    end
    return (
        (
            make_tracer(
                seen,
                v,
                append_path(path, i),
                mode;
                sharding=Base.getproperty(sharding, i),
                kwargs...,
            ) for (i, v) in enumerate(prev)
        )...,
    )
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::NamedTuple),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(ndevices = nothing),
    kwargs...,
)
    NT = Core.Typeof(prev)
    A = NT.parameters[1]
    RT = NT.parameters[2]

    if mode == TracedToTypes
        push!(path, NT)
        for i in 1:length(A)
            make_tracer(
                seen,
                Base.getfield(prev, i),
                path,
                mode;
                track_numbers,
                sharding,
                ndevices,
                kwargs...,
            )
        end
        return nothing
    end
    vals = Vector{Any}(undef, length(A))
    for i in 1:length(A)
        vals[i] = make_tracer(
            seen,
            Base.getfield(prev, i),
            append_path(path, i),
            mode;
            sharding=Base.getproperty(sharding, i),
            track_numbers,
            runtime,
            ndevices,
            kwargs...,
        )
    end
    if mode == TracedToConcrete
        return NamedTuple{A}((vals...,))
    end
    return NamedTuple{
        A,traced_type(RT, Val(mode), track_numbers, sharding, runtime, ndevices)
    }((vals...,))
end

struct UndefinedBox end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::Core.Box),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    kwargs...,
)
    prev2 = if isdefined(prev, :contents)
        prev.contents
    else
        UndefinedBox()
    end

    if mode == TracedToTypes
        push!(path, Core.Box)
        return make_tracer(seen, prev2, path, mode; sharding, kwargs...)
    end
    if mode != NoStopTracedTrack && haskey(seen, prev)
        return seen[prev]
    end
    if prev2 isa UndefinedBox
        seen[prev] = prev
        return prev
    end
    res = Core.Box(prev2)
    seen[prev] = res
    tr = make_tracer(
        seen,
        prev2,
        append_path(path, :contents),
        mode;
        sharding=Base.getproperty(sharding, :contents),
        kwargs...,
    )
    if tr === prev2
        seen[prev] = prev
        return prev
    end
    res.contents = tr
    return res
end

Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::Sharding.Mesh),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    kwargs...,
)
    return prev
end

Base.@nospecializeinfer function make_tracer(
    seen, @nospecialize(prev::ReactantRNG), @nospecialize(path), mode; kwargs...
)
    if mode == TracedToTypes
        push!(path, Core.Typeof(prev))
        return make_tracer(seen, prev.seed, path, mode; kwargs...)
    end
    return ReactantRNG(
        make_tracer(seen, prev.seed, (path..., 1), mode; kwargs...), prev.algorithm
    )
end

Base.@nospecializeinfer function make_tracer(
    seen, @nospecialize(prev::Random.AbstractRNG), @nospecialize(path), mode; kwargs...
)
    if mode == ArrayToConcrete
        TracedRandom.should_warn_if_not_natively_supported(prev)
        return ReactantRNG(
            make_tracer(seen, TracedRandom.make_seed(prev), (path..., 1), mode; kwargs...),
            TracedRandom.rng_algorithm(prev),
        )
    end
    return prev
end

"""
    to_rarray(x; track_numbers=false, sharding=NoSharding(), device=nothing, client=nothing, runtime=nothing)

Convert a Julia value `x` into its Reactant equivalent by tracing through the structure.
Arrays are converted to `ConcreteRArray`, and (optionally) scalar numbers are converted
to `ConcreteRNumber`.

## Keyword Arguments

- `track_numbers::Union{Bool, Type} = false`: Controls whether plain Julia numbers are
  converted to `ConcreteRNumber`.
  - `false` (default): scalars are left as-is and will be treated as compile-time constants
    (frozen at tracing time).
  - `true`: all scalar numbers are converted to `ConcreteRNumber`.
  - A type (e.g. `Number`, `Float64`, `Int`): only scalars that are subtypes of the given
    type are tracked.
- `sharding`: Sharding specification for the resulting array.
- `device`: Target device for the resulting array.
- `client`: XLA client to use.
- `runtime`: Backend runtime to use (`Val(:PJRT)` or `Val(:IFRT)`).

## Examples

```julia
# Convert an array (always tracked)
x = Reactant.to_rarray([1.0, 2.0, 3.0])   # ConcreteRArray{Float64, 1}

# Convert a scalar WITHOUT tracking (default) — frozen at compile time
t = Reactant.to_rarray(0.5)                # plain Float64

# Convert a scalar WITH tracking — varies at runtime
t = Reactant.to_rarray(0.5; track_numbers=true)   # ConcreteRNumber{Float64}

# Convert a struct, tracking all number fields
struct Params; values::Vector{Float64}; scale::Float64; end
rparams = Reactant.to_rarray(Params([1.0], 2.0); track_numbers=true)
```

See also: [Partial Evaluation](@ref partial-evaluation) for how untracked values
become compile-time constants.
"""
@inline function to_rarray(
    @nospecialize(x);
    runtime::Union{Nothing,Val{:IFRT},Val{:PJRT}}=nothing,
    track_numbers::Union{Bool,Type}=false,
    sharding=Sharding.Sharding.NoSharding(),
    device=nothing,
    client=nothing,
)
    runtime === nothing && (runtime = XLA.runtime())
    track_numbers isa Bool && (track_numbers = track_numbers ? Number : Union{})
    return to_rarray_internal(x, track_numbers, sharding, runtime, device, client)
end

@inline function to_rarray_internal(
    @nospecialize(x),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    @nospecialize(runtime),
    @nospecialize(device),
    @nospecialize(client)
)
    return make_tracer(
        OrderedIdDict(),
        x,
        (),
        ArrayToConcrete;
        track_numbers,
        sharding,
        runtime,
        device,
        client,
    )
end

# fast paths avoiding make_tracer
function to_rarray_internal(
    @nospecialize(::TracedRArray),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    @nospecialize(runtime),
    @nospecialize(device),
    @nospecialize(client)
)
    return error("Cannot convert TracedRArray to ConcreteArray")
end

@inline function to_rarray_internal(
    @nospecialize(x::ConcretePJRTArray),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    ::Val{:PJRT},
    @nospecialize(device),
    @nospecialize(client)
)
    return ConcretePJRTArray(x; sharding, device, client)
end

@inline function to_rarray_internal(
    @nospecialize(x::ConcreteIFRTArray),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    ::Val{:IFRT},
    @nospecialize(device),
    @nospecialize(client)
)
    return ConcreteIFRTArray(x; sharding, device, client)
end

@inline function to_rarray_internal(
    @nospecialize(x::Array{<:ReactantPrimitive}),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    @nospecialize(runtime),
    @nospecialize(device),
    @nospecialize(client)
)
    runtime isa Val{:PJRT} && return ConcretePJRTArray(x; sharding, device, client)
    runtime isa Val{:IFRT} && return ConcreteIFRTArray(x; sharding, device, client)
    return error("Unsupported runtime $runtime")
end

@inline function to_rarray_internal(
    @nospecialize(x::Array{T}),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    runtime,
    @nospecialize(device),
    @nospecialize(client)
) where {T<:Number}
    if reactant_primitive(T) !== nothing
        if runtime isa Val{:PJRT}
            return ConcretePJRTArray(to_reactant_primitive.(x); sharding, device, client)
        elseif runtime isa Val{:IFRT}
            return ConcreteIFRTArray(to_reactant_primitive.(x); sharding, device, client)
        end
        error("Unsupported runtime $runtime")
    end
    return @invoke to_rarray_internal(
        x::Any, track_numbers::Type, sharding, runtime, device, client
    )
end

@inline function to_rarray_internal(
    @nospecialize(x::ConcretePJRTNumber),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    ::Val{:PJRT},
    @nospecialize(device),
    @nospecialize(client)
)
    return ConcretePJRTNumber(x; sharding, device, client)
end

@inline function to_rarray_internal(
    @nospecialize(x::ConcreteIFRTNumber),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    ::Val{:IFRT},
    @nospecialize(device),
    @nospecialize(client)
)
    return ConcreteIFRTNumber(x; sharding, device, client)
end

@inline function to_rarray_internal(
    @nospecialize(x::ReactantPrimitive),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    runtime,
    @nospecialize(device),
    @nospecialize(client)
)
    if typeof(x) <: track_numbers
        runtime isa Val{:PJRT} && return ConcretePJRTNumber(x; sharding, device, client)
        runtime isa Val{:IFRT} && return ConcreteIFRTNumber(x; sharding, device, client)
        error("Unsupported runtime $runtime")
    end
    return x
end

@inline function to_rarray_internal(
    @nospecialize(x::Number),
    @nospecialize(track_numbers::Type),
    @nospecialize(sharding),
    runtime,
    @nospecialize(device),
    @nospecialize(client)
)
    if reactant_primitive(typeof(x)) !== nothing
        runtime isa Val{:PJRT} &&
            return ConcretePJRTArray(to_reactant_primitive(x); sharding, device, client)
        runtime isa Val{:IFRT} &&
            return ConcreteIFRTArray(to_reactant_primitive(x); sharding, device, client)
        error("Unsupported runtime $runtime")
    end
    return @invoke to_rarray_internal(
        x::Any, track_numbers::Type, sharding, runtime, device, client
    )
end

function traced_type_inner(
    @nospecialize(RT::Type{<:UnitRange{<:ReactantPrimitive}}),
    seen,
    mode::TraceMode,
    track_numbers::Type,
    @nospecialize(ndevices),
    runtime,
)
    (T,) = RT.parameters
    newT = traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
    if T == newT
        return RT
    else
        return TracedUnitRange{newT}
    end
end

function make_tracer(
    seen,
    @nospecialize(prev::UnitRange),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    kwargs...,
)
    Sharding.is_sharded(sharding) && error("Cannot specify sharding for UnitRange")
    if mode == TracedToTypes
        push!(path, Core.Typeof(prev))
        make_tracer(seen, prev.start, path, mode; kwargs...)
        make_tracer(seen, prev.stop, path, mode; kwargs...)
        return nothing
    end
    newstart = make_tracer(seen, prev.start, append_path(path, :start), mode; kwargs...)
    newstop = make_tracer(seen, prev.stop, append_path(path, :stop), mode; kwargs...)
    if typeof(newstart) == typeof(prev.start) && typeof(newstop) == typeof(prev.stop)
        return prev
    else
        len = length(prev)
        return TracedUnitRange(newstart, newstop, len isa Integer ? len : -1)
    end
end

function traced_type_inner(
    @nospecialize(RT::Type{<:StepRangeLen}),
    seen,
    mode::TraceMode,
    track_numbers::Type,
    @nospecialize(ndevices),
    runtime,
)
    T, R, S, L = RT.parameters
    newT = traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
    newR = traced_type_inner(R, seen, mode, track_numbers, ndevices, runtime)
    newS = traced_type_inner(S, seen, mode, track_numbers, ndevices, runtime)
    newL = traced_type_inner(L, seen, mode, Union{}, ndevices, runtime)
    if T == newT && R == newR && S == newS && L == newL
        return RT
    else
        return TracedStepRangeLen{newT,newR,newS,newL}
    end
end

function make_tracer(
    seen,
    @nospecialize(prev::StepRangeLen),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    kwargs...,
)
    Sharding.is_sharded(sharding) && error("Cannot specify sharding for StepRangeLen")
    if mode == TracedToTypes
        push!(path, Core.Typeof(prev))
        make_tracer(seen, prev.ref, path, mode; sharding, kwargs...)
        make_tracer(seen, prev.step, path, mode; sharding, kwargs...)
        make_tracer(seen, prev.len, path, mode; sharding, kwargs..., track_numbers=Union{})
        make_tracer(seen, prev.offset, path, mode; sharding, kwargs...)
        return nothing
    end
    newref = make_tracer(seen, prev.ref, append_path(path, :ref), mode; sharding, kwargs...)
    newstep = make_tracer(
        seen, prev.step, append_path(path, :step), mode; sharding, kwargs...
    )
    newlen = make_tracer(
        seen,
        prev.len,
        append_path(path, :len),
        mode;
        sharding,
        kwargs...,
        track_numbers=Union{},
    )
    newoffset = make_tracer(
        seen, prev.offset, append_path(path, :offset), mode; sharding, kwargs...
    )
    if (
        typeof(newref) == typeof(prev.ref) &&
        typeof(newstep) == typeof(prev.step) &&
        typeof(newlen) == typeof(prev.len) &&
        typeof(newoffset) == typeof(prev.offset)
    )
        return prev
    else
        return TracedStepRangeLen(newref, newstep, newlen, newoffset)
    end
end

function traced_type_inner(
    @nospecialize(RT::Type{<:Rational}),
    seen,
    mode::TraceMode,
    track_numbers::Type,
    @nospecialize(ndevices),
    runtime,
)
    (T,) = RT.parameters
    newT = traced_type_inner(T, seen, mode, track_numbers, ndevices, runtime)
    if T == newT
        return RT
    else
        return TracedRational{newT}
    end
end

function make_tracer(
    seen,
    @nospecialize(prev::Rational),
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    kwargs...,
)
    Sharding.is_sharded(sharding) && error("Cannot specify sharding for Rational")
    if mode == TracedToTypes
        push!(path, Core.Typeof(prev))
        make_tracer(seen, prev.num, path, mode; kwargs...)
        make_tracer(seen, prev.den, path, mode; kwargs...)
        return nothing
    end
    newnum = make_tracer(seen, prev.num, append_path(path, :num), mode; kwargs...)
    newden = make_tracer(seen, prev.den, append_path(path, :den), mode; kwargs...)
    if typeof(newnum) == typeof(prev.num) && typeof(newden) == typeof(prev.den)
        return prev
    else
        return TracedRational(newnum, newden)
    end
end

function make_tracer(
    seen,
    prev::IOStream,
    @nospecialize(path),
    mode;
    @nospecialize(sharding = Sharding.NoSharding()),
    kwargs...,
)
    return prev
end

# Both wrappers keep their integer at field 1, so generic struct tracing preserves
# payload paths and aliases while these type mappings select the destination wrapper.
Base.@nospecializeinfer function make_tracer(
    seen,
    @nospecialize(prev::Base.Enum),
    @nospecialize(path),
    mode;
    @nospecialize(track_numbers::Type = Union{}),
    @nospecialize(sharding = Sharding.NoSharding()),
    @nospecialize(runtime = nothing),
    @nospecialize(device = nothing),
    @nospecialize(client = nothing),
    kwargs...,
)
    if mode == TracedToTypes
        push!(path, prev)
        return nothing
    end
    RT = Core.Typeof(prev)
    should_track_enum(RT, track_numbers) || return prev
    if mode == ArrayToConcrete
        runtime isa Val{:PJRT} && return ConcreteEnum{RT}(
            ConcretePJRTNumber(Integer(prev); sharding, device, client)
        )
        runtime isa Val{:IFRT} && return ConcreteEnum{RT}(
            ConcreteIFRTNumber(Integer(prev); sharding, device, client)
        )
        error("Unsupported runtime $runtime")
    elseif mode == NoStopTracedTrack
        # Plain enum branch results need the same constant promotion as numbers.
        payload = make_tracer(
            seen,
            Integer(prev),
            append_path(path, 1),
            mode;
            track_numbers=Number,
            sharding,
            runtime,
            device,
            client,
            kwargs...,
        )
        return TracedEnum{RT}(payload)
    elseif mode == TracedToConcrete
        throw("Input is not a traced-type: $(RT)")
    end
    return prev
end

# Keep wrapper identity, payload aliases, and path handling in the generic struct walker.
Base.@nospecializeinfer function make_tracer(
    seen, @nospecialize(prev::AbstractReactantEnum), @nospecialize(path), mode; kwargs...
)
    return make_tracer_unknown(seen, prev, path, mode; kwargs...)
end
