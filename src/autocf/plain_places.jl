# Whether a place is assigned, asked by compiled code (`isassigned`, which a copy to another
# element type asks of each place): where the place is not assigned and Julia's holds plain data,
# always assigned (`place_kind`), the trace's answer would be another. Rejected, while the
# interpreter runs. (The rejection is kept until the compiled code returns: it may catch it.)
Reactant.@reactant_overlay function Base.isassigned(a::GenericMemory, i::Int)
    r = Reactant.call_with_native(Base.isassigned, a, i)
    (r || !(1 <= i <= length(a))) && return r
    return not_assigned(storage_eltype(a))
end
# (an array's, asked through a reference to its place: one in bounds, or Base's throws)
Reactant.@reactant_overlay function Base.isassigned(a::GenericMemoryRef)
    r = Reactant.call_with_native(Base.isassigned, a)
    return r || not_assigned(storage_eltype(getfield(a, :mem)))
end
Reactant.@reactant_overlay function Base.isassigned(a::Base.RefValue{T}) where {T}
    return Reactant.call_with_native(Base.isassigned, a) || not_assigned(T)
end
# (a removal keeps the number of such a place in Julia: `pop!`, `Base._unsetindex!`)
Reactant.@reactant_overlay function Base._unsetindex!(a::MemoryRef{T}) where {T}
    (!isbitstype(T) && place_kind(T) === :plain && running() !== nothing) && return a
    return Reactant.call_with_native(Base._unsetindex!, a)
end
# (the element type first: the interpreter's own bookkeeping runs under these overlays too)
function not_assigned(@nospecialize(E))
    isbitstype(E) && return false
    k = place_kind(E)
    (k === :plain || (k === :unknown && !stores_traced_array(E))) || return false
    I = running()
    I === nothing && return false
    throw(failed!(I, Unsupported("compiled code asks whether an unassigned place of a \
        $(describe(E)) is assigned (it may hold a number in Julia, always assigned)")))
end
# Does a value of type `E` store a traced array (which may stand for a range, but is taken here
# for the array it mostly is)? A type that does not tell what it stores may.
function stores_traced_array(@nospecialize(E))
    return if E isa Union
        any(stores_traced_array, tunion_parts(E))
    elseif !(E isa DataType)
        true
    elseif E <: Traced
        E <: TracedRArray
    elseif !isconcretetype(E)
        true
    elseif isbitstype(E)
        false
    else
        !(E <: ArrayLike) && any(stores_traced_array, tfieldtypes(E))
    end
end
