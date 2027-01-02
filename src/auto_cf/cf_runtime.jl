#Added results to support early return and break does not appear in the JuliaIR -> handle them using runtime ref const.
# TODO: optimizer after autocf pass: set them to nothing
const acf_signal_return = Ref{Union{Nothing,TracedRNumber{Bool}}}(nothing)
const acf_return = Ref{Union{Nothing,Any}}(nothing)

"""
    jit_while_controlflow(acf::ACF, n_accu::Int, loop_cond::Hidden, loop_body::Hidden, args_...) -> Tuple

Trace the while loop controlflow.
"""
@noinline function jit_while_controlflow(
    acf::ACF, n_accu::Int, loop_cond::Hidden, loop_body::Hidden, args_...
)
    args_full = deepcopy(args_)
    #args_full composition: body_accumulator cond_accumulator environment
    contain_acf = acf.down_return
    offset_acf = contain_acf ? 2 : 0
    types_acf = if contain_acf
        (
            MLIR.IR.TensorType(Int[], MLIR.IR.Type(Bool)),
            MLIR.IR.TensorType(Int[], MLIR.IR.Type(Bool)),
        )
    else
        ()
    end
    accus = args_full[1:n_accu]

    while_op = MLIR.Dialects.stablehlo.while_(
        MLIR.IR.Value[TracedUtils.get_mlir_data.(accus)...];
        cond=MLIR.IR.Region(),
        body=MLIR.IR.Region(),
        result_0=MLIR.IR.Type[types_acf..., Ops.mlir_type.(accus)...],
    )

    mlir_loop_args = MLIR.IR.Type[types_acf..., Ops.mlir_type.(accus)...]
    cond = MLIR.IR.Block(mlir_loop_args, [MLIR.IR.Location() for _ in mlir_loop_args])
    push!(MLIR.IR.region(while_op, 1), cond)

    accus_copy = deepcopy(accus)
    for i in 1:n_accu
        TracedUtils.set_mlir_data!(args_full[i], MLIR.IR.argument(cond, i + offset_acf))
    end

    MLIR.IR.activate(cond)
    Ops.activate_constant_context!(cond)

    cond_r = execute_ir(loop_cond.value, accus_copy..., args_full...)
    if contain_acf
        acf_v = MLIR.IR.argument(cond, 1)
        not_ = MLIR.IR.result(MLIR.Dialects.stablehlo.not(acf_v), 1)
        and_ = MLIR.IR.result(MLIR.Dialects.stablehlo.and(not_, cond_r[1].mlir_data), 1)
        #return_args = (value_to_tracedR(v) for v in (MLIR.IR.argument(cond,1), MLIR.IR.argument(cond,2)))
        cond_r = (TracedRNumber{Bool}((), and_),)
    end
    Ops.return_(cond_r...)

    MLIR.IR.deactivate(cond)
    Ops.deactivate_constant_context!(cond)

    body = MLIR.IR.Block(mlir_loop_args, [MLIR.IR.Location() for _ in mlir_loop_args])
    push!(MLIR.IR.region(while_op, 2), body)

    for i in 1:n_accu
        TracedUtils.set_mlir_data!(accus_copy[i], MLIR.IR.argument(body, i + offset_acf))
    end

    MLIR.IR.activate(body)
    Ops.activate_constant_context!(body)

    body_r, current_env = @with env => Dict() begin
        execute_ir(loop_body.value, accus_copy..., args_full...), env[]::Dict
    end

    acf_v_body = ()
    if contain_acf #TODO: more precise
        acf_v_body = (acf_signal_return[], acf_return[])
    end

    Ops.return_(acf_v_body..., body_r...)

    MLIR.IR.deactivate(body)
    Ops.deactivate_constant_context!(body)

    loop_attributes!(while_op, current_env)

    if contain_acf
        acf_value = (Ops.constant(false), Ops.zero(acf_return[]))
        return_type = Ops.mlir_type(acf_return[])
        types_acf = (types_acf[1], return_type)

        new_while_op = MLIR.Dialects.stablehlo.while_(
            MLIR.IR.Value[
                TracedUtils.get_mlir_data.(acf_value)...,
                TracedUtils.get_mlir_data.(accus)...,
            ];
            cond=MLIR.IR.Region(),
            body=MLIR.IR.Region(),
            result_0=MLIR.IR.Type[types_acf..., Ops.mlir_type.(accus)...],
        )

        change_block_type!(first(MLIR.IR.region(while_op, 1)), 2, return_type)
        MLIR.API.mlirRegionTakeBody(
            MLIR.IR.region(new_while_op, 1), MLIR.IR.region(while_op, 1)
        )

        change_block_type!(first(MLIR.IR.region(while_op, 2)), 2, return_type)
        MLIR.API.mlirRegionTakeBody(
            MLIR.IR.region(new_while_op, 2), MLIR.IR.region(while_op, 2)
        )
        MLIR.API.mlirOperationDestroy(while_op)
        while_op = new_while_op
    end

    results = []
    for (i, accu) in enumerate(accus[1:n_accu])
        r_i = deepcopy(accu)
        TracedUtils.set_mlir_data!(r_i, MLIR.IR.result(while_op, i + offset_acf))
        push!(results, r_i)
    end

    return length(results) == 1 ? only(results) : Tuple(results)
end

@skip_rewrite_func jit_while_controlflow

"""
    jit_for_controlflow(acf::ACF, n_accu::Int, loop_cond::Hidden, loop_body::Hidden, args_...) -> Tuple

Trace the for loop controlflow.
"""
@noinline function jit_for_controlflow(
    acf::ACF,
    iterator,
    for_body::Hidden,
    iterator_index::Int,
    (n_accu, n_internal_accu)::Tuple{Int,Int},
    args_full...,
)
    #only support UnitRange atm
    (start, stop, iterator_begin, iter_step) =
        if iterator isa Union{Base.OneTo,UnitRange,TracedUnitRange,StepRange,TStepRange}
            start = first(iterator)
            stop = last(iterator)
            iter_step = iterator isa Union{StepRange,TStepRange} ? iterator.step : 1
            (start, stop, Ops.constant(start), iter_step)
        else
            error("unsupported type $(typeof(iterator))")
        end

    start = first(iterator)
    stop = last(iterator)
    iterator_ = if is_traced(typeof(start))
        start
    else
        TracedRNumber{typeof(start)}((), nothing)
    end
    accus = args_full[1:(n_accu + n_internal_accu)]

    julia_use_iter = iterator_index != 0
    args = args_full[(n_accu + n_internal_accu + 1):end]
    tmp_while_op = MLIR.Dialects.stablehlo.while_(
        MLIR.IR.Value[];
        cond=MLIR.IR.Region(),
        body=MLIR.IR.Region(),
        result_0=MLIR.IR.Type[Ops.mlir_type.(accus)...],
    )

    mlir_loop_args = MLIR.IR.Type[Ops.mlir_type(iterator_), Ops.mlir_type.(accus)...]
    cond = MLIR.IR.Block(mlir_loop_args, [MLIR.IR.Location() for _ in mlir_loop_args])
    push!(MLIR.IR.region(tmp_while_op, 1), cond)

    MLIR.IR.activate(cond)
    Ops.activate_constant_context!(cond)
    t1 = deepcopy(iterator_)
    TracedUtils.set_mlir_data!(t1, MLIR.IR.argument(cond, 1))
    r = iter_step > 0 ? t1 <= stop : t1 >= stop
    Ops.return_(r)
    Ops.deactivate_constant_context!(cond)
    MLIR.IR.deactivate(cond)

    body = MLIR.IR.Block(mlir_loop_args, [MLIR.IR.Location() for _ in mlir_loop_args])
    push!(MLIR.IR.region(tmp_while_op, 2), body)

    for (i, arg) in enumerate(accus)
        arg_ = deepcopy(arg)
        TracedUtils.set_mlir_data!(arg_, MLIR.IR.argument(body, i + 1))
    end

    #TODO: add try finally
    MLIR.IR.activate(body)
    Ops.activate_constant_context!(body)
    iter_reactant = deepcopy(iterator_)
    TracedUtils.set_mlir_data!(iter_reactant, MLIR.IR.argument(body, 1))

    block_accus = []
    for j in eachindex(args)
        if args[j] isa Union{TracedRNumber,TracedRArray}
            for k in eachindex(accus)
                (isnothing(args[j]) || isnothing(accus[k])) && continue
                args[j].mlir_data == accus[k].mlir_data || continue
                tmp = TracedUtils.set_mlir_data!(
                    deepcopy(args[j]), MLIR.IR.argument(body, 1 + k)
                )
                push!(block_accus, tmp)
                @goto break2
            end
        end
        push!(block_accus, args[j])
        @label break2
    end

    pointer_before = get_mlir_pointer_or_nothing.(args)

    if iterator_index != 0
        block_accus[iterator_index] = (iter_reactant, nothing)
    end

    t, current_env = @with env => Dict() begin
        execute_ir(for_body.value, block_accus...), env[]::Dict
    end

    #we use a local defined variable inside of for outside: the argument must be added to while operation (cond and body)
    pointer_after = get_mlir_pointer_or_nothing.(args)

    muted_mask = collect(pointer_before .!= pointer_after)
    args_muted = args[muted_mask]

    for (am, old_value) in zip(args_muted, pointer_before[muted_mask])
        type = MLIR.IR.type(am.mlir_data) #TODO: mlir_type
        MLIR.IR.push_argument!(cond, type)
        new_value = MLIR.IR.push_argument!(body, type)
        #@warn "changed $(MLIR.IR.Value(old_value)) to $new_value"
        change_value!(MLIR.IR.Value(old_value), new_value, body)
    end

    iter_next = iter_step > 0 ? iter_reactant + iter_step : iter_reactant - abs(iter_step)
    Ops.return_(iter_next, t..., args_muted...)

    MLIR.IR.deactivate(body)
    Ops.deactivate_constant_context!(body)

    while_op = MLIR.Dialects.stablehlo.while_(
        MLIR.IR.Value[
            TracedUtils.get_mlir_data(iterator_begin),
            TracedUtils.get_mlir_data.(accus)...,
            MLIR.IR.Value.(pointer_before[muted_mask])...,
        ];
        cond=MLIR.IR.Region(),
        body=MLIR.IR.Region(),
        result_0=MLIR.IR.Type[
            Ops.mlir_type(iterator_begin),
            Ops.mlir_type.(accus)...,
            Ops.mlir_type.(args_muted)...,
        ],
    )

    MLIR.API.mlirRegionTakeBody(
        MLIR.IR.region(while_op, 1), MLIR.IR.region(tmp_while_op, 1)
    )
    MLIR.API.mlirRegionTakeBody(
        MLIR.IR.region(while_op, 2), MLIR.IR.region(tmp_while_op, 2)
    )

    init_mlir_result_offset = max(1, julia_use_iter ? 1 : 0) #TODO: suspicions probably min
    n = init_mlir_result_offset + length(accus)
    for (i, muted) in enumerate(args_muted)
        TracedUtils.set_mlir_data!(muted, MLIR.IR.result(while_op, n + i))
    end

    loop_attributes!(while_op, current_env)

    MLIR.API.mlirOperationDestroy(tmp_while_op)

    results = []
    for (i, accu) in enumerate(accus[1:n_accu])
        r_i = deepcopy(accu) #TODO: is this needed?
        TracedUtils.set_mlir_data!(
            r_i, MLIR.IR.result(while_op, i + init_mlir_result_offset)
        )
        push!(results, r_i)
    end

    return length(results) == 1 ? only(results) : Tuple(results)
end

@skip_rewrite_func jit_for_controlflow

"""
    jit_if_controlflow(cond::TracedRNumber{Bool}, true_b::Core.Compiler.IRCode, false_b::Core.Compiler.IRCode, args...) -> Type

During runtime, create an if MLIR operation from two branches `true_b` `false_b` Julia IRCode using the arguments `args`.
Return either a traced value or a tuple of traced values.

"""
@noinline function jit_if_controlflow(
    acfs::Tuple{ACF,ACF,IfKind}, cond::Union{Nothing,TracedRNumber{Bool}}, r1, r2, args...
)
    (tacf, facf, if_kind) = acfs
    synthetic_if = false
    if if_kind.k == Synthetic || if_kind.k == Top
        cond = acf_signal_return[]::TracedRNumber{Bool}
        synthetic_if = true
    end

    tmp_if_op = MLIR.Dialects.stablehlo.if_(
        cond.mlir_data;
        true_branch=MLIR.IR.Region(),
        false_branch=MLIR.IR.Region(),
        result_0=[MLIR.IR.Type(Nothing)],
    )

    begin
        #ACF handling
        true_acf_return = tacf.current == Return
        false_acf_return = facf.current == Return
        return_acf = true_acf_return || false_acf_return
        contain_acf = return_acf
        offset_acf = return_acf ? 2 : 0
    end

    b1 = MLIR.IR.Block()
    push!(MLIR.IR.region(tmp_if_op, 1), b1)
    MLIR.IR.activate(b1)
    local_args_r1 = deepcopy.(args)
    before_r1 = get_mlir_pointer_or_nothing.(local_args_r1)
    tr1 = !isnothing(r1.value) ? execute_ir(r1.value, local_args_r1...) : ()
    tr1 = upgrade.(tr1)
    after_r1 = get_mlir_pointer_or_nothing.(local_args_r1)
    masked_muted_r1 = before_r1 .!== after_r1
    MLIR.IR.deactivate(b1)
    b2 = MLIR.IR.Block()
    push!(MLIR.IR.region(tmp_if_op, 2), b2)

    MLIR.IR.activate(b2)
    local_args_r2 = deepcopy.(args)
    before_r2 = get_mlir_pointer_or_nothing.(local_args_r2)
    tr2 = !isnothing(r2.value) ? execute_ir(r2.value, local_args_r2...) : ()
    tr2 = upgrade.(tr2)
    after_r2 = get_mlir_pointer_or_nothing.(local_args_r2)
    masked_muted_r2 = before_r2 .!== after_r2
    MLIR.IR.deactivate(b2)

    returned_value_return = if true_acf_return
        first(tr1)
    elseif false_acf_return
        first(tr2)
    else
        ()
    end
    true_acf_return && (tr1 = (tr1[2:end]...,))
    false_acf_return && (tr2 = (tr2[2:end]...,))
    t1 = typeof.(tr1)
    t2 = typeof.(tr2)

    @assert t1 == t2 "each branch $t1 $t2 must have the same type"

    both_mut = collect((&).(masked_muted_r1, masked_muted_r2))
    masked_unique_muted_r1 = collect((&).(masked_muted_r1, (!).(both_mut)))
    masked_unique_muted_r2 = collect((&).(masked_muted_r2, (!).(both_mut)))

    tr1_muted = (
        local_args_r1[masked_unique_muted_r1]..., upgrade.(args[masked_unique_muted_r2])...
    )
    tr2_muted = (
        upgrade.(args[masked_unique_muted_r1])..., local_args_r2[masked_unique_muted_r2]...
    )

    arg1 = (tr1..., local_args_r1[both_mut]..., tr1_muted...)
    arg2 = (tr2..., local_args_r2[both_mut]..., tr2_muted...)

    acf_types = begin
        MLIR.IR.activate(b1)
        #TODO: promotion here
        acf1 = if return_acf
            (
                Ops.constant(true_acf_return),
                if false_acf_return
                    default_value(returned_value_return)
                else
                    returned_value_return
                end,
            )
        else
            ()
        end

        if if_kind.k == Synthetic
            arg1 = zero_.(arg2)
        elseif if_kind.k == Top
            arg1 = (acf_return[],)
        end

        Ops.return_(acf1..., arg1...)
        MLIR.IR.deactivate(b1)
        MLIR.IR.type.(getfield.(acf1, :mlir_data))
    end

    if !isempty(arg2) || contain_acf
        MLIR.IR.activate(b2)
        #TODO: promotion here
        acf2 = if return_acf
            (
                Ops.constant(false_acf_return),
                if true_acf_return
                    default_value(returned_value_return)
                else
                    returned_value_return
                end,
            )
        else
            ()
        end
        Ops.return_(acf2..., arg2...)
        MLIR.IR.deactivate(b2)
    end

    return_types = MLIR.IR.type.(getfield.(tr2, :mlir_data))
    mut_types = MLIR.IR.type.(getfield.(local_args_r1[both_mut], :mlir_data))
    mut_types2 = MLIR.IR.type.(getfield.(tr2_muted, :mlir_data))

    if_op = MLIR.Dialects.stablehlo.if_(
        cond.mlir_data;
        true_branch=MLIR.IR.Region(),
        false_branch=MLIR.IR.Region(),
        result_0=MLIR.IR.Type[acf_types..., return_types..., mut_types..., mut_types2...],
    )
    MLIR.API.mlirRegionTakeBody(MLIR.IR.region(if_op, 1), MLIR.IR.region(tmp_if_op, 1))
    MLIR.API.mlirRegionTakeBody(MLIR.IR.region(if_op, 2), MLIR.IR.region(tmp_if_op, 2))

    results = Vector(undef, length(t2))
    for (i, e) in enumerate(tr2)
        traced = deepcopy(e)
        traced.mlir_data = MLIR.IR.result(if_op, i) #TODO: setmlirdata
        results[i] = traced
    end

    arg_offset = length(t1) + offset_acf
    for (i, index) in enumerate(findall((|).(masked_muted_r1, masked_muted_r2)))
        TracedUtils.set_mlir_data!(args[index], MLIR.IR.result(if_op, arg_offset + i))
    end

    if contain_acf
        if return_acf
            acf_signal_return[] = TracedRNumber{Bool}((), MLIR.IR.result(if_op, 1))
            acf_return[] = value_to_tracedR(MLIR.IR.result(if_op, 2))
        end
    end

    MLIR.API.mlirOperationDestroy(tmp_if_op)

    return length(results) == 1 ? only(results) : Tuple(results)
end

@skip_rewrite_func jit_if_controlflow
