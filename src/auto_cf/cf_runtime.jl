#Added results to support early return and break does not appear in the JuliaIR -> handle them using runtime ref const.
# TODO: optimizer after autocf pass: set them to nothing
const acf_signal_return = Ref{Union{Nothing, Reactant.TracedRNumber{Bool}}}(nothing)
const acf_return = Ref{Union{Nothing, Any}}(nothing)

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
    types_acf = contain_acf ? (Reactant.MLIR.IR.TensorType(Int[],Reactant.MLIR.IR.Type(Bool)), Reactant.MLIR.IR.TensorType(Int[],Reactant.MLIR.IR.Type(Bool)) ) : ()
    accus = args_full[1:n_accu]

    while_op = Reactant.MLIR.Dialects.stablehlo.while_(
        Reactant.MLIR.IR.Value[Reactant.TracedUtils.get_mlir_data.(accus)...];
        cond = Reactant.MLIR.IR.Region(),
        body = Reactant.MLIR.IR.Region(),
        result_0 = Reactant.MLIR.IR.Type[types_acf..., Reactant.Ops.mlir_type.(accus)...],
    )

    mlir_loop_args = Reactant.MLIR.IR.Type[types_acf..., Reactant.Ops.mlir_type.(accus)...]
    cond = Reactant.MLIR.IR.Block(
        mlir_loop_args, [Reactant.MLIR.IR.Location() for _ in mlir_loop_args]
    )
    push!(Reactant.MLIR.IR.region(while_op, 1), cond)

    accus_copy = deepcopy(accus)
    for i in 1:n_accu
        Reactant.TracedUtils.set_mlir_data!(
            args_full[i], Reactant.MLIR.IR.argument(cond, i + offset_acf)
        )
    end

    Reactant.MLIR.IR.activate(cond)
    Reactant.Ops.activate_constant_context!(cond)

    cond_r = execute_ir(loop_cond.value, accus_copy..., args_full...)
    if contain_acf
        acf_v = Reactant.MLIR.IR.argument(cond,1)
        not_ = Reactant.MLIR.IR.result(Reactant.MLIR.Dialects.stablehlo.not(acf_v), 1)
        and_ = Reactant.MLIR.IR.result(Reactant.MLIR.Dialects.stablehlo.and(not_, cond_r[1].mlir_data), 1)
        #return_args = (value_to_tracedR(v) for v in (Reactant.MLIR.IR.argument(cond,1), Reactant.MLIR.IR.argument(cond,2)))
        cond_r = (Reactant.TracedRNumber{Bool}((), and_), )
    end
    Reactant.Ops.return_(cond_r...)

    Reactant.MLIR.IR.deactivate(cond)
    Reactant.Ops.deactivate_constant_context!(cond)

    body = Reactant.MLIR.IR.Block(
        mlir_loop_args, [Reactant.MLIR.IR.Location() for _ in mlir_loop_args]
    )
    push!(Reactant.MLIR.IR.region(while_op, 2), body)

    for i in 1:n_accu
        Reactant.TracedUtils.set_mlir_data!(
            accus_copy[i], Reactant.MLIR.IR.argument(body, i + offset_acf)
        )
    end

    Reactant.MLIR.IR.activate(body)
    Reactant.Ops.activate_constant_context!(body)

    body_r, current_env = @with env => Dict() begin
         execute_ir(loop_body.value, accus_copy..., args_full...), env[]::Dict
    end

    acf_v_body = ()
    if contain_acf #TODO: more precise
        acf_v_body = (acf_signal_return[], acf_return[])
    end

    Reactant.Ops.return_(acf_v_body..., body_r...)

    Reactant.MLIR.IR.deactivate(body)
    Reactant.Ops.deactivate_constant_context!(body)

    loop_attributes!(while_op, current_env)

    if contain_acf
        acf_value = (Reactant.Ops.constant(false), Reactant.Ops.zero(acf_return[]))
        return_type = Reactant.Ops.mlir_type(acf_return[])
        types_acf = (types_acf[1], return_type)

        new_while_op = Reactant.MLIR.Dialects.stablehlo.while_(
            Reactant.MLIR.IR.Value[Reactant.TracedUtils.get_mlir_data.(acf_value)..., Reactant.TracedUtils.get_mlir_data.(accus)...];
            cond = Reactant.MLIR.IR.Region(),
            body = Reactant.MLIR.IR.Region(),
            result_0 = Reactant.MLIR.IR.Type[types_acf..., Reactant.Ops.mlir_type.(accus)...],
        )

        change_block_type!(first(Reactant.MLIR.IR.region(while_op, 1)), 2, return_type)
        Reactant.MLIR.API.mlirRegionTakeBody(
            Reactant.MLIR.IR.region(new_while_op, 1), Reactant.MLIR.IR.region(while_op, 1)
        )

        change_block_type!(first(Reactant.MLIR.IR.region(while_op, 2)), 2, return_type)
        Reactant.MLIR.API.mlirRegionTakeBody(
            Reactant.MLIR.IR.region(new_while_op, 2), Reactant.MLIR.IR.region(while_op, 2)
        )
        Reactant.MLIR.API.mlirOperationDestroy(while_op)
        while_op = new_while_op
    end

    results = []
    for (i, accu) in enumerate(accus[1:n_accu])
        r_i = deepcopy(accu)
        Reactant.TracedUtils.set_mlir_data!(r_i, Reactant.MLIR.IR.result(while_op, i + offset_acf))
        push!(results, r_i)
    end

    return length(results) == 1 ? only(results) : Tuple(results)
end

Reactant.@skip_rewrite_func jit_while_controlflow

"""
    jit_for_controlflow(acf::ACF, n_accu::Int, loop_cond::Hidden, loop_body::Hidden, args_...) -> Tuple

Trace the for loop controlflow.
"""
@noinline function jit_for_controlflow(
        acf::ACF,
        iterator,
        for_body::Hidden,
        iterator_index::Int,
        (n_accu, n_internal_accu)::Tuple{Int, Int},
        args_full...,
    )
    #only support UnitRange atm
    (start, stop, iterator_begin, iter_step) =
    if iterator isa Union{Base.OneTo, UnitRange, Reactant.TracedUnitRange, StepRange, TStepRange}
        start = first(iterator)
        stop = last(iterator)
        iter_step = iterator isa Union{StepRange, TStepRange} ? iterator.step : 1
        (start, stop, Reactant.Ops.constant(start), iter_step)
    else
        error("unsupported type $(typeof(iterator))")
    end

    start = first(iterator)
    stop = last(iterator)
    iterator_ = if is_traced(typeof(start))
        start
    else
        Reactant.TracedRNumber{typeof(start)}((), nothing)
    end
    accus = args_full[1:(n_accu + n_internal_accu)]

    julia_use_iter = iterator_index != 0
    args = args_full[(n_accu + n_internal_accu + 1):end]
    tmp_while_op = Reactant.MLIR.Dialects.stablehlo.while_(
        Reactant.MLIR.IR.Value[];
        cond = Reactant.MLIR.IR.Region(),
        body = Reactant.MLIR.IR.Region(),
        result_0 = Reactant.MLIR.IR.Type[Reactant.Ops.mlir_type.(accus)...],
    )

    mlir_loop_args = Reactant.MLIR.IR.Type[
        Reactant.Ops.mlir_type(iterator_), Reactant.Ops.mlir_type.(accus)...,
    ]
    cond = Reactant.MLIR.IR.Block(
        mlir_loop_args, [Reactant.MLIR.IR.Location() for _ in mlir_loop_args]
    )
    push!(Reactant.MLIR.IR.region(tmp_while_op, 1), cond)

    Reactant.MLIR.IR.activate(cond)
    Reactant.Ops.activate_constant_context!(cond)
    t1 = deepcopy(iterator_)
    Reactant.TracedUtils.set_mlir_data!(t1, Reactant.MLIR.IR.argument(cond, 1))
    r = iter_step > 0 ? t1 <= stop : t1 >= stop
    Reactant.Ops.return_(r)
    Reactant.Ops.deactivate_constant_context!(cond)
    Reactant.MLIR.IR.deactivate(cond)

    body = Reactant.MLIR.IR.Block(
        mlir_loop_args, [Reactant.MLIR.IR.Location() for _ in mlir_loop_args]
    )
    push!(Reactant.MLIR.IR.region(tmp_while_op, 2), body)

    for (i, arg) in enumerate(accus)
        arg_ = deepcopy(arg)
        Reactant.TracedUtils.set_mlir_data!(arg_, Reactant.MLIR.IR.argument(body, i + 1))
    end

    #TODO: add try finally
    Reactant.MLIR.IR.activate(body)
    Reactant.Ops.activate_constant_context!(body)
    iter_reactant = deepcopy(iterator_)
    Reactant.TracedUtils.set_mlir_data!(iter_reactant, Reactant.MLIR.IR.argument(body, 1))

    block_accus = []
    for j in eachindex(args)
        if args[j] isa Union{Reactant.TracedRNumber, Reactant.TracedRArray}
            for k in eachindex(accus)
                (isnothing(args[j]) || isnothing(accus[k])) && continue
                args[j].mlir_data == accus[k].mlir_data || continue
                tmp = Reactant.TracedUtils.set_mlir_data!(
                    deepcopy(args[j]), Reactant.MLIR.IR.argument(body, 1 + k)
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
        type = Reactant.MLIR.IR.type(am.mlir_data) #TODO: mlir_type
        Reactant.MLIR.IR.push_argument!(cond, type)
        new_value = Reactant.MLIR.IR.push_argument!(body, type)
        #@warn "changed $(Reactant.MLIR.IR.Value(old_value)) to $new_value"
        change_value!(Reactant.MLIR.IR.Value(old_value), new_value, body)
    end

    iter_next = iter_step > 0 ? iter_reactant + iter_step : iter_reactant - abs(iter_step)
    Reactant.Ops.return_(iter_next, t..., args_muted...)

    Reactant.MLIR.IR.deactivate(body)
    Reactant.Ops.deactivate_constant_context!(body)

    while_op = Reactant.MLIR.Dialects.stablehlo.while_(
        Reactant.MLIR.IR.Value[
            Reactant.TracedUtils.get_mlir_data(iterator_begin),
            Reactant.TracedUtils.get_mlir_data.(accus)...,
            Reactant.MLIR.IR.Value.(pointer_before[muted_mask])...,
        ];
        cond = Reactant.MLIR.IR.Region(),
        body = Reactant.MLIR.IR.Region(),
        result_0 = Reactant.MLIR.IR.Type[
            Reactant.Ops.mlir_type(iterator_begin),
            Reactant.Ops.mlir_type.(accus)...,
            Reactant.Ops.mlir_type.(args_muted)...,
        ],
    )

    Reactant.MLIR.API.mlirRegionTakeBody(
        Reactant.MLIR.IR.region(while_op, 1), Reactant.MLIR.IR.region(tmp_while_op, 1)
    )
    Reactant.MLIR.API.mlirRegionTakeBody(
        Reactant.MLIR.IR.region(while_op, 2), Reactant.MLIR.IR.region(tmp_while_op, 2)
    )

    init_mlir_result_offset = max(1, julia_use_iter ? 1 : 0) #TODO: suspicions probably min
    n = init_mlir_result_offset + length(accus)
    for (i, muted) in enumerate(args_muted)
        Reactant.TracedUtils.set_mlir_data!(muted, Reactant.MLIR.IR.result(while_op, n + i))
    end

    loop_attributes!(while_op, current_env)

    Reactant.MLIR.API.mlirOperationDestroy(tmp_while_op)

    results = []
    for (i, accu) in enumerate(accus[1:n_accu])
        r_i = deepcopy(accu) #TODO: is this needed?
        Reactant.TracedUtils.set_mlir_data!(
            r_i, Reactant.MLIR.IR.result(while_op, i + init_mlir_result_offset)
        )
        push!(results, r_i)
    end

    return length(results) == 1 ? only(results) : Tuple(results)
end

Reactant.@skip_rewrite_func jit_for_controlflow

"""
    jit_if_controlflow(cond::Reactant.TracedRNumber{Bool}, true_b::Core.Compiler.IRCode, false_b::Core.Compiler.IRCode, args...) -> Type

During runtime, create an if MLIR operation from two branches `true_b` `false_b` Julia IRCode using the arguments `args`.
Return either a traced value or a tuple of traced values.

"""
@noinline function jit_if_controlflow(
        acfs::Tuple{ACF,ACF, IfKind}, cond::Union{Nothing, Reactant.TracedRNumber{Bool}}, r1, r2, args...
    )

    (tacf, facf, if_kind) = acfs
    synthetic_if = false
    if if_kind.k == Synthetic || if_kind.k == Top
        cond = acf_signal_return[]::Reactant.TracedRNumber{Bool}
        synthetic_if = true
    end

    tmp_if_op = Reactant.MLIR.Dialects.stablehlo.if_(
        cond.mlir_data;
        true_branch = Reactant.MLIR.IR.Region(),
        false_branch = Reactant.MLIR.IR.Region(),
        result_0 = [Reactant.MLIR.IR.Type(Nothing)],
    )

    begin
        #ACF handling
        true_acf_return = tacf.current == Return
        false_acf_return = facf.current == Return
        return_acf = true_acf_return || false_acf_return
        contain_acf = return_acf
        offset_acf = return_acf ? 2 : 0
    end

    b1 = Reactant.MLIR.IR.Block()
    push!(Reactant.MLIR.IR.region(tmp_if_op, 1), b1)
    Reactant.MLIR.IR.activate(b1)
    local_args_r1 = deepcopy.(args)
    before_r1 = get_mlir_pointer_or_nothing.(local_args_r1)
    tr1 = !isnothing(r1.value) ? execute_ir(r1.value, local_args_r1...) : ()
    tr1 = upgrade.(tr1)
    after_r1 = get_mlir_pointer_or_nothing.(local_args_r1)
    masked_muted_r1 = before_r1 .!== after_r1
    Reactant.MLIR.IR.deactivate(b1)
    b2 = Reactant.MLIR.IR.Block()
    push!(Reactant.MLIR.IR.region(tmp_if_op, 2), b2)

    Reactant.MLIR.IR.activate(b2)
    local_args_r2 = deepcopy.(args)
    before_r2 = get_mlir_pointer_or_nothing.(local_args_r2)
    tr2 = !isnothing(r2.value) ? execute_ir(r2.value, local_args_r2...) : ()
    tr2 = upgrade.(tr2)
    after_r2 = get_mlir_pointer_or_nothing.(local_args_r2)
    masked_muted_r2 = before_r2 .!== after_r2
    Reactant.MLIR.IR.deactivate(b2)

    returned_value_return = true_acf_return ? first(tr1) : false_acf_return ? first(tr2) : ()
    true_acf_return && (tr1 = (tr1[2:end]...,))
    false_acf_return && (tr2 = (tr2[2:end]...,))
    t1 = typeof.(tr1)
    t2 = typeof.(tr2)

    @assert t1 == t2 "each branch $t1 $t2 must have the same type"

    both_mut = collect((&).(masked_muted_r1, masked_muted_r2))
    masked_unique_muted_r1 = collect((&).(masked_muted_r1, (!).(both_mut)))
    masked_unique_muted_r2 = collect((&).(masked_muted_r2, (!).(both_mut)))

    tr1_muted = (
        local_args_r1[masked_unique_muted_r1]..., upgrade.(args[masked_unique_muted_r2])...,
    )
    tr2_muted = (
        upgrade.(args[masked_unique_muted_r1])..., local_args_r2[masked_unique_muted_r2]...,
    )

    arg1 = (tr1..., local_args_r1[both_mut]..., tr1_muted...)
    arg2 = (tr2..., local_args_r2[both_mut]..., tr2_muted...)

    acf_types = begin
        Reactant.MLIR.IR.activate(b1)
        #TODO: promotion here
        acf1 = if return_acf
                    (Reactant.Ops.constant(true_acf_return), if false_acf_return default_value(returned_value_return) else  returned_value_return end)
                else
                    ()
                end

        if if_kind.k == Synthetic
            arg1 = zero_.(arg2)
        elseif if_kind.k == Top
            arg1 = (acf_return[],)
        end

        Reactant.Ops.return_(acf1..., arg1...)
        Reactant.MLIR.IR.deactivate(b1)
        Reactant.MLIR.IR.type.(getfield.(acf1, :mlir_data))
    end

    if !isempty(arg2) || contain_acf
        Reactant.MLIR.IR.activate(b2)
        #TODO: promotion here
        acf2 = if return_acf
                    (Reactant.Ops.constant(false_acf_return), if true_acf_return default_value(returned_value_return) else returned_value_return end)
                else
                    ()
                end
        Reactant.Ops.return_(acf2..., arg2...)
        Reactant.MLIR.IR.deactivate(b2)
    end

    return_types = Reactant.MLIR.IR.type.(getfield.(tr2, :mlir_data))
    mut_types = Reactant.MLIR.IR.type.(getfield.(local_args_r1[both_mut], :mlir_data))
    mut_types2 = Reactant.MLIR.IR.type.(getfield.(tr2_muted, :mlir_data))

    if_op = Reactant.MLIR.Dialects.stablehlo.if_(
        cond.mlir_data;
        true_branch = Reactant.MLIR.IR.Region(),
        false_branch = Reactant.MLIR.IR.Region(),
        result_0 = Reactant.MLIR.IR.Type[acf_types..., return_types..., mut_types..., mut_types2...],
    )
    Reactant.MLIR.API.mlirRegionTakeBody(
        Reactant.MLIR.IR.region(if_op, 1), Reactant.MLIR.IR.region(tmp_if_op, 1)
    )
    Reactant.MLIR.API.mlirRegionTakeBody(
        Reactant.MLIR.IR.region(if_op, 2), Reactant.MLIR.IR.region(tmp_if_op, 2)
    )

    results = Vector(undef, length(t2))
    for (i, e) in enumerate(tr2)
        traced = deepcopy(e)
        traced.mlir_data = Reactant.MLIR.IR.result(if_op, i) #TODO: setmlirdata
        results[i] = traced
    end

    arg_offset = length(t1) + offset_acf
    for (i, index) in enumerate(findall((|).(masked_muted_r1, masked_muted_r2)))
        Reactant.TracedUtils.set_mlir_data!(
            args[index], Reactant.MLIR.IR.result(if_op, arg_offset + i)
        )
    end

    if contain_acf
        if return_acf
            acf_signal_return[] = Reactant.TracedRNumber{Bool}((), Reactant.MLIR.IR.result(if_op, 1))
            acf_return[] = value_to_tracedR(Reactant.MLIR.IR.result(if_op, 2))
        end
    end

    Reactant.MLIR.API.mlirOperationDestroy(tmp_if_op)

    return length(results) == 1 ? only(results) : Tuple(results)
end

Reactant.@skip_rewrite_func jit_if_controlflow
