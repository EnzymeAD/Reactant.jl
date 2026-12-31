using Reactant, Test, Aqua, ExplicitImports, MethodAnalysis, MPI

const ReactantMPIExt = Base.get_extension(Reactant, :ReactantMPIExt)

function get_all_submodules(base_module::Module)
    mods = Module[]
    visit(base_module) do obj
        if isa(obj, Module)
            push!(mods, obj)
            return true     # descend into submodules
        end
        false   # but don't descend into anything else (MethodTables, etc.)
    end
    return mods
end

function issubmodule(mod::Module, parent::Module)
    while parentmodule(mod) !== mod
        if parentmodule(mod) === parent
            return true
        end
        mod = parentmodule(mod)
    end
    return false
end

@testset "Aqua" begin
    @testset "Ambiguities" begin
        Aqua.test_ambiguities(
            Reactant;
            exclude=[
                Base.unsafe_convert,
                Base.replace,
                # These are not really ambiguous, Test is just weird about them
                Base.rem,
                Base.mod,
                Base.mod1,
                # The below ones are a bit tricky to get rid off. maybe we overlap them
                Base.mapreducedim!,
                Base.:(==),
                Base.copyto!,
                Base.fill!,
            ],
        )
    end
    @testset "Undefined Exports" begin
        Aqua.test_undefined_exports(Reactant)
    end
    @testset "Unbound Args" begin
        methods_with_unbound_args = Aqua.detect_unbound_args_recursively(Reactant)
        num_unbound_args = 0
        allowed_methods_with_unbound_args = [
            only(
                methods(
                    Reactant.traced_type_inner,
                    (
                        Type{AbstractArray{<:Integer,TypeVar(:N)}},
                        Any,
                        Reactant.TraceMode,
                        Type,
                        Any,
                        Any,
                    ),
                ),
            ),
        ]
        for method in methods_with_unbound_args
            if !issubmodule(parentmodule(method), Reactant.Proto) &&
                method ∉ allowed_methods_with_unbound_args
                num_unbound_args += 1
                @warn "Method $(method) has unbound args"
            end
        end
        @test num_unbound_args == 0
    end
    @testset "Project Extras" begin
        Aqua.test_project_extras(Reactant)
    end
    @testset "Stale Deps" begin
        Aqua.test_stale_deps(Reactant)
    end
    @testset "Deps Compat" begin
        Aqua.test_deps_compat(Reactant)
    end
    @testset "Piracies" begin
        Aqua.test_piracies(
            Reactant;
            treat_as_own=(
                Reactant.ReactantCore.MissingTracedValue,
                Reactant.ReactantCore.RNumber,
                Reactant.ReactantCore.annotate,
                Reactant.ReactantCore.promote_to_traced,
                Reactant.ReactantCore.traced_call,
                Reactant.ReactantCore.traced_while,
            ),
        )
    end
    @testset "Undocumented Names" begin
        # TODO(#2253): Write more documentation!
        Aqua.test_undocumented_names(Reactant; broken=true)
    end
end

@testset "ExplicitImports" begin
    unanalyzable_modules = (
        Reactant.DotGeneralAlgorithmPreset,
        Reactant.MLIR.Dialects,
        get_all_submodules(Reactant.MLIR.Dialects)...,
        get_all_submodules(Reactant.Proto)...,
        Reactant.XLA.OpShardingType,
        Reactant.Accelerators.TPU.TPUVersion,
        Reactant.PrecisionConfig,
        Reactant.InterpolationType,
        ReactantMPIExt.Ops,
        Reactant.EnzymeActivity,
    )

    test_explicit_imports(
        Reactant;
        no_implicit_imports=(;
            allow_unanalyzable=unanalyzable_modules, ignore=(Reactant.Proto,)
        ),
        all_explicit_imports_are_public=false,
        all_explicit_imports_via_owners=true,
        no_stale_explicit_imports=(;
            allow_unanalyzable=unanalyzable_modules,
            ignore=(
                Reactant.Proto,
                Reactant.MLIR.IR,
                :p7zip,
                :ShardyPropagationOptions,
                :OneOf,
                Symbol("@profile"),
                Symbol("@time"),
                Symbol("@timed"),
                :code_hlo,
                :code_mhlo,
                :code_xla,
                :Periodic,
                :Binomial,
            ),
        ),
        all_qualified_accesses_via_owners=true,
        all_qualified_accesses_are_public=false,
        no_self_qualified_accesses=(;
            ignore=(
                :REACTANT_METHOD_TABLE,
                :__skip_rewrite_func_set,
                :__skip_rewrite_func_set_lock,
                :__skip_rewrite_type_constructor_list,
                :__skip_rewrite_type_constructor_list_lock,
            ),
        ),
    )
end

@testset "Compiler and Sharding Invalidations" begin
    code = raw"""
        using MethodAnalysis, Reactant

        function isvalid_mi(mi)
            isdefined(mi, :cache) || return false
            ci = mi.cache
            while ci.max_world != typemax(UInt)
                isdefined(ci, :next) || return false
                ci = ci.next
            end
            return true
        end

        function collect_live_mis(mods)
            s = Set{Core.MethodInstance}()
            for mi in MethodAnalysis.methodinstances()
                m = mi.def
                if m isa Method && m.module in mods && isvalid_mi(mi)
                    push!(s, mi)
                end
            end
            return s
        end

        mods = (
            Reactant.Compiler,
            Reactant.TracedUtils,
            Reactant.Ops,
            Reactant.Sharding,
            Reactant.XLA,
            Reactant.XLA.IFRT,
        )
        before = collect_live_mis(mods)

        # Simulate downstream array packages (e.g. StructArrays, FillArrays) defining
        # Broadcast.materialize!, IteratorSize, all, print_matrix_row, and Tuple show.
        struct FakeArray{T,N} <: AbstractArray{T,N} end
        Base.size(::FakeArray{T,N}) where {T,N} = ntuple(_ -> 0, N)
        Base.getindex(::FakeArray{T}, ::Int...) where {T} = zero(T)
        Base.IteratorSize(::Type{<:FakeArray{T,N}}) where {T,N} = Base.HasShape{N}()
        Base.Broadcast.materialize!(dest::FakeArray, bc::Base.Broadcast.Broadcasted) = dest
        Base.all(f::Function, ::FakeArray) = true
        Base.print_matrix_row(
            io::IO,
            ::FakeArray,
            A::Vector,
            i::Integer,
            cols::AbstractVector,
            sep::AbstractString,
            idxlast::Integer=last(axes(A, 2)),
        ) = nothing
        Base.show(io::IO, ::Tuple{FakeArray}) = print(io, "FakeArrayTuple")

        after = collect_live_mis(mods)
        invalidated = setdiff(before, after)
        if !isempty(invalidated)
            names = [
                string(mi.def.module, ".", mi.def.name, "::", mi.specTypes) for
                mi in invalidated
            ]
            error("Invalidated Reactant MIs:\n  " * join(names, "\n  "))
        end
    """
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    out = IOBuffer()
    err = IOBuffer()
    ok = success(pipeline(cmd; stdout=out, stderr=err))
    ok || println(stderr, "Child process failed:\n", String(take!(err)))
    @test ok
end
