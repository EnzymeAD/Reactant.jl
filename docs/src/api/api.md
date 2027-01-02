```@meta
CollapsedDocStrings = true
```

# Core Reactant API

## Compile API

```@docs
Reactant.@compile
Reactant.@jit
```

## ReactantCore API

```@docs
within_compile
```

```@docs
@trace
ReactantCore.@annotate
ReactantCore.annotate
Binomial
Periodic
ReactantCore.RNumber
ReactantCore.RealOrRReal
```

## Converting Data

```@docs
Reactant.to_rarray
Reactant.ConcreteRArrayAdaptor
```

## Reactant data types

```@docs
ConcreteRArray
ConcreteRNumber
Reactant.TracedEnum
Reactant.ConcreteEnum
```

## Inspect Generated HLO

```@docs
@code_hlo
@code_mhlo
@code_xla
Reactant.code_hlo
Reactant.code_mhlo
Reactant.code_xla
```

## Compile Options

```@docs
CompileOptions
RaiseOptions
Reactant.DefaultXLACompileOptions
```

### Numerical Rewriting Options

```@docs
PoseidonOptions
```

### Sharding Specific Options

```@docs
OptimizeCommunicationOptions
ShardyPropagationOptions
```

### Communications Specific Options (MPI, NCCL, ...)

```@docs
Reactant.CommOptions
```

## Tracing customization

```@docs
Reactant.@skip_rewrite_func
Reactant.@skip_rewrite_type
```

## Profile XLA

Reactant can hook into XLA's profiler to generate compilation and execution traces.
See the [profiling tutorial](@ref profiling) for more details.

```@docs
Reactant.Profiler.with_profiler
Reactant.Profiler.@time
Reactant.Profiler.@timed
Reactant.Profiler.@timed_compile
Reactant.Profiler.profile_compile_timings
Reactant.Profiler.CompileTimings
Reactant.Profiler.@profile
Reactant.Profiler.profiler_activity_start
Reactant.Profiler.profiler_activity_end
Reactant.Profiler.get_total_program_roofline
Reactant.Profiler.DEFAULT_PM_COUNTERS
```

### XProf APIs

```@docs
Reactant.Profiler.initialize_xprof_stubs
Reactant.Profiler.start_xprof_grpc_server
Reactant.Profiler.xspace_to_tools_data
```

## Devices

```@docs
Reactant.devices
Reactant.addressable_devices
```

## Differentiation Specific API

```@docs
EnzymeCore.ignore_derivatives
```

## Persistent Compilation Cache

```@docs
clear_compilation_cache!
```

## Internal utils

```@docs
ReactantCore.materialize_traced_array

Reactant.apply_type_with_promotion
```
