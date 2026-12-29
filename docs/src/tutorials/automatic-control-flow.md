# [Automatic Control Flow](@id automatic-control-flow)

!!! warning "Experimental"
    `Reactant.AutoCF` is experimental and available on Julia 1.11 only. Its interface may
    change.

[Control flow](@ref control-flow) on traced values normally needs `@trace`: Julia's `if` and
`while` run once at trace time, on the values seen then. `Reactant.AutoCF.autocf` removes that
need. It traces a function by interpreting its lowered Julia code, so an `if` or a `while` on a
traced value becomes a `stablehlo.if` or a `stablehlo.while`, with no annotation.

```julia
using Reactant
using Reactant.AutoCF: autocf

function f(x, n)
    s = zero(eltype(x))
    i = 0
    while i < n            # `n` is traced: a `stablehlo.while`
        s += sum(x)
        x = x .* 2
        i += 1
    end
    return s > 10 ? s : -s # a traced condition: a `stablehlo.if`
end

x = Reactant.to_rarray(rand(Float32, 4))
n = ConcreteRNumber(3)
g = autocf(f)
c = @compile g(x, n)
c(x, n)
```

The compiled function is correct for every `n`, not only for the one seen at trace time.

## How it works

When Reactant traces `autocf(f)`, AutoCF interprets the lowered code of `f` and of the methods
it calls in the program's modules. It runs every statement as Reactant's tracing would.
- A branch on a traced condition traces both paths and joins them.
- A loop on one traces its body once, as `@trace` does.

Calls outside the program's modules are entered through Reactant's `call_with_reactant`, as
with plain tracing. Host values stay host values: only what depends on traced values is traced.

Control flow is emitted as MLIR `cf` blocks. Each finished region is lifted to `scf` and
lowered to `stablehlo.if` and `stablehlo.while`.

## Options

```julia
autocf(f; modules = Module[], warn = true, verbose = false, roll = 0, host_changes = :warn)
```

- `modules`: modules whose methods are interpreted, besides `Main` and the module of `f`.
  Methods of other modules are entered as compiled code.
- `roll = N`: a `for` loop over a host integer range of at least `N` trips is traced as one
  loop when its body allows it. Its counter then becomes a traced number, as with
  `@trace for`. With `0`, host loops are unrolled, as Julia runs them.
- `host_changes`: what happens when the body of a traced loop changes host state (object
  fields, globals). As with `@trace`, that state keeps its value after the one trace of the
  body.
  - `:warn` (the default) warns.
  - `:error` rejects such a loop.
  - A local variable is never host state: the loop carries its values.
- `verbose`: prints what is interpreted. `warn`: prints warnings.

After a trace, `g.stats[]` counts the traced `if`s and `while`s, the interpreted frames, the
compiled calls, and the rolled and unrolled loops.

## Semantics

Julia's result for the program is the reference. A function traced with `autocf` either:
- gives the result Julia gives;
- raises the error Julia raises, where Julia raises it; or
- is rejected at trace time with `AutoCF.Unsupported`, which names the reason.

What AutoCF cannot represent, it rejects rather than approximates. Common reasons:
- an exception leaving a path of traced control flow;
- a value whose type differs between the paths of a branch;
- host state that differs between paths and cannot become traced;
- storage whose sharing would differ between paths after a join;
- a `return` from a traced branch inside `try … finally`. Julia's lowering selects how the
  `finally` block continues by a flag, and the flag would depend on the branch;
- an error that reaches the `catch` or `finally` of a `try` (a `try` in which nothing fails runs
  normally);
- reading an array element or a field that is a traced number and was never assigned, or
  asking whether one is assigned (`isassigned`);
- atomic modifications, swaps and replacements (`@atomic x.n += 1`) in interpreted code;
- another package's code that stores a function of the program it was given.

### Limitations

These are outside what AutoCF checks:
- **Host state in traced loops** follows `@trace`: see `host_changes`.
- **Compiled code.** Comparisons, hashes and calls that other packages' code makes inside
  itself are Reactant's, as are Reactant's overlays of other packages' methods.
  - A function of the program given to such code goes through an adapter that calls back
    into the interpreter. That code may see the adapter rather than the function (its type,
    its methods).
  - The program meeting an adapter is rejected.
  - Whether an array element that was never set is assigned: such code is answered as the trace
    has it when it asks Julia's builtins directly. (`isassigned` is rejected.)
- **Methods for Base's containers.** AutoCF keeps the program's values in `Vector{Any}`s and
  `IdDict`s, and takes pairs apart, so it would run a program's own `push!`, `setindex!`, `get`
  or `Base.indexed_iterate` for its types there.
  - A program that defines such a method is rejected, with the method's file and line.
  - One defined by another package is not detected. If it has side effects, they may be
    counted while tracing.
- **Storage compiled code keeps.** AutoCF records the storage the program reaches. It does not
  follow storage another package keeps for itself (a buffer in a package's global).
  - After a traced branch or loop, what that package reads back from such storage is
    unspecified when the paths changed it differently.
  - A traced value it keeps from a finished branch or loop is no longer defined. Using it
    afterwards may fail to compile, or crash the process.

## API

```@docs
Reactant.AutoCF.autocf
Reactant.AutoCF.Unsupported
```

## Requirements

Julia 1.11. AutoCF reads Julia's lowered code and memory layouts, which change between Julia
versions. On other versions, `autocf` throws `AutoCF.Unsupported`. On 1.11, `AtomicMemory`
whose elements are 3, 5, 6, 7 or more than 8 bytes is rejected, because Julia 1.11's runtime
lays such memory out differently from compiled code.
