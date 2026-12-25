# Known Limitations

Clover is a Python-syntax DSL for writing MLIR op verifiers. It compiles each
verifier both to C++ and to Z3 constraints for test-input generation. This page
lists what Clover does **not** support today, so you can plan around it. Each
entry says what happens if you hit it: usually a clear compile-time error, never
silently wrong code. Where a workaround exists, it's given.

For full semantics, see [LANGUAGE.md](LANGUAGE.md). For design background, see
[DESIGN.md](DESIGN.md).

## Control Flow

*   **No early `return`.** A `return` must be the final statement of its
    function. `return` inside a loop or an `if` is rejected at compile time.
    Workaround: restructure the code with conditionals, or move the logic into a
    helper whose final statement returns the result. See
    [LANGUAGE.md § Return Statements](LANGUAGE.md#return-statements-return).
*   **No `break` or `continue`.** These are rejected at compile time. See
    [LANGUAGE.md § `for` Loops](LANGUAGE.md#for-loops).
*   **No Python-style post-loop variables in runtime loops.** After a runtime
    (non-unrolled) `for` loop, the loop variable and variables first assigned
    inside the loop body aren't available; initialize a variable before the loop
    if its updated value is needed afterward. Compile-time-unrolled loops behave
    like Python. See
    [LANGUAGE.md § Runtime `for` Loops](LANGUAGE.md#runtime-for-loops-scffor).
*   **Limited `range` steps in runtime loops.** Runtime `for` loops support only
    non-zero, compile-time-constant steps. Zero or runtime steps are rejected.
    See
    [LANGUAGE.md § Runtime `for` Loops](LANGUAGE.md#runtime-for-loops-scffor).
*   **No tuple unpacking over runtime sequences.** `for a, b in seq` works when
    `seq` is a list or tuple *literal* (it's unrolled), but not when `seq` is a
    runtime list. See [LANGUAGE.md § `for` Loops](LANGUAGE.md#for-loops).

## Expressions and Sequences

*   **Exponentiation needs a constant, non-negative exponent.** `x ** k` is
    supported only when `k` is a compile-time constant and `k >= 0`. See
    [LANGUAGE.md § Exponentiation](LANGUAGE.md#exponentiation).
*   **No shift operators.** `<<` and `>>` are rejected. See
    [LANGUAGE.md § Bitwise Operators](LANGUAGE.md#bitwise-operators).
*   **Restricted indexing and slicing.** Negative *compile-time-constant*
    indices (`xs[-1]`) and negative slice bounds (`xs[:-3]`, `xs[i:j]`) are
    supported, but a negative *runtime* element index (`xs[i]` with `i < 0` at
    runtime) fails the `0 <= i < len(xs)` bounds check as a verification failure
    rather than indexing from the end, and non-unit slice steps (`xs[::k]`, `k
    != 1`) are rejected at compile time. See
    [LANGUAGE.md § List Indexing](LANGUAGE.md#list-indexing-sequenceindex-cloverget_element)
    and
    [LANGUAGE.md § List Slicing and Equality](LANGUAGE.md#list-slicing-and-equality).
*   **No list comprehensions.** List comprehensions (e.g. `[d + 1 for d in xs]`)
    are rejected at compile time. Single-clause, unfiltered generator
    expressions are supported inside `all(...)` and `any(...)`. See
    [LANGUAGE.md § Boolean Reductions](LANGUAGE.md#boolean-reductions-all-and-any).

## Functions, Helpers, and Classes

*   **Verifier classes may contain only constants.** A verifier class may
    contain a docstring, compile-time constants (referenced as `self.NAME`), and
    `verify(self)`. Any other statement, including extra methods, is rejected.
    See
    [LANGUAGE.md § Verifier Classes and Class-Level Constants](LANGUAGE.md#verifier-classes-and-class-level-constants).
*   **Generic type parameters for quantized types aren't supported.** While
    `complex[T]` is supported in both type annotations and value expressions,
    `quantized[si8, f32]` parameterization is not yet supported in value or type
    positions.

## Types and Attributes

*   **Built-in type hierarchy only (`tensor <: shaped`).** User-defined or
    dialect-defined `StructType` hierarchies and custom MLIR `TypeInterface`
    bindings aren't supported yet: only the built-in `shaped` / `tensor`
    hierarchy is recognized, and Z3 modeling currently supports single-level
    inheritance with no subtype-only fields. Non-tensor `shaped` values are
    modeled as opaque `mlir::ShapedType`s (rendered as `memref<...>` by
    `mlir_bridge`), so subtype-specific attributes of custom shaped types can't
    be inspected directly. See
    [DESIGN.md § Struct Type Hierarchy and Built-in `shaped` Supertype](DESIGN.md#9-struct-type-hierarchy-and-built-in-shaped-supertype).
*   **Quantized types aren't introspectable.** `clover.is_quantized_type(t)`
    recognizes any quantized type, but storage or expressed type, signedness,
    per-axis dimension, scale, and zero point can't be inspected yet, so checks
    that depend on those parameters can't be expressed precisely.
*   **Some dialect element types aren't representable.** Examples are
    TensorFlow's string and `quint8` types. Verifiers can't name them, so
    operands of those types are rejected.
*   **Some ODS attribute predicates aren't imported.** Integer attribute
    constraints such as `IntPositive` and `IntNonNegative`, as well as
    string-enum attribute predicates (`StringBasedAttr` / `StrEnumAttr`), are
    enforced automatically with upstream-identical diagnostics. Other custom
    attribute predicates from TableGen must be re-expressed by hand in
    `verify(self)`. See
    [LANGUAGE.md § Schema-Derived Integer Attribute Constraints](LANGUAGE.md#schema-derived-integer-attribute-constraints-confinedattr).
*   **Dynamic dimensions need explicit handling.** They're represented by the
    `int` sentinel `DYNAMIC_DIM` (`-(2**63)`) and must be checked explicitly
    (e.g. with `clover.is_dynamic_dim`, `clover.dims_compatible`, or
    `clover.has_static_shape`). Arithmetic on an unnarrowed dynamic dimension is
    not checked.

## Constant Operands

*   **Multidimensional constants are flattened.** `clover.constant_int(x)` reads
    splat constants, and `clover.constant_ints(x)` reads integer constants of
    any rank, returning a flattened 1-D `list[int]` in row-major order.
    Multidimensional constants (such as a `[rank, 2]` padding table) can be
    indexed via row-major index calculations (e.g. `pads[2 * i]` and
    `pads[2 * i + 1]`), but nested `list[list[int]]` indexing is not supported.
*   **Constant length vs. shape.** Some dialects let a constant op declare a
    dynamic or unranked result type. In that case, the length of
    `constant_ints(x)` isn't tied to `x`'s shape during test generation. See
    [LANGUAGE.md § Constant Operand Values](LANGUAGE.md#constant-operand-values-cloverconstant_int-cloverconstant_ints).

## Diagnostics

*   **Runtime f-string formatting gaps.** Runtime f-string fields don't support
    `!r` / `!a` conversions, format specs (width, fill, bases), or `float`
    interpolation. Compile-time f-string fields support everything Python does.
    See
    [LANGUAGE.md § Format Strings (f-strings) and Diagnostic Messages](LANGUAGE.md#format-strings-f-strings-and-diagnostic-messages).
*   **`emitError` vs. `emitOpError`.** All Clover assertion failures are
    reported with `emitOpError`, i.e. prefixed with `'<op>' op`. Upstream
    verifiers that use plain `emitError` produce messages without that prefix.

## Test-Input Generation (Z3)

*   **Runtime loops need explicit bounds.** Because Z3 unrolls each runtime
    `for` loop (including runtime `all(...)` and `any(...)` generator
    expressions) a fixed `K` times, every runtime loop requires a bound via
    `--z3_bound` (or `bounds=`). Clover infers which input key (such as
    `len(input.shape)` or `<attr>`) controls the loop when possible and falls
    back to a `<stem>:<line>` location key otherwise; `--list_required_bounds`
    (or the error on missing bounds) lists every required key. Z3 verification
    and sampling results hold only up to the configured bounds `K`. See
    [DESIGN.md § Evaluation-Time Input Bounds and Guarded Loop Unrolling](DESIGN.md#4-evaluation-time-input-bounds-and-guarded-loop-unrolling).
*   **Unbounded sequences can be slow.** If Z3 is slow or hits its resource
    limit on an op with sequence or tensor inputs, pass
    `--z3_bound='len(<seq>)=K'` (and `--z3_bound='len(<list>.shape)=R'` for
    `list[value[tensor]]` inputs) to bound their lengths. Under the hood, Clover
    instantiates per-element domain constraints finitely whenever a sequence's
    length is bounded (via `--z3_bound`, a loop over the sequence, or an
    asserted linear length equality, whether at the top level or under a path
    condition), and falls back to a `ForAll` quantifier only on paths where the
    length is unconstrained. Tests enforce both a deterministic solver `rlimit`
    and a timeout so slow queries fail reproducibly instead of hanging.

## Tooling

*   **Out-of-graph dependents use checked-in snapshots.** Projects built with
    Bazel can generate verifiers directly at build time via
    `clover_verifier_library`. Consumers outside Clover's build graph can check
    in generated `.h`/`.cc` snapshots and guard them via `snapshot_hdr` and
    `snapshot_src` on `clover_verifier_library` (which generates
    `<name>_snapshot_test` and `<name>_update_snapshot` drift-check targets).
