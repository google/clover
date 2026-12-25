# Clover Language Reference and User Guide

This document is the reference guide for the Clover Domain-Specific Language
(DSL). Clover is an MLIR constraint-definition language based on Python syntax,
compiled via `cloverc` into Clover IR, and lowered to multiple execution and
verification backends (such as EmitC/C++ for verifiers and Z3 for formal
constraint solving and fuzz input generation).

While Clover source closely mirrors Python syntax, Clover is a statically
analyzable subset of Python with stricter rules and backend-normalized
semantics:

*   **Assertions (`assert cond, "message"`)**: Every `assert` statement must
    have a boolean (`bool` / `i1`) test expression and an explicit failure
    message (either a string literal or an f-string interpolating runtime
    values), used as the diagnostic in `op.emitOpError(...)` in C++.
*   **Pure, declarative subset**: Arbitrary Python runtime features (such as
    `while` loops, classes other than `clover.Verifier` subclasses, exceptions,
    mutation of collection elements, and matrix multiplication `@`) are outside
    the DSL and rejected at compile time.

This guide details the exact operational semantics of Clover constructs,
operator by operator, highlighting guarantees and behavioral differences across
backends. New to Clover? Start with the [5-minute tutorial](TUTORIAL.md). See
also: [Known limitations](LIMITATIONS.md).

## Quick Syntax and Built-in Types

### Core Built-in Types

| Clover Type | Meaning / MLIR Mapping | Common Operations & Members |
| :--- | :--- | :--- |
| `int` | 64-bit signed integer (`si64`; narrow schema attrs widen on expression use) | `+`, `-`, `*`, `//`, `%`, `**` (const exp ≥ 0), `&`, `\|`, `^`, comparisons |
| `bool` | Boolean (`i1`) | `and`, `or`, `not`, `==`, `!=` |
| `float` | 64-bit float (`f64`) | `+`, `-`, `*`, `/`, `//`, `%`, comparisons |
| `str` | String literal or string-enum attribute (`!clover.string`) | `==`, `!=`, `in` (comptime list), f-string interpolation |
| `list[T]` | Homogeneous sequence (`!clover.list<T>`, e.g. `t.type.shape`, variadics) | `len(xs)`, `xs[i]`, `xs[a:b]`, `x in xs`, `for x in xs:`, `==` |
| `optional[T]` | Nullable value (`!clover.optional<T>`, e.g. `OptionalAttr`, `t.type.shape`) | `x is None`, `x is not None` (narrows `x` to `T` in guarded branch) |
| `value[T]` | SSA value (op operand or result, `!clover.value<T>`) | `.type` (`type_meta`), `value[tensor]` <: `value[shaped]`, `clover.constant_int(...)`, `clover.constant_ints(...)` |
| `shaped` | Any `mlir::ShapedType` (supertype of `tensor`, accessed via `.type` on `value[shaped]`) | `.shape` (`optional[list[int]]`), `.element_type` (`type_meta`) |
| `tensor` | `mlir::TensorType` (`tensor <: shaped`, accessed via `.type` on `value[tensor]`) | Inherits `.shape` and `.element_type` from `shaped` |
| `type_meta` | MLIR element/value type descriptor (`.type` on `value[T]`, `.element_type`) | `==`, `!=`, `in [...]`, `.shape`/`.element_type` (for `shaped`/`tensor`), `isinstance(t, int\|float\|bool\|str\|complex\|quantized\|shaped\|tensor)` |
| `complex[T]` | Parameterized `mlir::ComplexType` (e.g. `complex[f32]`, `complex[f64]`) | `elem_type == complex[f32]`, `isinstance(elem_type, complex)` |
| `quantized` | MLIR `quant::QuantizedType` category | `isinstance(elem_type, quantized)` / `clover.is_quantized_type(...)` |

### Built-in Element-Type Literals

*   **Integers:** `i1`, `i2`/`si2`/`ui2`, `i4`/`si4`/`ui4`, `i8`/`si8`/`ui8`,
    `i16`/`si16`/`ui16`, `i32`/`si32`/`ui32`, `i64`/`si64`/`ui64` (`index` is
    not a built-in literal; match it by exclusion, as in
    `examples/mlir_tensor/tensor_ops.clover`).
*   **Floats:** `f4E2M1FN`, `f6E2M3FN`, `f6E3M2FN`, `f8E3M4`, `f8E4M3`,
    `f8E4M3B11FNUZ`, `f8E4M3FN`, `f8E4M3FNUZ`, `f8E5M2`, `f8E5M2FNUZ`,
    `f8E8M0FNU`, `bf16`, `f16`, `f32`, `f64`.

### Statement & Expression Cheat Sheet

| Construct | Syntax | Notes |
| :--- | :--- | :--- |
| Verifier class | `class MyOp(clover.Verifier, dialect.MyOp):` | Contains docstring, optional class constants, and `def verify(self):` |
| Assertion | `assert cond, "message"` (or `f"...{x}..."`) | `cond` must be `bool`; message is required (`emitOpError`) |
| Helper function | `def helper(x: value[tensor]) -> bool:` | Single trailing `return`; no `*args`, `**kwargs`, or defaults |
| Conditional | `if c: ... elif c2: ... else: ...` / `a if c else b` | Conditions must be `bool`; narrows `is None` / `isinstance` |
| Loop & reductions | `for i in range(n):`, `for d in xs:`, `all(...)`, `any(...)` | No `break`/`continue`; runtime loops require Z3 bounds |
| Module import | `import clover`, `import broadcast`, `import my_helpers` | Top-level `import <mod>` only; see [Module Imports](#user-defined-module-imports) |
| Divergence pragma | `# clover: <kind>(<DOC> #<N>)` | Annotates intentional upstream differences on an `assert` |

### Built-in Standard Library Modules

*   **`import clover`** (`lib/stdlib.clover`): `DYNAMIC_DIM`, `is_ranked`,
    `has_static_shape`, `is_dynamic_dim`, `is_static_dim`, `dims_compatible`,
    `shapes_compatible`, `dim_at_least_if_static`, `dim_at_most_if_static`,
    `ranks_match_or_unranked`, `tensor_has_rank_or_is_unranked`,
    `is_valid_axis`, `canonicalize_axis`, `all_axes_valid`, `axes_unique`,
    `unique_valid_axes`, `is_permuted_shape`, `permuted_shapes_compatible`,
    `right_aligned_dim`, `num_static_elements`, `ceil_div`, `is_quantized_type`,
    `constant_int`, `constant_ints`, `shape_str`, `tensor_type_str`.
*   **`import broadcast`** (`lib/broadcast.clover`): `dim`, `dims_compatible`,
    `dims_statically_compatible`, `right_aligned_dim`, `shapes_compatible`,
    `shapes_output_compatible`, `shapes_statically_compatible`,
    `tensors_broadcastable`.

## Operators

### Binary Operations

Most Clover binary operators are represented in Clover IR by `clover.binop` and
are lowered by target backends to target-specific operations. `**` is the
exception: `cloverc` unrolls it in the frontend into operations both backends
already implement, so `clover.binop` has no `POW` kind. See
[Exponentiation](#exponentiation) below.

#### Floor Division (`//`, `FLOORDIV`)

Floor division in Clover adheres to **Python mathematical floor semantics**,
defined as mathematical floor, `floor(a / b)` (rounding down toward negative
infinity).

Because target backends implement division differently from Python, Clover
normalizes division behaviors to ensure consistent cross-backend semantics:

##### Discrepancies Across Backends

Plain integer division diverges across languages and solvers when operands have
differing signs or negative divisors:

*   **Python (`//`)**: Always floors toward negative infinity (-∞). For example,
    `-7 // 2` is `-4`, and `7 // -2` is `-4`.
*   **C / C++ (`/`)**: Truncates toward zero (preserves sign of quotient,
    truncating fractional part). Thus `-7 / 2` evaluates to `-3`, and `7 / -2`
    evaluates to `-3`.
*   **SMT-LIB / Z3 (`/` on `Int`)**: Implements Euclidean division, where the
    remainder `r` is defined to be strictly non-negative (`0 <= r < |b|`).
    Consequently, when the divisor is negative, the quotient rounds *up* toward
    positive infinity (+∞): `7 div -2` evaluates to `-3` (since `7 = (-3) *
    (-2) + 1`), and `-7 div -2` evaluates to `4` (since `-7 = 4 * (-2) + 1`).

##### Clover Backend Lowerings

To guarantee identical semantics across backends matching Python:

*   **C++ Emitter (`cpp_emitter_lib.py`)**:
    *   **Signed Integers**: Emits `llvm::divideFloorSigned(lhs, rhs)` (from
        `#include "llvm/Support/MathExtras.h"`). This provides true floor
        division and preserves safety assertions against division by zero and
        signed overflow (`INT_MIN / -1`).
    *   **Floating-point**: Emits `std::floor(lhs / rhs)` (via `emitc.DivOp`
        followed by `std::floor`), preserving floating-point types matching
        Python's float floor division semantics.
*   **Z3 Emitter (`z3_emitter_lib.py`)**:
    *   **`Int` Sort**: Adjusts the SMT-LIB Euclidean quotient when the divisor
        is negative and division is inexact: `z3.If(z3.And(rhs < 0, lhs % rhs !=
        0), quotient - 1, quotient)`.
    *   **`Real` Sort**: Applies `z3.ToInt(lhs / rhs)` (which floors real
        values) and casts back via `z3.ToReal(...)` to preserve real sorts.

##### Behavioral Matrix Across Sign Quadrants

| Dividend (`a`) | Divisor (`b`) | Python (`//`) | C++ (`/`) | SMT-LIB Euclidean (`div`) | Clover `//` (C++ & Z3) |
| :------------- | :------------ | :------------ | :-------- | :------------------------ | :--------------------- |
| `7`            | `2`           | `3`           | `3`       | `3`                       | `3`                    |
| `-7`           | `2`           | `-4`          | `-3` (trunc) | `-4`                   | `-4`                   |
| `7`            | `-2`          | `-4`          | `-3` (trunc) | `-3` (round up)        | `-4`                   |
| `-7`           | `-2`          | `3`           | `3`       | `4` (round up)            | `3`                    |
| `6`            | `-2`          | `-3`          | `-3`      | `-3`                      | `-3`                   |
| `-6`           | `-2`          | `3`           | `3`       | `3`                       | `3`                    |
| `-8`           | `2`           | `-4`          | `-4`      | `-4`                      | `-4`                   |

#### Modulo (`%`, `MOD`)

Modulo in Clover strictly adheres to **Python modulo semantics**, defined by the
division identity:

```text
a == (a // b) * b + (a % b)
```

or equivalently:

```text
a % b == a - b * (a // b)
```

In Python semantics, the remainder `a % b` is either zero or shares the **sign
of the divisor** `b`.

##### Discrepancies Across Backends

The modulo / remainder operator diverges across languages and solvers:

*   **Python (`%`)**: Takes the sign of the divisor `b`. For example, `7 % -2`
    is `-1`, and `-7 % 2` is `1`.
*   **C / C++ (`%`)**: Takes the sign of the dividend `a` (truncating division
    remainder). Thus `7 % -2` evaluates to `1`, and `-7 % 2` evaluates to `-1`.
*   **SMT-LIB / Z3 (`mod` on `Int`)**: Always strictly non-negative (`0 <= (a
    mod b) < |b|`), regardless of operand signs. Thus both `7 mod -2` and `-7
    mod -2` evaluate to `1`.
*   **Z3 `Real` Sort**: Has no native remainder operator at all.

##### Clover Backend Lowerings

To ensure mathematical consistency across all backends:

*   **C++ Emitter (`cpp_emitter_lib.py`)**: Emits the defining identity `a - b *
    (a // b)` on top of `_emit_floor_div`. Because it reuses the
    `llvm::divideFloorSigned` lowering for integers and `std::floor` for floats,
    the fundamental identity `a == (a // b) * b + (a % b)` holds by construction
    without duplicating sign analysis.
*   **Z3 Emitter (`z3_emitter_lib.py`)**:
    *   **`Int` Sort**: Adjusts the non-negative SMT-LIB remainder when the
        divisor is negative and the remainder is non-zero: `z3.If(z3.And(rhs <
        0, remainder != 0), remainder + rhs, remainder)`.
    *   **`Real` Sort**: Evaluates the defining identity `lhs - rhs *
        _floor_div(lhs, rhs)`.

##### Behavioral Matrix Across Sign Quadrants

| Dividend (`a`) | Divisor (`b`) | Python (`%`) | C++ (`%`) | SMT-LIB (`mod`) | Clover `%` (C++ & Z3) |
| :------------- | :------------ | :----------- | :-------- | :-------------- | :-------------------- |
| `7`            | `2`           | `1`          | `1`       | `1`             | `1`                   |
| `-7`           | `2`           | `1`          | `-1` (div sign) | `1`       | `1`                   |
| `7`            | `-2`          | `-1`         | `1` (div sign) | `1` (non-neg) | `-1`               |
| `-7`           | `-2`          | `-1`         | `-1`      | `1` (non-neg)   | `-1`                  |
| `6`            | `-2`          | `0`          | `0`       | `0`             | `0`                   |
| `-6`           | `-2`          | `0`          | `0`       | `0`             | `0`                   |
| `-8`           | `2`           | `0`          | `0`       | `0`             | `0`                   |

#### Exponentiation

`**` requires a **non-negative, compile-time-constant exponent**. The base does
not have to be constant: `a ** 3` is accepted for a runtime, symbolic `a`. Only
the exponent is restricted.

When both the base and the exponent are compile-time constants (e.g. `2 ** 31`
or `(-2) ** 3`), `cloverc` folds the expression at compile time into a constant
literal (`clover.literal`). For a runtime base with a constant exponent,
`cloverc` unrolls the operator in the frontend into a chain of
`clover.binop{MUL}`, by square-and-multiply, so the emitted chain is logarithmic
rather than linear in the exponent. `a ** 0` folds to the constant `1`.
`clover.binop` has no `POW` kind, so exponentiation never reaches a backend as a
primitive operation.

##### Why the Exponent Must Be Constant

Neither backend has a sound primitive for runtime integer exponentiation, and
their native power operations disagree with each other and with Python:

*   **C++ (`std::pow`)**: Operates on `double`; narrowing the result back to
    `int64_t` loses precision above $2^{53}$ and truncates `2 ** -1` to `0`.
*   **Z3 (`**`)**: Applying `**` to two `Int` terms produces a value of the
    *`Real`* sort, even when the IR declares the result `si64`. `2 ** -1` is
    then the real `0.5`, which makes every integer equality asserted over it
    unsatisfiable -- so the sampler silently emits *no* samples rather than
    reporting an error.

A silently empty sample set that looks like success is the failure mode this
restriction exists to prevent. Unrolling a constant exponent, by contrast, is
exact in both backends by construction, so an exponent outside that domain is
rejected outright rather than lowered to an unsound primitive. This mirrors the
frontend unrolling used for comptime `in` and for n-ary `and` / `or`.

A runtime exponent is rejected with:

```text
Exponentiation requires a compile-time constant exponent, because `**` is
unrolled into multiplications in the frontend; neither backend can lower a
runtime exponent soundly
```

##### Why Negative Exponents Are Rejected

Python's `**` changes the result *type* for a negative exponent: `2 ** -1` is
the float `0.5`. Clover types binary operations on `int` operands uniformly as
`si64` and cannot dynamically change the result type from `si64` to `f64` based
on exponent sign. Rather than quietly truncating it, `cloverc` rejects it with:

```text
Exponentiation with a negative exponent (-1) is not supported: Python returns a
float there (`2 ** -1 == 0.5`), which Clover has no way to represent
```

##### If You Need a Runtime Exponent

One shape of this is tractable, and it is the likely one: a **constant base with
a runtime exponent**, such as `2 ** k`. Because the result has to fit a declared
width, `k` is bounded by that type, so `2 ** k` reduces to a small lookup table
of constant powers selected on `k` -- a select chain over known values, not
nonlinear arithmetic. The genuinely hard case is a runtime base *and* a runtime
exponent, which is where both backends run out of exact answers.

None of this is a permanent refusal. It is a deliberate, revisitable decision,
taken because the available lowerings are silently wrong, not because the
feature is unwanted. If this restriction blocks a real use case, please come
talk to the Clover authors -- we would much rather hear what you are trying to
express and revisit the handling than have you work around it. The invitation is
a genuine one.

#### Bitwise Operators

Bitwise AND (`&`, `BITAND`), OR (`|`, `BITOR`), and XOR (`^`, `BITXOR`) are
supported on integer and boolean operands across both backends:

*   **C++ Emitter (`cpp_emitter_lib.py`)**: Lowers `clover.binop` with `BITAND`,
    `BITOR`, and `BITXOR` to `emitc.BitwiseAndOp`, `emitc.BitwiseOrOp`, and
    `emitc.BitwiseXorOp`.
*   **Z3 Emitter (`z3_emitter_lib.py`)**: For `bool` (`i1`) operands, lowers to
    `z3.And`, `z3.Or`, and `z3.Xor`. For integer operands, crosses into Z3's
    `BitVec` domain at the IR result type's declared width (`z3.Int2BV(x, w)`),
    applies the bitwise operation, and converts back to `z3.IntSort()` via
    `z3.BV2Int(res, is_signed=not result_type.is_unsigned)`.

Bitwise shift operators (`<<` and `>>`) remain **rejected by the frontend**
(`_UNSUPPORTED_BITWISE_OPS` in `cloverc_lib.py`), as negative or out-of-range
shift counts have undefined behavior in C++ and differing semantics across
backends.

### Sequence Operations

#### List Indexing (`sequence[index]`, `clover.get_element`)

Single-element list indexing (`xs[i]`, `t.type.shape[0]`, `t.type.shape[-1]`,
`t.type.shape[i]`) lowers to `clover.get_element`. Both compile-time-constant
and runtime integer indices are supported.

##### Compile-Time Index Normalization and Bounds Checking

When `index` evaluates to a compile-time constant integer (including constant
arithmetic or constant list accesses such as `DIMS[0]`):

*   **Known-length sequences** (local/global list literals and `range(N)`):
    Negative indices (`xs[-1]`) are normalized in `cloverc` to non-negative
    `si64` literals (`len(xs) + index`), and any index outside `[-len(xs),
    len(xs))` is rejected at compile time.
*   **Runtime-length sequences** (such as a tensor's `shape`): Non-negative
    constant indices lower directly, while negative constant indices lower to
    `sequence[len(sequence) + index]`.

##### Runtime Indices and Bounds Enforcement

When `index` is a runtime integer expression (`t.type.shape[i]`,
`t.type.shape[self.axis]`), it is passed to `clover.get_element`. Target
backends enforce `0 <= index < len(sequence)` so an out-of-range index is
treated as a verification failure rather than undefined behavior or an
unconstrained solver term:

*   **C++ Emitter (`cpp_emitter_lib.py`)**: In verifier functions and fallible
    helper functions, an out-of-range index returns a verification failure
    (`op.emitOpError("List index out of range")` or `mlir::failure()`) before
    indexing via `operator[]`.
*   **Z3 Emitter (`z3_emitter_lib.py`)**: Lowers element access to
    `sequence[index]` (`Z3_mk_seq_nth`) and adds the bounds constraint `0 <=
    index < Length(sequence)` to the solver (guarded by any active `scf.if` path
    conditions).

#### List Slicing and Equality

Contiguous list slicing (`xs[start:stop]`, `t.type.shape[:-3]`, `xs[1:]`,
`xs[:]`, with omitted `step` or `step == 1`) lowers to `clover.slice` with
Python slice semantics:

*   **Endpoint defaults**: An omitted `start` defaults to `0`. An omitted `stop`
    defaults to the static sequence length when known at compile time, or
    `len(sequence)` (`clover.call(@len)`) for runtime-length sequences.
*   **Negative and out-of-range bounds**: Unlike single-element indexing, Python
    slices never fail on out-of-bounds indices. Both backends normalize negative
    `start` and `stop` values by adding `len(sequence)` and clamp the resulting
    half-open interval `[s, e)` to `[0, len(sequence)]` with `e >= s`:
    *   **C++ Emitter (`cpp_emitter_lib.py`)**: Normalizes and clamps `start`
        and `stop` via `std::clamp` against `sequence.size()` and constructs a
        subvector `std::vector<T>(sequence.begin() + s, sequence.begin() + e)`.
    *   **Z3 Emitter (`z3_emitter_lib.py`)**: Normalizes and clamps `start` and
        `stop` via `z3.If` against `z3.Length(sequence)` and extracts the
        subsequence via `z3.Extract(sequence, s, e - s)`.
*   **Step restriction**: Non-unit slice steps (`xs[::2]`, `xs[::-1]`) are
    rejected at compile time because Z3's `seq` theory only provides contiguous
    subsequence extraction (`z3.Extract`).
*   **List equality (`==` / `!=`)**: Two lists with matching element types (same
    width and signedness; list elements are not implicitly widened) can be
    compared with `==` and `!=` (e.g. `self.output.type.shape[:-3] ==
    self.input.type.shape[:-3]`), lowering to `std::vector` equality in C++ and
    `SeqRef` equality in Z3. Ordering comparisons (`<`, `<=`, `>`, `>=`) on
    lists are rejected at compile time.

#### List Concatenation (`+`)

Two lists with matching element types concatenate with `+`, including list
literals of runtime values (e.g. `self.input.type.shape[:axis] + [self.size] +
self.input.type.shape[axis + 1:]`). Constant operands fold at compile time;
otherwise `cloverc` emits `clover.binop` `ADD` on the list type, which the C++
emitter lowers to a copy of the left operand plus `std::vector::insert` of the
right one, and the Z3 emitter to `z3.Concat`. Other arithmetic operators on
lists are rejected at compile time. List comprehensions (e.g. `[d + 1 for d in
xs]`) are not supported yet (see [LIMITATIONS.md](LIMITATIONS.md)).

#### Sequence Membership (`in` / `not in`, `clover.contains`)

The `in` and `not in` operators test whether an element occurs in a collection,
dispatching in `cloverc` based on whether the RHS sequence is a compile-time
(`comptime`) collection or a runtime-valued sequence:

*   **Compile-time (`comptime`) collections** (list, tuple, and set literals
    such as `x in [1, 2, 4]`, `x in (1, 2, 4)`, `x in {1, 2, 4}`, and symbols
    bound to a `clover.list`, such as
    `t.type.element_type in TRANSPOSE_TYPES`): Unrolled in `cloverc` into a
    chain of `clover.compare{EQ}` joined by `clover.binop{LOGICAL_OR}` (wrapped
    in `clover.unaryop{NOT}` for `not in`). This is required for heterogeneous
    or type-meta collections (`TRANSPOSE_TYPES`), where each comparison lowers
    to a distinct C++ type-checking predicate rather than a runtime container
    lookup.
*   **Runtime sequences** (such as a tensor's `t.type.shape` or a function
    `list` parameter, e.g. `DYNAMIC_DIM not in t.type.shape` in
    `has_static_shape(t)`): Lowered to `clover.contains` (wrapped in
    `clover.unaryop{NOT}` for `not in`). Preserving whole-sequence membership
    as a first-class IR operation allows each backend to emit its native
    primitive rather than synthesizing imperative loop control flow:
    *   **C++ Emitter (`cpp_emitter_lib.py`)**: Emits
        `llvm::is_contained(sequence, element)` (from `llvm/ADT/STLExtras.h`).
    *   **Z3 Emitter (`z3_emitter_lib.py`)**: Emits `z3.Contains(sequence,
        z3.Unit(element))`, leveraging Z3's built-in `seq` theory without
        introducing universal quantifiers.

## Type Conversions

### Integer Widening and Uniform 64-Bit Expression Evaluation (`clover.cast`)

To prevent intermediate 32-bit overflow (such as `block_size * block_size` on
`I32Attr` attributes) and ensure expression associativity regardless of operand
ordering, `cloverc` evaluates all scalar integer expressions at 64-bit signed
width (`si64`, Clover's default `int` type) while retaining the original
declared width in `clover.declare_struct` and `clover.get_instance_member`:

*   **Storage vs. expression representation**: Struct declarations
    (`clover.declare_struct`), member accesses (`clover.get_instance_member`),
    function signatures, and typed literals preserve the exact declared integer
    type (e.g., `i8`, `i16`, `i32`, `ui32`), retaining full type and bit-width
    information so any backend can still interpret or constrain values in their
    original format. Immediately at the value-creation boundary (such as after
    `clover.get_instance_member`, `clover.get_element`, function parameter
    entry, or typed assignment), integer values narrower than 64 bits (plus
    signless `i64`) are widened once to `si64` via `clover.cast`
    (`widen_integer_to_default`), so all downstream expressions operate
    uniformly on `si64` without needing per-operator integer unification.
*   **Narrower signed, unsigned, and signless integers** (`i8`..`i32`,
    `si8`..`si32`, `ui8`..`ui32`, and signless `i64`) widen losslessly to
    `si64`.
*   **`ui64` is rejected at compile time** when widening is triggered, because
    values above `INT64_MAX` cannot be represented in `si64` without wrapping.

### Schema-Derived Structural Types (`value[T]`, `shaped`, and `tensor`)

Clover wraps every MLIR SSA value (op operand or result) in `value[T]`
(`!clover.value<T>` in Clover IR), keeping SSA values distinct from attributes
and MLIR types (`type_meta`). Accessing `.type` on any `value[T]` yields its
MLIR type (`type_meta`); bare attribute access (`x.shape`, `x.element_type`) or
`isinstance(x, ...)` directly on an SSA value is rejected at compile time in
favor of explicit `.type` inspection (`x.type.shape`, `x.type.element_type`,
`isinstance(x.type, ...)`).

For MLIR shaped values, Clover provides a built-in two-level type hierarchy:
`shaped` (corresponding to `mlir::ShapedType`) is the supertype of `tensor`
(corresponding to `mlir::TensorType`), i.e. `tensor <: shaped`, and `value[T]`
is covariant over `shaped`/`tensor` (`value[tensor] <: value[shaped]`). Both
`shaped` and `tensor` expose `.shape` and `.element_type` on `.type`:

*   **`tensor` constraints**: Any TableGen record with `'TensorOf'`,
    `'RankedTensorOf'`, or `'UnrankedTensorOf'` in `!superclasses` (such as
    `AnyTensor`, `TensorOf<...>`, `RankedTensorOf<...>`, `TFL_Tensor`) or whose
    `cppClassName` / `cppType` is `::mlir::TensorType`,
    `::mlir::RankedTensorType`, or `::mlir::UnrankedTensorType` resolves to
    `value[tensor]` (`!clover.value<!clover.typeref<tensor>>` in
    `clover.declare_struct`).
*   **`shaped` constraints**: Currently `json_extractor` only extracts `tensor`
    constraints structurally; general `mlir::ShapedType` TableGen constraints
    (such as `AnyShaped` or records with `cppClassName` / `cppType` equal to
    `::mlir::ShapedType`) still fall back to
    `!clover.value<!clover.runtime_type>` (narrowable in verifiers via
    `isinstance(x.type, shaped)`, and passable to `value[Any]` helpers, which
    lower to `!clover.value<!clover.clover_type<ANY>>`). Direct schema-level
    extraction to `value[shaped]` is planned. Helper signatures and explicit
    annotations can use `value[shaped]` directly.
*   **Scalar and other typed SSA constraints**: Non-shaped typed SSA operands
    and results matching `I1`, integer or floating-point `BuildableType`
    constraints, or `clover.string` resolve to `value[T]` (for example
    `value[bool]`, `value[i32]`, `value[f32]`, `value[str]`). `Complex<...>` and
    `Quantized` SSA constraints currently fall back to
    `!clover.value<!clover.runtime_type>` (narrowable via
    `isinstance(x.type, ...)` or usable in explicit `value[...]` annotations).
*   **Subtyping, helpers, and narrowing**: Every `value[tensor]` is a
    `value[shaped]`, so a `value[tensor]` can be passed anywhere a
    `value[shaped]` is expected—including widened stdlib helpers
    `clover.is_ranked`, `clover.has_static_shape`,
    `clover.ranks_match_or_unranked`, and
    `clover.tensor_has_rank_or_is_unranked`. Conversely,
    `isinstance(x.type, shaped)` matches both tensors and non-tensor
    `mlir::ShapedType` values (such as `memref` or custom dialect shaped types),
    while `isinstance(x.type, tensor)` narrows a `value[shaped]` or `value[Any]`
    value specifically to `value[tensor]`.

For `value[shaped]`- or `value[tensor]`-typed op members:

*   **No manual `assert isinstance(self.x.type, tensor)` required**: Verifiers
    can access `self.x.type.shape` and `self.x.type.element_type` or pass
    `self.x` to `value[shaped]`-typed helpers directly.
*   **Fallback for union or unconstrained types**: Union type constraints (such
    as `AnyTypeOf<[TFL_TensorOf<...>, NoneType]>`, e.g., `TFL_TensorOfOrNone` on
    optional mask operands) and unconstrained operands (`AnyType`) resolve to
    `!clover.value<!clover.runtime_type>` (distinct from `value[Any]`, which
    lowers to `!clover.value<!clover.clover_type<ANY>>`) and require explicit
    `isinstance(self.x.type, tensor)` (or `shaped`, scalar types, etc.)
    narrowing before accessing shaped members.
*   **Variadic operands and results (`Variadic<...>`)**: A `Variadic<T>` operand
    or result resolves to `list[value[T]]` (e.g. `list[value[tensor]]` for
    `Variadic<AnyTensor>`, such as `tfl.concatenation`'s `$values`), so
    verifiers can use `len(self.values)`, `self.values[i]`, and `for v in
    self.values:`. In C++, the untyped range from `op.getODSOperands(i)`
    (`getODSResults(i)` for results) is copied into a `std::vector<mlir::Value>`
    (recorded as the member's `cpp_type`), and the prologue checks every
    element's `.getType()` against `T` (e.g., `mlir::TensorType` with
    `<member> must be tensors`). In Z3, the member is a sequence of wrapped
    values whose length needs a `len(<member>)` bound when iterated.
*   **Optional operands and results (`Optional<...>`)**: An `Optional<T>`
    operand or result resolves to `optional[value[T]]` (e.g.
    `optional[value[tensor]]` for `test.OptionalOp`'s `$mask`); narrow it with
    `is not None` before accessing `.type`. In C++, generated verifiers query
    presence via `!op.getODSOperands(i).empty()` (`!op.getODSResults(i).empty()`
    for results) rather than checking for a null `mlir::Value` from a typed
    getter. When present, the value is extracted via
    `*op.getODSOperands(i).begin()`, and the prologue checks `.getType()` only
    on present values. Unwrapping an `optional[value[tensor]]` counts as
    fallible for short-circuiting, so in `self.mask is None or
    self.mask.type.shape ...` the right-hand side is lowered under `scf.if` and
    never touches an absent value. In Z3, the member is an `Option` of the
    wrapped value sort, and both presence states are sampled.
*   **Tensor-only shaped containers**: `ShapedContainerType` constraints whose
    summary describes a tensor (`... tensor of ...`, such as
    `TEST_Relaxed1DTensorOf` or `SingleElementOrUnrankedTensorOf`) also resolve
    to `value[tensor]`, even though their `cppType` is the generic
    `::mlir::Type`.
*   **Default-valued attributes**: `DefaultValuedAttr<T, ...>` and
    `DefaultValuedOptionalAttr<T, ...>` resolve to `T` itself (not
    `optional[T]`): their ODS getters return the default when the attribute is
    absent, so the member is never `None` (in C++ or Z3).
*   **String attributes (`str`)**: `StrAttr`-like attributes (storage
    `::mlir::StringAttr`) resolve to `str`. Their ODS getters return
    `llvm::StringRef` (`std::optional<llvm::StringRef>` when optional), which
    the C++ emitter converts to `std::string` (`.str()`). String-based enum
    attributes (`StringBasedAttr` / `TFL_AnyStrAttrOf` / `StrEnumAttr`, e.g.,
    `TFL_AFAttr`, `TFL_FullyConnectedOptionsWeightFormatAttr`) carry allowed
    literal values in their Clover type (`string<'NONE', 'RELU', ...>`) and
    operation metadata (`allowed_values`). The verifier prologue enforces that
    the attribute matches one of the allowed strings with TableGen's upstream
    diagnostic, and the Z3 emitter constrains the symbolic string to the
    disjunction of allowed values.
*   **Integer elements attributes (`list[int]`)**: Integer `ElementsAttrBase`
    attributes (`I32ElementsAttr`, `TEST_PaddingAmountAttr`, ...) resolve to
    `list[iN]` for their declared element width, and the untyped `ElementsAttr`
    (e.g. `test.ElementsOp`'s `$sizes`) resolves to `list[i64]`. In C++, values
    are read as `llvm::APInt`s and sign- (zero- for unsigned element types)
    extended, so any integer element width is accepted; an attribute with
    non-integer (e.g. float) elements fails verification with
    `<member> must hold integers.`.
*   **Array attributes (`list[T]`)**: `ArrayAttr`s of integer attributes
    (`TypedArrayAttrBase` with a `::mlir::ArrayAttr` return type, e.g.
    `I64ArrayAttr` -> `list[i64]`, `I32ArrayAttr` -> `list[i32]`) and MLIR's
    built-in dense array attributes (`DenseBoolArrayAttr` -> `list[bool]`,
    `DenseI8ArrayAttr` through `DenseI64ArrayAttr` -> `list[i8]` through
    `list[i64]`, `DenseF32ArrayAttr` -> `list[f32]`, `DenseF64ArrayAttr` ->
    `list[f64]`) also resolve to lists. The verifier prologue mirrors their
    upstream storage constraints (every `ArrayAttr` element is an `IntegerAttr`
    of the declared width and signedness; dense arrays are the declared
    `Dense*ArrayAttr`). Typed arrays with a custom return type (e.g.
    `I64SmallVectorArrayAttr`), non-built-in dense arrays, and other
    `ArrayAttr`s remain opaque `!clover.attribute<...>`.
*   **Backend enforcement**:
    *   **C++ Emitter (`cpp_emitter_lib.py` / `prologue.py`)**: Because
        generated C++ verifiers may be invoked on unverified IR before
        TableGen's `verifyInvariants` runs, the verifier function prologue first
        emits operand and result count guards (matching upstream MLIR arity
        diagnostics), verifies segment size attributes (`operandSegmentSizes` /
        `resultSegmentSizes`) for segmented ops, checks attribute presence
        (`requires attribute '<name>'`) and storage/value-type constraints
        (`attribute '<name>' failed to satisfy constraint: <summary>`) via
        `op->getInherentAttr("<name>")` before any TableGen-generated attribute
        getter can execute `llvm::cast`, and checks group sizes for optional and
        required segmented members (guarding against empty iterator
        dereferences). It then emits runtime `.getType()` guards
        (`_emit_member_type_guard` / `_value_type_guard_spec`) for every
        concrete `value[T]` operand and result—including `value[tensor]`
        (`llvm::isa<mlir::TensorType>`), `value[shaped]`
        (`llvm::isa<mlir::ShapedType>`), booleans (`i1`), fixed integers
        (signedness and bitwidth), standard and extended floats, `complex[T]`,
        `quantized` (`mlir::quant::QuantizedType`), and `str`
        (`mlir::clover::StringType`), plus wildcard integer, float, and complex
        types when supplied via in-Python `StructMetadata` (across MLIR
        serialization, `ValueType.to_mlir_type()` erases wildcard scalar and
        complex inner types to `!clover.value<!clover.clover_type<ANY>>`, so
        those wildcard guards do not run on serialized IR). Guards apply across
        required, optional (with `.empty()` checks), and variadic members before
        any `llvm::cast<mlir::ShapedType>` can execute. Verifiers read operands
        and results via untyped `getODSOperands(i)` / `getODSResults(i)` rather
        than TableGen-generated typed getters (`get<Member>()`), which execute
        unchecked `llvm::cast<TypedValue<T>>` and abort on unverified IR with
        mismatched types.
    *   **Z3 Emitter (`z3_emitter_lib.py`)**: Declares `value[shaped]` /
        `value[tensor]` op struct fields with `__clover_value_shaped` /
        `__clover_value_tensor` wrapper sorts (retaining the runtime
        `__clover_subtag` field on `shaped` to distinguish `tensor` from
        non-tensor shaped values), scalar `value[T]` fields with
        `__clover_value` constrained to `T`, and `value[runtime_type]` with
        `__clover_value_runtime_type` (or `__clover_value` when no shaped
        structs are declared). Enforces MLIR's `ShapedType` extent invariants
        (`dim >= 0 || dim == kDynamic`) in `domain.domain_constraints`. See
        [DESIGN.md § Struct Type Hierarchy and Built-in `shaped` Supertype](DESIGN.md#9-struct-type-hierarchy-and-built-in-shaped-supertype).

### Schema-Derived Integer Attribute Constraints (`ConfinedAttr`)

When an integer op attribute (or optional / default-valued integer attribute) is
wrapped in TableGen `ConfinedAttr` with `IntNonNegative` or `IntPositive`,
`json_extractor.py` records the confinement on `StructType.member_constraints`
(`'IntNonNegative'` or `'IntPositive'`) and the TableGen constraint summary on
`StructType.member_constraint_summaries`. `cloverc` automatically synthesizes a
prologue `clover.assert_` at the entry of `verify(self)` matching MLIR's
verbatim ODS diagnostic:

*   **Required integer attribute**: `assert self.<member> >= 0, "attribute
    '<member>' failed to satisfy constraint: <summary>"` (for `IntNonNegative`)
    or `assert self.<member> > 0, "attribute '<member>' failed to satisfy
    constraint: <summary>"` (for `IntPositive`).
*   **Optional integer attribute**: `assert self.<member> is None or
    self.<member> >= 0, "attribute '<member>' failed to satisfy constraint:
    <summary>"` (or `> 0`), keeping the attribute typed as `optional[int]` after
    the prologue check.
*   **Parameterized or composite C++ constraints**: TableGen constraints whose
    predicates only appear inside raw C++ `CPred` strings (such as
    `IntMinValue<n>`, `IntMaxValue<n>`, `IntPositivePowerOf2`, or `AllAttrOf`)
    still require explicit assertions in `.clover`.

### Complex and Parameterized Types (`complex`, `complex[T]`)

Clover supports complex types in both type annotations and value expressions:

*   **Type annotations**: Functions and verifiers can annotate arguments and
    return types with `complex` or concrete parameterized `complex[T]` (such as
    `complex[f32]`, `complex[f64]`):

    ```python
    def is_complex_f32_tensor(t: value[tensor]) -> bool:
      return t.type.element_type == complex[f32]
    ```
*   **Value expressions**: Parameterized type expressions like `complex[f32]`
    can appear in lists (e.g. `ALLOWED_TYPES = [f32, complex[f32]]`), type
    equality comparisons (`t.type.element_type == complex[f32]`), `isinstance`
    checks (`isinstance(t.type.element_type, complex)` or
    `isinstance(t.type.element_type, complex[f32])`), and compile-time formatted
    f-strings (`f"{complex[f32]}"`).
*   **Element type validation**: The element type parameter `T` must resolve to
    a concrete floating-point format (e.g. `f16`, `f32`, `f64`) or concrete
    integer type (e.g. `i32`, `si64`).

### Optional Values, Tensor Shapes, and Flow-Sensitive Type Narrowing

Optional attributes and properties—including a tensor's shape (`t.type.shape:
optional[list[int]]`, which is `None` for an unranked tensor and `list[int]` for
a ranked tensor)—have type `optional[T]` (`!clover.optional<T>` in Clover IR).

*   **Flow-sensitive type narrowing**: Following Python's type-narrowing model,
    comparing an `optional[T]` variable, struct attribute, `.type.shape`, or
    `getattr` expression (`x`, `obj.attr`, `t.type.shape`, or `getattr(obj,
    <comptime str>)`) against `None` with `is not None` / `!= None` (or `is
    None` / `== None`) or calling `isinstance(x.type, ...)` records `(when_true,
    when_false)` type narrowings:
    *   `assert cond`: Applies `when_true` narrowings to the remainder of the
        current scope.
    *   `if cond:` / `else:` and ternary `a if cond else b`: Applies `when_true`
        to the `then` branch and `when_false` to the `else` branch.
    *   `a and b` / `a or b` / `not a`: Propagates `when_true` across `and`
        operands (`t.type.shape is not None and DYNAMIC_DIM not in
        t.type.shape`), `when_false` across `or` operands (`t.type.shape is None
        or len(t.type.shape) >= 3`), and swaps `(when_true, when_false)` under
        `not`.
        *   **Boolean operand requirement**: Unlike Python, Clover has no
            implicit truthiness coercion on integers, sequences, or optional
            values; every operand of `and` and `or` must have type `bool`
            (`i1`), and non-boolean operands are rejected at compile time with
            `Boolean operator requires bool operands, but got ...`.
        *   **Short-circuiting of fallible operands in `and`/`or`**:
            Non-fallible operands lower to a flat `clover.binop` chain, while
            any subsequent operand containing a fallible op (such as
            `clover.get_element`, optional unwraps, division/modulo, narrowing
            casts, or most function calls, e.g. `t.type.shape is None or
            len(t.type.shape) == 0 or t.type.shape[0] == 3` or `len(xs) > 0 and
            xs[0] == 5`) is lowered to `scf.if` so both the C++ emitter and the
            Z3 emitter guard evaluation and short-circuit safely.
    *   **Boolean helper functions**: When a `bool`-returning function (such as
        `clover.is_ranked(t)`, `clover.has_static_shape(t)`, or a local helper
        `valid_operand(t)`) narrows one of its parameters along its `True`
        return path, `cloverc` records that narrowing on the `FunctionType` and
        applies it to the caller's argument whenever a call to that helper is
        asserted or branched on.
*   **Backend lowerings for `t.type.shape` and `optional[T]`**:
    *   **C++ Emitter (`cpp_emitter_lib.py`)**: Accessing `t.type.shape` as
        `!clover.optional<!clover.list<si64>>` emits `shaped.hasRank() ?
        std::optional<std::vector<int64_t>>(shaped.getShape().vec()) :
        std::nullopt`; accessing a narrowed `t.type.shape` as
        `!clover.list<si64>` emits `shaped.hasRank() ? shaped.getShape().vec() :
        std::vector<int64_t>()` so `getShape()` is never called on an unranked
        `mlir::ShapedType` even before short-circuiting. Narrowed optional
        struct attributes and local variables unwrap via `opt.has_value() ?
        *opt : T()`.
    *   **Z3 Emitter (`z3_emitter_lib.py`)**: Lowers `!clover.optional<T>` to a
        parametric `Option` datatype (`none` | `some(val)`), unwraps narrowed
        member and variable accesses via `opt_sort.val(...)`, and guards the
        `ShapedType` extent domain constraints (`dim >= 0 || dim == kDynamic`)
        with `z3.Implies(opt_sort.is_some(shape), ...)`.

## Functions and Closures

### Return Statements (`return`)

A `return` statement is only permitted as the **final statement** of its
enclosing function:

*   Functions with a non-`None` return annotation must end with a `return
    <expr>` statement returning a value of the declared type.
*   Functions with a `None` (or omitted) return annotation may either omit
    `return` or end with a bare `return`.
*   **Early `return` statements are rejected at compile time**: Any `return`
    inside a `for` loop (`"return" in a loop is not supported`), inside an `if`
    or `else` branch, or followed by another statement in the function body is
    rejected with `Early "return" is not supported; "return" must be the final
    statement of a function`. Use conditional expressions (`a if cond else b`),
    boolean combinations (`and` / `or`), or variable assignment across `if` /
    `else` branches followed by a single final `return`.

### Local / Nested Functions (`def`)

Functions may be defined locally inside another function or inside a
`Verifier`'s `verify(self)` method to factor out repeated validation patterns:

*   **Module-level hoisting (lambda lifting)**: `cloverc` hoists nested `def`
    declarations to top-level `func.func` operations in `module.body` with a
    scoped symbol name (`_clover_local_<enclosing_func>__<local_name>`), placed
    in topological dependency order immediately before the enclosing function.
*   **Automatic free-variable capture**: Any symbols from enclosing function
    scopes referenced inside the nested function (such as `self` or local
    variables, as well as variables captured transitively by other local
    functions it calls) are automatically prepended as implicit parameters on
    the hoisted `func.func` and passed at every call site (`clover.call`).
    Module- and builtin-scope symbols (`TRANSPOSE_TYPES`, `DYNAMIC_DIM`, helper
    functions) are referenced directly without capture.

### Module-Level and Class-Level Constants

Symbols defined at top-level module scope fall into two categories:

*   **Global symbols**: Type definitions (`si64`, `f32`, `tensor`), TableGen op
    classes (`tfl.StridedSliceOp`), and enum types (`Algorithm`, `Mode`) have
    metatype `TypeMetaType` and are materialized via `clover.get_global_symbol`
    when referenced in functions.
*   **Module-level values**: Values assigned at module scope (integers,
    booleans, floats, strings, or lists, such as `INT32_MIN = -(2**31)` or
    `MASK_BITS = 32`) **must be compile-time constants**. When referenced inside
    verifiers or helper functions, `cloverc` folds and emits them as literals
    (`clover.literal`). Referencing a module-level value that cannot be
    evaluated at compile time is rejected at compile time with:

    ```text
    Module-level value `<name>` must be a compile-time constant
    ```

#### Verifier Classes and Class-Level Constants

Each operation verifier is a class inheriting from `clover.Verifier` and the
target dialect op class (e.g. `class AddOp(clover.Verifier, tfl.AddOp):`). A
verifier class body may contain only:

1.  An optional leading docstring;
2.  Compile-time constant assignments (`NAME = <expr>` or `NAME: <Type> =
    <expr>`) accepting the same constant forms as module-level values (literals,
    folded constant arithmetic such as `-(2**31)`, and lists of types or
    literals such as `ALLOWED_TYPES = [f32, i32]`). Later class constants may
    reference earlier ones declared in the same class body (e.g. `BASE = 2`
    followed by `DERIVED = BASE * 4` or `DIMS = [BASE, DERIVED]`);
3.  Exactly one `def verify(self):` method.

Every class-constant assignment (including annotated `NAME: <Type> = <expr>`)
must have a compile-time constant initializer:

*   An uninitialized annotation (`NAME: <Type>`) is rejected with `Class
    constant '<name>' in verifier class '<Class>' must have an initializer`.
*   A non-constant initializer is rejected with `Class constant '<name>' in
    verifier class '<Class>' must be a compile-time constant`.
*   Annotated class constants enforce the same integer range checks and type
    compatibility rules as local annotated assignments.
*   Any other class-body statement (such as an extra method or an `if`
    statement) is rejected with `Unsupported statement in verifier class ...`.

Because Python class attributes are not in a method's lexical scope, class
constants must be referenced inside `verify(self)` (and inside nested local
functions capturing `self`) as **`self.NAME`** (e.g.
`self.input.type.element_type in self.ALLOWED_TYPES`); a bare `NAME` inside
`verify(self)` does not resolve to the class constant, matching Python's scoping
rules. Like module-level constants, class constants fold directly to literals
(or localized list/type elements) at each use site in both backends without
emitting `clover.get_instance_member` or `clover.get_global_symbol` for the
constant name. A class constant name that collides with a member of the target
op struct (an operand, result, or attribute name) is rejected at compile time so
it can never shadow `self.<member>`.

## Control Flow

### `for` Loops

Clover lowers `for` loops in two ways depending on whether the iterable is known
at compile time or is a runtime-valued sequence / `range(...)`. In both modes,
`break`, `continue`, and `return` statements inside a `for` loop body (including
nested `if` blocks) are rejected at compile time (`for ... else:` is supported
in both modes and unconditionally executes the `else` block after the loop
finishes).

#### Compile-Time Unrolling

When the iterable is a compile-time constant (`range(stop)` or `range(start,
stop[, step])` with constant integer arguments, list literals, tuple literals,
or string literals), `visit_For` in `cloverc_lib.py` unrolls the loop at compile
time. Loop targets support both simple variable names (`for i in range(4):`) and
recursive tuple/list destructuring (`for a, (b, c) in [(1, (2, 3))]:`). Each
iteration deep-copies and visits the loop body in the enclosing scope, so loop
variables and variables assigned inside the body remain visible after the loop
and loop-carried SSA state threads across iterations.

List and tuple literals are unrolled over their element expressions even when
those are runtime values, since their length is known statically: `for name, t
in [('input', self.input), ('output', self.output)]:` binds `t` to each tensor
in turn, destructuring nested tuple/list literals element by element. Unpacking
a runtime (non-literal) element into a tuple target is rejected with a clear
error.

Repeated assertions across operands or attributes can also be written concisely
by iterating over compile-time member names with `getattr(self, name)`:

```python
for name in ('depth', 'on_value', 'off_value'):
  assert is_scalar_or_unranked(getattr(self, name)), f'requires {name} to be a scalar'
```

`getattr(obj, <comptime str>)` lowers directly to attribute access (such as
`clover.get_instance_member` or class constants) and preserves flow-sensitive
type narrowing (such as `is not None` checks). The attribute name must be a
non-empty compile-time constant string.

#### Runtime `for` Loops (`scf.for`)

When the iterable is a runtime-valued sequence (`for d in t.type.shape:`,
`for d in t.type.shape[1:]:`) or a `range(stop)` / `range(start, stop)` /
`range(start, stop, step)` call with runtime integer endpoints and a non-zero
compile-time constant `step` (`for i in range(len(self.alpha.type.shape)):`,
`for i in range(n, 0, -1):`), `cloverc` emits a structured `scf.for` operation
over signless `i64` bounds `[lb, ub)` with step `step`:

*   **Induction variable and element extraction**: Before the loop, `cloverc`
    casts the `si64` lower bound, upper bound, and step to signless `i64` via
    `clover.cast`. Inside the loop body, the `i64` induction variable is cast
    back to `si64` via `clover.cast`. For a positive-step `range(...)` loop,
    that `si64` induction variable is bound directly to the target variable,
    whereas for a negative `step`, the loop runs over `[0, start - stop)` with
    step `-step` and binds `start - iv` (`clover.binop` with `SUB`) to the
    target variable. For a sequence loop (`for x in seq:`), the loop runs over
    `[0, len(seq))` with step `1` and binds `x` to `clover.get_element(seq, i)`
    at the top of the body.
*   **Loop-carried state (`iter_args`)**: Pre-existing local variables from the
    enclosing scope with runtime-carriable types that are reassigned inside the
    loop body (including inside nested `if` or `for` statements) are threaded
    through `scf.for`'s `iter_args` and `scf.yield`, so their updated values are
    visible after the loop (and equal their pre-loop values when the trip count
    is zero). Reassigning a pre-existing variable to an incompatible type or
    reassigning a non-carriable outer local symbol (such as a compile-time
    `range` object) inside a runtime loop is rejected at compile time.
*   **Target and body-local scoping (symbol poisoning)**: The loop target
    variable (`for x in seq:`) and any variables first assigned inside a runtime
    loop body are scoped to the loop body and **poisoned** in the enclosing
    scope upon loop exit (`ResolvedNode.poison_error`):
    *   Reading the loop target or an uninitialized body-local variable after
        the runtime loop is rejected at compile time with a dedicated diagnostic
        (even if the loop target or body-local variable shadowed a variable from
        an outer scope), unless it is reassigned after the loop. If a value
        should persist after the loop, initialize it before the loop so it is
        carried as an `iter_arg`.
*   **Restrictions**: In addition to `break`, `continue`, and `return`,
    tuple/list destructuring targets on runtime iterables and zero or runtime
    `range` steps on runtime `range(...)` loops are rejected at compile time.
    `for ... else:` is supported and unconditionally executes the `else` block
    after the loop finishes (since `break` is not permitted).
*   **Backend lowerings**:
    *   **C++ Emitter (`cpp_emitter_lib.py`)**: Lowers `scf.for` to `emitc.for`
        over `int64_t` (`for (int64_t i = lb; i < ub; i += step)`). Loop-carried
        `iter_args` are backed by mutable `emitc.variable` slots initialized
        before the loop and updated at `scf.yield`. Assertions inside the loop
        body emit early `return op.emitOpError(...)` / `return mlir::failure()`
        statements directly from the enclosing verifier function.
    *   **Z3 Emitter (`z3_emitter_lib.py`)**: Requires an explicit
        evaluation-time bound `K = bounds[key]` supplied via
        `Z3InputGenerator(..., bounds=...)` or `--z3_bound='<key>=<int>'`
        (discoverable via `z3_emitter_lib.list_required_bounds` or
        `--list_required_bounds`). Bound keys use Clover-expression syntax
        (`len(<operand>.shape)` for tensor ranks, `len(<attr>)` for
        sequence-valued attributes, or `<attr>` for scalar integer attributes,
        with an optional leading `self.` stripped during AST canonicalization)
        when bounding that single input by `K >= 0` is proven with Z3 to imply
        `trip_count <= K` and neither loop bound depends on an enclosing or
        earlier loop, or location keys for loops whose trip count is not implied
        by a single input bound. Root-file loops use `<stem>:<line>` (or
        `<stem>:0#<ordinal>` when source location metadata is absent), where
        `<stem>` is the root file's basename without `.clover`. Untraceable
        loops inside an imported helper module are keyed by
        `<module_name>:<line>` (using the canonical dotted module name recorded
        on the enclosing function's `clover.module` attribute, e.g.
        `tfl_helpers:12` or `pkg_a.helpers:12`, or `<module_name>:0#<ordinal>`
        without line metadata), preventing collisions when multiple modules
        share a basename. Any remaining location-key collisions across different
        source files or modules (for example, if the root file and an imported
        module share the same stem and line number) are rejected, while multiple
        untraceable loops on the same line of the same file share a single
        location key and bound. Input keys constrain only the input
        (`z3.Length(...) <= K` or `<attr> <= K`), while location keys assert
        `trip_count <= K`; in both cases, the Z3 emitter unrolls the loop body
        `K` times with iteration guard `k < trip_count`
        (`z3.Implies(k < trip_count, ...)` for assertions and
        `z3.If(k < trip_count, body(v_k), v_k)` for loop-carried `iter_args`).
        Because Z3 unrolling is bounded by `K`, Z3 verification and sample
        generation results hold **up to the configured bounds `K`**, whereas the
        C++ emitter's native loop is exact for all ranks and sequence lengths.

### Boolean Reductions (`all` and `any`)

`all(...)` and `any(...)` reduce a sequence or generator expression of boolean
(`bool` / `i1`) predicates to a single `bool` (`i1`):

*   **Compile-time iterables** (list, tuple, and set literals of booleans, or
    generator expressions over compile-time-constant `range(...)`, list, tuple,
    or string iterables): Unrolled at compile time via `unroll.reduce_booleans`
    into a chain of `clover.binop{LOGICAL_AND}` (`all`) or
    `clover.binop{LOGICAL_OR}` (`any`), folding empty iterables to `True` for
    `all` and `False` for `any`.
*   **Runtime generator expressions** (`all(d == 1 for d in t.type.shape)`,
    `any(d > 4 and not clover.is_dynamic_dim(d) for d in t.type.shape)`,
    `all(a.type.shape[i] == b.type.shape[i] for i in
    range(len(a.type.shape)))`): Single-clause, unfiltered generator expressions
    over a runtime sequence or runtime `range(...)` lower via
    `control_flow.emit_generator_reduction` into a structured `scf.for` loop
    with a loop-carried boolean `iter_arg` initialized to the vacuous result
    (`True` for `all`, `False` for `any`) and combined with each iteration's
    predicate
    via `clover.binop{LOGICAL_AND}` or `clover.binop{LOGICAL_OR}`. Non-boolean
    generator element expressions, post-expression reads of the generator target
    variable, and multi-clause (`for ... in ... for ... in ...`), filtered (`if
    ...`), or destructuring-target runtime generator expressions are rejected at
    compile time.
    *   **Short-circuiting of fallible predicates in runtime `all()` /
        `any()`**: When the generator element expression contains
        `clover.get_element` (such as `any(s[i] == 1 for i in range(n))`), each
        iteration guards evaluation of the predicate with `scf.if` on the
        running accumulator so once `all` is `False` or `any` is `True`,
        subsequent iterations do not evaluate out-of-bounds element accesses in
        either C++ or Z3.

### Format Strings (f-strings) and Diagnostic Messages

Clover supports Python f-strings (`ast.JoinedStr`) in assertion messages and
string expressions:

*   **Compile-time constant folding**: Interpolated expressions that are
    compile-time constants (e.g. literals, module constants, or compile-time
    unrolled loop variables) are formatted exactly as Python would, including
    conversions (`!s`, `!r`, `!a`) and format specs (`{x:03d}`, `{w:>{n}}`), by
    delegating to Python's own `format()` / `repr()` / `ascii()`. If every field
    is constant, `cloverc` folds the entire string into a single string literal
    (`clover.literal "..."`). Literal braces (`{{` / `}}`) work in every message
    form.
*   **Runtime interpolation (`clover.format`)**: When one or more interpolated
    expressions are runtime values (e.g. op attributes, dynamic tensor extents,
    or variables), `cloverc` lowers the f-string to `clover.format`, storing
    literal string pieces in `fmt_pieces` and passing runtime values as variadic
    operands.
*   **Supported runtime interpolation types**:
    *   `bool` (`True` / `False`, as in Python).
    *   `int` (all widths, including `si64`, `i32`, `i8`, `ui8`).
    *   `str`.
    *   `list[int]` (e.g. `t.type.shape` once narrowed), formatted like Python's
        `str(list)`: `[5, 1]` (dynamic extents print as their raw `kDynamic`
        value, as `ArrayRef<int64_t>` does in upstream diagnostics).
    *   MLIR types: element types (`t.type.element_type`) and an SSA value's
        full type (`t.type`, e.g. `tensor<4x1xf32>`). Streamed into an
        `emitOpError()` diagnostic, runtime `mlir::Type` operands print
        single-quoted like any `mlir::Type` (`'f32'`, `'tensor<4x1xf32>'`), so
        `f'result type {self.output.type} mismatches from the inferred shape
        {shape}'` reproduces upstream's `InferAndVerifyResultShapes` message
        exactly, whereas compile-time type constants (`{f32}`) and standalone
        `clover.format` strings (formatted via `llvm::raw_string_ostream`)
        format unquoted (`f32`). (`t.type` may also be compared; in Z3 it is an
        uninterpreted function of the wrapped value.)
*   **Runtime rejections** (source-located `ValueError`s; see
    [LIMITATIONS.md](LIMITATIONS.md)):
    *   Conversions other than the no-op `!s` (i.e. `!r`, `!a`).
    *   Format specifiers (`{x:02d}`).
    *   Unsupported types (e.g. `float`, non-`int` lists, or `value[T]` such as
        `value[tensor]`).
*   **Backend execution**:
    *   **C++ Emitter (`cpp_emitter_lib.py`)**: When an `assert` message is
        produced by `clover.format`, the C++ emitter lowers it into a streaming
        diagnostic chain: `return op.emitOpError() << "prefix " << arg0 << "
        middle " << arg1 << " suffix";`. 8-bit integers (`i8`, `si8`, `ui8`) are
        explicitly cast to `int64_t` or `uint64_t` so they format as decimal
        numbers rather than ASCII characters, and `bool`s print as `True` /
        `False`. Standalone uses of `clover.format` (any use other than as an
        `assert` message, anywhere in the module) use
        `llvm::raw_string_ostream`.
    *   **Z3 Emitter (`z3_emitter_lib.py`)**: Diagnostic messages carry no
        formal semantics (and `clover.format` is intended for diagnostics rather
        than string value constraints); `clover.format` evaluates its operands
        to ensure consistency in the solver context and produces a fresh
        unconstrained string (`z3.FreshConst(z3.StringSort())`), leaving solver
        satisfiability and input sampling unaffected.

### Constant Operand Values (`clover.constant_int`, `clover.constant_ints`)

Clover provides `clover.constant_int(x: value[tensor]) -> optional[int]` in the
standard library (`import clover`). It allows verifiers to inspect whether a
tensor operand is produced by a constant-like operation holding a splat integer
value:

*   **Signature and Semantics**:
    *   `clover.constant_int(x: value[tensor]) -> optional[int]`
    *   Returns the splat integer value (narrowed to `int` via `is not None`)
        when `x` is defined by a constant op holding a non-empty splat
        `DenseIntElementsAttr` whose element type is non-zero-bit
        (`getBitWidth() > 0`) and whose value fits in signed `int64_t`
        (unsigned `getActiveBits() <= 63`, zero-extended; signed/signless
        `getBitWidth() <= 64 || getSignificantBits() <= 64`, sign-extended).
    *   Returns `None` when `x` is not a constant (such as a block argument or
        dynamic op result), is not a splat, has a 0-element shape or 0-bit
        integer element type, or holds a value outside `[INT64_MIN, INT64_MAX]`.
*   **Backend execution**:
    *   **C++ Emitter (`builtins.py`)**: Emits pattern matching via
        `mlir::matchPattern(x, mlir::m_Constant(&attr)) && attr.isSplat()`,
        checks `attr.getType().tryGetNumElements()` is present and `> 0`
        (rejecting empty and overflowing-shape splats), and checks
        `splat.getBitWidth() > 0` plus the unsigned (`getActiveBits() <= 63`
        with `getZExtValue()`) or signed/signless (`getBitWidth() <= 64 ||
        getSignificantBits() <= 64` with `getSExtValue()`; `index` uses
        `getSExtValue()`) bounds into `std::optional<int64_t>`. Code is
        enclosed in an inner C++ block to prevent identifier collisions across
        multiple calls, and conditionally includes
        `llvm-project/mlir/include/mlir/IR/Matchers.h`.
    *   **Z3 Emitter (`z3_emitter_lib.py`)**: Creates a fresh unconstrained
        `optional[int]` variable per operand call site. Multiple calls on the
        same operand share the same variable, while distinct operands receive
        distinct variables. Both `is_some` and `is_none` cases are satisfiable
        and reachable during sampling.
*   **List variant (`clover.constant_ints(x: value[tensor]) ->
    optional[list[int]]`)**: Returns the elements of `x` in row-major order
    (narrowed to `list[int]` via `is not None`) when `x` is defined by a
    constant op holding a `DenseIntElementsAttr` of any rank (expanding splats
    across all elements) with an overflow-checked element count `<= 4096`
    (`tryGetNumElements()`), non-zero-bit integer elements (`getBitWidth() >
    0`), and all values fitting cleanly in signed `int64_t` (unsigned elements
    zero-extended with `getActiveBits() <= 63`; signed/signless elements
    sign-extended with `getBitWidth() <= 64 || getSignificantBits() <= 64`;
    `index` uses `getSExtValue()`). Returns `None` (`std::nullopt`) if the
    shape product overflows `int64_t`, the element count exceeds `4096`, or any
    element is 0-bit or outside `[INT64_MIN, INT64_MAX]`. Callers index
    multidimensional constants using row-major offsets (e.g. `pads[2 * i]` and
    `pads[2 * i + 1]` for a `[rank, 2]` padding table). In C++, it lowers to
    `matchPattern(x, m_Constant(&attr))` and copies
    `attr.getValues<llvm::APInt>()` into `std::optional<std::vector<int64_t>>`.
    In Z3, it creates a shared `optional[list[int]]` input per operand and ties
    `is_some(c) ⇒ Length(val(c)) == prod(x.shape)` (1 for rank-0 scalars) when
    `x` has a fully static shape for ranks up to the `len(x.shape)` bound
    (default 6; higher-rank static constants aren't length-tied). When `x` is
    unranked or has any dynamic dimension—which constant ops like
    `tfl.pseudo_const` permit—`Length(val(c))` is left unconstrained (iterating
    it in a runtime loop requires a location-keyed `--z3_bound`).

### Constructed Type and Shape Formatting (`clover.shape_str`, `clover.tensor_type_str`)

Clover provides built-ins to format constructed tensor types and shapes for
diagnostics (`import clover`):

*   **`clover.shape_str(shape: list[int]) -> str`**: Formats a shape list as an
    MLIR dimension string (e.g. `'2x?x4'`). Dynamic dimensions (`< 0`) format as
    `'?'`.
*   **`clover.tensor_type_str(shape: list[int], element_type: type_meta) -> str`**:
    Formats a `(shape, element_type)` pair as an MLIR ranked tensor type string
    (e.g. `'tensor<2x?xf32>'`). An empty 0-D shape `[]` formats as
    `'tensor<f32>'`.
*   **Backend execution**:
    *   **C++ Emitter (`cpp_emitter_lib.py`)**: Emits `llvm::raw_string_ostream`
        formatting the dimensions and element type directly, avoiding potential
        assertions in `mlir::RankedTensorType::get` on negative sentinel
        dimensions.
    *   **Z3 Emitter (`z3_emitter_lib.py`)**: Evaluates operands and returns a
        fresh unconstrained string (`z3.FreshConst(z3.StringSort())`).

### Standard Library Dialect-Neutral Helpers

In addition to compiler built-ins, Clover provides pure-Clover shape, axis,
broadcast, and type verification helpers implemented directly in the standard
library:

*   `import clover`
    ([`lib/stdlib.clover`](../lib/stdlib.clover)):
    Core shape, axis, dimension, permutation, and type helpers (such as
    `all_axes_valid`, `dims_compatible`, `has_static_shape`, and
    `shapes_compatible`).
*   `import broadcast`
    ([`lib/broadcast.clover`](../lib/broadcast.clover)):
    Right-aligned tensor dimension and shape broadcasting helpers modeling
    MLIR's `OpTrait::util::getBroadcastedShape`,
    `OpTrait::util::staticallyKnownBroadcastable`, and
    `OpTrait::ResultsBroadcastableShape` (`dim`, `dims_compatible`,
    `dims_statically_compatible`, `right_aligned_dim`, `shapes_compatible`,
    `shapes_output_compatible`, `shapes_statically_compatible`, and
    `tensors_broadcastable`).

These helpers lower to Clover IR function calls, producing shared C++ helper
functions in the anonymous namespace and unrolled Z3 constraints. Refer to
[`lib/stdlib.clover`](../lib/stdlib.clover)
and
[`lib/broadcast.clover`](../lib/broadcast.clover)
as the canonical references for the full set of helpers and their docstrings.

### User-Defined Module Imports

In addition to standard library modules, verifier suites can define and share
reusable `.clover` helper modules using `clover_library` and import them with
standard `import <module>` statements.

#### Build Rules (`clover_library` and `deps`)

*   **`clover_library(name, srcs, deps, import_prefix)`**: Defines a library of
    one or more `.clover` source modules that can be imported by other
    `clover_library` targets or compiled as dependencies of a
    `clover_verifier_library`.
*   **`deps = [...]` on `clover_verifier_library`**: Specifies `clover_library`
    dependencies whose modules are made available to the compiled `.clover`
    verifier source.

#### Module Resolution

Modules are resolved deterministically in the following order:

1.  **Built-in standard library modules**: `import clover` and
    `import broadcast` always resolve to the compiler's bundled standard library
    modules first. Built-in modules cannot be shadowed.
2.  **Explicit `--clover_module=name=path` mappings**: Modules mapped via
    `--clover_module` flags passed to `cloverc` by the build system or the user.
    *   **Default naming**: Module names come from package-relative paths (with
        the `.clover` extension stripped and `/` path separators replaced by
        `.`). For example, `foo/helpers.clover` in package `//a/b` is imported
        as `import foo.helpers`. `clover_library` validates at analysis time
        that every dotted segment is a valid identifier.
    *   **What the prefix does**: With `import_prefix = "tflite"` on
        `clover_library`, the same file is imported as
        `import tflite.foo.helpers`.
    *   **When to use it**: When two packages each provide a same-named module
        (`//x:helpers.clover` and `//y:helpers.clover`) and one verifier depends
        on both. Give each library a distinct prefix (`import_prefix = "x"` /
        `"y"`) and import `x.helpers` / `y.helpers`. Without prefixes, the build
        reports an ambiguous import.
3.  **The root file's directory (like `sys.path[0]`)**: Sibling modules in the
    directory of the root verifier file being compiled. For instance,
    `import a.b` resolves to `<dir of root verifier file>/a/b.clover`. This is
    computed once in `translate_verifier_module` from the root verifier file's
    real path and placed first in `search_paths`, ensuring module resolution is
    independent of import order and consistent with the name-keyed module cache.
    Multi-directory helper libraries use `--clover_path` or `CLOVERPATH`.
4.  **`--clover_path=<dir>` search paths**: Repeatable directory paths searched
    in flag order.
5.  **`CLOVERPATH` environment variable**: Directories separated by
    `os.pathsep`, searched in order after `--clover_path`. Empty entries are
    ignored.
6.  **Not found error**: If the module cannot be found in any of the above
    locations, `cloverc` raises a compile error listing every candidate location
    searched in order.

**Precedence within search directories**: When a module is present in multiple
`--clover_path` directories or `CLOVERPATH` entries, the first match wins, and
the shadowed file is logged at verbose level 1 (`vlog(1)`).

#### Compiler Search Flags and Hermetic Builds

*   **`--clover_path=<dir>`**: Adds a directory to the module search path. Can
    be repeated multiple times; directories are searched in the order specified.
*   **`--clover_ignore_environment`**: When set (default `false`), ignores the
    `CLOVERPATH` environment variable entirely.
*   **`--clover_no_implicit_search`**: When set (default `false`), disables
    steps 3–5 (root file directory, `--clover_path`, and `CLOVERPATH`),
    restricting non-built-in resolution strictly to explicit `--clover_module`
    mappings.
*   **Hermetic Bazel builds**: `_clover_verifier_gen` passes both
    `--clover_ignore_environment` and `--clover_no_implicit_search` alongside
    explicit `--clover_module` mappings for all declared `clover_library`
    dependencies. This ensures that Bazel builds cannot be influenced by the
    ambient environment and never accidentally resolve undeclared local files.

#### Running `cloverc` by Hand

When invoking `cloverc` directly during development, implicit directory search
allows natural Python-style imports without verbose mapping flags:

```bash
# Sibling helper modules (e.g. `import my_helpers` next to `my_ops.clover`)
# are resolved automatically from the root verifier file's directory:
bazel-bin/clover/cloverc/cloverc \
    --input path/to/my_ops.clover \
    --json_schema path/to/my_dialect.td.json \
    --dialect_prefix my_dialect

# Additional shared directories can be supplied via --clover_path or CLOVERPATH:
bazel-bin/clover/cloverc/cloverc \
    --input my_ops.clover \
    --json_schema my_dialect.td.json \
    --clover_path path/to/shared/helpers
```

#### Allowed Contents and Language Restrictions

To maintain strict modularity, utility libraries are structurally separated from
verifier definitions:

*   **Allowed**: A leading module docstring, top-level helper functions (`def`),
    compile-time constant assignments (`Assign` / `AnnAssign`, including scalars
    and statically evaluated lists such as element-type or integer lists), and
    top-level `import` statements.
*   **Rejected**: Class definitions (any `class` statement / `ast.ClassDef` is
    disallowed in imported modules, as well as nested classes inside functions),
    other top-level statements (such as `assert`, `if`, `for`, or expression
    calls), non-top-level `import` statements (e.g. inside a function or class),
    `from ... import ...`, multi-module imports (`import a, b`), and import
    aliases (`import ... as ...`).

#### Namespaces and Helper Coexistence

All imported modules—including the built-in `clover` and `broadcast`
modules—lower their helper functions to `@"<module>::<fn>"` in MLIR and
`namespace <module> { ... }` inside the anonymous namespace in C++.

*   **Distinct Symbol Names**: Functions with the same name can coexist across
    different modules and the root file without collision (for instance, a root
    `def dims_compatible(...)` and `clover.dims_compatible(...)` remain
    completely distinct in both MLIR and C++).
*   **Fully-Qualified Calls**: In generated C++, all helper calls are emitted
    fully qualified from the root target namespace as
    `::<target_ns>::<module>::<fn>` (or `::<target_ns>::<fn>` for root helpers).
    This guarantees that inner module namespaces or helpers never shadow outer
    names.

#### Rebinding and Last-Binding-Wins Semantics

Redefining a function or rebinding an import or constant name within the same
module follows Python's last-binding-wins semantics:

*   **Compiler Warning**: Rebinding a symbol at module scope causes the compiler
    to log a warning.
*   **Function Shadowing and DCE**: When a function is redefined, earlier call
    sites bind to the final definition. In MLIR, earlier definitions are renamed
    to private `func_name.__shadowed_<N>` operations (preventing undefined
    behavior from dangling IR references) and are subsequently eliminated by
    `symbol-dce` during optimization.

#### Reserved Namespace Validation

Module names cannot use reserved C++ namespace names (`detail`, `llvm`, `mlir`,
`std`) in any dotted segment, nor match the first segment of the target C++
namespace in their root component. Attempting to define or import a module using
any of these reserved names is rejected with a compile-time error in both
`cloverc` and `clover_library`.

#### File Naming Conventions

*   `<dialect>_ops.clover` (or `<dialect>_<group>_ops.clover`): Reserved for
    verifier files containing `clover.Verifier` classes compiled directly by
    `clover_verifier_library`.
*   `<dialect>_helpers.clover` or `<dialect>_common.clover` (or domain-specific
    names like `broadcast.clover`): Reusable utility modules containing shared
    predicates, calculations, and constants packaged into `clover_library`
    targets.

## Generated Code

### Dialect Prefixes, C++ Namespaces, and Headers

Using upstream MLIR's `tensor` dialect as an example:

*   **Dialect prefix** (`cloverc --dialect_prefix`, usually auto-detected): This
    is the MLIR dialect name. It prefixes Clover symbol names, so the TableGen
    op `Tensor_ConcatOp` is written `tensor.ConcatOp` in `.clover` files.
*   **C++ namespace**: This comes from TableGen's `cppNamespace` (here,
    `::mlir::tensor`). It is never derived from the prefix, and no `mlir::` is
    added implicitly. So `tensor.ConcatOp` becomes `mlir::tensor::ConcatOp` in
    generated C++.
    *   `cpp_emitter --default_namespace` sets the namespace for symbols that
        have no dialect prefix and no declared `cpp_namespace`. It also sets the
        namespace that wraps the generated verifiers.
    *   `--target_namespace` overrides only the wrapping namespace.
*   **Headers** (`cpp_emitter --headers`, required, repeatable): These are the
    dialect's op headers (e.g., `mlir/Dialect/Tensor/IR/Tensor.h`). They are
    `#include`d by the generated `.cc` and `.h` files, because the verifiers
    name the dialect's op classes, attributes, and enums.

### Optimization Pipeline (`clover-opt`)

`clover_verifier_library` runs `cloverc`'s output through
`clover-opt --clover-cleanup` (a registered pass pipeline equivalent to
`--pass-pipeline='builtin.module(func.func(cse,clover-canonicalize),symbol-dce)'`)
before emitting C++. `clover-canonicalize` is MLIR's `canonicalize` without
`arith.select`'s canonicalization patterns, which assume signless integers (e.g.
they rewrite `select(%c, 1, 0)` into `arith.extui`, invalid for Clover's
`si64`). Value-only `scf.if`s (e.g. `n + (1 if c else 0)`, or conditional
assignments in runtime loops) still canonicalize into `arith.select`, which the
C++ emitter lowers to `c ? a : b` and the Z3 emitter to `z3.If`.

### Source Snippet Comments (`--emit_source_locations`)

`cloverc` attaches the source text of each statement to the locations of the ops
lowered from it, as `loc("<snippet>"(<file>:<line>:<col>))`. The snippet is the
statement's one-line, whitespace-collapsed source text with comments removed;
compound statements (`if`, `elif`, `for`, `def`, `class`) contribute only their
header (e.g. `if a > b:`). Only the compiled `.clover` file gets snippets: code
from imported modules, notably the built-in `lib/stdlib.clover` (`import
clover`), keeps plain file locations.

With `--emit_source_locations` (always set by `clover_verifier_library`), the
C++ emitter writes `// <snippet>` above the C++ lowered from each statement,
whenever the snippet changes. Comments are truncated with `...` to keep each
line within 80 columns. Because snippets carry no line numbers, editing a
`.clover` file only changes the comments of the statements actually edited, and
helpers from built-in modules get no comments at all. Literals (which
canonicalization hoists and merges) and the implicit `return` of a function get
no comment either.

### Assert Source Notes (`--emit_assert_notes`)

When `--emit_assert_notes` is passed to `cpp_emitter` (or
`emit_assert_notes = True` is set on `clover_verifier_library`), each failing
`assert` with a source file location attaches an MLIR diagnostic note to its
`emitOpError` via `InFlightDiagnostic::attachNote`:

*   The note's location is an `mlir::FileLineColLoc` carrying the source file
    basename, 1-based line number, and 0-based column offset.
*   When `cloverc` attached a statement snippet `NameLoc`, the snippet is
    streamed as the note text (assertions from imported modules without a
    snippet attach the `FileLineColLoc` note with an empty message).
*   Assertions without a valid file location fall back to standard `emitOpError`
    emission without a note.

## Directives and Divergence Annotations

Clover supports comment-based pragmas attached to `assert` statements to record
and classify intentional divergences between Clover verifiers and upstream MLIR
verifiers. These comments are parsed by `cloverc` and attached as attributes to
`clover.assert_` operations in Clover IR.

The pragmas are consumed by the generic differential test harness
(`testing/differential/`), which compares Clover verifiers against upstream
`mlir::verify`. A divergence kind tells the harness which disagreements to
expect, and every pragma must cite an entry in a findings document. See
[testing/differential/DESIGN.md](../testing/differential/DESIGN.md) for the
pipeline and an example of each kind.

### Comment Pragma Syntax

A divergence pragma is written either immediately preceding an `assert`
statement or as a trailing comment on the `assert` statement itself:

```python
# clover: <kind>(<DOC> #<N>)
assert cond, "diagnostic message"
```

where:

*   `<kind>` is the divergence classification from the table below.
*   `<DOC>` is the name of a findings document (e.g. `FINDINGS_TEST` or
    `FINDINGS_TFL`).
*   `<N>` is the finding section number in the corresponding document.

### Allowed Divergence Kinds

| Kind | Meaning | Differential Harness Expectation |
| :--- | :--- | :--- |
| `kernel-derived` | Constraint originates from downstream kernel execution requirements rather than upstream TableGen verifiers. | Clover rejects; upstream may accept or reject. |
| `stricter-than-upstream` | Clover intentionally enforces stricter validation than upstream MLIR verifiers (e.g. ranked tensor requirements). | Upstream verifier accepts while Clover rejects with matching diagnostic substring. |
| `runtime-constraint` | Constraint enforced at runtime that cannot be verified statically by upstream MLIR verifiers. | Rejected by either upstream static verifier or dialect runtime constraint validator, and rejected by Clover. |
| `truncated-diagnostic` | Clover diagnostic intentionally matches a prefix or canonical substring of upstream error text. | Upstream verifier and Clover both reject, with Clover diagnostic matching upstream substring. |
| `upstream-quirk` | Workaround for upstream verifier quirks or non-standard verification behaviors. | Upstream exhibits known non-standard behavior; differential harness allows documented divergence. |
| `upstream-crash` | Upstream MLIR verifier crashes on invalid inputs where Clover safely rejects with a diagnostic. | Harness skips invoking upstream verify and runtime constraints so the binary does not abort; checks only that Clover rejects with a diagnostic. |
| `sampler-unviolable` | Constraint is structurally unviolable under the input generator's schema or domain axioms, but required for runtime or C++ safety. | Skipped in differential corpus fault generation; verified structurally or via targeted unit tests. |

### Checking Markers Against Upstream

A `stricter-than-upstream` marker claims that upstream accepts what Clover
rejects. That claim is checked when the differential test runs, not when the
corpus is generated: the corpus genrule does not run upstream verifiers, but the
`*_diff_test` harness does. For each `stricter-than-upstream` site's
single-fault record, the harness requires upstream (and the dialect runtime) to
accept the input. If upstream rejects it, the record fails with
`contradictory_stricter_than_upstream_marker` and the test fails. A marker that
upstream contradicts is a bug, just like a violable site marked
`sampler-unviolable`.

The corpus generator also rejects, before sampling, two marker contradictions it
can see statically:

*   A `stricter-than-upstream` site whose message is an implicit ODS confinement
    (`attribute '…' failed to satisfy constraint: …`).
*   A `stricter-than-upstream` site listed in the dialect's diff config under
    `upstream_diagnostics` (see below), which by definition duplicates an
    upstream constraint.

### Differential Harness Configuration (`*_diff_config.json`)

Op-specific tuning for the generic differential harness lives in a JSON file
next to the dialect's `.clover` spec (for example
`<dialect>/<dialect>_diff_config.json`), not in the harness code. Pass it with
`diff_config = ":<dialect>_diff_config.json"` to `clover_differential_test` and
`clover_z3_test`, and with `--diff_config` to `mutation_runner`.

```json
{
  "ops": {
    "tfl.ReshapeOp": {
      "bounds": {"max_int_attr": 8, "max_rank": 4}
    },
    "test.TypedGettersOp": {
      "upstream_diagnostics": {"ranked must be ranked": "must be 1D tensor"}
    }
  }
}
```

| Key | Meaning |
| :--- | :--- |
| `bounds` | Overrides for the Z3 input bounds of the op (`max_int_attr`, `max_rank`, `max_seq_len`). |
| `upstream_diagnostics` | Maps an exact Clover assert message to the diagnostic substring upstream reports for the same violation (for example, ODS `1DTensorOf` reports `must be 1D tensor` for both unranked and wrong-rank tensors). |

The file is validated strictly: unknown keys, op names that match no op in the
spec, and `upstream_diagnostics` messages that match no assert site all raise.
