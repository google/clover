# Clover Design

This document details the architecture and design decisions of the Clover
verification engine.

## DSL and IR Coexistence

It may seem odd when examining Clover Python and `.clover` files to see two
copies of the same logic. For example, the logic in `visit_Assert()` in
`cloverc_lib.py` echoes the logic in `clover_ops.clover`. This is because Clover
operates in two contexts:

1.  **Lowering DSL to Clover IR:** It must validate the incoming Clover DSL
    (written in Python) to ensure it is syntactically and semantically valid.

2.  **Verification and Bootstrapping:** To bootstrap Clover with Clover, the
    solver needs a formal specification of the Clover operations themselves.

## Upstream Verifier Bugs

When an upstream verifier is wrong (it accepts invalid IR, rejects valid IR, or
crashes instead of failing verification), Clover's verifier implements the
correct constraint rather than reproducing the bug. Each intentional difference
between Clover and an upstream verifier—whether an upstream bug or a deliberate
dialect/Clover divergence—is annotated directly on the `assert` with a
`# clover: <kind>(<DOC> #<N>)` pragma (see
[LANGUAGE.md § Directives and Divergence Annotations](LANGUAGE.md#directives-and-divergence-annotations))
and cataloged in the dialect's `FINDINGS_*.md` doc. Upstream code is not changed
as part of Clover work.

Generated C++17 verifiers (`verify_<dialect>_<Op>`) may be invoked directly on
unverified operations (e.g., via `ParseUnverifiedOp` or a shadow-corpus test
harness) before TableGen's `verifyInvariants` runs. Generated C++ code must
therefore never assume anything that ODS `verifyInvariants` guarantees (such as
assuming an `mlir::Attribute` is an `mlir::TypedAttr` or an `mlir::Type` is an
`mlir::ShapedType`) without checking it first and returning a clean verification
failure (`emitOpError` / `mlir::failure()`) when the invariant is violated. In
particular, generated verifiers must never call ODS-generated typed getters
(`get<Name>()`) on operand or result values because TableGen implements them via
unchecked `llvm::cast<TypedValue<T>>`, which aborts in debug builds on
unverified IR whenever an operand or result has a mismatched type (such as an
unranked tensor or a non-tensor type). Instead, generated C++ verifiers read
operands and results through untyped `getODSOperands(i)` and `getODSResults(i)`,
verifying tensor types fallibly before performing any cast. Furthermore, before
accessing any operands, results, or segments, generated verifiers emit a
prologue checking operand/result counts and verifying `operandSegmentSizes` /
`resultSegmentSizes` attributes against upstream invariants so that slice bounds
and iterator dereferences never crash on malformed IR. For segmented ops
(`AttrSizedOperandSegments` / `AttrSizedResultSegments`), upstream MLIR's
`verifyInvariants` only checks that optional groups have `size() <= 1`, but does
not verify that required (non-optional, non-variadic) groups have `size() == 1`.
In unverified IR, calling `*getODSOperands(i).begin()` on a required group with
0 elements would dereference an empty iterator and crash. Clover therefore
deliberately emits a guard
(`"... group starting at #N requires 1 element, but found M"`) for required
single-element groups in segmented ops, even though upstream lacks this check.
Fallible helper functions propagate errors to calling verifiers and helpers via
`mlir::LogicalResult` (for `None`-returning functions) or `mlir::FailureOr<T>`
(for value-returning functions).

--------------------------------------------------------------------------------

## Z3 Emitter

### 1. Type Model Design

Clover compiles its operations and constraints into Z3 theorems for formal
verification. This section details how Clover's dynamic/polymorphic type system
is mapped into Z3's static, strongly-typed environment.

#### 1. Polymorphism and Runtime Types

In Clover's type system, variables can hold values of polymorphic types.
Specifically, the polymorphic type `!clover.runtime_type` is used to represent
the type of any runtime value (e.g., a union of different struct types or
instances of various classes).

However, Z3 is a strongly and statically typed solver. Every variable, constant,
and function in Z3 must be declared with a specific sort (type), and Z3 does not
natively support dynamic typing or polymorphism. We must therefore bridge the
gap between Clover's polymorphic runtime types and Z3's static sorts.

#### 2. Opaque Runtime Sort

To represent Clover's polymorphic `!clover.runtime_type` in Z3, we define a
single, uninterpreted Z3 sort called `opaque_runtime_type`.

```lisp
(declare-sort opaque_runtime_type)
```

Any Clover value of type `!clover.runtime_type` is represented in Z3 as a term
of sort `opaque_runtime_type`.

#### 3. Open-Universe Type Helpers

Clover allows new struct types to be defined dynamically. To manage runtime
types in Z3, we declare a global type-tag function:

```lisp
(declare-fun sort_tag (opaque_runtime_type) Int)
```

For each concrete struct type `S` (which maps to its own concrete Z3 sort
`S_Sort`), we assign a unique integer ID (let's call it `ID_S`). We then attach
two helpers (`sort.is_fn` and `sort.unwrap_fn`) to `S_Sort` to manage type
checking and unwrapping:

*   **Type Recognition (Type-Check):**

    Rather than declaring a separate uninterpreted `is_S` Z3 function and
    relating it to `sort_tag` via a universal quantifier (`forall`),
    `sort.is_fn` is a Python callable that directly emits the quantifier-free
    equality:

    ```lisp
    (= (sort_tag x) ID_S)
    ```

    This evaluates whether an opaque runtime value is an instance of struct `S`
    (representing Clover's `isinstance(x.type, S)`).

*   **Unwrapping (Casting/Projection):**

    ```lisp
    (declare-fun unwrap_S (opaque_runtime_type) S_Sort)
    ```

    This function projects/casts a polymorphic `opaque_runtime_type` back to its
    concrete struct sort `S_Sort`.

#### 4. Why `TypeMetaSort` Stays Sequence-Free (`Value` Wrapper Sorts)

`!clover.value<T>` distinguishes MLIR SSA values (`mlir::Value`) from
compile-time attributes. In Z3, Clover intentionally uses **per-`T` wrapper
datatypes** rather than adding `Tensor(shape, element_type)` /
`Shaped(shape, element_type)` constructors directly into `TypeMetaSort`:

*   **Scalar / non-shaped `Value<T>`:** wrapped in
    `__clover_value(mk_value(type: TypeMetaSort))`, keeping SSA handles distinct
    from bare `TypeMetaSort` terms while exposing `.type`.
*   **`Value<tensor>`, `Value<shaped>`, `Value<runtime_type>`:** wrapped in
    single-constructor datatypes (`__clover_value_tensor`,
    `__clover_value_shaped`, `__clover_value_runtime_type`) holding the existing
    struct or `opaque_runtime_type` sort in an `inner` field. This preserves
    existing `__clover_subtag`, `beta_reduce_accessor`, sequence-bound, and
    sampler machinery without duplicating it.

Embedding `Optional<Seq<Int>>` inside `TypeMetaSort` would be conceptually
uniform, **but** carries three real drawbacks:

1.  **Z3 solver coupling:** `TypeMetaSort` is already recursive (`List`,
    `Complex`, `Quantized`). Mixing `Seq<Int>` into a recursive datatype couples
    Z3's sequence solver directly with datatype model construction everywhere
    `TypeMetaSort` appears — including simple `element_type` comparisons — which
    risks regressions and `rlimit` timeouts on complex ops.
2.  **Nested-tensor blowup:** Unless extra domain constraints exclude
    `is_Tensor`/`is_Shaped` on every `element_type` and scalar `Value`, the
    recursive sort admits nonsensical types like `tensor<2x3xtensor<4xf32>>`.
3.  **Element-type vs. value-type mismatch:** In MLIR,
    `ShapedType::getElementType()` is strictly narrower than arbitrary
    `mlir::Type`. Keeping `TypeMetaSort` small, sequence-free, and fast avoids
    conflating element types with full shaped value types.

*(If a single unified Z3 sort for all `mlir::Type` values is ever desired in
the future, introduce a separate **non-recursive** `MlirType` datatype wrapping
`TypeMetaSort` for scalars and `Shaped(shape, element_type, subtag)` for shaped
types, keeping `TypeMetaSort` itself sequence-free.)*

#### 5. Quantifier-Free Sort-Tag Equality

By expressing `isinstance(x.type, S)` directly as `sort_tag(x) == ID_S`:

$$
\text{is\_S}(x) \equiv (\text{sort\_tag}(x) = \text{ID\_S})
$$

we get two critical properties without introducing any `forall` sort-tag axioms
into the Z3 solver:

1.  **Mutual exclusivity by construction:** Because `sort_tag` is a function to
    `Int` and each struct sort `S` has a distinct integer `ID_S`,
    `sort_tag(x) == ID_A` and `sort_tag(x) == ID_B` (for $A \neq B$) are
    mutually exclusive in ground EUF + LIA without needing a pairwise
    disjointness or `forall` axiom.
2.  **Decidability alongside `seq`, `Datatype`, and `BitVec` theories:** Z3's
    combinations of universally quantified uninterpreted sort axioms with
    sequences, algebraic datatypes, and bit-vectors frequently cause `check()`
    to return `unknown`. Keeping sort-tag checks quantifier-free avoids
    E-matching instantiation overhead and prevents spurious `unknown` solver
    results.

#### 6. Concrete Example: TypePropagation

Let's look at a concrete example from `TypePropagation` in
`cloverc/test/ops_valid.clover`.

Consider a Clover verifier that asserts that the left-hand side (`lhs`) of an
operation is a `tensor`, and then accesses its `element_type`.

#### Clover DSL Source

In the Clover DSL, this is written as:

```python
class TypePropagation(clover.Verifier, clover.CompareOp):
  def verify(self):
    assert isinstance(self.lhs.type, tensor), "lhs must be a tensor"
    assert isinstance(self.lhs.type.element_type, float), "lhs element type must be float"
```

#### Clover IR Representation

When lowered to Clover IR, the type-checking and narrowed member access look
like:

```mlir
// 1. Dynamic type-check (`isinstance(self.lhs.type, tensor)`)
%lhs1 = "clover.get_instance_member"(%arg0) {member_name = "lhs"} : (!clover.typeref<clover.CompareOp>) -> !clover.value<!clover.runtime_type>
%lhs1_type = "clover.get_instance_member"(%lhs1) {member_name = "type"} : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
%tensor = "clover.get_global_symbol"() {name = @tensor} : () -> !clover.clover_type<TYPE_META>
%is_tensor = "clover.call"(%lhs1_type, %tensor) {callee = @isinstance} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
"clover.assert_"(%is_tensor, %msg0) : (i1, !clover.string) -> ()

// 2. Narrowed member access (`self.lhs.type.element_type`)
%lhs2 = "clover.get_instance_member"(%arg0) {member_name = "lhs"} : (!clover.typeref<clover.CompareOp>) -> !clover.value<!clover.typeref<tensor>>
%lhs2_type = "clover.get_instance_member"(%lhs2) {member_name = "type"} : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
%elem = "clover.get_instance_member"(%lhs2_type) {member_name = "element_type"} : (!clover.clover_type<TYPE_META>) -> !clover.clover_type<TYPE_META>
```

#### Generated Z3 SMT-LIB2

The Z3 Emitter translates the IR instructions into Z3 terms using the sort
helpers:

1.  **Type Check (`isinstance`):** The check `"clover.call"(%lhs1_type,
    %tensor) {callee = @isinstance}` unwraps `__clover_value_runtime_type` to
    its inner `opaque_runtime_type` and is emitted as:

    ```lisp
    (declare-const lhs_val opaque_runtime_type)
    (assert (= (sort_tag lhs_val) ID_tensor))
    ```

2.  **Narrowed Member Access (`clover.get_instance_member`):** To access the
    fields of `tensor` (such as `element_type` via `%lhs2_type`), Z3 unwraps
    `__clover_value_runtime_type` / `opaque_runtime_type` to the concrete
    `tensor` sort (wrapped in `__clover_value_tensor`) when translating the
    narrowed `!clover.value<!clover.typeref<tensor>>` result:

    ```lisp
    (declare-const refined tensor)
    (assert (= refined (unwrap_tensor lhs_val)))
    ```

3.  **Field Access:** Once unwrapped to `tensor`, Z3 accesses the
    `element_type` field via its `member_`-prefixed `Datatype` accessor
    (`member_element_type`, see §1.8 below), returning the `TypeMeta` sort:

    ```lisp
    (declare-const elem_type TypeMeta)
    (assert (= elem_type (member_element_type refined)))
    ```

#### 7. Alternative: Modeling Duck Typing in Z3

In nominal typing, a value's type is determined by its explicit type tag (like
the `is_S` predicate in the previous sections). In contrast, duck typing
validates a value based on the fields it possesses rather than its nominal type
tag.

This section outlines two Z3 modeling techniques for duck typing and discusses
the trade-offs and challenges associated with them.

##### Technique 1: Direct Opaque Field Accessors

Instead of defining concrete sorts for each struct and using wrapping/unwrapping
functions, accessors can be declared directly on the `opaque_runtime_type` sort.

For a field named `val` that is expected to hold an integer, we can declare a
function directly mapping from the opaque type:

```lisp
(declare-fun member_val (opaque_runtime_type) Int)
```

By defining these accessors directly on `opaque_runtime_type`, we eliminate the
need for `wrap_S` and `unwrap_S` functions, simplifying the SMT formulas for
member access.

##### Technique 2: Field Presence Flags

To determine if an opaque value matches a structural type, we can declare
boolean indicators for each field on `opaque_runtime_type` indicating whether
the field is present on that instance.

For example, if we have a field `val`, we declare:

```lisp
(declare-fun has_member_val (opaque_runtime_type) Bool)
```

The type-checking function for a struct `MyStruct` that requires fields `val`
and `name` can then be defined as the logical `AND` of all required field
presence flags:

```lisp
(declare-fun has_member_name (opaque_runtime_type) Bool)

(define-fun is_MyStruct ((x opaque_runtime_type)) Bool
  (and (has_member_val x)
       (has_member_name x)))
```

##### Trade-offs and Challenges

While these techniques allow representing structural/duck typing in Z3, they
introduce significant challenges:

1.  **Member Type Clashes (Strong Typing Restrictions)**

    Z3 is strongly typed and does not support function overloading or dynamic
    return types. If two different structural types define a field with the same
    name but different types (e.g., `MyStruct.val` is an `Int`, but
    `OtherStruct.val` is a `String`), we cannot declare a single `member_val`
    accessor function.

    To resolve this, we must either:

    *   Force all accessors to return `opaque_runtime_type` (e.g., `member_val
        (opaque_runtime_type) -> opaque_runtime_type`), which requires casting
        (unwrapping) at the leaves of every access.

    *   Generate type-specific accessors (e.g., `member_val_as_Int` and
        `member_val_as_String`), which increases the number of functions and
        complexity.

2.  **Solver Performance**

    Under nominal typing, type checking is a simple tag check or a single
    predicate evaluation (`is_S(x)`). Proving that a value does *not* match a
    type (`not (is_S x)`) is also straightforward.

    Under duck typing with presence flags, proving a negative check `(not
    (is_MyStruct x))` expands to:

    ```lisp
    (not (and (has_member_val x) (has_member_name x)))
    ```

    Which is logically equivalent to:

    ```lisp
    (or (not (has_member_val x)) (not (has_member_name x)))
    ```

    As the number of fields and structural types grows, Z3 must search through a
    combinatorial explosion of field presence combinations. This is
    significantly slower for the solver to resolve than comparing nominal type
    tag integer representations or single uninterpreted type predicates.

#### 8. Dynamic Member Proxies and Unified Helpers

To provide a clean, idiomatic Python interface for accessing struct fields and
enum constants in the Z3 Emitter, we employ the Dynamic Proxy pattern. These
proxies are defined in `proxies.py`.

##### Member Access via Proxies

Instead of manually resolving Z3 accessor functions or querying separate lookup
tables, we monkey-patch `z3.SortRef` and `z3.ExprRef` to expose a `.members`
property.

-   **`z3.ExprRef.members`** returns a `CloverMembersProxy` wrapping the
    expression.
-   **`z3.SortRef.members`** returns a `CloverSortMembersProxy` wrapping the
    sort.

This enables natural member access syntax:

-   For expression values (struct instances): `value.members.field`
-   For sort objects (enums): `sort.members.constant`

The proxies dynamically translate these attribute accesses:

1.  `value.members.field` accesses the proxy, which retrieves the sort of
    `value`.
2.  It looks up the clean name `field` on the sort's member proxy:
    `sort.members.field`.
3.  `CloverSortMembersProxy` resolves the name by checking a global registry
    (`_SORT_MEMBERS_REGISTRY` in `proxies.py`) populated during type
    declaration.
4.  If found, it returns the Z3 accessor function (e.g., `member_field` for
    structs) or the Z3 constant (for enums).
5.  The expression proxy then applies the retrieved accessor function to the
    original value: `member_field(value)`.

##### The `name` Member Collision Bug and Prefix Workaround

Z3 `SortRef` objects natively define a `name()` method which returns the name of
the sort. If a struct declared in Clover has a field named `name` (a very common
field name), Z3 will generate an accessor function also named `name`. Due to
Z3's internal implementation, calling `sort.name()` on the sort reference will
accidentally invoke the generated accessor function instead of Z3's native
`SortRef.name()` method. Because the accessor function expects a struct instance
as its argument, calling it with zero arguments (as in `sort.name()`) raises a
`Z3Exception: Wrong number of arguments`.

To prevent this collision, we prefix all struct field accessors in Z3 with
`member_` (e.g., `name` is declared as `member_name` inside the Z3 `Datatype`).
The prefix is kept inside Z3 declarations as a workaround, but is completely
hidden from the Python emitter code behind the `.members` proxy. The proxy maps
the clean attribute name (e.g., `value.members.name`) to the prefixed accessor
(e.g., `member_name(value)`). When deconstructing Z3 values back into Python
representations in `utils.deconstruct_val`, the `member_` prefix is stripped so
the user-facing values match the original struct definition.

##### Unified Sort Helpers

Previously, sort helper functions like `is_fn` (type check) and `unwrap_fn`
(type cast) were stored in a separate `Z3SortHelpers` data class and mapped in
`self.sort_name_to_helpers`.

We unified this by attaching `is_fn` and `unwrap_fn` directly to the
`z3.SortRef` objects themselves (e.g., `sort.is_fn` and `sort.unwrap_fn`) during
their creation. This eliminates the need for intermediate helper classes and
lookup dictionaries, allowing direct access to the helper functions from any
reference to the sort.

#### 9. Struct Type Hierarchy and Built-in `shaped` Supertype

##### Motivation

Many MLIR operations constrain operands or results to `mlir::ShapedType` (or
unions combining `mlir::TensorType` with other shaped types such as `memref` or
dialect-defined quantized tensor types). Modeling those members as `tensor`
wrongly rejects non-tensor shaped values (`llvm::isa<mlir::TensorType>`), while
falling back to untyped `!clover.value<!clover.runtime_type>` (distinct from
`value[Any]`, which lowers to `!clover.value<!clover.clover_type<ANY>>`)
sacrifices static type checking, forces repetitive `isinstance` boilerplate, and
blocks shared helpers such as `clover.is_ranked` from accepting both tensors and
other shaped values.

##### Current State: Built-in `shaped` Supertype and Single-Level Hierarchy

Clover currently supports nominal single-level inheritance on `StructType` with
two built-in value structs: `shaped` (root) and `tensor` (`parent = "shaped"`),
written `tensor <: shaped`.

*   **Type System, Frontend (`cloverc`), and Clover IR**:
    *   `StructType` carries an optional `parent` reference, lowered to an
        optional `parent = "<name>"` attribute on `clover.declare_struct`.
        `StructType.transitive_members()` resolves inherited fields, and
        `StructType.is_subtype_of(...)` / `has_ancestor(...)` drive assignment
        checks, helper-call argument matching, and flow-sensitive `isinstance`
        narrowing (`narrowing.py`), and `compute_lub` (`_lub_struct_type`)
        handles struct-hierarchy joins.
    *   `tensor` inherits `.shape` and `.element_type` from `shaped` (accessed
        via `.type.shape` and `.type.element_type` on SSA `value[...]` values,
        which expose `.type: type_meta`). Widening a `value[tensor]` to
        `value[shaped]` or narrowing a `value[shaped]` value to `value[tensor]`
        after `isinstance(x.type, tensor)` lowers to `clover.cast`.
    *   Built-in stdlib shape helpers (`clover.is_ranked`,
        `clover.has_static_shape`, `clover.ranks_match_or_unranked`, and
        `clover.tensor_has_rank_or_is_unranked`) take `value[shaped]` so they
        apply uniformly to `value[tensor]` and non-tensor `value[shaped]`
        values.
*   **C++ Emitter (`cpp_emitter`)**:
    *   Built-in value structs map to MLIR C++ type interfaces via
        `namespaces.BUILTIN_VALUE_STRUCT_MLIR_TYPES` (`shaped` ->
        `mlir::ShapedType`, `tensor` -> `mlir::TensorType`). Prologue guards and
        `isinstance` checks emit `llvm::isa<mlir::ShapedType>` vs.
        `llvm::isa<mlir::TensorType>` accordingly, while `.shape` and
        `.element_type` accessors operate uniformly on `mlir::ShapedType`.
*   **Z3 Emitter (`z3_emitter`), Sampler, and MLIR Bridge**:
    *   **Tagged supertype sort**: Any struct sort with declared subtypes
        (currently `shaped`) appends an internal `__clover_subtag: Int` field
        carrying the runtime concrete `type_id` of the value (either `shaped`'s
        own `direct_type_id` for a non-tensor shaped value, or `tensor`'s
        `type_id`). `utils.subtag_matches_sort` tests whether a value's subtag
        falls in a target sort's `subtree_type_ids` (constant-folding literal
        subtags created by upcasts), driving `isinstance` on typed structs,
        `domain_constraints`, and sampler subtag variables.
    *   **Shared raw unwrapper and constructor beta-reduction**: On
        `opaque_runtime_type`, a subtype shares its supertype's uninterpreted
        `raw_unwrap_fn` rather than declaring an independent unwrapper. Both
        `_supertype_unwrap_fn` and `_child_unwrap_fn` project fields from that
        shared raw unwrapper into their datatype constructors, and
        `proxies.beta_reduce_accessor` immediately reduces constructor-of-field
        applications. As a result, `shaped_sort.unwrap_fn(x).members.shape` and
        `tensor_sort.unwrap_fn(x).members.shape` produce identical Z3 ASTs,
        avoiding E-graph splits and preserving loop/sequence bound identity
        without extra quantifiers.
    *   **Active-supertype scoping**: `domain.analyze_struct_hierarchy`
        pre-scans the module to record which supertypes are actively targeted as
        runtime values (`runtime_supertype_targets`, e.g. via
        `isinstance(x.type, shaped)`, `value[runtime_type] -> value[shaped]`
        casts, or direct `value[shaped]` parameters/members). Specs that only
        pass `value[tensor]` values into widened helpers
        (`clover.is_ranked(t: value[shaped])`) do not activate `shaped` on
        `opaque_runtime_type`, preserving single-variant schemas for
        `tensor`-only verifiers.
    *   **Sampler and MLIR bridge**: When `shaped` is active, the sampler emits
        variables covering both `tensor` and non-tensor `shaped` variants, and
        `mlir_bridge` renders non-tensor `shaped` samples as `memref<...>`
        (excluding quantized element types on `memref` to satisfy MLIR's
        `MemRefElementTypeInterface`).

##### Planned Target State: General and Dialect-Defined Type Hierarchies

The current implementation intentionally scopes hierarchy support to built-in
`shaped` and `tensor` so dialects needing `mlir::ShapedType` can adopt Clover
without waiting for full user-extensible types. The planned evolution removes
the remaining built-in special cases:

*   **Dialect-defined value structs and MLIR type bindings**: Allow dialects to
    declare custom subtypes of `shaped` (or other MLIR `TypeInterface` roots)
    with their own C++ `mlir::Type` bindings, member accessors, and
    `mlir_bridge` renderers, replacing `types.is_shaped_struct` and
    `namespaces.BUILTIN_VALUE_STRUCT_MLIR_TYPES`.
*   **Multi-level inheritance and subtype-only fields in Z3**: Generalize
    `domain._configure_subtype_sort` beyond single-level inheritance with
    identical member sets so custom subtypes can carry subtype-specific fields
    (for example, quantization scales, storage types, or memory spaces) while
    retaining quantifier-free subtag checks and shared-field beta-reduction.
*   **Built-in definitions in Clover itself**: Eventually express `shaped`,
    `tensor`, and their member/accessor bindings through the same declarative
    mechanism used for dialect-defined types rather than hardcoded frontend and
    emitter tables.

--------------------------------------------------------------------------------

### 2. User-Defined Function Inlining

Z3 represents declarative mathematical constraints and does not natively support
procedural execution blocks, call stacks, or function pointers. To support
user-defined functions in Clover verifiers, the Z3 Emitter **inlines** function
bodies directly at the call sites (`clover.call`).

#### 1. Inlining Walk and Symbol Isolation

When translating a function call, the emitter must isolate the internal variable
mappings of the called function from the parent function's scope.

To achieve this, the emitter:

1.  Saves the parent's `value_map` to `old_value_map`.

2.  Creates a clean `self.value_map` for the inline scope.

3.  Binds the function's block arguments (formal parameters) to the passed Z3
    expressions (actual arguments) in the new `value_map`.

4.  Increments `self.inline_depth` to track nested calls.

5.  Walks the function recursively: `func_op.walk(self.dispatch,
    ir.WalkOrder.PRE_ORDER)`.

#### 2. Return Value Capture and Stack Design

Clover functions (represented in MLIR by `func.func`) terminate with
`func.return` operations. Because the walk engine executes synchronously via
visitor callbacks whose return type is `ir.WalkResult`, `visit_return` cannot
return the value directly to the caller. Instead, we use
`self.return_value_stack` to capture the return values.

*   **Structured Control Flow:** In Clover's structured control flow model
    (using `scf.if` and structured yields instead of basic blocks), a function
    is guaranteed to contain only a single `func.return` statement at the very
    end of its body.

*   **Why a Stack?** Although there is only one return path per function, we
    still use a LIFO (Last-In, First-Out) stack to support **nested function
    calls** (e.g. `f(g(x))`). When `g` is evaluated, its return value is pushed
    to the stack and immediately popped when `g`'s walk completes. The parent
    function `f` then consumes this value, and pushes its own result when its
    own walk completes. The stack prevents nested call values from overwriting
    each other.

### 3. Control Flow Translation (scf.if)

SMT solvers like Z3 are declarative and do not have a concept of sequential
execution or control flow. All program behaviors must be translated into static
mathematical constraints. This section describes how Clover translates
structured control flow (`scf.if` and `scf.yield`) into Z3 constraints.

#### 1. Guarded Assertions (Path Conditions)

In imperative programming, an assertion inside an `if` branch is only evaluated
if the execution path reaches it. For example:

```python
if cond:
    assert x == 0
```

If `cond` is false, the assertion is skipped.

In a declarative SMT solver, simply adding `x == 0` as a constraint to the
solver would enforce it unconditionally, which is incorrect. We must ensure the
assertion is only enforced when the path condition leading to it is true.

We achieve this using **Guarded Assertions**. The logical implication operator
(`Implies` or `==>`) is used to guard the assertion with the active path
conditions:

$$
\text{path\_condition} \implies \text{assertion\_condition}
$$

In Z3:

```python
solver.add(z3.Implies(guard, condition))
```

##### Path Condition Stack

To track the active path conditions during traversal of nested branches, the
emitter maintains a `path_conditions` stack.

-   When entering a `then` branch of `scf.if` with condition `cond`, we push
    `cond` to the stack.
-   When entering the `else` branch, we push `Not(cond)` to the stack.
-   When exiting a branch, we pop the condition.

Any assertion (`clover.assert_`) encountered during the traversal is guarded by
the conjunction (`And`) of all conditions currently on the stack.

For example, with nested conditionals:

```python
if cond1:
    if cond2:
        assert x == 0
```

The stack will contain `[cond1, cond2]`, resulting in the guard `And(cond1,
cond2)`. The emitted constraint will be:

```python
solver.add(z3.Implies(z3.And(cond1, cond2), x == 0))
```

If the stack contains only a single condition, we simplify the guard to that
condition directly (avoiding `And(cond)`).

#### 2. Conditional Yields (z3.If)

When `scf.if` returns values, it acts as a conditional expression (similar to
the ternary operator `cond ? then_val : else_val`). In MLIR, this is represented
by `scf.yield` operations at the end of the `then` and `else` blocks.

```mlir
%res = "scf.if"(%cond) ({
  "scf.yield"(%v1) : (si64) -> ()
}, {
  "scf.yield"(%v2) : (si64) -> ()
}) : (i1) -> si64
```

We translate this to Z3's conditional expression `z3.If(cond, then_val,
else_val)`:

```python
value_map[res] = z3.If(cond, then_val, else_val)
```

To implement this, the emitter:

1.  Intercepts the traversal of `scf.if` and returns `ir.WalkResult.SKIP` to
    prevent the default walk engine from entering the regions.
2.  Manually traverses the `then` and `else` blocks.
3.  Synchronously inspects the `scf.yield` terminator at the end of each block
    to capture the yielded values.
4.  Associates the `scf.if` result values with `z3.If` expressions in the
    `value_map`.

### 4. Evaluation-Time Input Bounds and Guarded Loop Unrolling

Z3 models every Clover sequence (`list[T]`, including a tensor's `shape`) as an
unbounded `Seq` sort and every Clover integer as an `Int` sort bounded only by
its bitwidth. While whole-sequence operations (`len(seq)`, `x in seq`,
`seq[start:stop]`, `seq1 == seq2`) require no length bound, callers may supply
explicit evaluation-time upper bounds via `bounds: Mapping[str, int] | None` on
`Z3InputGenerator.__init__` (or repeatable `--z3_bound=<key>=<int>` flags on the
`z3_emitter` CLI):

*   **No default bounds:** Inputs with no entry in `bounds` remain unbounded.
    Every runtime loop (`scf.for`) requires an explicit bound; missing bounds
    fail loudly with a structured report of every missing bound rather than
    falling back to a hidden default.
*   **Clover-expression key syntax and loop-bound tracing:**
    *   `len(<path>)` bounds `z3.Length(...)` for sequence lengths and tensor
        ranks, where `<path>` is `[self.]<name>(.<member>)*` (for example,
        `len(input.shape)` for a tensor's rank or `len(block_size)` for a
        sequence attribute's length). Loops over `t.type.shape`,
        `t.type.shape[a:b]`, or `range(len(t.type.shape))` trace to
        `len(<operand>.shape)`. When `<operand>` or `<operand>.type.shape` is
        optional, the bound is guarded by `is_some(...)` (and
        `tensor_sort.is_fn(...)` for `!clover.value<!clover.runtime_type>`).
    *   `max(<path>)` bounds every element of an integer sequence or tensor
        shape (`seq[i] <= K` for `0 <= i < len(seq)`), where `<path>` is a
        tensor shape (`max(input.shape)`) or an integer sequence attribute
        (`max(block_size)`, `max(padding_amount)`). Because `DYNAMIC_DIM`
        (`-(2**63)`) is negative and `K >= 0`, `seq[i] <= K` leaves dynamic
        dimensions (`?`) reachable while capping static extents to `[0, K]`.
        When both `len(<path>)` and `max(<path>)` are provided, explicit ground
        clauses (`Implies(i < Length(seq), seq[i] <= K)`) are also emitted for
        `0 <= i < bounds[len(<path>)]`.
    *   `<path>` bounds `<attr> <= K` for an integer (`IntegerType` or
        `!clover.optional<IntegerType>`) attribute (for example, `axis` or
        `mode`).
    *   `<stem>:<line>` (e.g. `prelu:42`, or `<stem>:0#<ordinal>` when source
        location metadata is absent) bounds the trip count of a runtime loop
        whose trip count cannot be proven `<= K` from a single bounded verifier
        input (such as loops depending on multiple inputs, sequence elements
        `seq[i]`, enclosing or prior loop values detected via a backward walk
        along MLIR def-use chains in `depends_on_enclosing_loop`, or expressions
        like `range(len(x.type.shape) + 1)` or `range(2 * n)`). Inner loops
        bounded by an enclosing loop's induction variable reuse the outer loop's
        input key when `0 <= i < ub_outer` implies `trip_count <= K`, falling
        back to `<stem>:<line>` only when not implied.
    *   An optional leading `self.` is accepted and stripped during
        canonicalization (`len(self.input.shape)` canonicalizes to
        `len(input.shape)`). Keys are parsed with `ast.parse(..., mode='eval')`
        (capped at 256 characters, never `eval`/`exec`) and checked against a
        strict AST allowlist (`Expression`, `Name`, `Attribute`, and `Call` to
        `len` or `max` with one path argument).
*   **Constraint and validation:** Each input-keyed entry adds `bounded_expr <=
    K` (or element-wise `seq[i] <= K` for `max(<path>)`) alongside
    `domain.domain_constraints`. Syntax errors, duplicate canonical keys, type
    mismatches (such as `len(axis)` or `max(axis)` on an integer, `max(...)` on
    a non-integer list, or bare `input.shape` on a list), unknown paths, or
    negative bounds are rejected with a `ValueError` listing the valid keys for
    the target operation.
*   **Guarded unrolling of `scf.for`:**
    *   For a loop with resolved bound `K = bounds[key]` and symbolic trip count
        `trip_count`, if `key` is a `<stem>:<line>` location key,
        `visit_scf_for` asserts `trip_count <= K` (guarded by any enclosing path
        conditions); if `key` is an input key (`len(<path>)` or `<path>`),
        `LoopBoundResolver.resolve` has already proven with Z3, in a fresh
        solver and independent of path conditions, that bounding that input by
        `K >= 0` implies `trip_count <= K`. So `z3_bounds.apply_input_bounds`
        suffices without a separate `trip_count <= K` assertion. `visit_scf_for`
        then unrolls the body `K` times.
    *   On iteration `k` (`0 <= k < K`), the guard `k < trip_count` is pushed
        onto `path_conditions` so inner `clover.assert_` and
        `clover.get_element` constraints are guarded by `k < trip_count`, and
        each loop-carried value is updated via `v_{k+1} = z3.If(k < trip_count,
        body(v_k), v_k)`.
    *   **Bounded scope of Z3 results:** Because input/loop bounds exclude
        assignments whose rank, length, attribute value, or trip count exceeds
        `K`, Z3 sample generation and verification results hold **only up to the
        configured bounds `K`** (whereas the C++ backend emits native unbounded
        runtime loops that are exact for all ranks and sequence lengths).
*   **Required-bounds query (`list_required_bounds` /
    `--list_required_bounds`):**
    *   `z3_emitter_lib.list_required_bounds(module, op_name)` and `z3_emitter
        --list_required_bounds` inspect a verifier and list every required loop
        bound (`key`, `meaning`, `location`, and shell-quoted `example` flag)
        without running the solver.
    *   For Python API callers and tests that want a uniform fallback bound
        without running a separate `list_required_bounds` pre-pass,
        `Z3InputGenerator(..., default_bound=K)` populates any required loop
        bound not explicitly listed in `bounds` with `K` on the fly during IR
        translation.

#### Why bounds matter

The C++ verifier checks one concrete op at a time, so it never needs bounds. Z3
reasons about *all* possible inputs at once, which raises three problems that
bounds address:

1.  **Realistic samples.** With no bounds, Z3 may legally satisfy a verifier
    with a rank-1000 tensor or a 2^31-element `padding_amount`. Those samples
    are valid as far as the verifier is concerned, but they're useless for
    fuzzing, since no real op or backend handles them. Bounds keep generated
    inputs in a range that downstream tools can actually build and run.
2.  **Solver performance.** Z3's sequence theory is undecidable in general once
    quantifiers are involved. `domain.domain_constraints` instantiates
    per-element sequence constraints finitely whenever a sequence's length is
    bounded, falling back to a `ForAll`-over-index quantifier on unconstrained
    paths. Unbounded lengths can make `check()` slow, or make it return
    `unknown`, which surfaces as `RuntimeError: Z3 solver returned unknown`. A
    length bound often turns this into a quick decision.
3.  **Matching documented limits.** Many dialects cap ranks or sizes outside the
    verifier. Examples: an ODS type constraint such as
    `HasRankLessThanOrEqualPred<12>`, or a runtime limit such as TFLite's
    `RuntimeShape::kMaxSmallSize = 6`. A bound lets Z3 explore exactly the space
    the dialect supports.

> [!WARNING] Z3 results are only complete **within** the bounds. A sample set or
> an `unsat` proof obtained with `len(input.shape) <= 6` says nothing about
> rank 7. Keep bounds at least as large as the inputs you care about. Also,
> never use a bound to stand in for a real constraint: if an op *requires* `rank
> <= N`, write that as an `assert` in the `.clover` verifier, so the C++ backend
> enforces it too. A bound only shapes the Z3 search space. It never changes
> what the verifier accepts.

#### When to set bounds

*   **Always, for every runtime loop** (`for` over a runtime sequence or a
    runtime `range`). Z3 unrolls each loop exactly `K` times, so it can't
    proceed without a `K`. A missing loop bound is an error that lists every
    missing key. Run `--list_required_bounds` to see them up front.
*   **Whenever the dialect documents a limit** on a rank, length, or integer
    attribute that the verifier itself doesn't (or shouldn't) assert. Cite the
    source next to the value.
*   **When sampling or proving is slow** or returns `unknown`. Bound the
    sequences involved in the failing constraints first.
*   **When generated samples are too large** for whatever consumes them, such as
    a fuzz harness or a test that materializes tensors.
*   **Otherwise, leave inputs unbounded.** Unbounded is the more complete
    analysis. There are deliberately no default bounds, so that any narrowing of
    the search space is visible in the caller's code.

For loop bounds, prefer letting the loop share an input key, e.g. a loop over
`t.type.shape` reuses `len(t.shape)`. A single value then caps both the input
and the unrolling. Location keys (`prelu:42`) go stale when the `.clover` file
is edited. A stale key fails loudly as unknown, but checked-in tests are easier
to maintain with input keys.

#### Choosing values

Prefer, in order:

1.  The dialect's own documented limit, from ODS, the runtime, or the hardware.
2.  The largest value that keeps solving fast enough for your use.

For rank bounds, also check the verifier's relationships between operands. For
example, `len(output.shape) == len(indices.shape) + 1` means bounding
`len(indices.shape) <= 5` caps the output at rank 6.

#### Usage

From Python:

```python
generator = z3_emitter_lib.Z3InputGenerator(
    module,
    'tfl.PReluOp',
    bounds={'len(alpha.shape)': 5},  # TFLite kMaxSmallSize = 6.
)
```

From the CLI, use one repeatable flag per bound. Quote keys that contain
parentheses:

```bash
z3_emitter --input_file=ops.mlir --op_name=tfl.OneHotOp \
    --z3_bound='len(indices.shape)=5' --z3_bound=axis=5
```

**Full example.** This bounds every boundable input of `tfl.OneHotOp`: every
tensor operand and result, at a generic rank ceiling of 12 and dimension extent
ceiling of 64, plus the `axis` attribute. `examples/tfl/tfl_one_hot_test.py`
(`test_one_hot_op_z3_full_bound_set`) exercises this exact set, so it stays
valid.

```bash
bazel build //examples/tfl:tfl_verifiers_gen \
    //clover/z3_emitter:z3_emitter
bazel-bin/clover/z3_emitter/z3_emitter \
    --input_file=bazel-bin/examples/tfl/tfl_verifiers.clover.mlir \
    --op_name=tfl.OneHotOp \
    --num_samples=5 \
    --z3_bound=axis=12 \
    --z3_bound='len(depth.shape)=12' \
    --z3_bound='len(indices.shape)=12' \
    --z3_bound='len(off_value.shape)=12' \
    --z3_bound='len(on_value.shape)=12' \
    --z3_bound='len(output.shape)=12' \
    --z3_bound='max(depth.shape)=64' \
    --z3_bound='max(indices.shape)=64' \
    --z3_bound='max(off_value.shape)=64' \
    --z3_bound='max(on_value.shape)=64' \
    --z3_bound='max(output.shape)=64'
```

Notes on this example:

*   **The loop bound is included.** `len(indices.shape)` is also the key for
    OneHot's runtime prefix/suffix loop. `--list_required_bounds` reports only
    that one key, and the rest are optional input bounds.
*   **Bounds interact through the verifier.** OneHot requires
    `len(output.shape) == len(indices.shape) + 1`, so `len(output.shape) <= 12`
    effectively caps `indices` at rank 11.
*   **Prefer the dialect's real limit over a generic 12.** The checked-in TFLite
    tests use 5 for `indices` and `alpha`, following TFLite's `kMaxSmallSize =
    6`.
*   **Dimension extents and sequence elements use `max(<path>)`.** Keys such as
    `max(input.shape)` or `max(block_size)` cap every element at `K` while
    leaving `DYNAMIC_DIM` (`?`) reachable, and compose with `len(<path>)` by
    emitting ground clauses over `0 <= i < bounds[len(<path>)]`. Beware of
    capping values where boundary or overflow bugs live: for example, a 32-bit
    `uint32_t` multiplication overflow in a `SpaceToDepthOp` verifier appears
    only at `block_size == 65536`. Drop element or attribute value caps when
    hunting arithmetic boundary bugs.

**Finding valid keys:** `--list_required_bounds`, or
`z3_emitter_lib.list_required_bounds`, prints every bound the verifier's loops
need, with each key's meaning and an example flag. For optional input bounds, an
unknown or mistyped key fails with a `ValueError` that lists every valid key for
the op.

--------------------------------------------------------------------------------

## CloverC Compiler Lowering

### 1. In / NotIn Operator Handling

The `in` and `not in` operators (represented in the Python AST by `ast.In` and
`ast.NotIn`) are lowered by `cloverc` (`handle_in_comparator`) using two
complementary strategies depending on whether the RHS collection is known at
compile time (`comptime`) or is a runtime-valued sequence:

#### Compile-Time (`comptime`) Lists: Disjunction Unrolling

When the RHS is a list literal (`x in [1, 2, 3]`), a local variable bound to a
`clover.list`, a module-level constant list (`t.type.element_type in
TRANSPOSE_TYPES`), or a class-level constant list (`self.input.type.element_type
in self.ALLOWED_TYPES`), `cloverc` unrolls the membership check into
`clover.compare` (`EQ`, `pred = 0 : i32`) operations joined by `clover.binop`
(`LOGICAL_OR`, wrapped in `clover.unaryop{NOT}` for `not in`).

For example, `x in [1, 2]` lowers to Clover IR as:

```mlir
%c1 = "clover.literal"() {value = 1 : si64} : () -> si64
%eq1 = "clover.compare"(%x, %c1) {pred = 0 : i32} : (si64, si64) -> i1  // EQ
%c2 = "clover.literal"() {value = 2 : si64} : () -> si64
%eq2 = "clover.compare"(%x, %c2) {pred = 0 : i32} : (si64, si64) -> i1  // EQ
%res = "clover.binop"(%eq1, %eq2) {kind = 12 : i32} : (i1, i1) -> i1  // LOGICAL_OR
```

If the comptime list is empty, `in` folds to `false` and `not in` folds to
`true`. Unrolling comptime lists is essential for `type_meta` collections (such
as `TRANSPOSE_TYPES = [i1, si2, si4, si8, ...]`), where each equality check
lowers in C++ to a distinct `mlir::Type` predicate (`isSignedInteger(8)`,
`isBF16()`, etc.) rather than a homogeneous runtime container lookup.

When referencing a module-level list constant, the constant operations defining
its elements are **localized** (cloned) into the current function block so SSA
values never cross function boundaries.

#### Runtime Sequences (`clover.contains`)

When the RHS is a runtime-valued sequence (such as a tensor's `t.type.shape` or
a function parameter of type `list[T]`, e.g., `DYNAMIC_DIM not in
t.type.shape`), `cloverc` emits a `clover.contains` operation (wrapped in
`clover.unaryop{NOT}` for `not in`):

```mlir
%has_dyn = "clover.contains"(%shape, %dyn) : (!clover.list<si64>, si64) -> i1
```

Each backend lowers `clover.contains` to its native sequence primitive:

*   **C++ Emitter (`cpp_emitter_lib.py`)**: Emits `llvm::is_contained(sequence,
    element)`.
*   **Z3 Emitter (`z3_emitter_lib.py`)**: Emits quantifier-free
    `z3.Contains(sequence, z3.Unit(element))` in Z3's built-in `seq` theory.

### 2. Dialect Metadata Ingestion (`json_extractor.py`)

Clover needs structural metadata about a dialect's operations, operands,
attributes, results, enums, and types. Because parsing generated C++ (`.h.inc` /
`.cc.inc`) is a non-starter and writing a custom C++ `mlir-tblgen` backend (or
adopting `llvm-project/mlir/tools/tblgen-to-irdl`) was out of
scope for the initial prototype, `json_extractor.py` ingests the raw output of
`clover-tblgen` (`//clover/tools:clover-tblgen`), a thin
driver around TableGen's JSON backend that emits the same format as
`llvm-tblgen -dump-json`.

Because that backend sits below `libMLIRTableGen`, the JSON dump contains
**uninterpreted TableGen records** rather than an MLIR-aware schema, which
shapes several workarounds in `json_extractor.py` and `cpp_emitter_lib.py`:

*   **No MLIR domain model and unstable `anonymous_*` record names:**
    The backend emits a flat dictionary of thousands of expanded TableGen
    records, including `anonymous_1234` intermediate wrapper defs for `CPred`,
    `And`, `OptionalAttr`, `DefaultValuedAttr`, and `ConfinedAttr`. TableGen
    numbers `anonymous_*` records in instantiation order, so any `.td` edit
    (even an unrelated one) can renumber them. Code and tests must never key on
    `anonymous_*` names and must resolve through the referencing record's fields
    instead.
*   **Inconsistent, non-uniform record schemas and naming:**
    *   C++ class names live under different keys depending on the record kind:
        `EnumAttrInfo` uses `className`, `EnumAttr` uses `cppClassName`,
        `TypeDef` / `AttrOrTypeDef` uses `typeName`, and `Op` has *none of them*
        (its name must be reconstructed by stripping the dialect prefix from the
        TableGen def key).
    *   An op's `arguments.args` mixes SSA operands (`AnyTensor`, `TFL_Tensor`)
        and compile-time attributes (`I32Attr`, `OptionalAttr<...>`) in a single
        list; distinguishing them requires walking `!superclasses` and
        recursively chasing `baseAttr.def` and `valueType.def` chains.
*   **Non-uniform type and attribute hierarchies (structural sorts vs. value
    predicates):**
    *   Clover distinguishes **structural sort constraints** (which determine an
        op member's type in `clover.declare_struct` and its Z3 sort /
        well-formed MLIR representation domain) from **value-level verifier
        predicates** (which constrain a value *within* its sort and are emitted
        as `clover.assert_` operations inside `verify(self)`). Keeping value
        predicates in `verify(self)` rather than baking them into the Z3 sort
        ensures that the C++ and Z3 backends verify the exact same assertions
        and leaves negative/invalid sample generation (by negating verifier
        assertions) straightforward.
    *   All SSA operand/result constraints are wrapped in `!clover.value<T>`
        (`ValueType`), keeping runtime SSA values distinct from compile-time
        attributes. Tensor operand/result constraints (`TensorOf`,
        `RankedTensorOf`, `UnrankedTensorOf`, or records with `cppClassName` /
        `cppType` in `::mlir::TensorType`, `::mlir::RankedTensorType`,
        `::mlir::UnrankedTensorType`) resolve structurally to `value[tensor]`
        (`!clover.value<!clover.typeref<tensor>>`), with `cpp_emitter` emitting
        a prologue `llvm::isa<mlir::TensorType>` guard on unverified IR and
        `z3_emitter` generating `__clover_value_tensor`-wrapped `tensor` struct
        fields directly. Scalar/typed SSA operand/result constraints resolve to
        `!clover.value<i1>`, `!clover.value<!clover.string>`,
        `!clover.value<si32>`, etc. Union constraints (`AnyTypeOf`, for example,
        `TFL_TensorOfOrNone` in TensorFlow Lite) and general shaped constraints
        (`AnyShaped`, `ShapedType`, or records with `cppClassName` / `cppType`
        equal to `::mlir::ShapedType`) currently fall back to
        `!clover.value<!clover.runtime_type>` and are narrowed in verifiers via
        `isinstance(x.type, shaped)` (direct schema-level extraction of
        `AnyShaped` / `::mlir::ShapedType` to
        `!clover.value<!clover.typeref<shaped>>` in `json_extractor` is planned
        as a follow-up).
    *   Scalar integer/float attributes (`I32Attr`, `F32Attr`) point via
        `valueType.def` to a `BuildableType` record carrying `bitwidth` and
        signedness superclasses (`I`, `SI`, `UI`, `F`).
    *   Simple value constraints like "must be non-negative" are just another
        wrapper layer (`ConfinedAttr`), sometimes buried under optional or
        default-value wrappers, which `json_extractor` has to peel off.
        `cloverc` recognizes the two named constraints `IntNonNegative` and
        `IntPositive` and checks them automatically at the start of the op's
        `verify(self)`. `json_extractor` also records the `ConfinedAttr`
        record's `summary` so the auto-generated prologue assertion emits MLIR's
        verbatim ODS diagnostic (`attribute '<member>' failed to satisfy
        constraint: <summary>`). Parameterized constraints such as
        `IntMinValue<n>` exist only as C++ strings, so verifier authors still
        check those by hand.
    *   `StrAttr`'s `valueType` is `NoneType`. `BoolAttr`'s is `I1`, but its C++
        return type is `bool`. We therefore recognize both by `storageType`
        (`"::mlir::StringAttr"` and `"::mlir::BoolAttr"`, alongside
        `value_type_def == 'I1'` for `BoolAttr`) rather than by a uniform
        structured element type.
    *   **String-based enum attributes (`StringBasedAttr`, `TFL_AnyStrAttrOf`,
        `StrEnumAttr`, e.g., `TFL_AFAttr`,
        `TFL_FullyConnectedOptionsWeightFormatAttr`)**:
        *   **Representation**: Modeled as a value-refined
            `StringType(values=...)` with an optional `allowed_values`
            (`ArrayAttr` of `StringAttr`) on `clover.declare_struct` rather than
            as an `EnumType`: `.clover` verifiers compare them directly against
            `str` literals (`self.fused_activation_function == 'NONE'`), ODS C++
            getters return `llvm::StringRef` (storage `mlir::StringAttr`) rather
            than a C++ `enum class`, and MLIR assembly formats them as quoted
            string literals (`"NONE"`).
        *   **Type refinement and boundary lowering**: Carrying
            `values: tuple[str, ...]` on `StringType` makes
            `StringType(('NONE', 'RELU'))` a value-refined subtype of
            unconstrained `StringType()` (`describes` checks value-set
            inclusion, `can_compare_with` allows comparison with unconstrained
            string literals, `compute_lub` widens distinct `StringType`s to
            `StringType()`, and `value_resolver.coerce_constant` preserves the
            constrained type only when a string literal is in `values`). At the
            MLIR and Z3 sort boundary, both lower to `!clover.string` and share
            `z3.StringSort()` (normalized via `without_string_values`), while
            `allowed_values` on `clover.declare_struct` rehydrates
            `StringType(values)` via `with_string_values` in `cpp_emitter`
            (which emits a prologue `.getValue() == "..."` disjunction check)
            and `z3_emitter` / `sampler` (which constrain the symbolic string to
            `z3.Or(...)` and populate `enum_values`).
        *   **Fail-safe ingestion**: `json_extractor.py` extracts
            `allowed_values` fail-safely: candidate values are extracted from
            `summary` (`"string attribute whose value is A, or B, ..."`),
            rendered into the expected `TFL_AnyStrAttrOf` C++ disjunction using
            `_STRING_ENUM_EQ_TEMPLATE`
            (`llvm::cast<StringAttr>($_self).getValue() == "{value}"`),
            canonicalized (dropping all whitespace and parentheses), and
            compared for exact equality against the canonicalized
            `predicate.predExpr`. Candidate order is significant (summary order
            must match predicate order); any syntax or semantic mismatch,
            unrecognized template, or missing predicate or summary causes
            `json_extractor` to issue a warning and cleanly fall back to
            unconstrained `string` (`StringType()`).
    *   Container attributes (`ElementsAttrBase` subclasses like
        `I32ElementsAttr`, `TEST_PaddingAmountAttr`, `TEST_BoolElementsAttr`,
        and `DenseI32ArrayAttr`) do not expose their element type or shape as
        structured fields at all.
*   **Semantic constraints are buried as raw C++ strings in `CPred` DAGs:**
    *   TableGen ODS lowers type and attribute constraints immediately into C++
        boolean expression strings (`predExpr`) nested inside `And`/`Or`/`Not`
        record trees.
    *   Even basic type recovery (such as determining whether an
        `ElementsAttrBase` holds `i8`, `i32`, `si32`, `ui64`, or `i1` elements
        in `_resolve_elements_attr`) requires flattening the `Pred` DAG and
        regex-matching C++ snippets (`isSignlessInteger(32)`,
        `DenseIntElementsAttr`), which loses logical polarity (`Not<...>`) and
        drops richer invariants like `TEST_PaddingAmountAttr`'s `{2, 2}` shape
        (so verifiers must restate `len(self.padding_amount) == 4`, and a 1-D Z3
        sequence sample materialized back into MLIR would lose the 2x2 tensor
        shape).
*   **Many-to-one type erasure requires side-channel C++ storage metadata
    (`cpp_type` on `clover.declare_struct`):**
    *   Multiple distinct ODS attribute definitions with different C++ getter
        return types (`I32ElementsAttr` -> `::mlir::DenseIntElementsAttr`,
        `TEST_PaddingAmountAttr` -> `::mlir::ElementsAttr`, and
        `DenseI32ArrayAttr` -> `::mlir::DenseI32ArrayAttr`) collapse onto a
        single Clover semantic type (`!clover.list<i32>`). Because that mapping
        is many-to-one, `cpp_emitter` cannot statically invert `!clover.list<T>`
        back to a single MLIR C++ class without `json_extractor` recording
        `cpp_type` on `clover.declare_struct`.
    *   Rather than polluting Clover's DSL and IR with MLIR-specific storage
        types (`ElementsAttr` vs. `DenseIntElementsAttr` vs. `DenseArrayAttr`),
        the long-term direction is to normalize sequence attribute getters at
        the C++ adaptor/glue boundary so `list[T]` maps statically to
        `std::vector<T>` without carrying `cpp_type` in Clover IR.
    *   `cpp_type` also tags other getter shapes: `Variadic<...>` members
        (`::mlir::Operation::operand_range` / `result_range`, copied into a
        `std::vector<mlir::Value>`) and `Optional<...>` members (a nullable
        `::mlir::Value`, converted to `std::optional<mlir::Value>`).
    *   `ods_operand_index` and `ods_result_index` attributes tag operand and
        result members with their 0-based TableGen ODS position so `cpp_emitter`
        emits untyped `getODSOperands(i)` and `getODSResults(i)` calls rather
        than typed `get<Name>()` getters.
    *   Integer elements attributes (`ElementsAttr` / `DenseIntElementsAttr`
        `cpp_type`s) are read element-by-element as `llvm::APInt` and
        sign/zero-extended, never via `getValues<T>()`, which asserts when `T`'s
        width differs from the attribute's element width. This lets the untyped
        `ElementsAttr` (whose element type is unknown statically) map to
        `list[i64]`, and keeps verifiers safe on IR whose ODS invariants have
        not been checked. Verifiers first reject non-integer elements (`<member>
        must hold integers.`).

#### Future Alternatives to `--dump-json`

Two MLIR-aware alternatives can replace raw `--dump-json` scraping:

1.  **A small custom `mlir-tblgen` backend (`libMLIRTableGen`):** The TableGen
    C++ API in `mlir/include/mlir/TableGen/Operator.h` and `Attribute.h`
    directly provides the structure `json_extractor.py` currently reconstructs
    by hand:

    | Current workaround in `json_extractor.py` | `libMLIRTableGen` C++ API that replaces it |
    | :---------------------------------------- | :----------------------------------------- |
    | Separating operands from attributes in `arguments` | `Operator::getNumOperands()`, `getNumNativeAttributes()` |
    | Peeling `OptionalAttr` / `DefaultValuedAttr` / `ConfinedAttr` wrappers | `Attribute::getBaseAttr()`, `isOptional()` |
    | Plumbing `cpp_type` for getters | `Attribute::getReturnType()` |
    | Stripping the dialect prefix (`key[len(DIALECT_PREFIX_):]`) | `Operator::getCppClassName()` |

2.  **`tblgen-to-irdl`
    (`llvm-project/mlir/tools/tblgen-to-irdl`):** Converts ODS
    definitions into IRDL, an MLIR-aware dialect where operands, attributes, and
    results are already separated. Constraints that exist only in C++ still
    appear as opaque `irdl.c_pred` strings, so `CPred`-only invariants still
    require special handling.

### 3. Runtime Loops and Boolean Reductions (`scf.for`)

When a `for` loop iterates over a runtime-valued sequence (`for d in
t.type.shape:`) or a runtime `range(...)` (`for i in
range(len(self.alpha.type.shape)):`), `cloverc` lowers it to a structured
`scf.for` operation rather than unrolling in place:

*   **Signless `i64` bounds and element extraction:** `scf.for` uses signless
    `i64` bounds (`[lb, ub)` with a positive compile-time constant `step`;
    negative constant DSL `range` steps are normalized in `cloverc` to
    `[0, start - stop)` with step `-step` and induction value `start - iv`).
    `cloverc` casts `si64` bounds to `i64` via `clover.cast` before the loop,
    casts the block induction variable back to `si64` at the start of the body,
    and (for sequence iterables) extracts the current element via
    `clover.get_element(seq, iv_si64)`.
*   **Loop-carried SSA state (`iter_args`):** `ast_utils.find_assigned_names`
    identifies variables assigned anywhere in the loop body. Pre-existing local
    variables with runtime-carriable types are threaded as `iter_args` through
    `scf.for` and `scf.yield` (while reassigning a non-carriable outer local
    such as `range` raises a compile-time `ValueError`). Variables first defined
    inside the loop and the loop target variable itself are poisoned in the
    enclosing `Scope` upon loop exit (`ResolvedNode.poison_error`), so any
    post-loop read fails with a dedicated compile-time diagnostic (even if the
    loop shadowed an outer variable) unless the symbol is reassigned after the
    loop.
*   **Runtime `all()` / `any()` lowering:** Single-clause, unfiltered generator
    expressions in `all(...)` and `any(...)` over runtime sequences or runtime
    `range(...)` lower via `control_flow.emit_generator_reduction` into the same
    structured `scf.for` with a single `i1` `iter_arg` initialized to `True`
    (`all`) or `False` (`any`). When the generator predicate contains fallible
    operations (`clover.get_element`), each iteration guards the predicate with
    `scf.if` conditioned on the running accumulator to safely short-circuit.
*   **C++ lowering (`emitc.for`):** `CppEmitter.visit_for` allocates mutable
    `emitc.variable` slots before the loop for each `iter_arg`, emits an
    `emitc.for` loop over `int64_t`, and assigns the yielded values at
    `scf.yield`. Assertions inside the loop body emit early `return` statements
    directly from the enclosing verifier function.
*   **Z3 lowering:** See
    [Evaluation-Time Input Bounds and Guarded Loop Unrolling](#4-evaluation-time-input-bounds-and-guarded-loop-unrolling)
    above.

### 4. Constant Operand Values (`clover.constant_int`)

While MLIR generally discourages verifiers from following use-def chains into
producing operations (to avoid order-dependent or fragile verifiers when ops are
isolated from parent regions), multiple upstream verifiers in TensorFlow Lite
(e.g. `OneHotOp`, `ConcatenationOp`, `GatherNdOp`, `ReverseV2Op`) check constant
operand values via `mlir::matchPattern(x, mlir::m_Constant(&attr))` to enforce
tighter bounds and shape compatibility when values are statically known. Without
these checks, Clover verifiers accept invalid IR that upstream rejects, leading
to comparison mode mismatches.

To achieve upstream verifier parity while preserving modularity, Clover
introduces an explicit, opt-in built-in: `clover.constant_int(x: value[tensor])
-> optional[int]` in the standard library (`lib/stdlib.clover`).

*   **Frontend (`cloverc`)**: Declared as a built-in function taking a
    `value[tensor]` and returning an `optional[int]`. When called, `cloverc`
    emits `clover.call @constant_int(%x)`. Subsequent `is not None` checks
    narrow the result type from `OptionalType(DEFAULT_INT_TYPE)` to
    `DEFAULT_INT_TYPE` (`int`).
*   **C++ Lowering (`cpp_emitter`)**: Checks
    `mlir::matchPattern(v0, mlir::m_Constant(&attr)) && attr.isSplat()` and
    requires `attr.getType().tryGetNumElements()` to be present and `> 0`
    (rejecting both 0-element and overflowing-shape splats before calling
    `getSplatValue<llvm::APInt>()`). Then requires `splat.getBitWidth() > 0` and
    unsigned `splat.getActiveBits() <= 63` (zero-extended via `getZExtValue()`)
    or signed/signless `splat.getBitWidth() <= 64 || splat.getSignificantBits()
    <= 64` (sign-extended via `getSExtValue()`; `index` is treated as signed
    64-bit) before assigning `std::optional<int64_t>` (otherwise staying
    `std::nullopt`).

    The pattern matching is enclosed in an inner C++ block to prevent identifier
    collisions on `attr` across multiple call sites within the same verifier
    function. The module emission conditionally includes
    `llvm-project/mlir/include/mlir/IR/Matchers.h` only when
    `constant_int` or `constant_ints` is referenced, preventing unnecessary
    header churn in pre-existing verifiers.
*   **Z3 Lowering (`z3_emitter`)**: Introduces a fresh unconstrained
    `OptionalType(DEFAULT_INT_TYPE)` input variable per operand call site.
    Multiple calls on the same operand share the same variable (via
    `constant_int_map`), ensuring consistent values within a verifier, while
    distinct operands receive distinct variables. Both present (`some`) and
    absent (`none`) outcomes are satisfiable, and diversity steering ensures
    both branches are exercised during fuzz test generation.

`clover.constant_ints(x: value[tensor]) -> optional[list[int]]` is the list
variant (e.g. for `StridedSliceOp`'s `strides` or `PadOp`'s 2-D `[rank, 2]`
`paddings`):

*   **C++ Lowering**: Matches `m_Constant(&attr)` at any rank (expanding splats)
    after checking `attr.getType().tryGetNumElements()` is present and in
    `[0, 4096]` (`kMaxConstantIntsElements`), reserving the output vector and
    copying `attr.getValues<llvm::APInt>()` in row-major order into
    `std::optional<std::vector<int64_t>>`. Unsigned types use `getZExtValue()`
    (bailing out to `std::nullopt` if `getActiveBits() > 63`) and
    signed/signless types use `getSExtValue()` (bailing out on 0-bit types or
    `getBitWidth() > 64 && getSignificantBits() > 64`); overflowing shape
    products and `> 4096`-element tensors also bail out cleanly to
    `std::nullopt`. Because `m_Constant` does not check rank, an unranked
    operand (`tensor<*xi32>`) backed by an N-D constant returns its flattened
    elements rather than `None`, matching upstream C++ verifiers.
*   **Z3 Lowering**: Allocates a shared `optional[list[int]]` input per operand
    (`constant_ints_map`). Because dialect constant ops (e.g.
    `tfl.pseudo_const`) allow unranked or dynamic result types, Z3 ties
    `is_some(c) ⇒ Length(val(c)) == prod(x.shape)` (1 for 0-D scalars) only when
    `x` has a fully static shape for ranks up to the `len(x.shape)` bound
    (default 6; higher-rank static constants aren't length-tied), leaving length
    unconstrained otherwise. For rank ≥ 2, the product tie is nonlinear (NIA);
    if sampling ops like `tfl.pad` slows down, the first lever is bounding
    `len(paddings.shape)` / `max(paddings.shape)`.

For both `clover.constant_int` and `clover.constant_ints`, `Z3InputGenerator`
records and exports constant-operand variable provenance via
`generator.constant_operand_sources` (`Mapping[str, ConstantOperandSource]`).
Keyed by Z3 variable name (`constant_int_0`, `constant_ints_0`, ...), each
record captures `kind` (`ConstantOperandKind.INT` or `ConstantOperandKind.INTS`)
and `member_name` (e.g. `'filter'`) when the operand originates from
`clover.get_instance_member` on the verified op instance (including through
inlined helper calls), or `None` for non-member expressions.

### 5. Verifier Assertion Recording (`assert_verifier=False`)

To support negative fuzz testing and invalid sample generation (where inputs are
synthesized to intentionally violate specific verifier assertions),
`Z3InputGenerator` supports `assert_verifier=False`:

*   **Structural and domain constraints** (types, enum values, sequence
    structural invariants, loop bounds) continue to be asserted on
    `self.solver`, ensuring all generated samples remain well-formed inputs.
*   **Path-guarded assertions** (`clover.assert_`) are folded with active path
    conditions as `z3.Implies(guard, condition)` and recorded in order in
    `generator.verifier_assertions`.
*   **Incremental element access preconditions** (`clover.get_element`)
    preceding each assertion are recorded in `generator.assertion_preconditions`
    index-aligned with `verifier_assertions`. Because pending bounds are
    transferred and cleared at each assertion, slice `k` contains only bounds
    evaluated between assertion `k - 1` and `k`; a negative query targeting
    assertion `k` must conjoin `assertion_preconditions[0..k]`.
*   **Trailing element access bounds** evaluated after the last assertion are
    flushed directly to `self.solver`.

### 6. Module Resolution, Prefix Lowering, and Isolation

To enable modular dialect verifier suites without duplicating shared helper
logic across files, Clover supports user-defined `.clover` module imports
managed by Bazel build rules and resolved at compile time.

*   **Build Integration (`clover_library` and `_clover_verifier_gen`)**:
    `clover_library` packages `.clover` files and propagates module mappings via
    `CloverLibraryInfo` (`modules` depset of `struct(module_name, file)` and
    `transitive_files`). The generator rule `_clover_verifier_gen` extracts all
    transitive dependencies and passes `--clover_module=name=path` flags to
    `cloverc`. In addition, `_clover_verifier_gen` passes
    `--clover_ignore_environment` and `--clover_no_implicit_search`. This
    guarantees complete build hermeticity: ambient environment variables
    (`CLOVERPATH`) cannot affect output, and undeclared files in workspace
    directories cannot be accidentally imported.
*   **Deterministic Module Resolution**: When an `import <name>` statement is
    encountered in `cloverc`:
    1.  *Built-in modules* (`clover`, `broadcast`): Take precedence and resolve
        to bundled standard library sources. Built-in modules cannot be
        shadowed.
    2.  *Explicit `--clover_module` mappings*: Looked up in
        `CompilationContext.module_map`. Ambiguous mappings (same name mapped to
        multiple distinct paths) are rejected.
    3.  *Root file's directory (like `sys.path[0]`)*: Sibling files in the
        directory of the root verifier file being compiled, derived from
        `CompilationContext.src_path` (which tracks the real un-normalized path
        as opened on disk, distinct from `ctx.src_filename` which is normalized
        for display and sandbox-independent debug locations). This directory is
        computed once in `translate_verifier_module` and placed first in
        `search_paths`, ensuring that module resolution is independent of import
        order and consistent with the name-keyed module cache. Helper modules in
        other directories use `--clover_path` or `CLOVERPATH`.
    4.  *CLI search paths (`--clover_path`)*: Evaluated in flag order.
    5.  *Environment search paths (`CLOVERPATH`)*: Evaluated in path order after
        `--clover_path`. Ignored if `--clover_ignore_environment` is passed.
    6.  *Not found*: If unmatched, reports a compile error listing all candidate
        locations in order (or `searched: --clover_module only` when
        `--clover_no_implicit_search` is set). Within search directories (steps
        4–5), the first match wins, and shadowed candidates are logged at
        `vlog(1)`. Circular import chains and disallowed import forms
        (`from ... import ...`, `import a, b`, `import ... as ...`) are rejected
        with compile-time errors. In addition, physical file identity is tracked
        in `GlobalContext.module_files` keyed by `os.path.realpath`, preventing
        a single file from being imported under multiple distinct module names.
*   **Single-Module MLIR Lowering & Symbol Isolation**: Each imported module is
    parsed and compiled exactly once into `GlobalContext.modules`.
    *   **Function Prefixing and Standard Library Isolation**: Top-level
        functions in all imported modules—including the built-in `clover` and
        `broadcast` modules—are emitted into the main MLIR module with a
        distinct symbol prefix derived from the module path using `::`
        separators (`module_symbol_prefix`, e.g.
        `@"tfl_helpers::is_1d_or_unranked"` and `@"clover::dims_compatible"`)
        and marked with `sym_visibility = "private"`. Call sites
        (`module.fn(...)`) lower directly to
        `clover.call @"<prefix>::<fn>"(...)`. Using `::` delimiters rather than
        `_` prevents symbol collisions between nested module paths (e.g.,
        `a.b.c`), flat module paths with underscores (`a_b.c`), and root symbols
        (`a_b_c`), while ensuring that stdlib functions never collide with
        same-named functions in the root file.
    *   **Constant Localization**: Clover employs a two-tiered representation
        for module-level constants:
        1.  *Scalar primitives* (`int`, `bool`, `str`): These store their
            evaluated Python value directly in `ResolvedNode.constant_value`.
            They are freshly materialized at each use site via
            `ir_utils.emit_constant` (`clover.literal`), preventing redundant
            global SSA references across function boundaries.
        2.  *Composite and type constants* (`type_meta`, static `list[...]`):
            These carry `constant_value = NOT_CONSTANT` and hold their top-level
            module SSA operation (`clover.get_global_symbol`,
            `clover.get_scoped_member`, or `clover.list`) in
            `ResolvedNode.value`. Because `func.func` regions are
            `IsolatedFromAbove` in MLIR, these values cannot be referenced
            directly from within function bodies. Instead, `try_localize_value`
            (and `value_resolver.localize_value`) clones or recreates the SSA
            operation directly within the caller's active block on first access,
            caching the localized SSA value for subsequent uses in that block.
    *   **Last-Binding-Wins and Safe Redefinition**: Redefining a function or
        rebinding an import or constant name within the same module adheres to
        Python's last-binding-wins semantics, and the compiler issues a warning
        (`logging.warning`) on module-scope rebinding. When a function is
        redefined, earlier `func.func` operations are not erased (which would
        cause undefined behavior due to dangling MLIR Python binding
        references); instead, they are renamed to private, unreachable symbols
        (`<name>.__shadowed_<N>`). Call sites bind to the final symbol name, and
        `symbol-dce` (as part of the `--clover-cleanup` optimization pipeline)
        during optimization removes the shadowed operations.
    *   **Reserved Namespace Validation**: Module names cannot use reserved C++
        namespace names (`detail`, `llvm`, `mlir`, `std`) in any dotted segment,
        nor match the first segment of the target C++ namespace in their root
        component, preventing collisions with C++ library headers and enclosing
        namespaces.
*   **Emitter Independence & ODR Collision Avoidance**: Because imported
    functions and constants are fully lowered into the single MLIR module during
    `cloverc` translation:
    *   `cpp_emitter` generates all helper functions into the anonymous
        namespace in `<target>.cc`. Contiguous runs of helper functions
        originating from an imported module (identified by the `clover.module`
        attribute or `::` in their symbol name) are wrapped in nested
        `namespace <cpp_ns> { ... }` blocks using an inner `builtin.ModuleOp` to
        isolate symbol tables. To avoid relative shadowing and lookup ambiguity
        across nested namespaces, every helper call site is emitted fully
        qualified from the root target namespace as
        `::<target_ns>::<module_ns>::<fn>` (or `::<target_ns>::<fn>` for root
        helpers). The exported header (`<target>.h`) exposes strictly the public
        `verify_*` verifier declarations. No module-map flags are required for
        C++ emission, and helper symbols never leak across translation units,
        preventing one-definition-rule (ODR) collisions.
    *   `z3_emitter` inlines and unrolls `@"<prefix>::<fn>"` functions directly
        from the module's `function_ops`, requiring no separate module-map flags
        or auxiliary solvers. `cloverc` attaches a `clover.module` string
        attribute holding the canonical dotted module name to `func.func`
        operations emitted from imported modules, allowing
        `LoopBoundResolver.loop_location` in `z3_emitter` to key untraceable
        loops in imported modules by `<module_name>:<line>` while preserving
        `<stem>:<line>` keys for root-file loops (and rejecting location-key
        collisions across different source files or modules while allowing
        same-file, same-line loops to share a key).
*   **Structural Separation**: Imported modules allow only a leading docstring,
    `FunctionDef`, compile-time constant `Assign`/`AnnAssign`, and top-level
    `Import` statements. They reject any class definition (`ast.ClassDef`, not
    just `clover.Verifier` subclasses) as well as executable top-level
    statements (such as `assert`, `if`, or `for`). Verifier classes must reside
    in root verifier source files compiled by `clover_verifier_library`,
    ensuring libraries remain pure collections of functions and constants.

--------------------------------------------------------------------------------

## C++ Emitter

`cpp_emitter/` compiles Clover IR into standalone C++17 op verifiers via
MLIR's `emitc` dialect and `mlir-translate --mlir-to-cpp`.

### 1. Two-Stage EmitC Pipeline

1.  **Clover IR to EmitC (`cpp_emitter_lib.py`):** `emit_cpp` resolves target
    and helper namespaces, analyzes fallible helpers, emits `#include`
    directives, and translates each helper and verifier `func.func` through
    `CppEmitter`'s `@register_visitor` dispatchers in `cpp_emitter_lib.py`
    (delegating to sibling helper modules `builtins.py`, `control_flow.py`,
    `emitc_utils.py`, `formatting.py`, `member_access.py`, `namespaces.py`,
    `prologue.py`, `sequences.py`, and `verbatim.py`).
2.  **EmitC to Formatted C++17 (`cpp_emitter.py`, `namespaces.py`):** The CLI
    driver serializes the `emitc` module (with debug info) and translates it via
    `mlir-translate --mlir-to-cpp --allow-unregistered-dialect` to produce the
    `.cc` file, calls `namespaces.emit_cpp_header` for the companion `.h`
    declarations, and `clover_verifier_library` formats both outputs with
    `clang-format -style=Google`.

### 2. Verifier Prologue Guards (`prologue.py`)

Generated verifiers (`verify_<dialect>_<Op>`) may be invoked on unverified IR
before TableGen's `verifyInvariants` runs (see [Upstream Verifier
Bugs](#upstream-verifier-bugs)). `populate_struct_metadata` reads
`clover.declare_struct` metadata once per translation, and
`emit_verifier_prologue` emits safety guards before any user `assert` runs:

*   **Result and operand counts (`emit_count_guard`):** Checks exact or minimum
    counts (`getNumResults()`, `getNumOperands()`).
*   **Segment size attributes (`emit_segment_sizes_guard`):** Validates
    `operandSegmentSizes` and `resultSegmentSizes` (`DenseI32ArrayAttr` presence,
    length, non-negativity, and sum) on `AttrSizedOperandSegments` /
    `AttrSizedResultSegments` ops.
*   **ODS group size guards (`emit_group_sizes_guard`):** Ensures required
    single-element groups have `size() == 1` and optional groups have `size()
    <= 1` so `begin()` dereferences never trap.
*   **Attribute presence and constraints (`emit_attr_guards`):** Checks required
    attribute presence and validates integer widths/signedness, float formats,
    `StringAttr` / string-enum `allowed_values`, `DenseArrayAttr`, and
    `DenseIntElementsAttr` / `ElementsAttr` constraints.
*   **Operand/result type guards (`_emit_member_type_guard` /
    `_value_type_guard_spec`):** Reads values via untyped `getODSOperands(i)` /
    `getODSResults(i)` and validates each `!clover.value<T>` inner type before
    any `llvm::cast` (including `llvm::isa<mlir::TensorType>` /
    `mlir::ShapedType`, `isSignlessInteger(1)` for `bool`,
    `llvm::isa<mlir::clover::StringType>` for `str`, integer/float/extended
    float predicates, `mlir::ComplexType` with element-type checks, and
    `mlir::quant::QuantizedType`), never calling unchecked ODS `get<Name>()`
    getters.

### 3. Validated Verbatim Emission (`verbatim.py`)

Several MLIR verifier idioms cannot be expressed directly as structured EmitC
ops (streaming `emitOpError() << ...`, range-`for` element guards, braced
initializer assignments, and early `return` statements). All `emitc.verbatim`
emissions route through `verbatim.py` helpers (`emit_via_format_string`,
`emit_guard_return_error`, `emit_guard_return_stream`,
`emit_for_each_guard_return_error`, `emit_braced_init_assign`, and
`escape_cpp_string`), which enforce matching `{}` placeholders and C++
string-literal escaping.

### 4. Fallible Helper Analysis & Op-Receiver Threading

Before translating functions, `_analyze_fallible_helpers` computes a fixed point
over the helper call graph:

*   Any helper that directly executes `clover.assert_` or transitively calls a
    fallible helper is marked *fallible*.
*   `None`-returning fallible helpers lower to `mlir::LogicalResult`;
    value-returning fallible helpers lower to `mlir::FailureOr<T>`.
*   When the module contains verifiers with an op receiver, any fallible helper
    without an explicit op receiver receives a synthetic leading `auto` op
    parameter (`needs_op_arg`) so inner assertions can report diagnostics via
    `op.emitOpError(...)`.

### 5. Namespaces, Helper Isolation, and Conditional Includes

*   The entire `target_namespace` body (both the anonymous helper namespace and
    the public `verify_<dialect>_<Op>` functions) is wrapped in
    `// NOLINTBEGIN(readability/fn_size)` ... `//
    NOLINTEND(readability/fn_size)`.
*   All helper functions are emitted inside an anonymous `namespace { ... }` in
    the `.cc` file (with nested namespaces for imported `.clover` libraries via
    an inner `builtin.ModuleOp` to isolate symbol tables), preventing ODR
    collisions across translation units.
*   `_emit_includes` walks all ops (including nested `scf.if` and `scf.for`
    regions) and includes optional headers (`raw_ostream.h`, `QuantTypes.h`,
    `Diagnostics.h` / `Location.h`, `Matchers.h`, and
    `testing/differential/mutation_hook.h`) only when referenced.

### 6. Diagnostics and Mutation Hooks (`formatting.py`)

*   `emit_assert` streams `clover.format` ops used solely as assertion messages
    directly into `emitOpError() << ...` without allocating an intermediate
    `llvm::raw_string_ostream`.
*   With `--emit_assert_notes`, failing assertions attach an
    `mlir::FileLineColLoc` note (and statement snippet when available) via
    `InFlightDiagnostic::attachNote`.
*   With `--emit_mutation_hooks`, each verifier assertion site guards its
    failure return with `clover::testing::ShouldSkipAssert(op_name, site_idx)`
    (configured via `CLOVER_SKIP_ASSERT` `<op>:<site>` entries), and the header
    declares per-op assertion counts for C++ mutation testing; shipped verifiers
    (`emit_mutation_hooks = False`) omit this dependency entirely.

--------------------------------------------------------------------------------

## Clover Optimization Pipeline (`clover-opt`)

Clover IR produced by `cloverc` is optimized prior to C++ code emission using
`clover-opt` with the `--clover-cleanup` pipeline.

The `--clover-cleanup` pipeline runs the following passes in order:

1.  **Common Subexpression Elimination (`cse`)**: Run on nested `func.func`
    operations to deduplicate common Clover expressions, binary/unary
    operations, comparisons, and member accessors within blocks.
2.  **Clover Canonicalization (`clover-canonicalize`)**: Run on nested
    `func.func` operations. This is MLIR's canonicalizer without
    `arith.select`'s default canonicalization patterns (which assume signless
    integers and would rewrite signed `select(%c, 1, 0)` into invalid
    `arith.extui ... -> si64`). It transforms value-only `scf.if` operations
    into `arith.select`, which the C++ emitter lowers to ternary `c ? a : b` and
    the Z3 emitter lowers to `z3.If`.
3.  **Symbol Dead-Code Elimination (`symbol-dce`)**: Run at module scope to
    remove unreferenced private helper functions, including dead functions
    shadowed by subsequent definitions.
