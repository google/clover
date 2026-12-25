# Tutorial: Write Your First Clover Verifier

This walkthrough takes you from a TableGen `.td` op definition to a compiled
C++17 verifier, Z3-synthesized valid and invalid MLIR fuzz samples, and a
differential test against upstream `mlir::verify`—using Clover's upstream MLIR
`tensor` example (`examples/mlir_tensor/`) as a live reference.

## Prerequisites and Fast Inner Loop

Clover requires Linux (`x86_64`), Python 3.12, and a C++17 toolchain.

To verify your checkout works without waiting on the large Z3 corpus tests, run
the fast inner-loop suite first:

```bash
bazel test --test_size_filters=small,medium --test_tag_filters=-requires-network --build_tests_only \
  -- //...
```

> **Tip:** The first uncached open-source build compiles LLVM/MLIR from source.
> Pass `--disk_cache=/path/to/cache` (or add `build --disk_cache=...` to a local
> `user.bazelrc`) so subsequent builds and branches reuse compiled LLVM objects.

## Step 1: Start from Your Dialect's TableGen Schema

Clover reads your dialect's operands, attributes, results, and types directly
from TableGen (`clover-tblgen` dumps the same JSON schema as
`llvm-tblgen --dump-json`). You do **not** have to re-declare op signatures in
Clover—just point `clover_verifier_library` at your `.td` file (or a pre-dumped
`.td.json` snapshot, as in `examples/tfl/`).

For example, upstream MLIR's `tensor.cast` (`TensorOps.td`) declares one tensor
operand (`source`) and one tensor result (`dest`). In Clover, those become
typed SSA value attributes on `self`:

*   `self.source` and `self.dest` have type `value[tensor]` (an `mlir::Value`
    whose MLIR type is `mlir::TensorType`).
*   `t.type.shape` has type `optional[list[int]]` (`None` when unranked;
    `DYNAMIC_DIM` for `?` extents).
*   `t.type.element_type` has type `type_meta` (comparable against `f32`, `i32`,
    etc. or tested with `isinstance(t.type.element_type, int)`).

## Step 2: Write a `.clover` Verifier

Create a `.clover` file and subclass `(clover.Verifier, <dialect>.<Op>)`. Every
verifier implements `def verify(self):` using `assert <cond>, "<message>"`
statements:

```python
"""Clover verifiers for my dialect operations."""

import clover


def tensors_shapes_compatible(a: value[tensor], b: value[tensor]) -> bool:
  """Returns True if `a` or `b` is unranked or their shapes are compatible."""
  return (
      not clover.is_ranked(a)
      or not clover.is_ranked(b)
      or clover.shapes_compatible(a.type.shape, b.type.shape)
  )


class CastOp(clover.Verifier, tensor.CastOp):
  """Verifier for `tensor.cast`."""

  def verify(self):
    assert (
        self.source.type.element_type == self.dest.type.element_type
        and tensors_shapes_compatible(self.source, self.dest)
    ), 'are cast incompatible'
```

For operations with variadic operands, attributes, or runtime loops—like
`tensor.concat` in `examples/mlir_tensor/tensor_ops.clover`—use standard Python
`for` loops, `all(...)`/`any(...)` reductions, and `import clover` helpers:

```python
class ConcatOp(clover.Verifier, tensor.ConcatOp):
  """Verifier for `tensor.concat`."""

  def verify(self):
    for i in range(len(self.inputs)):
      inp = self.inputs[i]
      assert clover.is_ranked(inp), 'must be variadic of ranked tensor'
    assert clover.is_ranked(self.result), 'result #0 must be ranked tensor'
    assert len(self.inputs) > 0, 'concatenation requires at least one input'

    rank = len(self.result.type.shape)
    assert self.dim >= 0, 'concatenation dim must be non-negative'
    assert self.dim < rank, 'concatenation dim must be less than the tensor rank'
```

### Five DSL Rules to Keep in Mind

1.  **Every `assert` needs a message:** `assert cond, "diagnostic"` (plain
    string or f-string) is emitted as `op.emitOpError(...)` in C++.
2.  **Single trailing `return`:** Helper functions must place `return` as their
    final statement (no early `return`, `break`, or `continue`).
3.  **Check rankedness and `DYNAMIC_DIM` explicitly:** Narrow `t.type.shape`
    with `clover.is_ranked(t)` (or `t.type.shape is not None`) before indexing
    it, and use `clover.dims_compatible(d1, d2)` / `clover.is_dynamic_dim(d)`
    rather than raw arithmetic on dimensions that might be `?`.
4.  **Pure helper imports:** Shared helpers live in `.clover` libraries
    (`clover_library`) imported via `import my_helpers`—arbitrary Python
    packages and classes are rejected at compile time.
5.  **Explicit loop bounds for Z3:** Any runtime `for` loop (or runtime
    `all(...)`/`any(...)`) requires a bound when running Z3; use
    `--list_required_bounds` to discover the exact keys.

See [LANGUAGE.md](LANGUAGE.md) for the full quick-reference table and semantics,
and [LIMITATIONS.md](LIMITATIONS.md) for workarounds.

## Step 3: Wire Up `BUILD` with `clover_verifier_library`

Load `clover_verifier_library` from `//clover:build_defs.bzl` and
declare a target pointing to your `.clover` file and TableGen `.td` file:

```python
load(
    "//clover:build_defs.bzl",
    "clover_verifier_library",
)

clover_verifier_library(
    name = "tensor_verifiers",
    build_cc = True,
    clover_src = "tensor_ops.clover",
    op_deps = [
        "@llvm-project//mlir:TensorDialect",
    ],
    op_header = "mlir/Dialect/Tensor/IR/Tensor.h",
    td_deps = [
        "@llvm-project//mlir:TensorOpsTdFiles",
    ],
    td_file = "@llvm-project//mlir:include/mlir/Dialect/Tensor/IR/TensorOps.td",
)
```

`clover_verifier_library` builds three artifacts from one rule:

*   `<name>.clover.mlir`: Compiled and optimized (`clover-opt --clover-cleanup`)
    Clover IR consumed by both C++ and Z3 backends.
*   `<name>.h` and `<name>.cc`: Formatted C++17 verifiers (compiled into the
    `:<name>` `cc_library` when `build_cc = True`).

## Step 4: Build and Call the Generated C++17 Verifier

Build the verifier library and run its C++ unit test:

```bash
bazel build //examples/mlir_tensor:tensor_verifiers
bazel test //examples/mlir_tensor:tensor_ops_cc_test
```

The generated header (`tensor_verifiers.h`) declares one C++17 function per
verifier class inside the dialect's TableGen `cppNamespace`:

```cpp
namespace mlir::tensor {

LogicalResult verify_tensor_BitcastOp(BitcastOp op);
LogicalResult verify_tensor_CastOp(CastOp op);
LogicalResult verify_tensor_ConcatOp(ConcatOp op);
LogicalResult verify_tensor_ReshapeOp(ReshapeOp op);

}  // namespace mlir::tensor
```

Each function is safe to invoke on unverified IR (it checks operand/result
counts and types fallibly before accessing typed getters). You can call it
directly from your dialect's `MyOp::verify()` or adopt Clover op-by-op in tests.

## Step 5: Synthesize Valid and Invalid MLIR Samples with Z3

List the verified operations in a compiled `.clover.mlir` module and generate
coverage-guided valid and single-fault invalid MLIR modules:

```bash
bazel run //examples/mlir_tensor:fuzz -- --list_ops
bazel run //examples/mlir_tensor:fuzz -- \
  --op=tensor.concat --num_valid=5 --num_invalid=5 --seed=42
```

Each invalid sample is labeled with the exact assertion message it violates. To
inspect the Z3 loop bounds required by an op directly, query `z3_emitter`:

```bash
bazel run //clover/z3_emitter:z3_emitter -- \
  --input_file=bazel-bin/examples/mlir_tensor/tensor_verifiers.clover.mlir \
  --op_name=tensor.concat \
  --list_required_bounds
```

## Step 6: Prove Non-Vacuity and Run Differential Verification

Add `clover_z3_test` and `clover_differential_test` alongside your verifier
library:

```python
load(
    "//clover/testing/differential:build_defs.bzl",
    "clover_differential_test",
    "clover_z3_test",
)

clover_z3_test(
    name = "tensor_ops_z3_test",
    diff_config = ":tensor_diff_config.json",
    findings_doc = ":FINDINGS_TENSOR.md",
    verifier_lib = ":tensor_verifiers",
)

clover_differential_test(
    name = "tensor_ops_diff_test",
    dialect_class = "::mlir::tensor::TensorDialect",
    dialect_deps = [
        "@llvm-project//mlir:TensorDialect",
    ],
    diff_config = ":tensor_diff_config.json",
    findings_doc = ":FINDINGS_TENSOR.md",
    op_header = "mlir/Dialect/Tensor/IR/Tensor.h",
    verifier_lib = ":tensor_verifiers",
)
```

Run both checks:

```bash
bazel test \
  //examples/mlir_tensor:tensor_ops_z3_test \
  //examples/mlir_tensor:tensor_ops_diff_test
```

*   **`clover_z3_test`** proves every assertion site in your `.clover` spec is
    non-vacuous (valid inputs exist) and single-fault violable (no dead or
    redundant checks).
*   **`clover_differential_test`** synthesizes valid, single-fault, and
    dual-fault MLIR corpora and runs both Clover's generated C++ verifier and
    upstream `mlir::verify` on every case. When Clover intentionally disagrees
    with upstream (such as catching an upstream crash), annotate the `assert`
    with `# clover: <kind>(<DOC> #<N>)` as described in
    [LANGUAGE.md § Directives and Divergence Annotations](LANGUAGE.md#directives-and-divergence-annotations).

## Next Steps

*   [LANGUAGE.md](LANGUAGE.md): Quick syntax & built-in types reference,
    operators, module imports, and divergence annotations.
*   [LIMITATIONS.md](LIMITATIONS.md): Known DSL and Z3 limitations with
    workarounds.
*   [DESIGN.md](DESIGN.md): Architecture, Z3 type model, loop bounds, and IR
    optimization passes.
*   [testing/differential/DESIGN.md](../testing/differential/DESIGN.md):
    Differential harness pipeline and mutation testing.
*   `examples/mlir_tensor/README.md` and `examples/tfl/README.md`: Complete
    in-tree dialect showcases (including TableGen JSON snapshot workflows).
