# Example: Upstream MLIR `tensor` Dialect Verifiers

This directory showcases the complete Clover loop end-to-end on upstream MLIR's
`tensor` dialect:

1.  **Write verifiers in `.clover`** (`tensor_ops.clover`) for `tensor.bitcast`,
    `tensor.cast`, `tensor.concat`, and `tensor.reshape`.
2.  **Generate production C++ verifiers** (`tensor_verifiers.h` and
    `tensor_verifiers.cc`) via `clover_verifier_library(build_cc = True)`.
3.  **Compile and run the generated C++** directly against MLIR's
    `TensorDialect` (`tensor_ops_cc_test`).
4.  **Fuzz valid and constraint-labeled invalid MLIR modules** with Z3
    (`:fuzz`).
5.  **Verify differential agreement against `mlir::verify`** across Z3-generated
    positive, single-fault, and dual-fault corpora (`tensor_ops_z3_test` and
    `tensor_ops_diff_test`), catching an upstream negative-`dim` crash in
    `tensor.ConcatOp::verify()`.
6.  **Fuzz multi-op MLIR DAGs through pass pipelines** (`:graph_fuzz` and
    `:tensor-clover-opt`) using Clover's generic
    `//clover/testing/graph_fuzzer/` infrastructure, wiring
    Z3-synthesized ops together via `tensor` / `arith` adaptation chains and
    emitting JSONL mismatch reports and `.mlir` reproducers.

## 1. Clover Verifier Specification (`tensor_ops.clover`)

Each op's shape, rank, attribute, and element-type invariants are expressed once
in Python-subset `.clover` syntax. For example, `CastOp` and `ConcatOp` in
`tensor_ops.clover`:

```python
class CastOp(clover.Verifier, tensor.CastOp):
  """Verifier for `tensor.cast`."""

  def verify(self):
    assert (
        self.source.type.element_type == self.dest.type.element_type
        and tensors_shapes_compatible(self.source, self.dest)
    ), 'are cast incompatible'
```

And for `tensor.concat`, Clover enforces ranked inputs/result, non-empty
variadic inputs, matching ranks and element types, `0 <= dim < rank`, pairwise
compatible non-concatenated dimensions, and static concatenated-dimension sums:

```python
    # clover: upstream-crash(FINDINGS_TENSOR #1)
    assert self.dim >= 0, 'concatenation dim must be non-negative'
    assert (
        self.dim < rank
    ), 'concatenation dim must be less than the tensor rank'
```

## 2. Generated C++ Verifiers (`tensor_verifiers.h` / `.cc`)

`clover_verifier_library` extracts `TensorOps.td` via `clover-tblgen`, compiles
`tensor_ops.clover` to Clover IR, lowers to EmitC/C++, formats with
`clang-format`, and compiles the resulting `cc_library` against `TensorDialect`:

```bash
bazel build //examples/mlir_tensor:tensor_verifiers
```

Generated header (`tensor_verifiers.h`):

```cpp
namespace mlir::tensor {

LogicalResult verify_tensor_BitcastOp(BitcastOp op);
LogicalResult verify_tensor_CastOp(CastOp op);
LogicalResult verify_tensor_ConcatOp(ConcatOp op);
LogicalResult verify_tensor_ReshapeOp(ReshapeOp op);

}  // namespace mlir::tensor
```

Generated C++ excerpt (`verify_tensor_CastOp` in `tensor_verifiers.cc`):

```cpp
LogicalResult verify_tensor_CastOp(CastOp v1) {
  if (v1->getNumResults() != 1)
    return v1.emitOpError() << "requires one result";
  if (v1->getNumOperands() != 1)
    return v1.emitOpError() << "requires a single operand";
  if (!llvm::isa<TensorType>((*v1.getODSOperands(0).begin()).getType()))
    return v1.emitOpError("source must be a tensor");
  if (!llvm::isa<TensorType>((*v1.getODSResults(0).begin()).getType()))
    return v1.emitOpError("dest must be a tensor");
  // assert (self.source.type.element_type == self.dest.type.element_type and...
  Value v2 = *(v1.getODSOperands(0).begin());
  Type v3 = v2.getType();
  ShapedType v4 = llvm::cast<ShapedType>(v3);
  Type v5 = v4.getElementType();
  Value v6 = *(v1.getODSResults(0).begin());
  Type v7 = v6.getType();
  ShapedType v8 = llvm::cast<ShapedType>(v7);
  Type v9 = v8.getElementType();
  bool v10 = v5 == v9;
  bool v11 = ::mlir::tensor::tensors_shapes_compatible(v2, v6);
  bool v12 = v10 && v11;
  bool v13 = !v12;
  if (v13) {
    LogicalResult v14 = v1.emitOpError("are cast incompatible");
    return v14;
  }
  LogicalResult v15 = success();
  return v15;
}
```

`tensor_ops_cc_test` parses hand-written valid and invalid `tensor.*` MLIR
snippets and asserts that each `verify_tensor_*Op` function agrees with
`mlir::verify`:

```bash
bazel test //examples/mlir_tensor:tensor_ops_cc_test
```

## 3. Generate Valid and Invalid MLIR Fuzz Samples

Run `:fuzz`, a thin wrapper around Clover's generic
`//clover/sampler:fuzz` CLI that binds
`tensor_verifiers.clover.mlir` and `tensor_fuzz_config.json`, on any of the
four verified ops (`tensor.bitcast`, `tensor.cast`, `tensor.concat`, or
`tensor.reshape`):

```bash
bazel run //examples/mlir_tensor:fuzz -- \
  --op=tensor.concat --num_valid=25 --num_invalid=20 --seed=42
```

`--seed` fixes the sampler's choices within one run; Z3's internal
tie-breaking can still vary between processes, so your samples may differ.

Trimmed output (selected valid and relational invalid samples):

```mlir
// Valid sample 2/25 (tensor.concat)
module {
  func.func @main(%arg0: tensor<7x?xf32>) -> tensor<7x?xf32> {
    %0 = "tensor.concat"(%arg0) <{dim = 1 : i64}> : (tensor<7x?xf32>) -> tensor<7x?xf32>
    func.return %0 : tensor<7x?xf32>
  }
}

// Valid sample 9/25 (tensor.concat)
module {
  func.func @main(%arg0: tensor<7xi1>, %arg1: tensor<1xi1>) -> tensor<?xi1> {
    %0 = "tensor.concat"(%arg0, %arg1) <{dim = 0 : i64}> : (tensor<7xi1>, tensor<1xi1>) -> tensor<?xi1>
    func.return %0 : tensor<?xi1>
  }
}
// ... (remaining valid samples omitted)

// Invalid sample 15/20 (tensor.concat) -- violates constraint #14: concatenation dim must be non-negative
module {
  func.func @main(%arg0: tensor<2x6xi64>, %arg1: tensor<?x7xi64>, %arg2: tensor<1x0xi64>, %arg3: tensor<1x5xi64>) -> tensor<0x0xi64> {
    %0 = "tensor.concat"(%arg0, %arg1, %arg2, %arg3) <{dim = -3 : i64}> : (tensor<2x6xi64>, tensor<?x7xi64>, tensor<1x0xi64>, tensor<1x5xi64>) -> tensor<0x0xi64>
    func.return %0 : tensor<0x0xi64>
  }
}

// Invalid sample 17/20 (tensor.concat) -- violates constraint #16: static concatenation size mismatch along non-concatenated dimension
module {
  func.func @main(%arg0: tensor<2x0x6xi1>, %arg1: tensor<1x1x5xi1>) -> tensor<?x1x5xi1> {
    %0 = "tensor.concat"(%arg0, %arg1) <{dim = 2 : i64}> : (tensor<2x0x6xi1>, tensor<1x1x5xi1>) -> tensor<?x1x5xi1>
    func.return %0 : tensor<?x1x5xi1>
  }
}
// ... (remaining invalid samples omitted)
```

## 4. Z3 Model Validation and Differential Check Against `mlir::verify`

`tensor_ops_z3_test` proves every assertion site is non-vacuous and single-fault
violable in Z3, and `tensor_ops_diff_test` synthesizes a 114-sample corpus (64
valid, 41 single-fault, and 9 dual-fault MLIR modules) and compares Clover's C++
verifiers directly against upstream `mlir::verify`:

```bash
bazel test \
  //examples/mlir_tensor:tensor_ops_z3_test \
  //examples/mlir_tensor:tensor_ops_diff_test
```

`tensor_ops_diff_test` output:

```text
[==========] Running 1 test from 1 test suite.
[----------] Global test environment set-up.
[----------] 1 test from GenericDiffHarness
[ RUN      ] GenericDiffHarness.RunCorpus
[----------] Generic Diff Harness: 64 valid, 41 single-fault, 9 dual-fault cases verified across 4 operations.
[       OK ] GenericDiffHarness.RunCorpus (16 ms)
[  PASSED  ] 1 test.
```

Clover agrees with `mlir::verify` on **113 / 114** generated cases (**100%** of
non-crashing cases).

## 5. Multi-Op Graph Fuzzing (`:graph_fuzz` and `:tensor-clover-opt`)

Single-op sampling checks ops in isolation. To exercise multi-op pass pipelines
(such as `--canonicalize --cse`) as well, `:graph_fuzz` connects
`TensorAdapter` (`tensor_adapter.py`) to Clover's dialect-agnostic graph fuzzer
(`//clover/testing/graph_fuzzer/`). It chains Z3-synthesized
`tensor` ops into multi-op `func.func @main` DAGs—bridging shape/dtype
mismatches with `tensor.bitcast`, `tensor.reshape`, `tensor.extract_slice`,
`tensor.empty` + `tensor.concat`, and `arith.*` casts—and executes them through
`:tensor-clover-opt` in `report` mode:

```bash
bazel run //examples/mlir_tensor:graph_fuzz -- \
  --num_graphs=20 \
  --ops_per_graph_min=5 \
  --ops_per_graph_max=10 \
  --negative_leaf_prob=0.1 \
  --report_dir=/tmp/tensor_graph_fuzz/reports \
  --save_interesting_mlir_dir=/tmp/tensor_graph_fuzz/repros \
  --alsologtostderr
```

Two runner presets are configured in `tensor_adapter.py`:

*   `tensor-clover-opt` (default): runs `--clover-verify-tensor --canonicalize --cse --clover-verify-tensor`.
*   `tensor-clover-verify`: runs `--clover-verify-tensor` only (no optimization passes).

Both presets set `TENSOR_CLOVER_VERIFIER_MODE=report`. The
`--clover-verify-tensor` pass in `:tensor-clover-opt` chooses its verifier mode
from the `--clover-verifier-mode` flag, then `TENSOR_CLOVER_VERIFIER_MODE`, and
falls back to `existing` if neither is set:

| Mode       | Behavior on `bitcast`, `cast`, `concat`, `reshape` |
| :--------- | :------------------------------------------------- |
| `existing` | **Default.** Runs only upstream `mlir::verify`; no Clover verification. |
| `clover`   | Runs only the Clover-generated verifiers (other ops still use `mlir::verify`). |
| `compare`  | Runs both and fails the pass on the first disagreement. |
| `report`   | Runs both, keeps upstream's result, and logs each unique disagreement as JSON Lines. |

So running `:tensor-clover-opt` by hand without setting a mode does **no**
Clover verification.

In `report` mode, `:tensor-clover-opt` writes deduplicated verifier
disagreements as JSON Lines (`clover_verifier_report.<pid>.jsonl`) to
`CLOVER_VERIFIER_REPORT_DIR`, or to `TEST_UNDECLARED_OUTPUTS_DIR` when that is
unset. Diagnostics are normalized (whitespace collapsed, digit runs masked as
`#`), so disagreements that differ only in shapes or bitwidths are reported
once.
`:graph_fuzz` saves annotated `.mlir`
reproducers under `{mismatches,crashes,positive_rejections}/`. Replay any saved
`.mlir` reproducer directly in fail-fast `compare` mode:

```bash
TENSOR_CLOVER_VERIFIER_MODE=compare \
  bazel run //examples/mlir_tensor:tensor-clover-opt -- \
  --mlir-disable-threading \
  --mlir-very-unsafe-disable-verifier-on-parsing \
  --clover-verify-tensor \
  --canonicalize \
  --cse \
  --clover-verify-tensor \
  /tmp/tensor_graph_fuzz/repros/crashes/graph_seed_42_neg.mlir
```

When `--negative_leaf_prob > 0`, negative leaves targeting `tensor.concat` with
`dim < 0` can trigger the upstream out-of-bounds crash documented in
[FINDINGS_TENSOR.md](FINDINGS_TENSOR.md) #1 (`compiler_crashes` with a saved
reproducer under `crashes/`). Pass `--ops=tensor.bitcast,tensor.cast,tensor.reshape`
if you want negative-leaf fuzzing without hitting that known upstream crash.

## Findings

Differential verification and spec review documented two findings in
[FINDINGS_TENSOR.md](FINDINGS_TENSOR.md):

1.  **Upstream `tensor.concat` negative `dim` out-of-bounds crash
    (`upstream-crash`)**: Upstream `ConcatOp::verify()` checks
    `dim >= resultRank` on signed `int64_t` without checking `dim < 0`,
    crashing out-of-bounds in `getDimSize(dim)` on negative `dim`; Clover
    rejects cleanly with `'concatenation dim must be non-negative'`.
2.  **`tensor.bitcast` width table (`stricter-than-upstream`)**: For differing
    element types, `bitcast_width` compares widths over standard MLIR integer
    and floating-point widths only, so non-standard mixed-type pairs such as
    `i128` → `f128` are rejected.

## Running All Tests

```bash
bazel test //examples/mlir_tensor/...
```
