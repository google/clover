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
    `tensor_ops_diff_test`).

## 1. Clover Verifier Specification (`tensor_ops.clover`)

Each op's shape, rank, attribute, and element-type invariants are expressed once
in Python-subset `.clover` syntax. For example, `CastOp` and `ConcatOp` in
`tensor_ops.clover`:

```python
class CastOp(clover.Verifier, tensor.CastOp):
  """Verifier for `tensor.cast`."""

  def verify(self):
    assert (
        self.source.element_type == self.dest.element_type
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
  // assert (self.source.element_type == self.dest.element_type and tensors_s...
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
bazel run //examples/mlir_tensor:fuzz -- --op=tensor.concat --seed=42
```

`--seed` fixes the sampler's choices within one run; Z3's internal
tie-breaking can still vary between processes, so your samples may differ.

Trimmed output:

```mlir
// Valid sample 1/5 (tensor.concat)
module {
  func.func @main(%arg0: tensor<0xi64>) -> tensor<0xi64> {
    %0 = "tensor.concat"(%arg0) <{dim = 0 : i64}> : (tensor<0xi64>) -> tensor<0xi64>
    func.return %0 : tensor<0xi64>
  }
}

// Valid sample 2/5 (tensor.concat)
module {
  func.func @main(%arg0: tensor<7x?xf32>) -> tensor<7x?xf32> {
    %0 = "tensor.concat"(%arg0) <{dim = 1 : i64}> : (tensor<7x?xf32>) -> tensor<7x?xf32>
    func.return %0 : tensor<7x?xf32>
  }
}
// ... (valid samples 3-5 omitted)

// Invalid sample 1/5 (tensor.concat) -- violates constraint #0: must be variadic of ranked tensor
module {
  func.func @main(%arg0: tensor<*xi64>) -> tensor<0xi64> {
    %0 = "tensor.concat"(%arg0) <{dim = 1 : i64}> : (tensor<*xi64>) -> tensor<0xi64>
    func.return %0 : tensor<0xi64>
  }
}

// Invalid sample 2/5 (tensor.concat) -- violates constraint #1: must be variadic of ranked tensor
module {
  func.func @main(%arg0: tensor<0x1x0xf32>, %arg1: tensor<*xf32>) -> tensor<*xf32> {
    %0 = "tensor.concat"(%arg0, %arg1) <{dim = 5 : i64}> : (tensor<0x1x0xf32>, tensor<*xf32>) -> tensor<*xf32>
    func.return %0 : tensor<*xf32>
  }
}
// ... (invalid samples 3-5 omitted)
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
non-crashing cases). The single intentional divergence (`FINDINGS_TENSOR.md`
#1) is `tensor.concat` with `dim < 0`: upstream `ConcatOp::verify()` checks
`dim >= resultRank` on signed `int64_t` without checking `dim < 0` and crashes
out-of-bounds in `getDimSize(dim)`, whereas Clover rejects negative `dim`
cleanly with `'concatenation dim must be non-negative'`.

## Running All Tests

```bash
bazel test //examples/mlir_tensor/...
```
