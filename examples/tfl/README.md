# Example: LiteRT (`tfl`) Op Verifiers

This directory showcases Clover, standalone, on 16 real LiteRT (formerly
TensorFlow Lite) `tfl.*` operations (`BatchMatMulOp`, `ConcatenationOp`,
`FullyConnectedOp`, `GatherOp`, `OneHotOp`, `PackOp`, `PadOp`, `PadV2Op`,
`PReluOp`, `ReshapeOp`, `ScatterNdOp`, `SliceOp`, `SplitOp`, `SplitVOp`,
`StridedSliceOp`, and `TransposeOp`).

From the single specification in `tfl_ops.clover` (encoding both ODS and LiteRT
kernel/runtime constraints, with helpers in `tfl_helpers.clover`) and the
checked-in TableGen schema snapshot `tfl_ops_schema.json`, you can:

1.  **Synthesize valid and constraint-labeled invalid `tfl.*` MLIR fuzz
    samples** via Clover's Z3 backend and coverage-guided positive/negative
    samplers.
2.  **Generate production C++ `mlir::LogicalResult` op verifiers** via Clover's
    EmitC/C++ backend.

Compiling those generated C++ verifiers requires TensorFlow's MLIR C++ dialect
headers and libraries, so C++ verifier compilation and differential execution
stay internal (`build_cc = False` here). See
[`FINDINGS_TFL.md`](FINDINGS_TFL.md) for the catalog of upstream LiteRT verifier
gaps, crashes, and diagnostic differences discovered by these specs.

## Schema Provenance

Clover's compiler reads an ODS JSON schema (normally `llvm-tblgen --dump-json`
output for the dialect's `.td` files) to learn each op's operands, results,
attributes, and traits. TFLite's `.td` files live in TensorFlow, which this
build does not depend on, so this example ships a checked-in snapshot instead.

`tfl_ops_schema.json` contains only the TableGen operation signatures, operands,
attributes, and traits needed by the 16 verified ops (all documentation prose
and C++ method bodies stripped).

Derived from TensorFlow's `tfl_ops.td` (Apache-2.0, The TensorFlow Authors) and
regenerated internally from TensorFlow's TableGen targets when the schema
changes.

## 1. Generate Valid and Invalid MLIR Fuzz Samples

Run `:fuzz` on any of the 16 verified TFLite ops (by MLIR op name such as
`tfl.pad` or Clover struct name such as `tfl.PadOp`):

```bash
bazel run //examples/tfl:fuzz -- \
  --op=tfl.pad --num_valid=5 --num_invalid=5 --seed=42
```

`--seed` fixes the sampler's choices within one run; Z3's internal
tie-breaking can still vary between processes, so your samples may differ.

Trimmed output:

```mlir
// Valid sample 1/5 (tfl.pad)
module {
  func.func @main(%arg0: tensor<?x15x4xf8E4M3FN>) -> tensor<*xf8E4M3FN> {
    %const0 = "arith.constant"() <{value = dense<[[4, 3], [9, 11], [1, 0]]> : tensor<3x2xi32>}> : () -> tensor<3x2xi32>
    %0 = "tfl.pad"(%arg0, %const0) : (tensor<?x15x4xf8E4M3FN>, tensor<3x2xi32>) -> tensor<*xf8E4M3FN>
    func.return %0 : tensor<*xf8E4M3FN>
  }
}

// Valid sample 2/5 (tfl.pad)
module {
  func.func @main(%arg0: tensor<*xi32>, %arg1: tensor<*xi64>) -> tensor<15x16x1x16x5xi32> {
    %0 = "tfl.pad"(%arg0, %arg1) : (tensor<*xi32>, tensor<*xi64>) -> tensor<15x16x1x16x5xi32>
    func.return %0 : tensor<15x16x1x16x5xi32>
  }
}
// ... (valid samples 3-5 omitted)

// Invalid sample 1/5 (tfl.pad) -- violates constraint #2: operand #1 must be tensor of 32/64-bit signless integer values
module {
  func.func @main(%arg0: tensor<7x15x4xf8E5M2>, %arg1: tensor<6xf8E4M3FN>) -> tensor<*xf8E4M3FN> {
    %0 = "tfl.pad"(%arg0, %arg1) : (tensor<7x15x4xf8E5M2>, tensor<6xf8E4M3FN>) -> tensor<*xf8E4M3FN>
    func.return %0 : tensor<*xf8E4M3FN>
  }
}

// Invalid sample 2/5 (tfl.pad) -- violates constraint #3: failed to verify that input and output must have same element type
module {
  func.func @main(%arg0: tensor<*xf32>) -> tensor<8x1x4x0x1xi32> {
    %const0 = "arith.constant"() <{value = dense<[0, 6, 14, 13, 1]> : tensor<5xi64>}> : () -> tensor<5xi64>
    %0 = "tfl.pad"(%arg0, %const0) : (tensor<*xf32>, tensor<5xi64>) -> tensor<8x1x4x0x1xi32>
    func.return %0 : tensor<8x1x4x0x1xi32>
  }
}
// ... (invalid samples 3-5 omitted)
```

## 2. Generate C++ Verifiers

Run `:gen_cpp` to print the generated header declaration and C++ verifier
definition for a single op (or pass `--paths_only` to print the generated `.h`
and `.cc` file paths):

```bash
bazel run //examples/tfl:gen_cpp -- --op=tfl.reshape
```

`:gen_cpp` prints `// Header:` and `// Source:` path lines followed by the
extracted header declaration and C++ verifier definition (trimmed):

```cpp
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
// ...

namespace mlir::TFL {

// Header declaration (tfl.ReshapeOp):
LogicalResult verify_tfl_ReshapeOp(ReshapeOp op);

LogicalResult verify_tfl_ReshapeOp(ReshapeOp v1) {
  if (v1->getNumResults() != 1)
    return v1.emitOpError() << "requires one result";
  if (v1->getNumOperands() != 2)
    return v1.emitOpError()
           << "expected 2 operands, but found " << v1->getNumOperands();
  // ...
  // assert self.shape.type.element_type == i32, ('operand #1 must be tensor...
  Value v7 = *(v1.getODSOperands(1).begin());
  Type v8 = v7.getType();
  ShapedType v9 = llvm::cast<ShapedType>(v8);
  Type v10 = v9.getElementType();
  MLIRContext* v11 = v1.getContext();
  Type v12 = parseType(llvm::StringRef("i32"), v11);
  bool v13 = v10 == v12;
  bool v14 = !v13;
  if (v14) {
    LogicalResult v15 = v1.emitOpError(
        "operand #1 must be tensor of 32-bit signless integer values");
    return v15;
  }
  // ...
  LogicalResult v211 = success();
  return v211;
}

}  // namespace mlir::TFL
```

## Running the Tests

To run `demo_test`, the compiler/C++ emitter test (`tfl_ops_test`), and all 16
per-op Z3 verifier test suites for this example:

```bash
bazel test //examples/tfl/...
```
