# Clover Findings: TensorFlow Lite (`tfl`)

This document catalogs cases where Clover verifiers in
[`tfl_ops.clover`](tfl_ops.clover) improve on upstream TensorFlow Lite (`tfl`)
verifiers. Python Z3 tests live alongside this file in `examples/tfl/`; C++
differential tests (`tfl_*_cc_test.cc`) require TensorFlow's MLIR C++ dialect
libraries and run in internal TensorFlow-integrated builds.

## Constraints upstream doesn't encode

### 1. `tfl.one_hot` has no upstream verifier

*   **Upstream:** `TFL_OneHotOp` (`tfl_ops.td:2461-2489`) doesn't set
    `hasVerifier`, and its ODS constraints restrict only operand kinds. A
    `tfl.one_hot` with an out-of-range `axis`, non-scalar `depth`/`on_value`/
    `off_value`, mismatched element types, or a malformed output shape passes
    `mlir::verify`.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `OneHotOp`): enforces scalar
    operands, the axis range, output rank = indices rank + 1, matching
    `on_value`/`off_value`/`output` element types, and output prefix/suffix
    dimensions. The rules are gathered from three places:
    *   `TF::OneHotOp::verify` (TF dialect, `tf_ops_n_z.cc:196-234`)
    *   the TFLite kernel's `ResizeOutputTensor` (`lite/kernels/one_hot.cc`)
    *   TFL's `TFL_0DTensorOf` scalar convention
*   **Why it matters:** these rules lived only in a *different* dialect's
    verifier and in a runtime kernel. Clover puts them in one place, for TFL IR.
*   **Dynamic dimensions:** the prefix/suffix check runs dimension by dimension,
    skipping only dynamic dimensions (via runtime-length loops). So
    `indices 2x?` with `output 3x?x5` (`axis = -1`) is rejected at verify time,
    while upstream leaves it to the kernel at runtime.
*   **Evidence:** in `tfl_ops_cc_test.cc`,
    `OneHotOpInvalidElementTypes`, `OneHotOpInvalidScalarsAxisAndShapes`, and
    `OneHotOpDynamicPrefixSuffixCompatibility` assert
    `succeeded(mlir::verify(op))` next to the Clover rejection.
    `examples/tfl/tfl_ops_test.py` (`test_one_hot_op_z3`) covers the same cases.

### 2. TFL runtime element-type constraints, enforced at verify time

*   **Upstream:** `TFL_TensorOf<[...]>` constrains ODS only to
    `TensorOf<[AnyType]>` (`tfl_ops.td:110-115`). The listed element types are
    checked later, by `VerifyTflRuntimeConstraints`. For example, `tfl.prelu` on
    `i32` passes `mlir::verify`.
*   **Clover:** `GatherOp`, `OneHotOp`, `PReluOp`, `BatchMatMulOp`,
    `FullyConnectedOp`, `PadOp`, `PadV2Op`, `ReshapeOp`, and `ScatterNdOp`
    enforce the listed element types directly. This is intentionally stricter,
    and it's documented in `tfl_ops.clover`.
*   **Evidence:** In C++, `BatchMatMulOpODSDiagnosticMatching`,
    `ConcatenationOpInvalidElementTypes`, `FullyConnectedOpDiagnosticsMatching`,
    `GatherOpInvalidElementTypes`, `OneHotOpInvalidElementTypes`,
    `PadOpODSDiagnosticMatching`, `PadV2OpODSDiagnosticMatching`,
    `PReluOpInvalidElementTypes`, `ReshapeOpDiagnosticMatching`,
    `ScatterNdOpDiagnosticsMatching`, and `SliceOpInvalidElementTypes` (pairing
    Clover's diagnostic with `VerifyTflRuntimeConstraints`), plus the Z3
    element-type `unsat` checks in `tfl_ops_test.py` and the per-op Z3 test
    suites.

### 10. `tfl.gather` shape rules live only in the TFLite kernel

*   **Upstream:** ODS checks only `rank(params) >= 1` and matching
    `params`/`output` element types, and `GatherOp::verify()`
    (`tfl_ops.cc:1647-1659`) only rejects non-1-D string `params`. A
    `tfl.gather` with an out-of-range `axis` or `batch_dims`, `batch_dims >
    axis`, mismatched batch dimensions, or a malformed output shape passes
    `mlir::verify`. The rules exist only in the TFLite kernel's `Prepare`
    (`lite/kernels/gather.cc:107-140`) and as unchecked `emitError` calls in the
    `BuildGatherOp` builder (`tfl_ops.cc:2459-2538`).
*   **Clover** (`examples/tfl/tfl_ops.clover`, `GatherOp`): enforces all of them at
    verify time, reusing the builder's diagnostics, and checks each output
    dimension against `params.shape[:axis] + indices.shape[batch_dims:] +
    params.shape[axis + 1:]`, skipping only dynamic dimensions.
*   **Evidence:** `GatherOpInvalidShapes` in `tfl_ops_cc_test.cc`
    asserts `succeeded(mlir::verify(op))` next to each Clover rejection.
    `examples/tfl/tfl_ops_test.py` (`test_gather_op_z3`) proves the axis and
    `batch_dims` ranges and deduces output shapes.

### 11. `tfl.strided_slice` index and mask rules live elsewhere

*   **Upstream:** ODS checks matching element types and 1-D
    `begin`/`end`/`strides`, and `StridedSliceOp::verify()`
    (`tfl_ops.cc:5199-5226`) only bounds their lengths by `rank(input)`. A
    `tfl.strided_slice` with `begin`/`end`/`strides` of different lengths, 32 or
    more indices (with an unranked `input`), multiple ellipsis bits, a zero or
    `INT32_MIN` constant stride, or an output rank inconsistent with the
    new-axis and shrink-axis masks passes `mlir::verify`. These rules live in
    the TFLite kernel (`lite/kernels/strided_slice.cc`) and in the TF dialect's
    `VerifyStridedSliceBase` (`tf_ops_n_z.cc:1870-1921`); the rank-6 cap is a
    runtime-only predicate.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `StridedSliceOp`): enforces all of
    them at verify time with the TF dialect's diagnostics, and checks
    `rank(output) == rank(input) + new axes - shrunk axes` when there is no
    ellipsis.
*   **Evidence:** `StridedSliceOpInvalidShapes` and
    `StridedSliceOpConstantStrides` in `tfl_ops_cc_test.cc` assert
    `succeeded(mlir::verify(op))` next to each Clover rejection;
    `examples/tfl/tfl_ops_test.py` (`test_strided_slice_op_z3`) proves the same
    constraints and the output-rank formula.

## Upstream verifier bugs

### 12. `tfl.strided_slice` rejects without a diagnostic

`StridedSliceOp::verify()` (`tfl_ops.cc:5208-5223`) rejects `begin`/`end`/
`strides` longer than `rank(input)` with a bare `failure()`, so `mlir::verify`
fails with no message at all. Clover emits `requires begin, end and strides to
have at most rank(input) (N) elements`. Covered by
`StridedSliceOpDivergesFromUpstream` in `tfl_ops_cc_test.cc`, which
asserts the upstream diagnostic is empty.

### 13. `tfl.concatenation`: unchecked operands

`ConcatenationOp::verify()` (`tfl_ops.cc:1546-1563`) returns early when `output`
is unranked, so operands with different ranks or non-axis dimension sizes (or an
out-of-range `axis`) pass `mlir::verify`. ODS compares only `values[0]` with
`output` (`TFL_SameFirstOperandAndFirstResultElementType`), so a later operand
of another element type passes too, as does any fused activation. The TFLite
kernel (`lite/kernels/ concatenation.cc:127-226`) rejects all of these. Clover
reproduces upstream's checks and diagnostics for a ranked `output`, and adds the
kernel's rules: every operand matches `output`'s element type, the fused
activation is `NONE`, and, for an unranked `output`, every operand agrees with
`values[0]`. Covered by `ConcatenationOpDivergesFromUpstream` in
`tfl_ops_cc_test.cc` and `test_concatenation_op_z3` in
`examples/tfl/tfl_ops_test.py`.

### 14. `tfl.transpose`: unranked crashes and unchecked dynamic shapes

*   **Upstream:** `TransposeOp::verify()` (`tfl_ops.cc`) contains four issues:
    1.  When `input` is unranked and `perm` is constant with a negative entry
        (`perm[i] < 0`), upstream executes `axis += input_type.getRank()`,
        calling `getRank()` on an `UnrankedTensorType` (assert failure in debug
        builds, undefined behavior under `NDEBUG`). When `perm[i] >= perm_rank`
        on an unranked `input`, upstream accepts out-of-range axes (e.g. `perm =
        [0, 5]` on a 2-element perm) because `(input_type.hasRank() && axis >=
        input_type.getRank())` is false.
    2.  Upstream checks `perm` length against `input` rank only when both have
        static shapes (`input_type.hasStaticShape() &&`
        `perm_type.hasStaticShape()`), silently accepting mismatched lengths
        when `input` is ranked with dynamic dimensions.
    3.  Upstream checks `output` shape only when both `input` and `output` have
        static shapes, missing mismatched static dimensions on partially dynamic
        shapes.
    4.  Non-constant `perm` bypasses all output rank and shape checks upstream,
        whereas the kernel requires `rank(output) == rank(input)`.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `TransposeOp`): enforces that `perm`
    elements are in `[-rank, rank)` and canonicalized axes are unique even when
    `input` is unranked; checks `perm` length against `input` rank whenever both
    are ranked; checks `rank(output) == rank(input)` whenever both are ranked;
    and checks output dimensions against permuted input dimensions skipping only
    dynamic dimensions. Upstream reports output mismatches with a single `expect
    output type {expected}, got {output}`; Clover's stricter check (dynamic
    dims, non-constant `perm`) uses per-rank and per-dimension messages instead.
*   **Evidence:** in `tfl_transpose_cc_test.cc`,
    `TransposeOpDivergesFromUpstream` verifies Clover's diagnostics and
    acceptance/rejection decisions next to upstream behavior (with the crash
    case safely omitted from upstream invocation).
    `examples/tfl/tfl_transpose_test.py` (`test_transpose_op_z3`) proves the same
    rank, axis, and shape deduction rules.

### 15. `tfl.slice`: unchecked dynamic shapes, bounds, and output dimensions

*   **Upstream:** `SliceOp::verify()` (`tfl_ops.cc`) contains multiple gaps:
    1.  Upstream checks `begin` and `size` element counts against `input` rank
        only when all three of `input`, `begin`, and `size` have static shapes
        (`input_type.hasStaticShape() && begin_type.hasStaticShape() &&
        size_type.hasStaticShape()`), missing length mismatches when `input` has
        dynamic dimensions or dynamic `begin`/`size`.
    2.  Upstream checks `begin[i] <= dim[i]` and `begin[i] + size[i] <= dim[i]`
        only when both `begin` and `size` are constant AND `input` has a fully
        static shape, missing `begin[i] > dim[i]` when `size` is non-constant or
        on static dimensions of a partially dynamic `input`.
    3.  Upstream never checks `output` rank or dimension sizes (`size[i]` when
        non-negative, or `dim[i] - begin[i]` when `size[i] == -1`), nor does it
        check matching `begin`/`size` element types or 1-D shapes (enforced by
        the TFLite kernel `Prepare` / `CalculateOutputShapeVector` /
        `ValidateSliceAgainstOutput`).
*   **Clover** (`examples/tfl/tfl_ops.clover`, `SliceOp`): enforces matching `begin`
    and `size` element types and 1-D shapes; checks `begin` and `size` lengths
    against `input` rank whenever ranked; checks `begin[i] <= dim[i]` whenever
    `begin` is constant and `dim[i]` is static; checks `begin[i] + size[i] <=
    dim[i]` on static dimensions; enforces `rank(output) == rank(input)`; and
    checks output dimensions against `size[i]` or `input.shape[i] - begin[i]`.
    Upstream `SliceOp::verify()` uses `op.emitError(...)` (no `'tfl.slice' op `
    prefix) for most diagnostics and `emitOpError` only for `begin[i] cannot
    exceed dimension length`; Clover asserts always use `emitOpError`, so the
    full text differs by that prefix.
*   **Evidence:** in `tfl_slice_cc_test.cc`,
    `SliceOpDivergesFromUpstream` verifies Clover's diagnostics and decisions
    across dynamic inputs, non-constant sizes, wrong output ranks, and output
    dimension mismatches. `examples/tfl/tfl_slice_test.py` (`test_slice_op_z3`)
    formally proves rank, element type, bound, and output shape deduction rules.

### 16. `tfl.pack`: ignored operand element types, unranked operand 0, and output checks

*   **Upstream:** `PackOp::verify()` and ODS contain multiple gaps:
    1.  Upstream checks operand compatibility by calling
        `mlir::verifyCompatibleShape(input_type, operand_type)`, which
        explicitly ignores element types (`mlir::verifyCompatibleShape` on
        `Type`). Because `TFL_SameFirstOperandAndFirstResultElementType` only
        compares `values[0]` with `output`, upstream accepts heterogeneous
        operand element types (e.g. `values[0]` is `tensor<2xf32>`, `values[1]`
        is `tensor<2xi32>`, and `output` is `tensor<2x2xf32>`).
    2.  Upstream checks `axis` bounds only against `values[0]`. When `values[0]`
        is unranked (`tensor<*xf32>`), upstream accepts an out-of-range `axis`
        even when `output` is ranked (e.g. `axis = 5` with `output` of type
        `tensor<2x2x3xf32>`). In addition, because `getAxis()` returns
        `uint32_t` for a signless `I32Attr`, upstream formats negative
        out-of-bounds axes as unsigned integers (e.g. `4294967293` for `-3`).
    3.  Upstream never checks `output` rank or dimension sizes (`//
        TODO`), accepting arbitrary output shapes at compile time
        (whereas `pack.cc` `Prepare` in `lite/kernels/pack.cc` computes the
        output shape and calls `ResizeTensor`, and Clover's output-shape checks
        mirror the shape `Prepare` computes).
    4.  Upstream unconditionally indexes `op.getOperand(0)` in
        `TFL_SameFirstOperandAndFirstResultElementType` and in
        `PackOp::verify()` without checking `getNumOperands() > 0`, causing an
        assertion failure or crash on 0 operands.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `PackOp`): enforces that all operands
    match `output`'s element type; validates `axis` bounds against `values[0]`
    or `output`; enforces shape compatibility across ranked operands; validates
    `output` rank (`first_rank + 1`) and dimension sizes (`output.shape[axis] ==
    values_count`, and non-axis dimensions match `values[0]`), mirroring the
    shape that `pack.cc` `Prepare` computes; and checks `len(values) ==
    values_count` before indexing `values[0]`. Output-shape diagnostics are
    kernel-derived (upstream has none), and negative `axis` values are formatted
    as signed integers.
*   **Evidence:** in `tfl_pack_cc_test.cc`,
    `PackOpDivergesFromUpstream` verifies Clover's diagnostics and decisions
    across heterogeneous operand types, unranked `values[0]` axis bounds, output
    dimension mismatches, and 0-operand handling. `examples/tfl/tfl_pack_test.py`
    (`test_pack_op_z3`) formally proves `values_count`, element types, axis
    bounds, shape, and output deduction rules.

### 17. `tfl.split`: ignored result element types, skipped checks on dynamic split dimension and non-constant split_dim

*   **Upstream:** `SplitOp::verify()` and `TFL_SplitOp` in `tfl_ops.td` contain
    multiple gaps:
    1.  Upstream checks output types by calling `VerifySplitOpOutputTypes`,
        which calls `mlir::verifyCompatibleShape(output.getType(),
        expected_output_type)`. Because `verifyCompatibleShape` on `Type` only
        checks shapes and ignores element types, and `TFL_SplitOp` ODS lacks a
        same-element-type trait between `value` and `outputs`, upstream accepts
        heterogeneous or mismatched output element types (e.g. `value` is
        `tensor<4xf32>` and `outputs` are `tensor<2xi32>, tensor<2xi32>`).
    2.  When the `split_dim` dimension of `value` is dynamic
        (`ShapedType::isDynamic(dim_size)`), `SplitOp::verify()` returns
        `success()` early, skipping all output shape and rank verification
        (accepting wrong-rank or mismatched non-split dimensions in outputs).
    3.  When `split_dim` is non-constant (`!split_dim_opt`), `SplitOp::verify()`
        returns `success()` early, skipping all checks including verifying that
        `value` has rank >= 1 and that output ranks match.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `SplitOp`): enforces that all outputs
    have the same element type as `value` (or both are quantized); validates
    `value` rank >= 1; validates that output ranks match `value` rank; verifies
    non-split dimension compatibility even when the split dimension is dynamic;
    and checks output rank compatibility even when `split_dim` is non-constant.
    Upstream `VerifySplitOpOutputTypes` reports output shape mismatches with a
    single `"output #i should be '<expected>' instead got '<actual>'"` message;
    Clover's stricter check (dynamic split dim, non-constant split_dim) uses
    per-rank and per-dimension messages instead.
*   **Evidence:** in `tfl_split_cc_test.cc`,
    `SplitOpDivergesFromUpstream` verifies Clover's diagnostics and decisions
    across mismatched result element types, dynamic split dimensions with
    mismatched outputs, and non-constant `split_dim` with invalid outputs.
    `examples/tfl/tfl_split_test.py` (`test_split_op_z3`) formally proves element
    types, shape deduction, and rank constraints.

### 18. `tfl.split_v`: ignored result element types, skipped size_splits validation, and skipped checks on dynamic split dimension or non-constant operands

*   **Upstream:** `SplitVOp::verify()` and `TFL_SplitVOp` in `tfl_ops.td`
    contain multiple gaps:
    1.  Upstream checks output types by calling `VerifySplitOpOutputTypes`,
        which calls `mlir::verifyCompatibleShape(output.getType(),
        expected_output_type)`. Because `verifyCompatibleShape` on `Type` only
        checks shapes and ignores element types, and `TFL_SplitVOp` ODS lacks a
        same-element-type trait between `value` and `outputs`, upstream accepts
        mismatched output element types (e.g. `value` is `tensor<4xf32>` and
        `outputs` are `tensor<2xi32>, tensor<2xi32>`).
    2.  When `value` is unranked or `split_dim` is non-constant or the
        `split_dim` axis has a dynamic dimension in `value`,
        `SplitVOp::verify()` returns `success()` early before validating
        `size_splits`. Consequently, it accepts invalid `size_splits` with
        elements `< -1` (e.g. `[-2, 2]`) or multiple `-1` values (e.g. `[-1,
        -1]`). Additionally, when `size_splits` is non-constant, upstream
        returns `success()` early without validating static rank or length
        against `num_splits`.
    3.  When the `split_dim` dimension of `value` is dynamic or `split_dim` is
        non-constant, `SplitVOp::verify()` skips all output shape and rank
        verification, accepting wrong-rank outputs or mismatched non-split
        dimensions, as well as mismatched explicit split dimensions.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `SplitVOp`): enforces that all
    outputs have the same element type as `value` (or both are quantized);
    validates `size_splits` is 1-D with length `num_splits`, elements `>= -1`,
    at most one `-1`, and valid sum bounds; validates `split_dim` is 0-D within
    `[-rank, rank)`; verifies output rank and non-split dimension compatibility
    even when the split dimension is dynamic or `split_dim` is non-constant; and
    verifies explicit split dimensions. Upstream `VerifySplitOpOutputTypes`
    reports output shape mismatches with a single `"output #i should be
    '<expected>' instead got '<actual>'"` message; Clover's stricter check
    (dynamic split dim, non-constant operands) uses per-rank and per-dimension
    messages instead.
*   **Evidence:** in `tfl_split_v_cc_test.cc`,
    `SplitVOpDivergesFromUpstream` verifies Clover's diagnostics and decisions
    across mismatched result element types, skipped `size_splits` validation,
    dynamic split dimensions with mismatched outputs, and non-constant
    `split_dim` with invalid outputs. `examples/tfl/tfl_split_v_test.py`
    (`test_split_v_op_z3`) formally proves element types, `size_splits` bounds,
    and output shape deduction rules.

## Diagnostic differences

### 19. `tfl.prelu`: `ResultsBroadcastableShape` result diagnostic omits formatted shape strings

*   **Upstream:** `mlir::OpTrait::impl::verifyCompatibleOperandBroadcast`
    formats the result and broadcasted operand shapes in `result type '<shape>'
    not broadcast compatible with broadcasted operands's shapes '<shape>'`.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `PReluOp`): emits the middle
    substring `"not broadcast compatible with broadcasted operands's shapes"` on
    `broadcast.tensors_broadcastable(self.input, self.alpha, self.output)` until
    runtime formatting of constructed shape strings is supported.
*   **Evidence:** `DynamicOutputShapeIncompatibleRejectedByBothVerifiers` and
    `PReluOpInvalidShapes` in `tfl_prelu_cc_test.cc`.

### 20. `tfl.reshape`: `AreCastCompatible` diagnostic omits constructed expected type; early return on unranked output

*   **Upstream:** `ReshapeOp::verify()` in `tfl_ops.cc` computes `expected_ty`
    via `GetReshapeOutputType` and validates
    `TF::AreCastCompatible({output_ty, expected_ty})`, emitting `"requires
    'output' type <output_ty> to be cast compatible with expected type
    <expected_ty>"`. In addition, when `output` is unranked (`!output_ty`),
    `ReshapeOp::verify()` returns `success()` early before checking
    `AreCastCompatible`, so an unranked `output` with a mismatched element type
    or an input with incompatible non-dynamic constant `shape` is not rejected.
    Furthermore, while `TFL_ReshapeOp` declares
    `DeclareOpInterfaceMethods<InferTypeOpInterface>`, `InferTypeOpInterface`
    sets `verifyWithRegions = 1` (`InferTypeOpInterface.td:128`), so
    `detail::verifyInferredResultTypes` runs as a `verifyRegionTrait` in
    `verifyOnExit` (`verifyRegionInvariants`) after `ReshapeOp::verify()` runs
    in `verifyOnEntrance` (`verifyInvariants`). Because `ReshapeOp::verify()`
    already validates `TF::AreCastCompatible({output_ty, expected_ty})` on all
    ranked outputs, `verifyInferredResultTypes`'s diagnostic (`"inferred type(s)
    ... are incompatible with return type(s) of operation ..."`) is unreachable
    under `mlir::verify(op)`.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `ReshapeOp`): emits `"requires
    'output' type {self.output.type} to be cast compatible with expected type"`
    omitting the trailing constructed `expected_ty` until runtime formatting of
    constructed tensor types is supported, and mirrors upstream's
    early success on unranked `output` within
    `if clover.is_ranked(self.output):`. It also guards `shape_ty_size`
    multiplication against signed `int64` overflow (`# clover:
    upstream-crash(FINDINGS_TFL #20)`), whereas upstream `GetReshapeOutputType`
    multiplies unchecked and can wrap to `0` and divide by zero when deducing a
    `-1` dimension.
*   **Evidence:** `ReshapeOpDiagnosticMatching`, `ReshapeOpDualFaultOrdering`,
    and `ReshapeShapeProductOverflowIsRejected` in `tfl_reshape_cc_test.cc`
    assert compatibility matching and overflow rejection;
    `examples/tfl/tfl_reshape_test.py` (`test_reshape_op_z3`) formally proves
    element types, shape tensor rank, and shape deduction rules.

### 21. `tfl.pad` and `tfl.padv2`: shape, constant padding, and output dimension rules live only in the TFLite kernel

*   **Upstream:** `TFL_PadOp` and `TFL_PadV2Op` in `tfl_ops.td` define TableGen
    ODS traits (`PredOpTrait` for same element type,
    `TFL_OperandHasRankAtMost<0, 5>`, `TFL_OperandHasRank<1, 2>`,
    `TFL_OperandRankEquals1DimOfOperand<0, 1>`, and
    `the first dim size of the padding argument must be at most 5`; plus
    `TFL_OperandHasRank<2, 0>` and same element type for `constant_values` in
    `PadV2Op`). Neither has a C++ `verify()` in `tfl_ops.cc`. Furthermore,
    `TFL_OperandRankEquals1DimOfOperand<0, 1>` gates its check on
    `padding.hasStaticShape()`, so a partially dynamic `padding` like
    `tensor<3x?xi32>` with a 2-D `input` passes ODS verification (and only fails
    if `padding.shape[0] > 5`). Consequently, `mlir::verify` accepts negative
    padding values, paddings where dim 1 != 2, mismatched output ranks, and
    mismatched output dimensions. These validations live solely in the TFLite
    kernel's `Prepare` (`lite/kernels/pad.cc`).
*   **Clover** (`examples/tfl/tfl_ops.clover`, `PadOp`, `PadV2Op`): enforces all ODS
    traits verbatim, plus kernel-derived checks: `padding.shape[1] == 2`,
    `len(output.shape) == len(input.shape)`, non-negative constant paddings
    (`"Pad value has to be greater than equal to 0."`), constant padding element
    count matching input rank
    (`assert len(pad_vals) == 2 * len(self.input.type.shape)`, marked
    `sampler-unviolable` under the Z3 sampler's static-constant schema because
    static constant padding shapes already imply element count equality, but
    essential in real MLIR C++ when constant padding has partially dynamic type
    `tensor<?x2xi32>`), and output dimensions matching `input.shape[i] +
    left_pad + right_pad` (guarded against `int64` addition overflow by an
    assertion also marked `sampler-unviolable` under Z3's bounded sampling
    domain `max_int_attr = 16`).
*   **Evidence:** `PadOpODSDiagnosticMatching` /
    `PadOpKernelDerivedVerification` /
    `PadWithPartiallyDynamicConstantPaddingLengthMismatch` /
    `PadWithInt64PaddingOverflowIsRejected` in `tfl_pad_cc_test.cc` and
    `PadV2OpODSDiagnosticMatching` / `PadV2OpKernelDerivedVerification` /
    `PadV2WithInt64PaddingOverflowIsRejected` in `tfl_pad_v2_cc_test.cc`
    verify both ODS parity, kernel-derived rejection paths, and memory-safety
    guards; `examples/tfl/tfl_pad_test.py` (`test_pad_op_z3`) and
    `examples/tfl/tfl_pad_v2_test.py` (`test_pad_v2_op_z3`) formally prove element
    types, ranks, and constant padding shape deduction rules.

### 22. `tfl.batch_matmul`: `BatchMatMulOp::verify()` validates batch broadcasting and output dimensions but omits the contracting dimension check

*   **Upstream:** `BatchMatMulOp::verify()` in `tfl_ops.cc` checks batch
    broadcasting (`OpTrait::util::getBroadcastedShape`), output rank
    (`std::max(x_rank, y_rank)`), output batch dimensions, and output row/column
    dimensions with `adj_x` / `adj_y`. However, it does not check that the
    contracting (inner) dimensions of `x` and `y` match (e.g. `2x3 * 4x5` passes
    `mlir::verify(op)`). The contracting dimension check lives solely in the
    TFLite kernel's `Prepare` (`lite/kernels/batch_matmul.cc`,
    `TF_LITE_ENSURE_EQ(context, accum_dim_lhs, accum_dim_rhs)`).
*   **Clover** (`examples/tfl/tfl_ops.clover`, `BatchMatMulOp`): enforces all ODS
    runtime type constraints, `verify()` batch broadcast and output dimension
    checks, plus the kernel-derived contracting dimension check:
    `clover.dims_compatible(x_contracting, y_contracting)`.
*   **Evidence:** `BatchMatMulOpODSDiagnosticMatching` and
    `BatchMatMulOpKernelDerivedVerification` in
    `tfl_batch_matmul_cc_test.cc` verify both ODS/C++ parity and the
    contracting dimension rejection path; `examples/tfl/tfl_batch_matmul_test.py`
    (`test_batch_matmul_op_z3`) formally proves element types, ranks, broadcast
    batching, and contracting dimensions.

### 23. `tfl.fully_connected`: `VerifyTflRuntimeConstraints` accepts any tensor type for `bias`, and `FullyConnectedOp::verify()` omits bias size and rank checks

*   **Upstream:** `TFL_FullyConnectedOp` in `tfl_ops.td` defines `$bias` as
    `TFL_TensorOfOrNone<[F32, F16, QI32, QUI32]>:$bias`. Because
    `TFL_TensorOfOrNone` inherits from
    `AnyTypeOf<[TFL_TensorOf<allowedOpTypes>, NoneType]>` where `allowedOpTypes`
    defaults to `[AnyType]`, TableGen's `converter_gen.cc` generates a predicate
    that only checks `llvm::isa<TensorType> || llvm::isa<NoneType>`.
    Consequently, upstream `FullyConnectedOp::VerifyTflRuntimeConstraints`
    accepts any tensor type (such as `tensor<40xi64>`) for `$bias`. In addition,
    `FullyConnectedOp::verify()` in `tfl_ops.cc` checks only that `filter` is
    2-D, `num_input_elements % z_in == 0`, and (for `DEFAULT` weights format)
    `num_output_elements % z_out == 0` and batch count equality. It
    unconditionally dereferences `*op.getOutput().begin()`, causing undefined
    behavior when the output range is empty. Furthermore, when
    `filter.shape[0] == 0` (`z_out == 0`), `num_output_elements % z_out`
    triggers division-by-zero undefined behavior. Upstream also omits bias
    element count validation (`NumElements(bias) == filter.shape[0]`), output
    rank matching under `keep_num_dims`, and flattening to 2-D when
    `keep_num_dims` is false. These checks live only in the TFLite kernel's
    `Prepare` (`lite/kernels/fully_connected.cc` and `UpdateOutputSize`), where
    `PrepareImpl` additionally early-returns when `filter_cols == 0`, skipping
    bias and trailing dimension checks.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `FullyConnectedOp`): narrows
    optional `self.bias` with `isinstance(self.bias.type, tensor)`, enforces the
    documented ODS runtime types (`[f16, f32]` and quantized types), transcribes
    all `FullyConnectedOp::verify()` shape divisibility diagnostics verbatim,
    guards `z_out != 0` and `assert len(self.output) >= 1`, and enforces
    kernel-derived bias element count and `keep_num_dims` output shape deduction
    rules (skipping bias and trailing dimension checks when `filter_cols == 0`
    matching `PrepareImpl`).
*   **Evidence:** `FullyConnectedOpValidConfigurations`,
    `FullyConnectedOpDiagnosticsMatching`,
    `FullyConnectedOpKernelDerivedVerification`, and
    `FullyConnectedOpDualFaultOrdering` in
    `tfl_fully_connected_cc_test.cc` verify both ODS/C++ parity,
    diagnostics matching, dual-fault order, and kernel-derived rejection paths;
    `examples/tfl/tfl_fully_connected_test.py` (`test_fully_connected_op_z3`)
    formally proves element types, filter rank, shape divisibility, bias shape
    constraints, `keep_num_dims`, and model sampling.

### 24. `tfl.scatter_nd`: upstream diagnostic prints `updates.Dims(i)` where `i` is the `shape` index, TableGen emits `1-D` quirk, and loop crashes on `rank(updates) < outer_dims`

*   **Upstream:** In `ScatterNdOp::verify()` in `tfl_ops.cc`, the loop comparing
    trailing dimensions of `shape` and `updates` iterates over `shape_value`
    with index `i`. For `i >= outermost_dim`, the corresponding dimension of
    `updates` is `corresponding_dim = i - outermost_dim + outer_dims`. When a
    mismatch occurs, the diagnostic emitted is: `updates.Dims(i) ==
    updates_type.getDimSize(corresponding_dim), but shape[i] == value`. Notice
    that the first term prints `updates.Dims(i)` where `i` is the index into
    `shape` rather than `corresponding_dim`. In addition, when
    `rank(updates) < outer_dims` (where `outer_dims = rank(indices) - 1`),
    upstream's loop over outer dimensions indexes `updates.Dims(i)` past the end
    of `updates`, crashing with undefined behavior. Furthermore,
    `TFL_ScatterNdOp`'s `TFL_OperandHasAtleastRank<0, 1>` and `<1, 1>` traits
    emit TableGen's quirk message `"failed to verify that operand 0 is 1-D"` and
    `"failed to verify that operand 1 is 1-D"` instead of mentioning "has at
    least rank 1". Finally, the check comparing `output` shape to `shape_value`
    emits: `output shape [output_type.getShape()] must be equal to the value of
    shape shape_value`, which contains MLIR shaped-type attribute formatting.
*   **Clover** (`examples/tfl/tfl_ops.clover`, `ScatterNdOp`): faithfully
    transcribes the upstream diagnostic bug (`f'updates.Dims({i}) ==
    {self.updates.type.shape[corresponding_dim]}, but shape[{i}] == {val}'`) and
    TableGen's `is 1-D` quirk so that error messages match upstream bit-for-bit,
    guards against the out-of-bounds crash with `assert
    len(self.updates.type.shape) >= outer_dims, 'updates rank must be at least
    indices rank - 1'`, and uses substring matching
    (`'] must be equal to the value of shape '`) for the output
    shape check.
*   **Evidence:** `ScatterNdOpValidConfigurations`,
    `ScatterNdOpDiagnosticsMatching`, and `ScatterNdOpDualFaultOrdering` in
    `tfl_scatter_nd_cc_test.cc` verify C++ parity across valid
    configurations, rank and type traits, outer dimension matching, shape
    length, positive shape elements, dual-fault check ordering, and output shape
    checks; `examples/tfl/tfl_scatter_nd_test.py` (`test_scatter_nd_op_z3`) formally
    proves element types, operand ranks, outer dimensions, constant shape
    values, and shape consistency.

## Scope limits in Clover's TFL verifiers

*   **`tfl.gather` (`GatherOp`):** `batch_dims <= axis` is only checked when
    both `params` and `indices` are ranked; when `indices` is unranked, negative
    `batch_dims` cannot be canonicalized against `rank(indices)`.
*   **`tfl.pack` (`PackOp`):** When `values[0]` is unranked and `output` is
    ranked, Clover checks `output` rank, `axis` range, and `output.shape[axis]`
    against `values_count`, but does not cross-check shapes among ranked
    `values[i > 0]` operands.
