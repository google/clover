# MLIR `tensor` Dialect Findings & Verification Notes

### 1. Upstream `tensor.concat` negative `dim` out-of-bounds crash

In upstream MLIR (`mlir/lib/Dialect/Tensor/IR/TensorOps.td` and
`TensorOps.cpp`), `tensor.concat` declares `I64Attr:$dim` without a
non-negative attribute constraint. `ConcatOp::verify()` reads
`int64_t dim = getDim()` and checks `if (dim >= resultRank)` without checking
`dim < 0`, then indexes `tensorType.getDimSize(dim)` and `sizes[dim]`, crashing
with an assertion failure / out-of-bounds access whenever `dim < 0` (for
example, `dim = -1 : i64`).

Clover explicitly asserts `self.dim >= 0` (`upstream-crash`) so negative
concatenation dimensions are rejected cleanly with a diagnostic.

### 2. `tensor.bitcast` width checks cover standard widths only

Upstream `tensor.bitcast` accepts any signless, signed, or unsigned integer or
floating-point element type (`AnySignlessInteger`, `AnyFloat`, and so on) and
requires source and destination element types to have equal bitwidths,
including non-standard widths such as `i3`, `i128`, `f80`, or `f128`.

Clover's `tensor_ops.clover` accepts any integer or floating-point element type
(rejecting `index`, `complex`, and `quantized`, like upstream) and always
accepts identical source and destination element types. For differing element
types it compares widths via `bitcast_width`, which enumerates only the
standard MLIR integer widths (1, 2, 4, 8, 16, 32, 64 bits) and the float
formats Clover models. Bitcasts between two *different* element types where
either width is outside that table (for example `i128` to `f128`) are rejected
(`stricter-than-upstream`). The differential corpus does not exercise these
types because the sampler only generates standard widths.
