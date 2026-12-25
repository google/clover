# Test Dialect Findings & Verification Notes

### 1. Clover-only domain assertions on synthetic test ops

In `e2e_ops.td`, synthetic test ops (`ArrayAttrsOp`, `BroadcastOp`,
`ConfinedOp` upper bound `non_neg <= 100`, `ConstantOp`, `ConstantIntOp`,
`ElementsOp`,
`MessagesOp`, `OptionalOp`, `PadOp`, `SelectOp`, `ShapeOp`, `SliceShapeOp`,
`StringOp`, `TypedGettersOp`, `VariadicOp`) intentionally omit C++
`hasVerifier = 1` hooks in TableGen so that `e2e_ops.clover` can test Clover's
compiler lowering and verification logic without requiring hand-written C++
verifier methods.

Only TableGen-generated attribute confinements (`ConfinedOp`'s `IntNonNegative`
and `IntPositive`) and type constraints (`TypedGettersOp`'s `1DTensorOf`) are
checked by upstream `mlir::verify`. All other domain assertions in
`e2e_ops.clover` are stricter than upstream.
