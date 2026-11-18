# Copyright 2026 The Clover authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Z3 verifier tests for `PackOp`."""

from typing import Any

from absl.testing import absltest
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `PackOp`."""

  TARGET_OP_CLASSES = ("PackOp",)

  def test_pack_op_z3(self):
    """Tests `PackOp` values_count, element types, axis bounds, shapes, and output deduction."""
    # Two operands of rank <= 2 pack into a 3D output tensor while keeping
    # unrolled loop indices in bounds on 2-operand / 2D test shapes.
    generator = self._cached_generator(
        "tfl.PackOp",
        bounds={
            "len(output.shape)": 3,
            "len(values.shape)": 2,
        },
        default_bound=2,
    )
    self.assertIn("len(values)", generator.bounds)
    members = generator.inputs[0].expr.members
    values = members.values
    values_count = members.values_count
    axis = members.axis
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    out_elem = self._tensor_element_type(generator, members.output)

    def value_shape(i: int) -> tuple[Any, Any]:
      """Returns `(has_rank, shape)` for `values[i]`."""
      return self._tensor_shape(generator, values[i])

    two_values = z3.And(values_count == 2, z3.Length(values) == 2)
    v0_ranked, v0_shape = value_shape(0)
    v1_ranked, v1_shape = value_shape(1)
    v0_elem = self._tensor_element_type(generator, values[0])
    v1_elem = self._tensor_element_type(generator, values[1])

    f32_meta = self._z3_type_meta(generator, "f32")
    matching_f32 = z3.And(
        v0_elem == f32_meta, v1_elem == f32_meta, out_elem == f32_meta
    )

    rank2_operands = z3.And(
        two_values,
        v0_ranked,
        v1_ranked,
        z3_utils.seq_eq(v0_shape, [2, 3]),
        z3_utils.seq_eq(v1_shape, [2, 3]),
    )
    valid_pack_axis0_shapes = z3.And(
        rank2_operands,
        axis == 0,
        out_ranked,
        z3_utils.seq_eq(out_shape, [2, 2, 3]),
    )

    # 1. values_count positive constraint and values length match.
    self._assert_admits(generator, values_count <= 0, z3.unsat)
    self._assert_admits(
        generator,
        z3.And(values_count == 2, z3.Length(values) == 1),
        z3.unsat,
    )
    self._assert_admits(generator, two_values, z3.sat)

    # 2. Supported operand element types.
    for allowed in (
        "f32",
        "f8E4M3FN",
        "f8E5M2",
        "i8",
        "i16",
        "i32",
        "i64",
        "ui8",
        "ui32",
    ):
      meta = self._z3_type_meta(generator, allowed)
      self._assert_admits(
          generator,
          z3.And(two_values, v0_elem == meta),
          z3.sat,
      )
    # Quantized element types are admitted.
    self._assert_admits(
        generator,
        z3.And(
            two_values,
            generator.type_meta_sort.is_Quantized(v0_elem),
            generator.type_meta_sort.is_Quantized(v1_elem),
            generator.type_meta_sort.is_Quantized(out_elem),
        ),
        z3.sat,
    )
    # Disallowed element types.
    for disallowed in ("f64", "bf16", "i1"):
      self._assert_admits(
          generator,
          z3.And(
              two_values,
              v0_elem == self._z3_type_meta(generator, disallowed),
          ),
          z3.unsat,
      )

    # 3. Operands pairwise element type compatibility.
    self._assert_admits(
        generator,
        z3.And(
            two_values,
            v0_elem == self._z3_type_meta(generator, "f32"),
            v1_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.unsat,
    )

    # 4. Output element type must match operands.
    self._assert_admits(
        generator,
        z3.And(
            two_values,
            v0_elem == self._z3_type_meta(generator, "f32"),
            v1_elem == self._z3_type_meta(generator, "f32"),
            out_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(two_values, matching_f32),
        z3.sat,
    )

    # 5. Axis bounds on ranked operands and output.
    # For rank-2 operands / rank-3 output: valid axis in [-3, 3).
    out_rank_3 = z3.And(
        two_values,
        z3.Not(v0_ranked),
        out_ranked,
        z3_utils.seq_eq(out_shape, [2, 2, 2]),
    )
    for test_axis, expected in (
        (-4, z3.unsat),
        (-3, z3.sat),
        (2, z3.sat),
        (3, z3.unsat),
    ):
      self._assert_admits(
          generator,
          z3.And(out_rank_3, axis == test_axis),
          expected,
      )
    # With unranked output, axis is validated against operand rank.
    rank2_unranked_out = z3.And(rank2_operands, z3.Not(out_ranked))
    self._assert_admits(
        generator,
        z3.And(rank2_unranked_out, axis == 0),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(rank2_unranked_out, axis == 3),
        z3.unsat,
    )

    # 6. Pairwise operand shape compatibility.
    # Same shapes [2, 3] passes.
    self._assert_admits(
        generator, z3.And(rank2_unranked_out, axis == 0), z3.sat
    )
    # Mismatched shapes [2, 3] and [2, 4] is rejected.
    self._assert_admits(
        generator,
        z3.And(
            two_values,
            v0_ranked,
            v1_ranked,
            z3_utils.seq_eq(v0_shape, [2, 3]),
            z3_utils.seq_eq(v1_shape, [2, 4]),
            axis == 0,
        ),
        z3.unsat,
    )
    # Mismatched ranks (rank 2 and rank 1) is rejected.
    self._assert_admits(
        generator,
        z3.And(
            two_values,
            v0_ranked,
            v1_ranked,
            z3_utils.seq_eq(v0_shape, [2, 3]),
            z3.Length(v1_shape) == 1,
            axis == 0,
        ),
        z3.unsat,
    )

    # 7. Output rank and dimension constraints.
    # Output rank must be operand rank + 1.
    self._assert_admits(
        generator,
        z3.And(
            rank2_operands,
            out_ranked,
            z3.Length(out_shape) == 2,
            axis == 0,
        ),
        z3.unsat,
    )
    # Output shape deduction: packing 2x3 tensors along axis 0 is 2x2x3, and
    # along axis -1 is 2x3x2.
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            two_values,
            v0_ranked,
            v1_ranked,
            z3_utils.seq_eq(v0_shape, [2, 3]),
            z3_utils.seq_eq(v1_shape, [2, 3]),
            out_ranked,
            z3.Length(out_shape) == 3,
            axis == 0,
        ),
        [2, 2, 3],
    )
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            two_values,
            v0_ranked,
            v1_ranked,
            z3_utils.seq_eq(v0_shape, [2, 3]),
            z3_utils.seq_eq(v1_shape, [2, 3]),
            out_ranked,
            z3.Length(out_shape) == 3,
            axis == -1,
        ),
        [2, 3, 2],
    )
    # Axis dimension must equal values_count (2).
    self._assert_admits(
        generator,
        z3.And(
            rank2_operands,
            out_ranked,
            axis == 0,
            z3_utils.seq_eq(out_shape, [3, 2, 3]),  # Mismatched axis dimension
        ),
        z3.unsat,
    )
    # Non-axis dimension mismatch (expected 3 at dim 2, got 5).
    self._assert_admits(
        generator,
        z3.And(
            rank2_operands,
            out_ranked,
            axis == 0,
            z3_utils.seq_eq(out_shape, [2, 2, 5]),
        ),
        z3.unsat,
    )

    # 8. Sample generation produces a satisfiable model.
    self.assertEqual(self._check(generator.solver), z3.sat)
    self.assertIn(
        "tfl.PackOp(",
        self._fresh_generator("tfl.PackOp", default_bound=2).next(),
    )


if __name__ == "__main__":
  absltest.main()
