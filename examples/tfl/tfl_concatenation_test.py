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

"""Z3 verifier tests for `ConcatenationOp`."""

from typing import Any

from absl.testing import absltest
from clover import utils as clover_utils
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `ConcatenationOp`."""

  TARGET_OP_CLASSES = ("ConcatenationOp",)

  def test_concatenation_op_z3(self):
    """Tests `ConcatenationOp` element types, axis, ranks, and dimensions."""
    # Three operands of rank <= 3 keep the nested loops small.
    generator = self._cached_generator(
        "tfl.ConcatenationOp",
        bounds={"len(values.shape)": 3},
        default_bound=3,
    )
    self.assertIn("len(values)", generator.bounds)
    members = generator.inputs[0].expr.members
    values = members.values
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    out_elem = self._tensor_element_type(generator, members.output)

    def value_shape(i: int) -> tuple[Any, Any]:
      """Returns `(has_rank, shape)` for `values[i]`."""
      return self._tensor_shape(generator, values[i])

    two_values = z3.Length(values) == 2
    v0_ranked, v0_shape = value_shape(0)
    v1_ranked, v1_shape = value_shape(1)

    # 1. At least one operand, with supported and matching element types.
    self._assert_admits(generator, z3.Length(values) == 0, z3.unsat)
    for allowed in ("f16", "f8E5M2", "i1", "ui32"):
      self._assert_admits(
          generator,
          z3.And(
              two_values,
              self._tensor_element_type(generator, values[0])
              == self._z3_type_meta(generator, allowed),
          ),
          z3.sat,
      )
    self._assert_admits(
        generator,
        z3.And(
            two_values,
            self._tensor_element_type(generator, values[0])
            == self._z3_type_meta(generator, "f64"),
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            two_values,
            out_elem == self._z3_type_meta(generator, "f32"),
            self._tensor_element_type(generator, values[1])
            == self._z3_type_meta(generator, "i32"),
        ),
        z3.unsat,
    )

    # The TFLite kernel requires no fused activation.
    self._assert_admits(
        generator,
        members.fused_activation_function == z3.StringVal("RELU"),
        z3.unsat,
    )

    # 2. `axis` in `[-rank(output), rank(output))`.
    out_rank_2 = z3.And(out_ranked, z3.Length(out_shape) == 2)
    for axis, expected in ((-3, z3.unsat), (-2, z3.sat), (1, z3.sat)):
      self._assert_admits(
          generator, z3.And(out_rank_2, members.axis == axis), expected
      )
    self._assert_admits(
        generator, z3.And(out_rank_2, members.axis == 2), z3.unsat
    )

    # 3. Ranked operands have the output's rank.
    self._assert_admits(
        generator,
        z3.And(out_rank_2, two_values, v1_ranked, z3.Length(v1_shape) == 1),
        z3.unsat,
    )

    # 4. Output shape deduction: `2x3 ++ 4x3` along axis 0 is `6x3`, and along
    # axis -1 `2x3 ++ 2x5` is `2x8`.
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            two_values,
            v0_ranked,
            v1_ranked,
            z3_utils.seq_eq(v0_shape, [2, 3]),
            z3_utils.seq_eq(v1_shape, [4, 3]),
            out_ranked,
            members.axis == 0,
        ),
        [6, 3],
    )
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            two_values,
            v0_ranked,
            v1_ranked,
            z3_utils.seq_eq(v0_shape, [2, 3]),
            z3_utils.seq_eq(v1_shape, [2, 5]),
            out_ranked,
            members.axis == -1,
        ),
        [2, 8],
    )
    # Mismatched non-axis sizes are rejected, with a ranked or unranked
    # output.
    for output_constraint in (out_ranked, z3.Not(out_ranked)):
      self._assert_admits(
          generator,
          z3.And(
              two_values,
              v0_ranked,
              v1_ranked,
              z3_utils.seq_eq(v0_shape, [2, 3]),
              z3_utils.seq_eq(v1_shape, [2, 4]),
              members.axis == 0,
              output_constraint,
          ),
          z3.unsat,
      )
    # A dynamic `axis` size leaves the output's `axis` size unconstrained.
    self._assert_admits(
        generator,
        z3.And(
            two_values,
            v0_ranked,
            v1_ranked,
            z3_utils.seq_eq(v0_shape, [clover_utils.DYNAMIC_DIM, 3]),
            z3_utils.seq_eq(v1_shape, [4, 3]),
            out_ranked,
            z3_utils.seq_eq(out_shape, [100, 3]),
            members.axis == 0,
        ),
        z3.sat,
    )

    self.assertEqual(self._check(generator.solver), z3.sat)
    self.assertIn(
        "tfl.ConcatenationOp(",
        self._fresh_generator("tfl.ConcatenationOp", default_bound=3).next(),
    )


if __name__ == "__main__":
  absltest.main()
