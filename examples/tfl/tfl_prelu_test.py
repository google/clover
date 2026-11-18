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

"""Z3 verifier tests for `PReluOp`."""

from absl.testing import absltest
from clover import types as clover_types
from clover import utils as clover_utils
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `PReluOp`."""

  TARGET_OP_CLASSES = ("PReluOp",)

  def test_prelu_op_z3(self):
    """Tests `PReluOp` element types, broadcast shapes, and Z3 properties."""
    # While the TFLite reference kernel broadcasts up to rank 4
    # (`max_bcast_rank = 4` in
    # `tensorflow/lite/kernels/activations.cc:729`),
    # `RuntimeShape::kMaxSmallSize = 6`
    # (`tensorflow/lite/kernels/internal/runtime_shape.h:43`)
    # supports up to 6D `input` tensors and thus 5D `alpha` tensors
    # (`len(alpha.shape) == len(input.shape) - 1 <= 5`), exercised in #6.
    generator = self._cached_generator(
        "tfl.PReluOp",
        bounds={
            "len(alpha.shape)": 5,
            "len(input.shape)": 6,
            "len(output.shape)": 6,
        },
    )
    members = generator.inputs[0].expr.members
    in_ranked, in_shape = self._tensor_shape(generator, members.input)
    alpha_ranked, alpha_shape = self._tensor_shape(generator, members.alpha)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)

    in_elem = self._tensor_element_type(generator, members.input)
    alpha_elem = self._tensor_element_type(generator, members.alpha)
    out_elem = self._tensor_element_type(generator, members.output)
    dyn = z3.Unit(z3.IntVal(clover_utils.DYNAMIC_DIM))

    # 1. Element type constraints and TFL_Quint8 limitation.
    self._assert_admits(
        generator, in_elem == self._z3_type_meta(generator, "f32"), z3.sat
    )
    self._assert_admits(
        generator, generator.type_meta_sort.is_Quantized(in_elem), z3.sat
    )
    for disallowed in ("i32", "f16"):
      self._assert_admits(
          generator,
          in_elem == self._z3_type_meta(generator, disallowed),
          z3.unsat,
      )
    self._assert_admits(generator, alpha_elem != in_elem, z3.unsat)
    self._assert_admits(generator, out_elem != in_elem, z3.unsat)
    for quint8_name in ("quint8", "!tf_type.quint8", "!tfl.quint8"):
      self.assertNotIn(quint8_name, generator.name_to_clover_type)
      with self.assertRaises(ValueError):
        clover_types.parse_clover_type(quint8_name)

    # 2. Valid static shapes and broadcasts: input 1x4x4x3, output 1x4x4x3,
    # with alpha in {1x1x3, 4x4x3, 1x1x1}.
    in_1x4x4x3 = z3.And(
        in_ranked,
        z3_utils.seq_eq(in_shape, [1, 4, 4, 3]),
    )
    out_1x4x4x3 = z3.And(
        out_ranked,
        z3_utils.seq_eq(out_shape, [1, 4, 4, 3]),
    )
    for a0, a1, a2 in ((1, 1, 3), (4, 4, 3), (1, 1, 1)):
      self._assert_admits(
          generator,
          z3.And(
              in_1x4x4x3,
              out_1x4x4x3,
              alpha_ranked,
              z3_utils.seq_eq(alpha_shape, [a0, a1, a2]),
          ),
          z3.sat,
      )

    # 3. Invalid static shapes and broadcasts.
    # Invalid alpha rank: alpha 4x3 (rank 2) against rank-4 input 1x4x4x3.
    self._assert_admits(
        generator,
        z3.And(
            in_1x4x4x3,
            alpha_ranked,
            z3_utils.seq_eq(alpha_shape, [4, 3]),
        ),
        z3.unsat,
    )
    # Invalid broadcast: alpha 1x2x3 against input[1:] = 4x4x3.
    self._assert_admits(
        generator,
        z3.And(
            in_1x4x4x3,
            alpha_ranked,
            z3_utils.seq_eq(alpha_shape, [1, 2, 3]),
        ),
        z3.unsat,
    )
    # Invalid output rank: output 4x4x3 (rank 3) against input 1x4x4x3.
    self._assert_admits(
        generator,
        z3.And(
            in_1x4x4x3,
            out_ranked,
            z3_utils.seq_eq(out_shape, [4, 4, 3]),
        ),
        z3.unsat,
    )
    # Invalid output shape: output 1x4x2x3 against input 1x4x4x3.
    self._assert_admits(
        generator,
        z3.And(
            in_1x4x4x3,
            out_ranked,
            z3_utils.seq_eq(out_shape, [1, 4, 2, 3]),
        ),
        z3.unsat,
    )

    # 4. Dynamic dimensions and unranked operands skip static-shape checks.
    in_1x_dyn_x4x3 = z3.And(
        in_ranked,
        z3_utils.seq_eq(in_shape, [1, clover_utils.DYNAMIC_DIM, 4, 3]),
    )
    out_1x_dyn_x4x3 = z3.And(
        out_ranked,
        z3_utils.seq_eq(out_shape, [1, clover_utils.DYNAMIC_DIM, 4, 3]),
    )
    # Wrong-rank alpha 4x3 is accepted by both upstream and Clover when input
    # has a dynamic dimension (`4x3` is broadcastable with `1x?x4x3` under
    # `ResultsBroadcastableShape`, and `PReluOp::verify()` skips static-shape
    # checks).
    self._assert_admits(
        generator,
        z3.And(
            in_1x_dyn_x4x3,
            out_1x_dyn_x4x3,
            alpha_ranked,
            z3_utils.seq_eq(alpha_shape, [4, 3]),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(z3.Not(in_ranked), z3.Not(alpha_ranked), z3.Not(out_ranked)),
        z3.sat,
    )

    # 5. Partially dynamic broadcast check (`ResultsBroadcastableShape` ODS
    # trait, `tfl_ops.td:2993`): non-broadcastable alpha 1x2x3 against dynamic
    # input 1x?x4x3 is rejected by both upstream `mlir::verify` and Clover via
    # `broadcast.shapes_compatible` / `broadcast.tensors_broadcastable`.
    self._assert_admits(
        generator,
        z3.And(
            in_1x_dyn_x4x3,
            out_1x_dyn_x4x3,
            alpha_ranked,
            z3_utils.seq_eq(alpha_shape, [1, 2, 3]),
        ),
        z3.unsat,
    )

    # 6. Higher-rank broadcast check (up to `len(alpha.shape) <= 5`): for rank-6
    # static input 1x2x3x4x5x6 and rank-5 static alpha, matching/unit
    # dimensions (2x3x4x5x1) are admitted, while mismatches at i = 4
    # (2x3x4x5x7) and i = 3 (2x3x4x8x6) are both rejected.
    in_rank6 = z3.And(
        in_ranked,
        z3_utils.seq_eq(in_shape, [1, 2, 3, 4, 5, 6]),
    )
    out_rank6 = z3.And(
        out_ranked,
        z3_utils.seq_eq(out_shape, [1, 2, 3, 4, 5, 6]),
    )
    self._assert_admits(
        generator,
        z3.And(
            in_rank6,
            out_rank6,
            alpha_ranked,
            z3_utils.seq_eq(alpha_shape, [2, 3, 4, 5, 1]),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_rank6,
            alpha_ranked,
            z3_utils.seq_eq(alpha_shape, [2, 3, 4, 5, 7]),
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_rank6,
            alpha_ranked,
            z3_utils.seq_eq(alpha_shape, [2, 3, 4, 8, 6]),
        ),
        z3.unsat,
    )

    # 7. Z3 property-style proofs:
    # (a) Universal theorem: for any accepted op with static input and output
    # shapes, `output.shape == input.shape`.
    self._assert_admits(
        generator,
        z3.And(
            in_ranked,
            out_ranked,
            z3.Not(z3.Contains(in_shape, dyn)),
            z3.Not(z3.Contains(out_shape, dyn)),
            in_shape != out_shape,
        ),
        z3.unsat,
    )
    # (b) For fixed static input 1x4x4x3 and static alpha, Z3 synthesizes a
    # rank-3 broadcastable alpha shape and proves no non-broadcastable static
    # alpha shape exists.
    synthesized_alpha = self._deduce_output_shape(
        generator,
        alpha_shape,
        in_1x4x4x3,
        alpha_ranked,
    )
    self.assertLen(synthesized_alpha, 3)
    for i, in_dim in enumerate((4, 4, 3)):
      self.assertIn(synthesized_alpha[i], (1, in_dim))
    self._assert_admits(
        generator,
        z3.And(
            in_1x4x4x3,
            alpha_ranked,
            z3.Not(z3.Contains(alpha_shape, dyn)),
            z3.Or(
                z3.Length(alpha_shape) != 3,
                z3.And(alpha_shape[0] != 1, alpha_shape[0] != 4),
                z3.And(alpha_shape[1] != 1, alpha_shape[1] != 4),
                z3.And(alpha_shape[2] != 1, alpha_shape[2] != 3),
            ),
        ),
        z3.unsat,
    )

    self.assertEqual(self._check(generator.solver), z3.sat)


if __name__ == "__main__":
  absltest.main()
