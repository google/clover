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

"""Z3 verifier tests for `BatchMatMulOp`."""

from absl.testing import absltest
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `BatchMatMulOp`."""

  TARGET_OP_CLASSES = ("BatchMatMulOp",)

  def test_batch_matmul_op_z3(self):
    """Tests `BatchMatMulOp` element types, ranks, broadcast batching, contraction, and deduction."""
    bounds = {
        "len(x.shape)": 5,
        "len(y.shape)": 5,
        "len(output.shape)": 5,
        "max(x.shape)": 8,
        "max(y.shape)": 8,
        "max(output.shape)": 8,
    }
    generator = self._cached_generator(
        "tfl.BatchMatMulOp", bounds=bounds, default_bound=4
    )
    members = generator.inputs[0].expr.members
    x_ranked, x_shape = self._tensor_shape(generator, members.x)
    y_ranked, y_shape = self._tensor_shape(generator, members.y)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    x_elem = self._tensor_element_type(generator, members.x)
    y_elem = self._tensor_element_type(generator, members.y)
    out_elem = self._tensor_element_type(generator, members.output)

    # 1. Element type constraints:
    # x and y allowed types: f16, f32, i8.
    for allowed in ("f16", "f32", "i8"):
      self._assert_admits(
          generator, x_elem == self._z3_type_meta(generator, allowed), z3.sat
      )
      self._assert_admits(
          generator, y_elem == self._z3_type_meta(generator, allowed), z3.sat
      )
    # output allowed types: f16, f32, i32.
    for allowed in ("f16", "f32", "i32"):
      self._assert_admits(
          generator, out_elem == self._z3_type_meta(generator, allowed), z3.sat
      )

    # Disallowed input element types: f64, i32.
    self._assert_admits(
        generator, x_elem == self._z3_type_meta(generator, "f64"), z3.unsat
    )
    self._assert_admits(
        generator, x_elem == self._z3_type_meta(generator, "i32"), z3.unsat
    )
    # Disallowed output element types: f64, i64.
    self._assert_admits(
        generator, out_elem == self._z3_type_meta(generator, "f64"), z3.unsat
    )
    self._assert_admits(
        generator, out_elem == self._z3_type_meta(generator, "i64"), z3.unsat
    )

    # Same element type (f32 -> f32).
    self._assert_admits(
        generator,
        z3.And(
            x_elem == self._z3_type_meta(generator, "f32"),
            y_elem == self._z3_type_meta(generator, "f32"),
            out_elem == self._z3_type_meta(generator, "f32"),
        ),
        z3.sat,
    )
    # Integer hybrid: i8 x i8 -> i32 is admitted.
    self._assert_admits(
        generator,
        z3.And(
            x_elem == self._z3_type_meta(generator, "i8"),
            y_elem == self._z3_type_meta(generator, "i8"),
            out_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.sat,
    )
    # Mismatched element type (f32 input with i32 output) is rejected.
    self._assert_admits(
        generator,
        z3.And(
            x_elem == self._z3_type_meta(generator, "f32"),
            out_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.unsat,
    )

    # 2. Rank constraints:
    # Minimum rank >= 2 is admitted.
    self._assert_admits(
        generator,
        z3.And(
            x_ranked, y_ranked, z3.Length(x_shape) >= 2, z3.Length(y_shape) >= 2
        ),
        z3.sat,
    )
    # Rank < 2 is rejected.
    self._assert_admits(
        generator, z3.And(x_ranked, z3.Length(x_shape) < 2), z3.unsat
    )
    self._assert_admits(
        generator, z3.And(y_ranked, z3.Length(y_shape) < 2), z3.unsat
    )

    # Maximum rank <= 5 is admitted, > 5 is rejected.
    self._assert_admits(
        generator,
        z3.And(
            x_ranked, y_ranked, z3.Length(x_shape) <= 5, z3.Length(y_shape) <= 5
        ),
        z3.sat,
    )
    self._assert_admits(
        generator, z3.And(x_ranked, z3.Length(x_shape) > 5), z3.unsat
    )
    self._assert_admits(
        generator, z3.And(y_ranked, z3.Length(y_shape) > 5), z3.unsat
    )

    # 3. Output rank matching:
    # 2D x 2D -> 2D output is admitted.
    x_2d = z3.And(x_ranked, z3.Length(x_shape) == 2)
    y_2d = z3.And(y_ranked, z3.Length(y_shape) == 2)
    out_2d = z3.And(out_ranked, z3.Length(out_shape) == 2)
    out_3d = z3.And(out_ranked, z3.Length(out_shape) == 3)
    self._assert_admits(generator, z3.And(x_2d, y_2d, out_2d), z3.sat)
    self._assert_admits(generator, z3.And(x_2d, y_2d, out_3d), z3.unsat)

    # 4. Matrix multiplication dimensions and contracting check:
    adj_x_val = members.adj_x
    adj_y_val = members.adj_y
    no_adj = z3.And(z3.Not(adj_x_val), z3.Not(adj_y_val))

    # 2x3 * 3x4 -> 2x4 output (without adjoints) is admitted.
    x_2x3 = z3.And(x_ranked, z3_utils.seq_eq(x_shape, [2, 3]))
    y_3x4 = z3.And(y_ranked, z3_utils.seq_eq(y_shape, [3, 4]))
    out_2x4 = z3.And(out_ranked, z3_utils.seq_eq(out_shape, [2, 4]))
    self._assert_admits(
        generator, z3.And(no_adj, x_2x3, y_3x4, out_2x4), z3.sat
    )

    # Contracting dimension mismatch: 2x3 * 4x5 (contraction is 3 vs 4) is rejected.
    y_4x5 = z3.And(y_ranked, z3_utils.seq_eq(y_shape, [4, 5]))
    self._assert_admits(generator, z3.And(no_adj, x_2x3, y_4x5), z3.unsat)

    # Mismatched row dimension: 2x3 * 3x4 -> 5x4 output is rejected.
    out_5x4 = z3.And(out_ranked, z3_utils.seq_eq(out_shape, [5, 4]))
    self._assert_admits(
        generator, z3.And(no_adj, x_2x3, y_3x4, out_5x4), z3.unsat
    )

    # Mismatched col dimension: 2x3 * 3x4 -> 2x5 output is rejected.
    out_2x5 = z3.And(out_ranked, z3_utils.seq_eq(out_shape, [2, 5]))
    self._assert_admits(
        generator, z3.And(no_adj, x_2x3, y_3x4, out_2x5), z3.unsat
    )

    # Transposed lhs: adj_x = True: 3x2 * 3x4 -> 2x4 output is admitted.
    x_3x2 = z3.And(x_ranked, z3_utils.seq_eq(x_shape, [3, 2]))
    self._assert_admits(
        generator,
        z3.And(adj_x_val, z3.Not(adj_y_val), x_3x2, y_3x4, out_2x4),
        z3.sat,
    )
    # adj_x = True contracting mismatch: 3x2 * 4x5 (contraction 3 vs 4) is rejected.
    self._assert_admits(
        generator,
        z3.And(adj_x_val, z3.Not(adj_y_val), x_3x2, y_4x5),
        z3.unsat,
    )
    # adj_x = True row mismatch: 3x2 * 3x4 -> 3x4 (expected row 2) is rejected.
    out_3x4 = z3.And(out_ranked, z3_utils.seq_eq(out_shape, [3, 4]))
    self._assert_admits(
        generator,
        z3.And(adj_x_val, z3.Not(adj_y_val), x_3x2, y_3x4, out_3x4),
        z3.unsat,
    )

    # Transposed rhs: adj_y = True: 2x3 * 4x3 -> 2x4 output is admitted.
    y_4x3 = z3.And(y_ranked, z3_utils.seq_eq(y_shape, [4, 3]))
    self._assert_admits(
        generator,
        z3.And(z3.Not(adj_x_val), adj_y_val, x_2x3, y_4x3, out_2x4),
        z3.sat,
    )
    # adj_y = True contracting mismatch: 2x3 * 4x5 (contraction 3 vs 5) is rejected.
    self._assert_admits(
        generator,
        z3.And(z3.Not(adj_x_val), adj_y_val, x_2x3, y_4x5),
        z3.unsat,
    )
    # adj_y = True col mismatch: 2x3 * 4x3 -> 2x3 (expected col 4) is rejected.
    out_2x3 = z3.And(out_ranked, z3_utils.seq_eq(out_shape, [2, 3]))
    self._assert_admits(
        generator,
        z3.And(z3.Not(adj_x_val), adj_y_val, x_2x3, y_4x3, out_2x3),
        z3.unsat,
    )

    # Both transposed: adj_x = True, adj_y = True: 3x2 * 4x3 -> 2x4 is admitted.
    self._assert_admits(
        generator,
        z3.And(adj_x_val, adj_y_val, x_3x2, y_4x3, out_2x4),
        z3.sat,
    )
    # Both transposed contracting mismatch: 3x2 * 3x4 (contraction 3 vs 4) is rejected.
    self._assert_admits(
        generator,
        z3.And(adj_x_val, adj_y_val, x_3x2, y_3x4),
        z3.unsat,
    )

    # 5. Sample generation:
    self.assertEqual(self._check(generator.solver), z3.sat)
    sample_gen = self._fresh_generator(
        "tfl.BatchMatMulOp", bounds=bounds, default_bound=4
    )
    s1 = sample_gen.next()
    s2 = sample_gen.next()
    self.assertIn("tfl.BatchMatMulOp(", s1)
    self.assertIn("x=", s1)
    self.assertIn("y=", s1)
    self.assertIn("output=", s1)
    self.assertIn("tfl.BatchMatMulOp(", s2)
    self.assertIn("x=", s2)
    self.assertIn("y=", s2)
    self.assertIn("output=", s2)
    self.assertNotEqual(s1, s2)


if __name__ == "__main__":
  absltest.main()
