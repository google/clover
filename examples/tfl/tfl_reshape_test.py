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

"""Z3 verifier tests for `ReshapeOp`."""

from absl.testing import absltest
from clover import types as clover_types
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import domain
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `ReshapeOp`."""

  TARGET_OP_CLASSES = ("ReshapeOp",)

  def test_reshape_op_z3(self):
    """Tests `ReshapeOp` element types, ranks, shape tensor, and element preservation."""
    # Reshape op computes math.prod on input and output shapes; explicit
    # max dimension bounds prevent Z3 non-linear arithmetic solver timeouts.
    bounds = {
        "len(input.shape)": 4,
        "len(output.shape)": 4,
        "len(shape.shape)": 2,
        "max(input.shape)": 8,
        "max(output.shape)": 8,
    }
    generator = self._cached_generator(
        "tfl.ReshapeOp", bounds=bounds, default_bound=4
    )
    members = generator.inputs[0].expr.members
    in_ranked, in_shape = self._tensor_shape(generator, members.input)
    shape_ranked, shape_shape = self._tensor_shape(generator, members.shape)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    in_elem = self._tensor_element_type(generator, members.input)
    shape_elem = self._tensor_element_type(generator, members.shape)
    out_elem = self._tensor_element_type(generator, members.output)

    # 1. Element type constraints:
    # shape operand must be i32.
    self._assert_admits(
        generator, shape_elem == self._z3_type_meta(generator, "i32"), z3.sat
    )
    self._assert_admits(
        generator, shape_elem == self._z3_type_meta(generator, "i64"), z3.unsat
    )
    self._assert_admits(
        generator, shape_elem == self._z3_type_meta(generator, "f32"), z3.unsat
    )

    # input and output must have matching element types.
    self._assert_admits(
        generator,
        z3.And(
            in_elem == self._z3_type_meta(generator, "f32"),
            out_elem == self._z3_type_meta(generator, "f32"),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_elem == self._z3_type_meta(generator, "i32"),
            out_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.sat,
    )
    # When output is ranked, input and output must have matching element types.
    self._assert_admits(
        generator,
        z3.And(
            out_ranked,
            in_elem == self._z3_type_meta(generator, "f32"),
            out_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.unsat,
    )
    # When output is unranked, upstream returns success early, admitting mismatched element types.
    self._assert_admits(
        generator,
        z3.And(
            z3.Not(out_ranked),
            in_elem == self._z3_type_meta(generator, "f32"),
            out_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.sat,
    )

    # 2. `shape` must be 1-D when ranked.
    self._assert_admits(
        generator, z3.And(shape_ranked, z3.Length(shape_shape) == 1), z3.sat
    )
    self._assert_admits(
        generator, z3.And(shape_ranked, z3.Length(shape_shape) != 1), z3.unsat
    )

    # 3. Static shape element count preservation:
    # 2x3 input (6 elements) with 3x2 output (6 elements) is admitted.
    input_2x3 = z3.And(
        in_ranked,
        z3_utils.seq_eq(in_shape, [2, 3]),
    )
    out_3x2 = z3.And(
        out_ranked,
        z3_utils.seq_eq(out_shape, [3, 2]),
    )
    self._assert_admits(generator, z3.And(input_2x3, out_3x2), z3.sat)

    # 2x3 input (6 elements) with 3x3 output (9 elements) is rejected.
    out_3x3 = z3.And(
        out_ranked,
        z3_utils.seq_eq(out_shape, [3, 3]),
    )
    self._assert_admits(generator, z3.And(input_2x3, out_3x3), z3.unsat)

    # 4. Constant shape operand validation:
    shape_val = generator.get_or_create_constant_ints(members.shape)
    opt_sort = domain.get_or_create_sort_for_type(
        generator,
        clover_types.OptionalType(
            clover_types.ListType(clover_types.DEFAULT_INT_TYPE)
        ),
    )
    self._assert_admits(generator, opt_sort.is_none(shape_val), z3.sat)

    # Negative dimension < -1 is rejected: e.g. shape = [-2, 3].
    shape_neg2 = z3.And(
        shape_ranked,
        opt_sort.is_some(shape_val),
        z3_utils.seq_eq(opt_sort.val(shape_val), [-2, 3]),
    )
    self._assert_admits(generator, shape_neg2, z3.unsat)

    # Multiple dynamic dimensions are rejected: e.g. shape = [-1, -1].
    shape_two_neg1 = z3.And(
        shape_ranked,
        opt_sort.is_some(shape_val),
        z3_utils.seq_eq(opt_sort.val(shape_val), [-1, -1]),
    )
    self._assert_admits(generator, shape_two_neg1, z3.unsat)

    # Single dynamic dimension is admitted: e.g. shape = [-1, 2].
    shape_one_neg1 = z3.And(
        shape_ranked,
        opt_sort.is_some(shape_val),
        z3_utils.seq_eq(opt_sort.val(shape_val), [-1, 2]),
    )
    self._assert_admits(generator, shape_one_neg1, z3.sat)

    # Input elements not divisible by shape size with -1 is rejected: e.g. 7 elements with shape [-1, 3].
    in_7 = z3.And(in_ranked, z3_utils.seq_eq(in_shape, [7]))
    shape_neg1_3 = z3.And(
        shape_ranked,
        opt_sort.is_some(shape_val),
        z3_utils.seq_eq(opt_sort.val(shape_val), [-1, 3]),
    )
    self._assert_admits(generator, z3.And(in_7, shape_neg1_3), z3.unsat)

    # Input elements divisible by shape size with -1 is admitted: e.g. 6 elements with shape [-1, 3].
    in_6 = z3.And(in_ranked, z3_utils.seq_eq(in_shape, [6]))
    self._assert_admits(generator, z3.And(in_6, shape_neg1_3), z3.sat)

    # Output rank must match shape length.
    self._assert_admits(
        generator,
        z3.And(
            shape_ranked,
            opt_sort.is_some(shape_val),
            z3_utils.seq_eq(opt_sort.val(shape_val), [3, 2]),
            out_ranked,
            z3.Length(out_shape) == 2,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            shape_ranked,
            opt_sort.is_some(shape_val),
            z3_utils.seq_eq(opt_sort.val(shape_val), [3, 2]),
            out_ranked,
            z3.Length(out_shape) == 3,
        ),
        z3.unsat,
    )

    # Output dimensions must match constant shape dimensions.
    self._assert_admits(
        generator,
        z3.And(
            shape_ranked,
            opt_sort.is_some(shape_val),
            z3_utils.seq_eq(opt_sort.val(shape_val), [3, 2]),
            out_3x2,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            shape_ranked,
            opt_sort.is_some(shape_val),
            z3_utils.seq_eq(opt_sort.val(shape_val), [3, 2]),
            out_ranked,
            z3_utils.seq_eq(out_shape, [2, 3]),
        ),
        z3.unsat,
    )

    # 5. Sample generation.
    self.assertEqual(self._check(generator.solver), z3.sat)
    sample_gen = self._fresh_generator(
        "tfl.ReshapeOp", bounds=bounds, default_bound=4
    )
    s1 = sample_gen.next()
    s2 = sample_gen.next()
    self.assertIn("tfl.ReshapeOp(", s1)
    self.assertIn("input=", s1)
    self.assertIn("shape=", s1)
    self.assertIn("output=", s1)
    self.assertIn("tfl.ReshapeOp(", s2)
    self.assertIn("input=", s2)
    self.assertIn("shape=", s2)
    self.assertIn("output=", s2)
    self.assertNotEqual(s1, s2)


if __name__ == "__main__":
  absltest.main()
