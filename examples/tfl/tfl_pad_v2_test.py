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

"""Z3 verifier tests for `PadV2Op`."""

from absl.testing import absltest
from clover import types as clover_types
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import domain
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `PadV2Op`."""

  TARGET_OP_CLASSES = ("PadV2Op",)

  def test_pad_v2_op_z3(self):
    """Tests `PadV2Op` element types, ranks, shape matching, constant paddings, and deduction."""
    bounds = {
        "len(constant_values.shape)": 1,
        "len(input.shape)": 5,
        "len(output.shape)": 5,
        "len(padding.shape)": 2,
        "max(input.shape)": 8,
        "max(output.shape)": 8,
    }
    generator = self._cached_generator(
        "tfl.PadV2Op", bounds=bounds, default_bound=4
    )
    members = generator.inputs[0].expr.members
    in_ranked, in_shape = self._tensor_shape(generator, members.input)
    padding_ranked, padding_shape = self._tensor_shape(
        generator, members.padding
    )
    const_val_ranked, const_val_shape = self._tensor_shape(
        generator, members.constant_values
    )
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    in_elem = self._tensor_element_type(generator, members.input)
    padding_elem = self._tensor_element_type(generator, members.padding)
    const_val_elem = self._tensor_element_type(
        generator, members.constant_values
    )
    out_elem = self._tensor_element_type(generator, members.output)

    # 1. Element type constraints:
    # padding operand must be i32 or i64.
    self._assert_admits(
        generator, padding_elem == self._z3_type_meta(generator, "i32"), z3.sat
    )
    self._assert_admits(
        generator, padding_elem == self._z3_type_meta(generator, "i64"), z3.sat
    )
    self._assert_admits(
        generator,
        padding_elem == self._z3_type_meta(generator, "f32"),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        padding_elem == self._z3_type_meta(generator, "i8"),
        z3.unsat,
    )

    # input element types: f32, f8E4M3FN, f8E5M2, i1, i32, i64, ui8 are admitted.
    for allowed in ("f32", "f8E4M3FN", "f8E5M2", "i1", "i32", "i64", "ui8"):
      self._assert_admits(
          generator, in_elem == self._z3_type_meta(generator, allowed), z3.sat
      )
    # Disallowed input element types: f64, i8.
    self._assert_admits(
        generator, in_elem == self._z3_type_meta(generator, "f64"), z3.unsat
    )
    self._assert_admits(
        generator, in_elem == self._z3_type_meta(generator, "i8"), z3.unsat
    )

    # input, output, and constant_values must have matching element types.
    self._assert_admits(
        generator,
        z3.And(
            in_elem == self._z3_type_meta(generator, "f32"),
            out_elem == self._z3_type_meta(generator, "f32"),
            const_val_elem == self._z3_type_meta(generator, "f32"),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_elem == self._z3_type_meta(generator, "f32"),
            out_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_elem == self._z3_type_meta(generator, "f32"),
            const_val_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.unsat,
    )

    # 2. Rank constraints:
    # input rank <= 5 is admitted.
    self._assert_admits(
        generator, z3.And(in_ranked, z3.Length(in_shape) <= 5), z3.sat
    )
    # input rank > 5 is rejected.
    self._assert_admits(
        generator, z3.And(in_ranked, z3.Length(in_shape) > 5), z3.unsat
    )

    # padding rank must be 2.
    self._assert_admits(
        generator, z3.And(padding_ranked, z3.Length(padding_shape) == 2), z3.sat
    )
    self._assert_admits(
        generator,
        z3.And(padding_ranked, z3.Length(padding_shape) != 2),
        z3.unsat,
    )

    # constant_values must be 0-D (scalar).
    self._assert_admits(
        generator,
        z3.And(const_val_ranked, z3.Length(const_val_shape) == 0),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(const_val_ranked, z3.Length(const_val_shape) > 0),
        z3.unsat,
    )

    # padding dim 0 must equal input rank when both are ranked.
    self._assert_admits(
        generator,
        z3.And(
            in_ranked,
            padding_ranked,
            z3.Length(padding_shape) == 2,
            padding_shape[0] == z3.Length(in_shape),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_ranked,
            padding_ranked,
            z3.Length(padding_shape) == 2,
            padding_shape[0] >= 0,
            padding_shape[1] >= 0,
            padding_shape[0] != z3.Length(in_shape),
        ),
        z3.unsat,
    )

    # 2-D input with partially dynamic padding [3, DYNAMIC_DIM] is admitted
    # because TFL_OperandRankEquals1DimOfOperand gates on hasStaticShape().
    self._assert_admits(
        generator,
        z3.And(
            in_ranked,
            z3.Length(in_shape) == 2,
            padding_ranked,
            z3_utils.seq_eq(
                padding_shape, [3, tfl_ops_test_lib.clover_utils.DYNAMIC_DIM]
            ),
        ),
        z3.sat,
    )

    # padding dim 1 must be 2 (from kernel Prepare).
    self._assert_admits(
        generator,
        z3.And(
            padding_ranked,
            z3.Length(padding_shape) == 2,
            padding_shape[1] == 2,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            padding_ranked,
            z3.Length(padding_shape) == 2,
            padding_shape[1] >= 0,
            padding_shape[1] != 2,
        ),
        z3.unsat,
    )

    # output rank must equal input rank when both are ranked.
    self._assert_admits(
        generator,
        z3.And(
            in_ranked,
            out_ranked,
            z3.Length(out_shape) == z3.Length(in_shape),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_ranked,
            out_ranked,
            z3.Length(out_shape) != z3.Length(in_shape),
        ),
        z3.unsat,
    )

    # 3. Constant padding validation:
    pad_val = generator.get_or_create_constant_ints(members.padding)
    opt_sort = domain.get_or_create_sort_for_type(
        generator,
        clover_types.OptionalType(
            clover_types.ListType(clover_types.DEFAULT_INT_TYPE)
        ),
    )
    self._assert_admits(generator, opt_sort.is_none(pad_val), z3.sat)

    # Negative padding element is rejected.
    # E.g. 1D input [3] with padding [-1, 1].
    in_1d = z3.And(in_ranked, z3_utils.seq_eq(in_shape, [3]))
    pad_neg = z3.And(
        padding_ranked,
        opt_sort.is_some(pad_val),
        z3_utils.seq_eq(opt_sort.val(pad_val), [-1, 1]),
    )
    self._assert_admits(generator, z3.And(in_1d, pad_neg), z3.unsat)

    # Valid padding is admitted.
    # E.g. 1D input [3] with padding [1, 2] -> output [6].
    pad_1_2 = z3.And(
        padding_ranked,
        opt_sort.is_some(pad_val),
        z3_utils.seq_eq(opt_sort.val(pad_val), [1, 2]),
    )
    out_6 = z3.And(out_ranked, z3_utils.seq_eq(out_shape, [6]))
    self._assert_admits(generator, z3.And(in_1d, pad_1_2, out_6), z3.sat)

    # Mismatched output dimension is rejected.
    out_7 = z3.And(out_ranked, z3_utils.seq_eq(out_shape, [7]))
    self._assert_admits(generator, z3.And(in_1d, pad_1_2, out_7), z3.unsat)

    # 4. 2-D input and output dimension deduction:
    # 2x3 input with padding [[1, 1], [2, 2]] -> 4x7 output.
    in_2x3 = z3.And(in_ranked, z3_utils.seq_eq(in_shape, [2, 3]))
    pad_2d = z3.And(
        padding_ranked,
        opt_sort.is_some(pad_val),
        z3_utils.seq_eq(opt_sort.val(pad_val), [1, 1, 2, 2]),
    )
    out_4x7 = z3.And(out_ranked, z3_utils.seq_eq(out_shape, [4, 7]))
    self._assert_admits(generator, z3.And(in_2x3, pad_2d, out_4x7), z3.sat)

    # Mismatched 2D output: 4x8 output is rejected.
    out_4x8 = z3.And(out_ranked, z3_utils.seq_eq(out_shape, [4, 8]))
    self._assert_admits(generator, z3.And(in_2x3, pad_2d, out_4x8), z3.unsat)

    # 5. Sample generation.
    self.assertEqual(self._check(generator.solver), z3.sat)
    sample_gen = self._fresh_generator(
        "tfl.PadV2Op", bounds=bounds, default_bound=4
    )
    s1 = sample_gen.next()
    s2 = sample_gen.next()
    self.assertIn("tfl.PadV2Op(", s1)
    self.assertIn("input=", s1)
    self.assertIn("padding=", s1)
    self.assertIn("constant_values=", s1)
    self.assertIn("output=", s1)
    self.assertIn("tfl.PadV2Op(", s2)
    self.assertIn("input=", s2)
    self.assertIn("padding=", s2)
    self.assertIn("constant_values=", s2)
    self.assertIn("output=", s2)
    self.assertNotEqual(s1, s2)


if __name__ == "__main__":
  absltest.main()
