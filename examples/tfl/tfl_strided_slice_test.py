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

"""Z3 verifier tests for `StridedSliceOp`."""

from absl.testing import absltest
from clover import types as clover_types
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import domain
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `StridedSliceOp`."""

  TARGET_OP_CLASSES = ("StridedSliceOp",)

  def test_strided_slice_op_z3(self):
    """Tests `StridedSliceOp` element types, index lengths, masks, and rank."""
    bounds = {
        "len(arg1)": 4,
        "len(begin.shape)": 2,
        "len(end.shape)": 2,
        "len(input.shape)": 7,
        "len(output.shape)": 6,
        "len(strides.shape)": 2,
    }
    generator = self._cached_generator("tfl.StridedSliceOp", bounds=bounds)
    self.assertEmpty(generator.required_bounds)
    members = generator.inputs[0].expr.members
    in_ranked, in_shape = self._tensor_shape(generator, members.input)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    index_shapes = [
        self._tensor_shape(generator, members.begin),
        self._tensor_shape(generator, members.end),
        self._tensor_shape(generator, members.strides),
    ]
    begin_ranked, begin_shape = index_shapes[0]
    in_elem = self._tensor_element_type(generator, members.input)
    out_elem = self._tensor_element_type(generator, members.output)

    # 1. Element type constraints.
    for allowed in ("f16", "f32", "i1", "i16", "ui32"):
      self._assert_admits(
          generator, in_elem == self._z3_type_meta(generator, allowed), z3.sat
      )
    self._assert_admits(
        generator, generator.type_meta_sort.is_Quantized(in_elem), z3.sat
    )
    self._assert_admits(
        generator, in_elem == self._z3_type_meta(generator, "f64"), z3.unsat
    )
    for operand in (members.begin, members.end, members.strides):
      self._assert_admits(
          generator,
          self._tensor_element_type(generator, operand)
          == self._z3_type_meta(generator, "i64"),
          z3.unsat,
      )
    self._assert_admits(generator, out_elem != in_elem, z3.unsat)

    # 2. `begin`/`end`/`strides` are 1-D with equal lengths of at most 31 and
    # at most `rank(input)`.
    for ranked, shape in index_shapes:
      self._assert_admits(
          generator, z3.And(ranked, z3.Length(shape) == 1), z3.sat
      )
      self._assert_admits(
          generator, z3.And(ranked, z3.Length(shape) != 1), z3.unsat
      )
    all_ranked = z3.And(*(ranked for ranked, _ in index_shapes))
    self._assert_admits(
        generator,
        z3.And(
            all_ranked,
            index_shapes[0][1][0] == 2,
            index_shapes[1][1][0] == 3,
        ),
        z3.unsat,
    )
    unranked_input = z3.Not(in_ranked)
    for length, expected in ((31, z3.sat), (32, z3.unsat)):
      self._assert_admits(
          generator,
          z3.And(unranked_input, begin_ranked, begin_shape[0] == length),
          expected,
      )
    for length, expected in ((2, z3.sat), (3, z3.unsat)):
      self._assert_admits(
          generator,
          z3.And(
              in_ranked,
              z3.Length(in_shape) == 2,
              begin_ranked,
              begin_shape[0] == length,
          ),
          expected,
      )

    # 3. At most one ellipsis.
    for mask, expected in ((0, z3.sat), (4, z3.sat), (3, z3.unsat)):
      self._assert_admits(generator, members.ellipsis_mask == mask, expected)

    # 4. `rank(input)` plus new axes (mask bits 0-7) is at most 6.
    rank_6_input = z3.And(in_ranked, z3.Length(in_shape) == 6)
    self._assert_admits(
        generator, z3.And(rank_6_input, members.new_axis_mask == 0), z3.sat
    )
    self._assert_admits(
        generator,
        z3.And(
            rank_6_input,
            members.new_axis_mask == 1,
            members.ellipsis_mask == 0,
        ),
        z3.unsat,
    )
    # An ellipsis bit cancels the new axis at the same index.
    self._assert_admits(
        generator,
        z3.And(
            rank_6_input,
            members.new_axis_mask == 1,
            members.ellipsis_mask == 1,
        ),
        z3.sat,
    )

    # 5. Without an ellipsis, `rank(output) == rank(input) + new axes - shrunk
    # axes` over the `len(begin)` specs.
    rank_2_input_with_2_specs = z3.And(
        in_ranked,
        z3.Length(in_shape) == 2,
        begin_ranked,
        begin_shape[0] == 2,
        members.ellipsis_mask == 0,
        out_ranked,
    )
    for new_axis_mask, shrink_axis_mask, expected_rank in (
        (0, 0, 2),
        (0, 1, 1),
        (0, 3, 0),
        (1, 0, 3),
        (1, 1, 3),
        (2, 1, 2),
    ):
      self._assert_admits(
          generator,
          z3.And(
              rank_2_input_with_2_specs,
              members.new_axis_mask == new_axis_mask,
              members.shrink_axis_mask == shrink_axis_mask,
              z3.Length(out_shape) != expected_rank,
          ),
          z3.unsat,
      )
    # Mask bits beyond `len(begin)` do not affect the output rank.
    self._assert_admits(
        generator,
        z3.And(
            rank_2_input_with_2_specs,
            members.new_axis_mask == 0,
            members.shrink_axis_mask == 4,
            z3.Length(out_shape) == 2,
        ),
        z3.sat,
    )

    # 6. Constant `strides` contain neither 0 nor `INT32_MIN`.
    strides_val = generator.get_or_create_constant_ints(members.strides)
    opt_sort = domain.get_or_create_sort_for_type(
        generator,
        clover_types.OptionalType(
            clover_types.ListType(clover_types.DEFAULT_INT_TYPE)
        ),
    )
    self._assert_admits(generator, opt_sort.is_none(strides_val), z3.sat)
    for stride, expected in (
        (1, z3.sat),
        (-2, z3.sat),
        (0, z3.unsat),
        (-2147483648, z3.unsat),
    ):
      self._assert_admits(
          generator,
          z3.And(
              opt_sort.is_some(strides_val),
              z3.Contains(
                  opt_sort.val(strides_val), z3.Unit(z3.IntVal(stride))
              ),
          ),
          expected,
      )

    self.assertEqual(self._check(generator.solver), z3.sat)
    self.assertIn(
        "tfl.StridedSliceOp(",
        self._fresh_generator("tfl.StridedSliceOp", bounds=bounds).next(),
    )


if __name__ == "__main__":
  absltest.main()
