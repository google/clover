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

"""Z3 verifier tests for `SliceOp`."""

from absl.testing import absltest
from clover import types as clover_types
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import domain
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `SliceOp`."""

  TARGET_OP_CLASSES = ("SliceOp",)

  def test_slice_op_z3(self):
    """Tests `SliceOp` element types, ranks, bounds, and shape deduction."""
    bounds = {
        "len(begin.shape)": 2,
        "len(input.shape)": 7,
        "len(output.shape)": 6,
        "len(size.shape)": 2,
    }
    generator = self._cached_generator(
        "tfl.SliceOp", bounds=bounds, default_bound=4
    )
    members = generator.inputs[0].expr.members
    in_ranked, in_shape = self._tensor_shape(generator, members.input)
    begin_ranked, begin_shape = self._tensor_shape(generator, members.begin)
    size_ranked, size_shape = self._tensor_shape(generator, members.size)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    in_elem = self._tensor_element_type(generator, members.input)
    begin_elem = self._tensor_element_type(generator, members.begin)
    size_elem = self._tensor_element_type(generator, members.size)
    out_elem = self._tensor_element_type(generator, members.output)

    # 1. Element type constraints.
    for allowed in ("f16", "f32", "i1", "i8", "i32", "i64", "ui8", "ui32"):
      self._assert_admits(
          generator, in_elem == self._z3_type_meta(generator, allowed), z3.sat
      )
    self._assert_admits(
        generator, generator.type_meta_sort.is_Quantized(in_elem), z3.sat
    )
    for disallowed in ("f64", "bf16", "i16"):
      self._assert_admits(
          generator,
          in_elem == self._z3_type_meta(generator, disallowed),
          z3.unsat,
      )
    for allowed_idx in ("i32", "i64"):
      self._assert_admits(
          generator,
          z3.And(
              begin_elem == self._z3_type_meta(generator, allowed_idx),
              size_elem == self._z3_type_meta(generator, allowed_idx),
          ),
          z3.sat,
      )
    # begin and size element types must match.
    self._assert_admits(
        generator,
        z3.And(
            begin_elem == self._z3_type_meta(generator, "i32"),
            size_elem == self._z3_type_meta(generator, "i64"),
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator, begin_elem == self._z3_type_meta(generator, "f32"), z3.unsat
    )
    self._assert_admits(
        generator, size_elem == self._z3_type_meta(generator, "f32"), z3.unsat
    )
    # input and output element types.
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
            z3.Not(generator.type_meta_sort.is_Quantized(in_elem)),
            out_elem != in_elem,
        ),
        z3.unsat,
    )

    # 2. Rank constraints: input <= 6, begin/size == 1.
    self._assert_admits(
        generator, z3.And(in_ranked, z3.Length(in_shape) == 6), z3.sat
    )
    self._assert_admits(
        generator, z3.And(in_ranked, z3.Length(in_shape) == 7), z3.unsat
    )
    self._assert_admits(
        generator, z3.And(begin_ranked, z3.Length(begin_shape) == 1), z3.sat
    )
    self._assert_admits(
        generator, z3.And(begin_ranked, z3.Length(begin_shape) == 0), z3.unsat
    )
    self._assert_admits(
        generator, z3.And(begin_ranked, z3.Length(begin_shape) >= 2), z3.unsat
    )
    self._assert_admits(
        generator, z3.And(begin_ranked, z3.Length(begin_shape) != 1), z3.unsat
    )
    self._assert_admits(
        generator, z3.And(size_ranked, z3.Length(size_shape) == 1), z3.sat
    )
    self._assert_admits(
        generator, z3.And(size_ranked, z3.Length(size_shape) == 0), z3.unsat
    )
    self._assert_admits(
        generator, z3.And(size_ranked, z3.Length(size_shape) >= 2), z3.unsat
    )
    self._assert_admits(
        generator, z3.And(size_ranked, z3.Length(size_shape) != 1), z3.unsat
    )

    # 3. When ranked, begin/size/output shapes match input rank.
    rank_2_input = z3.And(in_ranked, z3.Length(in_shape) == 2)
    self._assert_admits(
        generator,
        z3.And(rank_2_input, begin_ranked, begin_shape[0] == 2),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(rank_2_input, begin_ranked, begin_shape[0] == 3),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(rank_2_input, size_ranked, size_shape[0] == 2),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(rank_2_input, size_ranked, size_shape[0] == 3),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(rank_2_input, out_ranked, z3.Length(out_shape) == 2),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(rank_2_input, out_ranked, z3.Length(out_shape) == 3),
        z3.unsat,
    )

    # 4. Constant begin and size validation.
    begin_val = generator.get_or_create_constant_ints(members.begin)
    size_val = generator.get_or_create_constant_ints(members.size)
    opt_sort = domain.get_or_create_sort_for_type(
        generator,
        clover_types.OptionalType(
            clover_types.ListType(clover_types.DEFAULT_INT_TYPE)
        ),
    )
    self._assert_admits(generator, opt_sort.is_none(begin_val), z3.sat)
    self._assert_admits(generator, opt_sort.is_none(size_val), z3.sat)

    # Negative begin is rejected.
    begin_neg = z3.And(
        opt_sort.is_some(begin_val),
        z3_utils.seq_eq(opt_sort.val(begin_val), [-1, 0]),
    )
    self._assert_admits(generator, begin_neg, z3.unsat)

    # Negative size < -1 is rejected.
    size_neg2 = z3.And(
        opt_sort.is_some(size_val),
        z3_utils.seq_eq(opt_sort.val(size_val), [-2, 1]),
    )
    self._assert_admits(generator, size_neg2, z3.unsat)

    # size = -1 is admitted.
    size_neg1 = z3.And(
        opt_sort.is_some(size_val),
        z3_utils.seq_eq(opt_sort.val(size_val), [-1, -1]),
    )
    self._assert_admits(generator, size_neg1, z3.sat)

    # begin[i] exceeds dimension length is rejected.
    input_4x5 = z3.And(
        in_ranked,
        z3_utils.seq_eq(in_shape, [4, 5]),
    )
    begin_exceeds = z3.And(
        opt_sort.is_some(begin_val),
        z3_utils.seq_eq(opt_sort.val(begin_val), [5, 0]),
    )
    self._assert_admits(generator, z3.And(input_4x5, begin_exceeds), z3.unsat)

    # begin[i] + size[i] exceeds dimension length is rejected.
    begin_plus_size_exceeds = z3.And(
        opt_sort.is_some(begin_val),
        opt_sort.is_some(size_val),
        z3_utils.seq_eq(opt_sort.val(begin_val), [2, 0]),
        z3_utils.seq_eq(opt_sort.val(size_val), [3, 1]),
    )
    self._assert_admits(
        generator, z3.And(input_4x5, begin_plus_size_exceeds), z3.unsat
    )

    # 5. Output shape deduction with constant size.
    begin_1_2 = z3.And(
        opt_sort.is_some(begin_val),
        z3_utils.seq_eq(opt_sort.val(begin_val), [1, 2]),
    )
    size_2_3 = z3.And(
        opt_sort.is_some(size_val),
        z3_utils.seq_eq(opt_sort.val(size_val), [2, 3]),
    )
    self._assert_admits(
        generator,
        z3.And(
            input_4x5,
            begin_1_2,
            size_2_3,
            out_ranked,
            z3_utils.seq_eq(out_shape, [2, 3]),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            input_4x5,
            begin_1_2,
            size_2_3,
            out_ranked,
            z3_utils.seq_eq(out_shape, [3, 2]),
        ),
        z3.unsat,
    )

    # Output shape deduction with size = -1: expected output shape is [4-1, 5-2] = [3, 3].
    self._assert_admits(
        generator,
        z3.And(
            input_4x5,
            begin_1_2,
            size_neg1,
            out_ranked,
            z3_utils.seq_eq(out_shape, [3, 3]),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            input_4x5,
            begin_1_2,
            size_neg1,
            out_ranked,
            z3_utils.seq_eq(out_shape, [2, 2]),
        ),
        z3.unsat,
    )

    # 6. Sample generation.
    self.assertEqual(self._check(generator.solver), z3.sat)
    self.assertIn(
        "tfl.SliceOp(",
        self._fresh_generator(
            "tfl.SliceOp", bounds=bounds, default_bound=4
        ).next(),
    )


if __name__ == "__main__":
  absltest.main()
