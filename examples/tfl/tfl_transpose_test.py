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

"""Z3 verifier tests for `TransposeOp`."""

from absl.testing import absltest
from clover import types as clover_types
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import domain
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `TransposeOp`."""

  TARGET_OP_CLASSES = ("TransposeOp",)

  def test_transpose_op_z3(self):
    """Tests `TransposeOp` element types, ranks, perm, and shape deduction."""
    bounds = {
        "len(input.shape)": 4,
        "len(output.shape)": 4,
        "len(perm.shape)": 2,
    }
    generator = self._cached_generator(
        "tfl.TransposeOp", bounds=bounds, default_bound=4
    )
    members = generator.inputs[0].expr.members
    in_ranked, in_shape = self._tensor_shape(generator, members.input)
    perm_ranked, perm_shape = self._tensor_shape(generator, members.perm)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    in_elem = self._tensor_element_type(generator, members.input)
    perm_elem = self._tensor_element_type(generator, members.perm)
    out_elem = self._tensor_element_type(generator, members.output)

    # 1. Element type constraints.
    for allowed in (
        "bf16",
        "f16",
        "f32",
        "i1",
        "i4",
        "i8",
        "i32",
        "i64",
        "ui8",
    ):
      self._assert_admits(
          generator, in_elem == self._z3_type_meta(generator, allowed), z3.sat
      )
    self._assert_admits(
        generator, generator.type_meta_sort.is_Quantized(in_elem), z3.sat
    )
    for disallowed in ("f64", "i16", "ui16", "ui32"):
      self._assert_admits(
          generator,
          in_elem == self._z3_type_meta(generator, disallowed),
          z3.unsat,
      )
    self._assert_admits(
        generator, perm_elem == self._z3_type_meta(generator, "i32"), z3.sat
    )
    self._assert_admits(
        generator, perm_elem == self._z3_type_meta(generator, "i64"), z3.unsat
    )
    self._assert_admits(
        generator, perm_elem == self._z3_type_meta(generator, "f32"), z3.unsat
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
            z3.Not(generator.type_meta_sort.is_Quantized(in_elem)),
            out_elem != in_elem,
        ),
        z3.unsat,
    )

    # 2. `perm` must be 1-D.
    self._assert_admits(
        generator, z3.And(perm_ranked, z3.Length(perm_shape) == 1), z3.sat
    )
    self._assert_admits(
        generator, z3.And(perm_ranked, z3.Length(perm_shape) != 1), z3.unsat
    )

    # 3. When ranked, `perm.shape[0] == len(input.shape)`.
    rank_2_input = z3.And(in_ranked, z3.Length(in_shape) == 2)
    self._assert_admits(
        generator,
        z3.And(rank_2_input, perm_ranked, perm_shape[0] == 2),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(rank_2_input, perm_ranked, perm_shape[0] == 3),
        z3.unsat,
    )

    # 4. When ranked, `len(output.shape) == len(input.shape)`.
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

    # 5. Output shape deduction with constant perm.
    # When perm = [1, 0] and input is 2x3, output must be 3x2.
    perm_val = generator.get_or_create_constant_ints(members.perm)
    opt_sort = domain.get_or_create_sort_for_type(
        generator,
        clover_types.OptionalType(
            clover_types.ListType(clover_types.DEFAULT_INT_TYPE)
        ),
    )
    # Perm can be None (non-constant).
    self._assert_admits(generator, opt_sort.is_none(perm_val), z3.sat)

    # Constant perm [1, 0].
    perm_1_0 = z3.And(
        opt_sort.is_some(perm_val),
        z3_utils.seq_eq(opt_sort.val(perm_val), [1, 0]),
    )
    input_2x3 = z3.And(
        in_ranked,
        z3_utils.seq_eq(in_shape, [2, 3]),
    )
    self._assert_admits(
        generator,
        z3.And(
            input_2x3,
            perm_1_0,
            out_ranked,
            z3_utils.seq_eq(out_shape, [3, 2]),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            input_2x3,
            perm_1_0,
            out_ranked,
            z3_utils.seq_eq(out_shape, [2, 3]),
        ),
        z3.unsat,
    )

    # 6. Constant perm axis validation: out of range and duplicated axes.
    # Out of range: perm = [2, 0] on 2-element perm.
    perm_out_of_range = z3.And(
        opt_sort.is_some(perm_val),
        z3_utils.seq_eq(opt_sort.val(perm_val), [2, 0]),
    )
    self._assert_admits(generator, perm_out_of_range, z3.unsat)

    # Duplicated axis: perm = [0, 0].
    perm_duplicate = z3.And(
        opt_sort.is_some(perm_val),
        z3_utils.seq_eq(opt_sort.val(perm_val), [0, 0]),
    )
    self._assert_admits(generator, perm_duplicate, z3.unsat)

    # Duplicated axis: perm = [-1, 1] on 2-element perm (canonicalized: 1, 1).
    perm_duplicate_neg = z3.And(
        opt_sort.is_some(perm_val),
        z3_utils.seq_eq(opt_sort.val(perm_val), [-1, 1]),
    )
    self._assert_admits(generator, perm_duplicate_neg, z3.unsat)

    # Valid negative perm: perm = [-1, -2] (canonicalized: [1, 0]).
    perm_valid_neg = z3.And(
        opt_sort.is_some(perm_val),
        z3_utils.seq_eq(opt_sort.val(perm_val), [-1, -2]),
    )
    self._assert_admits(generator, perm_valid_neg, z3.sat)

    # 7. Sample generation.
    self.assertEqual(self._check(generator.solver), z3.sat)
    self.assertIn(
        "tfl.TransposeOp(",
        self._fresh_generator(
            "tfl.TransposeOp", bounds=bounds, default_bound=4
        ).next(),
    )


if __name__ == "__main__":
  absltest.main()
