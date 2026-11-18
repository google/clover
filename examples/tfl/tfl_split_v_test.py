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

"""Z3 verifier tests for `SplitVOp`."""

from typing import Any

from absl.testing import absltest
from clover import types as clover_types
from clover import utils as clover_utils
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import domain
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `SplitVOp`."""

  TARGET_OP_CLASSES = ("SplitVOp",)

  def test_split_v_op_z3(self):
    """Tests `SplitVOp` num_splits, element types, size_splits, split_dim, shapes, and output deduction."""
    # Bound of 2 for unrolling so 2-output / rank-2 test cases do not leave
    # unrolled k = 2 out-of-bounds seq.nth terms in the Z3 E-graph.
    bounds = {
        "len(outputs.shape)": 2,
        "len(size_splits.shape)": 2,
        "len(split_dim.shape)": 2,
        "len(value.shape)": 2,
    }
    generator = self._cached_generator(
        "tfl.SplitVOp", bounds=bounds, default_bound=2
    )
    members = generator.inputs[0].expr.members
    value = members.value
    size_splits = members.size_splits
    split_dim = members.split_dim
    num_splits = members.num_splits
    outputs = members.outputs

    ssplit_ranked, ssplit_shape = self._tensor_shape(generator, size_splits)
    ssplit_elem = self._tensor_element_type(generator, size_splits)

    sdim_ranked, sdim_shape = self._tensor_shape(generator, split_dim)
    sdim_elem = self._tensor_element_type(generator, split_dim)

    val_ranked, val_shape = self._tensor_shape(generator, value)
    val_elem = self._tensor_element_type(generator, value)

    out0_ranked, out0_shape = self._tensor_shape(generator, outputs[0])
    out0_elem = self._tensor_element_type(generator, outputs[0])
    out1_ranked, out1_shape = self._tensor_shape(generator, outputs[1])
    out1_elem = self._tensor_element_type(generator, outputs[1])

    two_splits = z3.And(num_splits == 2, z3.Length(outputs) == 2)

    # 1. num_splits positive constraint and outputs length match.
    self._assert_admits(generator, num_splits <= 0, z3.unsat)
    self._assert_admits(
        generator,
        z3.And(num_splits == 2, z3.Length(outputs) == 1),
        z3.unsat,
    )
    self._assert_admits(generator, two_splits, z3.sat)

    # 2. size_splits and split_dim rank and type.
    # size_splits element type: i32 admitted; i64, f32 rejected.
    self._assert_admits(
        generator,
        z3.And(two_splits, ssplit_elem == self._z3_type_meta(generator, "i32")),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(two_splits, ssplit_elem == self._z3_type_meta(generator, "i64")),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(two_splits, ssplit_elem == self._z3_type_meta(generator, "f32")),
        z3.unsat,
    )

    # size_splits rank: 1-D with length matching num_splits admitted;
    # unranked, 0-D, 2-D, or wrong length rejected.
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            ssplit_ranked,
            z3_utils.seq_eq(ssplit_shape, [2]),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(two_splits, z3.Not(ssplit_ranked)),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(two_splits, ssplit_ranked, z3.Length(ssplit_shape) == 0),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            two_splits, ssplit_ranked, z3_utils.seq_eq(ssplit_shape, [2, 1])
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            ssplit_ranked,
            z3_utils.seq_eq(ssplit_shape, [3]),
        ),
        z3.unsat,
    )

    # split_dim element type: i32 admitted; i64, f32 rejected.
    self._assert_admits(
        generator,
        z3.And(two_splits, sdim_elem == self._z3_type_meta(generator, "i32")),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(two_splits, sdim_elem == self._z3_type_meta(generator, "i64")),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(two_splits, sdim_elem == self._z3_type_meta(generator, "f32")),
        z3.unsat,
    )

    # split_dim shape: 0-D [] admitted; unranked and 1-D rejected.
    self._assert_admits(
        generator,
        z3.And(two_splits, sdim_ranked, z3.Length(sdim_shape) == 0),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(two_splits, z3.Not(sdim_ranked)),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            sdim_ranked,
            z3_utils.seq_eq(sdim_shape, [1]),
        ),
        z3.unsat,
    )

    # 3. value and outputs element types.
    for allowed in (
        "f32",
        "f8E4M3FN",
        "f8E5M2",
        "i8",
        "i16",
        "i32",
        "i64",
        "ui8",
    ):
      meta = self._z3_type_meta(generator, allowed)
      self._assert_admits(
          generator,
          z3.And(
              two_splits,
              val_elem == meta,
              out0_elem == meta,
              out1_elem == meta,
          ),
          z3.sat,
      )
    # Quantized element types are admitted.
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            generator.type_meta_sort.is_Quantized(val_elem),
            generator.type_meta_sort.is_Quantized(out0_elem),
            generator.type_meta_sort.is_Quantized(out1_elem),
        ),
        z3.sat,
    )
    # Disallowed element types: f64, bf16, i1.
    for disallowed in ("f64", "bf16", "i1"):
      self._assert_admits(
          generator,
          z3.And(
              two_splits,
              val_elem == self._z3_type_meta(generator, disallowed),
          ),
          z3.unsat,
      )
    # Output element type must match value.
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            val_elem == self._z3_type_meta(generator, "f32"),
            out0_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.unsat,
    )

    # 4. size_splits constant value rules and split_dim bounds.
    size_splits_vals = generator.get_or_create_constant_ints(
        members.size_splits
    )
    opt_list_sort = domain.get_or_create_sort_for_type(
        generator,
        clover_types.OptionalType(
            clover_types.ListType(clover_types.DEFAULT_INT_TYPE)
        ),
    )
    size_splits_vals_seq = opt_list_sort.val(size_splits_vals)

    split_dim_val = generator.get_or_create_constant_int(members.split_dim)
    opt_dim_sort = domain.get_or_create_sort_for_type(
        generator, clover_types.OptionalType(clover_types.DEFAULT_INT_TYPE)
    )

    def const_size_splits(s0: int, s1: int) -> Any:
      return z3.And(
          opt_list_sort.is_some(size_splits_vals),
          z3_utils.seq_eq(size_splits_vals_seq, [s0, s1]),
      )

    def const_split_dim(dim: int) -> Any:
      return z3.And(
          opt_dim_sort.is_some(split_dim_val),
          opt_dim_sort.val(split_dim_val) == dim,
      )

    rank2_val_4_6 = z3.And(
        two_splits,
        val_ranked,
        z3_utils.seq_eq(val_shape, [4, 6]),
    )

    # Elements < -1 are rejected.
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            const_split_dim(0),
            const_size_splits(-2, 6),
        ),
        z3.unsat,
    )

    # Multiple -1s are rejected.
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            const_split_dim(0),
            const_size_splits(-1, -1),
        ),
        z3.unsat,
    )

    # Sum of non-negative elements with -1 > dim_size is rejected.
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            const_split_dim(0),
            const_size_splits(5, -1),
        ),
        z3.unsat,
    )

    # Sum of size_splits without -1 != dim_size is rejected.
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            const_split_dim(0),
            const_size_splits(1, 2),
        ),
        z3.unsat,
    )

    # Valid constant size_splits with -1 is admitted.
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            const_split_dim(0),
            const_size_splits(1, -1),
        ),
        z3.sat,
    )

    # Valid constant size_splits without -1 is admitted.
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            const_split_dim(0),
            const_size_splits(1, 3),
        ),
        z3.sat,
    )

    # split_dim constant value bounds [-rank, rank).
    for test_sdim, expected in (
        (-3, z3.unsat),
        (-2, z3.sat),
        (-1, z3.sat),
        (0, z3.sat),
        (1, z3.sat),
        (2, z3.unsat),
    ):
      self._assert_admits(
          generator,
          z3.And(
              rank2_val_4_6,
              const_split_dim(test_sdim),
              const_size_splits(
                  2 if test_sdim in (-2, 0) else 3,
                  2 if test_sdim in (-2, 0) else 3,
              ),
          ),
          expected,
      )

    # 5. Output shape deduction via _deduce_output_shape.
    # Explicit size_splits = [1, 3] on [4, 6] with split_dim = 0 -> outputs[0] is [1, 6], outputs[1] is [3, 6].
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out0_shape,
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [4, 6]),
            out0_ranked,
            out1_ranked,
            const_split_dim(0),
            const_size_splits(1, 3),
        ),
        [1, 6],
    )
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out1_shape,
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [4, 6]),
            out0_ranked,
            out1_ranked,
            const_split_dim(0),
            const_size_splits(1, 3),
        ),
        [3, 6],
    )

    # Inferred -1 in size_splits = [2, -1] on [4, 6] with split_dim = 1 -> outputs[0] is [4, 2], outputs[1] is [4, 4].
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out0_shape,
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [4, 6]),
            out0_ranked,
            out1_ranked,
            const_split_dim(1),
            const_size_splits(2, -1),
        ),
        [4, 2],
    )
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out1_shape,
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [4, 6]),
            out0_ranked,
            out1_ranked,
            const_split_dim(1),
            const_size_splits(2, -1),
        ),
        [4, 4],
    )

    # Rejection of mismatched output rank.
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            out0_ranked,
            z3.Length(out0_shape) == 1,
            const_split_dim(0),
            const_size_splits(1, 3),
        ),
        z3.unsat,
    )
    # Rejection of mismatched explicit split output dimension (expected 1 at dim 0, got 2).
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            out0_ranked,
            z3_utils.seq_eq(out0_shape, [2, 6]),
            const_split_dim(0),
            const_size_splits(1, 3),
        ),
        z3.unsat,
    )
    # Rejection of mismatched inferred split output dimension (expected 4 at dim 1, got 3).
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            out1_ranked,
            z3_utils.seq_eq(out1_shape, [4, 3]),
            const_split_dim(1),
            const_size_splits(2, -1),
        ),
        z3.unsat,
    )
    # Rejection of mismatched non-split dimension (expected 6 at dim 1, got 5).
    self._assert_admits(
        generator,
        z3.And(
            rank2_val_4_6,
            out0_ranked,
            z3_utils.seq_eq(out0_shape, [1, 5]),
            const_split_dim(0),
            const_size_splits(1, 3),
        ),
        z3.unsat,
    )
    # Rejection of mismatched non-split dimension when split dimension is dynamic.
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [clover_utils.DYNAMIC_DIM, 4]),
            out0_ranked,
            z3_utils.seq_eq(out0_shape, [clover_utils.DYNAMIC_DIM, 5]),
            const_split_dim(0),
            const_size_splits(1, -1),
        ),
        z3.unsat,
    )

    # 6. Sample generation produces a satisfiable model.
    self.assertEqual(self._check(generator.solver), z3.sat)
    self.assertIn(
        "tfl.SplitVOp(",
        self._fresh_generator(
            "tfl.SplitVOp", bounds=bounds, default_bound=2
        ).next(),
    )


if __name__ == "__main__":
  absltest.main()
