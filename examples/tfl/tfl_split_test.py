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

"""Z3 verifier tests for `SplitOp`."""

from absl.testing import absltest
from clover import types as clover_types
from clover import utils as clover_utils
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import domain
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `SplitOp`."""

  TARGET_OP_CLASSES = ("SplitOp",)

  def test_split_op_z3(self):
    """Tests `SplitOp` num_splits, element types, axis bounds, shapes, and output deduction."""
    # Bound of 2 for unrolling so 2-output / rank-2 test cases do not leave
    # unrolled k = 2 out-of-bounds seq.nth terms in the Z3 E-graph.
    bounds = {
        "len(outputs.shape)": 2,
        "len(split_dim.shape)": 2,
        "len(value.shape)": 2,
    }
    generator = self._cached_generator(
        "tfl.SplitOp", bounds=bounds, default_bound=2
    )
    members = generator.inputs[0].expr.members
    split_dim = members.split_dim
    value = members.value
    num_splits = members.num_splits
    outputs = members.outputs

    sdim_ranked, sdim_shape = self._tensor_shape(generator, split_dim)
    sdim_elem = self._tensor_element_type(generator, split_dim)

    val_ranked, val_shape = self._tensor_shape(generator, value)
    val_elem = self._tensor_element_type(generator, value)

    out0_ranked, out0_shape = self._tensor_shape(generator, outputs[0])
    out0_elem = self._tensor_element_type(generator, outputs[0])
    out1_ranked, _ = self._tensor_shape(generator, outputs[1])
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

    # 2. split_dim element type and shape.
    # split_dim element type: i32 admitted, i64/f32 rejected.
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

    # split_dim shape: 0-D [] and 1-D [1] admitted; unranked, [2],
    # [DYNAMIC_DIM], and [1, 1] rejected.
    self._assert_admits(
        generator,
        z3.And(two_splits, sdim_ranked, z3.Length(sdim_shape) == 0),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            sdim_ranked,
            z3_utils.seq_eq(sdim_shape, [1]),
        ),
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
            z3_utils.seq_eq(sdim_shape, [2]),
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            sdim_ranked,
            z3_utils.seq_eq(sdim_shape, [clover_utils.DYNAMIC_DIM]),
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(two_splits, sdim_ranked, z3_utils.seq_eq(sdim_shape, [1, 1])),
        z3.unsat,
    )

    # 3. value and outputs element types.
    for allowed in ("f32", "f8E4M3FN", "f8E5M2", "i8", "i16", "i32", "ui8"):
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
    # Quantized element-type mismatch.
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            generator.type_meta_sort.is_Quantized(val_elem),
            out0_elem == self._z3_type_meta(generator, "f32"),
        ),
        z3.unsat,
    )
    # Disallowed element types.
    for disallowed in ("i64", "f64", "bf16", "i1"):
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

    # 4. split_dim constant value bounds [-rank, rank) and divisibility.
    split_dim_val = generator.get_or_create_constant_int(members.split_dim)
    opt_sort = domain.get_or_create_sort_for_type(
        generator, clover_types.OptionalType(clover_types.DEFAULT_INT_TYPE)
    )
    rank2_val_4_6 = z3.And(
        two_splits,
        val_ranked,
        z3_utils.seq_eq(val_shape, [4, 6]),
        opt_sort.is_some(split_dim_val),
    )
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
          z3.And(rank2_val_4_6, opt_sort.val(split_dim_val) == test_sdim),
          expected,
      )

    # Divisibility: dim_size % num_splits == 0.
    rank2_val_5_4 = z3.And(
        two_splits,
        val_ranked,
        z3_utils.seq_eq(val_shape, [5, 4]),
        opt_sort.is_some(split_dim_val),
    )
    self._assert_admits(
        generator,
        z3.And(rank2_val_5_4, opt_sort.val(split_dim_val) == 0),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(rank2_val_5_4, opt_sort.val(split_dim_val) == 1),
        z3.sat,
    )

    # 5. Output shape deduction via _deduce_output_shape.
    # split_dim = 0: [4, 3] split by 2 -> [2, 3]
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out0_shape,
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [4, 3]),
            out0_ranked,
            out1_ranked,
            opt_sort.is_some(split_dim_val),
            opt_sort.val(split_dim_val) == 0,
        ),
        [2, 3],
    )
    # split_dim = -1: [2, 6] split by 2 -> [2, 3]
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out0_shape,
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [2, 6]),
            out0_ranked,
            out1_ranked,
            opt_sort.is_some(split_dim_val),
            opt_sort.val(split_dim_val) == -1,
        ),
        [2, 3],
    )

    # Admission of unranked value.
    self._assert_admits(
        generator,
        z3.And(two_splits, z3.Not(val_ranked)),
        z3.sat,
    )
    # Admission of unranked outputs with ranked value.
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [4, 6]),
            z3.Not(out0_ranked),
            z3.Not(out1_ranked),
        ),
        z3.sat,
    )

    # Rejection of mismatched output rank.
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [4, 6]),
            out0_ranked,
            z3.Length(out0_shape) == 1,
            opt_sort.is_some(split_dim_val),
            opt_sort.val(split_dim_val) == 0,
        ),
        z3.unsat,
    )
    # Rejection of mismatched split dimension (expected 2 at dim 0, got 3).
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [4, 6]),
            out0_ranked,
            z3_utils.seq_eq(out0_shape, [3, 6]),
            opt_sort.is_some(split_dim_val),
            opt_sort.val(split_dim_val) == 0,
        ),
        z3.unsat,
    )
    # Rejection of mismatched non-split dimension (expected 6 at dim 1, got 5).
    self._assert_admits(
        generator,
        z3.And(
            two_splits,
            val_ranked,
            z3_utils.seq_eq(val_shape, [4, 6]),
            out0_ranked,
            z3_utils.seq_eq(out0_shape, [2, 5]),
            opt_sort.is_some(split_dim_val),
            opt_sort.val(split_dim_val) == 0,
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
            opt_sort.is_some(split_dim_val),
            opt_sort.val(split_dim_val) == 0,
        ),
        z3.unsat,
    )

    # 6. Sample generation produces a satisfiable model.
    self.assertEqual(self._check(generator.solver), z3.sat)
    self.assertIn(
        "tfl.SplitOp(",
        self._fresh_generator(
            "tfl.SplitOp", bounds=bounds, default_bound=2
        ).next(),
    )


if __name__ == "__main__":
  absltest.main()
