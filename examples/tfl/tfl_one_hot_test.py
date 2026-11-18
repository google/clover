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

"""Z3 verifier tests for `OneHotOp`."""

from absl.testing import absltest
from clover import types as clover_types
from clover import utils as clover_utils
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import domain
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `OneHotOp`."""

  TARGET_OP_CLASSES = ("OneHotOp",)

  def test_one_hot_op_z3(self):
    """Tests `OneHotOp` types, scalar operands, axis bounds, and shapes."""
    # `RuntimeShape::kMaxSmallSize = 6`
    # (`tensorflow/lite/kernels/internal/runtime_shape.h:43`);
    # since `len(output.shape) == len(indices.shape) + 1`,
    # `len(indices.shape) <= 5` covers up to 6D output tensors.
    generator = self._cached_generator(
        "tfl.OneHotOp",
        bounds={
            "len(depth.shape)": 1,
            "len(indices.shape)": 5,
            "len(off_value.shape)": 1,
            "len(on_value.shape)": 1,
            "len(output.shape)": 6,
        },
    )
    members = generator.inputs[0].expr.members
    ind_ranked, ind_shape = self._tensor_shape(generator, members.indices)
    depth_ranked, depth_shape = self._tensor_shape(generator, members.depth)
    on_ranked, on_shape = self._tensor_shape(generator, members.on_value)
    off_ranked, off_shape = self._tensor_shape(generator, members.off_value)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)

    ind_elem = self._tensor_element_type(generator, members.indices)
    depth_elem = self._tensor_element_type(generator, members.depth)
    on_elem = self._tensor_element_type(generator, members.on_value)
    off_elem = self._tensor_element_type(generator, members.off_value)
    out_elem = self._tensor_element_type(generator, members.output)

    # 1. Element type constraints.
    self._assert_admits(
        generator, ind_elem == self._z3_type_meta(generator, "i32"), z3.sat
    )
    self._assert_admits(
        generator, ind_elem == self._z3_type_meta(generator, "i64"), z3.sat
    )
    self._assert_admits(
        generator, ind_elem == self._z3_type_meta(generator, "f32"), z3.unsat
    )
    self._assert_admits(
        generator, depth_elem == self._z3_type_meta(generator, "i32"), z3.sat
    )
    self._assert_admits(
        generator, depth_elem == self._z3_type_meta(generator, "i64"), z3.unsat
    )
    for allowed in ("i1", "i8", "i32", "i64", "ui8", "f32"):
      self._assert_admits(
          generator,
          on_elem == self._z3_type_meta(generator, allowed),
          z3.sat,
      )
    self._assert_admits(
        generator, on_elem == self._z3_type_meta(generator, "f16"), z3.unsat
    )
    self._assert_admits(generator, off_elem != on_elem, z3.unsat)
    self._assert_admits(generator, out_elem != on_elem, z3.unsat)

    # 2. Scalar constraints on depth, on_value, off_value.
    for ranked, shape in (
        (depth_ranked, depth_shape),
        (on_ranked, on_shape),
        (off_ranked, off_shape),
    ):
      self._assert_admits(
          generator, z3.And(ranked, z3.Length(shape) == 0), z3.sat
      )
      self._assert_admits(
          generator, z3.And(ranked, z3.Length(shape) >= 1), z3.unsat
      )

    # 3. Axis bounds.
    self._assert_admits(generator, members.axis == -2, z3.unsat)
    self._assert_admits(
        generator,
        z3.And(ind_ranked, z3.Length(ind_shape) == 2, members.axis == 3),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            z3.Not(ind_ranked),
            out_ranked,
            z3.Length(out_shape) == 2,
            members.axis == 2,
        ),
        z3.unsat,
    )

    # 4. Shape deduction for axis = -1, 0, and 1.
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            ind_ranked,
            out_ranked,
            z3_utils.seq_eq(ind_shape, [2, 4]),
            members.axis == -1,
            out_shape[2] == 5,
        ),
        [2, 4, 5],
    )
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            ind_ranked,
            out_ranked,
            z3_utils.seq_eq(ind_shape, [2, 4]),
            members.axis == 0,
            out_shape[0] == 5,
        ),
        [5, 2, 4],
    )
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            ind_ranked,
            out_ranked,
            z3_utils.seq_eq(ind_shape, [2, 4]),
            members.axis == 1,
            out_shape[1] == 5,
        ),
        [2, 5, 4],
    )

    # 5. Dynamic depth dimension at axis is admitted when non-axis dims match,
    # and rejected when non-axis dims mismatch.
    self._assert_admits(
        generator,
        z3.And(
            ind_ranked,
            out_ranked,
            z3_utils.seq_eq(ind_shape, [2, 4]),
            members.axis == 1,
            z3_utils.seq_eq(out_shape, [2, clover_utils.DYNAMIC_DIM, 4]),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            ind_ranked,
            out_ranked,
            z3_utils.seq_eq(ind_shape, [2, 4]),
            members.axis == 1,
            z3_utils.seq_eq(out_shape, [2, clover_utils.DYNAMIC_DIM, 7]),
        ),
        z3.unsat,
    )

    # 6. Element-by-element prefix/suffix compatibility under dynamic
    # dimensions: a dynamic dimension in `indices` or `output` is compatible
    # with any dimension at that position, while a mismatched static dimension
    # alongside `DYNAMIC_DIM` in the same slice (`2` vs `3` before axis = -1)
    # is rejected.
    self._assert_admits(
        generator,
        z3.And(
            ind_ranked,
            out_ranked,
            z3_utils.seq_eq(ind_shape, [2, clover_utils.DYNAMIC_DIM]),
            members.axis == -1,
            z3_utils.seq_eq(out_shape, [2, 9, 5]),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            ind_ranked,
            out_ranked,
            z3_utils.seq_eq(ind_shape, [2, clover_utils.DYNAMIC_DIM]),
            members.axis == -1,
            z3_utils.seq_eq(out_shape, [3, clover_utils.DYNAMIC_DIM, 5]),
        ),
        z3.unsat,
    )

    # 7. Constant depth constraints: non-negative and matches static output dim.
    depth_val = generator.get_or_create_constant_int(members.depth)
    opt_sort = domain.get_or_create_sort_for_type(
        generator, clover_types.OptionalType(clover_types.DEFAULT_INT_TYPE)
    )
    # Non-constant depth (is_none) is admitted.
    self._assert_admits(generator, opt_sort.is_none(depth_val), z3.sat)
    # Constant non-negative depth (is_some >= 0) is admitted.
    self._assert_admits(
        generator,
        z3.And(opt_sort.is_some(depth_val), opt_sort.val(depth_val) == 5),
        z3.sat,
    )
    # Constant negative depth is rejected.
    self._assert_admits(
        generator,
        z3.And(opt_sort.is_some(depth_val), opt_sort.val(depth_val) == -1),
        z3.unsat,
    )
    # Constant depth matching static output dimension at axis is admitted.
    self._assert_admits(
        generator,
        z3.And(
            ind_ranked,
            out_ranked,
            z3_utils.seq_eq(ind_shape, [2, 4]),
            members.axis == -1,
            z3_utils.seq_eq(out_shape, [2, 4, 5]),
            opt_sort.is_some(depth_val),
            opt_sort.val(depth_val) == 5,
        ),
        z3.sat,
    )
    # Constant depth mismatching static output dimension at axis is rejected.
    self._assert_admits(
        generator,
        z3.And(
            ind_ranked,
            out_ranked,
            z3_utils.seq_eq(ind_shape, [2, 4]),
            members.axis == -1,
            z3_utils.seq_eq(out_shape, [2, 4, 4]),
            opt_sort.is_some(depth_val),
            opt_sort.val(depth_val) == 5,
        ),
        z3.unsat,
    )

    self.assertEqual(self._check(generator.solver), z3.sat)

  def test_one_hot_op_z3_full_bound_set(self):
    """The full `OneHotOp` bound set documented in `docs/DESIGN.md` is valid.

    Keep this in sync with the "Full example" in `docs/DESIGN.md` §
    Evaluation-Time Input Bounds.
    """
    bounds = {
        "axis": 12,
        "len(depth.shape)": 12,
        "len(indices.shape)": 12,
        "len(off_value.shape)": 12,
        "len(on_value.shape)": 12,
        "len(output.shape)": 12,
        "max(depth.shape)": 64,
        "max(indices.shape)": 64,
        "max(off_value.shape)": 64,
        "max(on_value.shape)": 64,
        "max(output.shape)": 64,
    }
    generator = self._cached_generator("tfl.OneHotOp", bounds=bounds)
    self.assertEqual(
        [b.key for b in generator.required_bounds], ["len(indices.shape)"]
    )
    members = generator.inputs[0].expr.members
    ind_ranked, ind_shape = self._tensor_shape(generator, members.indices)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    self.assertIn(
        "tfl.OneHotOp(",
        self._fresh_generator("tfl.OneHotOp", bounds=bounds).next(),
    )
    # `len(output.shape) == len(indices.shape) + 1`, so `len(output.shape) <=
    # 12` caps `indices` at rank 11 even though its own bound is 12.
    both_ranked = z3.And(ind_ranked, out_ranked)
    self._assert_admits(
        generator, z3.And(both_ranked, z3.Length(out_shape) == 12), z3.sat
    )
    self._assert_admits(
        generator, z3.And(both_ranked, z3.Length(ind_shape) == 12), z3.unsat
    )
    # `max(output.shape) == 64` caps static extents at 64 while still admitting
    # `DYNAMIC_DIM`.
    self._assert_admits(
        generator,
        z3.And(both_ranked, z3.Length(out_shape) >= 1, out_shape[0] == 64),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(both_ranked, z3.Length(out_shape) >= 1, out_shape[0] == 65),
        z3.unsat,
    )


if __name__ == "__main__":
  absltest.main()
