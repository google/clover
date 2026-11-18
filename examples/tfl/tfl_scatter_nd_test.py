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

"""Z3 verifier tests for `ScatterNdOp`."""

from absl.testing import absltest
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import utils as z3_utils
import z3

clover_types = tfl_ops_test_lib.clover_types
domain = tfl_ops_test_lib.domain


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `ScatterNdOp`."""

  TARGET_OP_CLASSES = ("ScatterNdOp",)

  def test_scatter_nd_op_z3(self):
    """Tests `ScatterNdOp` element types, ranks, outer dims, and shape consistency."""
    bounds = {
        "len(indices.shape)": 3,
        "len(updates.shape)": 3,
        "len(shape.shape)": 1,
        "len(output.shape)": 3,
        "max(indices.shape)": 6,
        "max(updates.shape)": 6,
        "max(shape.shape)": 6,
        "max(output.shape)": 6,
    }
    generator = self._cached_generator(
        "tfl.ScatterNdOp", bounds=bounds, default_bound=3
    )
    members = generator.inputs[0].expr.members
    idx_ranked, idx_shape = self._tensor_shape(generator, members.indices)
    upd_ranked, upd_shape = self._tensor_shape(generator, members.updates)
    shp_ranked, shp_shape = self._tensor_shape(generator, members.shape)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    idx_elem = self._tensor_element_type(generator, members.indices)
    upd_elem = self._tensor_element_type(generator, members.updates)
    shp_elem = self._tensor_element_type(generator, members.shape)
    out_elem = self._tensor_element_type(generator, members.output)

    # 1. Element type constraints:
    # indices and shape must be i32.
    self._assert_admits(
        generator, idx_elem == self._z3_type_meta(generator, "i32"), z3.sat
    )
    self._assert_admits(
        generator, idx_elem == self._z3_type_meta(generator, "f32"), z3.unsat
    )
    self._assert_admits(
        generator, idx_elem == self._z3_type_meta(generator, "i64"), z3.unsat
    )

    self._assert_admits(
        generator, shp_elem == self._z3_type_meta(generator, "i32"), z3.sat
    )
    self._assert_admits(
        generator, shp_elem == self._z3_type_meta(generator, "f32"), z3.unsat
    )
    self._assert_admits(
        generator, shp_elem == self._z3_type_meta(generator, "i64"), z3.unsat
    )

    # updates and output allowed types: f32, i1, i8, i32, i64, ui8.
    for allowed in ("f32", "i1", "i8", "i32", "i64", "ui8"):
      self._assert_admits(
          generator,
          z3.And(
              upd_elem == self._z3_type_meta(generator, allowed),
              out_elem == self._z3_type_meta(generator, allowed),
          ),
          z3.sat,
      )

    # Disallowed updates/output element types: f64, f16.
    self._assert_admits(
        generator, upd_elem == self._z3_type_meta(generator, "f64"), z3.unsat
    )
    self._assert_admits(
        generator, upd_elem == self._z3_type_meta(generator, "f16"), z3.unsat
    )
    self._assert_admits(
        generator, out_elem == self._z3_type_meta(generator, "f64"), z3.unsat
    )
    self._assert_admits(
        generator, out_elem == self._z3_type_meta(generator, "f16"), z3.unsat
    )

    # Disallowed updates/output quantized types and disallowed scalar types.
    self._assert_admits(
        generator, generator.type_meta_sort.is_Quantized(upd_elem), z3.unsat
    )
    self._assert_admits(
        generator, generator.type_meta_sort.is_Quantized(out_elem), z3.unsat
    )
    for disallowed in ("f16", "f64", "bf16"):
      self._assert_admits(
          generator,
          upd_elem == self._z3_type_meta(generator, disallowed),
          z3.unsat,
      )
      self._assert_admits(
          generator,
          out_elem == self._z3_type_meta(generator, disallowed),
          z3.unsat,
      )

    # updates and output element type must match.
    self._assert_admits(
        generator,
        z3.And(
            upd_elem == self._z3_type_meta(generator, "f32"),
            out_elem == self._z3_type_meta(generator, "i32"),
        ),
        z3.unsat,
    )

    # 2. Rank constraints:
    # indices must have rank >= 1.
    self._assert_admits(
        generator,
        z3.And(idx_ranked, z3.Length(idx_shape) >= 1),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(idx_ranked, z3.Length(idx_shape) == 0),
        z3.unsat,
    )

    # updates must have rank >= 1.
    self._assert_admits(
        generator,
        z3.And(upd_ranked, z3.Length(upd_shape) >= 1),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(upd_ranked, z3.Length(upd_shape) == 0),
        z3.unsat,
    )

    # shape must be 1D tensor.
    self._assert_admits(
        generator,
        z3.And(shp_ranked, z3.Length(shp_shape) == 1),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(shp_ranked, z3.Length(shp_shape) == 2),
        z3.unsat,
    )

    # 3. Outer dims matching:
    # Valid 2D configuration: indices 4x1, updates 4x3, shape [2], output 4x3.
    idx_4x1 = z3.And(
        idx_ranked,
        z3.Length(idx_shape) == 2,
        idx_shape[0] == 4,
        idx_shape[1] == 1,
    )
    upd_4x3 = z3.And(
        upd_ranked,
        z3.Length(upd_shape) == 2,
        upd_shape[0] == 4,
        upd_shape[1] == 3,
    )
    shp_2 = z3.And(
        shp_ranked,
        z3.Length(shp_shape) == 1,
        shp_shape[0] == 2,
    )
    out_4x3 = z3.And(
        out_ranked,
        z3.Length(out_shape) == 2,
        out_shape[0] == 4,
        out_shape[1] == 3,
    )
    self._assert_admits(
        generator,
        z3.And(idx_4x1, upd_4x3, shp_2, out_4x3),
        z3.sat,
    )

    # Outer dims mismatch: indices 4x1, updates 5x3.
    upd_5x3 = z3.And(
        upd_ranked,
        z3.Length(upd_shape) == 2,
        upd_shape[0] == 5,
        upd_shape[1] == 3,
    )
    self._assert_admits(
        generator,
        z3.And(idx_4x1, upd_5x3, shp_2),
        z3.unsat,
    )

    # Shape vector length mismatch: output_rank = 1 + 2 - 1 = 2, but shape has length 3.
    shp_3 = z3.And(
        shp_ranked,
        z3.Length(shp_shape) == 1,
        shp_shape[0] == 3,
    )
    self._assert_admits(
        generator,
        z3.And(idx_4x1, upd_4x3, shp_3),
        z3.unsat,
    )

    # Output rank mismatch: output_rank = 2, but output has rank 3.
    out_3d = z3.And(out_ranked, z3.Length(out_shape) == 3)
    self._assert_admits(
        generator,
        z3.And(idx_4x1, upd_4x3, shp_2, out_3d),
        z3.unsat,
    )

    # 4. Constant shape value verification:
    shape_val = generator.get_or_create_constant_ints(members.shape)
    opt_sort = domain.get_or_create_sort_for_type(
        generator,
        clover_types.OptionalType(
            clover_types.ListType(clover_types.DEFAULT_INT_TYPE)
        ),
    )
    # Shape can be non-constant (None).
    self._assert_admits(generator, opt_sort.is_none(shape_val), z3.sat)

    # Valid constant shape [4, 3] with 4x1 indices and 4x3 updates.
    shape_4_3 = z3.And(
        opt_sort.is_some(shape_val),
        z3_utils.seq_eq(opt_sort.val(shape_val), [4, 3]),
    )
    self._assert_admits(
        generator,
        z3.And(idx_4x1, upd_4x3, shp_2, shape_4_3, out_4x3),
        z3.sat,
    )

    # Constant shape with non-positive element: [4, 0] or [4, -1] -> unsat.
    shape_4_0 = z3.And(
        opt_sort.is_some(shape_val),
        z3_utils.seq_eq(opt_sort.val(shape_val), [4, 0]),
    )
    self._assert_admits(
        generator,
        z3.And(idx_4x1, upd_4x3, shp_2, shape_4_0),
        z3.unsat,
    )
    shape_4_neg1 = z3.And(
        opt_sort.is_some(shape_val),
        z3_utils.seq_eq(opt_sort.val(shape_val), [4, -1]),
    )
    self._assert_admits(
        generator,
        z3.And(idx_4x1, upd_4x3, shp_2, shape_4_neg1),
        z3.unsat,
    )

    # Constant shape trailing dim mismatch: updates is 4x3, shape is [4, 5] -> unsat.
    shape_4_5 = z3.And(
        opt_sort.is_some(shape_val),
        z3_utils.seq_eq(opt_sort.val(shape_val), [4, 5]),
    )
    self._assert_admits(
        generator,
        z3.And(idx_4x1, upd_4x3, shp_2, shape_4_5),
        z3.unsat,
    )

    # Output shape mismatch: shape is [4, 3], but output is 4x5 -> unsat.
    out_4x5 = z3.And(
        out_ranked,
        z3.Length(out_shape) == 2,
        out_shape[0] == 4,
        out_shape[1] == 5,
    )
    self._assert_admits(
        generator,
        z3.And(idx_4x1, upd_4x3, shp_2, shape_4_3, out_4x5),
        z3.unsat,
    )

    # 5. Model sampling via generator.next().
    gen = self._fresh_generator(
        "tfl.ScatterNdOp", bounds=bounds, default_bound=3
    )
    sample1 = gen.next()
    sample2 = gen.next()
    self.assertIn("tfl.ScatterNdOp(", sample1)
    self.assertIn("tfl.ScatterNdOp(", sample2)
    self.assertNotEqual(sample1, sample2)


if __name__ == "__main__":
  absltest.main()
