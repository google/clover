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

"""Z3 verifier tests for `GatherOp`."""

from absl.testing import absltest
from clover import utils as clover_utils
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `GatherOp`."""

  TARGET_OP_CLASSES = ("GatherOp",)

  # `RuntimeShape::kMaxSmallSize = 6`
  # (`tensorflow/lite/kernels/internal/runtime_shape.h:43`).
  _BOUNDS = {
      "len(indices.shape)": 6,
      "len(output.shape)": 6,
      "len(params.shape)": 6,
  }

  def test_gather_op_z3(self):
    """Tests `GatherOp` element types, axis/batch_dims ranges, and shapes."""
    generator = self._cached_generator("tfl.GatherOp", bounds=self._BOUNDS)
    self.assertCountEqual(
        [b.key for b in generator.required_bounds],
        ["len(indices.shape)", "len(output.shape)"],
    )
    members = generator.inputs[0].expr.members
    params_ranked, params_shape = self._tensor_shape(generator, members.params)
    ind_ranked, ind_shape = self._tensor_shape(generator, members.indices)
    out_ranked, out_shape = self._tensor_shape(generator, members.output)
    params_elem = self._tensor_element_type(generator, members.params)
    ind_elem = self._tensor_element_type(generator, members.indices)
    out_elem = self._tensor_element_type(generator, members.output)

    # 1. Element type constraints.
    for allowed in ("f32", "f8E4M3FN", "f8E5M2", "i1", "i4", "i16", "ui8"):
      self._assert_admits(
          generator,
          params_elem == self._z3_type_meta(generator, allowed),
          z3.sat,
      )
    self._assert_admits(
        generator, generator.type_meta_sort.is_Quantized(params_elem), z3.sat
    )
    for disallowed in ("f16", "ui32"):
      self._assert_admits(
          generator,
          params_elem == self._z3_type_meta(generator, disallowed),
          z3.unsat,
      )
    for allowed in ("i16", "i32", "i64"):
      self._assert_admits(
          generator, ind_elem == self._z3_type_meta(generator, allowed), z3.sat
      )
    self._assert_admits(
        generator, ind_elem == self._z3_type_meta(generator, "i8"), z3.unsat
    )
    self._assert_admits(generator, out_elem != params_elem, z3.unsat)

    # 2. `params` rank >= 1 and `axis` in `[-rank(params), rank(params))`.
    params_4x5x6 = z3.And(
        params_ranked,
        z3_utils.seq_eq(params_shape, [4, 5, 6]),
    )
    self._assert_admits(
        generator, z3.And(params_ranked, z3.Length(params_shape) == 0), z3.unsat
    )
    for axis, expected in ((-4, z3.unsat), (-3, z3.sat), (2, z3.sat)):
      self._assert_admits(
          generator, z3.And(params_4x5x6, members.axis == axis), expected
      )
    self._assert_admits(
        generator, z3.And(params_4x5x6, members.axis == 3), z3.unsat
    )

    # 3. `batch_dims` in `[-rank(indices), rank(indices)]` and `<= axis`.
    ind_2x3 = z3.And(
        ind_ranked,
        z3_utils.seq_eq(ind_shape, [2, 3]),
    )
    for batch_dims, expected in ((-3, z3.unsat), (3, z3.unsat)):
      self._assert_admits(
          generator, z3.And(ind_2x3, members.batch_dims == batch_dims), expected
      )
    self._assert_admits(
        generator,
        z3.And(
            params_4x5x6, ind_2x3, members.axis == 0, members.batch_dims == 1
        ),
        z3.unsat,
    )
    # Batch dimension `params.shape[0] = 4` must match `indices.shape[0] = 2`.
    self._assert_admits(
        generator,
        z3.And(
            params_4x5x6, ind_2x3, members.axis == 1, members.batch_dims == 1
        ),
        z3.unsat,
    )

    # 4. Output shape deduction.
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            params_4x5x6,
            ind_2x3,
            out_ranked,
            members.axis == 1,
            members.batch_dims == 0,
        ),
        [4, 2, 3, 6],
    )
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            params_4x5x6,
            ind_2x3,
            out_ranked,
            members.axis == -1,
            members.batch_dims == 0,
        ),
        [4, 5, 2, 3],
    )
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            params_ranked,
            z3_utils.seq_eq(params_shape, [2, 5, 6]),
            ind_2x3,
            out_ranked,
            members.axis == 1,
            members.batch_dims == -1,
        ),
        [2, 3, 6],
    )
    # Scalar `indices` drop the gathered dimension.
    self.assertEqual(
        self._deduce_output_shape(
            generator,
            out_shape,
            params_4x5x6,
            ind_ranked,
            z3.Length(ind_shape) == 0,
            out_ranked,
            members.axis == 2,
        ),
        [4, 5],
    )
    # A dynamic `output` dimension is compatible; a wrong static one is not.
    for out_dim, expected in (
        (clover_utils.DYNAMIC_DIM, z3.sat),
        (7, z3.unsat),
    ):
      self._assert_admits(
          generator,
          z3.And(
              params_4x5x6,
              ind_2x3,
              members.axis == 1,
              members.batch_dims == 0,
              out_ranked,
              z3_utils.seq_eq(out_shape, [4, 2, out_dim, 6]),
          ),
          expected,
      )

    self.assertEqual(self._check(generator.solver), z3.sat)

  def test_sampling_does_not_pollute_cached_generator(self):
    """Sampling on `_fresh_generator` leaves `_cached_generator` unpolluted."""
    cached = self._cached_generator("tfl.GatherOp", bounds=self._BOUNDS)
    with self.assertRaisesRegex(RuntimeError, "Cannot call next"):
      cached.next()
    with self.assertRaisesRegex(RuntimeError, "Cannot call solver.add"):
      cached.solver.add(z3.BoolVal(True))

    # Permanently constrain a fresh generator to `axis == 2` and draw a sample.
    fresh = self._fresh_generator("tfl.GatherOp", bounds=self._BOUNDS)
    fresh.solver.add(fresh.inputs[0].expr.members.axis == 2)
    sample = fresh.next()
    self.assertIn("tfl.GatherOp(", sample)
    self.assertIn("axis=2", sample)

    # The cached generator still admits `axis == 0` and returns the same
    # instance on subsequent lookups.
    self.assertIs(
        self._cached_generator("tfl.GatherOp", bounds=self._BOUNDS), cached
    )
    self._assert_admits(cached, cached.inputs[0].expr.members.axis == 0, z3.sat)


if __name__ == "__main__":
  absltest.main()
