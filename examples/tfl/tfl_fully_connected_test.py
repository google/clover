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

"""Z3 verifier tests for `FullyConnectedOp`."""

from absl.testing import absltest
from examples.tfl import tfl_ops_test_lib
from clover.z3_emitter import utils as z3_utils
import z3


class TflOpsTest(tfl_ops_test_lib.TflOpsTestBase):
  """Z3 verifier tests for `FullyConnectedOp`."""

  TARGET_OP_CLASSES = ("FullyConnectedOp",)

  def test_fully_connected_op_z3(self):
    """Tests `FullyConnectedOp` element types, filter rank, shape divisibility, and kernel constraints."""
    bounds = {
        "len(input.shape)": 3,
        "len(filter.shape)": 2,
        "len(bias.shape)": 2,
        "len(output.shape)": 3,
        "len(output)": 1,
        "max(input.shape)": 6,
        "max(filter.shape)": 6,
        "max(bias.shape)": 6,
        "max(output.shape)": 6,
    }
    generator = self._cached_generator(
        "tfl.FullyConnectedOp", bounds=bounds, default_bound=3
    )
    members = generator.inputs[0].expr.members
    in_ranked, in_shape = self._tensor_shape(generator, members.input)
    flt_ranked, flt_shape = self._tensor_shape(generator, members.filter)
    out0 = members.output[0]
    out_ranked, out_shape = self._tensor_shape(generator, out0)
    in_elem = self._tensor_element_type(generator, members.input)
    flt_elem = self._tensor_element_type(generator, members.filter)
    out_elem = self._tensor_element_type(generator, out0)

    tensor_type = generator.name_to_clover_type["tensor"]
    tensor_sort = generator.clover_to_z3_sort[tensor_type]
    bias_raw = z3_utils.unwrap_value_expr(members.bias)
    bias_is_tensor = (
        tensor_sort.is_fn(bias_raw)
        if bias_raw.sort() == generator.opaque_runtime_sort
        else z3.BoolVal(True)
    )
    bias_elem = self._tensor_element_type(generator, members.bias)
    bias_ranked, bias_shape = self._tensor_shape(generator, members.bias)

    # 1. Element type constraints:
    # input and filter allowed types: f16, f32.
    for allowed in ("f16", "f32"):
      self._assert_admits(
          generator, in_elem == self._z3_type_meta(generator, allowed), z3.sat
      )
      self._assert_admits(
          generator, flt_elem == self._z3_type_meta(generator, allowed), z3.sat
      )
      self._assert_admits(
          generator, out_elem == self._z3_type_meta(generator, allowed), z3.sat
      )

    # Disallowed input/filter element types: f64, i32.
    self._assert_admits(
        generator, in_elem == self._z3_type_meta(generator, "f64"), z3.unsat
    )
    self._assert_admits(
        generator, in_elem == self._z3_type_meta(generator, "i32"), z3.unsat
    )
    self._assert_admits(
        generator, flt_elem == self._z3_type_meta(generator, "f64"), z3.unsat
    )
    self._assert_admits(
        generator, flt_elem == self._z3_type_meta(generator, "i32"), z3.unsat
    )
    # Disallowed output element types: f64, i64.
    self._assert_admits(
        generator, out_elem == self._z3_type_meta(generator, "f64"), z3.unsat
    )
    self._assert_admits(
        generator, out_elem == self._z3_type_meta(generator, "i64"), z3.unsat
    )

    # Bias allowed types when present: f16, f32.
    for allowed in ("f16", "f32"):
      self._assert_admits(
          generator,
          z3.And(
              bias_is_tensor,
              bias_elem == self._z3_type_meta(generator, allowed),
          ),
          z3.sat,
      )
    # Bias disallowed types when present: f64, i64.
    self._assert_admits(
        generator,
        z3.And(
            bias_is_tensor, bias_elem == self._z3_type_meta(generator, "f64")
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            bias_is_tensor, bias_elem == self._z3_type_meta(generator, "i64")
        ),
        z3.unsat,
    )

    # 2. Filter rank constraint: must be 2-D when ranked.
    self._assert_admits(
        generator,
        z3.And(flt_ranked, z3.Length(flt_shape) == 2),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(flt_ranked, z3.Length(flt_shape) == 1),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(flt_ranked, z3.Length(flt_shape) == 3),
        z3.unsat,
    )

    # 3. Shape divisibility and batch consistency:
    # 2D input (2x3) with 2D filter (4x3): input_elements = 6, z_in = 3. 6 % 3 == 0.
    # Output is 2x4: output_elements = 8, z_out = 4. 8 % 4 == 0.
    # 6 // 3 == 8 // 4 == 2.
    in_2x3 = z3.And(
        in_ranked,
        z3.Length(in_shape) == 2,
        in_shape[0] == 2,
        in_shape[1] == 3,
    )
    flt_4x3 = z3.And(
        flt_ranked,
        z3.Length(flt_shape) == 2,
        flt_shape[0] == 4,
        flt_shape[1] == 3,
    )
    out_2x4 = z3.And(
        out_ranked,
        z3.Length(out_shape) == 2,
        out_shape[0] == 2,
        out_shape[1] == 4,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_2x3,
            flt_4x3,
            out_2x4,
            members.weights_format == z3.StringVal("DEFAULT"),
            members.keep_num_dims == False,
        ),
        z3.sat,
    )

    # Batch mismatch: input 2x3, filter 4x3, but output 3x4 (batch 3 != 2).
    out_3x4 = z3.And(
        out_ranked,
        z3.Length(out_shape) == 2,
        out_shape[0] == 3,
        out_shape[1] == 4,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_2x3,
            flt_4x3,
            out_3x4,
            members.weights_format == z3.StringVal("DEFAULT"),
            members.keep_num_dims == False,
        ),
        z3.unsat,
    )

    # 4. Bias shape consistency from kernel Prepare:
    # When filter is 4x3 (filter dim 0 is 4), 1D bias with 4 elements is admitted.
    bias_1d_4 = z3.And(
        bias_is_tensor,
        bias_ranked,
        z3.Length(bias_shape) == 1,
        bias_shape[0] == 4,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_2x3,
            flt_4x3,
            out_2x4,
            bias_1d_4,
            members.weights_format == z3.StringVal("DEFAULT"),
            members.keep_num_dims == False,
        ),
        z3.sat,
    )
    # 1D bias with 5 elements does not match filter dim 0 (4) -> unsat.
    bias_1d_5 = z3.And(
        bias_is_tensor,
        bias_ranked,
        z3.Length(bias_shape) == 1,
        bias_shape[0] == 5,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_2x3,
            flt_4x3,
            out_2x4,
            bias_1d_5,
            members.weights_format == z3.StringVal("DEFAULT"),
            members.keep_num_dims == False,
        ),
        z3.unsat,
    )

    # 5. keep_num_dims:
    # When keep_num_dims is false, output rank must be 2.
    out_3d = z3.And(out_ranked, z3.Length(out_shape) == 3)
    self._assert_admits(
        generator,
        z3.And(
            in_2x3,
            flt_4x3,
            out_3d,
            members.weights_format == z3.StringVal("DEFAULT"),
            members.keep_num_dims == False,
        ),
        z3.unsat,
    )

    # When keep_num_dims is true:
    # 3D input 2x1x3, 2D filter 4x3 -> 3D output 2x1x4.
    in_2x1x3 = z3.And(
        in_ranked,
        z3.Length(in_shape) == 3,
        in_shape[0] == 2,
        in_shape[1] == 1,
        in_shape[2] == 3,
    )
    out_2x1x4 = z3.And(
        out_ranked,
        z3.Length(out_shape) == 3,
        out_shape[0] == 2,
        out_shape[1] == 1,
        out_shape[2] == 4,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_2x1x3,
            flt_4x3,
            out_2x1x4,
            members.weights_format == z3.StringVal("DEFAULT"),
            members.keep_num_dims == True,
        ),
        z3.sat,
    )
    # When keep_num_dims is true, 2D output 2x4 is rejected.
    self._assert_admits(
        generator,
        z3.And(
            in_2x1x3,
            flt_4x3,
            out_2x4,
            members.weights_format == z3.StringVal("DEFAULT"),
            members.keep_num_dims == True,
        ),
        z3.unsat,
    )
    # When keep_num_dims is true, output trailing dim mismatch (2x1x5 vs filter rows 4) is rejected.
    out_2x1x5 = z3.And(
        out_ranked,
        z3.Length(out_shape) == 3,
        out_shape[0] == 2,
        out_shape[1] == 1,
        out_shape[2] == 5,
    )
    self._assert_admits(
        generator,
        z3.And(
            in_2x1x3,
            flt_4x3,
            out_2x1x5,
            members.weights_format == z3.StringVal("DEFAULT"),
            members.keep_num_dims == True,
        ),
        z3.unsat,
    )

    # 6. String enum attribute constraints:
    # fused_activation_function allowed values: NONE, RELU, RELU_N1_TO_1,
    # RELU6, TANH, SIGN_BIT.
    for allowed_act in (
        "NONE",
        "RELU",
        "RELU_N1_TO_1",
        "RELU6",
        "TANH",
        "SIGN_BIT",
    ):
      self._assert_admits(
          generator,
          members.fused_activation_function == z3.StringVal(allowed_act),
          z3.sat,
      )
    # fused_activation_function disallowed string: "b".
    self._assert_admits(
        generator,
        members.fused_activation_function == z3.StringVal("b"),
        z3.unsat,
    )

    # weights_format allowed values: DEFAULT, SHUFFLED4x16INT8.
    for allowed_fmt in ("DEFAULT", "SHUFFLED4x16INT8"):
      self._assert_admits(
          generator,
          members.weights_format == z3.StringVal(allowed_fmt),
          z3.sat,
      )
    # weights_format disallowed string: "b".
    self._assert_admits(
        generator,
        members.weights_format == z3.StringVal("b"),
        z3.unsat,
    )

    # 7. Model sampling via generator.next().
    gen = self._fresh_generator(
        "tfl.FullyConnectedOp", bounds=bounds, default_bound=3
    )
    sample1 = gen.next()
    sample2 = gen.next()
    self.assertIn("tfl.FullyConnectedOp(", sample1)
    self.assertIn("tfl.FullyConnectedOp(", sample2)
    self.assertNotEqual(sample1, sample2)


if __name__ == "__main__":
  absltest.main()
