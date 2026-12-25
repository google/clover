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

"""End-to-end Z3, DiverseSampler, and MLIR bridge tests for `shaped` types."""

from absl.testing import absltest
from clover import types as types_mod
from clover.sampler import negative_sampler
from clover.sampler import sampler
from clover.sampler import schema as schema_lib
from clover.testing import mlir_bridge
from clover.z3_emitter import domain
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
from mlir.dialects import func  # pylint: disable=unused-import
from mlir.dialects import scf  # pylint: disable=unused-import
import z3


class E2eShapedOpsZ3Test(z3_emitter_test_lib.MlirFileZ3TestBase):
  """End-to-end Z3 + sampler + bridge tests for `e2e_shaped_ops.clover`."""

  MLIR_RESOURCE_PATH = (
      'clover/test/e2e_shaped_ops_verifiers.clover.mlir'
  )

  def test_pair_op_z3_constraints_and_loop_bounds(self):
    """Verifies Z3 loop bounds, subtype/supertype checks, and rejections."""
    req_bounds = z3_emitter_lib.list_required_bounds(
        self.module, 'test.ShapedPairOp'
    )
    self.assertIn('len(input.shape)', {b.key for b in req_bounds})

    gen = z3_emitter_lib.Z3InputGenerator(
        self.module,
        'test.ShapedPairOp',
        bounds={'len(input.shape)': 3, 'len(output.shape)': 3},
        default_bound=3,
    )
    self.assertEqual(self._check(gen.solver), z3.sat)

    shaped_sort = gen.clover_to_z3_sort[gen.name_to_clover_type['shaped']]
    tensor_sort = gen.clover_to_z3_sort[gen.name_to_clover_type['tensor']]
    members = gen.inputs[0].expr.members

    inp_raw = z3_utils.unwrap_value_expr(members.input)
    out_raw = z3_utils.unwrap_value_expr(members.output)
    i32_tm = z3_types.TypeMetaSort.Integer(
        32, z3_types.signedness_map['Signless']
    )
    f32_tm = z3_types.TypeMetaSort.Float(z3_types.float_format_map['F32'])

    # Plain `tensor` + `f32` is accepted.
    gen.solver.push()
    gen.solver.add(
        tensor_sort.is_fn(inp_raw),
        tensor_sort.is_fn(out_raw),
        tensor_sort.unwrap_fn(inp_raw).members.element_type == f32_tm,
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    gen.solver.pop()

    # Plain ranked `tensor` + `i32` is rejected by `verify_tensor_only_f32`.
    gen.solver.push()
    inp_tensor = tensor_sort.unwrap_fn(inp_raw)
    out_tensor = tensor_sort.unwrap_fn(out_raw)
    tensor_clover_type = gen.name_to_clover_type['tensor']
    assert isinstance(tensor_clover_type, types_mod.StructType)
    shape_type = tensor_clover_type.get_member('shape')
    assert shape_type is not None
    shape_opt_sort = domain.get_or_create_sort_for_type(gen, shape_type)
    gen.solver.add(
        tensor_sort.is_fn(inp_raw),
        tensor_sort.is_fn(out_raw),
        shape_opt_sort.is_some(inp_tensor.members.shape),
        shape_opt_sort.is_some(out_tensor.members.shape),
        inp_tensor.members.element_type == i32_tm,
    )
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()

    # Non-tensor ranked `shaped` + `i32` IS accepted (`verify_tensor_only_f32`
    # is guarded by `isinstance(inp.type, tensor)`).
    gen.solver.push()
    inp_shaped = shaped_sort.unwrap_fn(inp_raw)
    out_shaped = shaped_sort.unwrap_fn(out_raw)
    gen.solver.add(
        shaped_sort.direct_is_fn(inp_raw),
        shaped_sort.direct_is_fn(out_raw),
        shape_opt_sort.is_some(inp_shaped.members.shape),
        shape_opt_sort.is_some(out_shaped.members.shape),
        inp_shaped.members.element_type == i32_tm,
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    gen.solver.pop()

    # Mixed plain `tensor` input + non-tensor `shaped` output is rejected.
    gen.solver.push()
    gen.solver.add(
        tensor_sort.is_fn(inp_raw),
        shaped_sort.direct_is_fn(out_raw),
    )
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()

    # Non-`shaped` (untagged) input is rejected.
    gen.solver.push()
    gen.solver.add(z3.Not(shaped_sort.is_fn(inp_raw)))
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()

  def test_pair_op_diverse_and_negative_sampling_and_mlir_bridge(self):
    """Samples both `tensor` and `memref` for `ShapedPairOp` and parses MLIR output."""
    bounds = mlir_bridge.derive_sampler_bounds(
        self.module, 'test.ShapedPairOp', max_rank=3, max_dim=8
    )
    for member_name in ('input', 'output', 'opt_extra'):
      bounds.setdefault(f'len({member_name}.shape)', 3)
      bounds.setdefault(f'max({member_name}.shape)', 8)

    gen = z3_emitter_lib.Z3InputGenerator(
        self.module, 'test.ShapedPairOp', bounds=bounds, default_bound=3
    )
    sc = schema_lib.build_schema(gen, max_rank=3)
    self.assertIn('input.is_shaped', sc.by_path)
    self.assertIn('input.is_tensor', sc.by_path)

    suite = sampler.DiverseSampler(
        gen,
        config=sampler.SamplerConfig(max_rank=3, max_dim=8, seed=13),
    ).sample_suite(8)
    self.assertLen(suite.results, 8)

    saw_tensor_pair = False
    saw_memref_pair = False
    for res in suite.results:
      spec = mlir_bridge.sample_to_mlir_spec(self.module, res)
      mlir_text = spec.to_mlir_func()
      parsed = ir.Module.parse(mlir_text, self.ctx)
      self.assertIsNotNone(parsed)
      in_ty = spec.operand_type_strings[0]
      out_ty = spec.result_type_strings[0]
      if in_ty.startswith('tensor<') and out_ty.startswith('tensor<'):
        saw_tensor_pair = True
      elif in_ty.startswith('memref<') and out_ty.startswith('memref<'):
        saw_memref_pair = True

    self.assertTrue(saw_tensor_pair, 'Expected at least one plain tensor pair')
    self.assertTrue(
        saw_memref_pair, 'Expected at least one non-tensor shaped (memref) pair'
    )

    neg_gen = z3_emitter_lib.Z3InputGenerator(
        self.module,
        'test.ShapedPairOp',
        assert_verifier=False,
        bounds=bounds,
        default_bound=3,
    )
    neg_suite = negative_sampler.NegativeSampler(
        neg_gen,
        config=sampler.SamplerConfig(max_rank=3, max_dim=8, seed=17),
    ).sample_invalid_suite(4)
    self.assertNotEmpty(neg_suite.results)

  def test_variadic_op_widened_stdlib_is_ranked_and_type_preservation(self):
    """Verifies `ShapedVariadicOp` calling widened `clover.is_ranked` on `shaped`."""
    gen = z3_emitter_lib.Z3InputGenerator(
        self.module,
        'test.ShapedVariadicOp',
        bounds={'len(inputs)': 2, 'len(output.shape)': 3},
        default_bound=3,
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    sample = gen.next()
    self.assertIsNotNone(sample)
    self.assertNotEmpty(sample)


if __name__ == '__main__':
  absltest.main()
