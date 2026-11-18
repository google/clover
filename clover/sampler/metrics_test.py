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

"""Unit tests for diversity metrics."""

import math
from typing import Any, cast

from absl.testing import absltest
from clover import utils as clover_utils
from clover.sampler import buckets
from clover.sampler import metrics
from clover.sampler import schema as schema_lib
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir

_METRIC_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_enum"() {sym_name = "Pad", values = ["SAME", "VALID"]} : () -> ()
  "clover.declare_struct"() {sym_name = "tensor", members = [
    {name = "shape", type = !clover.optional<!clover.list<si64>>},
    {name = "element_type", type = !clover.clover_type<TYPE_META>}
  ]} : () -> ()
  "clover.declare_struct"() {sym_name = "test.MetricOp", members = [
    {name = "x", type = !clover.typeref<tensor>},
    {name = "bias", type = !clover.optional<!clover.typeref<tensor>>},
    {name = "axes", type = !clover.list<si64>},
    {name = "dtypes", type = !clover.list<!clover.clover_type<TYPE_META>>},
    {name = "flags", type = !clover.list<i1>},
    {name = "pads", type = !clover.list<!clover.typeref<Pad>>},
    {name = "scales", type = !clover.list<f32>},
    {name = "tags", type = !clover.list<!clover.string>},
    {name = "pad", type = !clover.typeref<Pad>},
    {name = "axis", type = si32},
    {name = "alpha", type = f32}
  ]} : () -> ()
  func.func @verify_test.MetricOp(%arg0: !clover.typeref<test.MetricOp>)
      attributes {clover_base_op = "test.MetricOp"} {
    func.return
  }
}
"""


class MetricsTest(z3_emitter_test_lib.Z3EmitterTestBase):
  """Tests cell/structural signatures, pairwise coverage, and entropy."""

  def _make_schema(self) -> schema_lib.OpSchema:
    """Builds a causal `OpSchema` for `test.MetricOp`."""
    seqs = ('axes', 'dtypes', 'flags', 'pads', 'scales', 'tags', 'x.shape')
    b = {f'len({k})': 2 for k in seqs}
    module = ir.Module.parse(_METRIC_IR, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.MetricOp', bounds=b)
    return schema_lib.build_schema(gen, max_rank=2, max_seq_len=2)

  def test_pairwise_entropy_and_report(self):
    """Verifies exact pairwise counts, Shannon entropy, and DiversityReport."""
    sc = self._make_schema()
    s1 = {'pad': 'SAME', 'axis': 0, 'x.is_ranked': False, 'bias.is_some': False}
    s2 = s1 | {'axis': 1}
    s3 = s1 | {'pad': 'VALID', 'x.is_ranked': True, 'len(x.shape)': 0}
    s4 = s1 | {'pad': 'VALID', 'axis': 1}
    samples = [s1, s2, s3, s4]

    # Active variables >= 2 samples:
    # - `x.is_ranked`: 3 False, 1 True -> H(3/4, 1/4) = 2 - 0.75 * log2(3)
    # - `bias.is_some`: 4 False -> 0.0
    # - `pad`: 2 'SAME', 2 'VALID' -> 1.0
    # - `axis`: 2 ZERO, 2 ONE -> 1.0
    # (`len(x.shape)` is active only in `s3`, so excluded.)
    expected_ranked_entropy = 2.0 - 0.75 * math.log2(3.0)
    expected_mean_entropy = (expected_ranked_entropy + 0.0 + 1.0 + 1.0) / 4.0

    ent = metrics.variable_entropy_bits(sc, samples)
    self.assertEqual(set(ent), {'axis', 'bias.is_some', 'pad', 'x.is_ranked'})
    self.assertAlmostEqual(ent['x.is_ranked'], expected_ranked_entropy)
    self.assertEqual(ent['bias.is_some'], 0.0)
    self.assertAlmostEqual(ent['pad'], 1.0)
    self.assertAlmostEqual(ent['axis'], 1.0)
    self.assertEqual(metrics.variable_entropy_bits(sc, [s1, s2])['pad'], 0.0)
    self.assertNotIn('len(x.shape)', ent)

    self.assertLen(
        metrics.sample_pairwise_buckets(metrics.cell_signature(sc, s1)), 6
    )
    # Distinct ordered pairs across s1 (6 new) + s2 (3 new) + s3 (9 new) +
    # s4 (2 new) = 20 exact distinct pairs.
    report = metrics.compute_diversity_report(sc, samples)
    self.assertEqual(report.op_name, 'test.MetricOp')
    self.assertEqual(report.num_samples, 4)
    self.assertEqual(report.distinct_cells, 4)
    self.assertEqual(report.distinct_structs, 3)
    self.assertEqual(report.pairwise_coverage, 20)
    self.assertAlmostEqual(report.mean_entropy_bits, expected_mean_entropy)

    empty = metrics.compute_diversity_report(sc, [])
    self.assertEqual(empty.num_samples, 0)
    self.assertEqual(empty.distinct_cells, 0)
    self.assertEqual(empty.distinct_structs, 0)
    self.assertEqual(empty.pairwise_coverage, 0)
    self.assertEqual(empty.mean_entropy_bits, 0.0)

  def test_signatures_and_gating(self):
    """Verifies cell and structural signatures across gated & list elements."""
    sc = self._make_schema()
    a1 = {
        'alpha': 1.0,
        'axes[0]': -(1 << 63),
        'axes[1]': 8,
        'axis': 0,
        'bias.is_ranked': True,
        'bias.is_some': False,
        'dtypes[0]': 'f32',
        'dtypes[1]': 'i32',
        'flags[0]': True,
        'flags[1]': False,
        'len(axes)': 1,
        'len(dtypes)': 1,
        'len(flags)': 1,
        'len(pads)': 1,
        'len(scales)': 1,
        'len(tags)': 1,
        'len(x.shape)': 1,
        'pad': 'SAME',
        'pads[0]': 'SAME',
        'pads[1]': 'VALID',
        'scales[0]': 0.5,
        'scales[1]': 2.0,
        'tags[0]': 'a',
        'tags[1]': 'b',
        'x.element_type': 'f32',
        'x.is_ranked': True,
        'x.shape[0]': 4,
        'x.shape[1]': 99,
    }
    # Vary only numerical leaves (`alpha`, `axes[0]`, `axis`, `scales[0]`, and
    # static `x.shape[0]`): `structural_signature` must remain identical!
    a2 = a1 | {
        'alpha': 2.0,
        'axes[0]': 16,
        'axis': 1,
        'scales[0]': 3.5,
        'x.shape[0]': 8,
    }
    a3 = a1 | {'x.shape[0]': clover_utils.DYNAMIC_DIM}

    cell1 = dict(metrics.cell_signature(sc, a1))
    for inactive in (
        'axes[1]',
        'bias.is_ranked',
        'dtypes[1]',
        'flags[1]',
        'pads[1]',
        'scales[1]',
        'tags[1]',
        'x.shape[1]',
    ):
      self.assertNotIn(inactive, cell1)
    # `-(1 << 63)` on an `si64` list element is `NEG_LARGE`, not `DYNAMIC`.
    self.assertEqual(cell1['axes[0]'].value, buckets.IntBucket.NEG_LARGE)
    self.assertEqual(cell1['x.shape[0]'].value, buckets.IntBucket.POW2)
    self.assertEqual(cell1['axis'].value, buckets.IntBucket.ZERO)
    self.assertEqual(cell1['alpha'].value, buckets.FloatBucket.ONE)
    self.assertEqual(cell1['scales[0]'].value, buckets.FloatBucket.UNIT_FRAC)

    st1 = metrics.structural_signature(sc, a1)
    st2 = metrics.structural_signature(sc, a2)
    st3 = metrics.structural_signature(sc, a3)
    self.assertEqual(st1, st2)
    self.assertNotEqual(st1, st3)

    st1_dict = dict(st1)
    self.assertEqual(st1_dict['x.shape[0]'], 'STATIC')
    self.assertEqual(dict(st3)['x.shape[0]'], 'DYNAMIC')

    # Categorical list elements (`BOOL`, `ENUM`, `STRING`, and
    # `TENSOR_ELEM_TYPE`) are retained with their typed scalar `Bucket`.
    self.assertEqual(
        st1_dict['dtypes[0]'],
        buckets.Bucket(schema_lib.VariableKind.TENSOR_ELEM_TYPE, 'f32'),
    )
    self.assertEqual(
        st1_dict['flags[0]'],
        buckets.Bucket(schema_lib.VariableKind.BOOL, True),
    )
    self.assertEqual(
        st1_dict['pads[0]'],
        buckets.Bucket(schema_lib.VariableKind.ENUM, 'SAME'),
    )
    self.assertEqual(
        st1_dict['tags[0]'],
        buckets.Bucket(schema_lib.VariableKind.STRING, 'a'),
    )
    for cat_key, alt_val in (
        ('dtypes[0]', 'i32'),
        ('flags[0]', False),
        ('pads[0]', 'VALID'),
        ('tags[0]', 'b'),
    ):
      with self.subTest(cat_key=cat_key):
        self.assertNotEqual(
            metrics.structural_signature(sc, a1 | {cat_key: alt_val}), st1
        )

    # Numerical scalar and list-element leaves (`INTEGER`, `FLOAT`) are omitted
    # from `structural_signature` (`len(...)` captures list topology).
    for non_struct in ('alpha', 'axes[0]', 'axis', 'scales[0]'):
      self.assertNotIn(non_struct, st1_dict)

  def test_structural_signature_rejects_unhandled_variable_kind(self):
    """Verifies exhaustive VariableKind dispatch raises ValueError."""
    bad_var = schema_lib.Variable(
        path='bad',
        kind=cast(Any, 'unexpected_kind'),
        z3_expr=None,
    )
    bad_schema = schema_lib.OpSchema('test.BadOp', {'bad': bad_var})
    with self.assertRaisesRegex(ValueError, 'Unhandled VariableKind'):
      metrics.structural_signature(bad_schema, {'bad': 1})


if __name__ == '__main__':
  absltest.main()
