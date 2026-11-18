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

"""Unit tests for `testing/differential/boundary_probes.py`."""

from unittest import mock

from absl.testing import absltest
from clover.sampler import schema as schema_lib
from clover.testing.differential import boundary_probes
import z3


class BoundaryProbesTest(absltest.TestCase):

  def test_collect_probe_sequences_distinguishes_shapes(self):
    seq_sort = z3.SeqSort(z3.IntSort())
    shape_seq = z3.Const('x_shape', seq_sort)
    attr_seq = z3.Const('sizes', seq_sort)
    schema = schema_lib.OpSchema(
        op_name='test.Op',
        by_path={
            'len(x.shape)': schema_lib.Variable(
                path='len(x.shape)',
                kind=schema_lib.VariableKind.TENSOR_RANK,
                z3_expr=z3.Length(shape_seq),
                guards=(),
                int_bounds=(0, 4),
            ),
            'len(sizes)': schema_lib.Variable(
                path='len(sizes)',
                kind=schema_lib.VariableKind.SEQUENCE_LEN,
                z3_expr=z3.Length(attr_seq),
                guards=(),
                int_bounds=(0, 4),
            ),
        },
    )
    seqs = boundary_probes._collect_probe_sequences(schema)
    self.assertEqual(
        [(label, allow_neg) for _, _, label, allow_neg in seqs.int_sequences],
        [('x.shape', False), ('sizes', True)],
    )
    self.assertEqual(
        [label for _, _, label in seqs.shape_sequences], ['x.shape']
    )

  def test_draw_round_robin(self):
    tried = []

    def try_item(item):
      tried.append(item)
      return not item.endswith('x')

    families = [
        iter(['a1x', 'a2', 'a3']),
        iter(['b1', 'b2']),
        iter([]),
        iter(['c1x', 'c2x']),
        iter(['d1']),
    ]
    accepted = boundary_probes.draw_round_robin(families, try_item, 4)
    self.assertEqual(accepted, 4)
    # Every family with an acceptable item gets one before any gets a second;
    # rejected items do not use up a turn; the budget stops the draw.
    self.assertEqual(tried, ['a1x', 'a2', 'b1', 'c1x', 'c2x', 'd1', 'a3'])

  def test_draw_round_robin_exhausts_families(self):
    families = [iter([1, 2, 3]), iter([4])]
    accepted = boundary_probes.draw_round_robin(families, lambda _: True, 100)
    self.assertEqual(accepted, 4)

  def test_int_sequence_probes_omits_negatives_when_disallowed(self):
    seq = z3.Const('s', z3.SeqSort(z3.IntSort()))
    with_neg = [
        label
        for _, label in boundary_probes._int_sequence_probes(
            seq, (), 's', allow_negative=True
        )
    ]
    without_neg = [
        label
        for _, label in boundary_probes._int_sequence_probes(
            seq, (), 's', allow_negative=False
        )
    ]
    self.assertEqual(with_neg[:3], ['s_two_m1', 's_len_0', 's_len_6'])
    self.assertIn('s_elem_0_-1', with_neg)
    self.assertIn('s_elem_0_-2', with_neg)
    self.assertNotIn('s_two_m1', without_neg)
    self.assertFalse(
        any('_-1' in label or '_-2' in label for label in without_neg),
        without_neg,
    )
    self.assertEqual(without_neg[:2], ['s_len_0', 's_len_6'])
    self.assertIn('s_elem_0_0', without_neg)
    self.assertIn('s_elem_0_6', without_neg)

  def test_scalar_int_probes_excludes_list_elements(self):
    """Scalar int probes target scalar integers, skipping `list<int>` elements."""
    sc = schema_lib.OpSchema(
        op_name='test.IntProbeOp',
        by_path={
            'axis': schema_lib.Variable(
                path='axis',
                kind=schema_lib.VariableKind.INTEGER,
                z3_expr=z3.Int('axis'),
            ),
            'constant_ints_0[0]': schema_lib.Variable(
                path='constant_ints_0[0]',
                kind=schema_lib.VariableKind.INTEGER,
                z3_expr=z3.Int('constant_ints_0_0'),
            ),
            'items[0].stride': schema_lib.Variable(
                path='items[0].stride',
                kind=schema_lib.VariableKind.INTEGER,
                z3_expr=z3.Int('item0_stride'),
            ),
        },
    )
    labels = [label for _, label in boundary_probes._scalar_int_probes(sc)]
    self.assertTrue(any(label.startswith('axis_') for label in labels))
    self.assertTrue(
        any(label.startswith('items[0].stride_') for label in labels)
    )
    self.assertFalse(
        any(label.startswith('constant_ints_0[0]_') for label in labels)
    )

  def test_shape_pair_probes(self):
    seq_sort = z3.SeqSort(z3.IntSort())
    a = z3.Const('a', seq_sort)
    b = z3.Const('b', seq_sort)
    labels = [
        label
        for _, label in boundary_probes.shape_pair_probes(
            [(a, (), 'a'), (b, (), 'b')]
        )
    ]
    self.assertEqual(
        labels,
        [
            'a_b_len_neq',
            'a_rank_b_dim0_neq',
            'b_rank_a_dim0_neq',
            'a_b_dim0_neq',
        ],
    )
    # A rank-vs-leading-extent probe is satisfiable on its own.
    solver = z3.Solver()
    solver.add(
        next(
            p
            for p, label in boundary_probes.shape_pair_probes(
                [(a, (), 'a'), (b, (), 'b')]
            )
            if label == 'a_rank_b_dim0_neq'
        )
    )
    self.assertEqual(solver.check(), z3.sat)
    self.assertEmpty(list(boundary_probes.shape_pair_probes([(a, (), 'a')])))

  def test_sample_boundary_valid_cases_does_not_starve_int_sequences(self):
    seq_sort = z3.SeqSort(z3.IntSort())
    seq_a = z3.Const('a_shape', seq_sort)
    seq_b = z3.Const('b_shape', seq_sort)
    solver = z3.Solver()
    # Force seq_a rank == 2 so its early length probes (len_0, len_6) are
    # UNSAT while elem_0_6 is SAT; seq_b has len_0 SAT immediately. Each
    # sequence gets its own round-robin family so seq_b cannot starve seq_a.
    solver.add(z3.Length(seq_a) == 2)
    solver.add(z3.Length(seq_b) <= 6)
    schema = schema_lib.OpSchema(
        op_name='test.Op',
        by_path={
            'len(a.shape)': schema_lib.Variable(
                path='len(a.shape)',
                kind=schema_lib.VariableKind.TENSOR_RANK,
                z3_expr=z3.Length(seq_a),
                guards=(),
                int_bounds=(2, 2),
            ),
            'len(b.shape)': schema_lib.Variable(
                path='len(b.shape)',
                kind=schema_lib.VariableKind.TENSOR_RANK,
                z3_expr=z3.Length(seq_b),
                guards=(),
                int_bounds=(0, 6),
            ),
        },
    )

    records = []
    emitted = 0

    def fake_model_to_spec(module, op_name, gen, schema, model):
      del module, op_name, gen, schema, model
      nonlocal emitted
      emitted += 1
      spec = mock.Mock(mlir_op_name='test.Op')
      spec.to_mlir_module.return_value = f'module #{emitted}'
      return spec

    with mock.patch.object(
        boundary_probes, 'model_to_spec', side_effect=fake_model_to_spec
    ):
      num_valid = boundary_probes.sample_boundary_valid_cases(
          module=mock.Mock(),
          op_name='test.Op',
          gen=mock.Mock(solver=solver),
          schema=schema,
          seen_valid_mlir=set(),
          records=records,
          num_valid=0,
          budget=2,
          restore_rlimit=0,
      )

    self.assertEqual(num_valid, 2)
    self.assertEqual(
        [r['case_id'] for r in records],
        [
            'test.Op_valid_probe_a.shape_elem_0_6_0',
            'test.Op_valid_probe_b.shape_len_0_1',
        ],
    )


if __name__ == '__main__':
  absltest.main()
