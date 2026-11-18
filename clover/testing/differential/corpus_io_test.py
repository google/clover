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

"""Unit tests for `testing/differential/corpus_io.py`."""

import json

from absl.testing import absltest
from clover import clover_dialect
from clover.testing.differential import corpus_io
from mlir import ir


class CorpusIoTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True
    self.enter_context(self.ctx)
    self.loc = self.enter_context(ir.Location.unknown(self.ctx))

  def test_find_all_op_names_ignores_unverified_structs(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.VerifiedOp",
        cpp_namespace = "mlir::test",
        members = []
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.UnverifiedOp",
        cpp_namespace = "mlir::test",
        mlir_op_name = "test.unverified",
        members = []
      } : () -> ()
      func.func @verify_test.VerifiedOp(%arg0: !clover.typeref<test.VerifiedOp>) attributes {clover_base_op = "test.VerifiedOp"} {
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    self.assertEqual(corpus_io.find_all_op_names(mod), ['test.VerifiedOp'])

  def test_load_corpus_by_op_groups_and_filters_seeds(self):
    f1 = self.create_tempfile(
        content=(
            json.dumps({
                'case_id': 'a_valid_0',
                'clover_op_name': 'test.OpA',
                'source': 'sampler',
            })
            + '\n\n'
            + json.dumps({
                'case_id': 'a_seed_0',
                'clover_op_name': 'test.OpA',
                'is_seed': True,
                'source': 'seed',
            })
            + '\n'
        )
    )
    f2 = self.create_tempfile(
        content=(
            json.dumps({
                'case_id': 'b_valid_0',
                'clover_op_name': 'test.OpB',
                'source': 'probe',
            })
            + '\n'
            + json.dumps({
                'case_id': 'a_fault_0',
                'clover_op_name': 'test.OpA',
                'source': 'fault',
            })
            + '\n'
        )
    )

    no_seeds = corpus_io.load_corpus_by_op([f1.full_path, f2.full_path])
    self.assertIsInstance(no_seeds, corpus_io.CorpusByOp)
    self.assertEqual(no_seeds.op_names, frozenset({'test.OpA', 'test.OpB'}))
    self.assertIn('test.OpA', no_seeds)
    self.assertNotIn('test.MissingOp', no_seeds)
    self.assertEqual(no_seeds.for_op('test.MissingOp'), ())
    self.assertEqual(
        {
            op: [r['case_id'] for r in recs]
            for op, recs in no_seeds.records_by_op.items()
        },
        {
            'test.OpA': ['a_valid_0', 'a_fault_0'],
            'test.OpB': ['b_valid_0'],
        },
    )

    with_seeds = corpus_io.load_corpus_by_op(
        [f1.full_path, f2.full_path], exclude_seeds=False
    )
    self.assertEqual(
        [r['case_id'] for r in with_seeds.for_op('test.OpA')],
        ['a_valid_0', 'a_seed_0', 'a_fault_0'],
    )
    self.assertEqual(
        [r['case_id'] for r in with_seeds.non_seed_records('test.OpA')],
        ['a_valid_0', 'a_fault_0'],
    )

  def test_load_seed_records_marks_source(self):
    path = self.create_tempfile(
        content=(
            json.dumps({'case_id': 'a', 'clover_op_name': 'tfl.PadOp'})
            + '\n'
            + json.dumps({'case_id': 'b', 'clover_op_name': 'PadOp'})
            + '\n'
            + json.dumps({'case_id': 'c', 'clover_op_name': 'tfl.AddOp'})
            + '\n'
        )
    ).full_path
    records = corpus_io.load_seed_records([path], ['tfl.PadOp'])
    self.assertEqual(
        records,
        [
            {
                'case_id': 'a',
                'clover_op_name': 'tfl.PadOp',
                'is_seed': True,
                'source': 'seed',
            },
            {
                'case_id': 'b',
                'clover_op_name': 'PadOp',
                'is_seed': True,
                'source': 'seed',
            },
        ],
    )
    short_selected = corpus_io.load_seed_records([path], ['PadOp'])
    self.assertLen(short_selected, 2)

  def test_parse_skip_asserts_and_assert_site_id(self):
    site_pad = corpus_io.AssertSiteId('tfl.PadOp', 0)
    site_rank = corpus_io.AssertSiteId('RankOp', 2)
    self.assertEqual(
        corpus_io.parse_skip_asserts(['tfl.PadOp:0', 'RankOp:2']),
        {site_pad, site_rank},
    )
    self.assertEqual(site_pad.format_flag(), 'tfl.PadOp:0')
    self.assertEqual(site_pad.to_tuple(), ('tfl.PadOp', 0))
    self.assertTrue(site_rank.matches_op('test.RankOp'))
    self.assertFalse(site_rank.matches_op('test.OtherOp'))
    self.assertEqual(sorted([site_pad, site_rank]), [site_rank, site_pad])
    for bad in ('PadOp', ':0', 'PadOp:abc', 'PadOp:-1'):
      with self.assertRaises(ValueError, msg=bad):
        corpus_io.parse_skip_asserts([bad])

  def test_shard_op_names_partitions_sorted_ops(self):
    ops = ['d.Op', 'a.Op', 'c.Op', 'b.Op', 'e.Op']
    shards = [corpus_io.shard_op_names(ops, i, 3) for i in range(3)]
    self.assertEqual(shards, [['a.Op', 'd.Op'], ['b.Op', 'e.Op'], ['c.Op']])
    self.assertCountEqual(sum(shards, []), ops)
    # The split ignores input order.
    self.assertEqual(corpus_io.shard_op_names(sorted(ops), 1, 3), shards[1])
    # More shards than ops leaves the extra shards empty.
    self.assertEqual(
        [corpus_io.shard_op_names(['a.Op'], i, 3) for i in range(3)],
        [['a.Op'], [], []],
    )
    self.assertEqual(corpus_io.shard_op_names(ops, 0, 1), sorted(ops))

  def test_shard_op_names_rejects_bad_shards(self):
    for shard_index, num_shards in ((0, 0), (3, 3), (-1, 2)):
      with self.subTest(shard_index=shard_index, num_shards=num_shards):
        with self.assertRaises(ValueError):
          corpus_io.shard_op_names(['a.Op'], shard_index, num_shards)


class FilterOpNamesTest(absltest.TestCase):

  def test_non_strict_ignores_unknown(self):
    self.assertEqual(
        corpus_io.filter_op_names(
            ['test.BroadcastOp'], 'BroadcastOp,NoSuchOp', strict=False
        ),
        ['test.BroadcastOp'],
    )

  def test_selects_full_and_short_names(self):
    all_ops = ['test.BroadcastOp', 'test.ConfinedOp', 'tfl.ReshapeOp']
    self.assertEqual(corpus_io.filter_op_names(all_ops, '*'), all_ops)
    self.assertEqual(
        corpus_io.filter_op_names(all_ops, 'BroadcastOp, tfl.ReshapeOp'),
        ['test.BroadcastOp', 'tfl.ReshapeOp'],
    )

  def test_unknown_name_raises(self):
    all_ops = ['test.BroadcastOp', 'tfl.ReshapeOp']
    with self.assertRaisesRegex(ValueError, r"\['NoSuchOp'\] match no op"):
      corpus_io.filter_op_names(all_ops, 'BroadcastOp,NoSuchOp')
    with self.assertRaisesRegex(ValueError, r"\['tfl\.\*'\] match no op"):
      corpus_io.filter_op_names(all_ops, 'tfl.*')

  def test_unmatched_op_names(self):
    self.assertEqual(
        corpus_io.unmatched_op_names(['test.A', 'tfl.B'], 'A, tfl.B,test.B, C'),
        ['C', 'test.B'],
    )
    self.assertEqual(corpus_io.unmatched_op_names(['x.A'], '*'), [])


if __name__ == '__main__':
  absltest.main()
