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

"""Unit tests for `testing/differential/corpus_summary.py`."""

from absl.testing import absltest
from clover.testing.differential import corpus_summary


def _rec(case_id, mode, site=None, source='fault', op='t.Op'):
  return {
      'assert_index': site,
      'case_id': case_id,
      'clover_op_name': op,
      'mode': mode,
      'source': source,
  }


_BASE = [
    _rec('t.Op_valid_0', 'valid', source='sampler'),
    _rec('t.Op_valid_probe_x_len_0_1', 'valid', source='probe'),
    _rec('t.Op_single_fault_0', 'single_fault', 0),
    _rec('t.Op_single_fault_0_type_probe', 'single_fault', 0),
    _rec('t.Op_single_fault_2', 'single_fault', 2),
    _rec('t.Op_dual_fault_0_2', 'dual_fault', 0),
]


class CorpusSummaryTest(absltest.TestCase):

  def test_case_id_prefix_strips_valid_counters_only(self):
    self.assertEqual(
        corpus_summary.case_id_prefix(_BASE[1]), 't.Op_valid_probe_x_len_0'
    )
    self.assertEqual(corpus_summary.case_id_prefix(_BASE[0]), 't.Op_valid')
    self.assertEqual(
        corpus_summary.case_id_prefix(_BASE[4]), 't.Op_single_fault_2'
    )

  def test_summarize(self):
    s = corpus_summary.summarize(_BASE)
    self.assertEqual(
        s['totals'], {'t.Op': {'dual_fault': 1, 'single_fault': 3, 'valid': 2}}
    )
    self.assertEqual(
        s['fault_sites'],
        {'dual_fault': ['t.Op#0'], 'single_fault': ['t.Op#0', 't.Op#2']},
    )
    self.assertEqual(s['sources'], ['fault', 'probe', 'sampler'])
    self.assertEqual(
        s['groups']['t.Op|single_fault|0|fault'],
        {
            'case_id_prefixes': [
                't.Op_single_fault_0',
                't.Op_single_fault_0_type_probe',
            ],
            'count': 2,
        },
    )

  def test_compare_allows_valid_count_changes(self):
    moved = (
        _BASE[:1]
        + [
            _rec('t.Op_valid_probe_y_len_1_1', 'valid', source='probe'),
            _rec('t.Op_valid_probe_y_len_2_2', 'valid', source='probe'),
        ]
        + _BASE[2:]
    )
    violations, deltas = corpus_summary.compare(
        corpus_summary.summarize(_BASE), corpus_summary.summarize(moved)
    )
    self.assertEmpty(violations)
    self.assertEqual(deltas, ['t.Op: valid 2 -> 3 (+1)'])

  def test_compare_flags_lost_site_and_case_ids(self):
    lost = [r for r in _BASE if r['case_id'] != 't.Op_single_fault_2']
    violations, _ = corpus_summary.compare(
        corpus_summary.summarize(_BASE), corpus_summary.summarize(lost)
    )
    self.assertLen(violations, 2)
    self.assertIn("single_fault sites lost: ['t.Op#2']", violations[0])
    self.assertIn('fault case ids differ', violations[1])

  def test_compare_reports_type_probe_changes_as_deltas(self):
    changed = [
        r for r in _BASE if r['case_id'] != 't.Op_single_fault_0_type_probe'
    ]
    violations, deltas = corpus_summary.compare(
        corpus_summary.summarize(_BASE), corpus_summary.summarize(changed)
    )
    self.assertEmpty(violations)
    self.assertEqual(
        deltas,
        [
            "type-probe records: removed ['t.Op_single_fault_0_type_probe'],"
            ' added []'
        ],
    )

  def test_compare_flags_source_changes(self):
    changed = _BASE + [_rec('t.Op_valid_9', 'valid', source='seed')]
    violations, _ = corpus_summary.compare(
        corpus_summary.summarize(_BASE), corpus_summary.summarize(changed)
    )
    self.assertLen(violations, 1)
    self.assertIn('sources differ', violations[0])

  def test_compare_flags_lost_or_gained_zero_fault_op(self):
    with_zero_assert_op = _BASE + [
        _rec('t.ZeroAssertOp_valid_0', 'valid', source='sampler', op='t.ZeroOp')
    ]
    lost_violations, _ = corpus_summary.compare(
        corpus_summary.summarize(with_zero_assert_op),
        corpus_summary.summarize(_BASE),
    )
    self.assertIn("ops lost: ['t.ZeroOp']", lost_violations)
    gained_violations, _ = corpus_summary.compare(
        corpus_summary.summarize(_BASE),
        corpus_summary.summarize(with_zero_assert_op),
    )
    self.assertIn("ops gained: ['t.ZeroOp']", gained_violations)


if __name__ == '__main__':
  absltest.main()
