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

"""Checks diff-config effects on the generated e2e corpus.

These read the `clover_differential_test` genrule outputs, so they cover the
BUILD wiring (`diff_config = ...`) as well as the generator.
"""

import json

from absl.testing import absltest
from clover.testing.differential import mutation_targets

_SOURCES = frozenset({'fault', 'probe', 'sampler', 'seed'})
_TYPED_GETTERS_UPSTREAM = frozenset({
    'opt_ranked must be 1D',
    'opt_ranked must be ranked',
    'output must be 1D',
    'output must be ranked',
    'ranked must be 1D',
    'ranked must be ranked',
})


def _load(rel_path: str) -> list[dict[str, object]]:
  path = mutation_targets.resolve_clover_data_file(rel_path)
  with open(path, encoding='utf-8') as f:
    return [json.loads(line) for line in f if line.strip()]


class DiffCorpusProvenanceTest(absltest.TestCase):

  def test_every_record_has_a_known_source(self):
    rel = 'test/e2e_ops_diff_test_corpus.jsonl'
    for r in _load(rel):
      self.assertIn(r.get('source'), _SOURCES, (rel, r.get('case_id')))
      self.assertEqual(
          r.get('is_seed', False), r['source'] == 'seed', r.get('case_id')
      )

  def test_e2e_upstream_diagnostics(self):
    records = _load('test/e2e_ops_diff_test_corpus.jsonl')
    faults = [r for r in records if r['mode'] in ('single_fault', 'dual_fault')]
    self.assertNotEmpty(faults)
    seen = set()
    for r in faults:
      if (
          r['clover_op_name'] == 'test.TypedGettersOp'
          and r['expected_substr'] in _TYPED_GETTERS_UPSTREAM
      ):
        seen.add(r['expected_substr'])
        self.assertEqual(r['upstream_expected_substr'], 'must be 1D tensor')
      else:
        self.assertEqual(
            r['upstream_expected_substr'], r['expected_substr'], r['case_id']
        )
    self.assertNotEmpty(seen)


if __name__ == '__main__':
  absltest.main()
