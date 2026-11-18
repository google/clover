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

"""Summarizes a differential-test corpus, and compares two corpora.

Corpora are deterministic for a fixed binary but not byte-stable across
refactors of corpus generation: Z3's models depend on AST-id reuse, which
depends on when Python releases Z3 objects. Refactors are
therefore checked by comparing summaries, not SHAs:

  corpus_summary --corpus=new.jsonl --baseline=old.jsonl

prints both summaries' differences and exits non-zero if fault-site coverage,
the primary fault records' case ids, or the `source` categories changed.
Model-dependent records are reported as deltas instead: valid-record counts
per op (sampler and probe records) and single-fault type-probe records, which
exist only when a small-rlimit check happens to succeed.
"""

import collections
from collections.abc import Iterable, Mapping, Sequence
import json
import re
import sys
from typing import Any

from absl import app
from absl import flags

_BASELINE = flags.DEFINE_string(
    'baseline',
    None,
    'Optional baseline corpus JSONL to compare --corpus against.',
)
_CORPUS = flags.DEFINE_string('corpus', None, 'Corpus JSONL to summarize.')

_FAULT_MODES = ('dual_fault', 'single_fault')
_TYPE_PROBE_SUFFIX = '_type_probe'
_TRAILING_COUNTER = re.compile(r'_\d+$')


def load_corpus(path: str) -> list[dict[str, Any]]:
  """Reads the records of a JSONL corpus."""
  with open(path, 'r', encoding='utf-8') as f:
    return [json.loads(line) for line in f if line.strip()]


def case_id_prefix(record: Mapping[str, Any]) -> str:
  """Returns `record`'s case id without the running counter of valid records.

  Valid case ids end in a per-op counter (`..._valid_3`,
  `..._valid_probe_x.shape_len_0_17`) that shifts whenever an earlier record
  appears or disappears. Fault case ids name their assert sites and are kept
  whole.

  Args:
    record: A corpus record.

  Returns:
    The comparable case id.
  """
  case_id = record['case_id']
  if record.get('mode') == 'valid':
    return _TRAILING_COUNTER.sub('', case_id)
  return case_id


def summarize(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
  """Builds a canonical, JSON-serializable summary of corpus records.

  Args:
    records: Corpus records.

  Returns:
    A dict with:
    - `groups`: per `op|mode|site|source`, the record count and the sorted
      case-id prefixes;
    - `totals`: per op, the number of records per mode;
    - `fault_sites`: per fault mode, the sorted `op#site` keys covered;
    - `sources`: the sorted `source` values present.
  """
  groups: dict[str, dict[str, Any]] = {}
  totals: dict[str, collections.Counter[str]] = collections.defaultdict(
      collections.Counter
  )
  fault_sites: dict[str, set[str]] = {m: set() for m in _FAULT_MODES}
  sources: set[str] = set()
  for r in records:
    op = r.get('clover_op_name', '')
    mode = r.get('mode', '')
    site = r.get('assert_index')
    source = r.get('source', '')
    key = f'{op}|{mode}|{"" if site is None else site}|{source}'
    group = groups.setdefault(key, {'count': 0, 'case_id_prefixes': set()})
    group['count'] += 1
    group['case_id_prefixes'].add(case_id_prefix(r))
    totals[op][mode] += 1
    if mode in fault_sites:
      fault_sites[mode].add(f'{op}#{site}')
    sources.add(source)
  return {
      'fault_sites': {m: sorted(v) for m, v in sorted(fault_sites.items())},
      'groups': {
          k: {
              'case_id_prefixes': sorted(v['case_id_prefixes']),
              'count': v['count'],
          }
          for k, v in sorted(groups.items())
      },
      'sources': sorted(sources),
      'totals': {
          op: dict(sorted(c.items())) for op, c in sorted(totals.items())
      },
  }


def _fault_case_ids(
    summary: Mapping[str, Any], *, type_probes: bool
) -> set[str]:
  """Returns the fault case ids: type-probe ones, or the primary ones."""
  ids: set[str] = set()
  for key, group in summary['groups'].items():
    if key.split('|')[1] not in _FAULT_MODES:
      continue
    ids.update(
        cid
        for cid in group['case_id_prefixes']
        if cid.endswith(_TYPE_PROBE_SUFFIX) == type_probes
    )
  return ids


def compare(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
  """Compares two summaries.

  Args:
    baseline: Summary of the reference corpus.
    candidate: Summary of the corpus under test.

  Returns:
    `(violations, deltas)`. `violations` lists required properties that
    differ: covered operations, fault-site coverage, primary fault case ids,
    and `source` categories. `deltas` lists allowed, model-dependent changes:
    per-op valid-record counts and type-probe fault records.
  """
  violations: list[str] = []
  lost_ops = sorted(set(baseline['totals']) - set(candidate['totals']))
  gained_ops = sorted(set(candidate['totals']) - set(baseline['totals']))
  if lost_ops:
    violations.append(f'ops lost: {lost_ops}')
  if gained_ops:
    violations.append(f'ops gained: {gained_ops}')
  for mode in _FAULT_MODES:
    lost = sorted(
        set(baseline['fault_sites'][mode]) - set(candidate['fault_sites'][mode])
    )
    gained = sorted(
        set(candidate['fault_sites'][mode]) - set(baseline['fault_sites'][mode])
    )
    if lost:
      violations.append(f'{mode} sites lost: {lost}')
    if gained:
      violations.append(f'{mode} sites gained: {gained}')
  base_ids = _fault_case_ids(baseline, type_probes=False)
  cand_ids = _fault_case_ids(candidate, type_probes=False)
  if base_ids != cand_ids:
    violations.append(
        f'fault case ids differ: removed {sorted(base_ids - cand_ids)}, added'
        f' {sorted(cand_ids - base_ids)}'
    )
  if baseline['sources'] != candidate['sources']:
    violations.append(
        f'sources differ: {baseline["sources"]} -> {candidate["sources"]}'
    )

  deltas: list[str] = []
  base_tp = _fault_case_ids(baseline, type_probes=True)
  cand_tp = _fault_case_ids(candidate, type_probes=True)
  if base_tp != cand_tp:
    deltas.append(
        f'type-probe records: removed {sorted(base_tp - cand_tp)}, added'
        f' {sorted(cand_tp - base_tp)}'
    )
  for op in sorted(set(baseline['totals']) | set(candidate['totals'])):
    before = baseline['totals'].get(op, {}).get('valid', 0)
    after = candidate['totals'].get(op, {}).get('valid', 0)
    if before != after:
      deltas.append(f'{op}: valid {before} -> {after} ({after - before:+d})')
  return violations, deltas


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many positional arguments.')
  if not _CORPUS.value:
    raise app.UsageError('--corpus must be specified.')
  candidate = summarize(load_corpus(_CORPUS.value))
  if not _BASELINE.value:
    print(json.dumps(candidate, indent=1, sort_keys=True))
    return
  violations, deltas = compare(
      summarize(load_corpus(_BASELINE.value)), candidate
  )
  for line in deltas:
    print(f'delta: {line}')
  for line in violations:
    print(f'VIOLATION: {line}')
  if violations:
    sys.exit(1)
  print('OK: fault coverage, primary fault case ids and sources unchanged.')


if __name__ == '__main__':
  app.run(main)
