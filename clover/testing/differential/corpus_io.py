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

"""Corpus data structures, file I/O, op selection, and sharding for Clover."""

from collections.abc import Collection, Mapping, Sequence
import dataclasses
import json
from typing import Any

from clover.testing import mlir_bridge
from clover.testing.differential import divergence
from clover.z3_emitter import assertions
from mlir import ir

CorpusRecord = dict[str, Any]


@dataclasses.dataclass(frozen=True, order=True)
class AssertSiteId:
  """Identifies an assertion site by operation name and 0-based site index."""

  op_name: str
  site_index: int

  @classmethod
  def from_flag(cls, item: str) -> 'AssertSiteId':
    """Parses an `<Op>:<non-negative-int>` flag entry."""
    if ':' not in item:
      raise ValueError(
          f'Invalid --skip_assert entry {item!r}: expected'
          ' <Op>:<non-negative-int>.'
      )
    op_part, idx_part = item.rsplit(':', 1)
    op_part = op_part.strip()
    idx_part = idx_part.strip()
    if not op_part:
      raise ValueError(
          f'Invalid --skip_assert entry {item!r}: operation name must not be'
          ' empty.'
      )
    try:
      idx = int(idx_part)
    except ValueError as err:
      raise ValueError(
          f'Invalid --skip_assert entry {item!r}: site index {idx_part!r} must'
          ' be a non-negative integer.'
      ) from err
    if idx < 0:
      raise ValueError(
          f'Invalid --skip_assert entry {item!r}: site index must be'
          f' non-negative, got {idx}.'
      )
    return cls(op_name=op_part, site_index=idx)

  def format_flag(self) -> str:
    """Formats this site as `<op_name>:<site_index>`."""
    return f'{self.op_name}:{self.site_index}'

  def matches_op(self, candidate_op_name: str) -> bool:
    """Returns whether this site targets `candidate_op_name` (full or short)."""
    candidates = {candidate_op_name, candidate_op_name.split('.', 1)[-1]}
    return self.op_name in candidates

  def to_tuple(self) -> tuple[str, int]:
    """Returns `(op_name, site_index)` for `Z3InputGenerator`."""
    return (self.op_name, self.site_index)


@dataclasses.dataclass(frozen=True)
class CorpusByOp:
  """Corpus records grouped by `clover_op_name`."""

  records_by_op: Mapping[str, tuple[CorpusRecord, ...]] = dataclasses.field(
      default_factory=dict
  )

  def __contains__(self, op_name: str) -> bool:
    return op_name in self.records_by_op

  def for_op(self, op_name: str) -> tuple[CorpusRecord, ...]:
    """Returns the cached records for `op_name`, or `()` if absent."""
    return self.records_by_op.get(op_name, ())

  @classmethod
  def from_records_map(
      cls,
      records_by_op: Mapping[str, Sequence[Mapping[str, Any]]],
  ) -> 'CorpusByOp':
    """Builds an immutable `CorpusByOp` from per-op record sequences."""
    return cls(
        records_by_op={
            op_name: tuple(dict(rec) for rec in recs)
            for op_name, recs in records_by_op.items()
        }
    )

  def non_seed_records(self, op_name: str) -> list[CorpusRecord]:
    """Returns fresh copies of non-seed records for `op_name`."""
    return [
        dict(record)
        for record in self.records_by_op.get(op_name, ())
        if not (record.get('is_seed', False) or record.get('source') == 'seed')
    ]

  @property
  def op_names(self) -> frozenset[str]:
    """Returns all operation names present in the corpus map."""
    return frozenset(self.records_by_op)


def filter_op_names(
    all_ops: Sequence[str], requested: str, *, strict: bool = True
) -> list[str]:
  """Filters `all_ops` using `requested` (comma-separated or '*')."""
  return divergence.filter_op_names(all_ops, requested, strict=strict)


def find_all_op_names(module: ir.Module) -> list[str]:
  """Discovers all verified operation struct names declared in `module`."""
  return divergence.find_all_op_names(module)


def has_skipped_assert_for_op(
    op_name: str, skip_assert_sites: Collection[AssertSiteId] | None
) -> bool:
  """Returns whether `skip_assert_sites` skips at least one site on `op_name`."""
  if not skip_assert_sites:
    return False
  return any(site.matches_op(op_name) for site in skip_assert_sites)


def load_corpus_by_op(
    corpus_paths: Sequence[str], *, exclude_seeds: bool = True
) -> CorpusByOp:
  """Loads corpus records from `corpus_paths`, grouped by `clover_op_name`.

  Args:
    corpus_paths: JSONL corpus file paths.
    exclude_seeds: Whether to omit hand-written seed records (`is_seed: True` or
      `source == 'seed'`) so callers appending `load_seed_records` do not
      duplicate them.

  Returns:
    `CorpusByOp` mapping each `clover_op_name` to that op's records in file
    order.
  """
  by_op: dict[str, list[CorpusRecord]] = {}
  for corpus_path in corpus_paths:
    with open(corpus_path, 'r', encoding='utf-8') as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        record = json.loads(line)
        if exclude_seeds and (
            record.get('is_seed', False) or record.get('source') == 'seed'
        ):
          continue
        op_name = record.get('clover_op_name', '')
        if op_name:
          by_op.setdefault(op_name, []).append(record)
  return CorpusByOp(
      records_by_op={op: tuple(recs) for op, recs in by_op.items()}
  )


def load_seed_records(
    seed_corpus_paths: Sequence[str], selected_ops: Sequence[str]
) -> list[CorpusRecord]:
  """Loads hand-written seed records for `selected_ops`.

  Args:
    seed_corpus_paths: JSONL seed corpus files.
    selected_ops: Ops to keep records for (full or short names).

  Returns:
    The matching records, marked `is_seed: True` and `source: seed`.
  """
  selected_names = set(selected_ops) | {
      op.split('.', 1)[-1] for op in selected_ops
  }
  records: list[CorpusRecord] = []
  for seed_path in seed_corpus_paths:
    with open(seed_path, 'r', encoding='utf-8') as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        record = json.loads(line)
        record['is_seed'] = True
        record['source'] = 'seed'
        clover_op = record.get('clover_op_name', '')
        if (
            clover_op in selected_names
            or clover_op.split('.', 1)[-1] in selected_names
        ):
          records.append(record)
  return records


def make_fault_record(
    op_name: str,
    case_id: str,
    mode: str,
    site: assertions.AssertionSite,
    div_kind: str,
    upstream_expected: str,
    spec: mlir_bridge.MlirOpSpec,
    mlir_module: str,
) -> CorpusRecord:
  """Assembles a `single_fault` or `dual_fault` corpus record for `site`."""
  return {
      'assert_index': site.index,
      'case_id': case_id,
      'clover_op_name': op_name,
      'divergence_kind': div_kind,
      'expected_substr': site.message_hint,
      'upstream_expected_substr': upstream_expected,
      'mlir_module': mlir_module,
      'mlir_op_name': spec.mlir_op_name,
      'mode': mode,
      'source': 'fault',
  }


def parse_skip_asserts(items: Sequence[str]) -> set[AssertSiteId]:
  """Parses `--skip_assert` flag entries of the form `<Op>:<non-negative-int>`.

  Args:
    items: Raw `<Op>:<index>` strings.

  Returns:
    Set of parsed `AssertSiteId` instances.

  Raises:
    ValueError: If any entry is malformed or has a negative site index.
  """
  return {AssertSiteId.from_flag(item) for item in items}


def shard_op_names(
    op_names: Sequence[str], shard_index: int, num_shards: int
) -> list[str]:
  """Returns the ops that corpus shard `shard_index` of `num_shards` covers.

  Ops are sorted by name and dealt round-robin, so the shards partition
  `op_names` and the split does not depend on the order ops were discovered or
  listed in. A shard may be empty when there are more shards than ops.

  Args:
    op_names: All selected op names.
    shard_index: The shard, in `[0, num_shards)`.
    num_shards: The number of shards (at least 1).

  Returns:
    The shard's op names, sorted.

  Raises:
    ValueError: If `num_shards < 1` or `shard_index` is out of range.
  """
  if num_shards < 1:
    raise ValueError(f'num_shards must be at least 1, got {num_shards}')
  if not 0 <= shard_index < num_shards:
    raise ValueError(
        f'shard_index must be in [0, {num_shards}), got {shard_index}'
    )
  return sorted(op_names)[shard_index::num_shards]


def unmatched_op_names(all_ops: Sequence[str], requested: str) -> list[str]:
  """Returns the names in `requested` (comma-separated) matching no op."""
  return divergence.unmatched_op_names(all_ops, requested)
