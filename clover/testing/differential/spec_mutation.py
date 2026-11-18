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

"""Spec-mutation (spec + C++ mutation versus upstream) Clover mutation helpers.

In spec-mutation testing (`--mode=spec`; see `testing/differential/DESIGN.md`
"Mutation runner"), one upstream-enforced assert site is removed from both the
Clover spec (`skip_assert`) and C++ (`CLOVER_SKIP_ASSERT`), that op's corpus is
regenerated from the mutated spec, and a catch is recorded when upstream
`mlir::verify` or dialect runtime constraints disagree with the mutated Clover
verifier.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import json
import multiprocessing
import os
import tempfile
from typing import Any

from clover.testing import mlir_bridge
from clover.testing.differential import corpus_io
from clover.testing.differential import diff_config
from clover.testing.differential import diff_corpus_gen_main
from clover.testing.differential import divergence
from clover.z3_emitter import assertions
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
import z3

UPSTREAM_ENFORCED_KINDS = frozenset({
    '',
    'runtime-constraint',
    'truncated-diagnostic',
    'upstream-quirk',
})


@dataclasses.dataclass(frozen=True)
class EquivalenceClassification:
  """Z3 equivalence classification for a surviving spec mutant."""

  kind: str
  reason: str = ''


@dataclasses.dataclass(frozen=True)
class ModuleSpecMutationJobs:
  """Upstream-enforced assertion sites to regenerate for one Clover IR module."""

  module: ir.Module
  sites: tuple[corpus_io.AssertSiteId, ...]


@dataclasses.dataclass(frozen=True)
class OpSpecMutantCorpora:
  """Regenerated spec-mutant corpora for a single op, keyed by site index."""

  records_by_site_index: Mapping[int, tuple[corpus_io.CorpusRecord, ...]] = (
      dataclasses.field(default_factory=dict)
  )

  def __contains__(self, site_index: int) -> bool:
    return site_index in self.records_by_site_index

  def for_site(self, site_index: int) -> tuple[corpus_io.CorpusRecord, ...]:
    """Returns the regenerated records for `site_index`, or `()`."""
    return self.records_by_site_index.get(site_index, ())


@dataclasses.dataclass(frozen=True)
class SpecMutantCorpora:
  """Regenerated spec-mutant corpora across operations and assert sites."""

  by_op: Mapping[str, OpSpecMutantCorpora] = dataclasses.field(
      default_factory=dict
  )

  @classmethod
  def from_site_records(
      cls,
      records_by_site: Mapping[
          corpus_io.AssertSiteId,
          Sequence[Mapping[str, Any]],
      ],
  ) -> 'SpecMutantCorpora':
    """Builds a `SpecMutantCorpora` grouped by op from per-site records."""
    grouped: dict[str, dict[int, tuple[corpus_io.CorpusRecord, ...]]] = {}
    for site, recs in records_by_site.items():
      grouped.setdefault(site.op_name, {})[site.site_index] = tuple(
          dict(r) for r in recs
      )
    return cls(
        by_op={
            op_name: OpSpecMutantCorpora(records_by_site_index=site_map)
            for op_name, site_map in grouped.items()
        }
    )

  def for_op(self, op_name: str) -> OpSpecMutantCorpora:
    """Returns the `OpSpecMutantCorpora` for `op_name`, or an empty container."""
    return self.by_op.get(op_name, OpSpecMutantCorpora())

  def for_site(
      self, site: corpus_io.AssertSiteId
  ) -> tuple[corpus_io.CorpusRecord, ...]:
    """Returns the regenerated records for `site`, or `()`."""
    return self.for_op(site.op_name).for_site(site.site_index)

  @property
  def sites(self) -> frozenset[corpus_io.AssertSiteId]:
    """Returns all `(op_name, site_index)` sites present in this collection."""
    all_sites: set[corpus_io.AssertSiteId] = set()
    for op_name, op_corpora in self.by_op.items():
      for site_index in op_corpora.records_by_site_index:
        all_sites.add(
            corpus_io.AssertSiteId(op_name=op_name, site_index=site_index)
        )
    return frozenset(all_sites)


@dataclasses.dataclass(frozen=True)
class _ModuleSiteJob:
  """Flattened spec-mutant corpus-regeneration job for one module and site."""

  module: ir.Module
  site: corpus_io.AssertSiteId


def site_divergence_kind(site: assertions.AssertionSite) -> str:
  """Returns the divergence kind of `site`, or '' if unannotated."""
  return (
      divergence.parse_divergence(site.divergence).kind
      if site.divergence
      else ''
  )


def upstream_enforced_site_indices(
    module: ir.Module,
    op_name: str,
    config: diff_config.DiffConfig = diff_config.EMPTY,
) -> list[int]:
  """Returns the indices of `op_name`'s sites that upstream enforces."""
  op_bounds = mlir_bridge.default_bounds(
      module, op_name, **config.for_op(op_name).bounds
  )
  gen = z3_emitter_lib.Z3InputGenerator(
      module,
      op_name,
      bounds=op_bounds,
      default_bound=16,
      track_assertions=True,
  )
  return [
      s.index
      for s in gen.assertion_sites
      if site_divergence_kind(s) in UPSTREAM_ENFORCED_KINDS
  ]


def regenerate_spec_mutant_corpora_for_modules(
    module_jobs: Sequence[ModuleSpecMutationJobs],
    *,
    base_corpus: corpus_io.CorpusByOp | None = None,
    config: diff_config.DiffConfig = diff_config.EMPTY,
    max_workers: int = 1,
    samples_per_op: int = 12,
    seed: int = 42,
) -> SpecMutantCorpora:
  """Regenerates spec-mutant corpora across one or more Clover IR modules.

  In spec-mutation testing (spec + C++ mutation vs. upstream; see module
  docstring and `testing/differential/DESIGN.md`), each job removes one
  upstream-enforced assert site from the spec and regenerates only that op's
  corpus (without seeds) while forwarding `base_corpus` for any unmutated ops.
  Jobs across all modules are independent and share one worker pool when
  `max_workers > 1`.

  Args:
    module_jobs: Per-module `ModuleSpecMutationJobs` batches to regenerate.
    base_corpus: Optional cached per-op base corpus records.
    config: Op-specific tuning from `*_diff_config.json`.
    max_workers: Maximum worker processes; `<= 1` runs in-process.
    samples_per_op: Number of `DiverseSampler` valid samples per job.
    seed: Random and Z3 seed.

  Returns:
    `SpecMutantCorpora` grouped by operation and site index.
  """
  flat_jobs: list[_ModuleSiteJob] = []
  for mod_batch in module_jobs:
    for site in mod_batch.sites:
      flat_jobs.append(_ModuleSiteJob(module=mod_batch.module, site=site))
  if not flat_jobs:
    return SpecMutantCorpora()
  if max_workers <= 1 or len(flat_jobs) == 1:
    return SpecMutantCorpora.from_site_records({
        job.site: diff_corpus_gen_main.generate_corpus_records(
            job.module,
            [job.site.op_name],
            base_corpus=base_corpus,
            config=config,
            isolate_ops=max_workers > 1,
            samples_per_op=samples_per_op,
            seed=seed,
            skip_assert_sites={job.site},
        )
        for job in flat_jobs
    })
  mod_strs: dict[int, str] = {}
  worker_args: list[diff_corpus_gen_main.OpWorkerRequest] = []
  for job in flat_jobs:
    mod_id = id(job.module)
    if mod_id not in mod_strs:
      mod_strs[mod_id] = str(job.module)
    worker_args.append(
        diff_corpus_gen_main.OpWorkerRequest(
            module_str=mod_strs[mod_id],
            op_name=job.site.op_name,
            op_config=config.for_op(job.site.op_name),
            samples_per_op=samples_per_op,
            seed=seed,
            skip_assert_sites=frozenset({job.site}),
        )
    )
  # As in `diff_corpus_gen_main.generate_corpus_records`: a fresh forked worker
  # per job (`maxtasksperchild=1`), so no job inherits Z3 state from another.
  with multiprocessing.get_context('fork').Pool(
      processes=min(max_workers, len(flat_jobs)), maxtasksperchild=1
  ) as pool:
    results = pool.map(
        diff_corpus_gen_main._worker_fn,  # pylint: disable=protected-access
        worker_args,
        chunksize=1,
    )
  return SpecMutantCorpora.from_site_records(
      {job.site: recs for job, recs in zip(flat_jobs, results)}
  )


def regenerate_spec_mutant_corpora(
    module: ir.Module,
    sites: Sequence[corpus_io.AssertSiteId],
    *,
    base_corpus: corpus_io.CorpusByOp | None = None,
    config: diff_config.DiffConfig = diff_config.EMPTY,
    max_workers: int = 1,
    samples_per_op: int = 12,
    seed: int = 42,
) -> SpecMutantCorpora:
  """Regenerates the spec-mutant corpus for each `AssertSiteId` in `sites`."""
  return regenerate_spec_mutant_corpora_for_modules(
      [ModuleSpecMutationJobs(module=module, sites=tuple(sites))],
      base_corpus=base_corpus,
      config=config,
      max_workers=max_workers,
      samples_per_op=samples_per_op,
      seed=seed,
  )


def classify_equivalent_mutant(
    gen: z3_emitter_lib.Z3InputGenerator,
    site_index: int,
    rlimit: int = 2_000_000,
) -> EquivalenceClassification:
  """Checks whether removing assert `site_index` changes the accepted inputs.

  The mutant is equivalent iff Hold(all other sites) ∧ Violate(site) is unsat:
  then every input the mutated spec accepts is also accepted by the original,
  so no corpus can distinguish them. The check is within `gen`'s bounds.

  Args:
    gen: A generator for the op with `track_assertions=True`.
    site_index: The removed site.
    rlimit: Z3 resource limit for the check.

  Returns:
    `EquivalenceClassification` with `kind` in `{'equivalent',
    'distinguishable', 'unknown'}` and `reason` populated when `kind ==
    'unknown'` (e.g. `canceled`).
  """
  site = next(s for s in gen.assertion_sites if s.index == site_index)
  others = [s.switch for s in gen.assertion_sites if s.index != site_index]
  gen.solver.push()
  try:
    # Also disables nlsat on this solver.
    z3_utils.set_rlimit(gen.solver, rlimit)
    gen.solver.add(*others)
    gen.solver.add(site.violate_expr())
    res = gen.solver.check()
    if res == z3.unsat:
      return EquivalenceClassification(kind='equivalent')
    if res == z3.sat:
      return EquivalenceClassification(kind='distinguishable')
    return EquivalenceClassification(
        kind='unknown', reason=gen.solver.reason_unknown()
    )
  finally:
    gen.solver.pop()


def classify_spec_mutation_result(
    op_name: str,
    site_index: int,
    record_results: Sequence[Mapping[str, Any]],
    source_by_case: Mapping[str, str],
) -> str:
  """Classifies a spec-mutation harness result as 'probed', 'seeded' or ''.

  A catch is a mutant-valid record that Clover accepts and upstream rejects,
  or a fault record expected to be rejected upstream that upstream rejects and
  Clover accepts. Catches from hand-written seed inputs (`source: seed`) are
  'seeded'; all others are 'probed'.

  Args:
    op_name: The mutated op.
    site_index: The removed site.
    record_results: The harness's `--result_json` records.
    source_by_case: Corpus record `source` by `case_id`.

  Returns:
    'probed', 'seeded' or '' (no catch).

  Raises:
    RuntimeError: On a harness failure that is not a spec-mutation catch.
  """
  probed_catch = False
  seeded_catch = False
  for rec in record_results:
    failed_check = rec.get('failed_check', '')
    if failed_check in (
        'clover_rejected_valid',
        'contradictory_stricter_than_upstream_marker',
        'upstream_accepted_expected_fault',
    ):
      raise RuntimeError(
          f'Unexpected test failure in {op_name} site'
          f' #{site_index}: {failed_check} on case'
          f' {rec.get("case_id")}'
      )

    clover_ok = rec.get('clover_ok', False)
    upstream_ok = rec.get('upstream_ok', False)
    runtime_ok = rec.get('runtime_ok', False)
    rec_mode = rec.get('mode', '')
    rec_div = rec.get('divergence_kind', '')

    is_catch = False
    if rec_mode == 'valid':
      if clover_ok and not (upstream_ok and runtime_ok):
        is_catch = True
    elif rec_mode in ('single_fault', 'dual_fault'):
      expected_upstream_reject = rec_div not in (
          'stricter-than-upstream',
          'kernel-derived',
      )
      upstream_rejected = not (upstream_ok and runtime_ok)
      if expected_upstream_reject and upstream_rejected and clover_ok:
        is_catch = True

    if is_catch:
      source = source_by_case.get(rec.get('case_id', ''))
      if source is None:
        source = 'seed' if rec.get('is_seed', False) else 'probe'
      if source == 'seed':
        seeded_catch = True
      else:
        probed_catch = True

  if probed_catch:
    return 'probed'
  if seeded_catch:
    return 'seeded'
  return ''


def run_spec_mutant_site(
    op_name: str,
    site_index: int,
    generic_bin: str,
    mutated_records: Sequence[Mapping[str, Any]],
    run_binary_fn: Callable[..., int],
) -> str:
  """Runs the generic harness on a site's mutant corpus; returns the catch kind."""
  if not mutated_records:
    return ''
  source_by_case = {
      r['case_id']: r.get('source', 'seed' if r.get('is_seed') else 'probe')
      for r in mutated_records
      if 'case_id' in r
  }
  with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
    temp_corpus_path = f.name
    for r in mutated_records:
      f.write(json.dumps(r) + '\n')
  with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
    temp_result_path = f.name

  try:
    run_binary_fn(
        generic_bin,
        [
            f'--corpus_file={temp_corpus_path}',
            f'--result_json={temp_result_path}',
        ],
        env_vars={'CLOVER_SKIP_ASSERT': f'{op_name}:{site_index}'},
    )
    if (
        not os.path.exists(temp_result_path)
        or os.path.getsize(temp_result_path) == 0
    ):
      raise RuntimeError(
          f'Harness did not write result JSON to {temp_result_path}'
      )
    with open(temp_result_path, 'r', encoding='utf-8') as f:
      record_results = json.load(f)
    if not isinstance(record_results, list):
      raise RuntimeError(
          f'Expected JSON array in {temp_result_path}, got'
          f' {type(record_results)}'
      )
    return classify_spec_mutation_result(
        op_name, site_index, record_results, source_by_case
    )
  finally:
    if os.path.exists(temp_corpus_path):
      os.remove(temp_corpus_path)
    if os.path.exists(temp_result_path):
      os.remove(temp_result_path)
