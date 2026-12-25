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

"""Mutation testing runner for Clover verifiers.

Evaluates per-op mutation catch rates for operation verifiers, comparing the
generic differential test harness against hand-written unit tests under two
mutation modes (see `testing/differential/DESIGN.md` "Mutation runner"):
  - C++-only mutation (`--mode=cpp`): Disables one C++ assert site at a time
    via `CLOVER_SKIP_ASSERT=<op>:<site>` against the unmutated build-time
    per-op corpus.
  - Spec mutation (`--mode=spec`, spec + C++ mutation vs. upstream): Removes
    one upstream-enforced assert site from both the Clover spec (`skip_assert`)
    and C++ (`CLOVER_SKIP_ASSERT`), regenerates that op's corpus from the
    mutated spec, and counts a catch when upstream `mlir::verify` or dialect
    runtime constraints disagree with the mutated Clover verifier (see
    `spec_mutation.py`).
"""

from collections.abc import Mapping, Sequence
import concurrent.futures
import dataclasses
import json
import multiprocessing
import os
import sys
import tempfile
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
from clover import clover_dialect
from clover import utils
from clover.testing import mlir_bridge
from clover.testing.differential import corpus_io
from clover.testing.differential import diff_config
from clover.testing.differential import divergence
from clover.testing.differential import mutation_report
from clover.testing.differential import mutation_targets
from clover.testing.differential import spec_mutation
from clover.z3_emitter import assertions
from clover.z3_emitter import z3_emitter_lib
from mlir import ir

_IR_TO_CPP = flags.DEFINE_multi_string(
    'ir_to_cpp',
    [],
    'Repeatable "<ir_path>=<mutable_cpp_path>" mapping each .clover.mlir file'
    ' to its mutable C++ verifier source (*_verifiers_mutable.cc).',
)
_OP_GENERIC_BINARY = flags.DEFINE_multi_string(
    'op_generic_binary',
    [],
    'Repeatable "<op_or_glob>=<binary_path>" rule mapping an exact op name'
    ' or fnmatch glob to its generic mutable differential test binary.',
)
_OP_HANDWRITTEN_BINARY = flags.DEFINE_multi_string(
    'op_handwritten_binary',
    [],
    'Repeatable "<op_or_glob>=<binary_path>" additive rule mapping an exact'
    ' op name or fnmatch glob to a hand-written mutable test binary.',
)
_CLOVER_IR_FILES = flags.DEFINE_multi_string(
    'clover_ir_file',
    [],
    'Optional override path(s) to compiled .clover.mlir files (defaults to the'
    ' keys of --ir_to_cpp).',
)
_MUTABLE_CPP_SOURCES = flags.DEFINE_multi_string(
    'mutable_cpp_sources',
    [],
    'Optional override candidate path(s) to mutable C++ verifier sources'
    ' (*_verifiers_mutable.cc).',
)
_GENERIC_TEST_BINARIES = flags.DEFINE_multi_string(
    'generic_test_binaries',
    [],
    'Optional override path(s) to compiled generic differential test binaries.',
)
_HANDWRITTEN_TEST_BINARIES = flags.DEFINE_multi_string(
    'handwritten_test_binaries',
    [],
    'Optional override path(s) to compiled hand-written mutable test binaries.',
)
_CORPUS_FILES = flags.DEFINE_multi_string(
    'corpus_files',
    [],
    'Path(s) to generated differential corpus files.',
)
_OPS = (
    flags.FLAGS['ops']  # pylint: disable=g-long-ternary
    if 'ops' in flags.FLAGS
    else flags.DEFINE_string(
        'ops',
        '*',
        'Comma-separated op names to check, or * for all ops.',
    )
)
_DIFF_CONFIG = (
    flags.FLAGS['diff_config']  # pylint: disable=g-long-ternary
    if 'diff_config' in flags.FLAGS
    else flags.DEFINE_multi_string(
        'diff_config',
        [],
        'Per-dialect `*_diff_config.json` files (see `diff_config.py`).',
    )
)
_SPEC_MUTATION_WORKERS = flags.DEFINE_integer(
    'spec_mutation_workers',
    None,
    'Maximum worker processes for per-site spec-mutant corpus regeneration.'
    ' Defaults to os.cpu_count().',
)
_SEED_CORPUS = (
    flags.FLAGS['seed_corpus']  # pylint: disable=g-long-ternary
    if 'seed_corpus' in flags.FLAGS
    else flags.DEFINE_multi_string(
        'seed_corpus',
        [],
        'Hand-written JSONL seed corpus files appended to spec-mutant corpora.',
    )
)
_MODE = flags.DEFINE_enum(
    'mode',
    'both',
    ['both', 'cpp', 'spec'],
    'Mutation mode: cpp (C++-only mutation), spec (spec mutation), or both.',
)
_SAMPLES_PER_OP = (
    flags.FLAGS['samples_per_op']  # pylint: disable=g-long-ternary
    if 'samples_per_op' in flags.FLAGS
    else flags.DEFINE_integer(
        'samples_per_op',
        12,
        'Number of valid samples per op when regenerating spec-mutant corpora.',
    )
)
_SEED = (
    flags.FLAGS['seed']  # pylint: disable=g-long-ternary
    if 'seed' in flags.FLAGS
    else flags.DEFINE_integer(
        'seed',
        42,
        'Random seed for corpus regeneration.',
    )
)
_OUTPUT_JSON = flags.DEFINE_string(
    'output_json',
    None,
    'Optional path to write full JSON results.',
)
_OUTPUT_MD = flags.DEFINE_string(
    'output_md',
    None,
    'Optional path to write Markdown summary report.',
)


@dataclasses.dataclass(frozen=True)
class BaseCorpora:
  """Preloaded per-op base corpus records and their resolved source files."""

  corpus_by_op: corpus_io.CorpusByOp = dataclasses.field(
      default_factory=corpus_io.CorpusByOp
  )
  corpus_path_by_op: Mapping[str, str] = dataclasses.field(default_factory=dict)

  def corpus_path_for_op(self, op_name: str) -> str | None:
    """Returns the resolved corpus JSONL path for `op_name`, or `None`."""
    return self.corpus_path_by_op.get(op_name)

  def records_for_op(self, op_name: str) -> tuple[corpus_io.CorpusRecord, ...]:
    """Returns the preloaded corpus records for `op_name`, or `()`."""
    return self.corpus_by_op.for_op(op_name)


@dataclasses.dataclass(frozen=True)
class DiscoveredTargetOps:
  """Selected operations in a Clover IR module and their corpus file paths."""

  corpus_path_by_op: Mapping[str, str] = dataclasses.field(default_factory=dict)
  selected_ops: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class _CppMutationSiteOutcome:
  """C++-only mutation catch outcome for one assertion site."""

  generic_caught: bool
  handwritten_caught: bool
  site_index: int


@dataclasses.dataclass(frozen=True)
class _SpecMutationSiteOutcome:
  """Spec-mutation (spec + C++ vs. upstream) catch outcome for one site."""

  catch_kind: str
  site_index: int


@dataclasses.dataclass(frozen=True)
class _ParsedIrModule:
  """Parsed Clover IR module paired with its discovered target ops and corpora."""

  discovery: DiscoveredTargetOps
  ir_path: str
  module: ir.Module


@dataclasses.dataclass(frozen=True)
class _Z3PreflightModule:
  """Serializable inputs for Z3 preflight checks on one parsed IR module."""

  module_str: str
  resolved_cpp: str | None
  selected_ops: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class _Z3PreflightRequest:
  """Serializable request passed to `_z3_preflight_worker`."""

  all_ops: tuple[str, ...]
  collect_spec_mutation_sites: bool
  config: diff_config.DiffConfig
  modules: tuple[_Z3PreflightModule, ...]


def _z3_preflight_worker(
    request: _Z3PreflightRequest,
) -> dict[str, tuple[int, ...]]:
  """Runs Z3-based config, alignment, and spec-mutation site discovery off-process."""
  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  upstream_sites_by_op: dict[str, tuple[int, ...]] = {}
  with ctx, ir.Location.unknown(ctx):
    parsed_mods: list[tuple[ir.Module, _Z3PreflightModule]] = []
    module_by_op: dict[str, ir.Module] = {}
    for mod_req in request.modules:
      mod = ir.Module.parse(mod_req.module_str, ctx)
      parsed_mods.append((mod, mod_req))
      for op_name in corpus_io.find_all_op_names(mod):
        module_by_op[op_name] = mod

    diff_config.validate_against_ops(
        request.config,
        request.all_ops,
        site_hints={
            op: [
                s.message_hint
                for s in z3_emitter_lib.Z3InputGenerator(
                    module_by_op[op],
                    op,
                    default_bound=16,
                    track_assertions=True,
                ).assertion_sites
            ]
            for op in request.config.ops
            if op in module_by_op
        },
    )

    for mod, mod_req in parsed_mods:
      if not mod_req.selected_ops or mod_req.resolved_cpp is None:
        continue
      divergence.verify_cpp_z3_site_alignment(
          mod, mod_req.resolved_cpp, ops=mod_req.selected_ops
      )
      if request.collect_spec_mutation_sites:
        for op in mod_req.selected_ops:
          upstream_sites_by_op[op] = tuple(
              spec_mutation.upstream_enforced_site_indices(
                  mod, op, config=request.config
              )
          )
  return upstream_sites_by_op


def load_base_corpora(
    corpus_paths: Sequence[str],
) -> BaseCorpora:
  """Loads and caches per-op base corpus records and source paths once.

  Args:
    corpus_paths: Candidate corpus JSONL paths (resolved with
      `mutation_targets.resolve_file`).

  Returns:
    `BaseCorpora` mapping each `clover_op_name` to the records from its first
    matching corpus file and that resolved file path.
  """
  records_by_op: dict[str, tuple[corpus_io.CorpusRecord, ...]] = {}
  corpus_path_by_op: dict[str, str] = {}
  for cp in corpus_paths:
    real_cp = mutation_targets.resolve_file(cp)
    if not os.path.exists(real_cp):
      continue
    file_corpus = corpus_io.load_corpus_by_op([real_cp], exclude_seeds=False)
    for op_name, recs in file_corpus.records_by_op.items():
      if op_name not in corpus_path_by_op:
        corpus_path_by_op[op_name] = real_cp
        records_by_op[op_name] = recs
  return BaseCorpora(
      corpus_by_op=corpus_io.CorpusByOp(records_by_op=records_by_op),
      corpus_path_by_op=corpus_path_by_op,
  )


def discover_target_ops(
    module: ir.Module,
    corpus_paths: Sequence[str],
    ops_filter: str = '*',
    *,
    preloaded_corpora: BaseCorpora | None = None,
) -> DiscoveredTargetOps:
  """Derives evaluated ops dynamically from corpus files and Clover IR."""
  all_ops = corpus_io.find_all_op_names(module)
  corpora = (
      load_base_corpora(corpus_paths)
      if preloaded_corpora is None
      else preloaded_corpora
  )

  target_ops = [op for op in all_ops if op in corpora.corpus_by_op]
  # Requested names are validated across all IR files in `main`.
  selected = corpus_io.filter_op_names(target_ops, ops_filter, strict=False)
  return DiscoveredTargetOps(
      corpus_path_by_op=dict(corpora.corpus_path_by_op),
      selected_ops=tuple(selected),
  )


def validate_ops_filter(
    ops_filter: str,
    all_ops: Sequence[str],
    ops_with_corpus: Sequence[str],
) -> None:
  """Raises if a name in `ops_filter` selects nothing.

  Args:
    ops_filter: Comma-separated op names (full or short), or `'*'`.
    all_ops: Ops declared across all Clover IR files.
    ops_with_corpus: Ops that also have records in a corpus file.

  Raises:
    ValueError: If a requested name matches no declared op, or matches only
      ops that have no corpus records.
  """
  unmatched = corpus_io.unmatched_op_names(all_ops, ops_filter)
  if unmatched:
    raise ValueError(
        f'--ops names {unmatched} match no op in the Clover IR files;'
        f' available ops: {sorted(all_ops)}'
    )
  no_corpus = corpus_io.unmatched_op_names(ops_with_corpus, ops_filter)
  if no_corpus:
    raise ValueError(
        f'--ops names {no_corpus} match ops with no records in the corpus'
        f' files; ops with corpus records: {sorted(ops_with_corpus)}'
    )


def _add_phase_time(
    phase_seconds: dict[str, float] | None, phase: str, start: float
) -> None:
  if phase_seconds is not None:
    phase_seconds[phase] = (
        phase_seconds.get(phase, 0.0) + time.monotonic() - start
    )


def evaluate_mutation_for_op(
    module: ir.Module,
    op_name: str,
    generic_bin: str,
    corpus_file: str,
    hw_bins: Sequence[str],
    mode: str = 'both',
    samples_per_op: int = 12,
    seed: int = 42,
    *,
    base_corpus: corpus_io.CorpusByOp | None = None,
    base_corpus_records: Sequence[Mapping[str, Any]] | None = None,
    config: diff_config.DiffConfig = diff_config.EMPTY,
    phase_seconds: dict[str, float] | None = None,
    seed_records: Sequence[Mapping[str, Any]] = (),
    spec_mutant_corpora: spec_mutation.OpSpecMutantCorpora | None = None,
    spec_mutation_workers: int = 1,
) -> mutation_report.OpMutationResult:
  """Evaluates all mutants for an op across C++ mutation and spec mutation.

  Args:
    module: The Clover IR module.
    op_name: The op to mutate.
    generic_bin: The generic differential test binary for the op.
    corpus_file: The build-time corpus containing the op's records.
    hw_bins: Hand-written mutable test binaries for the op.
    mode: 'cpp' (C++-only mutation), 'spec' (spec mutation) or 'both'.
    samples_per_op: Valid samples per regenerated spec-mutant corpus.
    seed: Random and Z3 seed for spec-mutant corpus regeneration.
    base_corpus: Optional cached per-op base corpus forwarded to spec-mutant
      corpus regeneration.
    base_corpus_records: Optional preloaded base corpus records for `op_name` so
      C++ mutation avoids re-parsing `corpus_file` from disk.
    config: Op-specific tuning from `*_diff_config.json`.
    phase_seconds: If given, accumulates per-phase wall time in seconds.
    seed_records: Hand-written seed records for the op, appended to every
      spec-mutant corpus.
    spec_mutant_corpora: Precomputed regenerated records for `op_name` (see
      `spec_mutation.regenerate_spec_mutant_corpora`). Sites missing here are
      regenerated.
    spec_mutation_workers: Worker processes for regenerating missing spec-mutant
      corpora.

  Returns:
    The op's mutation results.
  """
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
  sites: list[mutation_report.MutantSite] = []
  cpp_mutation_gen_caught = 0
  cpp_mutation_handwritten_caught = 0
  upstream_enforced_sites = 0
  clover_only_sites = 0
  spec_mutation_probed_caught = 0
  spec_mutation_seeded_caught = 0
  spec_mutation_gen_caught = 0
  spec_mutation_upstream_caught = 0
  spec_mutation_handwritten_caught = 0

  if (
      base_corpus_records is None
      and base_corpus is not None
      and op_name in base_corpus
  ):
    base_corpus_records = base_corpus.for_op(op_name)

  cpp_mutation_corpus = corpus_file
  temp_cpp_mutation_corpus = None
  if mode in ('both', 'cpp'):
    op_records: Sequence[Mapping[str, Any]] = ()
    if base_corpus_records is not None:
      op_records = base_corpus_records
    elif os.path.exists(corpus_file):
      loaded = []
      with open(corpus_file, 'r', encoding='utf-8') as f_corp:
        for line in f_corp:
          line_s = line.strip()
          if line_s:
            rec = json.loads(line_s)
            if rec.get('clover_op_name') == op_name:
              loaded.append(rec)
      op_records = loaded
    if op_records:
      with tempfile.NamedTemporaryFile(
          'w', suffix='.jsonl', delete=False
      ) as f_slice:
        temp_cpp_mutation_corpus = f_slice.name
        for r in op_records:
          f_slice.write(json.dumps(r) + '\n')
      cpp_mutation_corpus = temp_cpp_mutation_corpus

  try:
    cpp_mutation_results: dict[int, _CppMutationSiteOutcome] = {}
    if mode in ('both', 'cpp') and gen.assertion_sites:
      phase_start = time.monotonic()

      def _run_cpp_mutation(
          site: assertions.AssertionSite,
      ) -> _CppMutationSiteOutcome:
        skip_str = f'{op_name}:{site.index}'
        gen_ret = mutation_targets.run_binary_checked(
            generic_bin,
            [f'--corpus_file={cpp_mutation_corpus}'],
            env_vars={'CLOVER_SKIP_ASSERT': skip_str},
        )
        cpp_g = gen_ret == 1
        hw_c = False
        for hw_bin in hw_bins:
          hw_ret = mutation_targets.run_binary_checked(
              hw_bin,
              [],
              env_vars={'CLOVER_SKIP_ASSERT': skip_str},
          )
          if hw_ret == 1:
            hw_c = True
            break
        return _CppMutationSiteOutcome(
            generic_caught=cpp_g,
            handwritten_caught=hw_c,
            site_index=site.index,
        )

      with concurrent.futures.ThreadPoolExecutor(
          max_workers=min(len(gen.assertion_sites), 12)
      ) as executor:
        for outcome in executor.map(_run_cpp_mutation, gen.assertion_sites):
          cpp_mutation_results[outcome.site_index] = outcome
      _add_phase_time(phase_seconds, 'C++ mutation harness runs', phase_start)

    # Spec-mutant corpora: regenerate any upstream-enforced site not
    # precomputed. Clover-only sites are never regenerated.
    corpora: dict[int, Sequence[Mapping[str, Any]]] = (
        dict(spec_mutant_corpora.records_by_site_index)
        if spec_mutant_corpora is not None
        else {}
    )
    spec_mutation_catch_by_site: dict[int, str] = {}
    if mode in ('both', 'spec'):
      up_sites = [
          s
          for s in gen.assertion_sites
          if spec_mutation.site_divergence_kind(s)
          in spec_mutation.UPSTREAM_ENFORCED_KINDS
      ]
      missing = [
          corpus_io.AssertSiteId(op_name=op_name, site_index=s.index)
          for s in up_sites
          if s.index not in corpora
      ]
      if missing:
        phase_start = time.monotonic()
        regenerated = spec_mutation.regenerate_spec_mutant_corpora(
            module,
            missing,
            base_corpus=base_corpus,
            config=config,
            max_workers=spec_mutation_workers,
            samples_per_op=samples_per_op,
            seed=seed,
        )
        _add_phase_time(
            phase_seconds, 'Spec mutation corpus regeneration', phase_start
        )
        for site_idx, recs in regenerated.for_op(
            op_name
        ).records_by_site_index.items():
          corpora[site_idx] = recs

      if up_sites:
        phase_start = time.monotonic()

        def _eval_spec_mutant_site(
            site: assertions.AssertionSite,
        ) -> _SpecMutationSiteOutcome:
          mutated_records = [*corpora[site.index], *seed_records]
          return _SpecMutationSiteOutcome(
              catch_kind=spec_mutation.run_spec_mutant_site(
                  op_name,
                  site.index,
                  generic_bin,
                  mutated_records,
                  mutation_targets.run_binary_checked,
              ),
              site_index=site.index,
          )

        if len(up_sites) == 1:
          outcome = _eval_spec_mutant_site(up_sites[0])
          spec_mutation_catch_by_site[outcome.site_index] = outcome.catch_kind
        else:
          with concurrent.futures.ThreadPoolExecutor(
              max_workers=min(len(up_sites), 12)
          ) as executor:
            for outcome in executor.map(_eval_spec_mutant_site, up_sites):
              spec_mutation_catch_by_site[outcome.site_index] = (
                  outcome.catch_kind
              )
        _add_phase_time(
            phase_seconds, 'Spec mutation harness runs', phase_start
        )

    for site in gen.assertion_sites:
      div_kind = spec_mutation.site_divergence_kind(site)
      is_up = div_kind in spec_mutation.UPSTREAM_ENFORCED_KINDS
      is_clover = not is_up
      if is_up:
        upstream_enforced_sites += 1
      else:
        clover_only_sites += 1

      cpp_gen: bool | None = None
      cpp_hw: bool | None = None
      spec_gen: bool | None = None
      spec_hw: bool | None = None
      spec_mutation_catch_kind = ''
      equivalence = ''
      explanation = ''

      # C++-only mutation
      if mode in ('both', 'cpp'):
        cpp_outcome = cpp_mutation_results[site.index]
        cpp_gen = cpp_outcome.generic_caught
        cpp_hw = cpp_outcome.handwritten_caught
        if cpp_gen:
          cpp_mutation_gen_caught += 1
        if cpp_hw:
          cpp_mutation_handwritten_caught += 1

      # Spec mutation vs. upstream
      if mode in ('both', 'spec'):
        if not is_up:
          # Clover-only sites are not regenerated in spec mutation: upstream
          # does not enforce them, so they are neither catches nor survivors.
          spec_gen = None
          spec_mutation_catch_kind = ''
        else:
          spec_mutation_catch_kind = spec_mutation_catch_by_site[site.index]
          spec_gen = bool(spec_mutation_catch_kind)
          if spec_mutation_catch_kind == 'probed':
            spec_mutation_probed_caught += 1
          elif spec_mutation_catch_kind == 'seeded':
            spec_mutation_seeded_caught += 1
          if spec_gen:
            spec_mutation_gen_caught += 1
            spec_mutation_upstream_caught += 1

        spec_hw = cpp_hw
        if spec_hw:
          spec_mutation_handwritten_caught += 1

        if not spec_gen:
          if div_kind in ('kernel-derived', 'stricter-than-upstream'):
            explanation = (
                f'Expected survival: Assertion is Clover-only ({div_kind});'
                ' upstream MLIR verify does not enforce this constraint, so'
                ' omitting it causes no upstream disagreement.'
            )
          elif div_kind == 'sampler-unviolable':
            explanation = (
                f'Expected survival: Constraint ({div_kind}) is structurally'
                ' unviolable under the sampler static-constant schema.'
            )
          elif is_up:
            phase_start = time.monotonic()
            eq_check = spec_mutation.classify_equivalent_mutant(gen, site.index)
            equivalence = eq_check.kind
            _add_phase_time(
                phase_seconds, 'Spec mutation equivalence checks', phase_start
            )
            if equivalence == 'equivalent':
              explanation = (
                  'Equivalent mutant: Hold(all other sites) ∧ Violate(this'
                  ' site) is unsat, so the mutated spec accepts exactly the'
                  ' same inputs and no corpus can distinguish it.'
              )
            elif equivalence == 'unknown':
              explanation = f'Unclassified (solver unknown: {eq_check.reason}).'
            else:
              explanation = (
                  'Upstream-enforced constraint was not caught by regenerated'
                  ' corpus.'
              )

      sites.append(
          mutation_report.MutantSite(
              op_name=op_name,
              site_index=site.index,
              loc_str=site.loc_str,
              message_hint=site.message_hint,
              divergence=site.divergence,
              div_kind=div_kind,
              is_upstream_enforced=is_up,
              is_clover_only=is_clover,
              cpp_mutation_generic_caught=cpp_gen,
              cpp_mutation_handwritten_caught=cpp_hw,
              spec_mutation_generic_caught=spec_gen,
              spec_mutation_handwritten_caught=spec_hw,
              spec_mutation_catch_kind=spec_mutation_catch_kind,
              equivalence=equivalence,
              surviving_explanation=explanation,
          )
      )
  finally:
    if temp_cpp_mutation_corpus and os.path.exists(temp_cpp_mutation_corpus):
      os.remove(temp_cpp_mutation_corpus)

  return mutation_report.OpMutationResult(
      op_name=op_name,
      total_sites=len(gen.assertion_sites),
      cpp_mutation_generic_caught=cpp_mutation_gen_caught,
      cpp_mutation_handwritten_caught=cpp_mutation_handwritten_caught,
      upstream_enforced_sites=upstream_enforced_sites,
      clover_only_sites=clover_only_sites,
      spec_mutation_probed_caught=spec_mutation_probed_caught,
      spec_mutation_seeded_caught=spec_mutation_seeded_caught,
      spec_mutation_generic_caught=spec_mutation_gen_caught,
      spec_mutation_upstream_caught=spec_mutation_upstream_caught,
      spec_mutation_handwritten_caught=spec_mutation_handwritten_caught,
      sites=sites,
  )


def _load_seed_corpus_by_op(
    seed_paths: Sequence[str], target_ops: Sequence[str]
) -> corpus_io.CorpusByOp:
  """Loads seed records for `target_ops` and groups them by full op name."""
  if not target_ops:
    return corpus_io.CorpusByOp()
  existing_seed_paths = [p for p in seed_paths if os.path.exists(p)]
  by_op: dict[str, list[corpus_io.CorpusRecord]] = {}
  for rec in corpus_io.load_seed_records(existing_seed_paths, target_ops):
    seed_op = rec.get('clover_op_name', '')
    for op in target_ops:
      if seed_op in (op, op.split('.', 1)[-1]):
        by_op.setdefault(op, []).append(rec)
  return corpus_io.CorpusByOp(
      records_by_op={op: tuple(recs) for op, recs in by_op.items()}
  )


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many positional arguments.')

  run_start = time.monotonic()
  phase_seconds: dict[str, float] = {}
  try:
    ir_to_cpp_map = mutation_targets.parse_ir_to_cpp_specs(_IR_TO_CPP.value)
    generic_rules = mutation_targets.parse_op_binary_specs(
        _OP_GENERIC_BINARY.value, flag_name='op_generic_binary'
    )
    handwritten_rules = mutation_targets.parse_op_binary_specs(
        _OP_HANDWRITTEN_BINARY.value, flag_name='op_handwritten_binary'
    )
  except ValueError as e:
    raise app.UsageError(str(e)) from e

  cli_irs = list(_CLOVER_IR_FILES.value)
  if 'clover_ir' in flags.FLAGS and flags.FLAGS['clover_ir'].value:
    raw_ir = flags.FLAGS['clover_ir'].value
    if raw_ir not in cli_irs:
      cli_irs.append(raw_ir)
  ir_files = tuple(cli_irs) if cli_irs else tuple(ir_to_cpp_map.keys())
  cpp_sources = tuple(_MUTABLE_CPP_SOURCES.value)
  corpus_files = tuple(_CORPUS_FILES.value)
  generic_bins = tuple(_GENERIC_TEST_BINARIES.value)
  hw_bins = tuple(_HANDWRITTEN_TEST_BINARIES.value)

  if not ir_files:
    raise app.UsageError(
        'At least one Clover IR file must be provided via --ir_to_cpp or'
        ' --clover_ir_file.'
    )
  if not corpus_files:
    raise app.UsageError(
        'At least one corpus file must be provided via --corpus_files.'
    )
  if not ir_to_cpp_map:
    raise app.UsageError('At least one --ir_to_cpp mapping must be provided.')
  if not generic_rules:
    raise app.UsageError(
        'At least one --op_generic_binary rule must be provided.'
    )

  config_paths = [
      mutation_targets.resolve_file(p) for p in _DIFF_CONFIG.value or ()
  ]
  seed_paths = [
      mutation_targets.resolve_file(p) for p in _SEED_CORPUS.value or ()
  ]
  spec_mutation_workers = int(
      _SPEC_MUTATION_WORKERS.value or os.cpu_count() or 1
  )
  ops_filter = str(_OPS.value or '*')
  samples_val = (
      int(_SAMPLES_PER_OP.value) if _SAMPLES_PER_OP.value is not None else 12
  )
  seed_val = int(_SEED.value) if _SEED.value is not None else 42
  mode = _MODE.value

  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True

  op_results: dict[str, mutation_report.OpMutationResult] = {}

  with ctx, ir.Location.unknown(ctx):
    # Parse every IR file, preload base/seed corpora once, and discover ops
    # before running anything, so `--ops` and the diff config are validated
    # across all modules.
    phase_start = time.monotonic()
    preloaded_corpora = load_base_corpora(corpus_files)
    parsed_modules: list[_ParsedIrModule] = []
    all_ops: list[str] = []
    ops_with_corpus: list[str] = []
    for ir_path in ir_files:
      resolved_ir = mutation_targets.resolve_file(ir_path)
      if not os.path.isfile(resolved_ir):
        raise ValueError(
            f'Clover IR file not found: {ir_path!r} (resolved: {resolved_ir!r})'
        )
      with open(resolved_ir, 'r', encoding='utf-8') as f:
        mod = ir.Module.parse(f.read(), ctx)
      mod_ops = corpus_io.find_all_op_names(mod)
      all_ops.extend(mod_ops)
      discovery = discover_target_ops(
          mod,
          corpus_files,
          ops_filter,
          preloaded_corpora=preloaded_corpora,
      )
      ops_with_corpus.extend(
          op for op in mod_ops if op in discovery.corpus_path_by_op
      )
      parsed_modules.append(
          _ParsedIrModule(discovery=discovery, ir_path=ir_path, module=mod)
      )
    if not ops_with_corpus:
      raise ValueError(
          f'No corpus records matched any declared op in {list(corpus_files)}'
      )
    validate_ops_filter(ops_filter, all_ops, ops_with_corpus)

    all_target_ops: list[str] = []
    for entry in parsed_modules:
      all_target_ops.extend(entry.discovery.selected_ops)
    seed_corpus_by_op = _load_seed_corpus_by_op(seed_paths, all_target_ops)

    config = diff_config.load_diff_configs(config_paths)
    # Check op names here without Z3; full `site_hints`, alignment, and
    # spec-mutation site discovery run in `_z3_preflight_worker` below so they
    # do not perturb `z3.main_ctx()` beyond the clean post-import baseline
    # (`z3_emitter.types` initializes sorts at import time) before spec-mutation
    # workers fork.
    diff_config.validate_against_ops(config, all_ops)
    _add_phase_time(phase_seconds, 'Startup and validation', phase_start)

    active_modules = [
        entry for entry in parsed_modules if entry.discovery.selected_ops
    ]
    matched_cpp_by_ir: dict[str, str] = {}
    resolved_cpp_by_ir: dict[str, str] = {}
    for entry in active_modules:
      matched_cpp = mutation_targets.match_ir_to_cpp(
          entry.ir_path, ir_to_cpp_map, cpp_sources
      )
      resolved_cpp = mutation_targets.resolve_file(matched_cpp)
      if not os.path.isfile(resolved_cpp):
        raise ValueError(
            f'Mutable C++ source not found: {matched_cpp!r} (resolved:'
            f' {resolved_cpp!r})'
        )
      matched_cpp_by_ir[entry.ir_path] = matched_cpp
      resolved_cpp_by_ir[entry.ir_path] = resolved_cpp

    phase_start = time.monotonic()
    preflight_request = _Z3PreflightRequest(
        all_ops=tuple(all_ops),
        collect_spec_mutation_sites=mode in ('both', 'spec'),
        config=config,
        modules=tuple(
            _Z3PreflightModule(
                module_str=str(entry.module),
                resolved_cpp=resolved_cpp_by_ir.get(entry.ir_path),
                selected_ops=entry.discovery.selected_ops,
            )
            for entry in parsed_modules
        ),
    )
    with multiprocessing.get_context('fork').Pool(
        processes=1, maxtasksperchild=1
    ) as pool:
      upstream_sites_by_op = pool.apply(
          _z3_preflight_worker, (preflight_request,)
      )
    for entry in active_modules:
      logging.info(
          'Verified site-index alignment between %s and %s for %d ops',
          os.path.basename(entry.ir_path),
          os.path.basename(matched_cpp_by_ir[entry.ir_path]),
          len(entry.discovery.selected_ops),
      )
    _add_phase_time(phase_seconds, 'Site alignment check', phase_start)

    binaries_by_op: dict[str, mutation_targets.OpTestBinaries] = {}
    for entry in active_modules:
      # Build binary maps and run control pass
      phase_start = time.monotonic()
      control_targets: dict[str, mutation_targets.OpControlTarget] = {}
      for op in entry.discovery.selected_ops:
        binaries = mutation_targets.map_op_to_binaries(
            op,
            generic_rules,
            handwritten_rules,
            generic_binaries=generic_bins,
            handwritten_binaries=hw_bins,
        )
        binaries_by_op[op] = binaries
        control_targets[op] = mutation_targets.OpControlTarget(
            binaries=binaries,
            corpus_file=entry.discovery.corpus_path_by_op[op],
        )

      mutation_targets.check_control_pass(control_targets)
      _add_phase_time(phase_seconds, 'Control pass', phase_start)

    # Spec mutation: regenerate every upstream-enforced site's mutant corpus
    # across all active IR modules in one shared process pool before C++/spec
    # harness thread pools start. Clover-only sites are skipped, and only the
    # mutated op is regenerated per site.
    spec_mutant_corpora = spec_mutation.SpecMutantCorpora()
    if mode in ('both', 'spec') and active_modules:
      phase_start = time.monotonic()
      module_jobs: list[spec_mutation.ModuleSpecMutationJobs] = []
      total_jobs = 0
      for entry in active_modules:
        sites: list[corpus_io.AssertSiteId] = []
        for op in entry.discovery.selected_ops:
          for idx in upstream_sites_by_op.get(op, ()):
            sites.append(corpus_io.AssertSiteId(op_name=op, site_index=idx))
        if sites:
          module_jobs.append(
              spec_mutation.ModuleSpecMutationJobs(
                  module=entry.module, sites=tuple(sites)
              )
          )
          total_jobs += len(sites)
      logging.info(
          'Regenerating %d spec-mutant corpora with up to %d workers',
          total_jobs,
          spec_mutation_workers,
      )
      spec_mutant_corpora = (
          spec_mutation.regenerate_spec_mutant_corpora_for_modules(
              module_jobs,
              base_corpus=preloaded_corpora.corpus_by_op,
              config=config,
              max_workers=spec_mutation_workers,
              samples_per_op=samples_val,
              seed=seed_val,
          )
      )
      _add_phase_time(
          phase_seconds, 'Spec mutation corpus regeneration', phase_start
      )

    for entry in active_modules:
      for op in entry.discovery.selected_ops:
        binaries = binaries_by_op[op]
        res = evaluate_mutation_for_op(
            entry.module,
            op,
            binaries.generic_binary,
            entry.discovery.corpus_path_by_op[op],
            binaries.handwritten_binaries,
            mode=mode,
            samples_per_op=samples_val,
            seed=seed_val,
            base_corpus=preloaded_corpora.corpus_by_op,
            base_corpus_records=preloaded_corpora.records_for_op(op) or None,
            config=config,
            phase_seconds=phase_seconds,
            seed_records=seed_corpus_by_op.for_op(op),
            spec_mutant_corpora=spec_mutant_corpora.for_op(op),
            spec_mutation_workers=spec_mutation_workers,
        )
        op_results[op] = res

  phase_seconds['Total'] = time.monotonic() - run_start
  report = mutation_report.MutationReport(
      op_results=op_results, mode=mode, phase_seconds=phase_seconds
  )
  output_md_text = report.generate_full_markdown()
  print(output_md_text)

  if _OUTPUT_MD.value:
    output_md_path = utils.resolve_cli_output_path(_OUTPUT_MD.value)
    os.makedirs(
        os.path.dirname(os.path.abspath(output_md_path)), exist_ok=True
    )
    with open(output_md_path, 'w', encoding='utf-8') as f:
      f.write(output_md_text)
    sys.stderr.write(f'Wrote Markdown report to {output_md_path}\n')

  if _OUTPUT_JSON.value:
    output_json_path = utils.resolve_cli_output_path(_OUTPUT_JSON.value)
    os.makedirs(
        os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True
    )
    with open(output_json_path, 'w', encoding='utf-8') as f:
      json.dump(report.to_dict(), f, indent=2)
    sys.stderr.write(f'Wrote JSON report to {output_json_path}\n')


_KEY_FLAGS = (
    'clover_ir_file',
    'corpus_files',
    'diff_config',
    'generic_test_binaries',
    'handwritten_test_binaries',
    'ir_to_cpp',
    'mode',
    'mutable_cpp_sources',
    'op_generic_binary',
    'op_handwritten_binary',
    'ops',
    'output_json',
    'output_md',
    'samples_per_op',
    'seed',
    'seed_corpus',
    'spec_mutation_workers',
)


def register_key_flags() -> None:
  """Registers mutation runner flags under `__main__` for `--help` output."""
  utils.register_main_key_flags(_KEY_FLAGS, flags.FLAGS)


if __name__ == '__main__':
  register_key_flags()
  app.run(main)
