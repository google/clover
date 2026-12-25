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

"""Generates differential test corpuses and C++ dispatch code from Clover IR.

Samples valid inputs, single-fault negative inputs with unsat-core relaxation,
and dual-fault ordering inputs using Z3 and `sampler.DiverseSampler`, and emits
a JSONL corpus file plus a C++ dispatch `.inc` header for
`diff_harness_main.cc`.
"""

from collections.abc import Collection, Sequence
import dataclasses
import gc
import json
import multiprocessing
import os
import random
import time
from typing import Any

from absl import app
from absl import flags
from absl import logging
from clover import clover_dialect
from clover.sampler import sampler
from clover.sampler import schema as schema_lib
from clover.testing import mlir_bridge
from clover.testing.differential import boundary_probes
from clover.testing.differential import corpus_io
from clover.testing.differential import diff_config
from clover.testing.differential import divergence
from clover.testing.differential import harness_codegen
from clover.z3_emitter import assertions
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
import z3

# Defaults for one op's corpus.
_DEFAULT_SAMPLES_PER_OP = 12
_DEFAULT_SEED = 42

_BASE_CORPUS = flags.DEFINE_multi_string(
    'base_corpus',
    [],
    'Optional JSONL corpus files whose non-seed records are reused for'
    ' unmutated ops (ops with no --skip_assert entry).',
)
_CLOVER_IR = flags.DEFINE_string(
    'clover_ir', None, 'Path to .clover.mlir file.'
)
_DIFF_CONFIG = flags.DEFINE_multi_string(
    'diff_config',
    [],
    'Optional per-dialect `*_diff_config.json` files with op-specific tuning'
    ' (see `diff_config.py`).',
)
_DIALECT_CLASS = flags.DEFINE_string(
    'dialect_class',
    None,
    'C++ dialect class the generated dispatch loads (e.g.'
    ' "::mlir::test::TestDialect"). Required with --output_dispatch_inc.',
)
_FINDINGS_DOC = flags.DEFINE_string(
    'findings_doc', None, 'Optional path to FINDINGS_*.md document.'
)
_HARNESS_HEADER = flags.DEFINE_string(
    'harness_header',
    'clover/testing/differential/diff_harness.h',
    'Header path for diff_harness.h included by generated C++ files.',
)
_MAX_WORKERS = flags.DEFINE_integer(
    'max_workers',
    None,
    'Maximum worker processes for multi-op generation. Defaults to'
    ' min(os.cpu_count(), 16); genrules pass a small cap to bound memory.',
)
_NUM_SHARDS = flags.DEFINE_integer(
    'num_shards',
    1,
    'Number of corpus shards. With --shard_index, this run generates records'
    ' only for its share of the selected ops (see `shard_op_names`).',
    lower_bound=1,
)
_OP_HEADER = flags.DEFINE_string(
    'op_header', None, 'Optional path to op C++ header to include in main.'
)
_OPS = flags.DEFINE_string(
    'ops', '*', 'Comma-separated op names to generate for, or * for all.'
)
_OUTPUT_CORPUS = flags.DEFINE_string(
    'output_corpus', None, 'Path to output .jsonl corpus file.'
)
_OUTPUT_DISPATCH_INC = flags.DEFINE_string(
    'output_dispatch_inc',
    None,
    'Optional path to output C++ dispatch .inc header.',
)
_OUTPUT_MAIN_CC = flags.DEFINE_string(
    'output_main_cc', None, 'Optional path to output C++ test runner source.'
)
_PROBE_BUDGET = flags.DEFINE_integer(
    'probe_budget',
    boundary_probes.PROBE_BUDGET,
    'Maximum number of spec-blind boundary-probe valid records per op.',
    lower_bound=0,
)
_RUNTIME_CONSTRAINTS_HEADER = flags.DEFINE_string(
    'runtime_constraints_header',
    None,
    'Optional header specializing clover::testing::RuntimeConstraintVerifier,'
    ' included after diff_harness.h and before the dispatch table.',
)
_SAMPLES_PER_OP = flags.DEFINE_integer(
    'samples_per_op',
    _DEFAULT_SAMPLES_PER_OP,
    'Number of valid samples to generate per op.',
)
_SEED = flags.DEFINE_integer(
    'seed', _DEFAULT_SEED, 'Random and Z3 seed for deterministic sampling.'
)
_SEED_CORPUS = flags.DEFINE_multi_string(
    'seed_corpus', [], 'Optional paths to hand-written JSONL seed corpus files.'
)
_SHARD_INDEX = flags.DEFINE_integer(
    'shard_index',
    0,
    'Index of the corpus shard to generate, in [0, --num_shards).',
    lower_bound=0,
)
_SKIP_ASSERT = flags.DEFINE_multi_string(
    'skip_assert',
    [],
    'Optional assertion sites to skip in format <Op>:<index> or'
    ' <dialect>.<Op>:<index>.',
)
_VERIFIER_HEADER = flags.DEFINE_string(
    'verifier_header',
    None,
    'Optional path to verifier C++ header to include in main.',
)

# Evaluation-time bound for unbounded Z3 sequence lengths and ints.
_Z3_DEFAULT_BOUND = 6
# Most dual-fault (assert-ordering) records per op.
_MAX_DUAL_FAULT_PAIRS = 3
# Divergence kinds allowed on the first site of a dual-fault pair: upstream
# reports that site's violation too.
_DUAL_FAULT_FIRST_SITE_KINDS = (
    '',
    'truncated-diagnostic',
    'runtime-constraint',
)

# Z3 resource limits (deterministic, unlike timeouts). Every rlimit here is set
# with `z3_utils.set_rlimit`, the same helper `sampler_engine` uses: it also
# turns off nlsat on the solver, without which Z3 4.16's `push_child` rlimit
# ratchet makes checks fail with `canceled` nondeterministically.
_OP_SOLVER_RLIMIT = 10_000_000
_SAMPLER_RLIMIT = 500_000
# Default `DiverseSampler` domain limits; diff-config `bounds` may raise them.
_SAMPLER_MAX_DIM = 16
_SAMPLER_MAX_RANK = 6
_SAMPLER_MAX_SEQ_LEN = 6
_TYPE_PROBE_RLIMIT = 50_000
_AFTER_TYPE_PROBE_RLIMIT = 2_000_000
_FRESH_SOLVER_RLIMIT = 50_000_000

# Width of the integer element type tried as a second single-fault sample.
_TYPE_PROBE_INT_WIDTH = 16


@dataclasses.dataclass(frozen=True)
class OpWorkerRequest:
  """Process-pool request to generate corpus records for a single op."""

  module_str: str
  op_name: str
  op_config: diff_config.OpDiffConfig = diff_config.OpDiffConfig()
  probe_budget: int = boundary_probes.PROBE_BUDGET
  samples_per_op: int = _DEFAULT_SAMPLES_PER_OP
  seed: int = _DEFAULT_SEED
  skip_assert_sites: frozenset[corpus_io.AssertSiteId] | None = None


@dataclasses.dataclass(frozen=True)
class _FreshSolverCheck:
  """Result of re-checking assertions on a fresh high-rlimit Z3 solver."""

  model: z3.ModelRef | None
  status: z3.CheckSatResult


@dataclasses.dataclass(frozen=True)
class _SingleFaultBatch:
  """Single-fault corpus records paired with their primary-record count."""

  num_primary: int
  records: tuple[corpus_io.CorpusRecord, ...]


def _configure_solver(solver: z3.Solver, *, seed: int, rlimit: int) -> None:
  """Disables the timeout and sets `rlimit` and the random seeds on `solver`."""
  solver.set('timeout', 0)
  z3_utils.set_rlimit(solver, rlimit)
  solver.set('random_seed', seed)
  solver.set('smt.random_seed', seed)


def _divergence_kind(site: assertions.AssertionSite) -> str:
  """Returns the divergence kind of `site`, or `''` if it has none."""
  if not site.divergence:
    return ''
  return divergence.parse_divergence(site.divergence).kind


def _relax_switches(
    core: Sequence[z3.BoolRef], active: list[z3.BoolRef]
) -> list[z3.BoolRef] | None:
  """Drops the switches in an unsat `core` from `active`.

  Args:
    core: The unsat core of the last check.
    active: The assertion switches the last check assumed.

  Returns:
    The switches to assume next: `active` without the core's switches; `[]` if
    the core holds none of them but some are still active; or `None` if there is
    nothing left to relax.
  """
  core_set = set(core)
  core_ids = {c.get_id() for c in core_set}
  removed = [s for s in active if s in core_set or s.get_id() in core_ids]
  if not removed:
    return [] if active else None
  return [s for s in active if s not in core_set and s.get_id() not in core_ids]


def _sampler_config(
    seed: int, op_config: diff_config.OpDiffConfig
) -> sampler.SamplerConfig:
  """Returns the `DiverseSampler` config for valid samples.

  Diff-config `bounds` only ever raise the sampler's limits. They are
  evaluation bounds for `mlir_bridge.default_bounds`; lowering the sampler's
  domain axioms with them too would constrain every later fault check on the
  shared solver (it cost tfl.ReshapeOp and tfl.PadOp spec-mutation catches).

  Args:
    seed: Random seed.
    op_config: Op-specific tuning from the dialect's `*_diff_config.json`.

  Returns:
    The sampler config.
  """
  bounds = op_config.bounds
  return sampler.SamplerConfig(
      guard_check_timeout_ms=0,
      max_attempts_multiplier=2,
      max_dim=max(_SAMPLER_MAX_DIM, bounds.get('max_int_attr', 0)),
      max_rank=max(_SAMPLER_MAX_RANK, bounds.get('max_rank', 0)),
      max_relax_steps=12,
      max_seq_len=max(_SAMPLER_MAX_SEQ_LEN, bounds.get('max_seq_len', 0)),
      max_tensor_size=4096,
      min_dim=0,
      restrict_elem_types_to_declared=False,
      seed=seed,
      solver_rlimit=_SAMPLER_RLIMIT,
      solver_timeout_ms=0,
      static_shapes_only=False,
  )


def _valid_records(
    module: ir.Module,
    op_name: str,
    gen: z3_emitter_lib.Z3InputGenerator,
    sampler_inst: sampler.DiverseSampler,
    samples_per_op: int,
    probe_budget: int = boundary_probes.PROBE_BUDGET,
) -> list[dict[str, Any]]:
  """Returns deduplicated valid records: `DiverseSampler` samples, then probes."""
  all_switches = [s.switch for s in gen.assertion_sites]
  gen.solver.push()
  gen.solver.add(*all_switches)
  suite = sampler_inst.sample_suite(samples_per_op)
  gen.solver.pop()

  seen_valid_mlir: set[str] = set()
  records: list[dict[str, Any]] = []
  for idx, sample_res in enumerate(suite.results):
    spec = mlir_bridge.sample_to_mlir_spec(
        module,
        sample_res,
        constant_operand_sources=gen.constant_operand_sources,
    )
    mlir_mod = spec.to_mlir_module()
    if mlir_mod not in seen_valid_mlir:
      seen_valid_mlir.add(mlir_mod)
      records.append(
          boundary_probes.valid_record(
              op_name,
              f'{op_name}_valid_{idx}',
              mlir_mod,
              spec.mlir_op_name,
              'sampler',
          )
      )

  # Run boundary probes in a fresh solver frame so `DiverseSampler`'s
  # disjunctive model-blocking clauses do not slow down probe checks
  # (`seen_valid_mlir` deduplicates rendered modules directly).
  gen.solver.push()
  gen.solver.add(*all_switches)
  boundary_probes.sample_boundary_valid_cases(
      module=module,
      op_name=op_name,
      gen=gen,
      schema=sampler_inst.schema,
      seen_valid_mlir=seen_valid_mlir,
      records=records,
      num_valid=len(records),
      budget=probe_budget,
      restore_rlimit=_OP_SOLVER_RLIMIT,
  )

  gen.solver.pop()
  z3_utils.set_rlimit(gen.solver, _OP_SOLVER_RLIMIT)
  return records


def _check_stricter_than_upstream(
    op_name: str,
    site: assertions.AssertionSite,
    op_config: diff_config.OpDiffConfig,
) -> None:
  """Raises if a `stricter-than-upstream` site duplicates an upstream check."""
  if site.is_implicit_ods:
    raise RuntimeError(
        f'Site #{site.index} on {op_name} duplicates implicit ODS'
        ' confinement constraint but is marked stricter-than-upstream:'
        f' {site.message_hint!r}'
    )
  if site.message_hint in op_config.upstream_diagnostics:
    raise RuntimeError(
        f'Site #{site.index} on {op_name} duplicates an upstream'
        ' constraint (it has a diff-config upstream_diagnostics entry)'
        f' but is marked stricter-than-upstream: {site.message_hint!r}'
    )


def _check_sampler_unviolable(
    op_name: str,
    gen: z3_emitter_lib.Z3InputGenerator,
    i: int,
    site: assertions.AssertionSite,
) -> None:
  """Raises if a `sampler-unviolable` site can be violated after its prefix."""
  prefix_switches = assertions.prefix_switches_for_site(gen.assertion_sites, i)
  gen.solver.push()
  gen.solver.add(*prefix_switches)
  gen.solver.add(assertions.violate_first_expr(gen.assertion_sites, i))
  res = gen.solver.check()
  gen.solver.pop()
  if res == z3.sat:
    raise RuntimeError(
        f'Site #{site.index} in {op_name} marked sampler-unviolable is'
        f' actually violable! Hint: {site.message_hint!r}'
    )


def _satisfiable_violation(
    gen: z3_emitter_lib.Z3InputGenerator,
    i: int,
) -> z3.BoolRef:
  """Returns the first instance violation of site `i` satisfiable after prefix.

  Falls back to the whole-site violation when no single instance is satisfiable
  (or the site has no instances).

  Args:
    gen: The op's Z3 generator.
    i: Position of the target site in `gen.assertion_sites`.

  Returns:
    The violation expression to assert.
  """
  prefix_switches = assertions.prefix_switches_for_site(gen.assertion_sites, i)
  has_candidates = False
  for candidate in assertions.iter_violate_first_candidates(
      gen.assertion_sites, i
  ):
    has_candidates = True
    gen.solver.push()
    gen.solver.add(*prefix_switches)
    gen.solver.add(candidate)
    if gen.solver.check() == z3.sat:
      gen.solver.pop()
      return candidate
    gen.solver.pop()
  if not has_candidates:
    return z3.BoolVal(False)
  return assertions.violate_first_expr(gen.assertion_sites, i)


def _type_probe_record(
    module: ir.Module,
    op_name: str,
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: schema_lib.OpSchema,
    site: assertions.AssertionSite,
    upstream_expected: str,
    active_suffix: Sequence[z3.BoolRef],
    primary_mlir: str,
) -> dict[str, Any] | None:
  """Returns a second single-fault record with an integer element type, if any.

  Tries each TypeMeta variable at a signless integer type and keeps the first
  sample that renders differently from the primary record.

  Args:
    module: The Clover IR module.
    op_name: The op.
    gen: The op's Z3 generator, with the site's violation asserted.
    schema: The op's sampler schema.
    site: The violated assert site.
    upstream_expected: Upstream's expected diagnostic substring.
    active_suffix: Relaxable assert switches still held (all other sites when
      tracked, or later sites when untracked).
    primary_mlir: MLIR module of the primary single-fault record.

  Returns:
    The type-probe record, or None.
  """
  int_type = z3_types.TypeMetaSort.Integer(
      _TYPE_PROBE_INT_WIDTH, z3_types.signedness_map['Signless']
  )
  for var in schema.variables:
    if var.z3_expr.sort() == z3_types.TypeMetaSort:
      gen.solver.push()
      with boundary_probes.scoped_rlimit(
          gen.solver, _TYPE_PROBE_RLIMIT, restore=_AFTER_TYPE_PROBE_RLIMIT
      ):
        var_guard = boundary_probes.conjoin(var.guards)
        gen.solver.add(var_guard, var.z3_expr == int_type)
        sec_res = gen.solver.check(*active_suffix)
      if sec_res == z3.sat:
        sec_model = gen.solver.model()
        sec_spec = boundary_probes.model_to_spec(
            module, op_name, gen, schema, sec_model
        )
        sec_mlir = sec_spec.to_mlir_module()
        if sec_mlir != primary_mlir:
          record = corpus_io.make_fault_record(
              op_name,
              f'{op_name}_single_fault_{site.index}_type_probe',
              'single_fault',
              site,
              '',
              upstream_expected,
              sec_spec,
              sec_mlir,
          )
          gen.solver.pop()
          return record
      gen.solver.pop()
  return None


def _check_on_fresh_solver(
    gen: z3_emitter_lib.Z3InputGenerator,
    seed: int,
    active_suffix: Sequence[z3.BoolRef] = (),
) -> _FreshSolverCheck:
  """Re-checks `gen.solver`'s assertions on a fresh solver with a larger rlimit.

  Preserves `active_suffix` (relaxing only switches that appear in an unsat
  core) before falling back to an unconstrained check on `unknown`, so suffix
  constraints remain enforced when the incremental solver hits its rlimit.

  Args:
    gen: The op's Z3 generator whose assertions are copied to the fresh solver.
    seed: Random seed for the fresh solver.
    active_suffix: Relaxable assert switches to hold when satisfiable (all other
      sites when tracked, or later sites when untracked).

  Returns:
    The fresh solver's check status and model (if satisfiable).
  """
  fresh_solver = z3.Solver()
  _configure_solver(fresh_solver, seed=seed, rlimit=_FRESH_SOLVER_RLIMIT)
  fresh_solver.add(*gen.solver.assertions())
  suffix = list(active_suffix)
  while True:
    fresh_res = fresh_solver.check(*suffix)
    if fresh_res == z3.sat:
      return _FreshSolverCheck(model=fresh_solver.model(), status=fresh_res)
    if fresh_res == z3.unsat:
      relaxed = _relax_switches(fresh_solver.unsat_core(), suffix)
      if relaxed is None:
        return _FreshSolverCheck(model=None, status=fresh_res)
      suffix = relaxed
    elif suffix:
      suffix = []
    else:
      return _FreshSolverCheck(model=None, status=fresh_res)


def _single_fault_records_for_site(
    module: ir.Module,
    op_name: str,
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: schema_lib.OpSchema,
    i: int,
    site: assertions.AssertionSite,
    div_kind: str,
    upstream_expected: str,
    seed: int,
) -> _SingleFaultBatch:
  """Generates single-fault records violating `site` with its prefix held.

  Earlier-executed instances are held as hard constraints (per dynamic instance
  for tracked sites, or via whole-site prefix switches when untracked). Other
  whole-site switches (all other sites when tracked, or later sites when
  untracked) are held softly unless an unsat core shows they conflict with the
  violation.

  Args:
    module: The Clover IR module.
    op_name: The op.
    gen: The op's Z3 generator.
    schema: The op's sampler schema.
    i: Position of `site` in `gen.assertion_sites`.
    site: The assert site to violate.
    div_kind: The site's divergence kind.
    upstream_expected: Upstream's expected diagnostic substring.
    seed: Random seed for a fresh solver.

  Returns:
    The single-fault records and the count of primary (non-type-probe) records.

  Raises:
    RuntimeError: If no single-fault sample can be generated.
  """
  violation_expr = _satisfiable_violation(gen, i)
  case_id = f'{op_name}_single_fault_{site.index}'
  records: list[corpus_io.CorpusRecord] = []
  gen.solver.push()
  prefix_switches = assertions.prefix_switches_for_site(gen.assertion_sites, i)
  gen.solver.add(*prefix_switches)
  gen.solver.add(violation_expr)

  active_suffix = assertions.relaxable_switches_for_site(gen.assertion_sites, i)
  num_primary = 0
  last_res = None
  while True:
    last_res = gen.solver.check(*active_suffix)
    if last_res == z3.sat:
      model = gen.solver.model()
      spec = boundary_probes.model_to_spec(module, op_name, gen, schema, model)
      mlir_mod = spec.to_mlir_module()
      records.append(
          corpus_io.make_fault_record(
              op_name,
              case_id,
              'single_fault',
              site,
              div_kind,
              upstream_expected,
              spec,
              mlir_mod,
          )
      )
      num_primary += 1
      if not div_kind:
        type_probe = _type_probe_record(
            module,
            op_name,
            gen,
            schema,
            site,
            upstream_expected,
            active_suffix,
            mlir_mod,
        )
        if type_probe is not None:
          records.append(type_probe)
      break
    elif last_res == z3.unsat:
      relaxed = _relax_switches(gen.solver.unsat_core(), active_suffix)
      if relaxed is None:
        break
      active_suffix = relaxed
    else:
      # Retry on a fresh solver while still holding `active_suffix` before
      # relaxing suffix switches.
      fresh_check = _check_on_fresh_solver(gen, seed, active_suffix)
      last_res = fresh_check.status
      if fresh_check.model is not None:
        spec = boundary_probes.model_to_spec(
            module, op_name, gen, schema, fresh_check.model
        )
        records.append(
            corpus_io.make_fault_record(
                op_name,
                case_id,
                'single_fault',
                site,
                div_kind,
                upstream_expected,
                spec,
                spec.to_mlir_module(),
            )
        )
        num_primary += 1
      break
  gen.solver.pop()

  if num_primary == 0:
    raise RuntimeError(
        f'Failed to generate single-fault sample for {op_name} site'
        f' #{site.index} ({site.message_hint}): solver returned {last_res}'
    )
  return _SingleFaultBatch(num_primary=num_primary, records=tuple(records))


def _single_fault_records(
    module: ir.Module,
    op_name: str,
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: schema_lib.OpSchema,
    op_config: diff_config.OpDiffConfig,
    seed: int,
) -> _SingleFaultBatch:
  """Generates single-fault records for every violable assert site.

  Args:
    module: The Clover IR module.
    op_name: The op.
    gen: The op's Z3 generator.
    schema: The op's sampler schema.
    op_config: Op-specific tuning from the dialect's `*_diff_config.json`.
    seed: Random seed for fresh solvers.

  Returns:
    The single-fault records and the count of primary (non-type-probe) records.
  """
  records: list[corpus_io.CorpusRecord] = []
  num_primary = 0
  for i, site in enumerate(gen.assertion_sites):
    div_kind = _divergence_kind(site)
    if div_kind == 'stricter-than-upstream':
      _check_stricter_than_upstream(op_name, site, op_config)

    # Upstream may report a different diagnostic for the same violation, e.g.
    # ODS `1DTensorOf` reports one '... must be 1D tensor ...' for both
    # unranked and wrong-rank tensors, while Clover checks rankedness and rank
    # in separate asserts. The dialect's diff config records those mappings.
    upstream_expected = op_config.upstream_diagnostics.get(
        site.message_hint, site.message_hint
    )

    if div_kind == 'sampler-unviolable':
      _check_sampler_unviolable(op_name, gen, i, site)
      continue

    site_batch = _single_fault_records_for_site(
        module,
        op_name,
        gen,
        schema,
        i,
        site,
        div_kind,
        upstream_expected,
        seed,
    )
    records.extend(site_batch.records)
    num_primary += site_batch.num_primary
  return _SingleFaultBatch(num_primary=num_primary, records=tuple(records))


def _dual_fault_record(
    module: ir.Module,
    op_name: str,
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: schema_lib.OpSchema,
    op_config: diff_config.OpDiffConfig,
    i: int,
    j: int,
    div_kind_i: str,
) -> dict[str, Any] | None:
  """Returns a record violating sites `i < j` (prefix held), or None."""
  site_i = gen.assertion_sites[i]
  site_j = gen.assertion_sites[j]
  record = None
  gen.solver.push()
  prefix_switches = assertions.prefix_switches_for_site(gen.assertion_sites, i)
  gen.solver.add(*prefix_switches)
  gen.solver.add(assertions.violate_first_expr(gen.assertion_sites, i))
  gen.solver.add(site_j.violate_expr())

  active_other = assertions.relaxable_switches_for_site(
      gen.assertion_sites, i, exclude_index=j
  )
  while True:
    res = gen.solver.check(*active_other)
    if res == z3.sat:
      model = gen.solver.model()
      spec = boundary_probes.model_to_spec(module, op_name, gen, schema, model)
      record = corpus_io.make_fault_record(
          op_name,
          f'{op_name}_dual_fault_{site_i.index}_{site_j.index}',
          'dual_fault',
          site_i,
          div_kind_i,
          op_config.upstream_diagnostics.get(
              site_i.message_hint, site_i.message_hint
          ),
          spec,
          spec.to_mlir_module(),
      )
      break
    elif res == z3.unsat:
      relaxed = _relax_switches(gen.solver.unsat_core(), active_other)
      if relaxed is None:
        break
      active_other = relaxed
    else:
      if active_other:
        active_other = []
        continue
      break
  gen.solver.pop()
  return record


def _dual_fault_records(
    module: ir.Module,
    op_name: str,
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: schema_lib.OpSchema,
    op_config: diff_config.OpDiffConfig,
) -> list[dict[str, Any]]:
  """Generates up to `_MAX_DUAL_FAULT_PAIRS` assert-ordering records.

  The first site of a pair must be one whose diagnostic upstream reports too
  (no divergence, `truncated-diagnostic` or `runtime-constraint`), so that
  both sides must report the earlier site.

  Args:
    module: The Clover IR module.
    op_name: The op.
    gen: The op's Z3 generator.
    schema: The op's sampler schema.
    op_config: Op-specific tuning from the dialect's `*_diff_config.json`.

  Returns:
    The dual-fault records.
  """
  z3_utils.set_rlimit(gen.solver, _OP_SOLVER_RLIMIT)
  records: list[dict[str, Any]] = []
  for i, site_i in enumerate(gen.assertion_sites):
    if len(records) >= _MAX_DUAL_FAULT_PAIRS:
      break
    if not site_i.instances:
      continue
    div_kind_i = _divergence_kind(site_i)
    if div_kind_i not in _DUAL_FAULT_FIRST_SITE_KINDS:
      continue

    for j in range(i + 1, len(gen.assertion_sites)):
      if len(records) >= _MAX_DUAL_FAULT_PAIRS:
        break
      site_j = gen.assertion_sites[j]
      if (
          not site_j.instances
          or _divergence_kind(site_j) == 'sampler-unviolable'
      ):
        continue
      record = _dual_fault_record(
          module, op_name, gen, schema, op_config, i, j, div_kind_i
      )
      if record is not None:
        records.append(record)
  return records


def _log_op_stats(
    op_name: str,
    elapsed_ms: float,
    num_valid: int,
    num_single: int,
    num_dual: int,
) -> None:
  """Prints and logs per-op generation counts and wall time."""
  print(
      f'[diff_corpus_gen] {op_name}: {elapsed_ms:.1f} ms'
      f' ({num_valid} valid, {num_single} single-fault,'
      f' {num_dual} dual-fault)'
  )
  logging.info(
      '[diff_corpus_gen] %s: %.1f ms (%d valid, %d single-fault, %d'
      ' dual-fault)',
      op_name,
      elapsed_ms,
      num_valid,
      num_single,
      num_dual,
  )


def _generate_records_for_op(
    module: ir.Module,
    op_name: str,
    *,
    op_config: diff_config.OpDiffConfig | None = None,
    probe_budget: int = boundary_probes.PROBE_BUDGET,
    samples_per_op: int = _DEFAULT_SAMPLES_PER_OP,
    seed: int = _DEFAULT_SEED,
    skip_assert_sites: Collection[corpus_io.AssertSiteId] | None = None,
) -> list[corpus_io.CorpusRecord]:
  """Generates corpus records for a single operation.

  Args:
    module: The Clover IR module.
    op_name: The op to generate records for.
    op_config: Op-specific tuning from the dialect's `*_diff_config.json`.
    probe_budget: Maximum number of boundary-probe valid records.
    samples_per_op: Number of `DiverseSampler` valid samples.
    seed: Random and Z3 seed.
    skip_assert_sites: `AssertSiteId` assert sites removed from the spec (Mode
      B). When any site on `op_name` is skipped, no fault records are generated
      for `op_name`.

  Returns:
    The corpus records (valid, then single-fault, then dual-fault). Each has a
    `source` field: `sampler`, `probe`, or `fault`.

  Raises:
    RuntimeError: If a `stricter-than-upstream` marker duplicates an upstream
      constraint, a `sampler-unviolable` site is violable, or no single-fault
      sample can be generated for a site.
  """
  if op_config is None:
    op_config = diff_config.OpDiffConfig()
  # Start from an empty cyclic-GC state. A forked worker inherits the parent's
  # GC generation counters, which depend on everything allocated before the
  # fork: imports, code layout, earlier results. A collection that fires midway
  # through an op frees Z3 ASTs held in reference cycles, Z3 reuses their ids,
  # and the new ids change term ordering and therefore the models Z3 returns.
  # Collecting here makes later collection points depend only on this op's own
  # allocations.
  gc.collect()
  random.seed(seed)
  z3.set_param('smt.random_seed', seed)
  z3.set_param('sat.random_seed', seed)
  op_start = time.monotonic()
  bounds = mlir_bridge.default_bounds(module, op_name, **op_config.bounds)
  raw_skip_sites = (
      {site.to_tuple() for site in skip_assert_sites}
      if skip_assert_sites
      else None
  )
  gen = z3_emitter_lib.Z3InputGenerator(
      module,
      op_name,
      bounds=bounds,
      default_bound=_Z3_DEFAULT_BOUND,
      track_assertions=True,
      skip_assert_sites=raw_skip_sites,
  )
  _configure_solver(gen.solver, seed=seed, rlimit=_OP_SOLVER_RLIMIT)
  sampler_inst = sampler.DiverseSampler(gen, _sampler_config(seed, op_config))
  schema = sampler_inst.schema

  records = _valid_records(
      module,
      op_name,
      gen,
      sampler_inst,
      samples_per_op,
      probe_budget=probe_budget,
  )
  num_valid = len(records)
  num_single = 0
  num_dual = 0
  if not corpus_io.has_skipped_assert_for_op(op_name, skip_assert_sites):
    single_batch = _single_fault_records(
        module, op_name, gen, schema, op_config, seed
    )
    records.extend(single_batch.records)
    num_single = single_batch.num_primary
    dual = _dual_fault_records(module, op_name, gen, schema, op_config)
    records.extend(dual)
    num_dual = len(dual)

  _log_op_stats(
      op_name,
      (time.monotonic() - op_start) * 1000.0,
      num_valid,
      num_single,
      num_dual,
  )
  return records


def generate_records_for_op_from_text(
    module_str: str,
    op_name: str,
    *,
    op_config: diff_config.OpDiffConfig | None = None,
    probe_budget: int = boundary_probes.PROBE_BUDGET,
    samples_per_op: int = _DEFAULT_SAMPLES_PER_OP,
    seed: int = _DEFAULT_SEED,
    skip_assert_sites: Collection[corpus_io.AssertSiteId] | None = None,
) -> list[corpus_io.CorpusRecord]:
  """Parses `module_str` in a fresh MLIR context and generates `op_name` records.

  This is the process-pool entry point: an `ir.Module` cannot cross process
  boundaries, but its text can.

  Args:
    module_str: Textual Clover IR module.
    op_name: The op to generate records for.
    op_config: Op-specific tuning from the dialect's `*_diff_config.json`.
    probe_budget: Maximum number of boundary-probe valid records.
    samples_per_op: Number of `DiverseSampler` valid samples.
    seed: Random and Z3 seed.
    skip_assert_sites: `AssertSiteId` assert sites removed from the spec.

  Returns:
    The records from `_generate_records_for_op`.
  """
  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown():
    module = ir.Module.parse(module_str, ctx)
    return _generate_records_for_op(
        module=module,
        op_name=op_name,
        op_config=op_config,
        probe_budget=probe_budget,
        samples_per_op=samples_per_op,
        seed=seed,
        skip_assert_sites=skip_assert_sites,
    )


def _worker_fn(args: OpWorkerRequest) -> list[corpus_io.CorpusRecord]:
  """Worker process entry point for multi-op generation."""
  return generate_records_for_op_from_text(
      args.module_str,
      args.op_name,
      op_config=args.op_config,
      probe_budget=args.probe_budget,
      samples_per_op=args.samples_per_op,
      seed=args.seed,
      skip_assert_sites=args.skip_assert_sites,
  )


def generate_corpus_records(
    module: ir.Module,
    selected_ops: Sequence[str],
    *,
    base_corpus: corpus_io.CorpusByOp | None = None,
    config: diff_config.DiffConfig = diff_config.EMPTY,
    isolate_ops: bool = False,
    max_workers: int | None = None,
    probe_budget: int = boundary_probes.PROBE_BUDGET,
    samples_per_op: int = _DEFAULT_SAMPLES_PER_OP,
    seed: int = _DEFAULT_SEED,
    seed_corpus_paths: Sequence[str] = (),
    skip_assert_sites: Collection[corpus_io.AssertSiteId] | None = None,
) -> list[corpus_io.CorpusRecord]:
  """Generates valid, single-fault, and dual-fault corpus records.

  Args:
    module: The Clover IR module.
    selected_ops: Ops to generate records for.
    base_corpus: Optional cached per-op corpus records. Unmutated ops (those
      with no skipped assert in `skip_assert_sites`) present in `base_corpus`
      reuse their cached non-seed records instead of re-running Z3.
    config: Op-specific tuning from the dialects' `*_diff_config.json` files.
    isolate_ops: Whether to generate even a single op in a forked worker. By
      default a single op runs in this process. The binary always isolates, so
      an op's records don't depend on how many ops share its run (or shard).
    max_workers: Maximum worker processes when generating several ops; defaults
      to `min(os.cpu_count(), 16)`.
    probe_budget: Maximum number of boundary-probe valid records per op.
    samples_per_op: Number of `DiverseSampler` valid samples per op.
    seed: Random and Z3 seed.
    seed_corpus_paths: Hand-written JSONL seed corpus files to append.
    skip_assert_sites: `AssertSiteId` assert sites removed from the spec.

  Returns:
    Generated records for each op (in `selected_ops` order), then seeds.
  """
  reused_by_op: dict[str, list[corpus_io.CorpusRecord]] = {}
  ops_to_generate: list[str] = []
  for op_name in selected_ops:
    if (
        base_corpus is not None
        and op_name in base_corpus
        and not corpus_io.has_skipped_assert_for_op(op_name, skip_assert_sites)
    ):
      reused_by_op[op_name] = base_corpus.non_seed_records(op_name)
    else:
      ops_to_generate.append(op_name)

  generated_by_op: dict[str, list[corpus_io.CorpusRecord]] = {}
  if len(ops_to_generate) <= 1 and not isolate_ops:
    for op_name in ops_to_generate:
      generated_by_op[op_name] = _generate_records_for_op(
          module=module,
          op_name=op_name,
          op_config=config.for_op(op_name),
          probe_budget=probe_budget,
          samples_per_op=samples_per_op,
          seed=seed,
          skip_assert_sites=skip_assert_sites,
      )
  elif ops_to_generate:
    module_str = str(module)
    frozen_skip = (
        frozenset(skip_assert_sites) if skip_assert_sites is not None else None
    )
    worker_args = [
        OpWorkerRequest(
            module_str=module_str,
            op_name=op,
            op_config=config.for_op(op),
            probe_budget=probe_budget,
            samples_per_op=samples_per_op,
            seed=seed,
            skip_assert_sites=frozen_skip,
        )
        for op in ops_to_generate
    ]
    if max_workers is None:
      max_workers = min(os.cpu_count() or 8, 16)
    max_workers = max(1, min(len(ops_to_generate), max_workers))
    # `maxtasksperchild=1` forks a fresh worker from this (idle) process for
    # every op. A reused worker would carry Z3 state from whichever ops it ran
    # before: AST ids, hash-consed terms and allocator state all steer Z3's
    # search, and the op-to-worker assignment depends on scheduling, so reuse
    # makes the corpus nondeterministic.
    with multiprocessing.get_context('fork').Pool(
        processes=max_workers, maxtasksperchild=1
    ) as pool:
      for op_name, op_records in zip(
          ops_to_generate, pool.map(_worker_fn, worker_args, chunksize=1)
      ):
        generated_by_op[op_name] = op_records

  records: list[corpus_io.CorpusRecord] = []
  for op_name in selected_ops:
    if op_name in reused_by_op:
      records.extend(reused_by_op[op_name])
    else:
      records.extend(generated_by_op[op_name])
  records.extend(corpus_io.load_seed_records(seed_corpus_paths, selected_ops))
  return records


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many positional arguments.')
  if not _CLOVER_IR.value:
    raise app.UsageError('--clover_ir must be specified.')
  if not (
      _OUTPUT_CORPUS.value
      or _OUTPUT_DISPATCH_INC.value
      or _OUTPUT_MAIN_CC.value
  ):
    raise app.UsageError(
        '--output_corpus must be specified unless --output_dispatch_inc or'
        ' --output_main_cc is set.'
    )
  if _SHARD_INDEX.value >= _NUM_SHARDS.value:
    raise app.UsageError(
        f'--shard_index={_SHARD_INDEX.value} must be less than'
        f' --num_shards={_NUM_SHARDS.value}.'
    )

  try:
    skip_assert_sites = corpus_io.parse_skip_asserts(_SKIP_ASSERT.value)
  except ValueError as err:
    raise app.UsageError(str(err)) from err

  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown(ctx):
    if _OUTPUT_CORPUS.value:
      random.seed(_SEED.value)
      z3.set_param('smt.random_seed', _SEED.value)
      z3.set_param('sat.random_seed', _SEED.value)
    with open(_CLOVER_IR.value, 'r', encoding='utf-8') as f:
      module_text = f.read()
    module = ir.Module.parse(module_text, ctx)

    doc_text = None
    if _FINDINGS_DOC.value:
      with open(_FINDINGS_DOC.value, 'r', encoding='utf-8') as f:
        doc_text = f.read()

    all_ops = corpus_io.find_all_op_names(module)
    selected_ops = corpus_io.filter_op_names(all_ops, _OPS.value)
    if not selected_ops:
      raise ValueError(
          f'No operations found in {_CLOVER_IR.value} matching'
          f' ops={_OPS.value!r}. Available ops: {all_ops}'
      )

    config = diff_config.load_diff_configs(_DIFF_CONFIG.value)
    # Op names and divergence markers are checked directly on the MLIR module
    # now; assert messages after generation (below), so no extra Z3 generators
    # perturb Z3 state before sampling.
    diff_config.validate_against_ops(config, all_ops)
    if _OUTPUT_CORPUS.value or _FINDINGS_DOC.value:
      divergence.validate_module_divergences(
          module,
          selected_ops,
          findings_doc_path=_FINDINGS_DOC.value,
          doc_text=doc_text,
      )

    # Generate dispatch .inc if requested
    if _OUTPUT_DISPATCH_INC.value:
      dispatch_code = harness_codegen.generate_dispatch_inc(
          module,
          selected_ops,
          dialect_class=_DIALECT_CLASS.value or '',
          harness_header=_HARNESS_HEADER.value,
      )
      with open(_OUTPUT_DISPATCH_INC.value, 'w', encoding='utf-8') as f:
        f.write(dispatch_code)
      logging.info('Wrote dispatch inc to %s', _OUTPUT_DISPATCH_INC.value)

    # Generate main .cc if requested
    if _OUTPUT_MAIN_CC.value:
      main_code = harness_codegen.generate_main_cc(
          _OP_HEADER.value,
          _VERIFIER_HEADER.value,
          _OUTPUT_DISPATCH_INC.value,
          harness_header=_HARNESS_HEADER.value,
          runtime_constraints_header=_RUNTIME_CONSTRAINTS_HEADER.value,
      )
      with open(_OUTPUT_MAIN_CC.value, 'w', encoding='utf-8') as f:
        f.write(main_code)
      logging.info('Wrote main cc to %s', _OUTPUT_MAIN_CC.value)

    if not _OUTPUT_CORPUS.value:
      return

    # Generate corpus records for this shard's ops. The dispatch table and
    # validation above always cover every selected op.
    base_corpus = (
        corpus_io.load_corpus_by_op(_BASE_CORPUS.value)
        if _BASE_CORPUS.value
        else None
    )
    shard_ops = corpus_io.shard_op_names(
        selected_ops, _SHARD_INDEX.value, _NUM_SHARDS.value
    )
    records = generate_corpus_records(
        module,
        shard_ops,
        base_corpus=base_corpus,
        config=config,
        isolate_ops=True,
        max_workers=_MAX_WORKERS.value,
        probe_budget=_PROBE_BUDGET.value,
        samples_per_op=_SAMPLES_PER_OP.value,
        seed=_SEED.value,
        seed_corpus_paths=_SEED_CORPUS.value,
        skip_assert_sites=skip_assert_sites,
    )
    diff_config.validate_against_ops(
        config,
        all_ops,
        site_hints={
            op: [
                s.message_hint
                for s in z3_emitter_lib.Z3InputGenerator(
                    module, op, default_bound=16, track_assertions=True
                ).assertion_sites
            ]
            for op in config.ops
        },
    )

    with open(_OUTPUT_CORPUS.value, 'w', encoding='utf-8') as f:
      for r in records:
        f.write(json.dumps(r, sort_keys=True) + '\n')
    logging.info(
        'Wrote %d corpus records for %d ops (shard %d of %d) to %s',
        len(records),
        len(shard_ops),
        _SHARD_INDEX.value,
        _NUM_SHARDS.value,
        _OUTPUT_CORPUS.value,
    )


if __name__ == '__main__':
  app.run(main)
