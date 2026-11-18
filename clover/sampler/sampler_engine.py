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

"""Shared coverage-guided two-tier unsat-core sampling engine for Clover."""

import collections
from collections.abc import Hashable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import random
from typing import Any

from clover import clover_dialect
from clover.sampler import buckets
from clover.sampler import metrics
from clover.sampler import schema as schema_lib
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
import z3

# Default deterministic evaluation-time Z3 rlimit for singleton bucket-pruning
# guard checks. The guard check is an optional pruning
# optimization: an 'unknown' result simply means the bucket is not pruned.
# Set to 1,000,000 (about the measured p95 of 973,780 across 517 guard checks in
# dialect, TFL, and sampler tests: median=68,229, p90=511,633, p99=3,421,698,
# max=6,374,996), deliberately below the main check budget (10_000_000) to keep
# guard checks cheap while remaining deterministic.
DEFAULT_GUARD_CHECK_RLIMIT = 1_000_000
# Default Z3 timeout in ms for singleton bucket-pruning guard checks. Acts as a
# wall-clock watchdog against hangs.
DEFAULT_GUARD_CHECK_TIMEOUT_MS = 180_000
# Default multiplier on requested sample count for maximum solver attempts.
DEFAULT_MAX_ATTEMPTS_MULTIPLIER = 4
# Default cap on unsat-core relaxation steps per solver attempt.
DEFAULT_MAX_RELAX_STEPS = 24
DEFAULT_SEED = 42
# Default deterministic evaluation-time Z3 rlimit for DiverseSampler solver
# checks. Calibrated across 1,404 main checks in dialect, TFL, and
# sampler unit tests: median=3,636, p90=82,975, p99=1,892,381, max=6,235,680
# (10_000_000 provides ~5.3x p99 and ~1.60x max headroom).
DEFAULT_SOLVER_RLIMIT = 10_000_000
# Default Z3 solver timeout in milliseconds. Acts as a wall-clock
# watchdog against hangs (~7.6x the wall time 10M rlimit takes at ~421.5
# rlimit/ms throughput).
DEFAULT_SOLVER_TIMEOUT_MS = 180_000
# Repair count threshold after which all Tier 2 switches in the unsat core are
# dropped together. The first two repairs drop one Tier 2 switch at a time to
# preserve uninvolved concrete hints; if concrete leaf equations still conflict,
# batch-dropping avoids spending one solver check per coupled leaf while keeping
# all Tier 1 bucket switches active.
_BATCH_T2_DROP_AFTER_REPAIRS = 2
# Small uniform tie-breaking noise scale added to greedy bucket scores.
_JITTER_SCALE = 0.05
# Probability of including a Tier 4 leaf variable in a proposed prefix.
_LEAF_PREFIX_PROB = 0.7
# Probability of preferring ranked tensors once an unranked sample is realized.
_RANKED_BIAS_PROB = 0.75

Decision = tuple[schema_lib.Variable, buckets.Bucket, Any]
_Pair = tuple[tuple[str, buckets.Bucket], tuple[str, buckets.Bucket]]
_TrackerMeta = tuple[int, int, schema_lib.Variable, buckets.Bucket]


@dataclasses.dataclass(frozen=True)
class CompletionOutcome:
  """Outcome of completing a proposed prefix on `SamplingEngine`.

  Attributes:
    model: Satisfying Z3 model when completion succeeds, or `None`.
    num_repairs: Number of unsat-core relaxation steps executed.
    base_status: Solver status (`z3.sat`, `z3.unsat`, or `z3.unknown`), or
      `None` when completion stopped solely because `max_relax_steps` was
      reached with active prefix switches remaining in the unsat core.
  """

  model: z3.ModelRef | None
  num_repairs: int
  base_status: z3.CheckSatResult | None


@dataclasses.dataclass(frozen=True)
class SampleResult:
  """A single sampled input assignment recorded by `SamplingEngine`."""

  op_name: str
  sample: dict[str, Any]
  flat_assignment: dict[str, Any]
  num_repairs: int


@dataclasses.dataclass(frozen=True)
class SamplerConfig:
  """Configuration parameters for `DiverseSampler` and `NegativeSampler`.

  `max_dim` defaults to `schema_lib.DEFAULT_MAX_DIM` (`1024`). Setting `max_dim`
  to `None` disables the evaluation-time upper bound on tensor dimensions.
  """

  guard_check_rlimit: int = DEFAULT_GUARD_CHECK_RLIMIT
  guard_check_timeout_ms: int = DEFAULT_GUARD_CHECK_TIMEOUT_MS
  max_attempts_multiplier: int = DEFAULT_MAX_ATTEMPTS_MULTIPLIER
  max_dim: int | None = schema_lib.DEFAULT_MAX_DIM
  max_rank: int = schema_lib.DEFAULT_MAX_RANK
  max_relax_steps: int = DEFAULT_MAX_RELAX_STEPS
  max_seq_len: int = schema_lib.DEFAULT_MAX_SEQ_LEN
  max_tensor_size: int | None = None
  min_dim: int | None = None
  # Whether dtype variables are restricted to their declared dtypes (see
  # `schema_lib.add_domain_axioms`). Negative sampling turns this off so that
  # element-type asserts stay violable.
  restrict_elem_types_to_declared: bool = True
  seed: int = DEFAULT_SEED
  solver_rlimit: int = DEFAULT_SOLVER_RLIMIT
  solver_timeout_ms: int = DEFAULT_SOLVER_TIMEOUT_MS
  static_shapes_only: bool = False

  def __post_init__(self) -> None:
    """Validates numeric bounds and solver configuration invariants."""
    if self.guard_check_rlimit < 0:
      raise ValueError(
          f'guard_check_rlimit must be >= 0, got {self.guard_check_rlimit}'
      )
    if self.guard_check_timeout_ms < 0:
      raise ValueError(
          'guard_check_timeout_ms must be >= 0, got'
          f' {self.guard_check_timeout_ms}'
      )
    if self.max_attempts_multiplier < 1:
      raise ValueError(
          'max_attempts_multiplier must be >= 1, got'
          f' {self.max_attempts_multiplier}'
      )
    if self.max_dim is not None and self.max_dim < 0:
      raise ValueError(f'max_dim must be >= 0 or None, got {self.max_dim}')
    if self.max_rank < 0:
      raise ValueError(f'max_rank must be >= 0, got {self.max_rank}')
    if self.max_relax_steps < 0:
      raise ValueError(
          f'max_relax_steps must be >= 0, got {self.max_relax_steps}'
      )
    if self.max_seq_len < 0:
      raise ValueError(f'max_seq_len must be >= 0, got {self.max_seq_len}')
    if self.max_tensor_size is not None and self.max_tensor_size <= 0:
      raise ValueError(
          f'max_tensor_size must be > 0 or None, got {self.max_tensor_size}'
      )
    if self.min_dim is not None and self.min_dim < 0:
      raise ValueError(f'min_dim must be >= 0 or None, got {self.min_dim}')
    if (
        self.min_dim is not None
        and self.max_dim is not None
        and self.min_dim > self.max_dim
    ):
      raise ValueError(
          f'min_dim ({self.min_dim}) must be <= max_dim ({self.max_dim})'
      )
    if self.solver_rlimit < 0:
      raise ValueError(f'solver_rlimit must be >= 0, got {self.solver_rlimit}')
    if self.solver_timeout_ms < 0:
      raise ValueError(
          f'solver_timeout_ms must be >= 0, got {self.solver_timeout_ms}'
      )


@dataclasses.dataclass(frozen=True)
class SamplingSuiteBase:
  """Shared base for positive and negative sampled input suite results."""

  op_name: str
  results: tuple[SampleResult, ...]
  num_attempted: int
  diversity_report: metrics.DiversityReport


def _is_always_proposed(kind: schema_lib.VariableKind) -> bool:
  """Returns True if `kind` is a structural or categorical gate."""
  return causal_tier(kind) < 4


def causal_tier(kind: schema_lib.VariableKind) -> int:
  """Returns the causal priority tier (`0` highest to `4` leaf) for `kind`."""
  match kind:
    case schema_lib.VariableKind.OPTIONAL_IS_SOME:
      return 0
    case schema_lib.VariableKind.TENSOR_IS_RANKED:
      return 1
    case (
        schema_lib.VariableKind.SEQUENCE_LEN
        | schema_lib.VariableKind.TENSOR_RANK
    ):
      return 2
    case (
        schema_lib.VariableKind.BOOL
        | schema_lib.VariableKind.ENUM
        | schema_lib.VariableKind.TENSOR_ELEM_TYPE
    ):
      return 3
    case (
        schema_lib.VariableKind.FLOAT
        | schema_lib.VariableKind.INTEGER
        | schema_lib.VariableKind.STRING
        | schema_lib.VariableKind.TENSOR_DIM
    ):
      return 4
    case _:
      raise ValueError(f'Unhandled VariableKind: {kind}')


def compute_attempt_budget(
    num_samples: int, config: SamplerConfig, *, min_attempts: int = 0
) -> int:
  """Returns the maximum solver attempt budget for a suite run."""
  if num_samples < 0:
    raise ValueError(f'num_samples must be >= 0, got {num_samples}')
  if min_attempts < 0:
    raise ValueError(f'min_attempts must be >= 0, got {min_attempts}')
  return max(
      num_samples, min_attempts, num_samples * config.max_attempts_multiplier
  )


def compute_suite_diversity_report(
    schema: schema_lib.OpSchema, results: Sequence[SampleResult]
) -> metrics.DiversityReport:
  """Computes `DiversityReport` across `results` via `flat_assignment`."""
  return metrics.compute_diversity_report(
      schema, [r.flat_assignment for r in results]
  )


def is_z3_cancel_or_rlimit_exception(exc: z3.Z3Exception) -> bool:
  """Returns True if `exc` reports that Z3 gave up rather than failed.

  Covers cancellation and rlimit exhaustion (retained as defense-in-depth
  alongside `z3_utils.set_rlimit`) and sequence-theory unfolding exhaustion
  (`reached max unfolding`), which Z3 raises instead of returning `unknown`
  when it cannot decide a query over symbolically indexed sequences.

  Args:
    exc: The Z3 exception raised during a solver check.

  Returns:
    True if `exc` indicates cancellation, resource-limit exhaustion, or
    sequence unfolding exhaustion.
  """
  raw = exc.value if hasattr(exc, 'value') else str(exc)
  msg = (
      raw.decode('utf-8', errors='replace')
      if isinstance(raw, bytes)
      else str(raw)
  ).lower()
  return 'canceled' in msg or 'max unfolding' in msg or 'resource limit' in msg


def merge_required_bounds(
    module: ir.Module,
    op_name: str,
    *,
    config: SamplerConfig,
    bounds: Mapping[str, int] | None = None,
) -> dict[str, int]:
  """Merges caller bounds with default required rank/sequence bounds."""
  merged = dict(bounds) if bounds else {}
  for req in z3_emitter_lib.list_required_bounds(module, op_name):
    lim = config.max_rank if '.shape)' in req.key else config.max_seq_len
    merged.setdefault(req.key, lim)
  return merged


@contextlib.contextmanager
def open_generator_from_ir(
    clover_ir_text: str,
    op_name: str,
    *,
    config: SamplerConfig,
    bounds: Mapping[str, int] | None = None,
    assert_verifier: bool = True,
) -> Iterator[z3_emitter_lib.Z3InputGenerator]:
  """Parses `clover_ir_text` and yields a configured `Z3InputGenerator`."""
  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown():
    module = ir.Module.parse(clover_ir_text, context=ctx)
    merged = merge_required_bounds(
        module, op_name, config=config, bounds=bounds
    )
    yield z3_emitter_lib.Z3InputGenerator(
        module,
        op_name,
        bounds=merged or None,
        assert_verifier=assert_verifier,
    )


class SamplingEngine:
  """Coverage-guided prefix proposal, unsat-core completion, and recording.

  Public within the `sampler` package because both `sampler.DiverseSampler` and
  `negative_sampler.NegativeSampler` compose it across modules.
  """

  def __init__(
      self,
      gen: z3_emitter_lib.Z3InputGenerator,
      config: SamplerConfig = SamplerConfig(),
      *,
      allow_pruning: bool,
  ) -> None:
    """Initializes schema, domain axioms, solver limits, and coverage state."""
    self.gen = gen
    self.config = config
    self.allow_pruning = allow_pruning
    self.schema = schema_lib.build_schema(
        gen, max_rank=config.max_rank, max_seq_len=config.max_seq_len
    )
    kw = dict(
        static_shapes_only=config.static_shapes_only,
        min_dim=config.min_dim,
        max_dim=config.max_dim,
    )
    schema_lib.add_domain_axioms(
        gen,
        self.schema,
        max_tensor_size=config.max_tensor_size,
        restrict_elem_types_to_declared=config.restrict_elem_types_to_declared,
        **kw,
    )
    gen.solver.set('random_seed', config.seed)
    z3_utils.set_rlimit(gen.solver, config.solver_rlimit)
    gen.solver.set('timeout', config.solver_timeout_ms)
    self._attempt_idx = 0
    self._feasible_buckets: dict[str, list[buckets.Bucket]] = {
        v.path: list(buckets.feasible_buckets_for_var(v, **kw))
        for v in self.schema.variables
    }
    # Caches (var.path, bucket) checks returning sat or unknown. Solver
    # constraints only grow via whole-model blocking clauses, so caching
    # non-unsat results can at most miss a later pruning opportunity and cost
    # extra relaxation steps; it never produces invalid samples. When
    # `allow_pruning=False` (negative sampling), per-assertion assumption
    # literals vary across targets k, so bucket pruning and the guard check/memo
    # are disabled entirely.
    self._non_unsat_guard_checks: set[tuple[str, buckets.Bucket]] = set()
    self._realized_counts: dict[tuple[str, Any], int] = collections.Counter()
    self._relaxed_penalties: dict[tuple[str, Any], int] = collections.Counter()
    self._rng = random.Random(config.seed)
    self._seen_assignments: set[
        tuple[Hashable, tuple[tuple[str, Any], ...]]
    ] = set()
    self._seen_pairs: set[_Pair] = set()

  def _choose_bucket(
      self,
      var: schema_lib.Variable,
      candidates: Sequence[buckets.Bucket],
      chosen: Sequence[tuple[str, buckets.Bucket]],
  ) -> buckets.Bucket:
    """Selects a candidate bucket maximizing unseen pairs and rarity."""
    ranked_true = buckets.Bucket(schema_lib.VariableKind.TENSOR_IS_RANKED, True)
    ranked_false = buckets.Bucket(
        schema_lib.VariableKind.TENSOR_IS_RANKED, False
    )
    if (
        var.kind == schema_lib.VariableKind.TENSOR_IS_RANKED
        and ranked_true in candidates
        and self._realized_counts[(var.path, ranked_false)] >= 1
        and self._rng.random() < _RANKED_BIAS_PROB
    ):
      return ranked_true
    best_bucket, best_score = candidates[0], -1.0
    for bucket in candidates:
      pair_key = (var.path, bucket)
      new_pairs = sum(
          1
          for prev in chosen
          if (prev, pair_key) not in self._seen_pairs
          and (pair_key, prev) not in self._seen_pairs
      )
      visits = (
          self._realized_counts[pair_key] + self._relaxed_penalties[pair_key]
      )
      inverse_freq = 1.0 / (1.0 + visits)
      score = new_pairs + inverse_freq + self._rng.random() * _JITTER_SCALE
      if score > best_score:
        best_bucket, best_score = bucket, score
    return best_bucket

  def _is_bucket_guard_unsat(
      self,
      var: schema_lib.Variable,
      bucket: buckets.Bucket,
      last_t1: z3.BoolRef,
  ) -> bool:
    """Checks if last_t1 violates var.guards under guard_check_timeout_ms."""
    key = (var.path, bucket)
    if key in self._non_unsat_guard_checks:
      return False
    z3_utils.set_rlimit(self.gen.solver, self.config.guard_check_rlimit)
    self.gen.solver.set('timeout', self.config.guard_check_timeout_ms)
    try:
      try:
        status = self.gen.solver.check(last_t1, *var.guards)
      except z3.Z3Exception as exc:
        if not is_z3_cancel_or_rlimit_exception(exc):
          raise
        status = z3.unknown
    finally:
      z3_utils.set_rlimit(self.gen.solver, self.config.solver_rlimit)
      self.gen.solver.set('timeout', self.config.solver_timeout_ms)
    if status == z3.unsat:
      return True
    self._non_unsat_guard_checks.add(key)
    return False

  @contextlib.contextmanager
  def _solver_scope(self) -> Iterator[None]:
    """Pushes and pops a temporary assumption frame on `self.gen.solver`."""
    self.gen.solver.push()
    try:
      yield
    finally:
      self.gen.solver.pop()

  def complete_prefix(
      self,
      decisions: Sequence[Decision],
      *,
      base_assumptions: Sequence[z3.BoolRef] = (),
  ) -> CompletionOutcome:
    """Completes `decisions` via two-tier unsat-core relaxation."""
    self._attempt_idx += 1
    attempt_id = self._attempt_idx
    kw = dict(min_dim=self.config.min_dim, max_dim=self.config.max_dim)
    with self._solver_scope():
      active: list[z3.BoolRef] = []
      meta: dict[z3.BoolRef, _TrackerMeta] = {}
      t2_by_idx: dict[int, z3.BoolRef] = {}
      for i, (var, bucket, concrete_val) in enumerate(decisions):
        t1 = z3.Bool(f'__t1_{attempt_id}_{i}')
        c1 = buckets.bucket_to_z3_constraint(self.gen, var, bucket, **kw)
        self.gen.solver.add(z3.Implies(t1, c1))
        active.append(t1)
        meta[t1] = (1, i, var, bucket)
        if bucket.is_multi_value:
          t2 = z3.Bool(f'__t2_{attempt_id}_{i}')
          c2 = schema_lib.variable_value_to_z3(self.gen, var, concrete_val)
          self.gen.solver.add(z3.Implies(t2, c2))
          active.append(t2)
          meta[t2], t2_by_idx[i] = (2, i, var, bucket), t2

      for num_repairs in range(self.config.max_relax_steps + 1):
        z3_utils.set_rlimit(self.gen.solver, self.config.solver_rlimit)
        try:
          status = self.gen.solver.check(*base_assumptions, *active)
        except z3.Z3Exception as exc:
          if not is_z3_cancel_or_rlimit_exception(exc):
            raise
          status = z3.unknown
        if status == z3.sat:
          return CompletionOutcome(
              model=self.gen.solver.model(),
              num_repairs=num_repairs,
              base_status=z3.sat,
          )
        if status == z3.unknown:
          return CompletionOutcome(
              model=None, num_repairs=num_repairs, base_status=z3.unknown
          )
        core = [t for t in self.gen.solver.unsat_core() if t in meta]
        if not core:
          return CompletionOutcome(
              model=None, num_repairs=num_repairs, base_status=z3.unsat
          )
        if num_repairs == self.config.max_relax_steps:
          return CompletionOutcome(
              model=None, num_repairs=num_repairs, base_status=None
          )
        t2_core = sorted((meta[t][1], t) for t in core if meta[t][0] == 2)
        if t2_core:
          # Drop the latest concrete value switch on the first two repairs; if
          # concrete leaf equations still conflict, batch-drop all Tier 2
          # switches in the core while preserving Tier 1 bucket switches.
          if num_repairs >= _BATCH_T2_DROP_AFTER_REPAIRS:
            dropped = {t for _, t in t2_core}
          else:
            dropped = {t2_core[-1][1]}
        else:
          t1_core = sorted((meta[t][1], t) for t in core if meta[t][0] == 1)
          _, last_t1 = t1_core[-1]
          _, last_i, var, bucket = meta[last_t1]
          if self.allow_pruning:
            candidates = self._feasible_buckets.get(var.path, [])
            own_guards = all(
                t == last_t1
                or (
                    meta[t][0] == 1
                    and meta[t][3].is_true_gate
                    and any(meta[t][2].z3_expr.eq(g) for g in var.guards)
                )
                for t in core
            )
            if (
                bucket in candidates
                and len(candidates) > 1
                and (
                    own_guards
                    or self._is_bucket_guard_unsat(var, bucket, last_t1)
                )
            ):
              candidates.remove(bucket)
          self._relaxed_penalties[(var.path, bucket)] += 1
          dropped = {last_t1} | (
              {t2_by_idx[last_i]} if last_i in t2_by_idx else set()
          )
        active = [t for t in active if t not in dropped]
    return CompletionOutcome(
        model=None, num_repairs=self.config.max_relax_steps, base_status=None
    )

  def propose_prefix(self) -> list[Decision]:
    """Proposes a causal prefix of `(variable, Bucket, concrete_val)`."""
    prefix_vals: dict[str, Any] = {}
    chosen: list[tuple[str, buckets.Bucket]] = []
    decisions: list[Decision] = []
    kw = dict(min_dim=self.config.min_dim, max_dim=self.config.max_dim)
    ordered_vars = sorted(
        self.schema.variables,
        key=lambda v: (causal_tier(v.kind), self._rng.random()),
    )
    for var in ordered_vars:
      if schema_lib.is_structural_gate_inactive(var, prefix_vals):
        continue
      if (
          not _is_always_proposed(var.kind)
          and self._rng.random() >= _LEAF_PREFIX_PROB
      ):
        continue
      if not (candidates := self._feasible_buckets.get(var.path, [])):
        continue
      bucket = self._choose_bucket(var, candidates, chosen)
      concrete_val = buckets.sample_concrete_value_from_bucket(
          var, bucket, self._rng, **kw
      )
      prefix_vals[var.path] = concrete_val
      chosen.append((var.path, bucket))
      decisions.append((var, bucket, concrete_val))
    return decisions

  def record_model(
      self,
      model: z3.ModelRef,
      num_repairs: int,
      *,
      block_guard: z3.BoolRef | None = None,
      block_in_solver: bool = True,
      dedup_scope: Hashable = None,
  ) -> SampleResult | None:
    """Records `model`, updates realized coverage, and returns `SampleResult`.

    Remains observation-pure on `self.gen.solver` for callers that pass
    `block_in_solver=False` (updating only deduplication and realized coverage
    counts without adding solver blocking clauses).

    Args:
      model: Satisfying Z3 model to extract and record.
      num_repairs: Number of unsat-core relaxation steps taken for `model`.
      block_guard: Optional assumption literal guarding the blocking clause.
      block_in_solver: Whether to assert a model-blocking clause in Z3.
      dedup_scope: Hashable scope key partitioning `_seen_assignments`.

    Returns:
      A `SampleResult` if the canonical assignment is new in `dedup_scope`, or
      `None` if it was already recorded.
    """
    flat = schema_lib.extract_flat_assignment(self.gen, self.schema, model)
    if block_in_solver:
      clauses = schema_lib.assignment_to_z3_constraints(
          self.gen, self.schema, flat
      )
      block_clause = (
          z3.Or(*[z3.Not(c) for c in clauses])
          if clauses
          else z3.BoolVal(False, self.gen.solver.ctx)
      )
      if block_guard is not None:
        self.gen.solver.add(z3.Implies(block_guard, block_clause))
      else:
        self.gen.solver.add(block_clause)
    canon_key = tuple(sorted((k, v) for k, v in flat.items() if v is not None))
    seen_key = (dedup_scope, canon_key)
    if seen_key in self._seen_assignments:
      return None
    self._seen_assignments.add(seen_key)
    sig = metrics.cell_signature(self.schema, flat)
    for pair_key in sig:
      self._realized_counts[pair_key] += 1
    self._seen_pairs.update(metrics.sample_pairwise_buckets(sig))
    return SampleResult(
        op_name=self.schema.op_name,
        sample=schema_lib.sample_to_dict(self.gen, model),
        flat_assignment=flat,
        num_repairs=num_repairs,
    )
