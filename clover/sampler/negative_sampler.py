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

"""Strict-prefix coverage-guided negative input sampler for Clover."""

import collections
from collections.abc import Mapping
import dataclasses

from clover.sampler import sampler_engine
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
import z3

# Maximum base-assumption feasibility probes returning `unknown` per target
# assertion before negative sampling stops retrying that assertion.
_MAX_UNKNOWN_PROBES = 2


@dataclasses.dataclass(frozen=True)
class InvalidSampleResult(sampler_engine.SampleResult):
  """A single negative (invalid) sample produced by `NegativeSampler`."""

  target_assertion_index: int
  target_assertion_hint: str = ''


@dataclasses.dataclass(frozen=True)
class InvalidSamplingSuiteResult(sampler_engine.SamplingSuiteBase):
  """Aggregated results and diversity metrics for a negative sample suite.

  Attributes:
    op_name: Clover operation struct name.
    results: Synthesized invalid samples across target assertions.
    num_attempted: Total per-assertion sampling attempts executed.
    diversity_report: Coverage and entropy metrics over `results`.
    num_assertions_total: Total verifier assertions on the operation.
    num_assertions_covered: Count of distinct assertions with at least one
      synthesized invalid sample in `results`.
    infeasible_assertions: Sorted indices of assertions proven unsatisfiable
      under their strict prefix without ever producing a sample.
    unknown_assertions: Sorted indices of assertions that were never covered and
      whose base-assumption check returned `unknown` (disjoint from covered and
      infeasible assertions).
  """

  results: tuple[InvalidSampleResult, ...]
  num_assertions_total: int
  num_assertions_covered: int
  infeasible_assertions: tuple[int, ...]
  unknown_assertions: tuple[int, ...]


class NegativeSampler:
  """Strict-prefix coverage-guided negative sampler for Clover verifiers."""

  def __init__(
      self,
      gen: z3_emitter_lib.Z3InputGenerator,
      config: sampler_engine.SamplerConfig = sampler_engine.SamplerConfig(),
  ) -> None:
    """Initializes negative sampler and assumption literals on `gen.solver`."""
    if gen.assert_verifier:
      raise ValueError(
          'Z3InputGenerator must be initialized with assert_verifier=False for'
          ' negative sampling.'
      )
    self._engine = sampler_engine.SamplingEngine(
        gen, config=config, allow_pruning=False
    )
    self.gen = gen
    self.config = config
    self.schema = self._engine.schema

    self._covered_assertions: set[int] = set()
    self._exhausted_assertions: set[int] = set()
    self._feasible_assertions: set[int] = set()
    self._infeasible_assertions: set[int] = set()
    self._unknown_assertions: set[int] = set()
    self._unknown_probe_counts: collections.Counter[int] = collections.Counter()

    pos_lits = []
    for i, a_i in enumerate(gen.verifier_assertions):
      pos_i = z3.Bool(f'__neg_pos_{i}')
      gen.solver.add(z3.Implies(pos_i, a_i))
      pos_lits.append(pos_i)
    self._pos_lits: tuple[z3.BoolRef, ...] = tuple(pos_lits)

    pre_lits = []
    for i, pre_clauses in enumerate(gen.assertion_preconditions):
      pre_i = z3.Bool(f'__neg_pre_{i}')
      if pre_clauses:
        gen.solver.add(z3.Implies(pre_i, z3.And(*pre_clauses)))
      pre_lits.append(pre_i)
    self._pre_lits: tuple[z3.BoolRef, ...] = tuple(pre_lits)

    neg_lits = []
    for k, a_k in enumerate(gen.verifier_assertions):
      neg_k = z3.Bool(f'__neg_viol_{k}')
      gen.solver.add(z3.Implies(neg_k, z3.Not(a_k)))
      neg_lits.append(neg_k)
    self._neg_lits: tuple[z3.BoolRef, ...] = tuple(neg_lits)

  @property
  def num_assertions(self) -> int:
    """Returns the number of tracked verifier assertions on `self.gen`."""
    return len(self.gen.verifier_assertions)

  def _is_assertion_done(self, assertion_index: int) -> bool:
    """Returns True if `assertion_index` is infeasible, exhausted, or capped."""
    return (
        assertion_index in self._infeasible_assertions
        or assertion_index in self._exhausted_assertions
        or self._unknown_probe_counts[assertion_index] >= _MAX_UNKNOWN_PROBES
    )

  def _negative_assumptions(
      self, assertion_index: int
  ) -> tuple[z3.BoolRef, ...]:
    """Returns assumption literals for violating assertion `assertion_index`."""
    return (
        *self._pre_lits[: assertion_index + 1],
        *self._pos_lits[:assertion_index],
        self._neg_lits[assertion_index],
    )

  def _record_base_non_sat(
      self,
      assertion_index: int,
      status: z3.CheckSatResult,
      *,
      block_in_solver: bool = True,
  ) -> None:
    """Records a non-`sat` base-assumption check for `assertion_index`.

    Args:
      assertion_index: Zero-based index into `self.gen.verifier_assertions`.
      status: Non-`sat` solver result (`z3.unsat` or `z3.unknown`).
      block_in_solver: Whether previous samples for this assertion added Z3
        blocking clauses. Only marks an already-covered assertion as permanently
        exhausted when `block_in_solver` is True.
    """
    if status == z3.unsat:
      if assertion_index not in self._covered_assertions:
        self._infeasible_assertions.add(assertion_index)
      elif block_in_solver:
        self._exhausted_assertions.add(assertion_index)
      self._unknown_assertions.discard(assertion_index)
    elif status == z3.unknown:
      self._unknown_probe_counts[assertion_index] += 1
      if assertion_index not in self._covered_assertions:
        self._unknown_assertions.add(assertion_index)

  def sample_invalid_for_assertion(
      self,
      assertion_index: int,
      *,
      block_in_solver: bool = True,
      allow_duplicate: bool = False,
  ) -> InvalidSampleResult | None:
    """Synthesizes one invalid sample violating `assertion_index`, or `None`.

    Holds all verifier assertions prior to `assertion_index` true and negates
    assertion `assertion_index` (strict-prefix single-fault sampling).

    Args:
      assertion_index: Zero-based index into `self.gen.verifier_assertions` to
        violate.
      block_in_solver: When True, adds a guarded SMT blocking clause to
        `self.gen.solver` forbidding the exact same assignment from being
        returned again for this assertion. Set to False in long-running fuzz
        loops so assertions do not permanently exhaust once all distinct models
        have been visited.
      allow_duplicate: When True, returns the synthesized `InvalidSampleResult`
        even if an identical assignment was previously recorded for
        `assertion_index`.

    Returns:
      An `InvalidSampleResult` violating `assertion_index`, or `None` if the
      assertion is infeasible, exhausted, or timed out/unknown.

    Raises:
      IndexError: If `assertion_index` is outside `[0, self.num_assertions)`.
    """
    num_assertions = len(self.gen.verifier_assertions)
    if not 0 <= assertion_index < num_assertions:
      raise IndexError(
          f'assertion_index {assertion_index} out of range'
          f' [0, {num_assertions})'
      )
    if self._is_assertion_done(assertion_index):
      return None

    base_assumptions = self._negative_assumptions(assertion_index)
    upfront_model: z3.ModelRef | None = None
    if assertion_index not in self._feasible_assertions:
      z3_utils.set_rlimit(self.gen.solver, self.config.solver_rlimit)
      self.gen.solver.set('timeout', self.config.solver_timeout_ms)
      try:
        status = self.gen.solver.check(*base_assumptions)
      except z3.Z3Exception as exc:
        if not sampler_engine.is_z3_cancel_or_rlimit_exception(exc):
          raise
        status = z3.unknown
      if status != z3.sat:
        self._record_base_non_sat(
            assertion_index, status, block_in_solver=block_in_solver
        )
        return None
      upfront_model = self.gen.solver.model()
      self._feasible_assertions.add(assertion_index)
      self._unknown_assertions.discard(assertion_index)

    decisions = self._engine.propose_prefix()
    outcome = self._engine.complete_prefix(
        decisions, base_assumptions=base_assumptions
    )
    rec: sampler_engine.SampleResult | None = None
    if outcome.model is not None:
      self._unknown_probe_counts[assertion_index] = 0
      rec = self._engine.record_model(
          outcome.model,
          outcome.num_repairs,
          block_guard=self._neg_lits[assertion_index],
          block_in_solver=block_in_solver,
          dedup_scope=assertion_index,
          allow_duplicate=allow_duplicate,
      )
    if (
        rec is None
        and upfront_model is not None
        and assertion_index not in self._covered_assertions
    ):
      rec = self._engine.record_model(
          upfront_model,
          0,
          block_guard=self._neg_lits[assertion_index],
          block_in_solver=block_in_solver,
          dedup_scope=assertion_index,
          allow_duplicate=allow_duplicate,
      )
    if rec is not None:
      self._covered_assertions.add(assertion_index)
      self._unknown_assertions.discard(assertion_index)
    if outcome.model is None and outcome.base_status is not None:
      self._record_base_non_sat(
          assertion_index, outcome.base_status, block_in_solver=block_in_solver
      )
    if rec is None:
      return None
    hints = self.gen.verifier_assertion_hints
    hint = hints[assertion_index] if assertion_index < len(hints) else ''
    return InvalidSampleResult(
        op_name=rec.op_name,
        sample=rec.sample,
        flat_assignment=rec.flat_assignment,
        num_repairs=rec.num_repairs,
        target_assertion_index=assertion_index,
        target_assertion_hint=hint,
    )

  def sample_invalid_suite(
      self, num_samples: int
  ) -> InvalidSamplingSuiteResult:
    """Generates up to `num_samples` diverse invalid inputs for `self.gen`."""
    results: list[InvalidSampleResult] = []
    num_assertions = len(self.gen.verifier_assertions)
    max_att = sampler_engine.compute_attempt_budget(
        num_samples, self.config, min_attempts=num_assertions
    )
    num_attempted = 0
    cursor = 0
    while (
        len(results) < num_samples
        and num_attempted < max_att
        and any(not self._is_assertion_done(k) for k in range(num_assertions))
    ):
      k = cursor % num_assertions
      cursor += 1
      if self._is_assertion_done(k):
        continue
      num_attempted += 1
      if (res := self.sample_invalid_for_assertion(k)) is not None:
        results.append(res)
    report = sampler_engine.compute_suite_diversity_report(self.schema, results)
    return InvalidSamplingSuiteResult(
        op_name=self.schema.op_name,
        results=tuple(results),
        num_attempted=num_attempted,
        diversity_report=report,
        num_assertions_total=num_assertions,
        num_assertions_covered=len(self._covered_assertions),
        infeasible_assertions=tuple(sorted(self._infeasible_assertions)),
        unknown_assertions=tuple(sorted(self._unknown_assertions)),
    )


def load_and_sample_invalid_op(
    clover_ir_text: str,
    op_name: str,
    num_samples: int,
    *,
    config: sampler_engine.SamplerConfig = sampler_engine.SamplerConfig(),
    bounds: Mapping[str, int] | None = None,
) -> InvalidSamplingSuiteResult:
  """Parses `clover_ir_text` and samples `num_samples` invalid inputs."""
  with sampler_engine.open_generator_from_ir(
      clover_ir_text,
      op_name,
      config=config,
      bounds=bounds,
      assert_verifier=False,
  ) as gen:
    return sample_invalid_suite(gen, num_samples, config=config)


def sample_invalid_suite(
    gen: z3_emitter_lib.Z3InputGenerator,
    num_samples: int,
    *,
    config: sampler_engine.SamplerConfig = sampler_engine.SamplerConfig(),
) -> InvalidSamplingSuiteResult:
  """Synthesizes up to `num_samples` diverse invalid inputs for `gen`."""
  return NegativeSampler(gen, config=config).sample_invalid_suite(num_samples)
