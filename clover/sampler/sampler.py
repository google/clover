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

"""Coverage-guided two-tier unsat-core valid input sampler for Clover."""

from collections.abc import Mapping
import dataclasses
import json

from clover.sampler import sampler_engine
from clover.z3_emitter import z3_emitter_lib
import z3

CompletionOutcome = sampler_engine.CompletionOutcome
DEFAULT_GUARD_CHECK_RLIMIT = sampler_engine.DEFAULT_GUARD_CHECK_RLIMIT
DEFAULT_GUARD_CHECK_TIMEOUT_MS = sampler_engine.DEFAULT_GUARD_CHECK_TIMEOUT_MS
DEFAULT_MAX_ATTEMPTS_MULTIPLIER = sampler_engine.DEFAULT_MAX_ATTEMPTS_MULTIPLIER
DEFAULT_MAX_RELAX_STEPS = sampler_engine.DEFAULT_MAX_RELAX_STEPS
DEFAULT_SEED = sampler_engine.DEFAULT_SEED
DEFAULT_SOLVER_RLIMIT = sampler_engine.DEFAULT_SOLVER_RLIMIT
DEFAULT_SOLVER_TIMEOUT_MS = sampler_engine.DEFAULT_SOLVER_TIMEOUT_MS
SampleResult = sampler_engine.SampleResult
SamplerConfig = sampler_engine.SamplerConfig
SamplingSuiteBase = sampler_engine.SamplingSuiteBase


@dataclasses.dataclass(frozen=True)
class SamplingSuiteResult(SamplingSuiteBase):
  """Aggregated results and diversity metrics for a sampled input suite."""

  num_first_try_valid: int


class DiverseSampler:
  """Coverage-guided two-tier unsat-core valid sampler for Clover verifiers."""

  def __init__(
      self,
      gen: z3_emitter_lib.Z3InputGenerator,
      config: SamplerConfig = SamplerConfig(),
  ) -> None:
    """Initializes valid sampler and asserts domain axioms on `gen.solver`."""
    if not gen.assert_verifier:
      raise ValueError(
          'Z3InputGenerator must be initialized with assert_verifier=True for'
          ' positive sampling.'
      )
    self._engine = sampler_engine.SamplingEngine(
        gen, config=config, allow_pruning=True
    )
    self.gen = gen
    self.config = config
    self.schema = self._engine.schema

  def sample_suite(self, num_samples: int) -> SamplingSuiteResult:
    """Generates up to `num_samples` diverse valid inputs for `self.gen`."""
    results: list[SampleResult] = []
    max_att = sampler_engine.compute_attempt_budget(num_samples, self.config)
    num_attempted = 0
    while len(results) < num_samples and num_attempted < max_att:
      num_attempted += 1
      decisions = self._engine.propose_prefix()
      outcome = self._engine.complete_prefix(decisions)
      if outcome.model is None:
        if outcome.base_status == z3.unsat:
          break
        continue
      if (
          rec := self._engine.record_model(outcome.model, outcome.num_repairs)
      ) is not None:
        results.append(rec)
    first_try = sum(1 for r in results if r.num_repairs == 0)
    report = sampler_engine.compute_suite_diversity_report(self.schema, results)
    return SamplingSuiteResult(
        op_name=self.schema.op_name,
        results=tuple(results),
        num_attempted=num_attempted,
        diversity_report=report,
        num_first_try_valid=first_try,
    )


def load_and_sample_op(
    clover_ir_text: str,
    op_name: str,
    num_samples: int,
    *,
    config: SamplerConfig = SamplerConfig(),
    bounds: Mapping[str, int] | None = None,
) -> SamplingSuiteResult:
  """Parses `clover_ir_text` and samples `num_samples` inputs for `op_name`."""
  with sampler_engine.open_generator_from_ir(
      clover_ir_text,
      op_name,
      config=config,
      bounds=bounds,
      assert_verifier=True,
  ) as gen:
    return sample_op(gen, num_samples, config=config)


def resolve_max_dim(max_dim: int | None) -> int | None:
  """Maps CLI `--max_dim` (`<= 0` or `None` -> `None`) to config `max_dim`."""
  return None if max_dim is None or max_dim <= 0 else max_dim


def results_to_jsonl(suite: SamplingSuiteBase) -> str:
  """Serializes `suite.results` into newline-delimited JSON records."""
  return '\n'.join(
      json.dumps(dataclasses.asdict(r), sort_keys=True) for r in suite.results
  )


def sample_op(
    gen: z3_emitter_lib.Z3InputGenerator,
    num_samples: int,
    *,
    config: SamplerConfig = SamplerConfig(),
) -> SamplingSuiteResult:
  """Runs `DiverseSampler` on `gen` for `num_samples` samples."""
  return DiverseSampler(gen, config=config).sample_suite(num_samples)
