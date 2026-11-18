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

"""Result models and Markdown/JSON report rendering for Clover mutation testing."""

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class MutantSite:
  """An individual assertion site evaluated for mutation."""

  op_name: str
  site_index: int
  loc_str: str
  message_hint: str
  divergence: str | None
  div_kind: str
  is_upstream_enforced: bool
  is_clover_only: bool
  cpp_mutation_generic_caught: bool | None = None
  cpp_mutation_handwritten_caught: bool | None = None
  spec_mutation_generic_caught: bool | None = None
  spec_mutation_handwritten_caught: bool | None = None
  spec_mutation_catch_kind: str = ''
  # For surviving upstream-enforced spec mutants: 'equivalent',
  # 'distinguishable' or 'unknown'
  # (see `spec_mutation.classify_equivalent_mutant`).
  equivalence: str = ''
  surviving_explanation: str = ''


@dataclasses.dataclass
class OpMutationResult:
  """Mutation results aggregated for a single operation."""

  op_name: str
  total_sites: int
  cpp_mutation_generic_caught: int
  cpp_mutation_handwritten_caught: int
  upstream_enforced_sites: int
  clover_only_sites: int
  spec_mutation_probed_caught: int = 0
  spec_mutation_seeded_caught: int = 0
  spec_mutation_generic_caught: int = 0
  spec_mutation_handwritten_caught: int = 0
  spec_mutation_upstream_caught: int = 0
  sites: list[MutantSite] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class MutationReport:
  """Overall report across all evaluated operations."""

  op_results: dict[str, OpMutationResult]
  mode: str = 'both'
  # Wall time per runner phase, in seconds (see `mutation_runner.main`).
  phase_seconds: dict[str, float] = dataclasses.field(default_factory=dict)

  def generate_phase_table(self) -> str:
    """Generates the per-phase wall-time table."""
    lines = [
        '### Runner wall time per phase',
        '',
        '| Phase | Seconds |',
        '| :--- | ---: |',
    ]
    for phase, secs in self.phase_seconds.items():
      lines.append(f'| {phase} | {secs:.1f} |')
    return '\n'.join(lines)

  def generate_cpp_mutation_table(self) -> str:
    """Generates the C++-Only Mutation summary table."""
    lines = [
        '### C++-Only Mutation (CLOVER_SKIP_ASSERT on build-time corpus)',
        '',
        (
            '| Operation | Total Sites | Generic Caught | Generic Catch Rate |'
            ' Hand-Written Caught | Hand-Written Catch Rate | Status |'
        ),
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    tot_sites = 0
    tot_gen = 0
    tot_hw = 0
    for op_name, res in sorted(self.op_results.items()):
      tot_sites += res.total_sites
      tot_gen += res.cpp_mutation_generic_caught
      tot_hw += res.cpp_mutation_handwritten_caught
      gen_rate_str = (
          f'{(res.cpp_mutation_generic_caught / res.total_sites * 100.0):.1f}%'
          if res.total_sites > 0
          else 'N/A'
      )
      hw_rate_str = (
          f'{(res.cpp_mutation_handwritten_caught / res.total_sites * 100.0):.1f}%'
          if res.total_sites > 0
          else 'N/A'
      )
      status = (
          '✅'
          if res.cpp_mutation_generic_caught
          >= res.cpp_mutation_handwritten_caught
          else '⚠️'
      )
      lines.append(
          f'| `{op_name}` | {res.total_sites} |'
          f' {res.cpp_mutation_generic_caught} | {gen_rate_str} |'
          f' {res.cpp_mutation_handwritten_caught} | {hw_rate_str} | {status} |'
      )
    overall_gen_rate = (
        f'{(tot_gen / tot_sites * 100.0):.1f}%' if tot_sites > 0 else 'N/A'
    )
    overall_hw_rate = (
        f'{(tot_hw / tot_sites * 100.0):.1f}%' if tot_sites > 0 else 'N/A'
    )
    overall_status = '✅' if tot_gen >= tot_hw else '⚠️'
    lines.append(
        f'| **TOTAL** | **{tot_sites}** | **{tot_gen}** |'
        f' **{overall_gen_rate}** | **{tot_hw}** |'
        f' **{overall_hw_rate}** | {overall_status} |'
    )
    return '\n'.join(lines)

  def generate_spec_mutation_table(self) -> str:
    """Generates the Spec Mutation vs. Upstream summary table."""
    lines = [
        (
            '### Spec Mutation vs. Upstream (Regenerated corpus &'
            ' C++ per assert site)'
        ),
        '',
        (
            '| Operation | Total Sites | Upstream-Enforced | Clover-Only /'
            ' Unviolable | Upstream-Disagreement Caught (Probed) |'
            ' Upstream-Disagreement Caught (Seeded) | Total'
            ' Upstream-Disagreement Caught | Status |'
        ),
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    tot_sites = 0
    tot_up = 0
    tot_clover = 0
    tot_probed = 0
    tot_seeded = 0
    tot_up_caught = 0
    for op_name, res in sorted(self.op_results.items()):
      tot_sites += res.total_sites
      tot_up += res.upstream_enforced_sites
      tot_clover += res.clover_only_sites
      tot_probed += res.spec_mutation_probed_caught
      tot_seeded += res.spec_mutation_seeded_caught
      tot_caught = (
          res.spec_mutation_probed_caught + res.spec_mutation_seeded_caught
      )
      tot_up_caught += tot_caught

      if res.upstream_enforced_sites > 0:
        pct = (tot_caught / res.upstream_enforced_sites) * 100.0
        tot_str = f'{tot_caught}/{res.upstream_enforced_sites} ({pct:.1f}%)'
      else:
        tot_str = '0/0 (N/A)'
      status = '✅' if tot_caught == res.upstream_enforced_sites else '🔍'
      lines.append(
          f'| `{op_name}` | {res.total_sites} | {res.upstream_enforced_sites} |'
          f' {res.clover_only_sites} | {res.spec_mutation_probed_caught} |'
          f' {res.spec_mutation_seeded_caught} | {tot_str} | {status} |'
      )
    tot_caught_str = f'**{tot_up_caught}/{tot_up}**'
    if tot_up > 0:
      tot_caught_str += f' **({(tot_up_caught / tot_up * 100.0):.1f}%)**'
    else:
      tot_caught_str += ' **(N/A)**'
    overall_status = '✅' if tot_up_caught == tot_up else '🔍'
    lines.append(
        f'| **TOTAL** | **{tot_sites}** | **{tot_up}** | **{tot_clover}** |'
        f' **{tot_probed}** | **{tot_seeded}** | {tot_caught_str} |'
        f' {overall_status} |'
    )
    return '\n'.join(lines)

  def generate_surviving_mutants_markdown(self) -> str:
    """Generates the detailed Surviving-Mutant List."""
    lines = [
        '### Surviving-Mutant List & Per-Site Explanations',
        '',
    ]
    survivors = []
    for _, res in sorted(self.op_results.items()):
      for site in res.sites:
        # Tri-state: None means "not evaluated", which is not a survivor.
        if (
            site.spec_mutation_generic_caught is False  # pylint: disable=g-bool-id-comparison
            or site.cpp_mutation_generic_caught is False  # pylint: disable=g-bool-id-comparison
        ):
          survivors.append(site)

    if not survivors:
      lines.append('No surviving mutants across evaluated operations.')
      return '\n'.join(lines)

    lines.extend([
        (
            '| Operation | Site # | Hint | Classification | Upstream Enforced?'
            ' | C++ Mutation Caught | Spec Mutation Caught | Explanation |'
        ),
        '| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- |',
    ])
    for s in survivors:
      div_str = s.divergence if s.divergence else 'none'
      up_str = 'Yes' if s.is_upstream_enforced else 'No'
      if s.cpp_mutation_generic_caught is None:
        cpp_caught = 'N/A'
      else:
        cpp_caught = '✅' if s.cpp_mutation_generic_caught else '❌'
      if s.spec_mutation_generic_caught is None:
        spec_caught = 'N/A (Clover-only)' if s.is_clover_only else 'N/A'
      else:
        spec_caught = '✅' if s.spec_mutation_generic_caught else '❌'
      lines.append(
          f'| `{s.op_name}` | {s.site_index} | `{s.message_hint}` | `{div_str}`'
          f' | {up_str} | {cpp_caught} | {spec_caught} |'
          f' {s.surviving_explanation} |'
      )
    return '\n'.join(lines)

  def generate_full_markdown(self) -> str:
    """Returns the full Markdown report for the selected mode."""
    parts = []
    if self.mode in ('both', 'cpp'):
      parts.append(self.generate_cpp_mutation_table())
      parts.append('')
    if self.mode in ('both', 'spec'):
      parts.append(self.generate_spec_mutation_table())
      parts.append('')
      parts.append(self.generate_surviving_mutants_markdown())
      parts.append('')
    if self.phase_seconds:
      parts.append(self.generate_phase_table())
      parts.append('')
    return '\n'.join(parts)

  def to_dict(self) -> dict[str, Any]:
    return {
        'mode': self.mode,
        'phase_seconds': dict(self.phase_seconds),
        'operations': {
            op: {
                'total_sites': res.total_sites,
                'cpp_mutation_generic_caught': res.cpp_mutation_generic_caught,
                'cpp_mutation_handwritten_caught': (
                    res.cpp_mutation_handwritten_caught
                ),
                'upstream_enforced_sites': res.upstream_enforced_sites,
                'clover_only_sites': res.clover_only_sites,
                'spec_mutation_probed_caught': res.spec_mutation_probed_caught,
                'spec_mutation_seeded_caught': res.spec_mutation_seeded_caught,
                'spec_mutation_generic_caught': (
                    res.spec_mutation_generic_caught
                ),
                'spec_mutation_upstream_caught': (
                    res.spec_mutation_upstream_caught
                ),
                'spec_mutation_handwritten_caught': (
                    res.spec_mutation_handwritten_caught
                ),
                'sites': [dataclasses.asdict(s) for s in res.sites],
            }
            for op, res in self.op_results.items()
        },
    }
