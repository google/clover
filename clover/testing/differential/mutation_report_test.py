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

"""Unit tests for `testing/differential/mutation_report.py`."""

import dataclasses

from absl.testing import absltest
from clover.testing.differential import mutation_report


class MutationReportTest(absltest.TestCase):

  def test_mutation_report_tables_and_dict(self):
    site_0 = mutation_report.MutantSite(
        op_name="test.OpA",
        site_index=0,
        loc_str="loc0",
        message_hint="hint0",
        divergence=None,
        div_kind="",
        is_upstream_enforced=True,
        is_clover_only=False,
        cpp_mutation_generic_caught=True,
        cpp_mutation_handwritten_caught=True,
        spec_mutation_generic_caught=True,
        spec_mutation_handwritten_caught=True,
        spec_mutation_catch_kind="probed",
    )
    site_1 = mutation_report.MutantSite(
        op_name="test.OpA",
        site_index=1,
        loc_str="loc1",
        message_hint="hint1",
        divergence="kernel-derived(upstream#123)",
        div_kind="kernel-derived",
        is_upstream_enforced=False,
        is_clover_only=True,
        cpp_mutation_generic_caught=False,
        cpp_mutation_handwritten_caught=True,
        spec_mutation_generic_caught=None,
        spec_mutation_handwritten_caught=True,
        spec_mutation_catch_kind="",
        surviving_explanation="Expected survival: Assertion is Clover-only",
    )
    op_res = mutation_report.OpMutationResult(
        op_name="test.OpA",
        total_sites=2,
        cpp_mutation_generic_caught=2,
        cpp_mutation_handwritten_caught=2,
        upstream_enforced_sites=1,
        clover_only_sites=1,
        spec_mutation_probed_caught=1,
        spec_mutation_seeded_caught=0,
        spec_mutation_generic_caught=1,
        spec_mutation_upstream_caught=1,
        spec_mutation_handwritten_caught=2,
        sites=[site_0, site_1],
    )
    op_0_res = mutation_report.OpMutationResult(
        op_name="test.ZeroOp",
        total_sites=0,
        cpp_mutation_generic_caught=0,
        cpp_mutation_handwritten_caught=0,
        upstream_enforced_sites=0,
        clover_only_sites=0,
        spec_mutation_probed_caught=0,
        spec_mutation_seeded_caught=0,
        spec_mutation_generic_caught=0,
        spec_mutation_upstream_caught=0,
        spec_mutation_handwritten_caught=0,
        sites=[],
    )
    report = mutation_report.MutationReport(
        op_results={"test.OpA": op_res, "test.ZeroOp": op_0_res},
        mode="both",
    )

    cpp_table = report.generate_cpp_mutation_table()
    self.assertIn("C++-Only Mutation", cpp_table)
    self.assertIn(
        "| `test.OpA` | 2 | 2 | 100.0% | 2 | 100.0% | ✅ |", cpp_table
    )
    self.assertIn("| `test.ZeroOp` | 0 | 0 | N/A | 0 | N/A | ✅ |", cpp_table)

    spec_table = report.generate_spec_mutation_table()
    self.assertIn("Spec Mutation vs. Upstream", spec_table)
    self.assertIn(
        "| `test.OpA` | 2 | 1 | 1 | 1 | 0 | 1/1 (100.0%) | ✅ |",
        spec_table,
    )
    self.assertIn(
        "| `test.ZeroOp` | 0 | 0 | 0 | 0 | 0 | 0/0 (N/A) | ✅ |",
        spec_table,
    )

    surv_md = report.generate_surviving_mutants_markdown()
    self.assertIn("Surviving-Mutant List & Per-Site Explanations", surv_md)
    self.assertIn("Expected survival: Assertion is Clover-only", surv_md)
    # Clover-only sites are reported as N/A in spec mutation, not as survivors.
    self.assertIn("| ❌ | N/A (Clover-only) |", surv_md)

    spec_only_site = dataclasses.replace(
        site_0,
        cpp_mutation_generic_caught=None,
        spec_mutation_generic_caught=False,
    )
    spec_only_report = mutation_report.MutationReport(
        op_results={
            "test.OpA": dataclasses.replace(op_res, sites=[spec_only_site])
        },
        mode="spec",
    )
    self.assertIn(
        "| N/A | ❌ |", spec_only_report.generate_surviving_mutants_markdown()
    )

    zero_report = mutation_report.MutationReport(
        op_results={"test.ZeroOp": op_0_res}, mode="both"
    )
    self.assertIn(
        "| **TOTAL** | **0** | **0** | **N/A** | **0** | **N/A** |",
        zero_report.generate_cpp_mutation_table(),
    )

    d = report.to_dict()
    self.assertEqual(d["mode"], "both")
    self.assertIn("test.OpA", d["operations"])
    self.assertEqual(d["operations"]["test.OpA"]["total_sites"], 2)

  def test_phase_table(self):
    report = mutation_report.MutationReport(
        op_results={},
        mode="spec",
        phase_seconds={"Control pass": 1.25, "Total": 3.0},
    )
    md = report.generate_full_markdown()
    self.assertIn("| Control pass | 1.2 |", md)
    self.assertIn("| Total | 3.0 |", md)
    self.assertEqual(
        report.to_dict()["phase_seconds"], {"Control pass": 1.25, "Total": 3.0}
    )


if __name__ == "__main__":
  absltest.main()
