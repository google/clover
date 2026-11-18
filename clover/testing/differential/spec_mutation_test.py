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

"""Unit tests for `testing/differential/spec_mutation.py`."""

from unittest import mock

from absl.testing import absltest
from clover import clover_dialect
from clover.testing.differential import corpus_io
from clover.testing.differential import diff_config
from clover.testing.differential import diff_corpus_gen_main
from clover.testing.differential import spec_mutation
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
import z3


class SpecMutationTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True

  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_regenerate_spec_mutant_corpora_inline(self, mock_gen_records):
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
    mock_gen_records.side_effect = lambda m, ops, **kw: [
        {"skip": [s.format_flag() for s in sorted(kw["skip_assert_sites"])]}
    ]
    cfg = diff_config.parse_diff_config(
        {"ops": {"test.SitesOp": {"bounds": {"max_rank": 2}}}}
    )
    site_0 = corpus_io.AssertSiteId("test.SitesOp", 0)
    site_2 = corpus_io.AssertSiteId("test.SitesOp", 2)
    out = spec_mutation.regenerate_spec_mutant_corpora(
        module,
        [site_0, site_2],
        config=cfg,
        max_workers=1,
    )
    self.assertIsInstance(out, spec_mutation.SpecMutantCorpora)
    self.assertEqual(out.sites, frozenset({site_0, site_2}))
    self.assertEqual(
        out.for_site(site_0),
        ({"skip": ["test.SitesOp:0"]},),
    )
    self.assertEqual(
        out.for_site(site_2),
        ({"skip": ["test.SitesOp:2"]},),
    )
    self.assertEqual(
        out.for_site(corpus_io.AssertSiteId("test.SitesOp", 1)),
        (),
    )
    for call in mock_gen_records.call_args_list:
      self.assertIs(call.kwargs["config"], cfg)
      self.assertEmpty(call.kwargs.get("seed_corpus_paths", ()))
    self.assertEqual(
        spec_mutation.regenerate_spec_mutant_corpora(module, []),
        spec_mutation.SpecMutantCorpora(),
    )

  def test_regenerate_spec_mutant_corpora_process_pool(self):
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
    jobs = [
        corpus_io.AssertSiteId("test.SitesOp", 0),
        corpus_io.AssertSiteId("test.SitesOp", 1),
        corpus_io.AssertSiteId("test.SitesOp", 2),
    ]
    out = spec_mutation.regenerate_spec_mutant_corpora(
        module, jobs, samples_per_op=2, seed=42, max_workers=3
    )
    self.assertEqual(out.sites, frozenset(jobs))
    for job in jobs:
      recs = out.for_site(job)
      self.assertNotEmpty(recs)
      # Spec-mutant corpora have no fault records and no seeds.
      self.assertEqual({r["mode"] for r in recs}, {"valid"})
      self.assertLessEqual({r["source"] for r in recs}, {"sampler", "probe"})
      self.assertEqual({r["clover_op_name"] for r in recs}, {"test.SitesOp"})

  def test_classify_equivalent_mutant(self):
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
      gen = z3_emitter_lib.Z3InputGenerator(
          module, "test.SitesOp", default_bound=16, track_assertions=True
      )
      # Site 0 (rank <= 3) is implied by site 1 (rank <= 2): equivalent.
      self.assertEqual(
          spec_mutation.classify_equivalent_mutant(gen, 0),
          spec_mutation.EquivalenceClassification(kind="equivalent"),
      )
      # Site 1 (rank <= 2) is not implied by the others: distinguishable.
      self.assertEqual(
          spec_mutation.classify_equivalent_mutant(gen, 1),
          spec_mutation.EquivalenceClassification(kind="distinguishable"),
      )
      # Site 2 (rank >= 1) is independent: distinguishable.
      self.assertEqual(
          spec_mutation.classify_equivalent_mutant(gen, 2),
          spec_mutation.EquivalenceClassification(kind="distinguishable"),
      )
      # The solver is left without the probe's assertions.
      self.assertEqual(gen.solver.check(), z3.sat)

  def test_classify_equivalent_mutant_unknown(self):
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
      gen = z3_emitter_lib.Z3InputGenerator(
          module, "test.SitesOp", default_bound=16, track_assertions=True
      )
      eq = spec_mutation.classify_equivalent_mutant(gen, 0, rlimit=1)
      self.assertIsInstance(eq, spec_mutation.EquivalenceClassification)
      self.assertEqual(eq.kind, "unknown")
      self.assertNotEmpty(eq.reason)

  def test_classify_spec_mutation_result_uses_source(self):
    catch = {
        "case_id": "c",
        "mode": "valid",
        "divergence_kind": "",
        "clover_ok": True,
        "upstream_ok": False,
        "runtime_ok": True,
        "failed_check": "upstream_disagreement_on_valid",
    }
    for source, expected in (
        ("sampler", "probed"),
        ("probe", "probed"),
        ("seed", "seeded"),
    ):
      self.assertEqual(
          spec_mutation.classify_spec_mutation_result(
              "test.SitesOp", 0, [catch], {"c": source}
          ),
          expected,
          source,
      )
    # A probed catch wins over a seeded one.
    self.assertEqual(
        spec_mutation.classify_spec_mutation_result(
            "test.SitesOp",
            0,
            [catch, {**catch, "case_id": "d"}],
            {"c": "seed", "d": "probe"},
        ),
        "probed",
    )
    # Not a catch: upstream accepts.
    self.assertEqual(
        spec_mutation.classify_spec_mutation_result(
            "test.SitesOp", 0, [{**catch, "upstream_ok": True}], {}
        ),
        "",
    )

  def test_regenerate_spec_mutant_corpora_for_modules_batches_across_modules(
      self,
  ):
    other_ir = _SITES_IR.replace("SitesOp", "OtherOp")
    with self.ctx, ir.Location.unknown(self.ctx):
      mod1 = ir.Module.parse(_SITES_IR, self.ctx)
      mod2 = ir.Module.parse(other_ir, self.ctx)
    site_a = corpus_io.AssertSiteId("test.SitesOp", 0)
    site_b = corpus_io.AssertSiteId("test.OtherOp", 2)
    out = spec_mutation.regenerate_spec_mutant_corpora_for_modules(
        [
            spec_mutation.ModuleSpecMutationJobs(module=mod1, sites=(site_a,)),
            spec_mutation.ModuleSpecMutationJobs(module=mod2, sites=(site_b,)),
        ],
        samples_per_op=1,
        seed=42,
        max_workers=2,
    )
    self.assertIsInstance(out, spec_mutation.SpecMutantCorpora)
    self.assertEqual(out.sites, frozenset({site_a, site_b}))
    self.assertEqual(
        {r["clover_op_name"] for r in out.for_site(site_a)},
        {"test.SitesOp"},
    )
    self.assertEqual(
        {r["clover_op_name"] for r in out.for_site(site_b)},
        {"test.OtherOp"},
    )

  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_regenerate_spec_mutant_corpora_for_modules_single_job_isolate_ops(
      self, mock_gen_records
  ):
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
    site_0 = corpus_io.AssertSiteId("test.SitesOp", 0)
    mock_gen_records.return_value = [{"clover_op_name": "test.SitesOp"}]
    batch = [
        spec_mutation.ModuleSpecMutationJobs(module=module, sites=(site_0,))
    ]

    spec_mutation.regenerate_spec_mutant_corpora_for_modules(
        batch, samples_per_op=2, seed=42, max_workers=4
    )
    mock_gen_records.assert_called_once()
    self.assertTrue(mock_gen_records.call_args.kwargs["isolate_ops"])

    mock_gen_records.reset_mock()
    spec_mutation.regenerate_spec_mutant_corpora_for_modules(
        batch, samples_per_op=2, seed=42, max_workers=1
    )
    mock_gen_records.assert_called_once()
    self.assertFalse(mock_gen_records.call_args.kwargs["isolate_ops"])

    mock_gen_records.reset_mock()
    self.assertEqual(
        spec_mutation.regenerate_spec_mutant_corpora_for_modules(
            [], max_workers=4
        ),
        spec_mutation.SpecMutantCorpora(),
    )
    mock_gen_records.assert_not_called()


# Three sites on one tensor: rank <= 3, rank <= 2, rank >= 1.
_SITES_IR = """
module {
  "clover.declare_struct"() {
    sym_name = "tensor",
    members = [
      {name = "element_type", type = !clover.clover_type<TYPE_META>},
      {name = "shape", type = !clover.list<si64>}
    ]
  } : () -> ()
  "clover.declare_struct"() {
    sym_name = "test.SitesOp",
    cpp_namespace = "mlir::test",
    members = [
      {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ]
  } : () -> ()
  func.func @verify_test.SitesOp(%arg0: !clover.typeref<test.SitesOp>) attributes {clover_base_op = "test.SitesOp"} {
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.SitesOp>) -> !clover.typeref<tensor>
    %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
    %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
    %cond0 = "clover.compare"(%rank, %c3) {pred = 3 : i32} : (si64, si64) -> i1
    %msg0 = "clover.literal"() {value = "rank must be <= 3"} : () -> !clover.string
    "clover.assert_"(%cond0, %msg0) : (i1, !clover.string) -> ()
    %cond1 = "clover.compare"(%rank, %c2) {pred = 3 : i32} : (si64, si64) -> i1
    %msg1 = "clover.literal"() {value = "rank must be <= 2"} : () -> !clover.string
    "clover.assert_"(%cond1, %msg1) : (i1, !clover.string) -> ()
    %cond2 = "clover.compare"(%rank, %c1) {pred = 5 : i32} : (si64, si64) -> i1
    %msg2 = "clover.literal"() {value = "rank must be >= 1"} : () -> !clover.string
    "clover.assert_"(%cond2, %msg2) : (i1, !clover.string) -> ()
    func.return
  }
}
"""


if __name__ == "__main__":
  absltest.main()
