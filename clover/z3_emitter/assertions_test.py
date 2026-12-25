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

"""Unit tests for assertion tracking and expressions."""

from absl.testing import absltest
from clover import clover_ops
from clover.z3_emitter import assertions
from mlir import ir
import z3


class AssertionsTest(absltest.TestCase):
  """Unit tests for AssertionSite, AssertionInstance, and message hints."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True
    self.enter_context(self.ctx)
    self.loc = ir.Location.unknown()
    self.enter_context(self.loc)
    self.module = ir.Module.create()
    self.enter_context(ir.InsertionPoint(self.module.body))
    self.str_type = ir.Type.parse("!clover.string")
    self.i64_type = ir.IntegerType.get_signless(64)

  def test_extract_message_hint_literal(self):
    """Verifies message hint extraction from clover.literal."""
    lit_op = clover_ops.literal(
        value=ir.StringAttr.get("expected positive size"),
        result=self.str_type,
    )
    hint = assertions.extract_message_hint(lit_op)
    self.assertEqual(hint, "expected positive size")

  def test_extract_message_hint_format(self):
    """Verifies message hint extraction from clover.format picks longest piece."""
    fmt_pieces = ir.ArrayAttr.get([
        ir.StringAttr.get(""),
        ir.StringAttr.get("expected non-negative value: "),
        ir.StringAttr.get(" got "),
    ])
    zero_op = clover_ops.literal(
        value=ir.IntegerAttr.get(self.i64_type, 0),
        result=self.i64_type,
    )
    fmt_op = clover_ops.format(
        fmt_pieces=fmt_pieces,
        args=[zero_op, zero_op],
        result=self.str_type,
    )
    hint = assertions.extract_message_hint(fmt_op)
    self.assertEqual(hint, "expected non-negative value:")

  def test_extract_message_hint_empty(self):
    """Verifies fallback when value is not a string op."""
    zero_op = clover_ops.literal(
        value=ir.IntegerAttr.get(self.i64_type, 0),
        result=self.i64_type,
    )
    hint = assertions.extract_message_hint(zero_op)
    self.assertEqual(hint, "")

  def test_new_assertion_site(self):
    """Verifies site fields come from the op, with and without a divergence."""
    cond = clover_ops.literal(
        value=ir.BoolAttr.get(True), result=ir.IntegerType.get_signless(1)
    )
    msg = clover_ops.literal(
        value=ir.StringAttr.get("rank must be 1"), result=self.str_type
    )
    plain_op = clover_ops.assert_(cond, msg)  # pylint: disable=g-deprecated-assert
    marked_op = clover_ops.assert_(cond, msg)  # pylint: disable=g-deprecated-assert
    marked_op.operation.attributes["clover_divergence"] = ir.StringAttr.get(
        "kernel-derived(FINDINGS_TFL #2)"
    )
    implicit_op = clover_ops.assert_(cond, msg)  # pylint: disable=g-deprecated-assert
    implicit_op.operation.attributes["clover_implicit_ods"] = ir.UnitAttr.get()

    plain = assertions.new_assertion_site(plain_op.operation, 3)
    self.assertEqual(plain.index, 3)
    self.assertTrue(plain.switch.eq(z3.Bool("assert_switch_3")))
    self.assertEqual(plain.message_hint, "rank must be 1")
    self.assertEqual(plain.loc_str, str(plain_op.operation.location))
    self.assertIsNone(plain.divergence)
    self.assertFalse(plain.is_implicit_ods)
    self.assertEmpty(plain.instances)

    marked = assertions.new_assertion_site(marked_op.operation, 4)
    self.assertEqual(marked.divergence, "kernel-derived(FINDINGS_TFL #2)")

    implicit = assertions.new_assertion_site(implicit_op.operation, 5)
    self.assertTrue(implicit.is_implicit_ods)

  def test_empty_instances(self):
    """Verifies hold_expr and violate_expr with empty instances."""
    site = assertions.AssertionSite(
        index=0,
        switch=z3.Bool("sw0"),
        loc_str="loc0",
        message_hint="hint0",
        divergence=None,
        instances=[],
    )
    self.assertEqual(site.hold_expr(), z3.BoolVal(True))
    self.assertEqual(site.violate_expr(), z3.BoolVal(False))
    self.assertEqual(site.guard_active_expr(), z3.BoolVal(False))

  def test_single_unguarded_instance(self):
    """Verifies hold_expr and violate_expr with single unguarded instance."""
    c0 = z3.Bool("c0")
    site = assertions.AssertionSite(
        index=0,
        switch=z3.Bool("sw0"),
        loc_str="loc0",
        message_hint="hint0",
        divergence=None,
        instances=[assertions.AssertionInstance(guard=None, condition=c0)],
    )
    solver = z3.Solver()
    solver.add(site.hold_expr())
    solver.add(site.violate_expr())
    self.assertEqual(solver.check(), z3.unsat)

    self.assertEqual(site.guard_active_expr(), z3.BoolVal(True))

  def test_guarded_instances_evaluation(self):
    """Verifies multi-instance evaluation under Z3 solver."""
    g0 = z3.Bool("g0")
    c0 = z3.Bool("c0")
    g1 = z3.Bool("g1")
    c1 = z3.Bool("c1")

    site = assertions.AssertionSite(
        index=0,
        switch=z3.Bool("sw0"),
        loc_str="loc0",
        message_hint="hint0",
        divergence="#1",
        instances=[
            assertions.AssertionInstance(guard=g0, condition=c0),
            assertions.AssertionInstance(guard=g1, condition=c1),
        ],
    )
    # hold_expr and violate_expr are mutually exclusive.
    solver = z3.Solver()
    solver.add(site.hold_expr())
    solver.add(site.violate_expr())
    self.assertEqual(solver.check(), z3.unsat)

    # When g0 is True and c0 is False, violate_expr is satisfied.
    s2 = z3.Solver()
    s2.add(site.violate_expr())
    s2.add(g0, z3.Not(c0))
    self.assertEqual(s2.check(), z3.sat)

    # When g0 is False, g1 is True and c1 is False, violate_expr is satisfied.
    s3 = z3.Solver()
    s3.add(site.violate_expr())
    s3.add(z3.Not(g0), g1, z3.Not(c1))
    self.assertEqual(s3.check(), z3.sat)

  def test_violate_first_expr_holds_earlier_loop_suffix_instances(self):
    """Violating loop iteration 1 of site 0 holds iteration 0 of site 1."""
    g0, g1 = z3.Bools("g0 g1")
    a0, a1 = z3.Bools("a0 a1")
    b0, b1 = z3.Bools("b0 b1")
    # Dynamic execution order: A(0) [t=0], B(0) [t=1], A(1) [t=2], B(1) [t=3].
    site_a = assertions.AssertionSite(
        index=0,
        switch=z3.Bool("sw_a"),
        loc_str="loc_a",
        message_hint="A",
        divergence=None,
        instances=[
            assertions.AssertionInstance(guard=g0, condition=a0, trace_index=0),
            assertions.AssertionInstance(guard=g1, condition=a1, trace_index=2),
        ],
    )
    site_b = assertions.AssertionSite(
        index=1,
        switch=z3.Bool("sw_b"),
        loc_str="loc_b",
        message_hint="B",
        divergence=None,
        instances=[
            assertions.AssertionInstance(guard=g0, condition=b0, trace_index=1),
            assertions.AssertionInstance(guard=g1, condition=b1, trace_index=3),
        ],
    )
    expr = assertions.violate_first_expr([site_a, site_b], 0)

    # Violating A(1) while B(0) fails must be unsat (runtime would hit B(0)).
    s_bad = z3.Solver()
    s_bad.add(expr, g0, a0, z3.Not(b0), g1, z3.Not(a1))
    self.assertEqual(s_bad.check(), z3.unsat)

    # Violating A(1) with A(0) and B(0) holding is sat even if B(1) fails.
    s_ok = z3.Solver()
    s_ok.add(expr, g0, a0, b0, g1, z3.Not(a1), z3.Not(b1))
    self.assertEqual(s_ok.check(), z3.sat)

  def test_violate_first_candidates_skips_untracked_trace_indices(self):
    """Untracked instances (`trace_index == -1`) do not add suffix holds."""
    a0, a1, b0 = z3.Bools("a0 a1 b0")
    # Both target and suffix instances default to trace_index == -1.
    site_a_untracked = assertions.AssertionSite(
        index=0,
        switch=z3.Bool("sw_au"),
        loc_str="loc_au",
        message_hint="A",
        divergence=None,
        instances=[
            assertions.AssertionInstance(guard=None, condition=a0),
            assertions.AssertionInstance(guard=None, condition=a1),
        ],
    )
    site_b_tracked = assertions.AssertionSite(
        index=1,
        switch=z3.Bool("sw_bt"),
        loc_str="loc_bt",
        message_hint="B",
        divergence=None,
        instances=[
            assertions.AssertionInstance(
                guard=None, condition=b0, trace_index=0
            )
        ],
    )
    candidates_u = list(
        assertions.iter_violate_first_candidates(
            [site_a_untracked, site_b_tracked], 0
        )
    )
    self.assertLen(candidates_u, 2)
    # Untracked A(1) holds A(0) but does not constrain tracked B(0).
    s1 = z3.Solver()
    s1.add(candidates_u[1], a0, z3.Not(a1), z3.Not(b0))
    self.assertEqual(s1.check(), z3.sat)

    # Tracked A(1) ignores an untracked suffix instance B(0) (trace_index=-1).
    site_a_tracked = assertions.AssertionSite(
        index=0,
        switch=z3.Bool("sw_at"),
        loc_str="loc_at",
        message_hint="A",
        divergence=None,
        instances=[
            assertions.AssertionInstance(
                guard=None, condition=a0, trace_index=0
            ),
            assertions.AssertionInstance(
                guard=None, condition=a1, trace_index=2
            ),
        ],
    )
    site_b_untracked = assertions.AssertionSite(
        index=1,
        switch=z3.Bool("sw_bu"),
        loc_str="loc_bu",
        message_hint="B",
        divergence=None,
        instances=[assertions.AssertionInstance(guard=None, condition=b0)],
    )
    candidates_t = list(
        assertions.iter_violate_first_candidates(
            [site_a_tracked, site_b_untracked], 0
        )
    )
    s2 = z3.Solver()
    s2.add(candidates_t[1], a0, z3.Not(a1), z3.Not(b0))
    self.assertEqual(s2.check(), z3.sat)

  def test_violate_first_three_sites_guards_prefix_and_bounds(self):
    """Covers 3+ sites, guard=False, reused prefix, lazy iter, and bounds."""
    gb, a0, a1, c0, c1, p0, p1 = z3.Bools("gb a0 a1 c0 c1 p0 p1")
    # Site 0 (P): t=0, 6; Site 1 (A): t=1, 4; Site 2 (B): t=2 (guard gb);
    # Site 3 (C): t=3, 5.
    site_p = assertions.AssertionSite(
        index=0,
        switch=z3.Bool("sw_p"),
        loc_str="loc_p",
        message_hint="P",
        divergence=None,
        instances=[
            assertions.AssertionInstance(
                guard=None, condition=p0, trace_index=0
            ),
            assertions.AssertionInstance(
                guard=None, condition=p1, trace_index=6
            ),
        ],
    )
    site_a = assertions.AssertionSite(
        index=1,
        switch=z3.Bool("sw_a"),
        loc_str="loc_a",
        message_hint="A",
        divergence=None,
        instances=[
            assertions.AssertionInstance(
                guard=None, condition=a0, trace_index=1
            ),
            assertions.AssertionInstance(
                guard=None, condition=a1, trace_index=4
            ),
        ],
    )
    site_b = assertions.AssertionSite(
        index=2,
        switch=z3.Bool("sw_b"),
        loc_str="loc_b",
        message_hint="B",
        divergence=None,
        instances=[
            assertions.AssertionInstance(
                guard=gb, condition=z3.BoolVal(False), trace_index=2
            ),
        ],
    )
    site_c = assertions.AssertionSite(
        index=3,
        switch=z3.Bool("sw_c"),
        loc_str="loc_c",
        message_hint="C",
        divergence=None,
        instances=[
            assertions.AssertionInstance(
                guard=None, condition=c0, trace_index=3
            ),
            assertions.AssertionInstance(
                guard=None, condition=c1, trace_index=5
            ),
        ],
    )
    sites = [site_p, site_a, site_b, site_c]
    expr_a = assertions.violate_first_expr(sites, 1)

    # Violating A(t=4) requires C(t=3) to hold (2 sites later -> kills mutant),
    # allows C(t=5) and later-executed prefix P(t=6) to fail, and allows B(t=2)
    # when gb=False, while forcing earlier prefix P(t=0) to hold.
    s_c0_fail = z3.Solver()
    s_c0_fail.add(expr_a, p0, a0, z3.Not(gb), z3.Not(c0), z3.Not(a1))
    self.assertEqual(s_c0_fail.check(), z3.unsat)

    s_p0_fail = z3.Solver()
    s_p0_fail.add(expr_a, z3.Not(p0), a0, z3.Not(gb), c0, z3.Not(a1))
    self.assertEqual(s_p0_fail.check(), z3.unsat)

    s_ok = z3.Solver()
    s_ok.add(
        expr_a,
        p0,
        z3.Not(p1),
        a0,
        z3.Not(gb),
        c0,
        z3.Not(c1),
        z3.Not(a1),
    )
    self.assertEqual(s_ok.check(), z3.sat)

    # Lazy iterator yields lazily and matches its full expansion.
    it = assertions.iter_violate_first_candidates(sites, 1)
    first_cand = next(it)
    all_cands = list(assertions.iter_violate_first_candidates(sites, 1))
    self.assertEqual(first_cand, all_cands[0])

    # Delta-Horner `violate_first_expr` is logically equivalent to the full Or
    # of candidates.
    s_equiv = z3.Solver()
    s_equiv.add(expr_a != z3.Or(*all_cands))
    self.assertEqual(s_equiv.check(), z3.unsat)

    # Out-of-range site_index raises IndexError.
    for bad_idx in (-1, len(sites)):
      with self.assertRaises(IndexError):
        list(assertions.iter_violate_first_candidates(sites, bad_idx))
      with self.assertRaises(IndexError):
        assertions.violate_first_expr(sites, bad_idx)
      with self.assertRaises(IndexError):
        assertions.guard_reachable_first_expr(sites, bad_idx)
      with self.assertRaises(IndexError):
        assertions.prefix_switches_for_site(sites, bad_idx)
      with self.assertRaises(IndexError):
        assertions.relaxable_switches_for_site(sites, bad_idx)

  def test_is_tracked_site_requires_all_instances_and_switch_helpers(self):
    """Mixed, empty, or untracked sites retain hard prefix switches."""
    c0, c1 = z3.Bools("c0 c1")
    def _site(idx, insts):
      return assertions.AssertionSite(
          index=idx,
          switch=z3.Bool(f"sw_{idx}"),
          loc_str=f"loc_{idx}",
          message_hint=f"s{idx}",
          divergence=None,
          instances=insts,
      )

    empty = _site(0, [])
    untracked = _site(1, [assertions.AssertionInstance(None, c0)])
    mixed = _site(
        2,
        [
            assertions.AssertionInstance(None, c0, trace_index=-1),
            assertions.AssertionInstance(None, c1, trace_index=2),
        ],
    )
    tracked = _site(
        3,
        [
            assertions.AssertionInstance(None, c0, trace_index=0),
            assertions.AssertionInstance(None, c1, trace_index=3),
        ],
    )
    self.assertFalse(assertions.is_tracked_site(empty))
    self.assertFalse(assertions.is_tracked_site(untracked))
    self.assertFalse(assertions.is_tracked_site(mixed))
    self.assertTrue(assertions.is_tracked_site(tracked))

    sites = [empty, untracked, mixed, tracked]
    self.assertEqual(
        assertions.prefix_switches_for_site(sites, 2),
        [empty.switch, untracked.switch],
    )
    self.assertEqual(assertions.prefix_switches_for_site(sites, 3), [])
    self.assertEqual(
        assertions.relaxable_switches_for_site(sites, 1, exclude_index=2),
        [tracked.switch],
    )
    self.assertEqual(
        assertions.relaxable_switches_for_site(sites, 3, exclude_index=1),
        [empty.switch, mixed.switch],
    )

  def test_violate_first_expr_is_linear_in_loop_instances(self):
    """Delta-Horner folding embeds each other-site hold atom once."""
    n = 6
    a_vars = [z3.Bool(f"a_{k}") for k in range(n)]
    b_vars = [z3.Bool(f"b_{k}") for k in range(n)]
    site_a = assertions.AssertionSite(
        index=0,
        switch=z3.Bool("sw_a"),
        loc_str="a",
        message_hint="A",
        divergence=None,
        instances=[
            assertions.AssertionInstance(None, a_vars[k], trace_index=2 * k)
            for k in range(n)
        ],
    )
    site_b = assertions.AssertionSite(
        index=1,
        switch=z3.Bool("sw_b"),
        loc_str="b",
        message_hint="B",
        divergence=None,
        instances=[
            assertions.AssertionInstance(None, b_vars[k], trace_index=2 * k + 1)
            for k in range(n)
        ],
    )
    expr = assertions.violate_first_expr([site_a, site_b], 0)
    sexpr = expr.sexpr()
    for k in range(n - 1):
      self.assertEqual(sexpr.count(f"b_{k}"), 1)
    self.assertEqual(sexpr.count(f"b_{n - 1}"), 0)

  def test_guard_reachable_first_expr_ignores_later_prefix_reuse(self):
    """Reachability enforces earlier helper call, not a later reused call."""
    a_ok, b_ok, g = z3.Bools("a_ok b_ok g")
    site_helper = assertions.AssertionSite(
        index=0,
        switch=z3.Bool("sw_h"),
        loc_str="h",
        message_hint="helper",
        divergence=None,
        instances=[
            assertions.AssertionInstance(None, a_ok, trace_index=0),
            assertions.AssertionInstance(None, b_ok, trace_index=2),
        ],
    )
    site_branch = assertions.AssertionSite(
        index=1,
        switch=z3.Bool("sw_br"),
        loc_str="br",
        message_hint="branch",
        divergence=None,
        instances=[
            assertions.AssertionInstance(g, z3.BoolVal(False), trace_index=1)
        ],
    )
    reach = assertions.guard_reachable_first_expr([site_helper, site_branch], 1)
    s_ok = z3.Solver()
    s_ok.add(reach, a_ok, g, z3.Not(b_ok))
    self.assertEqual(s_ok.check(), z3.sat)
    s_bad = z3.Solver()
    s_bad.add(reach, z3.Not(a_ok), g, b_ok)
    self.assertEqual(s_bad.check(), z3.unsat)

  def test_harvest_length_relations(self):
    """Verifies harvesting Length(s1) == Length(s2) + c relations."""
    s1 = z3.Const("s1", z3.SeqSort(z3.IntSort()))
    s2 = z3.Const("s2", z3.SeqSort(z3.IntSort()))
    cond = z3.And(
        z3.Length(s1) == z3.Length(s2) + 1,
        z3.Length(s1) > 0,
    )
    relations = assertions.harvest_length_relations(cond)
    self.assertLen(relations, 1)
    seq1, seq2, offset = relations[0]
    self.assertEqual(seq1, s1)
    self.assertEqual(seq2, s2)
    self.assertEqual(offset, 1)

  def test_try_match_format_literal_compare(self):
    """Verifies lowering clover.format != literal to integer comparison."""
    arg_val = z3.Int("mode")
    lit_op = clover_ops.literal(
        value=ir.StringAttr.get("nested 4"),
        result=self.str_type,
    )
    fmt_pieces = ir.ArrayAttr.get([
        ir.StringAttr.get("nested "),
        ir.StringAttr.get(""),
    ])
    zero_op = clover_ops.literal(
        value=ir.IntegerAttr.get(self.i64_type, 0),
        result=self.i64_type,
    )
    fmt_op = clover_ops.format(
        fmt_pieces=fmt_pieces,
        args=[zero_op],
        result=self.str_type,
    )
    i1_type = ir.IntegerType.get_signless(1)
    i32_type = ir.IntegerType.get_signless(32)
    cmp_op = clover_ops.compare(
        lhs=fmt_op,
        rhs=lit_op,
        pred=ir.IntegerAttr.get(i32_type, 1),  # NE
        result=i1_type,
    )
    value_map = {zero_op: arg_val}
    cmp_operation: ir.Operation = (
        cmp_op.owner.operation
        if isinstance(cmp_op.owner, ir.OpView)
        else cmp_op.owner
    )
    res = assertions.try_match_format_literal_compare(
        cmp_operation, 1, value_map
    )
    self.assertIsNotNone(res)
    # Check that res evaluates to False when mode == 4
    s = z3.Solver()
    s.add(res)
    s.add(arg_val == 4)
    self.assertEqual(s.check(), z3.unsat)


if __name__ == "__main__":
  absltest.main()
