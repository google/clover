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
