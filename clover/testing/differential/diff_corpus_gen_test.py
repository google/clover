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

"""Unit tests for `testing/differential/diff_corpus_gen_main.py`."""

import gc
import json
import os
import re
from unittest import mock

from absl import app
from absl.testing import absltest
from absl.testing import flagsaver
from clover import clover_dialect
from clover.sampler import schema as schema_lib
from clover.testing.differential import boundary_probes
from clover.testing.differential import corpus_io
from clover.testing.differential import diff_config
from clover.testing.differential import diff_corpus_gen_main
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
import z3


class DiffCorpusGenTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True
    self.ctx.__enter__()
    self.loc = ir.Location.unknown(self.ctx)
    self.loc.__enter__()

  def tearDown(self):
    self.loc.__exit__(None, None, None)
    self.ctx.__exit__(None, None, None)
    super().tearDown()

  def test_generate_corpus_records(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.list<si64>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.RankOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.RankOp(%arg0: !clover.typeref<test.RankOp>) attributes {clover_base_op = "test.RankOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.RankOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
        %cond = "clover.compare"(%rank, %c3) {pred = 3 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "rank must be <= 3"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    records = diff_corpus_gen_main.generate_corpus_records(
        mod, ['test.RankOp'], samples_per_op=2, seed=42
    )
    modes = {r['mode'] for r in records}
    self.assertIn('valid', modes)
    self.assertIn('single_fault', modes)
    sf_records = [r for r in records if r['mode'] == 'single_fault']
    self.assertNotEmpty(sf_records)
    self.assertEqual(sf_records[0]['expected_substr'], 'rank must be <= 3')

  def test_stricter_than_upstream_implicit_ods_confinement_raises(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.ConfinedOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "axis", type = si64}
        ]
      } : () -> ()
      func.func @verify_test.ConfinedOp(%arg0: !clover.typeref<test.ConfinedOp>) attributes {clover_base_op = "test.ConfinedOp"} {
        %axis = "clover.get_instance_member"(%arg0) {member_name = "axis"} : (!clover.typeref<test.ConfinedOp>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %cond = "clover.compare"(%axis, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "attribute 'axis' failed to satisfy constraint: non-negative"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) {clover_divergence = "stricter-than-upstream(FINDINGS_TEST #1)", clover_implicit_ods} : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    with self.assertRaisesRegex(
        RuntimeError, 'duplicates implicit ODS confinement constraint'
    ):
      diff_corpus_gen_main.generate_corpus_records(
          mod, ['test.ConfinedOp'], samples_per_op=2, seed=42
      )

  def test_stricter_than_upstream_with_upstream_diagnostic_raises(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.list<si64>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.TypedGettersOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "ranked", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.TypedGettersOp(%arg0: !clover.typeref<test.TypedGettersOp>) attributes {clover_base_op = "test.TypedGettersOp"} {
        %ranked = "clover.get_instance_member"(%arg0) {member_name = "ranked"} : (!clover.typeref<test.TypedGettersOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%ranked) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %cond = "clover.compare"(%rank, %c1) {pred = 0 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "ranked must be 1D"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) {clover_divergence = "stricter-than-upstream(FINDINGS_TEST #1)"} : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    config = diff_config.parse_diff_config({
        'ops': {
            'test.TypedGettersOp': {
                'upstream_diagnostics': {
                    'ranked must be 1D': 'must be 1D tensor'
                }
            }
        }
    })
    with self.assertRaisesRegex(
        RuntimeError, 'duplicates an upstream constraint'
    ):
      diff_corpus_gen_main.generate_corpus_records(
          mod,
          ['test.TypedGettersOp'],
          samples_per_op=2,
          seed=42,
          config=config,
      )
    # Without the upstream_diagnostics entry, the generic code has no reason to
    # reject the marker.
    records = diff_corpus_gen_main.generate_corpus_records(
        mod, ['test.TypedGettersOp'], samples_per_op=2, seed=42
    )
    self.assertNotEmpty(records)

  def test_single_fault_requires_unsat_core_suffix_relaxation(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.list<si64>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.CoupledOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.CoupledOp(%arg0: !clover.typeref<test.CoupledOp>) attributes {clover_base_op = "test.CoupledOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.CoupledOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        // Site 0: rank >= 1 ("tensor must be ranked")
        %cond0 = "clover.compare"(%rank, %c1) {pred = 5 : i32} : (si64, si64) -> i1
        %msg0 = "clover.literal"() {value = "tensor must be ranked"} : () -> !clover.string
        "clover.assert_"(%cond0, %msg0) : (i1, !clover.string) -> ()
        %cond1 = "clover.compare"(%rank, %c1) {pred = 0 : i32} : (si64, si64) -> i1
        %msg1 = "clover.literal"() {value = "tensor must be 1D"} : () -> !clover.string
        "clover.assert_"(%cond1, %msg1) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.CoupledOp', default_bound=6, track_assertions=True
    )
    self.assertLen(gen.assertion_sites, 2)
    gen.solver.push()
    gen.solver.add(gen.assertion_sites[0].violate_expr())
    self.assertEqual(gen.solver.check(gen.assertion_sites[1].switch), z3.unsat)
    gen.solver.pop()

    records = diff_corpus_gen_main.generate_corpus_records(
        mod, ['test.CoupledOp'], samples_per_op=2, seed=42
    )
    sf_records = [
        r
        for r in records
        if r['mode'] == 'single_fault' and r['assert_index'] == 0
    ]
    self.assertNotEmpty(sf_records)
    self.assertEqual(sf_records[0]['expected_substr'], 'tensor must be ranked')

  def test_single_fault_fresh_solver_preserves_non_conflicting_suffix(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.list<si64>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.CoupledWithOutOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.CoupledWithOutOp(%arg0: !clover.typeref<test.CoupledWithOutOp>) attributes {clover_base_op = "test.CoupledWithOutOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.CoupledWithOutOp>) -> !clover.typeref<tensor>
        %x_shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %x_rank = "clover.call"(%x_shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %cond0 = "clover.compare"(%x_rank, %c1) {pred = 5 : i32} : (si64, si64) -> i1
        %msg0 = "clover.literal"() {value = "x must have rank >= 1"} : () -> !clover.string
        "clover.assert_"(%cond0, %msg0) : (i1, !clover.string) -> ()
        %cond1 = "clover.compare"(%x_rank, %c1) {pred = 0 : i32} : (si64, si64) -> i1
        %msg1 = "clover.literal"() {value = "x must be 1D"} : () -> !clover.string
        "clover.assert_"(%cond1, %msg1) : (i1, !clover.string) -> ()
        %out = "clover.get_instance_member"(%arg0) {member_name = "out"} : (!clover.typeref<test.CoupledWithOutOp>) -> !clover.typeref<tensor>
        %out_shape = "clover.get_instance_member"(%out) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %out_rank = "clover.call"(%out_shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %cond2 = "clover.compare"(%out_rank, %c2) {pred = 0 : i32} : (si64, si64) -> i1
        %msg2 = "clover.literal"() {value = "out must be 2D"} : () -> !clover.string
        "clover.assert_"(%cond2, %msg2) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.CoupledWithOutOp', default_bound=6, track_assertions=True
    )
    self.assertLen(gen.assertion_sites, 3)
    gen.solver.push()
    gen.solver.add(gen.assertion_sites[0].violate_expr())
    fresh = diff_corpus_gen_main._check_on_fresh_solver(
        gen,
        seed=42,
        active_suffix=[
            gen.assertion_sites[1].switch,
            gen.assertion_sites[2].switch,
        ],
    )
    gen.solver.pop()
    self.assertEqual(fresh.status, z3.sat)
    self.assertIsNotNone(fresh.model)
    self.assertTrue(
        z3.is_true(
            fresh.model.eval(
                gen.assertion_sites[2].hold_expr(), model_completion=True
            )
        )
    )

  @staticmethod
  def _loop_order_op_ir(
      x0_pred: int = 5, x0_msg: str = 'xs[0] must be >= 1'
  ) -> str:
    return f"""
    module {{
      "clover.declare_struct"() {{
        sym_name = "test.LoopOrderOp",
        cpp_namespace = "mlir::test",
        members = [
          {{name = "xs", is_attr = true, type = !clover.list<si64>}}
        ]
      }} : () -> ()
      func.func @verify_test.LoopOrderOp(%arg0: !clover.typeref<test.LoopOrderOp>) attributes {{clover_base_op = "test.LoopOrderOp"}} {{
        %xs = "clover.get_instance_member"(%arg0) {{member_name = "xs"}} : (!clover.typeref<test.LoopOrderOp>) -> !clover.list<si64>
        %len = "clover.call"(%xs) {{callee = @len}} : (!clover.list<si64>) -> si64
        %c0 = "clover.literal"() {{value = 0 : si64}} : () -> si64
        %c1 = "clover.literal"() {{value = 1 : si64}} : () -> si64
        %c2 = "clover.literal"() {{value = 2 : si64}} : () -> si64
        %len_ok = "clover.compare"(%len, %c2) {{pred = 0 : i32}} : (si64, si64) -> i1
        %m0 = "clover.literal"() {{value = "len must be 2"}} : () -> !clover.string
        "clover.assert_"(%len_ok, %m0) : (i1, !clover.string) -> ()
        %x0 = "clover.get_element"(%xs, %c0) : (!clover.list<si64>, si64) -> si64
        %x0_ok = "clover.compare"(%x0, %c1) {{pred = {x0_pred} : i32}} : (si64, si64) -> i1
        %m1 = "clover.literal"() {{value = "{x0_msg}"}} : () -> !clover.string
        "clover.assert_"(%x0_ok, %m1) : (i1, !clover.string) -> ()

        %lb = "clover.cast"(%c0) : (si64) -> i64
        %ub = "clover.cast"(%c2) : (si64) -> i64
        %step = "clover.cast"(%c1) : (si64) -> i64
        scf.for %iv = %lb to %ub step %step : i64 {{
          %idx = "clover.cast"(%iv) : (i64) -> si64
          %el = "clover.get_element"(%xs, %idx) : (!clover.list<si64>, si64) -> si64
          %ge1 = "clover.compare"(%el, %c1) {{pred = 5 : i32}} : (si64, si64) -> i1
          %m2 = "clover.literal"() {{value = "elem must be >= 1"}} : () -> !clover.string
          "clover.assert_"(%ge1, %m2) : (i1, !clover.string) -> ()
          %ge2 = "clover.compare"(%el, %c2) {{pred = 5 : i32}} : (si64, si64) -> i1
          %m3 = "clover.literal"() {{value = "elem must be >= 2"}} : () -> !clover.string
          "clover.assert_"(%ge2, %m3) : (i1, !clover.string) -> ()
        }}
        func.return
      }}
    }}
    """

  def test_single_fault_loop_holds_earlier_iteration_suffix_assert(self):
    # Violating loop assert A at k=1 must hold prefix and B at k=0 on its own.
    mod = ir.Module.parse(self._loop_order_op_ir(), self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.LoopOrderOp', default_bound=4, track_assertions=True
    )
    self.assertLen(gen.assertion_sites, 4)
    viol = diff_corpus_gen_main._satisfiable_violation(gen, 2)
    gen.solver.push()
    gen.solver.add(viol)
    gen.solver.add(z3.Not(gen.assertion_sites[3].instances[0].condition))
    self.assertEqual(gen.solver.check(), z3.unsat)
    gen.solver.pop()

    # And a valid single-fault assignment (xs[0] >= 2, xs[1] < 1) must be sat.
    gen.solver.push()
    gen.solver.add(viol)
    self.assertEqual(gen.solver.check(), z3.sat)
    gen.solver.pop()

  def test_dual_fault_loop_holds_earlier_iteration_suffix_assert(self):
    # Dual-fault on loop sites 2 and 3 violating site 2 at k=1 must hold site 3
    # at k=0 (`xs[0] >= 2`).
    mod = ir.Module.parse(self._loop_order_op_ir(), self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.LoopOrderOp', default_bound=4, track_assertions=True
    )
    schema = schema_lib.build_schema(gen, max_rank=2, max_seq_len=4)
    record = diff_corpus_gen_main._dual_fault_record(
        mod,
        'test.LoopOrderOp',
        gen,
        schema,
        diff_config.OpDiffConfig(),
        2,
        3,
        '',
    )
    self.assertIsNotNone(record)
    self.assertEqual(record['mode'], 'dual_fault')
    m = re.search(r'xs\s*=\s*(?:dense<)?\[([^\]\n]+)\]', record['mlir_module'])
    self.assertIsNotNone(m, record['mlir_module'])
    xs_vals = [
        int(part.split(':')[0].strip()) for part in m.group(1).split(',')
    ]
    self.assertLen(xs_vals, 2)
    self.assertGreaterEqual(xs_vals[0], 2)
    self.assertLess(xs_vals[1], 1)

    gen.solver.push()
    gen.solver.add(z3.Not(gen.assertion_sites[3].instances[0].condition))
    self.assertIsNone(
        diff_corpus_gen_main._dual_fault_record(
            mod,
            'test.LoopOrderOp',
            gen,
            schema,
            diff_config.OpDiffConfig(),
            2,
            3,
            '',
        )
    )
    gen.solver.pop()

  def test_check_sampler_unviolable_respects_earlier_loop_suffix_assert(self):
    # When xs[0] == 1, loop site 2 (el >= 1) can only fail at k=1, which
    # requires site 3 at k=0 (xs[0] >= 2) to hold — impossible.
    ir_text = self._loop_order_op_ir(x0_pred=0, x0_msg='xs[0] must be == 1')
    mod = ir.Module.parse(ir_text, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.LoopOrderOp', default_bound=4, track_assertions=True
    )
    diff_corpus_gen_main._check_sampler_unviolable(
        'test.LoopOrderOp', gen, 2, gen.assertion_sites[2]
    )

  def test_dynamic_bounds_scf_if_and_triangular_loop_order(self):
    """Handles dynamic `scf.for`, nested `scf.if`, and reused prefix helper."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.TriangularOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "flag", is_attr = true, type = i1},
          {name = "a", is_attr = true, type = si64},
          {name = "b", is_attr = true, type = si64},
          {name = "xs", is_attr = true, type = !clover.list<si64>}
        ]
      } : () -> ()
      func.func private @pos(%v: si64) -> i1 {
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %ok = "clover.compare"(%v, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        %m = "clover.literal"() {value = "pos > 0"} : () -> !clover.string
        "clover.assert_"(%ok, %m) : (i1, !clover.string) -> ()
        func.return %ok : i1
      }
      func.func @verify_test.TriangularOp(%arg0: !clover.typeref<test.TriangularOp>) attributes {clover_base_op = "test.TriangularOp"} {
        %flag = "clover.get_instance_member"(%arg0) {member_name = "flag"} : (!clover.typeref<test.TriangularOp>) -> i1
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.TriangularOp>) -> si64
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.TriangularOp>) -> si64
        %xs = "clover.get_instance_member"(%arg0) {member_name = "xs"} : (!clover.typeref<test.TriangularOp>) -> !clover.list<si64>
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %len = "clover.call"(%xs) {callee = @len} : (!clover.list<si64>) -> si64
        %len_ge1 = "clover.compare"(%len, %c1) {pred = 5 : i32} : (si64, si64) -> i1
        %ml = "clover.literal"() {value = "len >= 1"} : () -> !clover.string
        "clover.assert_"(%len_ge1, %ml) : (i1, !clover.string) -> ()
        %pa = "clover.call"(%a) {callee = @pos} : (si64) -> i1

        %lb = "clover.cast"(%c0) : (si64) -> i64
        %ub = "clover.cast"(%len) : (si64) -> i64
        %step = "clover.cast"(%c1) : (si64) -> i64
        scf.for %iv = %lb to %ub step %step : i64 {
          %idx = "clover.cast"(%iv) : (i64) -> si64
          %el = "clover.get_element"(%xs, %idx) : (!clover.list<si64>, si64) -> si64
          "scf.if"(%flag) ({
            %ge1 = "clover.compare"(%el, %c1) {pred = 5 : i32} : (si64, si64) -> i1
            %m2 = "clover.literal"() {value = "el >= 1"} : () -> !clover.string
            "clover.assert_"(%ge1, %m2) : (i1, !clover.string) -> ()
            "scf.yield"() : () -> ()
          }, {
            "scf.yield"() : () -> ()
          }) : (i1) -> ()
          %ge2 = "clover.compare"(%el, %c2) {pred = 5 : i32} : (si64, si64) -> i1
          %m3 = "clover.literal"() {value = "el >= 2"} : () -> !clover.string
          "clover.assert_"(%ge2, %m3) : (i1, !clover.string) -> ()
        }
        // Prefix helper site 1 reused after the loop (when `b` violates).
        %pb = "clover.call"(%b) {callee = @pos} : (si64) -> i1
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod,
        'test.TriangularOp',
        bounds={'len(xs)': 2},
        default_bound=4,
        track_assertions=True,
    )
    schema = schema_lib.build_schema(gen, max_rank=2, max_seq_len=2)
    # Force `b <= 0` so post-loop `@pos(b)` conflicts with a hard prefix switch,
    # and require `xs[0] >= 1` so site 2 fails at `k = 1` (after site 3 at
    # `k = 0`).
    gen.solver.add(gen.inputs[0].expr.members.b <= 0)
    gen.solver.add(gen.inputs[0].expr.members.xs[0] >= 1)
    batch = diff_corpus_gen_main._single_fault_records_for_site(
        module=mod,
        op_name='test.TriangularOp',
        gen=gen,
        schema=schema,
        i=2,
        site=gen.assertion_sites[2],
        div_kind='',
        upstream_expected='el >= 1',
        seed=0,
    )
    self.assertGreaterEqual(batch.num_primary, 1)
    mlir_mod = batch.records[0]['mlir_module']
    self.assertRegex(mlir_mod, r'flag\s*=\s*true\b')
    m = re.search(r'xs\s*=\s*(?:dense<)?\[([^\]\n]+)\]', mlir_mod)
    self.assertIsNotNone(m, mlir_mod)
    assert m is not None
    xs_vals = [
        int(part.split(':')[0].strip()) for part in m.group(1).split(',')
    ]
    self.assertLen(xs_vals, 2)
    self.assertGreaterEqual(xs_vals[0], 2)
    self.assertLess(xs_vals[1], 1)

  def test_satisfiable_violation_selects_first_sat_and_falls_back_to_or(self):
    """Covers single-instance selection and multi-instance Or fallback."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.TwoIterOp",
        members = [
          {name = "xs", is_attr = true, type = !clover.list<si64>}
        ]
      } : () -> ()
      func.func @verify_test.TwoIterOp(%arg0: !clover.typeref<test.TwoIterOp>) attributes {clover_base_op = "test.TwoIterOp"} {
        %xs = "clover.get_instance_member"(%arg0) {member_name = "xs"} : (!clover.typeref<test.TwoIterOp>) -> !clover.list<si64>
        %len = "clover.call"(%xs) {callee = @len} : (!clover.list<si64>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %len_ok = "clover.compare"(%len, %c2) {pred = 0 : i32} : (si64, si64) -> i1
        %m0 = "clover.literal"() {value = "len == 2"} : () -> !clover.string
        "clover.assert_"(%len_ok, %m0) : (i1, !clover.string) -> ()
        %lb = "clover.cast"(%c0) : (si64) -> i64
        %ub = "clover.cast"(%c2) : (si64) -> i64
        %step = "clover.cast"(%c1) : (si64) -> i64
        scf.for %iv = %lb to %ub step %step : i64 {
          %idx = "clover.cast"(%iv) : (i64) -> si64
          %el = "clover.get_element"(%xs, %idx) : (!clover.list<si64>, si64) -> si64
          %pos = "clover.compare"(%el, %c0) {pred = 4 : i32} : (si64, si64) -> i1
          %m1 = "clover.literal"() {value = "el > 0"} : () -> !clover.string
          "clover.assert_"(%pos, %m1) : (i1, !clover.string) -> ()
        }
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.TwoIterOp', default_bound=4, track_assertions=True
    )
    c0 = gen.assertion_sites[1].instances[0].condition
    c1 = gen.assertion_sites[1].instances[1].condition

    # When instance 0 is blocked, `_satisfiable_violation` picks instance 1
    # specifically (which forces `c0` to hold).
    gen.solver.push()
    gen.solver.add(c0)
    picked = diff_corpus_gen_main._satisfiable_violation(gen, 1)
    gen.solver.pop()
    self.assertEqual(gen.solver.check(picked, z3.Not(c0)), z3.unsat)
    self.assertEqual(gen.solver.check(picked, c0, z3.Not(c1)), z3.sat)

    # When both instances are blocked, `_satisfiable_violation` falls back to
    # the disjunction covering both candidates (neither is excluded).
    gen.solver.push()
    gen.solver.add(c0, c1)
    fallback = diff_corpus_gen_main._satisfiable_violation(gen, 1)
    gen.solver.pop()
    self.assertEqual(gen.solver.check(fallback, z3.Not(c0), c1), z3.sat)
    self.assertEqual(gen.solver.check(fallback, c0, z3.Not(c1)), z3.sat)

  def test_gc_state_at_op_start_independent_of_prior_allocations(self):
    # Forked workers inherit the parent's GC counters, so a collection can
    # fire at a layout-dependent point of the op, free Z3 ASTs held in cycles,
    # and change the AST ids and models Z3 produces. The GC
    # counters seen when the op builds its Z3 generator must not depend on
    # what was allocated before the op started.
    mod = ir.Module.parse(_RANK_OP_IR, self.ctx)

    class _StopError(Exception):
      pass

    counts = []

    def _record_gc_count(*unused_args, **unused_kwargs):
      counts.append(gc.get_count())
      raise _StopError()

    with mock.patch.object(
        diff_corpus_gen_main.z3_emitter_lib,
        'Z3InputGenerator',
        side_effect=_record_gc_count,
    ):
      for num_held in (0, 0, 13, 29, 41, 60, 83, 997):
        held = [[i] for i in range(num_held)]
        with self.assertRaises(_StopError):
          diff_corpus_gen_main.generate_corpus_records(mod, ['test.RankOp'])
        del held
    # The first call also fills lazy module-level caches; compare the rest.
    self.assertLen(set(counts[1:]), 1, counts)

  def test_upstream_diagnostics_set_upstream_expected_substr(self):
    mod = ir.Module.parse(_RANK_OP_IR, self.ctx)
    config = diff_config.parse_diff_config({
        'ops': {
            'test.RankOp': {
                'upstream_diagnostics': {
                    'rank must be <= 3': 'must be ranked tensor of rank'
                }
            }
        }
    })
    records = diff_corpus_gen_main.generate_corpus_records(
        mod, ['test.RankOp'], samples_per_op=2, seed=42, config=config
    )
    sf_records = [r for r in records if r['mode'] == 'single_fault']
    self.assertNotEmpty(sf_records)
    for r in sf_records:
      self.assertEqual(r['expected_substr'], 'rank must be <= 3')
      self.assertEqual(
          r['upstream_expected_substr'], 'must be ranked tensor of rank'
      )

    records = diff_corpus_gen_main.generate_corpus_records(
        mod, ['test.RankOp'], samples_per_op=2, seed=42
    )
    for r in records:
      if r['mode'] == 'single_fault':
        self.assertEqual(r['upstream_expected_substr'], 'rank must be <= 3')

  def test_records_have_source(self):
    mod = ir.Module.parse(_RANK_OP_IR, self.ctx)
    records = diff_corpus_gen_main.generate_corpus_records(
        mod, ['test.RankOp'], samples_per_op=2, seed=42
    )
    by_source = {}
    for r in records:
      by_source.setdefault(r['source'], set()).add(r['mode'])
    self.assertEqual(by_source['sampler'], {'valid'})
    self.assertEqual(by_source['probe'], {'valid'})
    self.assertEqual(by_source['fault'], {'single_fault'})

  def test_max_workers_caps_pool(self):
    mod = ir.Module.parse(_RANK_OP_IR, self.ctx)
    pool_kwargs = []
    seen_items = []

    class _InlinePool:

      def __init__(self, **kwargs):
        pool_kwargs.append(kwargs)

      def __enter__(self):
        return self

      def __exit__(self, *unused_args):
        return False

      def map(self, fn, items, chunksize=1):
        del fn, chunksize
        seen_items.extend(items)
        return [[{'op': item.op_name}] for item in items]

    ctx = mock.MagicMock()
    ctx.Pool.side_effect = _InlinePool
    with mock.patch.object(
        diff_corpus_gen_main.multiprocessing, 'get_context', return_value=ctx
    ):
      records = diff_corpus_gen_main.generate_corpus_records(
          mod, ['test.RankOp', 'test.RankOp'], max_workers=1
      )
      diff_corpus_gen_main.generate_corpus_records(
          mod, ['test.RankOp', 'test.RankOp'], max_workers=64
      )
    self.assertEqual(records, [{'op': 'test.RankOp'}, {'op': 'test.RankOp'}])
    for item in seen_items:
      self.assertIsInstance(item, diff_corpus_gen_main.OpWorkerRequest)
    self.assertEqual([k['processes'] for k in pool_kwargs], [1, 2])
    self.assertEqual({k['maxtasksperchild'] for k in pool_kwargs}, {1})

  def test_isolate_ops_forks_single_op_and_skips_empty_shards(self):
    mod = ir.Module.parse(_RANK_OP_IR, self.ctx)
    mapped_ops = []

    class _InlinePool:

      def __init__(self, **unused_kwargs):
        pass

      def __enter__(self):
        return self

      def __exit__(self, *unused_args):
        return False

      def map(self, fn, items, chunksize=1):
        del fn, chunksize
        mapped_ops.append([item.op_name for item in items])
        return [[{'op': item.op_name}] for item in items]

    ctx = mock.MagicMock()
    ctx.Pool.side_effect = _InlinePool
    with mock.patch.object(
        diff_corpus_gen_main.multiprocessing, 'get_context', return_value=ctx
    ):
      single = diff_corpus_gen_main.generate_corpus_records(
          mod, ['test.RankOp'], isolate_ops=True
      )
      empty = diff_corpus_gen_main.generate_corpus_records(
          mod, [], isolate_ops=True
      )
    self.assertEqual(single, [{'op': 'test.RankOp'}])
    self.assertEqual(empty, [])
    # Only the single-op call forks; an empty shard starts no pool.
    self.assertEqual(mapped_ops, [['test.RankOp']])

  def test_sequence_boundary_probes_emit_records(self):
    mod = ir.Module.parse(_CONST_SHAPE_OP_IR, self.ctx)
    config = diff_config.parse_diff_config({
        'ops': {
            'test.ConstShapeOp': {'bounds': {'max_int_attr': 8, 'max_rank': 2}}
        }
    })
    records = diff_corpus_gen_main.generate_corpus_records(
        mod, ['test.ConstShapeOp'], samples_per_op=2, seed=42, config=config
    )
    probe_ids = [r['case_id'] for r in records if r['source'] == 'probe']
    # Tensor-shape sequences (`x.shape`) and constant-int sequences
    # (`constant_ints_0`) both get length, element and two-(-1) probes within
    # the probe budget. Which probe of a family survives deduplication depends
    # on the model, so check per sequence rather than per value.
    for fragments in (
        ('x.shape_elem_', 'x.shape_len_'),
        ('constant_ints_0_two_m1',),
        ('constant_ints_0_elem_',),
        ('constant_ints_0_len_',),
    ):
      self.assertTrue(
          any(any(f in cid for f in fragments) for cid in probe_ids),
          (fragments, probe_ids),
      )

  def test_probe_budget_caps_records_and_keeps_every_family(self):
    mod = ir.Module.parse(_CONST_SHAPE_OP_IR, self.ctx)
    config = diff_config.parse_diff_config({
        'ops': {
            'test.ConstShapeOp': {'bounds': {'max_int_attr': 8, 'max_rank': 2}}
        }
    })
    unbudgeted = diff_corpus_gen_main.generate_corpus_records(
        mod, ['test.ConstShapeOp'], samples_per_op=2, seed=42, config=config
    )
    num_probes = len([r for r in unbudgeted if r['source'] == 'probe'])
    self.assertLessEqual(num_probes, boundary_probes.PROBE_BUDGET)
    budget = 4
    records = diff_corpus_gen_main.generate_corpus_records(
        mod,
        ['test.ConstShapeOp'],
        probe_budget=budget,
        samples_per_op=2,
        seed=42,
        config=config,
    )
    probe_ids = [r['case_id'] for r in records if r['source'] == 'probe']
    self.assertLen(probe_ids, budget)
    self.assertLess(budget, num_probes)

    from_text = diff_corpus_gen_main.generate_records_for_op_from_text(
        str(mod),
        'test.ConstShapeOp',
        probe_budget=budget,
        samples_per_op=2,
        seed=42,
        op_config=config.for_op('test.ConstShapeOp'),
    )
    self.assertLen([r for r in from_text if r['source'] == 'probe'], budget)

  def test_bounds_from_config(self):
    mod = ir.Module.parse(_RANK_OP_IR, self.ctx)
    # With rank capped at 3, the 'rank must be <= 3' single fault (rank 4+)
    # cannot be generated.
    with self.assertRaisesRegex(RuntimeError, 'Failed to generate'):
      diff_corpus_gen_main.generate_corpus_records(
          mod,
          ['test.RankOp'],
          samples_per_op=2,
          seed=42,
          config=diff_config.parse_diff_config(
              {'ops': {'test.RankOp': {'bounds': {'max_rank': 3}}}}
          ),
      )
    records = diff_corpus_gen_main.generate_corpus_records(
        mod,
        ['test.RankOp'],
        samples_per_op=2,
        seed=42,
        config=diff_config.parse_diff_config(
            {'ops': {'test.RankOp': {'bounds': {'max_rank': 4}}}}
        ),
    )
    self.assertNotEmpty([r for r in records if r['mode'] == 'single_fault'])

  def test_bounds_from_config_forwards_to_sampler(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.list<si64>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.LargeRankOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.LargeRankOp(%arg0: !clover.typeref<test.LargeRankOp>) attributes {clover_base_op = "test.LargeRankOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.LargeRankOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c8 = "clover.literal"() {value = 8 : si64} : () -> si64
        %cond = "clover.compare"(%rank, %c8) {pred = 0 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "rank must be 8"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    config = diff_config.parse_diff_config({
        'ops': {
            'test.LargeRankOp': {
                'bounds': {'max_int_attr': 2, 'max_rank': 8},
            }
        }
    })
    records = diff_corpus_gen_main.generate_corpus_records(
        mod, ['test.LargeRankOp'], samples_per_op=2, seed=42, config=config
    )
    sampler_records = [r for r in records if r['source'] == 'sampler']
    self.assertNotEmpty(sampler_records)

  def test_op_worker_request_defaults_and_custom_probe_budget(self):
    mod = ir.Module.parse(_CONST_SHAPE_OP_IR, self.ctx)
    config = diff_config.parse_diff_config({
        'ops': {
            'test.ConstShapeOp': {'bounds': {'max_int_attr': 8, 'max_rank': 2}}
        }
    })
    default_req = diff_corpus_gen_main.OpWorkerRequest(
        module_str=str(mod),
        op_name='test.ConstShapeOp',
        op_config=config.for_op('test.ConstShapeOp'),
        samples_per_op=1,
        seed=42,
    )
    self.assertEqual(default_req.probe_budget, boundary_probes.PROBE_BUDGET)
    default_records = diff_corpus_gen_main._worker_fn(default_req)
    default_probes = [r for r in default_records if r['source'] == 'probe']
    self.assertGreater(len(default_probes), 2)

    capped_req = diff_corpus_gen_main.OpWorkerRequest(
        module_str=str(mod),
        op_name='test.ConstShapeOp',
        op_config=config.for_op('test.ConstShapeOp'),
        probe_budget=2,
        samples_per_op=1,
        seed=42,
    )
    capped_records = diff_corpus_gen_main._worker_fn(capped_req)
    self.assertLen([r for r in capped_records if r['source'] == 'probe'], 2)

  def test_skip_assert_sites_scoped_per_op(self):
    mod = ir.Module.parse(_RANK_OP_IR, self.ctx)
    # Skipping an assert on a different op must not suppress fault records on
    # `test.RankOp`.
    unaffected = diff_corpus_gen_main.generate_corpus_records(
        mod,
        ['test.RankOp'],
        samples_per_op=1,
        seed=42,
        skip_assert_sites={corpus_io.AssertSiteId('test.OtherOp', 0)},
    )
    self.assertNotEmpty([r for r in unaffected if r['mode'] == 'single_fault'])

    # Skipping an assert on `test.RankOp` (full or short name) suppresses fault
    # records for `test.RankOp`.
    skipped = diff_corpus_gen_main.generate_corpus_records(
        mod,
        ['test.RankOp'],
        samples_per_op=1,
        seed=42,
        skip_assert_sites={corpus_io.AssertSiteId('RankOp', 0)},
    )
    self.assertEmpty([r for r in skipped if r['mode'] != 'valid'])

  def test_optional_probes_not_duplicated_by_bool_probes(self):
    mod = ir.Module.parse(_CONST_SHAPE_OP_IR, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.ConstShapeOp', default_bound=6, track_assertions=True
    )
    schema = schema_lib.build_schema(gen, max_rank=2, max_seq_len=6)
    bool_labels = [label for _, label in boundary_probes.bool_probes(schema)]
    opt_labels = [label for _, label in boundary_probes.optional_probes(schema)]
    self.assertTrue(
        any('constant_ints_0.is_some_' in label for label in opt_labels),
        opt_labels,
    )
    self.assertFalse(
        any('.is_some_' in label for label in bool_labels),
        bool_labels,
    )
    self.assertFalse(
        any(label.startswith('const_opt_') for label in opt_labels),
        opt_labels,
    )

  def test_valid_records_pops_sampler_scope_before_probes(self):
    mod = ir.Module.parse(_RANK_OP_IR, self.ctx)
    cfg = diff_corpus_gen_main._sampler_config(42, diff_config.OpDiffConfig())
    self.assertEqual(cfg.guard_check_timeout_ms, 0)

    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.RankOp', default_bound=6, track_assertions=True
    )
    sampler_inst = diff_corpus_gen_main.sampler.DiverseSampler(gen, cfg)
    base_num_assertions = len(gen.solver.assertions())

    observed_num_assertions: list[int] = []
    orig_probes = boundary_probes.sample_boundary_valid_cases

    def spy_probes(**kwargs):
      observed_num_assertions.append(len(kwargs['gen'].solver.assertions()))
      return orig_probes(**kwargs)

    with mock.patch.object(
        boundary_probes, 'sample_boundary_valid_cases', side_effect=spy_probes
    ):
      diff_corpus_gen_main._valid_records(
          mod, 'test.RankOp', gen, sampler_inst, samples_per_op=3
      )

    # Only `all_switches` (1 assert site) should be active on `gen.solver` when
    # boundary probes start; `DiverseSampler`'s blocking clauses were popped.
    self.assertEqual(
        observed_num_assertions,
        [base_num_assertions + len(gen.assertion_sites)],
    )
    self.assertLen(gen.solver.assertions(), base_num_assertions)

  def test_generate_corpus_records_reuses_base_corpus_for_unmutated_ops(self):
    two_op_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.list<si64>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OpA",
        cpp_namespace = "mlir::test",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OpB",
        cpp_namespace = "mlir::test",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.OpA(%arg0: !clover.typeref<test.OpA>) attributes {clover_base_op = "test.OpA"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.OpA>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %cond = "clover.compare"(%rank, %c2) {pred = 3 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "a rank <= 2"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
        func.return
      }
      func.func @verify_test.OpB(%arg0: !clover.typeref<test.OpB>) attributes {clover_base_op = "test.OpB"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.OpB>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
        %cond = "clover.compare"(%rank, %c3) {pred = 3 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "b rank <= 3"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(two_op_ir, self.ctx)
    seed_file = self.create_tempfile(
        content=json.dumps({
            'case_id': 'seed_b',
            'clover_op_name': 'test.OpB',
            'mode': 'valid',
        })
        + '\n'
    )
    base_corpus = corpus_io.CorpusByOp.from_records_map({
        'test.OpA': [
            {
                'case_id': 'cached_a_0',
                'clover_op_name': 'test.OpA',
                'mode': 'valid',
                'source': 'sampler',
            },
        ],
        'test.OpB': [
            {
                'case_id': 'cached_b_0',
                'clover_op_name': 'test.OpB',
                'mode': 'valid',
                'source': 'sampler',
            },
            {
                'case_id': 'seed_b',
                'clover_op_name': 'test.OpB',
                'is_seed': True,
                'mode': 'valid',
                'source': 'seed',
            },
        ],
    })

    # Case 1: No assert skipped -> all cached ops reused in `selected_ops`
    # order, seeds appended once without duplication, Z3 never invoked.
    with mock.patch.object(
        diff_corpus_gen_main, '_generate_records_for_op'
    ) as mock_gen_op:
      reused = diff_corpus_gen_main.generate_corpus_records(
          mod,
          ['test.OpB', 'test.OpA'],
          base_corpus=base_corpus,
          seed_corpus_paths=[seed_file.full_path],
      )
      mock_gen_op.assert_not_called()
    self.assertEqual(
        [r['case_id'] for r in reused],
        ['cached_b_0', 'cached_a_0', 'seed_b'],
    )

    # Case 2: Short-name skip on OpA -> OpB reused from cache first, only OpA
    # regenerated (with spec-mutation valid-only records), then seed appended.
    orig_gen_op = diff_corpus_gen_main._generate_records_for_op
    with mock.patch.object(
        diff_corpus_gen_main,
        '_generate_records_for_op',
        wraps=orig_gen_op,
    ) as spy_gen_op:
      partial = diff_corpus_gen_main.generate_corpus_records(
          mod,
          ['test.OpB', 'test.OpA'],
          base_corpus=base_corpus,
          probe_budget=2,
          samples_per_op=1,
          seed_corpus_paths=[seed_file.full_path],
          skip_assert_sites={corpus_io.AssertSiteId('OpA', 0)},
      )
    self.assertEqual(
        [c.kwargs['op_name'] for c in spy_gen_op.call_args_list],
        ['test.OpA'],
    )
    self.assertEqual(partial[0]['case_id'], 'cached_b_0')
    self.assertEqual(partial[-1]['case_id'], 'seed_b')
    regen_a = partial[1:-1]
    self.assertNotEmpty(regen_a)
    self.assertEqual({r['clover_op_name'] for r in regen_a}, {'test.OpA'})
    self.assertEqual({r['mode'] for r in regen_a}, {'valid'})

    # Case 3: Unmutated op absent from `base_corpus` is generated while
    # cached unmutated op is reused.
    with mock.patch.object(
        diff_corpus_gen_main,
        '_generate_records_for_op',
        wraps=orig_gen_op,
    ) as spy_missing:
      partial_missing = diff_corpus_gen_main.generate_corpus_records(
          mod,
          ['test.OpA', 'test.OpB'],
          base_corpus=corpus_io.CorpusByOp.from_records_map(
              {'test.OpA': base_corpus.for_op('test.OpA')}
          ),
          probe_budget=1,
          samples_per_op=1,
      )
    self.assertEqual(
        [c.kwargs['op_name'] for c in spy_missing.call_args_list],
        ['test.OpB'],
    )
    self.assertEqual(partial_missing[0]['case_id'], 'cached_a_0')
    self.assertTrue(
        any(r['clover_op_name'] == 'test.OpB' for r in partial_missing[1:])
    )

  def test_main_codegen_only_without_output_corpus_skips_z3_sampling(self):
    tmp = self.create_tempdir().full_path
    ir_file = os.path.join(tmp, 'rank_op.clover.mlir')
    dispatch_inc = os.path.join(tmp, 'rank_dispatch.inc')
    main_cc = os.path.join(tmp, 'rank_main.cc')
    with open(ir_file, 'w', encoding='utf-8') as f:
      f.write(_RANK_OP_IR)

    with flagsaver.flagsaver(
        clover_ir=ir_file,
        output_corpus=None,
        output_dispatch_inc=None,
        output_main_cc=None,
    ):
      with self.assertRaisesRegex(app.UsageError, '--output_corpus'):
        diff_corpus_gen_main.main(['diff_corpus_gen_main'])

    with mock.patch.object(
        diff_corpus_gen_main, 'generate_corpus_records'
    ) as mock_gen:
      with flagsaver.flagsaver(
          clover_ir=ir_file,
          dialect_class='::mlir::test::TestDialect',
          harness_header='custom/pkg/diff_harness.h',
          op_header='pkg/test_ops.h',
          verifier_header='pkg/test_verifiers.h',
          output_corpus=None,
          output_dispatch_inc=dispatch_inc,
          output_main_cc=main_cc,
      ):
        diff_corpus_gen_main.main(['diff_corpus_gen_main'])
      mock_gen.assert_not_called()

    with open(dispatch_inc, 'r', encoding='utf-8') as f:
      inc_text = f.read()
    self.assertIn('#include "custom/pkg/diff_harness.h"', inc_text)
    self.assertIn('RegisterDialectOps', inc_text)
    with open(main_cc, 'r', encoding='utf-8') as f:
      main_text = f.read()
    self.assertIn('#include "pkg/test_ops.h"', main_text)
    self.assertIn('#include "pkg/test_verifiers.h"', main_text)
    self.assertIn('#include "custom/pkg/diff_harness.h"', main_text)
    self.assertIn('RunDiffHarness', main_text)


_RANK_OP_IR = """
module {
  "clover.declare_struct"() {
    sym_name = "tensor",
    members = [
      {name = "element_type", type = !clover.clover_type<TYPE_META>},
      {name = "shape", type = !clover.list<si64>}
    ]
  } : () -> ()
  "clover.declare_struct"() {
    sym_name = "test.RankOp",
    cpp_namespace = "mlir::test",
    members = [
      {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
      {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
    ]
  } : () -> ()
  func.func @verify_test.RankOp(%arg0: !clover.typeref<test.RankOp>) attributes {clover_base_op = "test.RankOp"} {
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.RankOp>) -> !clover.typeref<tensor>
    %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
    %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
    %cond = "clover.compare"(%rank, %c3) {pred = 3 : i32} : (si64, si64) -> i1
    %msg = "clover.literal"() {value = "rank must be <= 3"} : () -> !clover.string
    "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""


_CONST_SHAPE_OP_IR = """
module {
  "clover.declare_struct"() {
    sym_name = "tensor",
    members = [
      {name = "element_type", type = !clover.clover_type<TYPE_META>},
      {name = "shape", type = !clover.list<si64>}
    ]
  } : () -> ()
  "clover.declare_struct"() {
    sym_name = "test.ConstShapeOp",
    cpp_namespace = "mlir::test",
    members = [
      {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
      {name = "shape", ods_operand_index = 1 : i64, type = !clover.typeref<tensor>}
    ]
  } : () -> ()
  func.func @verify_test.ConstShapeOp(%arg0: !clover.typeref<test.ConstShapeOp>) attributes {clover_base_op = "test.ConstShapeOp"} {
    %s = "clover.get_instance_member"(%arg0) {member_name = "shape"} : (!clover.typeref<test.ConstShapeOp>) -> !clover.typeref<tensor>
    %vals = "clover.call"(%s) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.ConstShapeOp>) -> !clover.typeref<tensor>
    %xshape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %rank = "clover.call"(%xshape) {callee = @len} : (!clover.list<si64>) -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %cond = "clover.compare"(%rank, %c1) {pred = 3 : i32} : (si64, si64) -> i1
    %msg = "clover.literal"() {value = "x rank must be <= 1"} : () -> !clover.string
    "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""


if __name__ == '__main__':
  absltest.main()
