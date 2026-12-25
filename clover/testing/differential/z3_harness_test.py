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

"""Unit tests for `testing/differential/z3_harness_main.py`."""

from unittest import mock

from absl.testing import absltest
from clover import clover_dialect
from clover.testing.differential import z3_harness_main
from clover.z3_emitter import utils as z3_utils
from mlir import ir
import z3


class Z3HarnessTest(absltest.TestCase):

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

  def test_filter_op_names(self):
    all_ops = ['test.BroadcastOp', 'test.ConfinedOp', 'tfl.ReshapeOp']
    self.assertEqual(z3_harness_main.filter_op_names(all_ops, '*'), all_ops)
    self.assertEqual(
        z3_harness_main.filter_op_names(all_ops, 'BroadcastOp,ReshapeOp'),
        ['test.BroadcastOp', 'tfl.ReshapeOp'],
    )
    self.assertEqual(
        z3_harness_main.filter_op_names(all_ops, 'test.ConfinedOp'),
        ['test.ConfinedOp'],
    )
    with self.assertRaisesRegex(ValueError, r"\['NonExistentOp'\] match no op"):
      z3_harness_main.filter_op_names(all_ops, 'NonExistentOp')
    with self.assertRaisesRegex(ValueError, r"\['tfl\.PadOp'\] match no op"):
      z3_harness_main.filter_op_names(all_ops, 'BroadcastOp,tfl.PadOp')

  def test_find_all_op_names(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OpA",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.UnverifiedOpB",
        members = [
          {name = "y", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.OpA(%arg0: !clover.typeref<test.OpA>) attributes {clover_base_op = "test.OpA"} {
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    op_names = z3_harness_main.find_all_op_names(mod)
    self.assertEqual(op_names, ['test.OpA'])

  def test_verify_op_z3_success_with_divergence(self):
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
        sym_name = "test.SimpleOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.SimpleOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
        %cond = "clover.compare"(%rank, %c3) {pred = 3 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "rank must be <= 3"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) {clover_divergence = "kernel-derived(FINDINGS_TEST #1)"} : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    doc_text = '# Findings\n### 1. SimpleOp rank limit\n'
    num_sites = z3_harness_main.verify_op_z3(
        mod,
        'test.SimpleOp',
        doc_text=doc_text,
        doc_path='path/to/FINDINGS_TEST.md',
        num_samples=2,
    )
    self.assertEqual(num_sites, 1)

  def test_verify_op_z3_vacuous_assertion_fails(self):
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
        sym_name = "test.VacuousOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.VacuousOp(%arg0: !clover.typeref<test.VacuousOp>) attributes {clover_base_op = "test.VacuousOp"} {
        %false = "clover.literal"() {value = false} : () -> i1
        %msg = "clover.literal"() {value = "always false"} : () -> !clover.string
        "clover.assert_"(%false, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    with self.assertRaisesRegex(AssertionError, 'is vacuous'):
      z3_harness_main.verify_op_z3(mod, 'test.VacuousOp', num_samples=0)

  def test_verify_op_z3_sampler_unviolable(self):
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
        sym_name = "test.UnviolableOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.UnviolableOp(%arg0: !clover.typeref<test.UnviolableOp>) attributes {clover_base_op = "test.UnviolableOp"} {
        %true = "clover.literal"() {value = true} : () -> i1
        %msg = "clover.literal"() {value = "always true"} : () -> !clover.string
        "clover.assert_"(%true, %msg) {clover_divergence = "sampler-unviolable(FINDINGS_TEST #2)"} : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    doc_text = '# Findings\n### 2. Unviolable assert\n'
    num_sites = z3_harness_main.verify_op_z3(
        mod,
        'test.UnviolableOp',
        doc_text=doc_text,
        doc_path='path/to/FINDINGS_TEST.md',
        num_samples=1,
    )
    self.assertEqual(num_sites, 1)

  def test_verify_op_z3_sampler_unviolable_fails_when_violable(self):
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
        sym_name = "test.ViolableOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.ViolableOp(%arg0: !clover.typeref<test.ViolableOp>) attributes {clover_base_op = "test.ViolableOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.ViolableOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
        %cond = "clover.compare"(%rank, %c3) {pred = 3 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "rank <= 3"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) {clover_divergence = "sampler-unviolable(FINDINGS_TEST #2)"} : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    doc_text = '# Findings\n### 2. Unviolable assert\n'
    with self.assertRaisesRegex(
        AssertionError,
        'marked sampler-unviolable but sat-when-false returned sat',
    ):
      z3_harness_main.verify_op_z3(
          mod,
          'test.ViolableOp',
          doc_text=doc_text,
          doc_path='path/to/FINDINGS_TEST.md',
          num_samples=0,
      )

  def test_verify_op_z3_guarded_always_failing_assertion_passes(self):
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
        sym_name = "test.GuardedRejectOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.GuardedRejectOp(%arg0: !clover.typeref<test.GuardedRejectOp>) attributes {clover_base_op = "test.GuardedRejectOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.GuardedRejectOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %gt0 = "clover.compare"(%rank, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        scf.if %gt0 {
          %lt0 = clover.compare %rank lt %c0 : si64
          %msg = "clover.literal"() {value = "rank cannot be negative"} : () -> !clover.string
          "clover.assert_"(%lt0, %msg) : (i1, !clover.string) -> ()
        }
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    # The assert fails whenever its guard holds: a branch rejection, which is
    # reachable and therefore not vacuous (cf. e2e `test.MessagesOp`).
    self.assertEqual(
        z3_harness_main.verify_op_z3(
            mod, 'test.GuardedRejectOp', num_samples=0
        ),
        1,
    )

  def test_verify_op_z3_guarded_explicit_false_branch_passes(self):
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
        sym_name = "test.BranchRejectOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.BranchRejectOp(%arg0: !clover.typeref<test.BranchRejectOp>) attributes {clover_base_op = "test.BranchRejectOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.BranchRejectOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c4 = "clover.literal"() {value = 4 : si64} : () -> si64
        %gt4 = "clover.compare"(%rank, %c4) {pred = 4 : i32} : (si64, si64) -> i1
        scf.if %gt4 {
          %false = "clover.literal"() {value = false} : () -> i1
          %msg = "clover.literal"() {value = "rank > 4 unsupported"} : () -> !clover.string
          "clover.assert_"(%false, %msg) : (i1, !clover.string) -> ()
        }
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    self.assertEqual(
        z3_harness_main.verify_op_z3(mod, 'test.BranchRejectOp', num_samples=1),
        1,
    )

  def test_verify_op_z3_forwards_bounds_overrides_to_schema_and_axioms(self):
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
    # Default max_rank=6 makes rank == 8 unreachable without overrides.
    with self.assertRaisesRegex(AssertionError, 'is vacuous'):
      z3_harness_main.verify_op_z3(mod, 'test.LargeRankOp', num_samples=0)
    self.assertEqual(
        z3_harness_main.verify_op_z3(
            mod,
            'test.LargeRankOp',
            num_samples=1,
            bounds_overrides={'max_int_attr': 2, 'max_rank': 8},
        ),
        1,
    )

  def test_verify_op_z3_configures_rlimit_seed_and_keeps_solvers_out_of_nlsat(
      self,
  ):
    """Every solver in `verify_op_z3` uses `set_rlimit` with 0 nra calls."""
    z3.set_param('smt.arith.nl.nra', True)
    self.addCleanup(z3.set_param, 'smt.arith.nl.nra', False)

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
        sym_name = "test.LoopNonlinearOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.LoopNonlinearOp(%arg0: !clover.typeref<test.LoopNonlinearOp>) attributes {clover_base_op = "test.LoopNonlinearOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.LoopNonlinearOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %c6 = "clover.literal"() {value = 6 : si64} : () -> si64
        %rank_eq_2 = clover.compare %rank eq %c2 : si64
        %msg_rank = "clover.literal"() {value = "rank must be 2"} : () -> !clover.string
        "clover.assert_"(%rank_eq_2, %msg_rank) : (i1, !clover.string) -> ()
        %lb = "clover.cast"(%c0) : (si64) -> i64
        %ub = "clover.cast"(%rank) : (si64) -> i64
        %step = "clover.cast"(%c1) : (si64) -> i64
        %prod = scf.for %iv = %lb to %ub step %step iter_args(%acc = %c1) -> (si64) : i64 {
          %dim = "clover.get_element"(%shape, %iv) : (!clover.list<si64>, i64) -> si64
          %next = clover.binop %acc mul %dim : si64
          scf.yield %next : si64
        } loc("loop_nonlinear.clover":10:5)
        %prod_ok = clover.compare %prod eq %c6 : si64
        %msg_prod = "clover.literal"() {value = "product must equal 6"} : () -> !clover.string
        "clover.assert_"(%prod_ok, %msg_prod) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)

    orig_solver_cls = z3.Solver
    created_solvers: list[z3.Solver] = []
    checked_solvers: set[int] = set()
    set_calls_by_solver: dict[int, list[tuple[object, ...]]] = {}
    max_nra_calls = 0

    def tracked_solver(*args, **kwargs):
      solver = orig_solver_cls(*args, **kwargs)
      created_solvers.append(solver)
      set_calls_by_solver[id(solver)] = []
      orig_set = solver.set
      orig_check = solver.check

      def tracked_set(*set_args, **set_kwargs):
        set_calls_by_solver[id(solver)].append(set_args)
        return orig_set(*set_args, **set_kwargs)

      def tracked_check(*check_args, **check_kwargs):
        nonlocal max_nra_calls
        checked_solvers.add(id(solver))
        res = orig_check(*check_args, **check_kwargs)
        stats = solver.statistics()
        if stats and 'arith-nra-calls' in stats.keys():
          max_nra_calls = max(
              max_nra_calls, int(stats.get_key_value('arith-nra-calls'))
          )
        return res

      solver.set = tracked_set
      solver.check = tracked_check
      return solver

    with (
        mock.patch.object(z3, 'Solver', side_effect=tracked_solver),
        mock.patch.object(
            z3_utils, 'set_rlimit', wraps=z3_utils.set_rlimit
        ) as spy_set_rlimit,
    ):
      num_sites = z3_harness_main.verify_op_z3(
          mod, 'test.LoopNonlinearOp', num_samples=2
      )

    self.assertEqual(num_sites, 2)
    # Every created solver disables nlsat (`smt.arith.nl.nra = False`), and
    # every solver that executes `.check()` (gen.solver and bounds.py's
    # check_solver) receives a positive rlimit via z3_utils.set_rlimit.
    self.assertGreaterEqual(len(created_solvers), 2)
    self.assertGreaterEqual(len(checked_solvers), 2)
    for s in created_solvers:
      self.assertIn(('smt.arith.nl.nra', False), set_calls_by_solver[id(s)])
    solvers_via_set_rlimit = {
        id(c.args[0]) for c in spy_set_rlimit.call_args_list if c.args[1] > 0
    }
    self.assertEqual(checked_solvers, solvers_via_set_rlimit)
    self.assertIn(
        z3_harness_main.SOLVER_RLIMIT,
        [c.args[1] for c in spy_set_rlimit.call_args_list],
    )
    self.assertGreaterEqual(z3_harness_main.SOLVER_RLIMIT, 50_000_000)
    self.assertEqual(max_nra_calls, 0)

    gen_solvers = [
        c.args[0]
        for c in spy_set_rlimit.call_args_list
        if c.args[1] == z3_harness_main.SOLVER_RLIMIT
    ]
    self.assertLen(gen_solvers, 1)
    gen_solver = gen_solvers[0]
    self.assertIn(
        ('random_seed', z3_harness_main.DEFAULT_SEED),
        set_calls_by_solver[id(gen_solver)],
    )
    self.assertIn(
        ('smt.random_seed', z3_harness_main.DEFAULT_SEED),
        set_calls_by_solver[id(gen_solver)],
    )

  def test_verify_op_z3_propagates_rlimit_exhaustion_without_retry(self):
    """Rlimit exhaustion fails directly instead of retrying."""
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
        sym_name = "test.SimpleOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.SimpleOp>) -> !clover.typeref<tensor>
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
    with (
        mock.patch.object(z3_harness_main, 'SOLVER_RLIMIT', 1),
        mock.patch.object(
            z3_utils, 'set_rlimit', wraps=z3_utils.set_rlimit
        ) as spy_set_rlimit,
        self.assertRaisesRegex(
            (AssertionError, RuntimeError),
            r'(failed: unknown|Z3 solver returned unknown)',
        ),
    ):
      z3_harness_main.verify_op_z3(mod, 'test.SimpleOp', num_samples=1)
    harness_rlimits = [
        c.args[1] for c in spy_set_rlimit.call_args_list if c.args[1] == 1
    ]
    self.assertEqual(harness_rlimits, [1])

  def test_verify_op_z3_enforces_loop_execution_order(self):
    """`verify_op_z3` uses `violate_first_expr` for tracked loop assertions."""
    loop_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.HarnessLoopOrderOp",
        members = [
          {name = "xs", is_attr = true, type = !clover.list<si64>}
        ]
      } : () -> ()
      func.func @verify_test.HarnessLoopOrderOp(%arg0: !clover.typeref<test.HarnessLoopOrderOp>) attributes {clover_base_op = "test.HarnessLoopOrderOp"} {
        %xs = "clover.get_instance_member"(%arg0) {member_name = "xs"} : (!clover.typeref<test.HarnessLoopOrderOp>) -> !clover.list<si64>
        %len = "clover.call"(%xs) {callee = @len} : (!clover.list<si64>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %len_ok = "clover.compare"(%len, %c2) {pred = 0 : i32} : (si64, si64) -> i1
        %m0 = "clover.literal"() {value = "len must be 2"} : () -> !clover.string
        "clover.assert_"(%len_ok, %m0) : (i1, !clover.string) -> ()
        %x0 = "clover.get_element"(%xs, %c0) : (!clover.list<si64>, si64) -> si64
        %x1 = "clover.get_element"(%xs, %c1) : (!clover.list<si64>, si64) -> si64
        %x0_ge1 = "clover.compare"(%x0, %c1) {pred = 5 : i32} : (si64, si64) -> i1
        %x1_ge1 = "clover.compare"(%x1, %c1) {pred = 5 : i32} : (si64, si64) -> i1
        %x0_eq1 = "clover.compare"(%x0, %c1) {pred = 0 : i32} : (si64, si64) -> i1
        %impl = "clover.binop"(%x1_ge1, %x0_eq1) {kind = 12 : i32} : (i1, i1) -> i1
        %m1_ok = "clover.binop"(%x0_ge1, %impl) {kind = 11 : i32} : (i1, i1) -> i1
        %m1 = "clover.literal"() {value = "xs[0] >= 1 and (xs[1] >= 1 or xs[0] == 1)"} : () -> !clover.string
        "clover.assert_"(%m1_ok, %m1) : (i1, !clover.string) -> ()
        %lb = "clover.cast"(%c0) : (si64) -> i64
        %ub = "clover.cast"(%c2) : (si64) -> i64
        %step = "clover.cast"(%c1) : (si64) -> i64
        scf.for %iv = %lb to %ub step %step : i64 {
          %idx = "clover.cast"(%iv) : (i64) -> si64
          %el = "clover.get_element"(%xs, %idx) : (!clover.list<si64>, si64) -> si64
          %ge1 = "clover.compare"(%el, %c1) {pred = 5 : i32} : (si64, si64) -> i1
          %m2 = "clover.literal"() {value = "elem must be >= 1"} : () -> !clover.string
          "clover.assert_"(%ge1, %m2) : (i1, !clover.string) -> ()
          %ge2 = "clover.compare"(%el, %c2) {pred = 5 : i32} : (si64, si64) -> i1
          %m3 = "clover.literal"() {value = "elem must be >= 2"} : () -> !clover.string
          "clover.assert_"(%ge2, %m3) : (i1, !clover.string) -> ()
        }
        func.return
      }
    }
    """
    mod = ir.Module.parse(loop_ir, self.ctx)
    with self.assertRaisesRegex(
        AssertionError, r'not violable under prefix validity'
    ):
      z3_harness_main.verify_op_z3(
          mod,
          'test.HarnessLoopOrderOp',
          num_samples=0,
          bounds_overrides={'max_seq_len': 4},
      )

    # Tracked prefix site executed again after a later site succeeds when
    # whole-site prefix switches are omitted on tracked sites.
    tracked_prefix_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.TrackedPrefixOp",
        members = [
          {name = "a", is_attr = true, type = si64},
          {name = "b", is_attr = true, type = si64}
        ]
      } : () -> ()
      func.func private @pos(%v: si64) -> i1 {
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %ok = "clover.compare"(%v, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        %m = "clover.literal"() {value = "must be > 0"} : () -> !clover.string
        "clover.assert_"(%ok, %m) : (i1, !clover.string) -> ()
        func.return %ok : i1
      }
      func.func @verify_test.TrackedPrefixOp(%arg0: !clover.typeref<test.TrackedPrefixOp>) attributes {clover_base_op = "test.TrackedPrefixOp"} {
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.TrackedPrefixOp>) -> si64
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.TrackedPrefixOp>) -> si64
        %pa = "clover.call"(%a) {callee = @pos} : (si64) -> i1
        %sum = "clover.binop"(%a, %b) {kind = 0 : i32} : (si64, si64) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %sum_ok = "clover.compare"(%sum, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        %m2 = "clover.literal"() {value = "a + b must be > 0"} : () -> !clover.string
        "clover.assert_"(%sum_ok, %m2) : (i1, !clover.string) -> ()
        %pb = "clover.call"(%b) {callee = @pos} : (si64) -> i1
        func.return
      }
    }
    """
    mod_prefix = ir.Module.parse(tracked_prefix_ir, self.ctx)
    num_sites = z3_harness_main.verify_op_z3(
        mod_prefix, 'test.TrackedPrefixOp', num_samples=1
    )
    self.assertEqual(num_sites, 2)

  def test_verify_op_z3_branch_rejection_before_reused_helper(self):
    """Guarded branch-rejection assert before reused helper is not vacuous."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.BranchBeforeReuseOp",
        members = [
          {name = "a", is_attr = true, type = si64},
          {name = "b", is_attr = true, type = si64}
        ]
      } : () -> ()
      func.func private @pos(%v: si64) -> i1 {
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %ok = "clover.compare"(%v, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        %m = "clover.literal"() {value = "must be > 0"} : () -> !clover.string
        "clover.assert_"(%ok, %m) : (i1, !clover.string) -> ()
        func.return %ok : i1
      }
      func.func @verify(%arg0: !clover.typeref<test.BranchBeforeReuseOp>) attributes {clover_base_op = "test.BranchBeforeReuseOp"} {
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.BranchBeforeReuseOp>) -> si64
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.BranchBeforeReuseOp>) -> si64
        %pa = "clover.call"(%a) {callee = @pos} : (si64) -> i1
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %bad = "clover.compare"(%b, %c0) {pred = 3 : i32} : (si64, si64) -> i1
        "scf.if"(%bad) ({
          %f = "clover.literal"() {value = false} : () -> i1
          %mb = "clover.literal"() {value = "b rejected"} : () -> !clover.string
          "clover.assert_"(%f, %mb) : (i1, !clover.string) -> ()
          "scf.yield"() : () -> ()
        }, {
          "scf.yield"() : () -> ()
        }) : (i1) -> ()
        %pb = "clover.call"(%b) {callee = @pos} : (si64) -> i1
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    num_sites = z3_harness_main.verify_op_z3(
        mod, 'test.BranchBeforeReuseOp', num_samples=1
    )
    self.assertEqual(num_sites, 2)


if __name__ == '__main__':
  absltest.main()
