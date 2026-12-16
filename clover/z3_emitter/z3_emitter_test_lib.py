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

"""Shared test library and fixtures for Z3 emitter tests."""

import operator
from typing import Any, ClassVar

from absl.testing import absltest
from clover import clover_dialect
from clover import types as types_mod
from clover import utils as clover_utils
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
import z3

_SIGN_QUADRANT_CASES = (
    (7, 2),
    (-7, 2),
    (7, -2),
    (-7, -2),
    (6, -2),
    (-6, -2),
    (-8, 2),
)

# The `clover.binop` assembly keyword for each bitwise operator, paired with
# the Python operator it has to agree with.
_BITWISE_OPERATORS = (
    ('bitand', operator.and_),
    ('bitor', operator.or_),
    ('bitxor', operator.xor),
)

# Operand pairs for the bitwise operators. Unlike `//` and `%` these have no
# interesting magnitude behaviour, but they do have interesting *sign*
# behaviour: Python operates on the two's-complement representation of an
# infinite-precision integer, so a negative operand has infinitely many
# leading one bits. The all-ones and all-zeros cases pin the identities that
# a sign-extension bug would break.
_BITWISE_SIGN_CASES = (
    (7, 3),
    (-7, 3),
    (7, -3),
    (-7, -3),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (12345, -678),
)

SOLVER_RANDOM_SEED = 0
# Per-`solver.check()` Z3 resource limit, which serves as the binding
# deterministic budget across all test environments. Z3's C API pushes this as
# a `scoped_rlimit` (a delta_limit added to the solver's resource counter at the
# start of check() and popped upon return), making the limit per check rather
# than cumulative across the solver's lifetime.
# Calibrated against observed per-check maxima across `z3_emitter` (1,814,730
# single-check; 5,077,218 cumulative across checks in one test method) and
# `examples` (408,616 single-check; 947,239 cumulative), providing ~5.5x
# headroom over the heaviest single check.
# `SOLVER_TIMEOUT_MS` acts purely as a generous wall-clock backstop against
# hangs on slow hosts and is set strictly below Bazel's medium test timeout
# (300s) so solver failures produce actionable unknown diagnostics rather than
# opaque harness timeouts.
SOLVER_RLIMIT = 10_000_000
SOLVER_TIMEOUT_MS = 180_000


def configure_z3_test_limits(testcase: absltest.TestCase) -> None:
  """Configures global Z3 timeout and rlimit parameters for a test case.

  Sets global context defaults for timeout and rlimit, registering cleanups to
  reset them on test teardown. Note: global random seed is omitted here because
  Z3's `smt_params` already defaults `m_random_seed` to 0, and per-solver
  `solver.set('random_seed', SOLVER_RANDOM_SEED)` in `check_with_limits`
  provides deterministic solver seeds consistently.

  Args:
    testcase: The test case whose lifecycle owns the cleanups.
  """
  z3.set_param('timeout', SOLVER_TIMEOUT_MS)
  z3.set_param('rlimit', SOLVER_RLIMIT)
  # Every check in the test is rlimit-bounded (including direct
  # `generator.solver.check()` calls), so keep them all out of nlsat, as
  # `utils.set_rlimit` does per solver.
  z3.set_param('smt.arith.nl.nra', False)
  z3.Z3_update_param_value(z3.main_ctx().ref(), 'rlimit', str(SOLVER_RLIMIT))
  testcase.addCleanup(z3.set_param, 'timeout', 0)
  testcase.addCleanup(z3.set_param, 'rlimit', 0)
  testcase.addCleanup(z3.set_param, 'smt.arith.nl.nra', True)
  testcase.addCleanup(
      z3.Z3_update_param_value, z3.main_ctx().ref(), 'rlimit', '0'
  )


def check_with_limits(
    testcase: absltest.TestCase,
    solver: z3.Solver,
    *assumptions: Any,
    expected: z3.CheckSatResult | None = None,
) -> z3.CheckSatResult:
  """Runs `solver.check(*assumptions)` with standard limits and diagnostics.

  Args:
    testcase: The test case executing the check.
    solver: The Z3 solver instance under test.
    *assumptions: Optional assumptions to pass to `solver.check`.
    expected: Optional expected result; if not `z3.unknown`, unexpected
      `unknown` results trigger test failure with diagnostic details.

  Returns:
    The result of `solver.check(*assumptions)`.
  """
  solver.set('timeout', SOLVER_TIMEOUT_MS)
  z3_utils.set_rlimit(solver, SOLVER_RLIMIT)
  solver.set('random_seed', SOLVER_RANDOM_SEED)
  actual = solver.check(*assumptions)
  if actual == z3.unknown and expected != z3.unknown:
    assumptions_msg = (
        f' under assumptions: {assumptions}' if assumptions else ''
    )
    testcase.fail(
        f'Solver returned unknown ({solver.reason_unknown()}){assumptions_msg}'
    )
  return actual


class MlirFileZ3TestBase(absltest.TestCase):
  """Shared fixture for Z3 tests backed by a compiled `.clover.mlir` resource."""

  MLIR_RESOURCE_PATH: ClassVar[str]
  ir_text: str
  ctx: ir.Context
  module: ir.Module

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    mlir_file = clover_utils.get_resource_filename(cls.MLIR_RESOURCE_PATH)
    with open(mlir_file, 'rt', encoding='utf-8') as f:
      cls.ir_text = f.read()
    cls.ctx = ir.Context()
    clover_dialect.register_dialect(cls.ctx)
    cls.ctx.load_all_available_dialects()
    cls.ctx.allow_unregistered_dialects = True
    with cls.ctx, ir.Location.unknown():
      cls.module = ir.Module.parse(cls.ir_text, cls.ctx)

  def setUp(self):
    super().setUp()
    configure_z3_test_limits(self)
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())

  def _check(
      self,
      solver: z3.Solver,
      *assumptions: Any,
      expected: z3.CheckSatResult | None = None,
  ) -> z3.CheckSatResult:
    """Runs `solver.check(*assumptions)` with limits and diagnostics."""
    return check_with_limits(self, solver, *assumptions, expected=expected)


class Z3EmitterTestBase(absltest.TestCase):
  """Shared test fixture and helper methods for Z3 emitter tests."""

  def setUp(self):
    super().setUp()
    configure_z3_test_limits(self)
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.allow_unregistered_dialects = True
    self.ctx_manager = self.ctx.__enter__()
    self.loc = ir.Location.unknown()
    self.loc_manager = self.loc.__enter__()
    self.module = ir.Module.create()
    self.generator = z3_emitter_lib.Z3InputGenerator(self.module, None)

  def tearDown(self):
    self.loc.__exit__(None, None, None)
    self.ctx.__exit__(None, None, None)
    super().tearDown()

  def _to_z3_metasort(self, clover_type: types_mod.Type) -> z3.ExprRef:
    """Converts a Clover type to a Z3 TypeMeta sort."""
    return z3_types.clover_metatype_to_z3(
        clover_type,
        self.generator.name_to_clover_type,
        self.generator.clover_to_z3_sort,
    )

  def _contains_forall(self, expr: Any) -> bool:
    """Returns True if `expr` contains a universal quantifier (`ForAll`)."""
    if isinstance(expr, z3.QuantifierRef) and expr.is_forall():
      return True
    if not isinstance(expr, z3.ExprRef):
      return False
    return any(self._contains_forall(child) for child in expr.children())

  def _assert_binop_equals(
      self,
      lhs: int,
      op_keyword: str,
      rhs: int,
      expected: int,
      mlir_type: str = 'si64',
  ):
    """Asserts that `lhs <op_keyword> rhs` lowers to a value equal to expected.

    The check is encoded as a `clover.assert_` on the equality, so an incorrect
    lowering makes the solver unsatisfiable and `next()` raises
    `StopIteration`.

    Args:
      lhs: The left operand, as a literal of `mlir_type`.
      op_keyword: The `clover.binop` assembly keyword, e.g. `floordiv`.
      rhs: The right operand, as a literal of `mlir_type`.
      expected: The value the lowered expression must equal.
      mlir_type: The Clover type all three literals and the op carry.
        `clover.binop` and `clover.compare` both carry `AllTypesMatch`, so there
        is only one type to vary.
    """
    mlir_text = f"""
    module {{
      "clover.declare_struct"() {{
        sym_name = "AssertOp",
        members = []
      }} : () -> ()
      func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {{clover_base_op = "clover.AssertOp"}} {{
        %msg = clover.literal "msg" -> !clover.string
        %lhs = "clover.literal"() {{value = {lhs} : {mlir_type}}} : () -> {mlir_type}
        %rhs = "clover.literal"() {{value = {rhs} : {mlir_type}}} : () -> {mlir_type}
        %got = clover.binop %lhs {op_keyword} %rhs : {mlir_type}
        %want = "clover.literal"() {{value = {expected} : {mlir_type}}} : () -> {mlir_type}
        %eq = clover.compare %got eq %want : {mlir_type}
        clover.assert_ %eq : i1, %msg
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    self.assertEqual(generator.next(), 'AssertOp()')

  def _assert_widened_binop_equals(
      self, lhs: int, op_keyword: str, rhs: int, expected: int
  ):
    """Asserts `cast(lhs) <op> cast(rhs)` lowers to a value equal to expected.

    This is `_assert_binop_equals` with both operands routed through
    `clover.cast`, which is what cloverc emits whenever a shape extent meets
    an integer attribute.

    Args:
      lhs: The left operand, as an `si64` literal.
      op_keyword: The `clover.binop` assembly keyword, e.g. `floordiv`.
      rhs: The right operand, as an `si64` literal.
      expected: The value the lowered expression must equal.
    """
    mlir_text = f"""
    module {{
      "clover.declare_struct"() {{
        sym_name = "AssertOp",
        members = []
      }} : () -> ()
      func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {{clover_base_op = "clover.AssertOp"}} {{
        %msg = clover.literal "msg" -> !clover.string
        %raw_lhs = "clover.literal"() {{value = {lhs} : si64}} : () -> si64
        %raw_rhs = "clover.literal"() {{value = {rhs} : si64}} : () -> si64
        %lhs = clover.cast %raw_lhs : si64 to si64
        %rhs = clover.cast %raw_rhs : si64 to si64
        %got = clover.binop %lhs {op_keyword} %rhs : si64
        %want = "clover.literal"() {{value = {expected} : si64}} : () -> si64
        %eq = clover.compare %got eq %want : si64
        clover.assert_ %eq : i1, %msg
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    self.assertEqual(generator.next(), 'AssertOp()')

  def _check(
      self,
      solver: z3.Solver,
      *assumptions: Any,
      expected: z3.CheckSatResult | None = None,
  ) -> z3.CheckSatResult:
    """Runs `solver.check(*assumptions)` with limits and diagnostics."""
    return check_with_limits(self, solver, *assumptions, expected=expected)

  def _prove(self, claim: Any, *assumptions: Any):
    """Asserts `claim` holds under `assumptions` for every assignment.

    This is a real proof rather than a spot check: it asks the solver to
    refute the claim and requires `unsat`. A timeout is set so a query the
    solver cannot decide fails loudly as `unknown` instead of hanging the
    test.

    Args:
      claim: The property that must hold.
      *assumptions: Constraints restricting the assignments considered.
    """
    solver = z3.Solver()
    for assumption in assumptions:
      solver.add(assumption)
    solver.add(z3.Not(claim))
    actual = self._check(solver)
    self.assertEqual(actual, z3.unsat)

  def _domain_generator(self, members: str) -> z3_emitter_lib.Z3InputGenerator:
    """Returns a generator for an op with `members` and an empty verifier.

    With no assertions to satisfy, anything the solver refuses to produce is
    excluded purely by the input domain constraints under test.

    Args:
      members: The MLIR `members` array entries of the `test.DomainOp` struct.
    """
    mlir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = !clover.list<si64>}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.DomainOp",
        members = [{members}]
      }} : () -> ()
      func.func @verify_test.DomainOp(%arg0: !clover.typeref<test.DomainOp>) attributes {{clover_base_op = "test.DomainOp"}} {{
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    return z3_emitter_lib.Z3InputGenerator(module, 'test.DomainOp')

  def _assert_admits(
      self,
      generator: z3_emitter_lib.Z3InputGenerator,
      constraint: z3.BoolRef,
      expected: z3.CheckSatResult,
  ):
    """Asserts whether the generator's inputs can satisfy `constraint`."""
    generator.solver.push()
    try:
      generator.solver.add(constraint)
      actual = self._check(generator.solver, expected=expected)
      self.assertEqual(actual, expected)
    finally:
      generator.solver.pop()
