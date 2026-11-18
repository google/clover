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

"""End-to-end Z3 verifier tests for ops using imported Clover helpers."""

import re
from typing import Any

from absl.testing import absltest
from mlir import ir
from mlir.dialects import func  # pylint: disable=unused-import
from mlir.dialects import scf  # pylint: disable=unused-import
import z3

from clover import clover_dialect
from clover import utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib

_E2E_OPS_MLIR_PATH = "clover/test/e2e_ops_verifiers.clover.mlir"


class E2eOpsZ3Test(absltest.TestCase):
  """Z3 verifier tests exercising cross-module Clover helpers."""

  ir_text: str
  ctx: ir.Context
  module: ir.Module

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    mlir_file = utils.get_resource_filename(_E2E_OPS_MLIR_PATH)
    with open(mlir_file, "rt", encoding="utf-8") as f:
      cls.ir_text = f.read()
    cls.ctx = ir.Context()
    clover_dialect.register_dialect(cls.ctx)
    cls.ctx.load_all_available_dialects()
    cls.ctx.allow_unregistered_dialects = True
    with cls.ctx, ir.Location.unknown():
      cls.module = ir.Module.parse(cls.ir_text, cls.ctx)

  def setUp(self):
    super().setUp()
    z3_emitter_test_lib.configure_z3_test_limits(self)
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())

  def _check(
      self,
      solver: z3.Solver,
      *assumptions: Any,
      expected: z3.CheckSatResult | None = None,
  ) -> z3.CheckSatResult:
    """Runs `solver.check(*assumptions)` with limits and diagnostics."""
    return z3_emitter_test_lib.check_with_limits(
        self, solver, *assumptions, expected=expected
    )

  def test_confined_op_z3(self):
    """Verifies Z3InputGenerator on ConfinedOp using e2e_helpers.MAX_CONFINED_VALUE."""
    generator = z3_emitter_lib.Z3InputGenerator(
        self.module, "test.ConfinedOp", default_bound=4
    )
    self.assertEqual(self._check(generator.solver), z3.sat)
    members = generator.inputs[0].expr.members

    # Non-negative constraint (IntNonNegative).
    generator.solver.push()
    generator.solver.add(members.non_neg == -1)
    self.assertEqual(self._check(generator.solver), z3.unsat)
    generator.solver.pop()

    # Upper bound constraint from e2e_helpers.MAX_CONFINED_VALUE (100).
    generator.solver.push()
    generator.solver.add(members.non_neg == 100)
    self.assertEqual(self._check(generator.solver), z3.sat)
    generator.solver.pop()

    generator.solver.push()
    generator.solver.add(members.non_neg == 101)
    self.assertEqual(self._check(generator.solver), z3.unsat)
    generator.solver.pop()

    # Generate at least one concrete sample.
    sample = generator.next()
    self.assertIsNotNone(sample)

  def test_typed_getters_op_z3(self):
    """Verifies Z3InputGenerator on TypedGettersOp using e2e_helpers rank functions."""
    bounds = z3_emitter_lib.list_required_bounds(
        self.module, "test.TypedGettersOp"
    )
    bound_keys = {b.key for b in bounds}
    self.assertIn("len(variadic_tensors)", bound_keys)

    generator = z3_emitter_lib.Z3InputGenerator(
        self.module,
        "test.TypedGettersOp",
        bounds={"len(variadic_tensors)": 2},
        default_bound=4,
    )
    self.assertEqual(self._check(generator.solver), z3.sat)
    members = generator.inputs[0].expr.members

    # Axis must be non-negative.
    generator.solver.push()
    generator.solver.add(members.axis == -1)
    self.assertEqual(self._check(generator.solver), z3.unsat)
    generator.solver.pop()

    # Sample generation succeeds.
    sample = generator.next()
    self.assertIsNotNone(sample)

  def test_string_op_prefixed_helper_z3(self):
    """Verifies Z3InputGenerator on StringOp using custom_pkg.e2e_prefixed_helpers."""
    generator = z3_emitter_lib.Z3InputGenerator(
        self.module, "test.StringOp", default_bound=4
    )
    self.assertEqual(self._check(generator.solver), z3.sat)
    members = generator.inputs[0].expr.members

    # Activation must equal "NONE" (via is_supported_activation).
    generator.solver.push()
    generator.solver.add(members.activation != z3.StringVal("NONE"))
    self.assertEqual(self._check(generator.solver), z3.unsat)
    generator.solver.pop()

    # Padding must equal "NONE" (via DEFAULT_ACTIVATION constant).
    generator.solver.push()
    generator.solver.add(members.padding != z3.StringVal("NONE"))
    self.assertEqual(self._check(generator.solver), z3.unsat)
    generator.solver.pop()

    # Sample generation succeeds.
    sample = generator.next()
    self.assertIsNotNone(sample)

  def test_cross_module_loop_helper_bounds_stability(self):
    """Verifies list_required_bounds stability for e2e_helpers.shapes_match in ShapeOp."""
    bounds_list = z3_emitter_lib.list_required_bounds(
        self.module, "test.ShapeOp"
    )
    self.assertNotEmpty(bounds_list)
    bound_keys = {b.key for b in bounds_list}
    self.assertIn("len(input.shape)", bound_keys)

    # Location must point to e2e_helpers.clover where the loop resides.
    for b in bounds_list:
      if b.key == "len(input.shape)":
        self.assertIn("e2e_helpers.clover", b.location)

    generator = z3_emitter_lib.Z3InputGenerator(
        self.module,
        "test.ShapeOp",
        bounds={"len(input.shape)": 3},
        default_bound=3,
    )
    self.assertEqual(self._check(generator.solver), z3.sat)
    sample = generator.next()
    self.assertNotEmpty(sample)
    shapes = re.findall(r"shape=(\[[^\]]*\])", sample)
    self.assertLen(shapes, 2)
    self.assertEqual(shapes[0], shapes[1])

  def test_hermetic_mlir_locations(self):
    """Ensures generated e2e_ops_verifiers.clover.mlir has hermetic relative paths."""
    self.assertNotIn("/build/", self.ir_text)
    self.assertNotIn(".runfiles/", self.ir_text)
    self.assertIn("clover/lib/stdlib.clover", self.ir_text)
    self.assertIn("clover/test/e2e_ops.clover", self.ir_text)


if __name__ == "__main__":
  absltest.main()
