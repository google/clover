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

"""Shared test fixtures and helpers for TFL operation verifier tests."""

import ast
from collections.abc import Mapping
from typing import Any

from absl.testing import absltest
from clover import clover_dialect
from clover import types as clover_types
from clover import utils as clover_utils
from clover.z3_emitter import domain
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3

_HEADERS = ["tensorflow/compiler/mlir/lite/ir/tfl_ops.h"]
_OPS_JSON_PATH = "examples/tfl/tfl_ops_schema.json"
_TFL_HELPERS_PATH = "examples/tfl/tfl_helpers.clover"
_TFL_OPS_PATH = "examples/tfl/tfl_ops.clover"
_TFL_VERIFIERS_IR_PATH = (
    "examples/tfl/tfl_verifiers.clover.mlir"
)

HEADERS = _HEADERS
OPS_JSON_PATH = _OPS_JSON_PATH
TFL_HELPERS_PATH = _TFL_HELPERS_PATH
TFL_OPS_PATH = _TFL_OPS_PATH
TFL_VERIFIERS_IR_PATH = _TFL_VERIFIERS_IR_PATH


def _guard_cached_generator(
    generator: z3_emitter_lib.Z3InputGenerator,
) -> z3_emitter_lib.Z3InputGenerator:
  """Poisons `.next()` and unpushed `solver.add()` on a cached generator."""
  push_depth = 0
  orig_push = generator.solver.push
  orig_pop = generator.solver.pop
  orig_add = generator.solver.add

  def guarded_push():
    nonlocal push_depth
    orig_push()
    push_depth += 1

  def guarded_pop(num: int = 1):
    nonlocal push_depth
    if num > push_depth:
      raise RuntimeError(
          f"Cannot pop {num} frame(s) from cached solver at push depth"
          f" {push_depth}."
      )
    orig_pop(num)
    push_depth -= num

  def guarded_add(*args: Any):
    if push_depth == 0:
      raise RuntimeError(
          "Cannot call solver.add() on a cached generator outside a"
          " solver.push()/pop() scope; use _fresh_generator() instead."
      )
    return orig_add(*args)

  def poisoned_next() -> str:
    raise RuntimeError(
        "Cannot call next() on a cached generator; use _fresh_generator()"
        " instead."
    )

  generator.solver.push = guarded_push
  generator.solver.pop = guarded_pop
  generator.solver.add = guarded_add
  setattr(generator, "next", poisoned_next)
  return generator


class TflOpsTestBase(absltest.TestCase):
  """Shared base class for TFL operation verifier tests."""

  TARGET_OP_CLASSES: tuple[str, ...] | None = None
  ir_text: str
  expected_ops: list[str]
  ctx: ir.Context
  module: ir.Module
  _generator_cache: dict[
      tuple[str, tuple[tuple[str, int], ...], int | None],
      z3_emitter_lib.Z3InputGenerator,
  ]

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    tfl_ops_file = clover_utils.get_resource_filename(_TFL_OPS_PATH)
    ir_file = clover_utils.get_resource_filename(_TFL_VERIFIERS_IR_PATH)
    with open(tfl_ops_file, "rt", encoding="utf-8") as f:
      source = f.read()
    ast_module = ast.parse(source, filename=tfl_ops_file)
    target_set = (
        set(cls.TARGET_OP_CLASSES)
        if cls.TARGET_OP_CLASSES is not None
        else None
    )
    cls.expected_ops = [
        node.name
        for node in ast_module.body
        if isinstance(node, ast.ClassDef)
        and (target_set is None or node.name in target_set)
    ]
    with open(ir_file, "rt", encoding="utf-8") as f:
      cls.ir_text = f.read()
    cls.ctx = ir.Context()
    clover_dialect.register_dialect(cls.ctx)
    cls.ctx.load_all_available_dialects()
    cls.ctx.allow_unregistered_dialects = True
    with cls.ctx, ir.Location.unknown():
      cls.module = ir.Module.parse(cls.ir_text, cls.ctx)
    cls._generator_cache = {}

  def setUp(self):
    super().setUp()
    z3_emitter_test_lib.configure_z3_test_limits(self)
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())

  def _cached_generator(
      self,
      op_name: str,
      bounds: Mapping[str, int] | None = None,
      *,
      default_bound: int | None = None,
  ) -> z3_emitter_lib.Z3InputGenerator:
    """Returns a cached, push/pop-guarded `Z3InputGenerator` for `op_name`."""
    frozen_bounds = tuple(sorted(bounds.items())) if bounds is not None else ()
    cache_key = (op_name, frozen_bounds, default_bound)
    generator = self._generator_cache.get(cache_key)
    if generator is None:
      generator = _guard_cached_generator(
          z3_emitter_lib.Z3InputGenerator(
              self.module,
              op_name,
              bounds=bounds,
              default_bound=default_bound,
          )
      )
      self._generator_cache[cache_key] = generator
    return generator

  def _fresh_generator(
      self,
      op_name: str,
      bounds: Mapping[str, int] | None = None,
      *,
      default_bound: int | None = None,
  ) -> z3_emitter_lib.Z3InputGenerator:
    """Returns a fresh, uncached `Z3InputGenerator` safe for `.next()` sampling."""
    return z3_emitter_lib.Z3InputGenerator(
        self.module,
        op_name,
        bounds=bounds,
        default_bound=default_bound,
    )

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

  def _assert_admits(
      self,
      generator: z3_emitter_lib.Z3InputGenerator,
      constraint: Any,
      expected: z3.CheckSatResult,
  ):
    """Checks whether `generator.solver` is satisfiable under `constraint`."""
    generator.solver.push()
    try:
      generator.solver.add(constraint)
      actual = self._check(generator.solver, expected=expected)
      self.assertEqual(actual, expected)
    finally:
      generator.solver.pop()

  def _deduce_output_shape(
      self,
      generator: z3_emitter_lib.Z3InputGenerator,
      out_shape: Any,
      *constraints: Any,
  ) -> list[int]:
    """Solves `constraints` with a static `out_shape` and returns the shape."""
    generator.solver.push()
    try:
      generator.solver.add(
          *constraints,
          z3.Not(
              z3.Contains(
                  out_shape, z3.Unit(z3.IntVal(clover_utils.DYNAMIC_DIM))
              )
          ),
      )
      actual = self._check(generator.solver)
      self.assertEqual(actual, z3.sat)
      return z3_utils.deconstruct_val(
          out_shape,
          generator.solver.model(),
          generator.opaque_runtime_sort,
          list(generator.clover_to_z3_sort.values()),
      )
    finally:
      generator.solver.pop()

  def _as_tensor_z3(
      self, generator: z3_emitter_lib.Z3InputGenerator, tensor_expr: Any
  ) -> tuple[clover_types.StructType, Any]:
    """Returns `(tensor_type, unwrapped_tensor_z3)` for a tensor operand."""
    tensor_expr = z3_utils.unwrap_value_expr(tensor_expr)
    tensor_type = generator.name_to_clover_type["tensor"]
    assert isinstance(tensor_type, clover_types.StructType)
    tensor_sort = generator.clover_to_z3_sort[tensor_type]
    if tensor_expr.sort() == generator.opaque_runtime_sort:
      tensor_expr = tensor_sort.unwrap_fn(tensor_expr)
    return tensor_type, tensor_expr

  def _tensor_element_type(
      self, generator: z3_emitter_lib.Z3InputGenerator, tensor_expr: Any
  ) -> Any:
    """Returns the Z3 `TypeMetaSort` expression for `element_type`."""
    _, unwrapped = self._as_tensor_z3(generator, tensor_expr)
    return unwrapped.members.element_type

  def _tensor_shape(
      self, generator: z3_emitter_lib.Z3InputGenerator, tensor_expr: Any
  ) -> tuple[Any, Any]:
    """Returns `(has_rank, shape_seq)` for a `tensor` or opaque operand."""
    tensor_type, unwrapped = self._as_tensor_z3(generator, tensor_expr)
    shape_opt = unwrapped.members.shape
    opt_sort = domain.get_or_create_sort_for_type(
        generator, tensor_type.members["shape"]
    )
    return opt_sort.is_some(shape_opt), opt_sort.val(shape_opt)

  def _z3_type_meta(
      self, generator: z3_emitter_lib.Z3InputGenerator, type_str: str
  ) -> Any:
    """Returns the Z3 `TypeMetaSort` constant for a Clover type string."""
    return z3_types.clover_metatype_to_z3(
        clover_types.parse_clover_type(type_str),
        generator.name_to_clover_type,
        generator.clover_to_z3_sort,
    )
