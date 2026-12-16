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

"""Unit tests for cloverc_lib."""

from __future__ import annotations

import ast
import contextlib
import os
import re
from typing import Any
from unittest import mock

from absl import flags
from absl import logging
from absl.testing import absltest
from absl.testing import flagsaver
from clover import clover_attrs
from clover import types as types_mod
from clover import utils
from clover.cloverc import ast_utils
from clover.cloverc import builtins
from clover.cloverc import cloverc
from clover.cloverc import cloverc_lib
from clover.cloverc import context as context_mod
from clover.cloverc import functions
from clover.cloverc import scope as scope_mod
from mlir import ir


def _collect_snippet_locations(
    module_ir: str, mlir_ctx: ir.Context
) -> set[tuple[str, str, int]]:
  """Returns `(snippet, filename, line)` for each snippet-located op."""
  module = ir.Module.parse(module_ir, mlir_ctx)
  found: set[tuple[str, str, int]] = set()

  def collect(op: ir.Operation) -> ir.WalkResult:
    loc = op.location
    if isinstance(loc, ir.NameLoc) and isinstance(
        loc.child_loc, ir.FileLineColLoc
    ):
      found.add(
          (loc.name_str, loc.child_loc.filename, loc.child_loc.start_line)
      )
    return ir.WalkResult.ADVANCE

  module.operation.walk(collect)
  return found


class ClovercTest(absltest.TestCase):
  """Unit tests for compiler constant resolution and propagation."""

  def setUp(self):
    super().setUp()
    self.mlir_ctx = ir.Context()
    self.mlir_ctx.load_all_available_dialects()
    self.mlir_ctx.allow_unregistered_dialects = True
    self.enter_context(self.mlir_ctx)

    self.loc = ir.Location.file('test.clover', 1, 0)
    self.enter_context(self.loc)

    self.mlir_module = ir.Module.create()
    self.enter_context(ir.InsertionPoint(self.mlir_module.body))

    self.root_scope = scope_mod.Scope(parent=None)
    builtins.init_builtins(self.root_scope)
    self.module_scope = self.root_scope.push_scope()

    global_ctx = scope_mod.get_global_context()
    global_ctx.modules.clear()
    global_ctx.module_files.clear()
    global_ctx.importing.clear()

    self.ctx = context_mod.CompilationContext(
        src_filename='test.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
        module=self.mlir_module,
    )
    self.converter = cloverc_lib.CloverConverter(ctx=self.ctx)

  def _set_source_text(self, code: str) -> None:
    """Points the test context's comment index at `code`."""
    self.ctx.source_text = code
    self.ctx.comment_index = ast_utils.CloverCommentIndex(
        code, filename=self.ctx.src_filename
    )

  def _compile_code(self, code: str):
    self._set_source_text(code)
    tree = ast.parse(code)
    for stmt in tree.body:
      if isinstance(stmt, ast.ClassDef):
        functions.consider_classdef(stmt, self.ctx, cloverc_lib.CloverConverter)
      else:
        self.converter.visit(stmt)

  def test_assert_divergence_trailing_comment(self):
    """Verifies # clover: #N trailing comment attaches clover_divergence attribute."""
    self._compile_code("""
assert True, "msg"  # clover: #N
""")
    assert_ops = [
        op
        for op in self.mlir_module.body.operations
        if op.name == 'clover.assert_'
    ]
    self.assertLen(assert_ops, 1)
    self.assertIn('clover_divergence', assert_ops[0].attributes)
    self.assertEqual(
        ir.StringAttr(assert_ops[0].attributes['clover_divergence']).value,
        '#N',
    )

  def test_assert_divergence_preceding_comment(self):
    """Verifies a preceding `# clover:` comment attaches clover_divergence."""
    self._compile_code("""
# clover: kernel-derived(FINDINGS_TFL #2)
assert True, "msg"
""")
    assert_ops = [
        op
        for op in self.mlir_module.body.operations
        if op.name == 'clover.assert_'
    ]
    self.assertLen(assert_ops, 1)
    self.assertIn('clover_divergence', assert_ops[0].attributes)
    self.assertEqual(
        ir.StringAttr(assert_ops[0].attributes['clover_divergence']).value,
        'kernel-derived(FINDINGS_TFL #2)',
    )

  def test_assert_no_divergence_comment(self):
    """Verifies assert without clover comment has no clover_divergence attribute."""
    self._compile_code("""
assert True, "msg"
""")
    assert_ops = [
        op
        for op in self.mlir_module.body.operations
        if op.name == 'clover.assert_'
    ]
    self.assertLen(assert_ops, 1)
    self.assertNotIn('clover_divergence', assert_ops[0].attributes)
    self.assertNotIn('clover_implicit_ods', assert_ops[0].attributes)

  def test_implicit_ods_assert_does_not_inherit_divergence(self):
    """Verifies synthetic implicit ODS asserts do not attach clover_divergence."""
    self._set_source_text("""
# clover: stricter-than-upstream(FINDINGS_TEST #1)
assert True, "explicit"
""")
    node = ast_utils.ImplicitOdsAssert(
        test=ast.Constant(True),
        msg=ast.Constant(
            "attribute 'axis' failed to satisfy constraint: non-negative"
        ),
        lineno=3,
        col_offset=0,
    )
    self.converter.visit(node)

    assert_ops = [
        op
        for op in self.mlir_module.body.operations
        if op.name == 'clover.assert_'
    ]
    self.assertLen(assert_ops, 1)
    self.assertNotIn('clover_divergence', assert_ops[0].attributes)
    self.assertIn('clover_implicit_ods', assert_ops[0].attributes)

  def test_builtin_none_constant(self):
    """Verifies that builtin None has constant_value=None and is_constant=True."""
    none_sym = self.module_scope.get_symbol('None')
    self.assertTrue(none_sym.is_constant)
    self.assertIsNone(none_sym.constant_value)

  def test_constant_literals(self):
    """Verifies constant literal resolution in visit_Constant."""
    self._compile_code("""
a = 42
b = True
c = "hello"
d = None
""")
    sym_a = self.module_scope.get_symbol('a')
    self.assertTrue(sym_a.is_constant)
    self.assertEqual(sym_a.constant_value, 42)

    sym_b = self.module_scope.get_symbol('b')
    self.assertTrue(sym_b.is_constant)
    self.assertIs(sym_b.constant_value, True)

    sym_c = self.module_scope.get_symbol('c')
    self.assertTrue(sym_c.is_constant)
    self.assertEqual(sym_c.constant_value, 'hello')

    sym_d = self.module_scope.get_symbol('d')
    self.assertTrue(sym_d.is_constant)
    self.assertIsNone(sym_d.constant_value)

  def test_ann_assign_constant_coerced(self):
    """Verifies annotated assignment with type coercion propagates constant_value."""
    self._compile_code("""
x: si32 = 100
y: str = "world"
z: bool = False
""")
    sym_x = self.module_scope.get_symbol('x')
    self.assertTrue(sym_x.is_constant)
    self.assertEqual(sym_x.constant_value, 100)

    sym_y = self.module_scope.get_symbol('y')
    self.assertTrue(sym_y.is_constant)
    self.assertEqual(sym_y.constant_value, 'world')

    sym_z = self.module_scope.get_symbol('z')
    self.assertTrue(sym_z.is_constant)
    self.assertIs(sym_z.constant_value, False)

  def test_variable_constant_propagation(self):
    """Verifies constant propagation across variable assignments."""
    self._compile_code("""
x = 10
y = x
z: int = y
""")
    sym_x = self.module_scope.get_symbol('x')
    sym_y = self.module_scope.get_symbol('y')
    sym_z = self.module_scope.get_symbol('z')

    self.assertTrue(sym_x.is_constant)
    self.assertEqual(sym_x.constant_value, 10)

    self.assertTrue(sym_y.is_constant)
    self.assertEqual(sym_y.constant_value, 10)

    self.assertTrue(sym_z.is_constant)
    self.assertEqual(sym_z.constant_value, 10)

  def test_comptime_builtin_functions(self):
    """Verifies that comptime builtins like len and range set constant_value."""
    self._compile_code("""
n = len([1, 2, 3])
r = range(4)
m = len(r)
""")
    sym_n = self.module_scope.get_symbol('n')
    self.assertTrue(sym_n.is_constant)
    self.assertEqual(sym_n.constant_value, 3)

    sym_r = self.module_scope.get_symbol('r')
    self.assertTrue(sym_r.is_constant)
    self.assertEqual(sym_r.constant_value, [0, 1, 2, 3])

    sym_m = self.module_scope.get_symbol('m')
    self.assertTrue(sym_m.is_constant)
    self.assertEqual(sym_m.constant_value, 4)

  def test_function_args_not_constant(self):
    """Verifies that function argument symbols in scope have is_constant=False."""
    captured_scopes: list[scope_mod.Scope] = []
    orig_scope_guard = self.ctx.scope_guard

    @contextlib.contextmanager
    def capturing_scope_guard(is_function_scope: bool = False):
      with orig_scope_guard(is_function_scope=is_function_scope) as child_scope:
        captured_scopes.append(child_scope)
        yield child_scope

    self.ctx.scope_guard = capturing_scope_guard

    self._compile_code("""
def foo(x: int) -> int:
  return x
""")
    self.assertTrue(captured_scopes)
    func_scope = captured_scopes[0]
    self.assertTrue(func_scope.is_function_scope)
    sym_x = func_scope.get_symbol('x')
    self.assertFalse(sym_x.is_constant)
    self.assertIs(sym_x.constant_value, scope_mod.NOT_CONSTANT)

  def test_function_symbol_not_constant(self):
    """Verifies that function symbols have is_constant=False."""
    self._compile_code("""
def foo(x: int) -> int:
  return x
""")
    foo_sym = self.module_scope.get_symbol('foo')
    self.assertFalse(foo_sym.is_constant)
    self.assertIs(foo_sym.constant_value, scope_mod.NOT_CONSTANT)

  def test_visit_node_cached(self):
    """Verifies _visit_node returns cached ResolvedNode if already visited."""
    const_node = ast.Constant(value=123)
    res1 = self.converter._visit_node(const_node)
    self.assertIn(const_node, self.converter.resolved_nodes)
    self.assertEqual(res1.constant_value, 123)

    # Mutating cached node should be reflected on next _visit_node call.
    self.converter.resolved_nodes[const_node] = scope_mod.ResolvedNode(
        value=res1.value, type=res1.type, constant_value=456
    )
    res2 = self.converter._visit_node(const_node)
    self.assertEqual(res2.constant_value, 456)

  def test_type_annotation_any(self):
    """Verifies function argument with Any type annotation."""
    self._compile_code("""
def foo(x: Any) -> bool:
  return True
""")
    foo_sym = self.module_scope.get_symbol('foo')
    self.assertIsNotNone(foo_sym)
    self.assertIsInstance(foo_sym.type, types_mod.FunctionType)
    self.assertEqual(foo_sym.type.inputs, [types_mod.AnyType()])
    self.assertEqual(foo_sym.type.output(), self.root_scope.get_type('bool'))

  def test_type_annotation_tensor(self):
    """Verifies function argument with lowercase tensor type annotation."""
    self._compile_code("""
def foo(t: tensor) -> bool:
  return True
""")
    foo_sym = self.module_scope.get_symbol('foo')
    self.assertIsNotNone(foo_sym)
    self.assertIsInstance(foo_sym.type, types_mod.FunctionType)
    self.assertEqual(foo_sym.type.inputs, [self.root_scope.get_type('tensor')])
    self.assertEqual(foo_sym.type.output(), self.root_scope.get_type('bool'))

  def test_type_annotation_capitalized_list(self):
    """Verifies function argument with list[...] type annotation."""
    self._compile_code("""
def foo(xs: list[int]) -> int:
  return 0
""")
    foo_sym = self.module_scope.get_symbol('foo')
    self.assertIsNotNone(foo_sym)
    self.assertIsInstance(foo_sym.type, types_mod.FunctionType)
    self.assertEqual(
        foo_sym.type.inputs,
        [types_mod.ListType(self.root_scope.get_type('int'))],
    )

  def test_type_annotation_capitalized_optional(self):
    """Verifies function argument with optional[...] type annotation."""
    self._compile_code("""
def foo(x: optional[str]) -> bool:
  return True
""")
    foo_sym = self.module_scope.get_symbol('foo')
    self.assertIsNotNone(foo_sym)
    self.assertIsInstance(foo_sym.type, types_mod.FunctionType)
    self.assertEqual(
        foo_sym.type.inputs, [types_mod.OptionalType(types_mod.StringType())]
    )

  def test_for_loop_break_unsupported(self):
    """Verifies that `break` inside a loop raises ValueError."""
    with self.assertRaisesRegex(
        ValueError, '"break" in a loop is not supported'
    ):
      self._compile_code("""
def foo(items: list[int]):
  for x in items:
    break
""")

  def test_for_loop_carried_variable_modification(self):
    """Verifies accumulator mutations carry across loop iterations."""
    self._compile_code("""
acc = 1
for factor in [2, 3]:
  acc = acc * factor
""")
    sym_acc = self.module_scope.get_symbol('acc')
    self.assertIsNotNone(sym_acc.value)
    binops = [
        op
        for op in self.mlir_module.body.operations
        if op.name == 'clover.binop'
    ]
    self.assertLen(binops, 2)
    self.assertEqual(binops[1].operands[0], binops[0].result)
    self.assertEqual(sym_acc.value, binops[1].result)

  def test_for_loop_continue_unsupported(self):
    """Verifies that `continue` inside a loop raises ValueError."""
    with self.assertRaisesRegex(
        ValueError, '"continue" in a loop is not supported'
    ):
      self._compile_code("""
def foo(items: list[int]):
  for x in items:
    continue
""")

  def test_for_loop_else_comptime_unrolled(self):
    """Verifies for...else succeeds for compile-time unrolled loops."""
    self._compile_code("""
acc = 0
for x in [1, 2, 3]:
  acc = acc + x
else:
  acc = acc + x
assert acc == 9, "loop + else sum"
""")
    self.assertTrue(self.mlir_module.operation.verify())

  def test_for_loop_else_runtime_range(self):
    """Verifies for...else succeeds for runtime loops and induction var is out of scope in else."""
    self._compile_code("""
def foo(stop: int) -> int:
  acc = 0
  for i in range(stop):
    acc = acc + i
  else:
    acc = acc + 10
  return acc
""")
    self.assertTrue(self.mlir_module.operation.verify())

    with self.assertRaisesRegex(
        ValueError,
        "`i` is the target of the runtime loop.*isn't available after the loop",
    ):
      self._compile_code("""
def foo(stop: int) -> int:
  acc = 0
  for i in range(stop):
    acc = acc + i
  else:
    acc = acc + i
  return acc
""")

  def test_for_loop_empty_iterables(self):
    """Verifies empty loops do not execute and target remains uninitialized."""
    self._compile_code("""
for x in []:
  pass
for y in range(0):
  pass
""")
    with self.assertRaises(ValueError):
      self.module_scope.get_symbol('x')
    with self.assertRaises(ValueError):
      self.module_scope.get_symbol('y')

  def test_for_loop_float_iteration(self):
    """Verifies iterating over a list of float constants."""
    self._compile_code("""
last_float = 0.0
for x in [1.0, 2.5]:
  last_float = x
""")
    sym_x = self.module_scope.get_symbol('x')
    self.assertTrue(sym_x.is_constant)
    self.assertEqual(sym_x.constant_value, 2.5)

    sym_last = self.module_scope.get_symbol('last_float')
    self.assertTrue(sym_last.is_constant)
    self.assertEqual(sym_last.constant_value, 2.5)

  def test_for_loop_inside_function(self):
    """Verifies unrolled for-loop inside a function definition."""
    self._compile_code("""
def foo() -> int:
  total = 0
  for i in range(3):
    total = total + i
  return total
""")
    foo_sym = self.module_scope.get_symbol('foo')
    self.assertIsNotNone(foo_sym.value)

  def test_for_loop_list_literal(self):
    """Verifies iterating over a list literal."""
    self._compile_code("""
last = 0
for x in [10, 20, 30]:
  last = x
""")
    sym_x = self.module_scope.get_symbol('x')
    self.assertTrue(sym_x.is_constant)
    self.assertEqual(sym_x.constant_value, 30)

    sym_last = self.module_scope.get_symbol('last')
    self.assertTrue(sym_last.is_constant)
    self.assertEqual(sym_last.constant_value, 30)

  def test_for_loop_nested(self):
    """Verifies nested for-loops compile-time unrolling."""
    self._compile_code("""
last_i = 0
last_j = 0
for i in [1, 2]:
  for j in [10, 20]:
    last_i = i
    last_j = j
""")
    sym_i = self.module_scope.get_symbol('last_i')
    self.assertEqual(sym_i.constant_value, 2)
    sym_j = self.module_scope.get_symbol('last_j')
    self.assertEqual(sym_j.constant_value, 20)

  def test_for_loop_nested_unpacking(self):
    """Verifies nested tuple unpacking in loop target."""
    self._compile_code("""
for a, (b, c) in [(1, (2, 3)), (4, (5, 6))]:
  pass
""")
    sym_a = self.module_scope.get_symbol('a')
    self.assertEqual(sym_a.constant_value, 4)
    sym_b = self.module_scope.get_symbol('b')
    self.assertEqual(sym_b.constant_value, 5)
    sym_c = self.module_scope.get_symbol('c')
    self.assertEqual(sym_c.constant_value, 6)

  def test_for_loop_non_iterable_raises(self):
    """Verifies iterating over a non-iterable constant raises ValueError."""
    with self.assertRaisesRegex(ValueError, 'not iterable'):
      self._compile_code("""
for x in 42:
  pass
""")

  def test_for_loop_range_multi_arg(self):
    """Verifies range with start/stop and negative step."""
    self._compile_code("""
last_val = 0
for x in range(1, 5):
  last_val = x

rev_val = 0
for y in range(5, 0, -1):
  rev_val = y
""")
    sym_last = self.module_scope.get_symbol('last_val')
    self.assertTrue(sym_last.is_constant)
    self.assertEqual(sym_last.constant_value, 4)

    sym_rev = self.module_scope.get_symbol('rev_val')
    self.assertTrue(sym_rev.is_constant)
    self.assertEqual(sym_rev.constant_value, 1)

  def test_for_loop_range_sum(self):
    """Verifies accumulating a sum over range(4)."""
    self._compile_code("""
total = 0
for i in range(4):
  total = total + i
""")
    sym_i = self.module_scope.get_symbol('i')
    self.assertTrue(sym_i.is_constant)
    self.assertEqual(sym_i.constant_value, 3)

    sym_total = self.module_scope.get_symbol('total')
    self.assertIsNotNone(sym_total.value)
    binops = [
        op
        for op in self.mlir_module.body.operations
        if op.name == 'clover.binop'
    ]
    self.assertLen(binops, 4)
    self.assertEqual(binops[1].operands[0], binops[0].result)
    self.assertEqual(binops[2].operands[0], binops[1].result)
    self.assertEqual(binops[3].operands[0], binops[2].result)
    self.assertEqual(sym_total.value, binops[3].result)

  def test_for_loop_return_in_loop_raises(self):
    """Verifies `return` inside a compile-time or runtime loop raises ValueError."""
    with self.assertRaisesRegex(
        ValueError, '"return" in a loop is not supported'
    ):
      self._compile_code("""
def foo(items: list[int]) -> int:
  for x in items:
    return x
  return 0
""")
    with self.assertRaisesRegex(
        ValueError, '"return" in a loop is not supported'
    ):
      self._compile_code("""
def bar():
  for x in [1, 2]:
    return
""")

  def test_for_loop_runtime_body_local_leakage_raises(self):
    """Verifies reading a body-local variable after a runtime loop fails."""
    with self.assertRaisesRegex(
        ValueError,
        r'`inner_var` is local to the runtime loop at test\.clover:3 and'
        r' isn\'t available after the loop',
    ):
      self._compile_code("""
def foo(items: list[int]) -> int:
  for x in items:
    if x > 0:
      inner_var = x
    else:
      inner_var = 0
  return inner_var
""")

  def test_for_loop_runtime_carried_state_and_if(self):
    """Verifies multiple carried variables and conditional updates in body."""
    self._compile_code("""
def foo(items: list[int]) -> int:
  count = 0
  ok = True
  total = 0
  for x in items:
    count = count + 1
    if x > 0:
      total = total + x
    else:
      ok = False
  assert ok, "all items must be positive"
  return total + count
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('scf.for', module_ir)
    self.assertIn('scf.if', module_ir)
    self.assertIn('scf.yield', module_ir)

  def test_for_loop_runtime_carried_type_mismatch_raises(self):
    """Verifies changing the type of a carried variable raises ValueError."""
    with self.assertRaisesRegex(ValueError, 'Type mismatch'):
      self._compile_code("""
def foo(items: list[int]):
  acc = 0
  for x in items:
    acc = "wrong"
""")
    with self.assertRaisesRegex(
        ValueError, 'Type mismatch for loop-carried symbol acc'
    ):
      self._compile_code("""
def bar(items: list[int]):
  acc = 0
  for x in items:
    acc: str = "wrong"
""")

  def test_for_loop_runtime_destructuring_target_raises(self):
    """Verifies tuple unpacking on a runtime loop target raises ValueError."""
    with self.assertRaisesRegex(
        ValueError, 'Runtime for loop target must be a single variable name'
    ):
      self._compile_code("""
def foo(items: list[int]):
  for a, b in items:
    pass
""")

  def test_for_loop_runtime_nested(self):
    """Verifies runtime loops nested inside runtime and compile-time loops."""
    self._compile_code("""
def foo(xs: list[int], ys: list[int]) -> int:
  acc = 0
  for factor in [1, 2]:
    for x in xs:
      for y in ys:
        acc = acc + factor * (x + y)
  return acc
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertEqual(module_ir.count('scf.for'), 4)

  def test_for_loop_runtime_nested_function_does_not_clobber_outer_local(self):
    """Runtime loop target in a nested `def` does not poison enclosing `def`'s local."""
    self._compile_code("""
def outer(items: list[int]) -> int:
  x = 1
  def inner(ys: list[int]) -> int:
    for x in ys:
      pass
    return 0
  return x + inner(items)
""")
    self.assertTrue(self.mlir_module.operation.verify())

  def test_for_loop_runtime_nested_reuses_outer_variable_as_inner_target(self):
    """Inner runtime loop target reusing an outer variable name is local to the inner loop."""
    self._compile_code("""
def foo(xs: list[int], ys: list[int]) -> int:
  y = 0
  for x in xs:
    for y in ys:
      pass
  return 0

def bar(xs: list[int], ys: list[int]) -> int:
  y = 0
  for x in xs:
    for y in ys:
      pass
    y = x + 1
  return y
""")
    self.assertTrue(self.mlir_module.operation.verify())
    with self.assertRaisesRegex(
        ValueError,
        r'`k` is local to the runtime loop at test\.clover:3 and isn\'t'
        r' available after the loop',
    ):
      self._compile_code("""
def baz(xs: list[int]) -> int:
  for x in xs:
    for k in [1, 2]:
      pass
  return k
""")
    with self.assertRaisesRegex(
        ValueError,
        r'`k` is local to the runtime loop at test\.clover:4 and isn\'t'
        r' available after the loop',
    ):
      self._compile_code("""
def qux(xs: list[int]) -> int:
  k = 10
  for x in xs:
    for k in [1, 2]:
      pass
  return k
""")

  def test_for_loop_runtime_non_carriable_outer_local_raises(self):
    """Reassigning a non-carriable outer function-local symbol in a runtime loop raises."""
    with self.assertRaisesRegex(
        ValueError,
        r'Cannot reassign outer local function `helper` inside a runtime loop:'
        r' local functions cannot be loop-carried',
    ):
      self._compile_code("""
def foo(items: list[int]):
  def helper(v: int) -> int:
    return v
  for x in items:
    helper = x
""")
    with self.assertRaisesRegex(
        ValueError,
        r'Cannot reassign outer local symbol `pair` of type `Any` inside a'
        r' runtime loop: compile-time-only values with no SSA representation'
        r' cannot be loop-carried',
    ):
      self._compile_code("""
def bar(items: list[int]):
  for pair in [(1, 2)]:
    for x in items:
      pair = x
""")
    # Module-scope globals remain body-local when assigned in a runtime loop.
    self._compile_code("""
GLOBAL_CONST = 42

def baz(items: list[int]) -> int:
  for x in items:
    GLOBAL_CONST = x
  return 0
""")
    self.assertTrue(self.mlir_module.operation.verify())

  def test_for_loop_runtime_non_iterable_raises(self):
    """Verifies iterating over a non-list runtime value raises ValueError."""
    with self.assertRaisesRegex(ValueError, 'not iterable'):
      self._compile_code("""
def foo(n: int):
  for x in n:
    pass
""")

  def test_for_loop_runtime_range(self):
    """Verifies `range(stop)`, `range(start, stop)`, and constant step."""
    self._compile_code("""
def foo(start: int, stop: int) -> int:
  acc = 0
  for i in range(stop):
    acc = acc + i
  for j in range(start, stop):
    acc = acc + j
  for k in range(start, stop, 2):
    acc = acc + k
  return acc
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertEqual(module_ir.count('scf.for'), 3)
    self.assertNotIn('@range', module_ir)

  def test_for_loop_runtime_range_invalid_step_raises(self):
    """Verifies zero or runtime `range` steps raise ValueError."""
    for bad_step in ('0', 'step'):
      with self.subTest(bad_step=bad_step):
        with self.assertRaisesRegex(
            ValueError,
            r'Runtime range\(\) step must be a non-zero compile-time constant',
        ):
          self._compile_code(f"""
def foo(stop: int, step: int):
  for i in range(0, stop, {bad_step}):
    pass
""")

  def test_for_loop_runtime_range_negative_step(self):
    """Verifies runtime range() with negative compile-time step succeeds."""
    self._compile_code("""
def foo(n: int) -> int:
  acc = 0
  for i in range(n, 0, -1):
    acc = acc + i
  for j in range(n, 1, -2):
    acc = acc + j
  assert all(x > 0 for x in range(n, 0, -1)), "all positive"
  return acc
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('scf.for', module_ir)

  def test_for_loop_runtime_sequence_iteration(self):
    """Verifies iterating over a runtime sequence lowers to `scf.for`."""
    self._compile_code("""
def foo(items: list[int]):
  for x in items:
    assert x > 0, "positive"
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('scf.for', module_ir)
    self.assertIn('clover.get_element', module_ir)
    self.assertIn('clover.assert_', module_ir)

  def test_for_loop_runtime_target_leakage_raises(self):
    """Verifies reading the loop target after a runtime loop fails."""
    with self.assertRaisesRegex(
        ValueError,
        r'`x` is the target of the runtime loop at test\.clover:3 and isn\'t'
        r' available after the loop',
    ):
      self._compile_code("""
def foo(items: list[int]) -> int:
  for x in items:
    pass
  return x
""")
    with self.assertRaisesRegex(
        ValueError,
        r'`x` is the target of the runtime loop at test\.clover:4 and isn\'t'
        r' available after the loop',
    ):
      self._compile_code("""
def bar(items: list[int]) -> int:
  x = 10
  for x in items:
    pass
  return x
""")
    with self.assertRaisesRegex(
        ValueError,
        r'`x` is the target of the runtime loop at test\.clover:5 and isn\'t'
        r' available after the loop',
    ):
      self._compile_code("""
def baz(items: list[int], cond: bool) -> int:
  x = 10
  if cond:
    for x in items:
      pass
    y = x
  return 0
""")

  def test_for_loop_string_iteration(self):
    """Verifies iterating over a list of strings and over a string literal."""
    self._compile_code("""
last_str = ""
for s in ["a", "b"]:
  last_str = s

last_ch = ""
for ch in "abc":
  last_ch = ch
""")
    sym_s = self.module_scope.get_symbol('last_str')
    self.assertTrue(sym_s.is_constant)
    self.assertEqual(sym_s.constant_value, 'b')

    sym_ch = self.module_scope.get_symbol('last_ch')
    self.assertTrue(sym_ch.is_constant)
    self.assertEqual(sym_ch.constant_value, 'c')

  def test_for_loop_tuple_unpacking(self):
    """Verifies tuple unpacking in loop target."""
    self._compile_code("""
for a, b in [(1, 2), (3, 4)]:
  pass
""")
    sym_a = self.module_scope.get_symbol('a')
    self.assertTrue(sym_a.is_constant)
    self.assertEqual(sym_a.constant_value, 3)

    sym_b = self.module_scope.get_symbol('b')
    self.assertTrue(sym_b.is_constant)
    self.assertEqual(sym_b.constant_value, 4)

  def test_for_loop_unpack_length_mismatch_raises(self):
    """Verifies unpacking length mismatch raises ValueError."""
    with self.assertRaisesRegex(ValueError, 'Cannot unpack'):
      self._compile_code("""
for a, b in [(1, 2, 3)]:
  pass
""")

  def test_for_loop_variable_leakage(self):
    """Verifies variables assigned inside loop body leak into enclosing scope."""
    self._compile_code("""
for k in [1, 2]:
  inner_var = k
""")
    sym_k = self.module_scope.get_symbol('k')
    self.assertTrue(sym_k.is_constant)
    self.assertEqual(sym_k.constant_value, 2)

    sym_inner = self.module_scope.get_symbol('inner_var')
    self.assertTrue(sym_inner.is_constant)
    self.assertEqual(sym_inner.constant_value, 2)

  def test_bool_op_comptime_evaluates_and(self):
    """Verifies that a constant `and` evaluates at compile time to a literal."""
    self._compile_code("""
def foo() -> bool:
  return True and False and True
""")
    module_ir = str(self.mlir_module)
    self.assertEqual(module_ir.count('clover.binop'), 0)
    self.assertIn('clover.literal', module_ir)

  def test_bool_op_comptime_evaluates_or(self):
    """Verifies that a constant `or` evaluates at compile time to a literal."""
    self._compile_code("""
def foo() -> bool:
  return False or True or False
""")
    module_ir = str(self.mlir_module)
    self.assertEqual(module_ir.count('clover.binop'), 0)
    self.assertIn('clover.literal', module_ir)

  def test_bool_op_comptime_scope_constants(self):
    """Verifies that boolean and unary operations propagate constant_value."""
    self._compile_code("""
x = True
y = False
z = not y
w = x and z
""")
    sym_z = self.module_scope.get_symbol('z')
    self.assertTrue(sym_z.is_constant)
    self.assertIs(sym_z.constant_value, True)

    sym_w = self.module_scope.get_symbol('w')
    self.assertTrue(sym_w.is_constant)
    self.assertIs(sym_w.constant_value, True)

  def test_bool_op_folds_all_and_operands(self):
    """Verifies that a 3-term `and` folds every operand, not just the first two."""
    self._compile_code("""
def foo(a: bool, b: bool, c: bool) -> bool:
  return a and b and c
""")
    module_ir = str(self.mlir_module)
    # A 3-term `and` must lower to a left-associative chain of two binops.
    self.assertEqual(module_ir.count('clover.binop'), 2)
    # Every block argument must be consumed by the chain.
    self.assertEqual(module_ir.count('%arg2'), 2)

  def test_bool_op_folds_all_or_operands(self):
    """Verifies that a 4-term `or` folds every operand, not just the first two."""
    self._compile_code("""
def foo(a: bool, b: bool, c: bool, d: bool) -> bool:
  return a or b or c or d
""")
    module_ir = str(self.mlir_module)
    # A 4-term `or` must lower to a left-associative chain of three binops.
    self.assertEqual(module_ir.count('clover.binop'), 3)
    self.assertEqual(module_ir.count('%arg3'), 2)

  def test_unary_op_comptime_evaluates_not(self):
    """Verifies that a constant `not` evaluates at compile time to a literal."""
    self._compile_code("""
def foo() -> bool:
  return not False
""")
    module_ir = str(self.mlir_module)
    self.assertEqual(module_ir.count('clover.unaryop'), 0)
    self.assertIn('clover.literal', module_ir)

  def test_chained_comparison_reduces_with_logical_and(self):
    """Verifies `a < b < c` reduces with LOGICAL_AND, not bitwise BITAND.

    BITAND has no Z3 lowering, so reducing chains with it made every chained
    comparison unrepresentable in the Z3 backend.
    """
    self._compile_code("""
def foo(a: int, b: int, c: int) -> bool:
  return a < b < c
""")
    module_ir = str(self.mlir_module)
    self.assertIn(
        f'kind = {clover_attrs.BinOpKind.LOGICAL_AND.value} : i32', module_ir
    )
    self.assertNotIn(
        f'kind = {clover_attrs.BinOpKind.BITAND.value} : i32', module_ir
    )

  def test_bitwise_and_or_xor_compile(self):
    """Verifies `&`, `|`, and `^` compile to `BITAND`, `BITOR`, and `BITXOR`."""
    self._compile_code("""
def foo(a: int, b: int) -> int:
  return (a & b) | (a ^ b)
""")
    module_ir = str(self.mlir_module)
    self.assertIn(
        f'kind = {clover_attrs.BinOpKind.BITAND.value} : i32', module_ir
    )
    self.assertIn(
        f'kind = {clover_attrs.BinOpKind.BITOR.value} : i32', module_ir
    )
    self.assertIn(
        f'kind = {clover_attrs.BinOpKind.BITXOR.value} : i32', module_ir
    )

  def test_bitwise_shift_operators_rejected(self):
    """Verifies bitwise shift operators (`<<`, `>>`) are rejected by the frontend."""
    for expr in ('a << b', 'a >> b'):
      with self.subTest(expr=expr):
        with self.assertRaisesRegex(ValueError, 'Bitwise operator'):
          self._compile_code(f"""
def foo_{abs(hash(expr))}(a: int, b: int) -> int:
  return {expr}
""")

  def test_pow_unrolls_to_multiplication(self):
    """`x ** k` must become a chain of `MUL`s."""
    self._compile_code("""
def foo(a: int) -> int:
  return a ** 3
""")
    module_ir = str(self.mlir_module)
    # Square-and-multiply: `a**3` is `a * (a * a)`, i.e. two multiplications.
    self.assertEqual(module_ir.count('clover.binop'), 2)
    self.assertEqual(
        module_ir.count(f'kind = {clover_attrs.BinOpKind.MUL.value} : i32'), 2
    )

  def test_pow_uses_square_and_multiply(self):
    """The unroll must be logarithmic, not linear, in the exponent."""
    self._compile_code("""
def foo(a: int) -> int:
  return a ** 8
""")
    module_ir = str(self.mlir_module)
    # `a**8` is three squarings, not seven multiplications.
    self.assertEqual(module_ir.count('clover.binop'), 3)

  def test_pow_zero_exponent_is_one(self):
    """`x ** 0` is 1, with no arithmetic emitted at all."""
    self._compile_code("""
def foo(a: int) -> int:
  return a ** 0
""")
    module_ir = str(self.mlir_module)
    self.assertNotIn('clover.binop', module_ir)
    self.assertIn('value = 1 : si64', module_ir)

  def test_pow_one_exponent_is_identity(self):
    """`x ** 1` is `x`, with no arithmetic emitted at all."""
    self._compile_code("""
def foo(a: int) -> int:
  return a ** 1
""")
    self.assertNotIn('clover.binop', str(self.mlir_module))

  def test_pow_negative_exponent_rejected(self):
    """A negative exponent changes Python's result *type*, so it is rejected.

    `2 ** -1` is the float `0.5` in Python, but Clover types the result as
    `int` and has no float literals to express it with. The backends then
    disagree: C++ truncates to `0`, while Z3 produces a Real `0.5` that makes
    every integer equality assertion unsatisfiable.
    """
    with self.assertRaisesRegex(ValueError, 'negative exponent'):
      self._compile_code("""
def foo(a: int) -> int:
  return a ** -1
""")

  def test_pow_non_constant_exponent_rejected(self):
    """A runtime exponent cannot be unrolled, so it is rejected."""
    with self.assertRaisesRegex(ValueError, 'compile-time constant'):
      self._compile_code("""
def foo(a: int, b: int) -> int:
  return a ** b
""")

  def test_pow_constant_folded(self):
    """`k ** n` with constant base and exponent folds to a constant literal."""
    self._compile_code("""
def foo() -> int:
  a = 2 ** 10
  b = (-2) ** 3
  c = 2 ** 0
  return a + b + c
""")
    module_ir = str(self.mlir_module)
    self.assertIn('value = 1024 : si64', module_ir)
    self.assertIn('value = -8 : si64', module_ir)
    self.assertIn('value = 1 : si64', module_ir)
    # Only the two additions in `a + b + c` should be clover.binop.
    self.assertEqual(module_ir.count('clover.binop'), 2)
    self.assertEqual(
        module_ir.count(f'kind = {clover_attrs.BinOpKind.ADD.value} : i32'), 2
    )

  def test_pow_integer_range_overflow_rejected(self):
    """Exponentiation overflowing the integer type range is rejected."""
    with self.assertRaisesRegex(ValueError, r'out of range for type si64'):
      self._compile_code("""
def foo() -> int:
  return 2 ** 63
""")

  def test_module_level_negative_pow_constant_folded(self):
    """Module-level `-(2**31)` folds into a literal with no `get_global_symbol`."""
    self._compile_code("""
INT32_MIN = -(2**31)

def foo(x: si64):
  assert x != INT32_MIN, "x must not be INT32_MIN"
""")
    module_ir = str(self.mlir_module)
    self.assertNotIn('clover.get_global_symbol', module_ir)
    self.assertIn('value = -2147483648 : si64', module_ir)

  def test_module_level_non_constant_value_rejected(self):
    """A module-level value without a constant value is rejected when referenced."""
    with self.assertRaisesRegex(
        ValueError,
        r'Module-level value `X` must be a compile-time constant',
    ):
      self._compile_code("""
def helper(x: si64) -> si64:
  return x + 1

X = helper(42)

def foo(y: si64):
  assert y == X, "y must equal X"
""")

  def test_all_unrolls_to_logical_and_chain(self):
    """`all([a, b, c])` folds into two `LOGICAL_AND`s, with no `clover.call`."""
    self._compile_code("""
def foo(a: bool, b: bool, c: bool) -> bool:
  return all([a, b, c])
""")
    module_ir = str(self.mlir_module)
    self.assertNotIn('clover.call', module_ir)
    # No `clover.list` either: the elements are consumed directly.
    self.assertNotIn('clover.list"', module_ir)
    self.assertEqual(module_ir.count('clover.binop'), 2)
    self.assertEqual(
        module_ir.count(
            f'kind = {clover_attrs.BinOpKind.LOGICAL_AND.value} : i32'
        ),
        2,
    )

  def test_any_unrolls_to_logical_or_chain(self):
    """`any([a, b, c])` folds into two `LOGICAL_OR`s."""
    self._compile_code("""
def foo(a: bool, b: bool, c: bool) -> bool:
  return any([a, b, c])
""")
    module_ir = str(self.mlir_module)
    self.assertNotIn('clover.call', module_ir)
    self.assertEqual(
        module_ir.count(
            f'kind = {clover_attrs.BinOpKind.LOGICAL_OR.value} : i32'
        ),
        2,
    )

  def test_all_of_singleton_emits_no_binop(self):
    """A one-element reduction is just the element."""
    self._compile_code("""
def foo(a: bool) -> bool:
  return all([a])
""")
    self.assertNotIn('clover.binop', str(self.mlir_module))

  def test_all_of_empty_list_is_vacuously_true(self):
    """`all([]) == True`, matching Python.

    The empty case never reaches element-type inference:
    `resolve_list_elements_and_type` short-circuits an empty list literal
    before it can hit the `UnresolvedListType` diagnostic, and
    `reduce_booleans` then emits the identity for a zero-length sequence.
    """
    self._compile_code("""
def foo() -> bool:
  return all([])
""")
    module_ir = str(self.mlir_module)
    self.assertNotIn('clover.binop', module_ir)
    self.assertIn('value = true', module_ir)

  def test_any_of_empty_list_is_vacuously_false(self):
    """`any([]) == False`, matching Python."""
    self._compile_code("""
def foo() -> bool:
  return any([])
""")
    module_ir = str(self.mlir_module)
    self.assertNotIn('clover.binop', module_ir)
    self.assertIn('value = false', module_ir)

  def test_all_accepts_a_list_symbol(self):
    """The argument may be a named static list, not just a literal."""
    self._compile_code("""
def foo(a: bool, b: bool) -> bool:
  xs = [a, b]
  return all(xs)
""")
    module_ir = str(self.mlir_module)
    self.assertEqual(
        module_ir.count(
            f'kind = {clover_attrs.BinOpKind.LOGICAL_AND.value} : i32'
        ),
        1,
    )

  def test_all_any_accepts_tuple_and_set_literals(self):
    """`all((a, b))` and `any({c, d})` fold into logical operations."""
    self._compile_code("""
def foo(x: int) -> bool:
  return all((x > 0, x < 10)) and any({x == 1, x == 2})
""")
    module_ir = str(self.mlir_module)
    self.assertNotIn('clover.call', module_ir)
    self.assertIn('clover.compare', module_ir)
    self.assertIn('clover.binop', module_ir)

  def test_all_rejects_non_boolean_elements(self):
    """Clover has no truthiness, so `all([1, 2])` is an error."""
    with self.assertRaisesRegex(ValueError, r'all\(\) requires a list of bool'):
      self._compile_code("""
def foo() -> bool:
  return all([1, 2])
""")

  def test_all_rejects_a_runtime_length_sequence(self):
    """A runtime-length sequence cannot be unrolled, and says so.

    The diagnostic must name `all()`, not the `in` operator, even though both
    share the underlying static-list resolver.
    """
    with self.assertRaisesRegex(ValueError, r'Unsupported operand for all\(\)'):
      self._compile_code("""
def foo(t: tensor) -> bool:
  return all(t.shape)
""")

  def test_all_and_any_constant_fold_when_all_elements_are_constants(self):
    """Multi-element constant lists fold at compile time without emitting binops."""
    self._compile_code("""
def foo() -> bool:
  return not all([True, True]) or any([False, False])
""")
    module_ir = str(self.mlir_module)
    self.assertNotIn('clover.binop', module_ir)
    self.assertNotIn('clover.unaryop', module_ir)

  def test_all_and_any_generator_over_comptime_sequence_unrolls(self):
    """Generators over compile-time sequences keep going through `reduce_booleans`."""
    self._compile_code("""
def foo(a: int) -> bool:
  return (
      all(a + k > 0 for k in [1, 2, 3])
      or any(i == 9 for i in range(2))
      or all(a + lo < hi for lo, hi in [(1, 2), (3, 4)])
      or not all(x > 0 for x in [])
  )
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertNotIn('scf.for', module_ir)
    self.assertEqual(
        module_ir.count(
            f'kind = {clover_attrs.BinOpKind.LOGICAL_AND.value} : i32'
        ),
        3,
    )

  def test_all_and_any_generator_over_runtime_sequence_emits_scf_for(self):
    """Generators over runtime sequences and runtime `range` desugar to `scf.for`."""
    self._compile_code("""
def foo(t: tensor, ys: list[int], stop: int) -> bool:
  assert t.shape is not None, 'ranked'
  return (
      all(d > 0 for d in t.shape)
      and any(d == 1 for d in t.shape)
      and all(t.shape[i] > 0 for i in range(stop))
      and all(any(d == y for y in ys) for d in t.shape)
  )
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertEqual(module_ir.count('scf.for'), 5)
    self.assertIn('value = true', module_ir)
    self.assertIn('value = false', module_ir)

  def test_all_and_any_generator_target_does_not_leak_and_rejects_bad_clauses(
      self,
  ):
    """Generator targets stay scoped and invalid generator clauses raise ValueError."""
    with self.assertRaisesRegex(
        ValueError,
        r"`d` is the target of the runtime loop at .*:3 and isn't available"
        r' after the loop',
    ):
      self._compile_code("""
def foo(xs: list[int]) -> int:
  ok = all(d > 0 for d in xs)
  assert ok, 'ok'
  return d
""")
    for bad_expr, pattern in (
        (
            'all(d + 1 for d in xs)',
            r'all\(\) requires a list of bool, but got a list of si64',
        ),
        (
            'all(k + 1 for k in [1, 2])',
            r'all\(\) requires a list of bool, but got a list of si64',
        ),
        (
            'all((d and True) for d in xs)',
            r'Boolean operator requires bool operands, but got si64',
        ),
        (
            'all(x == y for x in xs for y in xs)',
            r'all\(\) generator expression supports only a single "for" clause',
        ),
        (
            'any(x > 0 for x in xs if x != 1)',
            r'Generator "if" filters are not supported in any\(\)',
        ),
        (
            'all(x > 0 for x in 42)',
            r'For loop iterator is not iterable: int',
        ),
        (
            'all(x > 0 for x in len(xs))',
            r'For loop iterator is not iterable: si64',
        ),
        (
            'all(len(x) > 0 for x in [[]])',
            r'Cannot infer element type of empty list literal',
        ),
        (
            'all(a < b for a, b in xs)',
            r'Runtime for loop target must be a single variable name',
        ),
    ):
      with self.subTest(bad_expr=bad_expr):
        with self.assertRaisesRegex(ValueError, pattern):
          self._compile_code(f"""
def bar(xs: list[int]) -> bool:
  return {bad_expr}
""")

  def test_boolop_rejects_non_boolean_operands(self):
    """`and` and `or` require `bool` operands and reject non-boolean values."""
    for expr in ('x and True', 'True or x'):
      with self.subTest(expr=expr):
        with self.assertRaisesRegex(
            ValueError,
            r'Boolean operator requires bool operands, but got si64',
        ):
          self._compile_code(f"""
def foo(x: int) -> bool:
  return {expr}
""")

  def test_list_of_int_builtins_are_si64(self):
    """A builtin list of ints must agree with the rest of the frontend.

    `int` annotations, integer literals and `len()` all concretize to `si64`.
    While a tensor shape's elements (and `range()`'s) were signless `i64`
    instead, merely returning `t.shape` from a function annotated
    `-> list[int]` emitted a `func.return` of `!clover.list<i64>` from a
    function *declared* to return `!clover.list<si64>`, which `clover-opt`
    rejects: "type of return operand 0 ('i64') doesn't match function result
    type ('si64')".
    """
    self._compile_code("""
def dims(t: tensor) -> list[int]:
  assert t.shape is not None, 'ranked'
  return t.shape
""")
    module_ir = str(self.mlir_module)
    self.assertIn(
        '{name = "shape", type = !clover.optional<!clover.list<si64>>}',
        module_ir,
    )
    self.assertIn('(si64) -> !clover.list<si64>, sym_name = "range"', module_ir)
    self.assertRegex(
        module_ir, r'"func\.return"\(%\d+\) : \(!clover\.list<si64>\) -> \(\)'
    )

  def test_subscript_constant_index(self):
    """`xs[1]` lowers to a `clover.get_element` with a literal index."""
    self._compile_code("""
def foo(a: int, b: int) -> int:
  xs = [a, b]
  return xs[1]
""")
    module_ir = str(self.mlir_module)
    self.assertIn('clover.get_element', module_ir)
    # The index is materialized as a literal, not computed from `len`.
    self.assertNotIn('callee = @len', module_ir)

  def test_subscript_negative_index_on_static_list_is_folded(self):
    """A negative index into a known-length list becomes a literal.

    `xs[-1]` on a two-element list is `xs[1]`, and there is no reason to make
    the backends compute `len(xs) - 1` for something the frontend already
    knows.
    """
    self._compile_code("""
def foo(a: int, b: int) -> int:
  xs = [a, b]
  return xs[-1]
""")
    module_ir = str(self.mlir_module)
    self.assertIn('clover.get_element', module_ir)
    self.assertNotIn('callee = @len', module_ir)
    self.assertNotIn('clover.binop', module_ir)

  def test_subscript_negative_index_on_runtime_length_list(self):
    """`t.shape[-1]` becomes `shape[len(shape) + -1]`.

    A tensor's rank is not known until runtime, so the only way to express a
    negative index is to have the backend compute it. Both backends already
    lower `len` and `binop{ADD}`.
    """
    self._compile_code("""
def foo(t: tensor) -> int:
  assert t.shape is not None, 'ranked'
  return t.shape[-1]
""")
    module_ir = str(self.mlir_module)
    self.assertIn('clover.get_element', module_ir)
    self.assertIn('callee = @len', module_ir)
    self.assertIn(f'kind = {clover_attrs.BinOpKind.ADD.value} : i32', module_ir)

  def test_subscript_index_past_the_end_is_rejected(self):
    """A statically-provable overrun is a compile-time error, not a crash."""
    with self.assertRaisesRegex(ValueError, 'index 2 is out of range'):
      self._compile_code("""
def foo(a: int, b: int) -> int:
  xs = [a, b]
  return xs[2]
""")

  def test_subscript_index_before_the_start_is_rejected(self):
    """The same holds for a negative index that underruns the list."""
    with self.assertRaisesRegex(ValueError, 'index -3 is out of range'):
      self._compile_code("""
def foo(a: int, b: int) -> int:
  xs = [a, b]
  return xs[-3]
""")

  def test_subscript_of_empty_list_is_rejected(self):
    """An empty list has no valid index at all."""
    with self.assertRaisesRegex(ValueError, 'index 0 is out of range'):
      self._compile_code("""
def foo() -> int:
  xs: list[int] = []
  return xs[0]
""")

  def test_subscript_of_unannotated_empty_list_is_rejected(self):
    """`[][0]` and `[[]][0]` report the empty-list diagnostic instead of crashing."""
    for expr in ('[][0]', '[[]][0]'):
      with self.subTest(expr=expr):
        with self.assertRaisesRegex(
            ValueError, 'Cannot infer element type of empty list literal'
        ):
          self._compile_code(f"""
def foo() -> int:
  return {expr}
""")

  def test_subscript_of_range_is_bounds_checked_and_folded(self):
    """`range(N)` has a statically known length for bounds checking and folding."""
    self._compile_code("""
def foo() -> int:
  return range(6)[-1]
""")
    module_ir = str(self.mlir_module)
    self.assertIn('clover.get_element', module_ir)
    self.assertNotIn('callee = @len', module_ir)
    self.assertIn('value = 5 : si64', module_ir)

    with self.assertRaisesRegex(ValueError, 'index 6 is out of range'):
      self._compile_code("""
def bar() -> int:
  return range(6)[6]
""")

  def test_subscript_comptime_eval_in_range_and_index(self):
    """Constant list elements and arithmetic expressions fold at compile time."""
    self._compile_code("""
DIMS = [2, 4, 8]

def foo(a: int, b: int, c: int) -> int:
  xs = [a, b, c]
  ys = range(DIMS[0])
  return xs[1 + 1] + ys[-1] + (a ** DIMS[0])
""")
    module_ir = str(self.mlir_module)
    self.assertIn('clover.get_element', module_ir)
    self.assertNotIn('callee = @len', module_ir)

    with self.assertRaisesRegex(ValueError, 'index 3 is out of range'):
      self._compile_code("""
def bar(a: int, b: int, c: int) -> int:
  xs = [a, b, c]
  return xs[1 + 2]
""")

  def test_subscript_with_runtime_index(self):
    """A runtime integer index lowers directly to `clover.get_element`."""
    self._compile_code("""
def foo(t: tensor, i: int) -> int:
  assert t.shape is not None, 'ranked'
  return t.shape[i]
""")
    module_ir = str(self.mlir_module)
    self.assertIn('clover.get_element', module_ir)
    self.assertNotIn('callee = @len', module_ir)

  def test_subscript_with_non_integer_index_is_rejected(self):
    """Only integer expressions may be used as list indices."""
    for index_expr, bad_type in (('True', 'bool'), ('"0"', 'str')):
      with self.subTest(index_expr=index_expr):
        with self.assertRaisesRegex(
            ValueError, f'List index must be an integer, got {bad_type}'
        ):
          self._compile_code(f"""
def foo(t: tensor) -> int:
  assert t.shape is not None, 'ranked'
  return t.shape[{index_expr}]
""")

  def test_subscript_slice_and_list_equality(self):
    """Contiguous list slices lower to `clover.slice` and support `==` / `!=`."""
    self._compile_code("""
def leading_dims_match(a: tensor, b: tensor, i: i32, j: int) -> bool:
  assert a.shape is not None and b.shape is not None, 'ranked'
  xs = [10, 20, 30, 40]
  sub = xs[1:-1]
  tail = a.shape[i:]
  window = b.shape[i:j:1]
  return (
      a.shape[:-3] == b.shape[:-3]
      and tail != window
      and sub[-1] == 30
  )
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn(
        '(!clover.list<si64>, si64, si64) -> !clover.list<si64>',
        module_ir,
    )
    self.assertIn('(!clover.list<si64>, !clover.list<si64>) -> i1', module_ir)

  def test_subscript_slice_invalid_step_or_bound_is_rejected(self):
    """Non-unit slice steps and non-integer slice bounds are rejected."""
    for expr, err in (
        (
            't.shape[::2]',
            'Slice step must be omitted or the compile-time constant 1',
        ),
        (
            't.shape[::-1]',
            'Slice step must be omitted or the compile-time constant 1',
        ),
        (
            't.shape[::k]',
            'Slice step must be omitted or the compile-time constant 1',
        ),
        ('t.shape[True:]', 'Slice index must be an integer, got bool'),
        ('t.shape[:"end"]', 'Slice index must be an integer, got str'),
        ('t.shape[::True]', 'Slice step must be an integer, got bool'),
    ):
      with self.subTest(expr=expr):
        with self.assertRaisesRegex(ValueError, err):
          self._compile_code(f"""
def foo(t: tensor, k: int) -> list[int]:
  assert t.shape is not None, 'ranked'
  return {expr}
""")

  def test_list_ordering_comparison_is_rejected(self):
    """Only `==` and `!=` are supported on lists; `<, <=, >, >=` are rejected."""
    for op in ('<', '<=', '>', '>='):
      with self.subTest(op=op):
        with self.assertRaisesRegex(
            ValueError, 'Ordering comparisons.*are not supported on lists'
        ):
          self._compile_code(f"""
def foo(a: tensor, b: tensor) -> bool:
  assert a.shape is not None and b.shape is not None, 'ranked'
  return a.shape {op} b.shape
""")

  def test_subscript_of_a_non_list_is_rejected(self):
    """Only lists are indexable."""
    with self.assertRaisesRegex(ValueError, 'only lists support indexing'):
      self._compile_code("""
def foo(a: int) -> int:
  return a[0]
""")

  def test_mixed_width_integer_comparison_widens_to_si64(self):
    """A shape extent (`int` / `si64`) must be comparable with an `i32` attribute."""
    self._compile_code("""
def foo(t: tensor, narrow: i32, wide: si64) -> bool:
  assert t.shape is not None, 'ranked'
  return t.shape[0] < narrow and narrow < wide
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    # `narrow` is widened once to `si64` at parameter entry and reused across
    # both comparisons; `t.shape[0]` (`int`) and `wide` (`si64`) are already
    # `si64`.
    self.assertEqual(module_ir.count('clover.cast'), 1)
    self.assertEqual(module_ir.count('clover.compare'), 3)

  def test_mixed_width_integer_arithmetic_widens_to_si64(self):
    """`dim % block_size` pairs an `int`/`si64` extent with an `i32` attribute."""
    self._compile_code("""
def foo(wide: int, narrow: i32) -> int:
  return wide % narrow
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertEqual(module_ir.count('clover.cast'), 1)
    self.assertIn('(si64, si64) -> si64', module_ir)

  def test_signless_i64_reconciles_with_si64_while_int_and_si64_need_no_cast(
      self,
  ):
    """`int` and `si64` share an MLIR type; `i64` widens to `si64` to satisfy `AllTypesMatch`."""
    self._compile_code("""
def foo(a: int, b: si64, c: i64) -> bool:
  return (a + b) < c
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    # `a + b` (`int` + `si64`) emits no `clover.cast`; `c` (`i64`) is cast to
    # `si64` at parameter entry so `clover.compare` receives `(si64, si64)`.
    self.assertEqual(module_ir.count('clover.cast'), 1)

  def test_signed_and_unsigned_narrow_integers_widen_to_si64(self):
    """Narrow signed and unsigned integers (`si32` and `ui32`) both widen losslessly to `si64`."""
    self._compile_code("""
def foo(a: si32, b: ui32) -> bool:
  return a < b
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertEqual(module_ir.count('clover.cast'), 2)
    self.assertIn('(si64, si64) -> i1', module_ir)

  def test_widening_rejects_a_64_bit_unsigned_operand(self):
    """`ui64` is the one Clover integer that `si64` cannot represent.

    Widening it would wrap silently for any value above `INT64_MAX`, so it is
    refused outright rather than modeled wrongly.
    """
    with self.assertRaisesRegex(ValueError, 'ui64.*cannot be widened'):
      self._compile_code("""
def foo(huge: ui64, narrow: i32) -> bool:
  return huge < narrow
""")

  def test_complex_f32_and_quantized_in_cloverc(self):
    """`ComplexF32` in type lists and `isinstance(..., quantized)` compile cleanly."""
    self._compile_code("""
ALLOWED_TYPES = [f32, ComplexF32]

def is_allowed_tensor(t: tensor) -> bool:
  return t.element_type in ALLOWED_TYPES or isinstance(t.element_type, quantized)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('sym_name = "quantized"', module_ir)
    self.assertIn('ComplexF32', self.root_scope.dynamic_types)
    self.assertIn('name = @ComplexF32', module_ir)
    self.assertIn('name = @quantized', module_ir)
    self.assertIn('callee = @isinstance', module_ir)

  def test_complex_generic_type_parameterization(self):
    """`complex[f32]` in type annotations, value lists, and `isinstance` compile cleanly."""
    self._compile_code("""
ALLOWED_TYPES = [f32, complex[f32]]

def check_tensor(t: tensor) -> bool:
  return t.element_type in ALLOWED_TYPES or isinstance(t.element_type, complex) or isinstance(t.element_type, complex[f32])

def helper(x: complex[f32]) -> bool:
  return True
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('complex<f32>', self.root_scope.dynamic_types)
    self.assertIn('name = @"complex<f32>"', module_ir)
    self.assertIn('name = @complex', module_ir)
    self.assertIn('callee = @isinstance', module_ir)

  def test_complex_generic_fstring_folding(self):
    """`f"{complex[f32]}"` folds at compile time to `"complex<f32>"`."""
    self._compile_code("""
def get_msg() -> str:
  return f"{complex[f32]}"
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('"complex<f32>"', module_ir)

  def test_complex_generic_invalid_element_type(self):
    """`complex[str]` and non-concrete `complex[int]` are rejected at compile time."""
    with self.assertRaisesRegex(
        ValueError,
        'Complex element type must be a concrete float or integer type',
    ):
      self._compile_code("""
ALLOWED = [complex[str]]
""")
    with self.assertRaisesRegex(
        ValueError,
        'Complex element type must be a concrete float or integer type',
    ):
      self._compile_code("""
ALLOWED = [complex[int]]
""")

  def test_runtime_list_contains_and_has_static_shape(self):
    """`in` and `not in` on runtime lists (`t.shape`, `list` params) emit `clover.contains`."""
    self._compile_code("""
DYNAMIC_DIM = -9223372036854775807 - 1

def has_static_shape(t: tensor) -> bool:
  return t.shape is not None and DYNAMIC_DIM not in t.shape

def contains_dim(xs: list[int], target: i32) -> bool:
  return target in xs
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertEqual(module_ir.count('clover.contains'), 2)
    self.assertIn('clover.cast', module_ir)

  def test_runtime_list_contains_rejects_mismatched_types(self):
    """`in` on a runtime list rejects incompatible element types."""
    with self.assertRaisesRegex(
        ValueError, 'In operator requires matching operand types'
    ):
      self._compile_code("""
def bad(t: tensor, s: str) -> bool:
  assert t.shape is not None, 'ranked'
  return s in t.shape
""")

    with self.assertRaisesRegex(
        ValueError, 'Unsupported RHS for In operator: expected list'
    ):
      self._compile_code("""
def bad2(x: int, y: int) -> bool:
  return x in y
""")

  def test_in_tuple_literal_membership(self):
    """Verifies `in` and `not in` with tuple literals unroll into equality disjunctions."""
    self._compile_code("""
def foo(x: int) -> bool:
  return x in (1, 2, 3) and x not in (4, 5)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('clover.compare', module_ir)
    self.assertIn('clover.binop', module_ir)
    self.assertIn('clover.unaryop', module_ir)

  def test_in_set_literal_membership(self):
    """Verifies `in` and `not in` with set literals unroll into equality disjunctions."""
    self._compile_code("""
def foo(x: int) -> bool:
  return x in {1, 2, 3} and x not in {4, 5}
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('clover.compare', module_ir)
    self.assertIn('clover.binop', module_ir)
    self.assertIn('clover.unaryop', module_ir)

  def test_in_tuple_and_set_type_literals(self):
    """Verifies `in` and `not in` with type tuple and set literals."""
    self._compile_code("""
def check_type(t: tensor) -> bool:
  return t.element_type in (f32, f16) and t.element_type not in {i32, i64}
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('clover.compare', module_ir)

  def test_in_empty_tuple_literal(self):
    """Verifies `in` and `not in` with empty tuple literal `()`."""
    self._compile_code("""
def foo(x: int) -> bool:
  return x in () or x not in ()
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('clover.literal', module_ir)

  def test_in_tuple_and_set_heterogeneous_elements_raises(self):
    """Verifies heterogeneous elements in tuple and set literals raise ValueError."""
    with self.assertRaisesRegex(ValueError, 'Type mismatch in tuple'):
      self._compile_code("""
def foo(x: int) -> bool:
  return x in (1, "a")
""")
    with self.assertRaisesRegex(ValueError, 'Type mismatch in set'):
      self._compile_code("""
def foo(x: int) -> bool:
  return x in {1, "a"}
""")

  def test_standalone_tuple_and_set_rejected(self):
    """Verifies standalone tuple and set assignments continue to be rejected."""
    with self.assertRaisesRegex(
        ValueError, 'Cannot assign Tuple without an SSA representation'
    ):
      self._compile_code("""
t = (1, 2)
""")
    with self.assertRaisesRegex(ValueError, 'Unsupported AST node: Set'):
      self._compile_code("""
s = {1, 2}
""")

  def test_narrow_integer_member_widens_to_si64(self):
    """Narrow integer struct members (`i32`, etc.) widen to `si64` via `clover.cast`."""
    i32_type = self.root_scope.get_type('i32')
    struct_type = types_mod.StructType('test.MockOp', {'block_size': i32_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )

    self._compile_code("""
import clover

def check_positive_int(x: int) -> bool:
  return x >= 1

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    assert check_positive_int(self.block_size), 'block_size must be positive'
    assert self.block_size * self.block_size >= 1, 'square must be positive'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    # `clover.get_instance_member` retains `i32` on the op itself, then casts
    # to `si64`.
    self.assertIn(
        '{member_name = "block_size"} : (!clover.typeref<test.MockOp>) -> i32',
        module_ir,
    )
    self.assertIn(': (i32) -> si64', module_ir)
    self.assertNotIn(': (i32, i32) -> i32', module_ir)

  def test_local_functions_hoist_and_capture_outer_symbols(self):
    """Local functions inside verifiers and functions hoist and capture `self` and locals."""
    i32_type = self.root_scope.get_type('i32')
    struct_type = types_mod.StructType('test.MockOp', {'block_size': i32_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )

    self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    scale = 2
    def scaled_block(x: int) -> int:
      return x * self.block_size * scale

    def is_valid(x: int) -> bool:
      return scaled_block(x) >= 4

    assert is_valid(3), 'scaled block must be at least 4'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    # Both local functions are hoisted to module level before
    # `verify_test.MockOp`.
    scaled_idx = module_ir.index(
        'sym_name = "_clover_local_verify_test.MockOp__scaled_block"'
    )
    valid_idx = module_ir.index(
        'sym_name = "_clover_local_verify_test.MockOp__is_valid"'
    )
    verify_idx = module_ir.index('sym_name = "verify_test.MockOp"')
    self.assertLess(scaled_idx, valid_idx)
    self.assertLess(valid_idx, verify_idx)
    self.assertIn(
        '{callee = @_clover_local_verify_test.MockOp__scaled_block} :'
        ' (!clover.typeref<test.MockOp>, si64, si64) -> si64',
        module_ir,
    )
    self.assertIn(
        '{callee = @_clover_local_verify_test.MockOp__is_valid} :'
        ' (!clover.typeref<test.MockOp>, si64, si64) -> i1',
        module_ir,
    )

  def test_optional_narrowing_in_if_and_ifexp(self):
    """`is None` / `None is not` narrows `optional[T]` in `if` and `IfExp`."""
    for code in (
        """
def rank_or_zero(t: tensor) -> int:
  if t.shape is None:
    r = 0
  else:
    r = len(t.shape)
  return r
""",
        """
def rank_or_zero_ifexp(t: tensor) -> int:
  return 0 if t.shape is None else len(t.shape)
""",
        """
def rank_or_zero_reversed_none(t: tensor) -> int:
  return len(t.shape) if None is not t.shape else 0
""",
    ):
      self.setUp()
      self._compile_code(code)
      self.assertTrue(self.mlir_module.operation.verify())
      module_ir = str(self.mlir_module)
      self.assertIn(
          '{member_name = "shape"} : (!clover.typeref<tensor>) ->'
          ' !clover.optional<!clover.list<si64>>',
          module_ir,
      )
      self.assertIn(
          '{member_name = "shape"} : (!clover.typeref<tensor>) ->'
          ' !clover.list<si64>',
          module_ir,
      )

  def test_optional_narrowing_in_boolop_and_not(self):
    """`and`, `or`, and `not` propagate optional narrowings across operands."""
    self._compile_code("""
def check_ranks_match_or_unranked(a: tensor, b: tensor) -> bool:
  return a.shape is None or b.shape is None or len(a.shape) == len(b.shape)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertEqual(
        module_ir.count(
            '{member_name = "shape"} : (!clover.typeref<tensor>) ->'
            ' !clover.list<si64>'
        ),
        2,
    )

    self.setUp()
    self._compile_code("""
def first_dim_if_ranked(t: tensor) -> int:
  s = t.shape
  if not (s is None):
    d = s[0]
  else:
    d = -1
  return d
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn(
        '{member_name = "value"} : (!clover.optional<!clover.list<si64>>) ->'
        ' !clover.list<si64>',
        str(self.mlir_module),
    )

  def test_helper_function_narrowing_and_type_meta_rewrap(self):
    """Boolean helpers propagate parameter narrowings and re-wrap `TypeMetaType`."""
    self._compile_code("""
import clover

def is_f32_dtype(dt: type_meta) -> bool:
  return isinstance(dt, f32)

def check_static_f32(t: tensor, u: tensor) -> int:
  assert clover.has_static_shape(t), 'static'
  assert is_f32_dtype(t.element_type) and isinstance(u.element_type, f32), 'f32'
  assert t.element_type == u.element_type, 'same dtype'
  return t.shape[-1]
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn(
        '{member_name = "shape"} : (!clover.typeref<tensor>) ->'
        ' !clover.list<si64>',
        module_ir,
    )

  def test_local_function_does_not_capture_global_enum(self):
    """Local functions referencing global enums do not capture them even after outer references."""
    enum_type = types_mod.EnumType('Mode', ['FAST', 'SLOW'])
    self.root_scope.add_type('Mode', enum_type)
    self.root_scope.add_symbol(
        'Mode',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(enum_type)
        ),
    )
    struct_type = types_mod.StructType('test.MockOp', {'mode': enum_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(struct_type)
        ),
    )

    self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    assert self.mode == Mode.FAST or self.mode == Mode.SLOW, 'known mode'

    def is_fast(x: int) -> bool:
      return self.mode == Mode.FAST and x > 0

    assert is_fast(1), 'fast'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn(
        '{callee = @_clover_local_verify_test.MockOp__is_fast} :'
        ' (!clover.typeref<test.MockOp>, si64) -> i1',
        str(self.mlir_module),
    )

  def test_confined_attr_prologue_asserts(self):
    """ConfinedAttr member_constraints synthesize prologue assertions in verify."""
    i32_type = types_mod.IntegerType(width=32, signed=None)
    opt_i32_type = types_mod.OptionalType(i32_type)
    struct_type = types_mod.StructType(
        'test.ConfinedMockOp',
        {
            'non_neg': i32_type,
            'opt_non_neg': opt_i32_type,
            'pos': i32_type,
        },
        member_constraints={
            'non_neg': 'IntNonNegative',
            'opt_non_neg': 'IntNonNegative',
            'pos': 'IntPositive',
        },
        member_constraint_summaries={
            'non_neg': (
                '32-bit signless integer attribute whose value is non-negative'
            ),
            'opt_non_neg': (
                '32-bit signless integer attribute whose value is non-negative'
            ),
            'pos': '32-bit signless integer attribute whose value is positive',
        },
    )
    self.root_scope.add_type('test.ConfinedMockOp', struct_type)
    self.root_scope.add_symbol(
        'test.ConfinedMockOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(struct_type)
        ),
    )

    self._compile_code("""
import clover

class ConfinedMockOp(clover.Verifier, test.ConfinedMockOp):
  def verify(self):
    assert self.non_neg <= 10, 'bounded'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn(
        "attribute 'non_neg' failed to satisfy constraint: 32-bit signless"
        ' integer attribute whose value is non-negative',
        module_ir,
    )
    self.assertIn(
        "attribute 'opt_non_neg' failed to satisfy constraint: 32-bit signless"
        ' integer attribute whose value is non-negative',
        module_ir,
    )
    self.assertIn(
        "attribute 'pos' failed to satisfy constraint: 32-bit signless"
        ' integer attribute whose value is positive',
        module_ir,
    )
    # Verify optional member remains optional after the prologue assertion.
    self.assertEqual(
        struct_type.get_member('opt_non_neg'),
        opt_i32_type,
    )

  def test_confined_attr_prologue_asserts_do_not_inherit_divergence(self):
    """ConfinedAttr prologue assertions do not inherit clover_divergence from verify."""
    i32_type = types_mod.IntegerType(width=32, signed=None)
    opt_i32_type = types_mod.OptionalType(i32_type)
    struct_type = types_mod.StructType(
        'test.ConfinedMockOp',
        {
            'non_neg': i32_type,
            'opt_non_neg': opt_i32_type,
            'pos': i32_type,
        },
        member_constraints={
            'non_neg': 'IntNonNegative',
            'opt_non_neg': 'IntNonNegative',
            'pos': 'IntPositive',
        },
    )
    self.root_scope.add_type('test.ConfinedMockOp', struct_type)
    self.root_scope.add_symbol(
        'test.ConfinedMockOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(struct_type)
        ),
    )

    self._compile_code("""
import clover

class ConfinedMockOp(clover.Verifier, test.ConfinedMockOp):
  def verify(self):
    # clover: stricter-than-upstream(FINDINGS_TEST #1)
    assert self.non_neg <= 10, 'bounded'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    assert_ops = []

    def _find_asserts(op):
      if op.name == 'clover.assert_':
        assert_ops.append(op)
      return ir.WalkResult.ADVANCE

    self.mlir_module.operation.walk(_find_asserts)
    # 3 prologue asserts + 1 body assert = 4 asserts total
    self.assertLen(assert_ops, 4)
    for op in assert_ops[:3]:
      self.assertNotIn('clover_divergence', op.attributes)
    self.assertIn('clover_divergence', assert_ops[3].attributes)
    self.assertEqual(
        ir.StringAttr(assert_ops[3].attributes['clover_divergence']).value,
        'stricter-than-upstream(FINDINGS_TEST #1)',
    )

  def test_translate_verifier_module_dialect_prefix_and_cpp_namespace(self):
    """Forwards dialect_prefix and emits clover.cpp_namespace on the module."""
    schema_text = """{
      "Foo_Dialect": {
        "!superclasses": ["Dialect"],
        "cppNamespace": "::mlir::foo",
        "name": "foo"
      },
      "TFL_Dialect": {
        "!superclasses": ["Dialect"],
        "cppNamespace": "::mlir::TFL",
        "name": "tfl"
      },
      "Foo_DummyOp": {
        "!superclasses": ["Op"],
        "opDialect": {"def": "Foo_Dialect"},
        "arguments": {"args": []},
        "results": {"args": []}
      },
      "TFL_DummyOp": {
        "!superclasses": ["Op"],
        "opDialect": {"def": "TFL_Dialect"},
        "arguments": {"args": []},
        "results": {"args": []}
      }
    }"""
    schema_file = self.create_tempfile(content=schema_text)
    source = """
import clover

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert True, 'ok'
"""
    ast_module = ast.parse(source, filename='dummy.clover')
    module_ir = cloverc_lib.translate_verifier_module(
        ast_module,
        'dummy.clover',
        schema_file.full_path,
        dialect_prefix='tfl',
    )
    parsed = ir.Module.parse(module_ir, self.mlir_ctx)
    self.assertTrue(parsed.operation.verify())
    self.assertIn('clover.cpp_namespace = "mlir::TFL"', module_ir)
    self.assertIn('cpp_namespace = "mlir::TFL"', module_ir)
    self.assertIn('sym_name = "tfl.DummyOp"', module_ir)
    self.assertIn('members = []', module_ir)
    self.assertIn('sym_name = "verify_tfl.DummyOp"', module_ir)

  def test_translate_verifier_module_attaches_source_snippets(self):
    """Op locations carry statement snippets; builtin module ops do not."""
    schema_text = """{
      "TFL_Dialect": {
        "!superclasses": ["Dialect"],
        "cppNamespace": "::mlir::TFL",
        "name": "tfl"
      },
      "TFL_DummyOp": {
        "!superclasses": ["Op"],
        "opDialect": {"def": "TFL_Dialect"},
        "arguments": {"args": []},
        "results": {"args": []}
      }
    }"""
    schema_file = self.create_tempfile(content=schema_text)
    source = """
import clover

def helper(a: int,
           b: int) -> bool:
  ok = False
  if a > b:  # Why.
    ok = clover.is_valid_axis(a,
                              b)
  return ok or a == b

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert helper(1, 2), 'ok'
"""
    module_ir = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'dummy.clover',
        schema_file.full_path,
        dialect_prefix='tfl',
        source_text=source,
    )
    self.assertEqual(
        _collect_snippet_locations(module_ir, self.mlir_ctx),
        {
            ('def helper(a: int, b: int) -> bool:', 'dummy.clover', 4),
            ('ok = False', 'dummy.clover', 6),
            ('if a > b:', 'dummy.clover', 7),
            ('ok = clover.is_valid_axis(a, b)', 'dummy.clover', 8),
            ('return ok or a == b', 'dummy.clover', 10),
            ('def verify(self):', 'dummy.clover', 13),
            ("assert helper(1, 2), 'ok'", 'dummy.clover', 14),
        },
    )
    # Builtin module (`lib/stdlib.clover`) ops keep plain file locations.
    self.assertRegex(module_ir, r'loc\("[^"]*stdlib\.clover":\d+:\d+\)')

    # Without source text, locations are left as plain file locations.
    plain_ir = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'dummy.clover',
        schema_file.full_path,
        dialect_prefix='tfl',
    )
    self.assertEmpty(_collect_snippet_locations(plain_ir, self.mlir_ctx))

  def test_divergence_pragmas_require_source_text(self):
    """`clover_divergence` is attached only when `source_text` is passed."""
    schema_text = """{
      "TFL_Dialect": {
        "!superclasses": ["Dialect"],
        "cppNamespace": "::mlir::TFL",
        "name": "tfl"
      },
      "TFL_DummyOp": {
        "!superclasses": ["Op"],
        "opDialect": {"def": "TFL_Dialect"},
        "arguments": {"args": []},
        "results": {"args": []}
      }
    }"""
    schema_file = self.create_tempfile(content=schema_text)
    source = """
import clover

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    # clover: kernel-derived(FINDINGS_TFL #2)
    assert True, 'ok'
"""
    with_text = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'dummy.clover',
        schema_file.full_path,
        dialect_prefix='tfl',
        source_text=source,
    )
    self.assertIn('clover_divergence', with_text)
    self.assertIn('kernel-derived(FINDINGS_TFL #2)', with_text)
    without_text = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'dummy.clover',
        schema_file.full_path,
        dialect_prefix='tfl',
    )
    self.assertNotIn('clover_divergence', without_text)

  def test_hermetic_source_locations(self):
    """Generated MLIR debug locations use normalized workspace-relative paths without sandbox/runfiles prefixes."""
    schema_text = """{
      "TFL_Dialect": {
        "!superclasses": ["Dialect"],
        "cppNamespace": "::mlir::TFL",
        "name": "tfl"
      },
      "TFL_DummyOp": {
        "!superclasses": ["Op"],
        "opDialect": {"def": "TFL_Dialect"},
        "arguments": {"args": []},
        "results": {"args": []}
      }
    }"""
    schema_file = self.create_tempfile(content=schema_text)
    source = """
import clover

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    x = clover.is_valid_axis(1, 2)
    assert x, 'valid axis'
"""
    module_ir = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'clover/test/dummy.clover',
        schema_file.full_path,
        dialect_prefix='tfl',
        source_text=source,
    )
    self.assertNotIn('/build/', module_ir)
    self.assertNotIn('.runfiles/', module_ir)
    self.assertIn('clover/lib/stdlib.clover', module_ir)
    self.assertIn('clover/test/dummy.clover', module_ir)

  def test_non_final_return_rejected(self):
    """Non-final `return` statements raise ValueError; nested and final returns succeed."""
    for bad_code in (
        """
def early_if_helper(cond: bool) -> bool:
  if cond:
    return False
  return True
""",
        """
def early_else_helper(cond: bool) -> bool:
  if cond:
    x = 1
  else:
    return False
  return True
""",
        """
def early_if_none(cond: bool):
  if cond:
    return
  assert True, 'ok'
""",
        """
def sequential_returns(x: int) -> int:
  return x
  return 0
""",
        """
def return_followed_by_stmt(x: int):
  return
  assert x > 0, 'unreachable'
""",
    ):
      with self.subTest(bad_code=bad_code):
        self.setUp()
        with self.assertRaisesRegex(
            ValueError,
            'Early "return" is not supported; "return" must be the final'
            ' statement of a function',
        ):
          self._compile_code(bad_code)

    self.setUp()
    self._compile_code("""
def outer_with_nested_return(x: int) -> int:
  def inner(y: int) -> int:
    return y + 1
  return inner(x)

def trailing_bare_return(x: int):
  assert x > 0, 'positive'
  return
""")
    self.assertTrue(self.mlir_module.operation.verify())

  def test_if_narrowed_optional_is_not_none_else_assigned(self):
    """Verifies that an optional narrowed in one branch and assigned in the other unifies to int."""
    self._compile_code("""
def fallback_if(x: optional[int]) -> int:
  if x is not None:
    pass
  else:
    x = 0
  return x
""")
    self.assertTrue(self.mlir_module.operation.verify())
    fn_sym = self.module_scope.get_symbol('fallback_if')
    self.assertIsInstance(fn_sym.type, types_mod.FunctionType)
    self.assertEqual(fn_sym.type.output(), types_mod.IntegerType())

  def test_if_narrowed_optional_is_none_then_assigned(self):
    """Verifies that an optional checked for None and assigned in the then branch unifies to int."""
    self._compile_code("""
def default_if(x: optional[int]) -> int:
  if x is None:
    x = 0
  return x
""")
    self.assertTrue(self.mlir_module.operation.verify())
    fn_sym = self.module_scope.get_symbol('default_if')
    self.assertIsInstance(fn_sym.type, types_mod.FunctionType)
    self.assertEqual(fn_sym.type.output(), types_mod.IntegerType())

  def test_if_reassigning_local_function_rejected(self):
    """Verifies that reassigning an outer local function inside if/else raises a clear error."""
    with self.assertRaisesRegex(
        ValueError,
        'Cannot reassign outer local function `helper` inside a conditional'
        ' branch: local functions cannot be branch-carried',
    ):
      self._compile_code("""
def outer():
  def helper() -> int:
    return 1
  if True:
    helper = 2
""")

  def test_short_circuit_and_fallible_operand(self):
    """Verifies that `and` with a fallible operand wraps it in scf.if."""
    self._compile_code("""
def foo(t: tensor) -> bool:
  assert t.shape is not None, 'ranked'
  return len(t.shape) > 0 and t.shape[0] == 3
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('scf.if', module_ir)
    self.assertIn('clover.get_element', module_ir)

  def test_short_circuit_or_fallible_operand(self):
    """Verifies that non-fallible prefix uses binop and fallible operand is wrapped in scf.if."""
    self._compile_code("""
def foo(xs: list[int], n: int) -> bool:
  return n < 0 or len(xs) == 0 or xs[0] == 3
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('clover.binop', module_ir)
    self.assertIn('scf.if', module_ir)
    self.assertIn('clover.get_element', module_ir)

    # Unwrapping an optional member (e.g. `t.shape`) is also fallible and
    # must be short-circuited via `scf.if`.
    self.mlir_module = ir.Module.create()
    self.enter_context(ir.InsertionPoint(self.mlir_module.body))
    self.ctx.module = self.mlir_module
    self.converter = cloverc_lib.CloverConverter(ctx=self.ctx)
    self._compile_code("""
def bar(t: tensor) -> bool:
  return t.shape is None or len(t.shape) == 0
""")
    self.assertTrue(self.mlir_module.operation.verify())
    bar_ir = str(self.mlir_module)
    self.assertIn('scf.if', bar_ir)
    self.assertNotIn('clover.binop', bar_ir)

  def test_short_circuit_runtime_reduction_fallible_predicate(self):
    """Verifies that runtime all/any wraps fallible predicate in scf.if, but keeps flat binop for non-fallible."""
    self._compile_code("""
def foo(xs: list[int], n: int) -> bool:
  return any(xs[i] == 1 for i in range(n))
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('scf.for', module_ir)
    self.assertIn('scf.if', module_ir)
    self.assertIn('clover.get_element', module_ir)

    self.mlir_module = ir.Module.create()
    self.enter_context(ir.InsertionPoint(self.mlir_module.body))
    self.ctx.module = self.mlir_module
    self.converter = cloverc_lib.CloverConverter(ctx=self.ctx)
    self._compile_code("""
def bar(xs: list[int]) -> bool:
  return all(d == 1 for d in xs)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    bar_ir = str(self.mlir_module)
    self.assertIn('scf.for', bar_ir)
    self.assertNotIn('scf.if', bar_ir)
    self.assertIn('clover.binop', bar_ir)

  def test_fstring_comptime_folding(self):
    """Verifies that comptime f-strings fold to string constants."""
    self._compile_code("""
x = 42
s = "world"
msg = f"hello {s} {x}"
""")
    sym_msg = self.module_scope.get_symbol('msg')
    self.assertTrue(sym_msg.is_constant)
    self.assertEqual(sym_msg.constant_value, 'hello world 42')

  def test_fstring_comptime_loop_folding(self):
    """Verifies that comptime f-strings fold inside unrolled loops."""
    self._compile_code("""
for i in range(2):
  assert True, f"index is {i}"
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('"index is 0"', module_str)
    self.assertIn('"index is 1"', module_str)
    self.assertNotIn('clover.format', module_str)

  def test_fstring_runtime_lowering(self):
    """Verifies that runtime f-strings lower to clover.format."""
    self._compile_code("""
def foo(x: si64, name: str):
  assert x > 0, f"operand {name} must be positive, got {x}"
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('clover.format', module_str)
    self.assertIn('operand ', module_str)
    self.assertIn(' must be positive, got ', module_str)

  def test_fstring_runtime_lowering_element_type(self):
    """Verifies that runtime element_type lowers to clover.format."""
    self._compile_code("""
def foo(t: tensor):
  assert False, f"unexpected element type {t.element_type}"
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('clover.format', module_str)
    self.assertIn('unexpected element type ', module_str)

  def test_fstring_mixed_comptime_and_runtime(self):
    """Verifies mixed comptime and runtime values fold comptime parts into format pieces."""
    self._compile_code("""
def foo(limit: si64):
  for i in range(2):
    assert limit > 0, f"dim[{i}] exceeds bound {limit}"
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('dim[0] exceeds bound ', module_str)
    self.assertIn('dim[1] exceeds bound ', module_str)

  def test_fstring_rejected_conversions(self):
    """Verifies runtime f-string fields reject !r and !a (but accept !s)."""
    for conv in ('!r', '!a'):
      with self.subTest(conv=conv):
        with self.assertRaisesRegex(
            ValueError,
            r'f-string conversion.*is not supported on runtime values',
        ):
          self._compile_code(
              f'def foo(x: si64):\n  assert x > 0, f"val is {{x{conv}}}"\n'
          )

  def test_fstring_runtime_str_conversion_and_bool(self):
    """Runtime `!s` is a no-op and `bool` values interpolate at runtime."""
    self._compile_code(
        'def foo(x: si64, b: bool):\n  assert x > 0, f"x {x!s} b {b} {{}}"\n'
    )
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn('fmt_pieces = ["x ", " b ", " {}"]', str(self.mlir_module))

  def test_fstring_comptime_conversions_and_specs(self):
    """Compile-time f-string fields format exactly as in Python."""
    self._compile_code(
        'W = 4\n'
        'def foo(x: si64):\n'
        '  assert x > 0, (\n'
        "      f\"{7:03d}|{'s'!r}|{'\u00e9'!a}|{True}|{255:#x}|{W:>{W}}|\"\n"
        '      f"{[1, 2]}|{{}}|{\'a\'!s:>3}|{f32}|{si32!s}"\n'
        '  )\n'
    )
    self.assertTrue(self.mlir_module.operation.verify())
    expected = (
        f"{7:03d}|{'s'!r}|{'\u00e9'!a}|{True}|{255:#x}|{4:>{4}}|"
        f"{[1, 2]}|{{}}|{'a'!s:>3}|f32|si32"
    )
    module_str = str(self.mlir_module)
    self.assertIn(expected.replace('\\', '\\\\'), module_str)
    self.assertNotIn('clover.format', module_str)
    self.assertNotIn('clover.get_global_symbol', module_str)

  def test_fstring_comptime_invalid_format_spec_raises(self):
    """Invalid format specifier on a comptime constant reports format error."""
    with self.assertRaisesRegex(
        ValueError,
        r"Invalid f-string format specifier: Unknown format code 'd' for object"
        r" of type 'str'",
    ):
      self._compile_code('def foo(x: si64):\n  assert x > 0, f"{\'abc\':d}"\n')

  def test_fstring_rejected_format_spec(self):
    """Verifies f-strings reject format specifiers."""
    with self.assertRaisesRegex(
        ValueError, r'f-string format specifier is not supported'
    ):
      self._compile_code(
          'def foo(x: si64):\n  assert x > 0, f"val is {x:02d}"\n'
      )

  def test_fstring_rejected_unsupported_types(self):
    """Verifies f-strings reject unsupported types like float and tensor."""
    cases = [
        ('fl: f32', 'f"val is {fl}"'),
        ('xs: list[bool]', 'f"val is {xs}"'),
        ('t: tensor', 'f"val is {t}"'),
        ('x: si64', 'f"type is {tensor}"'),
        ('x: si64', 'f"type is {Any}"'),
        ('x: si64', 'f"type is {int}"'),
    ]
    for param, msg_expr in cases:
      with self.subTest(param=param):
        with self.assertRaisesRegex(
            ValueError, r'Unsupported type in f-string interpolation'
        ):
          self._compile_code(f'def foo({param}):\n  assert True, {msg_expr}\n')

  def test_constant_int_compiles(self):
    """Verifies clover.constant_int(t) compiles to clover.call @constant_int."""
    self._compile_code("""
import clover

def foo(t: tensor) -> optional[int]:
  return clover.constant_int(t)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('"clover.call"(%arg0) {callee = @constant_int}', module_str)
    self.assertIn('!clover.optional<si64>', module_str)

  def test_fstring_interpolates_tensor_type_and_int_lists(self):
    """`{t.type}` and `{list[int]}` interpolate at runtime and compile time."""
    self._compile_code("""
def foo(t: tensor, dims: list[int]):
  assert False, f'type {t.type} dims {dims} const {[5, 1]}'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('{member_name = "type"}', module_str)
    self.assertIn('-> !clover.clover_type<TYPE_META>', module_str)
    self.assertIn(
        'fmt_pieces = ["type ", " dims ", " const [5, 1]"]', module_str
    )

  def test_for_over_literal_of_runtime_tuples_unrolls(self):
    """`for a, b in [(x, y), ...]` with runtime values unrolls statically."""
    self._compile_code("""
def foo(x: tensor, y: tensor, n: int):
  for name, t, (lo, hi) in [('x', x, (0, n)), ('y', y, (1, 2))]:
    assert t.shape is None or len(t.shape) >= lo, f'{name} rank below {lo}'
    assert hi >= lo, f'{name} bounds'
  assert all(a < b for a, b in [(0, n), (1, 2)]), 'ordered'
  assert any(a == b for a, b in ((n, 0), (n, 1))), 'matches'
  assert x.shape is not None, 'x ranked'
  for x, label in [(x.shape[0], 'd0'), (x.shape[1], 'd1')]:
    assert x > 0, label
  assert y.shape is not None, 'y ranked'
  assert all(y > lo for y, lo in [(y.shape[0], 0), (y.shape[1], 0)]), 'pos'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertNotIn('scf.for', module_str)
    self.assertIn('x rank below 0', module_str)
    self.assertIn('y rank below 1', module_str)
    self.assertIn('ordered', module_str)
    self.assertIn('matches', module_str)
    with self.assertRaisesRegex(ValueError, r'Cannot unpack 3 values into 2'):
      self._compile_code(
          'def bar(x: int):\n  for a, b in [(x, x, x)]:\n    assert a == b,'
          ' "m"\n'
      )
    with self.assertRaisesRegex(
        ValueError, r'Cannot unpack runtime value of type .* into Tuple'
    ):
      self._compile_code(
          'def baz(xs: list[int]):\n  for a, b in [xs]:\n    assert a == b,'
          ' "m"\n'
      )
    with self.assertRaisesRegex(
        ValueError,
        r'Cannot bind non-constant Tuple to single loop target `pair`',
    ):
      self._compile_code(
          'def qux(x: int, y: int):\n  for pair in [(x, y)]:\n    pass\n'
      )
    with self.assertRaisesRegex(
        ValueError,
        r'Cannot assign Name without an SSA representation to `y`',
    ):
      self._compile_code(
          'def qux_const():\n  for pair in [(1, 2)]:\n    y = pair\n'
      )
    with self.assertRaisesRegex(
        ValueError,
        r'Cannot bind non-constant List to single loop target `row`',
    ):
      self._compile_code(
          'def quux(x: int, y: int):\n  for row in [[(x, y)]]:\n    pass\n'
      )

  def test_list_concatenation(self):
    """`+` concatenates runtime lists; other list operators are rejected."""
    self._compile_code("""
def foo(xs: list[int], y: int) -> list[int]:
  return xs[:1] + [y] + xs[1:]
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn('clover.binop', str(self.mlir_module))
    with self.assertRaisesRegex(
        ValueError, r'Binary operator SUB is not supported on lists'
    ):
      self._compile_code(
          'def bar(xs: list[int]) -> list[int]:\n  return xs - xs\n'
      )

  def test_constant_ints_compiles_and_narrows(self):
    """Verifies clover.constant_ints(t) compiles and narrows to list[int]."""
    self._compile_code("""
import clover

def foo(t: tensor) -> int:
  strides = clover.constant_ints(t)
  assert strides is not None, "strides must be constant"
  return len(strides) + strides[0]
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('"clover.call"(%arg0) {callee = @constant_ints}', module_str)
    self.assertIn('!clover.optional<!clover.list<si64>>', module_str)

  def test_constant_int_narrowing(self):
    """Verifies is not None narrows clover.constant_int result to int."""
    self._compile_code("""
import clover

def foo(t: tensor) -> int:
  c = clover.constant_int(t)
  assert c is not None, "c must be constant"
  return c + 1
""")
    self.assertTrue(self.mlir_module.operation.verify())

  def test_constant_int_narrowing_in_if(self):
    """Verifies is not None narrows clover.constant_int result in if block."""
    self._compile_code("""
import clover

def verify(indices: tensor, depth: tensor, axis: int, output: tensor):
  depth_val = clover.constant_int(depth)
  if depth_val is not None:
    assert depth_val >= 0, f"depth must be non-negative, got: {depth_val}"

  if clover.is_ranked(indices) and clover.is_ranked(output):
    resolved_axis = (
        len(indices.shape) if axis == -1 else axis
    )
    if depth_val is not None:
      assert (
          clover.is_dynamic_dim(output.shape[resolved_axis])
          or output.shape[resolved_axis] == depth_val
      ), f"output dimension at axis must equal depth ({depth_val})"
""")
    self.assertTrue(self.mlir_module.operation.verify())

  def test_constant_int_rejected_argument_type(self):
    """Verifies constant_int rejects non-tensor arguments."""
    with self.assertRaisesRegex(
        ValueError, r'constant_int requires matching operand types'
    ):
      self._compile_code("""
import clover

def foo(x: int):
  c = clover.constant_int(x)
""")

  def test_constant_int_rejected_argument_count(self):
    """Verifies constant_int rejects wrong argument counts."""
    with self.assertRaisesRegex(
        ValueError, r'Function constant_int requires 1 arguments'
    ):
      self._compile_code("""
import clover

def foo(t: tensor):
  c = clover.constant_int(t, t)
""")

  def test_shape_str_compiles(self):
    """Verifies clover.shape_str(s) compiles to clover.call returning string."""
    self._compile_code("""
import clover

def foo(s: list[int]) -> str:
  return clover.shape_str(s)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('"clover.call"(%arg0) {callee = @shape_str}', module_str)
    self.assertIn('!clover.string', module_str)

  def test_tensor_type_str_compiles(self):
    """Verifies clover.tensor_type_str compiles to clover.call returning string."""
    self._compile_code("""
import clover

def foo(s: list[int], t: tensor) -> str:
  return clover.tensor_type_str(s, t.element_type)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('{callee = @tensor_type_str}', module_str)
    self.assertIn('!clover.string', module_str)

  def test_helper_functions_emitted_with_private_visibility(self):
    """Verifies non-verifier helper functions get sym_visibility='private'."""
    self._compile_code("""
def helper(x: int) -> int:
  return x + 1

def outer(x: int) -> int:
  def local_helper(y: int) -> int:
    return y * 2
  return local_helper(helper(x))
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('sym_name = "helper", sym_visibility = "private"', module_ir)
    self.assertIn(
        'sym_name = "_clover_local_outer__local_helper", sym_visibility ='
        ' "private"',
        module_ir,
    )

  def test_stdlib_axis_helpers_compile(self):
    """Verifies compilation of clover.all_axes_valid, axes_unique, unique_valid_axes."""
    self._compile_code("""
import clover

def check_axes(axes: list[int], rank: int) -> bool:
  return (
      clover.all_axes_valid(axes, rank)
      and clover.axes_unique(axes)
      and clover.unique_valid_axes(axes, rank)
  )
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('@"clover::all_axes_valid"', module_str)
    self.assertIn('@"clover::axes_unique"', module_str)
    self.assertIn('@"clover::unique_valid_axes"', module_str)

  def test_stdlib_shape_helpers_compile(self):
    """Verifies compilation of shape and dim compatibility helpers."""
    self._compile_code("""
import clover

def check_shapes(a: list[int], b: list[int], perm: list[int]) -> bool:
  c1 = clover.dims_compatible(a[0], b[0])
  c2 = clover.shapes_compatible(a, b)
  c3 = clover.is_permuted_shape(a, perm, b)
  c4 = clover.permuted_shapes_compatible(a, perm, b)
  d = clover.right_aligned_dim(a, 4, 0)
  c5 = clover.dims_equal_if_static(a[0], b[0])
  c6 = clover.is_static_dim(a[0])
  c7 = clover.dim_at_least_if_static(a[0], 1)
  c8 = clover.dim_at_most_if_static(a[0], 8)
  n = clover.num_static_elements(a)
  return c1 and c2 and c3 and c4 and c5 and c6 and c7 and c8 and d > 0 and n > 0
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('@"clover::dims_compatible"', module_str)
    self.assertIn('@"clover::shapes_compatible"', module_str)
    self.assertIn('@"clover::is_permuted_shape"', module_str)
    self.assertIn('@"clover::permuted_shapes_compatible"', module_str)
    self.assertIn('@"clover::right_aligned_dim"', module_str)
    self.assertIn('@"clover::dims_equal_if_static"', module_str)
    self.assertIn('@"clover::is_static_dim"', module_str)
    self.assertIn('@"clover::dim_at_least_if_static"', module_str)
    self.assertIn('@"clover::dim_at_most_if_static"', module_str)
    self.assertIn('@"clover::num_static_elements"', module_str)

  def test_stdlib_dynamic_dim_helpers_semantics(self):
    """Verifies runtime semantics of dynamic dimension and static shape stdlib helpers."""
    filename = utils.get_resource_filename(builtins.BUILTIN_MODULES['clover'])
    with open(filename, 'r', encoding='utf-8') as f:
      code = f.read()

    env: dict[str, Any] = {
        'tensor': object,
        'optional': type(
            'Opt', (), {'__class_getitem__': lambda cls, item: item}
        ),
        'type_meta': object,
        'quantized': object,
    }
    exec(code, env)
    dyn_dim: int = env['DYNAMIC_DIM']
    is_static_dim: Any = env['is_static_dim']
    dims_equal_if_static: Any = env['dims_equal_if_static']
    dim_at_least_if_static: Any = env['dim_at_least_if_static']
    dim_at_most_if_static: Any = env['dim_at_most_if_static']
    num_static_elements: Any = env['num_static_elements']

    # is_static_dim
    self.assertFalse(is_static_dim(dyn_dim))
    self.assertTrue(is_static_dim(0))
    self.assertTrue(is_static_dim(1))
    self.assertTrue(is_static_dim(42))
    self.assertTrue(is_static_dim(-1))

    # dims_equal_if_static
    self.assertTrue(dims_equal_if_static(dyn_dim, dyn_dim))
    self.assertTrue(dims_equal_if_static(dyn_dim, 5))
    self.assertTrue(dims_equal_if_static(5, dyn_dim))
    self.assertTrue(dims_equal_if_static(5, 5))
    self.assertFalse(dims_equal_if_static(5, 6))
    self.assertTrue(dims_equal_if_static(0, 0))
    self.assertFalse(dims_equal_if_static(0, 1))

    # dim_at_least_if_static
    self.assertTrue(dim_at_least_if_static(dyn_dim, 10))
    self.assertTrue(dim_at_least_if_static(dyn_dim, -10))
    self.assertTrue(dim_at_least_if_static(10, 10))
    self.assertTrue(dim_at_least_if_static(11, 10))
    self.assertFalse(dim_at_least_if_static(9, 10))
    self.assertTrue(dim_at_least_if_static(0, 0))
    self.assertFalse(dim_at_least_if_static(-1, 0))

    # dim_at_most_if_static
    self.assertTrue(dim_at_most_if_static(dyn_dim, 10))
    self.assertTrue(dim_at_most_if_static(dyn_dim, -10))
    self.assertTrue(dim_at_most_if_static(10, 10))
    self.assertTrue(dim_at_most_if_static(9, 10))
    self.assertFalse(dim_at_most_if_static(11, 10))
    self.assertTrue(dim_at_most_if_static(0, 0))
    self.assertFalse(dim_at_most_if_static(1, 0))

    # num_static_elements
    self.assertEqual(num_static_elements([]), 1)
    self.assertEqual(num_static_elements([5]), 5)
    self.assertEqual(num_static_elements([2, 3, 4]), 24)
    self.assertEqual(num_static_elements([10, 0, 5]), 0)

  def test_inline_transpose_pattern_compile(self):
    """Verifies compilation of the inline transpose pattern with f-string asserts."""
    self._compile_code("""
def verify_transpose(perm: list[int], rank: int):
  for i in range(len(perm)):
    assert 0 <= perm[i] and perm[i] < rank, f"permutation[{i}] has invalid axis {perm[i]}"
    assert not any(perm[j] == perm[i] for j in range(i)), f"permutation[{i}] cannot have duplicated axis {perm[i]}"
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_str = str(self.mlir_module)
    self.assertIn('scf.for', module_str)
    self.assertIn('clover.format', module_str)

  def _assert_no_external_operands(self) -> None:
    """Asserts that every op operand inside a func.func is defined in that same func.func."""

    def enclosing_func(owner: object) -> ir.Operation | None:
      curr = getattr(owner, 'operation', owner)
      if isinstance(curr, ir.Block):
        curr = curr.owner
      while isinstance(curr, ir.Operation):
        if curr.name == 'func.func':
          return curr
        curr = curr.parent
      return None

    def check_region(region: ir.Region, func_op: ir.Operation) -> None:
      for block in region.blocks:
        for op in block.operations:
          for operand in op.operands:
            self.assertEqual(
                enclosing_func(operand.owner),
                func_op,
                msg=(
                    f'Op {op} in {func_op.attributes["sym_name"]} has operand'
                    f' {operand} defined outside its enclosing function'
                ),
            )
          for child_region in op.regions:
            check_region(child_region, func_op)

    for top_op in self.mlir_module.body.operations:
      if top_op.name == 'func.func':
        for region in top_op.regions:
          check_region(region, top_op.operation)

  def test_class_constant_folds_to_literal(self):
    """Class constants referenced as `self.NAME` fold to literals with no member or global lookup."""
    i32_type = self.root_scope.get_type('i32')
    struct_type = types_mod.StructType('test.MockOp', {'axis': i32_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )

    self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  \"\"\"Verifier with class-level constants.\"\"\"
  MIN_AXIS = -(2**31)
  MAX_AXIS: int = 8

  def verify(self):
    def in_bounds() -> bool:
      return self.axis >= self.MIN_AXIS and self.axis < self.MAX_AXIS
    assert in_bounds(), f"axis must be < {self.MAX_AXIS}"
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self._assert_no_external_operands()
    module_ir = str(self.mlir_module)
    verify_ir = module_ir[
        module_ir.index('^bb0(%arg0: !clover.typeref<test.MockOp>):') :
    ]
    self.assertNotIn('clover.get_global_symbol', verify_ir)
    self.assertNotIn('@MIN_AXIS', module_ir)
    self.assertNotIn('@MAX_AXIS', module_ir)
    self.assertNotIn('member_name = "MIN_AXIS"', module_ir)
    self.assertNotIn('member_name = "MAX_AXIS"', module_ir)
    self.assertIn('value = -2147483648 : si64', verify_ir)
    self.assertIn('value = 8 : si64', verify_ir)
    self.assertIn('value = "axis must be < 8"', verify_ir)

  def test_class_constant_list_of_types_with_in(self):
    """A list-of-types class constant works with `in` and `not in`."""
    tensor_type = self.root_scope.get_type('tensor')
    struct_type = types_mod.StructType('test.MockOp', {'input': tensor_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )

    self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  ALLOWED_TYPES = [f32, i32]

  def verify(self):
    assert self.input.element_type in self.ALLOWED_TYPES, 'bad element type'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self._assert_no_external_operands()
    module_ir = str(self.mlir_module)
    verify_ir = module_ir[
        module_ir.index('^bb0(%arg0: !clover.typeref<test.MockOp>):') :
    ]
    self.assertNotIn('member_name = "ALLOWED_TYPES"', module_ir)
    self.assertNotIn('name = @ALLOWED_TYPES', module_ir)
    self.assertNotIn('"clover.list"', module_ir)
    self.assertIn('name = @f32', verify_ir)
    self.assertIn('name = @i32', verify_ir)
    self.assertEqual(verify_ir.count('clover.compare'), 2)

  def test_class_constant_no_staging_leak_across_use_forms(self):
    """Class constants re-materialize at each use site without leaking staging-block ops."""
    i32_type = self.root_scope.get_type('i32')
    tensor_type = self.root_scope.get_type('tensor')
    struct_type = types_mod.StructType(
        'test.MockOp', {'axis': i32_type, 'input': tensor_type}
    )

    def register_mock_op() -> None:
      self.root_scope.add_type('test.MockOp', struct_type)
      self.root_scope.add_symbol(
          'test.MockOp',
          scope_mod.ResolvedNode(
              value=None,
              type=types_mod.TypeMetaType(struct_type),
          ),
      )

    # 1. Passed as arguments to module-level helper functions (scalar, int list,
    # and type_meta list), including later constants referencing earlier ones.
    self.setUp()
    register_mock_op()
    self._compile_code("""
import clover

def check_scalar(x: int, limit: int) -> bool:
  return x < limit

def check_int_list(x: int, allowed: list[int]) -> bool:
  return x in allowed

def check_type_list(dt: type_meta, allowed: list[type_meta]) -> bool:
  return dt in allowed

class MockOp(clover.Verifier, test.MockOp):
  BASE = 2
  N = BASE * 4
  DIMS = [BASE, N, 1 + 1]
  TYPES = [f32, i32]

  def verify(self):
    assert check_scalar(self.axis, self.N), 'scalar helper'
    assert check_int_list(self.axis, self.DIMS), 'int list helper'
    assert check_type_list(self.input.element_type, self.TYPES), 'type helper'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self._assert_no_external_operands()

    # 2. Used in a runtime (non-unrolled) loop context: comparing against a
    # runtime value and indexing a class-constant list with a runtime index.
    self.setUp()
    register_mock_op()
    self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  N = 4
  DIMS = [1, 2, 4, 8]

  def verify(self):
    if self.input.shape is not None:
      for i in range(len(self.input.shape)):
        assert i < self.N, 'rank bound'
        assert self.input.shape[i] == self.DIMS[i], 'dim match'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self._assert_no_external_operands()

    # 3. Used in a nested local function that captures `self`.
    self.setUp()
    register_mock_op()
    self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  N = 4
  DIMS = [1, 2, 4]
  TYPES = [f32, i32]

  def verify(self):
    def check_local(idx: int) -> bool:
      return (
          self.axis < self.N
          and self.DIMS[idx] > 0
          and self.input.element_type in self.TYPES
      )
    assert check_local(0), 'local helper'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self._assert_no_external_operands()

    # 4. Used in both comptime and runtime positions within the same `verify`.
    self.setUp()
    register_mock_op()
    self._compile_code("""
import clover

def sum_list_head(xs: list[int]) -> int:
  return xs[0]

class MockOp(clover.Verifier, test.MockOp):
  BASE = 1
  N = BASE + 2
  DIMS = [BASE, N, 8]

  def verify(self):
    assert self.axis in self.DIMS, 'comptime membership'
    for d in self.DIMS:
      assert d > 0, 'comptime unrolled loop'
    for k in range(self.N):
      assert k < self.N, 'comptime range bound'
    assert sum_list_head(self.DIMS) == 1, 'runtime list arg'
    if self.input.shape is not None:
      for i in range(len(self.input.shape)):
        assert i < self.N and self.DIMS[i] > 0, 'runtime comparison and index'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self._assert_no_external_operands()

  def test_class_constant_ann_assign_without_value_raises(self):
    """An annotated class constant without an initializer raises a located ValueError."""
    i32_type = self.root_scope.get_type('i32')
    struct_type = types_mod.StructType('test.MockOp', {'axis': i32_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )

    with self.assertRaisesRegex(
        ValueError,
        r'Class constant `NAME` in verifier class `MockOp` must have an'
        r' initializer @ test\.clover:5',
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  NAME: int

  def verify(self):
    pass
""")

  def test_class_constant_annotation_value_mismatch_raises(self):
    """Annotated class constants enforce integer range checks and type matching."""
    i32_type = self.root_scope.get_type('i32')
    struct_type = types_mod.StructType('test.MockOp', {'axis': i32_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )

    with self.assertRaisesRegex(
        ValueError,
        r'Constant value 300 out of range for type i8 @ test\.clover:5',
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  N: i8 = 300

  def verify(self):
    pass
""")

    self.setUp()
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )
    with self.assertRaisesRegex(
        ValueError,
        r'Type mismatch in assignment: expected si64, but got str @'
        r' loc\("test\.clover":5:2\)',
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  N: int = 'x'

  def verify(self):
    pass
""")

  def test_class_constant_collision_with_op_member_raises(self):
    """A class constant colliding with an op member (or `tensor.type`) raises ValueError."""
    tensor_type = self.root_scope.get_type('tensor')
    struct_type = types_mod.StructType('test.MockOp', {'input': tensor_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )

    with self.assertRaisesRegex(
        ValueError,
        r'Class constant `input` in verifier class `MockOp` collides with'
        r' member `input` of `test\.MockOp` @ test\.clover:5',
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  input = 42

  def verify(self):
    pass
""")

    self.root_scope.add_type('test.TensorOp', tensor_type)
    self.root_scope.add_symbol(
        'test.TensorOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(tensor_type),
        ),
    )
    with self.assertRaisesRegex(
        ValueError,
        r'Class constant `type` in verifier class `TensorVerifier` collides'
        r' with member `type` of `tensor` @ test\.clover:5',
    ):
      self._compile_code("""
import clover

class TensorVerifier(clover.Verifier, test.TensorOp):
  type = 1

  def verify(self):
    pass
""")

  def test_class_constant_non_constant_initializer_raises(self):
    """A class constant with a non-constant initializer raises ValueError."""
    i32_type = self.root_scope.get_type('i32')
    struct_type = types_mod.StructType('test.MockOp', {'axis': i32_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )

    with self.assertRaisesRegex(
        ValueError,
        r'Class constant `BAD` in verifier class `MockOp` must be a'
        r' compile-time constant @ test\.clover:8',
    ):
      self._compile_code("""
import clover

def helper(x: int) -> int:
  return x + 1

class MockOp(clover.Verifier, test.MockOp):
  BAD = helper(1)

  def verify(self):
    pass
""")

  def test_class_body_unsupported_statement_raises(self):
    """Unsupported statements in a verifier class body raise ValueError."""
    i32_type = self.root_scope.get_type('i32')
    struct_type = types_mod.StructType('test.MockOp', {'axis': i32_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )

    with self.assertRaisesRegex(
        ValueError,
        r'Unsupported statement in verifier class MockOp: FunctionDef; only a'
        r' docstring, constant assignments, and verify\(self\) are allowed @'
        r' test\.clover:5',
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def extra(self):
    pass

  def verify(self):
    pass
""")

    with self.assertRaisesRegex(
        ValueError,
        r'Unsupported statement in verifier class MockOp: If; only a'
        r' docstring, constant assignments, and verify\(self\) are allowed @'
        r' test\.clover:5',
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  if True:
    X = 1

  def verify(self):
    pass
""")

  def test_parse_clover_module_flags_valid(self):
    """Verifies parsing of single and repeated --clover_module flags."""
    parsed = cloverc.parse_clover_module_flags([
        'helpers=/path/to/helpers.clover',
        'pkg.sub=/path/to/sub.clover',
        'helpers=/alt/helpers.clover',
    ])
    self.assertEqual(
        parsed,
        {
            'helpers': ['/path/to/helpers.clover', '/alt/helpers.clover'],
            'pkg.sub': ['/path/to/sub.clover'],
        },
    )

  def test_parse_clover_module_flags_missing_equals(self):
    """Verifies that missing '=' in --clover_module raises ValueError."""
    with self.assertRaisesRegex(
        ValueError,
        r'Invalid --clover_module argument "invalid": expected format'
        r' module_name=file_path',
    ):
      cloverc.parse_clover_module_flags(['invalid'])

  def test_parse_clover_module_flags_empty_module_name(self):
    """Verifies that empty module name in --clover_module raises ValueError."""
    with self.assertRaisesRegex(
        ValueError,
        r'Invalid --clover_module argument "=path": name and path must not be'
        r' empty',
    ):
      cloverc.parse_clover_module_flags(['=path'])

  def test_parse_clover_module_flags_empty_file_path(self):
    """Verifies that empty file path in --clover_module raises ValueError."""
    with self.assertRaisesRegex(
        ValueError,
        r'Invalid --clover_module argument "helpers=": name and path must'
        r' not be'
        r' empty',
    ):
      cloverc.parse_clover_module_flags(['helpers='])

  def test_parse_clover_module_flags_reserved_cpp_namespace(self):
    """Verifies that reserved C++ namespace in module name raises ValueError."""
    for reserved in ('detail', 'llvm', 'mlir', 'std'):
      with self.assertRaisesRegex(
          ValueError,
          f'Module namespace segment "{reserved}" clashes with reserved C\\+\\+'
          f' namespace "{reserved}" \\(module "{reserved}"\\)',
      ):
        cloverc.parse_clover_module_flags(
            [f'{reserved}=/path/to/{reserved}.clover']
        )

  def test_parse_clover_module_flags_nested_reserved_cpp_namespace(self):
    """Verifies that nested reserved C++ namespace segment raises ValueError."""
    for mod_name, reserved in (
        ('foo.std', 'std'),
        ('a.llvm', 'llvm'),
        ('pkg.sub.detail', 'detail'),
        ('my.mlir.tools', 'mlir'),
    ):
      with self.assertRaisesRegex(
          ValueError,
          f'Module namespace segment "{reserved}" clashes with reserved C\\+\\+'
          f' namespace "{reserved}" \\(module "{mod_name}"\\)',
      ):
        cloverc.parse_clover_module_flags([f'{mod_name}=/path/to/mod.clover'])

  def test_cloverc_main_with_clover_module(self):
    """Verifies cloverc.main end-to-end with --clover_module flag."""
    schema_text = """{
      "TFL_Dialect": {
        "!superclasses": ["Dialect"],
        "cppNamespace": "::mlir::TFL",
        "name": "tfl"
      },
      "TFL_DummyOp": {
        "!superclasses": ["Op"],
        "summary": "dummy op",
        "description": "dummy op",
        "opName": "tfl.dummy",
        "opDialect": {"def": "TFL_Dialect"},
        "arguments": {"args": []},
        "results": {"args": []}
      }
    }"""
    schema_file = self.create_tempfile(content=schema_text)
    helper_file = self.create_tempfile(
        file_path='helpers.clover',
        content="""
def answer() -> int:
  return 42
""",
    )
    verifier_file = self.create_tempfile(
        file_path='test_verifier.clover',
        content="""
import clover
import helpers

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert helpers.answer() == 42, 'err'
""",
    )
    out_file = self.create_tempfile()
    with flagsaver.flagsaver(
        (cloverc._INPUT_FILE, verifier_file.full_path),
        (cloverc._JSON_SCHEMA, schema_file.full_path),
        (cloverc._OUTPUT_FILE, out_file.full_path),
        (cloverc._DIALECT_PREFIX, 'tfl'),
        (cloverc._CLOVER_MODULE, [f'helpers={helper_file.full_path}']),
    ):
      cloverc.main(['cloverc'])

    out_content = out_file.read_text()
    self.assertIn('helpers::answer', out_content)
    self.assertIn('verify_tfl.DummyOp', out_content)

  def _create_dummy_schema(self):
    schema_text = """{
      "TFL_Dialect": {
        "!superclasses": ["Dialect"],
        "cppNamespace": "::mlir::TFL",
        "name": "tfl"
      },
      "TFL_DummyOp": {
        "!superclasses": ["Op"],
        "summary": "dummy op",
        "description": "dummy op",
        "opName": "tfl.dummy",
        "opDialect": {"def": "TFL_Dialect"},
        "arguments": {"args": []},
        "results": {"args": []}
      }
    }"""
    return self.create_tempfile(content=schema_text).full_path

  def test_cloverc_help_lists_new_flags(self):
    """Verifies that new flags appear in cloverc flag definitions."""
    key_flags = flags.FLAGS.get_key_flags_for_module(cloverc.__name__)
    flag_names = [f.name for f in key_flags]
    self.assertIn('clover_ignore_environment', flag_names)
    self.assertIn('clover_no_implicit_search', flag_names)
    self.assertIn('clover_path', flag_names)

  def test_cloverc_main_sibling_import_no_flags(self):
    """Verifies sibling .clover file is found with no flags."""
    schema_file = self._create_dummy_schema()
    temp_dir = self.create_tempdir().full_path
    helper_path = os.path.join(temp_dir, 'helper.clover')
    with open(helper_path, 'w', encoding='utf-8') as f:
      f.write("""
def add_five(x: int) -> int:
  return x + 5
""")
    verifier_path = os.path.join(temp_dir, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import helper

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert helper.add_five(10) == 15, 'err'
""")
    out_file = self.create_tempfile()
    with flagsaver.flagsaver(
        (cloverc._INPUT_FILE, verifier_path),
        (cloverc._JSON_SCHEMA, schema_file),
        (cloverc._OUTPUT_FILE, out_file.full_path),
        (cloverc._DIALECT_PREFIX, 'tfl'),
    ):
      cloverc.main(['cloverc'])

    out_content = out_file.read_text()
    self.assertIn('helper::add_five', out_content)
    self.assertIn('verify_tfl.DummyOp', out_content)

  def test_cloverc_main_transitive_import_relative_to_importing_module_and_cwd(
      self,
  ):
    """Verifies root file dir is resolved via src_path and transitive helper imports require search paths."""
    schema_file = self._create_dummy_schema()
    root_dir = self.create_tempdir().full_path
    sub_dir = os.path.join(root_dir, 'sub')
    os.makedirs(sub_dir)

    root_helper_path = os.path.join(root_dir, 'root_helper.clover')
    with open(root_helper_path, 'w', encoding='utf-8') as f:
      f.write("""
def get_root_val() -> int:
  return 42
""")

    leaf_path = os.path.join(sub_dir, 'leaf.clover')
    with open(leaf_path, 'w', encoding='utf-8') as f:
      f.write("""
def leaf_val() -> int:
  return 99
""")

    mid_path = os.path.join(sub_dir, 'mid.clover')
    with open(mid_path, 'w', encoding='utf-8') as f:
      f.write("""
import leaf

def call_leaf() -> int:
  return leaf.leaf_val()
""")

    verifier_path = os.path.join(root_dir, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import root_helper
import sub.mid

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert root_helper.get_root_val() == 42, 'err'
    assert sub.mid.call_leaf() == 99, 'err'
""")
    out_file = self.create_tempfile()
    other_cwd = self.create_tempdir().full_path
    orig_cwd = os.getcwd()
    try:
      os.chdir(other_cwd)
      # 1. Without --clover_path, root_helper is resolved from root_dir
      # (independent of cwd), while sub.mid's "import leaf" fails because
      # sub_dir is not searched implicitly.
      with flagsaver.flagsaver(
          (cloverc._INPUT_FILE, verifier_path),
          (cloverc._JSON_SCHEMA, schema_file),
          (cloverc._OUTPUT_FILE, out_file.full_path),
          (cloverc._DIALECT_PREFIX, 'tfl'),
      ):
        with self.assertRaisesRegex(ValueError, r'Unknown module "leaf"'):
          cloverc.main(['cloverc'])

      # 2. Reset module cache and run with --clover_path=[sub_dir]; compilation
      # succeeds.
      global_ctx = scope_mod.get_global_context()
      global_ctx.modules.clear()
      global_ctx.module_files.clear()
      global_ctx.importing.clear()

      with flagsaver.flagsaver(
          (cloverc._INPUT_FILE, verifier_path),
          (cloverc._JSON_SCHEMA, schema_file),
          (cloverc._OUTPUT_FILE, out_file.full_path),
          (cloverc._DIALECT_PREFIX, 'tfl'),
          (cloverc._CLOVER_PATH, [sub_dir]),
      ):
        cloverc.main(['cloverc'])
    finally:
      os.chdir(orig_cwd)

    out_content = out_file.read_text()
    self.assertIn('root_helper::get_root_val', out_content)
    self.assertIn('sub::mid::call_leaf', out_content)
    self.assertIn('leaf::leaf_val', out_content)

  def test_cloverc_main_two_importers_different_dirs_deterministic(self):
    """Verifies deterministic resolution and vlog(1) shadowing when two importers in different dirs import the same module name."""
    schema_file = self._create_dummy_schema()
    root_dir = self.create_tempdir().full_path
    dir_a = self.create_tempdir().full_path
    dir_b = self.create_tempdir().full_path

    with open(
        os.path.join(dir_a, 'helpers.clover'), 'w', encoding='utf-8'
    ) as f:
      f.write("""
def val() -> int:
  return 11
""")
    with open(os.path.join(dir_a, 'x.clover'), 'w', encoding='utf-8') as f:
      f.write("""
import helpers

def call_x() -> int:
  return helpers.val()
""")

    with open(
        os.path.join(dir_b, 'helpers.clover'), 'w', encoding='utf-8'
    ) as f:
      f.write("""
def val() -> int:
  return 22
""")
    with open(os.path.join(dir_b, 'y.clover'), 'w', encoding='utf-8') as f:
      f.write("""
import helpers

def call_y() -> int:
  return helpers.val()
""")

    verifier_path = os.path.join(root_dir, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import y
import x

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert y.call_y() == 11, 'err'
    assert x.call_x() == 11, 'err'
""")

    out_file = self.create_tempfile()
    with mock.patch.object(logging, 'vlog') as mock_vlog:
      with flagsaver.flagsaver(
          (cloverc._INPUT_FILE, verifier_path),
          (cloverc._JSON_SCHEMA, schema_file),
          (cloverc._OUTPUT_FILE, out_file.full_path),
          (cloverc._DIALECT_PREFIX, 'tfl'),
          (cloverc._CLOVER_PATH, [dir_a, dir_b]),
      ):
        cloverc.main(['cloverc'])

    out_content = out_file.read_text()
    self.assertIn('y::call_y', out_content)
    self.assertIn('x::call_x', out_content)
    self.assertIn('helpers::val', out_content)
    self.assertIn('11 : si64', out_content)
    self.assertNotIn('22 : si64', out_content)

    shadow_calls = [
        call
        for call in mock_vlog.call_args_list
        if len(call[0]) >= 4 and 'shadowing' in str(call[0][1])
    ]
    self.assertNotEmpty(shadow_calls)
    self.assertEqual(shadow_calls[0][0][0], 1)
    self.assertEqual(shadow_calls[0][0][2], 'helpers')
    self.assertIn(os.path.join(dir_a, 'helpers.clover'), shadow_calls[0][0][3])
    self.assertIn(os.path.join(dir_b, 'helpers.clover'), shadow_calls[0][0][4])

  def test_cloverc_main_clover_path_order_and_shadowing_logged(self):
    """Verifies --clover_path order, first-match-wins, and shadowing vlog(1)."""
    schema_file = self._create_dummy_schema()
    d1 = self.create_tempdir().full_path
    d2 = self.create_tempdir().full_path
    with open(os.path.join(d1, 'mod.clover'), 'w', encoding='utf-8') as f:
      f.write("""
def val() -> int:
  return 100
""")
    with open(os.path.join(d2, 'mod.clover'), 'w', encoding='utf-8') as f:
      f.write("""
def val() -> int:
  return 200
""")
    verifier_dir = self.create_tempdir().full_path
    verifier_path = os.path.join(verifier_dir, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import mod

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert mod.val() == 100, 'err'
""")
    out_file = self.create_tempfile()
    with mock.patch.object(logging, 'vlog') as mock_vlog:
      with flagsaver.flagsaver(
          (cloverc._INPUT_FILE, verifier_path),
          (cloverc._JSON_SCHEMA, schema_file),
          (cloverc._OUTPUT_FILE, out_file.full_path),
          (cloverc._DIALECT_PREFIX, 'tfl'),
          (cloverc._CLOVER_PATH, [d1, d2]),
      ):
        cloverc.main(['cloverc'])

    out_content = out_file.read_text()
    self.assertIn('100 : si64', out_content)
    # Check that shadowing was logged
    shadow_calls = [
        call
        for call in mock_vlog.call_args_list
        if len(call[0]) >= 4 and 'shadowing' in str(call[0][1])
    ]
    self.assertNotEmpty(shadow_calls)
    self.assertEqual(shadow_calls[0][0][0], 1)
    self.assertEqual(shadow_calls[0][0][2], 'mod')

    # Reverse order: d2 should win and d1 should be shadowed
    global_ctx = scope_mod.get_global_context()
    global_ctx.modules.clear()
    global_ctx.module_files.clear()
    global_ctx.importing.clear()

    out_file_rev = self.create_tempfile()
    with mock.patch.object(logging, 'vlog') as mock_vlog_rev:
      with flagsaver.flagsaver(
          (cloverc._INPUT_FILE, verifier_path),
          (cloverc._JSON_SCHEMA, schema_file),
          (cloverc._OUTPUT_FILE, out_file_rev.full_path),
          (cloverc._DIALECT_PREFIX, 'tfl'),
          (cloverc._CLOVER_PATH, [d2, d1]),
      ):
        cloverc.main(['cloverc'])

    out_content_rev = out_file_rev.read_text()
    self.assertIn('200 : si64', out_content_rev)
    shadow_calls_rev = [
        call
        for call in mock_vlog_rev.call_args_list
        if len(call[0]) >= 4 and 'shadowing' in str(call[0][1])
    ]
    self.assertNotEmpty(shadow_calls_rev)
    self.assertIn(os.path.join(d1, 'mod.clover'), shadow_calls_rev[0][0][4])

  def test_cloverc_main_cloverpath_env_and_empty_entries(self):
    """Verifies CLOVERPATH env variable with empty segments and multiple entries."""
    schema_file = self._create_dummy_schema()
    d1 = self.create_tempdir().full_path
    d2 = self.create_tempdir().full_path
    with open(os.path.join(d1, 'mod_a.clover'), 'w', encoding='utf-8') as f:
      f.write("""
def val_a() -> int:
  return 10
""")
    with open(os.path.join(d2, 'mod_b.clover'), 'w', encoding='utf-8') as f:
      f.write("""
def val_b() -> int:
  return 20
""")
    verifier_dir = self.create_tempdir().full_path
    verifier_path = os.path.join(verifier_dir, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import mod_a
import mod_b

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert mod_a.val_a() + mod_b.val_b() == 30, 'err'
""")
    out_file = self.create_tempfile()
    # Path with empty entries
    env_path = f'{d1}{os.pathsep}{os.pathsep}{d2}{os.pathsep}'
    with mock.patch.dict(os.environ, {'CLOVERPATH': env_path}):
      with flagsaver.flagsaver(
          (cloverc._INPUT_FILE, verifier_path),
          (cloverc._JSON_SCHEMA, schema_file),
          (cloverc._OUTPUT_FILE, out_file.full_path),
          (cloverc._DIALECT_PREFIX, 'tfl'),
      ):
        cloverc.main(['cloverc'])

    out_content = out_file.read_text()
    self.assertIn('mod_a::val_a', out_content)
    self.assertIn('mod_b::val_b', out_content)

  def test_cloverc_main_clover_path_wins_over_cloverpath_env(self):
    """Verifies --clover_path precedes CLOVERPATH and logs shadowing."""
    schema_file = self._create_dummy_schema()
    d_flag = self.create_tempdir().full_path
    d_env = self.create_tempdir().full_path
    with open(os.path.join(d_flag, 'mod.clover'), 'w', encoding='utf-8') as f:
      f.write("""
def val() -> int:
  return 10
""")
    with open(os.path.join(d_env, 'mod.clover'), 'w', encoding='utf-8') as f:
      f.write("""
def val() -> int:
  return 20
""")
    verifier_dir = self.create_tempdir().full_path
    verifier_path = os.path.join(verifier_dir, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import mod

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert mod.val() == 10, 'err'
""")
    out_file = self.create_tempfile()
    with mock.patch.dict(os.environ, {'CLOVERPATH': d_env}):
      with mock.patch.object(logging, 'vlog') as mock_vlog:
        with flagsaver.flagsaver(
            (cloverc._INPUT_FILE, verifier_path),
            (cloverc._JSON_SCHEMA, schema_file),
            (cloverc._OUTPUT_FILE, out_file.full_path),
            (cloverc._DIALECT_PREFIX, 'tfl'),
            (cloverc._CLOVER_PATH, [d_flag]),
        ):
          cloverc.main(['cloverc'])

    out_content = out_file.read_text()
    self.assertIn('10 : si64', out_content)
    shadow_calls = [
        call
        for call in mock_vlog.call_args_list
        if len(call[0]) >= 4 and 'shadowing' in str(call[0][1])
    ]
    self.assertNotEmpty(shadow_calls)
    self.assertIn(os.path.join(d_env, 'mod.clover'), shadow_calls[0][0][4])

  def test_cloverc_main_clover_ignore_environment(self):
    """Verifies --clover_ignore_environment disables CLOVERPATH."""
    schema_file = self._create_dummy_schema()
    d_env = self.create_tempdir().full_path
    with open(
        os.path.join(d_env, 'mod_env.clover'), 'w', encoding='utf-8'
    ) as f:
      f.write("""
def val() -> int:
  return 20
""")
    verifier_dir = self.create_tempdir().full_path
    verifier_path = os.path.join(verifier_dir, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import mod_env

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert mod_env.val() == 20, 'err'
""")
    out_file = self.create_tempfile()
    with mock.patch.dict(os.environ, {'CLOVERPATH': d_env}):
      with flagsaver.flagsaver(
          (cloverc._INPUT_FILE, verifier_path),
          (cloverc._JSON_SCHEMA, schema_file),
          (cloverc._OUTPUT_FILE, out_file.full_path),
          (cloverc._DIALECT_PREFIX, 'tfl'),
          (cloverc._CLOVER_IGNORE_ENVIRONMENT, True),
      ):
        with self.assertRaisesRegex(ValueError, r'Unknown module "mod_env"'):
          cloverc.main(['cloverc'])

  def test_cloverc_main_clover_module_precedence_over_all(self):
    """Verifies --clover_module precedes sibling dir, --clover_path, and CLOVERPATH."""
    schema_file = self._create_dummy_schema()
    d_sibling = self.create_tempdir().full_path
    d_path = self.create_tempdir().full_path
    d_explicit = self.create_tempdir().full_path

    with open(
        os.path.join(d_sibling, 'helper.clover'), 'w', encoding='utf-8'
    ) as f:
      f.write('ANSWER: int = 1\n')
    with open(
        os.path.join(d_path, 'helper.clover'), 'w', encoding='utf-8'
    ) as f:
      f.write('ANSWER: int = 2\n')
    explicit_file = os.path.join(d_explicit, 'helper.clover')
    with open(explicit_file, 'w', encoding='utf-8') as f:
      f.write('ANSWER: int = 3\n')

    verifier_path = os.path.join(d_sibling, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import helper

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert helper.ANSWER == 3, 'err'
""")
    out_file = self.create_tempfile()
    with mock.patch.dict(os.environ, {'CLOVERPATH': d_path}):
      with flagsaver.flagsaver(
          (cloverc._INPUT_FILE, verifier_path),
          (cloverc._JSON_SCHEMA, schema_file),
          (cloverc._OUTPUT_FILE, out_file.full_path),
          (cloverc._DIALECT_PREFIX, 'tfl'),
          (cloverc._CLOVER_MODULE, [f'helper={explicit_file}']),
          (cloverc._CLOVER_PATH, [d_path]),
      ):
        cloverc.main(['cloverc'])

    out_content = out_file.read_text()
    self.assertIn('3 : si64', out_content)

  def test_cloverc_main_not_found_error_lists_locations(self):
    """Verifies not-found error lists searched candidate paths in order."""
    schema_file = self._create_dummy_schema()
    d_root = self.create_tempdir().full_path
    d_p1 = self.create_tempdir().full_path
    d_p2 = self.create_tempdir().full_path
    d_env = self.create_tempdir().full_path

    verifier_path = os.path.join(d_root, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import missing_mod

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    pass
""")
    out_file = self.create_tempfile()
    with mock.patch.dict(os.environ, {'CLOVERPATH': d_env}):
      with flagsaver.flagsaver(
          (cloverc._INPUT_FILE, verifier_path),
          (cloverc._JSON_SCHEMA, schema_file),
          (cloverc._OUTPUT_FILE, out_file.full_path),
          (cloverc._DIALECT_PREFIX, 'tfl'),
          (cloverc._CLOVER_PATH, [d_p1, d_p2]),
      ):
        with self.assertRaisesRegex(
            ValueError,
            r'Unknown module "missing_mod" \(searched: '
            + re.escape(os.path.join(d_root, 'missing_mod.clover'))
            + r', '
            + re.escape(os.path.join(d_p1, 'missing_mod.clover'))
            + r', '
            + re.escape(os.path.join(d_p2, 'missing_mod.clover'))
            + r', '
            + re.escape(os.path.join(d_env, 'missing_mod.clover'))
            + r'\)',
        ):
          cloverc.main(['cloverc'])

    # With --clover_no_implicit_search
    with flagsaver.flagsaver(
        (cloverc._INPUT_FILE, verifier_path),
        (cloverc._JSON_SCHEMA, schema_file),
        (cloverc._OUTPUT_FILE, out_file.full_path),
        (cloverc._DIALECT_PREFIX, 'tfl'),
        (cloverc._CLOVER_NO_IMPLICIT_SEARCH, True),
    ):
      with self.assertRaisesRegex(
          ValueError,
          r'Unknown module "missing_mod" \(searched: --clover_module only\)',
      ):
        cloverc.main(['cloverc'])

  def test_cloverc_main_duplicate_file_different_names_raises(self):
    """Verifies single physical file imported under two names raises ValueError."""
    schema_file = self._create_dummy_schema()
    d_shared = self.create_tempdir().full_path
    shared_file = os.path.join(d_shared, 'shared.clover')
    with open(shared_file, 'w', encoding='utf-8') as f:
      f.write("""
def foo() -> int:
  return 1
""")
    verifier_dir = self.create_tempdir().full_path
    verifier_path = os.path.join(verifier_dir, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import mod_explicit
import shared

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert mod_explicit.foo() + shared.foo() == 2, 'err'
""")
    out_file = self.create_tempfile()
    with flagsaver.flagsaver(
        (cloverc._INPUT_FILE, verifier_path),
        (cloverc._JSON_SCHEMA, schema_file),
        (cloverc._OUTPUT_FILE, out_file.full_path),
        (cloverc._DIALECT_PREFIX, 'tfl'),
        (cloverc._CLOVER_MODULE, [f'mod_explicit={shared_file}']),
        (cloverc._CLOVER_PATH, [d_shared]),
    ):
      with self.assertRaisesRegex(
          ValueError,
          r'File ".*shared\.clover" is already imported as module'
          r' "mod_explicit", cannot also be imported as "shared"',
      ):
        cloverc.main(['cloverc'])

  def test_cloverc_main_duplicate_file_same_name_loaded_once(self):
    """Verifies single physical file reachable through module map and search is loaded once."""
    schema_file = self._create_dummy_schema()
    d_shared = self.create_tempdir().full_path
    shared_file = os.path.join(d_shared, 'shared.clover')
    with open(shared_file, 'w', encoding='utf-8') as f:
      f.write("""
def foo() -> int:
  return 1
""")
    verifier_dir = self.create_tempdir().full_path
    verifier_path = os.path.join(verifier_dir, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import shared

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert shared.foo() == 1, 'err'
""")
    out_file = self.create_tempfile()
    with flagsaver.flagsaver(
        (cloverc._INPUT_FILE, verifier_path),
        (cloverc._JSON_SCHEMA, schema_file),
        (cloverc._OUTPUT_FILE, out_file.full_path),
        (cloverc._DIALECT_PREFIX, 'tfl'),
        (cloverc._CLOVER_MODULE, [f'shared={shared_file}']),
        (cloverc._CLOVER_PATH, [d_shared]),
    ):
      cloverc.main(['cloverc'])

    out_content = out_file.read_text()
    self.assertIn('shared::foo', out_content)

  def test_cloverc_main_strict_mode_rejects_implicit_sibling(self):
    """Verifies --clover_no_implicit_search disables implicit directory search."""
    schema_file = self._create_dummy_schema()
    d_root = self.create_tempdir().full_path
    helper_path = os.path.join(d_root, 'helper.clover')
    with open(helper_path, 'w', encoding='utf-8') as f:
      f.write("""
def add_five(x: int) -> int:
  return x + 5
""")
    verifier_path = os.path.join(d_root, 'verifier.clover')
    with open(verifier_path, 'w', encoding='utf-8') as f:
      f.write("""
import clover
import helper

class DummyOp(clover.Verifier, tfl.DummyOp):
  def verify(self):
    assert helper.add_five(10) == 15, 'err'
""")
    out_file = self.create_tempfile()
    with flagsaver.flagsaver(
        (cloverc._INPUT_FILE, verifier_path),
        (cloverc._JSON_SCHEMA, schema_file),
        (cloverc._OUTPUT_FILE, out_file.full_path),
        (cloverc._DIALECT_PREFIX, 'tfl'),
        (cloverc._CLOVER_NO_IMPLICIT_SEARCH, True),
    ):
      with self.assertRaisesRegex(
          ValueError,
          r'Unknown module "helper" \(searched: --clover_module only\)',
      ):
        cloverc.main(['cloverc'])

  def test_getattr_in_unrolled_loop_with_fstring(self):
    """Verifies getattr(self, name) in an unrolled loop with f-string assertions."""
    tensor_type = self.root_scope.get_type('tensor')
    struct_type = types_mod.StructType(
        'test.OneHotOp',
        {
            'depth': tensor_type,
            'on_value': tensor_type,
            'off_value': tensor_type,
        },
    )
    self.root_scope.add_type('test.OneHotOp', struct_type)
    self.root_scope.add_symbol(
        'test.OneHotOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )
    self._compile_code("""
import clover

def is_scalar(t: tensor) -> bool:
  return clover.is_ranked(t) and len(t.shape) == 0

class OneHotOp(clover.Verifier, test.OneHotOp):
  def verify(self):
    for name in ('depth', 'on_value', 'off_value'):
      assert is_scalar(getattr(self, name)), f'requires {name} to be a scalar'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('{member_name = "depth"}', module_ir)
    self.assertIn('{member_name = "on_value"}', module_ir)
    self.assertIn('{member_name = "off_value"}', module_ir)
    self.assertIn('requires depth to be a scalar', module_ir)
    self.assertIn('requires on_value to be a scalar', module_ir)
    self.assertIn('requires off_value to be a scalar', module_ir)

  def test_getattr_missing_attribute_raises(self):
    """Verifies getattr(self, 'missing') raises ValueError for non-existent member."""
    i32_type = self.root_scope.get_type('i32')
    struct_type = types_mod.StructType('test.MockOp', {'block_size': i32_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )
    with self.assertRaisesRegex(
        ValueError, r'Member foo not found in struct test\.MockOp'
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    x = getattr(self, 'foo')
""")

  def test_getattr_optional_narrowing(self):
    """Verifies getattr(self, <str>) narrows optional members."""
    tensor_type = self.root_scope.get_type('tensor')
    opt_tensor_type = types_mod.OptionalType(tensor_type)
    struct_type = types_mod.StructType(
        'test.ConvOp',
        {
            'bias': opt_tensor_type,
            'filter': tensor_type,
            'input': tensor_type,
        },
    )
    self.root_scope.add_type('test.ConvOp', struct_type)
    self.root_scope.add_symbol(
        'test.ConvOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )
    self._compile_code("""
import clover

class ConvOp(clover.Verifier, test.ConvOp):
  def verify(self):
    if getattr(self, 'bias') is not None:
      assert clover.is_ranked(self.bias), 'bias must be ranked'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('{member_name = "bias"}', module_ir)
    self.assertIn('bias must be ranked', module_ir)

  def test_format_compile_error_on_translation_failure(self):
    """Verifies that translation failures format with location and caret."""
    source = """import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    assert "Yolo", "Hooray"
"""
    i32_type = self.root_scope.get_type('i32')
    struct_type = types_mod.StructType('test.MockOp', {'block_size': i32_type})
    self.root_scope.add_type('test.MockOp', struct_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )
    try:
      self._compile_code(source)
      self.fail('Expected translation to fail')
    except ValueError as e:
      formatted = ast_utils.format_compile_error(
          e, source_text=source, default_filename='test.clover'
      )
      self.assertIn('test.clover:5:', formatted)
      self.assertIn(
          'error: Assertion test must be a boolean, got str', formatted
      )
      self.assertIn('assert "Yolo", "Hooray"', formatted)
      self.assertIn('^', formatted)

  def test_shaped_rejects_unnarrowed_pass_to_tensor(self):
    """Passing a `shaped` value to a `tensor` parameter without narrowing fails."""
    with self.assertRaisesRegex(
        ValueError, r'requires matching operand types.*shaped.*tensor'
    ):
      self._compile_code("""
def needs_tensor(t: tensor) -> bool:
  return t.shape is not None

def bad(s: shaped) -> bool:
  return needs_tensor(s)
""")

  def test_shaped_builtin_and_tensor_subtyping(self):
    """Verifies `shaped` builtin, `tensor <: shaped` upcast, and narrowing."""
    runtime_t = types_mod.RuntimeType()
    tensor_t = self.root_scope.get_type('tensor')
    struct_type = types_mod.StructType(
        'test.ShapedOp',
        {'input': runtime_t, 'output': tensor_t},
    )
    self.root_scope.add_type('test.ShapedOp', struct_type)
    self.root_scope.add_symbol(
        'test.ShapedOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )
    self._compile_code("""
def check_shaped(s: shaped) -> bool:
  return s.shape is not None

class ShapedOp(clover.Verifier, test.ShapedOp):
  def verify(self):
    if isinstance(self.input, shaped):
      assert check_shaped(self.input), 'input must be ranked'
      assert check_shaped(self.output), 'output must be ranked'
      assert isinstance(self.input, tensor), 'must be plain tensor'
      assert self.input.type == self.output.type, 'types match'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('sym_name = "shaped"', module_ir)
    self.assertIn('parent = "shaped"', module_ir)
    self.assertIn(
        '(!clover.typeref<tensor>) -> !clover.typeref<shaped>', module_ir
    )

  def test_tensor_narrowed_runtime_local_upcasts_via_tensor_for_shaped_helper(
      self,
  ):
    """A tensor-narrowed runtime local casts through `tensor`, not `shaped`."""
    runtime_t = types_mod.RuntimeType()
    struct_type = types_mod.StructType(
        'test.VariadicRuntimeOp',
        {'inputs': types_mod.ListType(runtime_t)},
    )
    self.root_scope.add_type('test.VariadicRuntimeOp', struct_type)
    self.root_scope.add_symbol(
        'test.VariadicRuntimeOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(struct_type),
        ),
    )
    self._compile_code("""
def check_shaped(s: shaped) -> bool:
  return s.shape is not None

class VariadicRuntimeOp(clover.Verifier, test.VariadicRuntimeOp):
  def verify(self):
    for i in range(len(self.inputs)):
      inp = self.inputs[i]
      if isinstance(inp, tensor) and check_shaped(inp):
        assert len(inp.shape) >= 0, 'ok'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertNotIn(
        '(!clover.runtime_type) -> !clover.typeref<shaped>', module_ir
    )
    self.assertIn(
        '(!clover.runtime_type) -> !clover.typeref<tensor>', module_ir
    )
    self.assertIn(
        '(!clover.typeref<tensor>) -> !clover.typeref<shaped>', module_ir
    )

  def test_shaped_container_invariance_and_reassignment_clears_narrowing(self):
    """Rejects covariant `list`/`optional` struct passes and stale narrowings."""
    with self.assertRaisesRegex(ValueError, 'requires matching operand types'):
      self._compile_code("""
def check_all(xs: list[shaped]) -> int:
  return len(xs)

def bad_list(ts: list[tensor]) -> int:
  return check_all(ts)
""")
    with self.assertRaisesRegex(ValueError, 'requires matching operand types'):
      self._compile_code("""
def check_opt(x: optional[shaped]) -> bool:
  return x is not None

def bad_opt(t: optional[tensor]) -> bool:
  return check_opt(t)
""")
    # Reassigning an unranked tensor onto a variable whose `.shape` was
    # previously narrowed must NOT keep the stale non-optional `shape` type.
    with self.assertRaisesRegex(ValueError, 'OptionalType|has no len|list'):
      self._compile_code("""
def stale_narrow(t1: tensor, t2: tensor) -> int:
  s = t1
  assert s.shape is not None, 'ranked'
  s = t2
  return len(s.shape)
""")


if __name__ == '__main__':
  absltest.main()
