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

"""Unit tests for context.CompilationContext."""

import ast

from absl.testing import absltest
from clover.cloverc import context as context_mod
from clover.cloverc import scope as scope_mod
from mlir import ir
from mlir.dialects import func


class ContextTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.mlir_ctx = ir.Context()
    self.mlir_ctx.load_all_available_dialects()
    self.mlir_ctx.allow_unregistered_dialects = True
    self.enter_context(self.mlir_ctx)

    self.root_scope = scope_mod.Scope(parent=None)
    self.module_scope = self.root_scope.push_scope()

  def test_initialization_default_root_scope(self):
    ctx = context_mod.CompilationContext(
        src_filename='test_file.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
    )
    self.assertEqual(ctx.src_filename, 'test_file.clover')
    self.assertIs(ctx.current_scope, self.module_scope)
    self.assertIs(ctx.root_scope, self.root_scope)
    self.assertIs(ctx.mlir_context, self.mlir_ctx)
    self.assertIsNone(ctx.module)

  def test_initialization_explicit(self):
    loc = ir.Location.file('custom.clover', 1, 0)
    custom_module = ir.Module.create(loc=loc)
    ctx = context_mod.CompilationContext(
        src_filename='custom.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
        module=custom_module,
    )
    self.assertEqual(ctx.src_filename, 'custom.clover')
    self.assertIs(ctx.current_scope, self.module_scope)
    self.assertIs(ctx.root_scope, self.root_scope)
    self.assertIs(ctx.mlir_context, self.mlir_ctx)
    self.assertIs(ctx.module, custom_module)

  def test_push_and_pop_scope(self):
    ctx = context_mod.CompilationContext(
        src_filename='test.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
    )
    child = ctx.push_scope()
    self.assertIs(ctx.current_scope, child)
    self.assertIs(child.parent, self.module_scope)
    self.assertFalse(child.is_function_scope)

    func_child = ctx.push_scope(is_function_scope=True)
    self.assertTrue(func_child.is_function_scope)
    self.assertIs(ctx.pop_scope(), func_child)

    popped = ctx.pop_scope()
    self.assertIs(popped, child)
    self.assertIs(ctx.current_scope, self.module_scope)

  def test_pop_top_level_scope_raises_error(self):
    ctx = context_mod.CompilationContext(
        src_filename='test.clover',
        current_scope=self.root_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
    )
    with self.assertRaises(ValueError):
      ctx.pop_scope()

  def test_scope_guard_pushes_and_restores(self):
    ctx = context_mod.CompilationContext(
        src_filename='test.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
    )
    with ctx.scope_guard() as inner_scope:
      self.assertIs(ctx.current_scope, inner_scope)
      self.assertIs(inner_scope.parent, self.module_scope)
      self.assertFalse(inner_scope.is_function_scope)

    with ctx.scope_guard(is_function_scope=True) as func_scope:
      self.assertIs(ctx.current_scope, func_scope)
      self.assertTrue(func_scope.is_function_scope)

    self.assertIs(ctx.current_scope, self.module_scope)

  def test_scope_guard_restores_on_exception(self):
    ctx = context_mod.CompilationContext(
        src_filename='test.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
    )
    with self.assertRaises(RuntimeError):
      with ctx.scope_guard():
        raise RuntimeError('intentional error')

    self.assertIs(ctx.current_scope, self.module_scope)

  def test_get_module_scope(self):
    ctx = context_mod.CompilationContext(
        src_filename='test.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
    )
    self.assertIs(ctx.get_module_scope(), self.module_scope)

    ctx.push_scope()
    ctx.push_scope()
    self.assertIs(ctx.get_module_scope(), self.module_scope)

  def test_location_helpers(self):
    ctx = context_mod.CompilationContext(
        src_filename='my_file.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
    )
    tree = ast.parse('y = 42\n')
    node = tree.body[0]

    loc_str = ctx.get_location_str(node)
    self.assertEqual(loc_str, 'my_file.clover:1:0')

    ir_loc = ctx.get_ir_location(node)
    self.assertIsInstance(ir_loc, ir.Location)
    self.assertIn('my_file.clover', str(ir_loc))

  def test_insertion_guard_with_block(self):
    loc = ir.Location.file('mod.clover', 1, 0)
    mod = ir.Module.create(loc=loc)
    ctx = context_mod.CompilationContext(
        src_filename='mod.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        module=mod,
    )
    fn_type = ir.FunctionType.get([], [])
    with ctx.insertion_guard(mod.body):
      fn = func.FuncOp('test_fn', fn_type, loc=loc)
      entry = fn.add_entry_block()
      with ctx.insertion_guard(entry):
        func.ReturnOp([], loc=loc)

    self.assertIn('test_fn', str(mod))

  def test_insertion_guard_with_insertion_point(self):
    loc = ir.Location.file('mod.clover', 1, 0)
    mod = ir.Module.create(loc=loc)
    ctx = context_mod.CompilationContext(
        src_filename='mod.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        module=mod,
    )
    ip = ir.InsertionPoint(mod.body)
    with ctx.insertion_guard(ip):
      func.FuncOp('ip_fn', ir.FunctionType.get([], []), loc=loc)

    self.assertIn('ip_fn', str(mod))

  def test_insertion_guard_invalid_target_type(self):
    ctx = context_mod.CompilationContext(
        src_filename='mod.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
    )
    with self.assertRaises(TypeError):
      with ctx.insertion_guard('invalid_target'):  # pyrefly: ignore[bad-argument-type]
        pass

  def test_module_map_normalization_and_deduplication(self):
    ctx = context_mod.CompilationContext(
        src_filename='mod.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        module_map={
            'foo.bar': ['a/b/../b/c.clover', 'a/b/c.clover', 'x/y.clover'],
            'baz': 'd/e.clover',
        },
    )
    self.assertEqual(
        ctx.module_map,
        {
            'foo.bar': ('a/b/c.clover', 'x/y.clover'),
            'baz': ('d/e.clover',),
        },
    )

  def test_module_map_shadowing_builtin_raises(self):
    with self.assertRaisesRegex(
        ValueError, 'Module "clover" cannot shadow built-in module'
    ):
      context_mod.CompilationContext(
          src_filename='mod.clover',
          current_scope=self.module_scope,
          mlir_context=self.mlir_ctx,
          module_map={'clover': 'custom/clover.clover'},
      )
    with self.assertRaisesRegex(
        ValueError, 'Module "broadcast" cannot shadow built-in module'
    ):
      context_mod.CompilationContext(
          src_filename='mod.clover',
          current_scope=self.module_scope,
          mlir_context=self.mlir_ctx,
          module_map={'broadcast': 'custom/bcast.clover'},
      )

  def test_module_map_invalid_identifier_raises(self):
    with self.assertRaisesRegex(
        ValueError, 'Invalid module name "foo..bar" in module_map'
    ):
      context_mod.CompilationContext(
          src_filename='mod.clover',
          current_scope=self.module_scope,
          mlir_context=self.mlir_ctx,
          module_map={'foo..bar': 'a/b.clover'},
      )

  def test_module_map_reserved_cpp_namespace_raises(self):
    for reserved in ('detail', 'llvm', 'mlir', 'std'):
      with self.assertRaisesRegex(
          ValueError,
          f'Module namespace segment "{reserved}" clashes with reserved C\\+\\+'
          f' namespace "{reserved}" \\(module "{reserved}"\\)',
      ):
        context_mod.CompilationContext(
            src_filename='mod.clover',
            current_scope=self.module_scope,
            mlir_context=self.mlir_ctx,
            module_map={reserved: f'a/{reserved}.clover'},
        )

  def test_module_map_nested_reserved_cpp_namespace_raises(self):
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
        context_mod.CompilationContext(
            src_filename='mod.clover',
            current_scope=self.module_scope,
            mlir_context=self.mlir_ctx,
            module_map={mod_name: f'a/{mod_name}.clover'},
        )


if __name__ == '__main__':
  absltest.main()
