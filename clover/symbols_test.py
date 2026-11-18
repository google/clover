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

"""Tests for symbol formatting, mangling, and namespace validation."""

from absl.testing import absltest
from clover import symbols
from clover import types as types_mod
from mlir import ir
from mlir.dialects import func


class SymbolsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.allow_unregistered_dialects = True
    self.ctx_manager = self.ctx.__enter__()
    self.loc = ir.Location.unknown()
    self.loc_manager = self.loc.__enter__()

  def tearDown(self):
    self.loc_manager.__exit__(None, None, None)
    self.ctx_manager.__exit__(None, None, None)
    super().tearDown()

  def test_format_local_func_symbol_without_prefix(self):
    sym = symbols.format_local_func_symbol(
        module_prefix='',
        enclosing_func_names=['outer', 'inner'],
        func_name='local_fn',
    )
    self.assertEqual(sym, '_clover_local_outer__inner__local_fn')

  def test_format_local_func_symbol_with_prefix(self):
    sym = symbols.format_local_func_symbol(
        module_prefix='pkg::mod',
        enclosing_func_names=['pkg::mod::outer', 'pkg::mod::inner'],
        func_name='local_fn',
    )
    self.assertEqual(sym, 'pkg::mod::_clover_local_outer__inner__local_fn')

  def test_format_shadowed_symbol(self):
    existing = {'foo', 'foo.__shadowed_0', 'foo.__shadowed_1'}
    self.assertEqual(
        symbols.format_shadowed_symbol('foo', existing), 'foo.__shadowed_2'
    )
    self.assertEqual(
        symbols.format_shadowed_symbol('bar', existing), 'bar.__shadowed_0'
    )

  def test_is_shadowed_symbol(self):
    self.assertTrue(symbols.is_shadowed_symbol('fn.__shadowed_0'))
    self.assertTrue(symbols.is_shadowed_symbol('ns::fn.__shadowed_12'))
    self.assertFalse(symbols.is_shadowed_symbol('fn'))
    self.assertFalse(symbols.is_shadowed_symbol('ns::fn'))

  def test_module_symbol_prefix(self):
    p1 = types_mod.ModulePath(['helpers'])
    self.assertEqual(symbols.module_symbol_prefix(p1), 'helpers')
    p2 = types_mod.ModulePath(['a', 'b', 'c'])
    self.assertEqual(symbols.module_symbol_prefix(p2), 'a::b::c')

  def test_qualify_cpp_callee(self):
    self.assertEqual(
        symbols.qualify_cpp_callee('helpers::fn', 'mlir::test'),
        '::mlir::test::helpers::fn',
    )
    self.assertEqual(
        symbols.qualify_cpp_callee('helpers::fn', '::mlir::test'),
        '::mlir::test::helpers::fn',
    )
    self.assertEqual(
        symbols.qualify_cpp_callee('a.b::foo.bar', 'mlir::test'),
        '::mlir::test::a::b::foo_bar',
    )
    self.assertEqual(
        symbols.qualify_cpp_callee('root_fn', 'mlir::test'),
        '::mlir::test::root_fn',
    )
    self.assertEqual(
        symbols.qualify_cpp_callee('helpers.fn', 'mlir::test'),
        '::mlir::test::helpers_fn',
    )
    self.assertEqual(
        symbols.qualify_cpp_callee('helpers::fn', ''),
        'helpers::fn',
    )
    self.assertEqual(
        symbols.qualify_cpp_callee('helpers::fn', '::'),
        'helpers::fn',
    )
    self.assertEqual(
        symbols.qualify_cpp_callee('root_fn', ''),
        'root_fn',
    )

  def test_qualify_module_symbol(self):
    self.assertEqual(
        symbols.qualify_module_symbol('helpers', 'fn'), 'helpers::fn'
    )
    self.assertEqual(symbols.qualify_module_symbol('', 'fn'), 'fn')

  def test_split_and_unqualified_cpp_func_name(self):
    ns, fn = symbols.split_cpp_module_namespace('a::b::my_fn')
    self.assertEqual(ns, 'a::b')
    self.assertEqual(fn, 'my_fn')
    self.assertEqual(symbols.unqualified_cpp_func_name('a::b::my_fn'), 'my_fn')

    ns2, fn2 = symbols.split_cpp_module_namespace('root_fn')
    self.assertIsNone(ns2)
    self.assertEqual(fn2, 'root_fn')
    self.assertEqual(symbols.unqualified_cpp_func_name('root_fn'), 'root_fn')

  def test_is_module_or_shadowed_func(self):
    func_type = ir.FunctionType.get([], [])
    mod_op = func.FuncOp('helpers::fn', func_type)
    self.assertTrue(symbols.is_module_or_shadowed_func(mod_op))

    attr_op = func.FuncOp('fn', func_type)
    attr_op.attributes['clover.module'] = ir.StringAttr.get('helpers')
    self.assertTrue(symbols.is_module_or_shadowed_func(attr_op))

    shadowed_op = func.FuncOp('fn.__shadowed_0', func_type)
    self.assertTrue(symbols.is_module_or_shadowed_func(shadowed_op))

    plain_op = func.FuncOp('fn', func_type)
    self.assertFalse(symbols.is_module_or_shadowed_func(plain_op))

  def test_is_verifier_func(self):
    func_type = ir.FunctionType.get([], [])
    verifier_op = func.FuncOp('verify_test.DummyOp', func_type)
    verifier_op.attributes['clover_base_op'] = ir.StringAttr.get('test.DummyOp')
    self.assertTrue(symbols.is_verifier_func(verifier_op))

    # User helper function named 'verify_helper' without clover_base_op.
    user_verify_helper_op = func.FuncOp('verify_helper', func_type)
    self.assertFalse(symbols.is_verifier_func(user_verify_helper_op))

    helper_op = func.FuncOp('helper_fn', func_type)
    self.assertFalse(symbols.is_verifier_func(helper_op))

    mod_verifier_op = func.FuncOp('helpers::verify_foo', func_type)
    mod_verifier_op.attributes['clover_base_op'] = ir.StringAttr.get(
        'test.DummyOp'
    )
    self.assertFalse(symbols.is_verifier_func(mod_verifier_op))

    mod_user_helper_op = func.FuncOp('helpers::verify_helper', func_type)
    self.assertFalse(symbols.is_verifier_func(mod_user_helper_op))

    shadowed_verifier_op = func.FuncOp(
        'verify_test.DummyOp.__shadowed_0', func_type
    )
    shadowed_verifier_op.attributes['clover_base_op'] = ir.StringAttr.get(
        'test.DummyOp'
    )
    self.assertFalse(symbols.is_verifier_func(shadowed_verifier_op))

  def test_group_funcs_by_cpp_namespace(self):
    func_type = ir.FunctionType.get([], [])
    f1 = func.FuncOp('a::fn1', func_type)
    f2 = func.FuncOp('a::fn2', func_type)
    f3 = func.FuncOp('b::fn3', func_type)
    f4 = func.FuncOp('root_fn', func_type)
    groups = symbols.group_funcs_by_cpp_namespace([f1, f2, f3, f4])
    self.assertLen(groups, 3)
    self.assertEqual(groups[0][0], 'a')
    self.assertEqual(groups[0][1], [f1, f2])
    self.assertEqual(groups[1][0], 'b')
    self.assertEqual(groups[1][1], [f3])
    self.assertIsNone(groups[2][0])
    self.assertEqual(groups[2][1], [f4])

  def test_validate_module_namespace(self):
    # Valid namespaces without target namespace
    symbols.validate_module_namespace(['valid', 'helpers'])
    symbols.validate_module_namespace(['valid'])

    # Valid namespaces with target namespace
    symbols.validate_module_namespace(
        ['helpers'], target_namespace='mlir::test'
    )
    symbols.validate_module_namespace(['a', 'b'], target_namespace='mlir::test')

    # Clashes with reserved namespace
    with self.assertRaisesRegex(
        ValueError,
        r'Module namespace segment "std" clashes with reserved C\+\+ namespace'
        r' "std"',
    ):
      symbols.validate_module_namespace(['std'])

    with self.assertRaisesRegex(
        ValueError,
        r'Module namespace segment "llvm" clashes with reserved C\+\+ namespace'
        r' "llvm" \(module "foo.llvm" @ loc:1:1\)',
    ):
      symbols.validate_module_namespace(
          ['foo', 'llvm'], context='module "foo.llvm" @ loc:1:1'
      )

    with self.assertRaisesRegex(
        ValueError,
        r'Module namespace segment "mlir" clashes with reserved C\+\+ namespace'
        r' "mlir"',
    ):
      symbols.validate_module_namespace(
          ['foo', 'mlir'], target_namespace='other::test'
      )

    # Clashes with root target namespace
    with self.assertRaisesRegex(
        ValueError,
        r'Module namespace segment "my_target" clashes with target C\+\+'
        r' namespace "my_target"',
    ):
      symbols.validate_module_namespace(
          ['my_target', 'helpers'], target_namespace='::my_target::test'
      )

    with self.assertRaisesRegex(
        ValueError,
        r'Module namespace segment "my_target" clashes with target C\+\+'
        r' namespace "my_target" \(namespace "my_target::helpers"\)',
    ):
      symbols.validate_module_namespace(
          ['my_target', 'helpers'],
          target_namespace='my_target::test',
          context='namespace "my_target::helpers"',
      )


if __name__ == '__main__':
  absltest.main()
