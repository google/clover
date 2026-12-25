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

"""Unit tests for sequences.py."""

import ast

from absl.testing import absltest
from clover import clover_attrs
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import builtins
from clover.cloverc import cloverc_lib
from clover.cloverc import context as context_mod
from clover.cloverc import functions
from clover.cloverc import ir_utils
from clover.cloverc import scope as scope_mod
from clover.cloverc import sequences
from mlir import ir


class SequencesTest(absltest.TestCase):
  """Unit tests for sequence operations in cloverc."""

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

    self.ctx = context_mod.CompilationContext(
        src_filename='test.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
        module=self.mlir_module,
    )
    self.converter = cloverc_lib.CloverConverter(ctx=self.ctx)

  def _compile_code(self, code: str):
    tree = ast.parse(code)
    for stmt in tree.body:
      if isinstance(stmt, ast.ClassDef):
        functions.consider_classdef(stmt, self.ctx, cloverc_lib.CloverConverter)
      else:
        self.converter.visit(stmt)

  def test_list_literal_empty_unresolved(self):
    node = ast.parse('[]', mode='eval').body
    assert isinstance(node, ast.List)
    sequences.emit_list(self.converter, node)
    resolved = self.converter._get_resolved_node(node)
    self.assertIsInstance(resolved.type, types_mod.UnresolvedListType)
    self.assertEqual(resolved.constant_value, [])

  def test_list_literal_integers(self):
    self._compile_code('xs = [1, 2, 3]')
    sym = self.module_scope.get_symbol('xs')
    self.assertEqual(sym.type, types_mod.ListType(types_mod.DEFAULT_INT_TYPE))
    self.assertEqual(sym.constant_value, [1, 2, 3])
    self.assertTrue(self.mlir_module.operation.verify())

  def test_list_literal_type_mismatch_raises(self):
    with self.assertRaisesRegex(ValueError, 'Type mismatch in list'):
      self._compile_code('xs = [1, "hello"]')

  def test_subscript_indexing_constant(self):
    self._compile_code("""
xs = [10, 20, 30]
y = xs[1]
""")
    sym_y = self.module_scope.get_symbol('y')
    self.assertEqual(sym_y.type, types_mod.DEFAULT_INT_TYPE)
    self.assertEqual(sym_y.constant_value, 20)
    self.assertTrue(self.mlir_module.operation.verify())

  def test_subscript_indexing_negative_constant(self):
    self._compile_code("""
xs = [10, 20, 30]
y = xs[-1]
""")
    sym_y = self.module_scope.get_symbol('y')
    self.assertEqual(sym_y.type, types_mod.DEFAULT_INT_TYPE)
    self.assertEqual(sym_y.constant_value, 30)
    self.assertTrue(self.mlir_module.operation.verify())

  def test_subscript_indexing_out_of_bounds_raises(self):
    with self.assertRaisesRegex(ValueError, 'out of range'):
      self._compile_code("""
xs = [10, 20, 30]
y = xs[5]
""")

  def test_subscript_indexing_non_integer_raises(self):
    with self.assertRaisesRegex(ValueError, 'List index must be an integer'):
      self._compile_code("""
xs = [10, 20, 30]
y = xs["bad"]
""")

  def test_subscript_slicing(self):
    self._compile_code("""
xs = [10, 20, 30, 40]
s = xs[1:3]
""")
    sym_s = self.module_scope.get_symbol('s')
    self.assertEqual(sym_s.type, types_mod.ListType(types_mod.DEFAULT_INT_TYPE))
    self.assertEqual(sym_s.constant_value, [20, 30])
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn('clover.slice', str(self.mlir_module))

  def test_subscript_slicing_invalid_step_raises(self):
    with self.assertRaisesRegex(ValueError, 'Slice step must be omitted or'):
      self._compile_code("""
xs = [10, 20, 30]
s = xs[::2]
""")

  def test_subscript_type_annotations(self):
    int_type = self.root_scope.get_type('int')
    node_list = ast.parse('list[int]', mode='eval').body
    assert isinstance(node_list, ast.Subscript)
    sequences.emit_subscript(self.converter, node_list)
    resolved_list = self.converter._get_resolved_node(node_list)
    self.assertIsInstance(resolved_list.type, types_mod.TypeMetaType)
    self.assertEqual(
        resolved_list.type.represented_type,
        types_mod.ListType(int_type),
    )

    node_opt = ast.parse('optional[int]', mode='eval').body
    assert isinstance(node_opt, ast.Subscript)
    sequences.emit_subscript(self.converter, node_opt)
    resolved_opt = self.converter._get_resolved_node(node_opt)
    self.assertIsInstance(resolved_opt.type, types_mod.TypeMetaType)
    self.assertEqual(
        resolved_opt.type.represented_type,
        types_mod.OptionalType(int_type),
    )

  def test_in_comptime_unrolling(self):
    self._compile_code("""
x = 2
ok = x in [1, 2, 3]
not_ok = x not in [1, 2, 3]
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('clover.compare', module_ir)
    self.assertIn('clover.binop', module_ir)
    self.assertIn('clover.unaryop', module_ir)

  def test_in_empty_list_literal(self):
    self._compile_code("""
x = 2
ok = x in []
not_ok = x not in []
""")
    self.assertTrue(self.mlir_module.operation.verify())
    sym_ok = self.module_scope.get_symbol('ok')
    sym_not_ok = self.module_scope.get_symbol('not_ok')
    self.assertEqual(sym_ok.type, types_mod.BoolType())
    self.assertEqual(sym_not_ok.type, types_mod.BoolType())

  def test_in_runtime_contains(self):
    list_type = types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
    raw_list_op = clover_ops.literal(
        value=ir.ArrayAttr.get([
            ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 1),
            ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 2),
        ]),
        result=list_type.to_mlir_type(),
        loc=self.loc,
    )
    self.module_scope.add_symbol(
        'runtime_list',
        scope_mod.ResolvedNode(
            value=raw_list_op,
            type=list_type,
            constant_value=scope_mod.NOT_CONSTANT,
        ),
    )
    self._compile_code("""
x = 1
contained = x in runtime_list
not_contained = x not in runtime_list
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('clover.contains', module_ir)
    self.assertIn('clover.unaryop', module_ir)

  def test_tuple_literal(self):
    node = ast.parse('(1, 2, 3)', mode='eval').body
    assert isinstance(node, ast.Tuple)
    sequences.emit_tuple(self.converter, node)
    resolved = self.converter._get_resolved_node(node)
    self.assertEqual(resolved.type, types_mod.AnyType())
    self.assertEqual(resolved.constant_value, (1, 2, 3))

    node2 = ast.parse('(1, x)', mode='eval').body
    assert isinstance(node2, ast.Tuple)
    self.module_scope.add_symbol(
        'x',
        scope_mod.ResolvedNode(
            value=ir_utils.emit_int_literal(10, self.loc),
            type=types_mod.DEFAULT_INT_TYPE,
            constant_value=scope_mod.NOT_CONSTANT,
        ),
    )
    sequences.emit_tuple(self.converter, node2)
    resolved2 = self.converter._get_resolved_node(node2)
    self.assertEqual(resolved2.type, types_mod.AnyType())
    self.assertEqual(resolved2.constant_value, scope_mod.NOT_CONSTANT)

  def test_list_literal_rejects_non_materializable_type_meta_globals(self):
    for name, c_type in (
        ('f32', types_mod.TypeMetaType(types_mod.FloatType())),
        ('i32', types_mod.TypeMetaType(types_mod.IntegerType(32))),
        ('float', types_mod.TypeMetaType(types_mod.FloatType(None))),
        ('tensor', types_mod.TypeMetaType(types_mod.StructType('tensor'))),
        ('shaped', types_mod.TypeMetaType(types_mod.StructType('shaped'))),
    ):
      sym_val = clover_ops.get_global_symbol(
          result=types_mod.TypeMetaType().to_mlir_type(),
          name=ir.FlatSymbolRefAttr.get(name),
          loc=self.loc,
      )
      self.module_scope.add_symbol(
          name, scope_mod.ResolvedNode(value=sym_val, type=c_type)
      )

    # Concrete MLIR type globals materialize cleanly into a TypeMeta list.
    self._compile_code('ok_list = [f32, i32]')
    self.assertTrue(self.mlir_module.operation.verify())

    for bad_expr in ('bad1 = [f32, float]', 'bad2 = [tensor, shaped]'):
      with self.assertRaisesRegex(ValueError, r'Abstract type metadata'):
        self._compile_code(bad_expr)

  def test_value_subscript_indexes_variables_in_all_scopes(self):
    # Variables named `value` in local, module-level, and outer-captured scopes
    # must index normally while `value[T]` still works in type annotations.
    self._compile_code("""
value = [10, 20]

def get_global() -> int:
  return value[0]

def get_local(value: list[int], t: value[tensor]) -> int:
  y: value[shaped] = t
  assert y.type.shape is not None, 'ranked'
  return value[0]

def get_captured(value: list[int]) -> int:
  def inner() -> int:
    return value[1]
  return inner()
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn('clover.get_element', str(self.mlir_module))

if __name__ == '__main__':
  absltest.main()
