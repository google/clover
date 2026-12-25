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

"""Unit tests for value_resolver."""

from __future__ import annotations

import ast
from typing import Any

from absl.testing import absltest
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import builtins
from clover.cloverc import ir_utils
from clover.cloverc import scope as scope_mod
from clover.cloverc import value_resolver
from mlir import ir
from mlir.dialects import func


class ValueResolverTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True
    self.ctx.__enter__()
    self.loc = ir.Location.file('test.py', 1, 0)
    self.loc.__enter__()
    self.module = ir.Module.create()
    self.ip = ir.InsertionPoint(self.module.body)
    self.ip.__enter__()

    root_scope = scope_mod.get_root_scope()
    root_scope.clear()
    builtins.init_builtins(root_scope)
    self.module_scope = root_scope.push_scope()
    self.scope = self.module_scope.push_scope()

  def tearDown(self):
    self.ip.__exit__(None, None, None)
    self.loc.__exit__(None, None, None)
    self.ctx.__exit__(None, None, None)
    super().tearDown()

  def test_builtin_functions_in_scope(self):
    for fn_name, expected_inputs, expected_output in [
        (
            'isinstance',
            [types_mod.AnyType(), types_mod.TypeMetaType()],
            types_mod.BoolType(),
        ),
        (
            'len',
            [types_mod.ListType(types_mod.AnyType())],
            types_mod.IntegerType(),
        ),
    ]:
      sym = self.scope.get_symbol(fn_name)
      self.assertIsInstance(sym.type, types_mod.FunctionType)
      self.assertEqual(sym.type.inputs, expected_inputs)
      self.assertEqual(sym.type.output(), expected_output)
      self.assertEqual(self.scope.get_type(fn_name), sym.type)
      self.assertIsInstance(sym.value, clover_ops.DeclareFnOp)
      self.assertEqual(sym.value.operation.name, 'clover.declare_fn')

    with self.assertRaises(ValueError):
      self.scope.get_symbol('size')
    with self.assertRaises(ValueError):
      self.scope.get_type('size')

    # Verify that len's parameter type describes concrete lists.
    len_fn = self.scope.get_symbol('len')
    self.assertIsInstance(len_fn.type, types_mod.FunctionType)
    len_param_type = len_fn.type.inputs[0]
    self.assertTrue(
        len_param_type.describes(types_mod.ListType(types_mod.IntegerType(32)))
    )

  def test_get_operation(self):
    self.assertIsNone(ir_utils.get_operation(None))

    int_type = self.scope.get_type('int')
    assert int_type is not None
    c_val = clover_ops.literal(
        value=ir.IntegerAttr.get(int_type.to_mlir_type(), 42),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    op = ir_utils.get_operation(c_val)
    self.assertIsInstance(op, ir.Operation)
    if isinstance(op, ir.Operation):
      self.assertEqual(op.name, 'clover.literal')

    fn_type = ir.FunctionType.get([ir.IntegerType.get_signed(32)], [])
    fn = func.FuncOp('test_fn', fn_type, loc=self.loc)
    entry_block = fn.add_entry_block()
    arg = entry_block.arguments[0]
    self.assertEqual(ir_utils.get_operation(arg), entry_block)

  def test_can_localize_and_localize_value_dispatch_agreement(self):
    int_type = self.scope.get_type('int')
    assert int_type is not None

    lit_val = clover_ops.literal(
        value=ir.IntegerAttr.get(int_type.to_mlir_type(), 10),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    sym_val = clover_ops.get_global_symbol(
        result=int_type.to_mlir_type(),
        name=ir.FlatSymbolRefAttr.get('global_var'),
        loc=self.loc,
    )
    scoped_member_val = clover_ops.get_scoped_member(
        value=sym_val,
        member_name=ir.StringAttr.get('member'),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    list_val = clover_ops.list(
        elements=[lit_val],
        result=types_mod.ListType(int_type).to_mlir_type(),
        loc=self.loc,
    )

    ops_by_name = {
        'clover.get_global_symbol': sym_val,
        'clover.get_scoped_member': scoped_member_val,
        'clover.list': list_val,
        'clover.literal': lit_val,
    }

    # Verify every key in _REMATERIALIZERS is covered and both functions agree.
    self.assertEqual(
        set(ops_by_name.keys()),
        set(value_resolver._REMATERIALIZERS.keys()),
    )
    for op_name, val in ops_by_name.items():
      self.assertTrue(
          value_resolver.can_localize_value(val),
          f'Expected can_localize_value to return True for {op_name}',
      )
      localized = value_resolver.localize_value(val, self.loc)
      self.assertIsInstance(localized, ir.Value)
      self.assertEqual(ir_utils.defining_op_name(localized), op_name)
      try_localized = value_resolver.try_localize_value(val, self.loc)
      self.assertIsNotNone(try_localized)
      self.assertEqual(ir_utils.defining_op_name(try_localized), op_name)

    # Verify rejection of a non-localizable operation.
    non_localizable_val = clover_ops.cast(
        result=int_type.to_mlir_type(),
        input=lit_val,
        loc=self.loc,
    )
    self.assertFalse(value_resolver.can_localize_value(non_localizable_val))
    self.assertIsNone(
        value_resolver.try_localize_value(non_localizable_val, self.loc)
    )
    with self.assertRaisesRegex(
        ValueError,
        'Cannot localize module-level value defined by clover.cast',
    ):
      value_resolver.localize_value(non_localizable_val, self.loc)

  def test_can_localize_value(self):
    self.assertFalse(value_resolver.can_localize_value(None))
    int_type = self.scope.get_type('int')
    assert int_type is not None

    const_val = clover_ops.literal(
        value=ir.IntegerAttr.get(int_type.to_mlir_type(), 10),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    self.assertTrue(value_resolver.can_localize_value(const_val))

    sym_val = clover_ops.get_global_symbol(
        result=int_type.to_mlir_type(),
        name=ir.FlatSymbolRefAttr.get('global_var'),
        loc=self.loc,
    )
    self.assertTrue(value_resolver.can_localize_value(sym_val))

    list_t = types_mod.ListType(int_type)
    list_val = clover_ops.list(
        elements=[const_val],
        result=list_t.to_mlir_type(),
        loc=self.loc,
    )
    self.assertTrue(value_resolver.can_localize_value(list_val))

    decl_op = clover_ops.declare_builtin_type(
        sym_name=ir.StringAttr.get('foo'), loc=self.loc
    )
    self.assertFalse(value_resolver.can_localize_value(decl_op))

  def test_localize_value(self):
    int_type = self.scope.get_type('int')
    assert int_type is not None

    sym_val = clover_ops.get_global_symbol(
        result=int_type.to_mlir_type(),
        name=ir.FlatSymbolRefAttr.get('global_var'),
        loc=self.loc,
    )
    localized_sym = value_resolver.localize_value(sym_val, self.loc)
    self.assertIsInstance(localized_sym, ir.Value)
    op_sym = ir_utils.get_operation(localized_sym)
    self.assertIsInstance(op_sym, ir.Operation)
    if isinstance(op_sym, ir.Operation):
      self.assertEqual(op_sym.name, 'clover.get_global_symbol')

    const_val = clover_ops.literal(
        value=ir.IntegerAttr.get(int_type.to_mlir_type(), 10),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    localized_const = value_resolver.localize_value(const_val, self.loc)
    self.assertIsInstance(localized_const, ir.Value)
    op_const = ir_utils.get_operation(localized_const)
    self.assertIsInstance(op_const, ir.Operation)
    if isinstance(op_const, ir.Operation):
      self.assertEqual(op_const.name, 'clover.literal')

    list_t = types_mod.ListType(int_type)
    list_op = clover_ops.list(
        elements=[const_val],
        result=list_t.to_mlir_type(),
        loc=self.loc,
    )
    localized_list = value_resolver.localize_value(list_op, self.loc)
    self.assertIsInstance(localized_list, ir.Value)
    op_list = ir_utils.get_operation(localized_list)
    self.assertIsInstance(op_list, ir.Operation)
    if isinstance(op_list, ir.Operation):
      self.assertEqual(op_list.name, 'clover.list')

  def test_try_localize_value(self):
    self.assertIsNone(value_resolver.try_localize_value(None, self.loc))
    int_type = self.scope.get_type('int')
    assert int_type is not None

    const_val = clover_ops.literal(
        value=ir.IntegerAttr.get(int_type.to_mlir_type(), 10),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    localized = value_resolver.try_localize_value(const_val, self.loc)
    self.assertIsNotNone(localized)
    self.assertIsInstance(localized, ir.Value)
    self.assertEqual(ir_utils.defining_op_name(localized), 'clover.literal')

    decl_op = clover_ops.declare_builtin_type(
        sym_name=ir.StringAttr.get('foo'), loc=self.loc
    )
    self.assertIsNone(value_resolver.try_localize_value(decl_op, self.loc))

  def test_lookup_class_constant(self):
    """Tests lookup_class_constant on AST attributes matching class constants."""
    struct_type = types_mod.StructType(
        name='tfl.add', members={'lhs': types_mod.DEFAULT_INT_TYPE}
    )
    class_scope = self.module_scope.push_scope()
    class_scope.class_struct_mnemonic = struct_type.mnemonic()
    const_resolved = scope_mod.ResolvedNode(
        value=None, type=types_mod.DEFAULT_INT_TYPE, constant_value=42
    )
    class_scope.class_constants['MY_CONST'] = const_resolved

    func_scope = class_scope.push_scope()
    func_scope.add_symbol(
        'self',
        scope_mod.ResolvedNode(value=None, type=struct_type),
    )

    # Valid attribute: self.MY_CONST
    node = ast.parse('self.MY_CONST', mode='eval').body
    found = value_resolver.lookup_class_constant(node, func_scope)
    self.assertIs(found, const_resolved)

    # Non-existent attribute: self.UNKNOWN
    node_unknown = ast.parse('self.UNKNOWN', mode='eval').body
    self.assertIsNone(
        value_resolver.lookup_class_constant(node_unknown, func_scope)
    )

    # Unknown base symbol: other.MY_CONST
    node_other = ast.parse('other.MY_CONST', mode='eval').body
    self.assertIsNone(
        value_resolver.lookup_class_constant(node_other, func_scope)
    )

    # Non-attribute node: 42
    node_num = ast.parse('42', mode='eval').body
    self.assertIsNone(
        value_resolver.lookup_class_constant(node_num, func_scope)
    )

    # None scope
    self.assertIsNone(value_resolver.lookup_class_constant(node, None))

  def test_lookup_named_constant(self):
    """Tests lookup_named_constant across class, imported, and module sources."""
    struct_type = types_mod.StructType(
        name='tfl.add', members={'lhs': types_mod.DEFAULT_INT_TYPE}
    )
    class_scope = self.module_scope.push_scope()
    class_scope.class_struct_mnemonic = struct_type.mnemonic()
    class_const = scope_mod.ResolvedNode(
        value=None, type=types_mod.DEFAULT_INT_TYPE, constant_value=42
    )
    class_scope.class_constants['CLASS_CONST'] = class_const

    func_scope = class_scope.push_scope()
    func_scope.add_symbol(
        'self',
        scope_mod.ResolvedNode(value=None, type=struct_type),
    )

    # Module constant
    module_const = scope_mod.ResolvedNode(
        value=None, type=types_mod.DEFAULT_INT_TYPE, constant_value=100
    )
    self.module_scope.add_symbol('MODULE_CONST', module_const)

    # Imported constant
    global_ctx = scope_mod.get_global_context()
    h_mod_path = types_mod.ModulePath(['helpers'])
    h_scope = self.module_scope.get_root_scope().push_scope()
    imported_const = scope_mod.ResolvedNode(
        value=None, type=types_mod.DEFAULT_INT_TYPE, constant_value=200
    )
    h_scope.symbol_table['IMPORTED_CONST'] = imported_const
    global_ctx.modules[h_mod_path] = h_scope
    self.module_scope.imported_modules.add(h_mod_path)
    func_scope.add_symbol(
        'helpers',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.ImportType(h_mod_path)
        ),
    )

    # Class source
    node_class = ast.parse('self.CLASS_CONST', mode='eval').body
    found_class = value_resolver.lookup_named_constant(node_class, func_scope)
    self.assertIsNotNone(found_class)
    assert found_class is not None
    self.assertEqual(found_class.kind, 'class')
    self.assertIs(found_class.node, class_const)

    # Module source
    node_mod = ast.parse('MODULE_CONST', mode='eval').body
    found_mod = value_resolver.lookup_named_constant(node_mod, func_scope)
    self.assertIsNotNone(found_mod)
    assert found_mod is not None
    self.assertEqual(found_mod.kind, 'module')
    self.assertIs(found_mod.node, module_const)

    # Imported source
    node_imp = ast.parse('helpers.IMPORTED_CONST', mode='eval').body
    found_imp = value_resolver.lookup_named_constant(node_imp, func_scope)
    self.assertIsNotNone(found_imp)
    assert found_imp is not None
    self.assertEqual(found_imp.kind, 'imported')
    self.assertIs(found_imp.node, imported_const)

  def test_coerce_constant_unified_sources_bool(self):
    """Tests coerce_constant for BoolType from class, imported, and module sources."""
    struct_type = types_mod.StructType(
        name='tfl.add', members={'lhs': types_mod.DEFAULT_INT_TYPE}
    )
    class_scope = self.module_scope.push_scope()
    class_scope.class_struct_mnemonic = struct_type.mnemonic()
    class_scope.class_constants['FLAG'] = scope_mod.ResolvedNode(
        value=None, type=types_mod.BoolType(), constant_value=True
    )
    func_scope = class_scope.push_scope()
    func_scope.add_symbol(
        'self', scope_mod.ResolvedNode(value=None, type=struct_type)
    )

    self.module_scope.add_symbol(
        'MOD_FLAG',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.BoolType(), constant_value=False
        ),
    )

    global_ctx = scope_mod.get_global_context()
    h_mod_path = types_mod.ModulePath(['helpers'])
    h_scope = self.module_scope.get_root_scope().push_scope()
    h_scope.symbol_table['FLAG'] = scope_mod.ResolvedNode(
        value=None, type=types_mod.BoolType(), constant_value=True
    )
    global_ctx.modules[h_mod_path] = h_scope
    self.module_scope.imported_modules.add(h_mod_path)
    func_scope.add_symbol(
        'helpers',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.ImportType(h_mod_path)
        ),
    )

    bool_type = types_mod.BoolType()
    for expr in ('self.FLAG', 'helpers.FLAG', 'MOD_FLAG'):
      node = ast.parse(expr, mode='eval').body
      coerced = value_resolver.coerce_constant(
          node, bool_type, 'loc', self.loc, scope=func_scope
      )
      self.assertIsNotNone(coerced, f'Failed to coerce {expr}')
      assert coerced is not None
      _, ret_type = coerced
      self.assertEqual(ret_type, bool_type)

  def test_coerce_constant_unified_sources_str(self):
    """Tests coerce_constant for StringType from class, imported, and module sources."""
    struct_type = types_mod.StructType(
        name='tfl.add', members={'lhs': types_mod.DEFAULT_INT_TYPE}
    )
    class_scope = self.module_scope.push_scope()
    class_scope.class_struct_mnemonic = struct_type.mnemonic()
    class_scope.class_constants['TAG'] = scope_mod.ResolvedNode(
        value=None, type=types_mod.StringType(), constant_value='class_tag'
    )
    func_scope = class_scope.push_scope()
    func_scope.add_symbol(
        'self', scope_mod.ResolvedNode(value=None, type=struct_type)
    )

    self.module_scope.add_symbol(
        'MOD_TAG',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.StringType(), constant_value='mod_tag'
        ),
    )

    global_ctx = scope_mod.get_global_context()
    h_mod_path = types_mod.ModulePath(['helpers'])
    h_scope = self.module_scope.get_root_scope().push_scope()
    h_scope.symbol_table['TAG'] = scope_mod.ResolvedNode(
        value=None, type=types_mod.StringType(), constant_value='imp_tag'
    )
    global_ctx.modules[h_mod_path] = h_scope
    self.module_scope.imported_modules.add(h_mod_path)
    func_scope.add_symbol(
        'helpers',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.ImportType(h_mod_path)
        ),
    )

    str_type = types_mod.StringType()
    for expr in ('self.TAG', 'helpers.TAG', 'MOD_TAG'):
      node = ast.parse(expr, mode='eval').body
      coerced = value_resolver.coerce_constant(
          node, str_type, 'loc', self.loc, scope=func_scope
      )
      self.assertIsNotNone(coerced, f'Failed to coerce {expr}')
      assert coerced is not None
      _, ret_type = coerced
      self.assertEqual(ret_type, str_type)

  def test_coerce_constant_constrained_str_and_list(self):
    """Tests coerce_constant with constrained StringType and ListType(StringType)."""
    enum_str_type = types_mod.StringType(values=('NONE', 'RELU'))
    list_enum_str_type = types_mod.ListType(enum_str_type)

    allowed_node = ast.parse("'RELU'", mode='eval').body
    coerced = value_resolver.coerce_constant(
        allowed_node, enum_str_type, 'loc', self.loc, scope=self.scope
    )
    self.assertIsNotNone(coerced)
    assert coerced is not None
    _, ret_type = coerced
    self.assertEqual(ret_type, enum_str_type)

    disallowed_node = ast.parse("'BOGUS'", mode='eval').body
    self.assertIsNone(
        value_resolver.coerce_constant(
            disallowed_node, enum_str_type, 'loc', self.loc, scope=self.scope
        )
    )

    allowed_list_node = ast.parse("['NONE', 'RELU']", mode='eval').body
    coerced_list = value_resolver.coerce_constant(
        allowed_list_node, list_enum_str_type, 'loc', self.loc, scope=self.scope
    )
    self.assertIsNotNone(coerced_list)
    assert coerced_list is not None
    _, ret_list_type = coerced_list
    self.assertEqual(ret_list_type, list_enum_str_type)

    disallowed_list_node = ast.parse("['NONE', 'BOGUS']", mode='eval').body
    self.assertIsNone(
        value_resolver.coerce_constant(
            disallowed_list_node,
            list_enum_str_type,
            'loc',
            self.loc,
            scope=self.scope,
        )
    )

  def test_coerce_constant_unified_sources_list(self):
    """Tests coerce_constant for ListType from class, imported, and module sources."""
    struct_type = types_mod.StructType(
        name='tfl.add', members={'lhs': types_mod.DEFAULT_INT_TYPE}
    )
    elem_type = types_mod.DEFAULT_INT_TYPE
    lit1 = ir_utils.as_value(ir_utils.emit_constant(1, elem_type, loc=self.loc))
    lit2 = ir_utils.as_value(ir_utils.emit_constant(2, elem_type, loc=self.loc))
    list_op = clover_ops.list(
        result=types_mod.ListType(elem_type).to_mlir_type(),
        elements=[lit1, lit2],
        loc=self.loc,
    )

    class_scope = self.module_scope.push_scope()
    class_scope.class_struct_mnemonic = struct_type.mnemonic()
    class_scope.class_constants['ITEMS'] = scope_mod.ResolvedNode(
        value=ir_utils.as_value(list_op),
        type=types_mod.ListType(elem_type),
        constant_value=[1, 2],
    )
    func_scope = class_scope.push_scope()
    func_scope.add_symbol(
        'self', scope_mod.ResolvedNode(value=None, type=struct_type)
    )

    self.module_scope.add_symbol(
        'MOD_ITEMS',
        scope_mod.ResolvedNode(
            value=ir_utils.as_value(list_op),
            type=types_mod.ListType(elem_type),
            constant_value=[1, 2],
        ),
    )

    global_ctx = scope_mod.get_global_context()
    h_mod_path = types_mod.ModulePath(['helpers'])
    h_scope = self.module_scope.get_root_scope().push_scope()
    h_scope.symbol_table['ITEMS'] = scope_mod.ResolvedNode(
        value=ir_utils.as_value(list_op),
        type=types_mod.ListType(elem_type),
        constant_value=[1, 2],
    )
    global_ctx.modules[h_mod_path] = h_scope
    self.module_scope.imported_modules.add(h_mod_path)
    func_scope.add_symbol(
        'helpers',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.ImportType(h_mod_path)
        ),
    )

    list_type = types_mod.ListType(elem_type)
    for expr in ('self.ITEMS', 'helpers.ITEMS', 'MOD_ITEMS'):
      node = ast.parse(expr, mode='eval').body
      coerced = value_resolver.coerce_constant(
          node, list_type, 'loc', self.loc, scope=func_scope
      )
      self.assertIsNotNone(coerced, f'Failed to coerce {expr}')
      assert coerced is not None
      _, ret_type = coerced
      self.assertEqual(ret_type, list_type)

  def test_resolve_list_elements_and_type_attribute_constants(self):
    """Tests resolve_list_elements_and_type with class and imported list constants."""
    struct_type = types_mod.StructType(
        name='tfl.add', members={'lhs': types_mod.DEFAULT_INT_TYPE}
    )
    elem_type = types_mod.DEFAULT_INT_TYPE
    lit1 = ir_utils.as_value(
        ir_utils.emit_constant(10, elem_type, loc=self.loc)
    )
    lit2 = ir_utils.as_value(
        ir_utils.emit_constant(20, elem_type, loc=self.loc)
    )
    list_op = clover_ops.list(
        result=types_mod.ListType(elem_type).to_mlir_type(),
        elements=[lit1, lit2],
        loc=self.loc,
    )

    class_scope = self.module_scope.push_scope()
    class_scope.class_struct_mnemonic = struct_type.mnemonic()
    class_scope.class_constants['ITEMS'] = scope_mod.ResolvedNode(
        value=ir_utils.as_value(list_op),
        type=types_mod.ListType(elem_type),
        constant_value=[10, 20],
    )
    func_scope = class_scope.push_scope()
    func_scope.add_symbol(
        'self', scope_mod.ResolvedNode(value=None, type=struct_type)
    )

    global_ctx = scope_mod.get_global_context()
    h_mod_path = types_mod.ModulePath(['helpers'])
    h_scope = self.module_scope.get_root_scope().push_scope()
    h_scope.symbol_table['ITEMS'] = scope_mod.ResolvedNode(
        value=ir_utils.as_value(list_op),
        type=types_mod.ListType(elem_type),
        constant_value=[10, 20],
    )
    global_ctx.modules[h_mod_path] = h_scope
    self.module_scope.imported_modules.add(h_mod_path)
    func_scope.add_symbol(
        'helpers',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.ImportType(h_mod_path)
        ),
    )

    for expr in ('self.ITEMS', 'helpers.ITEMS'):
      node = ast.parse(expr, mode='eval').body
      elems, resolved_elem_type = value_resolver.resolve_list_elements_and_type(
          node,
          elem_type,
          self.loc,
          func_scope,
          visit_node_cb=lambda n: scope_mod.ResolvedNode(
              value=None, type=elem_type
          ),
      )
      self.assertLen(elems, 2)
      self.assertEqual(resolved_elem_type, elem_type)

  def _coerce_and_record(
      self,
      node: ast.AST,
      target_type: types_mod.Type,
  ) -> tuple[
      tuple[ir.Value, types_mod.Type] | None,
      dict[ast.AST, scope_mod.ResolvedNode],
  ]:
    """Coerces a constant AST node to target_type and records resolved nodes."""
    resolved_nodes = {}

    def resolve_cb(
        node: ast.AST,
        value: scope_mod.ResolvedValue,
        cloverc_type: types_mod.Type,
        constant_value: Any = scope_mod.NOT_CONSTANT,
    ) -> None:
      resolved_nodes[node] = scope_mod.ResolvedNode(
          value=value, type=cloverc_type, constant_value=constant_value
      )

    res = value_resolver.coerce_constant(
        node=node,
        target_type=target_type,
        loc_str='test.clover:1:0',
        loc=self.loc,
        scope=self.scope,
        resolve_cb=resolve_cb,
    )
    return res, resolved_nodes

  def test_coerce_constant_success(self):
    """Tests successful constant coercion for integer types."""
    node_int = ast.parse('200', mode='eval').body
    target_ui8 = types_mod.IntegerType(8, signed=False)
    res, resolved_nodes = self._coerce_and_record(node_int, target_ui8)
    self.assertIsNotNone(res)
    assert res is not None
    val, typ = res
    self.assertEqual(typ, target_ui8)
    op = ir_utils.get_operation(val)
    self.assertIsInstance(op, ir.Operation)
    if isinstance(op, ir.Operation):
      self.assertEqual(op.name, 'clover.literal')
    self.assertIn(node_int, resolved_nodes)
    self.assertTrue(resolved_nodes[node_int].is_constant)
    self.assertEqual(resolved_nodes[node_int].constant_value, 200)
    self.assertEqual(ir_utils.get_constant_value(resolved_nodes[node_int]), 200)

  def test_coerce_constant_forwards_constant_value_bool(self):
    """Tests that boolean constant values are preserved during coercion."""
    node_bool = ast.parse('True', mode='eval').body
    res, resolved_nodes = self._coerce_and_record(
        node_bool, types_mod.BoolType()
    )
    self.assertIsNotNone(res)
    self.assertIn(node_bool, resolved_nodes)
    self.assertTrue(resolved_nodes[node_bool].is_constant)
    self.assertIs(resolved_nodes[node_bool].constant_value, True)
    self.assertIs(ir_utils.get_constant_value(resolved_nodes[node_bool]), True)

  def test_coerce_constant_forwards_constant_value_none(self):
    """Tests that None constant values are preserved for NoneType coercion."""
    node_none = ast.parse('None', mode='eval').body
    res, resolved_nodes = self._coerce_and_record(
        node_none, types_mod.NoneType()
    )
    self.assertIsNotNone(res)
    self.assertIn(node_none, resolved_nodes)
    self.assertTrue(resolved_nodes[node_none].is_constant)
    self.assertIsNone(resolved_nodes[node_none].constant_value)
    self.assertIsNone(ir_utils.get_constant_value(resolved_nodes[node_none]))

  def test_coerce_constant_forwards_constant_value_optional(self):
    """Tests that None constant values are preserved for OptionalType coercion."""
    node_none = ast.parse('None', mode='eval').body
    res, resolved_nodes = self._coerce_and_record(
        node_none, types_mod.OptionalType(types_mod.IntegerType(32))
    )
    self.assertIsNotNone(res)
    self.assertIn(node_none, resolved_nodes)
    self.assertTrue(resolved_nodes[node_none].is_constant)
    self.assertIsNone(resolved_nodes[node_none].constant_value)
    self.assertIsNone(ir_utils.get_constant_value(resolved_nodes[node_none]))

  def test_coerce_constant_forwards_constant_value_string(self):
    """Tests that string constant values are preserved during coercion."""
    node_str = ast.parse('"hello"', mode='eval').body
    res, resolved_nodes = self._coerce_and_record(
        node_str, types_mod.StringType()
    )
    self.assertIsNotNone(res)
    self.assertIn(node_str, resolved_nodes)
    self.assertTrue(resolved_nodes[node_str].is_constant)
    self.assertEqual(resolved_nodes[node_str].constant_value, 'hello')
    self.assertEqual(
        ir_utils.get_constant_value(resolved_nodes[node_str]), 'hello'
    )

  def test_coerce_constant_empty_list_success(self):
    """Tests that empty list literals can be coerced to ListType."""
    node_list = ast.parse('[]', mode='eval').body
    target_list = types_mod.ListType(types_mod.IntegerType(32))
    coerced_result, resolved_nodes = self._coerce_and_record(
        node_list, target_list
    )
    self.assertIsNotNone(coerced_result)
    assert coerced_result is not None
    coerced_val, coerced_type = coerced_result
    self.assertEqual(coerced_type, target_list)
    op = ir_utils.get_operation(coerced_val)
    self.assertIsInstance(op, ir.Operation)
    assert isinstance(op, ir.Operation)
    self.assertEqual(op.name, 'clover.list')
    self.assertEmpty(op.operands)
    self.assertIn(node_list, resolved_nodes)
    self.assertEqual(ir_utils.get_constant_value(resolved_nodes[node_list]), [])

  def test_coerce_constant_non_empty_list_success(self):
    """Tests recursive coercion of non-empty list literals to ListType."""
    node_list = ast.parse('[1, 2]', mode='eval').body
    target_list = types_mod.ListType(types_mod.IntegerType(32))
    coerced_result, resolved_nodes = self._coerce_and_record(
        node_list, target_list
    )
    self.assertIsNotNone(coerced_result)
    assert coerced_result is not None
    coerced_val, coerced_type = coerced_result
    self.assertEqual(coerced_type, target_list)
    op = ir_utils.get_operation(coerced_val)
    self.assertIsInstance(op, ir.Operation)
    assert isinstance(op, ir.Operation)
    self.assertEqual(op.name, 'clover.list')
    self.assertLen(op.operands, 2)
    self.assertEqual(str(op.operands[0].type), 'i32')
    self.assertEqual(str(op.operands[1].type), 'i32')
    self.assertIn(node_list, resolved_nodes)
    self.assertEqual(
        ir_utils.get_constant_value(resolved_nodes[node_list]), [1, 2]
    )

  def test_coerce_constant_nested_empty_list_success(self):
    """Tests that nested empty lists like [[]] can be recursively coerced."""
    node_list = ast.parse('[[]]', mode='eval').body
    target_list = types_mod.ListType(
        types_mod.ListType(types_mod.IntegerType(32))
    )
    coerced_result, resolved_nodes = self._coerce_and_record(
        node_list, target_list
    )
    self.assertIsNotNone(coerced_result)
    assert coerced_result is not None
    _, coerced_type = coerced_result
    self.assertEqual(coerced_type, target_list)
    self.assertIn(node_list, resolved_nodes)
    self.assertEqual(
        ir_utils.get_constant_value(resolved_nodes[node_list]), [[]]
    )

  def test_coerce_constant_list_uncoercible_element_returns_none(self):
    """Tests that list coercion returns None if an element cannot be coerced."""
    node_list = ast.parse('["hello"]', mode='eval').body
    target_list = types_mod.ListType(types_mod.IntegerType(32))
    coerced_result = value_resolver.coerce_constant(
        node=node_list,
        target_type=target_list,
        loc_str='test.clover:1:0',
        loc=self.loc,
    )
    self.assertIsNone(coerced_result)

  def test_coerce_constant_empty_list_to_non_list_returns_none(self):
    """Tests that empty list literals cannot be coerced to non-ListType."""
    node_list = ast.parse('[]', mode='eval').body
    coerced_result = value_resolver.coerce_constant(
        node=node_list,
        target_type=types_mod.IntegerType(32),
        loc_str='test.clover:1:0',
        loc=self.loc,
    )
    self.assertIsNone(coerced_result)

  def test_coerce_constant_invalid_type_returns_none(self):
    node_int = ast.parse('123', mode='eval').body
    # Integer literal cannot be coerced to StringType
    self.assertIsNone(
        value_resolver.coerce_constant(
            node=node_int,
            target_type=types_mod.StringType(),
            loc_str='test.clover:1:0',
            loc=self.loc,
            scope=self.scope,
        )
    )
    # Integer literal cannot be coerced to BoolType
    self.assertIsNone(
        value_resolver.coerce_constant(
            node=node_int,
            target_type=types_mod.BoolType(),
            loc_str='test.clover:1:0',
            loc=self.loc,
            scope=self.scope,
        )
    )
    # String literal cannot be coerced to IntegerType
    node_str = ast.parse('"hello"', mode='eval').body
    self.assertIsNone(
        value_resolver.coerce_constant(
            node=node_str,
            target_type=types_mod.IntegerType(32),
            loc_str='test.clover:1:0',
            loc=self.loc,
            scope=self.scope,
        )
    )

  def test_coerce_constant_out_of_range_raises(self):
    node_overflow = ast.parse('300', mode='eval').body
    target_ui8 = types_mod.IntegerType(8, signed=False)
    with self.assertRaisesRegex(ValueError, 'out of range'):
      value_resolver.coerce_constant(
          node=node_overflow,
          target_type=target_ui8,
          loc_str='test.clover:1:0',
          loc=self.loc,
          scope=self.scope,
      )

  def test_resolve_annotation_name(self):
    annot = ast.parse('int', mode='eval').body
    dummy_type = self.scope.get_type('int')
    assert dummy_type is not None
    res = value_resolver.resolve_annotation(
        annot,
        'argument',
        'test.py:1:0',
        self.scope,
        lambda _: scope_mod.ResolvedNode(value=None, type=dummy_type),
    )
    self.assertEqual(res, self.scope.get_type('int'))

  def test_resolve_annotation_meta_type(self):
    annot = ast.parse('list[int]', mode='eval').body
    int_type = self.scope.get_type('int')
    assert int_type is not None
    list_int_type = types_mod.ListType(int_type)
    meta_type = types_mod.TypeMetaType(list_int_type)

    res = value_resolver.resolve_annotation(
        annot,
        'argument',
        'test.py:1:0',
        self.scope,
        lambda _: scope_mod.ResolvedNode(value=None, type=meta_type),
    )
    self.assertEqual(res, list_int_type)

  def test_resolve_global_list(self):
    int_type = types_mod.IntegerType(32)
    list_type = types_mod.ListType(int_type)
    c1 = clover_ops.literal(
        value=ir.IntegerAttr.get(int_type.to_mlir_type(), 1),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    list_val = clover_ops.list(
        result=list_type.to_mlir_type(),
        elements=[c1],
        loc=self.loc,
    )
    self.module_scope.add_symbol(
        'GLOBAL_L', scope_mod.ResolvedNode(list_val, list_type)
    )

    elems, elem_typ = value_resolver.resolve_global_list(
        'GLOBAL_L', int_type, self.loc, self.scope
    )
    self.assertLen(elems, 1)
    self.assertEqual(elem_typ, int_type)

  def test_resolve_list_elements_and_type_success(self):
    int_type = types_mod.IntegerType(32)
    c1 = clover_ops.literal(
        value=ir.IntegerAttr.get(int_type.to_mlir_type(), 1),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    c2 = clover_ops.literal(
        value=ir.IntegerAttr.get(int_type.to_mlir_type(), 2),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    ast_list = ast.List(
        elts=[ast.Constant(value=1), ast.Constant(value=2)],
        ctx=ast.Load(),
    )
    elems, elem_type = value_resolver.resolve_list_elements_and_type(
        ast_list,
        int_type,
        self.loc,
        self.scope,
        lambda elt: (
            scope_mod.ResolvedNode(value=c1, type=int_type)
            if isinstance(elt, ast.Constant) and elt.value == 1
            else scope_mod.ResolvedNode(value=c2, type=int_type)
        ),
    )
    self.assertEqual(elems, [c1, c2])
    self.assertEqual(elem_type, int_type)

  def test_resolve_list_elements_and_type_mismatch_raises(self):
    int_type = types_mod.IntegerType(32)
    str_type = types_mod.StringType()
    c_int = clover_ops.literal(
        value=ir.IntegerAttr.get(int_type.to_mlir_type(), 1),
        result=int_type.to_mlir_type(),
        loc=self.loc,
    )
    ast_list = ast.List(
        elts=[ast.Constant(value=1), ast.Constant(value='str')],
        ctx=ast.Load(),
    )
    with self.assertRaisesRegex(ValueError, 'Type mismatch in list'):
      value_resolver.resolve_list_elements_and_type(
          ast_list,
          int_type,
          self.loc,
          self.scope,
          lambda elt: (
              scope_mod.ResolvedNode(value=c_int, type=int_type)
              if isinstance(elt, ast.Constant) and isinstance(elt.value, int)
              else scope_mod.ResolvedNode(value=c_int, type=str_type)
          ),
      )

  def test_widen_integer_to_default(self):
    i32_type = types_mod.IntegerType(32)
    si64_type = types_mod.DEFAULT_INT_TYPE
    v_i32 = clover_ops.literal(
        value=ir.IntegerAttr.get(i32_type.to_mlir_type(), 3),
        result=i32_type.to_mlir_type(),
        loc=self.loc,
    )
    v_si64 = clover_ops.literal(
        value=ir.IntegerAttr.get(si64_type.to_mlir_type(), 7),
        result=si64_type.to_mlir_type(),
        loc=self.loc,
    )
    widened_i32, widened_type = value_resolver.widen_integer_to_default(
        v_i32, i32_type, self.loc
    )
    self.assertEqual(widened_type, si64_type)
    cast_op = ir_utils.get_operation(widened_i32)
    assert isinstance(cast_op, ir.Operation)
    self.assertEqual(cast_op.name, 'clover.cast')

    kept_si64, kept_type = value_resolver.widen_integer_to_default(
        v_si64, types_mod.IntegerType(), self.loc
    )
    self.assertEqual(kept_type, si64_type)
    self.assertEqual(kept_si64, v_si64)

  def test_static_list_length_with_resolved_node(self):
    si64_type = types_mod.DEFAULT_INT_TYPE
    list_type = types_mod.ListType(si64_type)
    c0 = clover_ops.literal(
        value=ir.IntegerAttr.get(si64_type.to_mlir_type(), 0),
        result=si64_type.to_mlir_type(),
        loc=self.loc,
    )
    c2 = clover_ops.literal(
        value=ir.IntegerAttr.get(si64_type.to_mlir_type(), 2),
        result=si64_type.to_mlir_type(),
        loc=self.loc,
    )
    base_list = clover_ops.list(
        result=list_type.to_mlir_type(),
        elements=[c0, c2, c0],
        loc=self.loc,
    )
    sliced = clover_ops.slice(
        result=list_type.to_mlir_type(),
        sequence=base_list,
        start=c0,
        stop=c2,
        loc=self.loc,
    )
    self.assertIsNone(value_resolver.static_list_length(sliced, self.scope))
    resolved = scope_mod.ResolvedNode(
        value=sliced, type=list_type, constant_value=[0, 2]
    )
    self.assertEqual(
        value_resolver.static_list_length(sliced, self.scope, resolved), 2
    )

  def test_coerce_struct_value_hierarchy(self):
    shaped_t = types_mod.StructType(
        'shaped',
        members={
            'element_type': types_mod.TypeMetaType(),
            'shape': types_mod.OptionalType(
                types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
            ),
        },
    )
    tensor_t = types_mod.StructType('tensor', parent=shaped_t)
    other_t = types_mod.StructType('other')
    self.scope.add_type('shaped', shaped_t)
    self.scope.add_type('tensor', tensor_t)
    self.scope.add_type('other', other_t)

    v_tensor = clover_ops.call(
        result=tensor_t.to_mlir_type(),
        callee='make_tensor',
        args=[],
        loc=self.loc,
    )
    v_shaped = clover_ops.call(
        result=shaped_t.to_mlir_type(),
        callee='make_shaped',
        args=[],
        loc=self.loc,
    )
    v_runtime = clover_ops.call(
        result=types_mod.RuntimeType().to_mlir_type(),
        callee='make_runtime',
        args=[],
        loc=self.loc,
    )

    v_any = clover_ops.call(
        result=types_mod.AnyType().to_mlir_type(),
        callee='make_any',
        args=[],
        loc=self.loc,
    )

    def _assert_cast(val: ir.Value, target: types_mod.Type, expected_ir: str):
      coerced = value_resolver.coerce_struct_value(
          val, target, self.scope, self.loc
      )
      self.assertEqual(str(coerced.type), expected_ir)
      cast_op = ir_utils.get_operation(coerced)
      self.assertIsInstance(cast_op, ir.Operation)
      assert isinstance(cast_op, ir.Operation)
      self.assertEqual(cast_op.name, 'clover.cast')

    # Exact match and non-struct targets are no-ops.
    self.assertEqual(
        value_resolver.coerce_struct_value(
            v_tensor, tensor_t, self.scope, self.loc
        ),
        v_tensor,
    )
    self.assertEqual(
        value_resolver.coerce_struct_value(
            v_runtime, types_mod.AnyType(), self.scope, self.loc
        ),
        v_runtime,
    )
    # Upcast, downcast, narrowed runtime_type, and narrowed any all emit casts.
    _assert_cast(v_tensor, shaped_t, '!clover.typeref<shaped>')
    _assert_cast(v_shaped, tensor_t, '!clover.typeref<tensor>')
    _assert_cast(v_runtime, shaped_t, '!clover.typeref<shaped>')
    _assert_cast(v_any, shaped_t, '!clover.typeref<shaped>')

    # A runtime_type narrowed to a strict subtype (e.g. `tensor`) and coerced
    # to a supertype (`shaped`) emits a two-step cast (`runtime_type -> tensor
    # -> shaped`) rather than casting directly to the supertype.
    chained = value_resolver.coerce_struct_value(
        v_runtime, shaped_t, self.scope, self.loc, narrowed_type=tensor_t
    )
    self.assertEqual(str(chained.type), '!clover.typeref<shaped>')
    outer_cast = ir_utils.get_operation(chained)
    self.assertIsInstance(outer_cast, ir.Operation)
    assert isinstance(outer_cast, ir.Operation)
    self.assertEqual(outer_cast.name, 'clover.cast')
    self.assertEqual(
        str(outer_cast.operands[0].type), '!clover.typeref<tensor>'
    )
    inner_cast = ir_utils.get_operation(outer_cast.operands[0])
    self.assertIsInstance(inner_cast, ir.Operation)
    assert isinstance(inner_cast, ir.Operation)
    self.assertEqual(inner_cast.name, 'clover.cast')
    self.assertEqual(inner_cast.operands[0], v_runtime)

    # Unrelated struct coercion raises.
    with self.assertRaisesRegex(ValueError, 'Cannot coerce SSA value'):
      value_resolver.coerce_struct_value(
          v_tensor, other_t, self.scope, self.loc
      )

  def test_resolve_annotation_value_type(self):
    tensor_t = types_mod.StructType('tensor')
    self.scope.add_type('tensor', tensor_t)
    self.scope.add_type('int', types_mod.IntegerType())

    annot_int = ast.parse('value[int]', mode='eval').body
    self.assertEqual(
        value_resolver.resolve_annotation(
            annot_int,
            kind='Parameter',
            loc_str='test.clover:1:1',
            scope=self.scope,
            visit_node_cb=lambda n: self.fail(f'unexpected visit: {n}'),
        ),
        types_mod.ValueType(types_mod.IntegerType()),
    )
    annot_tensor = ast.parse('value[tensor]', mode='eval').body
    self.assertEqual(
        value_resolver.resolve_annotation(
            annot_tensor,
            kind='Parameter',
            loc_str='test.clover:2:1',
            scope=self.scope,
            visit_node_cb=lambda n: self.fail(f'unexpected visit: {n}'),
        ),
        types_mod.ValueType(tensor_t),
    )

    # Invalid nested `ValueType` preserves source location formatting.
    annot_nested = ast.parse('value[value[int]]', mode='eval').body
    with self.assertRaisesRegex(
        ValueError, r'Cannot nest ValueType.*@ test\.clover:3:1'
    ):
      value_resolver.resolve_annotation(
          annot_nested,
          kind='Parameter',
          loc_str='test.clover:3:1',
          scope=self.scope,
          visit_node_cb=lambda n: self.fail(f'unexpected visit: {n}'),
      )

    # Tuple and slice subscripts in `value[...]` are rejected upfront.
    for bad_expr in ('value[int, float]', 'value[1:2]'):
      bad_annot = ast.parse(bad_expr, mode='eval').body
      with self.assertRaisesRegex(ValueError, r'single type argument'):
        value_resolver.resolve_annotation(
            annot=bad_annot,
            kind='Param x',
            loc_str='test.clover:4:1',
            scope=self.scope,
            visit_node_cb=lambda n: self.fail(f'unexpected visit: {n}'),
        )

  def _make_dummy_call(self, clover_type: types_mod.Type, callee: str):
    return clover_ops.call(
        result=clover_type.to_mlir_type(),
        callee=callee,
        args=[],
        loc=self.loc,
    )

  def _assert_val_cast(
      self, src_val, dst_type, expected_mlir, *, narrowed=None
  ):
    res = value_resolver.coerce_struct_value(
        src_val, dst_type, self.scope, self.loc, narrowed_type=narrowed
    )
    cast_op = ir_utils.get_operation(res)
    self.assertIsInstance(cast_op, ir.Operation)
    assert isinstance(cast_op, ir.Operation)
    self.assertEqual(cast_op.name, 'clover.cast')
    self.assertEqual(str(res.type), expected_mlir)
    return res, cast_op

  def _register_value_hierarchy(self):
    shaped_t = types_mod.StructType('shaped')
    tensor_t = types_mod.StructType('tensor', parent=shaped_t)
    other_t = types_mod.StructType('other')
    self.scope.add_type('shaped', shaped_t)
    self.scope.add_type('tensor', tensor_t)
    self.scope.add_type('other', other_t)
    return shaped_t, tensor_t, other_t

  def test_coerce_value_type_hierarchy_and_two_step_cast(self):
    shaped_t, tensor_t, _ = self._register_value_hierarchy()
    val_shaped = types_mod.ValueType(shaped_t)
    val_tensor = types_mod.ValueType(tensor_t)
    val_rt = types_mod.ValueType(types_mod.RuntimeType())
    val_any = types_mod.ValueType(types_mod.AnyType())
    val_bool = types_mod.ValueType(types_mod.BoolType())

    v_tensor = self._make_dummy_call(val_tensor, 'make_val_tensor')
    v_shaped = self._make_dummy_call(val_shaped, 'make_val_shaped')
    v_rt = self._make_dummy_call(val_rt, 'make_val_rt')
    v_any = self._make_dummy_call(val_any, 'make_val_any')

    # Exact matches (struct, Any, runtime_type) are no-ops.
    for val, target in (
        (v_tensor, val_tensor),
        (v_any, val_any),
        (v_rt, val_rt),
    ):
      self.assertEqual(
          value_resolver.coerce_struct_value(val, target, self.scope, self.loc),
          val,
      )

    self._assert_val_cast(
        v_tensor, val_shaped, '!clover.value<!clover.typeref<shaped>>'
    )
    self._assert_val_cast(
        v_shaped, val_tensor, '!clover.value<!clover.typeref<tensor>>'
    )
    self._assert_val_cast(v_rt, val_bool, '!clover.value<i1>')
    self._assert_val_cast(v_any, val_bool, '!clover.value<i1>')
    self._assert_val_cast(
        v_any, val_tensor, '!clover.value<!clover.typeref<tensor>>'
    )
    self._assert_val_cast(
        v_rt, val_any, '!clover.value<!clover.clover_type<ANY>>'
    )
    self._assert_val_cast(
        v_tensor, val_any, '!clover.value<!clover.clover_type<ANY>>'
    )

    # Two-step cast: Value(RuntimeType) -> Value(tensor) -> Value(shaped).
    _, outer_cast = self._assert_val_cast(
        v_rt,
        val_shaped,
        '!clover.value<!clover.typeref<shaped>>',
        narrowed=val_tensor,
    )
    step1 = outer_cast.operands[0]
    step1_op = ir_utils.get_operation(step1)
    self.assertIsInstance(step1_op, ir.Operation)
    assert isinstance(step1_op, ir.Operation)
    self.assertEqual(step1_op.name, 'clover.cast')
    self.assertEqual(str(step1.type), '!clover.value<!clover.typeref<tensor>>')
    self.assertEqual(step1_op.operands[0], v_rt)

  def test_coerce_value_type_wildcards_and_i1(self):
    val_i32 = types_mod.ValueType(types_mod.IntegerType(32))
    val_wild_int = types_mod.ValueType(types_mod.IntegerType())
    val_f16 = types_mod.ValueType(types_mod.FloatType.parse('f16'))
    val_wild_float = types_mod.ValueType(types_mod.FloatType(None))
    val_cplx_f16 = types_mod.ValueType(
        types_mod.ComplexType(types_mod.FloatType.parse('f16'))
    )
    val_wild_cplx = types_mod.ValueType(types_mod.ComplexType())
    any_mlir = '!clover.value<!clover.clover_type<ANY>>'

    self._assert_val_cast(
        self._make_dummy_call(val_i32, 'make_val_i32'), val_wild_int, any_mlir
    )
    self._assert_val_cast(
        self._make_dummy_call(val_f16, 'make_val_f16'), val_wild_float, any_mlir
    )
    self._assert_val_cast(
        self._make_dummy_call(val_cplx_f16, 'make_val_cplx_f16'),
        val_wild_cplx,
        any_mlir,
    )

    # `value[i1]` (narrowed `IntegerType(1)`) casts to `value[int]` (`ANY`),
    # whereas `value[bool]` is rejected.
    v_i1 = self._make_dummy_call(
        types_mod.ValueType(types_mod.BoolType()), 'make_val_i1'
    )
    self._assert_val_cast(
        v_i1,
        val_wild_int,
        any_mlir,
        narrowed=types_mod.ValueType(types_mod.IntegerType(1)),
    )
    with self.assertRaisesRegex(ValueError, 'Cannot coerce SSA value'):
      value_resolver.coerce_struct_value(
          v_i1,
          val_wild_int,
          self.scope,
          self.loc,
          narrowed_type=types_mod.ValueType(types_mod.BoolType()),
      )

    # Chained narrowing: wildcard `ANY` with narrowed `value[i32]` -> `i32`.
    v_wild = self._make_dummy_call(val_wild_int, 'make_val_wild_int')
    self._assert_val_cast(
        v_wild, val_i32, '!clover.value<i32>', narrowed=val_i32
    )

  def test_coerce_value_type_rejects_incompatible_sources(self):
    _, tensor_t, other_t = self._register_value_hierarchy()
    val_tensor = types_mod.ValueType(tensor_t)
    val_other = types_mod.ValueType(other_t)
    val_bool = types_mod.ValueType(types_mod.BoolType())
    val_any = types_mod.ValueType(types_mod.AnyType())
    val_rt = types_mod.ValueType(types_mod.RuntimeType())
    val_i32 = types_mod.ValueType(types_mod.IntegerType(32))

    bare_tensor = self._make_dummy_call(tensor_t, 'make_bare_tensor')
    v_tensor = self._make_dummy_call(val_tensor, 'make_val_tensor')
    v_i32 = self._make_dummy_call(val_i32, 'make_val_i32')

    for target in (val_tensor, val_bool, val_any):
      with self.assertRaisesRegex(ValueError, 'non-ValueType'):
        value_resolver.coerce_struct_value(
            bare_tensor, target, self.scope, self.loc
        )

    for src, target in (
        (v_tensor, val_other),
        (v_tensor, val_rt),
        (v_i32, types_mod.ValueType(types_mod.FloatType())),
        (v_i32, types_mod.ValueType(types_mod.IntegerType(32, signed=True))),
    ):
      with self.assertRaisesRegex(ValueError, 'Cannot coerce SSA value'):
        value_resolver.coerce_struct_value(src, target, self.scope, self.loc)


if __name__ == '__main__':
  absltest.main()
