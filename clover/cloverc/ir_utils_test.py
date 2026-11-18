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

"""Unit tests for ir_utils."""

from __future__ import annotations

from typing import Any

from absl.testing import absltest
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import ir_utils
from clover.cloverc import scope as scope_mod
from mlir import ir


class MockResolvedNode:
  """Mock for scope.ResolvedNode to test get_operation and constant extraction."""

  def __init__(self, value: Any, value_type: types_mod.Type | None = None):
    self.value = value
    self.type = value_type if value_type is not None else types_mod.NoneType()


class IrUtilsTest(absltest.TestCase):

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

  def tearDown(self):
    self.ip.__exit__(None, None, None)
    self.loc.__exit__(None, None, None)
    self.ctx.__exit__(None, None, None)
    super().tearDown()

  def test_as_value(self):
    int_t = types_mod.DEFAULT_INT_TYPE
    val = ir_utils.emit_int_literal(42, self.loc, int_t)
    self.assertIsInstance(val, ir.Value)
    op_view = val.owner
    self.assertIsInstance(op_view, ir.OpView)
    self.assertEqual(ir_utils.as_value(op_view), val)
    self.assertEqual(ir_utils.as_value(val), val)

  def test_defining_op_name(self):
    int_t = types_mod.DEFAULT_INT_TYPE
    val = ir_utils.emit_int_literal(42, self.loc, int_t)
    self.assertIsInstance(val, ir.Value)
    op_view = val.owner
    self.assertIsInstance(op_view, ir.OpView)
    raw_op = op_view.operation
    self.assertIsInstance(raw_op, ir.Operation)
    mock_node = MockResolvedNode(val, int_t)
    mock_none = MockResolvedNode(None, int_t)

    self.assertEqual(ir_utils.defining_op_name(val), 'clover.literal')
    self.assertEqual(ir_utils.defining_op_name(op_view), 'clover.literal')
    self.assertEqual(ir_utils.defining_op_name(raw_op), 'clover.literal')
    self.assertEqual(ir_utils.defining_op_name(mock_node), 'clover.literal')
    self.assertIsNone(ir_utils.defining_op_name(None))
    self.assertIsNone(ir_utils.defining_op_name(mock_none))

  def test_emit_constant_bool(self):
    bool_t = types_mod.BoolType()
    op_true = ir_utils.emit_constant(True, bool_t, self.loc)
    op_false = ir_utils.emit_constant(False, bool_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op_true))
    self.assertTrue(ir_utils.is_constant(op_false))
    self.assertIs(ir_utils.get_constant_value(op_true), True)
    self.assertIs(ir_utils.get_constant_value(op_false), False)

  def test_emit_constant_empty_list(self):
    list_t = types_mod.ListType(types_mod.IntegerType(width=64, signed=True))
    op = ir_utils.emit_constant([], list_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op))
    self.assertEqual(ir_utils.get_constant_value(op), [])

  def test_emit_constant_float(self):
    float_t = types_mod.FloatType(types_mod.FloatFormat.F32)
    op = ir_utils.emit_constant(3.14, float_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op))
    val = ir_utils.get_constant_value(op)
    self.assertAlmostEqual(val, 3.14, places=2)

  def test_emit_constant_integer(self):
    int_t = types_mod.IntegerType(width=64, signed=True)
    op = ir_utils.emit_constant(42, int_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op))
    self.assertEqual(ir_utils.get_constant_value(op), 42)

  def test_emit_constant_list(self):
    int_t = types_mod.IntegerType(width=64, signed=True)
    list_t = types_mod.ListType(int_t)
    op = ir_utils.emit_constant([1, 2, 3], list_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op))
    self.assertEqual(ir_utils.get_constant_value(op), [1, 2, 3])

  def test_emit_constant_nested_list(self):
    int_t = types_mod.IntegerType(width=64, signed=True)
    nested_list_t = types_mod.ListType(types_mod.ListType(int_t))
    op = ir_utils.emit_constant([[1, 2], [3, 4]], nested_list_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op))
    self.assertEqual(ir_utils.get_constant_value(op), [[1, 2], [3, 4]])

  def test_emit_constant_none(self):
    none_t = types_mod.NoneType()
    op = ir_utils.emit_constant(None, none_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op))
    self.assertIsNone(ir_utils.get_constant_value(op))

    opt_t = types_mod.OptionalType(types_mod.IntegerType(width=64, signed=True))
    op_opt = ir_utils.emit_constant(None, opt_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op_opt))
    self.assertIsNone(ir_utils.get_constant_value(op_opt))

  def test_emit_constant_str(self):
    str_t = types_mod.StringType()
    op = ir_utils.emit_constant('hello', str_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op))
    self.assertEqual(ir_utils.get_constant_value(op), 'hello')

  def test_emit_int_literal(self):
    val = ir_utils.emit_int_literal(7, self.loc)
    self.assertIsInstance(val, ir.Value)
    self.assertEqual(str(val.type), 'si64')
    self.assertTrue(ir_utils.is_constant(val))
    self.assertEqual(ir_utils.get_constant_value(val), 7)

    ui32_type = types_mod.IntegerType(width=32, signed=False)
    ui32_val = ir_utils.emit_int_literal(15, self.loc, int_type=ui32_type)
    self.assertIsInstance(ui32_val, ir.Value)
    self.assertEqual(str(ui32_val.type), 'ui32')
    self.assertTrue(ir_utils.is_constant(ui32_val))
    self.assertEqual(ir_utils.get_constant_value(ui32_val), 15)

  def test_get_constant_value_composite(self):
    int_t = types_mod.IntegerType(width=64, signed=True)
    list_t = types_mod.ListType(int_t)
    nested_t = types_mod.ListType(list_t)
    op_flat = ir_utils.emit_constant([10, 20], list_t, self.loc)
    op_nested = ir_utils.emit_constant([[1, 2], [3, 4]], nested_t, self.loc)

    self.assertEqual(ir_utils.get_constant_value(op_flat), [10, 20])
    self.assertEqual(ir_utils.get_constant_value(op_nested), [[1, 2], [3, 4]])

  def test_get_constant_value_scalar(self):
    int_t = types_mod.IntegerType(width=64, signed=True)
    bool_t = types_mod.BoolType()
    str_t = types_mod.StringType()
    float_t = types_mod.FloatType(types_mod.FloatFormat.F32)

    op_int = ir_utils.emit_constant(123, int_t, self.loc)
    op_bool = ir_utils.emit_constant(True, bool_t, self.loc)
    op_str = ir_utils.emit_constant('test', str_t, self.loc)
    op_float = ir_utils.emit_constant(2.5, float_t, self.loc)

    self.assertEqual(ir_utils.get_constant_value(op_int), 123)
    self.assertEqual(ir_utils.get_constant_value(op_bool), True)
    self.assertEqual(ir_utils.get_constant_value(op_str), 'test')
    self.assertEqual(ir_utils.get_constant_value(op_float), 2.5)

    # Test via MockResolvedNode
    node = MockResolvedNode(op_int, int_t)
    self.assertEqual(ir_utils.get_constant_value(node), 123)

  def test_get_operation(self):
    self.assertIsNone(ir_utils.get_operation(None))
    int_t = types_mod.IntegerType(width=64, signed=True)
    op_int = ir_utils.emit_constant(7, int_t, self.loc)

    # OpView
    raw_op = ir_utils.get_operation(op_int)
    self.assertIsInstance(raw_op, ir.Operation)

    # ir.Operation
    self.assertEqual(ir_utils.get_operation(raw_op), raw_op)

    # ir.Value
    val = raw_op.results[0]
    self.assertEqual(ir_utils.get_operation(val), raw_op)

    # Object with .value (e.g. MockResolvedNode)
    node = MockResolvedNode(val, int_t)
    self.assertEqual(ir_utils.get_operation(node), raw_op)

  def test_infer_constant_type(self):
    self.assertEqual(ir_utils.infer_constant_type(True), types_mod.BoolType())
    self.assertEqual(
        ir_utils.infer_constant_type(1.5), types_mod.DEFAULT_FLOAT_TYPE
    )
    self.assertEqual(
        ir_utils.infer_constant_type(42), types_mod.DEFAULT_INT_TYPE
    )
    self.assertEqual(
        ir_utils.infer_constant_type('abc'), types_mod.StringType()
    )
    self.assertEqual(ir_utils.infer_constant_type(None), types_mod.NoneType())
    self.assertIsNone(ir_utils.infer_constant_type((1, 2)))
    self.assertIsNone(ir_utils.infer_constant_type([1, 2]))

  def test_is_constant(self):
    self.assertFalse(ir_utils.is_constant(None))
    int_t = types_mod.IntegerType(width=64, signed=True)
    op_int = ir_utils.emit_constant(1, int_t, self.loc)
    self.assertTrue(ir_utils.is_constant(op_int))
    raw_op = ir_utils.get_operation(op_int)
    self.assertIsNotNone(raw_op)
    self.assertTrue(ir_utils.is_constant(raw_op))

    # DeclareBuiltinType is not a constant
    decl_op = clover_ops.declare_builtin_type(
        sym_name=ir.StringAttr.get('foo'), loc=self.loc
    )
    self.assertFalse(ir_utils.is_constant(decl_op))

  def test_resolved_node_constant(self):
    node = scope_mod.ResolvedNode(
        value=None, type=types_mod.NoneType(), constant_value=42
    )
    self.assertTrue(ir_utils.is_constant(node))
    self.assertEqual(ir_utils.get_constant_value(node), 42)

  def test_resolved_node_constant_none(self):
    node = scope_mod.ResolvedNode(
        value=None, type=types_mod.NoneType(), constant_value=None
    )
    self.assertTrue(ir_utils.is_constant(node))
    self.assertIsNone(ir_utils.get_constant_value(node))

  def test_resolved_node_not_constant(self):
    node = scope_mod.ResolvedNode(value=None, type=types_mod.NoneType())
    self.assertFalse(ir_utils.is_constant(node))
    self.assertIsNone(ir_utils.get_constant_value(node))

  def test_resolved_node_not_constant_with_non_constant_op(self):
    decl_op = clover_ops.declare_builtin_type(
        sym_name=ir.StringAttr.get('foo'), loc=self.loc
    )
    node = scope_mod.ResolvedNode(value=decl_op, type=types_mod.NoneType())
    self.assertFalse(ir_utils.is_constant(node))
    self.assertIsNone(ir_utils.get_constant_value(node))


if __name__ == '__main__':
  absltest.main()
