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

"""Unit tests for comptime_eval."""

import ast
from typing import Any
from unittest import mock

from absl.testing import absltest
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import comptime_eval
from clover.cloverc import ir_utils
from clover.cloverc import scope as scope_mod
from mlir import ir


class ComptimeEvalTest(absltest.TestCase):
  """Unit tests for interpret-time constant evaluation."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True
    self.enter_context(self.ctx)

    self.loc = ir.Location.unknown()
    self.enter_context(self.loc)

    self.module = ir.Module.create()
    self.enter_context(ir.InsertionPoint(self.module.body))

  def _make_constant_node(
      self, value: Any, clover_type: types_mod.Type
  ) -> scope_mod.ResolvedNode:
    """Creates a ResolvedNode containing an emitted IR constant."""
    op = ir_utils.emit_constant(value, clover_type, self.loc)
    return scope_mod.ResolvedNode(type=clover_type, value=op)

  def _make_non_constant_node(self) -> scope_mod.ResolvedNode:
    """Creates a ResolvedNode that does not represent a constant."""
    decl_op = clover_ops.declare_builtin_type(
        loc=self.loc,
        sym_name=ir.StringAttr.get('dummy_type'),
    )
    return scope_mod.ResolvedNode(type=types_mod.NoneType(), value=decl_op)

  def test_eval_bool_op_and(self):
    """Tests evaluating a comptime BoolOp with 'and'."""
    evaluator = comptime_eval.ComptimeEvaluator({})
    node_true = ast.BoolOp(
        op=ast.And(),
        values=[ast.Constant(value=True), ast.Constant(value=True)],
    )
    self.assertTrue(evaluator.eval(node_true))

    node_false = ast.BoolOp(
        op=ast.And(),
        values=[
            ast.Constant(value=True),
            ast.Constant(value=False),
            ast.Constant(value=True),
        ],
    )
    self.assertFalse(evaluator.eval(node_false))

  def test_eval_bool_op_fewer_than_two_operands_raises(self):
    """Tests that a BoolOp with fewer than 2 operands raises ValueError."""
    evaluator = comptime_eval.ComptimeEvaluator({})
    node = ast.BoolOp(op=ast.And(), values=[ast.Constant(value=True)])
    with self.assertRaisesWithLiteralMatch(
        ValueError, 'Boolean operator requires at least 2 operands, but got 1'
    ):
      evaluator.eval(node)

  def test_eval_bool_op_non_bool_raises(self):
    """Tests that a BoolOp with non-bool operands raises TypeError."""
    evaluator = comptime_eval.ComptimeEvaluator({})
    node = ast.BoolOp(
        op=ast.And(),
        values=[ast.Constant(value=1), ast.Constant(value=True)],
    )
    with self.assertRaisesRegex(TypeError, 'Boolean operator requires bool'):
      evaluator.eval(node)

  def test_eval_bool_op_or(self):
    """Tests evaluating a comptime BoolOp with 'or'."""
    evaluator = comptime_eval.ComptimeEvaluator({})
    node_true = ast.BoolOp(
        op=ast.Or(),
        values=[
            ast.Constant(value=False),
            ast.Constant(value=True),
            ast.Constant(value=False),
        ],
    )
    self.assertTrue(evaluator.eval(node_true))

    node_false = ast.BoolOp(
        op=ast.Or(),
        values=[ast.Constant(value=False), ast.Constant(value=False)],
    )
    self.assertFalse(evaluator.eval(node_false))

  def test_eval_call_builtin_all(self):
    """Tests evaluating a comptime call to the builtin 'all' function."""
    evaluator = comptime_eval.ComptimeEvaluator({})
    self.assertTrue(
        evaluator.eval(ast.parse('all([True, True])', mode='eval').body)
    )
    self.assertFalse(
        evaluator.eval(ast.parse('all([True, False])', mode='eval').body)
    )
    self.assertTrue(evaluator.eval(ast.parse('all([])', mode='eval').body))

  def test_eval_call_builtin_any(self):
    """Tests evaluating a comptime call to the builtin 'any' function."""
    evaluator = comptime_eval.ComptimeEvaluator({})
    self.assertTrue(
        evaluator.eval(ast.parse('any([False, True])', mode='eval').body)
    )
    self.assertFalse(
        evaluator.eval(ast.parse('any([False, False])', mode='eval').body)
    )
    self.assertFalse(evaluator.eval(ast.parse('any([])', mode='eval').body))

  def test_eval_call_builtin_isinstance(self):
    """Tests evaluating a comptime call to the builtin 'isinstance' function."""
    int_type = types_mod.IntegerType(signed=True, width=64)

    true_arg1_ast = ast.Name(ctx=ast.Load(), id='val')
    true_arg2_ast = ast.Name(ctx=ast.Load(), id='type_val')
    true_call_node = ast.Call(
        args=[true_arg1_ast, true_arg2_ast],
        func=ast.Name(ctx=ast.Load(), id='isinstance'),
        keywords=[],
    )
    true_evaluator = comptime_eval.ComptimeEvaluator({
        true_arg1_ast: self._make_constant_node(42, int_type),
    })
    true_evaluator.resolved_nodes[true_arg2_ast] = int
    self.assertTrue(true_evaluator.eval(true_call_node))

    false_arg1_ast = ast.Name(ctx=ast.Load(), id='val')
    false_arg2_ast = ast.Name(ctx=ast.Load(), id='type_val')
    false_call_node = ast.Call(
        args=[false_arg1_ast, false_arg2_ast],
        func=ast.Name(ctx=ast.Load(), id='isinstance'),
        keywords=[],
    )
    false_evaluator = comptime_eval.ComptimeEvaluator({
        false_arg1_ast: self._make_constant_node(42, int_type),
    })
    false_evaluator.resolved_nodes[false_arg2_ast] = str
    self.assertFalse(false_evaluator.eval(false_call_node))

  def test_eval_call_builtin_len(self):
    """Tests evaluating a comptime call to the builtin 'len' function."""
    arg_ast = ast.Name(ctx=ast.Load(), id='items')
    int_type = types_mod.IntegerType(signed=True, width=64)
    list_type = types_mod.ListType(int_type)
    call_node = ast.Call(
        args=[arg_ast],
        func=ast.Name(ctx=ast.Load(), id='len'),
        keywords=[],
    )
    evaluator = comptime_eval.ComptimeEvaluator({
        arg_ast: self._make_constant_node([10, 20, 30], list_type),
    })
    self.assertEqual(evaluator.eval(call_node), 3)

  def test_eval_call_builtin_nested_calls(self):
    """Tests recursive evaluation of nested builtin comptime calls."""
    arg_ast = ast.Name(ctx=ast.Load(), id='n')
    int_type = types_mod.IntegerType(signed=True, width=64)
    range_call = ast.Call(
        args=[arg_ast],
        func=ast.Name(ctx=ast.Load(), id='range'),
        keywords=[],
    )
    len_call = ast.Call(
        args=[range_call],
        func=ast.Name(ctx=ast.Load(), id='len'),
        keywords=[],
    )
    evaluator = comptime_eval.ComptimeEvaluator({
        arg_ast: self._make_constant_node(4, int_type),
    })
    self.assertEqual(evaluator.eval(len_call), 4)
    self.assertEqual(evaluator.resolved_nodes[range_call], [0, 1, 2, 3])
    self.assertEqual(evaluator.resolved_nodes[len_call], 4)

  def test_eval_call_builtin_range(self):
    """Tests evaluating a comptime call to the builtin 'range' function."""
    arg_ast = ast.Name(ctx=ast.Load(), id='stop')
    int_type = types_mod.IntegerType(signed=True, width=64)
    call_node = ast.Call(
        args=[arg_ast],
        func=ast.Name(ctx=ast.Load(), id='range'),
        keywords=[],
    )
    evaluator = comptime_eval.ComptimeEvaluator({
        arg_ast: self._make_constant_node(4, int_type),
    })
    self.assertEqual(evaluator.eval(call_node), [0, 1, 2, 3])

  def test_eval_call_builtin_range_multi_arg_behavior(self):
    """Tests that range with multiple arguments evaluates correctly and errors on too many."""
    arg1_ast = ast.Name(ctx=ast.Load(), id='start')
    arg2_ast = ast.Name(ctx=ast.Load(), id='stop')
    int_type = types_mod.IntegerType(signed=True, width=64)
    call_node = ast.Call(
        args=[arg1_ast, arg2_ast],
        func=ast.Name(ctx=ast.Load(), id='range'),
        keywords=[],
    )
    evaluator = comptime_eval.ComptimeEvaluator({
        arg1_ast: self._make_constant_node(1, int_type),
        arg2_ast: self._make_constant_node(5, int_type),
    })
    self.assertEqual(evaluator.eval(call_node), [1, 2, 3, 4])

    # Calling range with >3 arguments raises NotCompTimeError.
    too_many_args_call = ast.Call(
        args=[ast.Constant(value=i) for i in range(4)],
        func=ast.Name(ctx=ast.Load(), id='range'),
        keywords=[],
    )
    with self.assertRaises(comptime_eval.NotCompTimeError):
      evaluator.eval(too_many_args_call)

  def test_eval_call_non_builtin_raises(self):
    """Tests that calling a non-builtin function raises NotImplementedError."""
    call_node = ast.Call(
        args=[],
        func=ast.Name(ctx=ast.Load(), id='custom_fn'),
        keywords=[],
    )
    evaluator = comptime_eval.ComptimeEvaluator({})
    with self.assertRaisesRegex(
        NotImplementedError,
        'Only builtin functions are supported for comptime'
        ' evaluation.*custom_fn',
    ):
      evaluator.eval(call_node)

  def test_eval_call_non_name_callee_raises(self):
    """Tests that non-Name callees raise NotImplementedError."""
    func_ast = ast.Attribute(
        attr='method',
        ctx=ast.Load(),
        value=ast.Name(ctx=ast.Load(), id='obj'),
    )
    call_node = ast.Call(args=[], func=func_ast, keywords=[])
    evaluator = comptime_eval.ComptimeEvaluator({})
    with self.assertRaisesRegex(
        NotImplementedError,
        r'Only plain \(non-attribute\) function calls are supported',
    ):
      evaluator.eval(call_node)

  def test_eval_constant(self):
    """Tests evaluating an AST Constant directly."""
    evaluator = comptime_eval.ComptimeEvaluator({})
    self.assertTrue(evaluator.eval(ast.Constant(value=True)))
    self.assertEqual(evaluator.eval(ast.Constant(value=42)), 42)
    self.assertEqual(evaluator.eval(ast.Constant(value='clover')), 'clover')

  def test_eval_joined_str_bool_and_list(self):
    """Tests that JoinedStr bool and list values format as in Python."""
    node = ast.parse('f"flag is {True}, dims {[5, 1]}"', mode='eval').body
    self.assertEqual(
        comptime_eval.eval_expr(node, {}), 'flag is True, dims [5, 1]'
    )

  def test_eval_joined_str_conversions(self):
    """Tests that JoinedStr conversions format as in Python."""
    node = ast.parse(
        "f\"{42!r} {'s'!r} {'s'!s} {'\\u00e9'!a}\"", mode='eval'
    ).body
    self.assertEqual(
        comptime_eval.eval_expr(node, {}),
        f"{42!r} {'s'!r} {'s'!s} {'\u00e9'!a}",
    )

  def test_eval_joined_str_format_specs(self):
    """Tests that JoinedStr format specs (including nested ones) match Python."""
    node = ast.parse('f"{42:d}|{42:05x}|{7:>{2 + 1}}"', mode='eval').body
    self.assertEqual(
        comptime_eval.eval_expr(node, {}), f'{42:d}|{42:05x}|{7:>{2 + 1}}'
    )

  def test_eval_joined_str_success(self):
    """Tests evaluating a compile-time JoinedStr with int and str values."""
    node = ast.parse(
        'f"count is {3 + 2}, name is {\'clover\'}"', mode='eval'
    ).body
    self.assertEqual(
        comptime_eval.eval_expr(node, {}),
        'count is 5, name is clover',
    )

  def test_eval_unary_op_non_bool_raises(self):
    """Tests that a UnaryOp 'not' with non-bool operand raises TypeError."""
    evaluator = comptime_eval.ComptimeEvaluator({})
    node = ast.UnaryOp(op=ast.Not(), operand=ast.Constant(value=123))
    with self.assertRaisesRegex(TypeError, 'Not operator requires bool'):
      evaluator.eval(node)

  def test_eval_unary_op_not(self):
    """Tests evaluating a comptime UnaryOp with 'not'."""
    evaluator = comptime_eval.ComptimeEvaluator({})
    node_not_false = ast.UnaryOp(
        op=ast.Not(), operand=ast.Constant(value=False)
    )
    self.assertTrue(evaluator.eval(node_not_false))

    node_not_true = ast.UnaryOp(op=ast.Not(), operand=ast.Constant(value=True))
    self.assertFalse(evaluator.eval(node_not_true))

  def test_eval_generic_visit_unsupported_ast_raises(self):
    """Tests that generic_visit raises for unsupported AST nodes."""
    node = ast.Lambda(
        args=ast.arguments(
            posonlyargs=[],
            args=[],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=ast.Constant(value=1),
    )
    evaluator = comptime_eval.ComptimeEvaluator({})
    with self.assertRaisesRegex(
        NotImplementedError,
        'Unsupported AST node for comptime evaluation',
    ):
      evaluator.eval(node)

  def test_eval_binop_and_subscript(self):
    """Tests that integer BinOp and list Subscript evaluate at comptime."""
    add_node = ast.BinOp(
        left=ast.Constant(value=1),
        op=ast.Add(),
        right=ast.Constant(value=2),
    )
    self.assertEqual(comptime_eval.eval_expr(add_node, {}), 3)

    for expr_src, expected in [
        ('6 & 3', 2),
        ('6 | 3', 7),
        ('6 ^ 3', 5),
        ('True & False', False),
        ('True | False', True),
        ('True ^ True', False),
    ]:
      with self.subTest(expr_src=expr_src):
        node = ast.parse(expr_src, mode='eval').body
        self.assertEqual(comptime_eval.eval_expr(node, {}), expected)

    sub_node = ast.Subscript(
        value=ast.List(
            elts=[ast.Constant(value=10), ast.Constant(value=20)],
            ctx=ast.Load(),
        ),
        slice=ast.Constant(value=-1),
        ctx=ast.Load(),
    )
    self.assertEqual(comptime_eval.eval_expr(sub_node, {}), 20)

    for slice_src, expected in [
        ('[10, 20, 30, 40][1:-1]', [20, 30]),
        ('[10, 20, 30, 40][:-2]', [10, 20]),
        ('[10, 20, 30, 40][2:]', [30, 40]),
        ('[10, 20, 30, 40][:]', [10, 20, 30, 40]),
        ('[10, 20, 30, 40][::1]', [10, 20, 30, 40]),
        ('[10, 20][:-3]', []),
    ]:
      with self.subTest(slice_src=slice_src):
        node = ast.parse(slice_src, mode='eval').body
        self.assertEqual(comptime_eval.eval_expr(node, {}), expected)

    for bad_slice in ('[1, 2, 3][::2]', '[1, 2, 3][::-1]', '[1, 2, 3][True:]'):
      with self.subTest(bad_slice=bad_slice):
        node = ast.parse(bad_slice, mode='eval').body
        self.assertIs(comptime_eval.eval_expr(node, {}), scope_mod.NOT_CONSTANT)

  def test_eval_pow(self):
    """Tests evaluating a compile-time exponentiation."""
    for expr_src, expected in [
        ('2 ** 10', 1024),
        ('(-2) ** 3', -8),
        ('2 ** 0', 1),
        ('2 ** 31', 2147483648),
        ('-(2 ** 31)', -2147483648),
    ]:
      with self.subTest(expr_src=expr_src):
        node = ast.parse(expr_src, mode='eval').body
        self.assertEqual(comptime_eval.eval_expr(node, {}), expected)

    evaluator = comptime_eval.ComptimeEvaluator({})
    for bad_expr in ('2 ** -1', '2 ** 1.5', '2 ** True'):
      with self.subTest(bad_expr=bad_expr):
        node = ast.parse(bad_expr, mode='eval').body
        with self.assertRaises((ValueError, TypeError)):
          evaluator.eval(node)

  def test_eval_node_already_in_resolved_nodes(self):
    """Tests that eval returns cached value if node is already resolved."""
    node = ast.Name(ctx=ast.Load(), id='x')
    int_type = types_mod.IntegerType(signed=True, width=64)
    evaluator = comptime_eval.ComptimeEvaluator({
        node: self._make_constant_node(99, int_type),
    })
    self.assertEqual(evaluator.eval(node), 99)

  def test_eval_node_not_comptime_raises(self):
    """Tests that node not resolved raises NotCompTimeError."""
    node = ast.Pass()
    evaluator = comptime_eval.ComptimeEvaluator({})
    setattr(
        evaluator,
        'visit_Pass',
        lambda n: None,
    )
    with self.assertRaises(comptime_eval.NotCompTimeError):
      evaluator.eval(node)

  def test_eval_node_evaluates_to_none(self):
    """Tests that a node evaluating to None is returned as None without error."""
    node = ast.Pass()
    evaluator = comptime_eval.ComptimeEvaluator({})
    setattr(
        evaluator,
        'visit_Pass',
        lambda n: evaluator.resolved_nodes.update({n: None}),
    )
    self.assertIsNone(evaluator.eval(node))

  def test_eval_resolves_to_constant(self):
    """Tests that evaluation computes and caches the constant value."""
    arg_ast = ast.Name(ctx=ast.Load(), id='n')
    int_type = types_mod.IntegerType(signed=True, width=64)
    call_node = ast.Call(
        args=[arg_ast],
        func=ast.Name(ctx=ast.Load(), id='range'),
        keywords=[],
    )
    evaluator = comptime_eval.ComptimeEvaluator({
        arg_ast: self._make_constant_node(2, int_type),
    })
    self.assertNotIn(call_node, evaluator.resolved_nodes)
    result = evaluator.eval(call_node)
    self.assertEqual(result, [0, 1])
    self.assertEqual(evaluator.resolved_nodes[call_node], [0, 1])

  def test_init_extracts_constants(self):
    """Tests that __init__ extracts constants and ignores non-constant nodes."""
    const_ast = ast.Name(ctx=ast.Load(), id='c')
    non_const_ast = ast.Name(ctx=ast.Load(), id='nc')
    int_type = types_mod.IntegerType(signed=True, width=64)
    resolved_nodes: dict[ast.AST, scope_mod.ResolvedNode] = {
        const_ast: self._make_constant_node(42, int_type),
        non_const_ast: self._make_non_constant_node(),
    }
    evaluator = comptime_eval.ComptimeEvaluator(resolved_nodes)
    self.assertIn(const_ast, evaluator.resolved_nodes)
    self.assertEqual(evaluator.resolved_nodes[const_ast], 42)
    self.assertNotIn(non_const_ast, evaluator.resolved_nodes)

  def test_init_extracts_constants_from_resolved_node_properties(self):
    """Tests that __init__ extracts constant_value from ResolvedNode."""
    const_ast = ast.Name(ctx=ast.Load(), id='c')
    none_const_ast = ast.Name(ctx=ast.Load(), id='n')
    non_const_ast = ast.Name(ctx=ast.Load(), id='nc')
    resolved_nodes: dict[ast.AST, scope_mod.ResolvedNode] = {
        const_ast: scope_mod.ResolvedNode(
            value=None, type=types_mod.NoneType(), constant_value=42
        ),
        none_const_ast: scope_mod.ResolvedNode(
            value=None, type=types_mod.NoneType(), constant_value=None
        ),
        non_const_ast: scope_mod.ResolvedNode(
            value=None, type=types_mod.NoneType()
        ),
    }
    evaluator = comptime_eval.ComptimeEvaluator(resolved_nodes)
    self.assertIn(const_ast, evaluator.resolved_nodes)
    self.assertEqual(evaluator.resolved_nodes[const_ast], 42)
    self.assertIn(none_const_ast, evaluator.resolved_nodes)
    self.assertIsNone(evaluator.resolved_nodes[none_const_ast])
    self.assertNotIn(non_const_ast, evaluator.resolved_nodes)

  def test_top_level_eval_bool_op(self):
    """Tests top-level eval_expr with a boolean operation."""
    node = ast.BoolOp(
        op=ast.And(),
        values=[ast.Constant(value=True), ast.Constant(value=False)],
    )
    self.assertFalse(comptime_eval.eval_expr(node, {}))

  def test_top_level_eval_not_comptime_returns_not_constant(self):
    """Tests that top-level eval catches NotCompTimeError and returns NOT_CONSTANT."""
    node = ast.Pass()
    with mock.patch.object(
        comptime_eval.ComptimeEvaluator,
        'eval',
        side_effect=comptime_eval.NotCompTimeError,
    ):
      self.assertIs(comptime_eval.eval_expr(node, {}), scope_mod.NOT_CONSTANT)

  def test_top_level_eval_not_implemented_returns_not_constant(self):
    """Tests top-level eval catches NotImplementedError and returns NOT_CONSTANT."""
    node = ast.Lambda(
        args=ast.arguments(
            posonlyargs=[],
            args=[],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=ast.Constant(value=1),
    )
    self.assertIs(comptime_eval.eval_expr(node, {}), scope_mod.NOT_CONSTANT)

  def test_top_level_eval_returns_none_constant(self):
    """Tests that top-level eval returns None for constant None expression."""
    node = ast.Name(ctx=ast.Load(), id='x')
    resolved_nodes: dict[ast.AST, scope_mod.ResolvedNode] = {
        node: scope_mod.ResolvedNode(
            value=None, type=types_mod.NoneType(), constant_value=None
        ),
    }
    self.assertIsNone(comptime_eval.eval_expr(node, resolved_nodes))

  def test_top_level_eval_success(self):
    """Tests that top-level eval returns the evaluated constant on success."""
    arg_ast = ast.Name(ctx=ast.Load(), id='items')
    int_type = types_mod.IntegerType(signed=True, width=64)
    list_type = types_mod.ListType(int_type)
    call_node = ast.Call(
        args=[arg_ast],
        func=ast.Name(ctx=ast.Load(), id='len'),
        keywords=[],
    )
    resolved_nodes: dict[ast.AST, scope_mod.ResolvedNode] = {
        arg_ast: self._make_constant_node([10, 20, 30], list_type),
    }
    result = comptime_eval.eval_expr(call_node, resolved_nodes)
    self.assertEqual(result, 3)

  def test_top_level_eval_unary_op(self):
    """Tests top-level eval_expr with a unary not operation."""
    node = ast.UnaryOp(op=ast.Not(), operand=ast.Constant(value=False))
    self.assertTrue(comptime_eval.eval_expr(node, {}))


if __name__ == '__main__':
  absltest.main()
