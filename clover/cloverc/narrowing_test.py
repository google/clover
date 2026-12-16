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

"""Unit tests for narrowing.py."""

import ast

from absl.testing import absltest
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import narrowing
from clover.cloverc import scope as scope_mod
from mlir import ir


class NarrowingTest(absltest.TestCase):
  """Unit tests for type narrowing and symbol materialization."""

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

  def test_narrow_type_equal(self):
    t = types_mod.IntegerType(64, signed=True)
    self.assertEqual(narrowing.narrow_type(t, t), t)

  def test_narrow_type_struct(self):
    curr = types_mod.StructType(
        name='Foo',
        members={'a': types_mod.AnyType(), 'b': types_mod.StringType()},
    )
    target = types_mod.StructType(
        name='',
        members={'a': types_mod.DEFAULT_INT_TYPE},
    )
    narrowed = narrowing.narrow_type(curr, target)
    self.assertIsInstance(narrowed, types_mod.StructType)
    self.assertEqual(narrowed.members['a'], types_mod.DEFAULT_INT_TYPE)
    self.assertEqual(narrowed.members['b'], types_mod.StringType())

  def test_narrow_type_struct_non_struct_current(self):
    curr = types_mod.DEFAULT_INT_TYPE
    target = types_mod.StructType(name='', members={'a': curr})
    self.assertEqual(narrowing.narrow_type(curr, target), curr)

  def test_narrow_type_optional(self):
    opt = types_mod.OptionalType(types_mod.DEFAULT_INT_TYPE)
    self.assertEqual(
        narrowing.narrow_type(opt, types_mod.DEFAULT_INT_TYPE),
        types_mod.DEFAULT_INT_TYPE,
    )
    # Target is also optional: should not unwrap
    opt2 = types_mod.OptionalType(types_mod.StringType())
    self.assertEqual(narrowing.narrow_type(opt, opt2), opt)

  def test_narrow_type_runtime_and_any(self):
    target = types_mod.DEFAULT_INT_TYPE
    self.assertEqual(
        narrowing.narrow_type(types_mod.RuntimeType(), target), target
    )
    self.assertEqual(narrowing.narrow_type(types_mod.AnyType(), target), target)

  def test_narrow_type_subtype_describes(self):
    general_int = types_mod.IntegerType()
    si32 = types_mod.IntegerType(32, signed=True)
    self.assertEqual(narrowing.narrow_type(general_int, si32), si32)

  def test_narrow_type_preserves_struct_parent_and_inherited_members(self):
    opt_shape = types_mod.OptionalType(
        types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
    )
    ranked_shape = types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
    shaped = types_mod.StructType(
        name='shaped',
        members={'element_type': types_mod.TypeMetaType(), 'shape': opt_shape},
    )
    tensor = types_mod.StructType(name='tensor', parent=shaped)

    # Narrowing an inherited member on a subtype keeps its parent link.
    narrowed_tensor = narrowing.narrow_type(
        tensor, types_mod.StructType(name='', members={'shape': ranked_shape})
    )
    self.assertIsInstance(narrowed_tensor, types_mod.StructType)
    assert isinstance(narrowed_tensor, types_mod.StructType)
    self.assertTrue(narrowed_tensor.is_subtype_of(shaped))
    self.assertEqual(narrowed_tensor.get_member('shape'), ranked_shape)
    self.assertEqual(
        narrowed_tensor.get_member('element_type'), types_mod.TypeMetaType()
    )

    # Narrowing supertype -> subtype preserves already-narrowed member types.
    narrowed_shaped = narrowing.narrow_type(
        shaped, types_mod.StructType(name='', members={'shape': ranked_shape})
    )
    refined_to_tensor = narrowing.narrow_type(narrowed_shaped, tensor)
    self.assertIsInstance(refined_to_tensor, types_mod.StructType)
    assert isinstance(refined_to_tensor, types_mod.StructType)
    self.assertEqual(refined_to_tensor.mnemonic(), 'tensor')
    self.assertTrue(refined_to_tensor.is_subtype_of(shaped))
    self.assertEqual(refined_to_tensor.get_member('shape'), ranked_shape)

    # Interprocedural narrowing from a supertype helper (e.g.
    # `is_ranked_shaped(self.output)` where `output: tensor`) propagates
    # narrowed supertype members onto the subtype without widening it.
    narrowed_from_super = narrowing.narrow_type(tensor, narrowed_shaped)
    self.assertIsInstance(narrowed_from_super, types_mod.StructType)
    assert isinstance(narrowed_from_super, types_mod.StructType)
    self.assertEqual(narrowed_from_super.mnemonic(), 'tensor')
    self.assertTrue(narrowed_from_super.is_subtype_of(shaped))
    self.assertEqual(narrowed_from_super.get_member('shape'), ranked_shape)

  def test_update_type_name(self):
    scope = scope_mod.Scope(parent=None)
    scope.add_symbol(
        'x',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.OptionalType(types_mod.DEFAULT_INT_TYPE),
        ),
    )
    narrowing.update_type(scope, ast.Name(id='x'), types_mod.DEFAULT_INT_TYPE)
    self.assertEqual(scope.get_symbol('x').type, types_mod.DEFAULT_INT_TYPE)

  def test_update_type_nested_attribute(self):
    scope = scope_mod.Scope(parent=None)
    scope.add_symbol(
        'obj',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.StructType(
                name='Obj',
                members={
                    'child': types_mod.StructType(
                        name='Child',
                        members={'val': types_mod.AnyType()},
                    )
                },
            ),
        ),
    )
    attr_node = ast.Attribute(
        value=ast.Attribute(value=ast.Name(id='obj'), attr='child'),
        attr='val',
    )
    narrowing.update_type(scope, attr_node, types_mod.DEFAULT_INT_TYPE)
    updated = scope.get_symbol('obj').type
    self.assertIsInstance(updated, types_mod.StructType)
    child = updated.members['child']
    self.assertIsInstance(child, types_mod.StructType)
    self.assertEqual(child.members['val'], types_mod.DEFAULT_INT_TYPE)

  def test_update_type_missing_or_non_name(self):
    scope = scope_mod.Scope(parent=None)
    # Non-name
    narrowing.update_type(
        scope, ast.Constant(value=42), types_mod.DEFAULT_INT_TYPE
    )
    # Missing symbol
    narrowing.update_type(
        scope, ast.Name(id='missing'), types_mod.DEFAULT_INT_TYPE
    )
    self.assertIsNone(scope.get_local_symbol('missing'))

  def test_record_none_narrowing_eq_and_is(self):
    opt_type = types_mod.OptionalType(types_mod.DEFAULT_INT_TYPE)
    node_narrowings = {}
    node = ast.Compare(
        left=ast.Name(id='x'),
        ops=[ast.Eq()],
        comparators=[ast.Constant(value=None)],
    )
    narrowing.record_none_narrowing(
        node_narrowings,
        node,
        ast.Eq(),
        node.left,
        node.comparators[0],
        opt_type,
    )
    w_true, w_false = node_narrowings[node]
    self.assertEmpty(w_true)
    self.assertLen(w_false, 1)
    self.assertEqual(w_false[0][0], node.left)
    self.assertEqual(w_false[0][1], types_mod.DEFAULT_INT_TYPE)

    # ast.Is
    node_is = ast.Compare(
        left=ast.Name(id='x'),
        ops=[ast.Is()],
        comparators=[ast.Constant(value=None)],
    )
    narrowing.record_none_narrowing(
        node_narrowings,
        node_is,
        ast.Is(),
        node_is.left,
        node_is.comparators[0],
        opt_type,
    )
    w_true, w_false = node_narrowings[node_is]
    self.assertEmpty(w_true)
    self.assertLen(w_false, 1)

  def test_record_none_narrowing_noteq_and_isnot(self):
    opt_type = types_mod.OptionalType(types_mod.DEFAULT_INT_TYPE)
    node_narrowings = {}
    node = ast.Compare(
        left=ast.Name(id='x'),
        ops=[ast.IsNot()],
        comparators=[ast.Constant(value=None)],
    )
    narrowing.record_none_narrowing(
        node_narrowings,
        node,
        ast.IsNot(),
        node.left,
        node.comparators[0],
        opt_type,
    )
    w_true, w_false = node_narrowings[node]
    self.assertLen(w_true, 1)
    self.assertEqual(w_true[0][0], node.left)
    self.assertEqual(w_true[0][1], types_mod.DEFAULT_INT_TYPE)
    self.assertEmpty(w_false)

    # Reversed: None is not x
    node_rev = ast.Compare(
        left=ast.Constant(value=None),
        ops=[ast.IsNot()],
        comparators=[ast.Name(id='x')],
    )
    narrowing.record_none_narrowing(
        node_narrowings,
        node_rev,
        ast.IsNot(),
        node_rev.left,
        node_rev.comparators[0],
        opt_type,
    )
    w_true, w_false = node_narrowings[node_rev]
    self.assertLen(w_true, 1)
    self.assertEqual(w_true[0][0], node_rev.comparators[0])
    self.assertEqual(w_true[0][1], types_mod.DEFAULT_INT_TYPE)

    # Neither is None
    node_none = ast.Compare(
        left=ast.Name(id='a'),
        ops=[ast.Eq()],
        comparators=[ast.Name(id='b')],
    )
    narrowing.record_none_narrowing(
        node_narrowings,
        node_none,
        ast.Eq(),
        node_none.left,
        node_none.comparators[0],
        opt_type,
    )
    self.assertNotIn(node_none, node_narrowings)

  def test_get_and_apply_narrowings(self):
    scope = scope_mod.Scope(parent=None)
    x_node = ast.Name(id='x')
    scope.add_symbol(
        'x',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.OptionalType(types_mod.DEFAULT_INT_TYPE),
        ),
    )
    dummy_node = ast.Pass()
    node_narrowings: dict[
        ast.AST,
        tuple[
            list[tuple[ast.AST, types_mod.Type]],
            list[tuple[ast.AST, types_mod.Type]],
        ],
    ] = {dummy_node: ([(x_node, types_mod.DEFAULT_INT_TYPE)], [])}
    w_true, w_false = narrowing.get_narrowings(node_narrowings, dummy_node)
    self.assertLen(w_true, 1)
    self.assertEmpty(w_false)
    narrowing.apply_narrowings(scope, w_true)
    self.assertEqual(scope.get_symbol('x').type, types_mod.DEFAULT_INT_TYPE)

    # Missing node
    self.assertEqual(
        narrowing.get_narrowings(node_narrowings, ast.Pass()), ([], [])
    )

  def test_materialize_symbol_value_unwrap_and_widen(self):
    si32_type = types_mod.IntegerType(32, signed=True)
    opt_si32 = types_mod.OptionalType(si32_type)

    # Create an MLIR optional value
    dummy_val = clover_ops.literal(
        value=ir.IntegerAttr.get(ir.IntegerType.get_signed(32), 42),
        result=si32_type.to_mlir_type(),
        loc=self.loc,
    )
    opt_val = clover_ops.call(
        result=opt_si32.to_mlir_type(),
        callee='make_optional',
        args=[dummy_val],
        loc=self.loc,
    )

    resolved = scope_mod.ResolvedNode(
        value=opt_val,
        type=si32_type,  # Symbol narrowed to si32, but MLIR SSA value is !clover.optional<si32>
    )

    mat_val = narrowing.materialize_symbol_value(resolved, self.loc)
    self.assertIsInstance(mat_val, ir.Value)
    # Should have widened to si64
    self.assertEqual(str(mat_val.type), 'si64')

  def test_materialize_symbol_value_unchanged(self):
    val = clover_ops.literal(
        value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 10),
        result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
        loc=self.loc,
    )
    resolved = scope_mod.ResolvedNode(
        value=val,
        type=types_mod.DEFAULT_INT_TYPE,
    )
    mat_val = narrowing.materialize_symbol_value(resolved, self.loc)
    self.assertEqual(mat_val, val)


if __name__ == '__main__':
  absltest.main()
