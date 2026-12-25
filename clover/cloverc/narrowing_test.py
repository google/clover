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

  def test_narrow_type_value_type(self):
    val_rt = types_mod.ValueType(types_mod.RuntimeType())
    val_any = types_mod.ValueType(types_mod.AnyType())
    val_bool = types_mod.ValueType(types_mod.BoolType())
    shaped_t = types_mod.StructType('shaped')
    tensor_t = types_mod.StructType('tensor', parent=shaped_t)
    self.assertEqual(narrowing.narrow_type(val_rt, val_bool), val_bool)
    self.assertEqual(narrowing.narrow_type(val_any, val_bool), val_bool)
    self.assertEqual(
        narrowing.narrow_type(val_bool, types_mod.BoolType()), val_bool
    )
    self.assertEqual(narrowing.narrow_type(val_rt, tensor_t), val_rt)
    self.assertEqual(
        narrowing.narrow_type(
            val_bool, types_mod.ValueType(types_mod.StringType())
        ),
        val_bool,
    )
    self.assertEqual(
        narrowing.narrow_type(
            types_mod.ValueType(shaped_t), types_mod.ValueType(tensor_t)
        ),
        types_mod.ValueType(tensor_t),
    )
    self.assertEqual(
        narrowing.narrow_type(
            types_mod.ValueType(tensor_t), types_mod.ValueType(shaped_t)
        ),
        types_mod.ValueType(tensor_t),
    )

    # Concrete-width integer signedness stays strict; wildcards still narrow.
    val_i32 = types_mod.ValueType(types_mod.IntegerType(32, signed=None))
    val_si32 = types_mod.ValueType(types_mod.IntegerType(32, signed=True))
    val_ui32 = types_mod.ValueType(types_mod.IntegerType(32, signed=False))
    val_wild_int = types_mod.ValueType(types_mod.IntegerType())
    val_wild_si = types_mod.ValueType(types_mod.IntegerType(None, signed=True))
    self.assertEqual(narrowing.narrow_type(val_i32, val_si32), val_i32)
    self.assertEqual(narrowing.narrow_type(val_i32, val_ui32), val_i32)
    self.assertEqual(narrowing.narrow_type(val_wild_int, val_si32), val_si32)
    self.assertEqual(narrowing.narrow_type(val_wild_si, val_i32), val_wild_si)

  def test_update_type_value_type_dot_type_and_nested_member(self):
    scope = scope_mod.Scope(parent=None)
    shaped_t = types_mod.StructType('shaped')
    tensor_t = types_mod.StructType('tensor', parent=shaped_t)
    scope.add_symbol(
        'v',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.ValueType(types_mod.RuntimeType()),
        ),
    )
    v_type_node = ast.Attribute(value=ast.Name(id='v'), attr='type')
    narrowing.update_type(scope, v_type_node, types_mod.TypeMetaType(tensor_t))
    self.assertEqual(scope.get_symbol('v').type, types_mod.ValueType(tensor_t))

    # Nested member path: `self.lhs.type`.
    scope.add_symbol(
        'self',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.StructType(
                name='test.Op',
                members={'lhs': types_mod.ValueType(types_mod.RuntimeType())},
            ),
        ),
    )
    lhs_type_node = ast.Attribute(
        value=ast.Attribute(value=ast.Name(id='self'), attr='lhs'),
        attr='type',
    )
    narrowing.update_type(
        scope, lhs_type_node, types_mod.TypeMetaType(types_mod.BoolType())
    )
    updated_self = scope.get_symbol('self').type
    self.assertIsInstance(updated_self, types_mod.StructType)
    self.assertEqual(
        updated_self.get_member('lhs'),
        types_mod.ValueType(types_mod.BoolType()),
    )

    # Incompatible target does not clobber concrete inner type.
    narrowing.update_type(
        scope, lhs_type_node, types_mod.TypeMetaType(types_mod.StringType())
    )
    updated_self = scope.get_symbol('self').type
    self.assertIsInstance(updated_self, types_mod.StructType)
    self.assertEqual(
        updated_self.get_member('lhs'),
        types_mod.ValueType(types_mod.BoolType()),
    )

    # Struct subtype narrowing does not widen back from `tensor` to `shaped`.
    scope.add_symbol(
        's_wrap',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.ValueType(shaped_t),
        ),
    )
    s_wrap_type = ast.Attribute(value=ast.Name(id='s_wrap'), attr='type')
    narrowing.update_type(scope, s_wrap_type, types_mod.TypeMetaType(tensor_t))
    self.assertEqual(
        scope.get_symbol('s_wrap').type, types_mod.ValueType(tensor_t)
    )
    narrowing.update_type(scope, s_wrap_type, types_mod.TypeMetaType(shaped_t))
    self.assertEqual(
        scope.get_symbol('s_wrap').type, types_mod.ValueType(tensor_t)
    )

  def test_update_type_value_type_preserves_concrete_int_signedness(self):
    scope = scope_mod.Scope(parent=None)
    i32 = types_mod.IntegerType(32, signed=None)
    si32 = types_mod.IntegerType(32, signed=True)
    ui32 = types_mod.IntegerType(32, signed=False)
    scope.add_symbol(
        'vi',
        scope_mod.ResolvedNode(value=None, type=types_mod.ValueType(i32)),
    )
    vi_type = ast.Attribute(value=ast.Name(id='vi'), attr='type')
    for target in (si32, ui32):
      narrowing.update_type(scope, vi_type, types_mod.TypeMetaType(target))
      self.assertEqual(scope.get_symbol('vi').type, types_mod.ValueType(i32))

    scope.add_symbol(
        'vw',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.ValueType(types_mod.IntegerType())
        ),
    )
    vw_type = ast.Attribute(value=ast.Name(id='vw'), attr='type')
    narrowing.update_type(scope, vw_type, types_mod.TypeMetaType(si32))
    self.assertEqual(scope.get_symbol('vw').type, types_mod.ValueType(si32))

  def test_update_type_value_type_forbidden_targets_and_fallbacks(self):
    scope = scope_mod.Scope(parent=None)
    rt_val = types_mod.ValueType(types_mod.RuntimeType())
    scope.add_symbol('rt', scope_mod.ResolvedNode(value=None, type=rt_val))
    rt_type_node = ast.Attribute(value=ast.Name(id='rt'), attr='type')
    for bad_target in (
        types_mod.AttributeType('::mlir::Attribute'),
        types_mod.EnumType('Mode', ['A', 'B']),
        types_mod.FunctionType(
            [types_mod.BoolType()], output=types_mod.BoolType()
        ),
        types_mod.ListType(types_mod.BoolType()),
        types_mod.NoneType(),
        types_mod.OptionalType(types_mod.DEFAULT_INT_TYPE),
        types_mod.TypeMetaType(),
        types_mod.ValueType(types_mod.BoolType()),
    ):
      with self.subTest(bad_target=bad_target):
        narrowing.update_type(
            scope, rt_type_node, types_mod.TypeMetaType(bad_target)
        )
        self.assertEqual(scope.get_symbol('rt').type, rt_val)

    for noop_leaf in (types_mod.TypeMetaType(None), types_mod.DEFAULT_INT_TYPE):
      narrowing.update_type(scope, rt_type_node, noop_leaf)
      self.assertEqual(scope.get_symbol('rt').type, rt_val)

    # Multi-hop `v.type.shape` falls back cleanly to leaving `ValueType` intact.
    rt_type_shape = ast.Attribute(value=rt_type_node, attr='shape')
    narrowing.update_type(
        scope, rt_type_shape, types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
    )
    self.assertEqual(scope.get_symbol('rt').type, rt_val)

  def test_update_type_value_type_getattr(self):
    scope = scope_mod.Scope(parent=None)
    tensor_t = types_mod.StructType('tensor')
    scope.add_symbol(
        'g',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.ValueType(types_mod.RuntimeType()),
        ),
    )
    getattr_g_type = ast.Call(
        func=ast.Name(id='getattr'),
        args=[ast.Name(id='g'), ast.Constant(value='type')],
        keywords=[],
    )
    narrowing.update_type(
        scope, getattr_g_type, types_mod.TypeMetaType(tensor_t)
    )
    self.assertEqual(scope.get_symbol('g').type, types_mod.ValueType(tensor_t))

    scope.add_symbol(
        'self',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.StructType(
                name='test.Op',
                members={'lhs': types_mod.ValueType(types_mod.RuntimeType())},
            ),
        ),
    )
    getattr_self_lhs_type = ast.Attribute(
        value=ast.Call(
            func=ast.Name(id='getattr'),
            args=[ast.Name(id='self'), ast.Constant(value='lhs')],
            keywords=[],
        ),
        attr='type',
    )
    narrowing.update_type(
        scope, getattr_self_lhs_type, types_mod.TypeMetaType(tensor_t)
    )
    updated_self = scope.get_symbol('self').type
    self.assertIsInstance(updated_self, types_mod.StructType)
    self.assertEqual(
        updated_self.get_member('lhs'), types_mod.ValueType(tensor_t)
    )

  def test_update_type_missing_struct_member_adds_partial(self):
    scope = scope_mod.Scope(parent=None)
    scope.add_symbol(
        'op',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.StructType('EmptyOp', members={})
        ),
    )
    missing_node = ast.Attribute(value=ast.Name(id='op'), attr='missing')
    narrowing.update_type(scope, missing_node, types_mod.BoolType())
    narrowed_missing = scope.get_symbol('op').type
    self.assertIsInstance(narrowed_missing, types_mod.StructType)
    self.assertEqual(
        narrowed_missing.get_member('missing'), types_mod.BoolType()
    )

  def test_narrow_type_type_meta_type(self):
    shaped_t = types_mod.StructType(
        'shaped',
        {
            'shape': types_mod.OptionalType(
                types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
            )
        },
    )
    tensor_t = types_mod.StructType('tensor', parent=shaped_t)
    unspec = types_mod.TypeMetaType()
    tm_shaped = types_mod.TypeMetaType(shaped_t)
    tm_tensor = types_mod.TypeMetaType(tensor_t)
    tm_bool = types_mod.TypeMetaType(types_mod.BoolType())

    # Unspecialized `TypeMetaType(None)` narrows to concrete `TypeMetaType(T)`.
    self.assertEqual(narrowing.narrow_type(unspec, tm_tensor), tm_tensor)
    # Concrete `TypeMetaType(T)` stays concrete under `TypeMetaType(None)`.
    self.assertEqual(narrowing.narrow_type(tm_tensor, unspec), tm_tensor)
    # Struct subtype narrowing inside `TypeMetaType`.
    self.assertEqual(narrowing.narrow_type(tm_shaped, tm_tensor), tm_tensor)
    # Incompatible concrete `TypeMetaType` does not overwrite.
    self.assertEqual(narrowing.narrow_type(tm_tensor, tm_bool), tm_tensor)

    # Concrete-width signless `i32` does not narrow to `si32`/`ui32`, while
    # wildcard `int<*>` still narrows.
    tm_i32 = types_mod.TypeMetaType(types_mod.IntegerType(32, signed=None))
    tm_si32 = types_mod.TypeMetaType(types_mod.IntegerType(32, signed=True))
    tm_ui32 = types_mod.TypeMetaType(types_mod.IntegerType(32, signed=False))
    tm_int_wild = types_mod.TypeMetaType(
        types_mod.IntegerType(None, signed=None)
    )
    self.assertEqual(narrowing.narrow_type(tm_i32, tm_si32), tm_i32)
    self.assertEqual(narrowing.narrow_type(tm_i32, tm_ui32), tm_i32)
    self.assertEqual(narrowing.narrow_type(tm_int_wild, tm_si32), tm_si32)

  def test_update_type_multi_hop_value_type_dot_type_dot_shape(self):
    list_int_t = types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
    opt_shape_t = types_mod.OptionalType(list_int_t)
    tensor_t = types_mod.StructType('tensor', {'shape': opt_shape_t})
    scope = scope_mod.Scope(parent=None)
    scope.add_symbol(
        'v',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.ValueType(tensor_t)
        ),
    )
    # Multi-hop narrowing on `v.type.shape` updates `v`'s inner `tensor.shape`.
    v_type_shape = ast.Attribute(
        value=ast.Attribute(value=ast.Name(id='v'), attr='type'),
        attr='shape',
    )
    narrowing.update_type(scope, v_type_shape, list_int_t)
    updated_v = scope.get_symbol('v').type
    self.assertIsInstance(updated_v, types_mod.ValueType)
    self.assertIsInstance(updated_v.inner_type, types_mod.StructType)
    self.assertEqual(updated_v.inner_type.get_member('shape'), list_int_t)

    # Direct narrowing on a `TypeMetaType(StructType)` variable (`dt.shape`).
    scope.add_symbol(
        'dt',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(tensor_t)
        ),
    )
    dt_shape = ast.Attribute(value=ast.Name(id='dt'), attr='shape')
    narrowing.update_type(scope, dt_shape, list_int_t)
    updated_dt = scope.get_symbol('dt').type
    self.assertIsInstance(updated_dt, types_mod.TypeMetaType)
    self.assertIsInstance(updated_dt.represented_type, types_mod.StructType)
    self.assertEqual(
        updated_dt.represented_type.get_member('shape'), list_int_t
    )

    # Non-TypeMetaType `current_type` ignores `TypeMetaType` target cleanly.
    tm_bool = types_mod.TypeMetaType(types_mod.BoolType())
    self.assertEqual(
        narrowing.narrow_type(types_mod.FloatType(), tm_bool),
        types_mod.FloatType(),
    )

    # Bare shaped `StructType` `.type` and `.type.shape` narrowing.
    shaped_s = types_mod.StructType('shaped', {'shape': opt_shape_t})
    tensor_sub = types_mod.StructType('tensor', parent=shaped_s)
    scope.add_symbol(
        'bare_s',
        scope_mod.ResolvedNode(value=None, type=shaped_s),
    )
    bare_s_type = ast.Attribute(value=ast.Name(id='bare_s'), attr='type')
    narrowing.update_type(
        scope, bare_s_type, types_mod.TypeMetaType(tensor_sub)
    )
    self.assertEqual(scope.get_symbol('bare_s').type, tensor_sub)
    bare_s_shape = ast.Attribute(value=bare_s_type, attr='shape')
    narrowing.update_type(scope, bare_s_shape, list_int_t)
    updated_bare = scope.get_symbol('bare_s').type
    self.assertIsInstance(updated_bare, types_mod.StructType)
    assert isinstance(updated_bare, types_mod.StructType)
    self.assertEqual(updated_bare.get_member('shape'), list_int_t)

if __name__ == '__main__':
  absltest.main()
