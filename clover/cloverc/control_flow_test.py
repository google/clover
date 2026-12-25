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

"""Unit tests for control_flow.py."""

import ast

from absl.testing import absltest
from clover import clover_attrs
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import builtins
from clover.cloverc import cloverc_lib
from clover.cloverc import context as context_mod
from clover.cloverc import control_flow
from clover.cloverc import scope as scope_mod
from mlir import ir
from mlir.dialects import scf


class ControlFlowTest(absltest.TestCase):
  """Unit tests for structured control-flow lowering and state tracking."""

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

  def test_block_has_fallible_op_false_for_non_fallible_ops(self):
    staging_op = control_flow.create_staging_op(1, self.loc)
    block = staging_op.regions[0].blocks.append()
    with ir.InsertionPoint(block):
      c1 = clover_ops.literal(
          value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 1),
          result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
          loc=self.loc,
      )
      c2 = clover_ops.literal(
          value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 2),
          result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
          loc=self.loc,
      )
      clover_ops.binop(
          result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
          kind=clover_attrs.BinOpKind.ADD,
          lhs=c1,
          rhs=c2,
          loc=self.loc,
      )
    self.assertFalse(control_flow.block_has_fallible_op(block))
    staging_op.erase()

  def test_block_has_fallible_op_true_for_direct_get_element(self):
    staging_op = control_flow.create_staging_op(1, self.loc)
    block = staging_op.regions[0].blocks.append()
    with ir.InsertionPoint(block):
      idx = clover_ops.literal(
          value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 0),
          result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
          loc=self.loc,
      )
      list_type = types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
      dummy_seq = clover_ops.literal(
          value=ir.ArrayAttr.get(
              [ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 42)]
          ),
          result=list_type.to_mlir_type(),
          loc=self.loc,
      )
      clover_ops.get_element(
          result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
          sequence=dummy_seq,
          index=idx,
          loc=self.loc,
      )
    self.assertTrue(control_flow.block_has_fallible_op(block))
    staging_op.erase()

  def test_block_has_fallible_op_true_for_nested_get_element(self):
    staging_op = control_flow.create_staging_op(1, self.loc)
    block = staging_op.regions[0].blocks.append()
    with ir.InsertionPoint(block):
      cond = clover_ops.literal(
          value=ir.BoolAttr.get(True),
          result=types_mod.BoolType().to_mlir_type(),
          loc=self.loc,
      )
      if_op = scf.IfOp(cond, [], has_else=False, loc=self.loc)
      with ir.InsertionPoint(if_op.then_block):
        idx = clover_ops.literal(
            value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 0),
            result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
            loc=self.loc,
        )
        list_type = types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
        dummy_seq = clover_ops.literal(
            value=ir.ArrayAttr.get(
                [ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 42)]
            ),
            result=list_type.to_mlir_type(),
            loc=self.loc,
        )
        clover_ops.get_element(
            result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
            sequence=dummy_seq,
            index=idx,
            loc=self.loc,
        )
        scf.YieldOp([], loc=self.loc)
    self.assertTrue(control_flow.block_has_fallible_op(block))
    staging_op.erase()

  def test_block_has_fallible_op_true_for_optional_tensor_unwraps(self):
    tensor = self.root_scope.get_type('tensor')
    optional_tensor = types_mod.OptionalType(tensor)
    op_type = types_mod.StructType(
        name='test.MaskOp',
        members={'input': tensor, 'mask': optional_tensor},
    )
    self.module_scope.add_type('test.MaskOp', op_type)
    op_ref = types_mod.TypeRef('test.MaskOp').to_mlir_type()

    def member_block(member_name: str, result_type: types_mod.Type):
      staging_op = control_flow.create_staging_op(1, self.loc)
      block = staging_op.regions[0].blocks.append(op_ref)
      with ir.InsertionPoint(block):
        clover_ops.get_instance_member(
            value=block.arguments[0],
            member_name=ir.StringAttr.get(member_name),
            result=result_type.to_mlir_type(),
            loc=self.loc,
        )
      return staging_op, block

    # A narrowed `optional[tensor]` struct member read needs the scope.
    staging_op, block = member_block('mask', tensor)
    self.assertTrue(
        control_flow.block_has_fallible_op(block, self.module_scope)
    )
    self.assertFalse(control_flow.block_has_fallible_op(block))
    staging_op.erase()
    # Neither a plain tensor member nor an unnarrowed optional is fallible.
    for member_name, result_type in (
        ('input', tensor),
        ('mask', optional_tensor),
    ):
      staging_op, block = member_block(member_name, result_type)
      self.assertFalse(
          control_flow.block_has_fallible_op(block, self.module_scope)
      )
      staging_op.erase()
    # Unwrapping an `optional[tensor]` SSA value is fallible without a scope.
    staging_op = control_flow.create_staging_op(1, self.loc)
    block = staging_op.regions[0].blocks.append(optional_tensor.to_mlir_type())
    with ir.InsertionPoint(block):
      clover_ops.get_instance_member(
          value=block.arguments[0],
          member_name=ir.StringAttr.get('value'),
          result=tensor.to_mlir_type(),
          loc=self.loc,
      )
    self.assertTrue(control_flow.block_has_fallible_op(block))
    staging_op.erase()

  def test_classify_assigned_symbol_body_local(self):
    scope = scope_mod.Scope(parent=self.module_scope)
    kind = control_flow.classify_assigned_symbol(scope, 'unbound', self.loc)
    self.assertEqual(kind, control_flow.SymbolFlowKind.BODY_LOCAL)

  def test_classify_assigned_symbol_carried_value(self):
    scope = scope_mod.Scope(parent=self.module_scope)
    val = clover_ops.literal(
        value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 1),
        result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
        loc=self.loc,
    )
    scope.add_symbol(
        'x',
        scope_mod.ResolvedNode(value=val, type=types_mod.DEFAULT_INT_TYPE),
    )
    kind = control_flow.classify_assigned_symbol(scope, 'x', self.loc)
    self.assertEqual(kind, control_flow.SymbolFlowKind.CARRIED)

  def test_classify_assigned_symbol_function_rejected(self):
    scope = scope_mod.Scope(parent=self.module_scope)
    scope.add_symbol(
        'my_func',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.FunctionType(
                inputs=[],
                outputs=[types_mod.DEFAULT_INT_TYPE],
            ),
        ),
    )
    with self.assertRaisesRegex(
        ValueError,
        'Cannot reassign outer local function `my_func` inside a conditional'
        ' branch: local functions cannot be branch-carried',
    ):
      control_flow.classify_assigned_symbol(
          scope,
          'my_func',
          self.loc,
          construct_label='conditional branch',
          carried_label='branch-carried',
      )

  def test_classify_assigned_symbol_module_rejected(self):
    scope = scope_mod.Scope(parent=self.module_scope)
    scope.add_symbol(
        'my_mod',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.ImportType(types_mod.ModulePath(['my_mod'])),
        ),
    )
    with self.assertRaisesRegex(
        ValueError,
        'Cannot reassign imported module `my_mod` inside a runtime loop:'
        ' modules cannot be loop-carried',
    ):
      control_flow.classify_assigned_symbol(scope, 'my_mod', self.loc)

  def test_classify_assigned_symbol_type_meta_rejected(self):
    scope = scope_mod.Scope(parent=self.module_scope)
    scope.add_symbol(
        'my_meta',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(types_mod.DEFAULT_INT_TYPE),
        ),
    )
    with self.assertRaisesRegex(
        ValueError,
        r'Cannot reassign outer local symbol `my_meta` of type `type_meta.*`'
        r' inside a runtime loop: type metadata values cannot be loop-carried',
    ):
      control_flow.classify_assigned_symbol(scope, 'my_meta', self.loc)

  def test_classify_assigned_symbol_comptime_only_rejected(self):
    scope = scope_mod.Scope(parent=self.module_scope)
    scope.add_symbol(
        'comptime_sym',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.StringType(),
            constant_value='hello',
        ),
    )
    with self.assertRaisesRegex(
        ValueError,
        'Cannot reassign outer local symbol `comptime_sym` of type `str`'
        ' inside a runtime loop: compile-time-only values with no SSA'
        ' representation cannot be loop-carried',
    ):
      control_flow.classify_assigned_symbol(scope, 'comptime_sym', self.loc)

  def test_create_staging_op_and_migrate_block_ops(self):
    staging_op = control_flow.create_staging_op(2, self.loc)
    self.assertEqual(len(staging_op.regions), 2)
    src_block = staging_op.regions[0].blocks.append()

    with self.ctx.insertion_guard(src_block):
      lit_op = clover_ops.literal(
          value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 42),
          result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
          loc=self.loc,
      )

    self.assertLen(list(src_block.operations), 1)

    dst_block = staging_op.regions[1].blocks.append()
    control_flow.migrate_block_ops(src_block, dst_block)

    self.assertEmpty(list(src_block.operations))
    self.assertLen(list(dst_block.operations), 1)
    self.assertEqual(list(dst_block.operations)[0], lit_op.owner)
    staging_op.erase()

  def test_poison_symbol(self):
    scope = scope_mod.Scope(parent=None)
    control_flow.poison_symbol(scope, 'bad_var', 'cannot access bad_var')
    with self.assertRaisesRegex(ValueError, 'cannot access bad_var'):
      scope.get_symbol('bad_var')
    sym = scope.symbol_table['bad_var']
    self.assertEqual(sym.poison_error, 'cannot access bad_var')
    self.assertIsNone(sym.value)
    self.assertEqual(sym.type, types_mod.NoneType())

  def test_get_leaked_symbols(self):
    fn_scope = scope_mod.Scope(parent=self.module_scope)
    scope = scope_mod.Scope(parent=fn_scope)
    val1 = clover_ops.literal(
        value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 1),
        result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
        loc=self.loc,
    )
    val2 = clover_ops.literal(
        value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 2),
        result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
        loc=self.loc,
    )
    val3 = clover_ops.literal(
        value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 3),
        result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
        loc=self.loc,
    )

    scope.add_symbol(
        'outer_var',
        scope_mod.ResolvedNode(value=val1, type=types_mod.DEFAULT_INT_TYPE),
    )
    scope.add_symbol(
        'unmodified_var',
        scope_mod.ResolvedNode(value=val1, type=types_mod.DEFAULT_INT_TYPE),
    )

    then_symbols = {
        'outer_var': scope_mod.ResolvedNode(
            value=val2, type=types_mod.DEFAULT_INT_TYPE
        ),
        'unmodified_var': scope_mod.ResolvedNode(
            value=val1, type=types_mod.DEFAULT_INT_TYPE
        ),
        'joint_var': scope_mod.ResolvedNode(
            value=val2, type=types_mod.DEFAULT_INT_TYPE
        ),
        'one_sided_var': scope_mod.ResolvedNode(
            value=val2, type=types_mod.DEFAULT_INT_TYPE
        ),
        'poisoned_var': scope_mod.ResolvedNode(
            value=None, type=types_mod.NoneType(), poison_error='err'
        ),
    }
    else_symbols = {
        'outer_var': scope_mod.ResolvedNode(
            value=val3, type=types_mod.DEFAULT_INT_TYPE
        ),
        'unmodified_var': scope_mod.ResolvedNode(
            value=val1, type=types_mod.DEFAULT_INT_TYPE
        ),
        'joint_var': scope_mod.ResolvedNode(
            value=val3, type=types_mod.DEFAULT_INT_TYPE
        ),
    }

    leaked = control_flow.get_leaked_symbols(scope, then_symbols, else_symbols)
    self.assertIn('outer_var', leaked)
    self.assertIn('joint_var', leaked)
    self.assertNotIn('unmodified_var', leaked)
    self.assertNotIn('one_sided_var', leaked)
    self.assertNotIn('poisoned_var', leaked)

  def test_emit_if_rejects_reassigning_local_function(self):
    code = """
def outer():
  def helper() -> int:
    return 1
  if True:
    helper = 2
"""
    with self.assertRaisesRegex(
        ValueError,
        'Cannot reassign outer local function `helper` inside a conditional'
        ' branch: local functions cannot be branch-carried',
    ):
      tree = ast.parse(code)
      for stmt in tree.body:
        self.converter.visit(stmt)

  def test_emit_if_narrowed_optional_is_not_none_with_else_assignment(self):
    code = """
def test_fn(x: optional[int]) -> int:
  if x is not None:
    pass
  else:
    x = 0
  return x
"""
    tree = ast.parse(code)
    for stmt in tree.body:
      self.converter.visit(stmt)
    fn_sym = self.module_scope.get_symbol('test_fn')
    self.assertIsInstance(fn_sym.type, types_mod.FunctionType)
    self.assertEqual(fn_sym.type.output(), types_mod.IntegerType())

  def test_emit_if_narrowed_optional_is_none_with_then_assignment(self):
    code = """
def test_fn(x: optional[int]) -> int:
  if x is None:
    x = 0
  return x
"""
    tree = ast.parse(code)
    for stmt in tree.body:
      self.converter.visit(stmt)
    fn_sym = self.module_scope.get_symbol('test_fn')
    self.assertIsInstance(fn_sym.type, types_mod.FunctionType)
    self.assertEqual(fn_sym.type.output(), types_mod.IntegerType())

  def test_staging_block_erases_on_exit_and_error(self):
    with control_flow.staging_block(self.loc) as block:
      self.assertIsInstance(block, ir.Block)
      with ir.InsertionPoint(block):
        clover_ops.literal(
            value=ir.IntegerAttr.get(ir.IntegerType.get_signed(64), 1),
            result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
            loc=self.loc,
        )

    class DummyError(Exception):
      pass

    with self.assertRaises(DummyError):
      with control_flow.staging_block(self.loc) as block:
        raise DummyError('error in staging')

  def test_block_has_fallible_op_optional_shaped_runtime_and_int_unwraps(self):
    shaped_t = self.root_scope.get_type('shaped')
    for inner_t in (
        shaped_t,
        types_mod.RuntimeType(),
        types_mod.DEFAULT_INT_TYPE,
    ):
      opt_t = types_mod.OptionalType(inner_t)
      with control_flow.staging_block(self.loc) as block:
        with ir.InsertionPoint(block):
          opt_val = clover_ops.call(
              result=opt_t.to_mlir_type(),
              callee='make_opt',
              args=[],
              loc=self.loc,
          )
          clover_ops.get_instance_member(
              value=opt_val,
              member_name=ir.StringAttr.get('value'),
              result=inner_t.to_mlir_type(),
              loc=self.loc,
          )
        self.assertTrue(
            control_flow.block_has_fallible_op(block, self.root_scope)
        )

  def test_block_has_fallible_op_narrowed_runtime_type_optional_member(self):
    list_int_t = types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
    rt_mlir_t = types_mod.RuntimeType().to_mlir_type()
    with control_flow.staging_block(self.loc) as block:
      block.add_argument(rt_mlir_t, self.loc)
      with ir.InsertionPoint(block):
        clover_ops.get_instance_member(
            value=block.arguments[0],
            member_name=ir.StringAttr.get('shape'),
            result=list_int_t.to_mlir_type(),
            loc=self.loc,
        )
      self.assertTrue(
          control_flow.block_has_fallible_op(block, self.module_scope)
      )
      self.assertTrue(control_flow.block_has_fallible_op(block))

    # `.element_type` and `.shape` on `RuntimeType` both lower via
    # `llvm::cast<mlir::ShapedType>` in C++, so both are fallible.
    with control_flow.staging_block(self.loc) as block:
      block.add_argument(rt_mlir_t, self.loc)
      with ir.InsertionPoint(block):
        clover_ops.get_instance_member(
            value=block.arguments[0],
            member_name=ir.StringAttr.get('element_type'),
            result=types_mod.TypeMetaType().to_mlir_type(),
            loc=self.loc,
        )
      self.assertTrue(
          control_flow.block_has_fallible_op(block, self.module_scope)
      )

  def test_bool_op_short_circuits_narrowed_runtime_type_shape(self):
    code = """
def check_rt(rt: Any) -> bool:
  ok = False
  if isinstance(rt, shaped):
    ok = rt.shape is None or len(rt.shape) == 0
  return ok
"""
    tree = ast.parse(code)
    for stmt in tree.body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())
    ir_str = str(self.mlir_module)
    # Outer `if isinstance(rt, shaped)` + inner short-circuit `scf.if` for `or`.
    self.assertGreaterEqual(ir_str.count('"scf.if"'), 2)
    self.assertNotIn('logical_or', ir_str)

  def test_emit_if_exp_coerces_narrowed_shaped_and_runtime_type(self):
    code = """
def pick_from_shaped(x: shaped, fallback: tensor) -> tensor:
  return x if isinstance(x, tensor) else fallback

def pick_from_runtime(rt: Any, fallback: tensor) -> tensor:
  return rt if isinstance(rt, tensor) else fallback
"""
    tree = ast.parse(code)
    for stmt in tree.body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())
    ir_str = str(self.mlir_module)
    self.assertIn(
        '"clover.cast"(%arg0) : (!clover.typeref<shaped>) ->'
        ' !clover.typeref<tensor>',
        ir_str,
    )
    self.assertIn(
        '"clover.cast"(%arg0) : (!clover.clover_type<ANY>) ->'
        ' !clover.typeref<tensor>',
        ir_str,
    )

  def test_emit_if_prepare_yields_coerces_narrowed_struct(self):
    code = """
def select_tensor(x: shaped, fallback: tensor) -> tensor:
  if isinstance(x, tensor):
    out = x
  else:
    out = fallback
  return out
"""
    tree = ast.parse(code)
    for stmt in tree.body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn(
        '"clover.cast"(%arg0) : (!clover.typeref<shaped>) ->'
        ' !clover.typeref<tensor>',
        str(self.mlir_module),
    )

  def test_emit_runtime_for_coerces_narrowed_init_and_yield(self):
    code = """
def loop_narrowed_init(x: shaped, other: tensor, n: int) -> tensor:
  assert isinstance(x, tensor), 'must be tensor'
  for _ in range(n):
    x = other
  return x

def loop_narrowed_yield(x: shaped, t: tensor, n: int) -> tensor:
  acc = t
  for _ in range(n):
    assert isinstance(x, tensor), 'must be tensor'
    acc = x
  return acc
"""
    tree = ast.parse(code)
    for stmt in tree.body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertEqual(
        str(self.mlir_module).count(
            '"clover.cast"(%arg0) : (!clover.typeref<shaped>) ->'
            ' !clover.typeref<tensor>'
        ),
        2,
    )

  def test_block_has_fallible_op_type_meta_optional_member_and_short_circuit(
      self,
  ):
    """Treats `TypeMetaType` `.shape` as fallible and short-circuits `or`."""
    list_int_t = types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
    tm_mlir_t = types_mod.TypeMetaType().to_mlir_type()
    with control_flow.staging_block(self.loc) as block:
      block.add_argument(tm_mlir_t, self.loc)
      with ir.InsertionPoint(block):
        clover_ops.get_instance_member(
            value=block.arguments[0],
            member_name=ir.StringAttr.get('shape'),
            result=list_int_t.to_mlir_type(),
            loc=self.loc,
        )
      self.assertTrue(
          control_flow.block_has_fallible_op(block, self.module_scope)
      )

    # `.element_type` and optional `.shape` on `TypeMetaType` are also fallible
    # because `cpp_emitter` runs `llvm::cast<mlir::ShapedType>` on `TYPE_META`.
    with control_flow.staging_block(self.loc) as block:
      block.add_argument(tm_mlir_t, self.loc)
      with ir.InsertionPoint(block):
        clover_ops.get_instance_member(
            value=block.arguments[0],
            member_name=ir.StringAttr.get('element_type'),
            result=tm_mlir_t,
            loc=self.loc,
        )
      self.assertTrue(
          control_flow.block_has_fallible_op(block, self.module_scope)
      )

    # Short-circuiting `t.type.shape is None or len(t.type.shape) == 0`.
    shaped_t = self.root_scope.get_type('shaped')
    val_shaped = types_mod.ValueType(shaped_t)
    op_struct = types_mod.StructType('ShortCircuitOp', {'x': val_shaped})
    self.root_scope.add_type('ShortCircuitOp', op_struct)
    self.root_scope.add_symbol(
        'ShortCircuitOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(op_struct)
        ),
    )
    code = """
def check_val_shape(op: ShortCircuitOp) -> bool:
  return op.x.type.shape is None or len(op.x.type.shape) == 0
"""
    for stmt in ast.parse(code).body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())
    ir_str = str(self.mlir_module)
    self.assertIn('"scf.if"', ir_str)
    self.assertNotIn('logical_or', ir_str)

  def test_emit_if_and_if_exp_reconcile_mismatched_type_meta_types(self):
    """`emit_if` and `emit_if_exp` bind leaked `TypeMetaType` LUB soundly."""
    tensor_t = self.root_scope.get_type('tensor')
    op_struct = types_mod.StructType(
        'IfTypeMetaOp',
        {
            'b': types_mod.ValueType(types_mod.BoolType()),
            't1': types_mod.ValueType(tensor_t),
            't2': types_mod.ValueType(tensor_t),
        },
    )
    self.root_scope.add_type('IfTypeMetaOp', op_struct)
    self.root_scope.add_symbol(
        'IfTypeMetaOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(op_struct)
        ),
    )
    ok_code = """
def pick_tm_if(op: IfTypeMetaOp, cond: bool) -> type_meta:
  if cond:
    dt = op.t1.type
  else:
    dt = op.b.type
  return dt

def pick_tm_if_exp(op: IfTypeMetaOp, cond: bool) -> type_meta:
  assert op.t1.type.shape is not None, 'ranked'
  dt = op.t1.type if cond else op.t2.type
  return dt

def single_branch_tm(op: IfTypeMetaOp, dt: type_meta, cond: bool) -> type_meta:
  if cond:
    dt = op.t1.type
  return dt
"""
    for stmt in ast.parse(ok_code).body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())

    # After `if cond: dt = op.t1.type else: dt = op.b.type`, `dt` must be
    # `TypeMetaType(None)` so `dt.shape` is rejected at compile time.
    bad_if_code = """
def bad_if_leak(op: IfTypeMetaOp, cond: bool) -> bool:
  if cond:
    dt = op.t1.type
  else:
    dt = op.b.type
  return dt.shape is not None
"""
    with self.assertRaisesRegex(
        ValueError, r'Cannot access member shape on type'
    ):
      for stmt in ast.parse(bad_if_code).body:
        self.converter.visit(stmt)

    # Single-branch `if cond: dt = op.t1.type` on outer `dt: type_meta` must
    # not leak `TypeMetaType(tensor)` after the `if`.
    bad_single_code = """
def bad_single_branch(op: IfTypeMetaOp, dt: type_meta, cond: bool) -> bool:
  if cond:
    dt = op.t1.type
  return dt.shape is not None
"""
    with self.assertRaisesRegex(
        ValueError, r'Cannot access member shape on type'
    ):
      for stmt in ast.parse(bad_single_code).body:
        self.converter.visit(stmt)

  def test_emit_runtime_for_carries_ssa_type_meta_variable(self):
    """Loop-carried SSA `type_meta` can be reassigned to `.type` expressions."""
    tensor_t = self.root_scope.get_type('tensor')
    op_struct = types_mod.StructType(
        'LoopTypeMetaOp',
        {
            'b': types_mod.ValueType(types_mod.BoolType()),
            't': types_mod.ValueType(tensor_t),
        },
    )
    self.root_scope.add_type('LoopTypeMetaOp', op_struct)
    self.root_scope.add_symbol(
        'LoopTypeMetaOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(op_struct)
        ),
    )
    ok_code = """
def loop_type_meta(op: LoopTypeMetaOp, dt: type_meta, n: int) -> type_meta:
  for _ in range(n):
    dt = op.t.type
  return dt
"""
    for stmt in ast.parse(ok_code).body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())

    # Concrete `TypeMetaType(tensor)` carried through a loop cannot accept a
    # widened `TypeMetaType(None)` back-edge from `op.b.type`.
    bad_code = """
def bad_loop_widen(op: LoopTypeMetaOp, n: int) -> type_meta:
  dt = op.t.type
  for _ in range(n):
    dt = op.b.type
  return dt
"""
    with self.assertRaisesRegex(
        ValueError, r'Type mismatch for loop-carried symbol dt'
    ):
      for stmt in ast.parse(bad_code).body:
        self.converter.visit(stmt)

  def test_short_circuit_guards_type_meta_shape_and_element_type(self):
    """Short-circuits `and` before `.shape`/`.element_type` on `TYPE_META`."""
    op_struct = types_mod.StructType(
        'RtShortCircuitOp',
        {'rt': types_mod.ValueType(types_mod.RuntimeType())},
    )
    self.root_scope.add_type('RtShortCircuitOp', op_struct)
    self.root_scope.add_symbol(
        'RtShortCircuitOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(op_struct)
        ),
    )
    code = """
def check_rt(op: RtShortCircuitOp) -> bool:
  a = isinstance(op.rt.type, shaped) and op.rt.type.shape is not None
  b = isinstance(op.rt.type, tensor) and op.rt.type.element_type == f32
  return a and b
"""
    for stmt in ast.parse(code).body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())
    ir_str = str(self.mlir_module)
    # Both `and` expressions must lower through `scf.if` so C++ never runs
    # `llvm::cast<mlir::ShapedType>` on non-shaped runtime values.
    self.assertEqual(ir_str.count('scf.if'), 2)

  def test_short_circuits_mod_floordiv_cast_and_calls(self):
    """Short-circuits `%`, `//`, narrowing casts, and non-pure calls."""
    code = """
def helper(x: int) -> bool:
  return x > 0

def check_ops(op: RtShortCircuitOp, xs: list[int], n: int) -> bool:
  m_ok = n > 0 and 10 % n == 0
  d_ok = n > 0 and 10 // n == 1
  c_ok = (
      isinstance(op.rt.type, shaped)
      and op.rt.type.shape is not None
      and helper(len(op.rt.type.shape))
  )
  p_ok = len(xs) > 0 and isinstance(op.rt.type, int)
  return m_ok and d_ok and c_ok and p_ok
"""
    op_struct = types_mod.StructType(
        'RtShortCircuitOp',
        {'rt': types_mod.ValueType(types_mod.RuntimeType())},
    )
    self.root_scope.add_type('RtShortCircuitOp', op_struct)
    self.root_scope.add_symbol(
        'RtShortCircuitOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(op_struct)
        ),
    )
    for stmt in ast.parse(code).body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertEqual(str(self.mlir_module).count('scf.if'), 4)

  def _register_loop_meta_op(self) -> None:
    shaped_s = self.root_scope.get_type('shaped')
    tensor_s = self.root_scope.get_type('tensor')
    assert isinstance(shaped_s, types_mod.StructType)
    assert isinstance(tensor_s, types_mod.StructType)
    loop_op = types_mod.StructType(
        'LoopMetaOp',
        {
            'a': types_mod.ValueType(tensor_s),
            'b': types_mod.ValueType(shaped_s),
            'i32_v': types_mod.ValueType(types_mod.IntegerType(32, None)),
            'rt': types_mod.ValueType(types_mod.RuntimeType()),
            'si32_v': types_mod.ValueType(types_mod.IntegerType(32, True)),
        },
    )
    self.root_scope.add_type('LoopMetaOp', loop_op)
    self.root_scope.add_symbol(
        'LoopMetaOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(loop_op)
        ),
    )

  def test_loop_carried_type_meta_rejects_unranked_and_signedness_mismatch(
      self,
  ):
    """Rejects unranked back-edges and `i32` vs `si32` loop-carried types."""
    self._register_loop_meta_op()
    bad_loop_code = """
def bad_loop(op: LoopMetaOp, n: int) -> None:
  assert op.a.type.shape is not None, 'ranked'
  dt = op.a.type
  for _ in range(n):
    dt = op.b.type
    assert isinstance(dt, tensor), 'tensor'
"""
    with self.assertRaisesRegex(ValueError, r'Type mismatch for loop-carried'):
      for stmt in ast.parse(bad_loop_code).body:
        self.converter.visit(stmt)

    bad_signedness_code = """
def bad_signedness(op: LoopMetaOp, n: int) -> None:
  dt = op.i32_v.type
  for _ in range(n):
    dt = op.si32_v.type
"""
    with self.assertRaisesRegex(ValueError, r'Type mismatch for loop-carried'):
      for stmt in ast.parse(bad_signedness_code).body:
        self.converter.visit(stmt)

    # `type_meta<runtime_type>` may be reassigned to concrete `.type` values.
    ok_rt_code = """
def ok_rt(op: LoopMetaOp, n: int) -> type_meta:
  dt = op.rt.type
  for _ in range(n):
    dt = op.a.type
  return dt
"""
    for stmt in ast.parse(ok_rt_code).body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())

  def test_rejects_abstract_type_meta_globals_in_joins(self):
    """Rejects abstract globals while allowing concrete MLIR types in joins."""
    self._register_loop_meta_op()
    err_re = r'[Aa]bstract type metadata|type metadata values cannot be'
    for bad_join in (
        """
def bad_if(op: LoopMetaOp, flag: bool) -> None:
  if flag:
    dt = tensor
  else:
    dt = op.a.type
""",
        """
def bad_if_exp(op: LoopMetaOp, flag: bool) -> type_meta:
  return tensor if flag else op.a.type
""",
        """
def bad_for(op: LoopMetaOp, n: int) -> None:
  dt = op.a.type
  for _ in range(n):
    dt = tensor
""",
    ):
      with self.assertRaisesRegex(ValueError, err_re):
        for stmt in ast.parse(bad_join).body:
          self.converter.visit(stmt)

    for bad_builtin in ('int', 'float'):
      bad_builtin_for = f"""
def bad_builtin_loop(op: LoopMetaOp, n: int) -> None:
  dt = op.a.type
  for _ in range(n):
    dt = {bad_builtin}
"""
      with self.assertRaisesRegex(ValueError, err_re):
        for stmt in ast.parse(bad_builtin_for).body:
          self.converter.visit(stmt)

    ok_concrete_join = """
def ok_concrete(op: LoopMetaOp, flag: bool, n: int) -> type_meta:
  dt = f32 if flag else str
  for _ in range(n):
    dt = f32
  return dt
"""
    for stmt in ast.parse(ok_concrete_join).body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())

  def test_type_compatible_for_carried_nested_and_signedness(self):
    """Checks nested struct recursion and exact `ValueType` signedness."""
    list_int_t = types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
    opt_list_t = types_mod.OptionalType(list_int_t)
    inner_wide = types_mod.StructType('InnerBox', {'shape': opt_list_t})
    inner_narrow = types_mod.StructType('InnerBox', {'shape': list_int_t})
    outer_narrow = types_mod.StructType('OuterBox', {'inner': inner_narrow})
    outer_wide = types_mod.StructType('OuterBox', {'inner': inner_wide})
    self.assertFalse(
        control_flow._type_compatible_for_carried(
            types_mod.TypeMetaType(outer_narrow),
            types_mod.TypeMetaType(outer_wide),
        )
    )
    self.assertTrue(
        control_flow._type_compatible_for_carried(
            types_mod.TypeMetaType(outer_wide),
            types_mod.TypeMetaType(outer_narrow),
        )
    )
    self.assertFalse(
        control_flow._type_compatible_for_carried(
            types_mod.ValueType(types_mod.IntegerType(32, None)),
            types_mod.ValueType(types_mod.IntegerType(32, True)),
        )
    )
    self.assertTrue(
        control_flow._type_compatible_for_carried(
            types_mod.TypeMetaType(types_mod.IntegerType(None, None)),
            types_mod.TypeMetaType(types_mod.IntegerType(32, True)),
        )
    )

  def test_short_circuit_div_and_typeref_cast_fallible(self):
    """Short-circuits `/` (`DIV`) and treats `TypeRef` casts as fallible."""
    div_code = """
def check_div(n: int) -> bool:
  return n > 0 and 10 / n == 1
"""
    for stmt in ast.parse(div_code).body:
      self.converter.visit(stmt)
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertEqual(str(self.mlir_module).count('scf.if'), 1)

    dummy_rt = clover_ops.literal(
        result=types_mod.RuntimeType().to_mlir_type(),
        value=ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 0),
        loc=self.loc,
    )
    cast_op = clover_ops.cast(
        result=ir.Type.parse('!clover.typeref<tensor>'),
        input=dummy_rt,
        loc=self.loc,
    )
    self.assertTrue(
        control_flow._is_fallible_binop_cast_or_call(cast_op.owner)
    )


if __name__ == '__main__':
  absltest.main()
