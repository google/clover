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

"""Unit tests for `cpp_emitter/control_flow.py`."""

from typing import cast

from absl.testing import absltest
from mlir import ir
from mlir.dialects import arith
from mlir.dialects import emitc  # pylint: disable=unused-import
from mlir.dialects import func
from mlir.dialects import scf  # pylint: disable=unused-import

from clover import clover_dialect
from clover import types as types_mod
from clover.cpp_emitter import control_flow
from clover.cpp_emitter import emitc_utils


class DummyEmitter:
  """Minimal emitter test double for control-flow helpers."""

  def __init__(self, *, is_verifier: bool = False):
    self.is_verifier = is_verifier
    self.has_op_receiver = False
    self.fn_args = []
    self.value_map = {}
    self.type_cache = {}
    self.default_namespace = 'mlir::test'
    self.target_namespace = 'mlir::test'
    self.symbol_to_namespace = {}
    self.dialect_to_namespace = {}
    self._last_source_snippet = None

  def get_clover_type(self, ir_t: ir.Type) -> types_mod.Type:
    if ir_t in self.type_cache:
      return self.type_cache[ir_t]
    clover_t = types_mod.parse_clover_type(str(ir_t))
    self.type_cache[ir_t] = clover_t
    return clover_t

  def get_value(self, val) -> ir.Value:
    if isinstance(val, ir.Value):
      return val
    if hasattr(val, 'result'):
      return val.result
    if hasattr(val, 'results') and len(val.results) > 0:
      return val.results[0]
    if hasattr(val, 'operation') and len(val.operation.results) > 0:
      return val.operation.results[0]
    raise ValueError(f'Cannot get Value from {val}')

  def get_emitc_value(self, clover_val: ir.Value) -> ir.Value:
    node = self.value_map.get(clover_val, clover_val)
    type_str = str(node.type)
    if type_str.startswith('!emitc.lvalue<'):
      pointee_str = type_str[len('!emitc.lvalue<') : -1]
      pointee_type = ir.Type.parse(pointee_str)
      load_op = emitc.LoadOp(pointee_type, node)
      return load_op.result
    return node

  def dispatch(self, op: ir.Operation) -> ir.WalkResult:
    return ir.WalkResult.ADVANCE


class ControlFlowTest(absltest.TestCase):
  """Tests for control-flow lowering in `control_flow.py`."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())
    self.module = ir.Module.create()
    with ir.InsertionPoint(self.module.body):
      func_type = ir.FunctionType.get([], [])
      self.func_op = func.FuncOp('test_fn', func_type)
      self.block = self.func_op.add_entry_block()

  def _make_val(self, type_str: str = 'i32') -> ir.Value:
    with ir.InsertionPoint.at_block_begin(self.block):
      return emitc_utils.declare_emitc_var(ir.Type.parse(type_str))

  def test_declare_initialized_local_var(self):
    emitter = DummyEmitter()
    init_val = self._make_val('si32')
    with ir.InsertionPoint(self.block):
      var_val = control_flow.declare_initialized_local_var(
          emitter, ir.IntegerType.get_signless(32), init_val
      )
    self.assertIn('!emitc.lvalue<si32>', str(var_val.type))
    self.assertIn('assign', str(self.module))

  def test_declare_local_var(self):
    emitter = DummyEmitter()
    with ir.InsertionPoint(self.block):
      bool_var = control_flow.declare_local_var(
          emitter, ir.IntegerType.get_signless(1)
      )
      int_var = control_flow.declare_local_var(
          emitter, ir.IntegerType.get_signless(32)
      )
    self.assertIn('!emitc.lvalue<i1>', str(bool_var.type))
    self.assertIn('!emitc.lvalue<si32>', str(int_var.type))
    mod_str = str(self.module)
    self.assertIn('false', mod_str)
    self.assertIn('0 : si32', mod_str)

  def test_emit_for(self):
    emitter = DummyEmitter()
    mod = ir.Module.parse(
        """
        module {
          func.func @test_for(%lb: index, %ub: index, %step: index, %init: si32) {
            %res = scf.for %i = %lb to %ub step %step iter_args(%arg = %init) -> (si32) {
              %c1 = "clover.literal"() {value = 1 : si32} : () -> si32
              scf.yield %c1 : si32
            }
            return
          }
        }
        """,
        self.ctx,
    )
    test_func = cast(func.FuncOp, mod.body.operations[0])
    for_op = test_func.entry_block.operations[0]
    out_mod = ir.Module.create()
    with ir.InsertionPoint(out_mod.body):
      out_func = func.FuncOp('out', ir.FunctionType.get([], []))
      out_block = out_func.add_entry_block()
      with ir.InsertionPoint(out_block):
        lb = emitc_utils.declare_emitc_var(ir.IndexType.get())
        ub = emitc_utils.declare_emitc_var(ir.IndexType.get())
        step = emitc_utils.declare_emitc_var(ir.IndexType.get())
        init = emitc_utils.declare_emitc_var(ir.IntegerType.get_signed(32))
        yield_val = emitc_utils.declare_emitc_var(ir.IntegerType.get_signed(32))
        emitter.value_map[for_op.operands[0]] = lb
        emitter.value_map[for_op.operands[1]] = ub
        emitter.value_map[for_op.operands[2]] = step
        emitter.value_map[for_op.operands[3]] = init
        yield_op = for_op.regions[0].blocks[0].operations[1]
        emitter.value_map[yield_op.operands[0]] = yield_val
        result = control_flow.emit_for(emitter, for_op.operation)
    self.assertEqual(result, ir.WalkResult.SKIP)
    self.assertIn('emitc.for', str(out_mod))
    self.assertIn('assign', str(out_mod))

  def test_emit_if(self):
    emitter = DummyEmitter()
    mod = ir.Module.parse(
        """
        module {
          func.func @test_if(%cond: i1, %a: si32, %b: si32) {
            %res = scf.if %cond -> (si32) {
              %c1 = "clover.literal"() {value = 1 : si32} : () -> si32
              scf.yield %c1 : si32
            } else {
              %c2 = "clover.literal"() {value = 2 : si32} : () -> si32
              scf.yield %c2 : si32
            }
            return
          }
        }
        """,
        self.ctx,
    )
    test_func = cast(func.FuncOp, mod.body.operations[0])
    if_op = test_func.entry_block.operations[0]
    out_mod = ir.Module.create()
    with ir.InsertionPoint(out_mod.body):
      out_func = func.FuncOp('out', ir.FunctionType.get([], []))
      out_block = out_func.add_entry_block()
      with ir.InsertionPoint(out_block):
        cond = emitc_utils.declare_emitc_var(ir.IntegerType.get_signless(1))
        y1 = emitc_utils.declare_emitc_var(ir.IntegerType.get_signed(32))
        y2 = emitc_utils.declare_emitc_var(ir.IntegerType.get_signed(32))
        emitter.value_map[if_op.operands[0]] = cond
        then_yield = if_op.regions[0].blocks[0].operations[1]
        else_yield = if_op.regions[1].blocks[0].operations[1]
        emitter.value_map[then_yield.operands[0]] = y1
        emitter.value_map[else_yield.operands[0]] = y2
        result = control_flow.emit_if(emitter, if_op.operation)
    self.assertEqual(result, ir.WalkResult.SKIP)
    self.assertIn('emitc.if', str(out_mod))
    self.assertIn('assign', str(out_mod))

  def test_emit_return_non_verifier(self):
    emitter = DummyEmitter(is_verifier=False)
    mod = ir.Module.parse(
        """
        module {
          func.func @test_ret(%arg: si32) -> si32 {
            return %arg : si32
          }
        }
        """,
        self.ctx,
    )
    test_func = cast(func.FuncOp, mod.body.operations[0])
    ret_op = test_func.entry_block.operations[0]
    out_mod = ir.Module.create()
    with ir.InsertionPoint(out_mod.body):
      out_func = func.FuncOp(
          'out',
          ir.FunctionType.get([], [ir.IntegerType.get_signed(32)]),
      )
      out_block = out_func.add_entry_block()
      with ir.InsertionPoint(out_block):
        v = emitc_utils.declare_emitc_var(ir.IntegerType.get_signed(32))
        emitter.value_map[ret_op.operands[0]] = v
        control_flow.emit_return(emitter, ret_op.operation)
    self.assertIn('return', str(out_mod))

  def test_emit_return_verifier(self):
    emitter = DummyEmitter(is_verifier=True)
    ret_op = func.ReturnOp([])
    with ir.InsertionPoint(self.block):
      control_flow.emit_return(emitter, ret_op.operation)
    mod_str = str(self.module)
    self.assertIn('LogicalResult', mod_str)
    self.assertIn('success', mod_str)

  def test_emit_select(self):
    emitter = DummyEmitter()
    c = self._make_val('i1')
    t = self._make_val('si32')
    f = self._make_val('si32')
    emitter.value_map[c] = c
    emitter.value_map[t] = t
    emitter.value_map[f] = f
    select_op = arith.SelectOp(c, t, f)
    with ir.InsertionPoint(self.block):
      control_flow.emit_select(emitter, select_op.operation)
    self.assertIn(select_op.result, emitter.value_map)
    self.assertIn('emitc.conditional', str(self.module))


if __name__ == '__main__':
  absltest.main()
