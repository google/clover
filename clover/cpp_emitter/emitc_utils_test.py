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

"""Unit tests for EmitC variable declaration helpers in `emitc_utils`."""

from absl.testing import absltest
from mlir import ir
from mlir.dialects import emitc  # pylint: disable=unused-import
from mlir.dialects import func

from clover.cpp_emitter import emitc_utils


class DeclareEmitcVarTest(absltest.TestCase):
  """Tests for `emitc_utils.declare_emitc_var`."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.load_all_available_dialects()
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())
    self.module = ir.Module.create()

  def _declare(self, type_str: str, init: str | None = None) -> str:
    """Declares a variable in a fresh module and returns the module text."""
    with ir.InsertionPoint(self.module.body):
      emitc_utils.declare_emitc_var(
          ir.Type.parse(type_str),
          ir.Attribute.parse(init) if init is not None else None,
      )
    self.assertTrue(self.module.operation.verify())
    return str(self.module)

  def test_defaults_to_value_initialization(self):
    """With no initializer, scalars and class types are value-initialized."""
    for type_str in ('i64', 'f32', '!emitc.opaque<"std::vector<int64_t>">'):
      with self.subTest(type_str=type_str):
        self.module = ir.Module.create()
        text = self._declare(type_str)
        self.assertIn('#emitc.opaque<"{}">', text)
        self.assertIn(f'!emitc.lvalue<{type_str}>', text)

  def test_uses_explicit_initializer(self):
    """An explicit initializer replaces the value-initialization default."""
    text = self._declare('i64', '0 : i64')
    self.assertIn('emitc.variable', text)
    self.assertIn('0 : i64', text)
    self.assertNotIn('#emitc.opaque<"{}">', text)


class EmitDerefFirstTest(absltest.TestCase):
  """Tests for `emitc_utils.emit_deref_first`."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.load_all_available_dialects()
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())
    self.module = ir.Module.create()

  def test_emits_expression_dereferencing_ods_getter(self):
    """Emits an emitc.expression with MemberOp and CallOpaqueOp('*')."""
    op_type = ir.Type.parse('!emitc.opaque<"test::MyOp">')
    res_type = ir.IntegerType.get_signless(32)
    func_type = ir.FunctionType.get([op_type], [res_type])
    with ir.InsertionPoint(self.module.body):
      fn = func.FuncOp('test_func', func_type)
      block = fn.add_entry_block()
      with ir.InsertionPoint(block):
        deref_val = emitc_utils.emit_deref_first(
            block.arguments[0], 'getODSOperands(0)', res_type
        )
        func.ReturnOp([deref_val])
    self.assertTrue(self.module.operation.verify())
    text = str(self.module)
    self.assertIn('emitc.expression', text)
    self.assertIn('getODSOperands(0).begin()', text)
    self.assertIn('call_opaque "*"', text)


if __name__ == '__main__':
  absltest.main()
