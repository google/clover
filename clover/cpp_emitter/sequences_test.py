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

"""Unit tests for `cpp_emitter/sequences.py`."""

from absl.testing import absltest
from mlir import ir
from mlir.dialects import emitc  # pylint: disable=unused-import
from mlir.dialects import func

from clover import clover_dialect
from clover.cpp_emitter import cpp_emitter_lib
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import sequences

_HEADERS = ['clover/test/test_ops.h']


class SequencesTest(absltest.TestCase):
  """Tests for sequence lowering helpers in `sequences.py`."""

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

  def _verify_module(self):
    with ir.InsertionPoint(self.block):
      func.ReturnOp([])
    self.assertTrue(self.module.operation.verify())

  def test_emit_assert_stmt(self):
    v = self._make_val()
    with ir.InsertionPoint(self.block):
      sequences._emit_assert_stmt('{} != 0', [v], 'value must not be zero')
    self._verify_module()
    self.assertIn('assert({} != 0 &&', str(self.module))
    self.assertIn('value must not be zero', str(self.module))

  def test_emit_contains(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%seq: !clover.list<si32>, %elem: si32) -> i1 {
            %res = "clover.contains"(%seq, %elem) : (!clover.list<si32>, si32) -> i1
            return %res : i1
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn('"llvm::is_contained"', emitc_text)

  def test_emit_get_element_non_verifier(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%seq: !clover.list<si32>, %idx: index) -> si32 {
            %res = "clover.get_element"(%seq, %idx) : (!clover.list<si32>, index) -> si32
            return %res : si32
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn(
        'assert({} >= 0 && static_cast<size_t>({}) < {}.size()', emitc_text
    )
    self.assertIn('List index out of range', emitc_text)

  def test_emit_get_element_verifier_with_op_receiver(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.FooOp"
          } : () -> ()
          func.func @verify_test_FooOp(%arg0: !clover.typeref<test.FooOp>, %seq: !clover.list<si32>, %idx: index) attributes {clover_base_op = "FooOp"} {
            %res = "clover.get_element"(%seq, %idx) : (!clover.list<si32>, index) -> si32
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn('return {}.emitOpError(', emitc_text)
    self.assertIn('List index out of range', emitc_text)

  def test_emit_get_element_verifier_without_op_receiver(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @verify_helper(%seq: !clover.list<si32>, %idx: index) attributes {clover_base_op = "test.Op"} {
            %res = "clover.get_element"(%seq, %idx) : (!clover.list<si32>, index) -> si32
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn('return failure()', emitc_text)

  def test_emit_list(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%a: si32, %b: si32) -> !clover.list<si32> {
            %res = "clover.list"(%a, %b) : (si32, si32) -> !clover.list<si32>
            return %res : !clover.list<si32>
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn('{} = {', emitc_text)

  def test_emit_slice(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%seq: !clover.list<si32>, %start: index, %stop: index) -> !clover.list<si32> {
            %res = "clover.slice"(%seq, %start, %stop) : (!clover.list<si32>, index, index) -> !clover.list<si32>
            return %res : !clover.list<si32>
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn('std::clamp(s_raw < 0 ? s_raw + n : s_raw', emitc_text)

  def test_emit_slice_assign(self):
    dst = self._make_val()
    seq = self._make_val()
    start = self._make_val()
    stop = self._make_val()
    with ir.InsertionPoint(self.block):
      sequences._emit_slice_assign(
          dst,
          seq,
          start,
          stop,
          cpp_res_type='std::vector<int64_t>',
      )
    self._verify_module()
    self.assertIn('std::clamp(s_raw < 0 ? s_raw + n : s_raw', str(self.module))

  def test_emit_vector_concat(self):
    dst = self._make_val()
    lhs = self._make_val()
    rhs = self._make_val()
    with ir.InsertionPoint(self.block):
      sequences._emit_vector_concat(dst, lhs, rhs)
    self._verify_module()
    self.assertIn(
        '{}.insert({}.end(), {}.begin(), {}.end());', str(self.module)
    )

  def test_emit_vector_concat_lowering(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%a: !clover.list<si32>, %b: !clover.list<si32>) -> !clover.list<si32> {
            %res = clover.binop %a add %b : !clover.list<si32>
            return %res : !clover.list<si32>
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn('.insert(', emitc_text)


if __name__ == '__main__':
  absltest.main()
