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

"""Unit tests for `cpp_emitter/formatting.py`."""

from absl.testing import absltest
from mlir import ir
from mlir.dialects import emitc  # pylint: disable=unused-import
from mlir.dialects import func

from clover import clover_dialect
from clover.cpp_emitter import cpp_emitter_lib
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import formatting

_HEADERS = ['clover/test/test_ops.h']


class FormattingTest(absltest.TestCase):
  """Tests for formatting and assertion lowering."""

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

  def test_build_format_stream(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%b: i1, %l: !clover.list<si32>) -> !clover.string {
            %msg = "clover.format"(%b, %l) {fmt_pieces = ["b=", ", l=", "!"]} : (i1, !clover.list<si32>) -> !clover.string
            return %msg : !clover.string
          }
        }
        """,
        self.ctx,
    )
    func_op = mod.body.operations[0]
    fmt_op = func_op.regions[0].blocks[0].operations[0].operation
    emitter = cpp_emitter_lib.CppEmitter(
        mod, dialect_to_namespace={}, default_namespace='mlir::test'
    )
    emitter.value_map[fmt_op.operands[0]] = fmt_op.operands[0]
    emitter.value_map[fmt_op.operands[1]] = fmt_op.operands[1]
    suffix, args = formatting.build_format_stream(emitter, fmt_op)
    self.assertIn(' << "b=" << ({} ? "True" : "False")', suffix)
    self.assertIn(' << ", l=" << [&] {', suffix)
    self.assertIn(' << "!"', suffix)
    # The list argument is added twice because of the lambda placeholders.
    self.assertLen(args, 3)

  def test_emit_assert_with_format_message(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.FooOp"
          } : () -> ()
          func.func @verify_test_FooOp(%arg0: !clover.typeref<test.FooOp>, %cond: i1, %val: si32) attributes {clover_base_op = "FooOp"} {
            %msg = "clover.format"(%val) {fmt_pieces = ["val is ", ""]} : (si32) -> !clover.string
            "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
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
    self.assertIn('return {}.emitOpError()', emitc_text)
    self.assertIn(r'\22val is \22', emitc_text)

  def test_emit_assert_with_plain_message(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.FooOp"
          } : () -> ()
          func.func @verify_test_FooOp(%arg0: !clover.typeref<test.FooOp>, %cond: i1, %msg: !clover.string) attributes {clover_base_op = "FooOp"} {
            "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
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
    self.assertIn('member_call_opaque', emitc_text)
    self.assertIn('"emitOpError"', emitc_text)

  def test_emit_format_skipped_when_only_assert_message(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%cond: i1, %val: si32) {
            %msg = "clover.format"(%val) {fmt_pieces = ["val=", ""]} : (si32) -> !clover.string
            "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
            return
          }
        }
        """,
        self.ctx,
    )
    func_op = mod.body.operations[0]
    fmt_op = func_op.regions[0].blocks[0].operations[0].operation
    emitter = cpp_emitter_lib.CppEmitter(
        mod, dialect_to_namespace={}, default_namespace='mlir::test'
    )
    formatting.emit_format(emitter, fmt_op)
    # Since it is only used as assert message, emit_format does not emit or populate value_map.
    self.assertNotIn(fmt_op.result, emitter.value_map)

  def test_emit_format_standalone(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%val: si32) -> !clover.string {
            %msg = "clover.format"(%val) {fmt_pieces = ["val=", ""]} : (si32) -> !clover.string
            return %msg : !clover.string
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
    self.assertIn('llvm::raw_string_ostream os({})', emitc_text)

  def test_emit_raw_string_ostream(self):
    dst = self._make_val()
    val = self._make_val()
    with ir.InsertionPoint(self.block):
      formatting._emit_raw_string_ostream(dst, ' << {}', [val])
    self._verify_module()
    self.assertIn('llvm::raw_string_ostream os({})', str(self.module))

  def test_emit_return_op_error_stream(self):
    op = self._make_val()
    val = self._make_val()
    with ir.InsertionPoint(self.block):
      formatting._emit_return_op_error_stream(op, ' << {}', [val])
    self._verify_module()
    self.assertIn('return {}.emitOpError() << {};', str(self.module))

  def test_format_op_assert_streaming_and_8bit_cast(self):
    """clover.format in assert emits verbatim stream chain with 8-bit integer casts."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [
              {name = "val_i8", type = si8},
              {name = "val_ui8", type = ui8}
            ],
            sym_name = "test.Format8BitOp"
          } : () -> ()
          func.func @verify_test_Format8BitOp(%arg0: !clover.typeref<test.Format8BitOp>) {
            %0 = "clover.get_instance_member"(%arg0) {member_name = "val_i8"} : (!clover.typeref<test.Format8BitOp>) -> si8
            %1 = "clover.get_instance_member"(%arg0) {member_name = "val_ui8"} : (!clover.typeref<test.Format8BitOp>) -> ui8
            %cond = "clover.literal"() {value = false} : () -> i1
            %msg = "clover.format"(%0, %1) {fmt_pieces = ["signed: ", ", unsigned: ", ""]} : (si8, ui8) -> !clover.string
            "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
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
    self.assertIn('return {}.emitOpError()', emitc_text)
    self.assertIn('static_cast<int64_t>', emitc_text)
    self.assertIn('static_cast<uint64_t>', emitc_text)

  def test_format_op_mismatched_pieces_raises(self):
    """clover.format with len(fmt_pieces) != len(args) + 1 raises ValueError."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%x: si64) -> !clover.string {
            %msg = "clover.format"(%x) {fmt_pieces = ["only_one_piece"]} : (si64) -> !clover.string
            return %msg : !clover.string
          }
        }
        """,
        self.ctx,
    )
    func_op = mod.body.operations[0]
    fmt_op = func_op.regions[0].blocks[0].operations[0].operation
    emitter = cpp_emitter_lib.CppEmitter(
        mod, dialect_to_namespace={}, default_namespace='mlir::test'
    )
    with self.assertRaisesRegex(
        ValueError,
        r'clover\.format requires len\(fmt_pieces\) == len\(args\) \+ 1',
    ):
      formatting.build_format_stream(emitter, fmt_op)

  def test_format_op_standalone_and_escaped_literal(self):
    """Standalone clover.format emits raw_string_ostream and escapes literals."""
    mod = ir.Module.parse(
        r"""
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%dt: !clover.clover_type<TYPE_META>) -> !clover.string {
            %lit = "clover.literal"() {value = "quote \" and \\"} : () -> !clover.string
            %msg = "clover.format"(%dt, %lit) {fmt_pieces = ["", " is not ", ""]} : (!clover.clover_type<TYPE_META>, !clover.string) -> !clover.string
            return %msg : !clover.string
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
    self.assertIn('llvm/Support/raw_ostream.h', emitc_text)
    self.assertIn('{{ llvm::raw_string_ostream os({}); os << {}', emitc_text)
    self.assertIn(r'\22quote \\\22 and \\\\\22', emitc_text)

  def test_format_op_unsupported_type_raises(self):
    """clover.format with an unsupported operand type raises ValueError."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%x: f32) -> !clover.string {
            %msg = "clover.format"(%x) {fmt_pieces = ["val: ", ""]} : (f32) -> !clover.string
            return %msg : !clover.string
          }
        }
        """,
        self.ctx,
    )
    func_op = mod.body.operations[0]
    fmt_op = func_op.regions[0].blocks[0].operations[0].operation
    emitter = cpp_emitter_lib.CppEmitter(
        mod, dialect_to_namespace={}, default_namespace='mlir::test'
    )
    emitter.value_map[fmt_op.operands[0]] = fmt_op.operands[0]
    with self.assertRaisesRegex(
        ValueError, r'Unsupported type in clover\.format: f32'
    ):
      formatting.build_format_stream(emitter, fmt_op)

  def test_emit_assert_mutation_hooks(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.DummyOp"
          } : () -> ()
          func.func @verify_test_DummyOp(%arg0: !clover.typeref<test.DummyOp>, %cond: i1, %val: si32) attributes {clover_base_op = "DummyOp"} {
            %msg = "clover.literal"() {value = "bad value"} : () -> !clover.string
            "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
            %fmt_msg = "clover.format"(%val) {fmt_pieces = ["val=", ""]} : (si32) -> !clover.string
            "clover.assert_"(%cond, %fmt_msg) : (i1, !clover.string) -> ()
            return
          }
        }
        """,
        self.ctx,
    )
    mutable_module = ir.Module.create()
    with ir.InsertionPoint(mutable_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS, emit_mutation_hooks=True)
    self.assertTrue(mutable_module.operation.verify())
    emitc_text = str(mutable_module)
    self.assertIn(
        'clover/testing/differential/mutation_hook.h',
        emitc_text,
    )
    self.assertIn('::clover::testing::ShouldSkipAssert', emitc_text)
    self.assertIn('test_DummyOp', emitc_text)
    self.assertIn('return ::mlir::success();', emitc_text)
    self.assertIn('member_call_opaque', emitc_text)
    self.assertIn('return {}.emitOpError()', emitc_text)
    self.assertNotIn('CLOVER_SKIP_ASSERT', emitc_text)
    self.assertNotIn('clover_should_skip_assert', emitc_text)
    self.assertNotIn('cstdlib', emitc_text)
    self.assertNotIn('string_view', emitc_text)

    shipped_module = ir.Module.create()
    with ir.InsertionPoint(shipped_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS, emit_mutation_hooks=False)
    self.assertTrue(shipped_module.operation.verify())
    shipped_text = str(shipped_module)
    self.assertNotIn('mutation_hook.h', shipped_text)
    self.assertNotIn('ShouldSkipAssert', shipped_text)

  def test_only_used_as_assert_message(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @helper(%cond: i1, %val: si32) -> !clover.string {
            %msg1 = "clover.format"(%val) {fmt_pieces = ["a=", ""]} : (si32) -> !clover.string
            "clover.assert_"(%cond, %msg1) : (i1, !clover.string) -> ()
            %msg2 = "clover.format"(%val) {fmt_pieces = ["b=", ""]} : (si32) -> !clover.string
            return %msg2 : !clover.string
          }
        }
        """,
        self.ctx,
    )
    func_op = mod.body.operations[0]
    ops = list(func_op.regions[0].blocks[0].operations)
    fmt_assert = ops[0].operation
    fmt_return = ops[2].operation
    self.assertTrue(formatting.only_used_as_assert_message(fmt_assert))
    self.assertFalse(formatting.only_used_as_assert_message(fmt_return))

  def test_shape_str_builtin(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @test_shape(%s: !clover.list<si64>) -> !clover.string {
            %str = "clover.call"(%s) {callee = @shape_str} : (!clover.list<si64>) -> !clover.string
            return %str : !clover.string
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
    self.assertIn('raw_string_ostream os(', emitc_text)
    self.assertIn('for (size_t i = 0;', emitc_text)
    self.assertIn(r'os << \22x\22;', emitc_text)
    self.assertIn(r'os << \22?\22;', emitc_text)

  def test_tensor_type_str_builtin(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @test_tensor_type(%s: !clover.list<si64>, %elem: !clover.clover_type<TYPE_META>) -> !clover.string {
            %str = "clover.call"(%s, %elem) {callee = @tensor_type_str} : (!clover.list<si64>, !clover.clover_type<TYPE_META>) -> !clover.string
            return %str : !clover.string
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
    self.assertIn('raw_string_ostream os(', emitc_text)
    self.assertIn(r'os << \22tensor<\22;', emitc_text)
    self.assertIn('for (int64_t d :', emitc_text)
    self.assertIn(r'os << \22?\22;', emitc_text)
    self.assertIn(r'os << \22x\22;', emitc_text)
    self.assertIn(r' << \22>\22;', emitc_text)


if __name__ == '__main__':
  absltest.main()
