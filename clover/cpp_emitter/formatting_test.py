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

import types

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
    with self.assertRaises(ir.MLIRError):
      ir.Module.parse(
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

    # Also verify `build_format_stream`'s defensive check on unverified IR.
    mod = ir.Module.create()
    mod.operation.attributes['clover.cpp_namespace'] = ir.StringAttr.get(
        'mlir::test'
    )
    si64_t = ir.IntegerType.get_signed(64)
    str_t = ir.Type.parse('!clover.string')
    with ir.InsertionPoint(mod.body):
      helper = func.FuncOp('helper', ir.FunctionType.get([si64_t], [str_t]))
      block = helper.add_entry_block()
      with ir.InsertionPoint(block):
        fmt_op = ir.Operation.create(
            'clover.format',
            results=[str_t],
            operands=[block.arguments[0]],
            attributes={
                'fmt_pieces': ir.ArrayAttr.get(
                    [ir.StringAttr.get('only_one_piece')]
                )
            },
        )
        func.ReturnOp([fmt_op.result])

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

  def test_extract_assert_note_info(self):
    file_loc = ir.Location.file('dir/my_op.clover', 12, 4, self.ctx)
    snippet_loc = ir.Location.name('assert x > 0', childLoc=file_loc)
    self.assertEqual(
        formatting.extract_assert_note_info(snippet_loc),
        ('my_op.clover', 12, 4, 'assert x > 0'),
    )

    bare_loc = ir.Location.file('lib/stdlib.clover', 40, 3, self.ctx)
    self.assertEqual(
        formatting.extract_assert_note_info(bare_loc),
        ('stdlib.clover', 40, 3, None),
    )

    unrelated_name = ir.Location.name('unrelated', context=self.ctx)
    fused_with_unrelated = ir.Location.fused(
        [unrelated_name, snippet_loc], context=self.ctx
    )
    self.assertEqual(
        formatting.extract_assert_note_info(fused_with_unrelated),
        ('my_op.clover', 12, 4, 'assert x > 0'),
    )

    fused_prefers_snippet = ir.Location.fused(
        [bare_loc, snippet_loc], context=self.ctx
    )
    self.assertEqual(
        formatting.extract_assert_note_info(fused_prefers_snippet),
        ('my_op.clover', 12, 4, 'assert x > 0'),
    )

    caller_loc = ir.Location.file('caller.clover', 20, 2, self.ctx)
    callsite_loc = ir.Location.callsite(snippet_loc, [caller_loc], self.ctx)
    self.assertEqual(
        formatting.extract_assert_note_info(callsite_loc),
        ('my_op.clover', 12, 4, 'assert x > 0'),
    )
    callsite_fallback = ir.Location.callsite(
        ir.Location.unknown(self.ctx), [caller_loc], self.ctx
    )
    self.assertEqual(
        formatting.extract_assert_note_info(callsite_fallback),
        ('caller.clover', 20, 2, None),
    )

    unnamed_name_loc = ir.Location.name('', childLoc=file_loc)
    self.assertEqual(
        formatting.extract_assert_note_info(unnamed_name_loc),
        ('my_op.clover', 12, 4, None),
    )

    neg_col_loc = types.SimpleNamespace(
        filename='dir/neg.clover', start_line=7, start_col=-3
    )
    self.assertEqual(
        formatting.extract_assert_note_info(neg_col_loc),
        ('neg.clover', 7, 0, None),
    )

    invalid_cases = (
        ('none', None),
        ('unknown', ir.Location.unknown(self.ctx)),
        ('unrelated_name', unrelated_name),
        ('empty_filename', ir.Location.file('', 1, 0, self.ctx)),
        ('dash_filename', ir.Location.file('-', 1, 0, self.ctx)),
        ('unknown_filename', ir.Location.file('<unknown>', 1, 0, self.ctx)),
        ('string_filename', ir.Location.file('<string>', 1, 0, self.ctx)),
        ('zero_line', ir.Location.file('my_op.clover', 0, 0, self.ctx)),
    )
    for case_name, empty_loc in invalid_cases:
      with self.subTest(name=case_name):
        self.assertIsNone(formatting.extract_assert_note_info(empty_loc))

  def test_emit_assert_notes_format_plain_helper_and_fallbacks(self):
    mod = ir.Module.parse(
        r"""
        #fmt_loc = loc("assert val > 0, f'bad {val}'"("dir/ops.clover":12:4))
        #bare_loc = loc("lib/stdlib.clover":40:2)
        #helper_loc = loc("assert x != 0, 'zero'"("dir/ops.clover":5:6))
        #void_helper_loc = loc("assert ok, 'not ok'"("dir/ops.clover":8:6))
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.NoteOp"
          } : () -> ()
          func.func @check_nonzero(%x: si64, %ok: i1) -> si64 {
            %msg = "clover.literal"() {value = "zero"} : () -> !clover.string
            "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> () loc(#helper_loc)
            return %x : si64
          }
          func.func @check_positive(%ok: i1) {
            %msg = "clover.literal"() {value = "not ok"} : () -> !clover.string
            "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> () loc(#void_helper_loc)
            return
          }
          func.func @verify_test_NoteOp(%arg0: !clover.typeref<test.NoteOp>, %cond: i1, %val: si64, %plain_msg: !clover.string) attributes {clover_base_op = "test.NoteOp"} {
            "clover.call"(%cond) {callee = @check_positive} : (i1) -> !clover.none
            %checked = "clover.call"(%val, %cond) {callee = @check_nonzero} : (si64, i1) -> si64
            %fmt_msg = "clover.format"(%checked) {fmt_pieces = ["bad ", ""]} : (si64) -> !clover.string
            "clover.assert_"(%cond, %fmt_msg) : (i1, !clover.string) -> () loc(#fmt_loc)
            "clover.assert_"(%cond, %plain_msg) : (i1, !clover.string) -> () loc(#bare_loc)
            "clover.assert_"(%cond, %plain_msg) : (i1, !clover.string) -> ()
            return
          }
        }
        """,
        self.ctx,
    )
    with_notes = ir.Module.create()
    with ir.InsertionPoint(with_notes.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS, emit_assert_notes=True)
    self.assertTrue(with_notes.operation.verify())
    notes_text = str(with_notes)
    self.assertIn('mlir/IR/Diagnostics.h', notes_text)
    self.assertIn('mlir/IR/Location.h', notes_text)
    self.assertIn(
        'InFlightDiagnostic clover_diag = {}.emitOpError();', notes_text
    )
    self.assertIn(
        'InFlightDiagnostic clover_diag = {}.emitOpError({});', notes_text
    )
    self.assertIn(
        r'clover_diag.attachNote(FileLineColLoc::get({}->getContext(),'
        r" \22ops.clover\22, 12, 4)) << \22assert val > 0, f'bad {{val}'\22;",
        notes_text,
    )
    self.assertIn(
        r'clover_diag.attachNote(FileLineColLoc::get({}->getContext(),'
        r' \22stdlib.clover\22, 40, 2));',
        notes_text,
    )
    self.assertIn(
        r'clover_diag.attachNote(FileLineColLoc::get({}->getContext(),'
        r" \22ops.clover\22, 5, 6)) << \22assert x != 0, 'zero'\22;",
        notes_text,
    )
    self.assertIn(
        r'clover_diag.attachNote(FileLineColLoc::get({}->getContext(),'
        r" \22ops.clover\22, 8, 6)) << \22assert ok, 'not ok'\22;",
        notes_text,
    )
    self.assertIn('return clover_diag;', notes_text)
    self.assertIn('return failure();', notes_text)
    # The assert with UnknownLoc falls back to standard emitOpError.
    self.assertIn('member_call_opaque', notes_text)

    without_notes = ir.Module.create()
    with ir.InsertionPoint(without_notes.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS, emit_assert_notes=False)
    self.assertTrue(without_notes.operation.verify())
    default_text = str(without_notes)
    self.assertNotIn('mlir/IR/Diagnostics.h', default_text)
    self.assertNotIn('mlir/IR/Location.h', default_text)
    self.assertNotIn('attachNote', default_text)
    self.assertNotIn('FileLineColLoc', default_text)

  def test_emit_assert_notes_scoped_include_scan(self):
    # Case 1: assert-free op-receiver verifier mixed with a shadowed helper and
    # a non-op-receiver verifier that both contain located asserts.
    mod_shadowed = ir.Module.parse(
        """
        #assert_loc = loc("assert cond, 'bad'"("ops.clover":7:4))
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.CleanOp"
          } : () -> ()
          func.func @"helper.__shadowed_0"(%cond: i1) {
            %msg = "clover.literal"() {value = "bad"} : () -> !clover.string
            "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> () loc(#assert_loc)
            return
          }
          func.func @verify_test_CleanOp(%arg0: !clover.typeref<test.CleanOp>) attributes {clover_base_op = "test.CleanOp"} {
            return
          }
          func.func @verify_no_receiver(%cond: i1) attributes {clover_base_op = "test.CleanOp"} {
            %msg = "clover.literal"() {value = "bad"} : () -> !clover.string
            "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> () loc(#assert_loc)
            return
          }
        }
        """,
        self.ctx,
    )
    # Case 2: assert-free helper with an op-receiver arg mixed with a fallible
    # non-op-receiver helper and no op-receiver verifier in the module.
    mod_helper_only = ir.Module.parse(
        """
        #assert_loc = loc("assert cond, 'bad'"("ops.clover":7:4))
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.CleanOp"
          } : () -> ()
          func.func @clean_helper(%arg0: !clover.typeref<test.CleanOp>) {
            return
          }
          func.func @fallible_no_receiver(%cond: i1) {
            %msg = "clover.literal"() {value = "bad"} : () -> !clover.string
            "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> () loc(#assert_loc)
            return
          }
        }
        """,
        self.ctx,
    )
    for case_name, mod in (
        ('shadowed_and_non_receiver_verifier', mod_shadowed),
        ('assert_free_receiver_helper_and_fallible_helper', mod_helper_only),
    ):
      with self.subTest(name=case_name):
        cpp_module = ir.Module.create()
        with ir.InsertionPoint(cpp_module.body):
          cpp_emitter_lib.emit_cpp(
              mod, headers=_HEADERS, emit_assert_notes=True
          )
        self.assertTrue(cpp_module.operation.verify())
        text = str(cpp_module)
        self.assertNotIn('mlir/IR/Diagnostics.h', text)
        self.assertNotIn('mlir/IR/Location.h', text)
        self.assertNotIn('attachNote', text)

  def test_emit_assert_notes_combined_with_mutation_hooks(self):
    mod = ir.Module.parse(
        """
        #assert_loc = loc("assert cond, 'bad'"("ops.clover":7:4))
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.HookNoteOp"
          } : () -> ()
          func.func @verify_test_HookNoteOp(%arg0: !clover.typeref<test.HookNoteOp>, %cond: i1) attributes {clover_base_op = "test.HookNoteOp"} {
            %msg = "clover.literal"() {value = "bad"} : () -> !clover.string
            "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> () loc(#assert_loc)
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          mod,
          headers=_HEADERS,
          emit_assert_notes=True,
          emit_mutation_hooks=True,
      )
    self.assertTrue(cpp_module.operation.verify())
    text = str(cpp_module)
    hook_pos = text.find('ShouldSkipAssert')
    diag_pos = text.find('InFlightDiagnostic clover_diag')
    note_pos = text.find('attachNote')
    self.assertGreater(hook_pos, -1)
    self.assertGreater(diag_pos, hook_pos)
    self.assertGreater(note_pos, diag_pos)


if __name__ == '__main__':
  absltest.main()
