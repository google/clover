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

"""Unit tests for `cpp_emitter/verbatim.py`."""

import ast
import pathlib

from absl.testing import absltest
from absl.testing import parameterized
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import verbatim
from mlir import ir
from mlir.dialects import emitc  # pylint: disable=unused-import
from mlir.dialects import func


class EscapeCppStringTest(parameterized.TestCase):
  """Tests for `verbatim.escape_cpp_string`."""

  @parameterized.parameters(
      ('', '""'),
      ('hello world', '"hello world"'),
      ('line1\nline2\r\ttab', r'"line1\nline2\r\ttab"'),
      (r'slash\and"quote"', r'"slash\\and\"quote\""'),
      ('{foo}', r'"{{foo}"'),
  )
  def test_escape_cpp_string_for_verbatim(self, raw: str, expected: str):
    self.assertEqual(
        verbatim.escape_cpp_string(raw, for_verbatim=True), expected
    )

  def test_escape_cpp_string_not_for_verbatim(self):
    self.assertEqual(
        verbatim.escape_cpp_string('{foo}', for_verbatim=False),
        '"{foo}"',
    )


class ValidateFormatStringTest(parameterized.TestCase):
  """Tests for `verbatim.validate_format_string`."""

  def test_valid_strings(self):
    self.assertEqual(verbatim.validate_format_string('foo', 0), 'foo')
    self.assertEqual(verbatim.validate_format_string('{} = {};', 2), '{} = {};')
    self.assertEqual(
        verbatim.validate_format_string('{{}} = {};', 1),
        '{{}} = {};',
    )

  def test_unescapes_braces_when_zero_args(self):
    self.assertEqual(
        verbatim.validate_format_string('{{ int a; }', 0),
        '{ int a; }',
    )

  def test_placeholder_count_mismatch(self):
    with self.assertRaisesRegex(
        ValueError, 'Expected 1 placeholders in.*got 0'
    ):
      verbatim.validate_format_string('foo', 1)
    with self.assertRaisesRegex(
        ValueError, 'Expected 1 placeholders in.*got 2'
    ):
      verbatim.validate_format_string('{} {}', 1)

  def test_unescaped_single_brace_errors(self):
    with self.assertRaisesRegex(ValueError, "Unescaped '{' at end"):
      verbatim.validate_format_string('foo {', 0)
    with self.assertRaisesRegex(ValueError, "Unescaped '{' not followed by"):
      verbatim.validate_format_string('foo {bar}', 0)


class VerbatimHelpersTest(absltest.TestCase):
  """Tests for snippet-emitting helpers in `verbatim.py`."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.load_all_available_dialects()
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

  def test_emit_skip_assert_hook(self):
    with ir.InsertionPoint(self.block):
      verbatim.emit_skip_assert_hook('tfl.PadOp', 2)
    self._verify_module()
    text = str(self.module)
    self.assertRegex(
        text,
        r'emitc\.verbatim "if \(::clover::testing::ShouldSkipAssert'
        r'\(\\22tfl\.PadOp\\22, 2\)\) return ::mlir::success\(\);"',
    )
    self.assertNotIn('clover_should_skip_assert', text)
    self.assertNotIn('CLOVER_SKIP_ASSERT', text)

  def test_emit_deref_first(self):
    self.assertEqual(
        verbatim.emit_deref_first('op', 'operands()'),
        '(*op.operands().begin())',
    )

  def test_emit_via_format_string(self):
    v1 = self._make_val()
    v2 = self._make_val()
    with ir.InsertionPoint(self.block):
      verbatim.emit_via_format_string('{} = {};', [v1, v2])
    self._verify_module()
    self.assertIn('emitc.verbatim "{} = {};"', str(self.module))

  def test_emit_braced_init_assign(self):
    dst = self._make_val()
    e0 = self._make_val()
    with ir.InsertionPoint(self.block):
      verbatim.emit_braced_init_assign(dst, [e0, '42'])
    self._verify_module()
    self.assertIn('emitc.verbatim', str(self.module))
    self.assertIn('42', str(self.module))

  def test_emit_optional_from_cond(self):
    dst = self._make_val()
    cond = self._make_val()
    val = self._make_val()
    with ir.InsertionPoint(self.block):
      verbatim.emit_optional_from_cond(
          dst,
          '{} != 0',
          [cond],
          'int64_t',
          '{}',
          [val],
      )
    self._verify_module()
    self.assertIn('std::optional<int64_t>', str(self.module))

  def test_emit_return_value(self):
    val = self._make_val()
    with ir.InsertionPoint(self.block):
      verbatim.emit_return_value(val)
    self._verify_module()
    self.assertIn('return {};', str(self.module))

  def test_emit_ternary_assign(self):
    dst = self._make_val()
    cond = self._make_val()
    t_val = self._make_val()
    f_val = self._make_val()
    with ir.InsertionPoint(self.block):
      verbatim.emit_ternary_assign(
          dst,
          '{} != 0',
          [cond],
          '{}',
          [t_val],
          '{}',
          [f_val],
      )
    self._verify_module()
    self.assertIn('{} = {} != 0 ? {} : {};', str(self.module))

  def test_emit_for_each_guard_return_error(self):
    op = self._make_val()
    elem = self._make_val()
    with ir.InsertionPoint(self.block):
      verbatim.emit_for_each_guard_return_error(
          'auto x',
          '{}',
          [elem],
          'x < 0',
          [],
          op,
          'must be non-negative',
      )
    self._verify_module()
    self.assertIn('for (auto x : {})', str(self.module))
    self.assertIn('must be non-negative', str(self.module))

  def test_emit_guard_return_error(self):
    op = self._make_val()
    cond = self._make_val()
    with ir.InsertionPoint(self.block):
      verbatim.emit_guard_return_error(
          '{} < 0', [cond], op, 'must be non-negative'
      )
      verbatim.emit_guard_return_error('', [], op, 'unconditional error')
    self._verify_module()
    self.assertIn('if ({} < 0) return {}.emitOpError(', str(self.module))
    self.assertIn('return {}.emitOpError(', str(self.module))

  def test_emit_guard_return_failure(self):
    cond = self._make_val()
    with ir.InsertionPoint(self.block):
      verbatim.emit_guard_return_failure('{} < 0', [cond], 'mlir::failure()')
    self._verify_module()
    self.assertIn('if ({} < 0) return mlir::failure();', str(self.module))

  def test_emit_guard_return_stream(self):
    op = self._make_val()
    cond = self._make_val()
    val = self._make_val()
    with ir.InsertionPoint(self.block):
      verbatim.emit_guard_return_stream(
          '{} < 0', [cond], op, ' << "found " << {}', [val]
      )
      verbatim.emit_guard_return_stream('', [], op, ' << "unconditional"')
    self._verify_module()
    self.assertIn('return {}.emitOpError()', str(self.module))
    self.assertIn('unconditional', str(self.module))

  def test_emit_raw_line(self):
    with ir.InsertionPoint(self.block):
      verbatim.emit_raw_line('// A comment')
      verbatim.emit_raw_line()
    self._verify_module()
    self.assertIn('emitc.verbatim "// A comment"', str(self.module))

  def test_escaping_special_characters_in_guards(self):
    op = self._make_val()
    cond = self._make_val()
    special_msg = 'Error with \\"quotes\\", \\backslashes\\, and {braces}.'
    with ir.InsertionPoint(self.block):
      verbatim.emit_guard_return_error('{} < 0', [cond], op, special_msg)
      verbatim.emit_for_each_guard_return_error(
          'auto x',
          '{}',
          [cond],
          'x < 0',
          [],
          op,
          special_msg,
      )
    self._verify_module()

  def test_only_verbatim_module_calls_emitc_verbatim(self):
    emitter_dir = pathlib.Path(verbatim.__file__).parent
    py_files = sorted(emitter_dir.glob('*.py'))
    non_test_files = [
        p
        for p in py_files
        if not p.name.endswith('_test.py') and p.name != 'verbatim.py'
    ]
    file_names = {p.name for p in non_test_files}
    expected_modules = {
        'builtins.py',
        'control_flow.py',
        'cpp_emitter_lib.py',
        'emitc_utils.py',
        'formatting.py',
        'member_access.py',
        'namespaces.py',
        'prologue.py',
        'sequences.py',
    }
    self.assertTrue(
        expected_modules.issubset(file_names),
        f'Expected modules {expected_modules} not all found in {file_names}',
    )

    for p in non_test_files:
      source = p.read_text(encoding='utf-8')
      tree = ast.parse(source, filename=str(p))
      for node in ast.walk(tree):
        if isinstance(node, ast.Call):
          if (
              isinstance(node.func, ast.Attribute)
              and node.func.attr == 'verbatim'
              and isinstance(node.func.value, ast.Name)
              and node.func.value.id == 'emitc'
          ):
            self.fail(
                f'Found forbidden emitc.verbatim call in {p.name}:{node.lineno}'
            )


if __name__ == '__main__':
  absltest.main()
