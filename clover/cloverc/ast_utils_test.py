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

import ast
from typing import cast

from absl.testing import absltest
from clover.cloverc import ast_utils
from mlir import ir


class AstUtilsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.enter_context(self.ctx)

  def test_get_location_str(self):
    tree = ast.parse("x = 1\n")
    node = tree.body[0]
    self.assertEqual(
        ast_utils.get_location_str("foo.py", node),
        "foo.py:1:0",
    )

  def test_collapse_source(self):
    self.assertEqual(
        ast_utils.collapse_source(
            "assert f(  # why\n    a,\n    b\n), 'two  spaces'  # trailing\n"
        ),
        "assert f(a, b), 'two spaces'",
    )
    # Spaces next to brackets inside string literals are preserved.
    self.assertEqual(
        ast_utils.collapse_source("assert x, '( a ) {b} }{'\n"),
        "assert x, '( a ) {b} }{'",
    )
    self.assertEqual(
        ast_utils.collapse_source("f(\n    '[ x ]',\n    y  )\n"),
        "f('[ x ]', y )",
    )
    # Line breaks next to brackets inside triple-quoted strings are kept (as
    # collapsed whitespace), unlike those in code.
    self.assertEqual(
        ast_utils.collapse_source(
            'assert f(\n    x), """multi\nline\n[\n  string ]"""\n'
        ),
        'assert f(x), """multi line [ string ]"""',
    )
    self.assertEqual(
        ast_utils.collapse_source("assert x, f'''(\n{y}\n)'''\n"),
        "assert x, f'''( {y} )'''",
    )
    # Unterminated input (e.g. a compound statement header) still collapses.
    self.assertEqual(
        ast_utils.collapse_source("if (x >\n    0):  # c\n  "), "if (x > 0):"
    )

  def test_statement_snippets(self):
    source = (
        "def f(a: int,\n"  # 1
        "      b: int) -> bool:\n"  # 2
        "  # A comment.\n"  # 3
        "  if a > b:  # Why.\n"  # 4
        "    assert (\n"  # 5
        "        a > 0\n"  # 6
        "    ), 'msg'\n"  # 7
        "  elif b:\n"  # 8
        "    x = 1; y = 'é'; z = 2\n"  # 9
        "  return a == b\n"  # 10
    )
    snippets = ast_utils.StatementSnippets(source, ast.parse(source))
    self.assertEqual(
        snippets.snippet_at(1, 0), "def f(a: int, b: int) -> bool:"
    )
    self.assertEqual(
        snippets.snippet_at(2, 6), "def f(a: int, b: int) -> bool:"
    )
    self.assertEqual(snippets.snippet_at(4, 5), "if a > b:")
    self.assertEqual(snippets.snippet_at(6, 8), "assert (a > 0), 'msg'")
    self.assertEqual(snippets.snippet_at(8, 7), "elif b:")
    # Columns are UTF-8 byte offsets, as in `ast` `col_offset`.
    self.assertEqual(snippets.snippet_at(9, 12), "y = 'é'")
    self.assertEqual(snippets.snippet_at(9, 21), "z = 2")
    self.assertEqual(snippets.snippet_at(10, 9), "return a == b")
    self.assertIsNone(snippets.snippet_at(11, 0))

  def test_source_pos(self):
    p1 = ast_utils._SourcePos(1, 2)
    p2 = ast_utils._SourcePos(1, 5)
    p3 = ast_utils._SourcePos(2, 0)
    self.assertEqual(p1.line, 1)
    self.assertEqual(p1.col, 2)
    self.assertLess(p1, p2)
    self.assertLess(p2, p3)
    self.assertEqual(p1, ast_utils._SourcePos(1, 2))

  def test_get_ir_location(self):
    tree = ast.parse("x = 1\n")
    node = tree.body[0]
    loc = ast_utils.get_ir_location("foo.py", node)
    self.assertIsInstance(loc, ir.Location)
    self.assertIn("foo.py", str(loc))

  def test_get_constant_int_value(self):
    tree = ast.parse("123\n-456\nTrue\nFalse\n'hello'\nfoo\n")
    pos_int = cast(ast.Expr, tree.body[0]).value
    neg_int = cast(ast.Expr, tree.body[1]).value
    true_val = cast(ast.Expr, tree.body[2]).value
    false_val = cast(ast.Expr, tree.body[3]).value
    str_val = cast(ast.Expr, tree.body[4]).value
    name_val = cast(ast.Expr, tree.body[5]).value

    self.assertEqual(ast_utils.get_constant_int_value(pos_int), 123)
    self.assertEqual(ast_utils.get_constant_int_value(neg_int), -456)
    self.assertIsNone(ast_utils.get_constant_int_value(true_val))
    self.assertIsNone(ast_utils.get_constant_int_value(false_val))
    self.assertIsNone(ast_utils.get_constant_int_value(str_val))
    self.assertIsNone(ast_utils.get_constant_int_value(name_val))

  def test_get_constant_bool_value(self):
    tree = ast.parse("True\nFalse\n123\n'hello'\nfoo\n")
    true_node = cast(ast.Expr, tree.body[0]).value
    false_node = cast(ast.Expr, tree.body[1]).value
    int_node = cast(ast.Expr, tree.body[2]).value
    str_node = cast(ast.Expr, tree.body[3]).value
    name_node = cast(ast.Expr, tree.body[4]).value

    self.assertTrue(ast_utils.get_constant_bool_value(true_node))
    self.assertFalse(ast_utils.get_constant_bool_value(false_node))
    self.assertIsNone(ast_utils.get_constant_bool_value(int_node))
    self.assertIsNone(ast_utils.get_constant_bool_value(str_node))
    self.assertIsNone(ast_utils.get_constant_bool_value(name_node))

  def test_get_constant_str_value(self):
    tree = ast.parse("'hello'\n123\nTrue\nfoo\n")
    str_node = cast(ast.Expr, tree.body[0]).value
    int_node = cast(ast.Expr, tree.body[1]).value
    bool_node = cast(ast.Expr, tree.body[2]).value
    name_node = cast(ast.Expr, tree.body[3]).value

    self.assertEqual(ast_utils.get_constant_str_value(str_node), "hello")
    self.assertIsNone(ast_utils.get_constant_str_value(int_node))
    self.assertIsNone(ast_utils.get_constant_str_value(bool_node))
    self.assertIsNone(ast_utils.get_constant_str_value(name_node))

  def test_find_non_none_return(self):
    fn_none = cast(ast.FunctionDef, ast.parse("def f():\n  return\n").body[0])
    fn_explicit_none = cast(
        ast.FunctionDef, ast.parse("def f():\n  return None\n").body[0]
    )
    fn_val = cast(ast.FunctionDef, ast.parse("def f():\n  return 42\n").body[0])
    fn_nested = cast(
        ast.FunctionDef,
        ast.parse("def f():\n  def inner():\n    return 42\n  return\n").body[
            0
        ],
    )
    self.assertIsNone(ast_utils.find_non_none_return(fn_none.body))
    self.assertIsNone(ast_utils.find_non_none_return(fn_explicit_none.body))
    self.assertIsNotNone(ast_utils.find_non_none_return(fn_val.body))
    self.assertIsNone(ast_utils.find_non_none_return(fn_nested.body))

  def test_find_assigned_names(self):
    tree = ast.parse("""
x = 1
y: int = 2
x = 3
if cond:
  z = 4
  a, (b, c) = pair
else:
  d = 5
for i in items:
  e = i
  i = i + 1
for j in items:
  pass
j = 9
def ignored_helper():
  secret = 99
ok = all(comp_var > 0 for comp_var in items)
""")
    self.assertEqual(
        ast_utils.find_assigned_names(tree.body),
        ["x", "y", "z", "a", "b", "c", "d", "e", "j", "ok"],
    )

  def test_find_free_names(self):
    tree = ast.parse("""
def outer(self, a: int):
  local_x = 10
  def inner(y: int) -> int:
    z = y + local_x
    return z * self.block_size + a
""")
    outer_fn = cast(ast.FunctionDef, tree.body[0])
    inner_fn = cast(ast.FunctionDef, outer_fn.body[1])
    self.assertEqual(
        ast_utils.find_free_names(inner_fn),
        ["local_x", "self", "a"],
    )

  def test_clover_comment_index_token_error(self):
    """Verifies CloverCommentIndex surfaces TokenError with filename and line."""
    bad_source = '"""unclosed triple-quoted string\n'
    with self.assertRaises(ValueError) as cm:
      ast_utils.CloverCommentIndex(bad_source, filename="invalid_ops.clover")
    err_msg = str(cm.exception)
    self.assertIn("Tokenization error in invalid_ops.clover:", err_msg)

  def test_clover_compile_error_subclass_of_value_error(self):
    self.assertTrue(issubclass(ast_utils.CloverCompileError, ValueError))

  def test_format_compile_error_bare_location(self):
    source = "class Foo:\n  x = 1\n  def verify(self, a):\n    pass\n"
    err = ValueError(
        'verify() must only accept "self" parameter @ test.clover:3:2'
    )
    formatted = ast_utils.format_compile_error(err, source_text=source)
    expected = (
        'test.clover:3:3: error: verify() must only accept "self" parameter\n'
        "  def verify(self, a):\n"
        "  ^"
    )
    self.assertEqual(formatted, expected)

  def test_format_compile_error_mlir_location(self):
    source = "line1\nline2\nline3\nline4\n  x = 1\n"
    err = ValueError('Unsupported AST node: Assign @ loc("test.clover":5:2)')
    formatted = ast_utils.format_compile_error(err, source_text=source)
    expected = (
        "test.clover:5:3: error: Unsupported AST node: Assign\n  x = 1\n  ^"
    )
    self.assertEqual(formatted, expected)

  def test_format_compile_error_no_location(self):
    err = ValueError("General error without location")
    formatted = ast_utils.format_compile_error(
        err, default_filename="test.clover"
    )
    self.assertEqual(
        formatted, "test.clover:1:1: error: General error without location"
    )

  def test_format_compile_error_syntax_error(self):
    source = "def foo(\n  return 42\n"
    try:
      ast.parse(source, filename="syntax_test.clover")
    except SyntaxError as e:
      formatted = ast_utils.format_compile_error(
          e, source_text=source, default_filename="syntax_test.clover"
      )
      self.assertIn("syntax_test.clover:1:", formatted)
      self.assertIn("error:", formatted)
      self.assertIn("def foo(", formatted)
      self.assertIn("^", formatted)

  def test_format_compile_error_with_tabs(self):
    source = "\t\tassert False\n"
    err = ValueError('Assertion failed @ loc("tabs.clover":1:2)')
    formatted = ast_utils.format_compile_error(err, source_text=source)
    expected = (
        "tabs.clover:1:3: error: Assertion failed\n\t\tassert False\n\t\t^"
    )
    self.assertEqual(formatted, expected)

  def test_format_compile_error_syntax_error_unknown_filename_uses_default(
      self,
  ):
    source = "def foo(\n  return 42\n"
    with self.assertRaises(SyntaxError) as ctx:
      ast.parse(source)
    formatted = ast_utils.format_compile_error(
        ctx.exception, source_text=source, default_filename="my_ops.clover"
    )
    self.assertStartsWith(formatted, "my_ops.clover:1:")
    self.assertNotIn("<unknown>", formatted)

  def test_format_compile_error_imported_file_uses_loaded_sources_only(self):
    imported_content = "line1\n  bad_expr = unknown_var\n"
    imported = self.create_tempfile(content=imported_content).full_path
    root_source = "# root line 1\n# root line 2\n"
    err = ValueError(f'Symbol unknown_var not found @ loc("{imported}":2:13)')

    # Without source_files, arbitrary paths parsed from exception text are not
    # opened from disk.
    without_map = ast_utils.format_compile_error(
        err, source_text=root_source, default_filename="root.clover"
    )
    self.assertNotIn("bad_expr = unknown_var", without_map)
    self.assertNotIn("# root line 2", without_map)

    # With source_files populated for loaded imports, the snippet is shown
    # even when default_filename is omitted ('<unknown>').
    with_map = ast_utils.format_compile_error(
        err,
        source_text=root_source,
        source_files={imported: imported_content},
    )
    self.assertIn("bad_expr = unknown_var", with_map)
    self.assertNotIn("# root line 2", with_map)


if __name__ == "__main__":
  absltest.main()
