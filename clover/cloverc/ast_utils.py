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

"""Pure AST inspection and location helpers for CloverC."""

import ast
from collections.abc import Iterable, Iterator, Mapping, Sequence
import dataclasses
import difflib
import io
import os
import re
import tokenize

from mlir import ir


class ImplicitOdsAssert(ast.Assert):
  """A synthetic `assert` that CloverC derives from an ODS constraint.

  CloverC builds these for implicit ODS attribute confinements (e.g.
  `IntNonNegative`). They carry the source location of the declaring node but
  are not user-written, so `# clover: ...` divergence comments must not attach
  to them.
  """


@dataclasses.dataclass(frozen=True, order=True)
class _SourcePos:
  """A 1-based line and 0-based column position in source text."""

  line: int
  col: int


class CloverCompileError(ValueError):
  """Raised when cloverc encounters a compilation or translation error."""


class StatementSnippets:
  """Maps source positions to one-line snippets of their enclosing statements.

  Each statement's snippet is its whitespace-collapsed source text with comments
  removed. Compound statements (`if`, `for`, `def`, ...) contribute only their
  header (e.g. `if x > 0:`), so ops lowered from a branch condition are not
  described by the whole branch body.
  """

  def __init__(self, source: str, module: ast.Module):
    """Initializes the index.

    Args:
      source: The source text that `module` was parsed from.
      module: The parsed AST of `source`.
    """
    # Unlike `str.splitlines`, `bytes.splitlines` (like `ast`) only breaks
    # lines at `\n`, `\r\n`, and `\r`.
    self._lines = source.encode('utf-8').splitlines(True)
    self._module = module
    self._cache: dict[_SourcePos, str | None] = {}

  def snippet_at(self, line: int, col: int) -> str | None:
    """Returns the snippet of the innermost statement containing a position.

    Args:
      line: The 1-based source line.
      col: The 0-based UTF-8 byte column (as in `ast` `col_offset`).

    Returns:
      The innermost enclosing statement's snippet, or None if no statement
      contains the position.
    """
    pos = _SourcePos(line, col)
    if pos not in self._cache:
      innermost = None
      children = list(_child_statements(self._module))
      while True:
        containing = next((s for s in children if _contains(s, pos)), None)
        if containing is None:
          break
        innermost = containing
        children = list(_child_statements(containing))
      self._cache[pos] = (
          self._statement_snippet(innermost) if innermost is not None else None
      )
    return self._cache[pos]

  def _segment(self, start: _SourcePos, end: _SourcePos) -> str:
    """Returns the source text between two (line, byte column) positions."""
    if start.line == end.line:
      text = self._lines[start.line - 1][start.col : end.col]
    else:
      text = b''.join(
          [self._lines[start.line - 1][start.col :]]
          + self._lines[start.line : end.line - 1]
          + [self._lines[end.line - 1][: end.col]]
      )
    return text.decode('utf-8', errors='replace')

  def _statement_snippet(self, stmt: ast.stmt) -> str | None:
    """Returns the one-line snippet for `stmt` (its header if compound)."""
    if stmt.end_lineno is None or stmt.end_col_offset is None:
      return None
    end = _SourcePos(stmt.end_lineno, stmt.end_col_offset)
    first_child = next(_child_statements(stmt), None)
    if first_child is not None:
      end = _SourcePos(first_child.lineno, first_child.col_offset)
    text = collapse_source(
        self._segment(_SourcePos(stmt.lineno, stmt.col_offset), end)
    )
    return text or None


def _child_statements(node: ast.AST) -> Iterator[ast.stmt]:
  """Yields the statements directly nested in `node`, in source order."""
  for child in ast.iter_child_nodes(node):
    if isinstance(child, ast.stmt):
      yield child
    elif not isinstance(child, ast.expr):
      # E.g. `ast.ExceptHandler` and `ast.match_case` wrap statement bodies.
      yield from _child_statements(child)


def _contains(stmt: ast.stmt, pos: _SourcePos) -> bool:
  """Returns whether `stmt`'s source range contains the position."""
  if stmt.end_lineno is None or stmt.end_col_offset is None:
    return False
  return (
      _SourcePos(stmt.lineno, stmt.col_offset)
      <= pos
      < _SourcePos(stmt.end_lineno, stmt.end_col_offset)
  )


def collapse_source(text: str) -> str:
  """Collapses Python source text onto a single line.

  Removes comments, drops line breaks (and their indentation) just inside
  brackets, and collapses all other whitespace runs to single spaces.

  Args:
    text: The Python source text to collapse.

  Returns:
    The collapsed one-line text.
  """
  lines = text.splitlines(True)
  try:
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
  except (SyntaxError, tokenize.TokenError):
    tokens = []
  # Hide line breaks inside (triple-quoted) string literals spanning lines, so
  # that only line breaks in code are dropped next to brackets below.
  fstring_start = getattr(tokenize, 'FSTRING_START', None)
  fstring_end = getattr(tokenize, 'FSTRING_END', None)
  string_starts: list[_SourcePos] = []
  for tok in tokens:
    if tok.type == tokenize.STRING:
      start = _SourcePos(*tok.start)
      end = _SourcePos(*tok.end)
      string_starts.append(start)
      _hide_line_breaks(lines, start, end)
    elif tok.type == fstring_start:
      string_starts.append(_SourcePos(*tok.start))
    elif tok.type == fstring_end and string_starts:
      _hide_line_breaks(lines, string_starts.pop(), _SourcePos(*tok.end))
  for tok in reversed(tokens):
    if tok.type == tokenize.COMMENT:
      (row, start_col), (_, end_col) = tok.start, tok.end
      lines[row - 1] = lines[row - 1][:start_col] + lines[row - 1][end_col:]
  text = ''.join(lines)
  # String literals never contain (unhidden) line breaks, so this leaves spaces
  # next to brackets inside them (`'( x )'`) alone.
  text = re.sub(r'([(\[{])[ \t]*\r?\n\s*', r'\1', text)
  text = re.sub(r'\s*\r?\n\s*([)\]}])', r'\1', text)
  return ' '.join(text.replace(_HIDDEN_LINE_BREAK, '\n').split())


# Stands in for line breaks inside string literals while `collapse_source`
# drops line breaks next to brackets.
_HIDDEN_LINE_BREAK = '\0'


def _hide_line_breaks(
    lines: list[str], start: _SourcePos, end: _SourcePos
) -> None:
  """Replaces line breaks between two token positions with a placeholder.

  Args:
    lines: The source lines (with line endings), modified in place.
    start: The (1-based row, column) where the span starts.
    end: The (1-based row, column) where the span ends.
  """
  for row in range(start.line, end.line):
    line = lines[row - 1]
    stripped = line.rstrip('\r\n')
    lines[row - 1] = stripped + _HIDDEN_LINE_BREAK * (len(line) - len(stripped))


def find_assigned_names(stmts: Sequence[ast.stmt]) -> list[str]:
  """Returns variable names assigned within `stmts` in first-seen order.

  Walks `stmts` (including nested `if` and `for` statements and destructuring
  targets) and collects every identifier appearing in `ast.Store` context,
  while ignoring nested function/class definitions, comprehension targets, and
  nested `for` loop targets (unless also assigned outside the nested `for`).

  Args:
    stmts: The sequence of AST statements to inspect.

  Returns:
    A list of unique identifier strings in deterministic first-seen order.
  """
  assigned_names: list[str] = []
  seen: set[str] = set()

  def target_names(target: ast.AST) -> frozenset[str]:
    return frozenset(
        child.id
        for child in ast.walk(target)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
    )

  def walk(
      nodes: Sequence[ast.AST], shadowed: frozenset[str] = frozenset()
  ) -> None:
    for item in nodes:
      if isinstance(
          item,
          (
              ast.AsyncFunctionDef,
              ast.ClassDef,
              ast.DictComp,
              ast.FunctionDef,
              ast.GeneratorExp,
              ast.ListComp,
              ast.SetComp,
          ),
      ):
        continue
      if isinstance(item, ast.For):
        walk([item.iter], shadowed)
        inner_shadowed = shadowed | target_names(item.target)
        walk(item.body, inner_shadowed)
        walk(item.orelse, inner_shadowed)
        continue
      if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
        if item.id not in shadowed and item.id not in seen:
          seen.add(item.id)
          assigned_names.append(item.id)
      walk(list(ast.iter_child_nodes(item)), shadowed)

  walk(stmts)
  return assigned_names


def find_free_names(node: ast.FunctionDef) -> list[str]:
  """Returns free variable names referenced inside `node` in first-seen order.

  Collects identifiers loaded inside `node.body` (including free variables of
  any further-nested `FunctionDef`s) while excluding `node`'s own parameter
  names and any variable names assigned or defined locally inside `node.body`.

  Args:
    node: The `ast.FunctionDef` node to inspect.

  Returns:
    A list of unique identifier strings in deterministic first-seen order.
  """
  bound_names: set[str] = {arg.arg for arg in node.args.args}
  worklist: list[ast.AST] = list(node.body)
  while worklist:
    curr = worklist.pop(0)
    if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef)):
      bound_names.add(curr.name)
      continue
    if isinstance(curr, ast.Name) and isinstance(curr.ctx, ast.Store):
      bound_names.add(curr.id)
    worklist.extend(ast.iter_child_nodes(curr))

  free_names: list[str] = []
  seen_free: set[str] = set()

  def record(name: str):
    if name not in bound_names and name not in seen_free:
      seen_free.add(name)
      free_names.append(name)

  def walk(stmts: Sequence[ast.AST]):
    for item in stmts:
      if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if isinstance(item, ast.FunctionDef):
          for nested_free in find_free_names(item):
            record(nested_free)
        continue
      if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load):
        record(item.id)
      walk(list(ast.iter_child_nodes(item)))

  walk(node.body)
  return free_names


def find_non_none_return(body: Sequence[ast.stmt]) -> ast.Return | None:
  """Returns the first non-None Return in body, ignoring nested functions/loops."""
  worklist: list[ast.AST] = list(body)
  while worklist:
    node = worklist.pop(0)
    if isinstance(
        node,
        (
            ast.AsyncFor,
            ast.AsyncFunctionDef,
            ast.For,
            ast.FunctionDef,
            ast.While,
        ),
    ):
      continue
    if isinstance(node, ast.Return) and node.value is not None:
      if not (
          isinstance(node.value, ast.Constant) and node.value.value is None
      ):
        return node
    worklist.extend(ast.iter_child_nodes(node))
  return None


# Matches trailing source-location suffixes appended to `ValueError` messages
# across `cloverc`, which appear either as `mlir.ir.Location` strings
# (`@ loc("file.clover":12:4)`) or as `get_location_str` strings
# (`@ file.clover:12:4` or `file.clover:12`).
_LOC_AT_END_RE = re.compile(
    r"""
    (?:@\s+)?
    (?:
        loc\("(?P<mlir_file>[^"]+)":(?P<mlir_line>\d+):(?P<mlir_col>\d+)\)
      | (?P<file>[^\s:]+):(?P<line>\d+)(?::(?P<col>\d+))?
    )
    \s*$
    """,
    re.VERBOSE,
)


def _format_source_line_and_caret(
    source_line: str,
    col: int,
    is_one_based: bool = False,
) -> tuple[str, str]:
  """Returns `(clean_line, caret_line)` matching whitespace indentation."""
  clean_line = source_line.rstrip('\r\n')
  offset = col - 1 if is_one_based else col
  offset = max(0, min(offset, len(clean_line)))
  caret_prefix = ''.join(
      '\t' if c == '\t' else ' ' for c in clean_line[:offset]
  )
  return clean_line, f'{caret_prefix}^'


def format_close_matches(name: str, candidates: Iterable[str]) -> str:
  """Returns a `(did you mean ...?)` suffix for close matches, or `''`."""
  matches = difflib.get_close_matches(name, sorted(candidates), n=3, cutoff=0.6)
  if matches:
    return f' (did you mean {", ".join(repr(m) for m in matches)}?)'
  return ''


def format_compile_error(
    err: BaseException,
    source_text: str | None = None,
    default_filename: str = '<unknown>',
    source_files: Mapping[str, str] | None = None,
) -> str:
  """Formats a compilation exception into a standard compiler diagnostic.

  Produces clang/rustc-style diagnostics of the form:
    <file>:<line>:<col>: error: <message>
    <source line>
    <caret>

  Args:
    err: The exception to format (e.g. `SyntaxError`, `ValueError`, or
      `CloverCompileError`).
    source_text: Optional full source text to extract source line snippets.
    default_filename: Fallback filename if none can be parsed from `err`.
    source_files: Optional mapping of already-loaded source file paths to their
      contents, used to display snippets for imported files without opening
      arbitrary paths parsed from exception messages.

  Returns:
    The formatted multiline error string.
  """
  if isinstance(err, SyntaxError):
    filename = (
        err.filename
        if err.filename and err.filename != '<unknown>'
        else default_filename
    )
    lineno = err.lineno if err.lineno is not None else 1
    col = err.offset if err.offset is not None else 1
    raw_msg = err.msg or 'syntax error'
    header = f'{filename}:{lineno}:{col}: error: {raw_msg}'

    source_line = err.text
    if source_line is None and source_text is not None:
      lines = source_text.splitlines()
      if 1 <= lineno <= len(lines):
        source_line = lines[lineno - 1]

    if source_line is not None:
      clean_line, caret = _format_source_line_and_caret(
          source_line, col, is_one_based=True
      )
      return f'{header}\n{clean_line}\n{caret}'
    return header

  err_str = str(err)
  match = _LOC_AT_END_RE.search(err_str)
  if match:
    mlir_file = match.group('mlir_file')
    if mlir_file is not None:
      filename = mlir_file
      lineno = int(match.group('mlir_line'))
      col = int(match.group('mlir_col'))
      display_col = col + 1 if col >= 0 else 1
      caret_col = col
    else:
      filename = match.group('file') or default_filename
      lineno = int(match.group('line'))
      col_str = match.group('col')
      if col_str is not None:
        raw_col = int(col_str)
        display_col = raw_col + 1
        caret_col = raw_col
      else:
        display_col = 1
        caret_col = 0

    raw_msg = err_str[: match.start()].rstrip()
    if raw_msg.endswith('@'):
      raw_msg = raw_msg[:-1].rstrip()
    if not raw_msg:
      raw_msg = err_str
  else:
    filename = default_filename
    lineno = 1
    display_col = 1
    caret_col = 0
    raw_msg = err_str

  if raw_msg.lower().startswith('error: '):
    raw_msg = raw_msg[7:]

  header = f'{filename}:{lineno}:{display_col}: error: {raw_msg}'

  snippet_source: str | None = None
  if source_files is not None and filename in source_files:
    snippet_source = source_files[filename]
  elif (
      os.path.normpath(filename) == os.path.normpath(default_filename)
      or default_filename == '<unknown>'
  ):
    snippet_source = source_text

  if snippet_source is not None:
    lines = snippet_source.splitlines()
    if 1 <= lineno <= len(lines):
      clean_line, caret = _format_source_line_and_caret(
          lines[lineno - 1], caret_col, is_one_based=False
      )
      return f'{header}\n{clean_line}\n{caret}'

  return header


def get_constant_bool_value(node: ast.AST) -> bool | None:
  """Extracts a boolean value from an AST literal.

  Args:
    node: The AST node to inspect.

  Returns:
    The boolean value if node is a boolean literal, None otherwise.
  """
  if isinstance(node, ast.Constant) and isinstance(node.value, bool):
    return node.value
  return None


def get_constant_int_value(node: ast.AST) -> int | None:
  """Extracts an integer value from an AST literal or unary negative literal.

  Args:
    node: The AST node to inspect.

  Returns:
    The integer value if node is an integer literal, None otherwise.
  """
  if (
      isinstance(node, ast.Constant)
      and isinstance(node.value, int)
      and not isinstance(node.value, bool)
  ):
    return node.value
  if (
      isinstance(node, ast.UnaryOp)
      and isinstance(node.op, ast.USub)
      and isinstance(node.operand, ast.Constant)
      and isinstance(node.operand.value, int)
      and not isinstance(node.operand.value, bool)
  ):
    return -node.operand.value
  return None


def get_constant_str_value(node: ast.AST) -> str | None:
  """Extracts a string value from an AST literal.

  Args:
    node: The AST node to inspect.

  Returns:
    The string value if node is a string literal, None otherwise.
  """
  if isinstance(node, ast.Constant) and isinstance(node.value, str):
    return node.value
  return None


def get_ir_location(src_filename: str, node: ast.AST) -> ir.Location:
  """Returns an MLIR ir.Location for the given AST node.

  Args:
    src_filename: The source filename.
    node: The AST node to get location from.

  Returns:
    An MLIR ir.Location.
  """
  lineno = getattr(node, 'lineno', 1)
  col_offset = getattr(node, 'col_offset', 0)
  return ir.Location.file(src_filename, lineno, col_offset)


def get_location_str(src_filename: str, node: ast.AST) -> str:
  """Returns a formatted string location: filename:line:col.

  Args:
    src_filename: The source filename.
    node: The AST node to format.

  Returns:
    Formatted location string.
  """
  lineno = getattr(node, 'lineno', 1)
  col_offset = getattr(node, 'col_offset', 0)
  return f'{src_filename}:{lineno}:{col_offset}'


class CloverCommentIndex:
  """Indexes `# clover: <directive>` directives from source text comments."""

  _CLOVER_DIRECTIVE_RE = re.compile(r'#\s*clover:\s*(.+)$')

  def __init__(self, source_text: str, filename: str = '<unknown>'):
    self._directives_by_line: dict[int, str] = {}
    self._lines: list[str] = source_text.splitlines()
    try:
      tokens = tokenize.generate_tokens(io.StringIO(source_text).readline)
      for tok in tokens:
        if tok.type == tokenize.COMMENT:
          m = self._CLOVER_DIRECTIVE_RE.search(tok.string)
          if m:
            self._directives_by_line[tok.start[0]] = m.group(1).strip()
    except tokenize.TokenError as e:
      msg = e.args[0] if len(e.args) > 0 else str(e)
      line, col = (
          e.args[1]
          if len(e.args) > 1 and isinstance(e.args[1], tuple)
          else (1, 0)
      )
      raise ValueError(
          f'Tokenization error in {filename}:{line}:{col}: {msg}'
      ) from e

  def get_divergence(self, node: ast.Assert) -> str | None:
    """Returns the divergence directive associated with `node`, if any.

    Checks:
      1. Trailing comments on any line spanned by `node` (`lineno` through
         `end_lineno`).
      2. Walking backward through preceding comment lines immediately above
         `node`, skipping blank lines before the comment block.

    Args:
      node: The `assert` statement to look up.

    Returns:
      The directive text, or None if `node` has no `# clover:` directive.
    """
    start_line = getattr(node, 'lineno', None)
    if start_line is None:
      return None
    end_line = getattr(node, 'end_lineno', start_line) or start_line

    # 1. Trailing comment on any line of the assert statement.
    for line_num in range(start_line, end_line + 1):
      if line_num in self._directives_by_line:
        return self._directives_by_line[line_num]

    # 2. Walk backward for preceding comments.
    in_comment_block = False
    for line_idx in range(start_line - 2, -1, -1):
      line = self._lines[line_idx].strip()
      line_num = line_idx + 1
      if not line:
        if in_comment_block:
          break
        continue
      if line.startswith('#'):
        in_comment_block = True
        if line_num in self._directives_by_line:
          return self._directives_by_line[line_num]
      else:
        break
    return None
