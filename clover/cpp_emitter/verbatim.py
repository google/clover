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

"""Validated helpers for constructing C++ snippets via `emitc.verbatim`.

All `emitc.verbatim` calls in `cpp_emitter` go through this module so that
`{}` placeholder counting, `{{` brace escaping, and C++ string-literal escaping
are enforced and unit-tested in one place.
"""

from collections.abc import Sequence
from mlir import ir
from mlir.dialects import emitc


def emit_braced_init_assign(
    dst_var: ir.Value,
    elements: Sequence[ir.Value | str],
) -> None:
  """Emits `<dst> = { <e0>, <e1>, ... };` for SSA values or literal strings.

  Args:
    dst_var: Destination variable `ir.Value` receiving the braced initializer.
    elements: Sequence of `ir.Value`s or literal C++ expression strings `{...}`
      to initialize with.
  """
  args = [dst_var]
  pieces = []
  for elem in elements:
    if isinstance(elem, str):
      pieces.append(elem)
    else:
      pieces.append('{}')
      args.append(elem)
  fmt = '{} = {{ ' + ', '.join(pieces) + ' };'
  emit_via_format_string(fmt, args)


def emit_deref_first(receiver_fmt: str, getter: str) -> str:
  """Returns `(*<receiver_fmt>.<getter>.begin())` with safe parenthesization.

  This helper returns a parenthesized C++ dereference snippet string intended
  for interpolation into a verbatim format string, in contrast to
  `emitc_utils.emit_deref_first` which emits an `emitc.ExpressionOp`.

  Args:
    receiver_fmt: Format string or placeholder representing the
      container/operation receiver (e.g. `'{}'`).
    getter: Name of the C++ member or accessor method returning the
      range/container (e.g. `'getODSOperands(0)'`).

  Returns:
    The formatted C++ dereference expression string.
  """
  return f'(*{receiver_fmt}.{getter}.begin())'


def emit_for_each_guard_return_error(
    elem_decl: str,
    range_fmt: str,
    range_args: Sequence[ir.Value],
    cond_fmt: str,
    cond_args: Sequence[ir.Value],
    op_val: ir.Value,
    message: str,
) -> None:
  """Emits `for (<elem_decl> : <range>) if (<cond>) return <op>.emitOpError("<msg>");`.

  Args:
    elem_decl: Loop variable declaration in C++ (e.g. `'auto val'`).
    range_fmt: Format string for the iterated range.
    range_args: IR values passed to `range_fmt`.
    cond_fmt: Condition format string evaluated per element.
    cond_args: IR values passed to `cond_fmt`.
    op_val: The MLIR operation `ir.Value` calling `emitOpError`.
    message: Error diagnostic string literal.
  """
  escaped_msg = escape_cpp_string(message, for_verbatim=True)
  fmt = (
      f'for ({elem_decl} : {range_fmt}) if ({cond_fmt}) return'
      f' {{}}.emitOpError({escaped_msg});'
  )
  emit_via_format_string(fmt, [*range_args, *cond_args, op_val])


def emit_guard_return_error(
    cond_fmt: str,
    cond_args: Sequence[ir.Value],
    op_val: ir.Value,
    message: str,
) -> None:
  """Emits `if (<cond>) return <op>.emitOpError("<escaped message>");`.

  Args:
    cond_fmt: Condition format string to test (or empty string for unconditional
      return).
    cond_args: IR values passed to `cond_fmt`.
    op_val: The MLIR operation `ir.Value` calling `emitOpError`.
    message: Error diagnostic string literal.
  """
  escaped_msg = escape_cpp_string(message, for_verbatim=True)
  if cond_fmt:
    fmt = f'if ({cond_fmt}) return {{}}.emitOpError({escaped_msg});'
  else:
    fmt = f'return {{}}.emitOpError({escaped_msg});'
  emit_via_format_string(fmt, [*cond_args, op_val])


def emit_guard_return_failure(
    cond_fmt: str,
    cond_args: Sequence[ir.Value],
    failure_call: str,
) -> None:
  """Emits `if (<cond>) return <failure_call>;` (e.g. `mlir::failure()`).

  Args:
    cond_fmt: Condition format string to test.
    cond_args: IR values passed to `cond_fmt`.
    failure_call: C++ expression to return upon failure (e.g.
      `'mlir::failure()'`).
  """
  fmt = f'if ({cond_fmt}) return {failure_call};'
  emit_via_format_string(fmt, cond_args)


def emit_guard_return_stream(
    cond_fmt: str,
    cond_args: Sequence[ir.Value],
    op_val: ir.Value,
    stream_fmt: str,
    stream_args: Sequence[ir.Value] = (),
) -> None:
  """Emits `if (<cond>) return <op>.emitOpError() << <stream>;`.

  Args:
    cond_fmt: Condition format string to test (or empty string for unconditional
      return).
    cond_args: IR values passed to `cond_fmt`.
    op_val: The MLIR operation `ir.Value` calling `emitOpError`.
    stream_fmt: Stream insertion format string appended to `emitOpError()` (e.g.
      `' << "expected " << {}'`).
    stream_args: IR values passed to `stream_fmt`.
  """
  if cond_fmt:
    fmt = f'if ({cond_fmt}) return {{}}.emitOpError(){stream_fmt};'
  else:
    fmt = f'return {{}}.emitOpError(){stream_fmt};'
  emit_via_format_string(fmt, [*cond_args, op_val, *stream_args])


def emit_optional_from_cond(
    dst_var: ir.Value,
    cond_fmt: str,
    cond_args: Sequence[ir.Value],
    inner_cpp_type: str,
    value_fmt: str,
    value_args: Sequence[ir.Value],
) -> None:
  """Emits `<dst> = <cond> ? std::optional<T>(<value>) : std::nullopt;`.

  Args:
    dst_var: Destination `ir.Value` holding the `std::optional<T>`.
    cond_fmt: Format string for the boolean condition.
    cond_args: IR values passed to `cond_fmt`.
    inner_cpp_type: C++ type `T` of the wrapped value (e.g. `'int64_t'`).
    value_fmt: Format string for the value expression when condition is true.
    value_args: IR values passed to `value_fmt`.
  """
  fmt = (
      f'{{}} = {cond_fmt} ? std::optional<{inner_cpp_type}>({value_fmt}) :'
      ' std::nullopt;'
  )
  emit_via_format_string(fmt, [dst_var, *cond_args, *value_args])


def emit_raw_line(text: str = '') -> None:
  """Emits a raw C++ line (comment, blank line, NOLINT) with no format args.

  Args:
    text: Raw C++ source line string to emit. Defaults to empty string for blank
      lines.
  """
  emitc.verbatim(text, [])


def emit_skip_assert_hook(op_name: str, site_idx: int) -> None:
  """Emits a one-line mutation-testing guard skipping `op_name:site_idx`.

  Guards a single assert site with `::clover::testing::ShouldSkipAssert(...)`
  from `testing/differential/mutation_hook.h`, returning `::mlir::success()`
  early when `CLOVER_SKIP_ASSERT` enables skipping that site.

  Args:
    op_name: Operation name (e.g. `'tfl.PadOp'`) passed as the hook op arg.
    site_idx: Zero-based assert site index within the verifier function.
  """
  op_lit = escape_cpp_string(op_name, for_verbatim=False)
  emit_raw_line(
      f'if (::clover::testing::ShouldSkipAssert({op_lit}, {site_idx}))'
      ' return ::mlir::success();'
  )


def emit_return_value(val: ir.Value) -> None:
  """Emits `return <val>;` inside an `emitc.if` region.

  Args:
    val: The `ir.Value` returned by the function or branch.
  """
  emit_via_format_string('return {};', [val])


def emit_ternary_assign(
    dst_var: ir.Value,
    cond_fmt: str,
    cond_args: Sequence[ir.Value],
    true_fmt: str,
    true_args: Sequence[ir.Value],
    false_fmt: str,
    false_args: Sequence[ir.Value] = (),
) -> None:
  """Emits `<dst> = <cond> ? <true_fmt> : <false_fmt>;`.

  Args:
    dst_var: Destination `ir.Value` receiving the ternary result.
    cond_fmt: Format string for the boolean condition.
    cond_args: IR values passed to `cond_fmt`.
    true_fmt: Format string for the true branch expression.
    true_args: IR values passed to `true_fmt`.
    false_fmt: Format string for the false branch expression.
    false_args: IR values passed to `false_fmt`. Defaults to empty tuple.
  """
  fmt = f'{{}} = {cond_fmt} ? {true_fmt} : {false_fmt};'
  emit_via_format_string(fmt, [dst_var, *cond_args, *true_args, *false_args])


def emit_via_format_string(fmt: str, args: Sequence[ir.Value] = ()) -> None:
  """Validates `fmt` against `args` and emits an `emitc.verbatim` op.

  Args:
    fmt: Format string with `{}` placeholders and `{{` escaped braces.
    args: Sequence of `ir.Value`s substituted into `{}` placeholders.
  """
  normalized = validate_format_string(fmt, len(args))
  emitc.verbatim(normalized, list(args))


def escape_cpp_string(s: str, for_verbatim: bool = True) -> str:
  """Escapes `s` as a double-quoted C++ string literal (`"..."`).

  C-escapes backslashes, double quotes, newlines, carriage returns, and tabs.
  When `for_verbatim` is True (the default), also escapes `{` -> `{{` for
  `verbatim.emit_via_format_string` / `emitc.verbatim`.

  Args:
    s: Raw string to escape.
    for_verbatim: Whether to double `{` into `{{` for `emitc.verbatim` format
      strings. Defaults to True.

  Returns:
    The C++ escaped string literal enclosed in double quotes.
  """
  res = []
  for ch in s:
    if ch == '\\':
      res.append('\\\\')
    elif ch == '"':
      res.append('\\"')
    elif ch == '\n':
      res.append('\\n')
    elif ch == '\r':
      res.append('\\r')
    elif ch == '\t':
      res.append('\\t')
    elif ch == '{' and for_verbatim:
      res.append('{{')
    else:
      res.append(ch)
  return '"' + ''.join(res) + '"'


def validate_format_string(fmt: str, num_args: int) -> str:
  """Validates `fmt` against `num_args` and returns the string for `emitc.verbatim`.

  Args:
    fmt: Format string with `{}` placeholders and `{{` escaped braces.
    num_args: Expected count of `{}` placeholders.

  Returns:
    The normalized format string for `emitc.verbatim`.

  Raises:
    ValueError: If `fmt` contains a single `{` not followed by `{` or `}`, or if
      the number of `{}` placeholders does not equal `num_args`.
  """
  i = 0
  n = len(fmt)
  count = 0
  while i < n:
    idx = fmt.find('{', i)
    if idx == -1:
      break
    if idx + 1 >= n:
      raise ValueError(
          f"Unescaped '{{' at end of verbatim format string: {fmt!r}"
      )
    next_ch = fmt[idx + 1]
    if next_ch == '{':
      i = idx + 2
      continue
    if next_ch == '}':
      count += 1
      i = idx + 2
      continue
    raise ValueError(
        "Unescaped '{' not followed by '{' or '}' in verbatim format string:"
        f' {fmt!r}'
    )
  if count != num_args:
    raise ValueError(
        f'Expected {num_args} placeholders in {fmt!r}, got {count}'
    )
  if num_args == 0:
    return fmt.replace('{{', '{')
  return fmt
