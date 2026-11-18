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

"""Format and assertion lowering helpers for the C++ emitter."""

from collections.abc import Sequence
from typing import Any

from absl import logging
from clover import types as types_mod
from clover.cpp_emitter import control_flow
from clover.cpp_emitter import namespaces
from clover.cpp_emitter import verbatim
from mlir import ir
from mlir.dialects import emitc


def _emit_raw_string_ostream(
    dst_var: ir.Value,
    stream_suffix: str,
    stream_args: Sequence[ir.Value],
) -> None:
  """Emits `{ llvm::raw_string_ostream os(<dst>); os<stream_suffix>; }`.

  Args:
    dst_var: Destination string `ir.Value` receiving stream output.
    stream_suffix: Stream insertion expression appended to `os` (e.g. ` <<
      ...`).
    stream_args: IR values substituted into `stream_suffix`.
  """
  fmt = '{{ llvm::raw_string_ostream os({}); os' + stream_suffix + '; }'
  verbatim.emit_via_format_string(fmt, [dst_var, *stream_args])


def _emit_return_op_error_stream(
    op_val: ir.Value,
    stream_fmt: str,
    stream_args: Sequence[ir.Value],
) -> None:
  """Emits `return <op>.emitOpError()<stream_fmt>;` inside an `emitc.if`.

  Args:
    op_val: The MLIR operation `ir.Value` calling `emitOpError`.
    stream_fmt: Stream insertion format string appended to `emitOpError()`.
    stream_args: IR values substituted into `stream_fmt`.
  """
  fmt = f'return {{}}.emitOpError(){stream_fmt};'
  verbatim.emit_via_format_string(fmt, [op_val, *stream_args])


def build_format_stream(
    emitter: Any, format_op: ir.Operation
) -> tuple[str, list[ir.Value]]:
  """Builds the stream insertion chain for a clover.format op.

  Args:
    emitter: The `CppEmitter` instance.
    format_op: The `clover.format` operation.

  Returns:
    A tuple of (stream_suffix, stream_args) where stream_suffix is a format
    string like ' << "foo: " << {}' and stream_args are the EmitC Values.
  """
  pieces = [
      ir.StringAttr(a).value
      for a in ir.ArrayAttr(format_op.attributes['fmt_pieces'])
  ]
  if len(pieces) != len(format_op.operands) + 1:
    raise ValueError(
        'clover.format requires len(fmt_pieces) == len(args) + 1, got'
        f' {len(pieces)} pieces for {len(format_op.operands)} args'
    )
  stream_parts: list[str] = []
  stream_args: list[ir.Value] = []
  for i, arg in enumerate(format_op.operands):
    if pieces[i]:
      stream_parts.append(f' << {verbatim.escape_cpp_string(pieces[i])}')
    emitc_arg = emitter.get_emitc_value(arg)
    clover_t = emitter.get_clover_type(arg.type)
    if isinstance(clover_t, types_mod.IntegerType) and clover_t.width == 8:
      if clover_t.is_unsigned:
        stream_parts.append(' << static_cast<uint64_t>({})')
      else:
        stream_parts.append(' << static_cast<int64_t>({})')
    elif isinstance(clover_t, types_mod.BoolType):
      # Python's `str(bool)`.
      stream_parts.append(' << ({} ? "True" : "False")')
    elif isinstance(clover_t, types_mod.ListType):
      # Python's `str(list)` (`[5, 1]`), via `std::to_string` so 8-bit
      # elements print as numbers. `emitc.verbatim` escapes only `{`.
      stream_parts.append(
          ' << [&] {{ std::string s = "["; for (size_t i = 0; i <'
          ' {}.size(); ++i) {{ if (i != 0) s += ", "; s +='
          ' std::to_string({}[i]); } return s + "]"; }()'
      )
      # The lambda uses two `{}` placeholders (`{}.size()` and `{}[i]`), so
      # `emitc_arg` is appended twice (once here and once after the `if`).
      stream_args.append(emitc_arg)
    elif isinstance(
        clover_t,
        (
            types_mod.IntegerType,
            types_mod.StringType,
            types_mod.TypeMetaType,
        ),
    ):
      stream_parts.append(' << {}')
    else:
      raise ValueError(f'Unsupported type in clover.format: {clover_t}')
    stream_args.append(emitc_arg)
  if pieces[-1] or not stream_parts:
    stream_parts.append(f' << {verbatim.escape_cpp_string(pieces[-1])}')
  return ''.join(stream_parts), stream_args


def emit_assert(emitter: Any, op: ir.Operation) -> None:
  """Emits EmitC operations for an assert operation."""
  logging.vlog(2, 'emit_assert: %s', op)
  cond = emitter.get_emitc_value(op.operands[0])
  cond_val = emitter.get_value(cond)
  not_cond_op = emitc.LogicalNotOp(ir.IntegerType.get_signless(1), cond_val)

  sites_by_op = getattr(emitter, '_assertion_sites_by_op', None)
  site_idx = len(sites_by_op or {})
  if sites_by_op is not None:
    if op not in sites_by_op:
      sites_by_op[op] = site_idx
    else:
      site_idx = sites_by_op[op]

  op_name = ''
  if hasattr(emitter, 'func_name') and emitter.func_name:
    op_name = (
        emitter.func_name.removeprefix('verify_')
        if emitter.func_name.startswith('verify_')
        else emitter.func_name
    )

  msg_val = op.operands[1]
  msg_owner = msg_val.owner
  msg_op = (
      msg_owner.operation if isinstance(msg_owner, ir.OpView) else msg_owner
  )
  if (
      isinstance(msg_op, ir.Operation)
      and msg_op.name == 'clover.format'
      and only_used_as_assert_message(msg_op)
  ):
    stream_suffix, stream_args = build_format_stream(emitter, msg_op)
    if_op = emitc.IfOp(condition=not_cond_op.results[0])
    then_block = if_op.thenRegion.blocks.append()
    with ir.InsertionPoint(then_block):
      if getattr(emitter, 'emit_mutation_hooks', False) and getattr(
          emitter, 'is_verifier', False
      ):
        verbatim.emit_skip_assert_hook(op_name, site_idx)
      if not getattr(emitter, 'has_op_receiver', False):
        fail_str = namespaces.qualify_cpp_name(emitter, 'mlir::failure') + '()'
        verbatim.emit_via_format_string(f'return {fail_str};', [])
      elif getattr(emitter, 'returns_failure_or', False):
        fail_str = namespaces.qualify_cpp_name(emitter, 'mlir::failure') + '()'
        fmt = f'{{}}.emitOpError(){stream_suffix}; return {fail_str};'
        verbatim.emit_via_format_string(fmt, [emitter.fn_args[0], *stream_args])
      else:
        _emit_return_op_error_stream(
            emitter.fn_args[0], stream_suffix, stream_args
        )
      emitc.YieldOp()
    return

  msg = emitter.get_emitc_value(msg_val)
  if_op = emitc.IfOp(condition=not_cond_op.results[0])
  then_block = if_op.thenRegion.blocks.append()
  with ir.InsertionPoint(then_block):
    if getattr(emitter, 'emit_mutation_hooks', False) and getattr(
        emitter, 'is_verifier', False
    ):
      verbatim.emit_skip_assert_hook(op_name, site_idx)
    if not getattr(emitter, 'has_op_receiver', False):
      fail_str = namespaces.qualify_cpp_name(emitter, 'mlir::failure') + '()'
      verbatim.emit_via_format_string(f'return {fail_str};', [])
    elif getattr(emitter, 'returns_failure_or', False):
      fail_str = namespaces.qualify_cpp_name(emitter, 'mlir::failure') + '()'
      verbatim.emit_via_format_string(
          f'{{}}.emitOpError({{}}); return {fail_str};',
          [emitter.fn_args[0], msg],
      )
    else:
      res_type = namespaces.qualify_cpp_name(emitter, 'mlir::LogicalResult')
      call_op = emitc.MemberCallOpaqueOp(
          receiver=emitter.fn_args[0],
          callee=ir.StringAttr.get('emitOpError'),
          arg_operands=[msg],
          result=[ir.Type.parse(f'!emitc.opaque<"{res_type}">')],
      )
      verbatim.emit_return_value(call_op.results[0])
    emitc.YieldOp()


def emit_format(emitter: Any, op: ir.Operation) -> None:
  """Emits EmitC operations for a clover.format op."""
  logging.vlog(2, 'emit_format: %s', op)
  if only_used_as_assert_message(op):
    return  # `visit_assert` streams it directly into `emitOpError()`.

  stream_suffix, stream_args = build_format_stream(emitter, op)
  var_val = control_flow.declare_local_var(emitter, op.result.type)
  emitter.value_map[op.result] = var_val
  _emit_raw_string_ostream(var_val, stream_suffix, stream_args)


def only_used_as_assert_message(op: ir.Operation | ir.OpView) -> bool:
  """Returns whether `op`'s result is only used as `clover.assert_` messages.

  `CppEmitter.visit_assert` streams such `clover.format` ops directly into
  `emitOpError()`, so `CppEmitter.visit_format` emits nothing for them (and
  they need no `llvm::raw_string_ostream`).

  Args:
    op: The op to inspect (typically a `clover.format`).
  """
  op = op.operation if isinstance(op, ir.OpView) else op
  uses = list(op.result.uses)
  return bool(uses) and all(
      use.owner.name == 'clover.assert_' and use.operand_number == 1
      for use in uses
  )
