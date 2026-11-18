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

"""Sequence and list lowering helpers for the C++ emitter."""

from collections.abc import Sequence
from typing import Any

from absl import logging
from clover.cpp_emitter import control_flow
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import namespaces
from clover.cpp_emitter import verbatim
from mlir import ir
from mlir.dialects import emitc


def _emit_assert_stmt(
    cond_fmt: str,
    cond_args: Sequence[ir.Value],
    message: str,
) -> None:
  """Emits `assert(<cond> && "<escaped message>");`.

  Args:
    cond_fmt: Format string for the asserted condition.
    cond_args: IR values passed to `cond_fmt`.
    message: Assertion failure message string.
  """
  escaped_msg = verbatim.escape_cpp_string(message, for_verbatim=True)
  fmt = f'assert({cond_fmt} && {escaped_msg});'
  verbatim.emit_via_format_string(fmt, cond_args)


def _emit_slice_assign(
    dst_var: ir.Value,
    sequence: ir.Value,
    start: ir.Value,
    stop: ir.Value,
    cpp_res_type: str,
) -> None:
  """Emits the scoped clamp-and-slice block for `clover.slice`.

  Args:
    dst_var: Destination `ir.Value` receiving the sliced sub-sequence.
    sequence: Source container `ir.Value` to slice.
    start: Raw start index `ir.Value`.
    stop: Raw stop index `ir.Value`.
    cpp_res_type: C++ container type of the result (e.g. `std::vector<...>`).
  """
  verbatim.emit_raw_line('{')
  verbatim.emit_via_format_string(
      'const int64_t n = static_cast<int64_t>({}.size());', [sequence]
  )
  verbatim.emit_via_format_string(
      'const int64_t s_raw = {}, e_raw = {};', [start, stop]
  )
  verbatim.emit_via_format_string(
      'const int64_t s = std::clamp(s_raw < 0 ? s_raw + n : s_raw,'
      ' int64_t{{0}, n);'
  )
  verbatim.emit_raw_line(
      'const int64_t e = std::clamp(e_raw < 0 ? e_raw + n : e_raw, s, n);'
  )
  verbatim.emit_via_format_string(
      f'{{}} = {cpp_res_type}({{}}.begin() + s, {{}}.begin() + e);',
      [dst_var, sequence, sequence],
  )
  verbatim.emit_raw_line('}')


def _emit_vector_concat(
    dst_var: ir.Value,
    lhs_val: ir.Value,
    rhs_val: ir.Value,
) -> None:
  """Emits `<dst> = <lhs>; <dst>.insert(<dst>.end(), <rhs>.begin(), <rhs>.end());`.

  Args:
    dst_var: Destination `ir.Value` receiving the concatenated vector.
    lhs_val: Left-hand operand `ir.Value`.
    rhs_val: Right-hand operand `ir.Value`.
  """
  fmt = '{} = {}; {}.insert({}.end(), {}.begin(), {}.end());'
  verbatim.emit_via_format_string(
      fmt, [dst_var, lhs_val, dst_var, dst_var, rhs_val, rhs_val]
  )


def emit_contains(emitter: Any, op: ir.Operation) -> None:
  """Emits an `llvm::is_contained(sequence, element)` call for `clover.contains`."""
  logging.vlog(2, 'emit_contains: %s', op)
  sequence = emitter.get_emitc_value(op.operands[0])
  element = emitter.get_emitc_value(op.operands[1])
  emitter.value_map[op.result] = emitter.get_value(
      emitc.CallOpaqueOp(
          result=[namespaces.map_type(emitter, op.result.type)],
          callee='llvm::is_contained',
          arg_operands=[sequence, element],
      )
  )


def emit_get_element(emitter: Any, op: ir.Operation) -> None:
  """Emits EmitC operations for a list element access.

  `operator[]` is the one accessor both of the C++ types a Clover list can
  become support -- `std::vector` for a real list, and the `llvm::ArrayRef` a
  shaped type's `getShape()` actually returns -- so `.at()` is not an option.
  Bounds are enforced prior to indexing, and `emitc.load` loads the
  `emitc.subscript` lvalue once so multiple uses of `op.result` share the
  loaded value.

  Args:
    emitter: The `CppEmitter` instance.
    op: The `clover.get_element` op to visit.
  """
  logging.vlog(2, 'emit_get_element: %s', op)
  sequence = emitter.get_emitc_value(op.operands[0])
  index = emitter.get_emitc_value(op.operands[1])
  if emitter.is_verifier or getattr(emitter, 'is_fallible_helper', False):
    if emitter.has_op_receiver:
      if getattr(emitter, 'returns_failure_or', False):
        escaped_msg = verbatim.escape_cpp_string(
            'List index out of range', for_verbatim=True
        )
        fail_str = namespaces.qualify_cpp_name(emitter, 'mlir::failure') + '()'
        fmt = (
            'if ({} < 0 || static_cast<size_t>({}) >= {}.size()) {{'
            f' {{}}.emitOpError({escaped_msg}); return {fail_str}; }}'
        )
        verbatim.emit_via_format_string(
            fmt, [index, index, sequence, emitter.fn_args[0]]
        )
      else:
        verbatim.emit_guard_return_error(
            '{} < 0 || static_cast<size_t>({}) >= {}.size()',
            [index, index, sequence],
            emitter.fn_args[0],
            'List index out of range',
        )
    else:
      fail_str = namespaces.qualify_cpp_name(emitter, 'mlir::failure') + '()'
      verbatim.emit_guard_return_failure(
          '{} < 0 || static_cast<size_t>({}) >= {}.size()',
          [index, index, sequence],
          fail_str,
      )
  else:
    _emit_assert_stmt(
        '{} >= 0 && static_cast<size_t>({}) < {}.size()',
        [index, index, sequence],
        'List index out of range',
    )
  element_type = namespaces.map_type(emitter, op.result.type)
  subscript = emitc.SubscriptOp(
      result=ir.Type.parse(f'!emitc.lvalue<{element_type}>'),
      value=sequence,
      indices=[index],
  )
  emitter.value_map[op.result] = emitc.LoadOp(
      element_type, emitter.get_value(subscript)
  ).result


def emit_list(emitter: Any, op: ir.Operation) -> None:
  """Emits EmitC operations for a list."""
  logging.vlog(2, 'emit_list: %s', op)

  var_val = control_flow.declare_local_var(emitter, op.result.type)
  emitter.value_map[op.result] = var_val

  emitc_operands = [emitter.get_emitc_value(e) for e in op.operands]
  verbatim.emit_braced_init_assign(var_val, emitc_operands)


def emit_slice(emitter: Any, op: ir.Operation) -> None:
  """Emits EmitC operations for a list slice (`clover.slice`).

  Normalizes negative `start`/`stop` indices by adding `sequence.size()` and
  clamps both endpoints to `[0, sequence.size()]` (with `stop >= start`) to
  match Python slice semantics (`sequence[start:stop]`).

  Args:
    emitter: The `CppEmitter` instance.
    op: The `clover.slice` op to visit.
  """
  logging.vlog(2, 'emit_slice: %s', op)
  sequence = emitter.get_emitc_value(op.operands[0])
  start = emitter.get_emitc_value(op.operands[1])
  stop = emitter.get_emitc_value(op.operands[2])
  result_type = namespaces.map_type(emitter, op.result.type)
  cpp_res_type = namespaces.get_cpp_type_name(emitter, result_type)
  var_val = emitc_utils.declare_emitc_var(result_type)
  _emit_slice_assign(var_val, sequence, start, stop, cpp_res_type=cpp_res_type)
  emitter.value_map[op.result] = emitter.get_value(
      emitc.LoadOp(result_type, var_val)
  )


def emit_vector_concat(
    emitter: Any, op: ir.Operation, lhs: ir.Value, rhs: ir.Value
) -> None:
  """Emits list concatenation for binary ADD on list types."""
  result_type = namespaces.map_type(emitter, op.result.type)
  var_val = emitc_utils.declare_emitc_var(result_type)
  _emit_vector_concat(var_val, lhs, rhs)
  emitter.value_map[op.result] = emitter.get_value(
      emitc.LoadOp(result_type, var_val)
  )
