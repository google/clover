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

"""Builtin functions for the C++ emitter."""

import dataclasses
from typing import Callable

from absl import logging
from clover import types as types_mod
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import verbatim
from mlir import ir
from mlir.dialects import emitc


@dataclasses.dataclass(frozen=True)
class EmitterContext:
  """Emitter state needed to lower builtins.

  This is just info from the CppEmitter, passed in to avoid a circular
  dependency (mirroring `SortGoblin` in the Z3 emitter).

  Attributes:
    map_type: Maps a Clover dialect type to its corresponding EmitC/C++ type.
    qualify_cpp_name: Qualifies or strips C++ type/function name relative to
      target namespace.
  """

  map_type: Callable[[ir.Type], ir.Type]
  qualify_cpp_name: Callable[[str], str] = lambda s: s


def _ap_int_fits_int64_expr(var_name: str, *, negated: bool = False) -> str:
  """Returns the C++ expression checking whether `var_name` fits in `int64_t`."""
  if negated:
    return (
        f'{var_name}.getBitWidth() == 0 || (is_unsigned ?'
        f' {var_name}.getActiveBits() > 63 : ({var_name}.getBitWidth() > 64 &&'
        f' {var_name}.getSignificantBits() > 64))'
    )
  return (
      f'{var_name}.getBitWidth() > 0 && (is_unsigned ?'
      f' {var_name}.getActiveBits() <= 63 : ({var_name}.getBitWidth() <= 64 ||'
      f' {var_name}.getSignificantBits() <= 64))'
  )


def _emit_constant_int_match(
    dst_var: ir.Value,
    operand: ir.Value,
    *,
    dense_attr_type: str,
    match_pattern_fn: str,
    m_constant_fn: str,
    ap_int_type: str,
) -> None:
  """Emits the `matchPattern` splat extraction block for `constant_int()`.

  In MLIR C++, a tensor `mlir::Value` operand is a compile-time constant iff
  `mlir::matchPattern(operand, mlir::m_Constant(&attr))` succeeds and populates
  an `mlir::DenseIntElementsAttr`. For scalar `constant_int()`, the constant
  attribute must be a non-empty uniform splat (`attr.isSplat()` and an
  overflow-checked `attr.getType().tryGetNumElements()` that is present and
  `> 0`, avoiding `getNumElements()` overflow inside `getSplatValue()`). When
  those hold and the `llvm::APInt` splat value is non-zero-bit
  (`getBitWidth() > 0`) and fits cleanly in signed `int64_t` (unsigned
  `getActiveBits() <= 63`, zero-extended via `getZExtValue()`; signed/signless
  `getBitWidth() <= 64 || getSignificantBits() <= 64`, sign-extended via
  `getSExtValue()`), this helper assigns it to the `std::optional<int64_t>`
  destination variable `dst_var` (which otherwise remains `std::nullopt`).

  Args:
    dst_var: Destination `ir.Value` holding the `std::optional<int64_t>`.
    operand: The operand `ir.Value` to inspect for a compile-time constant.
    dense_attr_type: Qualified C++ type for `DenseIntElementsAttr`.
    match_pattern_fn: Qualified C++ function name for `mlir::matchPattern`.
    m_constant_fn: Qualified C++ pattern matcher for `mlir::m_Constant`.
    ap_int_type: Qualified C++ type for `llvm::APInt`.
  """
  fits_expr = _ap_int_fits_int64_expr('splat')
  fmt = (
      f'{{{{\n  {dense_attr_type} attr;\n  if ({match_pattern_fn}'
      + '({}, '
      + f'{m_constant_fn}'
      + '(&attr)) && attr.isSplat()) {{\n'
      + '    const std::optional<int64_t> num_elements ='
      + ' attr.getType().tryGetNumElements();\n'
      + '    if (num_elements.has_value() && *num_elements > 0) {{\n'
      + f'      const {ap_int_type} splat ='
      + f' attr.getSplatValue<{ap_int_type}>();\n'
      + '      const bool is_unsigned ='
      + ' attr.getElementType().isUnsignedInteger();\n'
      + f'      if ({fits_expr}) {{{{\n'
      + '        {} = is_unsigned ?'
      + ' static_cast<int64_t>(splat.getZExtValue()) :'
      + ' splat.getSExtValue();\n'
      + '      }\n'
      + '    }\n'
      + '  }\n'
      + '}'
  )
  verbatim.emit_via_format_string(fmt, [operand, dst_var])


def _emit_constant_ints_match(
    dst_var: ir.Value,
    operand: ir.Value,
    *,
    dense_attr_type: str,
    match_pattern_fn: str,
    m_constant_fn: str,
    ap_int_type: str,
) -> None:
  """Emits the `matchPattern` vector extraction block for `constant_ints()`.

  In MLIR C++, a tensor `mlir::Value` operand is inspected for a compile-time
  constant integer tensor of any rank via
  `mlir::matchPattern(operand, mlir::m_Constant(&attr))`. Element count is
  checked overflow-safely via `attr.getType().tryGetNumElements()` and capped at
  `4096`. Each `llvm::APInt` element must have `getBitWidth() > 0` and fit
  cleanly in signed `int64_t` (unsigned `getActiveBits() <= 63`, zero-extended;
  signed/signless `getBitWidth() <= 64 || getSignificantBits() <= 64`,
  sign-extended); otherwise extraction bails out and leaves `dst_var` at
  `std::nullopt`.

  Args:
    dst_var: Destination `ir.Value` holding the
      `std::optional<std::vector<int64_t>>`.
    operand: The operand `ir.Value` to inspect for a constant integer tensor.
    dense_attr_type: Qualified C++ type for `DenseIntElementsAttr`.
    match_pattern_fn: Qualified C++ function name for `mlir::matchPattern`.
    m_constant_fn: Qualified C++ pattern matcher for `mlir::m_Constant`.
    ap_int_type: Qualified C++ type for `llvm::APInt`.
  """
  does_not_fit_expr = _ap_int_fits_int64_expr('value', negated=True)
  fmt = (
      f'{{{{\n  {dense_attr_type} attr;\n'
      + '  constexpr int64_t kMaxConstantIntsElements = 4096;\n'
      + f'  if ({match_pattern_fn}'
      + '({}, '
      + f'{m_constant_fn}'
      + '(&attr))) {{\n'
      + '    const std::optional<int64_t> num_elements ='
      + ' attr.getType().tryGetNumElements();\n'
      + '    if (num_elements.has_value() && *num_elements >= 0 &&'
      + ' *num_elements <= kMaxConstantIntsElements) {{\n'
      + '      std::vector<int64_t> values;\n'
      + '      values.reserve(static_cast<size_t>(*num_elements));\n'
      + '      const bool is_unsigned ='
      + ' attr.getElementType().isUnsignedInteger();\n'
      + '      bool fits_int64 = true;\n'
      + f'      for (const {ap_int_type}& value :'
      + f' attr.getValues<{ap_int_type}>()) {{{{\n'
      + f'        if ({does_not_fit_expr}) {{{{\n'
      + '          fits_int64 = false;\n'
      + '          break;\n'
      + '        }\n'
      + '        values.push_back(is_unsigned ?'
      + ' static_cast<int64_t>(value.getZExtValue()) :'
      + ' value.getSExtValue());\n'
      + '      }\n'
      + '      if (fits_int64) {{\n'
      + '        {} = std::move(values);\n'
      + '      }\n'
      + '    }\n'
      + '  }\n'
      + '}'
  )
  verbatim.emit_via_format_string(fmt, [operand, dst_var])


def _get_value(val) -> ir.Value:
  if isinstance(val, ir.Value):
    return val
  if hasattr(val, 'result'):
    return val.result
  if hasattr(val, 'results') and len(val.results) > 0:
    return val.results[0]
  if hasattr(val, 'operation') and len(val.operation.results) > 0:
    return val.operation.results[0]
  raise ValueError(f'Cannot get Value from {val} (type: {type(val)})')


def handle_constant_int(
    ctx: EmitterContext, op: ir.Operation, args: list[ir.Value]
) -> ir.Value:
  """Handles constant_int() builtin.

  Matches a non-empty splat `DenseIntElementsAttr` operand via `m_Constant` and
  extracts its `llvm::APInt` splat into `std::optional<int64_t>` (zero-extended
  when unsigned and `getActiveBits() <= 63`, sign-extended when signed/signless
  and `getBitWidth() <= 64 || getSignificantBits() <= 64`), staying
  `std::nullopt` on 0-element splats, `i0`/`si0`, or out-of-range values.

  Args:
    ctx: The emitter context.
    op: The `clover.call @constant_int` op.
    args: The EmitC values of the call's arguments (the tensor operand).

  Returns:
    The EmitC value of the `std::optional<int64_t>`.
  """
  operand = _get_value(args[0])
  dense_attr = ctx.qualify_cpp_name('mlir::DenseIntElementsAttr')
  match_pat = ctx.qualify_cpp_name('mlir::matchPattern')
  m_const = ctx.qualify_cpp_name('mlir::m_Constant')
  ap_int = ctx.qualify_cpp_name('llvm::APInt')
  var_val = emitc_utils.declare_emitc_var(ctx.map_type(op.result.type))
  _emit_constant_int_match(
      var_val,
      operand,
      dense_attr_type=dense_attr,
      match_pattern_fn=match_pat,
      m_constant_fn=m_const,
      ap_int_type=ap_int,
  )
  return var_val


def handle_constant_ints(
    ctx: EmitterContext, op: ir.Operation, args: list[ir.Value]
) -> ir.Value:
  """Handles constant_ints() builtin.

  Matches a constant `DenseIntElementsAttr` operand of any rank via `m_Constant`
  when `tryGetNumElements()` succeeds and is within `<= 4096` elements, then
  extracts its elements in row-major order into
  `std::optional<std::vector<int64_t>>`. Bails out to `std::nullopt` on
  overflowing shape products, element counts > 4096, 0-bit integer types,
  unsigned values >= 2^63 (`getActiveBits() > 63`), or signed/signless values
  outside `[INT64_MIN, INT64_MAX]`.

  Args:
    ctx: The emitter context.
    op: The `clover.call @constant_ints` op.
    args: The EmitC values of the call's arguments (the tensor operand).

  Returns:
    The EmitC value of the `std::optional<std::vector<int64_t>>`.
  """
  operand = _get_value(args[0])
  dense_attr = ctx.qualify_cpp_name('mlir::DenseIntElementsAttr')
  match_pat = ctx.qualify_cpp_name('mlir::matchPattern')
  m_const = ctx.qualify_cpp_name('mlir::m_Constant')
  ap_int = ctx.qualify_cpp_name('llvm::APInt')
  var_val = emitc_utils.declare_emitc_var(ctx.map_type(op.result.type))
  _emit_constant_ints_match(
      var_val,
      operand,
      dense_attr_type=dense_attr,
      match_pattern_fn=match_pat,
      m_constant_fn=m_const,
      ap_int_type=ap_int,
  )
  return var_val


def handle_fallback_isinstance(
    ctx: EmitterContext, op: ir.Operation, args: list[ir.Value]
) -> ir.Value:
  """Fallback for isinstance if it cannot be translated to llvm::isa."""
  del ctx  # Unused.
  call_op = emitc.CallOpaqueOp(
      result=[op.result.type],
      callee='isinstance',
      arg_operands=[_get_value(args[0]), _get_value(args[1])],
  )
  return call_op.results[0]


ISINSTANCE_TYPE_CLASSES = {
    'complex': 'mlir::ComplexType',
    'float': 'mlir::FloatType',
    'int': 'mlir::IntegerType',
    'quantized': 'mlir::quant::QuantizedType',
    'shaped': 'mlir::ShapedType',
    'str': 'mlir::clover::StringType',
    'tensor': 'mlir::TensorType',
}


def is_isinstance_target_use(use: ir.OpOperand) -> bool:
  """Returns whether `use` is the type argument of `clover.call @isinstance`."""
  return (
      use.owner.name == 'clover.call'
      and use.operand_number == 1
      and str(use.owner.attributes.get('callee', '')) == '@isinstance'
  )


def handle_isinstance(
    ctx: EmitterContext, op: ir.Operation, args: list[ir.Value]
) -> ir.Value:
  """Handles isinstance() builtin."""
  try:
    type_def_op = op.operands[1].owner
    if not type_def_op:
      return handle_fallback_isinstance(ctx, op, args)

    raw_op = (
        type_def_op.operation
        if hasattr(type_def_op, 'operation')
        else type_def_op
    )
    if raw_op.name != 'clover.get_global_symbol':
      return handle_fallback_isinstance(ctx, op, args)

    type_name_attr = raw_op.attributes['name']
    type_name = type_name_attr.value
    if isinstance(type_name, list):
      type_name = type_name[-1]

    cpp_type_class = ISINSTANCE_TYPE_CLASSES.get(type_name, None)

    arg_emitc_val = _get_value(args[0])
    arg_emitc_type_str = str(arg_emitc_val.type)
    type_name_cpp = ctx.qualify_cpp_name('mlir::Type')
    is_mlir_value = arg_emitc_type_str in (
        '!emitc.opaque<"mlir::Value">',
        '!emitc.opaque<"Value">',
    )
    is_mlir_type = arg_emitc_type_str in (
        '!emitc.opaque<"mlir::Type">',
        '!emitc.opaque<"Type">',
    )

    if is_mlir_value:
      type_val = emitc.MemberCallOpaqueOp(
          receiver=arg_emitc_val,
          callee=ir.StringAttr.get('getType'),
          arg_operands=[],
          result=[ir.Type.parse(f'!emitc.opaque<"{type_name_cpp}">')],
      )
      val_to_check = type_val.results[0]
    else:
      val_to_check = arg_emitc_val

    # `bool` maps to MLIR's signless `i1` (`def I1 : I<1>;`).
    if type_name == 'bool' and (is_mlir_value or is_mlir_type):
      if is_mlir_type:
        var_val = emitc_utils.declare_emitc_var(op.result.type)
        verbatim.emit_ternary_assign(
            var_val,
            '{}',
            [val_to_check],
            '{}.isSignlessInteger(1)',
            [val_to_check],
            'false',
        )
        return _get_value(emitc.LoadOp(op.result.type, var_val))
      member_op = emitc.MemberOp(
          result=op.result.type,
          member='isSignlessInteger(1)',
          operand=val_to_check,
      )
      return member_op.result

    if cpp_type_class and (is_mlir_value or is_mlir_type):
      qualified_class = ctx.qualify_cpp_name(cpp_type_class)
      isa_fn = 'llvm::isa_and_present' if is_mlir_type else 'llvm::isa'
      call_op = emitc.CallOpaqueOp(
          result=[op.result.type],
          callee=f'{isa_fn}<{qualified_class}>',
          arg_operands=[val_to_check],
      )
      return call_op.results[0]

    try:
      parsed_type = types_mod.parse_clover_type(type_name)
    except ValueError:
      parsed_type = None

    if parsed_type is not None and (is_mlir_value or is_mlir_type):
      target_val = _get_value(args[1])
      cmp_op = emitc.CmpOp(
          result=op.result.type,
          predicate=ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 0),
          lhs=val_to_check,
          rhs=target_val,
      )
      return _get_value(cmp_op)

    return handle_fallback_isinstance(ctx, op, args)
  except Exception as e:  # pylint: disable=broad-except
    logging.warning(
        'Error in handle_isinstance: %s. Falling back to regular call.', e
    )
    return handle_fallback_isinstance(ctx, op, args)


def handle_len(
    ctx: EmitterContext, op: ir.Operation, args: list[ir.Value]
) -> ir.Value:
  """Handles len() builtin."""
  # HACK - just deal for now.
  arg_emitc_val = _get_value(args[0])
  arg_type_str = str(arg_emitc_val.type)

  if arg_type_str in (
      '!emitc.opaque<"mlir::Value">',
      '!emitc.opaque<"Value">',
  ):
    type_name = ctx.qualify_cpp_name('mlir::Type')
    type_type = ir.Type.parse(f'!emitc.opaque<"{type_name}">')
    get_type_op = emitc.MemberCallOpaqueOp(
        result=[type_type],
        receiver=arg_emitc_val,
        callee=ir.StringAttr.get('getType'),
        arg_operands=[],
    )

    shaped_name = ctx.qualify_cpp_name('mlir::ShapedType')
    shaped_type_type = ir.Type.parse(f'!emitc.opaque<"{shaped_name}">')
    cast_op = emitc.CallOpaqueOp(
        result=[shaped_type_type],
        callee=f'llvm::cast<{shaped_name}>',
        arg_operands=[get_type_op.results[0]],
    )

    rank_op = emitc.MemberCallOpaqueOp(
        result=[op.result.type],
        receiver=cast_op.results[0],
        callee=ir.StringAttr.get('getRank'),
        arg_operands=[],
    )
    return rank_op.results[0]

  size_type = ir.Type.parse('!emitc.opaque<"size_t">')
  call_op = emitc.MemberCallOpaqueOp(
      result=[size_type],
      receiver=arg_emitc_val,
      callee=ir.StringAttr.get('size'),
      arg_operands=[],
  )
  cast_op = emitc.CallOpaqueOp(
      result=[op.result.type],
      callee='static_cast<int64_t>',
      arg_operands=[call_op.results[0]],
  )
  return cast_op.results[0]


def _constant_int_operand(op: ir.Operation, index: int, arg_name: str) -> int:
  """Returns the constant integer value of `op`'s `index`th operand.

  Args:
    op: The operation to query.
    index: Index of the operand to read.
    arg_name: Name of the argument, used in the diagnostic.

  Raises:
    ValueError: If the operand is not a `clover.literal` integer.
  """
  owner = op.operands[index].owner
  raw_op = owner.operation if hasattr(owner, 'operation') else owner
  if raw_op is not None and getattr(raw_op, 'name', None) == 'clover.literal':
    value_attr = raw_op.attributes['value']
    if isinstance(value_attr, ir.IntegerAttr):
      return value_attr.value
  raise ValueError(
      f'range() argument {arg_name!r} must be a compile-time constant integer,'
      f' got {op.operands[index]}. EmitC cannot materialize a runtime-length'
      ' sequence (the Z3 backend has the same restriction).'
  )


def handle_range(
    ctx: EmitterContext, op: ir.Operation, args: list[ir.Value]
) -> ir.Value:
  """Handles range() builtin.

  `range(n)` is unrolled into a concrete `std::vector` initializer list, the
  same way `clover.list` is emitted. This mirrors the Z3 backend, which also
  only accepts a concrete range (`z3_emitter/builtins.py:handle_range`), so the
  two backends agree on exactly which programs are representable.

  Args:
    ctx: Emitter state needed to map Clover types to EmitC types.
    op: The builtin call operation.
    args: The already-lowered EmitC arguments. Unused: we read the constant
      directly off the Clover operand rather than the lowered value.

  Returns:
    The EmitC value holding the materialized sequence.
  """
  del args  # The bound must be read from the Clover operand, not the lowering.

  if len(op.operands) != 1:
    raise ValueError(
        f'range() takes exactly one argument, got {len(op.operands)}'
    )
  stop = _constant_int_operand(op, 0, 'stop')

  cpp_type = ctx.map_type(op.result.type)
  var_val = emitc_utils.declare_emitc_var(cpp_type)
  verbatim.emit_braced_init_assign(var_val, [str(i) for i in range(stop)])
  return var_val


def _bare_callee_name(name: str) -> str:
  """Strips `@`, `::`, and `.` qualification prefixes from a callee symbol."""
  return name.lstrip('@').rsplit('::', 1)[-1].rsplit('.', 1)[-1]


# TODO: Temporary workaround until Clover supports `__str__` /
# `__repr__` and structured type/shape formatting; delete `shape_str` and
# `tensor_type_str` as soon as that support lands.
def handle_shape_str(
    ctx: EmitterContext, op: ir.Operation, args: list[ir.Value]
) -> ir.Value:
  """Handles shape_str() builtin."""
  shape_val = _get_value(args[0])
  cpp_type = ctx.map_type(op.result.type)
  res_var = emitc_utils.declare_emitc_var(cpp_type)
  fmt = (
      '{{\n  llvm::raw_string_ostream os({});\n'
      '  for (size_t i = 0; i < {}.size(); ++i) {{\n'
      '    if (i > 0) os << "x";\n'
      '    if ({}[i] < 0) os << "?";\n'
      '    else os << {}[i];\n'
      '  }\n'
      '}'
  )
  verbatim.emit_via_format_string(
      fmt, [res_var, shape_val, shape_val, shape_val]
  )
  return res_var


# TODO: Temporary workaround until Clover supports `__str__` /
# `__repr__` and structured type/shape formatting; delete `shape_str` and
# `tensor_type_str` as soon as that support lands.
def handle_tensor_type_str(
    ctx: EmitterContext, op: ir.Operation, args: list[ir.Value]
) -> ir.Value:
  """Handles tensor_type_str() builtin."""
  shape_val = _get_value(args[0])
  elem_type_val = _get_value(args[1])
  cpp_type = ctx.map_type(op.result.type)
  res_var = emitc_utils.declare_emitc_var(cpp_type)
  fmt = (
      '{{\n  llvm::raw_string_ostream os({});\n'
      '  os << "tensor<";\n'
      '  for (int64_t d : {}) {{\n'
      '    if (d < 0) os << "?";\n'
      '    else os << d;\n'
      '    os << "x";\n'
      '  }\n'
      '  os << {} << ">";\n'
      '}'
  )
  verbatim.emit_via_format_string(fmt, [res_var, shape_val, elem_type_val])
  return res_var


# TODO: Would a top-level builtins.py be useful (mirroring what we
# did for types.py)?
BUILTINS = {
    'constant_int': handle_constant_int,
    'constant_ints': handle_constant_ints,
    'isinstance': handle_isinstance,
    'len': handle_len,
    'range': handle_range,
    # TODO: Delete `shape_str` and `tensor_type_str` once
    # `__str__` / `__repr__` and structured type/shape formatting are supported.
    'shape_str': handle_shape_str,
    'tensor_type_str': handle_tensor_type_str,
}


def emit_builtin_call(
    ctx: EmitterContext, name: str, op: ir.Operation, args: list[ir.Value]
) -> ir.Value:
  """Emits the C++ code for the given builtin call."""
  if name in BUILTINS:
    return BUILTINS[name](ctx, op, args)
  raise ValueError(f'Unknown builtin: {name}')


def is_builtin(name: str) -> bool:
  """Returns true if the given name is a builtin."""
  return name in BUILTINS


def is_constant_matcher_builtin(name: str) -> bool:
  """Returns true if `name` is a builtin requiring `mlir/IR/Matchers.h`."""
  return _bare_callee_name(name) in ('constant_int', 'constant_ints')


def is_raw_ostream_builtin(name: str) -> bool:
  """Returns true if `name` is a builtin requiring `llvm/Support/raw_ostream.h`."""
  # TODO: Remove when `shape_str` and `tensor_type_str` are deleted.
  return _bare_callee_name(name) in ('shape_str', 'tensor_type_str')
