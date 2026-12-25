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

"""Shared MLIR and Clover IR utilities."""

from __future__ import annotations

from typing import Any

from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import scope as scope_mod
from mlir import ir


def as_value(x: ir.Value | ir.OpView) -> ir.Value:
  """Returns the underlying `ir.Value` for an `ir.Value` or `ir.OpView`."""
  return x.result if isinstance(x, ir.OpView) else x


def defining_op_name(val: Any) -> str | None:
  """Returns the operation name defining `val`, or None if not an Operation."""
  op = get_operation(val)
  return op.name if isinstance(op, ir.Operation) else None


def emit_constant(
    value: Any, value_type: types_mod.Type, loc: ir.Location
) -> ir.Value | ir.OpView:
  """Emits an IR constant or list operation for the given value and type.

  Args:
    value: The Python constant value (or sequence of values for a list).
    value_type: The Clover type of the value.
    loc: MLIR source location for the emitted operation.

  Returns:
    The emitted MLIR operation or value.
  """
  if isinstance(value_type, types_mod.ListType):
    elem_type = value_type.element_type
    elements = [emit_constant(v, elem_type, loc) for v in value]
    element_values = [as_value(elem) for elem in elements]
    return clover_ops.list(
        elements=element_values,
        result=value_type.to_mlir_type(),
        loc=loc,
    )
  elif isinstance(value_type, types_mod.IntegerType):
    attr = ir.IntegerAttr.get(value_type.to_mlir_type(), int(value))
    return clover_ops.literal(
        value=attr, result=value_type.to_mlir_type(), loc=loc
    )
  elif isinstance(value_type, types_mod.FloatType):
    attr = ir.FloatAttr.get(value_type.to_mlir_type(), float(value))
    return clover_ops.literal(
        value=attr, result=value_type.to_mlir_type(), loc=loc
    )
  elif isinstance(value_type, types_mod.BoolType):
    attr = ir.BoolAttr.get(bool(value))
    return clover_ops.literal(
        value=attr, result=value_type.to_mlir_type(), loc=loc
    )
  elif isinstance(value_type, types_mod.StringType):
    attr = ir.StringAttr.get(str(value))
    return clover_ops.literal(
        value=attr, result=value_type.to_mlir_type(), loc=loc
    )
  elif isinstance(value_type, (types_mod.NoneType, types_mod.OptionalType)):
    if value is not None:
      raise ValueError(f'Unsupported constant value for {value_type}: {value}')
    attr = ir.UnitAttr.get()
    return clover_ops.literal(
        value=attr, result=value_type.to_mlir_type(), loc=loc
    )
  else:
    raise ValueError(f'Unsupported constant type: {value_type}')


def emit_int_literal(
    value: int,
    loc: ir.Location,
    int_type: types_mod.IntegerType = types_mod.DEFAULT_INT_TYPE,
) -> ir.Value:
  """Emits an integer `clover.literal` SSA value (defaulting to `si64`).

  Args:
    value: The Python integer value to emit.
    loc: MLIR source location for the emitted operation.
    int_type: The Clover `IntegerType` of the literal (defaults to `si64`).

  Returns:
    The emitted `ir.Value` result of the `clover.literal` operation.
  """
  op = emit_constant(value, int_type, loc=loc)
  return as_value(op)


def _check_is_constant_attr(val: Any) -> bool:
  """Returns True if val has an is_constant attribute or property that is True."""
  if (
      getattr(val, 'constant_value', scope_mod.NOT_CONSTANT)
      is not scope_mod.NOT_CONSTANT
  ):
    return True
  if hasattr(val, 'is_constant'):
    is_const = val.is_constant
    if callable(is_const):
      is_const = is_const()
    if is_const:
      return True
  return False


def get_constant_value(val: Any) -> Any:
  """Extracts the Python constant value from a constant operation or value.

  Args:
    val: The value, OpView, Operation, or ResolvedNode.

  Returns:
    The extracted Python constant value, or None if val is not constant.
    Note: Both a constant expression evaluating to None and a non-constant
    expression return None. To distinguish whether val is actually a constant,
    use `is_constant(val)`.
  """
  constant_value = getattr(val, 'constant_value', scope_mod.NOT_CONSTANT)
  if constant_value is not scope_mod.NOT_CONSTANT:
    return constant_value

  op = get_operation(val)
  if not isinstance(op, ir.Operation):
    return None

  if op.name == 'clover.literal':
    attr = op.attributes.get('value')
    if isinstance(attr, ir.UnitAttr):
      return None
    if isinstance(attr, (ir.BoolAttr, ir.IntegerAttr)):
      if isinstance(attr, ir.BoolAttr) or str(attr.type) == 'i1':
        return bool(attr.value)
      return attr.value
    if isinstance(attr, ir.FloatAttr):
      return attr.value
    if isinstance(attr, ir.StringAttr):
      return attr.value
    if attr is not None and hasattr(attr, 'value'):
      return attr.value
    return None

  if op.name == 'clover.list':
    res = []
    for operand in op.operands:
      if not is_constant(operand):
        return None
      res.append(get_constant_value(operand))
    return res

  return None


def get_operation(
    val: Any,
) -> ir.Operation | ir.Block | None:
  """Returns the operation that owns or represents the given value, or None."""
  if val is None:
    return None
  if hasattr(val, 'value') and not isinstance(
      val, (ir.Value, ir.OpView, ir.Operation)
  ):
    # e.g., scope.ResolvedNode
    return get_operation(val.value)
  if isinstance(val, ir.Operation):
    return val
  if isinstance(val, ir.OpView):
    return val.operation
  if isinstance(val, ir.Value):
    owner = val.owner
    if isinstance(owner, ir.Block):
      return owner
    if isinstance(owner, ir.OpView):
      return owner.operation
    if isinstance(owner, ir.Operation):
      return owner
  return None


def infer_constant_type(value: Any) -> types_mod.Type | None:
  """Returns the default Clover scalar type for a Python constant value.

  Untyped Python integer and floating-point constants standardize on 64-bit
  signed integers (`DEFAULT_INT_TYPE`, `si64`) and 64-bit IEEE floats
  (`DEFAULT_FLOAT_TYPE`, `f64`). Narrower type requirements downstream are
  handled via constant coercion and integer widening.

  Args:
    value: The Python value (`bool`, `float`, `int`, `str`, or `None`).

  Returns:
    The corresponding concrete Clover `Type`, or `None` if `value` does not map
    to a scalar Clover constant type (e.g. a compile-time `tuple`, `list`, or
    `range`).
  """
  match value:
    case bool():
      return types_mod.BoolType()
    case float():
      return types_mod.DEFAULT_FLOAT_TYPE
    case int():
      return types_mod.DEFAULT_INT_TYPE
    case str():
      return types_mod.StringType()
    case None:
      return types_mod.NoneType()
    case _:
      return None


def is_constant(val: Any) -> bool:
  """Returns True if the value or operation represents a constant."""
  if _check_is_constant_attr(val):
    return True
  op = get_operation(val)
  if not isinstance(op, ir.Operation):
    return False
  if op.name == 'clover.literal':
    return True
  if op.name == 'clover.list':
    return all(is_constant(operand) for operand in op.operands)
  return False


# Mirrors `cpp_emitter/builtins.py:ISINSTANCE_TYPE_CLASSES` (minus `'str'`,
# which `emit_get_global_symbol` materializes, plus `'Any'` and `'type_meta'`).
_NON_MATERIALIZABLE_GLOBAL_SYMBOLS = frozenset({
    'Any',
    'complex',
    'float',
    'int',
    'quantized',
    'shaped',
    'tensor',
    'type_meta',
})


def is_non_materializable_type_meta(node: scope_mod.ResolvedNode) -> bool:
  """Returns True if `node` is an abstract or non-MLIR `TypeMetaType` global."""
  if not isinstance(node.type, types_mod.TypeMetaType):
    return False
  if node.value is None:
    return True
  op = get_operation(node.value)
  if not isinstance(op, ir.Operation) or op.name != 'clover.get_global_symbol':
    return False
  sym_name = ir.FlatSymbolRefAttr(op.attributes['name']).value
  if sym_name == 'str':
    return False
  if sym_name in _NON_MATERIALIZABLE_GLOBAL_SYMBOLS:
    return True
  try:
    mlir_type_str = str(types_mod.parse_clover_type(sym_name).to_mlir_type())
  except ValueError:
    return True
  return mlir_type_str.startswith('!clover.')
