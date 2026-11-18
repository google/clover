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

"""Shared EmitC helpers for the C++ emitter.

These live in their own module so that both `cpp_emitter_lib` and `builtins`
can use them without a circular dependency.
"""

from mlir import ir
from mlir.dialects import emitc

# Value-initializes the variable (`T v = {};`): zero for scalars and default
# construction for class types.
_VALUE_INIT_ATTR = '#emitc.opaque<"{}">'


def declare_emitc_var(
    emitc_type: ir.Type, init_attr: ir.Attribute | None = None
) -> ir.Value:
  """Declares a local `emitc.variable` of type `!emitc.lvalue<emitc_type>`.

  This is the low-level helper: it takes an already-mapped EmitC type and an
  optional explicit initializer. Inside `CppEmitter`, prefer
  `control_flow.declare_local_var`, which takes a Clover IR type.

  Args:
    emitc_type: The EmitC value type, already mapped from Clover (e.g. via
      `CppEmitter.map_type`).
    init_attr: The initializer attribute. If None, the variable is
      value-initialized (`T v = {};`, via `#emitc.opaque<"{}">`): scalars such
      as `int64_t`, `bool`, and floats become zero, and class types such as
      `std::vector` and `std::optional` are default-constructed. This is a
      safety net against undefined behavior, not a correct value: callers must
      still assign the variable before reading it.

  Returns:
    The `!emitc.lvalue` result of the new `emitc.variable`.
  """
  if init_attr is None:
    init_attr = ir.Attribute.parse(_VALUE_INIT_ATTR)
  return emitc.VariableOp(
      result=ir.Type.parse(f'!emitc.lvalue<{emitc_type}>'),
      value=init_attr,
  ).result


def emit_deref_first(
    operand: ir.Value, ods_getter: str, result_type: ir.Type
) -> ir.Value:
  """Emits `*<operand>.<ods_getter>.begin()` as an inline `emitc.expression`.

  Replaces the inline `emitc.ExpressionOp` construction for reading scalar
  operands from untyped ODS ranges.

  Args:
    operand: The receiver op SSA value.
    ods_getter: The untyped ODS getter, e.g. `getODSOperands(0)`.
    result_type: The EmitC result type of the dereferenced element.

  Returns:
    The `emitc.expression` result SSA value.
  """
  expr_op = emitc.ExpressionOp(result_type, [operand])
  expr_block = expr_op.region.blocks.append(operand.type)
  with ir.InsertionPoint(expr_block):
    begin_op = emitc.MemberOp(
        result=ir.Type.parse('!emitc.opaque<"auto">'),
        member=f'{ods_getter}.begin()',
        operand=expr_block.arguments[0],
    )
    deref_op = emitc.CallOpaqueOp(
        result=[result_type],
        callee='*',
        arg_operands=[begin_op.result],
    )
    emitc.YieldOp(result=deref_op.result)
  return expr_op.result
