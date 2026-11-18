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

"""Control-flow lowering and local-variable declaration helpers."""

from typing import Any

from absl import logging
from clover import types as types_mod
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import namespaces
from mlir import ir
from mlir.dialects import emitc
from mlir.dialects import func


def declare_initialized_local_var(
    emitter: Any, clover_ir_type: ir.Type, init_value: ir.Value
) -> ir.Value:
  """Declares a local variable for `clover_ir_type` and assigns `init_value`.

  Use this whenever the initial value is an SSA value, which an
  `emitc.variable` initializer (an attribute) can't express. Declaring and
  assigning in one call means the variable can never be read before it holds
  a real value.

  Args:
    emitter: The `CppEmitter` instance.
    clover_ir_type: The Clover MLIR type of the value the variable holds.
    init_value: The EmitC value to assign immediately after declaration.

  Returns:
    The `!emitc.lvalue` result of the new `emitc.variable`.
  """
  var_val = declare_local_var(emitter, clover_ir_type)
  emitc.AssignOp(var_val, init_value)
  return var_val


def declare_local_var(emitter: Any, clover_ir_type: ir.Type) -> ir.Value:
  """Declares a local `emitc.variable` for a Clover IR type, with a default.

  This is the high-level helper: it maps `clover_ir_type` to its EmitC type
  and picks a readable initializer (`false` for `bool`, `0` for integers).
  All other types are value-initialized (`T v = {};`, see
  `emitc_utils.declare_emitc_var`), so no variable is ever indeterminate.
  The default is only a safety net: callers must still assign the variable
  before reading it.

  Args:
    emitter: The `CppEmitter` instance.
    clover_ir_type: The Clover MLIR type of the value the variable holds.

  Returns:
    The `!emitc.lvalue` result of the new `emitc.variable`.
  """
  emitc_type = namespaces.map_type(emitter, clover_ir_type)
  result_clover_t = emitter.get_clover_type(clover_ir_type)
  default_attr = None
  if isinstance(result_clover_t, types_mod.BoolType):
    default_attr = ir.BoolAttr.get(False)
  elif isinstance(result_clover_t, types_mod.IntegerType):
    default_attr = ir.IntegerAttr.get(emitc_type, 0)
  return emitc_utils.declare_emitc_var(emitc_type, default_attr)


def emit_for(emitter: Any, op: ir.Operation) -> ir.WalkResult:
  """Emits an `emitc.for` loop with local variables for loop-carried state."""
  logging.vlog(2, 'emit_for: %s', op)
  lb = emitter.get_emitc_value(op.operands[0])
  ub = emitter.get_emitc_value(op.operands[1])
  step = emitter.get_emitc_value(op.operands[2])
  body_block = op.regions[0].blocks[0]

  iter_vars = []
  for init_operand, inner_arg, result in zip(
      op.operands[3:], body_block.arguments[1:], op.results
  ):
    init_val = emitter.get_emitc_value(init_operand)
    var_val = declare_initialized_local_var(emitter, result.type, init_val)
    iter_vars.append(var_val)
    emitter.value_map[inner_arg] = var_val
    emitter.value_map[result] = var_val

  for_op = emitc.ForOp(lowerBound=lb, upperBound=ub, step=step)
  emitc_body = for_op.region.blocks.append(lb.type)
  emitter.value_map[body_block.arguments[0]] = emitc_body.arguments[0]
  with ir.InsertionPoint(emitc_body):
    emitter._last_source_snippet = None
    yielded_values = traverse_branch(emitter, body_block)
    emitter._last_source_snippet = None
    for var, val in zip(iter_vars, yielded_values):
      emitc.AssignOp(var, val)
    emitc.YieldOp()

  return ir.WalkResult.SKIP


def emit_if(emitter: Any, op: ir.Operation) -> ir.WalkResult:
  """Emits EmitC operations for a scf.if."""
  logging.vlog(2, 'emit_if: %s', op)
  cond = emitter.get_emitc_value(op.operands[0])

  # Handle results (declare variables).
  result_vars = []
  for result in op.results:
    var_val = declare_local_var(emitter, result.type)
    result_vars.append(var_val)
    emitter.value_map[result] = var_val

  if_op = emitc.IfOp(condition=cond)

  # Traverse the branches.
  then_block = if_op.thenRegion.blocks.append()
  with ir.InsertionPoint(then_block):
    emitter._last_source_snippet = None
    then_yielded = traverse_branch(emitter, op.regions[0].blocks[0])
    emitter._last_source_snippet = None
    for var, val in zip(result_vars, then_yielded):
      emitc.AssignOp(var, val)
    emitc.YieldOp()

  if len(op.regions[1].blocks) > 0:
    else_block = if_op.elseRegion.blocks.append()
    with ir.InsertionPoint(else_block):
      emitter._last_source_snippet = None
      else_yielded = traverse_branch(emitter, op.regions[1].blocks[0])
      emitter._last_source_snippet = None
      for var, val in zip(result_vars, else_yielded):
        emitc.AssignOp(var, val)
      emitc.YieldOp()

  return ir.WalkResult.SKIP


def emit_return(emitter: Any, op: ir.Operation) -> None:
  """Emits EmitC operations for a return operation."""
  logging.vlog(2, 'emit_return: %s', op)
  if emitter.is_verifier or (
      getattr(emitter, 'is_fallible_helper', False)
      and not getattr(emitter, 'returns_failure_or', False)
  ):
    res_type_str = namespaces.qualify_cpp_name(emitter, 'mlir::LogicalResult')
    logical_result_type = ir.Type.parse(f'!emitc.opaque<"{res_type_str}">')
    success_call_str = namespaces.qualify_cpp_name(emitter, 'mlir::success')
    success_call = emitc.CallOpaqueOp(
        result=[logical_result_type],
        callee=ir.StringAttr.get(success_call_str),
        arg_operands=[],
    )
    func.ReturnOp([success_call.results[0]])
  elif getattr(emitter, 'is_fallible_helper', False) and getattr(
      emitter, 'returns_failure_or', False
  ):
    val = emitter.get_emitc_value(op.operands[0])
    wrapped = emitc.CallOpaqueOp(
        result=[emitter.failure_or_return_type],
        callee=ir.StringAttr.get(emitter.failure_or_type_str),
        arg_operands=[val],
    ).result
    func.ReturnOp([wrapped])
  else:
    operands = []
    for operand in op.operands:
      if not isinstance(
          emitter.get_clover_type(operand.type), types_mod.NoneType
      ):
        operands.append(emitter.get_emitc_value(operand))
    func.ReturnOp(operands)


def emit_select(emitter: Any, op: ir.Operation) -> None:
  """Emits `cond ? a : b` for an `arith.select`.

  `clover-canonicalize` turns `scf.if` ops that only yield values (e.g.
  `x if c else y`, or conditional assignments in loops) into `arith.select`.

  Args:
    emitter: The `CppEmitter` instance.
    op: The `arith.select` op to visit.
  """
  logging.vlog(2, 'emit_select: %s', op)
  cond, true_val, false_val = (
      emitter.get_emitc_value(operand) for operand in op.operands
  )
  emitter.value_map[op.result] = emitter.get_value(
      emitc.ConditionalOp(
          namespaces.map_type(emitter, op.result.type),
          cond,
          true_val,
          false_val,
      )
  )


def traverse_branch(emitter: Any, block: ir.Block) -> list[ir.Value]:
  """Traverses a branch or loop body block and returns the yielded values."""
  logging.vlog(2, 'traverse_branch: %s', block)
  yielded_values = []
  for op in block.operations:
    raw_op = op.operation if hasattr(op, 'operation') else op
    if raw_op.name == 'scf.yield':
      yielded_values = [emitter.get_emitc_value(val) for val in raw_op.operands]
      break
    emitter.dispatch(raw_op)
  return yielded_values
