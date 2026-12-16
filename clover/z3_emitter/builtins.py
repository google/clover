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

"""Builtin functions implementation for Z3 emitter."""

from collections.abc import Callable
import dataclasses
from typing import Any, cast

from absl import logging
from clover import types as types_mod
from clover.z3_emitter import utils as z3_utils
from mlir import ir
import z3


@dataclasses.dataclass(frozen=True)
class SortGoblin:
  """Holds info about existing sorts needed for builtin evaluation.

  This is just info from the Z3InputGenerator, passed in to avoid a circular
  dependency.
  """

  clover_to_z3_sort: dict[types_mod.Type, Any]
  opaque_runtime_sort: Any
  type_meta_sort: Any
  get_or_create_constant_int: (
      Callable[[ir.Value | z3.ExprRef], z3.ExprRef] | None
  ) = None
  get_or_create_constant_ints: (
      Callable[[ir.Value | z3.ExprRef], z3.ExprRef] | None
  ) = None


def handle_constant_int(
    goblin: SortGoblin, op: ir.Operation | None, args: list[z3.ExprRef]
) -> z3.ExprRef:
  """Handles constant_int() builtin."""
  logging.vlog(3, 'handle_constant_int: %s, %s', op, args)
  if goblin.get_or_create_constant_int is None:
    raise ValueError('constant_int is not supported in this context')
  operand = op.operands[0] if op is not None and op.operands else args[0]
  return goblin.get_or_create_constant_int(operand)


def handle_constant_ints(
    goblin: SortGoblin, op: ir.Operation | None, args: list[z3.ExprRef]
) -> z3.ExprRef:
  """Handles constant_ints() builtin."""
  logging.vlog(3, 'handle_constant_ints: %s, %s', op, args)
  if goblin.get_or_create_constant_ints is None:
    raise ValueError('constant_ints is not supported in this context')
  operand = op.operands[0] if op is not None and op.operands else args[0]
  return goblin.get_or_create_constant_ints(operand)


def _find_registered_sort(goblin: SortGoblin, target_sort: Any) -> Any | None:
  """Returns the registered Z3 sort matching `target_sort` with Clover metadata.

  Z3's `expr.sort()` returns a fresh wrapper object lacking Python attributes
  (`type_id`, `clover_type`, `is_fn`, `subtag_accessor`) attached during sort
  registration; this recovers the cached sort object from `goblin`.

  Args:
    goblin: The `SortGoblin` holding registered Clover-to-Z3 sort mappings.
    target_sort: A Z3 sort (registered or freshly returned by `expr.sort()`).

  Returns:
    The registered sort carrying Clover metadata, or `None` if not found.
  """
  if (
      hasattr(target_sort, 'type_id')
      or hasattr(target_sort, 'clover_type')
      or hasattr(target_sort, 'is_fn')
  ):
    return target_sort
  for s in goblin.clover_to_z3_sort.values():
    if s == target_sort and (
        hasattr(s, 'type_id')
        or hasattr(s, 'clover_type')
        or hasattr(s, 'is_fn')
    ):
      return s
  return None


def _eval_struct_isinstance(
    val: z3.ExprRef,
    val_registered_sort: Any,
    target_registered_sort: Any,
) -> z3.ExprRef | None:
  """Evaluates `isinstance(val, target)` across a `StructType` hierarchy.

  Args:
    val: The Z3 struct expression being tested.
    val_registered_sort: Registered Z3 sort of `val` carrying Clover metadata.
    target_registered_sort: Registered Z3 sort of the target type.

  Returns:
    A Z3 boolean expression if both sorts carry `StructType` metadata, or
    `None` so callers can fall back to flat `type_id` equality.
  """
  val_struct = getattr(val_registered_sort, 'clover_type', None)
  target_struct = getattr(target_registered_sort, 'clover_type', None)
  if not (
      isinstance(val_struct, types_mod.StructType)
      and isinstance(target_struct, types_mod.StructType)
  ):
    return None
  if val_struct.is_subtype_of(target_struct):
    return z3.BoolVal(True)
  if target_struct.is_subtype_of(val_struct) and hasattr(
      val_registered_sort, 'subtag_accessor'
  ):
    return z3_utils.subtag_matches_sort(
        val_registered_sort, val, target_registered_sort
    )
  return z3.BoolVal(False)


# We could use a decorator here if the set of builtins grows, but it's fine
# for now.
def handle_isinstance(
    goblin: SortGoblin, op: ir.Operation | None, args: list[Any]
) -> z3.ExprRef:
  """Handles isinstance() builtin."""
  logging.vlog(3, 'handle_isinstance: %s, %s', op, args)
  val = args[0]
  val_sort = val.sort()
  target = args[1]

  if isinstance(target, z3.ExprRef) and target.sort() == goblin.type_meta_sort:
    if val_sort == goblin.type_meta_sort:
      decl_name = target.decl().name()
      if decl_name == 'Bool':
        return goblin.type_meta_sort.is_Bool(val)
      elif decl_name == 'Complex':
        if (
            target.children()
            and target.children()[0] == goblin.type_meta_sort.Any
        ):
          return goblin.type_meta_sort.is_Complex(val)
        return val == target
      elif decl_name == 'Float':
        return goblin.type_meta_sort.is_Float(val)
      elif decl_name == 'Integer':
        return goblin.type_meta_sort.is_Integer(val)
      elif decl_name == 'List':
        return goblin.type_meta_sort.is_List(val)
      elif decl_name == 'Quantized':
        return goblin.type_meta_sort.is_Quantized(val)
      elif decl_name == 'String':
        return goblin.type_meta_sort.is_String(val)
      else:
        return val == target
    else:
      if val_sort == goblin.opaque_runtime_sort:
        decl_name = target.decl().name()
        if decl_name == 'Nominal':
          nominal_id = target.children()[0].as_long()

          for s in goblin.clover_to_z3_sort.values():
            if getattr(s, 'type_id', None) == nominal_id:
              return s.is_fn(val)
        return z3.BoolVal(False)
      else:
        decl_name = target.decl().name()
        if val_sort == z3.StringSort():
          return z3.BoolVal(decl_name == 'String')
        elif val_sort == z3.IntSort():
          return z3.BoolVal(decl_name == 'Integer')
        elif val_sort == z3.RealSort():
          return z3.BoolVal(decl_name == 'Float')
        elif val_sort == z3.BoolSort():
          return z3.BoolVal(decl_name == 'Bool')
        elif isinstance(val_sort, z3.SeqSortRef):
          return z3.BoolVal(decl_name == 'List')
        elif isinstance(val_sort, z3.DatatypeSortRef):
          if decl_name != 'Nominal':
            return z3.BoolVal(False)
          nominal_id = target.children()[0].as_long()

          val_registered_sort = _find_registered_sort(goblin, val_sort)
          target_registered_sort = None
          for s in goblin.clover_to_z3_sort.values():
            if getattr(s, 'type_id', None) == nominal_id:
              target_registered_sort = s
              break
          if (
              val_registered_sort is not None
              and target_registered_sort is not None
          ):
            hierarchy_res = _eval_struct_isinstance(
                val, val_registered_sort, target_registered_sort
            )
            if hierarchy_res is not None:
              return hierarchy_res

          val_type_id = getattr(val_registered_sort, 'type_id', None)
          return z3.BoolVal(val_type_id == nominal_id)
        else:
          return z3.BoolVal(False)

  target_sort = target

  # First, evaluate cases where we statically know the answer: if these fail,
  # then the input program can never be satisfied.
  if val_sort == target_sort:
    return z3.BoolVal(True)

  if val_sort != goblin.opaque_runtime_sort:
    if isinstance(val_sort, z3.DatatypeSortRef):
      val_registered_sort = _find_registered_sort(goblin, val_sort)
      target_registered_sort = _find_registered_sort(goblin, target_sort)
      if val_registered_sort is not None and target_registered_sort is not None:
        hierarchy_res = _eval_struct_isinstance(
            val, val_registered_sort, target_registered_sort
        )
        if hierarchy_res is not None:
          return hierarchy_res
    return z3.BoolVal(False)

  if not hasattr(target_sort, 'is_fn'):
    registered_sort = _find_registered_sort(goblin, target_sort)
    if registered_sort is not None and hasattr(registered_sort, 'is_fn'):
      target_sort = registered_sort
    else:
      raise ValueError(f'Unknown sort (no is_fn): {target_sort}')

  return target_sort.is_fn(val)


def handle_len(
    goblin: SortGoblin, op: ir.Operation | None, args: list[z3.ExprRef]
) -> z3.ExprRef:
  """Handles len() builtin."""
  del goblin  # Unused.

  logging.vlog(3, 'handle_len: %s, %s', op, args)
  # TODO: Check arg counts.
  arg = args[0]
  if not isinstance(arg.sort(), z3.SeqSortRef):
    raise ValueError(f'Expected sequence sort for len(), got {arg.sort()}')
  return z3.Length(arg)


def _extract_concrete_int(val: z3.ExprRef, arg_name: str) -> int:
  """Extracts a concrete integer from a Z3 expression."""
  if isinstance(val, (z3.IntNumRef, z3.BitVecNumRef)):
    return val.as_long()
  raise ValueError(
      f'range() argument {arg_name!r} must be a concrete integer, got {val} of'
      f' sort {val.sort()}'
  )


def handle_range(
    goblin: SortGoblin, op: ir.Operation | None, args: list[z3.ExprRef]
) -> z3.ExprRef:
  """Handles range() builtin.

  Note: Ranges are evaluated as concrete compile-time unrolled sequences.
  All arguments (start, stop, step) must evaluate to concrete integers.

  Args:
    goblin: Holder of necessary sort info from the emitter.
    op: The builtin call operation.
    args: The arguments to the builtin call.

  Returns:
    The Z3 expression representing the evaluated range sequence.
  """
  del goblin  # Unused.

  logging.vlog(3, 'handle_range: %s, %s', op, args)
  if not (1 <= len(args) <= 3):
    raise ValueError(f'range() takes 1 to 3 arguments, got {len(args)}')

  if len(args) == 1:
    start = 0
    stop = _extract_concrete_int(args[0], 'stop')
    step = 1
  elif len(args) == 2:
    start = _extract_concrete_int(args[0], 'start')
    stop = _extract_concrete_int(args[1], 'stop')
    step = 1
  else:
    start = _extract_concrete_int(args[0], 'start')
    stop = _extract_concrete_int(args[1], 'stop')
    step = _extract_concrete_int(args[2], 'step')

  if step == 0:
    raise ValueError('range() arg 3 must not be zero')

  py_range = range(start, stop, step)
  if not py_range:
    return z3.Empty(z3.SeqSort(z3.IntSort()))

  elements = [z3.IntVal(i) for i in py_range]
  seq = z3.Unit(elements[-1])
  for e in reversed(elements[:-1]):
    seq = z3.Concat(z3.Unit(e), seq)
  return seq


# TODO: Temporary workaround until Clover supports `__str__` /
# `__repr__` and structured type/shape formatting; delete `shape_str` and
# `tensor_type_str` as soon as that support lands.
def handle_shape_str(
    goblin: SortGoblin, op: ir.Operation, args: list[z3.ExprRef]
) -> z3.ExprRef:
  del goblin, op, args
  return z3.FreshConst(z3.StringSort(), prefix='shape_str')


# TODO: Temporary workaround until Clover supports `__str__` /
# `__repr__` and structured type/shape formatting; delete `shape_str` and
# `tensor_type_str` as soon as that support lands.
def handle_tensor_type_str(
    goblin: SortGoblin, op: ir.Operation, args: list[z3.ExprRef]
) -> z3.ExprRef:
  del goblin, op, args
  return z3.FreshConst(z3.StringSort(), prefix='tensor_type_str')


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


def handle_builtin(
    goblin: SortGoblin, op: ir.Operation, args: list[z3.ExprRef]
) -> z3.ExprRef | None:
  """Handles a builtin call, if it _is_ a builtin call.

  Args:
    goblin: Holder of necessary sort info from the emitter.
    op: The builtin call operation.
    args: The arguments to the builtin call.

  Returns:
    The Z3 expression representing the builtin call, or None if the call is not
    a builtin.
  """
  # TODO: Is this right / does this cover everything?
  fn_name = cast(ir.FlatSymbolRefAttr, op.attributes['callee']).value
  if fn_name not in BUILTINS:
    logging.vlog(3, 'Unknown/not a builtin: %s', fn_name)
    return None
  return BUILTINS[fn_name](goblin, op, args)
