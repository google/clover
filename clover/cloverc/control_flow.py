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

"""Structured control-flow lowering and state tracking for cloverc."""

import ast
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import copy
import dataclasses
import enum
from typing import Any, cast

from absl import logging
from clover import clover_attrs
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import ast_utils
from clover.cloverc import builtins
from clover.cloverc import comptime_eval
from clover.cloverc import context as context_mod
from clover.cloverc import ir_utils
from clover.cloverc import narrowing
from clover.cloverc import scope as scope_mod
from clover.cloverc import unroll
from clover.cloverc import value_resolver
from mlir import ir
from mlir.dialects import scf

BOOLEAN_REDUCTIONS: dict[str, clover_attrs.BinOpKind] = {
    'all': clover_attrs.BinOpKind.LOGICAL_AND,
    'any': clover_attrs.BinOpKind.LOGICAL_OR,
}


def _emit_bool_const(
    val: bool, bool_type: types_mod.Type, loc: ir.Location
) -> ir.Value:
  c = ir_utils.emit_constant(val, bool_type, loc=loc)
  return c.result if isinstance(c, ir.OpView) else c


def _is_optional_unwrap(
    op: ir.Operation | ir.OpView, scope: scope_mod.Scope | None
) -> bool:
  """Returns whether `op` unwraps an `OptionalType` into its inner payload.

  Matches both `clover.get_instance_member(opt) {member_name = "value"}` on an
  `!clover.optional<T>` value and a narrowed access to a struct member declared
  `optional[T]` (e.g. `self.mask` after `self.mask is not None`).

  Args:
    op: The op to inspect.
    scope: The scope resolving op struct types, if any.
  """
  if op.name != 'clover.get_instance_member' or len(op.results) != 1:
    return False
  try:
    result_type = types_mod.parse_clover_type(str(op.results[0].type))
    operand_type = types_mod.parse_clover_type(str(op.operands[0].type))
  except ValueError:
    return False
  if isinstance(result_type, types_mod.OptionalType):
    return False
  if isinstance(operand_type, types_mod.OptionalType):
    return True
  if scope is None:
    return False
  member_name = ir.StringAttr(op.attributes['member_name']).value
  if isinstance(operand_type, types_mod.TypeRef):
    struct_type = (
        scope.get_type(operand_type.name_val)
        if scope.has_type(operand_type.name_val)
        else None
    )
    if not isinstance(struct_type, types_mod.StructType):
      return False
    member_type = struct_type.transitive_members().get(member_name)
    return isinstance(member_type, types_mod.OptionalType)
  if isinstance(
      operand_type,
      (types_mod.RuntimeType, types_mod.AnyType, types_mod.TypeMetaType),
  ):
    # Narrowed `runtime_type` / `Any` values keep `!clover.runtime_type` and
    # `v.type` keeps `!clover.clover_type<TYPE_META>` as their SSA types even
    # after `isinstance(v.type, shaped)` (or another struct), so inspect
    # in-scope structs to recognize narrowed accesses to optional members such
    # as `.shape`.
    curr: scope_mod.Scope | None = scope
    while curr is not None:
      for candidate in curr.types.values():
        if not isinstance(candidate, types_mod.StructType):
          continue
        member_type = candidate.transitive_members().get(member_name)
        if isinstance(member_type, types_mod.OptionalType):
          return True
      curr = curr.parent
  return False


def _resolve_constant_destructuring(
    converter: Any, target: ast.AST, value: Any, loc: ir.Location
) -> list[tuple[str, scope_mod.ResolvedNode]]:
  """Resolves loop target patterns against compile-time values."""
  # Like the rest of this module, drives the converter's internals.
  # pylint: disable=protected-access
  match target:
    case ast.Name(id=name):
      if (clover_type := ir_utils.infer_constant_type(value)) is not None:
        val = ir_utils.emit_constant(value, clover_type, loc=loc)
        val = val.result if isinstance(val, ir.OpView) else val
        node = scope_mod.ResolvedNode(val, clover_type, constant_value=value)
      elif isinstance(value, (tuple, list, range)):
        node = scope_mod.ResolvedNode(
            None, types_mod.AnyType(), constant_value=value
        )
      else:
        raise ValueError(
            f'Unsupported constant value type for loop target {name}: '
            f'{type(value).__name__} @ {loc}'
        )
      return [(name, node)]
    case ast.Tuple(elts=elts) | ast.List(elts=elts):
      t_loc = converter._get_location(target)
      if not isinstance(value, (tuple, list, range, str)):
        raise ValueError(
            f'Cannot unpack non-iterable {type(value).__name__} into '
            f'{type(target).__name__} @ {t_loc}'
        )
      if len(elts) != len(value):
        raise ValueError(
            f'Cannot unpack {len(value)} values into {len(elts)} targets @ '
            f'{t_loc}'
        )
      bindings: list[tuple[str, scope_mod.ResolvedNode]] = []
      for elt, val in zip(elts, value):
        bindings.extend(
            _resolve_constant_destructuring(converter, elt, val, loc)
        )
      return bindings
    case _:
      raise ValueError(
          f'Unsupported target type for loop: {type(target).__name__} @ '
          f'{converter._get_location(target)}'
      )


def _yield_short_circuit_if(
    ctx: context_mod.CompilationContext,
    if_op: scf.IfOp,
    fallible_block: ir.Block,
    rhs_val: ir.Value,
    is_and: bool,
    result_type: types_mod.Type,
    loc: ir.Location,
) -> ir.Value:
  """Yields short-circuit results into scf.IfOp branches."""
  assert if_op.else_block is not None
  if is_and:
    migrate_block_ops(fallible_block, if_op.then_block)
    with ctx.insertion_guard(if_op.then_block):
      scf.YieldOp([rhs_val], loc=loc)
    with ctx.insertion_guard(if_op.else_block):
      scf.YieldOp([_emit_bool_const(False, result_type, loc)], loc=loc)
  else:
    with ctx.insertion_guard(if_op.then_block):
      scf.YieldOp([_emit_bool_const(True, result_type, loc)], loc=loc)
    migrate_block_ops(fallible_block, if_op.else_block)
    with ctx.insertion_guard(if_op.else_block):
      scf.YieldOp([rhs_val], loc=loc)
  return if_op.results[0]


@dataclasses.dataclass(frozen=True)
class RangeBounds:
  """Runtime `scf.for` loop bounds `[start, stop)` with `step` (all `si64`)."""

  start: ir.Value
  stop: ir.Value
  step: ir.Value
  descending_start: ir.Value | None = None
  element_type: types_mod.Type | None = None
  seq_val: ir.Value | None = None


class SymbolFlowKind(enum.Enum):
  """Classification of how an assigned identifier flows through a region."""

  BODY_LOCAL = enum.auto()
  CARRIED = enum.auto()


def _is_fallible_shaped_member_access(op: Any) -> bool:
  """Returns True if `op` reads `.shape`/`.element_type` on a dynamic type.

  In `cpp_emitter`, `.shape` and `.element_type` on `TypeMetaType`,
  `RuntimeType`, or `AnyType` operands cast unconditionally via
  `llvm::cast<mlir::ShapedType>`, so they must only execute when guarded.

  Args:
    op: The op to inspect.

  Returns:
    True if `op` reads `.shape` or `.element_type` from a `TypeMetaType`,
    `RuntimeType`, or `AnyType` operand.
  """
  if op.name != 'clover.get_instance_member' or not op.operands:
    return False
  member_name = ir.StringAttr(op.attributes['member_name']).value
  if member_name not in ('shape', 'element_type'):
    return False
  try:
    operand_type = types_mod.parse_clover_type(str(op.operands[0].type))
  except ValueError:
    return False
  return isinstance(
      operand_type,
      (types_mod.TypeMetaType, types_mod.RuntimeType, types_mod.AnyType),
  )


def _is_fallible_binop_cast_or_call(op: ir.Operation | ir.OpView) -> bool:
  """Returns True if `op` is a fallible binop, narrowing cast, or call."""
  if op.name == 'clover.binop':
    if 'kind' not in op.attributes:
      return False
    kind = clover_attrs.BinOpKind(
        cast(ir.IntegerAttr, op.attributes['kind']).value
    )
    return kind in (
        clover_attrs.BinOpKind.DIV,
        clover_attrs.BinOpKind.FLOORDIV,
        clover_attrs.BinOpKind.MOD,
    )
  if op.name == 'clover.cast' and op.results:
    try:
      dst_type = types_mod.parse_clover_type(str(op.results[0].type))
    except ValueError:
      return False
    if isinstance(dst_type, (types_mod.StructType, types_mod.TypeRef)):
      return True
    if isinstance(dst_type, types_mod.ValueType) and not isinstance(
        dst_type.inner_type, (types_mod.RuntimeType, types_mod.AnyType)
    ):
      return True
    return False
  if op.name == 'clover.call':
    callee = ir.FlatSymbolRefAttr(op.attributes['callee']).value
    if callee in ('isinstance', 'abs'):
      return False
    if callee == 'len' and len(op.operands) == 1:
      try:
        arg_type = types_mod.parse_clover_type(str(op.operands[0].type))
        if isinstance(arg_type, (types_mod.ListType, types_mod.StringType)):
          return False
      except ValueError:
        pass
    return True
  return False


def _type_compatible_for_carried(
    init_type: types_mod.Type, final_type: types_mod.Type
) -> bool:
  """Checks that `final_type` is compatible with loop-carried `init_type`."""
  if init_type == final_type:
    return True
  if isinstance(init_type, types_mod.TypeMetaType):
    if not isinstance(final_type, types_mod.TypeMetaType):
      return False
    if init_type.represented_type is None:
      return True
    if final_type.represented_type is None:
      return False
    return _type_compatible_for_carried(
        init_type.represented_type, final_type.represented_type
    )
  if isinstance(init_type, types_mod.ValueType):
    return init_type.describes(final_type)
  if isinstance(init_type, types_mod.OptionalType):
    if isinstance(final_type, types_mod.OptionalType):
      return _type_compatible_for_carried(
          init_type.inner_type, final_type.inner_type
      )
    if isinstance(final_type, types_mod.NoneType):
      return True
    return _type_compatible_for_carried(init_type.inner_type, final_type)
  if isinstance(init_type, types_mod.ListType):
    if not isinstance(final_type, types_mod.ListType):
      return False
    return _type_compatible_for_carried(
        init_type.element_type, final_type.element_type
    )
  if isinstance(init_type, types_mod.StructType):
    if not (
        isinstance(final_type, types_mod.StructType)
        and init_type.describes(final_type)
    ):
      return False
    for member_name, init_member in init_type.transitive_members().items():
      if not final_type.has_member(member_name):
        return False
      if not _type_compatible_for_carried(
          init_member, final_type.get_member(member_name)
      ):
        return False
    return True
  if isinstance(init_type, types_mod.RuntimeType):
    return True
  return types_mod.describes_exact_int(init_type, final_type)


def block_has_fallible_op(
    block: ir.Block, scope: scope_mod.Scope | None = None
) -> bool:
  """Returns True if block or any nested op contains a fallible op.

  Fallible ops must not run unless guarded (e.g. by short-circuiting `and` /
  `or`): `clover.get_element` (bounds-checked), unwraps of optional values (an
  absent `Optional<...>` operand or `std::optional<T>` must not be
  dereferenced), shaped-only member accesses (`.shape`, `.element_type`) on
  `TypeMetaType` / `RuntimeType` / `AnyType` (which cast to `mlir::ShapedType`),
  `/`/`//`/`%` binops, narrowing `clover.cast` ops, and non-pure `clover.call`
  ops.

  Args:
    block: The block to inspect.
    scope: The scope resolving op struct types, used to recognize accesses to
      narrowed `optional[...]` struct members. If None, only unwraps of optional
      SSA values are recognized.
  """
  for op in block.operations:
    if (
        op.name == 'clover.get_element'
        or _is_optional_unwrap(op, scope)
        or _is_fallible_shaped_member_access(op)
        or _is_fallible_binop_cast_or_call(op)
    ):
      return True
    for region in op.regions:
      if any(block_has_fallible_op(b, scope) for b in region.blocks):
        return True
  return False


def classify_assigned_symbol(
    scope: scope_mod.Scope,
    name: str,
    loc: ir.Location,
    construct_label: str = 'runtime loop',
    carried_label: str = 'loop-carried',
) -> SymbolFlowKind:
  """Classifies whether an assigned identifier is CARRIED or BODY_LOCAL."""
  resolved = scope.get_local_symbol(name)
  if resolved is not None and ir_utils.is_non_materializable_type_meta(
      resolved
  ):
    msg = (
        f'Cannot reassign outer local symbol `{name}` of type'
        f' `{resolved.type}` inside a {construct_label}: type'
        f' metadata values cannot be {carried_label}'
    )
    raise ValueError(f'{msg} @ {loc}')
  match resolved:
    case None:
      return SymbolFlowKind.BODY_LOCAL
    case scope_mod.ResolvedNode(type=types_mod.FunctionType()):
      msg = (
          f'Cannot reassign outer local function `{name}` inside a'
          f' {construct_label}: local functions cannot be {carried_label}'
      )
    case scope_mod.ResolvedNode(type=types_mod.ImportType()):
      msg = (
          f'Cannot reassign imported module `{name}` inside a'
          f' {construct_label}: modules cannot be {carried_label}'
      )
    case scope_mod.ResolvedNode(value=ir.Value() | ir.OpView()):
      return SymbolFlowKind.CARRIED
    case scope_mod.ResolvedNode(type=node_type):
      msg = (
          f'Cannot reassign outer local symbol `{name}` of type `{node_type}`'
          f' inside a {construct_label}: compile-time-only values with no SSA'
          f' representation cannot be {carried_label}'
      )
  raise ValueError(f'{msg} @ {loc}')


def create_staging_op(num_regions: int, loc: ir.Location) -> ir.Operation:
  """Creates a temporary `clover.dummy` operation hosting scratch regions."""
  return ir.Operation.create('clover.dummy', regions=num_regions, loc=loc)


def destructuring_assignment(
    converter: Any, target: ast.AST, value: Any, loc: ir.Location
) -> None:
  """Binds loop target patterns (Name, Tuple, List) against compile-time values."""
  for name, node in _resolve_constant_destructuring(
      converter, target, value, loc
  ):
    converter.scope.add_symbol(name, node)


def emit_bool_op(converter: Any, node: ast.BoolOp) -> None:
  """Compiles an n-ary `and` / `or` expression as a chain of binary binops."""
  logging.vlog(2, f'visit_BoolOp: {ast.dump(node)}')
  loc = converter._get_location(node)

  match node.op:
    case ast.And():
      op = clover_attrs.BinOpKind.LOGICAL_AND
    case ast.Or():
      op = clover_attrs.BinOpKind.LOGICAL_OR
    case _:
      raise ValueError(f'Unsupported binary operator: {type(node.op)}')

  if len(node.values) < 2:
    raise ValueError(
        'Boolean operator requires at least 2 operands, but got'
        f' {len(node.values)} @ {loc}'
    )

  dummy_op = create_staging_op(num_regions=len(node.values), loc=loc)
  try:
    bool_type = converter.scope.get_type('bool')
    staged_blocks, operand_vals, resolved_operands = [], [], []
    all_when_true, all_when_false = [], []

    with converter.ctx.scope_guard():
      for i, value in enumerate(node.values):
        block = dummy_op.regions[i].blocks.append()
        staged_blocks.append(block)
        with converter.ctx.insertion_guard(block):
          resolved = converter._visit_node(value)
          if resolved.type != bool_type:
            raise ValueError(
                'Boolean operator requires bool operands, but got'
                f' {resolved.type} @ {loc}'
            )
          val = narrowing.materialize_symbol_value(resolved, loc)
          operand_vals.append(val)
          resolved_operands.append(resolved)
        w_true, w_false = narrowing.get_narrowings(
            converter.node_narrowings, value
        )
        if isinstance(node.op, ast.And):
          all_when_true.extend(w_true)
          narrowing.apply_narrowings(converter.scope, w_true)
        else:
          all_when_false.extend(w_false)
          narrowing.apply_narrowings(converter.scope, w_false)

    if isinstance(node.op, ast.And):
      converter.node_narrowings[node] = (all_when_true, [])
    else:
      converter.node_narrowings[node] = ([], all_when_false)

    result_type = resolved_operands[0].type

    constant_value = comptime_eval.eval_expr(node, converter.resolved_nodes)
    if constant_value is not scope_mod.NOT_CONSTANT:
      converter._resolve_constant(node, constant_value, result_type)
      return

    if not any(
        block_has_fallible_op(b, converter.scope) for b in staged_blocks[1:]
    ):
      for b in staged_blocks:
        migrate_block_ops(b, ir.InsertionPoint.current.block)
      accumulator = operand_vals[0]
      for rhs_val in operand_vals[1:]:
        accumulator = clover_ops.binop(
            result=result_type.to_mlir_type(),
            kind=op,
            lhs=accumulator,
            rhs=rhs_val,
            loc=loc,
        )
      converter._resolve_node(node, accumulator, result_type)
      return

    migrate_block_ops(staged_blocks[0], ir.InsertionPoint.current.block)
    accumulator = operand_vals[0]
    for block, rhs_val in zip(staged_blocks[1:], operand_vals[1:]):
      if block_has_fallible_op(block, converter.scope):
        if_op = scf.IfOp(
            accumulator, [result_type.to_mlir_type()], has_else=True, loc=loc
        )
        accumulator = _yield_short_circuit_if(
            converter.ctx,
            if_op,
            block,
            rhs_val,
            isinstance(node.op, ast.And),
            result_type,
            loc,
        )
      else:
        migrate_block_ops(block, ir.InsertionPoint.current.block)
        accumulator = clover_ops.binop(
            result=result_type.to_mlir_type(),
            kind=op,
            lhs=accumulator,
            rhs=rhs_val,
            loc=loc,
        )
    converter._resolve_node(node, accumulator, result_type)
  finally:
    dummy_op.erase()


def emit_boolean_reduction(
    converter: Any,
    node: ast.Call,
    callee_name: str,
    kind: clover_attrs.BinOpKind,
) -> None:
  """Compiles `all(xs)` / `any(xs)` via static unrolling or runtime `scf.for`."""
  arg = node.args[0]
  if isinstance(arg, ast.GeneratorExp):
    emit_generator_reduction(converter, node, arg, callee_name, kind)
    return

  loc = converter._get_location(node)
  bool_type = converter.scope.get_type('bool')
  elements, element_type = value_resolver.resolve_list_elements_and_type(
      arg,
      bool_type,
      loc,
      converter.scope,
      converter._visit_node,
      f'{callee_name}()',
  )

  if elements and element_type != bool_type:
    raise ValueError(
        f'{callee_name}() requires a list of bool, but got a list of'
        f' {element_type} @ {loc}'
    )

  fold_boolean_elements(converter, node, elements, kind, bool_type, loc)


def emit_for(converter: Any, node: ast.For) -> None:
  """Visits a For loop via compile-time unrolling or structured `scf.for`."""
  logging.vlog(2, f'visit_For: {ast.dump(node)}')

  loc = converter._get_location(node)

  if isinstance(node.iter, (ast.List, ast.Tuple)):
    # A literal's length is known statically even when its elements are
    # runtime values (`for a, b in [(self.x, self.y), ...]`), so resolve all
    # element expressions against the pre-loop scope before unrolling.
    iter_bindings = [
        resolve_loop_target(converter, node.target, elt, loc)
        for elt in node.iter.elts
    ]
    converter.loop_depth += 1
    try:
      for bindings in iter_bindings:
        for name, resolved in bindings:
          converter.scope.add_symbol(name, resolved)
        for stmt in node.body:
          converter.visit(copy.deepcopy(stmt))
    finally:
      converter.loop_depth -= 1
  else:
    comptime_items, runtime_bounds = resolve_for_iter(converter, node.iter, loc)
    if runtime_bounds is not None:
      emit_runtime_for(converter, node, runtime_bounds)
    else:
      assert comptime_items is not None
      converter.loop_depth += 1
      try:
        for item in comptime_items:
          destructuring_assignment(converter, node.target, item, loc)
          for stmt in node.body:
            converter.visit(copy.deepcopy(stmt))
      finally:
        converter.loop_depth -= 1

  if node.orelse:
    for stmt in node.orelse:
      converter.visit(stmt)


def emit_generator_reduction(
    converter: Any,
    node: ast.Call,
    gen: ast.GeneratorExp,
    callee_name: str,
    kind: clover_attrs.BinOpKind,
) -> None:
  """Compiles `all(P(x) for x in seq)` / `any(P(x) for x in seq)`."""
  loc = converter._get_location(node)
  bool_type = converter.scope.get_type('bool')
  if len(gen.generators) != 1:
    raise ValueError(
        f'{callee_name}() generator expression supports only a single "for"'
        f' clause @ {loc}'
    )
  comp = gen.generators[0]
  if comp.is_async:
    raise ValueError(
        f'Async generator expressions are not supported in {callee_name}() @'
        f' {loc}'
    )
  if comp.ifs:
    raise ValueError(
        f'Generator "if" filters are not supported in {callee_name}() @ {loc}'
    )

  def eval_gen_elt() -> ir.Value:
    elt_copy = copy.deepcopy(gen.elt)
    resolved_elt = converter._visit_node(elt_copy)
    if resolved_elt.type != bool_type:
      raise ValueError(
          f'{callee_name}() requires a list of bool, but got a list of'
          f' {resolved_elt.type} @ {loc}'
      )
    return narrowing.materialize_symbol_value(resolved_elt, loc)

  if isinstance(comp.iter, (ast.List, ast.Tuple)):
    iter_bindings = [
        resolve_loop_target(converter, comp.target, elt, loc)
        for elt in comp.iter.elts
    ]
    elements: list[ir.Value] = []
    with converter.ctx.scope_guard():
      for bindings in iter_bindings:
        for name, resolved in bindings:
          converter.scope.add_symbol(name, resolved)
        elements.append(eval_gen_elt())
    fold_boolean_elements(converter, node, elements, kind, bool_type, loc)
    return

  comptime_items, runtime_bounds = resolve_for_iter(converter, comp.iter, loc)
  if comptime_items is not None:
    elements = []
    with converter.ctx.scope_guard():
      for item in comptime_items:
        destructuring_assignment(converter, comp.target, item, loc)
        elements.append(eval_gen_elt())
    fold_boolean_elements(converter, node, elements, kind, bool_type, loc)
    return

  assert runtime_bounds is not None
  acc_name = f'__clover_{callee_name}_acc_{id(node)}'
  init_val = _emit_bool_const(unroll.VACUOUS_RESULT[kind], bool_type, loc)
  converter.scope.add_symbol(
      acc_name, scope_mod.ResolvedNode(value=init_val, type=bool_type)
  )

  acc_store = ast.copy_location(ast.Name(id=acc_name, ctx=ast.Store()), node)
  for_stmt = ast.copy_location(
      ast.For(
          target=comp.target,
          iter=comp.iter,
          body=[
              ast.copy_location(
                  ast.Assign(targets=[acc_store], value=gen.elt), node
              )
          ],
          orelse=[],
      ),
      node,
  )

  def emit_reduction_step() -> None:
    dummy_op = create_staging_op(num_regions=1, loc=loc)
    try:
      elt_block = dummy_op.regions[0].blocks.append()
      with converter.ctx.insertion_guard(elt_block):
        resolved_elt = converter._visit_node(gen.elt)
        if resolved_elt.type != bool_type:
          raise ValueError(
              f'{callee_name}() requires a list of bool, but got a list of'
              f' {resolved_elt.type} @ {loc}'
          )
        elt_val = narrowing.materialize_symbol_value(resolved_elt, loc)

      acc_sym = converter.scope.get_symbol(acc_name)
      acc_val = narrowing.materialize_symbol_value(acc_sym, loc)

      if block_has_fallible_op(elt_block, converter.scope):
        if_op = scf.IfOp(
            acc_val, [bool_type.to_mlir_type()], has_else=True, loc=loc
        )
        next_acc = _yield_short_circuit_if(
            converter.ctx,
            if_op,
            elt_block,
            elt_val,
            kind == clover_attrs.BinOpKind.LOGICAL_AND,
            bool_type,
            loc,
        )
      else:
        migrate_block_ops(elt_block, ir.InsertionPoint.current.block)
        next_acc = clover_ops.binop(
            result=bool_type.to_mlir_type(),
            kind=kind,
            lhs=acc_val,
            rhs=elt_val,
            loc=loc,
        )
      converter.scope.add_symbol(
          acc_name, scope_mod.ResolvedNode(value=next_acc, type=bool_type)
      )
    finally:
      dummy_op.erase()

  try:
    emit_runtime_for(
        converter,
        for_stmt,
        runtime_bounds,
        body_callback=emit_reduction_step,
    )
    final_acc = converter.scope.get_symbol(acc_name)
  finally:
    converter.scope.symbol_table.pop(acc_name, None)

  converter._resolve_node(node, final_acc.value, bool_type)


def emit_if(converter: Any, node: ast.If) -> None:
  """Compiles an `if` statement with branch narrowing and SSA join yields."""
  logging.vlog(2, f'visit_If: {ast.dump(node)}')
  loc = converter._get_location(node)

  assigned = set(
      ast_utils.find_assigned_names(node.body)
      + ast_utils.find_assigned_names(node.orelse)
  )
  for n in sorted(assigned):
    classify_assigned_symbol(
        converter.scope, n, loc, 'conditional branch', 'branch-carried'
    )

  resolved_test = converter._visit_node(node.test)
  if resolved_test.type != types_mod.BoolType():
    raise ValueError(
        f'If condition must be a boolean, got {resolved_test.type} (use an'
        f' explicit comparison like "is not None" or "!= 0") @ {loc}'
    )
  cond = cast(ir.Value, resolved_test.value)
  when_true, when_false = narrowing.get_narrowings(
      converter.node_narrowings, node.test
  )

  dummy_op = create_staging_op(num_regions=2, loc=loc)
  try:

    def traverse_branch(
        node_list: Sequence[ast.AST],
        block: ir.Block,
        narrowings: narrowing.NarrowingList,
    ) -> dict[str, scope_mod.ResolvedNode]:
      with (
          converter.ctx.scope_guard() as branch_scope,
          converter.ctx.insertion_guard(block),
      ):
        narrowing.apply_narrowings(converter.scope, narrowings)
        for stmt in node_list:
          converter.visit(stmt)
        return dict(branch_scope.local_symbols)

    then_block = dummy_op.regions[0].blocks.append()
    then_symbols = traverse_branch(node.body, then_block, when_true)
    else_block = dummy_op.regions[1].blocks.append()
    else_symbols = traverse_branch(node.orelse, else_block, when_false)

    leaked_symbols = get_leaked_symbols(
        converter.scope, then_symbols, else_symbols
    )
    result_types, symbol_types, yield_values_then, yield_values_else = (
        prepare_yields(
            converter,
            node,
            leaked_symbols,
            then_symbols,
            else_symbols,
            then_block,
            else_block,
        )
    )

    has_else = bool(node.orelse) or bool(leaked_symbols)
    if_op = scf.IfOp(cond, result_types, has_else=has_else)

    populate_if_op_blocks(
        converter.ctx,
        if_op,
        then_block,
        yield_values_then,
        else_block if has_else else None,
        yield_values_else,
    )
  finally:
    dummy_op.erase()

  leaked_set = set(leaked_symbols)
  for branch_symbols in (then_symbols, else_symbols):
    for name, branch_node in branch_symbols.items():
      if branch_node.poison_error is not None and name not in leaked_set:
        converter.scope.add_symbol(name, branch_node)

  for name, result_val, symbol_type in zip(
      leaked_symbols, if_op.results, symbol_types
  ):
    converter.scope.add_symbol(
        name, scope_mod.ResolvedNode(result_val, symbol_type)
    )

  none_value = converter.scope.get_symbol('none').value
  value = if_op.results[0] if if_op.results else none_value
  converter._resolve_node(node, value, types_mod.NoneType())


def emit_if_exp(converter: Any, node: ast.IfExp) -> None:
  """Compiles an `if-else` ternary expression (`ast.IfExp`)."""
  logging.vlog(2, f'visit_IfExp: {ast.dump(node)}')
  loc = converter._get_location(node)

  resolved_test = converter._visit_node(node.test)
  if resolved_test.type != types_mod.BoolType():
    raise ValueError(
        'Conditional expression test must be a boolean, got'
        f' {resolved_test.type} (use an explicit comparison like "is not None"'
        f' or "!= 0") @ {loc}'
    )
  cond = cast(ir.Value, resolved_test.value)
  when_true, when_false = narrowing.get_narrowings(
      converter.node_narrowings, node.test
  )

  dummy_op = create_staging_op(num_regions=2, loc=loc)
  try:

    def visit_branch(
        branch: ast.AST,
        block: ir.Block,
        narrowings: narrowing.NarrowingList,
    ) -> types_mod.Type:
      with converter.ctx.scope_guard(), converter.ctx.insertion_guard(block):
        narrowing.apply_narrowings(converter.scope, narrowings)
        resolved_branch = converter._visit_node(branch)
        if ir_utils.is_non_materializable_type_meta(resolved_branch):
          raise ValueError(
              f'Abstract type metadata `{resolved_branch.type}` cannot be'
              f' returned from conditional expression @ {loc}'
          )
        branch_type = resolved_branch.type
        if isinstance(branch_type, types_mod.IntegerType):
          branch_type = types_mod.DEFAULT_INT_TYPE
        branch_val = narrowing.materialize_symbol_value(resolved_branch, loc)
        branch_val = value_resolver.coerce_struct_value(
            branch_val, branch_type, converter.scope, loc
        )
        scf.YieldOp([branch_val])
        return branch_type

    then_block = dummy_op.regions[0].blocks.append()
    then_type = visit_branch(node.body, then_block, when_true)
    else_block = dummy_op.regions[1].blocks.append()
    else_type = visit_branch(node.orelse, else_block, when_false)

    if then_type != else_type:
      if isinstance(then_type, types_mod.TypeMetaType) and isinstance(
          else_type, types_mod.TypeMetaType
      ):
        then_type = types_mod.compute_lub(then_type, else_type)
      else:
        raise ValueError(f'Type mismatch: {then_type} vs {else_type} @ {loc}')

    mlir_type = then_type.to_mlir_type()
    if_op = scf.IfOp(cond, [mlir_type], has_else=node.orelse is not None)

    migrate_block_ops(then_block, if_op.then_block)
    assert if_op.else_block is not None
    migrate_block_ops(else_block, if_op.else_block)
  finally:
    dummy_op.erase()

  res = (
      if_op.results[0]
      if if_op.results
      else converter.scope.get_symbol('none').value
  )
  converter._resolve_node(node, res, then_type)


def emit_runtime_for(
    converter: Any,
    node: ast.For,
    bounds: RangeBounds,
    body_callback: Callable[[], None] | None = None,
) -> None:
  """Emits an `scf.for` loop for a runtime sequence or runtime `range(...)`."""
  loc = converter._get_location(node)
  if not isinstance(node.target, ast.Name):
    raise ValueError(
        'Runtime for loop target must be a single variable name, got'
        f' {type(node.target).__name__} @'
        f' {converter._get_location(node.target)}'
    )
  target_name = node.target.id

  assigned_names = ast_utils.find_assigned_names(node.body)
  carried_names = sorted(
      n
      for n in assigned_names
      if n != target_name
      and classify_assigned_symbol(
          converter.scope, n, loc, 'runtime loop', 'loop-carried'
      )
      == SymbolFlowKind.CARRIED
  )
  carried_set = set(carried_names)

  carried_nodes = [
      cast(scope_mod.ResolvedNode, converter.scope.get_local_symbol(n))
      for n in carried_names
  ]
  init_types = [n.type for n in carried_nodes]
  init_vals = [
      value_resolver.coerce_struct_value(
          narrowing.materialize_symbol_value(n, loc),
          n.type,
          converter.scope,
          loc,
      )
      for n in carried_nodes
  ]

  i64_t = ir.IntegerType.get_signless(64)
  for_op = scf.ForOp(
      clover_ops.cast(result=i64_t, input=bounds.start, loc=loc),
      clover_ops.cast(result=i64_t, input=bounds.stop, loc=loc),
      clover_ops.cast(result=i64_t, input=bounds.step, loc=loc),
      init_vals,
      loc=loc,
  )

  with (
      converter.ctx.scope_guard() as body_scope,
      converter.ctx.insertion_guard(for_op.body),
  ):
    iv_val, iv_type = value_resolver.widen_integer_to_default(
        for_op.induction_variable,
        types_mod.IntegerType(64, signed=None),
        loc,
    )
    if bounds.descending_start is not None:
      iv_val = clover_ops.binop(
          result=iv_type.to_mlir_type(),
          kind=clover_attrs.BinOpKind.SUB,
          lhs=bounds.descending_start,
          rhs=iv_val,
          loc=loc,
      )
    if bounds.seq_val is not None:
      assert bounds.element_type is not None
      target_val = clover_ops.get_element(
          result=bounds.element_type.to_mlir_type(),
          sequence=bounds.seq_val,
          index=iv_val,
          loc=loc,
      )
      target_type = bounds.element_type
      if isinstance(target_type, types_mod.IntegerType):
        target_val, target_type = value_resolver.widen_integer_to_default(
            target_val, target_type, loc
        )
    else:
      target_val = iv_val
      target_type = iv_type

    converter.scope.add_symbol(
        target_name,
        scope_mod.ResolvedNode(value=target_val, type=target_type),
    )
    for name, init_type, inner_arg in zip(
        carried_names, init_types, for_op.inner_iter_args
    ):
      converter.scope.add_symbol(
          name,
          scope_mod.ResolvedNode(value=inner_arg, type=init_type),
      )

    converter.loop_depth += 1
    try:
      if body_callback is not None:
        body_callback()
      else:
        for stmt in node.body:
          converter.visit(stmt)
    finally:
      converter.loop_depth -= 1

    yield_values: list[ir.Value] = []
    for name, init_type in zip(carried_names, init_types):
      final_node = converter.scope.get_symbol(name)
      if ir_utils.is_non_materializable_type_meta(final_node):
        raise ValueError(
            f'Abstract type metadata `{final_node.type}` for loop-carried'
            f' symbol `{name}` cannot be yielded @ {loc}'
        )
      is_compatible_type_meta = isinstance(
          init_type, types_mod.TypeMetaType
      ) and _type_compatible_for_carried(init_type, final_node.type)
      if final_node.type != init_type and not is_compatible_type_meta:
        raise ValueError(
            f'Type mismatch for loop-carried symbol {name}: '
            f'{final_node.type} vs {init_type} @ {loc}'
        )
      yield_val = narrowing.materialize_symbol_value(final_node, loc)
      yield_values.append(
          value_resolver.coerce_struct_value(
              yield_val,
              init_type,
              converter.scope,
              loc,
              narrowed_type=final_node.type,
          )
      )
    scf.YieldOp(yield_values, loc=loc)
    body_local_symbols = dict(body_scope.local_symbols)

  loop_loc = f'{converter.ctx.src_filename}:{getattr(node, "lineno", 1)}'
  suffix = (
      f" the runtime loop at {loop_loc} and isn't"
      ' available after the loop (it may run zero times). Initialize it'
      ' before the loop to carry it.'
  )
  poison_symbol(
      converter.scope,
      target_name,
      f'`{target_name}` is the target of{suffix}',
  )
  for name in set(assigned_names) | set(body_local_symbols.keys()):
    if name != target_name and name not in carried_set:
      body_node = body_local_symbols.get(name)
      if body_node is not None and body_node.poison_error is not None:
        converter.scope.add_symbol(name, body_node)
      else:
        poison_symbol(converter.scope, name, f'`{name}` is local to{suffix}')
  for name, init_type, result_val in zip(
      carried_names, init_types, for_op.results
  ):
    converter.scope.add_symbol(
        name,
        scope_mod.ResolvedNode(value=result_val, type=init_type),
    )


def fold_boolean_elements(
    converter: Any,
    node: ast.Call,
    elements: Sequence[ir.Value],
    kind: clover_attrs.BinOpKind,
    bool_type: types_mod.Type,
    loc: ir.Location,
) -> None:
  """Constant-folds or chains static boolean elements for `all()`/`any()`."""
  if elements and all(ir_utils.is_constant(e) for e in elements):
    values = [bool(ir_utils.get_constant_value(e)) for e in elements]
    fn = all if kind == clover_attrs.BinOpKind.LOGICAL_AND else any
    converter._resolve_constant(node, fn(values), bool_type)
    return

  constant_val = (
      unroll.VACUOUS_RESULT[kind] if not elements else scope_mod.NOT_CONSTANT
  )
  converter._resolve_node(
      node,
      unroll.reduce_booleans(elements, kind, bool_type, loc),
      bool_type,
      constant_value=constant_val,
  )


def get_leaked_symbols(
    scope: scope_mod.Scope,
    then_symbols: Mapping[str, scope_mod.ResolvedNode],
    else_symbols: Mapping[str, scope_mod.ResolvedNode],
) -> list[str]:
  """Determines which symbols modified in 'if' branches leak to outer scope."""

  def value_changed(v1: Any, v2: Any) -> bool:
    return (
        (v1 != v2)
        if (v1 is not None and v2 is not None)
        else (v1 is not None or v2 is not None)
    )

  modified_symbols = set(then_symbols.keys()) | set(else_symbols.keys())
  leaked_symbols = []
  for s in modified_symbols:
    if (s in then_symbols and then_symbols[s].poison_error is not None) or (
        s in else_symbols and else_symbols[s].poison_error is not None
    ):
      continue
    try:
      outer_node = scope.get_symbol(s)
    except ValueError:
      outer_node = None

    if outer_node is not None:
      should_leak = (
          s in then_symbols
          and value_changed(then_symbols[s].value, outer_node.value)
      ) or (
          s in else_symbols
          and value_changed(else_symbols[s].value, outer_node.value)
      )
    else:
      should_leak = s in then_symbols and s in else_symbols

    if should_leak and not scope.is_module_scope(s):
      leaked_symbols.append(s)
  return sorted(leaked_symbols)


def migrate_block_ops(src_block: ir.Block, dst_block: ir.Block) -> None:
  """Moves all operations from `src_block` to `dst_block`."""
  for op in list(src_block.operations):
    dst_block.append(op)


def poison_symbol(scope: scope_mod.Scope, name: str, message: str) -> None:
  """Registers a poisoned symbol entry that raises an error on reference."""
  scope.add_symbol(
      name,
      scope_mod.ResolvedNode(
          value=None,
          type=types_mod.NoneType(),
          poison_error=message,
      ),
  )


def populate_if_op_blocks(
    ctx: context_mod.CompilationContext,
    if_op: scf.IfOp,
    then_block: ir.Block,
    yield_values_then: Sequence[ir.Value],
    else_block: ir.Block | None,
    yield_values_else: Sequence[ir.Value],
) -> None:
  """Moves compiled ops from temporary blocks to scf.if blocks and adds yields."""
  migrate_block_ops(then_block, if_op.then_block)
  with ctx.insertion_guard(if_op.then_block):
    scf.YieldOp(yield_values_then)

  if if_op.else_block:
    if else_block:
      migrate_block_ops(else_block, if_op.else_block)
    with ctx.insertion_guard(if_op.else_block):
      scf.YieldOp(yield_values_else)


def prepare_yields(
    converter: Any,
    node: ast.AST,
    leaked_symbols: Sequence[str],
    then_symbols: Mapping[str, scope_mod.ResolvedNode],
    else_symbols: Mapping[str, scope_mod.ResolvedNode],
    then_block: ir.Block,
    else_block: ir.Block,
) -> tuple[
    list[ir.Type], list[types_mod.Type], list[ir.Value], list[ir.Value]
]:
  """Checks types of leaked symbols and prepares yield values for both branches."""
  loc = converter._get_location(node)
  result_types, symbol_types, yield_values_then, yield_values_else = (
      [],
      [],
      [],
      [],
  )

  def yield_val(
      b: ir.Block, r: scope_mod.ResolvedNode, target_type: types_mod.Type
  ) -> ir.Value:
    with converter.ctx.insertion_guard(b):
      val = narrowing.materialize_symbol_value(r, loc)
      return value_resolver.coerce_struct_value(
          val, target_type, converter.scope, loc, narrowed_type=r.type
      )

  for s in leaked_symbols:
    then_node = then_symbols.get(s) or converter.scope.get_symbol(s)
    else_node = else_symbols.get(s) or converter.scope.get_symbol(s)
    if ir_utils.is_non_materializable_type_meta(
        then_node
    ) or ir_utils.is_non_materializable_type_meta(else_node):
      raise ValueError(
          f'Abstract type metadata for leaked symbol `{s}` cannot be joined'
          f' across branches @ {loc}'
      )
    then_type, else_type = then_node.type, else_node.type
    if then_type is None or else_type is None:
      raise ValueError(f'Symbol {s} has no type @ {loc}')
    if then_type != else_type:
      if isinstance(then_type, types_mod.TypeMetaType) and isinstance(
          else_type, types_mod.TypeMetaType
      ):
        symbol_type = types_mod.compute_lub(then_type, else_type)
      else:
        raise ValueError(
            f'Type mismatch for leaked symbol {s}: '
            f'{then_type} vs {else_type} @ {loc}'
        )
    else:
      symbol_type = (
          types_mod.DEFAULT_INT_TYPE
          if isinstance(then_type, types_mod.IntegerType)
          else then_type
      )
    result_types.append(symbol_type.to_mlir_type())
    symbol_types.append(symbol_type)
    yield_values_then.append(yield_val(then_block, then_node, symbol_type))
    yield_values_else.append(yield_val(else_block, else_node, symbol_type))

  return result_types, symbol_types, yield_values_then, yield_values_else


def resolve_for_iter(
    converter: Any, iter_expr: ast.expr, loc: ir.Location
) -> tuple[Sequence[Any] | None, RangeBounds | None]:
  """Resolves an iterator to comptime items or runtime RangeBounds."""
  if (
      isinstance(iter_expr, ast.Call)
      and isinstance(iter_expr.func, ast.Name)
      and iter_expr.func.id == 'range'
  ):
    return resolve_for_range_iter(converter, iter_expr, loc)

  iter_node = converter._visit_node(iter_expr)
  if iter_node.is_constant:
    if not isinstance(iter_node.constant_value, (list, tuple, range, str)):
      raise ValueError(
          'For loop iterator is not iterable:'
          f' {type(iter_node.constant_value).__name__} @ {loc}'
      )
    return iter_node.constant_value, None

  if iter_node.type.is_unresolved():
    raise ValueError(
        'Cannot infer element type of empty list literal; add a type'
        f' annotation @ {loc}'
    )
  if not isinstance(iter_node.type, types_mod.ListType):
    raise ValueError(
        f'For loop iterator is not iterable: {iter_node.type} @ {loc}'
    )
  seq_val = cast(ir.Value, iter_node.value)
  stop_val = clover_ops.call(
      result=types_mod.DEFAULT_INT_TYPE.to_mlir_type(),
      callee='len',
      args=[seq_val],
      loc=loc,
  )
  c0 = ir_utils.emit_int_literal(0, loc)
  c1 = ir_utils.emit_int_literal(1, loc)
  return None, RangeBounds(
      start=c0,
      stop=stop_val,
      step=c1,
      element_type=iter_node.type.element_type,
      seq_val=seq_val,
  )


def resolve_for_range_iter(
    converter: Any, call_node: ast.Call, loc: ir.Location
) -> tuple[Sequence[Any] | None, RangeBounds | None]:
  """Resolves a `range(...)` loop iterator to comptime items or runtime bounds."""
  if call_node.keywords:
    raise ValueError(f'range() does not accept keyword arguments @ {loc}')
  expected_inputs = builtins.get_expected_inputs(
      'range', len(call_node.args), loc=loc
  )
  resolved_args: list[scope_mod.ResolvedNode] = []
  arg_vals: list[ir.Value] = []
  for i, (arg, expected_type) in enumerate(
      zip(call_node.args, expected_inputs)
  ):
    if (coerced := converter._coerce_constant(arg, expected_type)) is not None:
      arg_val, arg_type = coerced
      resolved_arg = converter._get_resolved_node(arg)
    else:
      resolved_arg = converter._visit_node(arg)
      arg_val = cast(ir.Value, resolved_arg.value)
      arg_type = resolved_arg.type
    if arg_type is None or not expected_type.describes(arg_type):
      raise ValueError(
          'Function range requires matching operand types, '
          f'but got {arg_type} instead of {expected_type} for arg #{i} @'
          f' {loc}'
      )
    assert arg_val is not None
    arg_val, _ = value_resolver.widen_integer_to_default(
        arg_val, cast(types_mod.IntegerType, arg_type), loc
    )
    resolved_args.append(resolved_arg)
    arg_vals.append(arg_val)

  if all(r.is_constant for r in resolved_args):
    try:
      constant_val = builtins.eval_comptime_builtin(
          'range', [r.constant_value for r in resolved_args]
      )
    except ValueError as e:
      raise ValueError(f'{e} @ {loc}') from e
    converter._resolve_constant(
        call_node, constant_val, types_mod.ListType(types_mod.IntegerType())
    )
    return constant_val, None

  c0 = ir_utils.emit_int_literal(0, loc)
  c1 = ir_utils.emit_int_literal(1, loc)
  if len(arg_vals) == 1:
    start_val, stop_val, step_val = c0, arg_vals[0], c1
  elif len(arg_vals) == 2:
    start_val, stop_val, step_val = arg_vals[0], arg_vals[1], c1
  else:
    start_val, stop_val = arg_vals[0], arg_vals[1]
    step_node = resolved_args[2]
    if (
        not step_node.is_constant
        or not isinstance(step_node.constant_value, int)
        or isinstance(step_node.constant_value, bool)
        or step_node.constant_value == 0
    ):
      raise ValueError(
          'Runtime range() step must be a non-zero compile-time constant'
          f' integer @ {loc}'
      )
    step_val = step_node.constant_value
    if step_val < 0:
      c0 = ir_utils.emit_int_literal(0, loc)
      span = clover_ops.binop(
          result=start_val.type,
          kind=clover_attrs.BinOpKind.SUB,
          lhs=start_val,
          rhs=stop_val,
          loc=loc,
      )
      pos_step = ir_utils.emit_int_literal(-step_val, loc)
      return None, RangeBounds(
          start=c0, stop=span, step=pos_step, descending_start=start_val
      )
    step_val = arg_vals[2]
  return None, RangeBounds(start=start_val, stop=stop_val, step=step_val)


def resolve_loop_target(
    converter: Any, target: ast.AST, value: ast.expr, loc: ir.Location
) -> list[tuple[str, scope_mod.ResolvedNode]]:
  """Resolves a `for` target against one element expression of a literal iterable.

  Tuple/list targets are destructured against tuple/list literal elements
  (recursively), or against compile-time constant sequences, without mutating
  `converter.scope` yet so all element expressions can be resolved against the
  pre-loop scope before loop target bindings are applied.

  Args:
    converter: The active `CloverConverter`.
    target: The loop target (`ast.Name`, `ast.Tuple`, or `ast.List`).
    value: The element expression to bind.
    loc: The loop's location, for diagnostics.

  Returns:
    A list of `(name, resolved_node)` bindings to apply for this iteration.

  Raises:
    ValueError: If `target` cannot be bound to `value`.
  """
  # Like the rest of this module, drives the converter's internals.
  # pylint: disable=protected-access
  match target:
    case ast.Name(id=name):
      resolved = converter._visit_node(value)
      if resolved.type.is_unresolved():
        raise ValueError(
            'Cannot infer element type of empty list literal; add a type'
            f' annotation @ {converter._get_location(value)}'
        )
      if (
          resolved.value is None
          and not resolved.is_constant
          and not isinstance(
              resolved.type,
              (
                  types_mod.FunctionType,
                  types_mod.ImportType,
                  types_mod.TypeMetaType,
              ),
          )
      ):
        raise ValueError(
            f'Cannot bind non-constant {type(value).__name__} to single loop'
            f' target `{name}`; unpack its elements instead @'
            f' {converter._get_location(value)}'
        )
      return [(name, resolved)]
    case ast.Tuple(elts=targets) | ast.List(elts=targets):
      if isinstance(value, (ast.Tuple, ast.List)):
        if len(targets) != len(value.elts):
          raise ValueError(
              f'Cannot unpack {len(value.elts)} values into {len(targets)}'
              f' targets @ {converter._get_location(value)}'
          )
        bindings: list[tuple[str, scope_mod.ResolvedNode]] = []
        for sub_target, sub_value in zip(targets, value.elts):
          bindings.extend(
              resolve_loop_target(converter, sub_target, sub_value, loc)
          )
        return bindings
      resolved = converter._visit_node(value)
      if not resolved.is_constant:
        raise ValueError(
            f'Cannot unpack runtime value of type {resolved.type} into'
            f' {type(target).__name__}; use a tuple or list literal @'
            f' {converter._get_location(value)}'
        )
      return _resolve_constant_destructuring(
          converter, target, resolved.constant_value, loc
      )
    case _:
      raise ValueError(
          f'Unsupported target type for loop: {type(target).__name__} @'
          f' {converter._get_location(target)}'
      )


@contextlib.contextmanager
def staging_block(loc: ir.Location) -> Iterator[ir.Block]:
  """Creates a temporary staging block and erases its parent op on exit."""
  dummy_op = create_staging_op(num_regions=1, loc=loc)
  try:
    yield dummy_op.regions[0].blocks.append()
  finally:
    dummy_op.erase()
