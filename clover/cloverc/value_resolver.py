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

"""Value resolution and localization utilities for CloverC."""

import ast
from collections.abc import Callable
import dataclasses
from typing import Any, Literal, cast

from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import ast_utils
from clover.cloverc import ir_utils
from clover.cloverc import scope as scope_mod
from mlir import ir


def materialize_symbol_value(
    resolved_node: scope_mod.ResolvedNode, loc: ir.Location
) -> ir.Value:
  """Returns the SSA value for `resolved_node`, unwrapping optionals."""
  assert isinstance(
      resolved_node.value, (ir.Value, ir.OpView)
  ), f'Expected SSA value, got {type(resolved_node.value)}'
  value = ir_utils.as_value(resolved_node.value)
  assert isinstance(value, ir.Value), f'Expected ir.Value, got {type(value)}'
  resolved_type = resolved_node.type
  # `update_type` narrows `resolved_node.type` in the symbol table (from
  # `OptionalType(T)` to `T` after an `is not None` check) without eagerly
  # unwrapping `resolved_node.value`. When the underlying MLIR SSA value
  # still has `!clover.optional<T>` type (`value.type`) while the symbol's
  # Clover type (`resolved_type`) has been narrowed to `T`, extract the
  # inner value via `clover.get_instance_member(..., "value")`.
  if types_mod.OptionalType.matches(str(value.type)) and not isinstance(
      resolved_type, types_mod.OptionalType
  ):
    value = clover_ops.get_instance_member(
        value=value,
        member_name=ir.StringAttr.get('value'),
        result=resolved_type.to_mlir_type(),
        loc=loc,
    )
    if isinstance(resolved_type, types_mod.IntegerType):
      value, _ = widen_integer_to_default(value, resolved_type, loc)
  return value


@dataclasses.dataclass(frozen=True)
class NamedConstant:
  node: scope_mod.ResolvedNode
  kind: Literal['class', 'imported', 'module']


_AST_CONSTANT_GETTERS: dict[type[Any], Callable[[ast.AST], Any]] = {
    int: ast_utils.get_constant_int_value,
    bool: ast_utils.get_constant_bool_value,
    str: ast_utils.get_constant_str_value,
}


def _scalar_constant_value(
    node: ast.AST,
    scope: scope_mod.Scope | None,
    py_type: type[Any],
) -> Any | None:
  """Extracts a scalar constant value from an AST literal or named constant."""
  if (val := _AST_CONSTANT_GETTERS[py_type](node)) is not None:
    return val
  if (named := lookup_named_constant(node, scope)) is not None:
    val = ir_utils.get_constant_value(named.node)
    if isinstance(val, py_type) and not (
        py_type is int and isinstance(val, bool)
    ):
      return val
  return None


def _emit_constant(
    node: ast.AST,
    value: Any,
    target_type: types_mod.Type,
    loc: ir.Location,
    resolve_cb: scope_mod.ResolveNodeCallback | None = None,
) -> tuple[ir.Value, types_mod.Type]:
  """Emits an IR constant for `value` and calls `resolve_cb`."""
  val = ir_utils.as_value(ir_utils.emit_constant(value, target_type, loc=loc))
  if resolve_cb is not None:
    resolve_cb(node, val, target_type, constant_value=value)
  return val, target_type


def _coerce_symbol_fast_path(
    node: ast.AST,
    target_type: types_mod.Type,
    loc: ir.Location,
    scope: scope_mod.Scope | None,
    resolve_cb: scope_mod.ResolveNodeCallback | None,
) -> tuple[ir.Value, types_mod.Type] | None:
  """Fast path for `ast.Name` matching `target_type` in `scope`."""
  if scope is None or not isinstance(node, ast.Name):
    return None
  try:
    resolved = scope.get_symbol(node.id)
  except ValueError:
    return None
  in_nested = scope.parent not in (None, scope.get_root_scope())
  if (scope.is_module_scope(node.id) and in_nested) or (
      resolved.type != target_type
  ):
    return None
  val = materialize_symbol_value(resolved, loc)
  if resolve_cb is not None:
    resolve_cb(node, val, target_type, constant_value=resolved.constant_value)
  return val, target_type


def _coerce_int(
    node: ast.AST,
    target_type: types_mod.IntegerType,
    loc_str: str,
    loc: ir.Location,
    scope: scope_mod.Scope | None,
    resolve_cb: scope_mod.ResolveNodeCallback | None,
) -> tuple[ir.Value, types_mod.Type] | None:
  """Coerces an integer constant."""
  if (val := _scalar_constant_value(node, scope, int)) is None:
    return None
  if not target_type.check_range(val):
    raise ValueError(
        f'Constant value {val} out of range for type {target_type} @ {loc_str}'
    )
  return _emit_constant(node, val, target_type, loc, resolve_cb)


def _coerce_bool(
    node: ast.AST,
    target_type: types_mod.BoolType,
    loc: ir.Location,
    scope: scope_mod.Scope | None,
    resolve_cb: scope_mod.ResolveNodeCallback | None,
) -> tuple[ir.Value, types_mod.Type] | None:
  """Coerces a boolean constant."""
  if (val := _scalar_constant_value(node, scope, bool)) is None:
    return None
  return _emit_constant(node, val, target_type, loc, resolve_cb)


def _coerce_str(
    node: ast.AST,
    target_type: types_mod.StringType,
    loc: ir.Location,
    scope: scope_mod.Scope | None,
    resolve_cb: scope_mod.ResolveNodeCallback | None,
) -> tuple[ir.Value, types_mod.Type] | None:
  """Coerces a string constant."""
  if (val := _scalar_constant_value(node, scope, str)) is None:
    return None
  if target_type.values and val not in target_type.values:
    return None
  return _emit_constant(node, val, target_type, loc, resolve_cb)


def _coerce_none(
    node: ast.AST,
    target_type: types_mod.OptionalType | types_mod.NoneType,
    loc: ir.Location,
    resolve_cb: scope_mod.ResolveNodeCallback | None,
) -> tuple[ir.Value, types_mod.Type] | None:
  """Coerces a `None` literal for `NoneType` and `OptionalType`."""
  if isinstance(node, ast.Constant) and node.value is None:
    return _emit_constant(node, None, target_type, loc, resolve_cb)
  return None


def _coerce_list(
    node: ast.AST,
    target_type: types_mod.ListType,
    loc_str: str,
    loc: ir.Location,
    scope: scope_mod.Scope | None,
    resolve_cb: scope_mod.ResolveNodeCallback | None,
) -> tuple[ir.Value, types_mod.Type] | None:
  """Coerces a list literal or named list constant."""
  if isinstance(node, ast.List):
    elts: list[ir.Value] = []
    for elt in node.elts:
      coerced = coerce_constant(
          elt, target_type.element_type, loc_str, loc, scope, resolve_cb
      )
      if coerced is None:
        return None
      elts.append(coerced[0])
    val = ir_utils.as_value(
        clover_ops.list(
            result=target_type.to_mlir_type(), elements=elts, loc=loc
        )
    )
    if resolve_cb is not None:
      resolve_cb(node, val, target_type)
    return val, target_type
  named = lookup_named_constant(node, scope)
  if (
      named is not None
      and target_type.describes(named.node.type)
      and isinstance(named.node.value, (ir.Value, ir.OpView))
      and (localized := try_localize_value(named.node.value, loc)) is not None
  ):
    if resolve_cb is not None:
      resolve_cb(
          node,
          localized,
          target_type,
          constant_value=named.node.constant_value,
      )
    return localized, target_type
  return None


def coerce_constant(
    node: ast.AST,
    target_type: types_mod.Type,
    loc_str: str,
    loc: ir.Location,
    scope: scope_mod.Scope | None = None,
    resolve_cb: scope_mod.ResolveNodeCallback | None = None,
) -> tuple[ir.Value, types_mod.Type] | None:
  """Attempts to coerce an AST constant node to the given target Clover type."""
  if (
      fast := _coerce_symbol_fast_path(
          node, target_type, loc, scope, resolve_cb
      )
  ) is not None:
    return fast
  match target_type:
    case types_mod.IntegerType():
      return _coerce_int(node, target_type, loc_str, loc, scope, resolve_cb)
    case types_mod.BoolType():
      return _coerce_bool(node, target_type, loc, scope, resolve_cb)
    case types_mod.ListType():
      return _coerce_list(node, target_type, loc_str, loc, scope, resolve_cb)
    case types_mod.StringType():
      return _coerce_str(node, target_type, loc, scope, resolve_cb)
    case types_mod.OptionalType() | types_mod.NoneType():
      return _coerce_none(node, target_type, loc, resolve_cb)
  return None


def _rematerialize_get_global_symbol(
    op: ir.Operation, val: ir.Value, loc: ir.Location
) -> ir.Value:
  """Re-emits a `clover.get_global_symbol` operation at `loc`."""
  sym_op = clover_ops.get_global_symbol(
      result=val.type,
      name=cast(ir.FlatSymbolRefAttr, op.attributes['name']),
      loc=loc,
  )
  return ir_utils.as_value(sym_op)


def _rematerialize_get_scoped_member(
    op: ir.Operation, val: ir.Value, loc: ir.Location
) -> ir.Value:
  """Re-emits a `clover.get_scoped_member` op and receiver at `loc`."""
  assert len(op.operands) == 1, 'Expected single operand'
  receiver = localize_value(op.operands[0], loc)
  member_op = clover_ops.get_scoped_member(
      value=receiver,
      member_name=cast(ir.StringAttr, op.attributes['member_name']),
      result=val.type,
      loc=loc,
  )
  return ir_utils.as_value(member_op)


def _rematerialize_list(
    op: ir.Operation, val: ir.Value, loc: ir.Location
) -> ir.Value:
  """Re-emits a `clover.list` operation and its elements at `loc`."""
  elements = [localize_value(operand, loc) for operand in op.operands]
  return ir_utils.as_value(
      clover_ops.list(result=val.type, elements=elements, loc=loc)
  )


def _rematerialize_literal(
    op: ir.Operation, val: ir.Value, loc: ir.Location
) -> ir.Value:
  """Re-emits a `clover.literal` operation at `loc`."""
  return ir_utils.as_value(
      clover_ops.literal(value=op.attributes['value'], result=val.type, loc=loc)
  )


_REMATERIALIZERS: dict[
    str, Callable[[ir.Operation, ir.Value, ir.Location], ir.Value]
] = {
    'clover.get_global_symbol': _rematerialize_get_global_symbol,
    'clover.get_scoped_member': _rematerialize_get_scoped_member,
    'clover.list': _rematerialize_list,
    'clover.literal': _rematerialize_literal,
}


def can_localize_value(val: ir.Value | ir.OpView | None) -> bool:
  """Returns True if `val` is a static op tree `localize_value` can re-emit."""
  op = ir_utils.get_operation(val)
  if not isinstance(op, ir.Operation) or op.name not in _REMATERIALIZERS:
    return False
  return all(can_localize_value(operand) for operand in op.operands)


def is_compile_time_constant_node(node: scope_mod.ResolvedNode) -> bool:
  """Returns True if `node` represents a compile-time constant value."""
  return (
      ir_utils.is_constant(node)
      or (
          isinstance(node.value, (ir.Value, ir.OpView))
          and can_localize_value(node.value)
      )
      or (isinstance(node.type, types_mod.TypeMetaType) and node.value is None)
  )


def localize_value(val: ir.Value, loc: ir.Location) -> ir.Value:
  """Localizes module-level static ops to satisfy MLIR dominance rules."""
  op = ir_utils.get_operation(val)
  if not isinstance(op, ir.Operation):
    raise ValueError(
        f'Value is not defined by an operation, cannot localize: {val}'
    )
  rematerializer = _REMATERIALIZERS.get(op.name)
  if rematerializer is None:
    raise ValueError(f'Cannot localize module-level value defined by {op.name}')
  return rematerializer(op, val, loc)


def lookup_class_constant(
    node: ast.AST, scope: scope_mod.Scope | None
) -> scope_mod.ResolvedNode | None:
  """Returns the class constant `ResolvedNode` if `node` is `<self>.<CONST>`."""
  if (
      scope is None
      or not isinstance(node, ast.Attribute)
      or not isinstance(node.value, ast.Name)
  ):
    return None
  try:
    base_sym = scope.get_symbol(node.value.id)
  except ValueError:
    return None
  return scope.lookup_class_constant(base_sym.type, node.attr)


def _extract_attribute_chain(node: ast.Attribute) -> list[str] | None:
  """Returns the dotted name chain of `a.b.c` as ['a', 'b', 'c'], or None."""
  curr: ast.AST = node
  chain: list[str] = []
  while isinstance(curr, ast.Attribute):
    chain.append(curr.attr)
    curr = curr.value
  if isinstance(curr, ast.Name):
    return [curr.id, *reversed(chain)]
  return None


def lookup_imported_constant(
    node: ast.AST, scope: scope_mod.Scope | None
) -> scope_mod.ResolvedNode | None:
  """Returns imported constant ResolvedNode for `<mod>.<CONST>`."""
  if scope is None or not isinstance(node, ast.Attribute):
    return None
  chain = _extract_attribute_chain(node)
  if chain is None or len(chain) < 2:
    return None
  try:
    if not isinstance(scope.get_symbol(chain[0]).type, types_mod.ImportType):
      return None
  except ValueError:
    return None
  sym = scope_mod.resolve_imported_member(
      scope, types_mod.ModulePath(chain[:-1]), chain[-1]
  )
  if sym is not None and not isinstance(
      sym.type, (types_mod.FunctionType, types_mod.ImportType)
  ):
    return sym
  return None


def lookup_named_constant(
    node: ast.AST,
    scope: scope_mod.Scope | None,
) -> NamedConstant | None:
  """Looks up a named constant across class, imported, and module sources."""
  if scope is None:
    return None
  if isinstance(node, ast.Attribute):
    if (c := lookup_class_constant(node, scope)) is not None:
      return NamedConstant(c, 'class')
    if (c := lookup_imported_constant(node, scope)) is not None:
      return NamedConstant(c, 'imported')
  elif isinstance(node, ast.Name):
    try:
      sym = scope.get_symbol(node.id)
      if sym.is_constant or ir_utils.is_constant(sym):
        return NamedConstant(sym, 'module')
    except (ValueError, AttributeError):
      pass
  return None


def resolve_complex_type(
    slice_node: ast.expr,
    loc_str: str,
    scope: scope_mod.Scope,
    visit_node_cb: Callable[[ast.AST], scope_mod.ResolvedNode],
) -> types_mod.ComplexType:
  """Resolves and validates the element type of a `complex[T]` expression."""
  element_type = resolve_annotation(
      annot=slice_node,
      kind='Complex element type',
      loc_str=loc_str,
      scope=scope,
      visit_node_cb=visit_node_cb,
  )
  if not (
      (
          isinstance(element_type, types_mod.FloatType)
          and element_type.fmt is not None
      )
      or (
          isinstance(element_type, types_mod.IntegerType)
          and element_type.width is not None
      )
  ):
    raise ValueError(
        'Complex element type must be a concrete float or integer type, got'
        f' {element_type} @ {loc_str}'
    )
  return types_mod.ComplexType(element_type)


def resolve_annotation(
    annot: ast.expr,
    kind: str,
    loc_str: str,
    scope: scope_mod.Scope,
    visit_node_cb: Callable[[ast.AST], scope_mod.ResolvedNode],
) -> types_mod.Type:
  """Resolves an AST annotation expression into a Clover Type.

  Args:
    annot: The AST annotation expression to resolve.
    kind: Description of what is being annotated (used for errors).
    loc_str: Location string for error reporting.
    scope: The current resolution scope.
    visit_node_cb: Callback to visit AST node and get its ResolvedNode.

  Returns:
    The resolved Clover Type.
  """
  if isinstance(annot, ast.Name):
    arg_type = scope.get_type(annot.id)
  elif (
      isinstance(annot, ast.Subscript)
      and isinstance(annot.value, ast.Name)
      and annot.value.id == 'complex'
  ):
    arg_type = resolve_complex_type(annot.slice, loc_str, scope, visit_node_cb)
  elif (
      isinstance(annot, ast.Subscript)
      and isinstance(annot.value, ast.Name)
      and annot.value.id == 'value'
  ):
    if isinstance(annot.slice, (ast.Tuple, ast.Slice)):
      raise ValueError(
          f'value[...] expects a single type argument @ {loc_str}'
      )
    inner_type = resolve_annotation(
        annot=annot.slice,
        kind='Value inner type',
        loc_str=loc_str,
        scope=scope,
        visit_node_cb=visit_node_cb,
    )
    try:
      arg_type = types_mod.ValueType(inner_type)
    except ValueError as e:
      raise ValueError(f'{e} @ {loc_str}') from e
  else:
    annotated_node = visit_node_cb(annot)
    annotated_type = annotated_node.type
    if isinstance(annotated_type, types_mod.TypeMetaType):
      arg_type = annotated_type.represented_type
    else:
      raise ValueError(
          f'{kind} annotation must be a type, got {annotated_type} @ {loc_str}'
      )
  if arg_type is None:
    raise ValueError(f'{kind} has an invalid type annotation @ {loc_str}')
  return arg_type


def resolve_global_list(
    name: str,
    elem_type: types_mod.Type,
    loc: ir.Location,
    scope: scope_mod.Scope,
    context: str = 'In operator',
) -> tuple[list[ir.Value], types_mod.Type]:
  """Resolves a module/global list symbol to its elements and type.

  Clover unrolls list containment expressions (`x in MY_GLOBAL_LIST`) at compile
  time into chained disjunctions (`(x == E1) or (x == E2) ...`) because
  downstream verification backends (Z3, C++ emitters) require individual scalar
  SSA operands rather than opaque container objects.

  Because the list operands were defined at module/global scope, their
  operations
  must be localized (re-emitted) into the current basic block to ensure valid
  MLIR dominance when building function-level expressions.

  Args:
    name: The name of the global list symbol.
    elem_type: The expected element type.
    loc: Source location for error reporting and localized operations.
    scope: Current symbol resolution scope.
    context: Name of the construct being compiled, used in diagnostics. Other
      callers besides `in` unroll static lists too (`all()`, `any()`), and a
      message naming the wrong construct is actively misleading.

  Returns:
    A tuple of (list of localized element ir.Values, element type).
  """
  module_scope = scope.get_module_scope()
  original_node = module_scope.get_symbol(name)
  original_val = original_node.value
  if ir_utils.defining_op_name(original_val) != 'clover.list':
    raise ValueError(
        f'Global symbol {name} is not a static list, cannot use with'
        f' {context} @ {loc}'
    )
  op = cast(ir.Operation, ir_utils.get_operation(original_val))
  return [localize_value(operand, loc) for operand in op.operands], elem_type


def resolve_local_list(
    name: str,
    resolved_node: scope_mod.ResolvedNode,
    elem_type: types_mod.Type,
    loc: ir.Location,
    context: str = 'In operator',
) -> tuple[list[ir.Value], types_mod.Type]:
  """Resolves a list symbol declared in a local scope to its elements and type.

  The local-scope counterpart to resolve_global_list. Unlike global lists, local
  list elements already reside within the current function's scope and basic
  block hierarchy, so their SSA values can be directly referenced without
  re-emitting / localizing them.

  Clover unrolls list containment expressions (`x in my_local_list`) at compile
  time into chained disjunctions (`(x == E1) or (x == E2) ...`) because
  downstream verification backends (Z3, C++ emitters) require individual scalar
  SSA operands rather than opaque container objects.

  Args:
    name: The name of the list symbol.
    resolved_node: The resolved node of the list symbol.
    elem_type: The type of the list elements.
    loc: The location of the list symbol.
    context: Name of the construct being compiled, used in diagnostics.

  Returns:
    A tuple of the list elements and their common element type.
  """
  val = resolved_node.value
  if ir_utils.defining_op_name(val) == 'clover.list':
    op = cast(ir.Operation, ir_utils.get_operation(val))
    return list(op.operands), elem_type
  else:
    raise ValueError(
        f'Local variable {name} is not a static list (defined by clover.list),'
        f' dynamic lists are unsupported for {context} @ {loc}'
    )


def resolve_list_elements_and_type(
    comparator: ast.expr,
    lhs_type: types_mod.Type,
    loc: ir.Location,
    scope: scope_mod.Scope,
    visit_node_cb: Callable[[ast.AST], scope_mod.ResolvedNode],
    context: str = 'In operator',
) -> tuple[list[ir.Value], types_mod.Type]:
  """Resolves RHS list elements and element type for list containment.

  In Python AST, `ast.Compare(left, ops, comparators)` represents comparisons
  where `comparators` contains the RHS expressions (e.g. in `x in [A, B, C]`,
  the RHS comparator is the list expression or symbol).

  Clover unrolls list containment (`x in [A, B, C]` -> `(x == A) or (x == B) or
  (x == C)`) at compile time because downstream verification backends (such as
  the Z3 and C++ emitters) require individual scalar SSA operands rather than
  opaque container objects.

  This function inspects the RHS comparator (which may be a literal list AST
  node or a named list symbol in scope). For named symbols, it distinguishes
  between global list symbols (which must be localized / re-emitted into the
  current function block) and local list symbols.

  Args:
    comparator: The RHS AST expression from `ast.Compare.comparators`.
    lhs_type: The Clover type of the LHS expression being compared.
    loc: The source location for error reporting and generated operations.
    scope: The current symbol resolution scope.
    visit_node_cb: Callback to visit child AST nodes and return their
      ResolvedNode.
    context: Name of the construct being compiled, used in diagnostics. `in` is
      no longer the only caller -- `all()` and `any()` unroll static lists the
      same way -- so the message has to name the real construct.

  Returns:
    A tuple of (list of element ir.Values, common element types.Type).
  """
  if isinstance(comparator, (ast.List, ast.Tuple, ast.Set)):
    if not comparator.elts:
      return [], lhs_type

    raw_elts: list[tuple[ast.expr, ir.Value | None, types_mod.Type]] = []
    for elt in comparator.elts:
      if (
          isinstance(lhs_type, types_mod.StringType)
          and lhs_type.values
          and (coerced := coerce_constant(elt, lhs_type, str(loc), loc, scope))
          is not None
      ):
        raw_elts.append((elt, coerced[0], coerced[1]))
        continue
      resolved_elt = visit_node_cb(elt)
      val = cast(ir.Value | None, resolved_elt.value)
      value_type = resolved_elt.type
      assert value_type is not None
      raw_elts.append((elt, val, value_type))

    kind = (
        'tuple'
        if isinstance(comparator, ast.Tuple)
        else ('set' if isinstance(comparator, ast.Set) else 'list')
    )

    common_type = raw_elts[0][2]
    for _, _, t in raw_elts[1:]:
      try:
        common_type = types_mod.compute_lub(common_type, t)
      except ValueError as ex:
        raise ValueError(
            f'Type mismatch in {kind}: {common_type} vs {t} @ {loc}'
        ) from ex

    if common_type.is_unresolved():
      raise ValueError(
          'Cannot infer element type of empty list literal in comparison;'
          f' add a type annotation @ {loc}'
      )

    vals: list[ir.Value] = []
    for elt, val, _ in raw_elts:
      if val is None:
        coerced = coerce_constant(elt, common_type, str(loc), loc, scope)
        if coerced is None:
          raise ValueError(
              'Cannot infer element type of empty list literal; add a type'
              f' annotation @ {loc}'
          )
        val, _ = coerced
      vals.append(val)
    return vals, common_type

  elif isinstance(comparator, ast.Name):
    name = comparator.id
    resolved_node = scope.get_symbol(name)
    if not isinstance(resolved_node.type, types_mod.ListType):
      raise ValueError(
          f'{context} requires a list type, but got {resolved_node.type} @'
          f' {loc}'
      )
    elem_type = resolved_node.type.element_type
    is_global = (
        scope.is_module_scope(name) and scope is not scope.get_module_scope()
    ) or (
        ir_utils.defining_op_name(resolved_node.value)
        == 'clover.get_global_symbol'
    )
    if is_global:
      return resolve_global_list(name, elem_type, loc, scope, context)
    return resolve_local_list(name, resolved_node, elem_type, loc, context)
  elif (
      isinstance(comparator, ast.Attribute)
      and (named_const := lookup_named_constant(comparator, scope)) is not None
  ):
    const_node = named_const.node
    if not isinstance(const_node.type, types_mod.ListType):
      raise ValueError(
          f'{context} requires a list type, but got {const_node.type} @ {loc}'
      )
    if ir_utils.defining_op_name(const_node.value) != 'clover.list':
      raise ValueError(
          f'{named_const.kind.capitalize()} constant {comparator.attr} is not a'
          f' static list, cannot use with {context} @ {loc}'
      )
    op = cast(ir.Operation, ir_utils.get_operation(const_node.value))
    return (
        [localize_value(operand, loc) for operand in op.operands],
        const_node.type.element_type,
    )
  else:
    raise ValueError(
        f'Unsupported operand for {context}: {type(comparator)}. Only a list'
        f' literal or a statically-known list symbol can be unrolled @ {loc}'
    )


def static_list_length(
    value: ir.Value | None,
    scope: scope_mod.Scope,
    resolved_node: scope_mod.ResolvedNode | None = None,
) -> int | None:
  """Returns the compile-time length of a list value, if it has one.

  A list whose length is known at compile time can be indexed with a Python
  negative index and bounds-checked by the compiler. A list whose length is
  not -- a tensor's `shape`, say, or a function parameter -- can be neither,
  and the caller has to fall back to computing the index from `len()`.

  Args:
    value: The SSA value holding the list, if there is one.
    scope: The current symbol resolution scope, used to look through a reference
      to a module-scope list.
    resolved_node: Optional `ResolvedNode` for the base expression, used when a
      compile-time constant list is produced by an operation other than
      `clover.list` (such as a `clover.slice` of a constant list).

  Returns:
    The number of elements, or None if the length is only known at runtime.
  """
  op = ir_utils.get_operation(value)
  if isinstance(op, ir.Operation):
    if op.name == 'clover.list':
      return len(op.operands)
    if op.name == 'clover.get_global_symbol':
      name = cast(ir.FlatSymbolRefAttr, op.attributes['name']).value
      try:
        global_node = scope.get_module_scope().get_symbol(name)
      except ValueError:
        return None
      return static_list_length(
          cast(ir.Value | None, global_node.value), scope, global_node
      )
  if (
      resolved_node is not None
      and resolved_node.is_constant
      and isinstance(resolved_node.constant_value, list)
  ):
    return len(resolved_node.constant_value)
  return None


def coerce_struct_value(
    val: ir.Value,
    target_type: types_mod.Type,
    scope: scope_mod.Scope,
    loc: ir.Location,
    *,
    narrowed_type: types_mod.Type | None = None,
) -> ir.Value:
  """Coerces a struct, `ValueType`, or narrowed runtime SSA value if needed.

  Uses formal `StructType` hierarchy queries (`is_subtype_of`) rather than raw
  IR-type comparisons to emit `clover.cast` for:
  - Upcasts from a subtype to an ancestor struct (e.g. `tensor` -> `shaped`, or
    `value[tensor]` -> `value[shaped]`).
  - Narrowed downcasts from an ancestor struct to a subtype (e.g. `shaped` ->
    `tensor` or `value[shaped]` -> `value[tensor]` after
    `isinstance(x.type, tensor)`).
  - Widening any `ValueType` (e.g. `value[tensor]` or `value[runtime_type]`)
    to `value[Any]` (`!clover.value<!clover.clover_type<ANY>>`).
  - Narrowing `!clover.runtime_type` / `!clover.value<!clover.runtime_type>` /
    `!clover.value<!clover.clover_type<ANY>>` SSA values to a concrete
    `StructType` or scalar `ValueType`. When `narrowed_type` is a strict
    subtype of `target_type` (e.g. a `tensor`-narrowed runtime value passed to
    a `value[shaped]` helper parameter), emits a two-step cast
    (`runtime_type -> narrowed_type -> target_type`) so downstream analyzers see
    the static upcast rather than direct supertype narrowing.

  Non-struct, non-`ValueType` targets (e.g. `Any`, primitives, lists, optionals)
  are returned unchanged.

  Args:
    val: The SSA value to coerce.
    target_type: The expected Clover type at the call, return, or assignment
      boundary.
    scope: The active scope used to resolve declared struct hierarchies.
    loc: MLIR location used for emitted `clover.cast` ops and diagnostics.
    narrowed_type: Optional narrowed Clover type of `val` in the current scope
      (used to preserve subtype narrowing before upcasting to an ancestor
      struct).

  Returns:
    `val` if its SSA type already matches `target_type`, or the result of an
    emitted `clover.cast` op.

  Raises:
    ValueError: If `target_type` is a `ValueType` and `val`'s SSA type is not a
      compatible `ValueType`, or if `target_type` is a struct and `val`'s SSA
      type is neither a compatible runtime/any type nor related to `target_type`
      in the struct hierarchy.
  """

  def _resolve_struct(t: types_mod.Type) -> types_mod.Type:
    if isinstance(t, types_mod.TypeRef) and scope.has_type(t.name_val):
      return scope.get_type(t.name_val)
    if isinstance(t, types_mod.StructType) and scope.has_type(t.mnemonic()):
      return scope.get_type(t.mnemonic())
    return t

  def _coerce_struct_hierarchy(
      ssa_inner: types_mod.Type,
      resolved_target: types_mod.StructType,
      narrowed_inner: types_mod.Type | None,
      *,
      raw_ssa_type: types_mod.Type,
      wrap_in_value: bool,
  ) -> ir.Value:
    def _wrap(t: types_mod.Type) -> types_mod.Type:
      return types_mod.ValueType(t) if wrap_in_value else t

    if isinstance(ssa_inner, types_mod.StructType):
      ssa_name = ssa_inner.mnemonic()
    elif isinstance(ssa_inner, types_mod.TypeRef):
      ssa_name = ssa_inner.name_val
    else:
      ssa_name = None
    if ssa_name == resolved_target.mnemonic():
      return val

    can_cast = isinstance(
        ssa_inner, (types_mod.RuntimeType, types_mod.AnyType)
    ) or (
        isinstance(ssa_inner, types_mod.StructType)
        and (
            ssa_inner.is_subtype_of(resolved_target)
            or resolved_target.is_subtype_of(ssa_inner)
        )
    )
    if not can_cast:
      raise ValueError(
          f'Cannot coerce SSA value of type {raw_ssa_type} to'
          f' {_wrap(resolved_target)} @ {loc}'
      )
    resolved_narrowed = (
        _resolve_struct(narrowed_inner) if narrowed_inner is not None else None
    )
    current = val
    if (
        isinstance(ssa_inner, (types_mod.RuntimeType, types_mod.AnyType))
        and isinstance(resolved_narrowed, types_mod.StructType)
        and resolved_narrowed.mnemonic() != resolved_target.mnemonic()
        and resolved_narrowed.is_subtype_of(resolved_target)
    ):
      current = ir_utils.as_value(
          clover_ops.cast(
              result=_wrap(resolved_narrowed).to_mlir_type(),
              input=current,
              loc=loc,
          )
      )
    return ir_utils.as_value(
        clover_ops.cast(
            result=_wrap(resolved_target).to_mlir_type(),
            input=current,
            loc=loc,
        )
    )

  if isinstance(target_type, types_mod.ValueType):
    ssa_val_type = types_mod.parse_clover_type(str(val.type))
    if not isinstance(ssa_val_type, types_mod.ValueType):
      raise ValueError(
          f'Cannot coerce non-ValueType {ssa_val_type} to {target_type} @ {loc}'
      )
    resolved_target_inner = _resolve_struct(target_type.inner_type)
    if not isinstance(resolved_target_inner, types_mod.StructType):
      target_mlir = target_type.to_mlir_type()
      if str(val.type) == str(target_mlir):
        return val
      if not isinstance(resolved_target_inner, types_mod.RuntimeType) and (
          isinstance(
              ssa_val_type.inner_type,
              (types_mod.RuntimeType, types_mod.AnyType),
          )
          or target_type.describes(ssa_val_type)
          or (
              isinstance(narrowed_type, types_mod.ValueType)
              and target_type.describes(narrowed_type)
          )
      ):
        return ir_utils.as_value(
            clover_ops.cast(
                result=target_mlir,
                input=val,
                loc=loc,
            )
        )
      raise ValueError(
          f'Cannot coerce SSA value of type {ssa_val_type} to {target_type} @'
          f' {loc}'
      )
    return _coerce_struct_hierarchy(
        _resolve_struct(ssa_val_type.inner_type),
        resolved_target_inner,
        narrowed_type.inner_type
        if isinstance(narrowed_type, types_mod.ValueType)
        else None,
        raw_ssa_type=ssa_val_type,
        wrap_in_value=True,
    )

  resolved_target = _resolve_struct(target_type)
  if not isinstance(resolved_target, types_mod.StructType):
    return val

  ssa_type = _resolve_struct(types_mod.parse_clover_type(str(val.type)))
  return _coerce_struct_hierarchy(
      ssa_type,
      resolved_target,
      narrowed_type,
      raw_ssa_type=ssa_type,
      wrap_in_value=False,
  )


def try_localize_value(
    val: ir.Value | ir.OpView | None, loc: ir.Location
) -> ir.Value | None:
  """Localizes `val` into the current basic block if static, or returns None."""
  if val is None or not can_localize_value(val):
    return None
  return localize_value(ir_utils.as_value(val), loc)


def widen_integer_to_default(
    val: ir.Value,
    int_type: types_mod.IntegerType,
    loc: ir.Location,
) -> tuple[ir.Value, types_mod.IntegerType]:
  """Widens an integer SSA value to `DEFAULT_INT_TYPE` via `clover.cast`.

  Struct declarations (`clover.declare_struct`), member accesses
  (`clover.get_instance_member`), function signatures, and typed literals
  preserve the exact declared integer type (`i32`, `ui32`, `i64`, etc.) so
  backends retain full type and bit-width information about the original format.
  `cloverc` immediately widens any scalar integer SSA value narrower than 64
  bits (plus signless `i64`) to `DEFAULT_INT_TYPE` (`si64`) at its creation
  boundary so all downstream expressions operate uniformly on `si64` without
  per-operator type unification.

  Args:
    val: The integer SSA value to widen.
    int_type: The Clover `IntegerType` of `val`.
    loc: MLIR location used for emitted `clover.cast` ops and diagnostics.

  Returns:
    A `(widened_value, DEFAULT_INT_TYPE)` tuple.

  Raises:
    ValueError: If `int_type` has a 64-bit unsigned type (`ui64`) that cannot
      be represented in `si64` without wrapping.
  """
  concrete_type = int_type.concretize()
  target_type = types_mod.DEFAULT_INT_TYPE
  if concrete_type == target_type:
    return val, target_type
  if (
      concrete_type.width is not None
      and concrete_type.width >= types_mod.DEFAULT_INT_WIDTH
      and concrete_type.is_unsigned
  ):
    raise ValueError(
        f'An operand of type {concrete_type} cannot be widened to'
        f' {target_type}: values above its signed maximum would wrap.'
        ' Clover represents all scalar integer values in expressions as'
        f' {target_type}, and has no wider signed type to use instead @ {loc}'
    )
  widened_val = clover_ops.cast(
      result=target_type.to_mlir_type(), input=val, loc=loc
  )
  return widened_val, target_type
