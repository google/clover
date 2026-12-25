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

"""Sequence lowering for lists, tuples, subscripts, slicing, and membership."""

import ast
from typing import Any, cast

from absl import logging
from clover import clover_attrs
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import ast_utils
from clover.cloverc import comptime_eval
from clover.cloverc import ir_utils
from clover.cloverc import scope as scope_mod
from clover.cloverc import value_resolver
from mlir import ir


def emit_get_element(converter: Any, node: ast.Subscript) -> None:
  """Compiles `sequence[index]` or `sequence[start:stop]` into Clover IR.

  Both compile-time-constant and runtime integer indices are supported.
  When the index is a compile-time constant:
  * If the list's length is also known at compile time (e.g. a list literal,
    a global list constant, or `range(N)`), negative indices are folded to a
    non-negative literal and out-of-range indices are rejected at compile
    time.
  * Otherwise (e.g. a tensor's `shape`), a negative constant index is lowered
    to `sequence[len(sequence) + index]`.

  Runtime integer indices are passed directly to `clover.get_element` for
  bounds enforcement by target backends. Contiguous slices (`xs[start:stop]`
  with step `None` or `1`) lower to `clover.slice`.

  Args:
    converter: The CloverConverter instance.
    node: The `ast.Subscript` node being indexed.

  Raises:
    ValueError: If the base is an unannotated empty list, is not a list, if
      the index/slice bound is non-integer, if a slice specifies a step other
      than 1, or if a constant index is provably out of range.
  """
  loc = converter._get_location(node)
  resolved_base = converter._visit_node(node.value)
  base_type = resolved_base.type
  if base_type.is_unresolved():
    raise ValueError(
        'Cannot infer element type of empty list literal; add a type'
        f' annotation @ {loc}'
    )
  if not isinstance(base_type, types_mod.ListType):
    raise ValueError(
        f'Cannot index a value of type {base_type}: only lists support'
        f' indexing @ {loc}'
    )
  base_value = cast(ir.Value, resolved_base.value)

  if isinstance(node.slice, ast.Slice):
    emit_slice(converter, node, base_value, base_type, resolved_base)
    return

  index_type = types_mod.DEFAULT_INT_TYPE
  const_index = ast_utils.get_constant_int_value(node.slice)
  resolved_slice: scope_mod.ResolvedNode | None = None
  if const_index is None:
    resolved_slice = cast(
        scope_mod.ResolvedNode, converter._visit_node(node.slice)
    )
    if not isinstance(resolved_slice.type, types_mod.IntegerType):
      raise ValueError(
          f'List index must be an integer, got {resolved_slice.type} @ {loc}'
      )
    if (
        resolved_slice.is_constant
        and isinstance(resolved_slice.constant_value, int)
        and not isinstance(resolved_slice.constant_value, bool)
    ):
      const_index = resolved_slice.constant_value

  index_value: ir.Value
  const_elem: object = scope_mod.NOT_CONSTANT
  length = value_resolver.static_list_length(
      base_value, converter.scope, resolved_base
  )
  if const_index is not None:
    if length is not None:
      # Static-length list: fold negative index and bounds-check at compile
      # time.
      normalized = const_index + length if const_index < 0 else const_index
      if not 0 <= normalized < length:
        raise ValueError(
            f'List index {const_index} is out of range for a list of length'
            f' {length} @ {loc}'
        )
      const_elem = comptime_eval.eval_expr(node, converter.resolved_nodes)
      if resolved_slice is None or const_index < 0:
        index_value = ir_utils.emit_int_literal(normalized, loc)
      else:
        index_value = cast(ir.Value, resolved_slice.value)
    elif const_index >= 0:
      # Runtime-length list, non-negative constant index.
      if resolved_slice is None:
        index_value = ir_utils.emit_int_literal(const_index, loc)
      else:
        index_value = cast(ir.Value, resolved_slice.value)
    else:
      # Runtime-length list, negative constant index:
      # lower to len(seq) + index.
      length_value = clover_ops.call(
          result=index_type.to_mlir_type(),
          callee='len',
          args=[base_value],
          loc=loc,
      )
      rhs_val = (
          ir_utils.emit_int_literal(const_index, loc)
          if resolved_slice is None
          else cast(ir.Value, resolved_slice.value)
      )
      index_value = clover_ops.binop(
          result=index_type.to_mlir_type(),
          kind=clover_attrs.BinOpKind.ADD,
          lhs=length_value,
          rhs=rhs_val,
          loc=loc,
      )
  else:
    # Runtime integer index.
    assert resolved_slice is not None
    index_value = cast(ir.Value, resolved_slice.value)

  element_type = base_type.element_type
  elem_val = clover_ops.get_element(
      result=element_type.to_mlir_type(),
      sequence=base_value,
      index=index_value,
      loc=loc,
  )
  if isinstance(element_type, types_mod.IntegerType):
    elem_val, element_type = value_resolver.widen_integer_to_default(
        elem_val, element_type, loc
    )
  converter._resolve_node(
      node,
      elem_val,
      element_type,
      constant_value=const_elem,
  )


def emit_list(converter: Any, node: ast.List) -> None:
  """Visits a list literal."""
  logging.vlog(2, f'visit_List: {ast.dump(node)}')

  # In Clover, all values must be typed, but we don't know the type of an
  # empty list literal without context. An empty list is resolved to
  # UnresolvedListType and must be coerced by an expected type (e.g. annotated
  # assignment or return type).
  if not node.elts:
    converter._resolve_node(
        node, None, types_mod.UnresolvedListType(), constant_value=[]
    )
    return

  raw_elts: list[tuple[ast.expr, ir.Value | None, types_mod.Type]] = []
  resolved_elts: list[scope_mod.ResolvedNode] = []
  for e in node.elts:
    resolved_e = converter._visit_node(e)
    resolved_elts.append(resolved_e)
    e_val = cast(ir.Value | None, resolved_e.value)
    e_type = resolved_e.type
    assert (
        e_type is not None
    ), f'Expected type for node: {ast.dump(e)} @ {converter._get_location(e)}'
    raw_elts.append((e, e_val, e_type))

  if any(r.value is None and not r.type.is_unresolved() for r in resolved_elts):
    constant_value = (
        [r.constant_value for r in resolved_elts]
        if all(r.is_constant for r in resolved_elts)
        else scope_mod.NOT_CONSTANT
    )
    converter._resolve_node(
        node,
        value=None,
        cloverc_type=types_mod.ListType(types_mod.AnyType()),
        constant_value=constant_value,
    )
    return

  for r in resolved_elts:
    if ir_utils.is_non_materializable_type_meta(r):
      raise ValueError(
          f'Abstract type metadata `{r.type}` cannot be placed in a runtime'
          f' list @ {converter._get_location(node)}'
      )

  common_type = raw_elts[0][2]
  for _, _, e_type in raw_elts[1:]:
    try:
      common_type = types_mod.compute_lub(common_type, e_type)
    except ValueError as ex:
      raise ValueError(
          f'Type mismatch in list: {common_type} vs {e_type} @'
          f' {converter._get_location(node)}'
      ) from ex

  clover_type = types_mod.ListType(common_type)
  if clover_type.is_unresolved():
    converter._resolve_node(node, None, clover_type)
    return

  elems: list[ir.Value] = []
  elem_mlir_type = common_type.to_mlir_type()
  for e_node, e_val, e_type in raw_elts:
    if e_val is None:
      coerced = converter._coerce_constant(e_node, common_type)
      if coerced is None:
        raise ValueError(
            'Cannot infer element type of empty list literal; add a type'
            f' annotation @ {converter._get_location(e_node)}'
        )
      e_val, _ = coerced
    elif e_val.type != elem_mlir_type:
      # `compute_lub` widened this element's type (e.g. `si64` to
      # `optional[si64]` for `[1, None]`). Constants can be re-emitted at the
      # wider type; other values cannot, since Clover IR has no op that wraps a
      # value in an optional.
      coerced = converter._coerce_constant(e_node, common_type)
      if coerced is None:
        raise ValueError(
            f'List element of type {e_type} cannot be implicitly widened to'
            f' the list element type {common_type} @'
            f' {converter._get_location(e_node)}'
        )
      e_val, _ = coerced
    elems.append(e_val)

  converter._resolve_node(
      node,
      clover_ops.list(
          result=clover_type.to_mlir_type(),
          elements=elems,
          loc=converter._get_location(node),
      ),
      clover_type,
      constant_value=comptime_eval.eval_expr(node, converter.resolved_nodes),
  )


def emit_runtime_contains(
    converter: Any,
    rhs_expr: ast.expr,
    lhs_expr: ast.expr,
    lhs_val: ir.Value | None,
    lhs_type: types_mod.Type,
    is_not_in: bool,
) -> ir.Value:
  """Emits `clover.contains` (and optional `NOT`) for a runtime list RHS."""
  loc = converter._get_location(rhs_expr)
  bool_type = converter.scope.get_type('bool')
  rhs_node = converter._visit_node(rhs_expr)
  rhs_type = rhs_node.type
  if not isinstance(rhs_type, types_mod.ListType) or rhs_type.is_unresolved():
    raise ValueError(
        f'Unsupported RHS for In operator: expected list, got {rhs_type} @'
        f' {loc}'
    )
  element_type = rhs_type.element_type
  rhs_val = cast(ir.Value, rhs_node.value)

  if lhs_val is None or lhs_type != element_type:
    coerced_lhs = converter._coerce_constant(lhs_expr, element_type)
    if coerced_lhs is not None:
      lhs_val, lhs_type = coerced_lhs

  if lhs_val is None or lhs_type.is_unresolved():
    raise ValueError(f'Cannot resolve LHS operand for In operator @ {loc}')

  if not (
      lhs_type.can_compare_with(element_type)
      or (
          isinstance(lhs_type, types_mod.IntegerType)
          and isinstance(element_type, types_mod.IntegerType)
      )
  ):
    raise ValueError(
        'In operator requires matching operand types, but got'
        f' {lhs_type} and {element_type} @ {loc}'
    )

  contains_val = clover_ops.contains(
      result=bool_type.to_mlir_type(),
      sequence=rhs_val,
      element=lhs_val,
      loc=loc,
  )
  if is_not_in:
    contains_val = clover_ops.unaryop(
        result=bool_type.to_mlir_type(),
        kind=clover_attrs.UnaryOpKind.NOT,
        operand=contains_val,
        loc=loc,
    )
  return contains_val


def emit_slice(
    converter: Any,
    node: ast.Subscript,
    base_value: ir.Value,
    base_type: types_mod.ListType,
    resolved_base: scope_mod.ResolvedNode,
) -> None:
  """Compiles `sequence[start:stop]` into a `clover.slice`."""
  assert isinstance(node.slice, ast.Slice)
  loc = converter._get_location(node)

  if node.slice.step is not None:
    const_step = ast_utils.get_constant_int_value(node.slice.step)
    if const_step is None:
      resolved_step = cast(
          scope_mod.ResolvedNode, converter._visit_node(node.slice.step)
      )
      if not isinstance(resolved_step.type, types_mod.IntegerType):
        raise ValueError(
            f'Slice step must be an integer, got {resolved_step.type} @ {loc}'
        )
      if (
          resolved_step.is_constant
          and isinstance(resolved_step.constant_value, int)
          and not isinstance(resolved_step.constant_value, bool)
      ):
        const_step = resolved_step.constant_value
    if const_step != 1:
      raise ValueError(
          f'Slice step must be omitted or the compile-time constant 1 @ {loc}'
      )

  length = value_resolver.static_list_length(
      base_value, converter.scope, resolved_base
  )
  start_val = resolve_slice_bound(
      converter,
      node.slice.lower,
      base_value=base_value,
      length=length,
      is_upper=False,
      loc=loc,
  )
  stop_val = resolve_slice_bound(
      converter,
      node.slice.upper,
      base_value=base_value,
      length=length,
      is_upper=True,
      loc=loc,
  )
  slice_val = clover_ops.slice(
      result=base_type.to_mlir_type(),
      sequence=base_value,
      start=start_val,
      stop=stop_val,
      loc=loc,
  )
  converter._resolve_node(
      node,
      slice_val,
      base_type,
      constant_value=comptime_eval.eval_expr(node, converter.resolved_nodes),
  )


def emit_subscript(converter: Any, node: ast.Subscript) -> None:
  """Compiles a subscript expression (indexing, slicing, or type annotations)."""
  logging.vlog(2, f'visit_Subscript: {ast.dump(node)}')

  # `complex[T]`, `list[T]`, and `optional[T]` are type expressions, not
  # indexing: the base names a type rather than a value (`value[T]` is parsed
  # directly in `value_resolver.resolve_annotation`). Anything else is an
  # element access.
  if isinstance(node.value, ast.Name):
    base_name = node.value.id
    if base_name == 'complex':
      complex_type = value_resolver.resolve_complex_type(
          slice_node=node.slice,
          loc_str=converter.ctx.get_location_str(node.slice),
          scope=converter.scope,
          visit_node_cb=converter._visit_node,
      )
      clover_type = types_mod.TypeMetaType(complex_type)
      sym_name = complex_type.mnemonic()
      root_scope = converter.scope.get_root_scope()
      if (
          sym_name not in root_scope.types
          and sym_name not in root_scope.symbol_table
      ):
        root_scope.add_type(sym_name, complex_type)
        root_scope.add_symbol(
            sym_name,
            scope_mod.ResolvedNode(value=None, type=clover_type),
        )
        root_scope.dynamic_types.add(sym_name)
      value = clover_ops.get_global_symbol(
          result=clover_type.to_mlir_type(),
          name=ir.FlatSymbolRefAttr.get(sym_name),
          loc=converter._get_location(node),
      )
      converter._resolve_node(node, value, clover_type)
      return
    if base_name == 'list':
      element_type = value_resolver.resolve_annotation(
          annot=node.slice,
          kind='List element type',
          loc_str=converter.ctx.get_location_str(node.slice),
          scope=converter.scope,
          visit_node_cb=converter._visit_node,
      )
      clover_type = types_mod.TypeMetaType(types_mod.ListType(element_type))
      converter._resolve_node(node, None, clover_type)
      return
    if base_name == 'optional':
      inner_type = value_resolver.resolve_annotation(
          annot=node.slice,
          kind='Optional inner type',
          loc_str=converter.ctx.get_location_str(node.slice),
          scope=converter.scope,
          visit_node_cb=converter._visit_node,
      )
      clover_type = types_mod.TypeMetaType(types_mod.OptionalType(inner_type))
      converter._resolve_node(node, None, clover_type)
      return

  emit_get_element(converter, node)


def emit_tuple(converter: Any, node: ast.Tuple) -> None:
  """Compiles a tuple literal."""
  logging.vlog(2, f'visit_Tuple: {ast.dump(node)}')
  resolved_elts = [converter._visit_node(elt) for elt in node.elts]

  if all(r.is_constant for r in resolved_elts):
    constant_value = tuple(r.constant_value for r in resolved_elts)
  else:
    constant_value = scope_mod.NOT_CONSTANT

  converter._resolve_node(
      node,
      value=None,
      cloverc_type=types_mod.AnyType(),
      constant_value=constant_value,
  )


def handle_in_comparator(
    converter: Any,
    rhs_expr: ast.expr,
    lhs_expr: ast.expr,
    lhs_val: ir.Value | None,
    lhs_type: types_mod.Type,
    is_not_in: bool,
) -> ir.Value:
  """Handles the In and NotIn operators.

  Compile-time sequences (list, tuple, and set literals, and symbols bound to
  `clover.list`) are unrolled into a series of `clover.compare{EQ}` /
  `clover.binop{OR}` operations, while runtime lists (such as `t.type.shape` or
  `list` parameters) lower to `clover.contains`.

  Args:
    converter: The CloverConverter instance.
    rhs_expr: The RHS expression of the In/NotIn operator.
    lhs_expr: The LHS AST expression of the In/NotIn operator.
    lhs_val: The LHS value of the In/NotIn operator.
    lhs_type: The type of the LHS value.
    is_not_in: Whether the operator is NotIn.

  Returns:
    The result of the In/NotIn operation as a Clover IR value.
  """
  if not is_comptime_list_expr(converter, rhs_expr):
    return emit_runtime_contains(
        converter=converter,
        rhs_expr=rhs_expr,
        lhs_expr=lhs_expr,
        lhs_val=lhs_val,
        lhs_type=lhs_type,
        is_not_in=is_not_in,
    )

  loc = converter._get_location(rhs_expr)
  bool_type = converter.scope.get_type('bool')
  elements, element_type = value_resolver.resolve_list_elements_and_type(
      rhs_expr,
      lhs_type,
      loc,
      converter.scope,
      converter._visit_node,
  )

  if lhs_val is None or lhs_type != element_type:
    coerced_lhs = converter._coerce_constant(lhs_expr, element_type)
    if coerced_lhs is not None:
      lhs_val, lhs_type = coerced_lhs

  if (
      lhs_val is None
      or lhs_type.is_unresolved()
      or element_type.is_unresolved()
  ):
    raise ValueError(
        'Cannot infer element type of empty list literal in comparison;'
        f' add a type annotation @ {loc}'
    )
  assert lhs_val is not None

  if not lhs_type.can_compare_with(element_type):
    raise ValueError(
        'In operator requires matching operand types, but got'
        f' {lhs_type} and {element_type} @ {loc}'
    )

  if not elements:
    return clover_ops.literal(
        value=ir.IntegerAttr.get(ir.IntegerType.get_signless(1), is_not_in),
        result=bool_type.to_mlir_type(),
        loc=loc,
    )

  eq_ops = []
  for operand in elements:
    eq_ops.append(
        clover_ops.compare(
            result=bool_type.to_mlir_type(),
            pred=clover_attrs.ComparePred.EQ,
            lhs=lhs_val,
            rhs=operand,
            loc=loc,
        )
    )

  disjunction = eq_ops[0]
  for eq_op in eq_ops[1:]:
    disjunction = clover_ops.binop(
        result=bool_type.to_mlir_type(),
        kind=clover_attrs.BinOpKind.LOGICAL_OR,
        lhs=disjunction,
        rhs=eq_op,
        loc=loc,
    )

  if is_not_in:
    disjunction = clover_ops.unaryop(
        result=bool_type.to_mlir_type(),
        kind=clover_attrs.UnaryOpKind.NOT,
        operand=disjunction,
        loc=loc,
    )
  return disjunction


def is_comptime_list_expr(converter: Any, rhs_expr: ast.expr) -> bool:
  """Returns true if `rhs_expr` is a compile-time sequence (list, tuple, or set)."""
  if isinstance(rhs_expr, (ast.List, ast.Tuple, ast.Set)):
    return True
  if isinstance(rhs_expr, ast.Name):
    try:
      sym = converter.scope.get_symbol(rhs_expr.id)
    except ValueError:
      return False
    return ir_utils.defining_op_name(sym.value) == 'clover.list'
  if (
      const_node := value_resolver.lookup_class_constant(
          rhs_expr, converter.scope
      )
  ) is not None:
    return ir_utils.defining_op_name(const_node.value) == 'clover.list'
  return False


def resolve_slice_bound(
    converter: Any,
    bound: ast.expr | None,
    *,
    base_value: ir.Value,
    length: int | None,
    is_upper: bool,
    loc: ir.Location,
) -> ir.Value:
  """Resolves a lower or upper slice bound into an `si64` SSA value."""
  index_type = types_mod.DEFAULT_INT_TYPE
  if bound is None:
    if not is_upper:
      return ir_utils.emit_int_literal(0, loc)
    if length is not None:
      return ir_utils.emit_int_literal(length, loc)
    return clover_ops.call(
        result=index_type.to_mlir_type(),
        callee='len',
        args=[base_value],
        loc=loc,
    )
  const_bound = ast_utils.get_constant_int_value(bound)
  if const_bound is not None:
    val = ir_utils.emit_int_literal(const_bound, loc)
    converter._resolve_node(bound, val, index_type, constant_value=const_bound)
    return val
  resolved_bound = converter._visit_node(bound)
  if not isinstance(resolved_bound.type, types_mod.IntegerType):
    raise ValueError(
        f'Slice index must be an integer, got {resolved_bound.type} @ {loc}'
    )
  bound_val = cast(ir.Value, resolved_bound.value)
  bound_val, _ = value_resolver.widen_integer_to_default(
      bound_val, resolved_bound.type, loc
  )
  return bound_val
