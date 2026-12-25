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

"""Actual implementation of the Clover-DSL-to-Clover-dialect compiler."""

# pylint: disable=invalid-name

import ast
from collections.abc import Callable, Mapping, Sequence
import json
import os
import re
from typing import Any, cast, override

from absl import logging
from clover import clover_attrs
from clover import clover_dialect
from clover import clover_ops
from clover import symbols
from clover import types as types_mod
from clover import utils
from clover.cloverc import ast_utils
from clover.cloverc import attributes
from clover.cloverc import builtins
from clover.cloverc import comptime_eval
from clover.cloverc import context as context_mod
from clover.cloverc import control_flow
from clover.cloverc import functions
from clover.cloverc import ir_utils
from clover.cloverc import json_extractor
from clover.cloverc import narrowing
from clover.cloverc import scope as scope_mod
from clover.cloverc import sequences
from clover.cloverc import unroll
from clover.cloverc import value_resolver
from mlir import ir
from mlir.dialects import func

# TODO: We'll need to traverse [user-defined] ClassDefs
# differently: we can't describe 'self' until we scan all members, so we need to
# do that before we traverse into any member fn bodies.
# TODO: There might be more special handling of 'self' and 'none'
# than I'd like here. Just double-check.

# Mapping of binary AST operators to Clover BinOpKind.
_BINOP_MAP: dict[type[ast.operator], clover_attrs.BinOpKind] = {
    ast.Add: clover_attrs.BinOpKind.ADD,
    ast.BitAnd: clover_attrs.BinOpKind.BITAND,
    ast.BitOr: clover_attrs.BinOpKind.BITOR,
    ast.BitXor: clover_attrs.BinOpKind.BITXOR,
    ast.Div: clover_attrs.BinOpKind.DIV,
    ast.FloorDiv: clover_attrs.BinOpKind.FLOORDIV,
    ast.LShift: clover_attrs.BinOpKind.LSHIFT,
    ast.Mod: clover_attrs.BinOpKind.MOD,
    ast.Mult: clover_attrs.BinOpKind.MUL,
    ast.RShift: clover_attrs.BinOpKind.RSHIFT,
    ast.Sub: clover_attrs.BinOpKind.SUB,
}

_COMPARE_PRED_MAP: dict[type[ast.cmpop], clover_attrs.ComparePred] = {
    ast.Eq: clover_attrs.ComparePred.EQ,
    ast.Gt: clover_attrs.ComparePred.GT,
    ast.GtE: clover_attrs.ComparePred.GE,
    ast.Is: clover_attrs.ComparePred.EQ,
    ast.IsNot: clover_attrs.ComparePred.NE,
    ast.Lt: clover_attrs.ComparePred.LT,
    ast.LtE: clover_attrs.ComparePred.LE,
    ast.NotEq: clover_attrs.ComparePred.NE,
}

# Bitwise shift operators refused by the frontend, keyed by AST node type.
# `&`, `|`, and `^` are supported in both backends, whereas `<<` and `>>` have
# no Z3 lowering yet; see docs/LIMITATIONS.md.
_UNSUPPORTED_BITWISE_OPS: dict[type[ast.operator], str] = {
    ast.LShift: '<<',
    ast.RShift: '>>',
}

# Bitwise binary operators accepted by the frontend. They apply to integer and
# `bool` operands only. `bool` operands accept nothing else, because Clover
# lowers `bool` to `i1`, where Python's `True + True == 2` cannot be
# represented.
_BITWISE_BINOPS: frozenset[clover_attrs.BinOpKind] = frozenset({
    clover_attrs.BinOpKind.BITAND,
    clover_attrs.BinOpKind.BITOR,
    clover_attrs.BinOpKind.BITXOR,
})

# Operand types `clover.binop` accepts (`Clover_BinOpType` plus `i1`).
_BINOP_OPERAND_TYPES: tuple[type[types_mod.Type], ...] = (
    types_mod.BoolType,
    types_mod.FloatType,
    types_mod.IntegerType,
    types_mod.ListType,
    types_mod.StringType,
)


class CloverConverter(ast.NodeVisitor):
  """AST visitor that translates Clover DSL into the Clover MLIR dialect."""

  def __init__(
      self,
      ctx: context_mod.CompilationContext,
      enclosing_class: types_mod.StructType | None = None,
  ):
    self._allowed_return_node: ast.Return | None = None
    self.ctx = ctx
    self.enclosing_class = enclosing_class
    self.enclosing_func_names: list[str] = []
    self.enclosing_func_ops: list[func.FuncOp] = []
    self.loop_depth = 0
    self.resolved_nodes: dict[ast.AST, scope_mod.ResolvedNode] = {}
    self.node_narrowings: dict[
        ast.AST, tuple[narrowing.NarrowingList, narrowing.NarrowingList]
    ] = {}

  @property
  def src_filename(self) -> str:
    return self.ctx.src_filename

  @src_filename.setter
  def src_filename(self, value: str):
    self.ctx.src_filename = value

  @property
  def scope(self) -> scope_mod.Scope:
    return self.ctx.current_scope

  @scope.setter
  def scope(self, value: scope_mod.Scope):
    self.ctx.current_scope = value

  def _resolve_node(
      self,
      node: ast.AST,
      value: scope_mod.ResolvedValue,
      cloverc_type: types_mod.Type,
      constant_value: Any = scope_mod.NOT_CONSTANT,
  ) -> None:
    """Resolves the given AST node to the given IR value...thing and type.

    Args:
      node: The AST node to resolve.
      value: The IR value...thing.
      cloverc_type: The CloverC type.
      constant_value: The node's compile-time constant value, if any.
    """
    logging.vlog(
        2, f'Resolving node {ast.dump(node)} to {value} ({cloverc_type})'
    )
    self.resolved_nodes[node] = scope_mod.ResolvedNode(
        value=value,
        type=cloverc_type.concretize(),
        constant_value=constant_value,
    )

  def _resolve_constant(
      self,
      node: ast.AST,
      constant_value: Any,
      constant_type: types_mod.Type,
  ):
    concrete_type = constant_type.concretize()
    if (
        isinstance(concrete_type, types_mod.IntegerType)
        and isinstance(constant_value, int)
        and not isinstance(constant_value, bool)
    ):
      if not concrete_type.check_range(constant_value):
        raise ValueError(
            f'Constant value {constant_value} out of range for type'
            f' {concrete_type} @ {self._get_location(node)}'
        )
    val = ir_utils.emit_constant(
        constant_value, constant_type, loc=self._get_location(node)
    )
    self._resolve_node(
        node,
        ir_utils.as_value(val),
        cloverc_type=constant_type,
        constant_value=constant_value,
    )

  def _get_resolved_node(self, node: ast.AST) -> scope_mod.ResolvedNode:
    if node in self.resolved_nodes:
      return self.resolved_nodes[node]
    raise ValueError(f'Node {ast.dump(node)} not found in resolved nodes.')

  def _visit_node(self, node: ast.AST) -> scope_mod.ResolvedNode:
    """Visits the AST node if not already visited and returns its ResolvedNode."""
    if node in self.resolved_nodes:
      return self.resolved_nodes[node]
    self.visit(node)
    return self._get_resolved_node(node)

  def _check_runtime_format_options(self, item: ast.FormattedValue) -> None:
    """Rejects conversions (other than `!s`) and format specs at runtime.

    If `item.value` and `item.format_spec` are both compile-time constants that
    failed `format()`, surfaces the underlying format-specifier error instead.

    Args:
      item: The f-string replacement field of a non-constant value.

    Raises:
      ValueError: If `item` uses `!r`, `!a`, or a format spec.
    """
    if (
        item.format_spec is not None
        and comptime_eval.eval_expr(item.value, self.resolved_nodes)
        is not scope_mod.NOT_CONSTANT
        and comptime_eval.eval_expr(item.format_spec, self.resolved_nodes)
        is not scope_mod.NOT_CONSTANT
    ):
      try:
        comptime_eval.ComptimeEvaluator(self.resolved_nodes).eval(item)
      except (TypeError, ValueError) as e:
        raise ValueError(
            f'Invalid f-string format specifier: {e} @'
            f' {self._get_location(item)}'
        ) from e
    if item.conversion not in (-1, ord('s')):
      raise ValueError(
          f'f-string conversion (!{chr(item.conversion)}) is not supported on'
          ' runtime values (only `!s`) @'
          f' {self._get_location(item)}'
      )
    if item.format_spec is not None:
      raise ValueError(
          'f-string format specifier is not supported on runtime values @'
          f' {self._get_location(item)}'
      )

  def _coerce_constant(
      self,
      node: ast.AST,
      target_type: types_mod.Type,
  ) -> tuple[ir.Value, types_mod.Type] | None:
    """Attempts to coerce an AST literal/constant to target_type."""
    res = value_resolver.coerce_constant(
        node=node,
        target_type=target_type,
        loc_str=self.ctx.get_location_str(node),
        loc=self._get_location(node),
        scope=self.scope,
        resolve_cb=self._resolve_node,
    )
    if res is not None and isinstance(node, ast.List):
      val, typ = res
      self._resolve_node(
          node,
          val,
          typ,
          constant_value=comptime_eval.eval_expr(node, self.resolved_nodes),
      )
    return res

  def _bind_symbol(
      self,
      name: str,
      resolved_node: scope_mod.ResolvedNode,
      loc_node: ast.AST,
  ) -> None:
    """Binds `name` to `resolved_node` in the current scope.

    Logs a warning if overwriting an existing module-scope symbol, unless
    re-binding to the identical `ImportType`.

    Args:
      name: The symbol name to bind.
      resolved_node: The resolved node to associate with `name`.
      loc_node: The AST node used for location reporting.
    """
    if (
        self.scope is self.scope.get_module_scope()
        and name in self.scope.symbol_table
    ):
      existing_sym = self.scope.symbol_table[name]
      if not (
          isinstance(existing_sym.type, types_mod.ImportType)
          and isinstance(resolved_node.type, types_mod.ImportType)
          and existing_sym.type == resolved_node.type
      ):
        logging.warning(
            'Rebinding module-scope symbol "%s" in %s',
            name,
            self._get_location(loc_node),
        )
    self.scope.add_symbol(name, resolved_node)

  def _format_comptime_type(
      self, item: ast.FormattedValue, meta_type: types_mod.TypeMetaType
  ) -> str:
    """Returns the f-string text of a compile-time type (e.g. `{f32}`).

    Args:
      item: The f-string replacement field.
      meta_type: The (compile-time) type of `item.value`.

    Raises:
      ValueError: For conversions other than `!s`, format specs, or a type that
        is not a concrete MLIR element type.
    """
    self._check_runtime_format_options(item)
    rep = meta_type.represented_type
    if (
        isinstance(rep, types_mod.ComplexType)
        or (isinstance(rep, types_mod.FloatType) and rep.fmt is not None)
        or (isinstance(rep, types_mod.IntegerType) and rep.width is not None)
    ):
      return str(rep.to_mlir_type())
    raise ValueError(
        f'Unsupported type in f-string interpolation: {meta_type};'
        ' supported types are bool, int, str, list[int], and MLIR types'
        f' (type_meta) @ {self._get_location(item)}'
    )

  def _runtime_format_arg(
      self, item: ast.FormattedValue, resolved: scope_mod.ResolvedNode
  ) -> ir.Value:
    """Returns the `clover.format` operand for a runtime f-string field.

    Args:
      item: The f-string replacement field.
      resolved: The resolved `item.value`.

    Raises:
      ValueError: For unsupported conversions, format specs, or types.
    """
    self._check_runtime_format_options(item)
    value_type = resolved.type
    is_int_list = isinstance(value_type, types_mod.ListType) and isinstance(
        value_type.element_type, types_mod.IntegerType
    )
    if not (
        isinstance(
            value_type,
            (
                types_mod.BoolType,
                types_mod.IntegerType,
                types_mod.StringType,
                types_mod.TypeMetaType,
            ),
        )
        or is_int_list
    ):
      raise ValueError(
          f'Unsupported type in f-string interpolation: {value_type};'
          ' supported types are bool, int, str, list[int], and MLIR types'
          f' (type_meta) @ {self._get_location(item)}'
      )
    return narrowing.materialize_symbol_value(
        resolved, self._get_location(item)
    )

  # Reachable: `ast.NodeVisitor.visit` dispatches on `node.__class__.__name__`,
  # so an `ImplicitOdsAssert` (an `ast.Assert` subclass that cloverc builds for
  # ODS constraints; the parser never produces one) comes here, not to
  # `visit_Assert`. Without this method it would fall through to
  # `generic_visit` and the assert would be silently dropped.
  def visit_ImplicitOdsAssert(self, node: ast_utils.ImplicitOdsAssert):
    """Lowers a synthetic ODS-derived assert like a user-written `assert`."""
    self.visit_Assert(node)

  @override
  def visit_Assert(self, node: ast.Assert):
    """Query the translated node, make sure its result is boolean."""
    logging.vlog(2, f'visit_Assert: {ast.dump(node)}')

    resolved_test = self._visit_node(node.test)
    test = cast(ir.Value, resolved_test.value)
    test_type = resolved_test.type
    if test_type.is_unresolved():
      raise ValueError(
          'Cannot infer element type of empty list literal; add a type'
          f' annotation or expected type context @ {self._get_location(node)}'
      )
    # TODO: Resolve types into canonical forms, then compare.
    # That'd be duck typing...is that what we want?
    if test_type != self.scope.get_type('bool'):
      raise ValueError(
          f'Assertion test must be a boolean, got {test_type} @'
          f' {self._get_location(node)}'
      )

    if node.msg is None:
      raise ValueError(
          f'Assertion message must be provided @ {self._get_location(node)}'
      )
    resolved_msg = self._visit_node(node.msg)
    msg = cast(ir.Value, resolved_msg.value)
    msg_type = resolved_msg.type
    if msg_type != self.scope.get_type('str'):
      raise ValueError(
          f'Assertion message must be a string, got {msg_type} @'
          f' {self._get_location(node)}'
      )

    assert_op = clover_ops.assert_(
        test,
        msg,
        loc=self._get_location(node),
    )
    if isinstance(node, ast_utils.ImplicitOdsAssert):
      assert_op.operation.attributes['clover_implicit_ods'] = ir.UnitAttr.get()
    elif self.ctx.comment_index is not None:
      divergence = self.ctx.comment_index.get_divergence(node)
      if divergence:
        assert_op.operation.attributes['clover_divergence'] = ir.StringAttr.get(
            divergence
        )
    self._resolve_node(
        node,
        assert_op,
        types_mod.NoneType(),
    )
    when_true, _ = narrowing.get_narrowings(self.node_narrowings, node.test)
    narrowing.apply_narrowings(self.scope, when_true)

  @override
  def visit_Assign(self, node: ast.Assign):
    logging.vlog(2, f'visit_Assign: {ast.dump(node)}')
    for target in node.targets:
      if not isinstance(target, ast.Name):
        raise ValueError(
            'Only simple name assignments are supported @'
            f' {self._get_location(node)}'
        )
      expected_type = None
      try:
        existing_node = self.scope.get_symbol(target.id)
        if not isinstance(
            existing_node.type, (types_mod.ImportType, types_mod.FunctionType)
        ):
          expected_type = existing_node.type
      except ValueError:
        pass

      rhs_is_none = (
          isinstance(node.value, ast.Constant) and node.value.value is None
      )
      coerced = None
      if expected_type is not None:
        coerced = self._coerce_constant(node.value, expected_type)
        if (
            coerced is None
            and isinstance(expected_type, types_mod.OptionalType)
            and not rhs_is_none
        ):
          coerced = self._coerce_constant(
              node.value, expected_type.inner_type.concretize()
          )

      if coerced is not None:
        value, value_type = coerced
      else:
        resolved_rhs = self._visit_node(node.value)
        value = cast(ir.Value, resolved_rhs.value)
        value_type = resolved_rhs.type
        if value_type.is_unresolved():
          raise ValueError(
              'Cannot infer element type of empty list literal; add a type'
              f" annotation (e.g. '{target.id}: list[T] = []') @"
              f' {self._get_location(node)}'
          )
        if expected_type is not None:
          type_matches = expected_type.describes(value_type)
          unwrapped_optional_target = False
          if (
              not type_matches
              and isinstance(expected_type, types_mod.TypeMetaType)
              and isinstance(value_type, types_mod.TypeMetaType)
          ):
            type_matches = True
          if (
              not type_matches
              and isinstance(expected_type, types_mod.OptionalType)
              and not rhs_is_none
          ):
            type_matches = expected_type.inner_type.concretize().describes(
                value_type
            )
            unwrapped_optional_target = type_matches
          if not type_matches:
            raise ValueError(
                f'Type mismatch in assignment: expected {expected_type}, but'
                f' got {value_type} @ {self._get_location(node)}'
            )
          if unwrapped_optional_target and isinstance(
              expected_type, types_mod.OptionalType
          ):
            assign_target = expected_type.inner_type
          else:
            assign_target = expected_type
          functions.reject_value_to_bare_any(
              assign_target,
              value_type,
              f'Assignment to `{target.id}`',
              self._get_location(node),
          )
      if value is None:
        raise ValueError(
            f'Cannot assign {type(node.value).__name__} without an SSA'
            f' representation to `{target.id}` @'
            f' {self._get_location(node.value)}'
        )
      if expected_type is not None:
        if (
            isinstance(expected_type, types_mod.OptionalType)
            and not isinstance(value_type, types_mod.OptionalType)
            and not rhs_is_none
        ):
          eff_expected = expected_type.inner_type
        else:
          eff_expected = expected_type
        is_value_target = isinstance(eff_expected, types_mod.ValueType)
        inner_expected = (
            eff_expected.inner_type if is_value_target else eff_expected
        )
        target_struct = (
            inner_expected
            if isinstance(inner_expected, types_mod.StructType)
            else None
        )
        if target_struct is not None or is_value_target:
          coerced_value = value_resolver.coerce_struct_value(
              value,
              eff_expected,
              self.scope,
              self._get_location(node),
              narrowed_type=value_type,
          )
          if target_struct is None:
            value_type = eff_expected
          value = coerced_value
        if target_struct is not None:
          inner_value_type = (
              value_type.inner_type
              if isinstance(value_type, types_mod.ValueType)
              else value_type
          )
          if (
              not isinstance(inner_value_type, types_mod.StructType)
              or inner_value_type.mnemonic() != target_struct.mnemonic()
          ):
            # Widen to the un-narrowed target struct so stale member narrowings
            # from the previous binding of `target.id` never leak onto the RHS.
            widened_struct = (
                self.scope.get_type(target_struct.mnemonic())
                if self.scope.has_type(target_struct.mnemonic())
                else target_struct
            )
            value_type = (
                types_mod.ValueType(widened_struct)
                if is_value_target
                else widened_struct
            )
      self._bind_symbol(
          target.id,
          scope_mod.ResolvedNode(
              value,
              value_type,
              constant_value=self._get_resolved_node(node.value).constant_value,
          ),
          node,
      )

  @override
  def visit_AnnAssign(self, node: ast.AnnAssign):
    logging.vlog(2, f'visit_AnnAssign: {ast.dump(node)}')
    if not isinstance(node.target, ast.Name):
      raise ValueError(
          'Only simple name assignments are supported @'
          f' {self._get_location(node)}'
      )

    expected_type = value_resolver.resolve_annotation(
        annot=node.annotation,
        kind=f'Target {node.target.id}',
        loc_str=self.ctx.get_location_str(node.annotation),
        scope=self.scope,
        visit_node_cb=self._visit_node,
    ).concretize()

    if node.value is None:
      raise ValueError(
          f'Annotated assignment must have a value @ {self._get_location(node)}'
      )

    coerced = self._coerce_constant(node.value, expected_type)
    if coerced is not None:
      value, value_type = coerced
    else:
      resolved_rhs = self._visit_node(node.value)
      value = resolved_rhs.value
      value_type = resolved_rhs.type

      if value_type.is_unresolved():
        raise ValueError(
            'Cannot infer element type of empty list literal; add a concrete'
            f" list type annotation (e.g. '{node.target.id}: list[T] = []') @"
            f' {self._get_location(node)}'
        )
      if not expected_type.describes(value_type):
        raise ValueError(
            f'Type mismatch in assignment: expected {expected_type}, but got'
            f' {value_type} @ {self._get_location(node)}'
        )
      functions.reject_value_to_bare_any(
          expected_type,
          value_type,
          f'Assignment to `{node.target.id}`',
          self._get_location(node),
      )

    assert value is not None, (
        f'Expected SSA value for node: {ast.dump(node.value)} @'
        f' {self._get_location(node.value)}'
    )
    if isinstance(expected_type, types_mod.IntegerType):
      value, expected_type = value_resolver.widen_integer_to_default(
          cast(ir.Value, value), expected_type, self._get_location(node)
      )
    elif isinstance(expected_type, (types_mod.StructType, types_mod.ValueType)):
      value = value_resolver.coerce_struct_value(
          cast(ir.Value, value),
          expected_type,
          self.scope,
          self._get_location(node),
          narrowed_type=value_type,
      )
    self._bind_symbol(
        node.target.id,
        scope_mod.ResolvedNode(
            value,
            expected_type,
            constant_value=self._get_resolved_node(node.value).constant_value,
        ),
        node,
    )

  @override
  def visit_Attribute(self, node: ast.Attribute):
    attributes.emit_attribute(self, node)

  @override
  def visit_BinOp(self, node: ast.BinOp):
    logging.vlog(2, f'visit_BinOp: {ast.dump(node)}')

    # Reject before visiting operands, so the diagnostic names the operator
    # rather than some downstream type mismatch.
    if (bitwise_op := _UNSUPPORTED_BITWISE_OPS.get(type(node.op))) is not None:
      raise ValueError(
          f'Bitwise operator {bitwise_op} is not supported due to divergent'
          ' cross-backend overflow/UB semantics between Python, C++, and Z3.'
          f' See docs/LIMITATIONS.md @ {self._get_location(node)}'
      )

    # `**` is unrolled into `MUL` chains; see `unroll.emit_pow`.
    if isinstance(node.op, ast.Pow):
      unroll.emit_pow(self, node)
      return

    resolved_lhs = self._visit_node(node.left)
    lhs = cast(ir.Value, resolved_lhs.value)
    lhs_type = resolved_lhs.type

    resolved_rhs = self._visit_node(node.right)
    rhs = cast(ir.Value, resolved_rhs.value)
    rhs_type = resolved_rhs.type

    if lhs_type != rhs_type:
      coerced_rhs = self._coerce_constant(node.right, lhs_type)
      if coerced_rhs is not None:
        rhs, rhs_type = coerced_rhs
      else:
        coerced_lhs = self._coerce_constant(node.left, rhs_type)
        if coerced_lhs is not None:
          lhs, lhs_type = coerced_lhs

    if lhs_type.is_unresolved() or rhs_type.is_unresolved():
      raise ValueError(
          'Cannot infer element type of empty list literal; add a type'
          f' annotation or expected type context @ {self._get_location(node)}'
      )

    op = _BINOP_MAP.get(type(node.op))
    if op is None:
      raise ValueError(
          f'Unsupported binary operator: {type(node.op).__name__} @'
          f' {self._get_location(node)}'
      )

    if lhs_type != rhs_type:
      raise ValueError(
          f'Binary operator {op.name} requires matching operand types, '
          f'but got {lhs_type} and {rhs_type} @ {self._get_location(node)}'
      )
    if not isinstance(lhs_type, _BINOP_OPERAND_TYPES):
      raise ValueError(
          f'Binary operator {op.name} is not supported on {lhs_type} operands'
          f' @ {self._get_location(node)}'
      )
    if (
        isinstance(lhs_type, types_mod.ListType)
        and op != clover_attrs.BinOpKind.ADD
    ):
      raise ValueError(
          f'Binary operator {op.name} is not supported on lists; only `+`'
          f' (concatenation) is @ {self._get_location(node)}'
      )
    if (
        isinstance(lhs_type, types_mod.StringType)
        and op != clover_attrs.BinOpKind.ADD
    ):
      raise ValueError(
          f'Binary operator {op.name} is not supported on strings; only `+`'
          f' (concatenation) is @ {self._get_location(node)}'
      )
    if (
        isinstance(lhs_type, types_mod.BoolType)
        and op not in _BITWISE_BINOPS
    ):
      raise ValueError(
          f'Binary operator {op.name} is not supported on bool operands; only'
          f' `&`, `|`, and `^` are @ {self._get_location(node)}'
      )
    if isinstance(lhs_type, types_mod.FloatType) and op in _BITWISE_BINOPS:
      raise ValueError(
          f'Bitwise operator {op.name} is not supported on float operands @'
          f' {self._get_location(node)}'
      )

    assert lhs is not None and rhs is not None

    logging.vlog(
        2,
        f'lhs_type: {lhs_type}, lhs_type.to_mlir_type():'
        f' {lhs_type.to_mlir_type()}',
    )
    self._resolve_node(
        node,
        clover_ops.binop(
            result=lhs_type.to_mlir_type(),
            kind=op,
            lhs=lhs,
            rhs=rhs,
            loc=self._get_location(node),
        ),
        lhs_type,
        constant_value=comptime_eval.eval_expr(node, self.resolved_nodes),
    )

  @override
  def visit_BoolOp(self, node: ast.BoolOp):
    """Compiles an n-ary `and` / `or` expression."""
    control_flow.emit_bool_op(self, node)

  @override
  def visit_Break(self, node: ast.Break):
    """Rejects `break` statements with a source-located ValueError."""
    raise ValueError(
        f'"break" in a loop is not supported @ {self._get_location(node)}'
    )

  @override
  def visit_Call(self, node: ast.Call):
    """Compiles a function call."""
    functions.emit_call(self, node)

  @override
  def visit_ClassDef(self, node: ast.ClassDef):
    if self.ctx.module_name is not None:
      raise ValueError(
          f'Class "{node.name}" is not allowed in imported module'
          f' "{self.ctx.module_name}"; imported modules may only contain a'
          ' leading docstring, helper functions, constants, and imports @'
          f' {self._get_location(node)}'
      )
    raise ValueError(
        f'Nested class "{node.name}" is not supported; classes are only'
        ' allowed at top level of a verifier module @'
        f' {self._get_location(node)}'
    )

  @override
  def visit_Compare(self, node: ast.Compare):
    logging.vlog(2, f'visit_Compare: {ast.dump(node)}')

    results = []

    resolved_lhs = self._visit_node(node.left)
    current_lhs_val = cast(ir.Value, resolved_lhs.value)
    current_lhs_type = resolved_lhs.type
    for i, (op, comparator) in enumerate(zip(node.ops, node.comparators)):
      prev_expr = node.left if i == 0 else node.comparators[i - 1]
      if isinstance(op, (ast.In, ast.NotIn)):
        is_not_in = isinstance(op, ast.NotIn)
        results.append(
            sequences.handle_in_comparator(
                self,
                rhs_expr=comparator,
                lhs_expr=prev_expr,
                lhs_val=current_lhs_val,
                lhs_type=current_lhs_type,
                is_not_in=is_not_in,
            )
        )
        if i < len(node.ops) - 1:
          resolved_comp = self._visit_node(comparator)
          current_lhs_val = cast(ir.Value, resolved_comp.value)
          current_lhs_type = resolved_comp.type
        continue

      pred = _COMPARE_PRED_MAP.get(type(op))
      if pred is None:
        raise ValueError(
            f'Unsupported comparison operator: {type(op).__name__} @'
            f' {self._get_location(node)}'
        )

      # Contextual literal coercion:
      # If LHS is concrete integer/type, attempt coercing comparator first.
      coerced_rhs = self._coerce_constant(comparator, current_lhs_type)
      if coerced_rhs is not None:
        rhs_val, rhs_type = coerced_rhs
      else:
        resolved_comp = self._visit_node(comparator)
        rhs_val = cast(ir.Value, resolved_comp.value)
        rhs_type = resolved_comp.type
        if current_lhs_type != rhs_type:
          coerced_lhs = self._coerce_constant(prev_expr, rhs_type)
          if coerced_lhs is not None:
            current_lhs_val, current_lhs_type = coerced_lhs

      if len(node.ops) == 1 and isinstance(
          current_lhs_type, types_mod.OptionalType
      ):
        narrowing.record_none_narrowing(
            self.node_narrowings,
            node,
            op,
            node.left,
            comparator,
            current_lhs_type,
        )

      if current_lhs_type.is_unresolved() or rhs_type.is_unresolved():
        raise ValueError(
            'Cannot infer element type of empty list literal in comparison;'
            f' add a type annotation @ {self._get_location(node)}'
        )

      # Presence checks (`is None` / `is not None` / `== None` / `!= None`) on
      # optionals never compare the inner payload, so allow them even when the
      # inner type disallows direct comparison (e.g. `ValueType`).
      comparing_optional_to_none = (
          isinstance(current_lhs_type, types_mod.OptionalType)
          and isinstance(rhs_type, types_mod.OptionalType)
          and current_lhs_type == rhs_type
          and pred in (clover_attrs.ComparePred.EQ, clover_attrs.ComparePred.NE)
          and (
              (
                  isinstance(comparator, ast.Constant)
                  and comparator.value is None
              )
              or (
                  isinstance(prev_expr, ast.Constant)
                  and prev_expr.value is None
              )
          )
      )
      if (
          not comparing_optional_to_none
          and not current_lhs_type.can_compare_with(rhs_type)
      ):
        lhs_unwrapped, _ = functions.unwrap_optionals(current_lhs_type)
        rhs_unwrapped, _ = functions.unwrap_optionals(rhs_type)
        if isinstance(lhs_unwrapped, types_mod.ValueType) or isinstance(
            rhs_unwrapped, types_mod.ValueType
        ):
          raise ValueError(
              f'Cannot compare SSA value types {current_lhs_type} and'
              f' {rhs_type} directly with {pred}; compare their MLIR types via'
              ' `.type` (or use `is None` / `is not None` for optional values)'
              f' @ {self._get_location(node)}'
          )
        raise ValueError(
            f'Comparison operator {pred} requires matching operand types, '
            f'but got {current_lhs_type} and {rhs_type} @'
            f' {self._get_location(node)}'
        )
      if isinstance(current_lhs_type, types_mod.ListType) and pred not in (
          clover_attrs.ComparePred.EQ,
          clover_attrs.ComparePred.NE,
      ):
        raise ValueError(
            'Ordering comparisons (<, <=, >, >=) are not supported on lists;'
            f' only == and != are supported @ {self._get_location(node)}'
        )
      assert current_lhs_val is not None
      assert rhs_val is not None

      cmp_result = clover_ops.compare(
          result=self.scope.get_type('bool').to_mlir_type(),
          pred=pred,
          lhs=current_lhs_val,
          rhs=rhs_val,
          loc=self._get_location(node),
      )
      results.append(cmp_result)

      current_lhs_val = rhs_val
      current_lhs_type = rhs_type

    if not results:
      raise ValueError('Empty comparison chain')

    # A chained comparison `a < b < c` means `(a < b) and (b < c)`, so reduce
    # with LOGICAL_AND.
    final_result = unroll.reduce_booleans(
        results,
        clover_attrs.BinOpKind.LOGICAL_AND,
        self.scope.get_type('bool'),
        self._get_location(node),
    )

    self._resolve_node(node, final_result, self.scope.get_type('bool'))

  @override
  def visit_Constant(self, node: ast.Constant):
    logging.vlog(2, f'visit_Constant: {ast.dump(node)}')

    # TODO: We'll need to support more types here, of course.
    clover_type = ir_utils.infer_constant_type(node.value)
    if clover_type is None:
      raise ValueError(
          f'Unsupported constant type: {type(node.value)} @'
          f' {self._get_location(node)}'
      )
    self._resolve_constant(node, node.value, clover_type)

  @override
  def visit_Continue(self, node: ast.Continue):
    """Rejects `continue` statements with a source-located ValueError."""
    raise ValueError(
        f'"continue" in a loop is not supported @ {self._get_location(node)}'
    )

  @override
  def visit_Expr(self, node: ast.Expr):
    logging.vlog(2, f'visit_Expr: {ast.dump(node)}')
    self.visit(node.value)

  @override
  def visit_For(self, node: ast.For):
    """Visits a For loop via compile-time unrolling or structured `scf.for`."""
    control_flow.emit_for(self, node)

  @override
  def visit_FunctionDef(self, node: ast.FunctionDef):
    """Compiles an ast.FunctionDef into a func.FuncOp."""
    functions.emit_function_def(self, node)

  @override
  def visit_If(self, node: ast.If):
    """Compiles an `if` statement."""
    control_flow.emit_if(self, node)

  @override
  def visit_IfExp(self, node: ast.IfExp):
    """Compiles an `if-else` ternary expression (`ast.IfExp`)."""
    control_flow.emit_if_exp(self, node)

  def _resolve_and_load_module(
      self, node: ast.Import, module_path: types_mod.ModulePath
  ) -> scope_mod.Scope:
    """Resolves and parses an imported module, returning its Scope."""
    global_ctx = scope_mod.get_global_context()
    if module_path in global_ctx.importing:
      cycle_str = ' -> '.join(
          [*(str(m) for m in global_ctx.importing), str(module_path)]
      )
      raise ValueError(
          f'Circular import detected: {cycle_str} @ {self._get_location(node)}'
      )

    import_chain = module_path.to_import_chain()
    symbols.validate_module_namespace(
        module_path.names,
        context=f'module "{import_chain}" @ {self._get_location(node)}',
    )

    if module_path not in global_ctx.modules:
      builtin_mods = builtins.builtin_modules(self.ctx.wrap_ssa_values)
      if import_chain in builtin_mods:
        file_path = utils.get_resource_filename(builtin_mods[import_chain])
      else:
        candidates = self.ctx.module_map.get(import_chain, ())
        if candidates:
          if len(candidates) > 1:
            raise ValueError(
                f'Ambiguous import "{import_chain}": matches multiple modules'
                f' ({", ".join(candidates)}) @ {self._get_location(node)}'
            )
          file_path = candidates[0]
        elif self.ctx.no_implicit_search:
          raise ValueError(
              f'Unknown module "{import_chain}" (searched: --clover_module'
              f' only) @ {self._get_location(node)}'
          )
        else:
          searched_locations: list[str] = []
          matched_path: str | None = None
          matched_realpath: str | None = None

          for search_dir in self.ctx.search_paths:
            candidate = os.path.join(search_dir, *module_path.names) + '.clover'
            searched_locations.append(candidate)
            if os.path.isfile(candidate):
              cand_realpath = os.path.realpath(candidate)
              if matched_path is None:
                matched_path = candidate
                matched_realpath = cand_realpath
              elif cand_realpath != matched_realpath:
                logging.vlog(
                    1,
                    'Module "%s" resolved to "%s", shadowing "%s"',
                    import_chain,
                    matched_path,
                    candidate,
                )

          if matched_path is None:
            searched_str = (
                ', '.join(searched_locations) if searched_locations else 'none'
            )
            raise ValueError(
                f'Unknown module "{import_chain}" (searched: {searched_str}) @'
                f' {self._get_location(node)}'
            )
          file_path = matched_path

      real_path = os.path.realpath(file_path)
      norm_path = os.path.normpath(file_path)
      if (
          real_path in global_ctx.module_files
          and global_ctx.module_files[real_path] != module_path
      ):
        prev_mod = global_ctx.module_files[real_path]
        raise ValueError(
            f'File "{norm_path}" is already imported as module'
            f' "{prev_mod}", cannot also be imported'
            f' as "{module_path}" @ {self._get_location(node)}'
        )
      global_ctx.module_files[real_path] = module_path

      global_ctx.importing.append(module_path)
      try:
        with open(file_path, 'r', encoding='utf-8') as f:
          imported_source_text = f.read()
          module_ast = ast.parse(imported_source_text, filename=file_path)
        if self.ctx.source_files is not None:
          self.ctx.source_files[file_path] = imported_source_text
          self.ctx.source_files[
              context_mod.normalize_source_path(file_path)
          ] = imported_source_text

        new_scope = scope_mod.Scope(parent=self.ctx.root_scope)
        module_prefix = functions.module_symbol_prefix(module_path)
        import_ctx = context_mod.CompilationContext(
            src_filename=file_path,
            current_scope=new_scope,
            mlir_context=self.ctx.mlir_context,
            root_scope=self.ctx.root_scope,
            module=self.ctx.module,
            module_prefix=module_prefix,
            module_map=self.ctx.module_map,
            module_name=import_chain,
            no_implicit_search=self.ctx.no_implicit_search,
            search_paths=self.ctx.search_paths,
            src_path=file_path,
            source_text=imported_source_text,
            source_files=self.ctx.source_files,
            wrap_ssa_values=self.ctx.wrap_ssa_values,
        )
        converter = CloverConverter(ctx=import_ctx)
        for idx, stmt in enumerate(module_ast.body):
          if (
              idx == 0
              and isinstance(stmt, ast.Expr)
              and isinstance(stmt.value, ast.Constant)
              and isinstance(stmt.value.value, str)
          ):
            continue
          if isinstance(stmt, (ast.FunctionDef, ast.Import)):
            converter.visit(stmt)
          elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            converter.visit(stmt)
            targets = (
                stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            )
            for target in targets:
              if isinstance(target, ast.Name):
                sym = new_scope.get_symbol(target.id)
                if not value_resolver.is_compile_time_constant_node(sym):
                  raise ValueError(
                      f'Top-level assignment to "{target.id}" in imported'
                      f' module "{import_chain}" must be a compile-time'
                      f' constant @ {converter._get_location(stmt)}'
                  )
          elif isinstance(stmt, (ast.ClassDef, ast.ImportFrom)):
            converter.visit(stmt)
          else:
            raise ValueError(
                f'Unsupported top-level statement {type(stmt).__name__} in'
                f' imported module "{import_chain}"; only a leading docstring,'
                ' function definitions, constant assignments, and imports are'
                f' allowed @ {converter._get_location(stmt)}'
            )
        global_ctx.modules[module_path] = new_scope
      finally:
        global_ctx.importing.pop()

    return global_ctx.modules[module_path]

  @override
  def visit_Import(self, node: ast.Import):
    """Recursively visits an imported module and brings its symbols into scope.

    This also imports its submodules into scope / the import cache so we don't
    need to pay this tax more than once.
    """
    logging.vlog(2, f'visit_Import: {ast.dump(node)}')
    if (
        self.scope is not self.scope.get_module_scope()
        or self.enclosing_func_ops
        or self.enclosing_class is not None
    ):
      raise ValueError(
          'Imports are only allowed at module top level @'
          f' {self._get_location(node)}'
      )
    if len(node.names) != 1:
      raise ValueError(
          f'Multi-module import is not supported @ {self._get_location(node)}'
      )
    if node.names[0].asname is not None:
      raise ValueError(
          'Import aliasing ("import ... as ...") is not supported @'
          f' {self._get_location(node)}'
      )

    module_path = types_mod.ModulePath(node.names[0].name.split('.'))
    self._resolve_and_load_module(node, module_path)

    self.scope.get_module_scope().imported_modules.add(module_path)
    top_name = module_path.names[0]
    expected_type = types_mod.ImportType(types_mod.ModulePath([top_name]))
    self._bind_symbol(
        top_name,
        scope_mod.ResolvedNode(None, expected_type),
        node,
    )
    self._resolve_node(node, None, types_mod.ImportType(module_path))

  @override
  def visit_ImportFrom(self, node: ast.ImportFrom):
    raise ValueError(
        '"from ... import ..." is not supported; use "import <module>" and'
        f' qualified access "<module>.<symbol>" @ {self._get_location(node)}'
    )

  @override
  def visit_JoinedStr(self, node: ast.JoinedStr):
    """Compiles a Python f-string (`ast.JoinedStr`).

    Evaluates compile-time interpolations (constants) directly, and lowers
    runtime interpolations to `clover.format`.
    """
    logging.vlog(2, f'visit_JoinedStr: {ast.dump(node)}')
    pieces: list[str] = ['']
    runtime_args: list[ir.Value] = []

    for item in node.values:
      if isinstance(item, ast.Constant) and isinstance(item.value, str):
        pieces[-1] += item.value
      elif isinstance(item, ast.FormattedValue):
        name_sym = None
        if isinstance(item.value, ast.Name):
          try:
            name_sym = self.scope.get_symbol(item.value.id)
          except ValueError:
            name_sym = None
        if (
            isinstance(item.value, ast.Name)
            and name_sym is not None
            and isinstance(name_sym.type, types_mod.TypeMetaType)
            and self.scope.is_module_scope(item.value.id)
        ):
          self._resolve_node(item.value, None, name_sym.type)
          resolved = self._get_resolved_node(item.value)
        elif (
            const_node := value_resolver.lookup_class_constant(
                item.value, self.scope
            )
        ) is not None and isinstance(const_node.type, types_mod.TypeMetaType):
          self._resolve_node(item.value, None, const_node.type)
          resolved = self._get_resolved_node(item.value)
        elif (
            isinstance(item.value, ast.Subscript)
            and isinstance(item.value.value, ast.Name)
            and item.value.value.id == 'complex'
        ):
          complex_type = value_resolver.resolve_complex_type(
              slice_node=item.value.slice,
              loc_str=self.ctx.get_location_str(item.value.slice),
              scope=self.scope,
              visit_node_cb=self._visit_node,
          )
          self._resolve_node(
              item.value, None, types_mod.TypeMetaType(complex_type)
          )
          resolved = self._get_resolved_node(item.value)
        else:
          resolved = self._visit_node(item.value)
        if item.format_spec is not None:
          self._visit_node(item.format_spec)
        const_val = comptime_eval.eval_expr(item, self.resolved_nodes)
        if const_val is not scope_mod.NOT_CONSTANT:
          # Compile-time constants format exactly as in Python.
          pieces[-1] += const_val
        elif (
            isinstance(resolved.type, types_mod.TypeMetaType)
            and resolved.value is None
        ):
          pieces[-1] += self._format_comptime_type(item, resolved.type)
        else:
          runtime_args.append(self._runtime_format_arg(item, resolved))
          pieces.append('')
      else:
        raise ValueError(
            f'Unsupported f-string component: {type(item)} @'
            f' {self._get_location(item)}'
        )

    if not runtime_args:
      self._resolve_constant(node, pieces[0], types_mod.StringType())
    else:
      fmt_val = clover_ops.format(
          result=types_mod.StringType().to_mlir_type(),
          fmt_pieces=ir.ArrayAttr.get([ir.StringAttr.get(p) for p in pieces]),
          args=runtime_args,
          loc=self._get_location(node),
      )
      self._resolve_node(node, fmt_val, types_mod.StringType())

  @override
  def visit_List(self, node: ast.List):
    """Visits a list literal."""
    sequences.emit_list(self, node)

  @override
  def visit_Name(self, node: ast.Name):
    logging.vlog(2, f'visit_Name: {ast.dump(node)}')

    try:
      resolved_node = self.scope.get_symbol(node.id)
    except ValueError as e:
      suggestion = (
          ''
          if self._is_poisoned_symbol(node.id)
          else self._suggest_symbol(node.id)
      )
      raise ValueError(f'{e}{suggestion} @ {self._get_location(node)}') from e
    value = resolved_node.value

    in_nested_scope = (
        self.scope.parent is not None
        and self.scope.parent is not self.scope.get_root_scope()
    )
    is_materializable = (
        isinstance(resolved_node.type, types_mod.Type)
        and not isinstance(resolved_node.type, types_mod.FunctionType)
        and not isinstance(resolved_node.type, types_mod.ImportType)
    )
    if (
        value is not None
        and self.scope.is_module_scope(node.id)
        and in_nested_scope
        and is_materializable
    ):
      logging.vlog(
          2,
          'Forcing re-materialization of global symbol in nested scope:'
          f' {node.id}',
      )
      value = None

    if value is None and self.scope.is_module_scope(node.id):
      if resolved_node.is_constant and resolved_node.constant_value is not None:
        const_op = ir_utils.emit_constant(
            resolved_node.constant_value,
            resolved_node.type,
            loc=self._get_location(node),
        )
        value = ir_utils.as_value(const_op)
      elif isinstance(resolved_node.type, types_mod.TypeMetaType):
        logging.vlog(
            2, f'Materializing global symbol via get_global_symbol: {node.id}'
        )
        value = clover_ops.get_global_symbol(
            result=resolved_node.type.to_mlir_type(),
            name=ir.FlatSymbolRefAttr.get(node.id),
            loc=self._get_location(node),
        )
        # Do not cache the materialized `get_global_symbol` SSA value in a
        # function or verifier's local scope: caching it in `scope.symbols`
        # would shadow the root-scope symbol with a local entry and cause nested
        # local functions (`_collect_captured_symbols`) to treat the global enum
        # or type as a local variable to capture.
        if not in_nested_scope:
          self.scope.add_symbol(
              node.id,
              scope_mod.ResolvedNode(
                  value,
                  resolved_node.type,
                  constant_value=resolved_node.constant_value,
              ),
          )
      elif (
          isinstance(resolved_node.value, (ir.Value, ir.OpView))
          and (
              localized := value_resolver.try_localize_value(
                  resolved_node.value, self._get_location(node)
              )
          )
          is not None
      ):
        value = localized
      elif is_materializable:
        raise ValueError(
            f'Module-level value `{node.id}` must be a compile-time constant @'
            f' {self._get_location(node)}'
        )

    resolved_type = resolved_node.type
    op_val = (
        value.result
        if isinstance(value, ir.OpView) and len(value.operation.results) == 1
        else value
    )
    if (
        isinstance(op_val, ir.Value)
        and types_mod.OptionalType.matches(str(op_val.type))
        and not isinstance(resolved_type, types_mod.OptionalType)
    ):
      temp_node = scope_mod.ResolvedNode(
          value=op_val,
          type=resolved_node.type,
          constant_value=resolved_node.constant_value,
      )
      value = narrowing.materialize_symbol_value(
          temp_node, self._get_location(node)
      )
      if isinstance(resolved_type, types_mod.IntegerType):
        resolved_type = types_mod.DEFAULT_INT_TYPE

    self._resolve_node(
        node,
        value,
        resolved_type,
        constant_value=resolved_node.constant_value,
    )

  @override
  def visit_Pass(self, node: ast.Pass):
    logging.vlog(2, f'visit_Pass: {ast.dump(node)}')
    pass

  @override
  def visit_Return(self, node: ast.Return):
    """Visits a Return AST node."""
    functions.emit_return(self, node)

  @override
  def visit_Subscript(self, node: ast.Subscript):
    """Visits a Subscript AST node."""
    sequences.emit_subscript(self, node)

  @override
  def visit_Tuple(self, node: ast.Tuple):
    """Visits a Tuple AST node."""
    sequences.emit_tuple(self, node)

  @override
  def visit_UnaryOp(self, node: ast.UnaryOp):
    logging.vlog(2, f'visit_UnaryOp: {ast.dump(node)}')

    # Not bothering with UAdd, USub, or Invert operators for now.
    match node.op:
      case ast.Not():
        op = clover_attrs.UnaryOpKind.NOT
      case ast.USub():
        op = clover_attrs.UnaryOpKind.NEG
      case _:
        raise ValueError(f'Unsupported unary operator: {type(node.op)}')

    resolved_operand = self._visit_node(node.operand)
    operand = cast(ir.Value, resolved_operand.value)
    operand_type = resolved_operand.type
    if isinstance(node.op, ast.Not) and not isinstance(
        operand_type, types_mod.BoolType
    ):
      raise ValueError(
          f'Operator `not` requires a bool operand, but got {operand_type} @'
          f' {self._get_location(node)}'
      )
    if isinstance(node.op, ast.USub):
      if not isinstance(
          operand_type, (types_mod.IntegerType, types_mod.FloatType)
      ):
        raise ValueError(
            'Unary operator `-` requires an integer or float operand, but got'
            f' {operand_type} @ {self._get_location(node)}'
        )
      if (
          isinstance(operand_type, types_mod.IntegerType)
          and operand_type.is_unsigned
      ):
        raise ValueError(
            'Unary operator `-` is not supported on unsigned operand type'
            f' {operand_type} @ {self._get_location(node)}'
        )
    if isinstance(node.op, ast.Not):
      w_true, w_false = narrowing.get_narrowings(
          self.node_narrowings, node.operand
      )
      if w_true or w_false:
        self.node_narrowings[node] = (w_false, w_true)

    constant_value = comptime_eval.eval_expr(node, self.resolved_nodes)
    if constant_value is not scope_mod.NOT_CONSTANT:
      self._resolve_constant(node, constant_value, operand_type)
      return

    self._resolve_node(
        node,
        clover_ops.unaryop(
            result=operand_type.to_mlir_type(),
            kind=op,
            operand=operand,
            loc=self._get_location(node),
        ),
        operand_type,
    )

  def _is_poisoned_symbol(self, name: str) -> bool:
    """Returns True if `name` is bound in an enclosing scope with `poison_error`."""
    curr: scope_mod.Scope | None = self.scope
    while curr is not None:
      if name in curr.symbol_table:
        return curr.symbol_table[name].poison_error is not None
      curr = curr.parent
    return False

  def _suggest_symbol(self, name: str) -> str:
    """Returns a close-match hint string for an undefined symbol `name`."""
    candidates: set[str] = set()
    curr: scope_mod.Scope | None = self.scope
    while curr is not None:
      for sym_name, sym_node in curr.symbol_table.items():
        if sym_node.poison_error is None:
          candidates.add(sym_name)
      curr = curr.parent
    return ast_utils.format_close_matches(name, candidates)

  @override
  def generic_visit(self, node: ast.AST):
    node_name = type(node).__name__
    hints = {
        'AugAssign': "use 'x = x <op> y' instead of augmented assignment",
        'ListComp': (
            "use a 'for' loop, or a generator expression inside all()/any()"
        ),
        'While': "use a bounded 'for ... in range(...)' loop instead",
    }
    hint = hints.get(node_name)
    hint_suffix = f'; {hint}' if hint else ''
    raise ValueError(
        f'Unsupported AST node: {node_name}{hint_suffix} @'
        f' {self._get_location(node)}'
    )

  def _get_location(self, node: ast.AST) -> ir.Location:
    # "But Rob, we already have a `_get_location()` function!"
    # Yup, but this is more convenient for code inside this class.
    return self.ctx.get_ir_location(node)


def attach_source_snippets(
    mlir_module: ir.Module,
    source_path: str,
    source_text: str,
    source_module: ast.Module,
) -> None:
  """Wraps op locations from `source_path` in statement-snippet `NameLoc`s.

  Every op whose location is a `FileLineColLoc` in `source_path` gets the
  location `loc("<snippet>"(<original FileLineColLoc>))`, where `<snippet>` is
  the one-line, whitespace-collapsed source text of the innermost enclosing
  statement (see `ast_utils.StatementSnippets`). Backends can then describe
  generated code by its source text rather than by churn-prone line numbers.
  Ops from other files (e.g. builtin modules such as `lib/stdlib.clover`) are
  left untouched.

  Args:
    mlir_module: The module whose op locations to rewrite (in place).
    source_path: The filename recorded in locations from `source_text`.
    source_text: The source text that `source_module` was parsed from.
    source_module: The parsed AST of `source_text`.
  """
  snippets = ast_utils.StatementSnippets(source_text, source_module)

  def attach(op: ir.Operation) -> ir.WalkResult:
    loc = op.location
    if isinstance(loc, ir.FileLineColLoc) and loc.filename == source_path:
      snippet = snippets.snippet_at(loc.start_line, loc.start_col)
      if snippet is not None:
        op.location = ir.Location.name(snippet, childLoc=loc)
    return ir.WalkResult.ADVANCE

  mlir_module.operation.walk(attach)


# Matches the innermost `"<file>":<line>:<col>` file location in a printed MLIR
# location, such as `loc("<snippet>"("foo.clover":5:4))`.
_FILE_LOC_RE = re.compile(r'"(?P<file>[^"]+)":(?P<line>\d+):(?P<col>\d+)')


def _diagnostic_location_suffix(error: ir.MLIRError) -> str:
  """Returns ` @ <file>:<line>:<col>` for the first located diagnostic.

  `ast_utils.format_compile_error` reads a trailing location from a
  `ValueError` message to print the offending source line and caret.
  Verification diagnostics carry their location separately (and end with an
  operation dump), so it must be appended explicitly. Columns are the 0-based
  `col_offset`s that `ast_utils.get_ir_location` records.

  Args:
    error: The MLIR error raised while parsing or verifying a module.

  Returns:
    The location suffix, or an empty string if no diagnostic has a file
    location.
  """
  for diag in error.error_diagnostics:
    match = _FILE_LOC_RE.search(str(diag.location))
    if match:
      return f' @ {match["file"]}:{match["line"]}:{match["col"]}'
  return ''


def _verify_module_asm(asm: str) -> None:
  """Verifies generated Clover IR, including Clover op and type verifiers.

  `translate_verifier_module` builds IR in a context where the Clover, `scf`,
  and `func` dialects are not registered, so their ops are created as
  unregistered ops and their verifiers never run there. Re-parsing the emitted
  assembly in a context that registers the Clover dialect and the upstream
  dialects Clover IR uses (matching `clover-opt`) runs every verifier without
  changing the emitted text. That context does not allow unregistered
  dialects, so an op from any other dialect is also rejected.

  Args:
    asm: The generated module, printed in generic form with debug locations.

  Raises:
    ValueError: If the module fails to parse or verify. Emitting IR that does
      not verify would only defer the error to `clover-opt` or a backend, far
      from the offending Clover source.
  """
  verify_ctx = ir.Context()
  clover_dialect.register_upstream_dialects(verify_ctx)
  clover_dialect.register_dialect(verify_ctx)
  try:
    ir.Module.parse(asm, verify_ctx)
  except ir.MLIRError as e:
    raise ValueError(
        f'Generated MLIR failed verification: {e}'
        f'{_diagnostic_location_suffix(e)}'
    ) from e
  logging.info('MLIR verification passed!')


def translate_verifier_module(
    verifier_module: ast.Module,
    verifier_module_path: str,
    json_schema_path: str,
    dialect_prefix: str | None = None,
    ignore_environment: bool = False,
    module_map: Mapping[str, str | Sequence[str]] | None = None,
    no_implicit_search: bool = False,
    search_paths: Sequence[str] | None = None,
    source_text: str | None = None,
    source_files: dict[str, str] | None = None,
    wrap_ssa_values: bool = False,
) -> str:
  # ) -> ir.Module:
  """Entry point for parsing a Clover DSL module into MLIR.

  Args:
    verifier_module: The AST of the Clover module to parse.
    verifier_module_path: The path to the Clover module being parsed.
    json_schema_path: The path to the JSON schema to use for type resolution.
    dialect_prefix: Optional MLIR dialect name override (e.g., `'tfl'`); see
      `JsonExtractor`. Detected from the JSON schema if omitted.
    ignore_environment: If true, ignore the `CLOVERPATH` environment variable.
    module_map: Optional mapping of module names to file path(s) for imported
      modules.
    no_implicit_search: If true, disable implicit directory search and resolve
      imports strictly via `module_map` / built-ins.
    search_paths: Optional sequence of directory paths to search for imported
      modules (from `--clover_path`).
    source_text: Optional source text `verifier_module` was parsed from. Both
      statement snippets on op locations (see `attach_source_snippets`) and `#
      clover:` divergence pragmas (the `clover_divergence` attribute on
        `clover.assert_`) are attached only when it is given: omitting it
        silently drops divergences, so callers that need them must pass it.
    source_files: Optional mutable mapping populated with paths and contents of
      actually loaded/imported source files for error snippet formatting.
    wrap_ssa_values: Temporary migration flag. If True, wrap all SSA operand and
      result types (including `tensor`/`shaped` and `RuntimeType`) in
      `ValueType` and import the migrated built-in modules.

  Returns:
    The MLIR module generated by translating the Clover DSL.

  Raises:
    ValueError: If the Clover source is invalid, including when the generated
      MLIR module fails op verification.
  """
  ctx = ir.Context()
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True

  with open(json_schema_path, 'r', encoding='utf-8') as f:
    json_schema = json.loads(f.read())

  effective_search_paths: list[str] = []
  if not no_implicit_search:
    if verifier_module_path:
      effective_search_paths.append(
          os.path.dirname(verifier_module_path) or '.'
      )
    if search_paths:
      effective_search_paths.extend(p for p in search_paths if p)
    if not ignore_environment:
      env_val = os.environ.get('CLOVERPATH', '')
      if env_val:
        effective_search_paths.extend(p for p in env_val.split(os.pathsep) if p)

  norm_module_path = context_mod.normalize_source_path(verifier_module_path)
  if source_files is not None and source_text is not None:
    source_files[verifier_module_path] = source_text
    source_files[norm_module_path] = source_text

  asm = ''
  with ctx, ir.Location.name(norm_module_path):
    mlir_module = ir.Module.create()
    with ir.InsertionPoint(mlir_module.body):
      root_scope = scope_mod.get_root_scope()
      builtins.init_builtins(root_scope, wrap_ssa_values=wrap_ssa_values)
      module_scope = root_scope.push_scope()

      extractor = json_extractor.load_types_from_json(
          json_schema,
          module_scope,
          dialect_prefix=dialect_prefix,
          wrap_ssa_values=wrap_ssa_values,
      )
      if extractor.cpp_namespace:
        mlir_module.operation.attributes['clover.cpp_namespace'] = (
            ir.StringAttr.get(extractor.cpp_namespace)
        )

      compilation_ctx = context_mod.CompilationContext(
          src_filename=verifier_module_path,
          current_scope=module_scope,
          mlir_context=ctx,
          root_scope=root_scope,
          module=mlir_module,
          module_map=module_map,
          no_implicit_search=no_implicit_search,
          search_paths=effective_search_paths,
          src_path=verifier_module_path,
          source_text=source_text,
          source_files=source_files,
          wrap_ssa_values=wrap_ssa_values,
      )
      converter = CloverConverter(ctx=compilation_ctx)
      for stmt in verifier_module.body:
        # We'll eventually need to handle other top-level statements or filter
        # for specific classes, but this is enough for right now.
        if isinstance(stmt, ast.ClassDef):
          functions.consider_classdef(stmt, compilation_ctx, CloverConverter)
        else:
          converter.visit(stmt)

      if source_text is not None:
        attach_source_snippets(
            mlir_module,
            compilation_ctx.src_filename,
            source_text,
            verifier_module,
        )

      asm = str(
          mlir_module.operation.get_asm(
              enable_debug_info=True, print_generic_op_form=True
          )
      )
    _verify_module_asm(asm)
    return asm
