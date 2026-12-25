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

"""Attribute access lowering for objects, enums, imports, and struct members."""

import ast
from typing import Any, cast

from absl import logging
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import ast_utils
from clover.cloverc import ir_utils
from clover.cloverc import scope as scope_mod
from clover.cloverc import value_resolver
from mlir import ir


def _emit_class_constant_attribute(
    converter: Any,
    node: ast.Attribute,
    value_type: (
        types_mod.StructType | types_mod.AttributeType | types_mod.ValueType
    ),
    loc: ir.Location,
) -> bool:
  """Resolves a class-level constant attribute access if defined on value_type.

  Args:
    converter: The CloverConverter instance.
    node: The `ast.Attribute` node being accessed.
    value_type: The struct, attribute, or value type of the base expression.
    loc: The IR location of the attribute access.

  Returns:
    True if the attribute was resolved as a class constant, False otherwise.
  """
  if (
      const_node := converter.scope.lookup_class_constant(value_type, node.attr)
  ) is None:
    return False
  const_val = value_resolver.localize_value(
      ir_utils.as_value(cast(ir.Value | ir.OpView, const_node.value)),
      loc,
  )
  converter._resolve_node(
      node,
      const_val,
      const_node.type,
      constant_value=const_node.constant_value,
  )
  return True


def _emit_import_attribute(
    converter: Any,
    node: ast.Attribute,
    value_type: types_mod.ImportType,
    loc: ir.Location,
) -> None:
  """Resolves an attribute access on an imported module symbol.

  Args:
    converter: The CloverConverter instance.
    node: The `ast.Attribute` node being accessed.
    value_type: The import type indicating the module.
    loc: The IR location of the attribute access.
  """
  global_ctx = scope_mod.get_global_context()
  imported_modules = converter.scope.get_module_scope().imported_modules
  mod_path = value_type.module_path
  child_path = types_mod.ModulePath([*mod_path.names, node.attr])

  is_submodule_prefix = any(
      m.names[: len(child_path.names)] == child_path.names
      for m in imported_modules
  )

  is_mod_imported = (
      mod_path in imported_modules and mod_path in global_ctx.modules
  )

  if (
      is_submodule_prefix
      and scope_mod.resolve_imported_member(
          converter.scope, mod_path, node.attr
      )
      is not None
  ):
    raise ValueError(
        f'Symbol collision: "{node.attr}" in module "{mod_path}" collides with'
        f' submodule "{child_path}" @ {loc}'
    )

  if is_submodule_prefix:
    converter._resolve_node(node, None, types_mod.ImportType(child_path))
    return

  import_symbol = scope_mod.resolve_imported_member(
      converter.scope, mod_path, node.attr
  )
  if import_symbol is None:
    if not is_mod_imported:
      raise ValueError(f'Module "{mod_path}" is not imported @ {loc}')
    mod_scope = global_ctx.modules[mod_path]
    try:
      import_symbol = mod_scope.get_symbol(node.attr)
    except ValueError as e:
      hint = ast_utils.format_close_matches(
          node.attr, mod_scope.symbol_table.keys()
      )
      raise ValueError(
          f'Module "{mod_path}" has no symbol "{node.attr}"{hint} @ {loc}'
      ) from e
  sym_val = import_symbol.value
  in_nested_scope = (
      converter.scope.parent is not None
      and converter.scope.parent is not converter.scope.get_root_scope()
  )
  if (
      in_nested_scope
      and sym_val is not None
      and import_symbol.is_constant
      and import_symbol.constant_value is not None
  ):
    const_op = ir_utils.emit_constant(
        import_symbol.constant_value,
        import_symbol.type,
        loc=loc,
    )
    sym_val = ir_utils.as_value(const_op)
  elif (
      in_nested_scope
      and isinstance(sym_val, (ir.Value, ir.OpView))
      and (localized := value_resolver.try_localize_value(sym_val, loc))
      is not None
  ):
    sym_val = localized

  converter._resolve_node(
      node,
      sym_val,
      import_symbol.type,
      constant_value=import_symbol.constant_value,
  )


def _emit_scoped_member_attribute(
    converter: Any,
    node: ast.Attribute,
    value: ir.Value,
    value_type: types_mod.TypeMetaType,
    loc: ir.Location,
) -> None:
  """Resolves a scoped member access on a type meta-type (e.g. enum members).

  Args:
    converter: The CloverConverter instance.
    node: The `ast.Attribute` node being accessed.
    value: The SSA value of the base expression.
    value_type: The meta type containing the represented type.
    loc: The IR location of the attribute access.

  Raises:
    ValueError: If represented_type is not an EnumType.
  """
  represented_type = value_type.represented_type
  if isinstance(represented_type, types_mod.EnumType):
    if represented_type.values and node.attr not in represented_type.values:
      valid = ', '.join(sorted(represented_type.values))
      raise ValueError(
          f'Enum {represented_type.mnemonic()} has no member {node.attr!r};'
          f' valid members: {valid} @ {loc}'
      )
    converter._resolve_node(
        node,
        clover_ops.get_scoped_member(
            value=value,
            member_name=ir.StringAttr.get(node.attr),
            result=represented_type.to_mlir_type(),
            loc=loc,
        ),
        represented_type,
    )
  elif isinstance(represented_type, types_mod.RuntimeType):
    raise ValueError(
        f'Cannot access member {node.attr} on unspecialized runtime type;'
        ' narrow it first with `isinstance(x.type, tensor)` or'
        f' `isinstance(x.type, shaped)` @ {loc}'
    )
  else:
    raise ValueError(
        f'Cannot access member {node.attr} on type {represented_type} @ {loc}'
    )


def _emit_struct_or_attribute_member(
    converter: Any,
    node: ast.Attribute,
    value: ir.Value,
    value_type: (
        types_mod.StructType | types_mod.AttributeType | types_mod.ValueType
    ),
    loc: ir.Location,
) -> None:
  """Emits member access on a struct, attribute, or value type.

  Widens integer members to the default integer type if needed.

  Args:
    converter: The CloverConverter instance.
    node: The `ast.Attribute` node being accessed.
    value: The SSA value of the base expression.
    value_type: The struct, attribute, or value type of the base.
    loc: The IR location of the attribute access.

  Raises:
    ValueError: If member resolution fails.
  """
  if _emit_class_constant_attribute(converter, node, value_type, loc):
    return
  try:
    member_type = _resolve_instance_member_type(value_type, node.attr)
    member_val = clover_ops.get_instance_member(
        value=value,
        member_name=ir.StringAttr.get(node.attr),
        result=member_type.to_mlir_type(),
        loc=loc,
    )
    if isinstance(member_type, types_mod.IntegerType):
      member_val, member_type = value_resolver.widen_integer_to_default(
          member_val, member_type, loc
      )
    converter._resolve_node(node, member_val, member_type)
  except ValueError as e:
    logging.vlog(2, f'value_type: {value_type}')
    raise ValueError(f'{e} @ {loc}') from e


def _is_shaped_type_access(value_type: types_mod.Type, attr: str) -> bool:
  """Returns whether `<value>.<attr>` reads a shaped value's full MLIR type."""
  return (
      attr == 'type'
      and types_mod.is_shaped_struct(value_type)
      and not value_type.has_member('type')
  )


def _require_base_ssa_value(
    converter: Any, base_node: ast.AST, value: ir.Value | None
) -> ir.Value:
  """Asserts and returns the non-null SSA value of an attribute base expression.

  Args:
    converter: The CloverConverter instance.
    base_node: The AST node of the base expression.
    value: The candidate SSA value to validate.

  Returns:
    The non-null `ir.Value`.
  """
  assert value is not None, (
      f'Expected SSA value for node: {ast.dump(base_node)} @'
      f' {converter._get_location(base_node)}'
  )
  return value


def _resolve_instance_member_type(
    value_type: (
        types_mod.StructType | types_mod.AttributeType | types_mod.ValueType
    ),
    attr: str,
) -> types_mod.Type:
  """Returns the member type for a struct, attribute, or value type.

  Args:
    value_type: The struct, attribute, or value type of the instance.
    attr: The member name being accessed.

  Returns:
    The resolved member type.
  """
  if _is_shaped_type_access(value_type, attr):
    # `t.type`: the shaped value's full MLIR type (e.g. `tensor<4x1xf32>`),
    # derived from (not stored alongside) its shape and element type.
    return types_mod.TypeMetaType(
        value_type.inner_type
        if isinstance(value_type, types_mod.ValueType)
        else value_type
    )
  return value_type.get_member_type(attr)


def emit_attribute(converter: Any, node: ast.Attribute) -> None:
  """Lowers an attribute access expression (e.g. `obj.attr`).

  Args:
    converter: The CloverConverter instance.
    node: The `ast.Attribute` AST node.

  Raises:
    ValueError: If the attribute access is invalid or unsupported.
  """
  logging.vlog(2, f'visit_Attribute: {ast.dump(node)}')
  loc = converter._get_location(node)
  resolved_base = converter._visit_node(node.value)
  value = cast(ir.Value | None, resolved_base.value)
  value_type = resolved_base.type

  if isinstance(value_type, types_mod.TypeMetaType):
    val = _require_base_ssa_value(converter, node.value, value)
    if (
        isinstance(value_type.represented_type, types_mod.StructType)
        and types_mod.is_shaped_struct(value_type.represented_type)
        and node.attr in ('element_type', 'shape')
        and value_type.represented_type.has_member(node.attr)
        and ir_utils.defining_op_name(val) != 'clover.get_global_symbol'
    ):
      _emit_struct_or_attribute_member(
          converter, node, val, value_type.represented_type, loc
      )
    else:
      _emit_scoped_member_attribute(converter, node, val, value_type, loc)
  elif isinstance(value_type, types_mod.ImportType):
    _emit_import_attribute(converter, node, value_type, loc)
  elif isinstance(
      value_type,
      (types_mod.StructType, types_mod.AttributeType, types_mod.ValueType),
  ):
    val = _require_base_ssa_value(converter, node.value, value)
    _emit_struct_or_attribute_member(converter, node, val, value_type, loc)
  elif isinstance(value_type, types_mod.RuntimeType):
    raise ValueError(
        f'Cannot access member {node.attr} on unspecialized runtime type;'
        ' narrow it first with isinstance(..., tensor) or isinstance(...,'
        f' shaped) @ {loc}'
    )
  else:
    raise ValueError(
        f'Cannot access member {node.attr} on non-struct type {value_type} @'
        f' {loc}'
    )
