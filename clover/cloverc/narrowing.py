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

"""Type-narrowing and symbol-materialization utilities for cloverc."""

import ast
from collections.abc import Mapping

from absl import logging
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import ast_utils
from clover.cloverc import scope as scope_mod
from clover.cloverc import value_resolver
from mlir import ir

NarrowingList = list[tuple[ast.AST, types_mod.Type]]


def apply_narrowings(scope: scope_mod.Scope, narrowings: NarrowingList) -> None:
  """Applies a list of `(node, new_type)` narrowings to `scope`."""
  for target_node, new_type in narrowings:
    update_type(scope, target_node, new_type)


def get_narrowings(
    node_narrowings: Mapping[ast.AST, tuple[NarrowingList, NarrowingList]],
    node: ast.AST,
) -> tuple[NarrowingList, NarrowingList]:
  """Returns `(when_true, when_false)` type narrowings for `node`."""
  return node_narrowings.get(node, ([], []))


materialize_symbol_value = value_resolver.materialize_symbol_value


def _refine_struct_members(
    base: types_mod.StructType,
    overlay: types_mod.StructType,
    *,
    allow_new: bool = False,
) -> types_mod.StructType:
  """Returns `base` with any narrower member types from `overlay` applied."""
  updated = dict(base.members)
  for k, overlay_v in overlay.transitive_members().items():
    if base.has_member(k):
      base_v = base.get_member(k)
      refined = narrow_type(base_v, overlay_v)
      if refined != base_v or k in updated:
        updated[k] = refined
    elif allow_new:
      updated[k] = overlay_v
  return base.with_members(updated) if updated != base.members else base


def narrow_type(
    current_type: types_mod.Type, target_type: types_mod.Type
) -> types_mod.Type:
  """Refines `current_type` toward `target_type` without widening."""
  if current_type == target_type:
    return current_type
  if isinstance(target_type, types_mod.StructType):
    if not isinstance(current_type, types_mod.StructType):
      if not target_type.mnemonic():
        return current_type
    elif not target_type.mnemonic() or current_type.is_subtype_of(target_type):
      allow_new = (
          not target_type.mnemonic()
          or current_type.mnemonic() == target_type.mnemonic()
      )
      return _refine_struct_members(
          current_type, target_type, allow_new=allow_new
      )
    elif target_type.is_subtype_of(current_type):
      # Preserve already-narrowed member types (e.g. `x.shape is not None`
      # before `isinstance(x, tensor)`) when refining a supertype to a subtype.
      return _refine_struct_members(target_type, current_type)
    else:
      return current_type
  if isinstance(current_type, types_mod.OptionalType) and not isinstance(
      target_type, types_mod.OptionalType
  ):
    return target_type
  if isinstance(current_type, (types_mod.RuntimeType, types_mod.AnyType)):
    return target_type
  if current_type.describes(target_type):
    return target_type
  return current_type


def record_none_narrowing(
    node_narrowings: dict[ast.AST, tuple[NarrowingList, NarrowingList]],
    node: ast.Compare,
    op: ast.cmpop,
    lhs: ast.expr,
    rhs: ast.expr,
    opt_type: types_mod.OptionalType,
) -> None:
  """Records `node_narrowings` for `x == None` / `x is not None` comparisons."""
  if isinstance(rhs, ast.Constant) and rhs.value is None:
    subject = lhs
  elif isinstance(lhs, ast.Constant) and lhs.value is None:
    subject = rhs
  else:
    return
  narrowed = opt_type.inner_type.concretize()
  if isinstance(op, (ast.Eq, ast.Is)):
    node_narrowings[node] = ([], [(subject, narrowed)])
  elif isinstance(op, (ast.NotEq, ast.IsNot)):
    node_narrowings[node] = ([(subject, narrowed)], [])


def update_type(
    scope: scope_mod.Scope, node: ast.AST, new_type: types_mod.Type
) -> None:
  """Updates the type of the given node in the scope.

  Needed to handle cases such as calls to `isinstance()` or `is not None`
  checks that implicitly narrow the expressed type of the argument being
  checked.

  Args:
    scope: The scope in which to update the symbol type.
    node: The AST node to update.
    new_type: The new CloverC type.
  """
  logging.vlog(2, f'Updating type of {ast.dump(node)} to {new_type}')
  while True:
    if isinstance(node, ast.Attribute):
      new_type = types_mod.StructType(name='', members={node.attr: new_type})
      node = node.value
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == 'getattr'
        and len(node.args) == 2
    ):
      attr_name = ast_utils.get_constant_str_value(node.args[1])
      if attr_name is None and isinstance(node.args[1], ast.Name):
        try:
          sym = scope.get_symbol(node.args[1].id)
          if sym.is_constant and isinstance(sym.constant_value, str):
            attr_name = sym.constant_value
        except ValueError:
          pass
      if attr_name is not None:
        new_type = types_mod.StructType(name='', members={attr_name: new_type})
        node = node.args[0]
      else:
        break
    else:
      break
  if not isinstance(node, ast.Name):
    return
  try:
    resolved_node = scope.get_symbol(node.id)
  except ValueError:
    return
  scope.add_symbol(
      node.id,
      scope_mod.ResolvedNode(
          value=resolved_node.value,
          type=narrow_type(resolved_node.type, new_type),
          constant_value=resolved_node.constant_value,
      ),
  )
