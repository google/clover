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

"""Functions and types to manage scopes in the Clover IR."""

from __future__ import annotations

import ast
import dataclasses
import enum
from typing import Any, Callable, Protocol

from clover import types as types_mod
from mlir import ir


class Sentinel(enum.Enum):
  """Sentinel value for compiler property resolution."""

  NOT_CONSTANT = enum.auto()


NOT_CONSTANT = Sentinel.NOT_CONSTANT


@dataclasses.dataclass
class PendingValue:
  """Represents a value whose type is not yet known."""

  # The finalizer function takes the resolved type and creates the final
  # value, which is then stored in the ResolvedNode.
  # We can tighten up this contract by, say, accepting a Scope object or
  # otherwise enforcing the action to be taken in the finalizer, if desired.
  finalizer: Callable[[types_mod.Type], None]


ResolvedValue = ir.Value | ir.OpView | PendingValue | None


class ResolveNodeCallback(Protocol):
  """Callback protocol for resolving AST nodes."""

  def __call__(
      self,
      node: ast.AST,
      value: ResolvedValue,
      cloverc_type: types_mod.Type,
      constant_value: Any = NOT_CONSTANT,
  ) -> None:
    ...  # Protocol stub


@dataclasses.dataclass
class ResolvedNode:
  """Represents a resolved symbol value and type.

  Attributes:
    value: The resolved IR value or op view.
    type: The resolved Clover type.
    constant_value: The compile-time constant value, if any.
    poison_error: Optional diagnostic message raised by `Scope.get_symbol` when
      this binding is read. Used to mark symbols whose runtime value is not
      well-defined at the current program point: specifically, after a runtime
      `for` loop (`scf.for`), the loop target variable and any variables first
      assigned inside the loop body cannot be read after the loop because the
      trip count is only known at runtime and may be zero (so no SSA value is
      guaranteed to exist unless the variable was initialized before the loop
      and carried via `iter_args`). Reassigning the symbol after the loop
      replaces the poisoned `ResolvedNode` with a valid binding.
  """

  value: ResolvedValue
  type: types_mod.Type
  constant_value: Any = NOT_CONSTANT
  poison_error: str | None = None

  @property
  def is_constant(self) -> bool:
    """Returns True if this node represents a compile-time constant."""
    return self.constant_value is not NOT_CONSTANT


class GlobalContext:
  """Represents the global context for a module.

  Attributes:
    modules: A dictionary of modules to scopes.
    importing: A stack of module paths currently being imported.
    module_files: A dictionary mapping normalized file paths to their module
      path.
  """

  def __init__(self):
    # Modules we've already translated, so we don't re-translate them.
    self.modules: dict[types_mod.ModulePath, Scope] = {}
    self.importing: list[types_mod.ModulePath] = []
    self.module_files: dict[str, types_mod.ModulePath] = {}


_GLOBAL_CONTEXT = GlobalContext()


def get_global_context() -> GlobalContext:
  return _GLOBAL_CONTEXT


class Scope:
  """Represents a scope in the Clover IR."""

  def __init__(
      self,
      parent: Scope | None,
      is_function_scope: bool = False,
  ):
    self.parent = parent
    self.is_function_scope = is_function_scope
    self.symbol_table: dict[str, ResolvedNode] = {}
    self.types: dict[str, types_mod.Type] = {}
    self.dynamic_types: set[str] = set()
    self.class_constants: dict[str, ResolvedNode] = {}
    self.class_struct_mnemonic: str | None = None
    self.imported_modules: set[types_mod.ModulePath] = set()

  def push_scope(self, is_function_scope: bool = False) -> Scope:
    """Adds a new scope to the scope stack, in place."""
    return Scope(parent=self, is_function_scope=is_function_scope)

  def pop_scope(self) -> Scope:
    """Removes the current scope from the scope stack and returns the parent."""
    if self.parent is None:
      raise ValueError('Cannot pop top-level scope.')
    return self.parent

  def get_root_scope(self) -> Scope:
    """Returns the top-level scope."""
    if self.parent is None:
      return self
    return self.parent.get_root_scope()

  def get_module_scope(self) -> Scope:
    """Returns the module-level ancestor scope (child of root scope)."""
    curr = self
    root_scope = self.get_root_scope()
    while curr.parent is not None and curr.parent is not root_scope:
      curr = curr.parent
    return curr

  def clear(self):
    """Resets the scope."""
    self.symbol_table.clear()
    self.types.clear()
    self.dynamic_types.clear()
    self.class_constants.clear()
    self.class_struct_mnemonic = None
    self.imported_modules.clear()

  def _lazy_resolve(self, name: str) -> bool:
    """Lazily resolves a type name if it  is a sized primitive.

    A choice was made - and I'm not completely sure it was the right one - to
    only lazily resolve the full set of MLIR primitive types (e.g., i4, bf16,
    f8E4M3B11FNUZ (this is a real type!), etc.), instead of loading them up-
    front with the rest of the builtins.

    Args:
      name: The name of the type to resolve.

    Returns:
      True if the type was resolved and added to the scope, False otherwise.
    """
    root = self.get_root_scope()
    if name in root.types:
      return True

    if types_mod.IntegerType.matches(name):
      resolved = types_mod.IntegerType.parse(name)
    elif types_mod.FloatType.matches(name):
      resolved = types_mod.FloatType.parse(name)
    elif types_mod.ComplexType.matches(name):
      resolved = types_mod.ComplexType.parse(name)
    else:
      return False

    root.types[name] = resolved
    root.symbol_table[name] = ResolvedNode(
        value=None, type=types_mod.TypeMetaType(resolved)
    )
    root.dynamic_types.add(name)
    return True

  def add_symbol(self, name: str, value: ResolvedNode):
    """Adds a symbol to the current scope."""
    self.symbol_table[name] = value

  def add_type(self, name: str, cloverc_type: types_mod.Type):
    """Adds a type to the current scope."""
    self.types[name] = cloverc_type

  def has_type(self, name: str | None) -> bool:
    """Returns true if the type is in the current scope or any parent scope."""
    if name is None:
      return False
    if name in self.types:
      return True
    if self.parent is not None:
      return self.parent.has_type(name)
    return self._lazy_resolve(name)

  def get_symbol(self, name: str) -> ResolvedNode:
    """Returns the symbol with the given name, raising ValueError if not found."""
    if name in self.symbol_table:
      node = self.symbol_table[name]
      if node.poison_error is not None:
        raise ValueError(node.poison_error)
      return node
    if self.parent is not None:
      return self.parent.get_symbol(name)
    if self._lazy_resolve(name):
      return self.symbol_table[name]
    raise ValueError(f'Symbol {name} not found in scope.')

  def get_local_symbol(self, name: str) -> ResolvedNode | None:
    """Returns the symbol if bound in the innermost enclosing function scope.

    Walks from `self` up to (and including) the innermost `is_function_scope`
    ancestor, stopping before the module and root scopes and never crossing
    into an outer function's scope. Returns None if `name` is not bound in
    that function-local scope or if the binding is poisoned.

    Args:
      name: The symbol name to look up.
    """
    module_scope = self.get_module_scope()
    root_scope = self.get_root_scope()
    curr: Scope | None = self
    while (
        curr is not None and curr is not module_scope and curr is not root_scope
    ):
      if name in curr.symbol_table:
        node = curr.symbol_table[name]
        return None if node.poison_error is not None else node
      if curr.is_function_scope:
        break
      curr = curr.parent
    return None

  def get_type(self, name: str) -> types_mod.Type:
    """Returns the type with the given name, raising ValueError if not found."""
    if name in self.types:
      return self.types[name]
    if self.parent is not None:
      return self.parent.get_type(name)
    if self._lazy_resolve(name):
      return self.types[name]
    raise ValueError(f'Type {name} not found in scope.')

  def is_module_scope(self, name: str) -> bool:
    """Returns True if the symbol is defined in the module top-level scope."""
    if name in self.symbol_table:
      return (
          self is self.get_root_scope() or self.parent is self.get_root_scope()
      )
    if self.parent is not None:
      return self.parent.is_module_scope(name)
    return False

  @property
  def local_symbols(self) -> dict[str, ResolvedNode]:
    """Returns the symbols defined in the current scope level only."""
    return self.symbol_table

  def lookup_class_constant(
      self, struct_type: types_mod.Type, name: str
  ) -> ResolvedNode | None:
    """Returns the class constant `name` if `struct_type` matches an enclosing verifier class scope."""
    if not isinstance(struct_type, types_mod.StructType):
      return None
    mnemonic = struct_type.mnemonic()
    curr: Scope | None = self
    while curr is not None:
      if (
          curr.class_struct_mnemonic == mnemonic
          and name in curr.class_constants
      ):
        return curr.class_constants[name]
      curr = curr.parent
    return None


# The top-level scope, which has no parent - this is the scope in which
# built-ins and other magic entities are defined.
_ROOT_SCOPE = Scope(parent=None)


def get_root_scope() -> Scope:
  return _ROOT_SCOPE


def resolve_imported_member(
    scope: Scope, module_path: types_mod.ModulePath, name: str
) -> ResolvedNode | None:
  """Resolves a member of an imported module within the current scope."""
  global_ctx = get_global_context()
  imported_modules = scope.get_module_scope().imported_modules
  if module_path in imported_modules and module_path in global_ctx.modules:
    return global_ctx.modules[module_path].symbol_table.get(name)
  return None
