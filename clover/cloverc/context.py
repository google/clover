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

"""Compilation context managing MLIR context, module, scopes, and locations."""

import ast
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import os

from clover import symbols
from clover.cloverc import ast_utils
from clover.cloverc import builtins
from clover.cloverc import scope as scope_mod
from clover.cloverc import utils
from mlir import ir

normalize_source_path = utils.normalize_source_path


def _normalize_module_map(
    module_map: Mapping[str, str | Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
  """Normalizes and validates a user module mapping.

  Deduplicates identical `os.path.normpath` paths while preserving order when
  multiple distinct paths are mapped to the same module name (so ambiguity is
  caught when that module is imported). Rejects shadowing built-in modules or
  invalid dotted identifier module names.
  """
  if not module_map:
    return {}
  normalized: dict[str, tuple[str, ...]] = {}
  for name, paths in module_map.items():
    if name in builtins.BUILTIN_MODULES:
      raise ValueError(f'Module "{name}" cannot shadow built-in module')
    parts = name.split('.')
    if not name or not all(part.isidentifier() for part in parts):
      raise ValueError(f'Invalid module name "{name}" in module_map')
    # Validate here for library callers as well as in
    # cloverc.parse_clover_module_flags for early CLI flag errors.
    symbols.validate_module_namespace(parts, context=f'module "{name}"')
    if isinstance(paths, str):
      path_seq = [paths]
    else:
      path_seq = list(paths)
    seen_paths = set()
    norm_paths = []
    for p in path_seq:
      norm_p = os.path.normpath(p)
      if norm_p not in seen_paths:
        seen_paths.add(norm_p)
        norm_paths.append(norm_p)
    normalized[name] = tuple(norm_paths)
  return normalized


class CompilationContext:
  """Manages the contextual state for Clover compilation."""

  def __init__(
      self,
      src_filename: str,
      current_scope: scope_mod.Scope,
      mlir_context: ir.Context,
      root_scope: scope_mod.Scope | None = None,
      module: ir.Module | None = None,
      module_prefix: str = '',
      module_map: Mapping[str, str | Sequence[str]] | None = None,
      module_name: str | None = None,
      no_implicit_search: bool = False,
      search_paths: Sequence[str] | None = None,
      src_path: str | None = None,
      source_text: str | None = None,
      source_files: dict[str, str] | None = None,
      wrap_ssa_values: bool = False,
  ):
    """Initializes a CompilationContext.

    Args:
      src_filename: The path of the source file being compiled (normalized for
        display, locations, and diagnostics).
      current_scope: The current active Scope.
      mlir_context: The MLIR Context.
      root_scope: The root/global Scope. If None, derived from current_scope.
      module: The MLIR Module being populated, if already created.
      module_prefix: Optional prefix applied to MLIR symbol names of top-level
        functions emitted in this module (used to disambiguate imported modules
        such as `broadcast`).
      module_map: Optional mapping of module names to file path(s) for imported
        modules.
      module_name: Optional canonical dotted module name (e.g. 'helpers' or
        'a.b') for imported modules, or None for the root verifier module.
      no_implicit_search: If True, disables implicit directory search (root file
        directory, --clover_path, and CLOVERPATH) and only resolves user modules
        from module_map.
      search_paths: Optional sequence of directory paths searched for imported
        modules (from --clover_path and CLOVERPATH).
      src_path: Optional un-normalized real file path as opened on the
        filesystem. If omitted, defaults to src_filename before normalization.
      source_text: Optional source text of the module, used for indexing
        comments and directives.
      source_files: Optional mutable mapping populated with paths and contents
        of actually loaded/imported source files for error snippet formatting.
      wrap_ssa_values: Temporary migration flag. If True, resolve migrated
        built-in modules and `ValueType`-wrapped tensor builtin signatures.
    """
    self.src_filename = utils.normalize_source_path(src_filename)
    self.src_path = src_filename if src_path is None else src_path
    self.current_scope = current_scope
    self.mlir_context = mlir_context
    self.root_scope = (
        root_scope if root_scope is not None else current_scope.get_root_scope()
    )
    self.module = module
    self.module_prefix = module_prefix
    self.module_map = _normalize_module_map(module_map)
    self.module_name = module_name
    self.no_implicit_search = no_implicit_search
    self.search_paths: tuple[str, ...] = tuple(
        p for p in search_paths or () if p
    )
    self.source_text = source_text
    self.source_files = source_files
    self.wrap_ssa_values = wrap_ssa_values
    self.comment_index = (
        ast_utils.CloverCommentIndex(source_text, filename=src_filename)
        if source_text is not None
        else None
    )

  def push_scope(self, is_function_scope: bool = False) -> scope_mod.Scope:
    """Pushes a new child scope from current_scope and sets it as current.

    Args:
      is_function_scope: Whether the new scope is the root scope of a function.

    Returns:
      The newly created and entered child Scope.
    """
    self.current_scope = self.current_scope.push_scope(
        is_function_scope=is_function_scope
    )
    return self.current_scope

  def pop_scope(self) -> scope_mod.Scope:
    """Pops the current scope, setting current_scope back to its parent.

    Returns:
      The previous (popped) Scope.

    Raises:
      ValueError: If attempting to pop a top-level scope without parent.
    """
    popped = self.current_scope
    self.current_scope = self.current_scope.pop_scope()
    return popped

  def get_ir_location(self, node: ast.AST) -> ir.Location:
    """Returns an MLIR ir.Location for the given AST node.

    Args:
      node: The AST node to get location from.

    Returns:
      An MLIR ir.Location.
    """
    return ast_utils.get_ir_location(self.src_filename, node)

  def get_location_str(self, node: ast.AST) -> str:
    """Returns a formatted string location: filename:line:col.

    Args:
      node: The AST node to format.

    Returns:
      Formatted location string.
    """
    return ast_utils.get_location_str(self.src_filename, node)

  def get_module_scope(self) -> scope_mod.Scope:
    """Returns the module-level scope for the current scope.

    This is one level above the root-most scope (which contains built-ins).

    Returns:
      The module-level Scope.
    """
    curr = self.current_scope
    while curr.parent is not None and curr.parent is not self.root_scope:
      curr = curr.parent
    return curr

  @contextlib.contextmanager
  def insertion_guard(
      self, target: ir.Block | ir.InsertionPoint | ir.Operation
  ) -> Iterator[ir.InsertionPoint]:
    """Context manager for setting an MLIR insertion point.

    MLIR operations are emitted into the currently active `ir.InsertionPoint`.
    This guard allows temporarily directing op emission into a given block,
    before a specific operation, or at an existing insertion point.

    When the context block exits, the previous insertion point is
    automatically restored.

    Args:
      target: An `ir.Block` (appends to block), `ir.Operation` (inserts before
        op), or an existing `ir.InsertionPoint`.

    Yields:
      The active `ir.InsertionPoint`.

    Raises:
      TypeError: If target is not a supported type.
    """
    if isinstance(target, ir.InsertionPoint):
      ip = target
    elif isinstance(target, (ir.Block, ir.Operation)):
      ip = ir.InsertionPoint(target)
    else:
      raise TypeError(f'Unsupported insertion target type: {type(target)}')

    with ip:
      yield ip

  @contextlib.contextmanager
  def scope_guard(
      self, is_function_scope: bool = False
  ) -> Iterator[scope_mod.Scope]:
    """Context manager for entering a new child scope and restoring on exit.

    Pushes a new child scope from `current_scope` upon entering the `with`
    block, yields the new child scope, and automatically restores
    `current_scope` to the previous scope upon exit, even if an exception
    is raised.

    Args:
      is_function_scope: Whether the new scope is the root scope of a function.

    Yields:
      The newly created and entered child `Scope`.
    """
    prev_scope = self.current_scope
    self.current_scope = self.current_scope.push_scope(
        is_function_scope=is_function_scope
    )
    try:
      yield self.current_scope
    finally:
      self.current_scope = prev_scope
