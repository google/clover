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

"""Symbol formatting, mangling, and namespace validation for Clover."""

from collections.abc import Sequence, Set

from clover import types as types_mod
from mlir.dialects import func

# Prefix for mangled local function names.
LOCAL_FUNC_PREFIX = '_clover_local_'

# Module symbol separator used in MLIR symbol names and C++ namespaces.
MODULE_SEP = '::'

# LINT.IfChange(reserved_cpp_namespaces)
RESERVED_CPP_NAMESPACES: frozenset[str] = frozenset(
    {'detail', 'llvm', 'mlir', 'std'}
)
# LINT.ThenChange(build_defs.bzl:reserved_cpp_namespaces)

# Infix used to mark shadowed function symbols.
SHADOWED_FUNC_INFIX = '.__shadowed_'


def format_local_func_symbol(
    module_prefix: str,
    enclosing_func_names: Sequence[str],
    func_name: str,
) -> str:
  """Formats the mangled MLIR symbol for a locally nested function.

  Args:
    module_prefix: Optional module prefix (e.g. 'pkg::mod') or empty string.
    enclosing_func_names: Sequence of parent function symbol names.
    func_name: Unqualified local function name.

  Returns:
    The mangled MLIR symbol name.
  """
  if module_prefix:
    prefix_sep = f'{module_prefix}{MODULE_SEP}'
    clean_enclosing = [
        name.removeprefix(prefix_sep) for name in enclosing_func_names
    ]
    enclosing_prefix = '__'.join(clean_enclosing)
    return f'{prefix_sep}{LOCAL_FUNC_PREFIX}{enclosing_prefix}__{func_name}'
  enclosing_prefix = '__'.join(enclosing_func_names)
  return f'{LOCAL_FUNC_PREFIX}{enclosing_prefix}__{func_name}'


def format_shadowed_symbol(
    func_name: str,
    existing_symbols: Set[str],
) -> str:
  """Returns the next unused shadowed symbol name for `func_name`.

  Args:
    func_name: The base function symbol name.
    existing_symbols: Set of already allocated symbol names.

  Returns:
    The formatted shadowed symbol name with the lowest unused index suffix.
  """
  idx = 0
  while f'{func_name}{SHADOWED_FUNC_INFIX}{idx}' in existing_symbols:
    idx += 1
  return f'{func_name}{SHADOWED_FUNC_INFIX}{idx}'


def group_funcs_by_cpp_namespace(
    funcs: Sequence[func.FuncOp],
) -> list[tuple[str | None, list[func.FuncOp]]]:
  """Groups contiguous helper functions by their C++ module namespace.

  Grouping is by adjacent functions rather than sorting by namespace because
  C++ requires helpers to be defined before use; reordering could break
  compilation (definition-before-use order), whereas reopening a namespace for
  a later group is valid C++.

  Args:
    funcs: Sequence of function operations to group.

  Returns:
    A list of (namespace, funcs) tuples where namespace is None for root
    functions or a C++ namespace string.
  """
  groups: list[tuple[str | None, list[func.FuncOp]]] = []
  current_ns: str | None = None
  current_group: list[func.FuncOp] = []
  for f in funcs:
    ns = split_cpp_module_namespace(f.name.value)[0]
    if ns == current_ns:
      current_group.append(f)
    else:
      if current_group:
        groups.append((current_ns, current_group))
      current_ns = ns
      current_group = [f]
  if current_group:
    groups.append((current_ns, current_group))
  return groups


def is_module_or_shadowed_func(func_op: func.FuncOp) -> bool:
  """Returns True if the function is from an imported module or shadowed.

  Checks both the 'clover.module' attribute and MODULE_SEP in the name for
  functions from imported modules. Shadowed root functions have neither the
  'clover.module' attribute nor '::' in their symbol name, so
  `is_shadowed_symbol` is needed to cover them.

  Args:
    func_op: The function operation to test.

  Returns:
    True if the function is from an imported module or is shadowed.
  """
  return (
      'clover.module' in func_op.attributes
      or MODULE_SEP in func_op.name.value
      or is_shadowed_symbol(func_op.name.value)
  )


def is_shadowed_symbol(sym_name: str) -> bool:
  """Returns True if `sym_name` is a shadowed function symbol."""
  return SHADOWED_FUNC_INFIX in sym_name


def is_verifier_func(func_op: func.FuncOp) -> bool:
  """Returns True if the function is a root verifier function.

  Args:
    func_op: The MLIR function operation.

  Returns:
    True if the function is a root verifier (has 'clover_base_op' attribute and
    is neither from an imported module nor shadowed).
  """
  return (
      not is_module_or_shadowed_func(func_op)
      and 'clover_base_op' in func_op.attributes
  )


def module_symbol_prefix(module_path: types_mod.ModulePath) -> str:
  """Returns the MLIR symbol prefix for top-level functions in `module_path`."""
  return module_path.to_import_chain().replace('.', MODULE_SEP)


def qualify_cpp_callee(callee: str, target_namespace: str) -> str:
  """Qualifies a helper callee with the root target namespace in C++.

  Args:
    callee: The Clover function or helper symbol to qualify.
    target_namespace: The root target C++ namespace (e.g. '::mlir::test').

  Returns:
    The qualified C++ callee name.
  """
  ns, fn = split_cpp_module_namespace(callee)
  qualified_fn = f'{ns}{MODULE_SEP}{fn}' if ns else fn
  target_ns = target_namespace.lstrip(':')
  if target_ns:
    return f'{MODULE_SEP}{target_ns}{MODULE_SEP}{qualified_fn}'
  return qualified_fn


def qualify_module_symbol(module_prefix: str, symbol_name: str) -> str:
  """Prepends `module_prefix` and `MODULE_SEP` to `symbol_name` if non-empty."""
  if module_prefix:
    return f'{module_prefix}{MODULE_SEP}{symbol_name}'
  return symbol_name


def split_cpp_module_namespace(
    clover_func_name: str,
) -> tuple[str | None, str]:
  """Splits a Clover function symbol into its (C++ namespace, unqualified name).

  Args:
    clover_func_name: The function symbol name (e.g. 'a::b::fn' or 'fn').

  Returns:
    A tuple of `(cpp_namespace, unqualified_name)`, where `cpp_namespace`
    is `None` if the symbol has no module namespace prefix.
  """
  if MODULE_SEP in clover_func_name:
    ns, fn = clover_func_name.rsplit(MODULE_SEP, 1)
    return ns.replace('.', MODULE_SEP), fn.replace('.', '_')
  return None, clover_func_name.replace('.', '_')


def unqualified_cpp_func_name(clover_func_name: str) -> str:
  """Returns the unqualified C++ function name without namespace prefix."""
  return split_cpp_module_namespace(clover_func_name)[1]


def validate_module_namespace(
    segments: Sequence[str],
    *,
    target_namespace: str | None = None,
    context: str = '',
) -> None:
  """Rejects reserved or target-clashing module namespace segments.

  Args:
    segments: The dotted or segmented components of the module namespace.
    target_namespace: Optional root target C++ namespace to check against.
    context: Optional context description (e.g. module name or location)
      appended to error messages.

  Raises:
    ValueError: If any segment clashes with a reserved C++ namespace or with
      the root of `target_namespace`.
  """
  suffix = f' ({context})' if context else ''
  for seg in segments:
    if seg in RESERVED_CPP_NAMESPACES:
      raise ValueError(
          f'Module namespace segment "{seg}" clashes with reserved C++'
          f' namespace "{seg}"{suffix}'
      )
  if target_namespace is not None:
    target_root = target_namespace.lstrip(':').split(MODULE_SEP)[0]
    if target_root and segments and segments[0] == target_root:
      raise ValueError(
          f'Module namespace segment "{segments[0]}" clashes with target C++'
          f' namespace "{target_root}"{suffix}'
      )
