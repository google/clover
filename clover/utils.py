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

"""Generally-useful functions, etc."""

import re

from clover import utils_runfiles

# TODO: Should we put top-level code like this and types.py in
# a `common` subdirectory to keep things a bit tidier?

# `mlir::ShapedType::kDynamic`: the sentinel MLIR stores in a shaped type's
# dimension list for a dynamic (`?`) extent. Mirrors `clover.DYNAMIC_DIM`.
DYNAMIC_DIM = -(2**63)
DYNAMIC_DIM_MARKER = '?'
INT64_MAX = (1 << 63) - 1
INT64_MIN = -(1 << 63)


def camel_to_snake(name: str) -> str:
  """Converts a CamelCase name to snake_case, preserving dialect prefix if present."""
  if '.' in name:
    prefix, rest = name.split('.', 1)
    return f'{prefix}.{camel_to_snake(rest)}'

  name = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
  return re.sub('([a-z0-9])([A-Z])', r'\1_\2', name).lower()


def get_resource_filename(path: str) -> str:
  """Returns the filesystem path for a workspace-relative runfile or resource."""
  return utils_runfiles.get_resource_filename(path)


def is_apfloat_cpp_type(cpp_type: str) -> bool:
  """Returns True if `cpp_type` is an `llvm::APFloat` scalar attribute return type."""
  return cpp_type.removeprefix('::') in ('APFloat', 'llvm::APFloat')


def is_apint_cpp_type(cpp_type: str) -> bool:
  """Returns True if `cpp_type` is an `llvm::APInt` scalar attribute return type."""
  return cpp_type.removeprefix('::') in ('APInt', 'llvm::APInt')


def normalize_cpp_namespace(cpp_namespace: str | None) -> str:
  """Returns `cpp_namespace` without surrounding whitespace or a leading `::`.

  For example, `' ::mlir::TFL '` becomes `'mlir::TFL'`.

  Args:
    cpp_namespace: A C++ namespace, optionally globally qualified (e.g.,
      `'::mlir::TFL'`). `None` and empty strings are allowed.

  Returns:
    The normalized namespace, or `''` if `cpp_namespace` is empty or `None`.

  Raises:
    ValueError: If any other leading `:` remains after removing one leading
      `::` (e.g., `':mlir'` or `':::mlir'`).
  """
  if not cpp_namespace:
    return ''
  normalized = cpp_namespace.strip().removeprefix('::')
  if normalized.startswith(':'):
    raise ValueError(f'Malformed C++ namespace: {cpp_namespace!r}')
  return normalized


def snake_to_camel(name: str) -> str:
  """Converts a snake_case name to CamelCase, preserving existing capitals."""
  return ''.join(x[0].upper() + x[1:] for x in name.split('_') if x)
