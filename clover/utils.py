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

from collections.abc import Mapping, Sequence
import dataclasses
import os
import re
import sys
import types
from typing import Any

from clover import _runfiles

# TODO: Should we put top-level code like this and types.py in
# a `common` subdirectory to keep things a bit tidier?

# `mlir::ShapedType::kDynamic`: the sentinel MLIR stores in a shaped type's
# dimension list for a dynamic (`?`) extent. Mirrors `clover.DYNAMIC_DIM`.
DYNAMIC_DIM = -(2**63)
DYNAMIC_DIM_MARKER = '?'
INT64_MAX = (1 << 63) - 1
INT64_MIN = -(1 << 63)


@dataclasses.dataclass(frozen=True)
class DenseArrayAttrSpec:
  """Metadata for one of MLIR's built-in `Dense*ArrayAttr` storage types.

  Attributes:
    attr_cpp_type: Unprefixed MLIR C++ storage type (e.g.
      `'mlir::DenseI64ArrayAttr'`).
    element_cpp_type: C++ element type inside `llvm::ArrayRef<T>` (e.g.
      `'int64_t'`).
    mlir_element_type: MLIR assembly element type mnemonic (e.g. `'i1'`, `'i8'`,
      `'i16'`, `'i32'`, `'i64'`, `'f32'`, `'f64'`).
    int_bit_width: Bit width for integer dense arrays (`8`, `16`, `32`, `64`),
      or `None` for boolean/float dense arrays.
    is_float: Whether elements are floating-point (`f32`/`f64`).
  """

  attr_cpp_type: str
  element_cpp_type: str
  mlir_element_type: str
  int_bit_width: int | None = None
  is_float: bool = False


DENSE_ARRAY_ATTR_SPECS: tuple[DenseArrayAttrSpec, ...] = (
    DenseArrayAttrSpec(
        attr_cpp_type='mlir::DenseBoolArrayAttr',
        element_cpp_type='bool',
        mlir_element_type='i1',
    ),
    DenseArrayAttrSpec(
        attr_cpp_type='mlir::DenseF32ArrayAttr',
        element_cpp_type='float',
        mlir_element_type='f32',
        is_float=True,
    ),
    DenseArrayAttrSpec(
        attr_cpp_type='mlir::DenseF64ArrayAttr',
        element_cpp_type='double',
        mlir_element_type='f64',
        is_float=True,
    ),
    DenseArrayAttrSpec(
        attr_cpp_type='mlir::DenseI16ArrayAttr',
        element_cpp_type='int16_t',
        mlir_element_type='i16',
        int_bit_width=16,
    ),
    DenseArrayAttrSpec(
        attr_cpp_type='mlir::DenseI32ArrayAttr',
        element_cpp_type='int32_t',
        mlir_element_type='i32',
        int_bit_width=32,
    ),
    DenseArrayAttrSpec(
        attr_cpp_type='mlir::DenseI64ArrayAttr',
        element_cpp_type='int64_t',
        mlir_element_type='i64',
        int_bit_width=64,
    ),
    DenseArrayAttrSpec(
        attr_cpp_type='mlir::DenseI8ArrayAttr',
        element_cpp_type='int8_t',
        mlir_element_type='i8',
        int_bit_width=8,
    ),
)

DENSE_ARRAY_ATTR_BY_CPP_TYPE: Mapping[str, DenseArrayAttrSpec] = (
    types.MappingProxyType(
        {spec.attr_cpp_type: spec for spec in DENSE_ARRAY_ATTR_SPECS}
    )
)

DENSE_ARRAY_ATTR_BY_ELEMENT_CPP_TYPE: Mapping[str, DenseArrayAttrSpec] = (
    types.MappingProxyType(
        {spec.element_cpp_type: spec for spec in DENSE_ARRAY_ATTR_SPECS}
    )
)


def camel_to_snake(name: str) -> str:
  """Converts a CamelCase name to snake_case, preserving dialect prefix if present."""
  if '.' in name:
    prefix, rest = name.split('.', 1)
    return f'{prefix}.{camel_to_snake(rest)}'

  name = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
  return re.sub('([a-z0-9])([A-Z])', r'\1_\2', name).lower()


def get_dense_array_attr_spec(cpp_type: str) -> DenseArrayAttrSpec | None:
  """Returns metadata for a built-in `Dense*ArrayAttr` C++ storage type.

  Accepts both globally qualified (`::mlir::DenseI64ArrayAttr`) and unprefixed
  (`mlir::DenseI64ArrayAttr`) spellings.

  Args:
    cpp_type: An MLIR attribute C++ storage type name.

  Returns:
    The matching `DenseArrayAttrSpec`, or `None` if `cpp_type` is not one of
    MLIR's seven built-in `Dense*ArrayAttr` storage types.
  """
  return DENSE_ARRAY_ATTR_BY_CPP_TYPE.get(cpp_type.removeprefix('::'))


def get_resource_filename(path: str, *, include_main_repo: bool = False) -> str:
  """Returns the filesystem path for a workspace-relative runfile or resource.

  Args:
    path: Workspace-relative resource path.
    include_main_repo: When True, open-source runfiles lookup may also check the
      consumer's `_main` repository after Clover's own repository. Keep False
      for Clover-internal resources so consumer files cannot shadow them.
  """
  return _runfiles.get_resource_filename(path, include_main_repo=include_main_repo)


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


def register_main_key_flags(
    flag_names: Sequence[str], flag_values: Any
) -> None:
  """Registers `flag_names` as key flags for `__main__` (`sys.argv[0]`).

  `absl.app --help` only prints flags registered under `sys.argv[0]`. Thin CLI
  entrypoints that delegate flag definitions to a shared library module call
  this helper so `--help` shows the tool's flags instead of an empty list.

  Args:
    flag_names: Names of flags already defined on `flag_values`.
    flag_values: `absl.flags.FlagValues` registry owning the flags.
  """
  if not sys.argv or not sys.argv[0]:
    return
  main_module = sys.argv[0]
  for name in flag_names:
    if name in flag_values:
      flag_values.register_key_flag_for_module(main_module, flag_values[name])


def resolve_cli_output_path(path: str) -> str:
  """Resolves a CLI output path, honoring `bazel run`'s working directory.

  When invoked via `bazel run`, Bazel sets `BUILD_WORKING_DIRECTORY` to the
  caller's shell directory while running the binary inside its runfiles tree.
  Relative output paths are joined with `BUILD_WORKING_DIRECTORY` so outputs
  land where the user expects instead of inside runfiles.

  Args:
    path: Output path passed on the command line.

  Returns:
    The resolved output path (or `path` unchanged if empty, absolute, or
    `BUILD_WORKING_DIRECTORY` is unset).
  """
  if not path or os.path.isabs(path):
    return path
  working_dir = os.environ.get('BUILD_WORKING_DIRECTORY')
  if working_dir:
    return os.path.join(working_dir, path)
  return path


def resolve_cli_path(path: str) -> str:
  """Resolves a CLI input path, honoring `bazel run`'s working directory.

  When `BUILD_WORKING_DIRECTORY` is set (as under `bazel run`), checks there
  first for relative paths so bundled runfiles in the process cwd do not shadow
  the caller's input file; falls back to `path` directly.

  Args:
    path: Input filesystem path passed on the command line.

  Returns:
    The resolved existing file path, or `path` unchanged if not found.
  """
  if not path or os.path.isabs(path):
    return path
  working_dir = os.environ.get('BUILD_WORKING_DIRECTORY')
  if working_dir:
    candidate = os.path.join(working_dir, path)
    if os.path.isfile(candidate):
      return candidate
  if os.path.isfile(path):
    return path
  return path


def snake_to_camel(name: str) -> str:
  """Converts a snake_case name to CamelCase, preserving existing capitals."""
  return ''.join(x[0].upper() + x[1:] for x in name.split('_') if x)


def validate_include_header(header: str, label: str = 'header path') -> None:
  """Validates a C++ `#include "..."` header path against injection/traversal.

  Args:
    header: Header path to interpolate into `#include "..."` or
      `emitc.IncludeOp`.
    label: Human-readable argument or flag name for error messages.

  Raises:
    ValueError: If `header` is empty, contains quotes/backslashes/angle
      brackets/control characters, is absolute, or contains `..` segments.
  """
  if not header:
    raise ValueError(f'Empty {label}')
  if (
      any(ch in header for ch in ('"', '\\', '<', '>'))
      or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in header)
      or header.startswith('/')
      or '..' in header.split('/')
  ):
    raise ValueError(f'Invalid {label}: {header!r}')
