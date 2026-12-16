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

from collections.abc import Mapping
import dataclasses
import re
import types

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


def get_resource_filename(path: str) -> str:
  """Returns the filesystem path for a workspace-relative runfile or resource."""
  return _runfiles.get_resource_filename(path)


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
