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

"""Z3-specific types and type utilities."""

from collections.abc import Mapping
import dataclasses
import enum
import functools
from typing import Any

from clover import types as clover_types
import z3


class ConstantOperandKind(enum.Enum):
  """Kind of a synthesized `constant_int_N` or `constant_ints_N` input."""

  INT = enum.auto()
  INTS = enum.auto()


@dataclasses.dataclass(frozen=True)
class ConstantOperandSource:
  """Provenance of a synthesized `constant_int_N` or `constant_ints_N` input.

  Attributes:
    kind: `ConstantOperandKind.INT` for `clover.constant_int` (`optional<si64>`)
      or `ConstantOperandKind.INTS` for `clover.constant_ints`
      (`optional<list<si64>>`).
    member_name: Name of the operand member on the verified operation struct
      (e.g. `'filter'`) when the operand expression came from
      `clover.get_instance_member` on the verified op instance (directly or
      threaded through inlined helper-function arguments); `None` when the
      operand does not resolve to an op-instance member (e.g. standalone Z3
      expressions, non-struct verifier parameters, variadic list elements
      `self.inputs[i]`, or computed values).
  """

  kind: ConstantOperandKind
  member_name: str | None


@dataclasses.dataclass(frozen=True)
class Input:
  """An argument of the verifier function being sampled.

  Attributes:
    expr: The Z3 constant standing for the argument.
    clover_type: The argument's declared Clover type.
  """

  expr: Any
  clover_type: clover_types.Type


# Expresses signedness of integer types in Z3.
SignednessSort, signedness_vals = z3.EnumSort(
    'Signedness', ['Signed', 'Unsigned', 'Signless', 'AnySign']
)
signedness_map = {val.decl().name(): val for val in signedness_vals}

# Expresses [some of?] the plehora of floating point types in Z3.
FloatFormatSort, float_format_vals = z3.EnumSort(
    'FloatFormat',
    [
        'F16',
        'BF16',
        'F32',
        'F64',
        'F8_E4M3FNUZ',
        'F8_E4M3FN',
        'F8_E5M2',
        'F8_E5M2FNUZ',
        'F8_E4M3',
        'F8_E3M4',
        'F8_E8M0FNU',
        'F6_E2M3FN',
        'F6_E3M2FN',
        'F4_E2M1FN',
        'F8_E4M3B11FNUZ',
        'ANY',
    ],
)
float_format_map = {val.decl().name(): val for val in float_format_vals}

Z3_FORMAT_TO_CLOVER: Mapping[str, str] = {
    'ANY': 'f*',
    'BF16': 'bf16',
    'F16': 'f16',
    'F32': 'f32',
    'F4_E2M1FN': 'f4E2M1FN',
    'F64': 'f64',
    'F6_E2M3FN': 'f6E2M3FN',
    'F6_E3M2FN': 'f6E3M2FN',
    'F8_E3M4': 'f8E3M4',
    'F8_E4M3': 'f8E4M3',
    'F8_E4M3B11FNUZ': 'f8E4M3B11FNUZ',
    'F8_E4M3FN': 'f8E4M3FN',
    'F8_E4M3FNUZ': 'f8E4M3FNUZ',
    'F8_E5M2': 'f8E5M2',
    'F8_E5M2FNUZ': 'f8E5M2FNUZ',
    'F8_E8M0FNU': 'f8E8M0FNU',
}

# Solve-time inspectable container for the various types we support in Z3.
_type_meta_decl = z3.Datatype('TypeMeta')
_type_meta_decl.declare('Any')
_type_meta_decl.declare('Bool')
_type_meta_decl.declare('Complex', ('complex_element_type', _type_meta_decl))
_type_meta_decl.declare('Float', ('format', FloatFormatSort))
_type_meta_decl.declare(
    'Integer', ('width', z3.IntSort()), ('signed', SignednessSort)
)
_type_meta_decl.declare('List', ('element_type', _type_meta_decl))
# The official type for comparing type IDs for equality.
_type_meta_decl.declare('Nominal', ('nominal_id', z3.IntSort()))
_type_meta_decl.declare('NoneType')
_type_meta_decl.declare(
    'Quantized',
    ('storage_type', _type_meta_decl),
    ('expressed_type', _type_meta_decl),
)
_type_meta_decl.declare('String')
TypeMetaSort: Any = _type_meta_decl.create()


VALUE_CONSTRUCTOR_NAME = 'mk_value'
VALUE_SORT_NAME = '__clover_value'
VALUE_WRAPPER_CTOR_PREFIX = 'mk_value_'
VALUE_WRAPPER_PREFIX = '__clover_value_'


@functools.cache
def get_value_sort() -> Any:
  """Returns the lazy `__clover_value` sort for scalar `!clover.value<T>`.

  Shaped and `RuntimeType` values intentionally use separate per-`T` wrapper
  sorts (`__clover_value_tensor`, `__clover_value_shaped`,
  `__clover_value_runtime_type`) rather than
  embedding `Tensor`/`Shaped` with `Optional<Seq<Int>>` inside the recursive
  `TypeMetaSort`: see `docs/DESIGN.md` ("Why `TypeMetaSort` Stays
  Sequence-Free"). Created on demand rather than at import time so importing
  `z3_emitter.types` does not register an extra datatype in `z3.main_ctx()` for
  modules that do not use scalar `ValueType` sorts.
  """
  value_sort_decl = z3.Datatype(VALUE_SORT_NAME)
  value_sort_decl.declare(VALUE_CONSTRUCTOR_NAME, ('type', TypeMetaSort))
  return value_sort_decl.create()


def _split_top_level_comma(inner: str) -> tuple[str, str]:
  """Splits `inner` on its single top-level comma outside `<...>` brackets."""
  depth = 0
  for idx, ch in enumerate(inner):
    if ch == '<':
      depth += 1
    elif ch == '>':
      depth -= 1
    elif ch == ',' and depth == 0:
      return inner[:idx].strip(), inner[idx + 1 :].strip()
  raise ValueError(f'Expected two comma-separated type arguments in {inner!r}')


def clover_metatype_to_z3(
    clover_type: clover_types.Type,
    name_to_clover_type: Mapping[str, clover_types.Type],
    clover_to_z3_sort: Mapping[clover_types.Type, z3.SortRef],
) -> z3.ExprRef:
  """Converts a Clover Type to its TypeMetaSort representation."""

  match clover_type:
    case clover_types.BoolType():
      return TypeMetaSort.Bool
    case clover_types.ComplexType():
      elem_type = clover_type.element_type or clover_types.AnyType()
      elem_term = clover_metatype_to_z3(
          elem_type, name_to_clover_type, clover_to_z3_sort
      )
      return TypeMetaSort.Complex(elem_term)
    case clover_types.IntegerType():
      width = clover_type.width if clover_type.width is not None else -1
      if clover_type.is_signless:
        signedness = 'Signless'
      elif clover_type.signed:
        signedness = 'Signed'
      else:
        signedness = 'Unsigned'
      return TypeMetaSort.Integer(width, signedness_map[signedness])
    case clover_types.FloatType():
      fmt_name = 'ANY'
      if clover_type.fmt is not None:
        fmt_name = clover_type.fmt.name
      return TypeMetaSort.Float(float_format_map[fmt_name])
    case clover_types.QuantizedType():
      storage_type = clover_type.storage_type or clover_types.AnyType()
      expressed_type = clover_type.expressed_type or clover_types.AnyType()
      storage_term = clover_metatype_to_z3(
          storage_type, name_to_clover_type, clover_to_z3_sort
      )
      expressed_term = clover_metatype_to_z3(
          expressed_type, name_to_clover_type, clover_to_z3_sort
      )
      return TypeMetaSort.Quantized(storage_term, expressed_term)
    case clover_types.StringType():
      return TypeMetaSort.String
    case clover_types.ListType():
      elem_term = clover_metatype_to_z3(
          clover_type.element_type, name_to_clover_type, clover_to_z3_sort
      )
      return TypeMetaSort.List(elem_term)
    case clover_types.StructType() | clover_types.EnumType():
      sort = clover_to_z3_sort.get(clover_type)
      if sort is None:
        raise ValueError(
            f'Nominal type "{clover_type.name()}" not found in sort cache.'
        )
      type_id = getattr(sort, 'type_id', -1)
      return TypeMetaSort.Nominal(type_id)
    case clover_types.TypeRef():
      resolved = name_to_clover_type.get(clover_type.name_val)
      if resolved is None:
        raise ValueError(f'Referenced type "{clover_type.name_val}" not found.')
      return clover_metatype_to_z3(
          resolved, name_to_clover_type, clover_to_z3_sort
      )
    case clover_types.AnyType():
      return TypeMetaSort.Any
    case clover_types.NoneType():
      return TypeMetaSort.NoneType
    case _:
      raise ValueError(f'Unsupported type for meta term: {clover_type}')


def type_meta_str_to_z3(
    type_meta_sort: Any,
    type_str: str,
    name_to_clover_type: Mapping[str, clover_types.Type] | None = None,
    clover_to_z3_sort: Mapping[clover_types.Type, z3.SortRef] | None = None,
    *,
    _in_compound: bool = False,
) -> z3.ExprRef:
  """Converts a formatted Clover type-meta string to a `TypeMetaSort` term.

  Inverse of `TypeMeta` formatting in `z3_emitter/utils.py:deconstruct_val`.

  Args:
    type_meta_sort: The Z3 `TypeMeta` datatype sort (`TypeMetaSort`).
    type_str: Formatted Clover type-meta string (for example, `'f32'`, `'i8'`,
      `'complex<f32>'`, `'quantized<i8, f32>'`, or `'unknown_nominal_1'`).
    name_to_clover_type: Optional mapping of declared nominal type names to
      Clover `Type`s.
    clover_to_z3_sort: Optional mapping of Clover `Type`s to registered Z3 sorts
      carrying nominal `type_id`s.
    _in_compound: Internal flag preserving signless `i1` inside `complex<...>`
      and `quantized<...>` rather than collapsing it to `Bool`.

  Returns:
    The corresponding Z3 `TypeMetaSort` expression.
  """
  if _in_compound and type_str == 'i1':
    return type_meta_sort.Integer(1, signedness_map['Signless'])
  match type_str:
    case '*' | 'any':
      return type_meta_sort.Any
    case 'NoneType':
      return type_meta_sort.NoneType
    case 'bool':
      return type_meta_sort.Bool
    case 'quantized':
      return type_meta_sort.Quantized(type_meta_sort.Any, type_meta_sort.Any)
    case 'str':
      return type_meta_sort.String
  if type_str.startswith('unknown_nominal_'):
    return type_meta_sort.Nominal(int(type_str[16:]))
  if type_str.startswith('complex<') and type_str.endswith('>'):
    elem = type_meta_str_to_z3(
        type_meta_sort,
        type_str[8:-1].strip(),
        name_to_clover_type,
        clover_to_z3_sort,
        _in_compound=True,
    )
    return type_meta_sort.Complex(elem)
  if type_str.startswith('list<') and type_str.endswith('>'):
    elem = type_meta_str_to_z3(
        type_meta_sort,
        type_str[5:-1].strip(),
        name_to_clover_type,
        clover_to_z3_sort,
    )
    return type_meta_sort.List(elem)
  if type_str.startswith('quantized<') and type_str.endswith('>'):
    s_str, e_str = _split_top_level_comma(type_str[10:-1])
    s_term = type_meta_str_to_z3(
        type_meta_sort,
        s_str,
        name_to_clover_type,
        clover_to_z3_sort,
        _in_compound=True,
    )
    e_term = type_meta_str_to_z3(
        type_meta_sort,
        e_str,
        name_to_clover_type,
        clover_to_z3_sort,
        _in_compound=True,
    )
    return type_meta_sort.Quantized(s_term, e_term)
  types_by_name = name_to_clover_type or {}
  sorts_by_type = clover_to_z3_sort or {}
  c_type = types_by_name.get(type_str) or clover_types.parse_clover_type(
      type_str
  )
  return clover_metatype_to_z3(c_type, types_by_name, sorts_by_type)
