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

"""Common base definitions of types used across Clover tools."""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeGuard, cast, overload, override

from clover import floating_point as fp
from mlir import ir

FloatFormat = fp.FloatFormat


class ModulePath:
  """Represents the path to a module, either on disk or as an import chain."""

  def __init__(self, names: list[str]):
    """Initializes the module path.

    Args:
      names: The names in the path, e.g., ['foo', 'bar', 'baz'] for
        `foo.bar.baz`. Don't include any separators!
    """
    self.names = names

  def to_import_chain(self) -> str:
    return '.'.join(self.names)

  def to_file_path(self) -> str:
    return '/'.join(self.names)

  def __str__(self) -> str:
    return self.to_import_chain()

  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, ModulePath):
      return NotImplemented
    return self.names == other.names

  def __hash__(self) -> int:
    return hash(self.to_import_chain())


class Type(abc.ABC):
  """Base class for all Clover types."""

  @abc.abstractmethod
  def name(self) -> str:
    """Returns the display name of the type (e.g.

    'int<64>', 'optional<bool>').
    """

  @abc.abstractmethod
  def mnemonic(self) -> str:
    """Returns the compiler mnemonic of the type (e.g.

    'si64', 'bool', 'str').
    """

  @classmethod
  @abc.abstractmethod
  def matches(cls, type_str: str) -> bool:
    pass

  @classmethod
  @abc.abstractmethod
  def parse(cls, type_str: str) -> Type:
    pass

  @abc.abstractmethod
  def __eq__(self, other: Any) -> bool:
    pass

  @abc.abstractmethod
  def __hash__(self) -> int:
    pass

  @abc.abstractmethod
  def to_mlir_type(self) -> ir.Type:
    """Lowers this type to an MLIR Type."""

  @abc.abstractmethod
  def describes(self, other: Type) -> bool:
    """Returns True if this type describes (can contain) the other type."""

  def can_compare_with(self, other: Type) -> bool:
    """Returns True if this type can be compared with the other type."""
    return self == other

  def is_unresolved(self) -> bool:
    """Returns True if this type is or contains an unresolved sentinel type."""
    return False

  def concretize(self) -> Type:
    """Returns a concrete version of this type (resolving wildcards)."""
    return self

  def __str__(self) -> str:
    return self.mnemonic()


_REGISTERED_TYPES: dict[str, type[Type]] = {}


def register_type(type_str: str) -> Callable[[type[Type]], type[Type]]:
  """Decorator to register a Clover type with the parser driver (below)."""

  def decorator(cls: type[Type]) -> type[Type]:
    _REGISTERED_TYPES[type_str] = cls
    return cls

  return decorator


def _split_comma_separated(s: str) -> list[str]:
  """Splits a comma-separated string, ignoring commas inside nested brackets."""
  s = s.strip()
  if not s:
    return []
  parts = []
  current = []
  depth_angle = 0
  depth_paren = 0
  for char in s:
    if char == '<':
      depth_angle += 1
    elif char == '>':
      depth_angle -= 1
    elif char == '(':
      depth_paren += 1
    elif char == ')':
      depth_paren -= 1

    if char == ',' and depth_angle == 0 and depth_paren == 0:
      parts.append(''.join(current).strip())
      current = []
    else:
      current.append(char)
  parts.append(''.join(current).strip())
  return parts


@register_type('bool')
class BoolType(Type):
  """Represents the boolean type."""

  def __init__(self):
    pass

  @override
  def name(self) -> str:
    return 'bool'

  @override
  def mnemonic(self) -> str:
    return 'bool'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str == 'i1' or type_str == 'bool'

  @override
  @classmethod
  def parse(cls, type_str: str) -> BoolType:
    return BoolType()

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, BoolType):
      return NotImplemented
    return True

  @override
  def __hash__(self) -> int:
    return hash(BoolType)

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.IntegerType.get_signless(1)

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, BoolType)


@register_type('complex')
class ComplexType(Type):
  """Represents a complex number type (e.g., `complex`, `complex<f32>`, `ComplexF32`)."""

  def __init__(self, element_type: FloatType | IntegerType | None = None):
    self.element_type = element_type

  @classmethod
  def _parse_inner(cls, inner_str: str) -> FloatType | IntegerType | None:
    if inner_str == '*':
      return None
    normalized = inner_str.lower()
    if FloatType.matches(normalized):
      return FloatType.parse(normalized)
    if IntegerType.matches(normalized):
      return IntegerType.parse(normalized)
    raise ValueError(f'Unsupported complex element type: {inner_str}')

  @classmethod
  def _extract_inner_str(cls, type_str: str) -> str | None:
    if type_str.startswith('complex<') and type_str.endswith('>'):
      return type_str[len('complex<') : -1].strip()
    if type_str.startswith('Complex') and len(type_str) > len('Complex'):
      return type_str[len('Complex') :]
    return None

  @override
  def name(self) -> str:
    if self.element_type is None:
      return 'complex'
    return f'complex<{self.element_type.name()}>'

  @override
  def mnemonic(self) -> str:
    if self.element_type is None:
      return 'complex'
    return f'complex<{self.element_type.mnemonic()}>'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    if type_str in ('complex', 'Complex'):
      return True
    inner_str = cls._extract_inner_str(type_str)
    if inner_str is None:
      return False
    try:
      cls._parse_inner(inner_str)
      return True
    except ValueError:
      return False

  @override
  @classmethod
  def parse(cls, type_str: str) -> ComplexType:
    if type_str in ('complex', 'Complex'):
      return ComplexType()
    inner_str = cls._extract_inner_str(type_str)
    if inner_str is None:
      raise ValueError(f'Invalid complex type string: {type_str}')
    return ComplexType(cls._parse_inner(inner_str))

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, ComplexType):
      return NotImplemented
    return self.element_type == other.element_type

  @override
  def __hash__(self) -> int:
    return hash((ComplexType, self.element_type))

  @override
  def to_mlir_type(self) -> ir.Type:
    concretized = self.concretize()
    assert concretized.element_type is not None
    return ir.ComplexType.get(concretized.element_type.to_mlir_type())

  @override
  def describes(self, other: Type) -> bool:
    if not isinstance(other, ComplexType):
      return False
    if self.element_type is None:
      return True
    return other.element_type is not None and describes_exact_int(
        self.element_type, other.element_type
    )

  @override
  def concretize(self) -> ComplexType:
    if self.element_type is None:
      return ComplexType(FloatType(fp.FloatFormat.F32))
    return ComplexType(self.element_type.concretize())


@register_type('enum')
class EnumType(Type):
  """Represents an enum type."""

  def __init__(self, name: str, values: list[str]):
    self._name = name
    self.values = values

  @override
  def name(self) -> str:
    return f'!clover.enum<{self._name}, {", ".join(self.values)}>'

  @override
  def mnemonic(self) -> str:
    return self._name

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str.startswith('!clover.enum<') and type_str.endswith('>')

  @override
  @classmethod
  def parse(cls, type_str: str) -> EnumType:
    inner = type_str[len('!clover.enum<') : -1].strip()
    parts = _split_comma_separated(inner)
    if not parts:
      raise ValueError(f'Invalid enum type string: {type_str}')
    name = parts[0].strip()
    values = [v.strip() for v in parts[1:]]
    return EnumType(name, values)

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, EnumType):
      return NotImplemented
    return self._name == other._name and self.values == other.values

  @override
  def __hash__(self) -> int:
    return hash((EnumType, self._name, tuple(self.values)))

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse(f'!clover.typeref<{self._name}>')

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, EnumType) and self.mnemonic() == other.mnemonic()


@register_type('func')
class FunctionType(Type):
  """Represents a function type (with inputs and optional outputs)."""

  def __init__(
      self,
      inputs: Sequence[Type],
      outputs: Sequence[Type] | None = None,
      output: Type | None = None,
      captured_params: Mapping[str, Type] | None = None,
      narrowed_params: Mapping[int, Type] | None = None,
  ):
    self.inputs = inputs
    self.captured_params = dict(captured_params or {})
    self.narrowed_params = dict(narrowed_params or {})
    if outputs is not None:
      self.outputs = outputs
    elif output is not None:
      self.outputs = [output]
    else:
      self.outputs = []

  def output(self) -> Type:
    return self.outputs[0] if self.outputs else NoneType()

  @override
  def name(self) -> str:
    inputs_str = ', '.join(t.name() for t in self.inputs)
    if not self.outputs:
      outputs_str = 'void'
    elif len(self.outputs) == 1:
      outputs_str = self.outputs[0].name()
    else:
      outputs_str = f"({', '.join(t.name() for t in self.outputs)})"
    return f'func<({inputs_str}) -> {outputs_str}>'

  @override
  def mnemonic(self) -> str:
    inputs_str = ', '.join(t.mnemonic() for t in self.inputs)
    return f'function<{inputs_str} -> {self.output().mnemonic()}>'

  @classmethod
  def _find_matching_paren(cls, s: str) -> int:
    """Finds the index of the matching closing parenthesis."""
    if not s.startswith('('):
      return -1
    depth = 0
    for i, char in enumerate(s):
      if char == '(':
        depth += 1
      elif char == ')':
        depth -= 1
        if depth == 0:
          return i
    return -1

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    type_str = type_str.strip()
    if not type_str.startswith('('):
      return False
    idx = cls._find_matching_paren(type_str)
    if idx == -1:
      return False
    rest = type_str[idx + 1 :].strip()
    return rest.startswith('->')

  @override
  @classmethod
  def parse(cls, type_str: str) -> FunctionType:
    type_str = type_str.strip()
    idx = cls._find_matching_paren(type_str)
    if idx == -1:
      raise ValueError(f'Invalid function type format: {type_str}')
    inputs_str = type_str[1:idx].strip()
    rest = type_str[idx + 1 :].strip()
    outputs_str = rest[2:].strip()

    input_strs = _split_comma_separated(inputs_str)
    inputs = [parse_clover_type(s) for s in input_strs]

    if outputs_str.startswith('(') and outputs_str.endswith(')'):
      output_strs = _split_comma_separated(outputs_str[1:-1].strip())
    else:
      output_strs = [outputs_str] if outputs_str else []

    outputs = [parse_clover_type(s) for s in output_strs]
    return FunctionType(inputs, outputs)

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, FunctionType):
      return NotImplemented
    return (
        self.inputs == other.inputs
        and self.outputs == other.outputs
        and self.captured_params == other.captured_params
    )

  @override
  def __hash__(self) -> int:
    return hash((
        FunctionType,
        tuple(self.inputs),
        tuple(self.outputs),
        tuple(self.captured_params.items()),
    ))

  @override
  def to_mlir_type(self) -> ir.Type:
    results = [
        t.to_mlir_type() for t in self.outputs if not isinstance(t, NoneType)
    ]
    all_inputs = list(self.captured_params.values()) + list(self.inputs)
    return ir.FunctionType.get(
        inputs=[t.to_mlir_type() for t in all_inputs],
        results=results,
    )

  @override
  def describes(self, other: Type) -> bool:
    if not isinstance(other, FunctionType):
      return False
    if len(self.inputs) != len(other.inputs):
      return False
    for func_input, other_input in zip(self.inputs, other.inputs):
      if not func_input.describes(other_input):
        return False
    return self.output().describes(other.output())

  @override
  def concretize(self) -> FunctionType:
    return FunctionType(
        inputs=[t.concretize() for t in self.inputs],
        outputs=[t.concretize() for t in self.outputs],
        captured_params={
            k: v.concretize() for k, v in self.captured_params.items()
        },
        narrowed_params={
            k: v.concretize() for k, v in self.narrowed_params.items()
        },
    )


@register_type('float')
class FloatType(Type):
  """Represents floating point types.

  The generic wildcard form `float<*>` (where `fmt` is None) represents any
  floating-point type. It is typically used in unresolved function signatures,
  templates, or as a placeholder during type inference before concrete formats
  are resolved.
  """

  def __init__(self, fmt: fp.FloatFormat | None = fp.FloatFormat.F32):
    self.fmt = fmt

  @override
  def name(self) -> str:
    if self.fmt is None:
      return 'float<*>'
    props = fp.FLOAT_FORMAT_PROPERTIES.get(self.fmt)
    return props.mnemonic if props else self.fmt.value

  @override
  def mnemonic(self) -> str:
    return self.name()

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str == 'f*' or fp.string_to_float_format(type_str) is not None

  @override
  @classmethod
  def parse(cls, type_str: str) -> FloatType:
    if type_str == 'f*':
      return FloatType(None)
    fmt = fp.string_to_float_format(type_str.lower())
    if fmt is None:
      raise ValueError(f'Unsupported float format: {type_str}')
    return FloatType(fmt)

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, FloatType):
      return NotImplemented
    return self.fmt == other.fmt

  @override
  def __hash__(self) -> int:
    return hash((FloatType, self.fmt))

  @override
  def to_mlir_type(self) -> ir.Type:
    if self.fmt is None:
      return self.concretize().to_mlir_type()
    props = fp.FLOAT_FORMAT_PROPERTIES.get(self.fmt)
    if props is None:
      return ir.Type.parse(self.fmt.value)
    if props.mlir_getter is not None:
      try:
        return props.mlir_getter()
      except AttributeError:
        pass
    return ir.Type.parse(props.mnemonic)

  @override
  def describes(self, other: Type) -> bool:
    if not isinstance(other, FloatType):
      return False
    if self.fmt is None:
      return True
    return self.fmt == other.fmt

  @override
  def can_compare_with(self, other: Type) -> bool:
    if not isinstance(other, FloatType):
      return False
    if self.fmt is not None and other.fmt is not None and self.fmt != other.fmt:
      return False
    return True

  @override
  def concretize(self) -> FloatType:
    if self.fmt is None:
      return FloatType(fp.FloatFormat.F32)
    return self


# Default concrete float type (`f64`) for untyped Python floating-point
# literals and compile-time loop targets.
DEFAULT_FLOAT_TYPE = FloatType(fp.FloatFormat.F64)


@register_type('int')
class IntegerType(Type):
  """Represents integer types of various bit widths.

  The generic wildcard form `int<*>` (where `width` is None) represents any
  integer type. It is typically used in unresolved function signatures,
  templates, or as a placeholder during type inference before concrete bit
  widths
  are resolved.
  """

  def __init__(self, width: int | None = None, signed: bool | None = None):
    self.width = width
    self.signed = signed

  @property
  def is_signless(self) -> bool:
    """Returns True if this integer type is explicitly signless (`iN`)."""
    return self.signed is None

  @property
  def is_unsigned(self) -> bool:
    """Returns True if this integer type is explicitly unsigned (`uiN`)."""
    return self.signed is not None and not self.signed

  @override
  def name(self) -> str:
    width_str = '*' if self.width is None else str(self.width)
    return f'int<{width_str}>'

  @override
  def mnemonic(self) -> str:
    if self.signed:
      prefix = 'si'
    elif self.is_signless:
      prefix = 'i'
    else:
      prefix = 'ui'
    width_str = '*' if self.width is None else str(self.width)
    return f'{prefix}{width_str}'

  @classmethod
  def _is_valid_width_str(cls, width_str: str) -> bool:
    return width_str == '*' or (width_str.isdecimal() and int(width_str) > 0)

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    if type_str.startswith(('si', 'ui')):
      return cls._is_valid_width_str(type_str[2:])
    if type_str.startswith('i'):
      return cls._is_valid_width_str(type_str[1:])
    return False

  @override
  @classmethod
  def parse(cls, type_str: str) -> IntegerType:
    if not cls.matches(type_str):
      raise ValueError(f'Invalid integer type format: {type_str}')
    if type_str.startswith('si'):
      width_str = type_str[2:]
      signed = True
    elif type_str.startswith('ui'):
      width_str = type_str[2:]
      signed = False
    else:
      width_str = type_str[1:]
      signed = None
    width = None if width_str == '*' else int(width_str)
    return IntegerType(width, signed=signed)

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, IntegerType):
      return NotImplemented
    return self.width == other.width and self.signed == other.signed

  @override
  def __hash__(self) -> int:
    return hash((IntegerType, self.width, self.signed))

  @override
  def to_mlir_type(self) -> ir.Type:
    if self.width is None:
      return self.concretize().to_mlir_type()
    if self.signed:
      return ir.IntegerType.get_signed(self.width)
    elif self.is_signless:
      return ir.IntegerType.get_signless(self.width)
    else:
      return ir.IntegerType.get_unsigned(self.width)

  def check_range(self, val: int) -> bool:
    """Returns True if val fits within the range of this integer type."""
    if self.width is None:
      return True
    if self.is_signless:
      # Signless integer: allow both signed range and unsigned range
      min_val = -(1 << (self.width - 1))
      max_val = (1 << self.width) - 1
    elif self.signed:
      min_val = -(1 << (self.width - 1))
      max_val = (1 << (self.width - 1)) - 1
    else:
      min_val = 0
      max_val = (1 << self.width) - 1
    return min_val <= val <= max_val

  @override
  def describes(self, other: Type) -> bool:
    if not isinstance(other, IntegerType):
      return False
    if self.width is not None and self.width != other.width:
      return False
    if self.signed is not None and self.signed != other.signed:
      return False
    return True

  @override
  def can_compare_with(self, other: Type) -> bool:
    if not isinstance(other, IntegerType):
      return False
    if (
        self.width is not None
        and other.width is not None
        and self.width != other.width
    ):
      return False
    if (
        self.signed is not None
        and other.signed is not None
        and self.signed != other.signed
    ):
      return False
    return True

  @override
  def concretize(self) -> IntegerType:
    if self.width is None:
      return IntegerType(
          width=DEFAULT_INT_WIDTH,
          signed=DEFAULT_INT_TYPE.signed
          if self.signed is None
          else self.signed,
      )
    return self


# Default concrete integer type (`si64`) used when concretizing generic `int`
# annotations (`int<*>`) and reconciling mixed-width integer operands.
DEFAULT_INT_WIDTH = 64
DEFAULT_INT_TYPE = IntegerType(width=DEFAULT_INT_WIDTH, signed=True)


def describes_exact_int(expected: Type, actual: Type) -> bool:
  """Checks `expected.describes(actual)` without treating `iN` as `siN`/`uiN`.

  `IntegerType` overloads `signed=None` to mean both signless `iN` (when
  `width` is set) and wildcard signedness (in `describes()`). Concrete
  `IntegerType` parameters inside `ComplexType`, `TypeMetaType`, and `ValueType`
  must match signedness strictly so `i32` does not accept `si32` or `ui32`.

  Args:
    expected: The expected element or inner type.
    actual: The candidate element or inner type.

  Returns:
    Whether `expected` describes `actual` with strict signedness for concrete
    integers.
  """
  if isinstance(expected, IntegerType) and expected.width is not None:
    return expected == actual
  return expected.describes(actual)


def _describes_container_elem(expected: Type, actual: Type) -> bool:
  """Checks container element compatibility without representation drift.

  Container types (`list[T]`, `optional[T]`) are invariant in MLIR element
  representation because Clover IR has no elementwise container cast operations.
  Beyond invariant `StructType` identity, `ValueType` elements reject matching
  `AnyType` against non-`AnyType` and wildcard scalar/complex inner types
  (erased to `ANY`) against concrete inner types.

  Args:
    expected: The expected container element type.
    actual: The actual container element type.

  Returns:
    Whether `expected` describes `actual` with invariant element matching.
  """
  if isinstance(expected, ValueType) and isinstance(actual, ValueType):
    eff_expected = expected.inner_type
    eff_actual = actual.inner_type
    if isinstance(eff_expected, AnyType) and not isinstance(
        eff_actual, AnyType
    ):
      return False
    if _is_wildcard_value_inner(eff_expected) and not _is_wildcard_value_inner(
        eff_actual
    ):
      return False
  else:
    eff_expected = expected
    eff_actual = actual
  if (
      isinstance(eff_expected, StructType)
      and isinstance(eff_actual, StructType)
      and eff_expected.mnemonic() != eff_actual.mnemonic()
  ):
    return False
  return expected.describes(actual)


def contains_value_type(clover_type: Type) -> bool:
  """Returns whether `clover_type` is or directly wraps a `ValueType`.

  Recurses through `ListType` and `OptionalType` only; `StructType` members are
  not inspected.

  Args:
    clover_type: The Clover type to inspect.

  Returns:
    True if `clover_type` is a `ValueType` or a list/optional containing one.
  """
  if isinstance(clover_type, ValueType):
    return True
  if isinstance(clover_type, ListType):
    return contains_value_type(clover_type.element_type)
  if isinstance(clover_type, OptionalType):
    return contains_value_type(clover_type.inner_type)
  return False


def is_shaped_struct(clover_type: Type) -> TypeGuard[StructType]:
  """Returns whether `clover_type` is `shaped`, `tensor`, or a subtype.

  Also recognizes standalone `StructType('tensor')` (without `parent=shaped`)
  so isolated unit-test fixtures need not construct the full built-in hierarchy.

  Args:
    clover_type: The Clover type to inspect.
  """
  return isinstance(clover_type, StructType) and any(
      clover_type.has_ancestor(name) for name in ('shaped', 'tensor')
  )


@register_type('list')
class ListType(Type):
  """Represents a list type with a specific element type."""

  def __init__(self, element_type: Type):
    self.element_type = element_type

  @override
  def name(self) -> str:
    return f'list<{self.element_type.name()}>'

  @override
  def mnemonic(self) -> str:
    return f'list<{self.element_type.mnemonic()}>'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str.startswith('!clover.list<') and type_str.endswith('>')

  @override
  @classmethod
  def parse(cls, type_str: str) -> ListType:
    inner_type_str = type_str[len('!clover.list<') : -1].strip()
    return ListType(parse_clover_type(inner_type_str))

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, ListType):
      return NotImplemented
    return self.element_type == other.element_type

  @override
  def __hash__(self) -> int:
    return hash((ListType, self.element_type))

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse(f'!clover.list<{self.element_type.to_mlir_type()}>')

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, ListType) and _describes_container_elem(
        self.element_type, other.element_type
    )

  @override
  def is_unresolved(self) -> bool:
    return self.element_type.is_unresolved()

  @override
  def can_compare_with(self, other: Type) -> bool:
    return isinstance(other, ListType) and self.element_type.can_compare_with(
        other.element_type
    )

  @override
  def concretize(self) -> ListType:
    return ListType(self.element_type.concretize())


@register_type('none')
class NoneType(Type):
  """Represents the None type."""

  def __init__(self):
    pass

  @override
  def name(self) -> str:
    return 'none'

  @override
  def mnemonic(self) -> str:
    return 'none'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str == '!clover.none' or type_str == 'none'

  @override
  @classmethod
  def parse(cls, type_str: str) -> NoneType:
    return NoneType()

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, NoneType):
      return NotImplemented
    return True

  @override
  def __hash__(self) -> int:
    return hash(NoneType)

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse('!clover.none')

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, NoneType)


@register_type('quantized')
class QuantizedType(Type):
  """Represents an MLIR quantized type (`mlir::quant::QuantizedType`).

  When `storage_type` and `expressed_type` are `None`, represents the wildcard
  category matching any quantized type (`quantized`).
  """

  def __init__(
      self,
      storage_type: IntegerType | None = None,
      expressed_type: FloatType | None = None,
  ):
    self.storage_type = storage_type
    self.expressed_type = expressed_type

  @override
  def name(self) -> str:
    if self.storage_type is None and self.expressed_type is None:
      return 'quantized'
    storage_str = '*' if self.storage_type is None else self.storage_type.name()
    expressed_str = (
        '*' if self.expressed_type is None else self.expressed_type.name()
    )
    return f'quantized<{storage_str}, {expressed_str}>'

  @override
  def mnemonic(self) -> str:
    if self.storage_type is None and self.expressed_type is None:
      return 'quantized'
    storage_str = (
        '*' if self.storage_type is None else self.storage_type.mnemonic()
    )
    expressed_str = (
        '*' if self.expressed_type is None else self.expressed_type.mnemonic()
    )
    return f'quantized<{storage_str}, {expressed_str}>'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    if type_str in ('quantized', '!clover.imported_mlir_type'):
      return True
    if type_str.startswith('quantized<') and type_str.endswith('>'):
      try:
        cls.parse(type_str)
        return True
      except ValueError:
        return False
    return False

  @override
  @classmethod
  def parse(cls, type_str: str) -> QuantizedType:
    if type_str in ('quantized', '!clover.imported_mlir_type'):
      return QuantizedType()
    if not (type_str.startswith('quantized<') and type_str.endswith('>')):
      raise ValueError(f'Invalid quantized type string: {type_str}')
    inner = type_str[len('quantized<') : -1].strip()
    parts = _split_comma_separated(inner)
    if len(parts) != 2:
      raise ValueError(
          'Expected 2 type arguments for quantized<storage, expressed>:'
          f' {type_str}'
      )
    storage = None if parts[0] == '*' else IntegerType.parse(parts[0])
    expressed = None if parts[1] == '*' else FloatType.parse(parts[1])
    return QuantizedType(storage_type=storage, expressed_type=expressed)

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, QuantizedType):
      return NotImplemented
    return (
        self.storage_type == other.storage_type
        and self.expressed_type == other.expressed_type
    )

  @override
  def __hash__(self) -> int:
    return hash((QuantizedType, self.storage_type, self.expressed_type))

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse('!clover.imported_mlir_type')

  @override
  def describes(self, other: Type) -> bool:
    if not isinstance(other, QuantizedType):
      return False
    if self.storage_type is not None:
      if other.storage_type is None or not self.storage_type.describes(
          other.storage_type
      ):
        return False
    if self.expressed_type is not None:
      if other.expressed_type is None or not self.expressed_type.describes(
          other.expressed_type
      ):
        return False
    return True

  @override
  def concretize(self) -> QuantizedType:
    return QuantizedType(
        storage_type=(
            IntegerType(8, signed=True)
            if self.storage_type is None
            else self.storage_type.concretize()
        ),
        expressed_type=(
            FloatType(fp.FloatFormat.F32)
            if self.expressed_type is None
            else self.expressed_type.concretize()
        ),
    )


@register_type('optional')
class OptionalType(Type):
  """Represents an optional/nullable type."""

  def __init__(
      self, inner_type: Type | None = None, element_type: Type | None = None
  ):
    inner_val = inner_type or element_type
    if inner_val is None:
      raise ValueError('Must provide either inner_type or element_type')
    self.inner_type: Type = inner_val

  def element_type(self) -> Type:
    return self.inner_type

  @override
  def name(self) -> str:
    return f'optional<{self.inner_type.name()}>'

  @override
  def mnemonic(self) -> str:
    return f'optional<{self.inner_type.mnemonic()}>'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str.startswith('!clover.optional<') and type_str.endswith('>')

  @override
  @classmethod
  def parse(cls, type_str: str) -> OptionalType:
    inner_type_str = type_str[len('!clover.optional<') : -1].strip()
    return OptionalType(parse_clover_type(inner_type_str))

  def __str__(self) -> str:
    return self.name()

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, OptionalType):
      return NotImplemented
    return self.inner_type == other.inner_type

  @override
  def __hash__(self) -> int:
    return hash((OptionalType, self.inner_type))

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse(f'!clover.optional<{self.inner_type.to_mlir_type()}>')

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, OptionalType) and _describes_container_elem(
        self.inner_type, other.inner_type
    )

  @override
  def can_compare_with(self, other: Type) -> bool:
    return isinstance(other, OptionalType) and self.inner_type.can_compare_with(
        other.inner_type
    )

  @override
  def is_unresolved(self) -> bool:
    return self.inner_type.is_unresolved()

  @override
  def concretize(self) -> OptionalType:
    return OptionalType(self.inner_type.concretize())


@register_type('runtime_type')
class RuntimeType(Type):
  """Represents a runtime inspectable type."""

  def __init__(self):
    pass

  @override
  def name(self) -> str:
    return 'runtime_type'

  @override
  def mnemonic(self) -> str:
    return 'runtime_type'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str == '!clover.runtime_type'

  @override
  @classmethod
  def parse(cls, type_str: str) -> RuntimeType:
    return RuntimeType()

  def __str__(self) -> str:
    return self.name()

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, RuntimeType):
      return NotImplemented
    return True

  @override
  def __hash__(self) -> int:
    return hash(RuntimeType)

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse('!clover.runtime_type')

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, RuntimeType)

  def get_member_type(self, name: str) -> Type:
    raise ValueError(
        f'Cannot access member {name} on unspecialized runtime type.'
    )


@register_type('string')
class StringType(Type):
  """Represents the string type."""

  def __init__(self, values: Sequence[str] | None = None):
    self.values: tuple[str, ...] = tuple(values) if values else ()

  @override
  def name(self) -> str:
    return (
        f"string<{', '.join(repr(v) for v in self.values)}>"
        if self.values
        else 'string'
    )

  @override
  def mnemonic(self) -> str:
    return 'str'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str == '!clover.string'

  @override
  @classmethod
  def parse(cls, type_str: str) -> StringType:
    return StringType()

  @override
  def __eq__(self, other: object) -> bool:
    return isinstance(other, StringType) and self.values == other.values

  @override
  def __hash__(self) -> int:
    return hash((StringType, self.values))

  @override
  def can_compare_with(self, other: Type) -> bool:
    return isinstance(other, StringType)

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse('!clover.string')

  @override
  def describes(self, other: Type) -> bool:
    if not isinstance(other, StringType):
      return False
    if not self.values:
      return True
    return bool(other.values) and set(other.values).issubset(self.values)


@register_type('struct')
class StructType(Type):
  """Represents a struct type, optionally inheriting from a parent struct."""

  def __init__(
      self,
      name: str,
      members: Mapping[str, Type] | None = None,
      member_constraints: Mapping[str, str] | None = None,
      member_constraint_summaries: Mapping[str, str] | None = None,
      parent: StructType | None = None,
  ):
    self._name = name
    self.members = dict(members or {})
    self.member_constraints = dict(member_constraints or {})
    self.member_constraint_summaries = dict(member_constraint_summaries or {})
    self.parent = parent

  def ancestors(self) -> tuple[StructType, ...]:
    """Returns `(self, parent, ...)` from most specific to root."""
    chain: list[StructType] = []
    seen: set[str] = set()
    cur: StructType | None = self
    while cur is not None:
      mnemonic = cur.mnemonic()
      if mnemonic and mnemonic in seen:
        break
      if mnemonic:
        seen.add(mnemonic)
      chain.append(cur)
      cur = cur.parent
    return tuple(chain)

  def has_ancestor(self, name: str) -> bool:
    """Returns whether this struct or any ancestor has mnemonic `name`."""
    return any(ancestor.mnemonic() == name for ancestor in self.ancestors())

  def transitive_members(self) -> dict[str, Type]:
    """Returns all members, inheriting from ancestors with child overrides."""
    merged: dict[str, Type] = {}
    for ancestor in reversed(self.ancestors()):
      merged.update(ancestor.members)
    return merged

  @override
  def name(self) -> str:
    merged_members = self.transitive_members()
    if not merged_members:
      return f'struct<{self._name}>'
    members_str = ', '.join(
        f'{k}: {v.name()}' for k, v in merged_members.items()
    )
    return f'struct<{self._name}, {members_str}>'

  @override
  def mnemonic(self) -> str:
    return self._name

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str.startswith('!clover.struct<') and type_str.endswith('>')

  @override
  @classmethod
  def parse(cls, type_str: str) -> StructType:
    inner = type_str[len('!clover.struct<') : -1].strip()
    parts = _split_comma_separated(inner)
    if not parts:
      raise ValueError(f'Invalid struct type string: {type_str}')
    name = parts[0].strip()
    members = {}
    for part in parts[1:]:
      part = part.strip()
      if ':' not in part:
        raise ValueError(f"Invalid member format in struct: '{part}'")
      member_name, member_type_str = part.split(':', 1)
      member_name = member_name.strip()
      member_type_str = member_type_str.strip()
      members[member_name] = parse_clover_type(member_type_str)
    return StructType(name, members)

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, StructType):
      return NotImplemented
    return (
        self._name == other._name
        and self.members == other.members
        and self.parent == other.parent
    )

  @override
  def __hash__(self) -> int:
    sorted_members = tuple(sorted(self.members.items(), key=lambda x: x[0]))
    return hash((StructType, self._name, sorted_members, self.parent))

  def __str__(self) -> str:
    return self.name()

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse(f'!clover.typeref<{self._name}>')

  def is_subtype_of(self, other: Type) -> bool:
    """Returns whether this struct is `other` or descends from `other`."""
    if not isinstance(other, StructType):
      return False
    target_name = other.mnemonic()
    if not target_name:
      return self._name == target_name
    return self.has_ancestor(target_name)

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, StructType) and other.is_subtype_of(self)

  @override
  def concretize(self) -> StructType:
    return StructType(
        self._name,
        members={k: v.concretize() for k, v in self.members.items()},
        member_constraints=self.member_constraints,
        member_constraint_summaries=self.member_constraint_summaries,
        parent=self.parent.concretize() if self.parent is not None else None,
    )

  def has_member(self, name: str) -> bool:
    """Returns whether `name` is defined on this struct or any ancestor."""
    return any(name in ancestor.members for ancestor in self.ancestors())

  def get_member(self, name: str) -> Type:
    for ancestor in self.ancestors():
      if name in ancestor.members:
        return ancestor.members[name]
    raise ValueError(f'Member {name} not found in struct {self._name}')

  def get_member_type(self, name: str) -> Type:
    return self.get_member(name)

  def with_members(self, members: Mapping[str, Type]) -> StructType:
    """Returns a copy of this struct with updated `members` and preserved metadata."""
    return StructType(
        name=self._name,
        members=members,
        member_constraints=self.member_constraints,
        member_constraint_summaries=self.member_constraint_summaries,
        parent=self.parent,
    )


@register_type('attribute')
class AttributeType(Type):
  """Represents an MLIR attribute type."""

  def __init__(self, storage_type: str = 'mlir::Attribute'):
    self.storage_type = storage_type

  @override
  def name(self) -> str:
    return f'attribute<{self.storage_type}>'

  @override
  def mnemonic(self) -> str:
    return f'attribute<{self.storage_type}>'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str.startswith('!clover.attribute<') and type_str.endswith('>')

  @override
  @classmethod
  def parse(cls, type_str: str) -> AttributeType:
    storage_type = type_str[len('!clover.attribute<') : -1].strip()
    return AttributeType(storage_type)

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, AttributeType):
      return NotImplemented
    return self.storage_type == other.storage_type

  @override
  def __hash__(self) -> int:
    return hash((AttributeType, self.storage_type))

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse(f'!clover.attribute<{self.storage_type}>')

  @override
  def describes(self, other: Type) -> bool:
    return (
        isinstance(other, AttributeType)
        and self.storage_type == other.storage_type
    )

  def get_member(self, name: str) -> Type:
    if name == 'type':
      return TypeMetaType()
    raise ValueError(f'Member {name} not found in {self.name()}')

  def get_member_type(self, name: str) -> Type:
    return self.get_member(name)


@register_type('clover_type')
class CloverType(Type):
  """Represents the clover metatype (e.g., clover_type<ANY>)."""

  def __init__(self, kind: str):
    self.kind = kind

  @override
  def name(self) -> str:
    return f'clover_type<{self.kind}>'

  @override
  def mnemonic(self) -> str:
    return f'clover_type<{self.kind}>'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    if not (
        type_str.startswith('!clover.clover_type<') and type_str.endswith('>')
    ):
      return False
    kind = type_str[len('!clover.clover_type<') : -1].strip()
    return kind not in ('ANY', 'TYPE_META')

  @override
  @classmethod
  def parse(cls, type_str: str) -> CloverType:
    kind = type_str[len('!clover.clover_type<') : -1].strip()
    return CloverType(kind)

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, CloverType):
      return NotImplemented
    return self.kind == other.kind

  @override
  def __hash__(self) -> int:
    return hash((CloverType, self.kind))

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse(f'!clover.clover_type<{self.kind}>')

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, CloverType) and self.kind == other.kind


@register_type('type_ref')
class TypeRef(Type):
  """Represents a nominal type reference (e.g., !clover.MyEnum)."""

  def __init__(self, name_val: str):
    self.name_val = name_val

  @override
  def name(self) -> str:
    return self.name_val

  @override
  def mnemonic(self) -> str:
    return self.name_val

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    if not (type_str.startswith('!clover.typeref<') and type_str.endswith('>')):
      return False
    inner = type_str[len('!clover.typeref<') : -1]
    # Check if inner is a valid identifier (can be namespaced with dots).
    parts = inner.split('.')
    return all(part.isidentifier() for part in parts)

  @override
  @classmethod
  def parse(cls, type_str: str) -> TypeRef:
    return TypeRef(type_str[len('!clover.typeref<') : -1])

  @override
  def __eq__(self, other: Any) -> bool:
    return isinstance(other, TypeRef) and self.name_val == other.name_val

  @override
  def __hash__(self) -> int:
    return hash((TypeRef, self.name_val))

  def __str__(self) -> str:
    return self.name()

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse(f'!clover.typeref<{self.name_val}>')

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, TypeRef) and self.name_val == other.name_val


class ImportType(Type):
  """Represents the "type" of an import statement.

  While imports are, really, typeless, this type is a helpful marker
  so that we can know in, e.g., CloverConverter.visit_Attribute(),
  that the base of the attribute access is an import vs. a struct instance.

  This avoids the need for a special class or map of non-value symbols
  inside the converter - this approach is, of course, open for
  discussion.
  """

  def __init__(self, module_path: ModulePath):
    self.module_path = module_path

  @override
  def name(self) -> str:
    return f'import<{self.module_path.to_import_chain()}>'

  @override
  def mnemonic(self) -> str:
    return self.module_path.to_import_chain()

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return False

  @override
  @classmethod
  def parse(cls, type_str: str) -> ImportType:
    raise NotImplementedError('ImportType cannot be parsed from string.')

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, ImportType):
      return NotImplemented
    return self.module_path == other.module_path

  @override
  def __hash__(self) -> int:
    return hash((ImportType, self.module_path))

  @override
  def to_mlir_type(self) -> ir.Type:
    raise NotImplementedError('ImportType is not lowered to MLIR type.')

  @override
  def describes(self, other: Type) -> bool:
    return False


@register_type('Any')
class AnyType(Type):
  """Represents any type."""

  def __init__(self):
    pass

  @override
  def name(self) -> str:
    return 'Any'

  @override
  def mnemonic(self) -> str:
    return 'Any'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str in ('!clover.clover_type<ANY>', 'Any')

  @override
  @classmethod
  def parse(cls, type_str: str) -> AnyType:
    return AnyType()

  @override
  def __eq__(self, other: Any) -> bool:
    return isinstance(other, AnyType)

  @override
  def __hash__(self) -> int:
    return hash(AnyType)

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse('!clover.clover_type<ANY>')

  @override
  def describes(self, other: Type) -> bool:
    return not other.is_unresolved()


@register_type('type_meta')
class TypeMetaType(Type):
  """Represents the type of a type (metatype)."""

  def __init__(self, represented_type: Type | None = None):
    self.represented_type = represented_type

  @override
  def name(self) -> str:
    if self.represented_type is not None:
      return f'type_meta<{self.represented_type.name()}>'
    return 'type_meta'

  @override
  def __str__(self) -> str:
    return self.name()

  @override
  def mnemonic(self) -> str:
    return 'type_meta'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return (
        type_str == '!clover.clover_type<TYPE_META>' or type_str == 'type_meta'
    )

  @override
  @classmethod
  def parse(cls, type_str: str) -> TypeMetaType:
    return TypeMetaType()

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, TypeMetaType):
      return NotImplemented
    return self.represented_type == other.represented_type

  @override
  def __hash__(self) -> int:
    return hash((TypeMetaType, self.represented_type))

  @override
  def to_mlir_type(self) -> ir.Type:
    return ir.Type.parse('!clover.clover_type<TYPE_META>')

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, TypeMetaType) and (
        self.represented_type is None
        or other.represented_type is None
        or self.represented_type == other.represented_type
    )

  @override
  def can_compare_with(self, other: Type) -> bool:
    return isinstance(other, TypeMetaType)


class UnresolvedListType(Type):
  """Represents an empty list literal with an uninferred element type."""

  @override
  def name(self) -> str:
    return 'unresolved_list'

  @override
  def mnemonic(self) -> str:
    return 'unresolved_list'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return False

  @override
  @classmethod
  def parse(cls, type_str: str) -> UnresolvedListType:
    raise NotImplementedError(
        'UnresolvedListType cannot be parsed from string.'
    )

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, UnresolvedListType):
      return NotImplemented
    return True

  @override
  def __hash__(self) -> int:
    return hash(UnresolvedListType)

  @override
  def to_mlir_type(self) -> ir.Type:
    raise ValueError('Cannot convert unresolved list to MLIR type')

  @override
  def describes(self, other: Type) -> bool:
    return False

  @override
  def is_unresolved(self) -> bool:
    return True

  @override
  def can_compare_with(self, other: Type) -> bool:
    return False


_ALLOWED_VALUE_INNER_TYPES: tuple[type[Type], ...] = (
    AnyType,
    BoolType,
    ComplexType,
    FloatType,
    IntegerType,
    QuantizedType,
    RuntimeType,
    StringType,
    StructType,
    TypeRef,
)


def _is_wildcard_value_inner(inner_type: Type) -> bool:
  """Returns whether `inner_type` is an unparameterized scalar/complex constraint."""
  if isinstance(inner_type, IntegerType):
    return inner_type.width is None
  if isinstance(inner_type, FloatType):
    return inner_type.fmt is None
  if isinstance(inner_type, ComplexType):
    return inner_type.element_type is None or _is_wildcard_value_inner(
        inner_type.element_type
    )
  return False


@register_type('value')
class ValueType(Type):
  """Represents an MLIR SSA value whose type constraint is `inner_type`.

  Attributes:
    inner_type: The Clover type constraint on the underlying MLIR value's type.
  """

  def __init__(self, inner_type: Type):
    """Initializes a `ValueType` wrapping `inner_type`."""
    if isinstance(inner_type, ValueType):
      raise ValueError(f'Cannot nest ValueType inside ValueType: {inner_type}')
    if not isinstance(inner_type, _ALLOWED_VALUE_INNER_TYPES):
      raise ValueError(f'Invalid inner type for ValueType: {inner_type}')
    self.inner_type: Type = inner_type

  @override
  def name(self) -> str:
    return f'value<{self.inner_type.name()}>'

  @override
  def mnemonic(self) -> str:
    return f'value<{self.inner_type.mnemonic()}>'

  @override
  @classmethod
  def matches(cls, type_str: str) -> bool:
    return type_str.startswith('!clover.value<') and type_str.endswith('>')

  @override
  @classmethod
  def parse(cls, type_str: str) -> ValueType:
    if not cls.matches(type_str):
      raise ValueError(f'Invalid value type string: {type_str}')
    inner_type_str = type_str[len('!clover.value<') : -1].strip()
    return ValueType(parse_clover_type(inner_type_str))

  @override
  def __str__(self) -> str:
    return self.name()

  @override
  def __eq__(self, other: Any) -> bool:
    if not isinstance(other, ValueType):
      return NotImplemented
    return self.inner_type == other.inner_type

  @override
  def __hash__(self) -> int:
    return hash((ValueType, self.inner_type))

  @override
  def to_mlir_type(self) -> ir.Type:
    """Lowers this value type to `!clover.value<...>`.

    Wildcard scalar and complex constraints (`int<*>`, `si*`, `ui*`, `f*`,
    `complex<*>`, `complex<f*>`, `complex<i*>`) are intentionally erased to
    `!clover.value<!clover.clover_type<ANY>>` rather than narrowed to defaults
    like `si64` or `f32`. That erasure drops the scalar/complex category across
    the MLIR boundary (round-tripping as `ValueType(AnyType())`), so op schemas
    and prologue guards must not rely on serialized wildcard `ValueType` inner
    types to emit category checks.
    """
    if _is_wildcard_value_inner(self.inner_type):
      return ir.Type.parse('!clover.value<!clover.clover_type<ANY>>')
    return ir.Type.parse(f'!clover.value<{self.inner_type.to_mlir_type()}>')

  @override
  def describes(self, other: Type) -> bool:
    return isinstance(other, ValueType) and describes_exact_int(
        self.inner_type, other.inner_type
    )

  @override
  def can_compare_with(self, other: Type) -> bool:
    return False

  @override
  def concretize(self) -> ValueType:
    """Concretizes struct members while preserving wildcard value constraints.

    Unlike `ListType` and `OptionalType`, wildcard scalar, complex, and
    quantized inner types (such as `int<*>` in `value[int]`) represent MLIR
    value-type constraints rather than defaulted storage types, so leaving them
    unconcretized prevents `value[int]` from silently narrowing to
    `value[si64]`. `StructType` inner types still concretize their members (for
    example, `shaped.shape` element types).
    """
    if isinstance(self.inner_type, StructType):
      return ValueType(self.inner_type.concretize())
    return self

  def get_member(self, name: str) -> Type:
    """Returns the Clover type of the named member on this SSA value.

    Only `.type` is exposed on `ValueType`.

    Args:
      name: Member attribute name to look up.

    Returns:
      The Clover type for the member.

    Raises:
      ValueError: If `name` is not `'type'`.
    """
    if name == 'type':
      return TypeMetaType(self.inner_type)
    raise ValueError(
        f'Member {name} not found in {self.name()}; inspect the SSA value\'s'
        f' type via `.type` (e.g., `x.type.{name}`)'
    )

  def get_member_type(self, name: str) -> Type:
    """Returns the Clover type of the named member (alias for `get_member`)."""
    return self.get_member(name)


_CLOVER_TYPE_ALIASES = {
    'float': 'f32',
    'int': 'i64',
    'str': '!clover.string',
}


def parse_clover_type(type_str: str) -> Type:
  """Parses the given type string into a Type."""
  type_str = type_str.strip()
  type_str = _CLOVER_TYPE_ALIASES.get(type_str, type_str)
  for type_cls in _REGISTERED_TYPES.values():
    if type_cls.matches(type_str):
      return type_cls.parse(type_str)
  raise ValueError(f'Unsupported type: {type_str}')


def _lub_exact_int(t1: Type, t2: Type) -> Type:
  """Computes `compute_lub(t1, t2)` without collapsing mixed signedness to `iN`.

  Used by `ComplexType` and `ValueType` so mixed-signedness integers (such as
  `si32` and `ui32`, or `i32` and `si32`) widen to `IntegerType(None, None)`
  rather than signless `iN`, matching `describes_exact_int`.

  Args:
    t1: The first element or inner type.
    t2: The second element or inner type.

  Returns:
    The least upper bound of `t1` and `t2`, widened to `IntegerType(None, None)`
    when both are integers with differing signedness.
  """
  if (
      isinstance(t1, IntegerType)
      and isinstance(t2, IntegerType)
      and t1.signed != t2.signed
  ):
    return IntegerType(None, None)
  return compute_lub(t1, t2)


def _lub_struct_type(s1: StructType, s2: StructType) -> StructType | None:
  """Computes the LUB of two `StructType`s via their lowest common ancestor."""
  if s1 == s2:
    return s1
  s2_ancestors = {a.mnemonic(): a for a in s2.ancestors()}
  common = next(
      (a for a in s1.ancestors() if a.mnemonic() in s2_ancestors),
      None,
  )
  if common is None:
    return None
  common_s2 = s2_ancestors[common.mnemonic()]
  member_keys = sorted(
      set(common.transitive_members()) | set(common_s2.transitive_members())
  )
  lub_members: dict[str, Type] = {}
  for k in member_keys:
    if not (s1.has_member(k) and s2.has_member(k)):
      return None
    m1 = s1.get_member(k)
    m2 = s2.get_member(k)
    if isinstance(m1, StructType) and isinstance(m2, StructType):
      lub = _lub_struct_type(m1, m2)
      if lub is None:
        return None
    else:
      try:
        lub = compute_lub(m1, m2)
      except ValueError:
        return None
    if (
        common.parent is not None
        and common.parent.has_member(k)
        and common.parent.get_member(k) == lub
    ):
      continue
    lub_members[k] = lub
  return common.with_members(lub_members)


# TODO: Refactor compute_lub to support an open type system.
# Currently, it relies on a hardcoded list of types. Consider
# delegating LUB computation to the Type classes (e.g. t1.lub(t2))?
def compute_lub(t1: Type, t2: Type) -> Type:
  """Computes the Least Upper Bound (LUB) of two types.

  Args:
    t1: The first type.
    t2: The second type.

  Returns:
    The LUB of t1 and t2.

  Raises:
    ValueError: If there is no common supertype.
  """
  if t1 == t2:
    return t1

  if isinstance(t1, TypeMetaType) and isinstance(t2, TypeMetaType):
    if isinstance(t1.represented_type, StructType) and isinstance(
        t2.represented_type, StructType
    ):
      lub_struct = _lub_struct_type(t1.represented_type, t2.represented_type)
      if lub_struct is not None:
        return TypeMetaType(lub_struct)
    return TypeMetaType(None)

  if isinstance(t1, StringType) and isinstance(t2, StringType):
    return StringType()

  if isinstance(t1, IntegerType) and isinstance(t2, IntegerType):
    width = t1.width if t1.width == t2.width else None
    signed = t1.signed if t1.signed == t2.signed else None
    return IntegerType(width, signed)

  if isinstance(t1, FloatType) and isinstance(t2, FloatType):
    fmt = t1.fmt if t1.fmt == t2.fmt else None
    return FloatType(fmt)

  if isinstance(t1, ComplexType) and isinstance(t2, ComplexType):
    if t1.element_type is None or t2.element_type is None:
      return ComplexType(None)
    try:
      elem_lub = _lub_exact_int(t1.element_type, t2.element_type)
    except ValueError:
      return ComplexType(None)
    if isinstance(elem_lub, (FloatType, IntegerType)):
      return ComplexType(elem_lub)
    return ComplexType(None)

  if isinstance(t1, QuantizedType) and isinstance(t2, QuantizedType):
    storage_lub = (
        cast(IntegerType, compute_lub(t1.storage_type, t2.storage_type))
        if t1.storage_type is not None and t2.storage_type is not None
        else None
    )
    expressed_lub = (
        cast(FloatType, compute_lub(t1.expressed_type, t2.expressed_type))
        if t1.expressed_type is not None and t2.expressed_type is not None
        else None
    )
    return QuantizedType(storage_type=storage_lub, expressed_type=expressed_lub)

  if isinstance(t1, OptionalType) and isinstance(t2, OptionalType):
    return OptionalType(compute_lub(t1.inner_type, t2.inner_type))
  if isinstance(t1, OptionalType) and isinstance(t2, NoneType):
    return t1
  if isinstance(t1, NoneType) and isinstance(t2, OptionalType):
    return t2
  if isinstance(t1, OptionalType):
    return OptionalType(compute_lub(t1.inner_type, t2))
  if isinstance(t2, OptionalType):
    return OptionalType(compute_lub(t1, t2.inner_type))
  if (
      isinstance(t1, NoneType)
      and not isinstance(t2, AnyType)
      and not t2.is_unresolved()
  ):
    return OptionalType(t2)
  if (
      isinstance(t2, NoneType)
      and not isinstance(t1, AnyType)
      and not t1.is_unresolved()
  ):
    return OptionalType(t1)

  if isinstance(t1, ListType) and isinstance(t2, ListType):
    return ListType(compute_lub(t1.element_type, t2.element_type))
  if isinstance(t1, ListType) and isinstance(t2, UnresolvedListType):
    return t1
  if isinstance(t1, UnresolvedListType) and isinstance(t2, ListType):
    return t2

  if isinstance(t1, ValueType) and isinstance(t2, ValueType):
    return ValueType(_lub_exact_int(t1.inner_type, t2.inner_type))

  if isinstance(t1, AnyType) or isinstance(t2, AnyType):
    if t1.is_unresolved() or t2.is_unresolved():
      raise ValueError(f'No common supertype for {t1} and {t2}')
    return AnyType()

  raise ValueError(f'No common supertype for {t1} and {t2}')


@overload
def unwrap_optional(t: Type) -> tuple[Type, bool]:
  ...


@overload
def unwrap_optional(t: Type | None) -> tuple[Type | None, bool]:
  ...


def unwrap_optional(t: Type | None) -> tuple[Type | None, bool]:
  """Unwraps one level of `OptionalType`, returning `(inner_or_t, is_optional)`."""
  if isinstance(t, OptionalType):
    return (t.inner_type, True)
  return (t, False)


def with_string_values(clover_type: Type, allowed: Sequence[str]) -> Type:
  """Replaces StringType with StringType(allowed) within clover_type."""
  if isinstance(clover_type, StringType):
    return StringType(allowed)
  if isinstance(clover_type, OptionalType):
    return OptionalType(with_string_values(clover_type.inner_type, allowed))
  if isinstance(clover_type, ListType):
    return ListType(with_string_values(clover_type.element_type, allowed))
  return clover_type


def without_string_values(clover_type: Type) -> Type:
  """Normalizes StringType to unconstrained StringType() within clover_type."""
  if isinstance(clover_type, StringType):
    return StringType()
  if isinstance(clover_type, OptionalType):
    return OptionalType(without_string_values(clover_type.inner_type))
  if isinstance(clover_type, ListType):
    return ListType(without_string_values(clover_type.element_type))
  return clover_type
