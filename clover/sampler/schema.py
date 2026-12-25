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

"""Causal decision-variable schema extraction for Clover Z3 input generators.

In Clover's `Z3InputGenerator`, an operation's operands, results, and attributes
are represented as nested Clover types (`ValueType`, `StructType`,
`OptionalType`, `ListType`, `RuntimeType`, etc.) backed by symbolic Z3
expressions.

This module flattens that nested hierarchy into an `OpSchema`: an immutable,
causally ordered collection of atomic decision variables (`Variable`s). In an
`OpSchema`, every structural gate variable—such as an optional presence flag
(`bias.is_some`), a tensor rankedness flag (`lhs.is_ranked`), or a tensor
rank / sequence length (`len(lhs.shape)`)—is emitted before the child variables
whose active status depends on that gate (such as `bias.is_ranked` or
`lhs.shape[0]`).

Example:
  For an operation with an optional tensor
  `bias: !clover.optional<!clover.value<!clover.typeref<tensor>>>`
  (with `max_rank=2`) and an enum attribute `pad: Padding` (`SAME` or `VALID`),
  `build_schema` produces the following `Variable`s in topological order:

  1. `path='bias.is_some'`, `kind=VariableKind.OPTIONAL_IS_SOME`, `guards=()`
  2. `path='bias.is_ranked'`, `kind=VariableKind.TENSOR_IS_RANKED`,
     `guards=(bias.is_some,)`
  3. `path='len(bias.shape)'`, `kind=VariableKind.TENSOR_RANK`,
     `guards=(bias.is_some, bias.is_ranked)`, `int_bounds=(0, 2)`
  4. `path='bias.shape[0]'`, `kind=VariableKind.TENSOR_DIM`,
     `guards=(bias.is_some, bias.is_ranked, Length(bias.shape) > 0)`
  5. `path='bias.shape[1]'`, `kind=VariableKind.TENSOR_DIM`,
     `guards=(bias.is_some, bias.is_ranked, Length(bias.shape) > 1)`
  6. `path='bias.element_type'`, `kind=VariableKind.TENSOR_ELEM_TYPE`,
     `guards=(bias.is_some,)`, `enum_values=('f32', 'i32', ...)`
  7. `path='pad'`, `kind=VariableKind.ENUM`, `guards=()`,
     `enum_values=('SAME', 'VALID')`
"""

from collections.abc import Collection, Mapping, Sequence
import dataclasses
import enum
import fractions
import functools
import math
import types
from typing import Any

from clover import types as types_mod
from clover import utils as clover_utils
from clover.z3_emitter import domain
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
import z3

# Default evaluation-time upper bound for static tensor dimensions.
DEFAULT_MAX_DIM = 1024
# Default evaluation-time rank bound for tensor shapes.
DEFAULT_MAX_RANK = 6
# Default evaluation-time length bound for sequence attributes.
DEFAULT_MAX_SEQ_LEN = 8
_ALGEBRAIC_REAL_PRECISION = 20
# LINT.IfChange(complex_float_formats)
# Float formats `mlir_bridge` renders faithfully inside `complex<...>`.
_COMPLEX_RENDERABLE_FLOAT_FORMATS = ('BF16', 'F16', 'F32', 'F4_E2M1FN', 'F64')
# LINT.ThenChange(../testing/mlir_bridge.py:complex_float_formats)
# Signless integer bit widths `mlir_bridge` and C++ `APInt::getSExtValue()`
# materialize faithfully on `arith.constant` operands.
_CONSTANT_OPERAND_INT_WIDTHS = (2, 4, 8, 16, 32, 64)
# Expressed float formats accepted by MLIR QuantOps at `_DEFAULT_QUANT_SCALE`
# (0.1). Excludes `F4_E2M1FN`, whose smallest positive value is 0.5.
_QUANT_EXPRESSED_FLOAT_FORMATS = ('BF16', 'F16', 'F32', 'F64')
# Maximum quantized storage integer bit width in MLIR QuantOps
# (`MaxStorageBits = 32`).
_QUANT_MAX_STORAGE_BITS = 32
# Quantized storage integer bit widths supported by MLIR QuantOps.
_QUANT_STORAGE_INT_WIDTHS = (2, 4, 8, 16, 32)


def _concretize_value_inner(inner: types_mod.Type) -> types_mod.Type:
  """Concretizes wildcard value inner types within MLIR-valid bit widths.

  `QuantizedType.concretize()` delegates wildcard-width `storage_type` to
  `IntegerType.concretize()`, which defaults to 64 bits and exceeds MLIR
  QuantOps' `MaxStorageBits = 32`. Clamp wildcard storage width to 8 bits
  while preserving signedness.

  Args:
    inner: The unwrapped inner Clover type of a `ValueType`.

  Returns:
    The concretized inner type within MLIR QuantOps storage-width limits.
  """
  if (
      isinstance(inner, types_mod.QuantizedType)
      and inner.storage_type is not None
      and inner.storage_type.width is None
  ):
    return types_mod.QuantizedType(
        storage_type=types_mod.IntegerType(8, signed=inner.storage_type.signed),
        expressed_type=(
            types_mod.FloatType(types_mod.fp.FloatFormat.F32)
            if inner.expressed_type is None
            else inner.expressed_type.concretize()
        ),
    )
  return inner.concretize()


def _matches_value_domain(
    pattern: types_mod.Type, candidate: types_mod.Type
) -> bool:
  """Matches `candidate` against `pattern` with exact integer signedness."""
  if isinstance(pattern, types_mod.QuantizedType):
    wildcard_storage = pattern.storage_type is None or (
        isinstance(pattern.storage_type, types_mod.IntegerType)
        and pattern.storage_type.width is None
    )
    return (
        isinstance(candidate, types_mod.QuantizedType)
        and (
            not wildcard_storage
            or (
                isinstance(candidate.storage_type, types_mod.IntegerType)
                and candidate.storage_type.width is not None
                and candidate.storage_type.width <= _QUANT_MAX_STORAGE_BITS
            )
        )
        and (
            pattern.storage_type is None
            or (
                candidate.storage_type is not None
                and _matches_value_domain(
                    pattern.storage_type, candidate.storage_type
                )
            )
        )
        and (
            pattern.expressed_type is None
            or (
                candidate.expressed_type is not None
                and _matches_value_domain(
                    pattern.expressed_type, candidate.expressed_type
                )
            )
        )
    )
  return types_mod.ValueType(pattern).describes(types_mod.ValueType(candidate))

# Concrete Clover element-type AST classes accepted by `allowed_elem_types`.
ElementType = (
    types_mod.BoolType
    | types_mod.ComplexType
    | types_mod.FloatType
    | types_mod.IntegerType
    | types_mod.QuantizedType
)


def is_concrete_element_type(c_type: types_mod.Type) -> bool:
  """Returns True if `c_type` is a concrete non-wildcard MLIR element type."""
  match c_type:
    case types_mod.BoolType():
      return True
    case types_mod.ComplexType():
      return isinstance(
          c_type.element_type, (types_mod.FloatType, types_mod.IntegerType)
      ) and is_concrete_element_type(c_type.element_type)
    case types_mod.FloatType():
      return c_type.fmt is not None
    case types_mod.IntegerType():
      return c_type.width is not None and c_type.width > 0
    case types_mod.QuantizedType():
      return (
          isinstance(c_type.storage_type, types_mod.IntegerType)
          and isinstance(c_type.expressed_type, types_mod.FloatType)
          and is_concrete_element_type(c_type.storage_type)
          and is_concrete_element_type(c_type.expressed_type)
      )
    case _:
      return False


def _canonical_element_type_mnemonic(
    c_type: types_mod.Type, *, _in_compound: bool = False
) -> str:
  """Returns the canonical `TypeMeta` deconstruction name for `c_type`."""
  match c_type:
    case types_mod.IntegerType() if (
        not _in_compound and c_type.width == 1 and c_type.is_signless
    ):
      return types_mod.BoolType().mnemonic()
    case types_mod.ComplexType() if c_type.element_type is not None:
      inner = _canonical_element_type_mnemonic(
          c_type.element_type, _in_compound=True
      )
      return f'complex<{inner}>'
    case types_mod.QuantizedType() if (
        c_type.storage_type is not None and c_type.expressed_type is not None
    ):
      s = _canonical_element_type_mnemonic(
          c_type.storage_type, _in_compound=True
      )
      e = _canonical_element_type_mnemonic(
          c_type.expressed_type, _in_compound=True
      )
      return f'quantized<{s}, {e}>'
    case _:
      return c_type.mnemonic()


def canonicalize_element_type_str(
    type_str: str, *, _in_compound: bool = False
) -> str:
  """Canonicalizes an element-type mnemonic string to its `TypeMeta` form.

  Maps aliases accepted by `type_meta_str_to_z3` (such as `'i1'` -> `'bool'`,
  `'float'` -> `'f32'`, `'int'` -> `'i64'`) to the canonical string produced by
  `extract_flat_assignment`, keeping bucket lookup and coverage tracking
  aligned while preserving `'i1'` inside `complex<...>` and `quantized<...>`.
  """
  stripped = type_str.strip()
  if stripped == 'quantized':
    return 'quantized'
  if stripped.startswith('!quant.uniform<') and stripped.endswith('>'):
    # Parse MLIR `!quant.uniform<storage:expressed, ...>` back into Clover's
    # canonical `quantized<storage, expressed>` mnemonic. MLIR quant uses
    # `u<N>` for unsigned (`ui<N>`) and `i<N>` for signed (`si<N>`).
    header = stripped[len('!quant.uniform<') : -1].split(',', 1)[0].strip()
    if ':' in header:
      raw_storage, raw_expressed = (
          part.strip() for part in header.split(':', 1)
      )
      if raw_storage.startswith('u') and raw_storage[1:].isdigit():
        raw_storage = f'ui{raw_storage[1:]}'
      elif raw_storage.startswith('i') and raw_storage[1:].isdigit():
        raw_storage = f'si{raw_storage[1:]}'
      storage = canonicalize_element_type_str(raw_storage, _in_compound=True)
      expressed = canonicalize_element_type_str(
          raw_expressed, _in_compound=True
      )
      return f'quantized<{storage}, {expressed}>'
    return 'quantized'
  if stripped.startswith('complex<') and stripped.endswith('>'):
    inner = canonicalize_element_type_str(stripped[8:-1], _in_compound=True)
    return f'complex<{inner}>'
  if stripped.startswith('quantized<') and stripped.endswith('>'):
    inner = stripped[10:-1]
    depth = 0
    for idx, ch in enumerate(inner):
      if ch == '<':
        depth += 1
      elif ch == '>':
        depth -= 1
      elif ch == ',' and depth == 0:
        s = canonicalize_element_type_str(inner[:idx], _in_compound=True)
        e = canonicalize_element_type_str(inner[idx + 1 :], _in_compound=True)
        return f'quantized<{s}, {e}>'
    return stripped
  if _in_compound and stripped == 'i1':
    return 'i1'
  try:
    parsed = types_mod.parse_clover_type(stripped)
  except ValueError:
    return stripped
  return _canonical_element_type_mnemonic(parsed, _in_compound=_in_compound)


def resolve_element_type_str(
    type_str: str, enum_values: Collection[str] | None = None
) -> str:
  """Canonicalizes `type_str`, resolving MLIR `!quant.uniform` signedness."""
  canonical = canonicalize_element_type_str(type_str)
  if enum_values is None or canonical in enum_values:
    return canonical
  # MLIR `!quant.uniform<iN:...>` represents signed storage (`siN`), which is
  # also the MLIR spelling used for signless `quantized<iN, ...>`.
  if (
      type_str.strip().startswith('!quant.uniform<')
      and canonical.startswith('quantized<si')
  ):
    signless = f'quantized<i{canonical[len("quantized<si"):]}'
    if signless in enum_values:
      return signless
  return canonical


class VariableKind(enum.Enum):
  """Semantic category of a flattened decision variable."""

  BOOL = 'bool'
  ENUM = 'enum'
  FLOAT = 'float'
  INTEGER = 'integer'
  OPTIONAL_IS_SOME = 'optional_is_some'
  SEQUENCE_LEN = 'sequence_len'
  STRING = 'string'
  TENSOR_DIM = 'tensor_dim'
  TENSOR_ELEM_TYPE = 'tensor_elem_type'
  TENSOR_IS_RANKED = 'tensor_is_ranked'
  TENSOR_RANK = 'tensor_rank'


@dataclasses.dataclass(frozen=True)
class Variable:
  """A single flattened decision variable in an operation's schema.

  Attributes:
    path: Canonical dotted or indexed path identifying this decision variable
      within the operation's inputs (for example, `'lhs.is_ranked'`,
      `'len(lhs.shape)'`, `'lhs.shape[0]'`, `'bias.is_some'`, or `'pad'`).
      Members of the primary op struct (`gen.inputs[0]`) omit the root struct
      name, while auxiliary verifier inputs (`gen.inputs[1:]`, such as
      `constant_int` call results) are prefixed by their symbolic input name
      (for example, `'constant_int_0.is_some'`).
    kind: Semantic category (`VariableKind`) of this decision variable.
    z3_expr: Underlying symbolic Z3 expression (`z3.ExprRef`) bound to this
      variable in `Z3InputGenerator`.
    guards: Tuple of Z3 boolean expressions (`z3.BoolRef`) that must all hold
      for this variable to be semantically active (for example, `(lhs.is_ranked,
      Length(lhs.shape) > 0)` for `lhs.shape[0]`).
    enum_values: Allowed symbolic string names for categorical variables:
      declared variant names for `VariableKind.ENUM` (e.g., `('SAME',
      'VALID')`), constrained literals for `VariableKind.STRING`, or concrete
      declared builtin dtype names for `VariableKind.TENSOR_ELEM_TYPE` (e.g.,
      `('f32', 'i32')`). `None` for non-categorical variables.
    int_bounds: Inclusive `(min_val, max_val)` integer bounds for integer-valued
      variables (`INTEGER`, `TENSOR_RANK`, `TENSOR_DIM`, or `SEQUENCE_LEN`),
      combining Clover bit-width bounds with any per-path overrides in
      `gen.bounds`. `None` for non-integer variables.
    gate_conditions: Ordered `(gate_path, required_state)` pairs recording every
      enclosing structural gate variable. When `required_state` is a `bool`, the
      variable is active only when `prefix[gate_path]` equals `required_state`;
      when `required_state` is an `int` index `i`, the variable is active only
      when `prefix[gate_path] > i`.
    allow_parameterized_quantized: Whether concrete parameterized
      `TypeMetaSort.Quantized(Integer, Float)` terms are permitted for a
      `TENSOR_ELEM_TYPE` variable when `restrict_elem_types_to_declared` is
      `False` (used for both parameterized `!clover.value<quantized<s, e>>`
      and unparameterized `QuantizedType()` to match `domain.py`).
    allow_string: Whether `TypeMetaSort.String` is permitted for a
      `TENSOR_ELEM_TYPE` variable (used by `!clover.value<!clover.string>`).
  """

  path: str
  kind: VariableKind
  z3_expr: Any
  guards: tuple[z3.BoolRef, ...] = ()
  enum_values: tuple[str, ...] | None = None
  int_bounds: tuple[int, int] | None = None
  gate_conditions: tuple[tuple[str, bool | int], ...] = ()
  allow_parameterized_quantized: bool = False
  allow_string: bool = False


@dataclasses.dataclass(frozen=True)
class OpSchema:
  """Ordered causal schema of decision variables for one operation.

  Attributes:
    op_name: Target operation mnemonic (for example, `'test.PoolingOp'`).
    by_path: Immutable mapping from canonical variable `path` to `Variable`,
      populated in causal topological order (every parent gate variable is
      inserted before the child variables it gates).
    runtime_tag_axioms: Guarded Z3 clauses constraining `!clover.runtime_type`
      expressions to registered runtime value structs (such as `tensor`).
    shaped_axioms: Guarded Z3 clauses enforcing renderability invariants on
      non-tensor `shaped` values (for example, excluding `Quantized` element
      types on `memref<...>`).
  """

  op_name: str
  by_path: Mapping[str, Variable]
  runtime_tag_axioms: tuple[z3.BoolRef, ...] = ()
  shaped_axioms: tuple[z3.BoolRef, ...] = ()

  def __post_init__(self) -> None:
    """Freezes `by_path` into an immutable `MappingProxyType`."""
    if not isinstance(self.by_path, types.MappingProxyType):
      proxy = types.MappingProxyType(dict(self.by_path))
      object.__setattr__(self, 'by_path', proxy)

  @functools.cached_property
  def variables(self) -> tuple[Variable, ...]:
    """Returns variables in causal topological order.

    Because `_SchemaBuilder` populates `by_path` in causal topological order and
    Python `dict` (and `MappingProxyType`) preserves insertion order, iterating
    over `by_path.values()` directly yields parents before gated children.
    """
    return tuple(self.by_path.values())


class _ExactReal(float):
  """JSON-serializable `float` carrying an exact `fractions.Fraction`."""

  __slots__ = ('fraction',)
  fraction: fractions.Fraction

  def __new__(cls, frac: fractions.Fraction) -> '_ExactReal':
    try:
      approx = float(frac)
    except OverflowError:
      approx = math.copysign(math.inf, frac.numerator)
    obj = super().__new__(cls, approx)
    obj.fraction = frac
    return obj

  def __eq__(self, other: object) -> bool:
    if isinstance(other, _ExactReal):
      return self.fraction == other.fraction
    if isinstance(other, (fractions.Fraction, int)) and not isinstance(
        other, bool
    ):
      return self.fraction == other
    if isinstance(other, float):
      return math.isfinite(other) and (
          self.fraction == fractions.Fraction(other)
      )
    return NotImplemented

  def __hash__(self) -> int:
    return hash(self.fraction)

  def __ne__(self, other: object) -> bool:
    eq = self.__eq__(other)
    return NotImplemented if eq is NotImplemented else not eq


class _SchemaBuilder:
  """Walks a `Z3InputGenerator`'s inputs to emit `Variable`s in causal order."""

  def __init__(
      self,
      gen: z3_emitter_lib.Z3InputGenerator,
      max_rank: int,
      max_seq_len: int,
      *,
      allowed_elem_types: Sequence[ElementType] | None = None,
      allow_runtime_scalars: bool = False,
  ) -> None:
    """Initializes the schema builder for `gen`."""
    self.gen = gen
    self.max_rank = max_rank
    self.max_seq_len = max_seq_len
    self._allow_runtime_scalars = allow_runtime_scalars
    self.by_path: dict[str, Variable] = {}
    self._runtime_tag_axioms: list[z3.BoolRef] = []
    self._shaped_axioms: list[z3.BoolRef] = []
    if allowed_elem_types is not None:
      for elem_type in allowed_elem_types:
        if not is_concrete_element_type(elem_type):
          raise ValueError(
              'allowed_elem_types must contain concrete Clover element types,'
              f' got {elem_type!r}.'
          )
      dtypes = tuple(
          sorted(
              {_canonical_element_type_mnemonic(t) for t in allowed_elem_types}
          )
      )
      if not dtypes:
        raise ValueError('allowed_elem_types must be non-empty when specified.')
      self._dtypes = dtypes
    else:
      names = [
          _canonical_element_type_mnemonic(_resolve_type(gen, v))
          for v in gen.name_to_clover_type.values()
          if _is_concrete_element_type(gen, v)
      ]
      self._dtypes = (
          tuple(sorted(set(names))) if names else ('bool', 'f32', 'i32', 'i64')
      )
    self._non_quantized_dtypes = tuple(
        d
        for d in self._dtypes
        if _type_str_to_z3(self.gen, d).decl()
        != z3_types.TypeMetaSort.Quantized
    )

  def _emit(
      self,
      path: str,
      kind: VariableKind,
      z3_expr: Any,
      guards: tuple[z3.BoolRef, ...] = (),
      enum_values: tuple[str, ...] | None = None,
      int_bounds: tuple[int, int] | None = None,
      gate_conditions: tuple[tuple[str, bool | int], ...] = (),
      *,
      allow_parameterized_quantized: bool = False,
      allow_string: bool = False,
  ) -> None:
    """Registers a unique `Variable` in `self.by_path`."""
    if path in self.by_path:
      raise ValueError(f'Duplicate schema variable path: {path!r}')
    self.by_path[path] = Variable(
        path=path,
        kind=kind,
        z3_expr=z3_expr,
        guards=guards,
        enum_values=enum_values,
        int_bounds=int_bounds,
        gate_conditions=gate_conditions,
        allow_parameterized_quantized=allow_parameterized_quantized,
        allow_string=allow_string,
    )

  def _int_bounds(
      self, int_type: types_mod.IntegerType, bound_key: str
  ) -> tuple[int, int]:
    """Returns `(low, high)` bounds for `int_type` capped by `bound_key`."""
    default_low = 0 if int_type.is_unsigned else clover_utils.INT64_MIN
    type_low, type_high = domain.integer_bounds(int_type) or (
        default_low,
        clover_utils.INT64_MAX,
    )
    clean_key = bound_key.replace('.val', '')
    bound_val = self.gen.bounds.get(bound_key, self.gen.bounds.get(clean_key))
    if bound_val is None and clean_key.endswith(']'):
      parent_seq = clean_key.rsplit('[', 1)[0]
      base_seq = clean_key.split('[', 1)[0]
      bound_val = self.gen.bounds.get(
          f'max({parent_seq})',
          self.gen.bounds.get(f'max({base_seq})'),
      )
    high = type_high if bound_val is None else min(type_high, bound_val)
    low = (
        max(type_low, -high)
        if (type_low < 0 and 0 <= high < type_high)
        else type_low
    )
    return (low, high)

  def _runtime_scalar_dtypes(self) -> tuple[tuple[str, ...], bool]:
    """Returns `(allowed_types, allow_string)` for open runtime scalars."""
    if 'str' in self.gen.name_to_clover_type:
      dtypes = self._dtypes if 'str' in self._dtypes else (*self._dtypes, 'str')
      return dtypes, True
    return self._dtypes, False

  def _visit(
      self,
      name: str,
      expr: Any,
      c_type: types_mod.Type,
      guards: tuple[z3.BoolRef, ...],
      gate_conditions: tuple[tuple[str, bool | int], ...],
      enclosing_structs: frozenset[str],
      *,
      from_runtime_variant: bool = False,
  ) -> None:
    """Recursively visits a Clover value and emits its flattened `Variable`s."""

    def emit_leaf(
        kind: VariableKind,
        *,
        enum_values: tuple[str, ...] | None = None,
        int_bounds: tuple[int, int] | None = None,
    ) -> None:
      self._emit(
          name, kind, expr, guards, enum_values, int_bounds, gate_conditions
      )

    resolved = _resolve_type(self.gen, c_type)
    match resolved:
      case types_mod.RuntimeType():
        self._visit_runtime_type(
            name, expr, guards, gate_conditions, enclosing_structs
        )
      case types_mod.OptionalType():
        self._visit_optional_type(
            name, expr, resolved, guards, gate_conditions, enclosing_structs
        )
      case types_mod.StructType():
        struct_name = resolved.mnemonic()
        if types_mod.is_shaped_struct(resolved):
          self._visit_tensor(
              name,
              expr,
              resolved,
              guards,
              gate_conditions,
              emit_subtag=not from_runtime_variant,
          )
          return
        if struct_name in enclosing_structs:
          return
        next_enclosing = enclosing_structs | {struct_name}
        for m_name, m_type in resolved.transitive_members().items():
          m_expr = getattr(expr.members, m_name)
          self._visit(
              f'{name}.{m_name}',
              m_expr,
              m_type,
              guards,
              gate_conditions,
              next_enclosing,
          )
      case types_mod.ListType():
        len_path = f'len({name})'
        seq_bound = self.gen.bounds.get(len_path, self.max_seq_len)
        len_expr = z3.Length(expr)
        self._emit(
            len_path,
            VariableKind.SEQUENCE_LEN,
            len_expr,
            guards,
            None,
            (0, seq_bound),
            gate_conditions,
        )
        for i in range(seq_bound):
          elem_expr = z3_utils.seq_nth(expr, i)
          self._visit(
              f'{name}[{i}]',
              elem_expr,
              resolved.element_type,
              (*guards, len_expr > i),
              (*gate_conditions, (len_path, i)),
              enclosing_structs,
          )
      case types_mod.AttributeType():
        attr_t = self.gen.attr_type_fn(expr)
        self._emit(
            f'{name}.type',
            VariableKind.TENSOR_ELEM_TYPE,
            attr_t,
            guards,
            self._dtypes,
            gate_conditions=gate_conditions,
        )
      case types_mod.ValueType():
        wrapped_inner = domain.resolve_wrapped_value_inner(
            self.gen, resolved.inner_type
        )
        if wrapped_inner is not None:
          val_sort = domain.get_or_create_sort_for_type(self.gen, resolved)
          if isinstance(wrapped_inner, types_mod.RuntimeType):
            self._visit_runtime_type(
                name,
                val_sort.inner(expr),
                guards,
                gate_conditions,
                enclosing_structs,
                allow_scalar=self._allow_runtime_scalars,
            )
          else:
            self._visit(
                name,
                val_sort.inner(expr),
                wrapped_inner,
                guards,
                gate_conditions,
                enclosing_structs,
            )
          return
        inner = _resolve_type(self.gen, resolved.inner_type)
        allow_parameterized_quantized = isinstance(
            inner, types_mod.QuantizedType
        )
        allow_string = False
        if is_concrete_element_type(inner):
          allowed_types = (_canonical_element_type_mnemonic(inner),)
        elif isinstance(inner, types_mod.StringType):
          allowed_types = ('str',)
          allow_string = True
        elif isinstance(
            inner,
            (
                types_mod.IntegerType,
                types_mod.FloatType,
                types_mod.ComplexType,
                types_mod.QuantizedType,
            ),
        ):
          filtered = tuple(
              d
              for d in self._dtypes
              if _matches_value_domain(inner, types_mod.parse_clover_type(d))
          )
          allowed_types = filtered or (
              _canonical_element_type_mnemonic(_concretize_value_inner(inner)),
          )
        elif isinstance(inner, (types_mod.EnumType, types_mod.StructType)):
          return
        else:
          allowed_types, allow_string = self._runtime_scalar_dtypes()
        self._emit(
            f'{name}.type',
            VariableKind.TENSOR_ELEM_TYPE,
            z3_types.get_value_sort().type(expr),
            guards,
            allowed_types,
            gate_conditions=gate_conditions,
            allow_parameterized_quantized=allow_parameterized_quantized,
            allow_string=allow_string,
        )
      case types_mod.BoolType():
        emit_leaf(VariableKind.BOOL)
      case types_mod.IntegerType():
        emit_leaf(
            VariableKind.INTEGER, int_bounds=self._int_bounds(resolved, name)
        )
      case types_mod.FloatType():
        emit_leaf(VariableKind.FLOAT)
      case types_mod.StringType():
        vals = tuple(resolved.values) if resolved.values else None
        emit_leaf(VariableKind.STRING, enum_values=vals)
      case types_mod.EnumType():
        emit_leaf(VariableKind.ENUM, enum_values=tuple(resolved.values))
      case types_mod.TypeMetaType():
        emit_leaf(VariableKind.TENSOR_ELEM_TYPE, enum_values=self._dtypes)
      case types_mod.AnyType() | types_mod.ComplexType() | types_mod.NoneType():
        return
      case types_mod.QuantizedType() | types_mod.TypeRef():
        return
      case types_mod.UnresolvedListType():
        return
      case _:
        raise ValueError(f'Unhandled Clover type in schema builder: {resolved}')

  def _visit_optional_type(
      self,
      name: str,
      expr: Any,
      opt_type: types_mod.OptionalType,
      guards: tuple[z3.BoolRef, ...],
      gate_conditions: tuple[tuple[str, bool | int], ...],
      enclosing_structs: frozenset[str],
  ) -> None:
    """Emits `is_some` gate and visits the unwrapped `OptionalType` payload."""
    opt_sort = domain.get_or_create_sort_for_type(self.gen, opt_type)
    is_some, val_ex = opt_sort.is_some(expr), opt_sort.val(expr)
    gate_path = f'{name}.is_some'
    self._emit(
        gate_path,
        VariableKind.OPTIONAL_IS_SOME,
        is_some,
        guards,
        gate_conditions=gate_conditions,
    )
    inner_resolved = _resolve_type(self.gen, opt_type.inner_type)
    inner_name = (
        f'{name}.val'
        if isinstance(inner_resolved, types_mod.OptionalType)
        else name
    )
    self._visit(
        inner_name,
        val_ex,
        opt_type.inner_type,
        (*guards, is_some),
        (*gate_conditions, (gate_path, True)),
        enclosing_structs,
    )

  def _visit_runtime_type(
      self,
      name: str,
      expr: Any,
      guards: tuple[z3.BoolRef, ...],
      gate_conditions: tuple[tuple[str, bool | int], ...],
      enclosing_structs: frozenset[str],
      *,
      allow_scalar: bool = False,
  ) -> None:
    """Emits tag axioms/gates and visits unwrapped `RuntimeType` candidates."""
    variants = domain.runtime_value_variants(self.gen)
    if not variants:
      raise ValueError(
          f'Cannot build schema for RuntimeType {name!r}: no runtime value'
          ' structs are registered in generator.'
      )
    is_scalar = self.gen.sort_tag_fn(expr) == 0 if allow_scalar else None
    tag_atoms = [variant.is_fn(expr) for variant in variants]
    if is_scalar is not None:
      tag_atoms.append(is_scalar)
    self._runtime_tag_axioms.append(_guard_and(guards, z3.Or(*tag_atoms)))
    has_multiple = len(variants) > 1 or allow_scalar
    for variant in variants:
      is_tag = variant.is_fn(expr)
      child_name = name
      child_gates = gate_conditions
      if has_multiple:
        mnemonic = variant.struct_type.mnemonic()
        tag_path = f'{name}.is_{mnemonic}'
        self._emit(
            tag_path,
            VariableKind.OPTIONAL_IS_SOME,
            is_tag,
            guards,
            gate_conditions=gate_conditions,
        )
        child_name = f'{name}.{mnemonic}'
        child_gates = (*gate_conditions, (tag_path, True))
      self._visit(
          child_name,
          variant.unwrap_fn(expr),
          variant.struct_type,
          (*guards, is_tag),
          child_gates,
          enclosing_structs,
          from_runtime_variant=True,
      )
    if is_scalar is not None:
      scalar_path = f'{name}.is_scalar'
      self._emit(
          scalar_path,
          VariableKind.OPTIONAL_IS_SOME,
          is_scalar,
          guards,
          gate_conditions=gate_conditions,
      )
      allowed_types, allow_string = self._runtime_scalar_dtypes()
      tm_expr = self.gen.wrapped_runtime_type_meta(expr)
      self._emit(
          f'{name}.type',
          VariableKind.TENSOR_ELEM_TYPE,
          tm_expr,
          (*guards, is_scalar),
          allowed_types,
          gate_conditions=(*gate_conditions, (scalar_path, True)),
          allow_string=allow_string,
      )

  def _visit_tensor(
      self,
      name: str,
      expr: Any,
      t_type: types_mod.StructType,
      guards: tuple[z3.BoolRef, ...],
      gate_conditions: tuple[tuple[str, bool | int], ...],
      *,
      emit_subtag: bool = True,
  ) -> None:
    """Emits causal shaped/tensor variables: `is_ranked`, `rank`, `dim[i]`, `dtype`."""
    t_sort = self.gen.clover_to_z3_sort.get(t_type)
    is_supertype = getattr(t_sort, 'is_supertype', False)
    if emit_subtag and is_supertype:
      for child_sort in getattr(t_sort, 'child_sorts', ()):
        if not z3_utils.subtree_type_ids(child_sort):
          continue
        child_struct = getattr(child_sort, 'clover_type', None)
        child_name = (
            child_struct.mnemonic()
            if isinstance(child_struct, types_mod.StructType)
            else str(child_sort.name())
        )
        is_child = z3_utils.subtag_matches_sort(t_sort, expr, child_sort)
        self._emit(
            f'{name}.is_{child_name}',
            VariableKind.BOOL,
            is_child,
            guards,
            gate_conditions=gate_conditions,
        )
    shape_type = t_type.transitive_members().get('shape')
    if shape_type is not None:
      shape_member = getattr(expr.members, 'shape')
      if isinstance(shape_type, types_mod.OptionalType):
        opt_sort = domain.get_or_create_sort_for_type(self.gen, shape_type)
        is_ranked = opt_sort.is_some(shape_member)
        shape_seq = opt_sort.val(shape_member)
        ranked_path = f'{name}.is_ranked'
        self._emit(
            ranked_path,
            VariableKind.TENSOR_IS_RANKED,
            is_ranked,
            guards,
            gate_conditions=gate_conditions,
        )
        rank_guards = (*guards, is_ranked)
        rank_gates = (*gate_conditions, (ranked_path, True))
      else:
        shape_seq, rank_guards, rank_gates = (
            shape_member,
            guards,
            gate_conditions,
        )
      base_name = name.split('[', 1)[0]
      variant_suffix = f'.{t_type.mnemonic()}'
      unqualified_base = (
          base_name.removesuffix(variant_suffix)
          if base_name.endswith(variant_suffix)
          else base_name
      )

      def _lookup_shape_bound(prefix: str, default: int) -> int:
        for candidate in (name, base_name, unqualified_base):
          bound = self.gen.bounds.get(f'{prefix}({candidate}.shape)')
          if bound is not None:
            return bound
        return default

      rank_path = f'len({name}.shape)'
      rank_bound = _lookup_shape_bound('len', self.max_rank)
      rank_expr = z3.Length(shape_seq)
      rank_bounds = (0, rank_bound)
      self._emit(
          rank_path,
          VariableKind.TENSOR_RANK,
          rank_expr,
          rank_guards,
          None,
          rank_bounds,
          rank_gates,
      )
      dim_max = _lookup_shape_bound('max', clover_utils.INT64_MAX)
      dim_bounds = (0, dim_max)
      for i in range(rank_bound):
        dim_expr = z3_utils.seq_nth(shape_seq, i)
        dim_guards = (*rank_guards, rank_expr > i)
        self._emit(
            f'{name}.shape[{i}]',
            VariableKind.TENSOR_DIM,
            dim_expr,
            dim_guards,
            None,
            dim_bounds,
            (*rank_gates, (rank_path, i)),
        )
    if t_type.has_member('element_type'):
      elem_type_expr = getattr(expr.members, 'element_type')
      elem_dtypes = self._dtypes
      exclude_quantized = (
          is_supertype and t_sort is not None
      ) or t_type.mnemonic() == 'shaped'
      if exclude_quantized:
        # `mlir_bridge` renders non-tensor `shaped` values as `memref<...>`,
        # which rejects MLIR `QuantizedType` (`MemRefElementTypeInterface`).
        # Exclude `Quantized` on non-tensor `shaped` under both positive and
        # negative sampling (`restrict_elem_types_to_declared=False`).
        has_subtag = is_supertype and emit_subtag and t_sort is not None
        if has_subtag:
          non_tensor_guards = (
              *guards,
              z3_utils.get_subtag(t_sort, expr) == t_sort.direct_type_id,
          )
        else:
          non_tensor_guards = guards
        self._shaped_axioms.append(
            _guard_and(
                non_tensor_guards,
                z3.Not(z3_types.TypeMetaSort.is_Quantized(elem_type_expr)),
            )
        )
        if not has_subtag and self._non_quantized_dtypes:
          elem_dtypes = self._non_quantized_dtypes
      self._emit(
          f'{name}.element_type',
          VariableKind.TENSOR_ELEM_TYPE,
          elem_type_expr,
          guards,
          elem_dtypes,
          gate_conditions=gate_conditions,
      )

  def build(self) -> OpSchema:
    """Builds and returns the `OpSchema` for `self.gen`."""
    op_name = self.gen.target_op_name or ''
    for idx, arg in enumerate(self.gen.inputs):
      resolved = _resolve_type(self.gen, arg.clover_type)
      arg_name = arg.expr.decl().name() if z3.is_app(arg.expr) else f'arg{idx}'
      if (
          idx == 0
          and isinstance(resolved, types_mod.StructType)
          and not domain.is_value_struct(resolved)
      ):
        if not op_name:
          op_name = resolved.mnemonic()
        enclosing = frozenset({resolved.mnemonic()})
        for m_name, m_type in resolved.transitive_members().items():
          self._visit(
              m_name,
              getattr(arg.expr.members, m_name),
              m_type,
              (),
              (),
              enclosing,
          )
      else:
        self._visit(arg_name, arg.expr, arg.clover_type, (), (), frozenset())
    return OpSchema(
        op_name=op_name,
        by_path=self.by_path,
        runtime_tag_axioms=tuple(self._runtime_tag_axioms),
        shaped_axioms=tuple(self._shaped_axioms),
    )


def _collect_attr_type_metadata(
    gen: z3_emitter_lib.Z3InputGenerator,
    model: z3.ModelRef,
    sorts: list[Any],
    path: str,
    expr: Any,
    c_type: types_mod.Type,
    out: dict[str, Any],
    enclosing_structs: frozenset[str],
) -> None:
  """Populates `<path>.type` entries in `out` for active `AttributeType`s."""
  resolved = _resolve_type(gen, c_type)
  match resolved:
    case types_mod.OptionalType():
      opt = domain.get_or_create_sort_for_type(gen, resolved)
      if not z3.is_true(model.eval(opt.is_some(expr), model_completion=True)):
        return
      inner_resolved = _resolve_type(gen, resolved.inner_type)
      inner_path = (
          f'{path}.val'
          if isinstance(inner_resolved, types_mod.OptionalType)
          else path
      )
      _collect_attr_type_metadata(
          gen,
          model,
          sorts,
          inner_path,
          opt.val(expr),
          resolved.inner_type,
          out,
          enclosing_structs,
      )
    case types_mod.AttributeType():
      out[f'{path}.type'] = z3_utils.deconstruct_val(
          gen.attr_type_fn(expr), model, gen.opaque_runtime_sort, sorts
      )
    case types_mod.StructType():
      struct_name = resolved.mnemonic()
      if domain.is_value_struct(resolved) or struct_name in enclosing_structs:
        return
      next_enclosing = enclosing_structs | {struct_name}
      for m_name, m_type in resolved.transitive_members().items():
        _collect_attr_type_metadata(
            gen,
            model,
            sorts,
            f'{path}.{m_name}',
            getattr(expr.members, m_name),
            m_type,
            out,
            next_enclosing,
        )
    case types_mod.ListType():
      len_val = model.eval(z3.Length(expr), model_completion=True)
      if not z3.is_int_value(len_val):
        return
      for i in range(len_val.as_long()):
        _collect_attr_type_metadata(
            gen,
            model,
            sorts,
            f'{path}[{i}]',
            z3_utils.seq_nth(expr, i),
            resolved.element_type,
            out,
            enclosing_structs,
        )


def _eval_variable(
    gen: z3_emitter_lib.Z3InputGenerator, model: z3.ModelRef, var: Variable
) -> Any:
  """Evaluates a single `Variable` against `model`."""
  if var.kind == VariableKind.FLOAT:
    return _eval_z3_real(model, var.z3_expr)
  sorts = list(gen.clover_to_z3_sort.values())
  raw = z3_utils.deconstruct_val(
      var.z3_expr, model, gen.opaque_runtime_sort, sorts
  )
  match var.kind:
    case (
        VariableKind.BOOL
        | VariableKind.OPTIONAL_IS_SOME
        | VariableKind.TENSOR_IS_RANKED
    ):
      return bool(raw)
    case (
        VariableKind.INTEGER
        | VariableKind.SEQUENCE_LEN
        | VariableKind.TENSOR_DIM
        | VariableKind.TENSOR_RANK
    ):
      return int(raw)
    case (
        VariableKind.ENUM | VariableKind.STRING | VariableKind.TENSOR_ELEM_TYPE
    ):
      return str(raw)
    case _:
      raise ValueError(f'Unhandled VariableKind: {var.kind}')


def _eval_z3_real(model: z3.ModelRef, expr: Any) -> float:
  """Evaluates a Z3 `RealSort` expression to an exact-rational `_ExactReal`."""
  val = model.eval(expr, model_completion=True)
  if isinstance(val, z3.RatNumRef):
    return _ExactReal(val.as_fraction())
  if isinstance(val, z3.AlgebraicNumRef):
    return _ExactReal(val.approx(_ALGEBRAIC_REAL_PRECISION).as_fraction())
  return _ExactReal(fractions.Fraction(0))


def _guard_and(guards: tuple[z3.BoolRef, ...], body: Any) -> z3.BoolRef:
  """Wraps `body` in `z3.Implies(z3.And(*guards), body)` when `guards` exist."""
  return z3.Implies(z3.And(*guards), body) if guards else body


def _is_concrete_element_type(
    gen: z3_emitter_lib.Z3InputGenerator, c_type: types_mod.Type
) -> bool:
  """Returns True if `c_type` resolves to a concrete MLIR element type."""
  return is_concrete_element_type(_resolve_type(gen, c_type))


def _resolve_type(
    gen: z3_emitter_lib.Z3InputGenerator, c_type: types_mod.Type
) -> types_mod.Type:
  """Resolves `TypeRef` chains against `gen.name_to_clover_type`."""
  while isinstance(c_type, types_mod.TypeRef):
    target = gen.name_to_clover_type.get(c_type.name_val)
    if target is None:
      break
    c_type = target
  return c_type


def _type_str_to_z3(
    gen: z3_emitter_lib.Z3InputGenerator, type_str: str
) -> z3.ExprRef:
  """Converts a Clover type string back into a Z3 `TypeMetaSort` expression."""
  return z3_types.type_meta_str_to_z3(
      gen.type_meta_sort,
      type_str,
      name_to_clover_type=gen.name_to_clover_type,
      clover_to_z3_sort=gen.clover_to_z3_sort,
  )


def _val_to_z3_eq(
    gen: z3_emitter_lib.Z3InputGenerator, expr: Any, py_val: Any
) -> z3.BoolRef:
  """Converts a Python value into `expr == z3_val` based on `expr.sort()`."""
  if z3.is_int(expr):
    return expr == z3.IntVal(int(py_val))
  if z3.is_bool(expr):
    return expr == z3.BoolVal(bool(py_val))
  if z3.is_real(expr):
    if isinstance(py_val, bool):
      raise ValueError(f'Expected real value, got bool: {py_val!r}')
    frac = getattr(
        py_val,
        'fraction',
        py_val if isinstance(py_val, fractions.Fraction) else None,
    )
    if isinstance(frac, fractions.Fraction):
      return expr == z3.Q(frac.numerator, frac.denominator)
    float_val = float(py_val)
    if not math.isfinite(float_val):
      raise ValueError(f'Expected finite float for RealSort, got {py_val!r}')
    return expr == z3.RealVal(float_val)
  if z3.is_string(expr):
    return expr == z3.StringVal(str(py_val))
  sort = expr.sort()
  if str(sort) == 'TypeMeta':
    return expr == _type_str_to_z3(gen, str(py_val))
  if isinstance(sort, z3.DatatypeSortRef):
    for idx in range(sort.num_constructors()):
      ctor = sort.constructor(idx)
      if ctor.name() == str(py_val) and ctor.arity() == 0:
        return expr == ctor()
  raise ValueError(f'Unsupported sort for constraint: {sort} / {py_val!r}')


def add_domain_axioms(
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: OpSchema,
    *,
    static_shapes_only: bool = False,
    min_dim: int | None = None,
    max_dim: int | None = None,
    max_tensor_size: int | None = None,
    enforce_constant_element_count: bool = True,
    restrict_elem_types_to_declared: bool = True,
) -> None:
  """Adds evaluation-time rank, sequence, and shape axioms to `gen.solver`.

  Args:
    gen: The generator whose solver receives the axioms.
    schema: The schema whose variables are constrained.
    static_shapes_only: Whether tensor dimensions must be static.
    min_dim: Optional lower bound on static tensor dimensions.
    max_dim: Optional upper bound on static tensor dimensions.
    max_tensor_size: Optional upper bound on static tensor element counts.
    enforce_constant_element_count: Whether constant operand element counts must
      match their sampled shapes.
    restrict_elem_types_to_declared: Whether TypeMeta variables with
      `enum_values` are restricted to those declared dtypes. Negative
      (assertion-violating) sampling sets this to `False` so that element-type
      constraints can be violated with dtypes outside the declared set; Any and
      NoneType remain excluded, and String is excluded unless `allow_string` is
      `True`.
  """
  if schema.runtime_tag_axioms:
    gen.solver.add(*schema.runtime_tag_axioms)
  if schema.shaped_axioms:
    gen.solver.add(*schema.shaped_axioms)
  dyn_val = z3.IntVal(clover_utils.DYNAMIC_DIM)
  dyn_unit = z3.Unit(dyn_val)

  # Asserting both >= low and <= high covers both struct attributes and
  # constant_int_N / constant_ints_N variables keyed by their canonical
  # schema paths.
  def _add_int_bounds_axiom(v: Variable) -> None:
    """Adds tightened bounds axioms for an integer variable."""
    if v.int_bounds is None or not z3.is_int(v.z3_expr):
      return
    low, high = v.int_bounds
    in_bounds = z3.And(v.z3_expr >= low, v.z3_expr <= high)
    gen.solver.add(_guard_and(v.guards, in_bounds))

  def _add_type_meta_axiom(v: Variable) -> None:
    """Restricts TypeMeta variables to concrete declared dtypes."""
    tm = z3_types.TypeMetaSort
    if not restrict_elem_types_to_declared:
      any_sign = z3_types.signedness_map['AnySign']
      inner = tm.complex_element_type(v.z3_expr)

      def _concrete_int(
          e: Any, widths: tuple[int, ...] = _CONSTANT_OPERAND_INT_WIDTHS
      ) -> z3.BoolRef:
        return z3.And(
            tm.signed(e) != any_sign,
            z3.Or(*(tm.width(e) == w for w in widths)),
        )

      def _concrete_compound_int(
          e: Any, widths: tuple[int, ...] = _CONSTANT_OPERAND_INT_WIDTHS
      ) -> z3.BoolRef:
        return z3.Or(
            _concrete_int(e, widths),
            z3.And(
                tm.width(e) == 1,
                tm.signed(e) == z3_types.signedness_map['Signless'],
            ),
        )

      disallowed = [
          v.z3_expr != tm.Any,
          v.z3_expr != tm.Float(z3_types.float_format_map['ANY']),
          v.z3_expr != tm.NoneType,
          z3.Not(tm.is_List(v.z3_expr)),
          z3.Not(tm.is_Nominal(v.z3_expr)),
      ]
      if not v.allow_string:
        disallowed.append(v.z3_expr != tm.String)

      if v.allow_parameterized_quantized:
        q_storage = tm.storage_type(v.z3_expr)
        q_expr = tm.expressed_type(v.z3_expr)
        # Allow both signless (`iN`) and signed (`siN`) storage so negative
        # sampling can satisfy `Quantized(i8, None)` specs; MLIR's quant
        # parser interprets `iN` as signed. For 1-bit storage,
        # `_concrete_compound_int` admits only signless `i1` (not `si1`/`ui1`).
        quant_axiom = z3.Implies(
            tm.is_Quantized(v.z3_expr),
            z3.Or(
                v.z3_expr == tm.Quantized(tm.Any, tm.Any),
                z3.And(
                    tm.is_Integer(q_storage),
                    _concrete_compound_int(
                        q_storage, _QUANT_STORAGE_INT_WIDTHS
                    ),
                    z3.Or(*(
                        q_expr == tm.Float(z3_types.float_format_map[f])
                        for f in _QUANT_EXPRESSED_FLOAT_FORMATS
                    )),
                ),
            ),
        )
      else:
        quant_axiom = z3.Implies(
            tm.is_Quantized(v.z3_expr),
            v.z3_expr == tm.Quantized(tm.Any, tm.Any),
        )
      general_clause = z3.And(
          *disallowed,
          z3.Implies(tm.is_Integer(v.z3_expr), _concrete_int(v.z3_expr)),
          quant_axiom,
          # MLIR `complex<T>` needs an integer or float `T`, and
          # `mlir_bridge` only renders these float formats; any other
          # inner type (nested complex, `any`, f8, ...) would print as
          # a different type than the one sampled.
          z3.Implies(
              tm.is_Complex(v.z3_expr),
              z3.Or(
                  z3.And(
                      tm.is_Integer(inner),
                      _concrete_compound_int(inner),
                  ),
                  *(
                      inner == tm.Float(z3_types.float_format_map[f])
                      for f in _COMPLEX_RENDERABLE_FLOAT_FORMATS
                  ),
              ),
          ),
      )
      excluded = (
          (tm.Any, tm.Float(z3_types.float_format_map['ANY']), tm.NoneType)
          if v.allow_string
          else (
              tm.Any,
              tm.Float(z3_types.float_format_map['ANY']),
              tm.NoneType,
              tm.String,
          )
      )
      # Relies on `v.enum_values` already being valid and renderable; this
      # keeps concrete types outside `general_clause` (e.g. `i128`, `si1`/`ui1`)
      # satisfiable during negative sampling.
      explicit_enum_eqs = [
          v.z3_expr == tm_expr
          for val in v.enum_values or ()
          if not any(
              (tm_expr := _type_str_to_z3(gen, str(val))).eq(ex)
              for ex in excluded
          )
          and not z3.is_true(z3.simplify(tm.is_List(tm_expr)))
          and not z3.is_true(z3.simplify(tm.is_Nominal(tm_expr)))
      ]
      axiom = (
          z3.Or(general_clause, *explicit_enum_eqs)
          if explicit_enum_eqs
          else general_clause
      )
      gen.solver.add(_guard_and(v.guards, axiom))
      return
    excluded = (
        (tm.Any, tm.NoneType)
        if v.allow_string
        else (tm.Any, tm.NoneType, tm.String)
    )
    allowed = [
        v.z3_expr == tm_expr
        for val in v.enum_values or ()
        if not any(
            (tm_expr := _type_str_to_z3(gen, str(val))).eq(ex)
            for ex in excluded
        )
    ]
    if not allowed:
      raise ValueError(
          'No concrete element types available for TypeMeta variable'
          f' {v.path!r}'
      )
    gen.solver.add(_guard_and(v.guards, z3.Or(*allowed)))

  for var in schema.variables:
    match var.kind:
      case VariableKind.SEQUENCE_LEN:
        if var.int_bounds is not None:
          seq_min, seq_max = var.int_bounds
          gen.solver.add(
              _guard_and(
                  var.guards,
                  z3.And(var.z3_expr >= seq_min, var.z3_expr <= seq_max),
              )
          )
      case VariableKind.TENSOR_IS_RANKED:
        if static_shapes_only:
          gen.solver.add(
              _guard_and(var.guards, var.z3_expr == z3.BoolVal(True))
          )
      case VariableKind.TENSOR_RANK:
        if var.int_bounds is not None:
          rank_min, rank_max = var.int_bounds
          gen.solver.add(
              _guard_and(
                  var.guards,
                  z3.And(var.z3_expr >= rank_min, var.z3_expr <= rank_max),
              )
          )
          if (
              var.path.startswith('len(')
              and var.path.endswith(')')
              and z3.is_app_of(var.z3_expr, z3.Z3_OP_SEQ_LENGTH)
          ):
            shape_path = var.path[4:-1]
            shape_seq = var.z3_expr.arg(0)
            dim_exprs: list[Any] = []
            for i in range(rank_max):
              dim_var = schema.by_path.get(f'{shape_path}[{i}]')
              if dim_var is not None:
                dim_exprs.append(dim_var.z3_expr)
              else:
                dim_exprs.append(z3_utils.seq_nth(shape_seq, i))
            for r in range(rank_min, rank_max + 1):
              rank_guards = (*var.guards, var.z3_expr == r)
              dims = dim_exprs[:r]
              any_d = z3.Or(*[d == dyn_val for d in dims]) if r else False
              gen.solver.add(
                  _guard_and(
                      rank_guards, z3.Contains(shape_seq, dyn_unit) == any_d
                  )
              )
              # When `max_dim**r <= max_tensor_size`, per-dimension `d <=
              # max_dim` caps already guarantee `prod(dims) <= max_tensor_size`
              # (and `min_dim` guarantees `prod >= 1`), so omitting the
              # nonlinear product clause avoids unnecessary Z3 NIA overhead
              # without weakening the domain.
              if (
                  max_tensor_size is not None
                  and r >= 1
                  and (max_dim is None or (max_dim**r) > max_tensor_size)
              ):
                non_dyn_guards = (
                    ()
                    if static_shapes_only
                    else tuple(d != dyn_val for d in dims)
                )
                prod = functools.reduce(lambda a, b: a * b, dims)
                lo = (
                    prod >= 1
                    if (min_dim is not None and min_dim >= 1)
                    else True
                )
                gen.solver.add(
                    _guard_and(
                        (*rank_guards, *non_dyn_guards),
                        z3.And(lo, prod <= max_tensor_size),
                    )
                )
      case VariableKind.TENSOR_DIM:
        if static_shapes_only:
          gen.solver.add(_guard_and(var.guards, var.z3_expr >= 0))
        else:
          gen.solver.add(
              _guard_and(
                  var.guards,
                  z3.Or(var.z3_expr >= 0, var.z3_expr == dyn_val),
              )
          )
        dim_guards = (
            var.guards
            if static_shapes_only
            else (*var.guards, var.z3_expr != dyn_val)
        )
        dim_low = var.int_bounds[0] if var.int_bounds is not None else 0
        if min_dim is not None:
          dim_low = max(dim_low, min_dim)
        if dim_low > 0:
          gen.solver.add(_guard_and(dim_guards, var.z3_expr >= dim_low))
        dim_high = var.int_bounds[1] if var.int_bounds is not None else None
        if max_dim is not None:
          dim_high = max_dim if dim_high is None else min(dim_high, max_dim)
        if dim_high is not None:
          gen.solver.add(_guard_and(dim_guards, var.z3_expr <= dim_high))
      case VariableKind.INTEGER:
        _add_int_bounds_axiom(var)
        if var.path.startswith(('constant_int_', 'constant_ints_')):
          gen.solver.add(
              _guard_and(
                  var.guards,
                  z3.And(var.z3_expr >= -2147483648, var.z3_expr <= 2147483647),
              )
          )
      case (
          VariableKind.BOOL
          | VariableKind.ENUM
          | VariableKind.FLOAT
          | VariableKind.STRING
      ):
        continue
      case VariableKind.TENSOR_ELEM_TYPE:
        _add_type_meta_axiom(var)
      case VariableKind.OPTIONAL_IS_SOME:
        continue
      case _:
        raise ValueError(f'Unhandled VariableKind: {var.kind}')

  _add_constant_operand_axioms(
      gen,
      schema,
      dyn_val=dyn_val,
      enforce_constant_element_count=enforce_constant_element_count,
  )


def _add_constant_shape_axioms(
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: OpSchema,
    *,
    is_some_expr: Any,
    member_name: str,
    dyn_val: z3.ArithRef,
    tensor_prefix: str | None = None,
) -> tuple[Any, int] | None:
  """Constrains an active constant's member tensor to be present, ranked, static."""
  prefix = tensor_prefix if tensor_prefix is not None else member_name
  member_is_some_path = f'{member_name}.is_some'
  if member_is_some_path in schema.by_path:
    gen.solver.add(
        z3.Implies(
            is_some_expr,
            schema.by_path[member_is_some_path].z3_expr == z3.BoolVal(True),
        )
    )

  is_ranked_path = f'{prefix}.is_ranked'
  if is_ranked_path in schema.by_path:
    gen.solver.add(
        z3.Implies(
            is_some_expr,
            schema.by_path[is_ranked_path].z3_expr == z3.BoolVal(True),
        )
    )

  rank_path = f'len({prefix}.shape)'
  if rank_path not in schema.by_path:
    return None
  rank_var = schema.by_path[rank_path]
  rank_expr = rank_var.z3_expr
  rank_max = rank_var.int_bounds[1] if rank_var.int_bounds is not None else 4
  gen.solver.add(
      z3.Implies(
          is_some_expr,
          z3.And(rank_expr >= 0, rank_expr <= rank_max),
      )
  )
  for i in range(rank_max):
    dim_path = f'{prefix}.shape[{i}]'
    if dim_path in schema.by_path:
      dim_expr = schema.by_path[dim_path].z3_expr
      gen.solver.add(
          z3.Implies(
              z3.And(is_some_expr, rank_expr > i),
              dim_expr != dyn_val,
          )
      )
  return rank_expr, rank_max


def _add_constant_element_count_axioms(
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: OpSchema,
    *,
    const_var_name: str,
    source: z3_types.ConstantOperandSource,
    is_some_expr: Any,
    member_name: str,
    rank_expr: Any,
    rank_max: int,
    enforce_constant_element_count: bool,
) -> None:
  """Constrains constant tensor element counts against static shape products."""
  match source.kind:
    case z3_types.ConstantOperandKind.INT:
      for r in range(1, rank_max + 1):
        dim_exprs = [
            schema.by_path[f'{member_name}.shape[{i}]'].z3_expr
            for i in range(r)
            if f'{member_name}.shape[{i}]' in schema.by_path
        ]
        if len(dim_exprs) == r:
          prod = functools.reduce(lambda a, b: a * b, dim_exprs)
          gen.solver.add(
              z3.Implies(
                  z3.And(is_some_expr, rank_expr == r),
                  prod >= 1,
              )
          )
    case z3_types.ConstantOperandKind.INTS:
      if not enforce_constant_element_count:
        return
      const_len_path = f'len({const_var_name})'
      if const_len_path not in schema.by_path:
        return
      const_len_expr = schema.by_path[const_len_path].z3_expr
      for r in range(0, rank_max + 1):
        dim_exprs = [
            schema.by_path[f'{member_name}.shape[{i}]'].z3_expr
            for i in range(r)
            if f'{member_name}.shape[{i}]' in schema.by_path
        ]
        if len(dim_exprs) == r:
          prod = (
              functools.reduce(lambda a, b: a * b, dim_exprs)
              if r >= 1
              else z3.IntVal(1)
          )
          gen.solver.add(
              z3.Implies(
                  z3.And(is_some_expr, rank_expr == r),
                  const_len_expr == prod,
              )
          )
    case _:
      raise ValueError(f'Unhandled ConstantOperandKind: {source.kind}')


def _add_constant_elem_type_axioms(
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: OpSchema,
    *,
    const_var_name: str,
    source: z3_types.ConstantOperandSource,
    is_some_expr: Any,
    member_name: str,
) -> None:
  """Constrains constant operand dtypes to signless ints fitting sampled values."""
  elem_type_path = f'{member_name}.element_type'
  if elem_type_path not in schema.by_path:
    return
  elem_type_expr = schema.by_path[elem_type_path].z3_expr
  tm = z3_types.TypeMetaSort
  signless = z3_types.signedness_map['Signless']
  width_expr = tm.width(elem_type_expr)
  gen.solver.add(
      z3.Implies(
          is_some_expr,
          z3.And(
              tm.is_Integer(elem_type_expr),
              tm.signed(elem_type_expr) == signless,
              z3.Or(*(width_expr == w for w in _CONSTANT_OPERAND_INT_WIDTHS)),
          ),
      )
  )
  match source.kind:
    case z3_types.ConstantOperandKind.INTS:
      prefix = f'{const_var_name}['
      const_vars = [
          v for k, v in schema.by_path.items() if k.startswith(prefix)
      ]
    case z3_types.ConstantOperandKind.INT:
      const_vars = (
          [schema.by_path[const_var_name]]
          if const_var_name in schema.by_path
          else []
      )
    case _:
      raise ValueError(f'Unhandled ConstantOperandKind: {source.kind}')
  for w in _CONSTANT_OPERAND_INT_WIDTHS:
    if w >= 32:
      continue
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    for cv in const_vars:
      gen.solver.add(
          _guard_and(
              (*cv.guards, width_expr == w),
              z3.And(cv.z3_expr >= lo, cv.z3_expr <= hi),
          )
      )


def _add_constant_operand_axioms(
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: OpSchema,
    *,
    dyn_val: z3.ArithRef,
    enforce_constant_element_count: bool,
) -> None:
  """Constrains each tensor that feeds a `clover.constant_int(s)` call.

  When the constant operand is present (`<constant>.is_some`), its tensor
  member must be present (if optional), ranked, have static active dimensions,
  and have a signless integer element type (`i2`, `i4`, `i8`, `i16`, `i32`, or
  `i64`) whose signed range holds every sampled constant element
  (`arith.constant` rejects `si*`/`ui*` and `APInt::getSExtValue()` requires
  `<= 64` bits). Scalar `constant_int` operands need a non-empty element count;
  with `enforce_constant_element_count`, `constant_ints` value lengths must
  equal the tensor's element count.

  Args:
    gen: The generator whose solver receives the axioms.
    schema: The schema holding the constant and member variables.
    dyn_val: The dynamic-dimension sentinel value.
    enforce_constant_element_count: Whether `constant_ints` lengths must match
      the product of the member tensor's dimensions.
  """
  # Static-constant schema under-approximation:
  # Constant operands (e.g. constant_int, constant_ints, tfl.pseudo_const)
  # sampled via this schema are constrained to have static shapes
  # (dim != dyn_val) and integer element types. In real MLIR / TFL IR, constant
  # operations can produce tensors with dynamic or unranked result types (e.g.
  # tensor<?x2xi32>). Verifiers guarding against such dynamic constant shapes
  # (such as tfl.PadOp asserting
  # `len(pad_vals) == 2 * len(self.input.type.shape)`) are structurally
  # unviolable under this static-constant schema and must be annotated
  # `# clover: sampler-unviolable(...)`.
  for const_var_name, source in getattr(
      gen, 'constant_operand_sources', {}
  ).items():
    member_name = source.member_name
    if member_name is None:
      continue
    is_some_path = f'{const_var_name}.is_some'
    if is_some_path not in schema.by_path:
      continue
    is_some_expr = schema.by_path[is_some_path].z3_expr
    tensor_prefix = member_name
    tensor_gate = schema.by_path.get(f'{member_name}.is_tensor')
    if tensor_gate is not None:
      gen.solver.add(
          z3.Implies(is_some_expr, tensor_gate.z3_expr == z3.BoolVal(True))
      )
      if f'{member_name}.tensor.element_type' in schema.by_path or (
          f'{member_name}.tensor.is_ranked' in schema.by_path
      ):
        tensor_prefix = f'{member_name}.tensor'
    rank_info = _add_constant_shape_axioms(
        gen,
        schema,
        is_some_expr=is_some_expr,
        member_name=member_name,
        dyn_val=dyn_val,
        tensor_prefix=tensor_prefix,
    )
    if rank_info is not None:
      rank_expr, rank_max = rank_info
      _add_constant_element_count_axioms(
          gen,
          schema,
          const_var_name=const_var_name,
          source=source,
          is_some_expr=is_some_expr,
          member_name=tensor_prefix,
          rank_expr=rank_expr,
          rank_max=rank_max,
          enforce_constant_element_count=enforce_constant_element_count,
      )
    _add_constant_elem_type_axioms(
        gen,
        schema,
        const_var_name=const_var_name,
        source=source,
        is_some_expr=is_some_expr,
        member_name=tensor_prefix,
    )


def assignment_to_z3_constraints(
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: OpSchema,
    assignment: Mapping[str, Any],
) -> list[z3.BoolRef]:
  """Translates a partial or full flat variable assignment into Z3 assertions."""
  constraints: list[z3.BoolRef] = []
  for var in schema.variables:
    if var.path not in assignment or is_structural_gate_inactive(
        var, assignment
    ):
      continue
    if (py_val := assignment[var.path]) is None:
      continue
    constraints.append(variable_value_to_z3(gen, var, py_val))
  return constraints


def build_schema(
    gen: z3_emitter_lib.Z3InputGenerator,
    *,
    allowed_elem_types: Sequence[ElementType] | None = None,
    allow_runtime_scalars: bool = False,
    max_rank: int = DEFAULT_MAX_RANK,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
) -> OpSchema:
  """Builds the causal `OpSchema` for `gen`.

  Args:
    gen: The Z3 input generator whose inputs define the schema.
    allowed_elem_types: Optional sequence of concrete Clover element types
      (`BoolType`, `FloatType`, `IntegerType`, `ComplexType`, `QuantizedType`)
      overriding the default element-type domain discovered from `gen`. When
      `None`, uses the concrete element types registered on `gen`.
    allow_runtime_scalars: Whether `!clover.value<!clover.runtime_type>` inputs
      may also sample untagged scalar types (via `<name>.is_scalar` /
      `<name>.type`) in addition to registered runtime structs. Defaults to
      `False` so tensor/shaped op samplers and optional `none` operands (where
      `none` is not modeled as a scalar tag) do not emit bare scalar types.
    max_rank: Upper bound on tensor ranks represented in the schema.
    max_seq_len: Upper bound on sequence lengths represented in the schema.

  Returns:
    The constructed `OpSchema` with variables in causal topological order.
  """
  return _SchemaBuilder(
      gen,
      max_rank=max_rank,
      max_seq_len=max_seq_len,
      allowed_elem_types=allowed_elem_types,
      allow_runtime_scalars=allow_runtime_scalars,
  ).build()


def extract_flat_assignment(
    gen: z3_emitter_lib.Z3InputGenerator, schema: OpSchema, model: z3.ModelRef
) -> dict[str, Any]:
  """Evaluates every schema variable against a Z3 model into a flat dict."""
  assignment: dict[str, Any] = {}
  for var in schema.variables:
    inactive = is_structural_gate_inactive(var, assignment)
    assignment[var.path] = None if inactive else _eval_variable(gen, model, var)
  return assignment


def is_structural_gate_inactive(
    var: Variable, prefix: Mapping[str, Any]
) -> bool:
  """Returns True if an earlier assignment in `prefix` deactivates `var`."""
  for gate_path, req in var.gate_conditions:
    if (val := prefix.get(gate_path)) is None:
      continue
    if isinstance(req, bool):
      if bool(val) != req:
        return True
    elif int(val) <= req:
      return True
  return False


def sample_to_dict(
    gen: z3_emitter_lib.Z3InputGenerator, model: z3.ModelRef
) -> dict[str, Any]:
  """Extracts a structured sample dictionary for `gen` from `model`."""
  if not gen.inputs:
    return {}
  sorts = list(gen.clover_to_z3_sort.values())

  def _lookup_runtime_type(expr: Any) -> Any:
    return gen.wrapped_runtime_type_meta(
        expr, create_if_missing=False, emit_axiom=False
    )

  sample: dict[str, Any] = {}
  for idx, arg in enumerate(gen.inputs):
    resolved = _resolve_type(gen, arg.clover_type)
    arg_name = arg.expr.decl().name() if z3.is_app(arg.expr) else f'arg{idx}'
    if (
        idx == 0
        and isinstance(resolved, types_mod.StructType)
        and not domain.is_value_struct(resolved)
    ):
      enclosing = frozenset({resolved.mnemonic()})
      for m_name, m_type in resolved.transitive_members().items():
        m_expr = getattr(arg.expr.members, m_name)
        sample[m_name] = z3_utils.deconstruct_val(
            m_expr,
            model,
            gen.opaque_runtime_sort,
            sorts,
            runtime_value_type_fn=_lookup_runtime_type,
        )
        _collect_attr_type_metadata(
            gen, model, sorts, m_name, m_expr, m_type, sample, enclosing
        )
    else:
      sample.setdefault(
          arg_name,
          z3_utils.deconstruct_val(
              arg.expr,
              model,
              gen.opaque_runtime_sort,
              sorts,
              runtime_value_type_fn=_lookup_runtime_type,
          ),
      )
      _collect_attr_type_metadata(
          gen,
          model,
          sorts,
          arg_name,
          arg.expr,
          arg.clover_type,
          sample,
          frozenset(),
      )
  return sample


def variable_value_to_z3(
    gen: z3_emitter_lib.Z3InputGenerator, var: Variable, py_val: Any
) -> z3.BoolRef:
  """Translates a concrete value `py_val` for `var` into a guarded Z3 clause."""
  match var.kind:
    case (
        VariableKind.BOOL
        | VariableKind.OPTIONAL_IS_SOME
        | VariableKind.TENSOR_IS_RANKED
    ):
      eq = var.z3_expr == z3.BoolVal(bool(py_val))
    case (
        VariableKind.INTEGER
        | VariableKind.SEQUENCE_LEN
        | VariableKind.TENSOR_RANK
    ):
      eq = var.z3_expr == z3.IntVal(int(py_val))
    case VariableKind.TENSOR_DIM:
      is_dyn = py_val == clover_utils.DYNAMIC_DIM_MARKER
      dim_val = clover_utils.DYNAMIC_DIM if is_dyn else int(py_val)
      eq = var.z3_expr == z3.IntVal(dim_val)
    case VariableKind.TENSOR_ELEM_TYPE:
      eq = _val_to_z3_eq(
          gen,
          var.z3_expr,
          resolve_element_type_str(str(py_val), var.enum_values),
      )
    case VariableKind.ENUM | VariableKind.FLOAT | VariableKind.STRING:
      eq = _val_to_z3_eq(gen, var.z3_expr, py_val)
    case _:
      raise ValueError(f'Unhandled VariableKind: {var.kind}')
  return _guard_and(var.guards, eq)
