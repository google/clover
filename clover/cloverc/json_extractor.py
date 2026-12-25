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

"""Functions to extract data from the JSON schema."""

# This whole file is not...lovely and is definitely incomplete, but madness lies
# on the path of doing this all at once. Baby steps...

import abc
import dataclasses
import graphlib
import re
from typing import Any, override
import warnings

from absl import logging
from clover import clover_ops
from clover import types as types_mod
from clover import utils
from clover.cloverc import scope as scope_mod
from mlir import ir

_LLVM_ARRAY_REF_RE = re.compile(r'::llvm::ArrayRef<(.+)>')
# Template for the C++ equality check emitted by TableGen's `TFL_AnyStrAttrOf`
# (joined by `' || '` in the attribute's `predicate.predExpr`).
_STRING_ENUM_EQ_TEMPLATE = (
    'llvm::cast<StringAttr>($_self).getValue() == "{value}"'
)
_SUMMARY_PREFIX = 'string attribute whose value is '


def _canonicalize_pred_expr(expr: str) -> str:
  """Drops all whitespace and parentheses from a C++ predicate string."""
  return ''.join(ch for ch in expr if not ch.isspace() and ch not in '()')


# C++ getter return types of `Variadic<...>` operands and results, recorded as
# the `cpp_type` of their `list[...]` op struct members.
OPERAND_RANGE_CPP_TYPE = '::mlir::Operation::operand_range'
RESULT_RANGE_CPP_TYPE = '::mlir::Operation::result_range'
# C++ getter return type of `Optional<...>` operands and results (null when
# absent), recorded as the `cpp_type` of their `optional[...]` op struct
# members.
OPTIONAL_VALUE_CPP_TYPE = '::mlir::Value'


def _wrap_ssa_value_type(
    clover_type: types_mod.Type | None,
    *,
    is_variadic: bool = False,
    wrap_all: bool = False,
) -> types_mod.Type | None:
  """Wraps SSA operand/result types in `ValueType`.

  Args:
    clover_type: Resolved Clover type, or None if unresolved.
    is_variadic: Whether to wrap elements inside an outer `ListType`.
    wrap_all: Temporary migration flag. When False, leaves `tensor`/`shaped`
      structs and `RuntimeType` unwrapped for callers not yet migrated to
      `.type` member access. When True, wraps every SSA operand/result type.

  Returns:
    The `ValueType`-wrapped Clover type, or None if `clover_type` is None.
  """
  if clover_type is None:
    return None
  if isinstance(clover_type, types_mod.OptionalType):
    wrapped = _wrap_ssa_value_type(
        clover_type.inner_type, is_variadic=is_variadic, wrap_all=wrap_all
    )
    return types_mod.OptionalType(wrapped) if wrapped is not None else None
  if is_variadic and isinstance(clover_type, types_mod.ListType):
    wrapped = _wrap_ssa_value_type(clover_type.element_type, wrap_all=wrap_all)
    return types_mod.ListType(wrapped) if wrapped is not None else None
  if isinstance(clover_type, types_mod.ValueType):
    return clover_type
  if not wrap_all and (
      isinstance(clover_type, types_mod.RuntimeType)
      or types_mod.is_shaped_struct(clover_type)
  ):
    return clover_type
  return types_mod.ValueType(clover_type)


class Record(abc.ABC):
  """Base class for records extracted from the JSON schema."""

  def __init__(self, json_name: str, cpp_name: str):
    self.json_name = json_name
    self.cpp_name = cpp_name

  @abc.abstractmethod
  def get_dependencies(self) -> set[str]:
    pass


class AttrRecord(Record):
  """Holds data extracted from the JSON record for an attribute."""

  def __init__(self, json_name: str, cpp_name: str, value_type: str):
    super().__init__(json_name, cpp_name)
    self.value_type = value_type

  @override
  def get_dependencies(self) -> set[str]:
    return set([self.value_type])


@dataclasses.dataclass
class EnumValue:
  """Represents a single value of an enum."""

  name: str
  value: int


class EnumRecord(Record):
  """Holds data extracted from the JSON record for an enum."""

  def __init__(self, json_name: str, cpp_name: str, values: list[EnumValue]):
    super().__init__(json_name, cpp_name)
    self.values = values

  @override
  def get_dependencies(self) -> set[str]:
    return set()


@dataclasses.dataclass
class OpArg:
  """Represents an argument to an Op: its name and type."""

  name: str
  type: str


class OpRecord(Record):
  """Holds data extracted from the JSON record for an Op."""

  def __init__(
      self,
      json_name: str,
      cpp_name: str,
      args: list[OpArg],
      results: list[OpArg],
      op_name: str | None = None,
  ):
    super().__init__(json_name, cpp_name)
    self.args = args
    self.results = results
    self.op_name = op_name

  # This requires mapping through attr types.
  @override
  def get_dependencies(self) -> set[str]:
    deps = set()
    for arg in self.args:
      deps.add(arg.type)
    for result in self.results:
      deps.add(result.type)
    return deps


@dataclasses.dataclass
class OdsMemberSpec:
  """Extracted metadata for an ODS op member."""

  attr_summary: str = ''
  clover_type: types_mod.Type | None = None
  constraint_expr: str = ''
  constraint_summary: str = ''
  cpp_type: str = ''
  is_attr: bool = False
  is_optional: bool = False
  is_variadic: bool = False
  name: str = ''
  ods_operand_index: int | None = None
  ods_result_index: int | None = None


@dataclasses.dataclass
class OdsOpSpec:
  """Extracted metadata for an ODS operation."""

  cpp_name: str
  cpp_namespace: str = ''
  has_operand_segments: bool = False
  has_result_segments: bool = False
  json_name: str = ''
  members: dict[str, OdsMemberSpec] = dataclasses.field(default_factory=dict)
  min_operands: int = 0
  min_results: int = 0
  num_operands: int = 0
  num_results: int = 0


class JsonExtractor:
  """Extracts types from a JSON schema.

  A class, instead of an entry function, because we need to keep track of a
  rather large amount of state. It's just cleaner than passing dozens of
  arguments hither and thither.

  The dialect prefix is the MLIR dialect name (TableGen `Dialect.name`). It is
  used for two things:

  - It prefixes Clover symbol names. Any `<PREFIX>_` on a TableGen op def is
    replaced: `TFL_OneHotOp` becomes `tfl.OneHotOp`.
  - It picks the `Dialect` record whose `cppNamespace` is the C++ namespace
    fallback for records that don't set their own.

  The prefix itself never appears in C++ names, and no `mlir::` is added
  implicitly. All C++ qualification comes from TableGen `cppNamespace` values.
  For example, with prefix `tfl` and `cppNamespace = "::mlir::TFL"`,
  `tfl.OneHotOp` lowers to `mlir::TFL::OneHotOp`.

  Attributes:
    schema: The TableGen JSON schema being extracted.
    scope: The scope to which extracted types are added.
    json_to_better_name: Maps TableGen JSON record names to Clover names.
    dialect_prefix: The MLIR dialect name (e.g., `'tfl'`), either provided or
      detected from `schema`.
    cpp_namespace: The normalized `cppNamespace` of the `Dialect` record named
      `dialect_prefix` (e.g., `'mlir::TFL'`), or `None` if there isn't one.
    wrap_ssa_values: Temporary migration flag controlling whether
      `tensor`/`shaped` and `RuntimeType` SSA operands/results are wrapped in
      `ValueType`.
  """

  def __init__(
      self,
      schema: dict[str, Any],
      scope: scope_mod.Scope,
      dialect_prefix: str | None = None,
      wrap_ssa_values: bool = False,
  ):
    self.schema = schema
    self.scope = scope
    self.json_to_better_name: dict[str, str] = {}
    self.dialect_prefix = dialect_prefix or self._detect_dialect_prefix()
    self.cpp_namespace = self._detect_cpp_namespace()
    self.wrap_ssa_values = wrap_ssa_values

  def _detect_dialect_prefix(self) -> str:
    """Returns the primary MLIR dialect prefix detected from `self.schema`.

    Collects the set of dialect names across all `Op` records via `opDialect`.
    If no `Op` records specify `opDialect`, falls back to `Dialect` records.

    Returns:
      The detected dialect prefix string (e.g., `'tfl'`).

    Raises:
      ValueError: If zero or multiple distinct dialects are found.
    """
    op_dialects: set[str] = set()
    for v in self.schema.values():
      if not isinstance(v, dict):
        continue
      superclasses = v.get('!superclasses', [])
      if 'Op' in superclasses and isinstance(v.get('opDialect'), dict):
        dialect_def = v['opDialect'].get('def')
        if isinstance(dialect_def, str):
          dialect_record = self.schema.get(dialect_def)
          if isinstance(dialect_record, dict) and isinstance(
              dialect_record.get('name'), str
          ):
            op_dialects.add(dialect_record['name'])
    if len(op_dialects) == 1:
      return next(iter(op_dialects))
    if len(op_dialects) > 1:
      names = ', '.join(sorted(op_dialects))
      raise ValueError(
          f'Multiple Op dialects found in schema ({names}); pass an explicit'
          ' --dialect_prefix.'
      )

    dialects = {
        v['name']
        for v in self.schema.values()
        if isinstance(v, dict)
        and 'Dialect' in v.get('!superclasses', [])
        and isinstance(v.get('name'), str)
    }
    if len(dialects) == 1:
      return next(iter(dialects))
    if len(dialects) > 1:
      names = ', '.join(sorted(dialects))
      raise ValueError(
          f'Multiple Dialects found in schema ({names}) and no Ops specify'
          ' opDialect; pass an explicit --dialect_prefix.'
      )
    raise ValueError(
        'No Dialect found in schema; pass an explicit --dialect_prefix.'
    )

  def _detect_cpp_namespace(self) -> str | None:
    """Returns the C++ namespace for `self.dialect_prefix` from `self.schema`."""
    for v in self.schema.values():
      if not isinstance(v, dict):
        continue
      if (
          'Dialect' in v.get('!superclasses', [])
          and v.get('name') == self.dialect_prefix
      ):
        cpp_ns = v.get('cppNamespace', '')
        if isinstance(cpp_ns, str):
          normalized = utils.normalize_cpp_namespace(cpp_ns)
          if normalized:
            return normalized
    return None

  def _record_cpp_namespace(self, json_name: str) -> str | None:
    """Returns normalized `cppNamespace` for `json_name` or dialect fallback."""
    record = self.schema.get(json_name)
    if isinstance(record, dict):
      cpp_ns = record.get('cppNamespace', '')
      if isinstance(cpp_ns, str):
        normalized = utils.normalize_cpp_namespace(cpp_ns)
        if normalized:
          return normalized
    return self.cpp_namespace

  def _resolve_deps_recursively(
      self, dep_name: str, record_map: dict[str, Record]
  ) -> set[str]:
    """Resolves dependencies for an attribute.

    Attributes can depend on other attributes, and we need to resolve them
    recursively to get the full dependency chain (otherwise, we'll miss some
    and things will go boom).

    For non-attrs, this just returns the name of the dependency.

    Args:
      dep_name: The name of the dependency to resolve.
      record_map: A map of record names to records.

    Returns:
      The full set of dependencies for the given attribute.
    """
    if dep_name in record_map:
      return {dep_name}
    if dep_name not in self.schema:
      return set()
    record = self.schema[dep_name]
    if isinstance(record, dict):
      superclasses = record.get('!superclasses', [])
      if any(
          attr in superclasses
          for attr in [
              'OptionalAttr',
              'DefaultValuedOptionalAttr',
              'DefaultValuedAttr',
              'ConfinedAttr',
          ]
      ):
        base_def = record.get('baseAttr', {}).get('def')
        if base_def:
          return self._resolve_deps_recursively(base_def, record_map)
    return set()

  def extract(self):
    """Driver for the JSON type extraction.

    Finds every record defined in the schema, collects those we care about (ops,
    enums, and attrs), toposorts them by dependency, and then processes them in
    order.
    """
    records: list[Record] = self._get_all_records()

    # Add all types in a toposorted order.
    record_map = {r.json_name: r for r in records}
    sorter = graphlib.TopologicalSorter()
    for record in records:
      deps = record.get_dependencies()
      resolved_deps = set()
      for d in deps:
        resolved_deps.update(self._resolve_deps_recursively(d, record_map))
      sorter.add(record.json_name, *resolved_deps)

    try:
      sorted_names = list(sorter.static_order())
    except graphlib.CycleError as e:
      raise ValueError(f'Cycle detected in records: {e}') from e

    for name in sorted_names:
      record = record_map[name]
      if isinstance(record, AttrRecord):
        self.process_attr(record)
      elif isinstance(record, EnumRecord):
        self.process_enum(record)
      elif isinstance(record, OpRecord):
        self.process_op(record)

  def _get_all_records(self) -> list[Record]:
    """Returns a list of all records in the schema."""
    records: list[Record] = []
    for key, value in self.schema.items():
      if not isinstance(value, dict) or key.startswith('!'):
        continue

      superclasses = value['!superclasses'] if '!superclasses' in value else []
      if 'EnumAttrInfo' in superclasses:
        # It just seems silly to not immediately process enums since they're
        # so trivial (and have no dependencies?), but this can be moved below
        # if it flows better.
        values = []
        element_names = [e['def'] for e in value['enumerants']]
        for element_name in element_names:
          element = self.schema[element_name]
          values.append(EnumValue(name=element['str'], value=element['value']))
        records.append(
            EnumRecord(
                json_name=key, cpp_name=value['className'], values=values
            )
        )
      elif 'EnumAttr' in superclasses:
        logging.vlog(2, f'attr: {key}')
        records.append(
            AttrRecord(
                json_name=key,
                cpp_name=self.dialect_prefix + '.' + value['cppClassName'],
                value_type=value['enum']['def'],
            )
        )
        logging.vlog(
            2,
            f'added attr {key} to records, value_type: {value["enum"]["def"]}',
        )
      elif 'Op' in superclasses:
        # Lol, OF COURSE Ops don't have a 'className' member.
        args = []
        for idx, arg in enumerate(value['arguments']['args']):
          name = arg[1] if arg[1] is not None else f'operand_{idx}'
          args.append(OpArg(name=name, type=arg[0]['def']))

        results = []
        for idx, result in enumerate(value['results']['args']):
          name = result[1] if result[1] is not None else f'result_{idx}'
          results.append(OpArg(name=name, type=result[0]['def']))

        prefix_to_strip = self.dialect_prefix.upper() + '_'
        if key.upper().startswith(prefix_to_strip):
          dsl_name = key[len(prefix_to_strip) :]
        else:
          dsl_name = key
        cpp_name = self.dialect_prefix + '.' + dsl_name
        records.append(
            OpRecord(
                json_name=key,
                cpp_name=cpp_name,
                args=args,
                results=results,
                op_name=value.get('opName'),
            )
        )

    return records

  def _flatten_pred_text(self, pred_ref: Any) -> str:
    """Recursively collects `predExpr` strings from a TableGen predicate DAG.

    Custom `ElementsAttrBase` definitions (such as a custom 2x2 padding
    attribute) set a generic `storageType = "::mlir::ElementsAttr"` and encode
    their concrete attribute class (`isa<DenseIntElementsAttr>($_self)`) and
    element-type check inside nested `CPred` / `And` records. Note that
    flattening loses logical polarity (e.g., `Not<CPred<...>>`), so callers
    should only match positive `ElementsAttrBase` type-check substrings.

    Args:
      pred_ref: A TableGen `{def: ...}` reference to a `Pred` record.

    Returns:
      Space-separated `predExpr` strings collected across the predicate tree.
    """
    if not isinstance(pred_ref, dict):
      return ''
    pred_def = pred_ref.get('def')
    if not pred_def or pred_def not in self.schema:
      return ''
    pred_record = self.schema[pred_def]
    if not isinstance(pred_record, dict):
      return ''
    parts = []
    if 'predExpr' in pred_record and isinstance(pred_record['predExpr'], str):
      parts.append(pred_record['predExpr'])
    for child in pred_record.get('children', []):
      child_expr = self._flatten_pred_text(child)
      if child_expr:
        parts.append(child_expr)
    return ' '.join(parts)

  def _extract_string_enum_values(
      self, record: dict[str, Any], json_name: str = ''
  ) -> tuple[str, ...]:
    """Extracts allowed string values when summary and predicate match `TFL_AnyStrAttrOf`.

    Candidate values are taken from `summary` (`"string attribute whose value is
    A, or B, ..."`). The expected C++ predicate is rendered from those
    candidates using `_STRING_ENUM_EQ_TEMPLATE` and compared against the
    record's `predicate.predExpr` after stripping whitespace and parentheses.
    Note that candidate order is significant: if the summary and predicate list
    the same values in different orders, the comparison fails and returns `()`.

    Args:
      record: The TableGen schema record for the attribute.
      json_name: Optional TableGen record name of the attribute.

    Returns:
      A tuple of allowed string values, or `()` if unconstrained.
    """
    summary = str(record.get('summary', '')).strip()
    if not summary and json_name and json_name in self.schema:
      summary = self._get_attr_summary(json_name)
    if not summary.startswith(_SUMMARY_PREFIX):
      return ()
    candidates = tuple(
        part.strip()
        for part in summary[len(_SUMMARY_PREFIX) :].split(', or ')
        if part.strip()
    )
    if not candidates:
      return ()

    pred_ref = record.get('predicate')
    pred_def = pred_ref.get('def') if isinstance(pred_ref, dict) else None
    pred_record = (
        self.schema.get(pred_def) if isinstance(pred_def, str) else None
    )
    pred_expr = (
        pred_record.get('predExpr', '') if isinstance(pred_record, dict) else ''
    )
    if not isinstance(pred_expr, str) or not pred_expr.strip():
      return ()

    expected_pred = ' || '.join(
        _STRING_ENUM_EQ_TEMPLATE.format(value=v) for v in candidates
    )
    if _canonicalize_pred_expr(pred_expr) != _canonicalize_pred_expr(
        expected_pred
    ):
      warnings.warn(
          f'String enum predicate {pred_expr!r} does not match summary'
          f' {summary!r} for {json_name or "<unnamed>"}; falling back to'
          ' unconstrained string.'
      )
      return ()
    return candidates

  def _get_attr_summary(self, json_name: str) -> str:
    """Returns the TableGen constraint summary for an attribute record.

    Peels wrapper records (`ConfinedAttr`, `DefaultValuedAttr`,
    `DefaultValuedOptionalAttr`, `OptionalAttr`) via `baseAttr` and `EnumAttr`
    records via `enum`, returning the first non-empty `summary`.

    Args:
      json_name: The TableGen record name of the attribute.

    Returns:
      The trimmed summary string, or `''` if absent.
    """
    record = self.schema.get(json_name)
    if not isinstance(record, dict):
      return ''
    summary = str(record.get('summary', '')).strip()
    if summary:
      return summary
    superclasses = record.get('!superclasses', [])
    if any(
        cls in superclasses
        for cls in (
            'ConfinedAttr',
            'DefaultValuedAttr',
            'DefaultValuedOptionalAttr',
            'OptionalAttr',
        )
    ):
      base_attr = record.get('baseAttr')
      if isinstance(base_attr, dict) and isinstance(base_attr.get('def'), str):
        return self._get_attr_summary(base_attr['def'])
    # Recorded for a future enum storage check; `_attr_constraint_check` in
    # `prologue.py` currently returns `None` for enum attributes.
    if 'EnumAttr' in superclasses:
      enum_ref = record.get('enum')
      if isinstance(enum_ref, dict) and isinstance(enum_ref.get('def'), str):
        return self._get_attr_summary(enum_ref['def'])
    return ''

  def _get_cpp_return_type(self, json_name: str) -> str | None:
    """Returns the underlying C++ return/storage type for an attribute record.

    Peels wrapper records (`OptionalAttr`, `DefaultValuedOptionalAttr`,
    `DefaultValuedAttr`, `ConfinedAttr`) via `baseAttr` so `OptionalAttr`
    wrappers return the inner attribute's C++ type rather than
    `::std::optional<...>`. Dense array attributes (`DenseArrayAttrBase`, e.g.
    `DenseI64ArrayAttr`) return their storage type (e.g.
    `::mlir::DenseI64ArrayAttr`) rather than their `::llvm::ArrayRef<T>` return
    type.

    Args:
      json_name: The TableGen record name of the attribute.

    Returns:
      The trimmed C++ returnType or storageType string, or `None` if absent.
    """
    record = self.schema.get(json_name)
    if not isinstance(record, dict):
      return None
    superclasses = record.get('!superclasses', [])
    if any(
        cls in superclasses
        for cls in (
            'ConfinedAttr',
            'DefaultValuedAttr',
            'DefaultValuedOptionalAttr',
            'OptionalAttr',
        )
    ):
      base_attr = record.get('baseAttr')
      if isinstance(base_attr, dict) and 'def' in base_attr:
        return self._get_cpp_return_type(base_attr['def'])
    if 'DenseArrayAttrBase' in superclasses:
      # Dense array attributes (e.g. `DenseI64ArrayAttr`) are identified by
      # their storage type; their getters return `::llvm::ArrayRef<T>`.
      cpp_type = (record.get('storageType') or '').strip()
    else:
      cpp_type = (
          record.get('returnType') or record.get('storageType') or ''
      ).strip()
    return cpp_type or None

  def _get_int_confinement(self, json_name: str) -> tuple[str, str] | None:
    """Returns (confinement_kind, summary) for a confined int attr, or None.

    Peels `OptionalAttr`, `DefaultValuedOptionalAttr`, `DefaultValuedAttr`, and
    `ConfinedAttr` wrappers via `baseAttr` and inspects `attrConstraints` on any
    `ConfinedAttr` record along the chain. Recognizes the standard,
    non-parameterized MLIR integer attribute constraints `IntPositive` and
    `IntNonNegative`. Also extracts the constraint record's summary (preferring
    the outer record's summary, falling back to `baseAttr`).

    Args:
      json_name: The TableGen record name of the attribute.

    Returns:
      A tuple of `('IntPositive' | 'IntNonNegative', summary)` if a confinement
      kind was found, or `None`.
    """
    record = self.schema.get(json_name)
    if not isinstance(record, dict):
      return None
    own_summary = str(record.get('summary', '')).strip()
    superclasses = record.get('!superclasses', [])
    own_kind: str | None = None
    if 'ConfinedAttr' in superclasses:
      for item in record.get('attrConstraints', []):
        if isinstance(item, dict):
          kind = item.get('def')
          if kind == 'IntPositive':
            own_kind = 'IntPositive'
          elif kind == 'IntNonNegative' and own_kind != 'IntPositive':
            own_kind = 'IntNonNegative'
    base_kind: str | None = None
    base_summary: str = ''
    if any(
        cls in superclasses
        for cls in (
            'ConfinedAttr',
            'DefaultValuedAttr',
            'DefaultValuedOptionalAttr',
            'OptionalAttr',
        )
    ):
      base_attr = record.get('baseAttr')
      if isinstance(base_attr, dict) and isinstance(base_attr.get('def'), str):
        if base_result := self._get_int_confinement(base_attr['def']):
          base_kind, base_summary = base_result
    combined_kind: str | None = None
    if own_kind == 'IntPositive' or base_kind == 'IntPositive':
      combined_kind = 'IntPositive'
    elif own_kind == 'IntNonNegative' or base_kind == 'IntNonNegative':
      combined_kind = 'IntNonNegative'
    if combined_kind:
      summary = own_summary if own_summary else base_summary
      return (combined_kind, summary)
    return None

  def _is_attr_record(self, json_name: str) -> bool:
    """Returns True if `json_name` corresponds to an attribute constraint."""
    if json_name in self.json_to_better_name:
      return True
    record = self.schema.get(json_name)
    if isinstance(record, dict):
      superclasses = record.get('!superclasses', [])
      return any(
          attr_cls in superclasses
          for attr_cls in (
              'Attr',
              'AttrConstraint',
              'AttrDef',
              'ConfinedAttr',
              'DefaultValuedAttr',
              'DefaultValuedOptionalAttr',
              'EnumAttr',
              'EnumAttrInfo',
              'OptionalAttr',
              'Prop',
              'Property',
          )
      )
    return False

  def _is_non_required_attr(self, json_name: str) -> bool:
    """Returns whether `json_name` is non-required in ODS attribute verification.

    Matches upstream MLIR `OpOrAdaptorHelper::computeAttrMetadata`
    (`attr.hasDefaultValue() || attr.isOptional() || attr.isDerivedAttr()`),
    treating optional, default-valued, and derived attributes (or wrapper chains
    such as `ConfinedAttr` around them) as not requiring an explicit attribute
    presence guard.

    Args:
      json_name: The TableGen record name of the attribute.
    """
    record = self.schema.get(json_name)
    if not isinstance(record, dict):
      return False
    if bool(record.get('isOptional')):
      return True
    default_value = record.get('defaultValue')
    if isinstance(default_value, str) and default_value.strip():
      return True
    superclasses = record.get('!superclasses', [])
    if any(
        cls in superclasses
        for cls in (
            'DefaultValuedAttr',
            'DefaultValuedOptionalAttr',
            'DerivedAttr',
            'OptionalAttr',
        )
    ):
      return True
    if any(
        cls in superclasses
        for cls in (
            'ConfinedAttr',
            'DefaultValuedAttr',
            'DefaultValuedOptionalAttr',
            'OptionalAttr',
        )
    ):
      base_attr = record.get('baseAttr')
      if isinstance(base_attr, dict) and isinstance(base_attr.get('def'), str):
        return self._is_non_required_attr(base_attr['def'])
    return False

  def _is_optional_value(self, json_name: str) -> bool:
    """Returns whether `json_name` is an `Optional<...>` type constraint."""
    record = self.schema.get(json_name)
    return isinstance(record, dict) and 'Optional' in record.get(
        '!superclasses', []
    )

  def _is_tensor_constraint(self, record: dict[str, Any]) -> bool:
    """Returns whether a type constraint record only admits tensors.

    Accepts records that:
      1. Subclass `TensorOf`, `RankedTensorOf`, or `UnrankedTensorOf`,
      2. Have a `cppClassName` / `cppType` of `::mlir::TensorType`,
         `::mlir::RankedTensorType`, or `::mlir::UnrankedTensorType`, or
      3. Subclass `ShapedContainerType` with a tensor summary (e.g.
         `Relaxed1DTensorOf`'s `relaxed 1D tensor of ...` or
         `SingleElementOrUnrankedTensorOf`), whose `cppType` is the generic
         `::mlir::Type`.

    Args:
      record: The TableGen JSON record of the type constraint.
    """
    superclasses = record.get('!superclasses', [])
    if any(
        cls in superclasses
        for cls in ('RankedTensorOf', 'TensorOf', 'UnrankedTensorOf')
    ):
      return True
    cpp_type = (
        record.get('cppClassName') or record.get('cppType') or ''
    ).strip()
    if cpp_type in (
        '::mlir::RankedTensorType',
        '::mlir::TensorType',
        '::mlir::UnrankedTensorType',
    ):
      return True
    summary = str(record.get('summary', ''))
    return 'ShapedContainerType' in superclasses and bool(
        re.search(r'\btensor of\b', summary)
    )

  def _is_variadic(self, json_name: str) -> bool:
    """Returns whether `json_name` is a `Variadic<...>` type constraint."""
    record = self.schema.get(json_name)
    return isinstance(record, dict) and 'Variadic' in record.get(
        '!superclasses', []
    )

  def _has_trait(self, json_name: str, trait_def: str) -> bool:
    """Returns True if the op record in the schema has the specified trait."""
    op_schema = self.schema.get(json_name, {})
    if not isinstance(op_schema, dict):
      return False
    traits = op_schema.get('traits', [])
    for t in traits:
      if isinstance(t, dict):
        if t.get('def') == trait_def or trait_def in t.get('printable', ''):
          return True
      elif isinstance(t, str) and trait_def in t:
        return True
    return False

  def _resolve_elements_attr(
      self, record: dict[str, Any]
  ) -> types_mod.Type | None:
    """Resolves integer `ElementsAttrBase` records to `ListType(IntegerType)`.

    The untyped `ElementsAttr` (storage `::mlir::ElementsAttr`, predicate just
    `isa<ElementsAttr>`) resolves to `list[i64]`. Otherwise, accepts a record
    when any of the following holds:
      1. `'IntElementsAttrBase'` is in `!superclasses`,
      2. `storageType` (trimmed) is `'::mlir::DenseIntElementsAttr'`, or
      3. `'DenseIntElementsAttr'` appears as a substring in the flattened
         predicate text from `_flatten_pred_text(record.get('predicate'))`.

    Element bitwidth and signedness rules:
      - If an explicit integer width check (`isSignlessInteger(N)`,
        `isSignedInteger(N)`, `isUnsignedInteger(N)`, or `isInteger(N)`) appears
        in the flattened predicate text, `N` is used when `N in (8, 16, 32, 64)`
        and `None` is returned otherwise (e.g., `N == 1` 1-bit boolean elements
        attributes remain opaque `AttributeType`). `'Signed'` maps
        to `signed=True` (`siN`), `'Unsigned'` maps to `signed=False` (`uiN`),
        and `'Signless'` / unqualified `isInteger` maps to `signed=None` (`iN`).
      - If `'isIndex()'` appears in the flattened predicate text, width is 64
        and `signed=None`.
      - If `'getElementType()'` appears without a recognized integer or index
        width check, `None` is returned.
      - Otherwise (no element-type check in the predicate at all, e.g.,
        a custom padding amount attribute), defaults to 32-bit signless integers
        (`i32`) to match upstream C++ verifiers reading unconstrained
        attributes via `getValues<int>()`.

    Args:
      record: The TableGen JSON record for an `ElementsAttrBase` subclass.

    Returns:
      `ListType(IntegerType(width=..., signed=...))` if supported, else `None`.
    """
    superclasses = record.get('!superclasses', [])
    storage_type = (record.get('storageType') or '').strip()
    pred_text = self._flatten_pred_text(record.get('predicate'))
    if (
        'IntElementsAttrBase' in superclasses
        or storage_type == '::mlir::DenseIntElementsAttr'
        or 'DenseIntElementsAttr' in pred_text
    ):
      width_match = re.search(
          r'is(Signless|Signed|Unsigned)?Integer\((\d+)\)', pred_text
      )
      signed: bool | None = None
      if width_match:
        signed_kind = width_match.group(1)
        if signed_kind == 'Signed':
          signed = True
        elif signed_kind == 'Unsigned':
          signed = False
        width = int(width_match.group(2))
        if width not in (8, 16, 32, 64):
          return None
      elif 'isIndex()' in pred_text:
        width = 64
      elif 'getElementType()' in pred_text:
        return None
      else:
        width = 32
      return types_mod.ListType(
          types_mod.IntegerType(width=width, signed=signed)
      )
    if storage_type == '::mlir::ElementsAttr' and re.fullmatch(
        r'\(*::llvm::isa<::mlir::ElementsAttr>\(\$_self\)\)*', pred_text.strip()
    ):
      # Untyped `ElementsAttr` (e.g. an untyped ElementsAttr such as
      # TFL_ConstOp's $value or an operation's slice size): read as 64-bit
      # integers, whatever the element width. The C++ emitter extracts the
      # values via `llvm::APInt` and rejects non-integer elements.
      return types_mod.ListType(types_mod.IntegerType(width=64, signed=None))
    return None

  def _resolve_array_attr(
      self, record: dict[str, Any]
  ) -> types_mod.ListType | None:
    """Resolves typed integer `ArrayAttr` and built-in `Dense*ArrayAttr` records.

    Accepts a record when either of the following holds:
      1. `'TypedArrayAttrBase'` is in `!superclasses` (e.g. `I64ArrayAttr`, an
         `ArrayAttr` of `IntegerAttr`s), its trimmed `returnType` is
         `::mlir::ArrayAttr`, and its `elementAttr` resolves to an
         `IntegerType` (e.g. `I64Attr` to `i64`, `SI32Attr` to `si32`). Records
         with a custom `returnType` (e.g. `I64SmallVectorArrayAttr`) are not
         accepted.
      2. `'DenseArrayAttrBase'` is in `!superclasses` and its trimmed
         `returnType` is `::llvm::ArrayRef<T>` for one of MLIR's built-in
         dense array element types (`bool`, `int8_t`, `int16_t`, `int32_t`,
         `int64_t`, `float`, `double`).

    Args:
      record: The TableGen JSON record for an attribute.

    Returns:
      `ListType(...)` if supported, else `None`.
    """
    superclasses = record.get('!superclasses', [])
    return_type = (record.get('returnType') or '').strip()
    if 'TypedArrayAttrBase' in superclasses:
      if return_type != '::mlir::ArrayAttr':
        return None
      element_attr = record.get('elementAttr')
      element_def = (
          element_attr.get('def') if isinstance(element_attr, dict) else None
      )
      if not isinstance(element_def, str) or element_def not in self.schema:
        return None
      element_type = self.resolve_type(element_def)
      if isinstance(element_type, types_mod.IntegerType):
        return types_mod.ListType(element_type)
      return None
    if 'DenseArrayAttrBase' in superclasses:
      if (match := _LLVM_ARRAY_REF_RE.fullmatch(return_type)) is None:
        return None
      spec = utils.DENSE_ARRAY_ATTR_BY_ELEMENT_CPP_TYPE.get(match.group(1))
      if spec is None:
        return None
      return types_mod.ListType(
          types_mod.parse_clover_type(spec.mlir_element_type)
      )
    return None

  def resolve_type(
      self, json_name: str, referrer: str | None = None
  ) -> types_mod.Type | None:
    """Returns the ClovercType for the given record."""
    # TODO: This needs some factoring. It's big.
    # TODO: We need some exhaustive or near-exhaustive set of
    # tests to make sure we're covering all the necessary? possible? MLIR types.
    # I know for a fact that we're currently missing some (e.g., F80).
    if better_name := self.json_to_better_name.get(json_name, None):
      return self.scope.get_type(better_name)

    logging.vlog(2, f'json_name: {json_name}')
    if json_name not in self.schema:
      msg = f"Type '{json_name}' referenced but missing from schema"
      if referrer:
        msg += f" (referenced by '{referrer}')"
      raise ValueError(msg)

    record = self.schema[json_name]
    superclasses = record.get('!superclasses', [])
    if 'EnumAttr' in superclasses:
      # Don't bother registering direct attr types? /shrug
      base_json_name = record['enum']['def']
      logging.vlog(2, f'base_json_name: {base_json_name}')
      if base_json_name not in self.json_to_better_name:
        msg = (
            f"Base type '{base_json_name}' for enum attr '{json_name}' not"
            ' found'
        )
        if referrer:
          msg += f" (referenced by '{referrer}')"
        raise ValueError(msg)
      base_cpp_name = self.json_to_better_name[base_json_name]
      logging.vlog(2, f'base_cpp_name: {base_cpp_name}')
      return self.scope.get_type(base_cpp_name)
    elif 'OptionalAttr' in superclasses:
      element_json_name = record['baseAttr']['def']
      element_type = self.resolve_type(
          element_json_name, referrer=f'{json_name} (element)'
      )
      if element_type is None:
        # TODO: I don't think this actually possible, and I think
        # the `| None` on the return type can be removed.
        raise ValueError(
            f'Element type {element_json_name} not found for optional type'
            f' {json_name}'
        )
      return types_mod.OptionalType(element_type)
    elif 'Optional' in superclasses:
      # `Optional<T>` operands and results: the C++ getter returns a nullable
      # `::mlir::Value`.
      element_json_name = record['baseType']['def']
      element_type = self.resolve_type(
          element_json_name, referrer=f'{json_name} (element)'
      )
      if element_type is None:
        raise ValueError(
            f'Element type {element_json_name} not found for optional type'
            f' {json_name}'
        )
      return types_mod.OptionalType(element_type)
    elif 'Variadic' in superclasses:
      # `Variadic<T>` operands and results are sequences of `T` values (C++
      # getters return `::mlir::Operation::operand_range` / `result_range`).
      element_json_name = record['baseType']['def']
      element_type = self.resolve_type(
          element_json_name, referrer=f'{json_name} (element)'
      )
      if element_type is None:
        raise ValueError(
            f'Element type {element_json_name} not found for variadic type'
            f' {json_name}'
        )
      return types_mod.ListType(element_type)
    elif any(
        cls in superclasses
        for cls in (
            'ConfinedAttr',
            'DefaultValuedAttr',
            # The ODS getter returns the default when the attribute is absent,
            # so the member is never `None` (unlike `OptionalAttr`).
            'DefaultValuedOptionalAttr',
        )
    ):
      base_json_name = record['baseAttr']['def']
      return self.resolve_type(base_json_name, referrer=f'{json_name} (base)')
    elif 'BuildableType' in superclasses and any(
        c in superclasses for c in ('I', 'SI', 'UI')
    ):
      bitwidth = record.get('bitwidth')
      if bitwidth == 1:
        return types_mod.BoolType()
      elif bitwidth > 1:
        if 'UI' in superclasses:
          signed = False
        elif 'SI' in superclasses:
          signed = True
        else:
          signed = None
        return types_mod.IntegerType(width=bitwidth, signed=signed)
    elif 'BuildableType' in superclasses and 'F' in superclasses:
      return types_mod.FloatType.parse(json_name)
    elif 'TypeDef' in superclasses or 'AttrOrTypeDef' in superclasses:
      type_name = record.get('typeName')
      if type_name == 'clover.string':
        return types_mod.StringType()
      elif self.scope.has_type(type_name):
        return self.scope.get_type(type_name)
      else:
        return types_mod.RuntimeType()
    elif 'Attr' in superclasses:
      if 'ElementsAttrBase' in superclasses:
        elements_type = self._resolve_elements_attr(record)
        if elements_type is not None:
          return elements_type
      if (array_type := self._resolve_array_attr(record)) is not None:
        return array_type
      storage_type = (record.get('storageType') or '').strip()
      value_type = record.get('valueType')
      value_type_def = (
          value_type.get('def') if isinstance(value_type, dict) else None
      )
      if storage_type == '::mlir::BoolAttr' or value_type_def == 'I1':
        return types_mod.BoolType()
      if (
          storage_type == '::mlir::StringAttr'
          or 'StringBasedAttr' in superclasses
          or 'StrEnumAttr' in superclasses
      ):
        return types_mod.StringType(
            self._extract_string_enum_values(record, json_name=json_name)
        )
      if value_type_def:
        resolved = self.resolve_type(value_type_def, referrer=referrer)
        if isinstance(resolved, types_mod.RuntimeType):
          return types_mod.AttributeType(storage_type or 'mlir::Attribute')
        return resolved
      return types_mod.AttributeType(storage_type or 'mlir::Attribute')
    elif self._is_tensor_constraint(record):
      if self.scope.has_type('tensor'):
        return self.scope.get_type('tensor')
      return types_mod.RuntimeType()
    else:
      logging.vlog(2, f'Unrecognized type: {json_name}; assuming RuntimeType')
      return types_mod.RuntimeType()

  def process_attr(self, record: AttrRecord):
    """Processes a single attribute."""
    value_type = self.resolve_type(record.value_type, referrer=record.json_name)
    assert value_type is not None, f'Value type {record.value_type} not found'
    self.json_to_better_name[record.json_name] = value_type.mnemonic()
    logging.vlog(2, f'Added attr {record.cpp_name} to scope.')

  def process_enum(self, record: EnumRecord):
    """Processes a single enum."""
    values = [value.name for value in record.values]
    enum_type = types_mod.EnumType(record.cpp_name, values)

    enum_op = clover_ops.declare_enum(
        sym_name=ir.StringAttr.get(record.cpp_name),
        loc=ir.Location.unknown(),
        values=ir.ArrayAttr.get([ir.StringAttr.get(v) for v in values]),
    )
    if cpp_ns := self._record_cpp_namespace(record.json_name):
      enum_op.operation.attributes['cpp_namespace'] = ir.StringAttr.get(cpp_ns)
    self.scope.add_symbol(
        record.cpp_name,
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(enum_type)
        ),
    )
    self.scope.add_type(record.cpp_name, enum_type)
    self.json_to_better_name[record.json_name] = record.cpp_name
    logging.vlog(2, f'Added enum {record.cpp_name} to scope: {enum_type}.')

  # Look things up by JSON name, etc...
  def _analyze_op(self, record: OpRecord) -> OdsOpSpec:
    """Analyzes an OpRecord and returns a typed OdsOpSpec."""
    members: dict[str, OdsMemberSpec] = {}
    operand_idx = 0
    min_operands = 0
    for arg in record.args:
      is_attr = False
      is_opt = False
      is_var = False
      attr_summary = ''
      ods_operand_idx = None
      if not self._is_attr_record(arg.type):
        ods_operand_idx = operand_idx
        is_opt = self._is_optional_value(arg.type)
        is_var = self._is_variadic(arg.type)
        if not is_opt and not is_var:
          min_operands += 1
        operand_idx += 1
      else:
        is_attr = True
        if arg.type in self.schema:
          is_opt = self._is_non_required_attr(arg.type)
          if summary := self._get_attr_summary(arg.type):
            attr_summary = summary

      arg_type = self.resolve_type(
          arg.type, referrer=f'{record.json_name} (arg: {arg.name})'
      )
      inner_type, _ = types_mod.unwrap_optional(arg_type)
      if ods_operand_idx is not None:
        arg_type = _wrap_ssa_value_type(
            arg_type, is_variadic=is_var, wrap_all=self.wrap_ssa_values
        )
      constraint_expr = ''
      constraint_summary = ''
      if isinstance(inner_type, types_mod.IntegerType) and (
          confinement_result := self._get_int_confinement(arg.type)
      ):
        confinement, summary = confinement_result
        constraint_expr = confinement
        if summary:
          constraint_summary = summary

      cpp_type = ''
      if self._is_optional_value(arg.type):
        cpp_type = OPTIONAL_VALUE_CPP_TYPE
      elif self._is_variadic(arg.type):
        cpp_type = OPERAND_RANGE_CPP_TYPE
      elif ret_cpp_type := self._get_cpp_return_type(arg.type):
        is_apfloat_arg = isinstance(
            inner_type, types_mod.FloatType
        ) and utils.is_apfloat_cpp_type(ret_cpp_type)
        is_apint_arg = isinstance(
            inner_type, types_mod.IntegerType
        ) and utils.is_apint_cpp_type(ret_cpp_type)
        is_list_arg = isinstance(inner_type, types_mod.ListType)
        if is_apfloat_arg or is_apint_arg or is_list_arg:
          cpp_type = ret_cpp_type

      members[arg.name] = OdsMemberSpec(
          attr_summary=attr_summary,
          clover_type=arg_type,
          constraint_expr=constraint_expr,
          constraint_summary=constraint_summary,
          cpp_type=cpp_type,
          is_attr=is_attr,
          is_optional=is_opt,
          is_variadic=is_var,
          name=arg.name,
          ods_operand_index=ods_operand_idx,
      )

    result_idx = 0
    min_results = 0
    for result in record.results:
      ods_result_idx = None
      is_opt = False
      is_var = False
      is_attr = False
      if not self._is_attr_record(result.type):
        ods_result_idx = result_idx
        is_opt = self._is_optional_value(result.type)
        is_var = self._is_variadic(result.type)
        if not is_opt and not is_var:
          min_results += 1
        result_idx += 1
      else:
        # Match `args` handling when a synthetic or alias record resolves as
        # an attribute instead of an SSA result.
        is_attr = True

      result_type = self.resolve_type(
          result.type, referrer=f'{record.json_name} (result: {result.name})'
      )
      if ods_result_idx is not None:
        result_type = _wrap_ssa_value_type(
            result_type, is_variadic=is_var, wrap_all=self.wrap_ssa_values
        )
      cpp_type = ''
      if self._is_optional_value(result.type):
        cpp_type = OPTIONAL_VALUE_CPP_TYPE
      elif self._is_variadic(result.type):
        cpp_type = RESULT_RANGE_CPP_TYPE

      members[result.name] = OdsMemberSpec(
          clover_type=result_type,
          cpp_type=cpp_type,
          is_attr=is_attr,
          is_optional=is_opt,
          is_variadic=is_var,
          name=result.name,
          ods_result_index=ods_result_idx,
      )

    has_operand_segments = self._has_trait(
        record.json_name, 'AttrSizedOperandSegments'
    )
    has_result_segments = self._has_trait(
        record.json_name, 'AttrSizedResultSegments'
    )
    cpp_ns = self._record_cpp_namespace(record.json_name) or ''

    return OdsOpSpec(
        cpp_name=record.cpp_name,
        cpp_namespace=cpp_ns,
        has_operand_segments=has_operand_segments,
        has_result_segments=has_result_segments,
        json_name=record.json_name,
        members=members,
        min_operands=min_operands,
        min_results=min_results,
        num_operands=operand_idx,
        num_results=result_idx,
    )

  def process_op(self, record: OpRecord):
    """Processes a single op."""
    logging.vlog(2, f'Processing op: {record.json_name}')
    op_spec = self._analyze_op(record)

    member_types = {
        name: m.clover_type
        for name, m in op_spec.members.items()
        if m.clover_type is not None
    }
    member_constraints = {
        name: m.constraint_expr
        for name, m in op_spec.members.items()
        if m.constraint_expr
    }
    member_constraint_summaries = {
        name: m.constraint_summary
        for name, m in op_spec.members.items()
        if m.constraint_summary
    }

    op_type = types_mod.StructType(
        name=op_spec.cpp_name,
        members=member_types,
        member_constraints=member_constraints,
        member_constraint_summaries=member_constraint_summaries,
    )

    members = []
    for member_name, m in op_spec.members.items():
      if m.clover_type is None:
        continue
      mlir_type = m.clover_type.to_mlir_type()
      member_dict: dict[str, ir.Attribute] = {
          'name': ir.StringAttr.get(member_name),
          'type': ir.TypeAttr.get(mlir_type),
      }
      inner_t, _ = types_mod.unwrap_optional(m.clover_type)
      if isinstance(inner_t, types_mod.ListType):
        inner_t = inner_t.element_type
      if isinstance(inner_t, types_mod.StringType) and inner_t.values:
        member_dict['allowed_values'] = ir.ArrayAttr.get(
            [ir.StringAttr.get(v) for v in inner_t.values]
        )
      if m.attr_summary:
        member_dict['attr_summary'] = ir.StringAttr.get(m.attr_summary)
      if m.cpp_type:
        member_dict['cpp_type'] = ir.StringAttr.get(m.cpp_type)
      if m.is_attr:
        member_dict['is_attr'] = ir.BoolAttr.get(True)
        member_dict['is_optional'] = ir.BoolAttr.get(m.is_optional)
      if m.ods_operand_index is not None:
        member_dict['is_optional'] = ir.BoolAttr.get(m.is_optional)
        member_dict['is_variadic'] = ir.BoolAttr.get(m.is_variadic)
        member_dict['ods_operand_index'] = ir.IntegerAttr.get(
            ir.IntegerType.get_signless(64), m.ods_operand_index
        )
      if m.ods_result_index is not None:
        member_dict['is_optional'] = ir.BoolAttr.get(m.is_optional)
        member_dict['is_variadic'] = ir.BoolAttr.get(m.is_variadic)
        member_dict['ods_result_index'] = ir.IntegerAttr.get(
            ir.IntegerType.get_signless(64), m.ods_result_index
        )
      members.append(ir.DictAttr.get(member_dict))

    struct_op = clover_ops.declare_struct(
        sym_name=ir.StringAttr.get(op_spec.cpp_name),
        members=ir.ArrayAttr.get(members),
        loc=ir.Location.unknown(),
    )
    if record.op_name:
      struct_op.operation.attributes['mlir_op_name'] = ir.StringAttr.get(
          f'{self.dialect_prefix}.{record.op_name}'
      )
    i64_type = ir.IntegerType.get_signless(64)
    if op_spec.cpp_namespace:
      struct_op.operation.attributes['cpp_namespace'] = ir.StringAttr.get(
          op_spec.cpp_namespace
      )
    struct_op.operation.attributes['has_operand_segments'] = ir.BoolAttr.get(
        op_spec.has_operand_segments
    )
    struct_op.operation.attributes['has_result_segments'] = ir.BoolAttr.get(
        op_spec.has_result_segments
    )
    struct_op.operation.attributes['min_operands'] = ir.IntegerAttr.get(
        i64_type, op_spec.min_operands
    )
    struct_op.operation.attributes['min_results'] = ir.IntegerAttr.get(
        i64_type, op_spec.min_results
    )
    struct_op.operation.attributes['num_operands'] = ir.IntegerAttr.get(
        i64_type, op_spec.num_operands
    )
    struct_op.operation.attributes['num_results'] = ir.IntegerAttr.get(
        i64_type, op_spec.num_results
    )

    self.scope.add_symbol(
        op_spec.cpp_name,
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(op_type)
        ),
    )
    self.scope.add_type(op_spec.cpp_name, op_type)


def load_types_from_json(
    schema: dict[str, Any],
    scope: scope_mod.Scope,
    dialect_prefix: str | None = None,
    wrap_ssa_values: bool = False,
) -> JsonExtractor:
  """Loads/registers all necessary types for the given op (from JSON schema).

  Since mlir-tablegen doesn't yet convert all not all TableGen structures to
  Python, we need to extract some type info, etc. from the JSON schema.

  Args:
    schema: The JSON schema representing the MLIR dialect.
    scope: The scope to which to add the types.
    dialect_prefix: Optional MLIR dialect name override (e.g., `'tfl'`); see
      `JsonExtractor`. Detected from `schema` if omitted.
    wrap_ssa_values: If True, wrap all SSA operands/results (including
      `tensor`/`shaped` and `RuntimeType`) in `ValueType`.

  Returns:
    The `JsonExtractor` instance used to extract the schema.
  """
  json_extractor = JsonExtractor(
      schema, scope, dialect_prefix, wrap_ssa_values=wrap_ssa_values
  )
  json_extractor.extract()
  return json_extractor
