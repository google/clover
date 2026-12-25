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

"""Dialect-generic bridge converting Clover samples to MLIR modules.

Inspects `clover.declare_struct` (`ods_operand_index`, `ods_result_index`,
member types, optionality, variadics, and `cpp_type`) to format sampled
operands, results, and attributes into generic MLIR modules and operation specs
(using text assembly so unregistered dialects and custom attributes round-trip).
"""

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import json
import math
import re
import sys
from typing import Any

from clover import clover_dialect
from clover import floating_point as fp
from clover import types as clover_types
from clover import utils as clover_utils
from clover.sampler import negative_sampler
from clover.sampler import sampler
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import z3_emitter_lib
from mlir import ir

_FloatDomainTuple = tuple[bool, bool, bool, float, float]
_MemberConsts = dict[str, list[tuple[str, z3_types.ConstantOperandKind]]]


@dataclasses.dataclass(frozen=True)
class ConstantOperand:
  """Materialized constant tensor operand."""

  operand_index: int
  tensor_type: str
  value_str: str
  kind: z3_types.ConstantOperandKind | None = None
  member_name: str = ''
  shape: tuple[int, ...] = ()
  values: tuple[int, ...] = ()

  def dense_attr(self) -> str:
    """Returns the `dense<...> : tensor<...>` attribute string."""
    return self.value_str


@dataclasses.dataclass(frozen=True)
class DialectBridgeConfig:
  """Declarative dialect configuration for MLIR formatting and Z3 bounds.

  Attributes:
    constant_operand_max_ranks: Per-`(op_name, operand_name)` rank cap for
      constant operands (`0` scalar, `1` 1-D vector, `2` 2-D matrix).
    elem_type_overrides: `(op_name, member_name, raw_elem)` -> MLIR element-type
      string override.
    enum_attr_prefixes: Clover enum `sym_name` (or `<dialect>.<sym_name>`) ->
      MLIR attribute prefix, e.g. `{'Padding': '#test.pad'}`.
    list_attr_max_lens: Per-`(op_name, attr_name)` override for list attribute
      sequence-length bounds in `derive_sampler_bounds` (useful when one op's
      attribute requires length `2 * rank` without inflating `max_seq_len`
      globally).
    packed_output_rank_deltas: `op_name` -> extra output rank allowance on
      variadic ops in `derive_sampler_bounds`.
    pair_matrix_attrs: `(op_name, attr_name)` pairs whose flat integer list
      (`len == 2 * N`) renders as 2-D `Nx2` `DenseIntElementsAttr`.
  """

  constant_operand_max_ranks: Mapping[tuple[str, str], int] = dataclasses.field(
      default_factory=dict
  )
  elem_type_overrides: Mapping[tuple[str, str, str], str] = dataclasses.field(
      default_factory=dict
  )
  enum_attr_prefixes: Mapping[str, str] = dataclasses.field(
      default_factory=dict
  )
  list_attr_max_lens: Mapping[tuple[str, str], int] = dataclasses.field(
      default_factory=dict
  )
  packed_output_rank_deltas: Mapping[str, int] = dataclasses.field(
      default_factory=dict
  )
  pair_matrix_attrs: frozenset[tuple[str, str]] = frozenset()


@dataclasses.dataclass(frozen=True)
class MemberMeta:
  """Metadata for an operation operand, result, or attribute member."""

  cpp_type: str = ''
  is_optional: bool = False
  is_variadic: bool = False
  name: str = ''
  ods_index: int | None = None
  type_str: str = ''


@dataclasses.dataclass(frozen=True)
class MlirOpSpec:
  """Specification and MLIR module for a sampled MLIR operation."""

  clover_op_name: str
  mlir_op_name: str
  operand_type_strings: tuple[str, ...]
  result_type_strings: tuple[str, ...]
  attributes: dict[str, str]
  constant_operands: tuple[ConstantOperand, ...] = ()
  operand_group_counts: tuple[int, ...] = ()
  target_assertion_index: int | None = None
  target_assertion_hint: str = ''

  def to_dict(self) -> dict[str, Any]:
    """Returns a JSON-serializable dictionary representation of this spec."""
    d: dict[str, Any] = {
        'attributes': dict(self.attributes),
        'clover_op_name': self.clover_op_name,
        'constant_operands': [
            {
                'operand_index': c.operand_index,
                'tensor_type': c.tensor_type,
                'value_str': c.value_str,
            }
            for c in self.constant_operands
        ],
        'mlir_module': self.to_mlir_module(),
        'mlir_op_name': self.mlir_op_name,
        'operand_type_strings': list(self.operand_type_strings),
        'result_type_strings': list(self.result_type_strings),
    }
    if self.target_assertion_index is not None:
      d['target_assertion_index'] = self.target_assertion_index
    if self.target_assertion_hint:
      d['target_assertion_hint'] = self.target_assertion_hint
    return d

  def to_mlir_func(self, func_name: str = 'main') -> str:
    """Formats this operation spec as a `func.func` MLIR string."""
    in_t, out_t = self.operand_type_strings, self.result_type_strings
    const_map = {c.operand_index: c for c in self.constant_operands}
    func_args, refs, const_lines = [], [], []
    arg_idx = const_idx = 0
    for i, t in enumerate(in_t):
      if (c := const_map.get(i)) is not None:
        refs.append(f'%const{const_idx}')
        const_lines.append(
            f'    %const{const_idx} = "arith.constant"() <{{value ='
            f' {c.value_str}}}> : () -> {c.tensor_type}'
        )
        const_idx += 1
      else:
        refs.append(f'%arg{arg_idx}')
        func_args.append(f'%arg{arg_idx}: {t}')
        arg_idx += 1

    items = ', '.join(f'{k} = {v}' for k, v in sorted(self.attributes.items()))
    attr_str = f' <{{{items}}}>' if items else ''
    if not out_t:
      fn_ret, lhs, out_sig, ret_stmt = '', '', '()', 'func.return'
    elif len(out_t) == 1:
      out_sig = out_t[0]
      fn_ret, lhs = f' -> {out_sig}', '%0 = '
      ret_stmt = f'func.return %0 : {out_sig}'
    else:
      joined = ', '.join(out_t)
      out_sig, fn_ret = f'({joined})', f' -> ({joined})'
      lhs = f'%0:{len(out_t)} = '
      ret_vals = ', '.join(f'%0#{i}' for i in range(len(out_t)))
      ret_stmt = f'func.return {ret_vals} : {joined}'
    hdr = f'  func.func @{func_name}({", ".join(func_args)}){fn_ret} {{'
    op_line = (
        f'    {lhs}"{self.mlir_op_name}"({", ".join(refs)}){attr_str} :'
        f' ({", ".join(in_t)}) -> {out_sig}'
    )
    return '\n'.join([hdr, *const_lines, op_line, f'    {ret_stmt}', '  }'])

  def to_mlir_module(self, func_name: str = 'main') -> str:
    """Formats this operation spec as a standalone `module` MLIR string."""
    return f'module {{\n{self.to_mlir_func(func_name)}\n}}'


@dataclasses.dataclass(frozen=True)
class ShapeBoundsConfig:
  """Evaluation-time shape and sequence bounds preset for op sampling."""

  max_dim: int | None = 16
  max_rank: int = 6
  max_seq_len: int = 6
  max_tensor_size: int | None = 4096
  min_dim: int | None = 1
  static_shapes_only: bool = False

  def to_sampler_config(self, **kwargs: Any) -> sampler.SamplerConfig:
    """Builds a `SamplerConfig` from these shape bounds and `kwargs`."""
    return sampler.SamplerConfig(**(dataclasses.asdict(self) | kwargs))


@dataclasses.dataclass(frozen=True)
class StructMeta:
  """Extracted metadata from `clover.declare_struct`."""

  attributes: Mapping[str, MemberMeta]
  clover_op_name: str
  has_operand_segments: bool
  has_result_segments: bool
  mlir_op_name: str
  operands: tuple[MemberMeta, ...]
  results: tuple[MemberMeta, ...]


DEFAULT_BRIDGE_CONFIG = DialectBridgeConfig()
DEFAULT_NEGATIVE_SHAPE_BOUNDS = ShapeBoundsConfig(max_dim=64, min_dim=0)

_BF16_MAX = (2.0 - 2.0**-7) * 2.0**127
# LINT.IfChange(complex_float_formats)
# Inner float formats rendered faithfully inside MLIR `complex<T>`.
_COMPLEX_FLOAT_ELEM_TYPES = frozenset({'bf16', 'f16', 'f32', 'f4E2M1FN', 'f64'})
# LINT.ThenChange(../sampler/schema.py:complex_float_formats)
_DEFAULT_MAX_DIM = 16
_DEFAULT_MAX_INT_ATTR = 16
_DEFAULT_MAX_RANK = 6
_DEFAULT_MAX_SEQ_LEN = 6
_DEFAULT_MAX_VARIADIC_LEN = 4
_DEFAULT_MAX_VARIADIC_RANK = 3
_DEFAULT_QUANT_SCALE = 0.1
_DYNAMIC_DIMS = (clover_utils.DYNAMIC_DIM, clover_utils.DYNAMIC_DIM_MARKER)
_F32_MAX = (2.0 - 2.0**-23) * 2.0**127
_F64_MAX = sys.float_info.max
# `(has_inf, has_nan, has_signed_zero, max_finite, min_finite)` per FloatFormat.
_FLOAT_FORMAT_DOMAINS: Mapping[fp.FloatFormat, _FloatDomainTuple] = {
    fp.FloatFormat.BF16: (True, True, True, _BF16_MAX, -_BF16_MAX),
    fp.FloatFormat.F16: (True, True, True, 65504.0, -65504.0),
    fp.FloatFormat.F32: (True, True, True, _F32_MAX, -_F32_MAX),
    fp.FloatFormat.F4_E2M1FN: (False, False, True, 6.0, -6.0),
    fp.FloatFormat.F64: (True, True, True, _F64_MAX, -_F64_MAX),
    fp.FloatFormat.F6_E2M3FN: (False, False, True, 7.5, -7.5),
    fp.FloatFormat.F6_E3M2FN: (False, False, True, 28.0, -28.0),
    fp.FloatFormat.F8_E3M4: (True, True, True, 15.5, -15.5),
    fp.FloatFormat.F8_E4M3: (True, True, True, 240.0, -240.0),
    fp.FloatFormat.F8_E4M3B11FNUZ: (False, True, False, 30.0, -30.0),
    fp.FloatFormat.F8_E4M3FN: (False, True, True, 448.0, -448.0),
    fp.FloatFormat.F8_E4M3FNUZ: (False, True, False, 240.0, -240.0),
    fp.FloatFormat.F8_E5M2: (True, True, True, 57344.0, -57344.0),
    fp.FloatFormat.F8_E5M2FNUZ: (False, True, False, 57344.0, -57344.0),
    fp.FloatFormat.F8_E8M0FNU: (False, True, False, 2.0**127, 2.0**-127),
}
_INT_TYPE_RE = re.compile(r'^(s|u)?i([1-9][0-9]*)$')
_MNEMONIC_TO_FLOAT_FORMAT: Mapping[str, fp.FloatFormat] = {
    props.mnemonic: fmt for fmt, props in fp.FLOAT_FORMAT_PROPERTIES.items()
}
_PAIR_MATRIX_COLS = 2
# Maps Clover quantized element-type names to `(quant_storage, mlir_int_attr)`
# pairs.
_QUANT_STORAGE_TYPES: Mapping[str, tuple[str, str]] = {
    'qi16': ('i16', 'i16'),
    'qi2': ('i2', 'i2'),
    'qi32': ('i32', 'i32'),
    'qi4': ('i4', 'i4'),
    'qi8': ('i8', 'i8'),
    'quantized': ('i8', 'i8'),
    'qui16': ('u16', 'ui16'),
    'qui2': ('u2', 'ui2'),
    'qui32': ('u32', 'ui32'),
    'qui4': ('u4', 'ui4'),
    'qui8': ('u8', 'ui8'),
}


def format_quantized_element_type(
    storage_mnemonic: str, expressed_mnemonic: str = 'f32'
) -> str:
  """Formats a Clover quantized element type as MLIR `!quant.uniform<...>`."""
  quant_storage, _ = _parse_quant_storage(storage_mnemonic)
  return (
      f'!quant.uniform<{quant_storage}:{expressed_mnemonic},'
      f' {_DEFAULT_QUANT_SCALE}>'
  )


def _parse_quant_storage(storage_mnemonic: str) -> tuple[str, str]:
  """Maps a Clover integer storage mnemonic to `(quant_storage, mlir_int_attr)`."""
  stripped = storage_mnemonic.strip()
  if stripped.startswith('ui') and stripped[2:].isdigit():
    return (f'u{stripped[2:]}', stripped)
  if stripped.startswith('si') and stripped[2:].isdigit():
    return (f'i{stripped[2:]}', f'i{stripped[2:]}')
  if stripped.startswith('i') and stripped[1:].isdigit():
    return (stripped, stripped)
  return ('i8', 'i8')


def _parse_parameterized_quant(raw_elem: str) -> tuple[str, str, str] | None:
  """Parses `quantized<storage, expressed>` into `(q_store, int_attr, expr)`."""
  if not (raw_elem.startswith('quantized<') and raw_elem.endswith('>')):
    return None
  try:
    parsed = clover_types.QuantizedType.parse(raw_elem)
  except ValueError:
    return None
  storage_mnemonic = (
      parsed.storage_type.mnemonic()
      if parsed.storage_type is not None
      else 'i8'
  )
  quant_storage, mlir_int_attr = _parse_quant_storage(storage_mnemonic)
  expressed = (
      parsed.expressed_type.mnemonic()
      if parsed.expressed_type is not None
      else 'f32'
  )
  return (quant_storage, mlir_int_attr, expressed)


_SIGNLESS_INT_RE = re.compile(r'^i([1-9][0-9]*)$')
_UNREPRESENTABLE_ATTR_LITERAL = '"invalid"'
_VARIADIC_MAX_RANK = 4


def _add_attr_bounds(
    bounds: dict[str, int],
    meta: StructMeta,
    max_int_attr: int,
    max_seq_len: int,
    req_keys: set[str] | None = None,
    list_attr_max_lens: Mapping[tuple[str, str], int] | None = None,
) -> None:
  """Populates integer and list attribute bounds on `bounds`."""
  overrides = list_attr_max_lens or {}
  for name, member in meta.attributes.items():
    inner = _unwrap_optional(member.type_str)
    if inner.startswith('!clover.list<'):
      bounds[f'len({name})'] = overrides.get(
          (meta.clover_op_name, name), max_seq_len
      )
      elem_type = inner.removeprefix('!clover.list<').removesuffix('>').strip()
      if _is_non_i1_int_elem(elem_type):
        bounds[f'max({name})'] = max_int_attr
    elif (req_keys is None or name in req_keys) and _is_non_i1_int_elem(inner):
      bounds[name] = max_int_attr


@functools.cache
def _attr_context() -> ir.Context:
  """Returns a cached MLIR Context for formatting types and attributes."""
  ctx = ir.Context()
  ctx.load_all_available_dialects()
  return ctx


def _bool_attr(attrs: Any, key: str) -> bool:
  """Returns bool attribute `key` from `attrs`, or `False` when absent."""
  return bool(ir.BoolAttr(attrs[key]).value) if key in attrs else False


def _build_constant_operand(
    operand_index: int,
    member_name: str,
    var_name: str,
    kind: z3_types.ConstantOperandKind,
    sample_result: sampler.SampleResult,
    raw_member: Any,
    tensor_type: str,
) -> ConstantOperand | None:
  """Materializes `ConstantOperand` when static, signless, and in-range."""
  if var_name in sample_result.sample:
    raw_val = sample_result.sample[var_name]
  else:
    flat = sample_result.flat_assignment
    if not flat or not flat.get(f'{var_name}.is_some', True):
      return None
    if kind == z3_types.ConstantOperandKind.INT or (
        (n := flat.get(f'len({var_name})')) is None
    ):
      raw_val = flat.get(var_name)
    else:
      elems = [flat.get(f'{var_name}[{i}]') for i in range(int(n))]
      raw_val = None if any(v is None for v in elems) else elems

  if _is_non_tensor_shaped_sample(raw_member):
    return None
  raw_t = _unwrap_tensor_dict(raw_member)
  if raw_val is None or '*' in tensor_type or '?' in tensor_type or not raw_t:
    return None
  elem = str(raw_t.get('element_type', ''))
  shape, int_bounds = raw_t.get('shape'), _int_type_bounds(elem)
  is_static = shape is not None and all(
      isinstance(d, int) and d >= 0 and d not in _DYNAMIC_DIMS for d in shape
  )
  if (
      not is_static
      or int_bounds is None
      or elem == 'i1'
      or _SIGNLESS_INT_RE.fullmatch(elem) is None
      or not tensor_type.endswith((f'<{elem}>', f'x{elem}>'))
  ):
    return None
  lo, hi = int_bounds
  dims = tuple(int(d) for d in shape)
  num_elements = math.prod(dims)

  match kind:
    case z3_types.ConstantOperandKind.INT:
      if isinstance(raw_val, (bool, Sequence, Mapping)) or num_elements <= 0:
        return None
      raw_seq: Sequence[Any] = (raw_val,)
    case z3_types.ConstantOperandKind.INTS:
      if isinstance(raw_val, (str, bytes)) or not isinstance(raw_val, Sequence):
        return None
      raw_seq = raw_val
    case _:
      raise ValueError(f'Unhandled ConstantOperandKind: {kind}')

  if any(isinstance(v, bool) or not isinstance(v, (int, str)) for v in raw_seq):
    return None
  try:
    int_vals = tuple(int(v) for v in raw_seq if isinstance(v, (int, str)))
  except ValueError:
    return None
  if any(v < lo or v > hi for v in int_vals):
    return None

  if kind == z3_types.ConstantOperandKind.INT:
    lit = f'[{int_vals[0]}]' if dims == (1,) else str(int_vals[0])
    val_str = f'dense<{lit}> : {tensor_type}'
  else:
    if len(int_vals) != (1 if not dims else num_elements):
      return None
    if not dims:
      lit = str(int_vals[0])
    elif num_elements == 0:
      lit = ''
    else:
      lit = _format_nested_dense_elements(int_vals, dims)
    val_str = f'dense<{lit}> : {tensor_type}'
  return ConstantOperand(
      operand_index, tensor_type, val_str, kind, member_name, dims, int_vals
  )


def _format_attr_value(
    attr_name: str,
    type_str: str,
    cpp_type: str,
    val: Any,
    results: Sequence[MemberMeta],
    res: sampler.SampleResult,
    cfg: DialectBridgeConfig = DEFAULT_BRIDGE_CONFIG,
) -> str:
  """Formats a sampled attribute value as an MLIR attribute literal string."""
  inner = _unwrap_optional(type_str)
  if inner.startswith('!clover.typeref<'):
    enum_name = inner.removeprefix('!clover.typeref<').removesuffix('>').strip()
    dialect = res.op_name.split('.', 1)[0] if '.' in res.op_name else 'clover'
    qualified = f'{dialect}.{enum_name}' if '.' not in enum_name else enum_name
    prefix = (
        cfg.enum_attr_prefixes.get(qualified)
        or cfg.enum_attr_prefixes.get(enum_name)
        or f'#{clover_op_to_mlir_name(qualified)}'
    )
    return f'{prefix}<{val}>'

  if inner.startswith('!clover.list<'):
    list_elem = inner.removeprefix('!clover.list<').removesuffix('>').strip()
    spec = clover_utils.get_dense_array_attr_spec(cpp_type)
    if spec is not None:
      if spec.mlir_element_type == 'i1':
        return _format_dense_array(
            spec.mlir_element_type,
            ['true' if bool(x) else 'false' for x in val],
        )
      if spec.is_float:
        fmt = _MNEMONIC_TO_FLOAT_FORMAT[spec.mlir_element_type]
        suffix = f' : {spec.mlir_element_type}'
        return _format_dense_array(
            spec.mlir_element_type,
            [
                _format_float_attr_literal(fmt, float(x)).removesuffix(suffix)
                for x in val
            ],
        )
    if (int_bounds := _int_type_bounds(list_elem)) is None:
      raise ValueError(
          f'Unsupported list attribute element type for {attr_name}: {type_str}'
      )
    lo, hi = int_bounds
    int_vals = [max(lo, min(hi, int(x))) for x in val]
    if spec is not None and spec.int_bit_width is not None:
      arr_lo = -(1 << (spec.int_bit_width - 1))
      arr_hi = (1 << (spec.int_bit_width - 1)) - 1
      return _format_dense_array(
          spec.mlir_element_type,
          [max(arr_lo, min(arr_hi, x)) for x in int_vals],
      )
    if cpp_type == '::mlir::ArrayAttr':
      return f'[{", ".join(f"{x} : {list_elem}" for x in int_vals)}]'
    is_signed = cpp_type != '::mlir::DenseIntElementsAttr' and (
        list_elem.startswith('si')
    )
    dt = list_elem[1:] if is_signed else list_elem
    if (res.op_name, attr_name) in cfg.pair_matrix_attrs and (
        len(int_vals) % _PAIR_MATRIX_COLS == 0
    ):
      if not int_vals:
        return f'dense<> : tensor<0x{_PAIR_MATRIX_COLS}x{dt}>'
      rows = ', '.join(
          f'[{int_vals[i]}, {int_vals[i + 1]}]'
          for i in range(0, len(int_vals), _PAIR_MATRIX_COLS)
      )
      return f'dense<[{rows}]> : tensor<{len(int_vals) // 2}x2x{dt}>'
    return (
        f'dense<[{", ".join(map(str, int_vals))}]> :'
        f' tensor<{len(int_vals)}x{dt}>'
    )

  if inner.startswith('!clover.attribute'):
    key = f'{attr_name}.type'
    elem = str(res.sample.get(key) or res.flat_assignment.get(key, 'i32'))
    r0_t = (
        _unwrap_tensor_dict(res.sample.get(results[0].name))
        if results
        else None
    )
    r0_elem = str(r0_t.get('element_type', '')) if r0_t else ''
    if (
        results
        and (
            q_r0 := _quant_storage_types(
                res.op_name, results[0].name, r0_elem, cfg
            )
        )
        is not None
        and _is_non_i1_int_elem(elem)
    ):
      return f'0 : {q_r0[1]}'
    if elem in ('bool', 'i1'):
      return 'true'
    if (
        _quant_storage_types(res.op_name, attr_name, elem, cfg) is not None
        or elem.startswith(('complex<', 'list'))
        or (elem.startswith('Complex') and elem != 'Complex')
        or elem in ('any', '*', 'NoneType', 'none', 'str')
    ):
      return _UNREPRESENTABLE_ATTR_LITERAL
    mlir_type = _format_mlir_elem_type(res.op_name, attr_name, elem, cfg)
    if mlir_type == 'f8E8M0FNU':
      return '1.0 : f8E8M0FNU'
    if mlir_type in _MNEMONIC_TO_FLOAT_FORMAT:
      return f'0.0 : {mlir_type}'
    if _is_non_i1_int_elem(mlir_type):
      return f'0 : {mlir_type}'
    if mlir_type == 'i1':
      return 'true'
    raise ValueError(
        f'Unsupported !clover.attribute type for {attr_name}: {elem}'
    )

  if inner in ('!clover.string', 'str') or isinstance(val, str):
    return str(ir.StringAttr.get(str(val), context=_attr_context()))
  if (fmt := _MNEMONIC_TO_FLOAT_FORMAT.get(inner)) is not None:
    return _format_float_attr_literal(fmt, float(val))
  if inner in ('bool', 'i1') or isinstance(val, bool):
    return 'true' if bool(val) else 'false'
  if (int_bounds := _int_type_bounds(inner)) is not None:
    lo, hi = int_bounds
    return f'{max(lo, min(hi, int(val)))} : {inner}'
  raise ValueError(f'Unsupported attribute type for {attr_name}: {type_str}')


def _format_float_attr_literal(fmt: fp.FloatFormat, fval: float) -> str:
  """Formats `fval` as an MLIR `FloatAttr` literal string for `fmt`."""
  has_inf, has_nan, has_sz, max_f, min_f = _FLOAT_FORMAT_DOMAINS[fmt]
  props = fp.FLOAT_FORMAT_PROPERTIES[fmt]
  if math.isnan(fval):
    target = float('nan') if has_nan else 0.0
  elif math.isinf(fval):
    target = fval if has_inf else (max_f if fval > 0 else min_f)
  elif fval == 0.0:
    target = (
        min_f
        if fmt == fp.FloatFormat.F8_E8M0FNU
        else (math.copysign(0.0, fval) if has_sz else 0.0)
    )
  else:
    target = max(min_f, min(max_f, fval))
  with _attr_context(), ir.Location.unknown():
    assert props.mlir_getter is not None
    return str(ir.FloatAttr.get(props.mlir_getter(), target))


def _format_dense_array(elem_type: str, vals: Sequence[int | str]) -> str:
  """Formats `vals` as an MLIR `DenseArrayAttr` (`array<T: ...>`)."""
  return (
      f'array<{elem_type}: {", ".join(map(str, vals))}>'
      if vals
      else f'array<{elem_type}>'
  )


def _format_io_types(
    op_name: str,
    members: Sequence[MemberMeta],
    sample: Mapping[str, Any],
    cfg: DialectBridgeConfig,
) -> tuple[list[str], list[int], list[tuple[int, str, Any, str]]]:
  """Formats operand or result member types and tracks segment counts."""
  types: list[str] = []
  seg_sizes: list[int] = []
  singles: list[tuple[int, str, Any, str]] = []
  for m in members:
    raw = sample.get(m.name)
    is_absent = raw is None or (
        isinstance(raw, Mapping)
        and (
            ('tensor' in raw and raw['tensor'] is None)
            or ('shaped' in raw and raw['shaped'] is None)
        )
    )
    if m.is_variadic:
      items = raw if isinstance(raw, (list, tuple)) else []
      seg_sizes.append(len(items))
      if m.type_str.startswith('!clover.list<!clover.value<'):
        elem_type_str = m.type_str.removeprefix('!clover.list<').removesuffix(
            '>'
        )
        types.extend(
            _format_value_type(op_name, m.name, elem_type_str, item, cfg)
            for item in items
        )
      else:
        types.extend(
            _format_tensor_type(op_name, m.name, item, cfg) for item in items
        )
    elif m.is_optional and is_absent:
      seg_sizes.append(0)
    else:
      idx = len(types)
      if _unwrap_optional(m.type_str).startswith('!clover.value<'):
        t_str = _format_value_type(op_name, m.name, m.type_str, raw, cfg)
      else:
        t_str = _format_tensor_type(op_name, m.name, raw, cfg)
      types.append(t_str)
      seg_sizes.append(1)
      singles.append((idx, m.name, raw, t_str))
  return types, seg_sizes, singles


def _format_mlir_elem_type(
    op_name: str,
    member: str,
    raw_elem: str,
    cfg: DialectBridgeConfig = DEFAULT_BRIDGE_CONFIG,
) -> str:
  """Maps a Clover element-type name to its MLIR element-type string."""
  if (
      override := cfg.elem_type_overrides.get((op_name, member, raw_elem))
  ) is not None:
    return override
  if raw_elem in ('any', '*', 'NoneType', 'none') or raw_elem.startswith(
      'list'
  ):
    return 'f32'
  if raw_elem == 'bool':
    return 'i1'
  if raw_elem in ('ComplexF32', 'complex<f32>'):
    return 'complex<f32>'
  if raw_elem.startswith('complex<') and raw_elem.endswith('>'):
    inner = raw_elem[len('complex<') : -1].strip()
    if inner in _COMPLEX_FLOAT_ELEM_TYPES or _INT_TYPE_RE.fullmatch(inner):
      return f'complex<{inner}>'
    raise ValueError(
        f'Cannot render element type {raw_elem!r} of {op_name}.{member}'
        ' faithfully as MLIR complex<T> (T must be an integer or one of'
        f' {sorted(_COMPLEX_FLOAT_ELEM_TYPES)})'
    )
  if raw_elem == 'str':
    return 'i8'
  if (parsed_q := _parse_parameterized_quant(raw_elem)) is not None:
    return (
        f'!quant.uniform<{parsed_q[0]}:{parsed_q[2]}, {_DEFAULT_QUANT_SCALE}>'
    )
  if (q := _quant_storage_types(op_name, member, raw_elem, cfg)) is not None:
    return f'!quant.uniform<{q[0]}:f32, {_DEFAULT_QUANT_SCALE}>'
  return raw_elem


def _format_nested_dense_elements(
    vals: Sequence[int], shape: Sequence[int]
) -> str:
  """Recursively formats flat integer values into nested dense brackets."""
  if not shape:
    return str(vals[0]) if vals else '0'
  if len(shape) == 1:
    return f'[{", ".join(map(str, vals))}]'
  stride = math.prod(shape[1:])
  chunks = [
      _format_nested_dense_elements(
          vals[i * stride : (i + 1) * stride], shape[1:]
      )
      for i in range(shape[0])
  ]
  return f'[{", ".join(chunks)}]'


def _is_renderable_complex_str(raw_type: str) -> bool:
  """Returns whether `raw_type` is a `complex<T>` that MLIR renders faithfully."""
  if not (raw_type.startswith('complex<') and raw_type.endswith('>')):
    return False
  inner = raw_type[len('complex<') : -1].strip()
  return (
      inner in _COMPLEX_FLOAT_ELEM_TYPES
      or _INT_TYPE_RE.fullmatch(inner) is not None
  )


def _format_value_type(
    op_name: str,
    member: str,
    type_str: str,
    raw_member: Any,
    cfg: DialectBridgeConfig = DEFAULT_BRIDGE_CONFIG,
) -> str:
  """Formats a `!clover.value<T>` operand or result into an MLIR type."""
  if isinstance(raw_member, Mapping) and (
      ('tensor' in raw_member and raw_member.get('tensor') is None)
      or ('shaped' in raw_member and raw_member.get('shaped') is None)
  ):
    return 'none'
  if raw_member is None and type_str.startswith('!clover.optional<'):
    return 'none'
  if (
      isinstance(raw_member, Mapping)
      and 'element_type' in (_unwrap_tensor_dict(raw_member) or {})
  ):
    return _format_tensor_type(op_name, member, raw_member, cfg)
  raw_type = (
      raw_member.get('type')
      if isinstance(raw_member, Mapping) and 'type' in raw_member
      else raw_member
  )
  if isinstance(raw_type, str) and raw_type:
    if raw_type.startswith('opaque_runtime_type!'):
      return 'none'
    if raw_type == 'str':
      return '!clover.string'
    is_renderable = (
        (op_name, member, raw_type) in cfg.elem_type_overrides
        or raw_type in ('bool', 'ComplexF32', 'complex<f32>', 'index')
        or bool(_INT_TYPE_RE.fullmatch(raw_type))
        or raw_type in _MNEMONIC_TO_FLOAT_FORMAT
        or _is_renderable_complex_str(raw_type)
        or _parse_parameterized_quant(raw_type) is not None
        or _quant_storage_types(op_name, member, raw_type, cfg) is not None
    )
    if not is_renderable:
      return 'none'
    return _format_mlir_elem_type(op_name, member, raw_type, cfg)
  unwrapped = _unwrap_optional(type_str)
  if unwrapped.startswith('!clover.value<') and unwrapped.endswith('>'):
    inner = unwrapped[len('!clover.value<') : -1].strip()
    match inner:
      case '!clover.runtime_type':
        return 'none' if raw_member is None else 'f32'
      case '!clover.string':
        return '!clover.string'
      case '!clover.typeref<tensor>' | '!clover.typeref<Tensor>':
        return 'tensor<f32>'
      case '!clover.typeref<shaped>':
        return 'memref<f32>'
      case _:
        if inner.startswith('!clover.'):
          return 'none'
        if inner.startswith('complex<') and not _is_renderable_complex_str(
            inner
        ):
          return 'none'
        return _format_mlir_elem_type(op_name, member, inner, cfg)
  return 'none'


def _format_tensor_type(
    op_name: str,
    member: str,
    raw_member: Any,
    cfg: DialectBridgeConfig = DEFAULT_BRIDGE_CONFIG,
) -> str:
  """Formats a sampled tensor or shaped dictionary into an MLIR type."""
  t_val = _unwrap_tensor_dict(raw_member)
  if t_val is None or 'element_type' not in t_val:
    return 'none'
  elem = _format_mlir_elem_type(
      op_name, member, str(t_val['element_type']), cfg
  )
  prefix = 'memref' if _is_non_tensor_shaped_sample(raw_member) else 'tensor'
  if prefix == 'memref' and elem.startswith('!quant.'):
    raise ValueError(
        f'Cannot render quantized element type {t_val["element_type"]!r} of'
        f' {op_name}.{member} as MLIR memref<...> (QuantizedType does not'
        ' implement MemRefElementTypeInterface)'
    )
  if (shape := t_val.get('shape')) is None:
    return f'{prefix}<*x{elem}>'
  if not shape:
    return f'{prefix}<{elem}>'
  dims = ['?' if d in _DYNAMIC_DIMS else str(int(d)) for d in shape]
  return f"{prefix}<{'x'.join(dims)}x{elem}>"


def _group_const_sources(
    sources: Mapping[str, z3_types.ConstantOperandSource],
) -> _MemberConsts:
  """Groups constant operand variables by their originating struct member."""
  by_member: _MemberConsts = {}
  for var_name, src in sources.items():
    if src.member_name is not None:
      by_member.setdefault(src.member_name, []).append((var_name, src.kind))
  return by_member


def _int_type_bounds(type_str: str) -> tuple[int, int] | None:
  """Returns inclusive `(min_val, max_val)` for `(s|u)?i<width>`, or `None`."""
  if (m := _INT_TYPE_RE.fullmatch(type_str)) is None:
    return None
  prefix, width = m.group(1), int(m.group(2))
  if prefix == 'u' or (prefix is None and width == 1):
    return (0, (1 << width) - 1)
  return (-(1 << (width - 1)), (1 << (width - 1)) - 1)


def _is_non_i1_int_elem(type_str: str) -> bool:
  """Returns True if `type_str` is a concrete integer type other than `i1`."""
  return type_str != 'i1' and _int_type_bounds(type_str) is not None


def _is_non_tensor_shaped_sample(raw_member: Any) -> bool:
  """Returns True if `raw_member` represents a non-tensor `shaped` sample."""
  return isinstance(raw_member, Mapping) and 'shaped' in raw_member


def _is_shaped_type_str(type_str: str) -> bool:
  """Returns True if `type_str` names a `tensor` or `shaped` Clover type."""
  return any(tag in type_str for tag in ('<shaped>', '<tensor>', '<Tensor>'))


def _parse_module(module: ir.Module | str) -> ir.Module:
  """Returns `module` as an `ir.Module`, parsing text with Clover registered."""
  if isinstance(module, ir.Module):
    return module
  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown():
    return ir.Module.parse(module, ctx)


def _quant_storage_types(
    op_name: str,
    member: str,
    raw_elem: str,
    cfg: DialectBridgeConfig,
) -> tuple[str, str] | None:
  """Returns `(quant_storage, mlir_int_attr)` if `raw_elem` is quantized."""
  if raw_elem not in _QUANT_STORAGE_TYPES and not raw_elem.startswith(
      'quantized'
  ):
    return None
  override = cfg.elem_type_overrides.get((op_name, member, raw_elem), '')
  if override.startswith('!quant.uniform<'):
    q_store = override.removeprefix('!quant.uniform<').split(':', 1)[0].strip()
    is_u = q_store.startswith('u') and q_store[1:].isdigit()
    return (q_store, f'ui{q_store[1:]}' if is_u else q_store)
  if (parsed_q := _parse_parameterized_quant(raw_elem)) is not None:
    return (parsed_q[0], parsed_q[1])
  return _QUANT_STORAGE_TYPES.get(raw_elem, ('i8', 'i8'))


def _resolve_constant_sources(
    module: ir.Module,
    op_name: str,
    constant_operand_sources: (
        Mapping[str, z3_types.ConstantOperandSource] | None
    ),
) -> dict[str, z3_types.ConstantOperandSource]:
  """Resolves or discovers `ConstantOperandSource`s for `op_name`."""
  if constant_operand_sources is None:
    if not any(
        op.operation.name == 'func.func' for op in module.body.operations
    ):
      return {}
    return dict(z3_emitter_lib.analyze_verifier_inputs(module, op_name)[1])
  normalized: dict[str, z3_types.ConstantOperandSource] = {}
  for var_name, target in constant_operand_sources.items():
    if not isinstance(target, z3_types.ConstantOperandSource):
      raise ValueError(
          f'Unsupported constant_operand_sources entry for {var_name}:'
          f' {target!r}'
      )
    normalized[var_name] = target
  return normalized


def _unwrap_optional(type_str: str) -> str:
  """Unwraps `!clover.optional<T>` if present."""
  if type_str.startswith('!clover.optional<'):
    return type_str.removeprefix('!clover.optional<').removesuffix('>').strip()
  return type_str


def _unwrap_tensor_dict(raw_member: Any) -> Mapping[str, Any] | None:
  """Unwraps a sampled tensor/shaped mapping (`{'tensor': ...}` or `{'shaped': ...}`)."""
  if raw_member is None or isinstance(raw_member, str):
    return None
  if isinstance(raw_member, Mapping) and 'tensor' in raw_member:
    t_val = raw_member['tensor']
  elif isinstance(raw_member, Mapping) and 'shaped' in raw_member:
    t_val = raw_member['shaped']
  else:
    t_val = raw_member
  return t_val if isinstance(t_val, Mapping) else None


def clover_op_to_mlir_name(clover_op_name: str) -> str:
  """Converts `<dialect>.<CamelCase>Op` to `<dialect>.<snake_case>`."""
  p, cls = (
      clover_op_name.split('.', 1)
      if '.' in clover_op_name
      else ('', clover_op_name)
  )
  s1 = re.sub(r'([A-Z0-9]+)([A-Z][a-z])', r'\1_\2', cls.removesuffix('Op'))
  snake = re.sub(r'([a-z])([A-Z0-9])', r'\1_\2', s1).lower()
  return f'{p}.{snake}' if p else snake


def default_bounds(
    module: ir.Module | str,
    op_name: str,
    *,
    max_int_attr: int = _DEFAULT_MAX_INT_ATTR,
    max_rank: int = _DEFAULT_MAX_RANK,
    max_seq_len: int = _DEFAULT_MAX_SEQ_LEN,
) -> dict[str, int]:
  """Builds evaluation-time Z3 bounds for `op_name` in differential testing."""
  parsed_mod = _parse_module(module)
  meta = extract_struct_meta(parsed_mod, op_name)
  bounds: dict[str, int] = {}
  req_keys = {
      req.key
      for req in z3_emitter_lib.list_required_bounds(parsed_mod, op_name)
  }
  for m in (*meta.operands, *meta.results):
    if m.is_variadic:
      bounds[f'len({m.name})'] = min(max_seq_len, _DEFAULT_MAX_VARIADIC_LEN)
      if _is_shaped_type_str(m.type_str):
        bounds[f'len({m.name}.shape)'] = min(
            max_rank, _DEFAULT_MAX_VARIADIC_RANK
        )
        bounds[f'max({m.name}.shape)'] = max_int_attr
    elif _is_shaped_type_str(m.type_str):
      bounds[f'len({m.name}.shape)'] = max_rank
      bounds[f'max({m.name}.shape)'] = max_int_attr
    elif m.name in req_keys or m.type_str.startswith(('i', 'si', 'ui')):
      bounds[m.name] = max_int_attr
  _add_attr_bounds(bounds, meta, max_int_attr, max_seq_len, req_keys)
  for req_key in req_keys:
    bounds.setdefault(
        req_key, max_rank if '.shape)' in req_key else max_seq_len
    )
  return bounds


def _unwrap_list_and_value_elem(type_str: str) -> tuple[bool, bool, str]:
  """Unwraps optional/list/value layers into `(is_list, is_value, inner)`."""
  unwrapped = _unwrap_optional(type_str)
  is_list = unwrapped.startswith('!clover.list<') and unwrapped.endswith('>')
  if is_list:
    unwrapped = _unwrap_optional(unwrapped[len('!clover.list<') : -1].strip())
  is_value = unwrapped.startswith('!clover.value<') and unwrapped.endswith('>')
  if is_value:
    unwrapped = _unwrap_optional(unwrapped[len('!clover.value<') : -1].strip())
  return is_list, is_value, unwrapped


def _module_shaped_struct_names(module: ir.Module) -> frozenset[str]:
  """Returns struct names in `module` that are `shaped`, `tensor`, or subtypes."""
  parents: dict[str, str] = {}
  declared: set[str] = set()
  for op in module.body.operations:
    if (
        op.operation.name != 'clover.declare_struct'
        or 'sym_name' not in op.attributes
    ):
      continue
    name = ir.StringAttr(op.attributes['sym_name']).value
    declared.add(name)
    if 'parent' in op.attributes:
      parents[name] = ir.StringAttr(op.attributes['parent']).value
  shaped_names: set[str] = set()
  for name in declared:
    curr: str | None = name
    seen: set[str] = set()
    while curr is not None and curr not in seen:
      if curr in ('shaped', 'tensor'):
        shaped_names.add(name)
        break
      seen.add(curr)
      curr = parents.get(curr)
  return frozenset(shaped_names)


def _needs_shape_bounds(
    type_str: str,
    is_variadic: bool,
    shaped_structs: frozenset[str],
) -> bool:
  """Returns whether an operand/result needs `len(.shape)` / `max(.shape)`."""
  if _is_shaped_type_str(type_str):
    return True
  is_list, is_value, inner = _unwrap_list_and_value_elem(type_str)
  if is_variadic and not is_value:
    return True
  if is_value and is_list and inner == '!clover.runtime_type':
    return bool(shaped_structs)
  if inner.startswith('!clover.typeref<') and inner.endswith('>'):
    return inner[len('!clover.typeref<') : -1].strip() in shaped_structs
  return False


def derive_sampler_bounds(
    module: ir.Module | str,
    op_name: str,
    *,
    config: DialectBridgeConfig | None = None,
    max_dim: int = _DEFAULT_MAX_DIM,
    max_int_attr: int = _DEFAULT_MAX_INT_ATTR,
    max_rank: int = _DEFAULT_MAX_RANK,
    max_seq_len: int = _DEFAULT_MAX_SEQ_LEN,
    max_variadic_len: int = _DEFAULT_MAX_VARIADIC_LEN,
) -> dict[str, int]:
  """Derives evaluation-time Z3 bounds for positive and negative sampling."""
  cfg = config if config is not None else DEFAULT_BRIDGE_CONFIG
  parsed_mod = _parse_module(module)
  meta = extract_struct_meta(parsed_mod, op_name)
  if any(op.operation.name == 'func.func' for op in parsed_mod.body.operations):
    required_bounds, constant_sources = z3_emitter_lib.analyze_verifier_inputs(
        parsed_mod, op_name
    )
  else:
    required_bounds, constant_sources = [], {}
  const_by_member = _group_const_sources(constant_sources)

  shaped_structs = _module_shaped_struct_names(parsed_mod)
  has_variadic_in = any(m.is_variadic for m in meta.operands)
  in_rank_cap = (
      min(max_rank, _VARIADIC_MAX_RANK) if has_variadic_in else max_rank
  )
  out_rank_cap = in_rank_cap + cfg.packed_output_rank_deltas.get(op_name, 0)
  var_len_cap = min(max_seq_len, max_variadic_len)

  bounds: dict[str, int] = {}
  for m in meta.operands:
    if m.name in const_by_member and not m.is_variadic:
      entries = const_by_member[m.name]
      has_ints = any(k == z3_types.ConstantOperandKind.INTS for _, k in entries)
      const_rank_cap = cfg.constant_operand_max_ranks.get(
          (op_name, m.name), 1 if has_ints else 0
      )
      bounds[f'len({m.name}.shape)'] = const_rank_cap
      bounds[f'max({m.name}.shape)'] = (
          max_rank if has_ints or const_rank_cap > 0 else max_dim
      )
      for var_name, kind in entries:
        match kind:
          case z3_types.ConstantOperandKind.INT:
            bounds[var_name] = max_int_attr
          case z3_types.ConstantOperandKind.INTS:
            bounds[f'len({var_name})'] = (
                max_rank if const_rank_cap <= 1 else const_rank_cap * max_rank
            )
            bounds[f'max({var_name})'] = max_int_attr
          case _:
            raise ValueError(f'Unhandled ConstantOperandKind: {kind}')
    elif m.is_variadic or _needs_shape_bounds(
        m.type_str, m.is_variadic, shaped_structs
    ):
      if m.is_variadic:
        bounds[f'len({m.name})'] = var_len_cap
      if _needs_shape_bounds(m.type_str, m.is_variadic, shaped_structs):
        bounds[f'len({m.name}.shape)'] = in_rank_cap
        bounds[f'max({m.name}.shape)'] = max_dim
    elif _is_non_i1_int_elem(_unwrap_optional(m.type_str)):
      bounds[m.name] = max_int_attr

  for m in meta.results:
    if m.is_variadic or _needs_shape_bounds(
        m.type_str, m.is_variadic, shaped_structs
    ):
      if m.is_variadic:
        bounds[f'len({m.name})'] = var_len_cap
      if _needs_shape_bounds(m.type_str, m.is_variadic, shaped_structs):
        bounds[f'len({m.name}.shape)'] = out_rank_cap
        bounds[f'max({m.name}.shape)'] = max_dim

  _add_attr_bounds(
      bounds,
      meta,
      max_int_attr,
      max_seq_len,
      list_attr_max_lens=cfg.list_attr_max_lens,
  )
  for req in required_bounds:
    bounds.setdefault(
        req.key, in_rank_cap if '.shape)' in req.key else max_seq_len
    )
  return bounds


def extract_struct_meta(
    module: ir.Module | str, clover_op_name: str
) -> StructMeta:
  """Extracts structured metadata from `clover.declare_struct`."""
  parsed_mod = _parse_module(module)
  struct_op = next(
      (
          op
          for op in parsed_mod.body.operations
          if op.operation.name == 'clover.declare_struct'
          and ir.StringAttr(op.attributes['sym_name']).value == clover_op_name
      ),
      None,
  )
  if struct_op is None:
    raise ValueError(f'Unknown Clover operation struct: {clover_op_name}')

  op_attrs = struct_op.attributes
  mlir_name = (
      ir.StringAttr(op_attrs['mlir_op_name']).value
      if 'mlir_op_name' in op_attrs
      else clover_op_to_mlir_name(clover_op_name)
  )
  op_segs = _bool_attr(op_attrs, 'has_operand_segments')
  res_segs = _bool_attr(op_attrs, 'has_result_segments')

  ins: list[tuple[int, MemberMeta]] = []
  outs: list[tuple[int, MemberMeta]] = []
  attrs: dict[str, MemberMeta] = {}
  for entry_attr in ir.ArrayAttr(op_attrs['members']):
    d = ir.DictAttr(entry_attr)
    name = ir.StringAttr(d['name']).value
    type_str = str(ir.TypeAttr(d['type']).value) if 'type' in d else ''
    cpp_type = ir.StringAttr(d['cpp_type']).value if 'cpp_type' in d else ''
    idx_key = (
        'ods_operand_index'
        if 'ods_operand_index' in d
        else ('ods_result_index' if 'ods_result_index' in d else '')
    )
    is_var = (
        _bool_attr(d, 'is_variadic')
        if 'is_variadic' in d
        else (bool(idx_key) and type_str.startswith('!clover.list<'))
    )
    ods_idx = ir.IntegerAttr(d[idx_key]).value if idx_key else None
    member = MemberMeta(
        cpp_type, _bool_attr(d, 'is_optional'), is_var, name, ods_idx, type_str
    )
    if idx_key:
      assert ods_idx is not None
      target = ins if idx_key == 'ods_operand_index' else outs
      target.append((ods_idx, member))
    else:
      attrs[name] = member

  ins_t = tuple(m for _, m in sorted(ins, key=lambda x: x[0]))
  outs_t = tuple(m for _, m in sorted(outs, key=lambda x: x[0]))
  if not op_segs and sum(m.is_variadic or m.is_optional for m in ins_t) > 1:
    raise ValueError(
        'Multiple variadic or optional operand groups require'
        f' has_operand_segments: {clover_op_name}'
    )
  if not res_segs and sum(m.is_variadic or m.is_optional for m in outs_t) > 1:
    raise ValueError(
        'Multiple variadic or optional result groups require'
        f' has_result_segments: {clover_op_name}'
    )
  return StructMeta(
      attrs, clover_op_name, op_segs, res_segs, mlir_name, ins_t, outs_t
  )


def sample_to_mlir_spec(
    module: ir.Module | str,
    sample_result: sampler.SampleResult | Mapping[str, Any],
    *,
    clover_op_name: str | None = None,
    config: DialectBridgeConfig | None = None,
    constant_operand_sources: (
        Mapping[str, z3_types.ConstantOperandSource] | None
    ) = None,
) -> MlirOpSpec:
  """Converts a single sample into an `MlirOpSpec`."""
  cfg = config if config is not None else DEFAULT_BRIDGE_CONFIG
  if isinstance(sample_result, sampler.SampleResult):
    res = sample_result
  else:
    if clover_op_name is None:
      raise ValueError(
          'clover_op_name must be provided when sample_result is a raw mapping'
      )
    res = sampler.SampleResult(clover_op_name, dict(sample_result), {}, 0)
  op_name, sample = res.op_name, res.sample

  parsed_mod = _parse_module(module)
  meta = extract_struct_meta(parsed_mod, op_name)
  const_by_member = _group_const_sources(
      _resolve_constant_sources(parsed_mod, op_name, constant_operand_sources)
  )
  in_t, op_segs, present_ins = _format_io_types(
      op_name, meta.operands, sample, cfg
  )
  out_t, res_segs, _ = _format_io_types(op_name, meta.results, sample, cfg)
  const_ops: list[ConstantOperand] = []
  for val_idx, m_name, raw_val, t_str in present_ins:
    for var_name, kind in const_by_member.get(m_name, ()):
      if (
          c_op := _build_constant_operand(
              val_idx, m_name, var_name, kind, res, raw_val, t_str
          )
      ) is not None:
        const_ops.append(c_op)
        break

  attrs = {
      k: _format_attr_value(
          k, m.type_str, m.cpp_type, sample[k], meta.results, res, cfg
      )
      for k, m in meta.attributes.items()
      if sample.get(k) is not None
  }
  if meta.has_operand_segments and 'operandSegmentSizes' not in attrs:
    attrs['operandSegmentSizes'] = _format_dense_array('i32', op_segs)
  if meta.has_result_segments and 'resultSegmentSizes' not in attrs:
    attrs['resultSegmentSizes'] = _format_dense_array('i32', res_segs)
  target_idx = (
      sample_result.target_assertion_index
      if isinstance(sample_result, negative_sampler.InvalidSampleResult)
      else getattr(sample_result, 'target_assertion_index', None)
  )
  target_hint = (
      sample_result.target_assertion_hint
      if isinstance(sample_result, negative_sampler.InvalidSampleResult)
      else str(getattr(sample_result, 'target_assertion_hint', '') or '')
  )
  t_in, t_out = tuple(in_t), tuple(out_t)
  c_ops, groups = tuple(const_ops), tuple(op_segs)
  return MlirOpSpec(
      op_name,
      meta.mlir_op_name,
      t_in,
      t_out,
      attrs,
      c_ops,
      groups,
      target_idx,
      target_hint,
  )


def specs_to_jsonl(specs: Sequence[MlirOpSpec]) -> str:
  """Serializes a sequence of `MlirOpSpec`s into JSONL format."""
  return '\n'.join(json.dumps(s.to_dict(), sort_keys=True) for s in specs)


def suite_to_mlir_specs(
    module: ir.Module | str,
    suite: sampler.SamplingSuiteBase,
    *,
    config: DialectBridgeConfig | None = None,
    constant_operand_sources: (
        Mapping[str, z3_types.ConstantOperandSource] | None
    ) = None,
) -> tuple[MlirOpSpec, ...]:
  """Converts all samples in `suite` into `MlirOpSpec`s."""
  parsed_mod = _parse_module(module)
  sources = _resolve_constant_sources(
      parsed_mod, suite.op_name, constant_operand_sources
  )
  return tuple(
      sample_to_mlir_spec(
          parsed_mod, r, config=config, constant_operand_sources=sources
      )
      for r in suite.results
  )
