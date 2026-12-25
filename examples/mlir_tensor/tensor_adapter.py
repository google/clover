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

"""Upstream MLIR `tensor` dialect adapter for the Clover graph fuzzer."""

from collections.abc import Callable, Sequence
import re
import types
from typing import override

from clover import types as clover_types
from clover.sampler import sampler
from clover.testing import mlir_bridge
from clover.testing.graph_fuzzer import dialect_adapter

TENSOR_CLOVER_MLIR = (
    'examples/mlir_tensor/tensor_verifiers.clover.mlir'
)
TENSOR_CLOVER_OPT = (
    'examples/mlir_tensor/tensor-clover-opt'
)

# Repeat a unit dimension directly via `tensor.concat` up to this factor; larger
# broadcasts use `tensor.empty` + `tensor.concat` to keep emitted ops compact.
_MAX_DIRECT_BROADCAST_REPEATS = 16

_INT_DTYPE_RE = re.compile(r'^(i|si|ui)(1|2|4|8|16|32|64)$')

_FLOAT_BITWIDTHS: types.MappingProxyType[str, int] = types.MappingProxyType({
    'bf16': 16,
    'f16': 16,
    'f32': 32,
    'f64': 64,
})

# Intentional subset of MLIR `tensor` element types used for positive Z3
# graph synthesis:
# - Excludes sub-byte integers (`i2`/`i4`) and FP4/FP6/FP8 formats to focus
#   on standard arithmetic widths that convert cleanly across `arith` casts.
# - Excludes `index` because `clover.sampler.schema.ElementType` does not model
#   it (`_emit_cast` still supports `index` via `arith.index_cast` if seen).
# - Excludes `complex` and quantized types because `tensor.bitcast` rejects
#   them, so they cannot participate in general cross-dtype adapt chains.
# - Excludes non-standard widths (e.g., `i128`) outside `tensor_ops.clover`'s
#   `bitcast_width` table (`FINDINGS_TENSOR.md` #2).
_TENSOR_ELEM_TYPES: tuple[sampler.ElementType, ...] = (
    clover_types.BoolType(),
    clover_types.FloatType(clover_types.FloatFormat.BF16),
    clover_types.FloatType(clover_types.FloatFormat.F16),
    clover_types.FloatType(clover_types.FloatFormat.F32),
    clover_types.FloatType(clover_types.FloatFormat.F64),
    clover_types.IntegerType(8),
    clover_types.IntegerType(8, signed=False),
    clover_types.IntegerType(8, signed=True),
    clover_types.IntegerType(16),
    clover_types.IntegerType(16, signed=False),
    clover_types.IntegerType(16, signed=True),
    clover_types.IntegerType(32),
    clover_types.IntegerType(32, signed=False),
    clover_types.IntegerType(32, signed=True),
    clover_types.IntegerType(64),
    clover_types.IntegerType(64, signed=False),
    clover_types.IntegerType(64, signed=True),
)

_REPORT_ENV: types.MappingProxyType[str, str] = types.MappingProxyType(
    {'TENSOR_CLOVER_VERIFIER_MODE': 'report'}
)

_RUNNER_SPECS: types.MappingProxyType[str, dialect_adapter.RunnerSpec] = (
    types.MappingProxyType({
        'tensor-clover-opt': dialect_adapter.RunnerSpec(
            name='tensor-clover-opt',
            binary_resource_path=TENSOR_CLOVER_OPT,
            env_vars=_REPORT_ENV,
            base_args=(
                '--mlir-disable-threading',
                '--mlir-very-unsafe-disable-verifier-on-parsing',
                '--clover-verify-tensor',
                '--canonicalize',
                '--cse',
                '--clover-verify-tensor',
            ),
            accepts_stdin=True,
            default_save_positive_rejections=True,
        ),
        'tensor-clover-verify': dialect_adapter.RunnerSpec(
            name='tensor-clover-verify',
            binary_resource_path=TENSOR_CLOVER_OPT,
            env_vars=_REPORT_ENV,
            base_args=(
                '--mlir-disable-threading',
                '--mlir-very-unsafe-disable-verifier-on-parsing',
                '--clover-verify-tensor',
            ),
            accepts_stdin=True,
            default_save_positive_rejections=True,
        ),
    })
)


def _parse_castable_dtype(dtype: str) -> tuple[str, int] | None:
  """Returns `(kind, bitwidth)` for dtypes supported by `arith`/`tensor` casts.

  Args:
    dtype: MLIR element type spelling.

  Returns:
    `(kind, bitwidth)` where `kind` is one of `'float'`, `'index'`,
    `'signed'`, `'signless'`, or `'unsigned'`, or `None` if `dtype` is not
    supported for adaptation casts.
  """
  if dtype == 'index':
    return ('index', 64)
  if (float_width := _FLOAT_BITWIDTHS.get(dtype)) is not None:
    return ('float', float_width)
  match = _INT_DTYPE_RE.fullmatch(dtype)
  if match is None:
    return None
  prefix, width_str = match.group(1), match.group(2)
  width = int(width_str)
  if prefix == 'si':
    if width == 1:
      return None
    return ('signed', width)
  if prefix == 'ui':
    if width == 1:
      return None
    return ('unsigned', width)
  return ('signless', width)


def _format_dense_i64_array(values: Sequence[int]) -> str:
  """Formats an integer sequence as an MLIR `DenseI64ArrayAttr`."""
  if not values:
    return 'array<i64>'
  joined = ', '.join(str(val) for val in values)
  return f'array<i64: {joined}>'


def _emit_arith_cast(
    chain: dialect_adapter.AdaptChainBuilder,
    op_name: str,
    dst_dtype: str,
) -> None:
  """Emits a custom-syntax `arith.*` cast op preserving tensor shape."""
  dst_type = dialect_adapter.TensorType(
      shape=chain.cur_type.shape, dtype=dst_dtype
  )
  out_ssa = chain.alloc_ssa()
  chain.emit_op(
      f'    {out_ssa} = {op_name} {chain.cur_ssa} :'
      f' {chain.cur_type.to_mlir()} to {dst_type.to_mlir()}',
      out_ssa,
      dst_type,
  )


def _emit_cast(
    chain: dialect_adapter.AdaptChainBuilder, dst_dtype: str
) -> None:
  """Emits `tensor.bitcast` / `arith.*` cast ops converting to `dst_dtype`."""
  cur_parsed = _parse_castable_dtype(chain.cur_type.dtype)
  dst_parsed = _parse_castable_dtype(dst_dtype)
  if cur_parsed is None or dst_parsed is None:
    raise ValueError(
        f'Unsupported dtype cast {chain.cur_type.dtype!r} -> {dst_dtype!r}.'
    )
  cur_kind, cur_width = cur_parsed
  dst_kind, dst_width = dst_parsed

  if cur_width == dst_width and cur_kind != 'index' and dst_kind != 'index':
    chain.emit_unary(
        'tensor.bitcast',
        dialect_adapter.TensorType(shape=chain.cur_type.shape, dtype=dst_dtype),
    )
    return

  if cur_kind in ('signed', 'unsigned'):
    chain.emit_unary(
        'tensor.bitcast',
        dialect_adapter.TensorType(
            shape=chain.cur_type.shape, dtype=f'i{cur_width}'
        ),
    )
    cur_kind = 'signless'
  elif cur_kind == 'index':
    _emit_arith_cast(chain, 'arith.index_cast', 'i64')
    cur_kind = 'signless'
    cur_width = 64

  if dst_kind in ('signed', 'unsigned'):
    mid_dtype = f'i{dst_width}'
    mid_kind = 'signless'
    mid_width = dst_width
  elif dst_kind == 'index':
    mid_dtype = 'i64'
    mid_kind = 'signless'
    mid_width = 64
  else:
    mid_dtype = dst_dtype
    mid_kind = dst_kind
    mid_width = dst_width

  if chain.cur_type.dtype != mid_dtype:
    if cur_kind == 'signless' and mid_kind == 'signless':
      if mid_width > cur_width:
        op_name = 'arith.extui' if cur_width == 1 else 'arith.extsi'
      else:
        op_name = 'arith.trunci'
      _emit_arith_cast(chain, op_name, mid_dtype)
    elif cur_kind == 'float' and mid_kind == 'float':
      # Equal float widths already returned via the early `tensor.bitcast`.
      if mid_width > cur_width:
        _emit_arith_cast(chain, 'arith.extf', mid_dtype)
      else:
        _emit_arith_cast(chain, 'arith.truncf', mid_dtype)
    elif cur_kind == 'signless' and mid_kind == 'float':
      op_name = 'arith.uitofp' if cur_width == 1 else 'arith.sitofp'
      _emit_arith_cast(chain, op_name, mid_dtype)
    elif cur_kind == 'float' and mid_kind == 'signless':
      op_name = 'arith.fptoui' if mid_width == 1 else 'arith.fptosi'
      _emit_arith_cast(chain, op_name, mid_dtype)
    else:
      raise ValueError(
          f'Unhandled intermediate cast {chain.cur_type.dtype!r} ->'
          f' {mid_dtype!r}.'
      )

  if chain.cur_type.dtype != dst_dtype:
    if dst_kind in ('signed', 'unsigned'):
      chain.emit_unary(
          'tensor.bitcast',
          dialect_adapter.TensorType(
              shape=chain.cur_type.shape, dtype=dst_dtype
          ),
      )
    elif dst_kind == 'index':
      _emit_arith_cast(chain, 'arith.index_cast', 'index')


def _emit_reshape(
    chain: dialect_adapter.AdaptChainBuilder,
    dst_type: dialect_adapter.TensorType,
) -> None:
  """Emits an `arith.constant` shape tensor and a `tensor.reshape` op."""
  dst_shape = dst_type.static_shape
  if dst_shape is None:
    raise ValueError(f'Expected static target shape, got {dst_type!r}.')
  rank = len(dst_shape)
  shape_type = f'tensor<{rank}xi64>'
  if rank == 0:
    dense_attr = f'dense<> : {shape_type}'
  else:
    dims_str = ', '.join(str(dim) for dim in dst_shape)
    dense_attr = f'dense<[{dims_str}]> : {shape_type}'
  shape_ssa = chain.alloc_ssa()
  chain.emit_raw(
      f'    {shape_ssa} = "arith.constant"() <{{value = {dense_attr}}}> : () ->'
      f' {shape_type}'
  )
  out_ssa = chain.alloc_ssa()
  chain.emit_op(
      f'    {out_ssa} = "tensor.reshape"({chain.cur_ssa}, {shape_ssa}) :'
      f' ({chain.cur_type.to_mlir()}, {shape_type}) -> {dst_type.to_mlir()}',
      out_ssa,
      dst_type,
  )


def _emit_slice(
    chain: dialect_adapter.AdaptChainBuilder, dst_shape: tuple[int, ...]
) -> None:
  """Emits a static `tensor.extract_slice` op shrinking to `dst_shape`."""
  rank = len(dst_shape)
  offsets_attr = _format_dense_i64_array((0,) * rank)
  sizes_attr = _format_dense_i64_array(dst_shape)
  strides_attr = _format_dense_i64_array((1,) * rank)
  dst_type = dialect_adapter.TensorType(
      shape=dst_shape, dtype=chain.cur_type.dtype
  )
  out_ssa = chain.alloc_ssa()
  chain.emit_op(
      f'    {out_ssa} = "tensor.extract_slice"({chain.cur_ssa})'
      ' <{operandSegmentSizes = array<i32: 1, 0, 0, 0>,'
      f' static_offsets = {offsets_attr},'
      f' static_sizes = {sizes_attr},'
      f' static_strides = {strides_attr}}}> :'
      f' ({chain.cur_type.to_mlir()}) -> {dst_type.to_mlir()}',
      out_ssa,
      dst_type,
  )


def _emit_concat_grow(
    chain: dialect_adapter.AdaptChainBuilder,
    axis: int,
    pad_extent: int,
) -> None:
  """Grows `chain.cur_type` along `axis` by `pad_extent` via `tensor.concat`."""
  cur_shape = chain.cur_type.static_shape
  assert cur_shape is not None
  pad_shape = list(cur_shape)
  pad_shape[axis] = pad_extent
  pad_type = dialect_adapter.TensorType(
      shape=tuple(pad_shape), dtype=chain.cur_type.dtype
  )
  empty_ssa = chain.alloc_ssa()
  chain.emit_raw(
      f'    {empty_ssa} = "tensor.empty"() : () -> {pad_type.to_mlir()}'
  )
  next_shape = list(cur_shape)
  next_shape[axis] += pad_extent
  next_type = dialect_adapter.TensorType(
      shape=tuple(next_shape), dtype=chain.cur_type.dtype
  )
  out_ssa = chain.alloc_ssa()
  chain.emit_op(
      f'    {out_ssa} = "tensor.concat"({chain.cur_ssa}, {empty_ssa})'
      f' <{{dim = {axis} : i64}}> :'
      f' ({chain.cur_type.to_mlir()}, {pad_type.to_mlir()}) ->'
      f' {next_type.to_mlir()}',
      out_ssa,
      next_type,
  )


def _emit_pad(
    chain: dialect_adapter.AdaptChainBuilder, dst_shape: tuple[int, ...]
) -> None:
  """Grows `chain.cur_type` to `dst_shape` using `tensor.empty` + `concat`."""
  cur_shape = chain.cur_type.static_shape
  assert cur_shape is not None
  for axis, (src_dim, dst_dim) in enumerate(
      zip(cur_shape, dst_shape, strict=True)
  ):
    if dst_dim > src_dim:
      _emit_concat_grow(chain, axis, dst_dim - src_dim)


def _emit_broadcast(
    chain: dialect_adapter.AdaptChainBuilder,
    dst_type: dialect_adapter.TensorType,
) -> None:
  """Emits rank alignment + axis expansion via `tensor.reshape`/`concat`."""
  cur_shape = chain.cur_type.static_shape
  dst_shape = dst_type.static_shape
  assert cur_shape is not None and dst_shape is not None
  if len(cur_shape) < len(dst_shape):
    aligned_shape = (1,) * (len(dst_shape) - len(cur_shape)) + cur_shape
    _emit_reshape(
        chain,
        dialect_adapter.TensorType(
            shape=aligned_shape, dtype=chain.cur_type.dtype
        ),
    )
    cur_shape = aligned_shape

  for axis, (src_dim, dst_dim) in enumerate(
      zip(cur_shape, dst_shape, strict=True)
  ):
    if src_dim == dst_dim:
      continue
    live_shape = chain.cur_type.static_shape
    assert live_shape is not None
    if dst_dim == 0:
      shrunk_shape = list(live_shape)
      shrunk_shape[axis] = 0
      _emit_slice(chain, tuple(shrunk_shape))
    elif dst_dim <= _MAX_DIRECT_BROADCAST_REPEATS:
      next_shape = list(live_shape)
      next_shape[axis] = dst_dim
      next_type = dialect_adapter.TensorType(
          shape=tuple(next_shape), dtype=chain.cur_type.dtype
      )
      out_ssa = chain.alloc_ssa()
      refs = ', '.join(chain.cur_ssa for _ in range(dst_dim))
      in_sig = ', '.join(chain.cur_type.to_mlir() for _ in range(dst_dim))
      chain.emit_op(
          f'    {out_ssa} = "tensor.concat"({refs}) <{{dim = {axis} : i64}}>'
          f' : ({in_sig}) -> {next_type.to_mlir()}',
          out_ssa,
          next_type,
      )
    else:
      _emit_concat_grow(chain, axis, dst_dim - src_dim)


class TensorAdapter(dialect_adapter.DialectAdapter):
  """`DialectAdapter` implementation for upstream MLIR's `tensor` dialect."""

  def __init__(self) -> None:
    """Initializes the upstream MLIR `tensor` dialect adapter."""
    self._bridge_config = mlir_bridge.DialectBridgeConfig()

  @property
  @override
  def allowed_elem_types(self) -> tuple[sampler.ElementType, ...]:
    return _TENSOR_ELEM_TYPES

  @property
  @override
  def bridge_config(self) -> mlir_bridge.DialectBridgeConfig:
    return self._bridge_config

  @property
  @override
  def default_clover_mlir_resources(self) -> tuple[str, ...]:
    return (TENSOR_CLOVER_MLIR,)

  @property
  @override
  def default_max_rank(self) -> int:
    return 3

  @property
  @override
  def default_runner_name(self) -> str:
    return 'tensor-clover-opt'

  @property
  @override
  def dialect_name(self) -> str:
    return 'tensor'

  @override
  def get_runner_spec(
      self, runner_name: str, extra_args: Sequence[str] = ()
  ) -> dialect_adapter.RunnerSpec:
    return dialect_adapter.resolve_runner_spec(
        _RUNNER_SPECS,
        runner_name,
        dialect_label='tensor',
        extra_args=extra_args,
    )

  @override
  def emit_constant_op(
      self, ssa_name: str, const_op: mlir_bridge.ConstantOperand
  ) -> str:
    return (
        f'    {ssa_name} = "arith.constant"() <{{value ='
        f' {const_op.value_str}}}> : () -> {const_op.tensor_type}'
    )

  @override
  def emit_adapt_chain(
      self,
      src: dialect_adapter.PoolValue,
      target: dialect_adapter.TensorType,
      alloc_ssa: Callable[[], str],
  ) -> dialect_adapter.AdaptedValue | None:
    if src.tensor_type.static_shape is None or target.static_shape is None:
      return None
    if src.tensor_type.dtype != target.dtype and (
        _parse_castable_dtype(src.tensor_type.dtype) is None
        or _parse_castable_dtype(target.dtype) is None
    ):
      return None
    return dialect_adapter.emit_standard_adapt_chain(
        src,
        target,
        alloc_ssa,
        emit_cast=_emit_cast,
        emit_reshape=_emit_reshape,
        emit_broadcast=_emit_broadcast,
        emit_slice=_emit_slice,
        emit_pad=_emit_pad,
    )
