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

"""Dialect adapter abstractions and shared value types for Clover graph fuzzing.

The graph generator, Z3 op synthesizer, and subprocess runner are dialect-
agnostic: they reason over Clover verifier specs, an SSA value pool, and
compiler subprocesses without hardcoding any MLIR dialect. Each target dialect
(such as `tensor` or `tfl`) implements `DialectAdapter` to supply the
dialect-specific pieces:

- Allowed element types and `clover.testing.mlir_bridge.DialectBridgeConfig`.
- Default `.clover.mlir` verifier resources and compiler/opt runner specs.
- Dialect ops for materializing constants, `none` values, and shape/dtype
  adaptation chains (`cast`, `reshape`, `broadcast`, `slice`, `pad`) when
  wiring an existing SSA value into a downstream op's expected tensor type.
- Dialect-specific attribute post-processing for unconstrained `AnyAttr`s.
"""

import abc
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
import re
from typing import Self

from clover import types as clover_types
from clover.sampler import sampler
from clover.testing import mlir_bridge

# Regex for a single MLIR element type spelling, including custom dialect types
# (such as `!qbundle...`) and parameterized built-ins (such as `complex<f32>`).
_ELEM_TYPE_PATTERN = r'[a-zA-Z!][a-zA-Z0-9_<>.,: \-*]*'
# Matches a full standalone MLIR element type string.
_ELEM_TYPE_RE = re.compile(rf'^{_ELEM_TYPE_PATTERN}$')
# Splits the interior of a ranked `tensor<...>` into its optional `Dx...x`
# dimension prefix (group 1) and trailing element type (group 2).
_RANKED_TENSOR_INNER_RE = re.compile(
    rf'^((?:(?:\d+|\?)x)*)({_ELEM_TYPE_PATTERN})$'
)


@dataclasses.dataclass(frozen=True)
class TensorType:
  """Lightweight, context-free representation of a ranked or unranked tensor.

  Why a separate `TensorType` instead of Clover's or MLIR's types:
  - `clover.types` has no standalone Python `TensorType` class; Clover lowers
    MLIR tensors to `clover::tensor` / `clover::unranked_tensor` structs in
    Clover IR and exchanges sampled MLIR types as assembly strings via
    `mlir_bridge` so unregistered dialects round-trip cleanly.
  - Upstream MLIR Python bindings (`mlir.ir.RankedTensorType` and
    `mlir.ir.UnrankedTensorType`) split ranked and unranked tensors into two
    classes and require an active `mlir.ir.Context` (plus dialect registration
    for custom element types).
  - This frozen dataclass unifies ranked (static or dynamic) and unranked
    tensors as a hashable value object for value-pool matching, Z3 operand
    pinning, and adaptation-chain planning without holding an `ir.Context`.

  Attributes:
    dtype: MLIR element type string (for example, `'bf16'`, `'f32'`, `'i32'`,
      `'ui8'`).
    shape: Tuple of non-negative dimension sizes (`None` represents a dynamic
      `?` dimension), or `None` for an unranked tensor (`tensor<*xT>`).
  """

  shape: tuple[int | None, ...] | None
  dtype: str

  def __post_init__(self) -> None:
    if not self.dtype:
      raise ValueError('TensorType.dtype must be non-empty.')
    if self.shape is not None:
      for dim in self.shape:
        if dim is not None and dim < 0:
          raise ValueError(
              f'TensorType dimensions must be non-negative or None, got {dim}.'
          )

  @property
  def is_ranked(self) -> bool:
    """Whether this tensor has a known rank."""
    return self.shape is not None

  @property
  def is_static(self) -> bool:
    """Whether this tensor is ranked and all dimensions are statically known."""
    return self.shape is not None and all(dim is not None for dim in self.shape)

  @property
  def num_elements(self) -> int | None:
    """Total element count if static, or `None` for dynamic/unranked tensors."""
    static_dims = self.static_shape
    if static_dims is None:
      return None
    return math.prod(static_dims)

  @property
  def rank(self) -> int | None:
    """Tensor rank if ranked, or `None` for unranked tensors."""
    return None if self.shape is None else len(self.shape)

  @property
  def static_shape(self) -> tuple[int, ...] | None:
    """Concrete static dimensions if static, or `None` otherwise."""
    if self.shape is None:
      return None
    dims: list[int] = []
    for dim in self.shape:
      if dim is None:
        return None
      dims.append(dim)
    return tuple(dims)

  def to_mlir(self) -> str:
    """Formats this tensor type in standard MLIR assembly syntax."""
    if self.shape is None:
      return f'tensor<*x{self.dtype}>'
    if not self.shape:
      return f'tensor<{self.dtype}>'
    dims = 'x'.join('?' if dim is None else str(dim) for dim in self.shape)
    return f'tensor<{dims}x{self.dtype}>'

  @classmethod
  def from_mlir(cls, type_str: str) -> Self | None:
    """Parses an MLIR `tensor<...>` type string into a `TensorType`.

    Args:
      type_str: Candidate MLIR type string (for example, `'tensor<2x3xf32>'`,
        `'tensor<f32>'`, `'tensor<?x4xi8>'`, `'tensor<*xbf16>'`).

    Returns:
      Parsed `TensorType`, or `None` when `type_str` is not a plain MLIR
      `tensor<...>` type (such as `'none'` or `'!qbundle...'`) or is malformed.
    """
    stripped = type_str.strip()
    if not (stripped.startswith('tensor<') and stripped.endswith('>')):
      return None
    inner = stripped[len('tensor<') : -1].strip()
    if not inner:
      return None
    if inner.startswith('*x'):
      dtype = inner[2:].strip()
      if not dtype or _ELEM_TYPE_RE.fullmatch(dtype) is None:
        return None
      return cls(shape=None, dtype=dtype)
    match = _RANKED_TENSOR_INNER_RE.fullmatch(inner)
    if match is None:
      return None
    dims_prefix, dtype = match.group(1), match.group(2).strip()
    if not dtype:
      return None
    if not dims_prefix:
      return cls(shape=(), dtype=dtype)
    raw_dims = dims_prefix[:-1].split('x')
    dims: list[int | None] = [
        None if token == '?' else int(token) for token in raw_dims
    ]
    return cls(shape=tuple(dims), dtype=dtype)


@dataclasses.dataclass(frozen=True)
class PoolValue:
  """An SSA tensor value available in the graph generator's value pool.

  Attributes:
    ssa_name: MLIR SSA identifier (for example, `'%v0'` or `'%v3#1'`).
    tensor_type: MLIR tensor type of `ssa_name`.
  """

  ssa_name: str
  tensor_type: TensorType


@dataclasses.dataclass(frozen=True)
class RunnerSpec:
  """Execution specification for a compiler/optimizer binary under test.

  Attributes:
    accepts_stdin: Whether the binary reads MLIR from stdin; if False, the
      runner writes MLIR to a temporary `.mlir` file and passes its path.
    base_args: Default command-line arguments passed before extra args / input.
    binary_resource_path: Filesystem or workspace-relative runfiles path to the
      executable binary.
    default_save_positive_rejections: Default policy for saving positive-graph
      non-mismatch rejections when the user leaves `--save_positive_rejections`
      on `auto` (True for verifier/opt passes, False for lowering pipelines that
      legitimately reject unsupported op combinations).
    env_vars: Environment variables required to enable Clover report mode.
    name: Short CLI identifier for this runner (for example, `'mlir-opt'`).
  """

  name: str
  binary_resource_path: str
  env_vars: Mapping[str, str]
  base_args: tuple[str, ...]
  accepts_stdin: bool
  default_save_positive_rejections: bool = True


@dataclasses.dataclass(frozen=True)
class AdaptedValue:
  """Result of adapting a `PoolValue` to a target `TensorType`.

  Attributes:
    emitted_ops: Indented MLIR operation lines emitted to perform adaptation.
    produced_values: Non-constant tensor `PoolValue`s produced along the chain
      (intermediates and final adapted value), ordered as emitted.
    ssa_name: Final SSA value name matching the target `TensorType`.
  """

  ssa_name: str
  emitted_ops: tuple[str, ...]
  produced_values: tuple[PoolValue, ...]


def is_right_aligned_broadcastable(
    src_shape: tuple[int, ...], dst_shape: tuple[int, ...]
) -> bool:
  """Returns True if `src_shape` broadcasts one-way to `dst_shape`."""
  if len(src_shape) > len(dst_shape):
    return False
  rank_diff = len(dst_shape) - len(src_shape)
  for idx, src_dim in enumerate(src_shape):
    dst_dim = dst_shape[idx + rank_diff]
    if src_dim != dst_dim and src_dim != 1:
      return False
  return True


def resolve_runner_spec(
    runner_specs: Mapping[str, RunnerSpec],
    runner_name: str,
    *,
    dialect_label: str,
    extra_args: Sequence[str] = (),
) -> RunnerSpec:
  """Resolves `runner_name` from `runner_specs` and appends `extra_args`.

  Args:
    runner_specs: Mapping from runner name to `RunnerSpec`.
    runner_name: Requested runner preset name.
    dialect_label: Human-readable dialect name used in error messages.
    extra_args: Additional CLI flags appended after `spec.base_args`.

  Returns:
    The matched `RunnerSpec`, updated with `extra_args` when non-empty.

  Raises:
    ValueError: If `runner_name` is not present in `runner_specs`.
  """
  spec = runner_specs.get(runner_name)
  if spec is None:
    supported = ', '.join(sorted(runner_specs))
    raise ValueError(
        f'Unknown {dialect_label} runner {runner_name!r}; supported runners:'
        f' {supported}.'
    )
  if not extra_args:
    return spec
  return dataclasses.replace(spec, base_args=(*spec.base_args, *extra_args))


class AdaptChainBuilder:
  """Stateful builder for deterministic dialect type/shape adaptation chains.

  Emits generic MLIR text assembly so dialect adapters remain decoupled and
  crash-isolated from C++ dialect libraries (matching
  `clover.testing.mlir_bridge`).
  """

  def __init__(
      self,
      src: PoolValue,
      alloc_ssa: Callable[[], str],
  ) -> None:
    """Initializes the chain starting from `src`."""
    self._cur_ssa = src.ssa_name
    self._cur_type = src.tensor_type
    self._alloc_ssa = alloc_ssa
    self._emitted_ops: list[str] = []
    self._produced_values: list[PoolValue] = []

  @property
  def cur_ssa(self) -> str:
    """Current SSA identifier at the tip of the adaptation chain."""
    return self._cur_ssa

  @property
  def cur_type(self) -> TensorType:
    """Current tensor type at the tip of the adaptation chain."""
    return self._cur_type

  def alloc_ssa(self) -> str:
    """Allocates and returns a fresh SSA identifier."""
    return self._alloc_ssa()

  def emit_raw(self, op_line: str) -> None:
    """Appends a helper op line (such as a constant) without advancing state."""
    self._emitted_ops.append(op_line)

  def emit_op(self, op_line: str, out_ssa: str, dst_type: TensorType) -> None:
    """Appends an op line producing `out_ssa : dst_type` and advances state."""
    self._emitted_ops.append(op_line)
    self._produced_values.append(PoolValue(out_ssa, dst_type))
    self._cur_ssa = out_ssa
    self._cur_type = dst_type

  def emit_unary(self, op_name: str, dst_type: TensorType) -> None:
    """Appends a generic unary op (`op_name(cur_ssa) : (cur) -> dst`)."""
    out_ssa = self.alloc_ssa()
    self.emit_op(
        f'    {out_ssa} = "{op_name}"({self._cur_ssa}) :'
        f' ({self._cur_type.to_mlir()}) -> {dst_type.to_mlir()}',
        out_ssa,
        dst_type,
    )

  def build(self) -> AdaptedValue:
    """Returns the immutable `AdaptedValue` for all emitted steps."""
    return AdaptedValue(
        ssa_name=self._cur_ssa,
        emitted_ops=tuple(self._emitted_ops),
        produced_values=tuple(self._produced_values),
    )


def emit_standard_adapt_chain(
    src: PoolValue,
    target: TensorType,
    alloc_ssa: Callable[[], str],
    *,
    emit_cast: Callable[[AdaptChainBuilder, str], None],
    emit_reshape: Callable[[AdaptChainBuilder, TensorType], None],
    emit_broadcast: Callable[[AdaptChainBuilder, TensorType], None],
    emit_slice: Callable[[AdaptChainBuilder, tuple[int, ...]], None],
    emit_pad: Callable[[AdaptChainBuilder, tuple[int, ...]], None],
    can_pad: Callable[[str], bool] | None = None,
    max_rank: int | None = None,
) -> AdaptedValue | None:
  """Plans and emits a standard 5-branch static tensor adaptation chain.

  Adapts `src` to `target` in two stages:
  1. Element type conversion via `emit_cast` when dtypes differ.
  2. Shape adaptation choosing the simplest legal path: no-op, equal-element
     reshape, right-aligned broadcast, same-rank shrink (`emit_slice`),
     same-rank grow (`emit_pad`), or 1-D flatten -> slice/pad -> reshape.

  Args:
    src: Existing SSA tensor value in the pool.
    target: Desired target tensor type.
    alloc_ssa: Callback returning a fresh SSA identifier.
    emit_cast: Emits dialect cast op(s) converting `builder.cur_type.dtype` to
      the requested target dtype while preserving shape.
    emit_reshape: Emits a dialect reshape op to the requested target type.
    emit_broadcast: Emits dialect broadcast op(s) to the requested target type
      (given that `src_shape` is right-aligned broadcastable to `dst_shape`).
    emit_slice: Emits dialect slice op(s) shrinking `builder.cur_type` to a
      same-rank `dst_shape` where every dimension satisfies `src >= dst`.
    emit_pad: Emits dialect pad op(s) growing `builder.cur_type` to a same-rank
      `dst_shape` where every dimension satisfies `src <= dst`.
    can_pad: Optional predicate returning whether `target.dtype` can be padded;
      when False and padding is required, returns `None` without allocating SSA
      names.
    max_rank: Optional maximum rank allowed for `src` and `target`.

  Returns:
    An `AdaptedValue` for the emitted chain, or `None` if `src` or `target` is
    non-static, exceeds `max_rank`, or requires padding an unpaddable dtype.
  """
  src_shape = src.tensor_type.static_shape
  dst_shape = target.static_shape
  if src_shape is None or dst_shape is None:
    return None
  if max_rank is not None and (
      len(src_shape) > max_rank or len(dst_shape) > max_rank
  ):
    return None

  src_num_elements = math.prod(src_shape)
  dst_num_elements = math.prod(dst_shape)
  same_rank = len(src_shape) == len(dst_shape)
  can_reshape = src_num_elements == dst_num_elements
  can_broadcast = is_right_aligned_broadcastable(src_shape, dst_shape)
  can_direct_slice = same_rank and all(
      s >= d for s, d in zip(src_shape, dst_shape, strict=True)
  )
  can_direct_pad = same_rank and all(
      s <= d for s, d in zip(src_shape, dst_shape, strict=True)
  )
  needs_padding = (
      src_shape != dst_shape
      and not can_reshape
      and not can_broadcast
      and not can_direct_slice
      and (can_direct_pad or src_num_elements < dst_num_elements)
  )
  if needs_padding and can_pad is not None and not can_pad(target.dtype):
    return None

  chain = AdaptChainBuilder(src, alloc_ssa)
  if src.tensor_type.dtype != target.dtype:
    emit_cast(chain, target.dtype)
  if src_shape == dst_shape:
    return chain.build()

  if can_reshape:
    emit_reshape(chain, target)
  elif can_broadcast:
    emit_broadcast(chain, target)
  elif can_direct_slice:
    emit_slice(chain, dst_shape)
  elif can_direct_pad:
    emit_pad(chain, dst_shape)
  else:
    if src_shape != (src_num_elements,):
      emit_reshape(
          chain,
          TensorType(shape=(src_num_elements,), dtype=target.dtype),
      )
    if src_num_elements > dst_num_elements:
      emit_slice(chain, (dst_num_elements,))
    else:
      emit_pad(chain, (dst_num_elements,))
    if dst_shape != (dst_num_elements,):
      emit_reshape(chain, target)

  return chain.build()


class DialectAdapter(abc.ABC):
  """Dialect-specific hooks for graph synthesis, adaptation, and execution."""

  @property
  def allowed_dtypes(self) -> tuple[str, ...]:
    """MLIR element type names derived from `allowed_elem_types`."""
    dtypes: set[str] = set()
    for elem_type in self.allowed_elem_types:
      if isinstance(elem_type, clover_types.BoolType):
        dtypes.add('i1')
      elif isinstance(elem_type, clover_types.QuantizedType) and (
          elem_type.storage_type is not None
          and elem_type.expressed_type is not None
      ):
        dtypes.add(
            mlir_bridge.format_quantized_element_type(
                elem_type.storage_type.mnemonic(),
                elem_type.expressed_type.mnemonic(),
            )
        )
      else:
        dtypes.add(elem_type.mnemonic())
    return tuple(sorted(dtypes))

  @property
  @abc.abstractmethod
  def allowed_elem_types(self) -> tuple[sampler.ElementType, ...]:
    """Concrete Clover element types legal for plain tensors in this dialect."""

  @property
  @abc.abstractmethod
  def bridge_config(self) -> mlir_bridge.DialectBridgeConfig:
    """Clover `mlir_bridge` formatting and shape-bound configuration."""

  @property
  @abc.abstractmethod
  def default_clover_mlir_resources(self) -> tuple[str, ...]:
    """Runfiles or filesystem paths to precompiled `.clover.mlir` specs."""

  @property
  def default_max_rank(self) -> int:
    """Default maximum tensor rank for positive synthesis in this dialect."""
    return 4

  @property
  def default_max_seq_len(self) -> int:
    """Default maximum sequence/list-attribute length in this dialect."""
    return 4

  @property
  @abc.abstractmethod
  def default_runner_name(self) -> str:
    """Default `--runner` name for this dialect."""

  @property
  @abc.abstractmethod
  def dialect_name(self) -> str:
    """Short dialect identifier (for example, `'tensor'`)."""

  @property
  def non_bool_int_dtypes(self) -> frozenset[str]:
    """MLIR non-boolean integer element types legal in this dialect."""
    return frozenset(
        t.mnemonic()
        for t in self.allowed_elem_types
        if isinstance(t, clover_types.IntegerType)
        and not (t.width == 1 and t.is_signless)
    )

  @property
  def supports_non_tensor_shaped(self) -> bool:
    """Whether this dialect accepts non-tensor `shaped` types (e.g. memref)."""
    return False

  @property
  def supports_none(self) -> bool:
    """Whether this dialect provides an MLIR `none` constant emitter."""
    return False

  @abc.abstractmethod
  def get_runner_spec(
      self, runner_name: str, extra_args: Sequence[str] = ()
  ) -> RunnerSpec:
    """Returns the `RunnerSpec` for `runner_name` with optional `extra_args`.

    Args:
      runner_name: Name of the configured runner binary.
      extra_args: Additional CLI flags appended after default runner flags.

    Returns:
      Configured `RunnerSpec`.

    Raises:
      ValueError: If `runner_name` is not supported by this dialect.
    """

  @abc.abstractmethod
  def emit_constant_op(
      self, ssa_name: str, const_op: mlir_bridge.ConstantOperand
  ) -> str:
    """Formats a dialect constant op line for `const_op`."""

  def emit_none_op(self, ssa_name: str) -> str | None:
    """Formats a dialect `none` constant op line, or `None` if unsupported."""
    del ssa_name
    return None

  def none_capable_operands(self, clover_op_name: str) -> frozenset[str]:
    """Returns operand member names that may legally take MLIR `none`."""
    del clover_op_name
    return frozenset()

  def postprocess_attributes(
      self,
      mlir_op_name: str,
      attrs: Mapping[str, str],
      operand_types: Sequence[str],
      result_types: Sequence[str],
      *,
      is_positive: bool,
  ) -> dict[str, str]:
    """Applies dialect-specific attribute fixups before emitting an op."""
    del mlir_op_name, operand_types, result_types, is_positive
    return dict(attrs)

  @abc.abstractmethod
  def emit_adapt_chain(
      self,
      src: PoolValue,
      target: TensorType,
      alloc_ssa: Callable[[], str],
  ) -> AdaptedValue | None:
    """Emits a deterministic sequence of dialect ops adapting `src` to `target`.

    Args:
      src: Existing SSA tensor value in the pool.
      target: Desired target tensor type.
      alloc_ssa: Callback returning a fresh SSA name (for example, `'%v5'`).

    Returns:
      An `AdaptedValue` describing the emitted chain, or `None` if adaptation is
      unsupported for `src` or `target` (for example, dynamic/unranked shapes).
    """
