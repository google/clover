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

"""Per-op Z3 synthesizer bridging Clover's samplers into multi-op DAG fuzzing.

Clover already provides per-op sampling primitives (`DiverseSampler`,
`NegativeSampler`, and `mlir_bridge`) that generate standalone single-op MLIR
modules where every operand is unconstrained and becomes a fresh function
argument. Building multi-op DAGs requires synthesizing ops that consume
concrete tensor types already live in the graph's SSA value pool.

`Z3OpSynthesizer` wraps those Clover primitives to support DAG construction:

- Lazily loads and caches `.clover.mlir` verifier modules, `StructMeta`, Z3
  evaluation bounds, and per-op positive/negative samplers across a session.
- Translates high-level operand constraints (concrete `TensorType`s, `none`
  operands, and variadic arities) into Clover schema "pins" (equality
  constraints fixed in Z3 before solving) so Z3 solves the remaining operands,
  attributes, and result types around existing pool values.
- Samples single-fault negative leaves with bounded probe budgets and
  per-assertion failure tracking so unsatisfiable assertions are skipped.
- Converts Z3 models into dialect-configured `mlir_bridge.MlirOpSpec`s ready
  for `GraphGenerator` to wire into a multi-op function.
"""

import collections
from collections.abc import Callable, Collection, Mapping, Sequence
import dataclasses
import os
import pathlib
import random
import types
from typing import Any, Self, TypeVar

from absl import logging
from clover import clover_dialect
from clover import utils as clover_utils
from clover.sampler import negative_sampler
from clover.sampler import sampler
from clover.testing import mlir_bridge
from clover.testing.differential import divergence
from clover.testing.graph_fuzzer import dialect_adapter
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import z3_emitter_lib
from mlir import ir

# Solver/runtime compactness floor for static tensor element counts (not a
# dialect limit). Chosen as `8 ** 4 = 4096` so `max_tensor_size >=
# max_dim ** max_rank`, which lets Clover's schema builder omit expensive
# nonlinear degree-`max_rank` product constraints from Z3 while keeping
# synthesized tensors small for downstream compiler passes.
# TODO: Support probabilistic long-tail / outlier sampling above
# these nominal soft caps (ideally shared with Clover's core samplers).
_DEFAULT_MAX_RANK = 4
_DEFAULT_MAX_TENSOR_SIZE = 4096
# Number of consecutive failed negative-sampling probes before an assertion
# index is treated as infeasible for the rest of the session.
_MAX_FAILED_NEGATIVE_PROBES = 2
# Cap on Z3's resource limit when checking reachability of individual verifier
# guard branches, preventing hard guards from stalling sampling.
_MAX_GUARD_CHECK_RLIMIT = 250_000
# Maximum distinct verifier assertions probed in a single `synthesize_negative`
# call before giving up on that op.
_MAX_NEGATIVE_PROBES_PER_CALL = 8
# Floor on `max_int_attr` passed to `derive_sampler_bounds` so integer
# attributes (such as strides, dilations, or paddings) keep a useful search
# range even when callers configure a very small `max_dim`.
_MIN_INT_ATTR_BOUND = 8
_SamplerT = TypeVar(
    '_SamplerT', sampler.DiverseSampler, negative_sampler.NegativeSampler
)


def auto_max_tensor_size(max_dim: int, max_rank: int) -> int:
  """Returns the default `max_tensor_size` avoiding nonlinear Z3 constraints."""
  return max(_DEFAULT_MAX_TENSOR_SIZE, max_dim**max_rank)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SynthesizerConfig:
  """Configuration bounds and Z3 limits for `Z3OpSynthesizer`.

  Attributes:
    max_dim: Upper bound on static tensor dimensions for positive ops.
    max_rank: Optional maximum tensor rank for synthesized operands and results.
      When `None`, `Z3OpSynthesizer` uses the dialect adapter's
      `default_max_rank`.
    max_seq_len: Optional maximum length for list attributes and sequences. When
      `None`, `Z3OpSynthesizer` uses `max(adapter.default_max_seq_len,
      effective_max_rank)`.
    max_tensor_size: Optional explicit cap on total element count for static
      tensors. When `None` (default), auto-scales to `max(4096, max_dim **
      max_rank)`, allowing Clover's schema builder to omit degree-`max_rank`
      nonlinear product constraints from Z3 while keeping synthesized tensors
      compact.
    max_variadic_len: Maximum operand arity for variadic operand groups.
    min_dim: Lower bound on static tensor dimensions for positive ops.
    seed: Base random seed passed to per-op Clover samplers.
    solver_rlimit: Deterministic Z3 resource limit per solver check.
    solver_timeout_ms: Wall-clock Z3 timeout watchdog in milliseconds.
    static_shapes_only: Whether positive ops restrict shapes to ranked static
      tensors.
  """

  max_dim: int = 8
  max_rank: int | None = None
  max_seq_len: int | None = None
  max_tensor_size: int | None = None
  max_variadic_len: int = 4
  min_dim: int = 1
  seed: int = 42
  solver_rlimit: int = sampler.DEFAULT_SOLVER_RLIMIT
  solver_timeout_ms: int = sampler.DEFAULT_SOLVER_TIMEOUT_MS
  static_shapes_only: bool = True

  @property
  def resolved_max_rank(self) -> int:
    """Configured `max_rank`, or `_DEFAULT_MAX_RANK` when unset."""
    return self.max_rank if self.max_rank is not None else _DEFAULT_MAX_RANK

  @property
  def resolved_max_tensor_size(self) -> int:
    """Effective `max_tensor_size`, auto-scaled when `max_tensor_size` is None."""
    if self.max_tensor_size is not None:
      return self.max_tensor_size
    return auto_max_tensor_size(self.max_dim, self.resolved_max_rank)

  def __post_init__(self) -> None:
    if self.min_dim < 0:
      raise ValueError(f'min_dim must be >= 0, got {self.min_dim}.')
    if self.max_dim < self.min_dim:
      raise ValueError(
          f'max_dim ({self.max_dim}) must be >= min_dim ({self.min_dim}).'
      )
    if self.max_rank is not None and self.max_rank < 0:
      raise ValueError(f'max_rank must be >= 0, got {self.max_rank}.')
    if self.max_seq_len is not None and self.max_seq_len < 0:
      raise ValueError(f'max_seq_len must be >= 0, got {self.max_seq_len}.')
    if self.max_variadic_len < 1:
      raise ValueError(
          f'max_variadic_len must be >= 1, got {self.max_variadic_len}.'
      )
    if self.max_tensor_size is not None and self.max_tensor_size < 1:
      raise ValueError(
          f'max_tensor_size must be >= 1, got {self.max_tensor_size}.'
      )
    if self.solver_rlimit < 0:
      raise ValueError(f'solver_rlimit must be >= 0, got {self.solver_rlimit}.')
    if self.solver_timeout_ms < 0:
      raise ValueError(
          f'solver_timeout_ms must be >= 0, got {self.solver_timeout_ms}.'
      )


def _read_clover_mlir_path(path: str) -> str:
  """Reads `.clover.mlir` content from a local path or runfile resource."""
  if os.path.isfile(path):
    return pathlib.Path(path).read_text(encoding='utf-8')
  resolved = clover_utils.get_resource_filename(path)
  return pathlib.Path(resolved).read_text(encoding='utf-8')


def _pin_single_tensor(
    slot_path: str,
    tensor_type: dialect_adapter.TensorType,
    by_path: Mapping[str, Any],
) -> dict[str, Any] | None:
  """Builds Z3 schema pins locking one operand slot to `tensor_type`.

  In Clover's Z3 sampler, "pinning" means fixing selected schema variables to
  concrete values via equality constraints (`var == value`) before solving, so
  Z3 synthesizes the remaining free operands, attributes, and result types
  around an already-produced SSA value from the graph pool.

  Args:
    slot_path: Clover schema path for the operand slot (for example, `'input'`
      or `'inputs[0]'`).
    tensor_type: Concrete tensor rank, dimensions, and element type to pin.
    by_path: Active sampler schema variable map (`pos_sampler.schema.by_path`).

  Returns:
    Mapping of schema paths to pinned concrete values for this slot, or `None`
    if `tensor_type` requires a schema field outside the op's bounds (for
    example, rank exceeding `max_rank` or unranked on a ranked-only op).
  """
  slot_pins: dict[str, Any] = {}
  is_some_path = f'{slot_path}.is_some'
  if is_some_path in by_path:
    slot_pins[is_some_path] = True

  is_tensor_path = f'{slot_path}.is_tensor'
  if is_tensor_path in by_path:
    slot_pins[is_tensor_path] = True
    tensor_prefix = f'{slot_path}.tensor'
    has_nested_tensor = (
        f'{tensor_prefix}.is_ranked' in by_path
        or f'len({tensor_prefix}.shape)' in by_path
        or f'{tensor_prefix}.element_type' in by_path
    )
    prefix = tensor_prefix if has_nested_tensor else slot_path
  else:
    prefix = slot_path

  is_ranked_path = f'{prefix}.is_ranked'
  if tensor_type.shape is None:
    if is_ranked_path not in by_path:
      return None
    slot_pins[is_ranked_path] = False
  else:
    if is_ranked_path in by_path:
      slot_pins[is_ranked_path] = True
    rank_path = f'len({prefix}.shape)'
    if rank_path not in by_path:
      return None
    slot_pins[rank_path] = len(tensor_type.shape)
    for dim_idx, dim in enumerate(tensor_type.shape):
      dim_path = f'{prefix}.shape[{dim_idx}]'
      if dim_path not in by_path:
        return None
      slot_pins[dim_path] = (
          clover_utils.DYNAMIC_DIM_MARKER if dim is None else dim
      )

  elem_path = f'{prefix}.element_type'
  if elem_path in by_path:
    slot_pins[elem_path] = tensor_type.dtype
  return slot_pins


def _build_pin_dict(
    pos_sampler: sampler.DiverseSampler,
    meta: mlir_bridge.StructMeta,
    pinned_operands: (
        Mapping[
            str,
            dialect_adapter.TensorType
            | Sequence[dialect_adapter.TensorType | None],
        ]
        | None
    ),
    variadic_counts: Mapping[str, int] | None,
    none_operands: Collection[str] | None = None,
) -> dict[str, Any] | None:
  """Translates high-level operand pins into Clover schema variable pins.

  Args:
    pos_sampler: Cached positive sampler providing `schema` and constant operand
      sources.
    meta: Extracted `StructMeta` for the target operation.
    pinned_operands: Optional operand-to-`TensorType` (or variadic slot
      sequence) pins.
    variadic_counts: Optional variadic operand arity pins.
    none_operands: Optional operand names to pin absent (`is_some=False`) when
      represented in the schema.

  Returns:
    Mapping of Clover schema paths to concrete values, or `None` if a requested
    pin falls outside the op's schema bounds.

  Raises:
    ValueError: If an operand name is unknown, a scalar/variadic operand
    receives
      the wrong pin structure, or an operand is both pinned and marked `none`.
  """
  by_path = pos_sampler.schema.by_path
  pins: dict[str, Any] = {}
  operand_by_name = {member.name: member for member in meta.operands}

  if none_operands:
    for member_name in none_operands:
      if member_name not in operand_by_name:
        raise ValueError(
            f'Unknown none operand {member_name!r} for {meta.clover_op_name}.'
        )
      if pinned_operands and member_name in pinned_operands:
        raise ValueError(
            f'Operand {member_name!r} for {meta.clover_op_name} cannot be both'
            ' pinned and marked none.'
        )
      is_some_path = f'{member_name}.is_some'
      if is_some_path in by_path:
        pins[is_some_path] = False

  if variadic_counts:
    for member_name, arity in variadic_counts.items():
      member = operand_by_name.get(member_name)
      if member is None or not member.is_variadic:
        raise ValueError(
            f'Unknown variadic operand {member_name!r} for'
            f' {meta.clover_op_name}.'
        )
      len_path = f'len({member_name})'
      if len_path not in by_path:
        return None
      pins[len_path] = arity

  if pinned_operands:
    const_vars_by_member: dict[str, list[str]] = {}
    for var_name, src in pos_sampler.gen.constant_operand_sources.items():
      if src.member_name is not None:
        const_vars_by_member.setdefault(src.member_name, []).append(var_name)

    for member_name, pinned_val in pinned_operands.items():
      member = operand_by_name.get(member_name)
      if member is None:
        raise ValueError(
            f'Unknown pinned operand {member_name!r} for {meta.clover_op_name}.'
        )
      if member.is_variadic:
        if isinstance(pinned_val, dialect_adapter.TensorType):
          raise ValueError(
              f'Variadic operand {member_name!r} for {meta.clover_op_name}'
              ' expects a sequence of TensorType | None, got TensorType.'
          )
        for slot_idx, slot_type in enumerate(pinned_val):
          if slot_type is None:
            continue
          slot_pins = _pin_single_tensor(
              f'{member_name}[{slot_idx}]', slot_type, by_path
          )
          if slot_pins is None:
            return None
          pins.update(slot_pins)
      else:
        if not isinstance(pinned_val, dialect_adapter.TensorType):
          raise ValueError(
              f'Non-variadic operand {member_name!r} for {meta.clover_op_name}'
              ' expects a TensorType, got a sequence.'
          )
        slot_pins = _pin_single_tensor(member_name, pinned_val, by_path)
        if slot_pins is None:
          return None
        pins.update(slot_pins)
        # When a constant-capable operand is pinned to a dynamic SSA value,
        # disable its `constant_int(s)` auxiliary input so Z3 validates the
        # dynamic-operand path and `mlir_bridge` does not emit a constant op.
        for const_var in const_vars_by_member.get(member_name, ()):
          const_is_some = f'{const_var}.is_some'
          if const_is_some in by_path:
            pins[const_is_some] = False

  return pins


class Z3OpSynthesizer:
  """Caches per-op Clover `DiverseSampler` and `NegativeSampler` instances."""

  def __init__(
      self,
      adapter: dialect_adapter.DialectAdapter,
      config: SynthesizerConfig = SynthesizerConfig(),
      *,
      clover_mlir_paths: Sequence[str] = (),
      clover_mlir_texts: Sequence[str] = (),
  ) -> None:
    """Initializes the synthesizer and parses all `.clover.mlir` specs.

    Args:
      adapter: Dialect adapter supplying element types, bridge config, and
        default `.clover.mlir` resource paths.
      config: Shape, sequence, and Z3 resource limits.
      clover_mlir_paths: Optional override paths (disk or runfiles) to
        `.clover.mlir` modules. Ignored when `clover_mlir_texts` is provided.
      clover_mlir_texts: Optional raw `.clover.mlir` source texts (primarily for
        hermetic unit tests).

    Raises:
      ValueError: If no verified operations are discovered in the loaded specs
        or if duplicate operation definitions are encountered.
    """
    self._adapter = adapter
    self._config = config
    self._effective_max_rank = (
        config.max_rank
        if config.max_rank is not None
        else adapter.default_max_rank
    )
    self._effective_max_seq_len = (
        config.max_seq_len
        if config.max_seq_len is not None
        else max(adapter.default_max_seq_len, self._effective_max_rank)
    )
    self._effective_max_tensor_size = (
        config.max_tensor_size
        if config.max_tensor_size is not None
        else auto_max_tensor_size(config.max_dim, self._effective_max_rank)
    )
    self._closed = False
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    self._ctx: ir.Context | None = ctx

    if clover_mlir_texts:
      texts = tuple(clover_mlir_texts)
    else:
      paths = (
          tuple(clover_mlir_paths)
          if clover_mlir_paths
          else adapter.default_clover_mlir_resources
      )
      texts = tuple(_read_clover_mlir_path(path) for path in paths)

    self._modules: list[ir.Module] = []
    self._op_modules: dict[str, ir.Module] = {}
    self._op_metas: dict[str, mlir_bridge.StructMeta] = {}
    self._bounds_cache: dict[str, dict[str, int]] = {}
    self._const_members_cache: dict[str, frozenset[str]] = {}
    self._pos_samplers: dict[str, sampler.DiverseSampler] = {}
    self._neg_samplers: dict[str, negative_sampler.NegativeSampler] = {}
    self._neg_failed_counts: dict[str, collections.Counter[int]] = {}
    skipped_ops: dict[str, str] = {}

    with ctx, ir.Location.unknown():
      for text in texts:
        module = ir.Module.parse(text, context=ctx)
        self._modules.append(module)
        for op_name in divergence.find_all_op_names(module):
          if op_name in self._op_modules or op_name in skipped_ops:
            raise ValueError(
                f'Duplicate Clover verifier definition for {op_name!r}.'
            )
          try:
            _, const_sources = z3_emitter_lib.analyze_verifier_inputs(
                module, op_name
            )
          except (RuntimeError, ValueError) as exc:
            summary_line = (
                str(exc).strip().splitlines()[-1]
                if str(exc).strip()
                else repr(exc)
            )
            logging.warning(
                'Skipping Clover op %s unsupported by Z3 emitter: %s',
                op_name,
                summary_line,
            )
            skipped_ops[op_name] = summary_line
            continue
          self._op_modules[op_name] = module
          self._op_metas[op_name] = mlir_bridge.extract_struct_meta(
              module, op_name
          )
          self._const_members_cache[op_name] = frozenset(
              src.member_name
              for src in const_sources.values()
              if src.member_name is not None
          )

    if not self._op_modules:
      raise ValueError(
          'No Z3-supported Clover operations were discovered in the loaded'
          ' .clover.mlir modules.'
      )
    self._op_names = tuple(sorted(self._op_modules))
    self._skipped_ops: Mapping[str, str] = types.MappingProxyType(skipped_ops)

  def __enter__(self) -> Self:
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    self.close()

  def close(self) -> None:
    """Releases cached samplers, MLIR modules, and the underlying context."""
    if self._closed:
      return
    self._pos_samplers.clear()
    self._neg_samplers.clear()
    self._neg_failed_counts.clear()
    self._bounds_cache.clear()
    self._const_members_cache.clear()
    self._op_modules.clear()
    self._op_metas.clear()
    self._modules.clear()
    self._ctx = None
    self._closed = True

  @property
  def config(self) -> SynthesizerConfig:
    """Active `SynthesizerConfig` for this synthesizer."""
    return self._config

  @property
  def effective_max_rank(self) -> int:
    """Effective `max_rank` after applying `adapter.default_max_rank`."""
    return self._effective_max_rank

  @property
  def effective_max_seq_len(self) -> int:
    """Effective `max_seq_len` after applying `adapter.default_max_seq_len`."""
    return self._effective_max_seq_len

  @property
  def effective_max_tensor_size(self) -> int:
    """Effective `max_tensor_size`, scaled to `effective_max_rank` if unset."""
    return self._effective_max_tensor_size

  @property
  def op_names(self) -> tuple[str, ...]:
    """Sorted Z3-supported Clover op struct names discovered across modules."""
    return self._op_names

  @property
  def skipped_ops(self) -> Mapping[str, str]:
    """Mapping from Clover op name to error string for Z3-unsupported ops."""
    return self._skipped_ops

  def get_struct_meta(self, op_name: str) -> mlir_bridge.StructMeta:
    """Returns extracted `StructMeta` for `op_name`."""
    self._check_open_and_known(op_name)
    return self._op_metas[op_name]

  def constant_operand_members(self, op_name: str) -> frozenset[str]:
    """Returns operand member names read via `clover.constant_int(s)`."""
    self._check_open_and_known(op_name)
    return self._const_members_cache[op_name]

  def synthesize_positive(
      self,
      op_name: str,
      *,
      none_operands: Collection[str] | None = None,
      pinned_operands: (
          Mapping[
              str,
              dialect_adapter.TensorType
              | Sequence[dialect_adapter.TensorType | None],
          ]
          | None
      ) = None,
      variadic_counts: Mapping[str, int] | None = None,
  ) -> mlir_bridge.MlirOpSpec | None:
    """Synthesizes one verifier-satisfying `MlirOpSpec` for `op_name`.

    Args:
      op_name: Target Clover operation struct name.
      none_operands: Optional operand member names intended to be emitted as
        `none` (pinned absent in Z3 when the schema exposes an optional/tag gate
        for that operand).
      pinned_operands: Optional mapping from operand member name to a pinned
        `TensorType` (or sequence of `TensorType | None` slots for a variadic
        operand).
      variadic_counts: Optional mapping from variadic operand name to arity.

    Returns:
      A valid `MlirOpSpec`, or `None` if Z3 returns `unsat` / `unknown` or the
      requested pins fall outside the op's schema bounds.
    """
    self._check_open_and_known(op_name)
    pos_sampler = self._get_positive_sampler(op_name)
    meta = self._op_metas[op_name]
    pins: dict[str, Any] | None = None
    if pinned_operands or variadic_counts or none_operands:
      pins = _build_pin_dict(
          pos_sampler, meta, pinned_operands, variadic_counts, none_operands
      )
      if pins is None:
        return None
    sample_res = pos_sampler.sample_one(
        pinned=pins or None,
        block_in_solver=False,
        allow_duplicate=True,
    )
    if sample_res is None:
      return None
    return self._sample_to_spec(
        op_name, sample_res, pos_sampler.gen.constant_operand_sources
    )

  def synthesize_negative(
      self, op_name: str, rng: random.Random
  ) -> mlir_bridge.MlirOpSpec | None:
    """Synthesizes one single-fault invalid `MlirOpSpec` for `op_name`.

    Shuffles assertion indices using `rng` and returns the first feasible
    single-assertion violation from the cached `NegativeSampler`.

    Args:
      op_name: Target Clover operation struct name.
      rng: Random number generator controlling assertion selection order.

    Returns:
      An invalid `MlirOpSpec` annotated with `target_assertion_index` and
      `target_assertion_hint`, or `None` if no assertion is feasible.
    """
    self._check_open_and_known(op_name)
    neg_sampler = self._get_negative_sampler(op_name)
    num_assertions = neg_sampler.num_assertions
    if num_assertions == 0:
      return None
    failed_counts = self._neg_failed_counts.setdefault(
        op_name, collections.Counter()
    )
    live_indices = [
        idx
        for idx in range(num_assertions)
        if failed_counts[idx] < _MAX_FAILED_NEGATIVE_PROBES
    ]
    if not live_indices:
      return None
    rng.shuffle(live_indices)
    for idx in live_indices[:_MAX_NEGATIVE_PROBES_PER_CALL]:
      sample_res = neg_sampler.sample_invalid_for_assertion(
          idx,
          block_in_solver=False,
          allow_duplicate=True,
      )
      if sample_res is not None:
        failed_counts[idx] = 0
        return self._sample_to_spec(
            op_name, sample_res, neg_sampler.gen.constant_operand_sources
        )
      failed_counts[idx] += 1
    return None

  def _check_open_and_known(self, op_name: str) -> ir.Context:
    if self._closed or self._ctx is None:
      raise RuntimeError('Z3OpSynthesizer has been closed.')
    if op_name not in self._op_modules:
      raise ValueError(
          f'Unknown Clover op {op_name!r}; available ops:'
          f' {", ".join(self._op_names)}'
      )
    return self._ctx

  def _build_sampler_config(
      self, *, min_dim: int, static_shapes_only: bool
  ) -> sampler.SamplerConfig:
    return sampler.SamplerConfig(
        allowed_elem_types=self._adapter.allowed_elem_types,
        guard_check_rlimit=min(
            self._config.solver_rlimit, _MAX_GUARD_CHECK_RLIMIT
        ),
        guard_check_timeout_ms=self._config.solver_timeout_ms,
        max_dim=self._config.max_dim,
        max_rank=self._effective_max_rank,
        max_seq_len=self._effective_max_seq_len,
        max_tensor_size=self._effective_max_tensor_size,
        min_dim=min_dim,
        restrict_elem_types_to_declared=True,
        seed=self._config.seed,
        solver_rlimit=self._config.solver_rlimit,
        solver_timeout_ms=self._config.solver_timeout_ms,
        static_shapes_only=static_shapes_only,
    )

  def _sample_to_spec(
      self,
      op_name: str,
      sample_res: sampler.SampleResult,
      constant_operand_sources: Mapping[str, z3_types.ConstantOperandSource],
  ) -> mlir_bridge.MlirOpSpec:
    ctx = self._check_open_and_known(op_name)
    module = self._op_modules[op_name]
    with ctx, ir.Location.unknown():
      return mlir_bridge.sample_to_mlir_spec(
          module,
          sample_res,
          config=self._adapter.bridge_config,
          constant_operand_sources=constant_operand_sources,
      )

  def _get_bounds(self, op_name: str) -> dict[str, int]:
    """Derives and caches Z3 evaluation bounds for `op_name`."""
    if (cached := self._bounds_cache.get(op_name)) is not None:
      return cached
    ctx = self._check_open_and_known(op_name)
    module = self._op_modules[op_name]
    with ctx, ir.Location.unknown():
      bounds = mlir_bridge.derive_sampler_bounds(
          module,
          op_name,
          config=self._adapter.bridge_config,
          max_dim=self._config.max_dim,
          max_int_attr=max(self._config.max_dim, _MIN_INT_ATTR_BOUND),
          max_rank=self._effective_max_rank,
          max_seq_len=self._effective_max_seq_len,
          max_variadic_len=self._config.max_variadic_len,
      )
    self._bounds_cache[op_name] = bounds
    return bounds

  def _get_or_init_sampler(
      self,
      op_name: str,
      cache: dict[str, _SamplerT],
      factory: Callable[
          [z3_emitter_lib.Z3InputGenerator, sampler.SamplerConfig], _SamplerT
      ],
      *,
      assert_verifier: bool,
      min_dim: int,
      static_shapes_only: bool,
  ) -> _SamplerT:
    """Returns or lazily initializes a cached sampler for `op_name`."""
    if (cached := cache.get(op_name)) is not None:
      return cached
    ctx = self._check_open_and_known(op_name)
    module = self._op_modules[op_name]
    bounds = self._get_bounds(op_name)
    sampler_cfg = self._build_sampler_config(
        min_dim=min_dim,
        static_shapes_only=static_shapes_only,
    )
    with ctx, ir.Location.unknown():
      gen = z3_emitter_lib.Z3InputGenerator(
          module,
          op_name,
          bounds=bounds or None,
          assert_verifier=assert_verifier,
          enable_runtime_supertypes=self._adapter.supports_non_tensor_shaped,
      )
      instance = factory(gen, sampler_cfg)
    cache[op_name] = instance
    return instance

  def _get_positive_sampler(self, op_name: str) -> sampler.DiverseSampler:
    """Returns or lazily initializes the cached positive `DiverseSampler`."""
    return self._get_or_init_sampler(
        op_name,
        self._pos_samplers,
        lambda gen, cfg: sampler.DiverseSampler(gen, config=cfg),
        assert_verifier=True,
        min_dim=self._config.min_dim,
        static_shapes_only=self._config.static_shapes_only,
    )

  def _get_negative_sampler(
      self, op_name: str
  ) -> negative_sampler.NegativeSampler:
    """Returns or lazily initializes the cached `NegativeSampler`."""
    return self._get_or_init_sampler(
        op_name,
        self._neg_samplers,
        lambda gen, cfg: negative_sampler.NegativeSampler(gen, config=cfg),
        assert_verifier=False,
        min_dim=0,
        static_shapes_only=False,
    )
