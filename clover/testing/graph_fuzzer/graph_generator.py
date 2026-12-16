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

"""Multi-op MLIR DAG generator with lazy SSA value pool and adapter fallback."""

from collections.abc import Callable, Sequence
import dataclasses
import random

from clover.testing import mlir_bridge
from clover.testing.graph_fuzzer import dialect_adapter
from clover.testing.graph_fuzzer import z3_synthesizer

# Relative sampling weight for SSA pool values already consumed by at least one
# downstream op (still eligible for fan-out, but less favored than sinks).
_CONSUMED_DRAW_WEIGHT = 1.0
# Lower bound on the probability of introducing a fresh `%argK` function input
# rather than wiring from the existing SSA pool, keeping DAGs from collapsing
# into a single linear chain.
_MIN_FRESH_PROB = 0.15
# Decay rate for fresh-input probability `1 / (1 + decay * len(pool))` as the
# SSA value pool grows.
_POOL_DECAY_FACTOR = 0.5
# Relative sampling weight for unconsumed SSA pool values (current DAG sinks),
# biasing wiring to extend live chains rather than leaving dead outputs.
_UNCONSUMED_DRAW_WEIGHT = 2.0


@dataclasses.dataclass(frozen=True)
class GraphGeneratorConfig:
  """Configuration knobs for `GraphGenerator`.

  Attributes:
    dynamic_const_operand_prob: Probability of pinning a constant-capable
      operand (such as a slice op's `begin`/`size`) to a dynamic pool value
      instead of letting Z3 emit a constant op.
    negative_leaf_prob: Probability that `generate()` appends a single-fault
      negative leaf op instead of a purely positive DAG.
    none_operand_prob: Probability of substituting a dialect `none` constant for
      each `none`-capable operand (for example, `bias` on convolutions).
    op_filter: Optional allowlist of op names (full Clover struct name, short
      struct name, or MLIR mnemonic). Empty tuple enables all discovered ops.
    ops_per_graph_max: Inclusive upper bound on synthesized primary ops per
      graph (excluding helper constants and adapter ops).
    ops_per_graph_min: Inclusive lower bound on synthesized primary ops per
      graph.
  """

  dynamic_const_operand_prob: float = 0.20
  negative_leaf_prob: float = 0.10
  none_operand_prob: float = 0.25
  op_filter: tuple[str, ...] = ()
  ops_per_graph_max: int = 32
  ops_per_graph_min: int = 8

  def __post_init__(self) -> None:
    if self.ops_per_graph_min < 1:
      raise ValueError(
          f'ops_per_graph_min must be >= 1, got {self.ops_per_graph_min}.'
      )
    if self.ops_per_graph_max < self.ops_per_graph_min:
      raise ValueError(
          f'ops_per_graph_max ({self.ops_per_graph_max}) must be >='
          f' ops_per_graph_min ({self.ops_per_graph_min}).'
      )
    for name, prob in (
        ('dynamic_const_operand_prob', self.dynamic_const_operand_prob),
        ('negative_leaf_prob', self.negative_leaf_prob),
        ('none_operand_prob', self.none_operand_prob),
    ):
      if not 0.0 <= prob <= 1.0:
        raise ValueError(f'{name} must be in [0.0, 1.0], got {prob}.')


@dataclasses.dataclass(frozen=True)
class GeneratedGraph:
  """A synthesized multi-op MLIR module and generation metadata.

  Attributes:
    is_negative: True if the final op is a single-fault negative leaf.
    mlir_text: Complete MLIR `module { func.func @main(...) ... }` text.
    negative_assertion_hint: Assertion message hint for the negative leaf, or
      empty string for positive graphs.
    negative_assertion_index: Target verifier assertion index violated by the
      negative leaf, or `None` for positive graphs.
    negative_target_op: MLIR mnemonic of the negative leaf op, or empty string
      for positive graphs.
    num_adapters_emitted: Count of non-constant adapter ops inserted to bridge
      shape/dtype mismatches.
    num_ops_emitted: Count of primary synthesized ops emitted (excluding
      constants and adapter ops).
    num_unsat_fallbacks: Count of pinned positive Z3 solves that returned
      `UNSAT`/`None` and fell back to unpinned solve + adapter insertion.
    op_names: Ordered tuple of MLIR op mnemonics emitted as primary ops.
    seed: Graph generation seed used to produce this module.
  """

  is_negative: bool
  mlir_text: str
  negative_assertion_hint: str
  negative_assertion_index: int | None
  negative_target_op: str
  num_adapters_emitted: int
  num_ops_emitted: int
  num_unsat_fallbacks: int
  op_names: tuple[str, ...]
  seed: int


class _GraphBuilder:
  """Mutable per-graph assembly state."""

  def __init__(self) -> None:
    self.pool: list[dialect_adapter.PoolValue] = []
    self.consumed_ssa: set[str] = set()
    self.func_args: list[tuple[str, str]] = []
    self.op_lines: list[str] = []
    self.op_names: list[str] = []
    self.num_adapters: int = 0
    self.num_unsat_fallbacks: int = 0
    self._ssa_counter: int = 0

  def alloc_ssa(self) -> str:
    """Allocates the next unique SSA identifier (`%v0`, `%v1`, ...)."""
    name = f'%v{self._ssa_counter}'
    self._ssa_counter += 1
    return name

  def add_func_arg(self, type_str: str) -> str:
    """Materializes a fresh `%argK` parameter on `@main`."""
    arg_name = f'%arg{len(self.func_args)}'
    self.func_args.append((arg_name, type_str))
    return arg_name

  def fresh_operand_prob(self) -> float:
    """Computes the lazy-pool fresh-input probability."""
    if not self.pool:
      return 1.0
    return max(
        _MIN_FRESH_PROB, 1.0 / (1.0 + _POOL_DECAY_FACTOR * len(self.pool))
    )

  def static_pool(self) -> list[dialect_adapter.PoolValue]:
    """Returns all statically-shaped values currently in the pool."""
    return [val for val in self.pool if val.tensor_type.is_static]

  def draw_from_pool(
      self,
      rng: random.Random,
      *,
      candidates: Sequence[dialect_adapter.PoolValue] | None = None,
  ) -> dialect_adapter.PoolValue:
    """Draws a value from `candidates` (default `self.pool`) favoring sinks."""
    items = self.pool if candidates is None else candidates
    weights = [
        _UNCONSUMED_DRAW_WEIGHT
        if val.ssa_name not in self.consumed_ssa
        else _CONSUMED_DRAW_WEIGHT
        for val in items
    ]
    return rng.choices(items, weights=weights, k=1)[0]

  def maybe_draw_from_pool(
      self,
      rng: random.Random,
      p_fresh: float,
      *,
      candidates: Sequence[dialect_adapter.PoolValue],
  ) -> dialect_adapter.PoolValue | None:
    """Draws from `candidates` with probability `1 - p_fresh`, else `None`."""
    if not candidates or rng.random() < p_fresh:
      return None
    return self.draw_from_pool(rng, candidates=candidates)


def _resolve_op_filter(
    synthesizer: z3_synthesizer.Z3OpSynthesizer,
    op_filter: Sequence[str],
) -> tuple[str, ...]:
  """Resolves requested op names against `synthesizer.op_names`."""
  if not op_filter:
    return synthesizer.op_names
  by_alias: dict[str, str] = {}
  for clover_op in synthesizer.op_names:
    meta = synthesizer.get_struct_meta(clover_op)
    by_alias[clover_op] = clover_op
    by_alias[clover_op.split('.', 1)[-1]] = clover_op
    by_alias[meta.mlir_op_name] = clover_op
  selected: list[str] = []
  unknown: list[str] = []
  for requested in op_filter:
    resolved = by_alias.get(requested)
    if resolved is None:
      unknown.append(requested)
    elif resolved not in selected:
      selected.append(resolved)
  if unknown:
    raise ValueError(
        f'Unknown ops in op_filter: {", ".join(sorted(unknown))}; available:'
        f' {", ".join(synthesizer.op_names)}'
    )
  return tuple(selected)


def _flat_operand_slots(
    meta: mlir_bridge.StructMeta, spec: mlir_bridge.MlirOpSpec
) -> list[tuple[int, str, int, str]]:
  """Maps each flat operand index to `(flat_idx, member_name, slot_idx, ty)`."""
  slots: list[tuple[int, str, int, str]] = []
  flat_idx = 0
  for member, count in zip(
      meta.operands, spec.operand_group_counts, strict=True
  ):
    for slot_idx in range(count):
      slots.append(
          (flat_idx, member.name, slot_idx, spec.operand_type_strings[flat_idx])
      )
      flat_idx += 1
  return slots


def _format_mlir_op(
    mlir_op_name: str,
    operand_refs: Sequence[str],
    operand_types: Sequence[str],
    result_types: Sequence[str],
    attrs: dict[str, str],
    alloc_ssa: Callable[[], str],
) -> tuple[str, list[tuple[str, str]]]:
  """Formats one generic MLIR op line and returns `(line, produced_results)`."""
  attr_items = ', '.join(f'{key} = {val}' for key, val in sorted(attrs.items()))
  attr_str = f' <{{{attr_items}}}>' if attr_items else ''
  in_sig = ', '.join(operand_types)
  refs_str = ', '.join(operand_refs)
  produced: list[tuple[str, str]] = []

  if not result_types:
    lhs = ''
    out_sig = '()'
  elif len(result_types) == 1:
    res_ssa = alloc_ssa()
    lhs = f'{res_ssa} = '
    out_sig = result_types[0]
    produced.append((res_ssa, result_types[0]))
  else:
    base_ssa = alloc_ssa()
    lhs = f'{base_ssa}:{len(result_types)} = '
    out_sig = f'({", ".join(result_types)})'
    for idx, res_type in enumerate(result_types):
      produced.append((f'{base_ssa}#{idx}', res_type))

  line = (
      f'    {lhs}"{mlir_op_name}"({refs_str}){attr_str} : ({in_sig}) ->'
      f' {out_sig}'
  )
  return line, produced


def _assemble_module(builder: _GraphBuilder) -> str:
  """Assembles a complete MLIR `module` from `builder` state."""
  sinks = [
      val for val in builder.pool if val.ssa_name not in builder.consumed_ssa
  ]
  if not sinks and builder.pool:
    sinks = [builder.pool[-1]]

  args_str = ', '.join(f'{name}: {ty}' for name, ty in builder.func_args)
  if not sinks:
    fn_ret = ''
    ret_line = '    func.return'
  elif len(sinks) == 1:
    ret_type = sinks[0].tensor_type.to_mlir()
    fn_ret = f' -> {ret_type}'
    ret_line = f'    func.return {sinks[0].ssa_name} : {ret_type}'
  else:
    ret_types = ', '.join(val.tensor_type.to_mlir() for val in sinks)
    ret_vals = ', '.join(val.ssa_name for val in sinks)
    fn_ret = f' -> ({ret_types})'
    ret_line = f'    func.return {ret_vals} : {ret_types}'

  lines = [
      'module {',
      f'  func.func @main({args_str}){fn_ret} {{',
      *builder.op_lines,
      ret_line,
      '  }',
      '}',
  ]
  return '\n'.join(lines) + '\n'


class GraphGenerator:
  """Generates positive and single-fault negative multi-op MLIR DAGs."""

  def __init__(
      self,
      adapter: dialect_adapter.DialectAdapter,
      synthesizer: z3_synthesizer.Z3OpSynthesizer,
      config: GraphGeneratorConfig = GraphGeneratorConfig(),
  ) -> None:
    """Initializes the graph generator.

    Args:
      adapter: Dialect adapter supplying constant/none emitters and adapters.
      synthesizer: Cached per-op Z3 synthesizer.
      config: Graph-size and probability configuration.
    """
    self._adapter = adapter
    self._synthesizer = synthesizer
    self._config = config
    self._available_ops = _resolve_op_filter(synthesizer, config.op_filter)
    self._non_bool_int_dtypes = adapter.non_bool_int_dtypes

  @property
  def available_ops(self) -> tuple[str, ...]:
    """Clover operation names eligible for sampling in this generator."""
    return self._available_ops

  def generate(
      self, seed: int, *, force_negative: bool | None = None
  ) -> GeneratedGraph:
    """Generates one multi-op MLIR graph for `seed`.

    Args:
      seed: Deterministic RNG seed controlling DAG topology and op selection.
      force_negative: Optional override forcing a negative (`True`) or positive
        (`False`) graph. When `None`, sampled via `config.negative_leaf_prob`.

    Returns:
      A `GeneratedGraph` containing the emitted MLIR text and summary metrics.
    """
    rng = random.Random(seed)
    is_negative = (
        force_negative
        if force_negative is not None
        else rng.random() < self._config.negative_leaf_prob
    )
    target_ops = rng.randint(
        self._config.ops_per_graph_min, self._config.ops_per_graph_max
    )
    num_positive_ops = max(0, target_ops - 1) if is_negative else target_ops
    builder = _GraphBuilder()

    for _ in range(num_positive_ops):
      self._try_emit_positive_step(builder, rng)

    neg_target_op = ''
    neg_assertion_index: int | None = None
    neg_assertion_hint = ''
    if is_negative:
      neg_spec = self._emit_negative_leaf(builder, rng)
      if neg_spec is not None:
        neg_target_op = neg_spec.mlir_op_name
        neg_assertion_index = neg_spec.target_assertion_index
        neg_assertion_hint = neg_spec.target_assertion_hint
      else:
        is_negative = False
        if not builder.op_names:
          self._try_emit_positive_step(builder, rng)

    return GeneratedGraph(
        is_negative=is_negative,
        mlir_text=_assemble_module(builder),
        negative_assertion_hint=neg_assertion_hint,
        negative_assertion_index=neg_assertion_index,
        negative_target_op=neg_target_op,
        num_adapters_emitted=builder.num_adapters,
        num_ops_emitted=len(builder.op_names),
        num_unsat_fallbacks=builder.num_unsat_fallbacks,
        op_names=tuple(builder.op_names),
        seed=seed,
    )

  def _try_emit_positive_step(
      self, builder: _GraphBuilder, rng: random.Random
  ) -> bool:
    """Attempts to synthesize and emit one positive op into `builder`."""
    candidates = list(self._available_ops)
    rng.shuffle(candidates)
    for op_name in candidates:
      if self._emit_positive_op(builder, op_name, rng):
        return True
    return False

  def _emit_positive_op(
      self, builder: _GraphBuilder, op_name: str, rng: random.Random
  ) -> bool:
    """Synthesizes and emits a single positive `op_name` into `builder`."""
    meta = self._synthesizer.get_struct_meta(op_name)
    const_members = self._synthesizer.constant_operand_members(op_name)
    none_members = self._adapter.none_capable_operands(op_name)
    supports_none = self._adapter.supports_none
    p_fresh = builder.fresh_operand_prob()

    drawn_slots: dict[tuple[str, int], dialect_adapter.PoolValue] = {}
    pinned_operands: dict[
        str,
        dialect_adapter.TensorType
        | Sequence[dialect_adapter.TensorType | None],
    ] = {}
    variadic_counts: dict[str, int] = {}
    use_none_members: set[str] = set()
    static_pool = builder.static_pool()
    int_pool = [
        val
        for val in static_pool
        if val.tensor_type.dtype in self._non_bool_int_dtypes
    ]

    for member in meta.operands:
      if member.is_variadic:
        max_arity = self._synthesizer.config.max_variadic_len
        min_arity = min(2, max_arity)
        arity = rng.randint(min_arity, max_arity)
        variadic_counts[member.name] = arity
        slot_pins: list[dialect_adapter.TensorType | None] = []
        for slot_idx in range(arity):
          drawn = builder.maybe_draw_from_pool(
              rng, p_fresh, candidates=static_pool
          )
          if drawn is not None:
            drawn_slots[(member.name, slot_idx)] = drawn
            slot_pins.append(drawn.tensor_type)
          else:
            slot_pins.append(None)
        if any(pin is not None for pin in slot_pins):
          pinned_operands[member.name] = tuple(slot_pins)
      elif (
          member.name in none_members
          and supports_none
          and rng.random() < self._config.none_operand_prob
      ):
        use_none_members.add(member.name)
      elif member.name in const_members:
        if (
            static_pool
            and rng.random() < self._config.dynamic_const_operand_prob
        ):
          candidates = int_pool if int_pool else static_pool
          drawn = builder.draw_from_pool(rng, candidates=candidates)
          drawn_slots[(member.name, 0)] = drawn
          pinned_operands[member.name] = drawn.tensor_type
      else:
        drawn = builder.maybe_draw_from_pool(
            rng, p_fresh, candidates=static_pool
        )
        if drawn is not None:
          drawn_slots[(member.name, 0)] = drawn
          pinned_operands[member.name] = drawn.tensor_type

    none_arg = use_none_members or None
    spec = self._synthesizer.synthesize_positive(
        op_name,
        none_operands=none_arg,
        pinned_operands=pinned_operands or None,
        variadic_counts=variadic_counts or None,
    )
    if spec is None and pinned_operands:
      builder.num_unsat_fallbacks += 1
      spec = self._synthesizer.synthesize_positive(
          op_name,
          none_operands=none_arg,
          variadic_counts=variadic_counts or None,
      )
    if spec is None and variadic_counts:
      spec = self._synthesizer.synthesize_positive(
          op_name, none_operands=none_arg
      )
    if spec is None:
      return False

    self._wire_and_emit_op(
        builder,
        meta,
        spec,
        drawn_slots=drawn_slots,
        use_none_members=use_none_members,
        is_positive=True,
    )
    return True

  def _emit_negative_leaf(
      self, builder: _GraphBuilder, rng: random.Random
  ) -> mlir_bridge.MlirOpSpec | None:
    """Synthesizes and wires one single-fault negative leaf op.

    Args:
      builder: Mutable graph assembly state updated with the emitted op.
      rng: Random number generator controlling op selection and pool wiring.

    Returns:
      The emitted negative `MlirOpSpec`, or `None` if no op in
      `self._available_ops` yields a negative sample.
    """
    candidates = list(self._available_ops)
    rng.shuffle(candidates)
    chosen_op = ''
    spec: mlir_bridge.MlirOpSpec | None = None
    for op_name in candidates:
      spec = self._synthesizer.synthesize_negative(op_name, rng)
      if spec is not None:
        chosen_op = op_name
        break
    if spec is None:
      return None

    meta = self._synthesizer.get_struct_meta(chosen_op)
    const_indices = {c_op.operand_index for c_op in spec.constant_operands}
    static_pool = builder.static_pool()
    p_fresh = builder.fresh_operand_prob()
    drawn_slots: dict[tuple[str, int], dialect_adapter.PoolValue] = {}

    for flat_idx, m_name, slot_idx, type_str in _flat_operand_slots(meta, spec):
      if flat_idx in const_indices or type_str == 'none':
        continue
      target_type = dialect_adapter.TensorType.from_mlir(type_str)
      if target_type is not None and target_type.is_static:
        drawn = builder.maybe_draw_from_pool(
            rng, p_fresh, candidates=static_pool
        )
        if drawn is not None:
          drawn_slots[(m_name, slot_idx)] = drawn

    self._wire_and_emit_op(
        builder,
        meta,
        spec,
        drawn_slots=drawn_slots,
        use_none_members=frozenset(),
        is_positive=False,
    )
    return spec

  def _wire_and_emit_op(
      self,
      builder: _GraphBuilder,
      meta: mlir_bridge.StructMeta,
      spec: mlir_bridge.MlirOpSpec,
      *,
      drawn_slots: dict[tuple[str, int], dialect_adapter.PoolValue],
      use_none_members: set[str] | frozenset[str],
      is_positive: bool,
  ) -> None:
    """Wires operands (via pool, adapter, constant, none, or arg) and emits."""
    const_map = {c_op.operand_index: c_op for c_op in spec.constant_operands}
    operand_refs: list[str] = []
    actual_operand_types: list[str] = []

    for flat_idx, m_name, slot_idx, expected_type_str in _flat_operand_slots(
        meta, spec
    ):
      # Single-struct `!clover.runtime_type` specs (such as an optional `bias`
      # operand) do not expose a Z3 `none` variant yet, so `use_none_members`
      # substitutes the dialect `none` emitter here when requested.
      if m_name in use_none_members or expected_type_str == 'none':
        none_ssa = builder.alloc_ssa()
        none_line = self._adapter.emit_none_op(none_ssa)
        if none_line is not None:
          builder.op_lines.append(none_line)
          operand_refs.append(none_ssa)
          actual_operand_types.append('none')
          continue

      if (c_op := const_map.get(flat_idx)) is not None:
        const_ssa = builder.alloc_ssa()
        builder.op_lines.append(self._adapter.emit_constant_op(const_ssa, c_op))
        operand_refs.append(const_ssa)
        actual_operand_types.append(c_op.tensor_type)
        continue

      if (src_val := drawn_slots.get((m_name, slot_idx))) is not None:
        target_type = dialect_adapter.TensorType.from_mlir(expected_type_str)
        if target_type is not None and src_val.tensor_type == target_type:
          builder.consumed_ssa.add(src_val.ssa_name)
          operand_refs.append(src_val.ssa_name)
          actual_operand_types.append(expected_type_str)
          continue
        if target_type is not None:
          adapted = self._adapter.emit_adapt_chain(
              src_val, target_type, builder.alloc_ssa
          )
          if adapted is not None:
            builder.consumed_ssa.add(src_val.ssa_name)
            builder.op_lines.extend(adapted.emitted_ops)
            builder.num_adapters += len(adapted.produced_values)
            for prod in adapted.produced_values:
              builder.pool.append(prod)
              builder.consumed_ssa.add(prod.ssa_name)
            operand_refs.append(adapted.ssa_name)
            actual_operand_types.append(expected_type_str)
            continue

      arg_ssa = builder.add_func_arg(expected_type_str)
      operand_refs.append(arg_ssa)
      actual_operand_types.append(expected_type_str)

    attrs = self._adapter.postprocess_attributes(
        spec.mlir_op_name,
        spec.attributes,
        actual_operand_types,
        spec.result_type_strings,
        is_positive=is_positive,
    )
    op_line, produced = _format_mlir_op(
        spec.mlir_op_name,
        operand_refs,
        actual_operand_types,
        spec.result_type_strings,
        attrs,
        builder.alloc_ssa,
    )
    builder.op_lines.append(op_line)
    builder.op_names.append(spec.mlir_op_name)
    for res_ssa, res_type_str in produced:
      parsed_type = dialect_adapter.TensorType.from_mlir(res_type_str)
      if parsed_type is not None:
        builder.pool.append(dialect_adapter.PoolValue(res_ssa, parsed_type))
