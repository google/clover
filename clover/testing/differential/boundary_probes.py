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

"""Spec-blind boundary-probe valid-record generation for Clover diff corpora.

Each probe pins one schema variable (or pair of variables) to a boundary value
that verifiers commonly special-case, then asks Z3 for a valid input while all
verifier assertions remain active.
"""

import collections
from collections.abc import Callable, Iterator, Sequence
import contextlib
import dataclasses
from typing import Any, TypeVar

from clover.sampler import sampler
from clover.sampler import schema as schema_lib
from clover.testing import mlir_bridge
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
import z3

# Z3 resource limit for each probe check.
_PROBE_RLIMIT = 500_000

# Spec-blind boundary probe values. Each probe pins one schema variable to a
# value that verifiers commonly special-case, then asks Z3 for a valid input.
_PROBE_BOOL_VALUES = ((False, 'f'), (True, 't'))
_PROBE_OPTIONAL_VALUES = ((False, 'none'), (True, 'some'))
# Probe-derived valid records kept per op (the sampler's records are extra).
PROBE_BUDGET = 24
# Empty, upper-bound, scalar-like and small-rank shapes; the extremes first.
_PROBE_SEQ_LENGTHS = (0, 6, 4, 1, 2, 3)
# Sequence positions whose element value is probed.
_PROBE_SEQ_ELEM_POSITIONS = (0, 1)
# The "infer this extent" marker of shape operands (e.g. a reshape's new shape).
_PROBE_INFER_EXTENT = -1
# The largest probed extent, the infer marker, zero, another negative, and small
# extents, in probe order.
_PROBE_SEQ_ELEM_VALUES = (6, _PROBE_INFER_EXTENT, 0, -2, 2, 3)
# Lengths of variadic tensor operands.
_PROBE_TENSOR_LIST_LENGTHS = (0, 1, 2)
# Values around zero, small counts/ranks, and one large value.
_PROBE_SCALAR_INT_VALUES = (-1, 0, 1, 2, 3, 4, 5, 101)
# At most this many variables per sort are paired for `v1 != v2` probes.
_PROBE_MAX_VARS_PER_SORT = 3
# Both shapes have this rank in the "different leading dim" probe.
_PROBE_SHAPE_PAIR_RANK = 2

_T = TypeVar('_T')
# A boundary probe: `(expression, case-id label)`.
Probe = tuple[z3.ExprRef | bool, str]


def conjoin(guards: Sequence[z3.BoolRef]) -> z3.BoolRef | bool:
  """Returns the conjunction of `guards`, or `True` if there are none."""
  return z3.And(*guards) if guards else True


@contextlib.contextmanager
def scoped_rlimit(
    solver: z3.Solver, rlimit: int, *, restore: int
) -> Iterator[None]:
  """Runs the body with `rlimit` on `solver`, then sets `restore`."""
  z3_utils.set_rlimit(solver, rlimit)
  try:
    yield
  finally:
    z3_utils.set_rlimit(solver, restore)


def model_to_spec(
    module: ir.Module,
    op_name: str,
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: schema_lib.OpSchema,
    model: z3.ModelRef,
) -> mlir_bridge.MlirOpSpec:
  """Renders a Z3 model of `op_name`'s inputs as an MLIR op spec."""
  sample_res = sampler.SampleResult(
      op_name=op_name,
      sample=schema_lib.sample_to_dict(gen, model),
      flat_assignment=schema_lib.extract_flat_assignment(gen, schema, model),
      num_repairs=0,
  )
  return mlir_bridge.sample_to_mlir_spec(
      module, sample_res, constant_operand_sources=gen.constant_operand_sources
  )


def valid_record(
    op_name: str,
    case_id: str,
    mlir_module: str,
    mlir_op_name: str,
    source: str,
) -> dict[str, Any]:
  """Assembles a `valid` corpus record."""
  return {
      'assert_index': None,
      'case_id': case_id,
      'clover_op_name': op_name,
      'divergence_kind': '',
      'expected_substr': '',
      'mlir_module': mlir_module,
      'mlir_op_name': mlir_op_name,
      'mode': 'valid',
      'source': source,
  }


@dataclasses.dataclass
class _ProbeSequences:
  """Sequence-valued expressions targeted by boundary probes."""

  int_sequences: list[tuple[z3.ExprRef, tuple[z3.BoolRef, ...], str, bool]]
  tensor_sequences: list[tuple[z3.ExprRef, tuple[z3.BoolRef, ...], str]]
  shape_sequences: list[tuple[z3.ExprRef, tuple[z3.BoolRef, ...], str]]


class _ValidProbes:
  """Emits deduplicated `valid` records for spec-blind boundary probes."""

  def __init__(
      self,
      module: ir.Module,
      op_name: str,
      gen: z3_emitter_lib.Z3InputGenerator,
      schema: schema_lib.OpSchema,
      seen_valid_mlir: set[str],
      records: list[dict[str, Any]],
      num_valid: int,
      *,
      restore_rlimit: int,
  ):
    self._module = module
    self._op_name = op_name
    self._gen = gen
    self._schema = schema
    self._seen_valid_mlir = seen_valid_mlir
    self._records = records
    self._restore_rlimit = restore_rlimit
    self.num_valid = num_valid

  def probe(self, probe: Probe) -> bool:
    """Adds a valid record if the probe and all asserts are satisfiable.

    Args:
      probe: `(expression, label)` of the probe.

    Returns:
      Whether a new (not previously seen) record was added.
    """
    probe_expr, label = probe
    added = False
    solver = self._gen.solver
    solver.push()
    with scoped_rlimit(solver, _PROBE_RLIMIT, restore=self._restore_rlimit):
      solver.add(probe_expr)
      if solver.check() == z3.sat:
        model = solver.model()
        spec = model_to_spec(
            self._module, self._op_name, self._gen, self._schema, model
        )
        mlir_mod = spec.to_mlir_module()
        if mlir_mod not in self._seen_valid_mlir:
          self._seen_valid_mlir.add(mlir_mod)
          self._records.append(
              valid_record(
                  self._op_name,
                  f'{self._op_name}_valid_probe_{label}_{self.num_valid}',
                  mlir_mod,
                  spec.mlir_op_name,
                  'probe',
              )
          )
          self.num_valid += 1
          added = True
      solver.pop()
    return added


def draw_round_robin(
    families: Sequence[Iterator[_T]],
    try_item: Callable[[_T], bool],
    budget: int,
) -> int:
  """Draws accepted items round-robin across `families`, up to `budget`.

  On each family's turn, items are drawn from it until one is accepted or the
  family runs out; exhausted families drop out. So every family that has an
  acceptable item gets one before any family gets a second.

  Args:
    families: Lazy item streams, in turn order.
    try_item: Tries an item; returns whether it was accepted.
    budget: Maximum number of accepted items.

  Returns:
    The number of accepted items.
  """
  accepted = 0
  active = list(families)
  while active and accepted < budget:
    still_active = []
    for family in active:
      if accepted >= budget:
        break
      for item in family:
        if try_item(item):
          accepted += 1
          still_active.append(family)
          break
    active = still_active
  return accepted


def bool_probes(schema: schema_lib.OpSchema) -> Iterator[Probe]:
  """Probes non-optional Bool schema variables at False and True."""
  for var in schema.variables:
    if var.kind in (
        schema_lib.VariableKind.BOOL,
        schema_lib.VariableKind.TENSOR_IS_RANKED,
    ):
      guard = conjoin(var.guards)
      for value, suffix in _PROBE_BOOL_VALUES:
        yield (
            z3.And(guard, var.z3_expr == z3.BoolVal(value)),
            f'{var.path}_{suffix}',
        )


def optional_probes(schema: schema_lib.OpSchema) -> Iterator[Probe]:
  """Probes every optional schema variable and constant operand at none/some."""
  for var in schema.variables:
    if var.kind == schema_lib.VariableKind.OPTIONAL_IS_SOME:
      guard = conjoin(var.guards)
      for value, suffix in _PROBE_OPTIONAL_VALUES:
        yield (
            z3.And(guard, var.z3_expr == z3.BoolVal(value)),
            f'{var.path}_{suffix}',
        )


def _collect_probe_sequences(schema: schema_lib.OpSchema) -> _ProbeSequences:
  """Collects the sequences that boundary probes target.

  The schema flattens each sequence (tensor shapes, integer-list attributes,
  constant-int operands, variadic tensor operands) into a length variable
  `Length(seq)` (TENSOR_RANK or SEQUENCE_LEN) plus element variables, so the
  sequences are recovered from the length variables.

  Args:
    schema: The op's sampler schema.

  Returns:
    The integer sequences (with tensor shapes also listed separately) and the
    tensor sequences.
  """
  seqs = _ProbeSequences(
      int_sequences=[], tensor_sequences=[], shape_sequences=[]
  )
  seen_seq_ids: set[int] = set()
  for var in schema.variables:
    if var.kind not in (
        schema_lib.VariableKind.SEQUENCE_LEN,
        schema_lib.VariableKind.TENSOR_RANK,
    ) or not z3.is_app_of(var.z3_expr, z3.Z3_OP_SEQ_LENGTH):
      continue
    seq = var.z3_expr.arg(0)
    if seq.get_id() in seen_seq_ids:
      continue
    seen_seq_ids.add(seq.get_id())
    label = var.path
    if label.startswith('len(') and label.endswith(')'):
      label = label[len('len(') : -1]
    entry = (seq, tuple(var.guards), label)
    if seq.sort().basis() == z3.IntSort():
      is_shape = var.kind == schema_lib.VariableKind.TENSOR_RANK
      seqs.int_sequences.append((*entry, not is_shape))
      if is_shape:
        seqs.shape_sequences.append(entry)
    else:
      seqs.tensor_sequences.append(entry)
  return seqs


def _int_sequence_probes(
    seq: z3.ExprRef,
    guards: tuple[z3.BoolRef, ...],
    label: str,
    allow_negative: bool = True,
) -> Iterator[Probe]:
  """Probes one int sequence, most boundary-like probes first.

  Two inferred leading extents (when negative elements are allowed) and the
  empty and upper-bound lengths (`_PROBE_SEQ_LENGTHS[:2]`) come first so a
  tight round-robin budget reaches both rank extremes across every sequence,
  then element values and remaining lengths interleaved in
  `_PROBE_SEQ_ELEM_VALUES` / `_PROBE_SEQ_LENGTHS[2:]` order. Tensor shape
  sequences pass `allow_negative=False` because static extents are non-negative
  and dynamic extents use `DYNAMIC_DIM` (`-(2**63)`), making `-1` / `-2` extent
  probes unsatisfiable under domain axioms.

  Args:
    seq: The sequence expression.
    guards: Conditions under which the sequence exists.
    label: Label prefix for case ids.
    allow_negative: Whether to emit negative element probes (`-1`, `-2`).

  Yields:
    The sequence's probes.
  """
  guard = conjoin(guards)
  if allow_negative:
    yield (
        z3.And(
            guard,
            z3.Length(seq) >= len(_PROBE_SEQ_ELEM_POSITIONS),
            *(
                z3_utils.seq_nth(seq, k) == _PROBE_INFER_EXTENT
                for k in _PROBE_SEQ_ELEM_POSITIONS
            ),
        ),
        f'{label}_two_m1',
    )
  extreme_lengths = _PROBE_SEQ_LENGTHS[:2]
  rem_lengths = _PROBE_SEQ_LENGTHS[2:]
  for length in extreme_lengths:
    yield (z3.And(guard, z3.Length(seq) == length), f'{label}_len_{length}')
  for i in range(max(len(_PROBE_SEQ_ELEM_VALUES), len(rem_lengths))):
    if i < len(_PROBE_SEQ_ELEM_VALUES):
      val = _PROBE_SEQ_ELEM_VALUES[i]
      if allow_negative or val >= 0:
        for k in _PROBE_SEQ_ELEM_POSITIONS:
          yield (
              z3.And(
                  guard, z3.Length(seq) > k, z3_utils.seq_nth(seq, k) == val
              ),
              f'{label}_elem_{k}_{val}',
          )
    if i < len(rem_lengths):
      length = rem_lengths[i]
      yield (z3.And(guard, z3.Length(seq) == length), f'{label}_len_{length}')


def _tensor_list_probes(
    tensor_sequences: Sequence[tuple[z3.ExprRef, tuple[z3.BoolRef, ...], str]],
) -> Iterator[Probe]:
  """Probes the lengths of variadic tensor operands."""
  for seq, guards, label in tensor_sequences:
    guard = conjoin(guards)
    for length in _PROBE_TENSOR_LIST_LENGTHS:
      yield (z3.And(guard, z3.Length(seq) == length), f'{label}_len_{length}')


def _scalar_int_probes(schema: schema_lib.OpSchema) -> Iterator[Probe]:
  """Probes every scalar Int schema variable at `_PROBE_SCALAR_INT_VALUES`."""
  for var in schema.variables:
    if var.kind == schema_lib.VariableKind.INTEGER and not var.path.endswith(
        ']'
    ):
      guard = conjoin(var.guards)
      for val in _PROBE_SCALAR_INT_VALUES:
        yield (z3.And(guard, var.z3_expr == val), f'{var.path}_{val}')


def _element_type_probes(schema: schema_lib.OpSchema) -> Iterator[Probe]:
  """Probes every TypeMeta schema variable at a few common element types."""
  signless = z3_types.signedness_map['Signless']
  type_ctors = [
      (z3_types.TypeMetaSort.Float(z3_types.float_format_map['F16']), 'f16'),
      (z3_types.TypeMetaSort.Float(z3_types.float_format_map['F32']), 'f32'),
      (z3_types.TypeMetaSort.Integer(16, signless), 'i16'),
      (z3_types.TypeMetaSort.Integer(32, signless), 'i32'),
      (z3_types.TypeMetaSort.Integer(64, signless), 'i64'),
  ]
  for var in schema.variables:
    if var.z3_expr.sort() == z3_types.TypeMetaSort:
      guard = conjoin(var.guards)
      for ctor, label in type_ctors:
        yield (z3.And(guard, var.z3_expr == ctor), f'{var.path}_{label}')


def _same_sort_pair_probes(schema: schema_lib.OpSchema) -> Iterator[Probe]:
  """Probes `v1 != v2` for pairs of distinct same-sort scalar variables."""
  vars_by_sort: dict[Any, list[schema_lib.Variable]] = collections.defaultdict(
      list
  )
  for var in schema.variables:
    if var.z3_expr.sort().kind() != z3.Z3_SEQ_SORT:
      vars_by_sort[var.z3_expr.sort()].append(var)
  for v_list in vars_by_sort.values():
    num_vars = min(len(v_list), _PROBE_MAX_VARS_PER_SORT)
    for idx1 in range(num_vars):
      for idx2 in range(idx1 + 1, num_vars):
        v1, v2 = v_list[idx1], v_list[idx2]
        guard = conjoin((*v1.guards, *v2.guards))
        yield (z3.And(guard, v1.z3_expr != v2.z3_expr), f'pair_{idx1}_{idx2}')


def shape_pair_probes(
    shape_sequences: Sequence[tuple[z3.ExprRef, tuple[z3.BoolRef, ...], str]],
) -> Iterator[Probe]:
  """Probes the first two tensor shapes against each other.

  The probes ask for different ranks, for one shape's rank to differ from the
  other's leading extent (verifiers often tie a padding, permutation or
  strides tensor's leading dim to the input rank), and for different leading
  extents at equal rank.

  Args:
    shape_sequences: Tensor shapes as `(sequence, guards, label)`.

  Yields:
    The probes.
  """
  if len(shape_sequences) < 2:
    return
  (s1, g1, l1), (s2, g2, l2) = shape_sequences[:2]
  guard = conjoin((*g1, *g2))
  yield (z3.And(guard, z3.Length(s1) != z3.Length(s2)), f'{l1}_{l2}_len_neq')
  for (sa, la), (sb, lb) in (((s1, l1), (s2, l2)), ((s2, l2), (s1, l1))):
    yield (
        z3.And(
            guard,
            z3.Length(sb) >= 1,
            z3.Length(sa) != z3_utils.seq_nth(sb, 0),
        ),
        f'{la}_rank_{lb}_dim0_neq',
    )
  yield (
      z3.And(
          guard,
          z3.Length(s1) == _PROBE_SHAPE_PAIR_RANK,
          z3.Length(s2) == _PROBE_SHAPE_PAIR_RANK,
          z3_utils.seq_nth(s1, 0) != z3_utils.seq_nth(s2, 0),
      ),
      f'{l1}_{l2}_dim0_neq',
  )


def sample_boundary_valid_cases(
    module: ir.Module,
    op_name: str,
    gen: z3_emitter_lib.Z3InputGenerator,
    schema: schema_lib.OpSchema,
    seen_valid_mlir: set[str],
    records: list[dict[str, Any]],
    num_valid: int,
    *,
    budget: int | None = None,
    restore_rlimit: int,
) -> int:
  """Emits spec-blind boundary valid samples (`source: probe`).

  Probe families take turns (`draw_round_robin`), each turn adding at most one
  record, until `budget` probe records exist or every family is exhausted.
  Shape and sequence boundaries go first.

  Args:
    module: The Clover IR module.
    op_name: The op to probe.
    gen: The op's Z3 generator, with every assert switch held.
    schema: The op's sampler schema.
    seen_valid_mlir: MLIR modules already emitted; updated in place.
    records: Corpus records; probe records are appended.
    num_valid: Number of valid records so far, used in case ids.
    budget: Maximum number of probe records; defaults to `PROBE_BUDGET`.
    restore_rlimit: Solver rlimit restored after each probe check.

  Returns:
    The number of valid records after probing.
  """
  if budget is None:
    budget = PROBE_BUDGET
  probes = _ValidProbes(
      module,
      op_name,
      gen,
      schema,
      seen_valid_mlir,
      records,
      num_valid,
      restore_rlimit=restore_rlimit,
  )
  seqs = _collect_probe_sequences(schema)
  families = [
      *(_int_sequence_probes(*s) for s in seqs.int_sequences),
      _scalar_int_probes(schema),
      bool_probes(schema),
      optional_probes(schema),
      _tensor_list_probes(seqs.tensor_sequences),
      _element_type_probes(schema),
      _same_sort_pair_probes(schema),
      shape_pair_probes(seqs.shape_sequences),
  ]
  draw_round_robin(families, probes.probe, budget)
  return probes.num_valid
