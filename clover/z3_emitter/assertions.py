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

"""Assertion site and instance tracking for Clover Z3 emitter."""

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
from typing import Any

from mlir import ir
import z3


@dataclasses.dataclass(frozen=True)
class AssertionInstance:
  """A single dynamic instance of an assertion in a trace or path.

  Attributes:
    guard: Optional path condition under which this assertion instance was
      reached. None if unguarded.
    condition: The evaluated boolean assertion condition expression.
    trace_index: Monotonic execution-order index assigned when this instance
      was visited during Z3 translation (`-1` if untracked).
  """

  guard: z3.BoolRef | None
  condition: z3.BoolRef
  trace_index: int = -1

  def hold_expr(self) -> z3.BoolRef:
    """Returns the clause requiring this instance to hold when reached."""
    if self.guard is not None:
      return z3.Implies(self.guard, self.condition)
    return self.condition

  def violate_expr(self) -> z3.BoolRef:
    """Returns the clause requiring this instance to be reached and fail."""
    if self.guard is not None:
      return z3.And(self.guard, z3.Not(self.condition))
    return z3.Not(self.condition)


@dataclasses.dataclass
class AssertionSite:
  """An assertion site in a Clover verifier, with its controlling switch.

  Attributes:
    index: 0-based index of this assertion site in first-seen order.
    switch: Fresh boolean switch variable controlling whether this assertion
      holds.
    loc_str: String representation of the source location of the assert.
    message_hint: Error message hint string extracted from the assert message.
    divergence: Optional divergence directive from a `# clover: <directive>`
      comment, e.g. `'kernel-derived(FINDINGS_TFL #21)'`.
    is_implicit_ods: Whether this assertion was synthesized from an implicit ODS
      constraint.
    instances: All instances of this assertion encountered during translation.
  """

  index: int
  switch: z3.BoolRef
  loc_str: str
  message_hint: str
  divergence: str | None
  is_implicit_ods: bool = False
  instances: list[AssertionInstance] = dataclasses.field(default_factory=list)

  def hold_expr(self) -> z3.BoolRef:
    """Returns the conjunction of all instance conditions holding when guarded."""
    if not self.instances:
      return z3.BoolVal(True)
    conjuncts = [inst.hold_expr() for inst in self.instances]
    return z3.And(*conjuncts) if len(conjuncts) > 1 else conjuncts[0]

  def violate_expr(self) -> z3.BoolRef:
    """Returns expression representing the first instance violating."""
    return violate_first_expr([self], 0)

  def guard_active_expr(self) -> z3.BoolRef:
    """Returns expression for whether this assertion site is reachable."""
    if not self.instances:
      return z3.BoolVal(False)
    guards = []
    for inst in self.instances:
      if inst.guard is None:
        return z3.BoolVal(True)
      guards.append(inst.guard)
    return z3.Or(*guards) if len(guards) > 1 else guards[0]


def is_tracked_site(site: AssertionSite) -> bool:
  """Returns whether every dynamic instance of `site` carries a `trace_index`.

  Requires a non-empty instance list and `trace_index >= 0` on every instance so
  a mixed tracked/untracked site keeps whole-site prefix switches instead of
  leaving untracked instances unguarded.

  Args:
    site: The assertion site to inspect.

  Returns:
    True iff `site` has at least one instance and all have `trace_index >= 0`.
  """
  return bool(site.instances) and all(
      inst.trace_index >= 0 for inst in site.instances
  )


def _check_site_index(sites: Sequence[AssertionSite], site_index: int) -> None:
  """Raises `IndexError` if `site_index` is outside `sites`."""
  if not 0 <= site_index < len(sites):
    raise IndexError(
        f'site_index {site_index} out of range for {len(sites)} assertion'
        ' sites'
    )


def prefix_switches_for_site(
    sites: Sequence[AssertionSite], site_index: int
) -> list[z3.BoolRef]:
  """Returns hard whole-site prefix switches needed before `sites[site_index]`.

  Tracked sites already encode earlier-executed dynamic instances of every other
  site in `violate_first_expr` / `guard_reachable_first_expr`, so they return an
  empty list (allowing a prefix helper reused *after* the target instance to be
  relaxed). Untracked or empty sites return switches for `sites[:site_index]`.

  Args:
    sites: All assertion sites for the verifier in site-index order.
    site_index: Position of the target site in `sites`.

  Returns:
    Whole-site switch variables to enforce as a hard prefix.
  """
  _check_site_index(sites, site_index)
  if is_tracked_site(sites[site_index]):
    return []
  return [s.switch for s in sites[:site_index]]


def relaxable_switches_for_site(
    sites: Sequence[AssertionSite],
    site_index: int,
    *,
    exclude_index: int | None = None,
) -> list[z3.BoolRef]:
  """Returns soft whole-site switches held unless relaxed by an unsat core.

  For tracked target sites, this covers every other site (`k != site_index`)
  because hard prefix protection is enforced per dynamic instance; for untracked
  sites, it covers only suffix sites (`k > site_index`).

  Args:
    sites: All assertion sites for the verifier in site-index order.
    site_index: Position of the target site in `sites`.
    exclude_index: Optional second site index to omit (e.g. dual-fault partner).

  Returns:
    Switch variables eligible for unsat-core relaxation.
  """
  _check_site_index(sites, site_index)
  is_tracked = is_tracked_site(sites[site_index])
  return [
      s.switch
      for k_idx, s in enumerate(sites)
      if (k_idx != site_index if is_tracked else k_idx > site_index)
      and k_idx != exclude_index
  ]


def _earlier_other_holds(
    sites: Sequence[AssertionSite], site_index: int, inst: AssertionInstance
) -> Sequence[z3.BoolRef]:
  """Returns hold clauses for other-site instances executing before `inst`.

  When assertions execute across loops or repeated helper calls, violating
  instance `inst` reaches execution at runtime only if every earlier-executed
  dynamic instance of any other site (`0 <= other.trace_index <
  inst.trace_index`, plus any untracked prefix instance) also holds.

  Args:
    sites: All tracked assertion sites for the verifier in site-index order.
    site_index: Position of the target site in `sites`.
    inst: Specific dynamic instance of `sites[site_index]` being violated.

  Returns:
    Hold constraints for every dynamic instance of `s_idx != site_index` that
    executes before `inst`.
  """
  if inst.trace_index < 0:
    return []
  holds: list[z3.BoolRef] = []
  for s_idx, other_site in enumerate(sites):
    if s_idx == site_index:
      continue
    for other in other_site.instances:
      if 0 <= other.trace_index < inst.trace_index or (
          s_idx < site_index and other.trace_index < 0
      ):
        holds.append(other.hold_expr())
  return holds


def _partition_other_holds(
    sites: Sequence[AssertionSite], site_index: int
) -> list[list[z3.BoolRef]] | None:
  """Buckets other-site hold clauses into deltas between target instances.

  When `sites[site_index]` is fully tracked and ordered by non-decreasing
  `trace_index`, returns one list `deltas[k]` per target instance `k` holding
  every other-site instance executing in `[t_{k-1}, t_k)` (with `deltas[0]`
  containing `< t_0`, including untracked prefix instances keyed at `-1`).
  Returns `None` when the site is untracked, mixed, or unsorted.

  Args:
    sites: All assertion sites for the verifier in site-index order.
    site_index: Position of the target site in `sites`.

  Returns:
    Per-instance delta hold lists in `O(M log M + N)`, or `None`.
  """
  site = sites[site_index]
  instances = site.instances
  if not is_tracked_site(site):
    return None
  if any(
      instances[k].trace_index > instances[k + 1].trace_index
      for k in range(len(instances) - 1)
  ):
    return None
  max_trace = instances[-1].trace_index
  other_entries: list[tuple[int, z3.BoolRef]] = []
  for s_idx, other_site in enumerate(sites):
    if s_idx == site_index:
      continue
    for other in other_site.instances:
      if 0 <= other.trace_index < max_trace:
        other_entries.append((other.trace_index, other.hold_expr()))
      elif s_idx < site_index and other.trace_index < 0:
        other_entries.append((-1, other.hold_expr()))
  other_entries.sort(key=lambda entry: entry[0])
  deltas: list[list[z3.BoolRef]] = [[] for _ in instances]
  pos = 0
  num_entries = len(other_entries)
  for k, inst in enumerate(instances):
    bucket = deltas[k]
    while pos < num_entries and other_entries[pos][0] < inst.trace_index:
      bucket.append(other_entries[pos][1])
      pos += 1
  return deltas


def iter_violate_first_candidates(
    sites: Sequence[AssertionSite], site_index: int
) -> Iterator[z3.BoolRef]:
  """Lazily yields per-instance expressions where `sites[site_index]` fails.

  For each dynamic instance of `sites[site_index]` (in execution order), yields
  a conjunction holding every earlier instance of `sites[site_index]` and every
  earlier-executed dynamic instance of other sites (`trace_index <
  inst.trace_index`, plus untracked prefix instances).

  Args:
    sites: All tracked assertion sites for the verifier in site-index order.
    site_index: Position of the target site in `sites`.

  Yields:
    One Z3 candidate expression per dynamic instance of `sites[site_index]`.

  Raises:
    IndexError: If `site_index` is negative or >= `len(sites)`.
  """
  _check_site_index(sites, site_index)
  site = sites[site_index]
  deltas = _partition_other_holds(sites, site_index)
  earlier_same_holds: list[z3.BoolRef] = []
  earlier_other_holds: list[z3.BoolRef] = []
  for k, inst in enumerate(site.instances):
    if deltas is not None:
      earlier_other_holds.extend(deltas[k])
      other_holds: Sequence[z3.BoolRef] = earlier_other_holds
    else:
      other_holds = _earlier_other_holds(sites, site_index, inst)
    clauses = [*earlier_same_holds, *other_holds, inst.violate_expr()]
    yield z3.And(*clauses) if len(clauses) > 1 else clauses[0]
    earlier_same_holds.append(inst.hold_expr())


def _fold_first_expr(
    sites: Sequence[AssertionSite],
    site_index: int,
    *,
    require_violation: bool,
) -> z3.BoolRef:
  """Builds a Horner formula for the first violated or reachable instance."""
  _check_site_index(sites, site_index)
  instances = sites[site_index].instances
  if not instances:
    return z3.BoolVal(False)
  deltas = _partition_other_holds(sites, site_index)
  acc: z3.BoolRef | None = None
  for k in range(len(instances) - 1, -1, -1):
    inst = instances[k]
    if require_violation:
      target = inst.violate_expr()
    else:
      target = inst.guard if inst.guard is not None else z3.BoolVal(True)
    if deltas is not None:
      body = (
          target
          if acc is None
          else z3.Or(target, z3.And(inst.hold_expr(), acc))
      )
      delta = deltas[k]
      acc = z3.And(*delta, body) if delta else body
    else:
      other_holds = _earlier_other_holds(sites, site_index, inst)
      step = z3.And(*other_holds, target) if other_holds else target
      acc = step if acc is None else z3.Or(step, z3.And(inst.hold_expr(), acc))
  assert acc is not None
  return acc


def violate_first_expr(
    sites: Sequence[AssertionSite], site_index: int
) -> z3.BoolRef:
  """Returns expression for `sites[site_index]` being the first site violated.

  For fully tracked sites with non-decreasing `trace_index`, folds other-site
  hold deltas into a right-nested Horner formula (`O(N + M)` size, `O(M log M +
  N)` construction time across `N` target and `M` other-site instances). Falls
  back to per-instance scans for untracked, mixed, or unsorted sites.

  Args:
    sites: All tracked assertion sites for the verifier in site-index order.
    site_index: Position of the target site in `sites`.

  Returns:
    A Z3 boolean expression satisfied iff an instance of `sites[site_index]` is
    violated first.

  Raises:
    IndexError: If `site_index` is negative or >= `len(sites)`.
  """
  return _fold_first_expr(sites, site_index, require_violation=True)


def guard_reachable_first_expr(
    sites: Sequence[AssertionSite], site_index: int
) -> z3.BoolRef:
  """Returns expression for reaching `sites[site_index]` with prior holds true.

  Matches the dynamic execution-order semantics of `violate_first_expr`, but
  checks only that some target instance's guard is active rather than that its
  condition fails. Used by `z3_harness_main` so branch-rejection asserts before
  a later reuse of an earlier helper are not falsely flagged vacuous.

  Args:
    sites: All tracked assertion sites for the verifier in site-index order.
    site_index: Position of the target site in `sites`.

  Returns:
    A Z3 boolean expression satisfied iff some instance of `sites[site_index]`
    is reachable after every earlier dynamic instance holds.

  Raises:
    IndexError: If `site_index` is negative or >= `len(sites)`.
  """
  return _fold_first_expr(sites, site_index, require_violation=False)


def extract_message_hint(msg_val: ir.Value) -> str:
  """Extracts a message hint string from an assert message IR value."""
  op = None
  if isinstance(msg_val, ir.Operation):
    op = msg_val
  elif isinstance(msg_val, ir.OpView):
    op = msg_val.operation
  elif isinstance(msg_val, ir.Value):
    owner = getattr(msg_val, 'owner', None)
    if isinstance(owner, ir.Operation):
      op = owner
    elif isinstance(owner, ir.OpView):
      op = owner.operation
    elif hasattr(owner, 'operation'):
      op = owner.operation

  if op is None or not isinstance(op, ir.Operation):
    return ''

  if op.name == 'clover.literal':
    if 'value' in op.attributes:
      try:
        return ir.StringAttr(op.attributes['value']).value
      except (ValueError, RuntimeError):
        pass
  elif op.name == 'clover.format':
    if 'fmt_pieces' in op.attributes:
      try:
        pieces_attr = ir.ArrayAttr(op.attributes['fmt_pieces'])
        pieces = [ir.StringAttr(p).value for p in pieces_attr]
        non_empty = [p.strip() for p in pieces if p.strip()]
        if non_empty:
          return max(non_empty, key=len)
      except (ValueError, RuntimeError):
        pass
  return ''


def new_assertion_site(op: ir.Operation, index: int) -> AssertionSite:
  """Creates the `AssertionSite` for a `clover.assert_` op, with no instances.

  Args:
    op: The `clover.assert_` operation.
    index: The site's index among the op's tracked asserts.

  Returns:
    A site with switch variable `assert_switch_<index>`, the op's location,
    message hint and `clover_divergence` attribute (or None).
  """
  divergence = None
  if 'clover_divergence' in op.attributes:
    divergence = ir.StringAttr(op.attributes['clover_divergence']).value
  return AssertionSite(
      index=index,
      switch=z3.Bool(f'assert_switch_{index}'),
      loc_str=str(op.location),
      message_hint=extract_message_hint(op.operands[1]),
      divergence=divergence,
      is_implicit_ods='clover_implicit_ods' in op.attributes,
      instances=[],
  )


def _extract_seq_len_expr(expr: Any) -> tuple[Any, int] | None:
  """Extracts (seq_expr, const_offset) if expr is Length(seq) + const."""
  if not hasattr(expr, 'decl'):
    return None
  if z3.is_app(expr):
    kind = expr.decl().kind()
    if kind == z3.Z3_OP_SEQ_LENGTH:
      return expr.arg(0), 0
    if kind == z3.Z3_OP_ADD and expr.num_args() == 2:
      a0, a1 = expr.arg(0), expr.arg(1)
      if z3.is_int_value(a1):
        res = _extract_seq_len_expr(a0)
        if res is not None:
          return res[0], res[1] + a1.as_long()
      elif z3.is_int_value(a0):
        res = _extract_seq_len_expr(a1)
        if res is not None:
          return res[0], res[1] + a0.as_long()
    elif kind == z3.Z3_OP_SUB and expr.num_args() == 2:
      a0, a1 = expr.arg(0), expr.arg(1)
      if z3.is_int_value(a1):
        res = _extract_seq_len_expr(a0)
        if res is not None:
          return res[0], res[1] - a1.as_long()
  return None


def harvest_length_relations(expr: Any) -> list[tuple[Any, Any, int]]:
  """Harvests Length(s1) == Length(s2) + c relations from asserted conjuncts."""
  relations = []
  worklist = [expr]
  while worklist:
    curr = worklist.pop()
    if not hasattr(curr, 'decl') or not z3.is_app(curr):
      continue
    kind = curr.decl().kind()
    if kind == z3.Z3_OP_AND:
      worklist.extend(curr.children())
    elif kind == z3.Z3_OP_EQ and curr.num_args() == 2:
      e1 = _extract_seq_len_expr(curr.arg(0))
      e2 = _extract_seq_len_expr(curr.arg(1))
      if e1 is not None and e2 is not None:
        s1, c1 = e1
        s2, c2 = e2
        relations.append((s1, s2, c2 - c1))
  return relations


def try_match_format_literal_compare(
    op: ir.Operation,
    pred: Any,
    value_map: Mapping[Any, Any],
) -> z3.BoolRef | None:
  """Lowers clover.format == / != clover.literal to integer comparison if possible."""
  pred_val = getattr(pred, 'value', pred)
  if pred_val not in (0, 1):
    return None

  def _to_op(val: ir.Value) -> ir.Operation | None:
    owner = val.owner
    if isinstance(owner, ir.Operation):
      return owner
    if hasattr(owner, 'operation') and isinstance(
        owner.operation, ir.Operation
    ):
      return owner.operation
    return None

  def _extract(op1: ir.Value, op2: ir.Value) -> tuple[ir.Operation, str] | None:
    o1 = _to_op(op1)
    o2 = _to_op(op2)
    if (
        o1 is not None
        and o1.name == 'clover.format'
        and o2 is not None
        and o2.name == 'clover.literal'
        and 'value' in o2.attributes
        and isinstance(o2.attributes['value'], ir.StringAttr)
    ):
      return o1, ir.StringAttr(o2.attributes['value']).value
    return None

  fmt_pair = _extract(op.operands[0], op.operands[1]) or _extract(
      op.operands[1], op.operands[0]
  )
  if not fmt_pair:
    return None

  fmt_op, lit_str = fmt_pair
  pieces = [
      ir.StringAttr(a).value
      for a in ir.ArrayAttr(fmt_op.attributes['fmt_pieces'])
  ]
  if len(pieces) == 2 and len(fmt_op.operands) == 1:
    pfx, sfx = pieces[0], pieces[1]
    if lit_str.startswith(pfx) and lit_str.endswith(sfx):
      mid = lit_str[len(pfx) : len(lit_str) - len(sfx)]
      try:
        val = int(mid)
        arg = value_map[fmt_op.operands[0]]
        is_eq = pred_val == 0
        return (arg == val) if is_eq else (arg != val)
      except ValueError:
        pass
  return None
