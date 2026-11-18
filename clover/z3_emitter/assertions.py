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

from collections.abc import Mapping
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
  """

  guard: z3.BoolRef | None
  condition: z3.BoolRef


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
    conjuncts = []
    for inst in self.instances:
      if inst.guard is not None:
        conjuncts.append(z3.Implies(inst.guard, inst.condition))
      else:
        conjuncts.append(inst.condition)
    return z3.And(*conjuncts) if len(conjuncts) > 1 else conjuncts[0]

  def violate_expr(self) -> z3.BoolRef:
    """Returns expression representing the first instance violating."""
    if not self.instances:
      return z3.BoolVal(False)
    disjuncts = []
    earlier_holds: list[z3.BoolRef] = []
    for inst in self.instances:
      if inst.guard is not None:
        violation = z3.And(inst.guard, z3.Not(inst.condition))
        step = z3.And(*earlier_holds, violation) if earlier_holds else violation
        earlier_holds.append(z3.Implies(inst.guard, inst.condition))
      else:
        violation = z3.Not(inst.condition)
        step = z3.And(*earlier_holds, violation) if earlier_holds else violation
        earlier_holds.append(inst.condition)
      disjuncts.append(step)
    return z3.Or(*disjuncts) if len(disjuncts) > 1 else disjuncts[0]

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
