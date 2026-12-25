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

"""Evaluation-time input bound parsing and loop-bound resolution for Z3."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import os
import re
from typing import Any, cast

from clover import types as types_mod
from clover.z3_emitter import domain
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils
from mlir import ir
from mlir.dialects import func
import z3

# Resource limit for the auxiliary solver check in
# `LoopBoundResolver.input_bound_implies_trip_count`.
_BOUND_CHECK_RLIMIT = 100_000
_BOUND_KEY_GRAMMAR_MSG = (
    'expected len(<path>), max(<path>), <path> (where <path> is'
    ' [self.]<name>(.<member>)*), or <stem>:<line>[#<n>]'
)
_BOUND_KEY_MAX_LEN = 256
_LOCATION_KEY_RE = re.compile(r'^[A-Za-z_][\w.-]*:\d+(#\d+)?$')
_MAX_GROUND_ELEM_CLAUSES = 64
MAX_GROUND_ELEM_CLAUSES = _MAX_GROUND_ELEM_CLAUSES


@dataclasses.dataclass(frozen=True)
class _LoopDepMemoKey:
  """Memoization key for `depends_on_enclosing_loop`."""

  value: ir.Value
  frame_id: int
  allow_iv: bool


@dataclasses.dataclass(frozen=True)
class BoundTarget:
  """Describes a verifier input or member and its evaluation-time bound target.

  Attributes:
    name: The member or parameter name on the verifier signature.
    expr: The Z3 expression for the member or parameter.
    trace_expr: The unwrapped Z3 expression matched when tracing loop bounds
      (`shape` sequence for tensors, or unwrapped value for optional inputs).
    clover_type: The declared Clover type of `expr`.
    kind: One of `'rank'`, `'sequence'`, `'tensor_list_rank'`, `'int'`, or
      `'other'`.
    path: The canonical `<path>` for the boundable entity (`<name>.shape` for
      tensors, `<name>` for sequence and integer attributes), or None if not
      boundable.
    key: The canonical user-facing bound key (`len(<name>.shape)`,
      `len(<name>)`, or `<name>`), or None if `clover_type` is not boundable via
      `bounds`.
    meaning: Human-readable description of what `key` bounds.
    bounded_expr: The Z3 integer expression (`z3.Length(...)` for ranks and
      sequences, or the unwrapped integer expression for integer attributes)
      that `bounds[key]` constrains from above, or None if not boundable.
    guards: Guard conditions (such as `is_some(...)` or
      `tensor_sort.is_fn(...)`) under which `bounded_expr` is well-defined.
    max_key: The canonical user-facing element-value bound key
      (`max(<name>.shape)` for tensor shapes or `max(<name>)` for integer
      sequence attributes), or None if not applicable.
  """

  name: str
  expr: Any
  trace_expr: Any
  clover_type: types_mod.Type
  kind: str
  path: str | None
  key: str | None
  meaning: str
  bounded_expr: Any | None
  guards: tuple[z3.BoolRef, ...] = ()
  max_key: str | None = None

  @property
  def is_sequence(self) -> bool:
    """Returns True if this target bounds a sequence length or tensor rank."""
    return self.kind in ('rank', 'sequence')


@dataclasses.dataclass(frozen=True)
class EnclosingLoopIv:
  """Tracks an enclosing `scf.for` induction variable and its Z3 bounds."""

  iv_sym: Any
  lower_bound: Any
  upper_bound: Any


@dataclasses.dataclass(frozen=True)
class InlineFrame:
  """Tracks the caller operand mapping for an inlined `func.func` call.

  Attributes:
    func_op: The inlined `func.FuncOp`.
    arg_map: Mapping from `func_op`'s entry block arguments (`ir.Value`) to the
      caller's operand `ir.Value`s.
    parent: The enclosing `InlineFrame` if this call was itself inside an
      inlined function, or None at the top-level verifier.
  """

  func_op: func.FuncOp
  arg_map: Mapping[ir.Value, ir.Value]
  parent: 'InlineFrame | None' = None

  @property
  def call_key(self) -> tuple[str, tuple[ir.Value, ...]]:
    """Returns the `(callee_name, caller_operands)` key for this frame."""
    return (
        ir.StringAttr(self.func_op.attributes['sym_name']).value,
        tuple(
            self.arg_map[arg]
            for arg in self.func_op.regions[0].blocks[0].arguments
        ),
    )


class LoopBoundResolver:
  """Resolves evaluation-time Z3 loop bounds and tracks active loops/frames."""

  def __init__(
      self,
      *,
      domain_constraints: Callable[
          [z3.ExprRef, types_mod.Type], list[z3.BoolRef]
      ],
      expr_axioms: Mapping[int, z3.BoolRef] | None = None,
      expr_deps: Mapping[int, tuple[z3.ExprRef, ...]] | None = None,
      function_ops: Mapping[str, func.FuncOp],
      get_or_create_sort_for_type: Callable[[types_mod.Type], z3.SortRef],
      inputs: Sequence[z3_types.Input],
      name_to_clover_type: Mapping[str, types_mod.Type],
      resolve_clover_type: Callable[[types_mod.Type], types_mod.Type],
      runtime_supertype_targets: frozenset[str] = frozenset(),
      target_op_name: str | None = None,
  ):
    """Initializes the loop bound resolver.

    Args:
      domain_constraints: Returns domain constraints for a Z3 expression.
      expr_axioms: Optional mapping from synthetic Z3 AST IDs (such as guarded
        quotient variables) to their defining Z3 axioms for bound proofs.
      expr_deps: Optional mapping from synthetic Z3 AST IDs (such as guarded
        quotient variables) to their operand Z3 expressions for bound tracing.
      function_ops: Mapping from function symbol names to `func.FuncOp`s.
      get_or_create_sort_for_type: Returns the Z3 sort for a Clover `Type`.
      inputs: The verifier's top-level `Input` descriptors.
      name_to_clover_type: Registered nominal Clover types by name.
      resolve_clover_type: Dereferences `TypeRef` to its registered `Type`.
      runtime_supertype_targets: Supertype struct names actively targeted as
        runtime values in the module.
      target_op_name: Optional target operation name for location keys.
    """
    self._domain_constraints = domain_constraints
    self._expr_axioms = expr_axioms
    self._expr_deps = expr_deps
    self._function_ops = function_ops
    self._get_or_create_sort_for_type = get_or_create_sort_for_type
    self._inputs = inputs
    self._name_to_clover_type = name_to_clover_type
    self._resolve_clover_type = resolve_clover_type
    self._runtime_supertype_targets = runtime_supertype_targets
    self._target_op_name = target_op_name

    self.enclosing_loop_ivs: dict[int, EnclosingLoopIv] = {}
    self.inline_frames: list[InlineFrame] = []
    self.required_bounds: list[RequiredBound] = []
    self._resolved_loop_bounds: dict[
        tuple[ir.Operation, tuple[tuple[str, tuple[ir.Value, ...]], ...]],
        tuple[RequiredBound, bool],
    ] = {}
    self._location_key_sources: dict[
        str, tuple[tuple[str | None, str], str]
    ] = {}
    self._seen_required_bounds: set[tuple[str, str]] = set()
    self._unknown_loc_loop_ordinals: dict[ir.Operation, int] = {}

  def _collect_referenced_axioms(self, *exprs: z3.AstRef) -> list[z3.BoolRef]:
    """Collects defining axioms for synthetic AST IDs reachable from `exprs`."""
    if not self._expr_axioms:
      return []
    axioms: list[z3.BoolRef] = []
    visited: set[int] = set()

    def walk(expr: z3.AstRef) -> None:
      if not isinstance(expr, z3.ExprRef):
        return
      expr_id = expr.get_id()
      if expr_id in visited:
        return
      visited.add(expr_id)
      if expr_id in self._expr_axioms:
        axiom = self._expr_axioms[expr_id]
        axioms.append(axiom)
        walk(axiom)
      if self._expr_deps and expr_id in self._expr_deps:
        for dep in self._expr_deps[expr_id]:
          walk(dep)
      if z3.is_app(expr):
        for child in expr.children():
          walk(child)

    for expr in exprs:
      walk(expr)
    return axioms

  def _loop_source_identity(self, op: ir.Operation) -> tuple[str | None, str]:
    """Returns `(enclosing_module_name, raw_filename)` identifying a loop's source."""
    try:
      raw_filename = file_line_col_loc(op.location).filename
    except (ValueError, TypeError):
      raw_filename = ''
    return (self._enclosing_module_name(op), raw_filename)

  def _record_bound(
      self,
      result: tuple[RequiredBound, bool],
      call_site_key: tuple[
          ir.Operation, tuple[tuple[str, tuple[ir.Value, ...]], ...]
      ],
  ) -> None:
    req_bound, is_input_keyed = result
    if not is_input_keyed:
      curr_source = self._loop_source_identity(call_site_key[0])
      if req_bound.key in self._location_key_sources:
        prev_source, prev_loc = self._location_key_sources[req_bound.key]
        if prev_source != curr_source:
          raise ValueError(
              f'Duplicate Z3 loop-bound location key {req_bound.key!r} for'
              f' loops from different sources at {prev_loc} and'
              f' {req_bound.location}'
          )
      else:
        self._location_key_sources[req_bound.key] = (
            curr_source,
            req_bound.location,
        )
    self._resolved_loop_bounds[call_site_key] = result
    dedup_key = (
        (req_bound.key, '')
        if is_input_keyed
        else (req_bound.key, req_bound.location)
    )
    if dedup_key not in self._seen_required_bounds:
      self._seen_required_bounds.add(dedup_key)
      self.required_bounds.append(req_bound)

  def collect_loop_bound_sources(
      self,
      lb_z3: z3.ExprRef,
      ub_z3: z3.ExprRef,
      targets: Sequence[BoundTarget] | None = None,
  ) -> tuple[dict[str, BoundTarget], bool]:
    """Traces `lb_z3` and `ub_z3` back to the verifier inputs they depend on.

    Args:
      lb_z3: The Z3 expression for the loop lower bound.
      ub_z3: The Z3 expression for the loop upper bound.
      targets: `BoundTarget` descriptors for the verifier's inputs/members. If
        None, uses `self.iter_verifier_input_targets()`.

    Returns:
      A `(sources_by_name, untraceable)` tuple. If `untraceable` is False and
      `len(sources_by_name) == 1`, the loop's bounds reference only that single
      verifier input.
    """
    if targets is None:
      targets = self.iter_verifier_input_targets()
    candidates: dict[int, BoundTarget] = {
        target.trace_expr.get_id(): target
        for target in targets
        if target.kind != 'tensor_list_rank'
    }
    root_struct_ids: set[int] = {
        arg.expr.get_id()
        for arg in self._inputs
        if isinstance(
            resolved := self._resolve_clover_type(arg.clover_type),
            types_mod.StructType,
        )
        and not domain.is_value_struct(resolved)
    }

    found: dict[str, BoundTarget] = {}
    untraceable = False
    saw_seq_len = False
    visited: set[tuple[int, bool]] = set()

    def walk(expr: z3.AstRef, under_seq_len: bool = False) -> None:
      nonlocal untraceable, saw_seq_len
      if not isinstance(expr, z3.ExprRef):
        return
      expr_id = expr.get_id()
      state = (expr_id, under_seq_len)
      if state in visited:
        return
      visited.add(state)
      if expr_id in candidates:
        cand = candidates[expr_id]
        if cand.key is None:
          untraceable = True
        elif cand.is_sequence and not under_seq_len:
          untraceable = True
        elif not cand.is_sequence and under_seq_len:
          untraceable = True
        else:
          found[cand.name] = cand
        return
      if expr_id in self.enclosing_loop_ivs:
        enclosing_iv = self.enclosing_loop_ivs[expr_id]
        walk(enclosing_iv.lower_bound, under_seq_len=under_seq_len)
        walk(enclosing_iv.upper_bound, under_seq_len=under_seq_len)
        return
      if self._expr_deps and expr_id in self._expr_deps:
        for dep in self._expr_deps[expr_id]:
          walk(dep, under_seq_len=under_seq_len)
        return
      if expr_id in root_struct_ids:
        untraceable = True
        return
      if not z3.is_app(expr):
        return
      decl_kind = expr.decl().kind()
      if (
          decl_kind == getattr(z3, 'Z3_OP_SEQ_NTH', -1)
          or expr.decl().name() == 'seq.nth'
      ):
        untraceable = True
        return
      if decl_kind == z3.Z3_OP_SEQ_LENGTH:
        saw_seq_len = True
        seq_arg = expr.arg(0)
        while (
            z3.is_app(seq_arg) and seq_arg.decl().kind() == z3.Z3_OP_SEQ_EXTRACT
        ):
          seq_arg = seq_arg.arg(0)
        walk(seq_arg, under_seq_len=True)
        return
      for child in expr.children():
        walk(child, under_seq_len=under_seq_len)

    walk(lb_z3)
    walk(ub_z3)
    if len(found) == 1:
      only_source = next(iter(found.values()))
      if only_source.is_sequence and not saw_seq_len:
        untraceable = True
      elif not only_source.is_sequence and saw_seq_len:
        untraceable = True
    return found, untraceable

  def depends_on_enclosing_loop(
      self,
      value: ir.Value,
      allow_enclosing_iv: bool = True,
      ctx: InlineFrame | None = None,
  ) -> bool:
    """Returns True if `value` depends on an enclosing or prior `scf.for` loop."""
    initial_frame = (
        ctx
        if ctx is not None
        else (self.inline_frames[-1] if self.inline_frames else None)
    )
    memo: dict[_LoopDepMemoKey, bool] = {}
    keep_alive: list[InlineFrame] = []

    def check(
        val: ir.Value, frame: InlineFrame | None, allow_iv: bool = True
    ) -> bool:
      memo_key = _LoopDepMemoKey(
          value=val, frame_id=id(frame), allow_iv=allow_iv
      )
      if memo_key in memo:
        return memo[memo_key]
      memo[memo_key] = False

      owner = val.owner
      if isinstance(owner, ir.Block):
        parent = owner.owner
        parent_op = parent.operation if hasattr(parent, 'operation') else parent
        if parent_op is not None and parent_op.name == 'scf.for':
          if allow_iv and list(owner.arguments) and val == owner.arguments[0]:
            res = check(parent_op.operands[0], frame, allow_iv=True) or check(
                parent_op.operands[1], frame, allow_iv=True
            )
          else:
            res = True
        elif parent_op is not None and parent_op.name == 'func.func':
          if frame is not None and val in frame.arg_map:
            res = check(frame.arg_map[val], frame.parent, allow_iv=allow_iv)
          else:
            res = False
        else:
          res = False
        memo[memo_key] = res
        return res

      raw_op = owner.operation if hasattr(owner, 'operation') else owner
      if raw_op.name == 'scf.for':
        res = True
      elif raw_op.name == 'scf.if':
        if check(raw_op.operands[0], frame, allow_iv=False):
          res = True
        else:
          res_idx = next(i for i, r in enumerate(raw_op.results) if r == val)
          res = False
          for region in raw_op.regions:
            if not region.blocks:
              continue
            for sub_op in region.blocks[0].operations:
              raw_sub = (
                  sub_op.operation if hasattr(sub_op, 'operation') else sub_op
              )
              if raw_sub.name == 'scf.yield' and res_idx < len(
                  raw_sub.operands
              ):
                if check(raw_sub.operands[res_idx], frame, allow_iv=allow_iv):
                  res = True
                  break
            if res:
              break
      elif raw_op.name == 'clover.call':
        callee_name = cast(
            ir.FlatSymbolRefAttr, raw_op.attributes['callee']
        ).value
        callee_op = self._function_ops.get(callee_name)
        if callee_op is not None:
          callee_block = callee_op.regions[0].blocks[0]
          callee_frame = InlineFrame(
              func_op=callee_op,
              arg_map=dict(zip(callee_block.arguments, raw_op.operands)),
              parent=frame,
          )
          keep_alive.append(callee_frame)
          res = False
          for sub_op in reversed(list(callee_block.operations)):
            raw_sub = (
                sub_op.operation if hasattr(sub_op, 'operation') else sub_op
            )
            if raw_sub.name == 'func.return':
              if raw_sub.operands:
                res = check(
                    raw_sub.operands[0], callee_frame, allow_iv=allow_iv
                )
              break
        else:
          res = any(
              check(opnd, frame, allow_iv=allow_iv) for opnd in raw_op.operands
          )
      else:
        res = any(
            check(opnd, frame, allow_iv=allow_iv) for opnd in raw_op.operands
        )

      memo[memo_key] = res
      return res

    return check(value, initial_frame, allow_iv=allow_enclosing_iv)

  @contextlib.contextmanager
  def enclosing_loop(
      self, iv_sym: z3.ExprRef, lb_z3: z3.ExprRef, ub_z3: z3.ExprRef
  ):
    """Context manager registering an enclosing loop IV for inner bound discovery."""
    iv_id = iv_sym.get_id()
    self.enclosing_loop_ivs[iv_id] = EnclosingLoopIv(
        iv_sym=iv_sym, lower_bound=lb_z3, upper_bound=ub_z3
    )
    try:
      yield
    finally:
      del self.enclosing_loop_ivs[iv_id]

  @contextlib.contextmanager
  def inline_frame(
      self, func_op: func.FuncOp, caller_operands: Sequence[ir.Value]
  ):
    """Context manager pushing and popping an InlineFrame for inlined calls."""
    block = func_op.regions[0].blocks[0]
    frame = InlineFrame(
        func_op=func_op,
        arg_map=dict(zip(block.arguments, caller_operands)),
        parent=self.inline_frames[-1] if self.inline_frames else None,
    )
    self.inline_frames.append(frame)
    try:
      yield frame
    finally:
      self.inline_frames.pop()

  def input_bound_implies_trip_count(
      self,
      source: BoundTarget,
      trip_count: z3.ExprRef,
  ) -> bool:
    """Returns True if bounding `source` by `K >= 0` implies `trip_count <= K`."""
    if source.bounded_expr is None:
      return False
    k_sym = z3.FreshInt('bound_k')
    check_solver = z3.Solver()
    utils.set_rlimit(check_solver, _BOUND_CHECK_RLIMIT)
    check_solver.add(k_sym >= 0)
    axiom_roots: list[z3.AstRef] = [trip_count]
    if self.enclosing_loop_ivs:
      for enc in self.enclosing_loop_ivs.values():
        check_solver.add(
            enc.lower_bound <= enc.iv_sym, enc.iv_sym < enc.upper_bound
        )
        axiom_roots.extend((enc.lower_bound, enc.upper_bound))
    for axiom in self._collect_referenced_axioms(*axiom_roots):
      check_solver.add(axiom)
    for guard in source.guards:
      check_solver.add(guard)
    if source.is_sequence:
      check_solver.add(0 <= source.bounded_expr)
    else:
      check_solver.add(
          *self._domain_constraints(source.expr, source.clover_type)
      )
    check_solver.add(source.bounded_expr <= k_sym)
    check_solver.add(trip_count > k_sym)
    return check_solver.check() == z3.unsat

  def is_resolved(self, op: ir.Operation) -> bool:
    """Returns True if `op` has already been resolved in the current inlining context."""
    call_site_key = (op, tuple(f.call_key for f in self.inline_frames))
    return call_site_key in self._resolved_loop_bounds

  def _append_bound_targets(
      self,
      targets: list[BoundTarget],
      name: str,
      expr: Any,
      clover_type: types_mod.Type,
  ) -> None:
    """Appends primary and optional element-rank `BoundTarget`s for `expr`."""
    kwargs = dict(
        get_or_create_sort_for_type=self._get_or_create_sort_for_type,
        name_to_clover_type=self._name_to_clover_type,
        resolve_clover_type=self._resolve_clover_type,
        runtime_supertype_targets=self._runtime_supertype_targets,
    )
    targets.append(extract_bound_target(name, expr, clover_type, **kwargs))
    rank_target = extract_tensor_list_rank_target(
        name, expr, clover_type, **kwargs
    )
    if rank_target is not None:
      targets.append(rank_target)

  def iter_verifier_input_targets(self) -> list[BoundTarget]:
    """Returns `BoundTarget` descriptors for every verifier input or member."""
    targets: list[BoundTarget] = []
    for i, arg in enumerate(self._inputs):
      resolved_arg_type = self._resolve_clover_type(arg.clover_type)
      if isinstance(
          resolved_arg_type, types_mod.StructType
      ) and not domain.is_value_struct(resolved_arg_type):
        for (
            member_name,
            member_type,
        ) in resolved_arg_type.transitive_members().items():
          member_expr = getattr(arg.expr.members, member_name)
          self._append_bound_targets(
              targets, member_name, member_expr, member_type
          )
      else:
        input_name = str(arg.expr)
        legacy_name = f'arg{i}'
        target_names = (
            (input_name, legacy_name)
            if input_name != legacy_name
            else (input_name,)
        )
        for target_name in target_names:
          self._append_bound_targets(
              targets, target_name, arg.expr, arg.clover_type
          )
    return targets

  def lookup_bound_limit(
      self, key: str, bounds: Mapping[str, int]
  ) -> int | None:
    """Returns the tightest bound in `bounds` matching `key` or an alias target."""
    matched_limits: list[int] = []
    if key in bounds:
      matched_limits.append(bounds[key])
    targets = self.iter_verifier_input_targets()
    matching_identities = {
        (target.trace_expr.get_id(), target.kind)
        for target in targets
        if target.key == key
    }
    if matching_identities:
      for target in targets:
        if (
            target.key is not None
            and target.key in bounds
            and (target.trace_expr.get_id(), target.kind) in matching_identities
        ):
          matched_limits.append(bounds[target.key])
    return min(matched_limits) if matched_limits else None

  def _enclosing_module_name(self, op: ir.Operation) -> str | None:
    curr: ir.Operation | None = op
    while curr is not None:
      raw_curr = curr.operation if hasattr(curr, 'operation') else curr
      if raw_curr.name == 'func.func':
        if 'clover.module' in raw_curr.attributes:
          return cast(ir.StringAttr, raw_curr.attributes['clover.module']).value
        break
      curr = curr.parent
    return None

  def loop_location(self, op: ir.Operation) -> tuple[str, str]:
    """Returns `(display_location, source_key)` for a loop operation."""
    try:
      loc = file_line_col_loc(op.location)
      raw_filename = loc.filename
      line = loc.start_line
    except (ValueError, TypeError):
      raw_filename = ''
      line = 0

    module_name = self._enclosing_module_name(op)

    base = os.path.basename(raw_filename) if raw_filename else ''
    if not base or base in ('-', '<unknown>', '<string>'):
      stem = (
          module_name
          if module_name and module_name != 'clover'
          else default_loc_stem(self._target_op_name)
      )
      display_file = stem
    else:
      display_file = base
      if module_name and module_name != 'clover':
        stem = module_name
      else:
        stem = os.path.splitext(base)[0] or default_loc_stem(
            self._target_op_name
        )
    if line <= 0:
      ordinal = self._unknown_loc_loop_ordinals.setdefault(
          op, len(self._unknown_loc_loop_ordinals) + 1
      )
      return f'{display_file}:0#{ordinal}', f'{stem}:0#{ordinal}'
    return f'{display_file}:{line}', f'{stem}:{line}'

  def resolve(
      self,
      op: ir.Operation,
      lb_z3: z3.ExprRef,
      ub_z3: z3.ExprRef,
      trip_count: z3.ExprRef,
  ) -> tuple[RequiredBound, bool]:
    """Resolves `(RequiredBound, is_input_keyed)` for an `scf.for` operation."""
    call_site_key = (op, tuple(f.call_key for f in self.inline_frames))
    if call_site_key in self._resolved_loop_bounds:
      return self._resolved_loop_bounds[call_site_key]

    loc_display, loc_key = self.loop_location(op)
    if self.depends_on_enclosing_loop(
        op.operands[0], allow_enclosing_iv=True
    ) or self.depends_on_enclosing_loop(
        op.operands[1], allow_enclosing_iv=True
    ):
      sources: dict[str, BoundTarget] = {}
      untraceable = True
    else:
      targets = self.iter_verifier_input_targets()
      sources, untraceable = self.collect_loop_bound_sources(
          lb_z3, ub_z3, targets=targets
      )

    if not untraceable and len(sources) == 1:
      source = next(iter(sources.values()))
      assert source.key is not None
      if self.input_bound_implies_trip_count(source, trip_count):
        req_bound = RequiredBound(
            key=source.key,
            meaning=source.meaning,
            location=loc_display,
            example_flag=f"--z3_bound='{source.key}=4'",
        )
        result = (req_bound, True)
        self._record_bound(result, call_site_key)
        return result

    if sources:
      inputs_desc = ', '.join(
          f'`{s.name}` ({s.clover_type})' for s in sources.values()
      )
      meaning = (
          f'trip count of loop at {loc_display} (depends on {inputs_desc}; not'
          ' traceable to a single input)'
      )
    else:
      meaning = (
          f'trip count of loop at {loc_display} (not traceable to a single'
          ' input)'
      )
    req_bound = RequiredBound(
        key=loc_key,
        meaning=meaning,
        location=loc_display,
        example_flag=f"--z3_bound='{loc_key}=4'",
    )
    result = (req_bound, False)
    self._record_bound(result, call_site_key)
    return result


@dataclasses.dataclass(frozen=True)
class ParsedBoundKey:
  """A parsed and canonicalized evaluation-time bound key.

  Attributes:
    canonical: Canonical string representation of the key (e.g.
      `'len(input.shape)'`, `'max(input.shape)'`, `'axis'`, or `'pooling:42'`).
    kind: One of `'len'`, `'max'`, `'value'`, or `'location'`.
    path: Normalized `<path>` without leading `self.` for `'len'`, `'max'`, and
      `'value'` keys, or None for `'location'` keys.
  """

  canonical: str
  kind: str
  path: str | None = None


@dataclasses.dataclass(frozen=True)
class RequiredBound:
  """Describes an evaluation-time bound required by a runtime loop in Z3.

  Attributes:
    key: The canonical bound key to set in `bounds` or `--z3_bound` (e.g.
      `'len(input.shape)'`, `'len(block_size)'`, `'axis'`, or `'prelu:42'`).
    meaning: Human-readable description of what the bound controls, including
      the operand or attribute name and its declared Clover type from the
      verifier signature.
    location: Source location (`'<file>:<line>'`) of the runtime loop requiring
      this bound.
    example_flag: Shell-quoted example CLI flag (e.g.
      `"--z3_bound='len(input.shape)=4'"`).
  """

  key: str
  meaning: str
  location: str
  example_flag: str


def _bound_sequence_max(
    target: BoundTarget,
    limit: int,
    bounds: Mapping[str, int],
    alias_keys: Sequence[str] = (),
) -> z3.BoolRef:
  """Returns the Z3 constraint bounding elements of `target` (`max(<path>)`)."""
  seq = target.trace_expr
  # When the sequence's length is also bounded within the ground-clause
  # limit, emit finite per-element clauses instead of a `ForAll`.
  candidate_keys = (
      alias_keys
      if alias_keys
      else ((target.key,) if target.key is not None else ())
  )
  matched_lens = [bounds[k] for k in candidate_keys if k in bounds]
  bound_len = min(matched_lens) if matched_lens else None
  if bound_len is not None and bound_len <= _MAX_GROUND_ELEM_CLAUSES:
    return _conjunction([
        z3.Implies(i < z3.Length(seq), utils.seq_nth(seq, i) <= limit)
        for i in range(bound_len)
    ])
  idx = z3.FreshInt('max_idx')
  in_bounds = z3.And(0 <= idx, idx < z3.Length(seq))
  elem_constraints = [
      z3.ForAll([idx], z3.Implies(in_bounds, seq[idx] <= limit))
  ]
  if bound_len is not None:
    for i in range(min(bound_len, _MAX_GROUND_ELEM_CLAUSES)):
      elem_constraints.append(
          z3.Implies(i < z3.Length(seq), utils.seq_nth(seq, i) <= limit)
      )
  return _conjunction(elem_constraints)


def _bound_tensor_list_max(
    target: BoundTarget,
    limit: int,
    *,
    bounds: Mapping[str, int],
    get_or_create_sort_for_type: Callable[[types_mod.Type], Any] | None,
    get_seq_bound: Callable[[Any], int | None] | None,
) -> z3.BoolRef:
  """Returns the Z3 constraint for `max(<list>.shape) <= limit`."""
  assert isinstance(target.clover_type, types_mod.StructType)
  assert get_or_create_sort_for_type is not None
  seq = target.trace_expr
  list_bound = _resolve_tensor_list_bound(target, bounds, get_seq_bound)
  rank_bound = bounds.get(target.key) if target.key is not None else None
  if (
      list_bound is not None
      and list_bound <= _MAX_GROUND_ELEM_CLAUSES
      and rank_bound is not None
      and rank_bound <= _MAX_GROUND_ELEM_CLAUSES
  ):
    elem_constraints: list[z3.BoolRef] = []
    for k in range(list_bound):
      shape_guards, shape_seq = struct_element_member(
          utils.seq_nth(seq, k),
          target.clover_type,
          'shape',
          get_or_create_sort_for_type,
      )
      for j in range(rank_bound):
        cond = z3.And(
            z3.IntVal(k) < z3.Length(seq),
            *shape_guards,
            z3.IntVal(j) < z3.Length(shape_seq),
        )
        elem_constraints.append(
            z3.Implies(cond, utils.seq_nth(shape_seq, j) <= limit)
        )
    return _conjunction(elem_constraints)
  idx = z3.FreshInt('tensor_idx')
  dim_idx = z3.FreshInt('dim_idx')
  shape_guards, shape_seq = struct_element_member(
      seq[idx], target.clover_type, 'shape', get_or_create_sort_for_type
  )
  in_bounds = z3.And(
      0 <= idx,
      idx < z3.Length(seq),
      *shape_guards,
      0 <= dim_idx,
      dim_idx < z3.Length(shape_seq),
  )
  return z3.ForAll(
      [idx, dim_idx], z3.Implies(in_bounds, shape_seq[dim_idx] <= limit)
  )


def _bound_tensor_list_rank(
    target: BoundTarget,
    limit: int,
    *,
    bounds: Mapping[str, int],
    get_or_create_sort_for_type: Callable[[types_mod.Type], Any] | None,
    get_seq_bound: Callable[[Any], int | None] | None,
) -> z3.BoolRef:
  """Returns the Z3 constraint for `len(<list>.shape) <= limit`."""
  assert isinstance(target.clover_type, types_mod.StructType)
  assert get_or_create_sort_for_type is not None
  seq = target.trace_expr
  list_bound = _resolve_tensor_list_bound(target, bounds, get_seq_bound)
  if list_bound is not None and list_bound <= _MAX_GROUND_ELEM_CLAUSES:
    elem_constraints: list[z3.BoolRef] = []
    for k in range(list_bound):
      shape_guards, shape_seq = struct_element_member(
          utils.seq_nth(seq, k),
          target.clover_type,
          'shape',
          get_or_create_sort_for_type,
      )
      cond = z3.And(z3.IntVal(k) < z3.Length(seq), *shape_guards)
      elem_constraints.append(z3.Implies(cond, z3.Length(shape_seq) <= limit))
    return _conjunction(elem_constraints)
  idx = z3.FreshInt('rank_idx')
  shape_guards, shape_seq = struct_element_member(
      seq[idx], target.clover_type, 'shape', get_or_create_sort_for_type
  )
  in_bounds = z3.And(0 <= idx, idx < z3.Length(seq), *shape_guards)
  return z3.ForAll([idx], z3.Implies(in_bounds, z3.Length(shape_seq) <= limit))


def _conjunction(clauses: Sequence[z3.BoolRef]) -> z3.BoolRef:
  """Returns the conjunction of `clauses`, or `BoolVal(True)` if empty."""
  if not clauses:
    return z3.BoolVal(True)
  if len(clauses) == 1:
    return clauses[0]
  return z3.And(*clauses)


def _normalize_bound_path_ast(
    node: ast.AST, raw_key: str
) -> ast.Name | ast.Attribute:
  """Validates a `<path>` AST node and drops an optional leading `self.`."""
  if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
    if node.id == 'self':
      raise ValueError(
          f'Invalid bound key {raw_key!r}; {_BOUND_KEY_GRAMMAR_MSG}'
      )
    return node
  if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
    if (
        isinstance(node.value, ast.Name)
        and isinstance(node.value.ctx, ast.Load)
        and node.value.id == 'self'
    ):
      if node.attr == 'self':
        raise ValueError(
            f'Invalid bound key {raw_key!r}; {_BOUND_KEY_GRAMMAR_MSG}'
        )
      return ast.Name(id=node.attr, ctx=ast.Load())
    inner = _normalize_bound_path_ast(node.value, raw_key)
    return ast.Attribute(value=inner, attr=node.attr, ctx=ast.Load())
  raise ValueError(f'Invalid bound key {raw_key!r}; {_BOUND_KEY_GRAMMAR_MSG}')


def _resolve_tensor_list_bound(
    target: BoundTarget,
    bounds: Mapping[str, int],
    get_seq_bound: Callable[[Any], int | None] | None,
) -> int | None:
  """Returns the outer list length bound for a `'tensor_list_rank'` target."""
  list_key = (
      f'len({target.path.removesuffix(".shape")})' if target.path else None
  )
  list_bound = bounds.get(list_key) if list_key is not None else None
  if list_bound is None and get_seq_bound is not None:
    list_bound = get_seq_bound(target.trace_expr)
  return list_bound


def _validate_bound_keys(
    bounds: Mapping[str, int],
    parsed_bounds: Mapping[str, ParsedBoundKey],
    valid_keys_set: set[str],
    by_path: Mapping[str, BoundTarget],
) -> None:
  """Validates that every key in `bounds` matches a valid target key."""
  valid_keys = ', '.join(sorted(valid_keys_set)) or '<none>'
  unmatched_keys = sorted(set(bounds) - valid_keys_set)
  for key in unmatched_keys:
    parsed = parsed_bounds[key]
    if parsed.path is not None and parsed.path in by_path:
      target = by_path[parsed.path]
      if parsed.kind in ('len', 'max') and target.kind == 'int':
        raise ValueError(
            f'Type mismatch for bound key {key!r}: {parsed.kind}(<path>)'
            f' requires a list or tensor shape, but {parsed.path!r} is an'
            f' integer ({target.clover_type}); use {target.key!r} instead;'
            f' valid keys: {valid_keys}'
        )
      if parsed.kind == 'max' and target.kind == 'sequence':
        raise ValueError(
            f'Type mismatch for bound key {key!r}: max(<path>) requires a'
            f' list of integers or tensor shape, but {parsed.path!r} has'
            f' type {target.clover_type}; use {target.key!r} instead;'
            f' valid keys: {valid_keys}'
        )
      suggestion = (
          f'{target.key!r} or {target.max_key!r}'
          if target.max_key is not None
          else f'{target.key!r}'
      )
      raise ValueError(
          f'Type mismatch for bound key {key!r}: bare <path> requires an'
          f' integer, but {parsed.path!r} is a list; use {suggestion}'
          f' instead; valid keys: {valid_keys}'
      )
  if unmatched_keys:
    unknown_str = ', '.join(repr(k) for k in unmatched_keys)
    raise ValueError(
        f'Unknown bound key(s): {unknown_str}; valid keys: {valid_keys}'
    )


def apply_input_bounds(
    *,
    all_targets: Sequence[BoundTarget],
    bounds: Mapping[str, int],
    get_or_create_sort_for_type: Callable[[types_mod.Type], Any] | None = None,
    get_seq_bound: Callable[[Any], int | None] | None = None,
    parsed_bounds: Mapping[str, ParsedBoundKey],
    required_bounds: Sequence[RequiredBound],
    solver: z3.Solver,
) -> None:
  """Validates `bounds` and constrains bounded input expressions in `solver`.

  Args:
    all_targets: `BoundTarget` descriptors for all verifier inputs and members.
    bounds: Canonical bound key to non-negative integer limit mapping.
    get_or_create_sort_for_type: Optional callback returning the Z3 sort for a
      Clover `Type`, used when bounding element ranks of `list<tensor>`,
      `list<shaped>`, `list<runtime_type>`, and
      `!clover.list<!clover.value<...>>` inputs.
    get_seq_bound: Optional callback returning the recorded sequence length
      bound for a Z3 sequence expression.
    parsed_bounds: Canonical bound key to `ParsedBoundKey` mapping.
    required_bounds: Required loop bounds collected during IR translation.
    solver: The Z3 solver to add input bound constraints to.

  Raises:
    ValueError: If `bounds` contains a type-mismatched key (e.g. `len(axis)` or
      `max(axis)` on an integer, `max(...)` on a non-integer list, or bare
      `input.shape` on a list) or an unknown key.
  """
  len_or_val_targets = {
      target.key: target
      for target in all_targets
      if target.key is not None and target.bounded_expr is not None
  }
  tensor_list_rank_targets = {
      target.key: target
      for target in all_targets
      if target.key is not None and target.kind == 'tensor_list_rank'
  }
  max_targets = {
      target.max_key: target
      for target in all_targets
      if target.max_key is not None
  }
  by_path = {
      target.path: target
      for target in all_targets
      if target.path is not None and target.key is not None
  }
  valid_keys_set = (
      set(len_or_val_targets)
      | set(tensor_list_rank_targets)
      | set(max_targets)
      | {b.key for b in required_bounds}
  )
  _validate_bound_keys(bounds, parsed_bounds, valid_keys_set, by_path)

  for key, limit in bounds.items():
    if key in len_or_val_targets:
      target = len_or_val_targets[key]
      assert target.bounded_expr is not None
      bound_constraint = target.bounded_expr <= limit
    elif key in tensor_list_rank_targets:
      target = tensor_list_rank_targets[key]
      bound_constraint = _bound_tensor_list_rank(
          target,
          limit,
          bounds=bounds,
          get_or_create_sort_for_type=get_or_create_sort_for_type,
          get_seq_bound=get_seq_bound,
      )
    elif key in max_targets:
      target = max_targets[key]
      if target.kind == 'tensor_list_rank':
        bound_constraint = _bound_tensor_list_max(
            target,
            limit,
            bounds=bounds,
            get_or_create_sort_for_type=get_or_create_sort_for_type,
            get_seq_bound=get_seq_bound,
        )
      else:
        alias_keys = [
            t.key
            for t in all_targets
            if t.key is not None
            and t.kind == target.kind
            and t.trace_expr.get_id() == target.trace_expr.get_id()
        ]
        bound_constraint = _bound_sequence_max(
            target, limit, bounds, alias_keys=alias_keys
        )
    else:
      continue
    if target.guards:
      solver.add(z3.Implies(_conjunction(target.guards), bound_constraint))
    else:
      solver.add(bound_constraint)


def canonicalize_bound_key(raw_key: str) -> str:
  """Validates `raw_key` and returns its canonical bound-key string."""
  return parse_bound_key(raw_key).canonical


def default_loc_stem(target_op_name: str | None) -> str:
  """Returns a fallback filename stem for source-location bound keys."""
  if target_op_name:
    short = target_op_name.split('.')[-1]
    if short.endswith('Op') and len(short) > 2:
      short = short[:-2]
    return short.lower()
  return 'loop'


def _resolve_shaped_struct(
    c_type: types_mod.Type,
    name_to_clover_type: Mapping[str, types_mod.Type],
    runtime_supertype_targets: frozenset[str] = frozenset(),
) -> types_mod.StructType | None:
  """Resolves a shaped struct or `RuntimeType` target with a `shape` member."""
  if isinstance(c_type, types_mod.RuntimeType):
    shaped_structs = [
        t
        for t in name_to_clover_type.values()
        if isinstance(t, types_mod.StructType)
        and types_mod.is_shaped_struct(t)
        and t.has_member('shape')
    ]
    if not shaped_structs:
      return None
    active = [
        s for s in shaped_structs if s.mnemonic() in runtime_supertype_targets
    ]
    if active:
      # Prefer the highest active supertype so rank/max bound guards cover all
      # concrete subtypes beneath it.
      roots = [
          s
          for s in active
          if not any(other != s and s.is_subtype_of(other) for other in active)
      ]
      return sorted(roots or active, key=lambda s: s.mnemonic())[0]
    # Without an active supertype target, prefer a concrete leaf shaped struct
    # (one with no declared subtypes in the module).
    leaves = [
        s
        for s in shaped_structs
        if not any(
            other != s and other.is_subtype_of(s) for other in shaped_structs
        )
    ]
    return sorted(leaves or shaped_structs, key=lambda s: s.mnemonic())[0]
  if (
      isinstance(c_type, types_mod.StructType)
      and types_mod.is_shaped_struct(c_type)
      and c_type.has_member('shape')
  ):
    return c_type
  return None


def extract_bound_target(
    name: str,
    expr: Any,
    clover_type: types_mod.Type,
    *,
    get_or_create_sort_for_type: Callable[[types_mod.Type], Any],
    name_to_clover_type: Mapping[str, types_mod.Type],
    resolve_clover_type: Callable[[types_mod.Type], types_mod.Type],
    runtime_supertype_targets: frozenset[str] = frozenset(),
) -> BoundTarget:
  """Builds a `BoundTarget` descriptor for a verifier input or member.

  Args:
    name: The member or parameter name on the verifier signature.
    expr: The Z3 expression for the member or parameter.
    clover_type: The declared Clover type of `expr`.
    get_or_create_sort_for_type: Returns the Z3 sort for a Clover `Type`.
    name_to_clover_type: Registered nominal Clover types by name.
    resolve_clover_type: Dereferences `TypeRef` to its registered `Type`.
    runtime_supertype_targets: Supertype struct names actively targeted as
      runtime values in the module.

  Returns:
    A `BoundTarget` with a non-None `key` and `bounded_expr` if `clover_type` is
    a shaped/tensor type, runtime value (when `shaped` or `tensor` is declared),
    sequence attribute, or integer attribute; otherwise a `BoundTarget` with
    `key=None` and `bounded_expr=None`.
  """
  guards: list[z3.BoolRef] = []
  inner_expr = expr
  inner_type = clover_type
  if isinstance(clover_type, types_mod.OptionalType):
    opt_sort = get_or_create_sort_for_type(clover_type)
    guards.append(opt_sort.is_some(expr))
    inner_expr = opt_sort.val(expr)
    inner_type = clover_type.inner_type

  resolved_inner = resolve_clover_type(inner_type)
  if isinstance(resolved_inner, types_mod.ValueType):
    val_sort = get_or_create_sort_for_type(resolved_inner)
    if utils.is_wrapped_value_sort(val_sort):
      inner_expr = utils.unwrap_value_expr(inner_expr)
      resolved_inner = resolve_clover_type(resolved_inner.inner_type)
  shaped_struct = _resolve_shaped_struct(
      resolved_inner, name_to_clover_type, runtime_supertype_targets
  )
  if shaped_struct is not None:
    shape_guards, shape_seq = struct_element_member(
        inner_expr, shaped_struct, 'shape', get_or_create_sort_for_type
    )
    guards.extend(shape_guards)
    path = f'{name}.shape'
    return BoundTarget(
        name=name,
        expr=expr,
        trace_expr=shape_seq,
        clover_type=clover_type,
        kind='rank',
        path=path,
        key=f'len({path})',
        meaning=f'rank of `{name}` ({clover_type})',
        bounded_expr=z3.Length(shape_seq),
        guards=tuple(guards),
        max_key=f'max({path})',
    )

  if isinstance(resolved_inner, types_mod.ListType):
    elem_type = resolve_clover_type(resolved_inner.element_type)
    max_key = (
        f'max({name})' if isinstance(elem_type, types_mod.IntegerType) else None
    )
    return BoundTarget(
        name=name,
        expr=expr,
        trace_expr=inner_expr,
        clover_type=clover_type,
        kind='sequence',
        path=name,
        key=f'len({name})',
        meaning=f'length of `{name}` ({clover_type})',
        bounded_expr=z3.Length(inner_expr),
        guards=tuple(guards),
        max_key=max_key,
    )

  if isinstance(resolved_inner, types_mod.IntegerType):
    return BoundTarget(
        name=name,
        expr=expr,
        trace_expr=inner_expr,
        clover_type=clover_type,
        kind='int',
        path=name,
        key=name,
        meaning=f'value of `{name}` ({clover_type})',
        bounded_expr=inner_expr,
        guards=tuple(guards),
    )

  return BoundTarget(
      name=name,
      expr=expr,
      trace_expr=inner_expr,
      clover_type=clover_type,
      kind='other',
      path=None,
      key=None,
      meaning=f'`{name}` ({clover_type})',
      bounded_expr=None,
      guards=tuple(guards),
  )


def extract_tensor_list_rank_target(
    name: str,
    expr: Any,
    clover_type: types_mod.Type,
    *,
    get_or_create_sort_for_type: Callable[[types_mod.Type], Any],
    name_to_clover_type: Mapping[str, types_mod.Type],
    resolve_clover_type: Callable[[types_mod.Type], types_mod.Type],
    runtime_supertype_targets: frozenset[str] = frozenset(),
) -> BoundTarget | None:
  """Builds a rank `BoundTarget` for elements of a shaped/runtime list input."""
  guards: list[z3.BoolRef] = []
  inner_expr = expr
  inner_type = clover_type
  if isinstance(clover_type, types_mod.OptionalType):
    opt_sort = get_or_create_sort_for_type(clover_type)
    guards.append(opt_sort.is_some(expr))
    inner_expr = opt_sort.val(expr)
    inner_type = clover_type.inner_type
  resolved_inner = resolve_clover_type(inner_type)
  if not isinstance(resolved_inner, types_mod.ListType):
    return None
  elem_type = resolve_clover_type(resolved_inner.element_type)
  if isinstance(elem_type, types_mod.ValueType):
    val_sort = get_or_create_sort_for_type(elem_type)
    if not utils.is_wrapped_value_sort(val_sort):
      return None
    elem_type = resolve_clover_type(elem_type.inner_type)
  shaped_struct = _resolve_shaped_struct(
      elem_type, name_to_clover_type, runtime_supertype_targets
  )
  if shaped_struct is None:
    return None
  path = f'{name}.shape'
  return BoundTarget(
      name=path,
      expr=expr,
      trace_expr=inner_expr,
      clover_type=shaped_struct,
      kind='tensor_list_rank',
      path=path,
      key=f'len({path})',
      meaning=f'rank of elements in `{name}` ({clover_type})',
      bounded_expr=None,
      guards=tuple(guards),
      max_key=f'max({path})',
  )


def file_line_col_loc(loc: ir.Location) -> ir.FileLineColLoc:
  """Returns `loc` as a `FileLineColLoc`, unwrapping any `NameLoc`s.

  `cloverc` wraps statement locations in `NameLoc`s carrying source snippets
  (`loc("<snippet>"("<file>":<line>:<col>))`).

  Args:
    loc: The location to convert.

  Returns:
    The underlying `FileLineColLoc`.

  Raises:
    ValueError: If `loc` is not a (possibly named) `FileLineColLoc`.
  """
  while isinstance(loc, ir.NameLoc):
    loc = loc.child_loc
  return ir.FileLineColLoc(loc)


def format_required_bounds_report(
    required_bounds: Sequence[RequiredBound],
    *,
    missing_only: bool = False,
    op_name: str | None = None,
) -> str:
  """Formats a human-readable report of required or missing Z3 loop bounds.

  Args:
    required_bounds: The sequence of `RequiredBound` entries to format.
    missing_only: If True, formats the header as an error message for missing
      bounds; otherwise formats it as an informational query report.
    op_name: Optional target operation name for the report header.

  Returns:
    The formatted multi-line report string.
  """
  target_label = f' for {op_name}' if op_name else ''
  if not required_bounds:
    return f'No required Z3 loop bounds{target_label}.'

  if missing_only:
    header = (
        f'Missing required Z3 loop bound(s){target_label} (pass via `bounds` or'
        ' `--z3_bound`):'
    )
  else:
    header = f'Required Z3 loop bound(s){target_label}:'

  lines = [header]
  for bound in required_bounds:
    lines.append(f'  - key: {bound.key}')
    lines.append(f'    meaning: {bound.meaning}')
    lines.append(f'    location: {bound.location}')
    lines.append(
        f'    example: {bound.example_flag} (or bounds={{"{bound.key}": 4}})'
    )
  return '\n'.join(lines)


def parse_bound_flags(entries: Sequence[str]) -> dict[str, int]:
  """Parses `--z3_bound=<key>=<int>` flag entries into a bounds mapping.

  Args:
    entries: Repeatable `<key>=<non-negative int>` flag strings.

  Returns:
    A dictionary mapping each canonical bound key to its integer upper bound.

  Raises:
    ValueError: If any entry is malformed, has an invalid bound key, does not
      parse as a non-negative integer, or repeats a canonical key.
  """
  bounds: dict[str, int] = {}
  for entry in entries:
    raw_key, sep, raw_val = entry.rpartition('=')
    raw_key = raw_key.strip()
    raw_val = raw_val.strip()
    if not sep or not raw_key or not raw_val:
      raise ValueError(
          f'Invalid --z3_bound entry {entry!r}; expected <key>=<int>'
      )
    parsed = parse_bound_key(raw_key)
    try:
      limit = int(raw_val)
    except ValueError as e:
      raise ValueError(
          f'Invalid --z3_bound entry {entry!r}; expected <key>=<int>'
      ) from e
    if limit < 0:
      raise ValueError(
          f'Bound for {parsed.canonical!r} must be a non-negative integer, got'
          f' {limit!r}'
      )
    if parsed.canonical in bounds:
      raise ValueError(
          f'Duplicate --z3_bound key {raw_key!r} (canonical:'
          f' {parsed.canonical!r})'
      )
    bounds[parsed.canonical] = limit
  return bounds


def parse_bound_key(raw_key: str) -> ParsedBoundKey:
  """Parses and allowlists a bound key without calling `eval` or `exec`.

  Accepted forms:
  * `<stem>:<line>` or `<stem>:0#<n>` (location key, matched before AST parse).
  * `len(<path>)` where `<path>` is `[self.]<name>(.<member>)*`.
  * `max(<path>)` where `<path>` is `[self.]<name>(.<member>)*`.
  * `<path>` where `<path>` is `[self.]<name>(.<member>)*`.

  Args:
    raw_key: The user-supplied bound key string.

  Returns:
    A `ParsedBoundKey` containing the canonical key string, kind, and path.

  Raises:
    ValueError: If `raw_key` exceeds 256 characters or does not match the
      allowed grammar.
  """
  if not isinstance(raw_key, str) or len(raw_key) > _BOUND_KEY_MAX_LEN:
    raise ValueError(
        f'Invalid bound key {raw_key!r}: key length must be at most'
        f' {_BOUND_KEY_MAX_LEN} characters; {_BOUND_KEY_GRAMMAR_MSG}'
    )
  stripped = raw_key.strip()
  if not stripped:
    raise ValueError(f'Invalid bound key {raw_key!r}; {_BOUND_KEY_GRAMMAR_MSG}')
  if _LOCATION_KEY_RE.match(stripped):
    return ParsedBoundKey(canonical=stripped, kind='location', path=None)
  if '#' in stripped or '\n' in stripped or '\r' in stripped:
    raise ValueError(f'Invalid bound key {raw_key!r}; {_BOUND_KEY_GRAMMAR_MSG}')
  try:
    tree = ast.parse(stripped, mode='eval')
  except (SyntaxError, ValueError) as e:
    raise ValueError(
        f'Invalid bound key {raw_key!r}; {_BOUND_KEY_GRAMMAR_MSG}'
    ) from e
  if not isinstance(tree, ast.Expression):
    raise ValueError(f'Invalid bound key {raw_key!r}; {_BOUND_KEY_GRAMMAR_MSG}')
  body = tree.body
  if isinstance(body, ast.Call):
    if (
        not isinstance(body.func, ast.Name)
        or not isinstance(body.func.ctx, ast.Load)
        or body.func.id not in ('len', 'max')
        or len(body.args) != 1
        or body.keywords
    ):
      raise ValueError(
          f'Invalid bound key {raw_key!r}; {_BOUND_KEY_GRAMMAR_MSG}'
      )
    norm_path = _normalize_bound_path_ast(body.args[0], raw_key)
    body.args[0] = norm_path
    path_str = ast.unparse(norm_path)
    return ParsedBoundKey(
        canonical=ast.unparse(tree), kind=body.func.id, path=path_str
    )
  if isinstance(body, (ast.Name, ast.Attribute)):
    norm_path = _normalize_bound_path_ast(body, raw_key)
    tree.body = norm_path
    canonical = ast.unparse(tree)
    return ParsedBoundKey(canonical=canonical, kind='value', path=canonical)
  raise ValueError(f'Invalid bound key {raw_key!r}; {_BOUND_KEY_GRAMMAR_MSG}')


def record_tensor_list_rank_bounds(
    *,
    all_targets: Sequence[BoundTarget],
    bounds: Mapping[str, int],
    get_or_create_sort_for_type: Callable[[types_mod.Type], Any],
    get_seq_bound: Callable[[Any], int | None],
    record_seq_bound: Callable[[Any, int], None],
) -> None:
  """Records shape bounds for shaped/runtime list and `list<value<...>>`."""
  for target in all_targets:
    if target.kind == 'tensor_list_rank' and target.key in bounds:
      assert isinstance(target.clover_type, types_mod.StructType)
      rank_limit = bounds[target.key]
      list_bound = _resolve_tensor_list_bound(target, bounds, get_seq_bound)
      if list_bound is not None and list_bound <= _MAX_GROUND_ELEM_CLAUSES:
        for k in range(list_bound):
          _, shape_seq = struct_element_member(
              utils.seq_nth(target.trace_expr, k),
              target.clover_type,
              'shape',
              get_or_create_sort_for_type,
          )
          record_seq_bound(shape_seq, rank_limit)


def struct_element_member(
    elem: Any,
    struct_type: types_mod.StructType,
    member_name: str,
    get_or_create_sort_for_type: Callable[[types_mod.Type], Any],
) -> tuple[tuple[z3.BoolRef, ...], Any]:
  """Returns `(guards, member_val)` for `member_name` on a struct or runtime elem."""
  guards: list[z3.BoolRef] = []
  elem = utils.unwrap_value_expr(elem)
  struct_sort = get_or_create_sort_for_type(struct_type)
  if elem.sort() != struct_sort and hasattr(struct_sort, 'unwrap_fn'):
    guards.append(struct_sort.is_fn(elem))
    elem = struct_sort.unwrap_fn(elem)
  member_expr = getattr(elem.members, member_name)
  member_type = struct_type.get_member(member_name)
  assert member_type is not None
  if isinstance(member_type, types_mod.OptionalType):
    opt_sort = get_or_create_sort_for_type(member_type)
    guards.append(opt_sort.is_some(member_expr))
    return tuple(guards), opt_sort.val(member_expr)
  return tuple(guards), member_expr
