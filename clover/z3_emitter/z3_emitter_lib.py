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

"""Z3 input generator for Clover IR.

Remember: "sort" is Z3's term for what we usually call "type". If we ever
need to put things in an ascending or descending order, then we'll need to
figure out an alternative term for that :P

Exports `Z3InputGenerator` which translates Clover IR to Z3 constraints and
iteratively solves them to produce fuzzer samples, tracking synthesized
constant-operand variable provenance via `constant_operand_sources`
(`ConstantOperandSource`, `ConstantOperandKind`), and optionally recording
verifier assertions and preconditions for negative sampling
(`assert_verifier=False`). Also exports `analyze_verifier_inputs` and
`list_required_bounds` to query required loop bounds and synthesized
constant-operand provenance in a single IR walk without asserting solver
constraints.
"""
# TODO: Split this module (~2k LoC) into focused helpers.

from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import functools
import os
import types
from typing import Any, Union, cast

from absl import logging
from clover import clover_attrs
from clover import emitter_common
from clover import symbols
from clover import types as types_mod
from clover import utils as clover_utils
from clover.z3_emitter import assertions
from clover.z3_emitter import bounds as z3_bounds
from clover.z3_emitter import builtins
from clover.z3_emitter import domain
from clover.z3_emitter import proxies
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils
from mlir import ir
from mlir.dialects import func
import z3

ConstantOperandKind = z3_types.ConstantOperandKind
ConstantOperandSource = z3_types.ConstantOperandSource
_MAX_CONSTANT_INTS_STATIC_RANK = 6


def analyze_verifier_inputs(module: ir.Module, op_name: str | None) -> tuple[
    list[z3_bounds.RequiredBound],
    Mapping[str, z3_types.ConstantOperandSource],
]:
  """Returns `(required_bounds, constant_operand_sources)` in a single IR walk.

  Args:
    module: The Clover IR module to inspect.
    op_name: The target operation name, or None for top-level module operations.

  Returns:
    A `(required_bounds, constant_operand_sources)` tuple containing the list of
    `RequiredBound` entries in deterministic first-seen order and a read-only
    mapping from each synthesized `constant_int_N` / `constant_ints_N` variable
    name to its `ConstantOperandSource` in deterministic creation order.
  """
  generator = Z3InputGenerator._for_bounds_query(module, op_name)  # pylint: disable=protected-access
  return list(generator.required_bounds), generator.constant_operand_sources


def list_verifier_ops(module: ir.Module) -> list[tuple[str, str | None]]:
  """Returns sorted `(clover_base_op, mlir_op_name)` pairs defined in `module`.

  `mlir_op_name` comes from the matching `clover.declare_struct`'s
  `mlir_op_name` attribute when present, falling back to converting
  `<dialect>.<Name>Op` to `<dialect>.<name>` (or `None` if not derivable).

  Args:
    module: Compiled Clover MLIR module.

  Returns:
    Sorted list of `(clover_base_op, mlir_op_name)` tuples.
  """
  mlir_names_by_struct: dict[str, str] = {}
  for op in module.body.operations:
    if op.operation.name == 'clover.declare_struct':
      sym_name = ir.StringAttr(op.attributes['sym_name']).value
      if 'mlir_op_name' in op.attributes:
        mlir_names_by_struct[sym_name] = ir.StringAttr(
            op.attributes['mlir_op_name']
        ).value

  seen: dict[str, str | None] = {}
  for op in module.body.operations:
    if isinstance(op, func.FuncOp) and symbols.is_verifier_func(op):
      base_op = ir.StringAttr(op.attributes['clover_base_op']).value
      mlir_name = mlir_names_by_struct.get(base_op)
      if mlir_name is None and '.' in base_op:
        dialect, cls = base_op.split('.', 1)
        stem = cls[:-2] if cls.endswith('Op') and len(cls) > 2 else cls
        mlir_name = f'{dialect}.{clover_utils.camel_to_snake(stem)}'
      seen[base_op] = mlir_name
  return sorted(seen.items())


def resolve_verifier_op_name(
    module: ir.Module,
    op_name: str,
    *,
    allow_schema_only: bool = False,
) -> str:
  """Resolves a Clover struct name, MLIR mnemonic, or short op name.

  Accepts `<dialect>.<Op>Op`, `<dialect>.<mnemonic>` (e.g. `tensor.concat`),
  or an unambiguous `<Op>Op` suffix. Raises `ValueError` listing all available
  operations when no verifier in `module` matches `op_name`.

  Args:
    module: Compiled Clover MLIR module.
    op_name: User-supplied operation identifier.
    allow_schema_only: When True, also accepts a declared
      `clover.declare_struct` name that has no `func.func` verifier (used for
      bounds queries on schema-only IR modules).

  Returns:
    Canonical `clover_base_op` string for the matching verifier function (or
    declared struct when `allow_schema_only=True`).

  Raises:
    ValueError: If `op_name` does not match any verifier op in `module`, or
      matches multiple ops via an ambiguous short name.
  """
  ops = list_verifier_ops(module)
  for base_op, _ in ops:
    if op_name == base_op:
      return base_op
  mnemonic_matches = [
      base_op for base_op, mlir_name in ops if mlir_name == op_name
  ]
  if len(mnemonic_matches) == 1:
    return mnemonic_matches[0]
  if len(mnemonic_matches) > 1:
    raise ValueError(
        f'Ambiguous op name {op_name!r}; matches:'
        f' {", ".join(mnemonic_matches)}'
    )
  short_matches = [
      base_op
      for base_op, _ in ops
      if '.' in base_op and base_op.split('.', 1)[1] == op_name
  ]
  if len(short_matches) == 1:
    return short_matches[0]
  if len(short_matches) > 1:
    raise ValueError(
        f'Ambiguous op name {op_name!r}; matches: {", ".join(short_matches)}'
    )
  if allow_schema_only:
    for op in module.body.operations:
      if (
          op.operation.name == 'clover.declare_struct'
          and ir.StringAttr(op.attributes['sym_name']).value == op_name
      ):
        return op_name
  available = ', '.join(
      f'{base_op} ({mlir_name})' if mlir_name else base_op
      for base_op, mlir_name in ops
  )
  raise ValueError(
      f'Unknown op {op_name!r}; available ops: {available or "(none)"}'
  )


def list_required_bounds(
    module: ir.Module, op_name: str | None
) -> list[z3_bounds.RequiredBound]:
  """Returns all evaluation-time bounds required by runtime loops in `op_name`.

  Args:
    module: The Clover IR module to inspect.
    op_name: The target operation name, or None for top-level module operations.

  Returns:
    The list of `RequiredBound` entries in deterministic first-seen order.
  """
  return analyze_verifier_inputs(module, op_name)[0]


class Z3InputGenerator:
  """Generates fuzzer samples for a given operation from Clover IR using Z3.

  It's constructed with a Clover IR module and the name of an operation for
  which to generate samples. The generator then walks the IR, translating
  operations to Z3 constraints. The solver is then used to find a satisfying
  assignment to the inputs, which is then deconstructed to produce a
  human-readable sample.

  Provenance of synthesized `constant_int_N` and `constant_ints_N` inputs is
  tracked and exposed via `constant_operand_sources`.

  Supports `assert_verifier=False` mode where `clover.assert_` conditions and
  preceding `clover.get_element` bounds are recorded in `verifier_assertions`
  and `assertion_preconditions` rather than asserted on the base solver.

  This class is an iterator. Each call to `next()` will yield the next
  fuzzer sample, or raise `StopIteration` if no more samples can be generated.
  """

  def __init__(
      self,
      module: ir.Module,
      op_name: str | None,
      bounds: Mapping[str, int] | None = None,
      *,
      assert_verifier: bool = True,
      default_bound: int | None = None,
      enable_runtime_supertypes: bool = True,
      track_assertions: bool = False,
      skip_assert_sites: set[tuple[str, int]] | None = None,
  ):
    """Initializes the Z3 input generator.

    Args:
      module: The Clover IR module to generate samples for.
      op_name: The name of the target operation to generate samples for, or None
        if we're doing something generic or testing.
      bounds: Optional explicit evaluation-time upper bounds on tensor ranks,
        sequence lengths, sequence element values, integer attributes,
        synthesized input variables (e.g. `constant_int_0`,
        `len(constant_ints_0)`, `max(constant_ints_0)`, or legacy `arg{i}`
        aliases), and untraceable loop trip counts (e.g. `{'len(input.shape)':
        6, 'len(block_size)': 2, 'axis': 3}`).
      assert_verifier: Whether to assert translated `clover.assert_` and
        `clover.get_element` preconditions directly on `self.solver`. When
        `False`, structural and domain constraints are still asserted on
        `self.solver`, while individual guarded verifier assertions and their
        incremental preceding element-access bounds are recorded in
        `self.verifier_assertions` and `self.assertion_preconditions` for
        negative (invalid) sample synthesis. Note: each slice `k` in
        `assertion_preconditions` records bounds between assertion `k - 1` and
        `k`, so a query targeting assertion `k` must conjoin
        `assertion_preconditions[0..k]`.
      default_bound: Optional Python API convenience (for tests and callers that
        want a uniform fallback bound) applied to any required loop bound not
        explicitly present in `bounds`, avoiding a separate
        `list_required_bounds` pass.
      enable_runtime_supertypes: Whether `RuntimeType` schemas may activate
        direct non-subtype supertype variants (such as non-tensor `shaped`,
        rendered as `memref<...>` by `mlir_bridge`) when targeted by the
        verifier. Set `False` for tensor-only callers (such as graph fuzzers
        for dialects that do not admit `memref<...>`) while still letting
        `isinstance(..., shaped)` match `tensor` values.
      track_assertions: Whether to track each `clover.assert_` site as an
        `AssertionSite` with a boolean switch variable, for mutation testing and
        divergence classification.
      skip_assert_sites: Optional set of `(op_name, site_idx)` tuples indicating
        assertion sites to skip during constraint emission.

    Raises:
      ValueError: If `bounds` contains an invalid, duplicate, type-mismatched,
        or unknown key, a negative bound, or omits a bound required by a
        runtime loop (when `default_bound` is `None`).
    """
    self._init_generator(
        module,
        op_name,
        assert_verifier=assert_verifier,
        bounds=bounds,
        default_bound=default_bound,
        enable_runtime_supertypes=enable_runtime_supertypes,
        collect_bounds_only=False,
        track_assertions=track_assertions,
        skip_assert_sites=skip_assert_sites,
    )

  @classmethod
  def _for_bounds_query(
      cls, module: ir.Module, op_name: str | None
  ) -> 'Z3InputGenerator':
    """Constructs a generator collecting loop bounds and constant sources."""
    instance = cls.__new__(cls)
    instance._init_generator(
        module,
        op_name,
        assert_verifier=True,
        bounds=None,
        default_bound=None,
        collect_bounds_only=True,
    )
    return instance

  def _init_generator(
      self,
      module: ir.Module,
      op_name: str | None,
      *,
      assert_verifier: bool = True,
      bounds: Mapping[str, int] | None,
      default_bound: int | None,
      enable_runtime_supertypes: bool = True,
      collect_bounds_only: bool,
      track_assertions: bool = False,
      skip_assert_sites: set[tuple[str, int]] | None = None,
  ) -> None:
    """Internal initializer shared by `__init__` and `_for_bounds_query`."""
    if not isinstance(assert_verifier, bool):
      raise ValueError(
          f'assert_verifier must be a bool, got {assert_verifier!r}'
      )
    if not isinstance(enable_runtime_supertypes, bool):
      raise ValueError(
          'enable_runtime_supertypes must be a bool, got'
          f' {enable_runtime_supertypes!r}'
      )
    if default_bound is not None and (
        isinstance(default_bound, bool)
        or not isinstance(default_bound, int)
        or default_bound < 0
    ):
      raise ValueError(
          f'default_bound must be a non-negative integer, got {default_bound!r}'
      )
    self._default_bound = default_bound
    self.bounds: dict[str, int] = {}
    self._parsed_bounds: dict[str, z3_bounds.ParsedBoundKey] = {}
    if bounds is not None:
      for raw_key, limit in bounds.items():
        parsed = z3_bounds.parse_bound_key(raw_key)
        if parsed.canonical in self.bounds:
          raise ValueError(
              f'Duplicate bound key {raw_key!r} (canonical:'
              f' {parsed.canonical!r})'
          )
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
          raise ValueError(
              f'Bound for {parsed.canonical!r} must be a non-negative integer,'
              f' got {limit!r}'
          )
        self.bounds[parsed.canonical] = limit
        self._parsed_bounds[parsed.canonical] = parsed

    self.solver = z3.Solver()
    # Disable Z3 4.16's nlsat ratchet on this solver (see `utils.set_rlimit`);
    # callers still configure per-check rlimits via `utils.set_rlimit`.
    self.solver.set('smt.arith.nl.nra', False)
    self._assert_verifier: bool = assert_verifier
    self._assertion_preconditions: list[tuple[z3.BoolRef, ...]] = []
    self._pending_elem_bounds: list[z3.BoolRef] = []
    if not assert_verifier:
      self._verifier_assertion_hints: list[str] = []
    self._verifier_assertions: list[z3.BoolRef] = []
    if op_name is not None:
      op_name = resolve_verifier_op_name(
          module, op_name, allow_schema_only=collect_bounds_only
      )
    self._module = module
    self._target_op_name = op_name
    self.skip_assert_sites: set[tuple[str, int]] = set(skip_assert_sites or ())
    self._collect_bounds_only = collect_bounds_only
    self.track_assertions = track_assertions
    self.assertion_sites: list[assertions.AssertionSite] = []
    self._assertion_sites_by_op: dict[
        ir.Operation, assertions.AssertionSite
    ] = {}
    self._assertion_trace_counter = 0
    self._untracked_assertion_indices: dict[ir.Operation, int] = {}
    self._suppress_assertions_depth = 0
    self._prior_models: list[z3.ModelRef] = []
    self._pinned_seq_exprs: dict[int, Any] = {}
    self.type_meta_sort = z3_types.TypeMetaSort
    self.seq_bounds: dict[int, int] = {}
    self.conditional_seq_bounds: dict[
        int, dict[frozenset[int], tuple[z3.BoolRef, int]]
    ] = {}
    self._length_relations: list[tuple[Any, Any, int]] = []
    self._conditional_length_relations: list[
        tuple[z3.BoolRef, Any, Any, int]
    ] = []

    # This represents the types of values encountered at "runtime", e.g.,
    # input arguments to an MLIR function. We need to refer to (query, often)
    # such values without knowing their specific structure - that's how MLIR
    # verifiers work! Z3 has the same need, hence this.
    self.opaque_runtime_sort = z3.DeclareSort('opaque_runtime_type')

    # We do strict type matching here, by assigning every sort a unique ID and
    # using that to define sort equality. next_sort_id generates these IDs and
    # sort_tag_fn tells Z3 how to use it when associated with a sort.
    self.sort_tag_fn = z3.Function(
        'sort_tag', self.opaque_runtime_sort, z3.IntSort()
    )
    self.attr_type_fn = z3.Function(
        'attr_type', self.opaque_runtime_sort, z3_types.TypeMetaSort
    )
    # Maps each tensor/shaped sort to the uninterpreted `.type` function and its
    # ground inverse so `.type` equality implies canonical shaped equality.
    self.tensor_type_fns: dict[z3.SortRef, z3.FuncDeclRef] = {}
    self.tensor_type_inv_fns: dict[z3.SortRef, z3.FuncDeclRef] = {}
    self._pinned_type_meta_exprs: dict[int, z3.AstRef] = {}
    self._non_shaped_type_meta_ids: set[int] = set()
    self.next_sort_id = 1

    hierarchy = domain.analyze_struct_hierarchy(module, op_name)
    self.struct_children_by_parent = hierarchy.children_by_parent
    self.runtime_supertype_targets = (
        hierarchy.runtime_supertype_targets
        if enable_runtime_supertypes
        else frozenset()
    )
    self.struct_ops = hierarchy.struct_ops
    self._declaring_structs: set[str] = set()
    self._predeclared_structs: set[str] = set()
    self._shaped_type_meta_axiom_ids: set[tuple[int, int | None]] = set()
    self._runtime_wrap_fns: dict[z3.SortRef, z3.FuncDeclRef] = {}

    # The inputs to the function we're generating samples for.
    self.inputs: list[z3_types.Input] = []

    # Maps an operand key to its shared Z3 optional int variable for constant_int.
    self.constant_int_map: dict[Any, z3.ExprRef] = {}
    # Maps an operand key to its shared Z3 optional list variable for
    # constant_ints.
    self.constant_ints_map: dict[Any, z3.ExprRef] = {}

    self._constant_operand_sources: dict[
        str, z3_types.ConstantOperandSource
    ] = {}
    self._op_instance_expr_id: int | None = None
    self._operand_member_by_expr_id: dict[int, str] = {}
    self._value_expr_by_type_meta_id: dict[
        int, tuple[z3.ExprRef, types_mod.StructType | types_mod.RuntimeType]
    ] = {}

    # A mapping of type names to their [Clover] types.
    self.name_to_clover_type: dict[str, types_mod.Type] = {}

    # A mapping of MLIR values to their Z3 ASTs.
    self.value_map: dict[ir.Value, Any] = {}

    # A mapping of Clover types to their Z3 sorts.
    self.clover_to_z3_sort: dict[types_mod.Type, Any] = {}

    # Holds a reference to the function ops in the module, keyed by name.
    # We can't traverse them as they're encountered, since we have to inline
    # them to be able to realize function "calls" in Z3.
    self.function_ops: dict[str, func.FuncOp] = {}

    # Used during function inlining to capture and stack values returned by
    # func.return operations so they can be mapped to caller results.
    self.return_value_stack: list[z3.ExprRef | None] = []

    # Keeps track of how many nested inline function calls we are currently
    # translating, ensuring that we only capture return values when we are
    # inside an inlined function.
    self.inline_depth = 0

    self.path_conditions: list[z3.BoolRef] = []
    # Block-scoped conditions recorded from `clover.assert_` for runtime-type
    # narrowing only (kept separate from `path_conditions` so negative sampling
    # with `assert_verifier=False` is unaffected).
    self._asserted_narrowing_guards: list[z3.ExprRef] = []
    # Caches guarded symbolic floor-division quotient variables keyed by
    # `(lhs.get_id(), rhs.get_id())`, the path-guard AST IDs under which their
    # defining axioms were emitted, and operand links/axioms for loop-bound
    # tracing and proofs.
    self._expr_axioms: dict[int, z3.BoolRef] = {}
    self._expr_dependencies: dict[int, tuple[z3.ExprRef, ...]] = {}
    self._floor_div_guard_ids: dict[tuple[int, int], set[int | None]] = {}
    self._floor_div_vars: dict[tuple[int, int], z3.ArithRef] = {}

    self._loop_bounds = z3_bounds.LoopBoundResolver(
        domain_constraints=functools.partial(domain.domain_constraints, self),
        expr_axioms=self._expr_axioms,
        expr_deps=self._expr_dependencies,
        function_ops=self.function_ops,
        get_or_create_sort_for_type=functools.partial(
            domain.get_or_create_sort_for_type, self
        ),
        inputs=self.inputs,
        name_to_clover_type=self.name_to_clover_type,
        resolve_clover_type=self._resolve_clover_type,
        runtime_supertype_targets=self.runtime_supertype_targets,
        target_op_name=self._target_op_name,
    )

    self.handlers = emitter_common.assign_handlers(self)

    for op in module.body.operations:
      self._translate(op, op_name)

    if self.track_assertions:
      for site in self.assertion_sites:
        self.solver.add(z3.Implies(site.switch, site.hold_expr()))

    if self._collect_bounds_only:
      return

    if not self._assert_verifier and self._pending_elem_bounds:
      self.solver.add(*self._pending_elem_bounds)
      self._pending_elem_bounds.clear()

    missing_bounds = [
        b
        for b in self.required_bounds
        if self._loop_bounds.lookup_bound_limit(b.key, self.bounds) is None
    ]
    if missing_bounds:
      raise ValueError(
          z3_bounds.format_required_bounds_report(
              missing_bounds, missing_only=True, op_name=op_name
          )
      )

    all_targets = self._loop_bounds.iter_verifier_input_targets()
    for target in all_targets:
      if target.is_sequence and target.key in self.bounds:
        # `target.guards` (from enclosing `is_some` / `sort.is_fn` wrappers) can
        # be ignored here: every domain-constraint consumer of `target.trace_expr`
        # is emitted under those same guards, and `domain_constraints` pins
        # inactive optional sequence payloads (`opt_sort.val`) to `Empty`.
        self.record_seq_bound(target.trace_expr, self.bounds[target.key])

    if self._assert_verifier:
      self._propagate_seq_bounds()
    z3_bounds.record_tensor_list_rank_bounds(
        all_targets=all_targets,
        bounds=self.bounds,
        get_or_create_sort_for_type=functools.partial(
            domain.get_or_create_sort_for_type, self
        ),
        get_seq_bound=self.get_seq_bound,
        record_seq_bound=self.record_seq_bound,
    )
    if self._assert_verifier:
      self._propagate_seq_bounds()

    # Deferred until every struct sort is registered, since an opaque input may
    # unwrap to any of them.
    for arg in self.inputs:
      self.solver.add(
          *domain.domain_constraints(self, arg.expr, arg.clover_type)
      )
    z3_bounds.apply_input_bounds(
        solver=self.solver,
        bounds=self.bounds,
        get_or_create_sort_for_type=functools.partial(
            domain.get_or_create_sort_for_type, self
        ),
        get_seq_bound=self.get_seq_bound,
        parsed_bounds=self._parsed_bounds,
        all_targets=all_targets,
        required_bounds=self.required_bounds,
    )

  def _propagate_seq_bounds(self) -> None:
    """Propagates unconditional and path-guarded sequence length bounds."""
    max_passes = len(self._length_relations) + 1
    for _ in range(max_passes):
      changed = False
      for s1, s2, delta in self._length_relations:
        b1 = self.get_seq_bound(s1)
        b2 = self.get_seq_bound(s2)
        if b2 is not None:
          new_b1 = b2 + delta
          if 0 <= new_b1 <= z3_bounds.MAX_GROUND_ELEM_CLAUSES and (
              b1 is None or new_b1 > b1
          ):
            self.record_seq_bound(s1, new_b1)
            changed = True
            b1 = new_b1
        if b1 is not None:
          new_b2 = b1 - delta
          if 0 <= new_b2 <= z3_bounds.MAX_GROUND_ELEM_CLAUSES and (
              b2 is None or new_b2 > b2
          ):
            self.record_seq_bound(s2, new_b2)
            changed = True
      if not changed:
        break

    for guard, s1, s2, delta in self._conditional_length_relations:
      b1 = self.get_seq_bound(s1)
      b2 = self.get_seq_bound(s2)
      if b2 is not None:
        self.record_conditional_seq_bound(s1, guard, b2 + delta)
      if b1 is not None:
        self.record_conditional_seq_bound(s2, guard, b1 - delta)

    cond_passes = (
        len(self._length_relations)
        + len(self._conditional_length_relations)
        + 1
    )
    for _ in range(cond_passes):
      changed = False
      for s1, s2, delta in self._length_relations:
        for guard, b2 in list(self.get_conditional_seq_bounds(s2)):
          if self.record_conditional_seq_bound(s1, guard, b2 + delta):
            changed = True
        for guard, b1 in list(self.get_conditional_seq_bounds(s1)):
          if self.record_conditional_seq_bound(s2, guard, b1 - delta):
            changed = True
      for guard, s1, s2, delta in self._conditional_length_relations:
        for g2, b2 in list(self.get_conditional_seq_bounds(s2)):
          if self.record_conditional_seq_bound(
              s1, z3.And(guard, g2), b2 + delta
          ):
            changed = True
        for g1, b1 in list(self.get_conditional_seq_bounds(s1)):
          if self.record_conditional_seq_bound(
              s2, z3.And(guard, g1), b1 - delta
          ):
            changed = True
      if not changed:
        break

  @property
  def assert_verifier(self) -> bool:
    """Whether translated `clover.assert_` ops are asserted on `self.solver`."""
    return self._assert_verifier

  @property
  def assertion_preconditions(self) -> tuple[tuple[z3.BoolRef, ...], ...]:
    """Returns incremental preconditions for each verifier assertion.

    In `assert_verifier=False` mode, this is a tuple of tuples index-aligned
    with `verifier_assertions`. Each inner tuple holds the path-guarded
    `clover.get_element` in-bounds clauses (`0 <= index < Length(seq)`)
    evaluated incrementally between assertion `k - 1` and assertion `k` in
    program order (not all bounds before `k`). Consequently, a negative
    sampling query targeting assertion `k` must conjoin all preceding slices
    `assertion_preconditions[0..k]`. In `assert_verifier=True` mode, returns
    an empty tuple `()`.
    """
    return tuple(self._assertion_preconditions)

  @property
  def constant_operand_sources(
      self,
  ) -> Mapping[str, z3_types.ConstantOperandSource]:
    """Returns read-only provenance for `constant_int[s]_N` input variables.

    Keyed by Z3 variable name (`'constant_int_0'`, `'constant_ints_0'`, ...)
    in variable creation order. Each `ConstantOperandSource` records `kind`
    (`ConstantOperandKind.INT` or `ConstantOperandKind.INTS`) and `member_name`
    (the operand member name on the verified op struct when the operand came
    from `clover.get_instance_member` on the verified op instance, including
    across inlined helper calls, or `None` otherwise).
    """
    return types.MappingProxyType(self._constant_operand_sources)

  def get_conditional_seq_bounds(
      self, seq_expr: Any
  ) -> list[tuple[z3.BoolRef, int]]:
    """Returns recorded `(guard, bound)` pairs for `seq_expr`."""
    if not hasattr(seq_expr, 'get_id'):
      return []
    by_guard = self.conditional_seq_bounds.get(seq_expr.get_id())
    if not by_guard:
      return []
    return list(by_guard.values())

  def get_seq_bound(self, seq_expr: Any) -> int | None:
    """Returns the recorded upper bound for `seq_expr`, if any."""
    if not hasattr(seq_expr, 'get_id'):
      return None
    return self.seq_bounds.get(seq_expr.get_id())

  def record_conditional_seq_bound(
      self, seq_expr: Any, guard: z3.BoolRef, bound: int
  ) -> bool:
    """Records a path-guarded upper bound on the length of `seq_expr`."""
    if (
        bound < 0
        or bound > z3_bounds.MAX_GROUND_ELEM_CLAUSES
        or not hasattr(seq_expr, 'get_id')
    ):
      return False
    uncond_bound = self.get_seq_bound(seq_expr)
    if uncond_bound is not None and bound <= uncond_bound:
      return False
    seq_id = seq_expr.get_id()
    self._pinned_seq_exprs[seq_id] = seq_expr
    conjuncts = utils.flatten_conjuncts((guard,))
    key = frozenset(c.get_id() for c in conjuncts)
    norm_guard = z3.And(*conjuncts) if len(conjuncts) > 1 else conjuncts[0]
    by_guard = self.conditional_seq_bounds.setdefault(seq_id, {})
    for existing_key, (_, existing_bound) in by_guard.items():
      if existing_key <= key and existing_bound >= bound:
        return False
    subsumed_keys = [
        existing_key
        for existing_key, (_, existing_bound) in by_guard.items()
        if key < existing_key and existing_bound <= bound
    ]
    for existing_key in subsumed_keys:
      del by_guard[existing_key]
    by_guard[key] = (norm_guard, bound)
    return True

  def record_seq_bound(self, seq_expr: Any, bound: int) -> None:
    """Records an upper bound on the length of a sequence expression."""
    if bound < 0 or not hasattr(seq_expr, 'get_id'):
      return
    seq_id = seq_expr.get_id()
    self._pinned_seq_exprs[seq_id] = seq_expr
    if seq_id not in self.seq_bounds or bound > self.seq_bounds[seq_id]:
      self.seq_bounds[seq_id] = bound

  @property
  def required_bounds(self) -> list[z3_bounds.RequiredBound]:
    """Returns the required loop bounds collected during IR translation."""
    return self._loop_bounds.required_bounds

  @property
  def target_op_name(self) -> str | None:
    """Returns the target operation name for this generator, if any."""
    return self._target_op_name

  @property
  def verifier_assertion_hints(self) -> tuple[str, ...]:
    """Returns message hints aligned 1-to-1 with `verifier_assertions`."""
    return tuple(getattr(self, '_verifier_assertion_hints', ()))

  @property
  def verifier_assertions(self) -> tuple[z3.BoolRef, ...]:
    """Returns the verifier assertion clauses recorded during IR translation.

    In `assert_verifier=False` mode, returns each non-trivial `clover.assert_`
    condition in program order, folded with its active path conditions as
    `z3.Implies(path_guard, condition)`. In `assert_verifier=True` mode,
    returns an empty tuple `()`.
    """
    return tuple(self._verifier_assertions)

  def __iter__(self):
    return self

  def __next__(self):
    return self.next()

  def next(self) -> str:
    """Returns the next distinct satisfying fuzzer sample."""
    check_res = self.solver.check()
    if check_res == z3.unknown:
      raise RuntimeError(
          f'Z3 solver returned unknown: {self.solver.reason_unknown()}'
      )
    if check_res != z3.sat or not self.inputs:
      raise StopIteration

    model = self.solver.model()
    registered_sorts = list(self.clover_to_z3_sort.values())
    formatted_args: list[str] = []
    block_clauses: list[z3.BoolRef] = []
    for arg in self.inputs:
      val = model.eval(arg.expr, model_completion=True)
      deconstructed = utils.deconstruct_val(
          val,
          model,
          self.opaque_runtime_sort,
          registered_sorts,
          runtime_value_type_fn=lambda e: self.wrapped_runtime_type_meta(
              e, create_if_missing=False, emit_axiom=False
          ),
      )
      formatted_args.append(utils.format_value(deconstructed))
      block_clauses.extend(
          domain.value_differs_from_model(
              self, arg.expr, arg.clover_type, model
          )
      )

    self.solver.add(
        z3.Or(*block_clauses)
        if block_clauses
        else z3.BoolVal(False, self.solver.ctx)
    )
    self._prior_models.append(model)
    return ', '.join(formatted_args)

  def _translate(
      self, op: Union[ir.Operation, ir.OpView], target_op_name: str | None
  ):
    """Driver for translating the given operation to Z3."""
    if isinstance(op, ir.OpView):
      op = op.operation

    if isinstance(op, ir.Operation):
      # TODO: Can we do better than string matching here? It feels
      # clumsy and possibly fragile.
      if op.name == 'func.func':
        # If we're not looking for a specific operation, we don't need to do
        # dive into functions; our tests, at least so far, are only interested
        # in top-level operations.
        if target_op_name is None:
          return

        func_op = cast(func.FuncOp, op)
        clover_base_op = None
        # TODO: This usage of 'clover_base_op' seems likely to
        # be fragile. Make it more robust.
        if 'clover_base_op' in func_op.attributes:
          clover_base_op = ir.StringAttr(
              func_op.attributes['clover_base_op']
          ).value

        if clover_base_op == target_op_name:
          for i, arg in enumerate(func_op.regions[0].blocks[0].arguments):
            my_arg_type = domain.get_or_create_sort(self, str(arg.type))
            my_arg = z3.Const(f'arg{i}', my_arg_type)
            self.value_map[arg] = my_arg
            arg_clover_type = types_mod.parse_clover_type(str(arg.type))
            self.inputs.append(z3_types.Input(my_arg, arg_clover_type))
            resolved_arg_type = self._resolve_clover_type(arg_clover_type)
            if (
                i == 0
                and isinstance(resolved_arg_type, types_mod.StructType)
                and not domain.is_value_struct(resolved_arg_type)
            ):
              self._op_instance_expr_id = my_arg.get_id()
        else:
          func_name = ir.StringAttr(func_op.attributes['sym_name']).value
          self.function_ops[func_name] = func_op
          return

    op.walk(self.dispatch, ir.WalkOrder.PRE_ORDER)

  def dispatch(self, op: ir.Operation) -> ir.WalkResult:
    """Dispatches to the appropriate handler for the given operation.

    Args:
      op: The operation to dispatch to the appropriate handler for.

    Returns:
      The result of the handler, or ir.WalkResult.ADVANCE if the handler
      returns None.
    """
    if hasattr(op, 'operation'):
      op = op.operation
    logging.vlog(2, 'dispatch: %s', op)
    handler = self.handlers.get(op.name, self.visit_unhandled)
    try:
      result = handler(op)
    except ValueError as err:
      if ' (at ' not in str(err):
        info = emitter_common.extract_location_info(op.location)
        if info is not None:
          raise ValueError(f'{err} (at {info[0]}:{info[1]})') from err
      raise
    if result is not None:
      return result
    return ir.WalkResult.ADVANCE

  def _emit_guarded_type_meta_axiom(self, cond: z3.BoolRef) -> None:
    """Emits `cond` once per `(cond_id, path_guard_id)` when unsuppressed."""
    if self._suppress_assertions_depth > 0:
      return
    guard_id = (
        self._active_path_guard().get_id() if self.path_conditions else None
    )
    axiom_key = (cond.get_id(), guard_id)
    if axiom_key not in self._shaped_type_meta_axiom_ids:
      self._shaped_type_meta_axiom_ids.add(axiom_key)
      self._add_guarded_constraint(cond)

  def _get_tensor_type_fn(
      self, sort: z3.SortRef, *, create_if_missing: bool
  ) -> z3.FuncDeclRef | None:
    """Returns the uninterpreted `.type` function for `sort`."""
    fn = self.tensor_type_fns.get(sort)
    if fn is None and create_if_missing:
      fn = z3.Function(
          f'tensor_type_{len(self.tensor_type_fns)}',
          sort,
          z3_types.TypeMetaSort,
      )
      self.tensor_type_fns[sort] = fn
    return fn

  def wrapped_runtime_type_meta(
      self,
      unwrapped_val: Any,
      *,
      create_if_missing: bool = True,
      emit_axiom: bool = True,
  ) -> Any:
    """Returns the canonical `TypeMetaSort` expr for a wrapped runtime value."""
    return self._type_meta_for_wrapped_value(
        unwrapped_val,
        types_mod.RuntimeType(),
        create_if_missing=create_if_missing,
        emit_axiom=emit_axiom,
    )

  def _mark_non_shaped_type_meta(self, tm_expr: Any) -> Any:
    """Marks `tm_expr` non-shaped unless it tracks a shaped value."""
    if isinstance(
        tm_expr, z3.ExprRef
    ) and not self._contains_tracked_type_meta(tm_expr, {}):
      tm_id = tm_expr.get_id()
      self._pinned_type_meta_exprs[tm_id] = tm_expr
      self._non_shaped_type_meta_ids.add(tm_id)
    return tm_expr

  def _mark_scalar_value_type_meta(
      self, val_type: types_mod.ValueType, tm_expr: Any
  ) -> Any:
    """Marks `.type` of a non-Any/non-Runtime `ValueType` as non-shaped."""
    if not isinstance(
        val_type.inner_type, (types_mod.AnyType, types_mod.RuntimeType)
    ):
      return self._mark_non_shaped_type_meta(tm_expr)
    return tm_expr

  def _type_meta_for_wrapped_value(
      self,
      unwrapped_val: Any,
      inner_type: types_mod.StructType | types_mod.RuntimeType,
      *,
      create_if_missing: bool = True,
      emit_axiom: bool = True,
  ) -> Any:
    """Computes and tracks the canonical `TypeMetaSort` expr for a value."""
    orig_runtime_val = (
        unwrapped_val
        if (
            isinstance(inner_type, types_mod.RuntimeType)
            and isinstance(unwrapped_val, z3.ExprRef)
            and unwrapped_val.sort() == self.opaque_runtime_sort
        )
        else None
    )
    tm_expr = None
    base_val: Any = unwrapped_val
    refd_type: types_mod.StructType | None = None
    if isinstance(inner_type, types_mod.RuntimeType):
      try:
        base_val, refd_type = self._unwrap_runtime_member_base(
            unwrapped_val, 'type'
        )
      except ValueError as exc:
        if 'Ambiguous runtime_type member' in str(exc):
          if create_if_missing:
            raise
          return None
        raw_fn = self._get_tensor_type_fn(
            unwrapped_val.sort(), create_if_missing=create_if_missing
        )
        if raw_fn is None:
          return None
        tm_expr = raw_fn(unwrapped_val)
        if create_if_missing:
          tm_id = tm_expr.get_id()
          self._pinned_type_meta_exprs[tm_id] = tm_expr
          self._value_expr_by_type_meta_id[tm_id] = (
              unwrapped_val,
              types_mod.RuntimeType(),
          )
    else:
      base_val, refd_type = unwrapped_val, inner_type

    if tm_expr is None:
      assert refd_type is not None
      type_fn_val = base_val
      shaped_candidate = self.name_to_clover_type.get('shaped')
      if (
          isinstance(shaped_candidate, types_mod.StructType)
          and refd_type.is_subtype_of(shaped_candidate)
          and refd_type != shaped_candidate
      ):
        src_sort = domain.get_or_create_sort_for_type(self, refd_type)
        shaped_sort = domain.get_or_create_sort_for_type(self, shaped_candidate)
        type_fn_val = domain.cast_struct_value(
            base_val, refd_type, src_sort, shaped_candidate, shaped_sort
        )
      canonical_sort = type_fn_val.sort()
      canonical_fn = self._get_tensor_type_fn(
          canonical_sort, create_if_missing=create_if_missing
      )
      if canonical_fn is None:
        return None
      tm_expr = canonical_fn(type_fn_val)
      if emit_axiom:
        if canonical_sort not in self.tensor_type_inv_fns:
          self.tensor_type_inv_fns[canonical_sort] = z3.Function(
              f'tensor_type_inv_{len(self.tensor_type_inv_fns)}',
              z3_types.TypeMetaSort,
              canonical_sort,
          )
        inv_eq = (
            self.tensor_type_inv_fns[canonical_sort](tm_expr) == type_fn_val
        )
        inv_cond = (
            z3.Implies(self.sort_tag_fn(orig_runtime_val) != 0, inv_eq)
            if orig_runtime_val is not None
            else inv_eq
        )
        self._emit_guarded_type_meta_axiom(inv_cond)

      if create_if_missing:
        tm_id = tm_expr.get_id()
        self._pinned_type_meta_exprs[tm_id] = tm_expr
        existing = self._value_expr_by_type_meta_id.get(tm_id)
        if (
            orig_runtime_val is not None
            or existing is None
            or not isinstance(existing[1], types_mod.RuntimeType)
        ):
          self._value_expr_by_type_meta_id[tm_id] = (
              (orig_runtime_val, types_mod.RuntimeType())
              if orig_runtime_val is not None
              else (base_val, refd_type)
          )

    if emit_axiom:
      is_nominal = z3_types.TypeMetaSort.is_Nominal(tm_expr)
      if orig_runtime_val is not None:
        nominal_cond = (self.sort_tag_fn(orig_runtime_val) != 0) == is_nominal
      else:
        nominal_cond = is_nominal
      self._emit_guarded_type_meta_axiom(nominal_cond)
    return tm_expr

  def _box_into_opaque_runtime(
      self,
      val: z3.ExprRef,
      src_inner: types_mod.StructType | types_mod.RuntimeType | None,
  ) -> z3.ExprRef | None:
    """Boxes a struct or `__clover_value` into `opaque_runtime_sort`."""
    if val.sort() == self.opaque_runtime_sort:
      return val
    value_sort = z3_types.get_value_sort()
    if val.sort() == value_sort:
      wrap_fn = self._runtime_wrap_fns.setdefault(
          value_sort,
          z3.Function(
              f'wrap_{value_sort.name()}', value_sort, self.opaque_runtime_sort
          ),
      )
      boxed = wrap_fn(val)
      tm_val = proxies.beta_reduce_accessor(value_sort, val, value_sort.type)
      boxed_tm = self._type_meta_for_wrapped_value(
          boxed, types_mod.RuntimeType()
      )
      self._emit_guarded_type_meta_axiom(boxed_tm == tm_val)
      return boxed
    if isinstance(src_inner, types_mod.StructType):
      src_sort = domain.get_or_create_sort_for_type(self, src_inner)
      if hasattr(src_sort, 'is_fn') and hasattr(src_sort, 'unwrap_fn'):
        wrap_fn = self._runtime_wrap_fns.setdefault(
            src_sort,
            z3.Function(
                f'wrap_{src_sort.name()}', src_sort, self.opaque_runtime_sort
            ),
        )
        boxed = wrap_fn(val)
        self._emit_guarded_type_meta_axiom(src_sort.is_fn(boxed))
        self._emit_guarded_type_meta_axiom(src_sort.unwrap_fn(boxed) == val)
        return boxed
    return None

  def _value_sort_type(
      self, val: Any, memo: dict[int, Any] | None = None
  ) -> Any:
    """Extracts `__clover_value.type(val)`, distributing over `If`."""
    if isinstance(val, z3.ExprRef) and z3.is_app_of(val, z3.Z3_OP_ITE):
      if memo is None:
        memo = {}
      val_id = val.get_id()
      if val_id not in memo:
        memo[val_id] = z3.If(
            val.arg(0),
            self._value_sort_type(val.arg(1), memo),
            self._value_sort_type(val.arg(2), memo),
        )
      return memo[val_id]
    value_sort = z3_types.get_value_sort()
    return proxies.beta_reduce_accessor(value_sort, val, value_sort.type)

  def _is_provably_non_shaped_type_meta(
      self, tm_expr: Any, seen: dict[int, bool] | None = None
  ) -> bool:
    """Returns True only if `tm_expr` is statically a non-shaped TypeMeta."""
    if not isinstance(tm_expr, z3.ExprRef):
      return False
    if seen is None:
      seen = {}
    expr_id = tm_expr.get_id()
    if expr_id in seen:
      return seen[expr_id]
    if expr_id in self._non_shaped_type_meta_ids:
      seen[expr_id] = True
      return True
    if z3.is_app_of(tm_expr, z3.Z3_OP_ITE):
      res = self._is_provably_non_shaped_type_meta(
          tm_expr.arg(1), seen
      ) and self._is_provably_non_shaped_type_meta(tm_expr.arg(2), seen)
      seen[expr_id] = res
      return res
    if expr_id in self._value_expr_by_type_meta_id:
      seen[expr_id] = False
      return False
    decl_name = tm_expr.decl().name()
    res = decl_name in (
        'Bool',
        'Integer',
        'Float',
        'String',
        'Complex',
        'Quantized',
        'List',
        'NoneType',
    )
    seen[expr_id] = res
    return res

  def _coerce_tracked_type_meta_to_inner(
      self,
      tm_expr: Any,
      dst_inner: types_mod.Type,
      strict_struct_source: bool,
      memo: dict[int, Any],
  ) -> Any:
    """Distributes tracked `TypeMetaSort` coercion over `Z3_OP_ITE`."""
    if not isinstance(tm_expr, z3.ExprRef):
      return None
    expr_id = tm_expr.get_id()
    if expr_id in memo:
      return memo[expr_id]
    if z3.is_app_of(tm_expr, z3.Z3_OP_ITE):
      then_coerced = self._coerce_tracked_type_meta_to_inner(
          tm_expr.arg(1), dst_inner, strict_struct_source, memo
      )
      else_coerced = self._coerce_tracked_type_meta_to_inner(
          tm_expr.arg(2), dst_inner, strict_struct_source, memo
      )
      if then_coerced is not None and else_coerced is not None:
        if then_coerced.sort() != else_coerced.sort():
          res = None
        else:
          res = z3.If(tm_expr.arg(0), then_coerced, else_coerced)
      elif then_coerced is not None and self._is_provably_non_shaped_type_meta(
          tm_expr.arg(2)
      ):
        res = then_coerced
      elif else_coerced is not None and self._is_provably_non_shaped_type_meta(
          tm_expr.arg(1)
      ):
        res = else_coerced
      else:
        res = None
      memo[expr_id] = res
      return res
    tracked = self._value_expr_by_type_meta_id.get(expr_id)
    if tracked is None:
      memo[expr_id] = None
      return None
    tracked_val, tracked_type = tracked
    res = self._coerce_value_to_type(
        tracked_val,
        tracked_type,
        dst_inner,
        strict_struct_source=strict_struct_source,
    )
    memo[expr_id] = res
    return res

  def _contains_tracked_type_meta(
      self, expr: Any, seen: dict[int, bool]
  ) -> bool:
    """Returns whether `expr` (or an `If` branch) tracks a shaped value."""
    if not isinstance(expr, z3.AstRef):
      return False
    expr_id = expr.get_id()
    if expr_id in seen:
      return seen[expr_id]
    if expr_id in self._value_expr_by_type_meta_id:
      seen[expr_id] = True
      return True
    if isinstance(expr, z3.ExprRef) and z3.is_app_of(expr, z3.Z3_OP_ITE):
      found = self._contains_tracked_type_meta(
          expr.arg(1), seen
      ) or self._contains_tracked_type_meta(expr.arg(2), seen)
      seen[expr_id] = found
      return found
    seen[expr_id] = False
    return False

  def _eval_isinstance_on_type_meta(
      self,
      op: ir.Operation,
      tm_expr: Any,
      target_tm: z3.ExprRef,
      memo: dict[int, z3.ExprRef | None],
  ) -> z3.ExprRef | None:
    """Evaluates `isinstance(tm_expr, target_tm)`, distributing over `If`."""
    if not isinstance(tm_expr, z3.ExprRef):
      return None
    expr_id = tm_expr.get_id()
    if expr_id in memo:
      return memo[expr_id]
    if z3.is_app_of(tm_expr, z3.Z3_OP_ITE):
      then_res = self._eval_isinstance_on_type_meta(
          op, tm_expr.arg(1), target_tm, memo
      )
      else_res = self._eval_isinstance_on_type_meta(
          op, tm_expr.arg(2), target_tm, memo
      )
      res = (
          z3.If(tm_expr.arg(0), then_res, else_res)
          if then_res is not None and else_res is not None
          else None
      )
      memo[expr_id] = res
      return res
    if expr_id in self._value_expr_by_type_meta_id:
      inner_val, inner_t = self._value_expr_by_type_meta_id[expr_id]
      if target_tm.decl().name() != 'Nominal':
        if isinstance(inner_t, types_mod.StructType):
          res = z3.BoolVal(False)
        elif isinstance(inner_t, types_mod.RuntimeType):
          scalar_check = builtins.handle_builtin(
              self.to_sort_goblin(), op, [tm_expr, target_tm]
          )
          res = (
              z3.And(self.sort_tag_fn(inner_val) == 0, scalar_check)
              if scalar_check is not None
              else None
          )
        else:
          res = builtins.handle_builtin(
              self.to_sort_goblin(), op, [tm_expr, target_tm]
          )
      else:
        nominal_id = target_tm.children()[0].as_long()
        target_sort = next(
            (
                s
                for s in self.clover_to_z3_sort.values()
                if getattr(s, 'type_id', None) == nominal_id
            ),
            None,
        )
        if target_sort is not None:
          res = builtins.handle_isinstance(
              self.to_sort_goblin(), op, [inner_val, target_sort]
          )
        else:
          res = builtins.handle_builtin(
              self.to_sort_goblin(), op, [tm_expr, target_tm]
          )
      memo[expr_id] = res
      return res
    res = builtins.handle_builtin(
        self.to_sort_goblin(), op, [tm_expr, target_tm]
    )
    memo[expr_id] = res
    return res

  def _eval_shaped_member_on_type_meta(
      self,
      tm_expr: Any,
      member_name: str,
      expected_result_type: types_mod.Type,
      memo: dict[int, Any],
  ) -> Any:
    """Resolves `.shape`/`.element_type` on tracked or `If`-merged TypeMeta."""
    if not isinstance(tm_expr, z3.ExprRef):
      return None
    expr_id = tm_expr.get_id()
    if expr_id in memo:
      return memo[expr_id]
    if z3.is_app_of(tm_expr, z3.Z3_OP_ITE):
      then_res = self._eval_shaped_member_on_type_meta(
          tm_expr.arg(1), member_name, expected_result_type, memo
      )
      else_res = self._eval_shaped_member_on_type_meta(
          tm_expr.arg(2), member_name, expected_result_type, memo
      )
      if then_res is not None and else_res is not None:
        res = z3.If(tm_expr.arg(0), then_res, else_res)
      elif then_res is not None and self._is_provably_non_shaped_type_meta(
          tm_expr.arg(2)
      ):
        res = then_res
      elif else_res is not None and self._is_provably_non_shaped_type_meta(
          tm_expr.arg(1)
      ):
        res = else_res
      else:
        res = None
      memo[expr_id] = res
      return res
    if expr_id not in self._value_expr_by_type_meta_id:
      memo[expr_id] = None
      return None
    inner_val: Any
    inner_val, inner_t = self._value_expr_by_type_meta_id[expr_id]
    if isinstance(inner_t, types_mod.RuntimeType):
      inner_val, inner_t = self._unwrap_runtime_member_base(
          inner_val, member_name
      )
    declared_member_type = inner_t.get_member(member_name)
    member_val = getattr(cast(Any, inner_val).members, member_name)
    if isinstance(
        declared_member_type, types_mod.OptionalType
    ) and not isinstance(expected_result_type, types_mod.OptionalType):
      opt_sort = domain.get_or_create_sort_for_type(self, declared_member_type)
      member_val = opt_sort.val(member_val)
      declared_member_type = declared_member_type.inner_type
    res = self._coerce_value_to_type(
        member_val, declared_member_type, expected_result_type
    )
    if member_name == 'element_type':
      res = self._mark_non_shaped_type_meta(res)
    memo[expr_id] = res
    return res

  def _coerce_value_to_type(
      self,
      val: Any,
      src_type: types_mod.Type | None,
      dst_type: types_mod.Type,
      *,
      strict_struct_source: bool = False,
  ) -> Any:
    """Coerces `val` across `ValueType`, runtime, or struct Z3 sorts."""
    resolved_dst = self._resolve_clover_type(dst_type)
    is_opaque = (
        isinstance(val, z3.ExprRef) and val.sort() == self.opaque_runtime_sort
    )
    res = val
    if isinstance(resolved_dst, types_mod.ValueType):
      dst_sort = domain.get_or_create_sort_for_type(self, resolved_dst)
      if isinstance(val, z3.ExprRef) and val.sort() == dst_sort:
        if (
            dst_sort == z3_types.get_value_sort()
            and isinstance(src_type, types_mod.ValueType)
            and domain.resolve_wrapped_value_inner(self, src_type.inner_type)
            is None
        ):
          self._mark_scalar_value_type_meta(
              src_type, self._value_sort_type(val)
          )
        return val
      dst_inner = domain.resolve_wrapped_value_inner(
          self, resolved_dst.inner_type
      )
      src_inner = (
          domain.resolve_wrapped_value_inner(self, src_type.inner_type)
          if isinstance(src_type, types_mod.ValueType)
          else None
      )
      value_sort = z3_types.get_value_sort()
      if (
          src_inner is not None
          and dst_inner is None
          and dst_sort == value_sort
          and (
              isinstance(src_inner, types_mod.RuntimeType)
              or isinstance(
                  resolved_dst.inner_type,
                  (types_mod.AnyType, types_mod.RuntimeType),
              )
          )
      ):
        tm_expr = self._type_meta_for_wrapped_value(
            utils.unwrap_value_expr(val), src_inner
        )
        res = value_sort.mk_value(tm_expr)
      elif isinstance(src_type, types_mod.ValueType) and dst_inner is not None:
        if isinstance(dst_inner, types_mod.RuntimeType) and isinstance(
            val, z3.ExprRef
        ):
          unwrapped_src = (
              utils.unwrap_value_expr(val) if src_inner is not None else val
          )
          coerced = self._box_into_opaque_runtime(unwrapped_src, src_inner)
          if coerced is None:
            raise ValueError(
                f'Cannot coerce {src_type} ({val.sort()}) to {resolved_dst}'
                f' ({dst_sort})'
            )
          res = dst_sort.constructor(0)(coerced)
        elif src_inner is not None:
          unwrapped_src = utils.unwrap_value_expr(val)
          if isinstance(val, z3.ExprRef) and val.sort() == value_sort:
            boxed = self._box_into_opaque_runtime(val, None)
            assert boxed is not None
            unwrapped_src = boxed
          coerced = self._coerce_value_to_type(
              unwrapped_src,
              src_inner,
              dst_inner,
              strict_struct_source=strict_struct_source,
          )
          if coerced.sort() != dst_sort.accessor(0, 0).range():
            raise ValueError(
                f'Cannot coerce {src_type} ({val.sort()}) to {resolved_dst}'
                f' ({dst_sort})'
            )
          res = dst_sort.constructor(0)(coerced)
        elif (
            isinstance(val, z3.ExprRef)
            and val.sort() == value_sort
            and isinstance(
                src_type.inner_type, (types_mod.AnyType, types_mod.RuntimeType)
            )
        ):
          tm_expr = self._value_sort_type(val)
          coerced = self._coerce_tracked_type_meta_to_inner(
              tm_expr, dst_inner, strict_struct_source, {}
          )
          if (
              coerced is None
              and isinstance(dst_inner, types_mod.StructType)
              and self._is_provably_non_shaped_type_meta(tm_expr)
          ):
            # Polymorphic `value[Any]` holding a scalar can reach a narrowed
            # cast inside an unreachable `isinstance(x.type, tensor)` branch.
            dst_inner_sort = domain.get_or_create_sort_for_type(self, dst_inner)
            boxed = self._box_into_opaque_runtime(val, None)
            if boxed is not None and hasattr(dst_inner_sort, 'unwrap_fn'):
              coerced = dst_inner_sort.unwrap_fn(boxed)
            else:
              coerced = z3.FreshConst(
                  dst_sort.accessor(0, 0).range(), prefix='unreachable_val_cast'
              )
          if coerced is None or (
              coerced.sort() != dst_sort.accessor(0, 0).range()
          ):
            raise ValueError(
                f'Cannot coerce {src_type} ({val.sort()}) to {resolved_dst}'
                f' ({dst_sort})'
            )
          res = dst_sort.constructor(0)(coerced)
        elif isinstance(val, z3.ExprRef) and val.sort() != dst_sort:
          raise ValueError(
              f'Cannot coerce {src_type} ({val.sort()}) to {resolved_dst}'
              f' ({dst_sort})'
          )
      elif isinstance(val, z3.ExprRef) and val.sort() != dst_sort:
        raise ValueError(
            f'Cannot coerce {src_type} ({val.sort()}) to {resolved_dst}'
            f' ({dst_sort})'
        )
    elif isinstance(resolved_dst, types_mod.StructType):
      dst_sort = domain.get_or_create_sort_for_type(self, resolved_dst)
      if isinstance(val, z3.ExprRef) and val.sort() == dst_sort:
        return val
      if is_opaque:
        res = dst_sort.unwrap_fn(val)
      else:
        resolved_src = (
            self._resolve_clover_type(src_type)
            if src_type is not None
            else None
        )
        if not isinstance(resolved_src, types_mod.StructType) and isinstance(
            val, z3.ExprRef
        ):
          candidate = self.name_to_clover_type.get(str(val.sort().name()))
          if isinstance(candidate, types_mod.StructType):
            resolved_src = candidate
        if isinstance(resolved_src, types_mod.StructType):
          src_sort = domain.get_or_create_sort_for_type(self, resolved_src)
          res = domain.cast_struct_value(
              val, resolved_src, src_sort, resolved_dst, dst_sort
          )
        elif strict_struct_source:
          raise ValueError(
              f'Unsupported clover.cast source {src_type} to {dst_type}'
          )
    elif is_opaque and isinstance(dst_type, types_mod.TypeRef):
      if dst_type.name_val not in self.name_to_clover_type:
        raise ValueError(f'Unknown type for unwrapping: {dst_type.name_val}')
      dst_sort = self.clover_to_z3_sort.get(resolved_dst)
      if dst_sort is None or not hasattr(dst_sort, 'unwrap_fn'):
        raise ValueError(
            f'Type {dst_type.name_val!r} cannot be unwrapped from runtime_type'
        )
      res = dst_sort.unwrap_fn(val)
    elif isinstance(src_type, types_mod.RuntimeType) and isinstance(
        dst_type, types_mod.TypeRef
    ):
      raise ValueError(f'Unknown type for unwrapping: {dst_type.name_val}')

    if (
        res is not val
        and isinstance(val, z3.AstRef)
        and val.get_id() in self._operand_member_by_expr_id
        and isinstance(res, z3.AstRef)
    ):
      self._operand_member_by_expr_id[res.get_id()] = (
          self._operand_member_by_expr_id[val.get_id()]
      )
    return res

  def _inline_call(
      self,
      func_op: func.FuncOp,
      actual_args: list[z3.ExprRef],
      caller_operands: Sequence[ir.Value] = (),
  ) -> z3.ExprRef | None:
    """Inlines a user-defined function call.

    Args:
      func_op: The function operation to inline.
      actual_args: The actual Z3 arguments passed to the function.
      caller_operands: The caller's MLIR operand `ir.Value`s corresponding to
        `func_op`'s entry block arguments.

    Returns:
      The Z3 return value of the inlined call, or None if the function returns
      nothing.
    """
    old_value_map = self.value_map
    self.value_map = {}
    saved_narrowing_len = len(self._asserted_narrowing_guards)
    block = func_op.regions[0].blocks[0]
    with self._loop_bounds.inline_frame(func_op, caller_operands):
      try:
        for i, (block_arg, actual_arg) in enumerate(
            zip(block.arguments, actual_args)
        ):
          formal_type = types_mod.parse_clover_type(str(block_arg.type))
          if isinstance(actual_arg, z3.ExprRef):
            if actual_arg.sort() == self.opaque_runtime_sort:
              actual_arg = self._coerce_value_to_type(
                  actual_arg, types_mod.RuntimeType(), formal_type
              )
            elif isinstance(
                formal_type, types_mod.ValueType
            ) and actual_arg.sort() != domain.get_or_create_sort_for_type(
                self, formal_type
            ):
              src_type = (
                  types_mod.parse_clover_type(str(caller_operands[i].type))
                  if i < len(caller_operands)
                  else types_mod.ValueType(types_mod.RuntimeType())
              )
              actual_arg = self._coerce_value_to_type(
                  actual_arg, src_type, formal_type
              )
          self.value_map[block_arg] = actual_arg
        self.inline_depth += 1
        func_op.walk(self.dispatch, ir.WalkOrder.PRE_ORDER)
      finally:
        self.inline_depth -= 1
        self.value_map = old_value_map
        del self._asserted_narrowing_guards[saved_narrowing_len:]

    return self.return_value_stack.pop()

  def _active_path_guard(self) -> z3.BoolRef:
    """Returns the conjunction of active `self.path_conditions`."""
    return (
        z3.And(*self.path_conditions)
        if len(self.path_conditions) > 1
        else self.path_conditions[0]
    )

  def _add_guarded_constraint(
      self,
      condition: z3.BoolRef,
      *,
      assert_op: ir.Operation | None = None,
      is_elem_bound: bool = False,
      is_verifier_assert: bool = False,
  ) -> None:
    """Adds or records `condition`, guarded by active path conditions.

    In default `assert_verifier=True` mode, adds `clause` to `self.solver`.
    In `assert_verifier=False` mode, routes element access bounds to
    `_pending_elem_bounds`, and verifier assertions to `_verifier_assertions`
    while transferring pending bounds to `_assertion_preconditions`.

    Args:
      condition: The Z3 boolean constraint to add or record.
      assert_op: Optional `clover.assert_` operation for lazy hint extraction.
      is_elem_bound: Whether `condition` is a sequence element in-bounds clause.
      is_verifier_assert: Whether `condition` originates from `clover.assert_`.
    """
    if self._suppress_assertions_depth > 0:
      return
    clause = (
        z3.Implies(self._active_path_guard(), condition)
        if self.path_conditions
        else condition
    )
    if self._assert_verifier:
      self.solver.add(clause)
      return
    if is_elem_bound:
      self._pending_elem_bounds.append(clause)
    elif is_verifier_assert:
      if not z3.is_true(clause):
        self._verifier_assertions.append(clause)
        hint = (
            assertions.extract_message_hint(assert_op.operands[1])
            if assert_op is not None
            else ''
        )
        self._verifier_assertion_hints.append(hint)
        self._assertion_preconditions.append(tuple(self._pending_elem_bounds))
        self._pending_elem_bounds.clear()
    else:
      self.solver.add(clause)

  @contextlib.contextmanager
  def _suppressing_assertions(self):
    """Context manager that suppresses adding assertions to `self.solver`."""
    self._suppress_assertions_depth += 1
    try:
      yield
    finally:
      self._suppress_assertions_depth -= 1

  @contextlib.contextmanager
  def _with_path_condition(self, cond: z3.BoolRef):
    """Context manager to push a path condition and pop it on exit."""
    self.path_conditions.append(cond)
    try:
      yield
    finally:
      self.path_conditions.pop()

  def _traverse_branch(self, block: ir.Block) -> list[Any]:
    """Traverses a block and returns the yielded values."""
    saved_narrowing_len = len(self._asserted_narrowing_guards)
    try:
      for op in block.operations:
        raw_op = cast(
            ir.Operation, op.operation if hasattr(op, 'operation') else op
        )
        if raw_op.name == 'scf.yield':
          return [self.value_map[val] for val in raw_op.operands]
        self.dispatch(raw_op)
      return []
    finally:
      del self._asserted_narrowing_guards[saved_narrowing_len:]

  def get_or_create_constant_int(
      self, operand: ir.Value | z3.ExprRef
  ) -> z3.ExprRef:
    """Returns a shared Z3 optional int variable for `constant_int(operand)`.

    Args:
      operand: Either the caller's MLIR `ir.Value` operand or its evaluated Z3
        expression.

    Returns:
      A Z3 expression of sort `optional<si64>`, shared across calls for the
      same operand and distinct across distinct operands.
    """
    expr = (
        self.value_map.get(operand, operand)
        if not isinstance(operand, z3.AstRef)
        else operand
    )
    key = expr.get_id() if isinstance(expr, z3.AstRef) else expr
    if key not in self.constant_int_map:
      opt_type = types_mod.OptionalType(types_mod.DEFAULT_INT_TYPE)
      opt_sort = domain.get_or_create_sort_for_type(self, opt_type)
      var_name = f'constant_int_{len(self.constant_int_map)}'
      var = z3.Const(var_name, opt_sort)
      self.constant_int_map[key] = var
      self.inputs.append(z3_types.Input(var, opt_type))
      self._constant_operand_sources[var_name] = z3_types.ConstantOperandSource(
          kind=z3_types.ConstantOperandKind.INT,
          member_name=(
              self._operand_member_by_expr_id.get(key)
              if isinstance(key, int)
              else None
          ),
      )
    return self.constant_int_map[key]

  def get_or_create_constant_ints(
      self, operand: ir.Value | z3.ExprRef
  ) -> z3.ExprRef:
    """Returns a shared Z3 optional list variable for `constant_ints(operand)`.

    Mirrors `get_or_create_constant_int`: the constant elements of an operand
    are a verifier input (so both constant and non-constant operands are
    sampled), shared across calls on the same operand. When `operand` has a
    `shape` member and is a ranked tensor whose dimensions are all static
    (`d != DYNAMIC_DIM`), `is_some(c)` is constrained so that
    `Length(val(c)) == prod(shape)` (with empty product `1` for 0-D scalar
    tensors, up to the configured rank bound on `operand` or
    `_MAX_CONSTANT_INTS_STATIC_RANK`); otherwise `c` is unconstrained.

    Args:
      operand: Either the caller's MLIR `ir.Value` operand or its evaluated Z3
        expression.

    Returns:
      A Z3 expression of sort `optional<list<si64>>`, shared across calls for
      the same operand and distinct across distinct operands.
    """
    expr = (
        self.value_map.get(operand, operand)
        if not isinstance(operand, z3.AstRef)
        else operand
    )
    key = expr.get_id() if isinstance(expr, z3.AstRef) else expr
    if key not in self.constant_ints_map:
      opt_type = types_mod.OptionalType(
          types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
      )
      opt_sort = domain.get_or_create_sort_for_type(self, opt_type)
      var_name = f'constant_ints_{len(self.constant_ints_map)}'
      var = z3.Const(var_name, opt_sort)
      member_name = (
          self._operand_member_by_expr_id.get(key)
          if isinstance(key, int)
          else None
      )
      shape_source = utils.unwrap_value_expr(expr)
      if isinstance(shape_source, z3.ExprRef) and hasattr(
          getattr(shape_source.sort(), 'members', None), 'shape'
      ):
        shape_member = getattr(shape_source, 'members').shape
        if isinstance(shape_member, z3.SeqRef):
          shape_seq = shape_member
          ranked_guards = ()
        else:
          shape_seq = opt_sort.val(shape_member)
          ranked_guards = (opt_sort.is_some(shape_member),)

        max_rank = _MAX_CONSTANT_INTS_STATIC_RANK
        if member_name is not None:
          rank_bound = self.bounds.get(f'len({member_name}.shape)')
          if rank_bound is not None:
            max_rank = min(rank_bound, z3_bounds.MAX_GROUND_ELEM_CLAUSES)

        self.solver.add(
            z3.Implies(
                z3.And(
                    opt_sort.is_some(var),
                    *ranked_guards,
                    z3.Length(shape_seq) == 0,
                ),
                z3.Length(opt_sort.val(var)) == 1,
            )
        )

        dims = [utils.seq_nth(shape_seq, i) for i in range(max_rank)]
        for rank in range(1, max_rank + 1):
          rank_dims = dims[:rank]
          num_elements = rank_dims[0]
          for d in rank_dims[1:]:
            num_elements = num_elements * d
          self.solver.add(
              z3.Implies(
                  z3.And(
                      opt_sort.is_some(var),
                      *ranked_guards,
                      z3.Length(shape_seq) == rank,
                      *(d != clover_utils.DYNAMIC_DIM for d in rank_dims),
                  ),
                  z3.Length(opt_sort.val(var)) == num_elements,
              )
          )
      self.constant_ints_map[key] = var
      self.inputs.append(z3_types.Input(var, opt_type))
      self._constant_operand_sources[var_name] = z3_types.ConstantOperandSource(
          kind=z3_types.ConstantOperandKind.INTS,
          member_name=member_name,
      )
    return self.constant_ints_map[key]

  def to_sort_goblin(self) -> builtins.SortGoblin:
    """Returns a SortGoblin with necessary info for builtin evaluation."""
    return builtins.SortGoblin(
        clover_to_z3_sort=self.clover_to_z3_sort,
        opaque_runtime_sort=self.opaque_runtime_sort,
        type_meta_sort=z3_types.TypeMetaSort,
        get_or_create_constant_int=self.get_or_create_constant_int,
        get_or_create_constant_ints=self.get_or_create_constant_ints,
    )

  def _is_site_skipped(self, site_idx: int) -> bool:
    """Returns True if (op_name, site_idx) is in skip_assert_sites."""
    if not self.skip_assert_sites:
      return False
    candidates: list[str] = []
    if self._target_op_name:
      candidates.append(self._target_op_name)
      if '.' in self._target_op_name:
        candidates.append(self._target_op_name.split('.', 1)[-1])
    for cand in candidates:
      if (cand, site_idx) in self.skip_assert_sites:
        return True
    return False

  @emitter_common.register_visitor('clover.assert_')
  def visit_assert(self, op: ir.Operation):
    """Translates `clover.assert_` and harvests sequence length relations."""
    logging.vlog(2, 'visit_assert: %s', op)
    condition = (
        self.value_map.get(op.operands[0])
        if self._suppress_assertions_depth > 0
        else self.value_map[op.operands[0]]
    )
    if isinstance(condition, z3.ExprRef):
      self._asserted_narrowing_guards.append(condition)
    if self._suppress_assertions_depth > 0:
      return
    assert condition is not None
    if self.track_assertions:
      if op not in self._assertion_sites_by_op:
        site_idx = len(self.assertion_sites)
        site = assertions.new_assertion_site(op, site_idx)
        self.assertion_sites.append(site)
        self._assertion_sites_by_op[op] = site
      else:
        site = self._assertion_sites_by_op[op]
        site_idx = site.index

      if self._is_site_skipped(site_idx):
        return

      guard = self._active_path_guard() if self.path_conditions else None
      trace_index = self._assertion_trace_counter
      self._assertion_trace_counter += 1
      site.instances.append(
          assertions.AssertionInstance(
              guard=guard, condition=condition, trace_index=trace_index
          )
      )
      if self._suppress_assertions_depth == 0:
        relations = assertions.harvest_length_relations(condition)
        eff_guard = (
            z3.And(site.switch, guard) if guard is not None else site.switch
        )
        for s1, s2, delta in relations:
          self._conditional_length_relations.append((eff_guard, s1, s2, delta))
    else:
      if op not in self._untracked_assertion_indices:
        site_idx = len(self._untracked_assertion_indices)
        self._untracked_assertion_indices[op] = site_idx
      else:
        site_idx = self._untracked_assertion_indices[op]

      if self._is_site_skipped(site_idx):
        return

      self._add_guarded_constraint(
          condition,
          assert_op=op,
          is_verifier_assert=True,
      )
      if self._suppress_assertions_depth == 0:
        relations = assertions.harvest_length_relations(condition)
        if not self.path_conditions:
          self._length_relations.extend(relations)
        else:
          guard = self._active_path_guard()
          for s1, s2, delta in relations:
            self._conditional_length_relations.append((guard, s1, s2, delta))

  @emitter_common.register_visitor('arith.select')
  def visit_select(self, op: ir.Operation):
    """Translates `arith.select` (from canonicalized `scf.if`s) to `z3.If`."""
    logging.vlog(2, 'visit_select: %s', op)
    cond, true_val, false_val = (
        self.value_map[operand] for operand in op.operands
    )
    self.value_map[op.result] = z3.If(cond, true_val, false_val)

  @emitter_common.register_visitor('scf.for')
  def visit_scf_for(self, op: ir.Operation) -> ir.WalkResult:
    """Translates `scf.for` to Z3 via bounded guarded unrolling."""
    logging.vlog(2, 'visit_scf_for: %s', op)
    lb_z3 = self.value_map[op.operands[0]]
    ub_z3 = self.value_map[op.operands[1]]
    step_z3 = self.value_map[op.operands[2]]
    if not z3.is_int_value(step_z3) or step_z3.as_long() <= 0:
      raise ValueError(
          'scf.for step in Z3 emitter must be a positive integer constant, got'
          f' {step_z3}'
      )
    step_val = step_z3.as_long()
    if z3.is_int_value(lb_z3) and z3.is_int_value(ub_z3):
      const_span = ub_z3.as_long() - lb_z3.as_long()
      const_trips = (
          (const_span + step_val - 1) // step_val if const_span > 0 else 0
      )
      trip_count = z3.IntVal(const_trips)
    else:
      const_trips = None
      span = ub_z3 - lb_z3
      raw_trip_count = utils.floor_div(
          span + (step_val - 1), z3.IntVal(step_val)
      )
      trip_count = z3.If(span > 0, raw_trip_count, z3.IntVal(0))

    first_visit = not self._loop_bounds.is_resolved(op)
    req_bound, is_input_keyed = self._loop_bounds.resolve(
        op, lb_z3, ub_z3, trip_count
    )
    resolved_limit = self._loop_bounds.lookup_bound_limit(
        req_bound.key, self.bounds
    )
    if self._default_bound is not None and resolved_limit is None:
      self.bounds[req_bound.key] = self._default_bound
      self._parsed_bounds[req_bound.key] = z3_bounds.parse_bound_key(
          req_bound.key
      )
      resolved_limit = self._default_bound

    unroll_limit = None if self._collect_bounds_only else resolved_limit
    if unroll_limit is not None and not is_input_keyed:
      self._add_guarded_constraint(trip_count <= unroll_limit)

    body_block = op.regions[0].blocks[0]
    iv_arg = body_block.arguments[0]
    iter_block_args = list(body_block.arguments[1:])
    carried_vals = [self.value_map[arg] for arg in op.operands[3:]]

    def _discover_inner_loop_bounds():
      iv_sym = z3.FreshInt('loop_iv')
      with self._loop_bounds.enclosing_loop(iv_sym, lb_z3, ub_z3):
        with self._suppressing_assertions():
          self.value_map[iv_arg] = iv_sym
          for block_arg, val in zip(iter_block_args, carried_vals):
            self.value_map[block_arg] = val
          self._traverse_branch(body_block)

    # A loop `for iv in range(lb, len(seq), 1)` constrains `trip_count <= K`
    # only under the active `path_conditions`. Record an
    # unconditional bound on `seq` only at the top level (`not
    # self.path_conditions`), where `Length(seq) <= lb + K` holds globally;
    # under a non-empty path condition `P`, record a conditional bound so
    # `domain.list_domain_constraints` emits `Implies(P, <bounded clauses>)`
    # while keeping `Not(P)` sound via a guarded `ForAll`.
    bounds_seq_len = (
        unroll_limit is not None
        and self._suppress_assertions_depth == 0
        and z3.is_app(ub_z3)
        and ub_z3.decl().kind() == z3.Z3_OP_SEQ_LENGTH
        and z3.is_int_value(lb_z3)
        and lb_z3.as_long() >= 0
        and step_val == 1
    )
    if bounds_seq_len:
      seq_bound = lb_z3.as_long() + unroll_limit
      if not self.path_conditions:
        self.record_seq_bound(ub_z3.arg(0), seq_bound)
      else:
        self.record_conditional_seq_bound(
            ub_z3.arg(0), self._active_path_guard(), seq_bound
        )

    if unroll_limit is None or unroll_limit == 0:
      _discover_inner_loop_bounds()
      for result, val in zip(op.results, carried_vals):
        self.value_map[result] = val
      return ir.WalkResult.SKIP

    if first_visit:
      saved_value_map = dict(self.value_map)
      saved_collect = self._collect_bounds_only
      self._collect_bounds_only = True
      try:
        _discover_inner_loop_bounds()
      finally:
        self._collect_bounds_only = saved_collect
        self.value_map = saved_value_map

    for k in range(unroll_limit):
      if const_trips is not None and k >= const_trips:
        break
      active = (
          z3.BoolVal(True)
          if const_trips is not None
          else z3.IntVal(k) < trip_count
      )
      if z3.is_int_value(lb_z3):
        iv_val = z3.IntVal(lb_z3.as_long() + k * step_val)
      else:
        iv_val = lb_z3 if k == 0 else lb_z3 + k * step_val
      self.value_map[iv_arg] = iv_val
      for block_arg, val in zip(iter_block_args, carried_vals):
        self.value_map[block_arg] = val
      if const_trips is not None:
        carried_vals = list(self._traverse_branch(body_block))
      else:
        with self._with_path_condition(active):
          yielded_vals = self._traverse_branch(body_block)
        carried_vals = [
            z3.If(active, yielded_val, old_val)
            for yielded_val, old_val in zip(yielded_vals, carried_vals)
        ]

    for result, val in zip(op.results, carried_vals):
      self.value_map[result] = val

    return ir.WalkResult.SKIP

  @emitter_common.register_visitor('scf.if')
  def visit_scf_if(self, op: ir.Operation) -> ir.WalkResult:
    """Translates scf.if operations to Z3 using path conditions."""
    logging.vlog(2, 'visit_scf_if: %s', op)
    cond = self.value_map[op.operands[0]]

    # Traverse the "then" branch.
    then_block = op.regions[0].blocks[0]
    with self._with_path_condition(cond):
      then_yielded = self._traverse_branch(then_block)

    # Traverse the "else" branch.
    else_yielded = []
    if len(op.regions) > 1 and len(op.regions[1].blocks) > 0:
      else_block = op.regions[1].blocks[0]
      with self._with_path_condition(z3.Not(cond)):
        else_yielded = self._traverse_branch(else_block)
    elif len(op.results) > 0:
      # This is a standard MLIR constraint: if an scf.if returns a value,
      # it MUST have an else branch to yield a value when the condition is
      # false.
      raise ValueError('scf.if with results must have an else branch')

    for i, result in enumerate(op.results):
      then_val = then_yielded[i]
      else_val = else_yielded[i]
      then_delta = utils.extract_additive_delta(then_val, else_val)
      else_delta = (
          None
          if then_delta is not None
          else utils.extract_additive_delta(else_val, then_val)
      )
      if then_delta is not None:
        self.value_map[result] = else_val + z3.If(
            cond, then_delta, z3.IntVal(0)
        )
      elif else_delta is not None:
        self.value_map[result] = then_val + z3.If(
            cond, z3.IntVal(0), else_delta
        )
      elif z3.is_bool(then_val) and z3.is_bool(else_val):
        if z3.is_false(else_val):
          self.value_map[result] = z3.And(cond, then_val)
        elif z3.is_true(then_val):
          self.value_map[result] = z3.Or(cond, else_val)
        elif z3.is_true(else_val):
          self.value_map[result] = z3.Implies(cond, then_val)
        elif z3.is_false(then_val):
          self.value_map[result] = z3.And(z3.Not(cond), else_val)
        else:
          self.value_map[result] = z3.If(cond, then_val, else_val)
      else:
        self.value_map[result] = z3.If(cond, then_val, else_val)

    return ir.WalkResult.SKIP

  @emitter_common.register_visitor('scf.yield')
  def visit_scf_yield(self, op: ir.Operation):
    """Visitor for scf.yield operations (handled in branch traversal)."""
    logging.vlog(2, 'visit_scf_yield: %s', op)
    return ir.WalkResult.ADVANCE

  @emitter_common.register_visitor('func.func')
  def visit_func(self, op: ir.Operation):
    """Visitor for func.func operations."""
    logging.vlog(2, 'visit_func: %s', op)
    # Return without taking action to allow MLIR's walk engine to traverse into
    # the function body and translate its inner operations, without raising an
    # 'unhandled operation' warning for func.func itself.
    return ir.WalkResult.ADVANCE

  @emitter_common.register_visitor('func.return')
  def visit_return(self, op: ir.Operation):
    """Visitor for func.return operations."""
    logging.vlog(2, 'visit_return: %s', op)
    if self.inline_depth > 0:
      if op.operands:
        self.return_value_stack.append(self.value_map[op.operands[0]])
      else:
        self.return_value_stack.append(None)

  @emitter_common.register_visitor('clover.call')
  def visit_call(self, op: ir.Operation):
    """Translates Clover call operations to Z3, supporting inlining."""
    logging.vlog(2, 'visit_call: %s', op)

    callee_name = cast(ir.FlatSymbolRefAttr, op.attributes['callee']).value
    args = [self.value_map[arg] for arg in op.operands]
    if (
        callee_name == 'isinstance'
        and len(args) == 2
        and isinstance(args[1], z3.ExprRef)
        and args[1].sort() == self.type_meta_sort
        and self._contains_tracked_type_meta(args[0], {})
    ):
      isinstance_res = self._eval_isinstance_on_type_meta(
          op, args[0], args[1], {}
      )
      if isinstance_res is not None:
        self.value_map[op.result] = isinstance_res
        return

    builtin_call = builtins.handle_builtin(
        self.to_sort_goblin(), op, args
    )
    if builtin_call is not None:
      self.value_map[op.result] = builtin_call
      return

    func_op = self.function_ops.get(callee_name)
    if not func_op:
      raise ValueError(f'Function {callee_name} not found')

    actual_args = [self.value_map[arg] for arg in op.operands]
    ret_val = self._inline_call(func_op, actual_args, list(op.operands))
    if ret_val is not None:
      self.value_map[op.result] = ret_val

  @emitter_common.register_visitor('clover.cast')
  def visit_cast(self, op: ir.Operation):
    """Translates Clover cast operations to Z3."""
    logging.vlog(2, 'visit_cast: %s', op)
    operand = self.value_map[op.operands[0]]
    result_type = types_mod.parse_clover_type(str(op.result.type))
    if isinstance(result_type, types_mod.IntegerType):
      if operand.sort() != z3.IntSort():
        raise ValueError(
            f'clover.cast to {result_type} requires an integer operand, got'
            f' sort {operand.sort()}'
        )
      self.value_map[op.result] = operand
      return
    if isinstance(result_type, types_mod.ValueType):
      src_type = types_mod.parse_clover_type(str(op.operands[0].type))
      if not isinstance(src_type, types_mod.ValueType):
        raise ValueError(
            f'Unsupported clover.cast from {src_type} to {result_type}'
        )
      self.value_map[op.result] = self._coerce_value_to_type(
          operand, src_type, result_type, strict_struct_source=True
      )
      return
    resolved_dst = self._resolve_clover_type(result_type)
    if isinstance(resolved_dst, types_mod.StructType):
      src_type = types_mod.parse_clover_type(str(op.operands[0].type))
      self.value_map[op.result] = self._coerce_value_to_type(
          operand, src_type, result_type, strict_struct_source=True
      )
      return
    raise ValueError(f'Unsupported clover.cast target type: {result_type}')

  @emitter_common.register_visitor('clover.contains')
  def visit_contains(self, op: ir.Operation):
    """Translates Clover sequence membership (`clover.contains`) to Z3."""
    logging.vlog(2, 'visit_contains: %s', op)
    sequence = self.value_map[op.operands[0]]
    element = self.value_map[op.operands[1]]
    if not isinstance(sequence.sort(), z3.SeqSortRef):
      raise ValueError(
          f'Expected sequence sort for clover.contains, got {sequence.sort()}'
      )
    self.value_map[op.result] = z3.Contains(sequence, z3.Unit(element))

  @emitter_common.register_visitor('clover.unaryop')
  def visit_unaryop(self, op: ir.Operation):
    """Translates Clover unary operations to Z3."""
    logging.vlog(2, 'visit_unaryop: %s', op)
    operand = self.value_map[op.operands[0]]
    kind = clover_attrs.UnaryOpKind(
        cast(ir.IntegerAttr, op.attributes['kind']).value
    )

    if kind == clover_attrs.UnaryOpKind.NOT:
      res = z3.Not(operand)
    elif kind == clover_attrs.UnaryOpKind.NEG:
      res = -operand
    else:
      raise ValueError(f'Unknown unary op kind: {kind}')

    self.value_map[op.result] = res

  def _can_guard_floor_div(self, lhs: Any, rhs: Any) -> bool:
    """Returns whether `lhs // rhs` can use a path-guarded quotient variable."""
    return (
        self._suppress_assertions_depth == 0
        and z3.is_int(lhs)
        and z3.is_int(rhs)
        and not z3.is_int_value(rhs)
    )

  def _emit_floor_div(self, lhs: Any, rhs: Any) -> Any:
    """Translates `lhs // rhs`, guarding symbolic integer division by path.

    For symbolic integer divisors, Z3's built-in `div`/`mod` triggers expensive
    unconditional nonlinear axioms even on inactive branches and out-of-bounds
    unrolled loop iterations. Introducing a memoized quotient variable `q`
    defined by `rhs * q <= lhs < rhs * (q + 1)` (for `rhs > 0`) and
    `rhs * q >= lhs > rhs * (q + 1)` (for `rhs < 0`) under the active path guard
    preserves exact Python floor-division semantics while skipping inactive
    branches completely.

    Args:
      lhs: Dividend expression (Z3 integer/real or Python numeric value).
      rhs: Divisor expression (Z3 integer/real or Python numeric value).

    Returns:
      Z3 expression representing the Python floor quotient `lhs // rhs`.
    """
    if self._can_guard_floor_div(lhs, rhs):
      key = (lhs.get_id(), rhs.get_id())
      q = self._floor_div_vars.get(key)
      if q is None:
        q = z3.FreshInt('fdiv_q')
        self._floor_div_vars[key] = q
        self._expr_dependencies[q.get_id()] = (lhs, rhs)
        pos_def = z3.And(rhs * q <= lhs, lhs < rhs * (q + 1))
        neg_def = z3.And(rhs * q >= lhs, lhs > rhs * (q + 1))
        self._expr_axioms[q.get_id()] = z3.And(
            z3.Implies(rhs > 0, pos_def),
            z3.Implies(rhs < 0, neg_def),
        )
      guard_id = (
          self._active_path_guard().get_id() if self.path_conditions else None
      )
      seen_guards = self._floor_div_guard_ids.setdefault(key, set())
      if None not in seen_guards and guard_id not in seen_guards:
        seen_guards.add(guard_id)
        self._add_guarded_constraint(self._expr_axioms[q.get_id()])
      return q
    return utils.floor_div(lhs, rhs)

  @emitter_common.register_visitor('clover.binop')
  def visit_binop(self, op: ir.Operation):
    """Translates Clover binary operations to Z3."""
    logging.vlog(2, 'visit_binop: %s', op)
    lhs = self.value_map[op.operands[0]]
    rhs = self.value_map[op.operands[1]]
    kind = clover_attrs.BinOpKind(
        cast(ir.IntegerAttr, op.attributes['kind']).value
    )

    if kind == clover_attrs.BinOpKind.ADD:
      if z3.is_int_value(lhs) and lhs.as_long() == 0:
        res = rhs
      elif z3.is_int_value(rhs) and rhs.as_long() == 0:
        res = lhs
      else:
        res = lhs + rhs
    elif kind == clover_attrs.BinOpKind.SUB:
      res = lhs - rhs
    elif kind == clover_attrs.BinOpKind.MUL:
      res = lhs * rhs
    elif kind == clover_attrs.BinOpKind.DIV:
      res = lhs / rhs
    elif kind == clover_attrs.BinOpKind.FLOORDIV:
      res = self._emit_floor_div(lhs, rhs)
    elif kind == clover_attrs.BinOpKind.MOD:
      if self._can_guard_floor_div(lhs, rhs):
        res = lhs - rhs * self._emit_floor_div(lhs, rhs)
      else:
        res = utils.python_mod(lhs, rhs)
    elif kind == clover_attrs.BinOpKind.LOGICAL_AND:
      res = z3.And(lhs, rhs)
    elif kind == clover_attrs.BinOpKind.LOGICAL_OR:
      res = z3.Or(lhs, rhs)
    elif kind in (
        clover_attrs.BinOpKind.BITAND,
        clover_attrs.BinOpKind.BITOR,
        clover_attrs.BinOpKind.BITXOR,
    ):
      # The width and signedness to operate at come from the IR rather than
      # from the operands, which are sortless unbounded `Int`s. `clover.binop`
      # carries `AllTypesMatch`, so the result type is the operand type too.
      res = utils.bitwise(
          kind, lhs, rhs, types_mod.parse_clover_type(str(op.result.type))
      )
    else:
      raise ValueError(f'Unknown binary op kind: {kind}')

    self.value_map[op.result] = res

  @emitter_common.register_visitor('clover.compare')
  def visit_compare(self, op: ir.Operation):
    """Translates Clover comparison operations to Z3."""
    logging.vlog(2, 'visit_compare: %s', op)
    lhs = self.value_map[op.operands[0]]
    rhs = self.value_map[op.operands[1]]
    pred = clover_attrs.ComparePred(
        cast(ir.IntegerAttr, op.attributes['pred']).value
    )

    # Note: these comparisons, despite how the may appear, will be evaluated
    # at sample-generation time, and not right here right now.
    lhs_is_ite = z3.is_app_of(lhs, z3.Z3_OP_ITE)
    rhs_is_ite = z3.is_app_of(rhs, z3.Z3_OP_ITE)
    if pred in (
        clover_attrs.ComparePred.EQ,
        clover_attrs.ComparePred.NE,
    ) and (
        (lhs_is_ite and z3.is_int_value(rhs))
        or (rhs_is_ite and z3.is_int_value(lhs))
    ):
      ite_expr, const_expr = (lhs, rhs) if lhs_is_ite else (rhs, lhs)
      cond = cast(z3.BoolRef, ite_expr.arg(0))
      then_val = ite_expr.arg(1)
      else_val = ite_expr.arg(2)
      if z3.is_int_value(then_val) and z3.is_int_value(else_val):
        t_val = then_val.as_long()
        e_val = else_val.as_long()
        c_val = const_expr.as_long()
        if t_val != e_val:
          is_eq = pred == clover_attrs.ComparePred.EQ
          if c_val == t_val:
            self.value_map[op.result] = cond if is_eq else z3.Not(cond)
            return
          if c_val == e_val:
            self.value_map[op.result] = z3.Not(cond) if is_eq else cond
            return
          self.value_map[op.result] = z3.BoolVal(not is_eq)
          return

    fmt_res = assertions.try_match_format_literal_compare(
        op, pred, self.value_map
    )
    if fmt_res is not None:
      self.value_map[op.result] = fmt_res
      return

    if pred == clover_attrs.ComparePred.EQ:
      res = lhs == rhs
    elif pred == clover_attrs.ComparePred.NE:
      res = lhs != rhs
    elif pred == clover_attrs.ComparePred.LT:
      res = lhs < rhs
    elif pred == clover_attrs.ComparePred.LE:
      res = lhs <= rhs
    elif pred == clover_attrs.ComparePred.GT:
      res = lhs > rhs
    elif pred == clover_attrs.ComparePred.GE:
      res = lhs >= rhs
    else:
      raise ValueError(f'Unknown predicate: {pred}')

    self.value_map[op.result] = res

  @emitter_common.register_visitor('clover.literal')
  def visit_literal(self, op: ir.Operation):
    """Translates Clover literals to Z3."""
    logging.vlog(2, 'visit_literal: %s', op)

    # TODO: Not comprehensive.
    value = op.attributes['value']
    clover_type = types_mod.parse_clover_type(str(op.result.type))
    z3_sort = domain.get_or_create_sort_for_type(self, clover_type)
    if isinstance(clover_type, types_mod.IntegerType):
      value = z3.IntVal(cast(ir.IntegerAttr, value).value)
    elif isinstance(clover_type, types_mod.FloatType):
      value = z3.RealVal(cast(ir.FloatAttr, value).value)
    elif isinstance(clover_type, types_mod.StringType):
      value = z3.StringVal(utils.string_from_attr(op, 'value'))
    elif isinstance(clover_type, types_mod.BoolType):
      value = z3.BoolVal(cast(ir.IntegerAttr, value).value == 1)
    elif isinstance(clover_type, types_mod.OptionalType):
      if isinstance(value, ir.UnitAttr):
        value = z3_sort.none
      else:
        loc = z3_bounds.file_line_col_loc(op.location)
        value = z3.Const(
            f'const_{os.path.basename(loc.filename)}:{loc.start_line}', z3_sort
        )
    elif isinstance(clover_type, types_mod.TypeMetaType):
      represented_type = types_mod.parse_clover_type(
          str(cast(ir.TypeAttr, value).value)
      )
      value = z3_types.clover_metatype_to_z3(
          represented_type, self.name_to_clover_type, self.clover_to_z3_sort
      )

    self.value_map[op.result] = value

  @emitter_common.register_visitor('clover.declare_builtin_type')
  def visit_declare_builtin_type(self, op: ir.Operation):
    """Declares a builtin type in Z3 from its Clover/MLIR declaration."""
    domain.declare_builtin_type(self, op)

  @emitter_common.register_visitor('clover.declare_fn')
  def visit_declare_fn(self, op: ir.Operation):
    logging.vlog(2, 'visit_declare_fn: %s', op)
    # TODO: Needs implementation ~now.

  @emitter_common.register_visitor('clover.declare_enum')
  def visit_declare_enum(self, op: ir.Operation):
    """Declares an enum type in Z3 from its Clover/MLIR declaration."""
    domain.declare_enum_type(self, op)

  @emitter_common.register_visitor('clover.declare_struct')
  def visit_declare_struct(self, op: ir.Operation):
    """Declares a struct type in Z3 and generates sort helpers."""
    domain.declare_struct_type(self, op)

  @emitter_common.register_visitor('clover.format')
  def visit_format(self, op: ir.Operation):
    """Translates clover.format to Z3 (unconstrained string, no constraints)."""
    logging.vlog(2, 'visit_format: %s', op)
    for operand in op.operands:
      _ = self.value_map[operand]
    self.value_map[op.result] = z3.FreshConst(z3.StringSort(), prefix='format')

  _EMPTY_TYPE_META_SEQ = object()

  def _flatten_type_meta_seq(
      self, seq: Any
  ) -> list[z3.ExprRef] | None:
    """Flattens a finite `Empty`/`Unit`/`Concat` sequence into elements."""
    if not isinstance(seq, z3.ExprRef) or not z3.is_app(seq):
      return None
    kind = seq.decl().kind()
    if kind == z3.Z3_OP_SEQ_EMPTY:
      return []
    if kind == z3.Z3_OP_SEQ_UNIT:
      return [seq.arg(0)]
    if kind == z3.Z3_OP_SEQ_CONCAT:
      result: list[z3.ExprRef] = []
      for child in seq.children():
        part = self._flatten_type_meta_seq(child)
        if part is None:
          return None
        result.extend(part)
      return result
    return None

  def _build_seq(
      self, seq_sort: z3.SeqSortRef, elements: list[z3.ExprRef]
  ) -> z3.ExprRef:
    """Builds a Z3 sequence expression from `elements`."""
    if not elements:
      return z3.Empty(seq_sort)
    seq = z3.Unit(elements[-1])
    for elem in reversed(elements[:-1]):
      seq = z3.Concat(z3.Unit(elem), seq)
    return seq

  def _const_seq_bound(
      self, bound: Any, sequence: z3.ExprRef, seq_len: int
  ) -> int | None:
    """Returns a concrete integer slice bound for a known-length sequence."""
    if z3.is_int_value(bound):
      return bound.as_long()
    if (
        z3.is_app_of(bound, z3.Z3_OP_SEQ_LENGTH)
        and bound.arg(0).get_id() == sequence.get_id()
    ):
      return seq_len
    return None

  def _index_type_meta_seq(
      self, sequence: Any, index: Any, memo: dict[int, Any]
  ) -> Any:
    """Indexes a finite `TypeMetaSort` sequence without opaque `seq.nth`."""
    if not isinstance(sequence, z3.ExprRef):
      return None
    seq_id = sequence.get_id()
    if seq_id in memo:
      return memo[seq_id]
    if z3.is_app_of(sequence, z3.Z3_OP_ITE):
      then_val = self._index_type_meta_seq(sequence.arg(1), index, memo)
      else_val = self._index_type_meta_seq(sequence.arg(2), index, memo)
      empty = self._EMPTY_TYPE_META_SEQ
      if then_val is empty and else_val is empty:
        res = empty
      elif then_val is empty and isinstance(else_val, z3.ExprRef):
        res = else_val
      elif else_val is empty and isinstance(then_val, z3.ExprRef):
        res = then_val
      elif isinstance(then_val, z3.ExprRef) and isinstance(
          else_val, z3.ExprRef
      ):
        res = z3.If(sequence.arg(0), then_val, else_val)
      else:
        res = None
      memo[seq_id] = res
      return res
    elements = self._flatten_type_meta_seq(sequence)
    if elements is None:
      memo[seq_id] = None
      return None
    if not elements:
      memo[seq_id] = self._EMPTY_TYPE_META_SEQ
      return self._EMPTY_TYPE_META_SEQ
    if z3.is_int_value(index):
      idx = index.as_long()
      res = elements[idx] if 0 <= idx < len(elements) else elements[-1]
    else:
      res = elements[-1]
      for i in range(len(elements) - 2, -1, -1):
        res = z3.If(index == i, elements[i], res)
    memo[seq_id] = res
    return res

  @emitter_common.register_visitor('clover.get_element')
  def visit_get_element(self, op: ir.Operation):
    """Translates clover.get_element to a Z3 sequence access.

    `SeqRef.__getitem__` is `Z3_mk_seq_nth`, which yields the *element*; this
    z3 build does not export the `z3.Nth` wrapper, and `SeqRef.at` is the
    wrong thing -- it returns a one-element subsequence. Because `Z3_mk_seq_nth`
    is underspecified out of bounds (yielding an unconstrained term), we
    explicitly constrain `0 <= index < Length(sequence)` in `self.solver`,
    guarded by any active path conditions.

    Args:
      op: The `clover.get_element` operation to translate.

    Raises:
      ValueError: If the indexed value is not a sequence.
    """
    logging.vlog(2, 'visit_get_element: %s', op)
    sequence = self.value_map[op.operands[0]]
    if not isinstance(sequence.sort(), z3.SeqSortRef):
      raise ValueError(
          f'Expected a sequence sort to index, got {sequence.sort()}'
      )
    index = self.value_map[op.operands[1]]
    in_bounds = z3.And(index >= 0, index < z3.Length(sequence))
    self._add_guarded_constraint(in_bounds, is_elem_bound=True)
    if sequence.sort().basis() == self.type_meta_sort:
      resolved_elem = self._index_type_meta_seq(sequence, index, {})
      if isinstance(resolved_elem, z3.ExprRef):
        self.value_map[op.result] = resolved_elem
        return
    self.value_map[op.result] = utils.seq_nth(sequence, index)

  @emitter_common.register_visitor('clover.get_global_symbol')
  def visit_get_global_symbol(self, op: ir.Operation):
    """Converts the get_global_symbol operation to a Z3 representation."""
    logging.vlog(2, 'visit_get_global_symbol: %s', op)

    sym_name = cast(ir.FlatSymbolRefAttr, op.attributes['name']).value
    result_type = types_mod.parse_clover_type(str(op.result.type))
    if isinstance(result_type, types_mod.TypeMetaType):
      if sym_name not in self.name_to_clover_type:
        try:
          clover_type = types_mod.parse_clover_type(sym_name)
          self.name_to_clover_type[sym_name] = clover_type
        except ValueError as e:
          raise KeyError(sym_name) from e
      else:
        clover_type = self.name_to_clover_type[sym_name]

      self.value_map[op.result] = z3_types.clover_metatype_to_z3(
          clover_type, self.name_to_clover_type, self.clover_to_z3_sort
      )
    else:
      z3_sort = domain.get_or_create_sort_for_type(self, result_type)
      self.value_map[op.result] = z3.Const(sym_name, z3_sort)

  def _narrow_runtime_candidates(
      self,
      base_val: z3.ExprRef,
      candidates: Sequence[tuple[types_mod.StructType, Any]],
  ) -> list[tuple[types_mod.StructType, Any]]:
    """Filters `candidates` by active `isinstance` path and assert guards."""
    visited: set[int] = set()
    active_atoms: dict[int, z3.ExprRef] = {}
    stack: list[z3.ExprRef] = [
        *self.path_conditions,
        *self._asserted_narrowing_guards,
    ]
    while stack:
      cond = stack.pop()
      cond_id = cond.get_id()
      if cond_id in visited:
        continue
      visited.add(cond_id)
      if z3.is_and(cond):
        stack.extend(cond.children())
      elif z3.is_not(cond):
        inner = cond.arg(0)
        if z3.is_not(inner):
          stack.append(inner.arg(0))
        elif z3.is_or(inner):
          stack.extend(z3.Not(c) for c in inner.children())
        else:
          active_atoms[cond_id] = cond
      else:
        active_atoms[cond_id] = cond
    return [
        (cand, cand_sort)
        for cand, cand_sort in candidates
        if (
            (guard := cand_sort.is_fn(base_val)).get_id() in active_atoms
            and active_atoms[guard.get_id()].eq(guard)
        )
    ]

  def _unwrap_runtime_member_base(
      self, base_val: z3.ExprRef, member_name: str
  ) -> tuple[z3.ExprRef, types_mod.StructType]:
    """Resolves and unwraps a `!clover.runtime_type` base for member access."""
    if base_val.sort() != self.opaque_runtime_sort:
      sort_name = str(base_val.sort().name())
      resolved = self.name_to_clover_type.get(sort_name)
      if isinstance(resolved, types_mod.StructType):
        return base_val, resolved
      raise ValueError(
          f'Cannot resolve struct type for runtime_type sort: {sort_name}'
      )
    candidates: list[tuple[types_mod.StructType, Any]] = []
    for cand in self.name_to_clover_type.values():
      if not (
          isinstance(cand, types_mod.StructType)
          and domain.is_value_struct(cand)
      ):
        continue
      has_member = cand.has_member(member_name) or (
          member_name == 'type' and types_mod.is_shaped_struct(cand)
      )
      if not has_member:
        continue
      cand_sort = self.clover_to_z3_sort.get(cand)
      if cand_sort is not None and hasattr(cand_sort, 'unwrap_fn'):
        candidates.append((cand, cand_sort))
    if not candidates:
      raise ValueError(
          'Unsupported base type for get_instance_member: runtime_type'
          f' (no registered value struct has member {member_name!r})'
      )
    if len(candidates) == 1:
      target_struct, target_sort = candidates[0]
      return target_sort.unwrap_fn(base_val), target_struct
    narrowed = self._narrow_runtime_candidates(base_val, candidates)
    if len(narrowed) == 1:
      target_struct, target_sort = narrowed[0]
      return target_sort.unwrap_fn(base_val), target_struct
    pool = narrowed or candidates
    roots = [
        (cand, cand_sort)
        for cand, cand_sort in pool
        if all(other.is_subtype_of(cand) for other, _ in pool)
    ]
    if len(roots) == 1:
      target_struct, target_sort = roots[0]
      return target_sort.unwrap_fn(base_val), target_struct
    names = ', '.join(sorted(c.mnemonic() for c, _ in candidates))
    raise ValueError(
        f'Ambiguous runtime_type member {member_name!r} across value structs:'
        f' {names}'
    )

  @emitter_common.register_visitor('clover.get_instance_member')
  def visit_get_instance_member(self, op: ir.Operation):
    """Translates get_instance_member op, supporting type unwrapping."""
    logging.vlog(2, 'visit_get_instance_member: %s', op)
    base_val = self.value_map[op.operands[0]]
    parsed_base_type = types_mod.parse_clover_type(str(op.operands[0].type))
    member_name = utils.string_from_attr(op, 'member_name')
    if isinstance(parsed_base_type, types_mod.OptionalType):
      if member_name != 'value':
        raise ValueError(
            f'Unsupported member {member_name} on OptionalType:'
            f' {parsed_base_type}'
        )
      opt_sort = domain.get_or_create_sort_for_type(self, parsed_base_type)
      expected_result_type = types_mod.parse_clover_type(str(op.result.type))
      unwrapped_val = self._coerce_value_to_type(
          opt_sort.val(base_val),
          parsed_base_type.inner_type,
          expected_result_type,
      )
      self.value_map[op.result] = unwrapped_val
      if (
          isinstance(base_val, z3.AstRef)
          and base_val.get_id() in self._operand_member_by_expr_id
          and isinstance(unwrapped_val, z3.AstRef)
      ):
        self._operand_member_by_expr_id[unwrapped_val.get_id()] = (
            self._operand_member_by_expr_id[base_val.get_id()]
        )
      return

    if isinstance(parsed_base_type, types_mod.AttributeType):
      if member_name != 'type':
        raise ValueError(
            f'Unsupported member {member_name} on AttributeType:'
            f' {parsed_base_type}'
        )
      self.value_map[op.result] = self.attr_type_fn(base_val)
      return

    if isinstance(parsed_base_type, types_mod.ValueType):
      if (
          isinstance(base_val, z3.ExprRef)
          and base_val.sort() == z3_types.get_value_sort()
      ):
        if member_name != 'type':
          raise ValueError(
              f'Unsupported member {member_name} on ValueType:'
              f' {parsed_base_type}'
          )
        self.value_map[op.result] = self._mark_scalar_value_type_meta(
            parsed_base_type, self._value_sort_type(base_val)
        )
        return
      wrapped_inner = domain.resolve_wrapped_value_inner(
          self, parsed_base_type.inner_type
      )
      if wrapped_inner is not None:
        base_val = utils.unwrap_value_expr(base_val)
        if member_name == 'type':
          self.value_map[op.result] = self._type_meta_for_wrapped_value(
              base_val, wrapped_inner
          )
          return
        parsed_base_type = wrapped_inner
      else:
        if member_name != 'type':
          raise ValueError(
              f'Unsupported member {member_name} on ValueType:'
              f' {parsed_base_type}'
          )
        self.value_map[op.result] = self._mark_scalar_value_type_meta(
            parsed_base_type, self._value_sort_type(base_val)
        )
        return

    if isinstance(parsed_base_type, types_mod.TypeMetaType) and member_name in (
        'element_type',
        'shape',
    ):
      expected_result_type = types_mod.parse_clover_type(str(op.result.type))
      member_val = self._eval_shaped_member_on_type_meta(
          base_val, member_name, expected_result_type, {}
      )
      if member_val is None:
        raise ValueError(
            f'Cannot resolve shaped value for .{member_name} on TypeMeta'
        )
      self.value_map[op.result] = member_val
      return

    orig_runtime_val: z3.ExprRef | None = None
    if isinstance(parsed_base_type, types_mod.TypeRef):
      refd_type = self.name_to_clover_type[parsed_base_type.name_val]
    elif isinstance(parsed_base_type, types_mod.StructType):
      refd_type = parsed_base_type
    elif isinstance(parsed_base_type, types_mod.AnyType):
      sort_name = str(base_val.sort().name())
      refd_type = self.name_to_clover_type.get(sort_name)
      if refd_type is None:
        raise ValueError(
            f'Cannot resolve struct type for Any sort: {sort_name}'
        )
    elif isinstance(parsed_base_type, types_mod.RuntimeType):
      orig_runtime_val = base_val
      base_val, refd_type = self._unwrap_runtime_member_base(
          base_val, member_name
      )
    else:
      raise ValueError(
          f'Unsupported base type for get_instance_member: {parsed_base_type}'
      )

    # Get the type of the member as declared in the base struct.
    if not isinstance(refd_type, types_mod.StructType):
      raise ValueError(f'Expected StructType, got: {type(refd_type)}')

    if (
        member_name == 'type'
        and types_mod.is_shaped_struct(refd_type)
        and not refd_type.has_member('type')
    ):
      # `t.type` (a shaped value's full MLIR type) is derived from the value.
      # Canonicalize `tensor` through `shaped` when `shaped` is registered so
      # `t.type == as_shaped(t).type` holds identically in Z3 while distinct
      # subtags (`tensor` vs non-tensor `shaped`) remain distinguishable.
      self.value_map[op.result] = self._type_meta_for_wrapped_value(
          orig_runtime_val if orig_runtime_val is not None else base_val,
          (
              types_mod.RuntimeType()
              if orig_runtime_val is not None
              else refd_type
          ),
      )
      return

    declared_member_type = refd_type.get_member(member_name)
    expected_result_type = types_mod.parse_clover_type(str(op.result.type))

    member_val = getattr(base_val.members, member_name)

    if isinstance(
        declared_member_type, types_mod.OptionalType
    ) and not isinstance(expected_result_type, types_mod.OptionalType):
      opt_sort = domain.get_or_create_sort_for_type(self, declared_member_type)
      member_val = opt_sort.val(member_val)
      declared_member_type = declared_member_type.inner_type

    member_val = self._coerce_value_to_type(
        member_val, declared_member_type, expected_result_type
    )
    if (
        member_name == 'element_type'
        and types_mod.is_shaped_struct(refd_type)
    ):
      member_val = self._mark_non_shaped_type_meta(member_val)

    self.value_map[op.result] = member_val
    if (
        isinstance(base_val, z3.AstRef)
        and base_val.get_id() == self._op_instance_expr_id
        and isinstance(member_val, z3.AstRef)
    ):
      self._operand_member_by_expr_id[member_val.get_id()] = member_name

  @emitter_common.register_visitor('clover.get_scoped_member')
  def visit_get_scoped_member(self, op: ir.Operation):
    """Translates clover.get_scoped_member to Z3."""
    logging.vlog(2, 'visit_get_scoped_member: %s', op)

    base_val = self.value_map[op.operands[0]]
    member_name = utils.string_from_attr(op, 'member_name')

    if (
        isinstance(base_val, z3.ExprRef)
        and base_val.sort() == self.type_meta_sort
    ):

      decl_name = base_val.decl().name()
      if decl_name == 'Nominal':
        nominal_id = base_val.children()[0].as_long()
        resolved_sort = None
        for sort in self.clover_to_z3_sort.values():
          if getattr(sort, 'type_id', None) == nominal_id:
            resolved_sort = sort
            break

        if resolved_sort is not None:
          self.value_map[op.result] = getattr(
              resolved_sort.members, member_name
          )
        else:
          raise ValueError(f'Nominal sort with ID {nominal_id} not found.')
      else:
        raise ValueError(
            f'get_scoped_member on non-nominal TypeMeta: {decl_name}'
        )
    else:
      self.value_map[op.result] = getattr(base_val.members, member_name)

  @emitter_common.register_visitor('clover.list')
  def visit_list(self, op: ir.Operation):
    """Translates clover.list to Z3."""
    logging.vlog(2, 'visit_list: %s', op)

    clover_type = types_mod.parse_clover_type(str(op.result.type))
    assert isinstance(clover_type, types_mod.ListType)
    z3_sort = domain.get_or_create_sort_for_type(self, clover_type)

    elements = [self.value_map[operand] for operand in op.operands]
    self.value_map[op.result] = self._build_seq(z3_sort, elements)

  @emitter_common.register_visitor('clover.slice')
  def visit_slice(self, op: ir.Operation):
    """Translates `clover.slice` to a Z3 subsequence extraction (`z3.Extract`).

    Normalizes negative `start`/`stop` indices relative to `z3.Length(sequence)`
    and clamps both endpoints to `[0, z3.Length(sequence)]` (with `stop >=
    start`) to match Python's slice semantics (`sequence[start:stop]`).

    Args:
      op: The `clover.slice` operation to translate.

    Raises:
      ValueError: If the sliced value is not a Z3 sequence.
    """
    logging.vlog(2, 'visit_slice: %s', op)
    sequence = self.value_map[op.operands[0]]
    if not isinstance(sequence.sort(), z3.SeqSortRef):
      raise ValueError(
          f'Expected a sequence sort to slice, got {sequence.sort()}'
      )
    start = self.value_map[op.operands[1]]
    stop = self.value_map[op.operands[2]]
    if sequence.sort().basis() == self.type_meta_sort:
      elems = self._flatten_type_meta_seq(sequence)
      if elems is not None:
        start_i = self._const_seq_bound(start, sequence, len(elems))
        stop_i = self._const_seq_bound(stop, sequence, len(elems))
        if start_i is not None and stop_i is not None:
          self.value_map[op.result] = self._build_seq(
              sequence.sort(), elems[start_i:stop_i]
          )
          return
    n = z3.Length(sequence)
    zero = z3.IntVal(0)
    s_raw = z3.If(start < zero, n + start, start)
    s = z3.If(s_raw < zero, zero, z3.If(s_raw > n, n, s_raw))
    e_raw = z3.If(stop < zero, n + stop, stop)
    e = z3.If(e_raw < s, s, z3.If(e_raw > n, n, e_raw))
    self.value_map[op.result] = z3.Extract(sequence, s, e - s)

  @emitter_common.register_visitor('builtin.module')
  def visit_module(self, op: ir.Operation):
    del op  # Handled via walk into body operations.

  def visit_unhandled(self, op: ir.Operation):
    raise ValueError(f'Unhandled Clover IR op in Z3 emitter: {op.name}')

  def _resolve_clover_type(self, clover_type: types_mod.Type) -> types_mod.Type:
    """Dereferences `TypeRef` if its target is registered."""
    if isinstance(clover_type, types_mod.TypeRef):
      return self.name_to_clover_type.get(clover_type.name_val, clover_type)
    return clover_type
