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

"""Z3 sort declaration, registration, and domain constraints for Clover types."""

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any, cast

from absl import logging
from clover import types as types_mod
from clover import utils as clover_utils
from clover.z3_emitter import proxies
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils
from mlir import ir
import z3


@dataclasses.dataclass(frozen=True)
class RuntimeValueVariant:
  """One mutually exclusive concrete tag variant for `opaque_runtime_type`."""

  struct_type: types_mod.StructType
  sort: Any
  is_fn: Callable[[Any], Any]
  unwrap_fn: Callable[[Any], Any]


@dataclasses.dataclass(frozen=True)
class StructHierarchyAnalysis:
  """Pre-scanned struct inheritance relationships for a Clover MLIR module.

  Attributes:
    children_by_parent: Maps each parent struct name to its declared direct
      child struct names.
    runtime_supertype_targets: Supertype struct names (keys of
      `children_by_parent`) that are actively targeted as runtime values or
      direct verifier inputs (e.g. via `isinstance(..., shaped)`, narrowing a
      `RuntimeType` to `shaped`, or declaring a `shaped` verifier parameter / op
      member). Supertypes that only appear as static helper parameter types
      (e.g. `clover.is_ranked(t: shaped)` called with a `tensor`) are excluded
      so existing specs keep their single-tag `RuntimeType` schemas.
    struct_ops: Mapping from declared struct name to its `clover.declare_struct`
      MLIR op, allowing `declare_struct_type` to materialize parents before
      children regardless of module declaration order.
  """

  children_by_parent: dict[str, tuple[str, ...]]
  runtime_supertype_targets: frozenset[str]
  struct_ops: dict[str, ir.Operation] = dataclasses.field(default_factory=dict)


def _mentioned_typeref_names(clover_type: types_mod.Type) -> set[str]:
  """Collects `TypeRef` target names mentioned anywhere inside `clover_type`."""
  match clover_type:
    case types_mod.TypeRef():
      return {clover_type.name_val}
    case types_mod.OptionalType():
      return _mentioned_typeref_names(clover_type.inner_type)
    case types_mod.ListType():
      return _mentioned_typeref_names(clover_type.element_type)
    case types_mod.ValueType():
      return _mentioned_typeref_names(clover_type.inner_type)
    case _:
      return set()


def _op_mentions_supertype_target(
    op: ir.Operation, supertypes: set[str]
) -> set[str]:
  """Returns supertype names targeted as runtime values by `op`."""
  found: set[str] = set()
  op_name = op.name
  if op_name == 'clover.literal' and 'value' in op.attributes:
    res_type = types_mod.parse_clover_type(str(op.result.type))
    if isinstance(res_type, types_mod.TypeMetaType) and isinstance(
        op.attributes['value'], ir.TypeAttr
    ):
      represented = types_mod.parse_clover_type(
          str(ir.TypeAttr(op.attributes['value']).value)
      )
      found.update(_mentioned_typeref_names(represented) & supertypes)
  elif op_name == 'clover.get_global_symbol' and 'name' in op.attributes:
    res_type = types_mod.parse_clover_type(str(op.result.type))
    if isinstance(res_type, types_mod.TypeMetaType):
      sym = cast(ir.FlatSymbolRefAttr, op.attributes['name']).value
      if sym in supertypes:
        found.add(sym)
  elif op_name == 'clover.cast' and op.operands:
    src_type = types_mod.parse_clover_type(str(op.operands[0].type))
    if isinstance(src_type, types_mod.ValueType):
      src_type = src_type.inner_type
    if isinstance(src_type, (types_mod.RuntimeType, types_mod.AnyType)):
      dst_type = types_mod.parse_clover_type(str(op.result.type))
      found.update(_mentioned_typeref_names(dst_type) & supertypes)
  elif op_name == 'clover.get_instance_member' and op.operands:
    dst_type = types_mod.parse_clover_type(str(op.result.type))
    dst_refs = _mentioned_typeref_names(dst_type) & supertypes
    if dst_refs:
      src_type = types_mod.parse_clover_type(str(op.operands[0].type))
      src_refs = _mentioned_typeref_names(src_type)
      found.update(dst_refs - src_refs)
  return found


def analyze_struct_hierarchy(
    module: ir.Module, target_op_name: str | None = None
) -> StructHierarchyAnalysis:
  """Pre-scans `module` for struct parent/child links and active supertypes."""
  children_lists: dict[str, list[str]] = {}
  struct_ops: dict[str, ir.Operation] = {}
  func_ops: dict[str, ir.Operation] = {}
  root_funcs: list[ir.Operation] = []
  top_level_ops: list[ir.Operation] = []

  for op_view in module.body.operations:
    op = op_view.operation if isinstance(op_view, ir.OpView) else op_view
    if op.name == 'clover.declare_struct':
      sym_name = utils.string_from_attr(op, 'sym_name')
      struct_ops[sym_name] = op
      if 'parent' in op.attributes:
        parent_name = utils.string_from_attr(op, 'parent')
        children_lists.setdefault(parent_name, []).append(sym_name)
    elif op.name == 'func.func':
      sym_name = utils.string_from_attr(op, 'sym_name')
      func_ops[sym_name] = op
      if target_op_name is not None and 'clover_base_op' in op.attributes:
        if utils.string_from_attr(op, 'clover_base_op') == target_op_name:
          root_funcs.append(op)
    else:
      top_level_ops.append(op)

  if not children_lists:
    return StructHierarchyAnalysis({}, frozenset(), struct_ops)

  children_by_parent = {
      parent: tuple(children) for parent, children in children_lists.items()
  }
  supertypes = set(children_by_parent)
  runtime_targets: set[str] = set()

  def _scan_struct_members(struct_op: ir.Operation) -> None:
    for member_attr in ir.ArrayAttr(struct_op.attributes['members']):
      member_dict = ir.DictAttr(member_attr)
      m_type = types_mod.parse_clover_type(
          str(ir.TypeAttr(member_dict['type']).value)
      )
      runtime_targets.update(_mentioned_typeref_names(m_type) & supertypes)

  def _scan_func_params(fn_op: ir.Operation) -> None:
    if fn_op.regions and fn_op.regions[0].blocks:
      for arg in fn_op.regions[0].blocks[0].arguments:
        arg_type = types_mod.parse_clover_type(str(arg.type))
        runtime_targets.update(_mentioned_typeref_names(arg_type) & supertypes)

  def _walk_for_targets(
      op: ir.Operation,
      worklist: list[ir.Operation] | None = None,
      visited_funcs: set[str] | None = None,
  ) -> None:
    def _visit(inner_op: ir.Operation | ir.OpView) -> ir.WalkResult:
      raw = inner_op.operation if isinstance(inner_op, ir.OpView) else inner_op
      runtime_targets.update(_op_mentions_supertype_target(raw, supertypes))
      if (
          worklist is not None
          and visited_funcs is not None
          and raw.name == 'clover.call'
          and 'callee' in raw.attributes
      ):
        callee = cast(ir.FlatSymbolRefAttr, raw.attributes['callee']).value
        if callee in func_ops and callee not in visited_funcs:
          worklist.append(func_ops[callee])
      return ir.WalkResult.ADVANCE

    op.walk(_visit, ir.WalkOrder.PRE_ORDER)

  if target_op_name is not None:
    if target_op_name in struct_ops:
      _scan_struct_members(struct_ops[target_op_name])
    visited_funcs: set[str] = set()
    worklist = list(root_funcs)
    for root_fn in root_funcs:
      _scan_func_params(root_fn)
    while worklist:
      fn_op = worklist.pop()
      fn_name = utils.string_from_attr(fn_op, 'sym_name')
      if fn_name in visited_funcs:
        continue
      visited_funcs.add(fn_name)
      _walk_for_targets(fn_op, worklist, visited_funcs)
  else:
    for op in top_level_ops:
      _walk_for_targets(op)
    for fn_op in func_ops.values():
      if (
          'sym_visibility' not in fn_op.attributes
          or utils.string_from_attr(fn_op, 'sym_visibility') != 'private'
      ):
        _scan_func_params(fn_op)
      _walk_for_targets(fn_op)
    for sym_name, struct_op in struct_ops.items():
      if '.' in sym_name:
        _scan_struct_members(struct_op)

  return StructHierarchyAnalysis(
      children_by_parent=children_by_parent,
      runtime_supertype_targets=frozenset(runtime_targets),
      struct_ops=struct_ops,
  )


def cast_struct_value(
    val: Any,
    src_struct: types_mod.StructType,
    src_sort: Any,
    dst_struct: types_mod.StructType,
    dst_sort: Any,
) -> z3.ExprRef:
  """Converts a Z3 struct expression across an inheritance relationship.

  Supports no-op casts (`src_struct == dst_struct`), upcasts
  (`src_struct.is_subtype_of(dst_struct)`), and downcasts
  (`dst_struct.is_subtype_of(src_struct)`).

  Args:
    val: The Z3 expression of `src_sort`.
    src_struct: The source Clover `StructType`.
    src_sort: The registered Z3 sort for `src_struct`.
    dst_struct: The destination Clover `StructType`.
    dst_sort: The registered Z3 sort for `dst_struct`.

  Returns:
    A Z3 expression of `dst_sort`.

  Raises:
    ValueError: If `src_struct` and `dst_struct` are unrelated, or if
      `dst_struct` declares fields absent from `src_struct`.
  """
  if src_struct == dst_struct and val.sort() == dst_sort:
    return val
  is_upcast = src_struct.is_subtype_of(dst_struct)
  is_downcast = dst_struct.is_subtype_of(src_struct)
  if not (is_upcast or is_downcast):
    raise ValueError(
        f'Unsupported clover.cast between unrelated structs: {src_struct} ->'
        f' {dst_struct}'
    )

  dst_members = dst_struct.transitive_members()
  missing = [m for m in dst_members if not src_struct.has_member(m)]
  if missing:
    raise ValueError(
        f'Cannot cast {src_struct.mnemonic()!r} to {dst_struct.mnemonic()!r}:'
        f' missing fields {missing}'
    )

  field_vals: list[Any] = [
      getattr(val.members, m_name) for m_name in dst_members
  ]
  if getattr(dst_sort, 'is_supertype', False):
    if getattr(src_sort, 'is_supertype', False):
      field_vals.append(utils.get_subtag(src_sort, val))
    else:
      field_vals.append(z3.IntVal(src_sort.type_id))

  return dst_sort.constructor(0)(*field_vals)


def _bounded_list_clauses(
    seq: Any,
    element_constraints: Callable[[Any], list[z3.BoolRef]],
    bound: int,
) -> list[z3.BoolRef]:
  """Emits finite ground element-domain clauses for `0 <= k < bound`."""
  clauses: list[z3.BoolRef] = []
  for k in range(bound):
    body = element_constraints(utils.seq_nth(seq, k))
    if body:
      clauses.append(z3.Implies(z3.IntVal(k) < z3.Length(seq), z3.And(*body)))
  return clauses


def _conditional_list_domain_constraints(
    seq: Any,
    element_constraints: Callable[[Any], list[z3.BoolRef]],
    conditional_bounds: Sequence[tuple[z3.BoolRef, int]],
    enclosing_guards: Sequence[z3.BoolRef],
) -> list[z3.BoolRef] | None:
  """Emits path-guarded ground clauses (plus a residual `ForAll` if needed).

  Simplifies each conditional bound's path guard under `enclosing_guards` (which
   already hold wherever the caller asserts the returned constraints). If the
  active guards cover all remaining paths, emits only finite ground clauses up
  to `max(B_i)`; otherwise splits into ground clauses under `covered` and a
  `ForAll` restricted to `Not(covered)`. Returns `None` if no conditional bound
  is reachable under `enclosing_guards`.

  Args:
    seq: The Z3 sequence to constrain.
    element_constraints: Maps an element expression to its constraints.
    conditional_bounds: `(guard, bound)` pairs recorded for `seq`.
    enclosing_guards: Guards under which the caller wraps the returned
      constraints (e.g. `is_some(...)` for an optional sequence).

  Returns:
    The list of domain constraints, or `None` if no conditional bound applies.
  """
  subst_pairs = [
      (g, z3.BoolVal(True)) for g in utils.flatten_conjuncts(enclosing_guards)
  ]
  active_guards: list[z3.BoolRef] = []
  seen_guards: set[int] = set()
  max_bound = 0
  unconditional_from_guard = False
  for raw_cond, c_bound in conditional_bounds:
    if c_bound < 0:
      continue
    cond = (
        z3.simplify(z3.substitute(raw_cond, *subst_pairs))
        if subst_pairs
        else raw_cond
    )
    if z3.is_false(cond):
      continue
    max_bound = max(max_bound, c_bound)
    if z3.is_true(cond):
      unconditional_from_guard = True
    elif cond.get_id() not in seen_guards:
      seen_guards.add(cond.get_id())
      active_guards.append(cond)

  if not unconditional_from_guard and not active_guards:
    return None

  if unconditional_from_guard:
    covered = z3.BoolVal(True)
  elif len(active_guards) > 1:
    covered = z3.Or(*active_guards)
  else:
    covered = active_guards[0]

  all_paths_bounded = unconditional_from_guard
  if not all_paths_bounded:
    check_solver = z3.Solver()
    utils.set_rlimit(check_solver, 100_000)
    for g in enclosing_guards:
      check_solver.add(g)
    check_solver.add(z3.Not(covered))
    all_paths_bounded = check_solver.check() == z3.unsat

  clause_by_index = _bounded_list_clauses(seq, element_constraints, max_bound)
  if all_paths_bounded:
    return clause_by_index

  forall_clauses = _quantified_list_clauses(seq, element_constraints)
  if not forall_clauses:
    return []
  constraints: list[z3.BoolRef] = []
  if clause_by_index:
    constraints.append(z3.Implies(covered, z3.And(*clause_by_index)))
  constraints.append(z3.Implies(z3.Not(covered), forall_clauses[0]))
  return constraints


def _quantified_list_clauses(
    seq: Any,
    element_constraints: Callable[[Any], list[z3.BoolRef]],
) -> list[z3.BoolRef]:
  """Emits a universally quantified element-domain clause over `seq`."""
  index = z3.FreshInt('idx')
  body = element_constraints(seq[index])
  if not body:
    return []
  in_bounds = z3.And(0 <= index, index < z3.Length(seq))
  return [z3.ForAll([index], z3.Implies(in_bounds, z3.And(*body)))]


def _configure_supertype_sort(
    generator: Any, struct_sort: Any, member_names: tuple[str, ...]
) -> None:
  """Attaches supertype subtag metadata and subtype-aware runtime helpers."""
  child_sorts: list[Any] = []
  direct_is_fn = struct_sort.is_fn
  raw_unwrap_fn = struct_sort.unwrap_fn

  struct_sort.is_supertype = True
  struct_sort.child_sorts = child_sorts
  struct_sort.subtag_accessor = getattr(struct_sort, utils.SUBTAG_Z3_FIELD)
  struct_sort.direct_type_id = struct_sort.type_id
  struct_sort.direct_is_fn = direct_is_fn
  struct_sort.raw_unwrap_fn = raw_unwrap_fn

  def _supertype_is_fn(x: Any) -> Any:
    if not child_sorts:
      return direct_is_fn(x)
    return z3.Or(direct_is_fn(x), *(c.is_fn(x) for c in child_sorts))

  def _supertype_unwrap_fn(x: Any) -> Any:
    raw = raw_unwrap_fn(x)
    return struct_sort.constructor(0)(
        *(getattr(raw.members, m) for m in member_names),
        generator.sort_tag_fn(x),
    )

  struct_sort.is_fn = _supertype_is_fn
  struct_sort.unwrap_fn = _supertype_unwrap_fn


def _configure_subtype_sort(
    parent_struct: types_mod.StructType,
    parent_sort: Any,
    struct_name: str,
    struct_sort: Any,
    member_names: tuple[str, ...],
    is_supertype: bool,
) -> None:
  """Links a subtype sort to its parent supertype and shared raw unwrapper."""
  if parent_struct.parent is not None or is_supertype:
    raise ValueError(
        'Z3 emitter only supports single-level struct inheritance:'
        f' {struct_name} -> {parent_struct.mnemonic()}'
    )
  extra_members = [m for m in member_names if not parent_struct.has_member(m)]
  if extra_members:
    raise ValueError(
        f'Subtype struct {struct_name!r} declares fields not on parent'
        f' {parent_struct.mnemonic()!r}: {extra_members}'
    )
  parent_sort.child_sorts.append(struct_sort)

  # Share the parent supertype's uninterpreted `raw_unwrap_fn` so narrowing a
  # `RuntimeType` to either parent or child beta-reduces inherited fields
  # (e.g. `.shape` / `.element_type`) to identical Z3 ASTs.
  def _child_unwrap_fn(
      x: Any,
      p_raw_unwrap: Callable[[Any], Any] = parent_sort.raw_unwrap_fn,
      s_sort: Any = struct_sort,
      m_names: tuple[str, ...] = member_names,
  ) -> Any:
    parent_raw = p_raw_unwrap(x)
    return s_sort.constructor(0)(
        *(getattr(parent_raw.members, m) for m in m_names)
    )

  struct_sort.unwrap_fn = _child_unwrap_fn


def create_enum_sort(
    enum_name: str, enum_values: list[str]
) -> tuple[z3.DatatypeSortRef, dict[str, z3.ExprRef]]:
  """Creates a Z3 datatype sort with nullary constructors for an enum.

  Uses `z3.Datatype` rather than `z3.EnumSort` (`Z3_mk_enumeration_sort`), as
  `Z3_mk_enumeration_sort` raises an exception if the same enum name is
  registered more than once in Z3's global context.

  Args:
    enum_name: The name of the enum sort.
    enum_values: The enum variant names.

  Returns:
    A `(enum_sort, members)` pair mapping each variant name to its constant.
  """
  datatype = z3.Datatype(enum_name)
  for val in enum_values:
    datatype.declare(val)
  enum_sort = datatype.create()
  members = {
      val: enum_sort.constructor(i)() for i, val in enumerate(enum_values)
  }
  return enum_sort, members


def create_sort_helpers(generator: Any, sort: Any) -> None:
  """Creates the helper functions for the given sort."""
  sort_name = str(sort.name())
  unwrap_fn = z3.Function(
      f'unwrap_{sort_name}', generator.opaque_runtime_sort, sort
  )
  type_id = generator.next_sort_id
  generator.next_sort_id += 1
  sort.type_id = type_id
  sort.is_fn = lambda x, tid=type_id: generator.sort_tag_fn(x) == tid
  sort.unwrap_fn = unwrap_fn


def declare_builtin_type(generator: Any, op: ir.Operation) -> None:
  """Declares a builtin type in Z3 from its Clover/MLIR declaration."""
  logging.vlog(2, 'visit_declare_builtin_type: %s', op)

  sym_name = utils.string_from_attr(op, 'sym_name')
  clover_type = types_mod.parse_clover_type(sym_name)

  match clover_type:
    case types_mod.AnyType():
      sort = z3.DeclareSort('any')
    case types_mod.BoolType():
      sort = z3.BoolSort()
    case types_mod.ComplexType():
      sort = z3.DeclareSort(sym_name)
    case types_mod.FloatType():
      sort = z3.RealSort()
    case types_mod.IntegerType():
      sort = z3.IntSort()
    case types_mod.NoneType():
      sort = z3.DeclareSort('none')
    case types_mod.QuantizedType():
      sort = z3.DeclareSort(sym_name)
    case types_mod.StringType():
      sort = z3.StringSort()
    case types_mod.TypeMetaType():
      sort = z3_types.TypeMetaSort
    case _:
      raise ValueError(f'Unsupported builtin type: {sym_name} ({clover_type})')

  generator.name_to_clover_type[sym_name] = clover_type
  register_sort(generator, clover_type, sort)


def declare_enum_type(generator: Any, op: ir.Operation) -> None:
  """Declares an enum type in Z3 from its Clover/MLIR declaration."""
  logging.vlog(2, 'visit_declare_enum: %s', op)
  enum_name = utils.string_from_attr(op, 'sym_name')
  if not enum_name:
    raise ValueError(f'Missing sym_name for declare_enum: {op}')

  enum_values = [
      ir.StringAttr(v).value for v in ir.ArrayAttr(op.attributes['values'])
  ]

  clover_type = types_mod.EnumType(enum_name, enum_values)
  generator.name_to_clover_type[enum_name] = clover_type
  enum_sort, members = create_enum_sort(enum_name, enum_values)
  register_sort(generator, clover_type, enum_sort, members)


def declare_struct_type(generator: Any, op: ir.Operation) -> None:
  """Declares a struct type in Z3 and generates sort helpers."""
  logging.vlog(2, 'visit_declare_struct: %s', op)
  struct_name = utils.string_from_attr(op, 'sym_name')
  predeclared: set[str] | None = getattr(
      generator, '_predeclared_structs', None
  )
  if predeclared is not None and struct_name in predeclared:
    predeclared.discard(struct_name)
    return

  declaring: set[str] = getattr(generator, '_declaring_structs', set())
  declaring.add(struct_name)
  try:
    parent_struct: types_mod.StructType | None = None
    if 'parent' in op.attributes:
      parent_name = utils.string_from_attr(op, 'parent')
      if parent_name in declaring:
        raise ValueError(
            f'Cyclic struct inheritance involving {parent_name!r}.'
        )
      struct_ops: dict[str, ir.Operation] = getattr(generator, 'struct_ops', {})
      if (
          parent_name not in generator.name_to_clover_type
          and parent_name in struct_ops
      ):
        declare_struct_type(generator, struct_ops[parent_name])
        if predeclared is not None:
          predeclared.add(parent_name)
      parent_candidate = generator.name_to_clover_type.get(parent_name)
      if isinstance(parent_candidate, types_mod.StructType):
        parent_struct = parent_candidate

    struct_members: dict[str, types_mod.Type] = {}
    for member_attr in ir.ArrayAttr(op.attributes['members']):
      member_dict = ir.DictAttr(member_attr)
      m_name = ir.StringAttr(member_dict['name']).value
      type_attr = ir.TypeAttr(member_dict['type'])
      m_type = types_mod.parse_clover_type(str(type_attr.value))
      if 'allowed_values' in member_dict:
        allowed = tuple(
            ir.StringAttr(v).value
            for v in ir.ArrayAttr(member_dict['allowed_values'])
        )
        m_type = types_mod.with_string_values(m_type, allowed)
      struct_members[m_name] = m_type

    clover_type = types_mod.StructType(
        struct_name, struct_members, parent=parent_struct
    )
    generator.name_to_clover_type[struct_name] = clover_type

    all_members = clover_type.transitive_members()
    z3_members = []
    for m_name, m_type in all_members.items():
      z3_sort = get_or_create_sort_for_type(generator, m_type)
      # Prepend member_ prefix to the members declared inside z3.Datatype to
      # avoid name collisions.
      z3_members.append((utils.clover_to_z3_member_name(m_name), z3_sort))
  finally:
    declaring.discard(struct_name)

  children_by_parent = getattr(generator, 'struct_children_by_parent', {})
  is_supertype = bool(children_by_parent.get(struct_name))
  if is_supertype:
    z3_members.append((utils.SUBTAG_Z3_FIELD, z3.IntSort()))

  # TODO: String "mk_" prefix is fragile.
  new_sort = z3.Datatype(struct_name)
  new_sort.declare(f'mk_{struct_name}', *z3_members)
  struct_sort = new_sort.create()

  members = {}
  for m_name in all_members:
    prefixed_name = utils.clover_to_z3_member_name(m_name)
    accessor_fn = getattr(struct_sort, prefixed_name)
    members[m_name] = accessor_fn

  register_sort(generator, clover_type, struct_sort, members)
  struct_sort.clover_type = clover_type

  member_names = tuple(all_members)
  if is_supertype:
    _configure_supertype_sort(generator, struct_sort, member_names)

  if parent_struct is not None:
    parent_sort = generator.clover_to_z3_sort.get(parent_struct)
    if parent_sort is not None and getattr(parent_sort, 'is_supertype', False):
      _configure_subtype_sort(
          parent_struct,
          parent_sort,
          struct_name,
          struct_sort,
          member_names,
          is_supertype,
      )


def _value_type_domain_constraints(
    generator: Any,
    expr: Any,
    inner_type: types_mod.Type,
    *,
    _in_compound: bool = False,
) -> list[z3.BoolRef]:
  """Returns Z3 `TypeMetaSort` constraints for a `!clover.value<T>` operand."""
  while isinstance(inner_type, types_mod.TypeRef):
    target = generator.name_to_clover_type.get(inner_type.name_val)
    if target is None:
      break
    inner_type = target
  tm = z3_types.TypeMetaSort
  match inner_type:
    case types_mod.BoolType():
      return [expr == tm.Bool]
    case types_mod.StringType():
      return [expr == tm.String]
    case types_mod.IntegerType(width=width, signed=signed):
      if width is not None:
        if not _in_compound and width == 1 and inner_type.is_signless:
          return [expr == tm.Bool]
        term = z3_types.clover_metatype_to_z3(
            inner_type,
            generator.name_to_clover_type,
            generator.clover_to_z3_sort,
        )
        return [expr == term]
      constraints: list[z3.BoolRef] = [
          tm.is_Integer(expr),
          tm.width(expr) > 0,
      ]
      if signed is None:
        constraints.append(
            tm.signed(expr) != z3_types.signedness_map['AnySign']
        )
        if not _in_compound:
          constraints.append(
              z3.Not(
                  z3.And(
                      tm.width(expr) == 1,
                      tm.signed(expr) == z3_types.signedness_map['Signless'],
                  )
              )
          )
      elif signed:
        constraints.append(tm.signed(expr) == z3_types.signedness_map['Signed'])
      else:
        constraints.append(
            tm.signed(expr) == z3_types.signedness_map['Unsigned']
        )
      return constraints
    case types_mod.FloatType(fmt=fmt):
      if fmt is not None:
        term = z3_types.clover_metatype_to_z3(
            inner_type,
            generator.name_to_clover_type,
            generator.clover_to_z3_sort,
        )
        return [expr == term]
      return [
          tm.is_Float(expr),
          expr != tm.Float(z3_types.float_format_map['ANY']),
      ]
    case types_mod.ComplexType():
      if inner_type.element_type is not None:
        elem_cs = _value_type_domain_constraints(
            generator,
            tm.complex_element_type(expr),
            inner_type.element_type,
            _in_compound=True,
        )
      else:
        elem = tm.complex_element_type(expr)
        elem_cs = [
            z3.Or(
                z3.And(
                    tm.is_Integer(elem),
                    tm.width(elem) > 0,
                    tm.signed(elem) != z3_types.signedness_map['AnySign'],
                ),
                z3.And(
                    tm.is_Float(elem),
                    elem != tm.Float(z3_types.float_format_map['ANY']),
                ),
            )
        ]
      return [tm.is_Complex(expr), *elem_cs]
    case types_mod.QuantizedType():
      cs: list[z3.BoolRef] = [tm.is_Quantized(expr)]
      if inner_type.storage_type is not None:
        cs.extend(
            _value_type_domain_constraints(
                generator,
                tm.storage_type(expr),
                inner_type.storage_type,
                _in_compound=True,
            )
        )
        if (
            isinstance(inner_type.storage_type, types_mod.IntegerType)
            and inner_type.storage_type.width is None
        ):
          cs.append(tm.width(tm.storage_type(expr)) <= 32)
      elif inner_type.expressed_type is not None:
        q_st = tm.storage_type(expr)
        cs.extend([
            tm.is_Integer(q_st),
            tm.width(q_st) > 0,
            tm.width(q_st) <= 32,
            tm.signed(q_st) != z3_types.signedness_map['AnySign'],
        ])
      if inner_type.expressed_type is not None:
        cs.extend(
            _value_type_domain_constraints(
                generator,
                tm.expressed_type(expr),
                inner_type.expressed_type,
                _in_compound=True,
            )
        )
      elif inner_type.storage_type is not None:
        q_ex = tm.expressed_type(expr)
        cs.extend([
            tm.is_Float(q_ex),
            q_ex != tm.Float(z3_types.float_format_map['ANY']),
        ])
      return cs
    case types_mod.RuntimeType() | types_mod.AnyType():
      return []
    case _:
      term = z3_types.clover_metatype_to_z3(
          inner_type,
          generator.name_to_clover_type,
          generator.clover_to_z3_sort,
      )
      return [expr == term]


def _is_opaque_member_type(member_type: types_mod.Type) -> bool:
  """Returns True if `member_type` contains an opaque or SSA value type."""
  match member_type:
    case (
        types_mod.AttributeType()
        | types_mod.RuntimeType()
        | types_mod.ValueType()
    ):
      return True
    case types_mod.ListType():
      return _is_opaque_member_type(member_type.element_type)
    case types_mod.OptionalType():
      return _is_opaque_member_type(member_type.inner_type)
    case _:
      return False


def _struct_op_reaches_shaped(
    struct_ops: dict[str, ir.Operation], name: str
) -> bool:
  """Returns whether `name`'s parent chain reaches `shaped` or `tensor`."""
  curr: str | None = name
  seen: set[str] = set()
  while curr is not None and curr not in seen:
    if curr in ('shaped', 'tensor'):
      return True
    seen.add(curr)
    op = struct_ops.get(curr)
    if op is None or 'parent' not in op.attributes:
      return False
    curr = utils.string_from_attr(op, 'parent')
  return False


def _struct_op_is_value_struct(
    struct_ops: dict[str, ir.Operation], name: str
) -> bool:
  """Matches `is_value_struct` directly on raw `clover.declare_struct` ops."""
  if '.' in name:
    return False
  curr: str | None = name
  seen: set[str] = set()
  seen_members: set[str] = set()
  while curr is not None and curr not in seen:
    seen.add(curr)
    op = struct_ops.get(curr)
    if op is None:
      break
    if 'members' in op.attributes:
      for member_attr in ir.ArrayAttr(op.attributes['members']):
        member_dict = ir.DictAttr(member_attr)
        if 'name' in member_dict:
          m_name = ir.StringAttr(member_dict['name']).value
          if m_name in seen_members:
            continue
          seen_members.add(m_name)
        if 'type' not in member_dict:
          continue
        m_type = types_mod.parse_clover_type(
            str(ir.TypeAttr(member_dict['type']).value)
        )
        if _is_opaque_member_type(m_type):
          return False
    curr = (
        utils.string_from_attr(op, 'parent')
        if 'parent' in op.attributes
        else None
    )
  return True


def _has_declared_value_struct(generator: Any) -> bool:
  """Returns whether `generator` declares any active runtime value struct."""
  if runtime_value_variants(generator):
    return True
  struct_ops = getattr(generator, 'struct_ops', None)
  if not struct_ops:
    return False
  children_by_parent = getattr(generator, 'struct_children_by_parent', {})
  active_supertypes = getattr(
      generator, 'runtime_supertype_targets', frozenset()
  )
  for name in struct_ops:
    if not _struct_op_is_value_struct(struct_ops, name):
      continue
    if children_by_parent.get(name) and name not in active_supertypes:
      continue
    return True
  return False


def resolve_wrapped_value_inner(
    generator: Any, inner_type: types_mod.Type
) -> types_mod.StructType | types_mod.RuntimeType | None:
  """Returns the shaped `StructType` or `RuntimeType` wrapped by `ValueType`.

  Returns `None` for scalar/non-shaped types that use the shared
  `z3_types.get_value_sort()` (`__clover_value`). Shaped structs and
  `RuntimeType` wrap their existing Z3 sorts inside a 1-field
  `__clover_value_<name>` datatype so `TypeMetaSort` stays sequence-free (see
  `docs/DESIGN.md`).

  Args:
    generator: Active `Z3Generator` providing declared struct metadata.
    inner_type: Inner Clover type wrapped by `ValueType`.

  Returns:
    The resolved shaped `StructType` or `RuntimeType`, or `None` for scalar
    `ValueType`s that use `__clover_value`.
  """
  resolved: types_mod.Type = inner_type
  declaring = getattr(generator, '_declaring_structs', set())
  while isinstance(resolved, types_mod.TypeRef):
    if resolved.name_val in declaring:
      return None
    target = generator.name_to_clover_type.get(resolved.name_val)
    if target is None:
      struct_ops = getattr(generator, 'struct_ops', None)
      if (
          struct_ops
          and resolved.name_val in struct_ops
          and _struct_op_reaches_shaped(struct_ops, resolved.name_val)
      ):
        declare_struct_type(generator, struct_ops[resolved.name_val])
        predeclared: set[str] | None = getattr(
            generator, '_predeclared_structs', None
        )
        if predeclared is not None:
          predeclared.add(resolved.name_val)
        target = generator.name_to_clover_type.get(resolved.name_val)
    if target is None:
      return None
    resolved = target
  if isinstance(resolved, types_mod.RuntimeType):
    return resolved if _has_declared_value_struct(generator) else None
  if isinstance(resolved, types_mod.StructType) and types_mod.is_shaped_struct(
      resolved
  ):
    return resolved
  return None


def domain_constraints(
    generator: Any,
    expr: Any,
    clover_type: types_mod.Type,
    enclosing_structs: frozenset[str] = frozenset(),
    enclosing_guards: tuple[z3.BoolRef, ...] = (),
    *,
    constrain_subtag: bool = True,
) -> list[z3.BoolRef]:
  """Returns constraints confining `expr` to the values `clover_type` admits.

  Z3 models every Clover integer as an unbounded `Int` and every list as an
  unbounded `Seq`, so without these a sample can hold values no real input
  could: an `i32` attribute of `2**40`, or a tensor extent of `-3`. MLIR
  rejects such types before any op verifier runs, which is why verifiers
  never check for them -- so the sampler has to impose them itself.

  The constraints hold of the value unconditionally, independent of any path
  condition, so they are safe to assert at the top level.

  Args:
    generator: The active Z3InputGenerator instance.
    expr: The Z3 expression to constrain.
    clover_type: The declared Clover type of `expr`.
    enclosing_structs: Names of the structs currently being constrained,
      guarding against unbounded recursion through self-referential types.
    enclosing_guards: Guards under which the caller wraps the returned
      constraints (for example, `opt_sort.is_some(x.shape)` when constraining an
      optional tensor shape `val(x.shape)` under `Implies(is_some, ...)`).
      Passing these down lets `list_domain_constraints` simplify path-guarded
      sequence bounds assuming `enclosing_guards` are already true, so bounds
      guarded by `if x.shape is not None:` are recognized as covering all active
      paths without emitting a dead `ForAll` fallback for the `Not(is_some)`
      case.
    constrain_subtag: Whether to constrain a supertype struct's internal
      `__clover_subtag` field to valid type IDs in its subtype hierarchy.

  Returns:
    The (possibly empty) list of constraints.
  """
  match clover_type:
    case types_mod.ValueType():
      wrapped_inner = resolve_wrapped_value_inner(
          generator, clover_type.inner_type
      )
      if wrapped_inner is not None:
        val_sort = get_or_create_sort_for_type(generator, clover_type)
        return domain_constraints(
            generator,
            val_sort.inner(expr),
            wrapped_inner,
            enclosing_structs,
            enclosing_guards=enclosing_guards,
            constrain_subtag=constrain_subtag,
        )
      return _value_type_domain_constraints(
          generator,
          z3_types.get_value_sort().type(expr),
          clover_type.inner_type,
      )
    case types_mod.AttributeType():
      # An opaque MLIR attribute (`!clover.attribute`) is inspected via
      # `attr_type_fn`, never unwrapped via `sort_tag` into a struct, enum, or
      # builtin sort. Pin `sort_tag` to 0 so `deconstruct_val` never falsely
      # unwraps an attribute into a registered sort.
      return [generator.sort_tag_fn(expr) == 0]
    case types_mod.RuntimeType():
      # An opaque runtime value (`!clover.runtime_type`) may remain untagged
      # (`sort_tag == 0`) or unwrap into any active concrete value-struct
      # variant; constrain each variant under its mutually exclusive tag and
      # exclude non-value sorts (dialect op structs, enums, and builtin sorts).
      constraints = []
      allowed_tags = [generator.sort_tag_fn(expr) == 0]
      for variant in runtime_value_variants(generator):
        tag_guard = variant.is_fn(expr)
        allowed_tags.append(tag_guard)
        inner = domain_constraints(
            generator,
            variant.unwrap_fn(expr),
            variant.struct_type,
            enclosing_structs,
            enclosing_guards=enclosing_guards + (tag_guard,),
            constrain_subtag=False,
        )
        if inner:
          constraints.append(z3.Implies(tag_guard, z3.And(*inner)))
      constraints.append(z3.Or(*allowed_tags))
      return constraints
    case types_mod.IntegerType():
      bounds = integer_bounds(clover_type)
      if bounds is None or not z3.is_int(expr):
        return []
      low, high = bounds
      return [z3.And(low <= expr, expr <= high)]
    case types_mod.ListType():
      element_type = clover_type.element_type
      bound = getattr(generator, 'get_seq_bound', lambda _: None)(expr)
      conditional_bounds = getattr(
          generator, 'get_conditional_seq_bounds', lambda _: ()
      )(expr)
      return list_domain_constraints(
          expr,
          lambda elem: domain_constraints(
              generator,
              elem,
              element_type,
              enclosing_structs,
              enclosing_guards=enclosing_guards,
          ),
          bound=bound,
          conditional_bounds=conditional_bounds,
          enclosing_guards=enclosing_guards,
      )
    case types_mod.OptionalType():
      # `expr.sort()` returns a fresh wrapper lacking the `val` and `is_some`
      # attributes `Datatype.create()` attaches; the cached sort has them.
      sort = get_or_create_sort_for_type(generator, clover_type)
      constraints = []
      if isinstance(clover_type.inner_type, types_mod.ListType):
        # When bounded ground instantiation replaces `ForAll` on `val(expr)`,
        # Z3 leaves the `val` selector unspecified on `none`, so when
        # `is_some(expr)` is false, `val(expr)` merges with `val(none)` as an
        # unbounded sequence in the E-graph. Pinning `val(none)` to `Empty`
        # collapses inactive `val(expr)` terms without restricting `some(...)`.
        seq_expr = sort.val(expr)
        get_bound = getattr(generator, 'get_seq_bound', lambda _: None)
        get_cond = getattr(
            generator, 'get_conditional_seq_bounds', lambda _: ()
        )
        if (
            get_bound(seq_expr) is not None
            or get_bound(expr) is not None
            or get_cond(seq_expr)
            or get_cond(expr)
        ):
          seq_sort = get_or_create_sort_for_type(
              generator, clover_type.inner_type
          )
          constraints.append(sort.val(sort.none) == z3.Empty(seq_sort))
      inner = domain_constraints(
          generator,
          sort.val(expr),
          clover_type.inner_type,
          enclosing_structs,
          enclosing_guards=enclosing_guards + (sort.is_some(expr),),
      )
      if inner:
        constraints.append(z3.Implies(sort.is_some(expr), z3.And(*inner)))
      return constraints
    case types_mod.StringType():
      if clover_type.values and z3.is_string(expr):
        return [z3.Or(*(expr == z3.StringVal(v) for v in clover_type.values))]
      return []
    case types_mod.StructType():
      struct_name = clover_type.mnemonic()
      if struct_name in enclosing_structs:
        return []
      enclosing_structs = enclosing_structs | {struct_name}
      constraints = []
      struct_sort = generator.clover_to_z3_sort.get(clover_type)
      if (
          constrain_subtag
          and getattr(struct_sort, 'is_supertype', False)
          and utils.subtree_type_ids(struct_sort)
      ):
        constraints.append(
            utils.subtag_matches_sort(struct_sort, expr, struct_sort)
        )
      for member_name, member_type in clover_type.transitive_members().items():
        member = getattr(expr.members, member_name)
        if types_mod.is_shaped_struct(clover_type) and member_name == 'shape':
          # MLIR's `ShapedType` invariant: every extent is non-negative or
          # `kDynamic`. This also bounds extents to `si64` from above.
          dim_constraints = lambda dim: [
              z3.Or(dim >= 0, dim == clover_utils.DYNAMIC_DIM),
              dim < 2**63,
          ]
          if isinstance(member_type, types_mod.OptionalType):
            opt_sort = get_or_create_sort_for_type(generator, member_type)
            shape_seq = opt_sort.val(member)
            bound = getattr(generator, 'get_seq_bound', lambda _: None)(
                shape_seq
            )
            if bound is None:
              bound = getattr(generator, 'get_seq_bound', lambda _: None)(
                  member
              )
            get_cond_bounds = getattr(
                generator, 'get_conditional_seq_bounds', lambda _: ()
            )
            conditional_bounds = list(get_cond_bounds(shape_seq)) + list(
                get_cond_bounds(member)
            )
            if bound is not None or conditional_bounds:
              constraints.append(
                  opt_sort.val(opt_sort.none) == z3.Empty(shape_seq.sort())
              )
            inner = list_domain_constraints(
                shape_seq,
                dim_constraints,
                bound=bound,
                conditional_bounds=conditional_bounds,
                enclosing_guards=enclosing_guards + (opt_sort.is_some(member),),
            )
            if inner:
              constraints.append(
                  z3.Implies(opt_sort.is_some(member), z3.And(*inner))
              )
          else:
            bound = getattr(generator, 'get_seq_bound', lambda _: None)(member)
            conditional_bounds = getattr(
                generator, 'get_conditional_seq_bounds', lambda _: ()
            )(member)
            constraints.extend(
                list_domain_constraints(
                    member,
                    dim_constraints,
                    bound=bound,
                    conditional_bounds=conditional_bounds,
                    enclosing_guards=enclosing_guards,
                )
            )
        else:
          constraints.extend(
              domain_constraints(
                  generator,
                  member,
                  member_type,
                  enclosing_structs,
                  enclosing_guards=enclosing_guards,
              )
          )
      return constraints
    case types_mod.TypeRef():
      resolved = generator.name_to_clover_type.get(clover_type.name_val)
      if resolved is None:
        return []
      return domain_constraints(
          generator,
          expr,
          resolved,
          enclosing_structs,
          enclosing_guards=enclosing_guards,
      )
    case _:
      return []


def get_or_create_sort(generator: Any, type_str: str) -> Any:
  """Returns the Z3 sort for the given type string."""
  parsed_type = types_mod.parse_clover_type(type_str)
  return get_or_create_sort_for_type(generator, parsed_type)


def get_or_create_sort_for_type(generator: Any, p_type: types_mod.Type) -> Any:
  """Returns the Z3 sort for the given Clover Type.

  Args:
    generator: The active Z3InputGenerator instance.
    p_type: The Clover type to get the Z3 sort for.

  Returns:
    The Z3 sort for the given Clover type.
  """
  p_type = types_mod.without_string_values(p_type)
  if p_type in generator.clover_to_z3_sort:
    return generator.clover_to_z3_sort[p_type]

  # TODO: This isn't yet comprehensive...it needs to be.
  if isinstance(p_type, types_mod.BoolType):
    sort = z3.BoolSort()
  elif isinstance(p_type, types_mod.EnumType):
    sort, _ = create_enum_sort(p_type.name(), p_type.values)
  elif isinstance(p_type, types_mod.IntegerType):
    sort = z3.IntSort()
  elif isinstance(p_type, types_mod.FloatType):
    sort = z3.RealSort()
  elif isinstance(p_type, types_mod.StringType):
    sort = z3.StringSort()
  elif isinstance(p_type, types_mod.ListType):
    element_sort = get_or_create_sort_for_type(generator, p_type.element_type)
    sort = z3.SeqSort(element_sort)
  elif isinstance(
      p_type,
      (
          types_mod.RuntimeType,
          types_mod.AttributeType,
      ),
  ):
    sort = generator.opaque_runtime_sort
  elif isinstance(p_type, types_mod.TypeMetaType):
    sort = z3_types.TypeMetaSort
  elif isinstance(p_type, types_mod.ValueType):
    wrapped_inner = resolve_wrapped_value_inner(generator, p_type.inner_type)
    if wrapped_inner is not None:
      canonical_key = types_mod.ValueType(wrapped_inner)
      if canonical_key in generator.clover_to_z3_sort:
        sort = generator.clover_to_z3_sort[canonical_key]
        generator.clover_to_z3_sort[p_type] = sort
        return sort
      inner_sort = get_or_create_sort_for_type(generator, wrapped_inner)
      suffix = wrapped_inner.mnemonic().replace('.', '$')
      sort_name = f'{z3_types.VALUE_WRAPPER_PREFIX}{suffix}'
      ctor_name = f'{z3_types.VALUE_WRAPPER_CTOR_PREFIX}{suffix}'
      wrapper_decl = z3.Datatype(sort_name)
      wrapper_decl.declare(ctor_name, ('inner', inner_sort))
      sort = wrapper_decl.create()
      generator.clover_to_z3_sort[canonical_key] = sort
      generator.clover_to_z3_sort[p_type] = sort
      return sort
    sort = z3_types.get_value_sort()
  elif isinstance(p_type, types_mod.OptionalType):
    sub_sort = get_or_create_sort_for_type(generator, p_type.inner_type)
    # Z3 registers datatypes by name: reusing a name for a differently-typed
    # optional silently redefines every earlier sort of that name. Include
    # `sub_sort` when `ValueType` appears anywhere inside `p_type.inner_type`
    # because `value<runtime_type>` maps to either
    # `__clover_value_runtime_type` or `__clover_value` depending on declared
    # value structs.
    opt_name = (
        f'optional<{sub_sort}>'
        if types_mod.contains_value_type(p_type.inner_type)
        else str(p_type)
    )
    new_type = z3.Datatype(opt_name)
    new_type.declare('none')
    new_type.declare('some', ('val', sub_sort))
    sort = new_type.create()
  elif isinstance(p_type, types_mod.TypeRef):
    if p_type.name_val not in generator.name_to_clover_type:
      raise ValueError(f"Referenced type '{p_type.name_val}' was not declared.")
    resolved_type = generator.name_to_clover_type[p_type.name_val]
    sort = get_or_create_sort_for_type(generator, resolved_type)
    generator.clover_to_z3_sort[p_type] = sort
    return sort
  else:
    raise ValueError(f'Unsupported type: {p_type}')

  generator.clover_to_z3_sort[p_type] = sort
  return sort


def integer_bounds(int_type: types_mod.IntegerType) -> tuple[int, int] | None:
  """Returns the inclusive `(min, max)` range of values `int_type` can hold.

  Signless (`iN`) types take the signed range, matching the C++ emitter (which
  lowers them to `intN_t`) and `_bitwise` (which decodes them as signed).

  Args:
    int_type: The integer type to bound.

  Returns:
    The inclusive range, or None if `int_type` has no fixed width (`int<*>`).
  """
  if int_type.width is None:
    return None
  if int_type.is_unsigned:
    return 0, (1 << int_type.width) - 1
  return -(1 << (int_type.width - 1)), (1 << (int_type.width - 1)) - 1


def is_value_struct(struct_type: types_mod.StructType) -> bool:
  """Returns True if `struct_type` is a non-op value struct with no opaque members.

  An opaque (`!clover.runtime_type` or `!clover.attribute`) value can be
  unwrapped to any registered value struct sort. Value structs such as `tensor`
  and `shaped` are the plausible targets; dialect op structs
  (`tfl.TransposeOp`, ...), whose names are dialect-qualified
  (`<dialect>.<Op>`), are not, and following them would recurse through every op
  in the dialect.

  Args:
    struct_type: The struct type to inspect.
  """
  if '.' in struct_type.mnemonic():
    return False

  return not any(
      _is_opaque_member_type(t)
      for t in struct_type.transitive_members().values()
  )


def list_domain_constraints(
    seq: Any,
    element_constraints: Callable[[Any], list[z3.BoolRef]],
    bound: int | None = None,
    conditional_bounds: Sequence[tuple[z3.BoolRef, int]] = (),
    enclosing_guards: Sequence[z3.BoolRef] = (),
) -> list[z3.BoolRef]:
  """Returns constraints applying `element_constraints` to every element.

  When an unconditional `bound` is known, emits finite ground clauses for
  `0 <= k < bound`. When `bound` is None but `conditional_bounds` provides
  path-guarded upper bounds `(P_i, B_i)`:
  * If `Or(P_1, ..., P_m)` covers all paths under `enclosing_guards`, derives
    the top-level bound `max(B_i)` and emits only finite ground clauses.
  * Otherwise, emits `Implies(P, <bounded clauses>)` together with a `ForAll`
    restricted to `Not(P)`.

  Args:
    seq: The Z3 sequence to constrain.
    element_constraints: Maps an element expression to its constraints.
    bound: Optional upper bound on sequence length for ground instantiation.
    conditional_bounds: Optional `(guard, bound)` pairs for path-guarded bounds.
    enclosing_guards: Optional guards under which the returned constraints are
      asserted by the caller (e.g. `is_some(...)` on an enclosing optional).

  Returns:
    Constraints over the elements of `seq`, or an empty list if elements are
    unconstrained.
  """
  if bound is not None:
    return _bounded_list_clauses(seq, element_constraints, bound)
  if conditional_bounds:
    guarded = _conditional_list_domain_constraints(
        seq, element_constraints, conditional_bounds, enclosing_guards
    )
    if guarded is not None:
      return guarded
  return _quantified_list_clauses(seq, element_constraints)


def register_sort(
    generator: Any,
    clover_type: types_mod.Type,
    sort: Any,
    members: dict[str, Any] | None = None,
) -> None:
  """Registers a sort in the generator cache and proxy registry."""
  generator.clover_to_z3_sort[clover_type] = sort
  create_sort_helpers(generator, sort)
  if members:
    proxies.register_sort_members(sort, members)


def runtime_value_variants(generator: Any) -> list[RuntimeValueVariant]:
  """Returns mutually exclusive concrete runtime tag variants for `generator`.

  Leaf value structs (e.g. `tensor`) are always included. Supertype value
  structs (e.g. `shaped`, which has child `tensor`) are included using their
  direct non-subtype tag (`direct_is_fn` / `raw_unwrap_fn`) only when the
  module actively targets that supertype at runtime (see
  `analyze_struct_hierarchy`).

  Args:
    generator: The active `Z3InputGenerator` instance.

  Returns:
    Concrete `RuntimeValueVariant` descriptors ordered by struct name.
  """
  active_supertypes = getattr(
      generator, 'runtime_supertype_targets', frozenset()
  )
  variants: list[RuntimeValueVariant] = []
  for name in sorted(generator.name_to_clover_type):
    candidate = generator.name_to_clover_type[name]
    if not (
        isinstance(candidate, types_mod.StructType)
        and is_value_struct(candidate)
    ):
      continue
    r_sort = generator.clover_to_z3_sort.get(candidate)
    if (
        r_sort is None
        or not hasattr(r_sort, 'is_fn')
        or not hasattr(r_sort, 'unwrap_fn')
    ):
      continue
    if getattr(r_sort, 'is_supertype', False):
      if candidate.mnemonic() not in active_supertypes:
        continue
      is_fn, unwrap_fn = r_sort.direct_is_fn, r_sort.raw_unwrap_fn
    else:
      is_fn, unwrap_fn = r_sort.is_fn, r_sort.unwrap_fn
    variants.append(
        RuntimeValueVariant(
            struct_type=candidate,
            sort=r_sort,
            is_fn=is_fn,
            unwrap_fn=unwrap_fn,
        )
    )
  return variants


def value_differs_from_model(
    generator: Any,
    expr: Any,
    clover_type: types_mod.Type,
    model: z3.ModelRef,
    enclosing_structs: frozenset[str] = frozenset(),
    *,
    include_subtag: bool = True,
) -> list[z3.BoolRef]:
  """Returns clauses under which `expr` differs in value from `model`."""
  resolved = clover_type
  while isinstance(resolved, types_mod.TypeRef):
    target = generator.name_to_clover_type.get(resolved.name_val)
    if target is None:
      break
    resolved = target

  if isinstance(resolved, types_mod.ValueType):
    wrapped_inner = resolve_wrapped_value_inner(generator, resolved.inner_type)
    if wrapped_inner is not None:
      val_sort = get_or_create_sort_for_type(generator, resolved)
      inner_expr = val_sort.inner(expr)
      clauses = value_differs_from_model(
          generator,
          inner_expr,
          wrapped_inner,
          model,
          enclosing_structs,
          include_subtag=include_subtag,
      )
      if isinstance(wrapped_inner, types_mod.RuntimeType) and z3.is_true(
          model.eval(
              generator.sort_tag_fn(inner_expr) == 0, model_completion=True
          )
      ):
        lookup = getattr(generator, 'wrapped_runtime_type_meta', None)
        if lookup is not None:
          tm_expr = lookup(
              inner_expr, create_if_missing=False, emit_axiom=False
          )
          if tm_expr is not None:
            clauses.append(
                tm_expr != model.eval(tm_expr, model_completion=True)
            )
      return clauses
    return [expr != model.eval(expr, model_completion=True)]
  if isinstance(resolved, types_mod.AttributeType):
    return []
  if expr.sort() == generator.opaque_runtime_sort or isinstance(
      resolved, types_mod.RuntimeType
  ):
    variants = runtime_value_variants(generator)
    for variant in variants:
      if z3.is_true(model.eval(variant.is_fn(expr), model_completion=True)):
        return [
            z3.Not(variant.is_fn(expr)),
            *value_differs_from_model(
                generator,
                variant.unwrap_fn(expr),
                variant.struct_type,
                model,
                enclosing_structs,
                include_subtag=False,
            ),
        ]
    return [variant.is_fn(expr) for variant in variants]

  match resolved:
    case types_mod.ListType():
      len_val = model.eval(z3.Length(expr), model_completion=True)
      if not z3.is_int_value(len_val):
        return [expr != model.eval(expr, model_completion=True)]
      list_len = len_val.as_long()
      clauses: list[z3.BoolRef] = [z3.Length(expr) != list_len]
      for i in range(list_len):
        clauses.extend(
            value_differs_from_model(
                generator,
                utils.seq_nth(expr, i),
                resolved.element_type,
                model,
                enclosing_structs,
            )
        )
      return clauses
    case types_mod.OptionalType():
      opt_sort = get_or_create_sort_for_type(generator, resolved)
      if z3.is_true(model.eval(opt_sort.is_some(expr), model_completion=True)):
        return [
            z3.Not(opt_sort.is_some(expr)),
            *value_differs_from_model(
                generator,
                opt_sort.val(expr),
                resolved.inner_type,
                model,
                enclosing_structs,
            ),
        ]
      return [opt_sort.is_some(expr)]
    case types_mod.StructType():
      struct_name = resolved.mnemonic()
      if struct_name in enclosing_structs:
        return []
      next_enclosing = enclosing_structs | {struct_name}
      clauses: list[z3.BoolRef] = []
      struct_sort = generator.clover_to_z3_sort.get(resolved)
      if include_subtag and getattr(struct_sort, 'is_supertype', False):
        subtag_expr = utils.get_subtag(struct_sort, expr)
        clauses.append(
            subtag_expr != model.eval(subtag_expr, model_completion=True)
        )
      for member_name, member_type in resolved.transitive_members().items():
        member_expr = getattr(expr.members, member_name)
        clauses.extend(
            value_differs_from_model(
                generator,
                member_expr,
                member_type,
                model,
                next_enclosing,
            )
        )
      return clauses
    case _:
      return [expr != model.eval(expr, model_completion=True)]
