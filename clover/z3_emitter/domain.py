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
from typing import Any

from absl import logging
from clover import types as types_mod
from clover import utils as clover_utils
from clover.z3_emitter import proxies
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils
from mlir import ir
import z3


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
  struct_members = {}
  z3_members = []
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
    z3_sort = get_or_create_sort_for_type(generator, m_type)
    # Prepend member_ prefix to the members declared inside z3.Datatype to
    # avoid name collisions.
    z3_members.append((utils.clover_to_z3_member_name(m_name), z3_sort))

  clover_type = types_mod.StructType(struct_name, struct_members)
  generator.name_to_clover_type[struct_name] = clover_type

  # TODO: String "mk_" prefix is fragile.
  new_sort = z3.Datatype(struct_name)
  new_sort.declare(f'mk_{struct_name}', *z3_members)
  struct_sort = new_sort.create()

  members = {}
  for m_name in struct_members:
    prefixed_name = utils.clover_to_z3_member_name(m_name)
    accessor_fn = getattr(struct_sort, prefixed_name)
    members[m_name] = accessor_fn

  register_sort(generator, clover_type, struct_sort, members)


def domain_constraints(
    generator: Any,
    expr: Any,
    clover_type: types_mod.Type,
    enclosing_structs: frozenset[str] = frozenset(),
    enclosing_guards: tuple[z3.BoolRef, ...] = (),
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

  Returns:
    The (possibly empty) list of constraints.
  """
  match clover_type:
    case types_mod.AttributeType():
      # An opaque MLIR attribute (`!clover.attribute`) is inspected via
      # `attr_type_fn`, never unwrapped via `sort_tag` into a struct, enum, or
      # builtin sort. Pin `sort_tag` to 0 so `deconstruct_val` never falsely
      # unwraps an attribute into a registered sort.
      return [generator.sort_tag_fn(expr) == 0]
    case types_mod.RuntimeType():
      # An opaque runtime value (`!clover.runtime_type`) may remain untagged
      # (`sort_tag == 0`) or unwrap into any registered value struct;
      # constrain each value-struct candidate under its own `is_` tag and
      # exclude non-value sorts (dialect op structs, enums, and builtin sorts).
      constraints = []
      allowed_tags = [generator.sort_tag_fn(expr) == 0]
      for candidate in generator.name_to_clover_type.values():
        if not isinstance(candidate, types_mod.StructType):
          continue
        sort = generator.clover_to_z3_sort.get(candidate)
        if sort is None or not is_value_struct(candidate):
          continue
        allowed_tags.append(sort.is_fn(expr))
        inner = domain_constraints(
            generator,
            sort.unwrap_fn(expr),
            candidate,
            enclosing_structs,
            enclosing_guards=enclosing_guards + (sort.is_fn(expr),),
        )
        if inner:
          constraints.append(z3.Implies(sort.is_fn(expr), z3.And(*inner)))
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
      for member_name, member_type in clover_type.members.items():
        member = getattr(expr.members, member_name)
        if struct_name == 'tensor' and member_name == 'shape':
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
  elif isinstance(p_type, types_mod.OptionalType):
    sub_sort = get_or_create_sort_for_type(generator, p_type.inner_type)
    # Z3 registers datatypes by name: reusing a name for a differently-typed
    # optional silently redefines every earlier sort of that name.
    new_type = z3.Datatype(str(p_type))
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
  are the plausible targets; dialect op structs (`tfl.TransposeOp`, ...), whose
  names are dialect-qualified (`<dialect>.<Op>`), are not, and following them
  would recurse through every op in the dialect.

  Args:
    struct_type: The struct type to inspect.
  """
  if '.' in struct_type.mnemonic():
    return False

  def is_opaque(member_type: types_mod.Type) -> bool:
    match member_type:
      case types_mod.AttributeType() | types_mod.RuntimeType():
        return True
      case types_mod.ListType():
        return is_opaque(member_type.element_type)
      case types_mod.OptionalType():
        return is_opaque(member_type.inner_type)
      case _:
        return False

  return not any(is_opaque(t) for t in struct_type.members.values())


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


def value_differs_from_model(
    generator: Any,
    expr: Any,
    clover_type: types_mod.Type,
    model: z3.ModelRef,
    enclosing_structs: frozenset[str] = frozenset(),
) -> list[z3.BoolRef]:
  """Returns clauses under which `expr` differs in value from `model`."""
  resolved = clover_type
  while isinstance(resolved, types_mod.TypeRef):
    target = generator.name_to_clover_type.get(resolved.name_val)
    if target is None:
      break
    resolved = target

  if isinstance(resolved, types_mod.AttributeType):
    return []
  if expr.sort() == generator.opaque_runtime_sort or isinstance(
      resolved, types_mod.RuntimeType
  ):
    value_struct_sorts: list[tuple[types_mod.StructType, Any]] = []
    for candidate in generator.name_to_clover_type.values():
      if not isinstance(candidate, types_mod.StructType):
        continue
      r_sort = generator.clover_to_z3_sort.get(candidate)
      if r_sort is None or not is_value_struct(candidate):
        continue
      value_struct_sorts.append((candidate, r_sort))
      if z3.is_true(model.eval(r_sort.is_fn(expr), model_completion=True)):
        return [
            z3.Not(r_sort.is_fn(expr)),
            *value_differs_from_model(
                generator,
                r_sort.unwrap_fn(expr),
                candidate,
                model,
                enclosing_structs,
            ),
        ]
    return [r_sort.is_fn(expr) for _, r_sort in value_struct_sorts]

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
      for member_name, member_type in resolved.members.items():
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
