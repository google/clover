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

"""General utilities for the Z3 emitter without a better home."""

from collections.abc import Callable, Sequence
from typing import Any

from clover import clover_attrs
from clover import types as types_mod
from clover import utils as clover_utils
from clover.z3_emitter import proxies
from clover.z3_emitter import types as z3_types
from mlir import ir
import z3

# Decimal precision used when approximating irrational Z3 `AlgebraicNumRef`s.
_ALGEBRAIC_REAL_PRECISION = 20
_BITWISE_KINDS = (
    clover_attrs.BinOpKind.BITAND,
    clover_attrs.BinOpKind.BITOR,
    clover_attrs.BinOpKind.BITXOR,
)
# Internal Z3 datatype field carrying the runtime concrete struct type ID on
# supertype structs (such as `shaped`) that have declared subtypes (`tensor`).
SUBTAG_Z3_FIELD = '__clover_subtag'


def bitwise(
    kind: clover_attrs.BinOpKind,
    lhs: Any,
    rhs: Any,
    result_type: types_mod.Type,
) -> Any:
  """Lowers `BITAND`, `BITOR`, and `BITXOR` to Z3.

  For `BoolType` (`i1`), bitwise operators coincide with logical `And`, `Or`,
  and `Xor`. For `IntegerType`, Z3 models integers as unbounded `Int`s, so
  operands convert to `BitVec` at the declared `result_type.width`, combine
  bitwise, and convert back via `BV2Int` using the declared signedness (signed
  for `siN` and signless `iN`, unsigned only for `uiN`).

  Args:
    kind: The `clover_attrs.BinOpKind` (`BITAND`, `BITOR`, or `BITXOR`).
    lhs: The left operand, of `Int` or `Bool` sort.
    rhs: The right operand, of `Int` or `Bool` sort.
    result_type: The Clover type declared for the result.

  Returns:
    The combined Z3 expression, of the same sort as the operands.

  Raises:
    ValueError: If `kind` is not a bitwise kind, or if `result_type` is
      neither a bool nor an integer type of known width.
  """
  if kind not in _BITWISE_KINDS:
    raise ValueError(f'Not a bitwise binary op kind: {kind}')

  if isinstance(result_type, types_mod.BoolType):
    if kind == clover_attrs.BinOpKind.BITAND:
      return z3.And(lhs, rhs)
    if kind == clover_attrs.BinOpKind.BITOR:
      return z3.Or(lhs, rhs)
    return z3.Xor(lhs, rhs)

  if (
      not isinstance(result_type, types_mod.IntegerType)
      or result_type.width is None
  ):
    raise ValueError(
        f'Bitwise {kind} needs an integer result type of known width to fix'
        f' the bit width to operate on, but the IR declares {result_type}'
    )

  if kind == clover_attrs.BinOpKind.BITAND:
    fast_res = bitwise_and_integer(lhs, rhs, result_type)
    if fast_res is not None:
      return fast_res

  width = result_type.width
  bv_lhs = z3.Int2BV(lhs, width)
  bv_rhs = z3.Int2BV(rhs, width)
  if kind == clover_attrs.BinOpKind.BITAND:
    combined = bv_lhs & bv_rhs
  elif kind == clover_attrs.BinOpKind.BITOR:
    combined = bv_lhs | bv_rhs
  else:
    combined = bv_lhs ^ bv_rhs

  # Both signed (`siN`) and signless (`iN`) types decode as signed to match C++.
  return z3.BV2Int(combined, is_signed=not result_type.is_unsigned)


def bitwise_and_integer(
    lhs: Any, rhs: Any, result_type: types_mod.IntegerType
) -> Any | None:
  """Lowers constant-mask `BITAND` directly in Z3's `Int` sort when possible.

  Returns `None` when neither operand is a constant integer or when the mask is
  not a zero, single-bit (`1 << bit`), or non-sign low-`k`-bit (`(1 << k) - 1`)
  mask, signaling the caller to fall back to `Int2BV`/`BV2Int`.

  Args:
    lhs: The left `Int` operand.
    rhs: The right `Int` operand.
    result_type: The declared `IntegerType` (must have a non-`None` `width`).

  Returns:
    An `Int`-sort Z3 expression equivalent to the bit-vector `BITAND`, or
    `None` if no `Int`-domain fast path applies.
  """
  if result_type.width is None or not (
      z3.is_int_value(lhs) or z3.is_int_value(rhs)
  ):
    return None

  width = result_type.width
  const_op, var_op = (lhs, rhs) if z3.is_int_value(lhs) else (rhs, lhs)
  mask = const_op.as_long() & ((1 << width) - 1)
  if mask == 0:
    return z3.IntVal(0)
  if mask & (mask - 1) == 0:
    # Single-bit mask (`1 << bit`): extract the `bit`-th two's-complement bit
    # in `Int` arithmetic without crossing `Int2BV`/`BV2Int`. For low bit
    # positions (`bit <= 8`), chain `/ 2` steps so Z3's `q % 2 -> q - 2*(q/2)`
    # rewriter shares the quotient `q / 2` with bit `bit + 1`.
    bit = mask.bit_length() - 1
    if bit <= 8:
      shifted = var_op
      two = z3.IntVal(2)
      for _ in range(bit):
        shifted = shifted / two
    else:
      shifted = var_op / z3.IntVal(1 << bit)
    set_val = (
        -(1 << bit)
        if (bit == width - 1 and not result_type.is_unsigned)
        else (1 << bit)
    )
    return z3.If(
        shifted % z3.IntVal(2) == z3.IntVal(1),
        z3.IntVal(set_val),
        z3.IntVal(0),
    )
  if (mask + 1) & mask == 0:
    # Low-`k`-bit mask (`(1 << k) - 1`): when the sign bit is clear or the
    # result is unsigned, the masked value is the non-negative Euclidean
    # remainder modulo `1 << k`.
    k = mask.bit_length()
    if k < width or result_type.is_unsigned:
      return var_op % z3.IntVal(1 << k)
  return None


def clover_to_z3_member_name(name: str) -> str:
  """Converts a Clover member name to a Z3 member name to avoid collisions."""
  return f'member_{name}'


def is_wrapped_value_sort(sort: Any) -> bool:
  """Returns True if `sort` is a `__clover_value_*` wrapper datatype."""
  return (
      isinstance(sort, z3.DatatypeSortRef)
      and str(sort.name()).startswith(z3_types.VALUE_WRAPPER_PREFIX)
      and sort.num_constructors() == 1
      and sort.constructor(0).arity() == 1
      and str(sort.constructor(0).name()).startswith(
          z3_types.VALUE_WRAPPER_CTOR_PREFIX
      )
  )


def unwrap_value_expr(expr: Any) -> Any:
  """Unwraps a single-constructor `__clover_value_*` wrapper, if present.

  Eagerly beta-reduces `mk_value_*(inner)` constructors so downstream AST-ID
  matching (e.g. in `z3_emitter/bounds.py`) observes the underlying term.
  Non-wrapped expressions (including scalar `__clover_value`) are returned
  unchanged.

  Args:
    expr: Z3 expression or arbitrary Python value to unwrap.

  Returns:
    The inner Z3 expression when `expr` has a `__clover_value_*` wrapper sort,
    or `expr` unchanged otherwise.
  """
  if not isinstance(expr, z3.ExprRef):
    return expr
  sort = expr.sort()
  if is_wrapped_value_sort(sort):
    if z3.is_app(expr) and expr.decl() == sort.constructor(0):
      return expr.arg(0)
    return sort.accessor(0, 0)(expr)
  return expr


def deconstruct_val(
    val: Any,
    model: z3.ModelRef,
    opaque_runtime_sort: Any,
    registered_sorts: list[Any],
    *,
    runtime_value_type_fn: Callable[[Any], Any] | None = None,
) -> Any:
  """Converts a Z3 value into a Python representation (dicts and primitives).

  (Broken out here to keep `Z3InputGenerator` clean; this is a big function!)

  Args:
    val: The Z3 value to deconstruct.
    model: The Z3 model to use for evaluation.
    opaque_runtime_sort: The Z3 sort representing opaque runtime types.
    registered_sorts: A list of registered Z3 sorts.
    runtime_value_type_fn: Optional callback returning the `TypeMetaSort`
      expression (or `None`) for an untagged `opaque_runtime_sort` payload
      inside a `__clover_value_*` wrapper so scalar runtime values decode as
      `{'type': ...}` instead of `'opaque_runtime_type!val!N'`.

  Returns:
    The deconstructed value.
  """
  val = model.eval(val, model_completion=True)
  sort = val.sort()

  if str(sort) == 'TypeMeta':
    decl = val.decl()
    name = decl.name()

    match name:
      case 'Any':
        return 'any'
      case 'Bool':
        return 'bool'
      case 'Complex':
        (elem_val,) = val.children()
        elem_deconstructed = deconstruct_val(
            elem_val,
            model,
            opaque_runtime_sort,
            registered_sorts,
        )
        return f'complex<{elem_deconstructed}>'
      case 'Float':
        (format_val,) = val.children()
        format_name = format_val.decl().name()
        return z3_types.Z3_FORMAT_TO_CLOVER.get(format_name, format_name)
      case 'Integer':
        width_expr, signed_val = val.children()
        width_val = width_expr.as_long()
        signed_name = signed_val.decl().name()
        if signed_name == 'Signed':
          prefix = 'si'
        elif signed_name == 'Unsigned':
          prefix = 'ui'
        else:
          prefix = 'i'
        width_str = '*' if width_val == -1 else str(width_val)
        return f'{prefix}{width_str}'
      case 'List':
        (elem_val,) = val.children()
        elem_deconstructed = deconstruct_val(
            elem_val,
            model,
            opaque_runtime_sort,
            registered_sorts,
        )
        return f'list<{elem_deconstructed}>'
      case 'Nominal':
        (nominal_id_expr,) = val.children()
        nominal_id = nominal_id_expr.as_long()
        for r_sort in registered_sorts:
          if getattr(r_sort, 'type_id', None) == nominal_id:
            return str(r_sort.name())
        return f'unknown_nominal_{nominal_id}'
      case 'NoneType':
        return 'NoneType'
      case 'Quantized':
        storage_val, expressed_val = val.children()
        storage_str = deconstruct_val(
            storage_val, model, opaque_runtime_sort, registered_sorts
        )
        expressed_str = deconstruct_val(
            expressed_val, model, opaque_runtime_sort, registered_sorts
        )
        if storage_str == 'any' and expressed_str == 'any':
          return 'quantized'
        return f'quantized<{storage_str}, {expressed_str}>'
      case 'String':
        return 'str'
      case _:
        raise ValueError(f'Unsupported type meta: {name}')

  if (
      isinstance(sort, z3.DatatypeSortRef)
      and str(sort.name()) == z3_types.VALUE_SORT_NAME
      and sort.num_constructors() == 1
      and str(sort.constructor(0).name()) == z3_types.VALUE_CONSTRUCTOR_NAME
  ):
    inner_val = (
        val.arg(0)
        if z3.is_app(val) and val.decl() == sort.constructor(0)
        else sort.accessor(0, 0)(val)
    )
    return {
        'type': deconstruct_val(
            inner_val,
            model,
            opaque_runtime_sort,
            registered_sorts,
        )
    }

  unwrapped_val = unwrap_value_expr(val)
  if unwrapped_val is not val:
    if (
        runtime_value_type_fn is not None
        and opaque_runtime_sort is not None
        and unwrapped_val.sort() == opaque_runtime_sort
    ):
      eval_inner = model.eval(unwrapped_val, model_completion=True)
      decoded_inner = deconstruct_val(
          eval_inner,
          model,
          opaque_runtime_sort,
          registered_sorts,
          runtime_value_type_fn=runtime_value_type_fn,
      )
      if isinstance(decoded_inner, str) and decoded_inner == str(eval_inner):
        tm_expr = runtime_value_type_fn(eval_inner)
        if tm_expr is not None:
          return {
              'type': deconstruct_val(
                  tm_expr,
                  model,
                  opaque_runtime_sort,
                  registered_sorts,
              )
          }
      return decoded_inner
    return deconstruct_val(
        unwrapped_val,
        model,
        opaque_runtime_sort,
        registered_sorts,
        runtime_value_type_fn=runtime_value_type_fn,
    )

  if sort == opaque_runtime_sort:
    for r_sort in registered_sorts:
      is_fn = getattr(r_sort, 'direct_is_fn', getattr(r_sort, 'is_fn', None))
      unwrap_fn = getattr(r_sort, 'unwrap_fn', None)
      if is_fn is not None and unwrap_fn is not None:
        is_true = model.eval(is_fn(val), model_completion=True)
        if z3.is_true(is_true):
          unwrapped = model.eval(unwrap_fn(val), model_completion=True)
          return deconstruct_val(
              unwrapped,
              model,
              opaque_runtime_sort,
              registered_sorts,
              runtime_value_type_fn=runtime_value_type_fn,
          )
    return str(val)

  if isinstance(sort, z3.DatatypeSortRef):
    decl = val.decl()
    name = decl.name()
    if name == 'none':
      return None
    elif name == 'some':
      return deconstruct_val(
          val.children()[0],
          model,
          opaque_runtime_sort,
          registered_sorts,
          runtime_value_type_fn=runtime_value_type_fn,
      )
    # TODO: Track struct constructors explicitly instead of
    # matching the `mk_` prefix on Z3 datatype constructor names.
    elif name.startswith('mk_'):
      struct_name = name[3:]
      fields = {}
      num_fields = sort.constructor(0).arity()
      for idx in range(num_fields):
        accessor = sort.accessor(0, idx)
        child_val = model.eval(accessor(val), model_completion=True)
        acc_name = accessor.name()
        if acc_name == SUBTAG_Z3_FIELD:
          if z3.is_int_value(child_val):
            subtag_id = child_val.as_long()
            for r_sort in registered_sorts:
              if getattr(r_sort, 'type_id', None) == subtag_id:
                struct_name = str(r_sort.name())
                break
          continue
        field_name = z3_to_clover_member_name(acc_name)
        fields[field_name] = deconstruct_val(
            child_val,
            model,
            opaque_runtime_sort,
            registered_sorts,
            runtime_value_type_fn=runtime_value_type_fn,
        )
      return {struct_name: fields}
    elif decl.arity() == 0:
      return decl.name()

  if isinstance(sort, z3.BoolSortRef):
    return z3.is_true(val)
  elif z3.is_real(val):
    if isinstance(val, z3.RatNumRef):
      return float(val.as_fraction())
    if isinstance(val, z3.AlgebraicNumRef):
      return float(val.approx(_ALGEBRAIC_REAL_PRECISION).as_fraction())
    return 0.0
  elif isinstance(sort, z3.ArithSortRef):
    return val.as_long()
  elif isinstance(sort, z3.SeqSortRef):
    if sort.is_string():
      return val.as_string()
    list_len = model.eval(z3.Length(val), model_completion=True).as_long()
    python_list = []
    for i in range(list_len):
      elem = model.eval(val[i], model_completion=True)
      python_list.append(
          deconstruct_val(
              elem,
              model,
              opaque_runtime_sort,
              registered_sorts,
              runtime_value_type_fn=runtime_value_type_fn,
          )
      )
    return python_list
  else:
    return str(val)


def extract_additive_delta(expr: Any, base: Any) -> z3.ExprRef | None:
  """Returns `delta` if `expr` is structurally `base + delta` for non-zero `base`."""
  if not (z3.is_int(expr) and z3.is_int(base) and z3.is_add(expr)):
    return None
  if z3.is_int_value(base) and base.as_long() == 0:
    return None
  if expr.num_args() == 2 and expr.arg(0).eq(base):
    return expr.arg(1)
  if (
      z3.is_add(base)
      and expr.num_args() == base.num_args() + 1
      and all(expr.arg(j).eq(base.arg(j)) for j in range(base.num_args()))
  ):
    return expr.arg(base.num_args())
  return None


def flatten_conjuncts(guards: Sequence[z3.BoolRef]) -> list[z3.BoolRef]:
  """Flattens `And` nodes across `guards` into deduplicated leaf conjuncts.

  Args:
    guards: Sequence of Z3 boolean guard expressions.

  Returns:
    Deduplicated leaf conjuncts in first-seen order.
  """
  conjuncts: list[z3.BoolRef] = []
  seen: set[int] = set()
  worklist = list(reversed(guards))
  while worklist:
    curr = worklist.pop()
    if z3.is_and(curr):
      worklist.extend(reversed(curr.children()))
    elif curr.get_id() not in seen:
      seen.add(curr.get_id())
      conjuncts.append(curr)
  return conjuncts


def floor_div(lhs: Any, rhs: Any) -> Any:
  """Returns `lhs // rhs` with Python's floor-division semantics.

  Z3's `/` does not floor. On the `Int` sort it is SMT-LIB's Euclidean
  division, whose remainder is always non-negative, so the quotient rounds
  *up* whenever the divisor is negative: `7 div -2 == -3`, but Python's
  `7 // -2 == -4`. On the `Real` sort `/` is exact and does not round at all.

  Args:
    lhs: The dividend, of `Int` or `Real` sort.
    rhs: The divisor, of `Int` or `Real` sort.

  Returns:
    The floored quotient, of the same sort as Python's `//` would produce.
  """
  if z3.is_int(lhs) and z3.is_int(rhs):
    if z3.is_int_value(rhs):
      divisor = rhs.as_long()
      if divisor == 1:
        return lhs
      if divisor > 1:
        return lhs / rhs
    # Euclidean division already floors when the divisor is positive. When it
    # is negative it rounds up instead, so correct by one -- except when the
    # division is exact, where the two agree.
    quotient = lhs / rhs
    return z3.If(z3.And(rhs < 0, lhs % rhs != 0), quotient - 1, quotient)
  # `ToInt` floors, and Python's `//` on floats yields a float, so convert the
  # floored quotient back to a real.
  return z3.ToReal(z3.ToInt(lhs / rhs))


def format_value(val: Any) -> str:
  """Formats the deconstructed values (dicts/primitives) into a readable string."""
  if isinstance(val, dict):
    if len(val) == 1:
      struct_name, fields = list(val.items())[0]
      if isinstance(fields, dict):
        field_strs = []
        for k, v in fields.items():
          if (
              struct_name in ('shaped', 'tensor')
              and k == 'shape'
              and isinstance(v, list)
          ):
            # Spell `kDynamic` as MLIR does (`tensor<?x4xi8>`), not `INT64_MIN`.
            formatted_v = (
                '['
                + ', '.join(
                    clover_utils.DYNAMIC_DIM_MARKER
                    if d == clover_utils.DYNAMIC_DIM
                    else str(d)
                    for d in v
                )
                + ']'
            )
          else:
            formatted_v = format_value(v)
          field_strs.append(f'{k}={formatted_v}')
        return f'{struct_name}({", ".join(field_strs)})'
    formatted_items = []
    for k, v in val.items():
      formatted_items.append(f'{k}: {format_value(v)}')
    return '{' + ', '.join(formatted_items) + '}'
  elif isinstance(val, list):
    return '[' + ', '.join(format_value(v) for v in val) + ']'
  elif isinstance(val, str):
    return f'"{val}"'
  elif val is None:
    return 'None'
  else:
    return str(val)


# Cache of unconstrained fallback constants used by `seq_nth` when indexing a Z3
# sequence. In Z3's sequence theory (`theory_seq`), applying `seq.nth(s, i)` at
# an out-of-bounds index `i` (which happens routinely on inactive iterations of
# unrolled `scf.for` loops when the unroll bound exceeds `Length(s)`) produces
# an underspecified term that can cause `theory_seq::solve_eq` to loop
# indefinitely. `seq_nth` avoids out-of-bounds indexing by appending
# `Unit(sentinel)` to `s` and clamping out-of-bounds indices to `Length(s)`, so
# every `seq.nth` application is strictly in bounds and out-of-bounds accesses
# resolve to this unconstrained sentinel.
#
# Keyed by `(elem_sort.ctx, elem_sort)` so that each `(z3.Context, z3.SortRef)`
# pair shares a single sentinel symbol (and `SortRef.__eq__` is never invoked
# across distinct `z3.Context` instances).
_SEQ_SENTINELS: dict[tuple[z3.Context, z3.SortRef], z3.ExprRef] = {}


def get_seq_sentinel(elem_sort: z3.SortRef) -> z3.ExprRef:
  """Returns the cached unconstrained out-of-bounds sentinel for `elem_sort`.

  Used by `seq_nth` as the trailing padding element in
  `Concat(sequence, Unit(sentinel))` so that out-of-bounds sequence indices
  clamp to an in-bounds index (`Length(sequence)`) backed by an unconstrained
  constant of sort `elem_sort`.

  Args:
    elem_sort: The Z3 element sort (`sequence.sort().basis()`).

  Returns:
    A cached, unconstrained `z3.Const` of sort `elem_sort` in `elem_sort.ctx`.
  """
  key = (elem_sort.ctx, elem_sort)
  if key not in _SEQ_SENTINELS:
    _SEQ_SENTINELS[key] = z3.Const(f'__seq_sentinel_{elem_sort}', elem_sort)
  return _SEQ_SENTINELS[key]


def get_subtag(sort: Any, val: z3.ExprRef) -> z3.ExprRef:
  """Returns the runtime subtag expression for a supertype struct `val`.

  Beta-reduces when `val` is a direct constructor application of `sort` so
  constant subtags (e.g. from upcasting a `tensor` to `shaped`) fold away
  without introducing accessor-of-constructor terms.

  Args:
    sort: The registered supertype `z3.DatatypeSortRef` carrying
      `subtag_accessor`.
    val: A Z3 expression of `sort`.

  Returns:
    The integer Z3 expression representing the runtime concrete type ID.
  """
  return proxies.beta_reduce_accessor(sort, val, sort.subtag_accessor)


def python_mod(lhs: Any, rhs: Any) -> Any:
  """Returns `lhs % rhs` with Python's modulo semantics.

  Z3's `%` on the `Int` sort is SMT-LIB's `mod`, whose result is always
  non-negative: `7 mod -2 == 1`. Python's `%` instead takes the sign of the
  divisor: `7 % -2 == -1`. The `Real` sort has no `%` at all.

  The result is consistent with `_floor_div` by construction, so the Python
  identity `a == (a // b) * b + (a % b)` holds. `z3_emitter_test` proves that
  universally rather than by spot check.

  Args:
    lhs: The dividend, of `Int` or `Real` sort.
    rhs: The divisor, of `Int` or `Real` sort.

  Returns:
    The remainder, of the same sort as Python's `%` would produce.
  """
  if z3.is_int(lhs) and z3.is_int(rhs):
    if z3.is_int_value(rhs):
      divisor = rhs.as_long()
      if divisor == 1:
        return z3.IntVal(0)
      if divisor > 1:
        return lhs % rhs
    # SMT-LIB and Python agree when the divisor is positive. When it is
    # negative they differ by exactly one divisor -- except when the division
    # is exact, where both are zero.
    remainder = lhs % rhs
    return z3.If(z3.And(rhs < 0, remainder != 0), remainder + rhs, remainder)
  # There is no `%` on the `Real` sort, so fall back to the defining identity.
  return lhs - rhs * floor_div(lhs, rhs)


def seq_eq(sequence: Any, elements: Sequence[Any]) -> Any:
  """Asserts that `sequence` is structurally equal to the sequence of `elements`.

  Constructs a direct structural equality:
  - `sequence == z3.Empty(seq_sort)` when `elements` is empty.
  - `sequence == z3.Unit(e0)` when `len(elements) == 1`.
  - `sequence == z3.Concat(*[z3.Unit(e) for e in elements])` when
    `len(elements) > 1`.

  Python `int` or `bool` values in `elements` are automatically converted to
  `z3.IntVal` or `z3.BoolVal` based on the sequence basis sort.

  Structural equality lets Z3's sequence theory unify `sequence` directly with a
  concrete `Concat(Unit(...))` constructor without creating `n` separate
  `seq.nth` terms for `theory_seq::solve_eq` to decompose and ground. Prefer
  `seq_eq` whenever a test or verifier specifies the complete sequence of
  elements (such as a concrete tensor shape `[2, 3]`), and use
  `Length(sequence) == n` with `seq_nth` only for partial index constraints,
  inequalities (`shape[0] >= 1`), or symbolic lengths.

  Args:
    sequence: A Z3 sequence expression.
    elements: A sequence of expressions or Python primitives (int, bool).

  Returns:
    A Z3 boolean equality constraint.
  """
  seq_sort = sequence.sort()
  elem_sort = seq_sort.basis()
  ctx = sequence.ctx

  def to_z3_elem(e: Any) -> Any:
    if isinstance(e, bool):
      return z3.BoolVal(e, ctx=ctx) if elem_sort == z3.BoolSort(ctx) else e
    if isinstance(e, int):
      return z3.IntVal(e, ctx=ctx) if elem_sort == z3.IntSort(ctx) else e
    return e

  wrapped = [to_z3_elem(e) for e in elements]
  if not wrapped:
    return sequence == z3.Empty(seq_sort)
  if len(wrapped) == 1:
    return sequence == z3.Unit(wrapped[0])
  return sequence == z3.Concat(*[z3.Unit(e) for e in wrapped])


def seq_nth(sequence: Any, index: Any) -> Any:
  """Safely returns element at `index` in `sequence`, selecting a sentinel if out of bounds.

  Extends `sequence` with a sentinel element at length `L` and indexes at
  `If(in_bounds, index, L)`. This guarantees all generated `seq.nth`
  applications are strictly in bounds, preventing Z3's sequence theory from
  looping in `theory_seq::solve_eq` when solving constraints on out-of-bounds
  indices in unrolled loops.

  Args:
    sequence: A Z3 sequence expression.
    index: An integer or Z3 integer expression.

  Returns:
    The element at `index`, or an unconstrained sentinel if `index` is out of
    bounds.
  """
  elem_sort = sequence.sort().basis()
  sentinel = get_seq_sentinel(elem_sort)
  index_expr = (
      z3.IntVal(index, ctx=sequence.ctx) if isinstance(index, int) else index
  )
  in_bounds = z3.And(index_expr >= 0, index_expr < z3.Length(sequence))
  ext = z3.Concat(sequence, z3.Unit(sentinel))
  safe_index = z3.If(in_bounds, index_expr, z3.Length(sequence))
  return ext[safe_index]


def set_random_seed(solver: z3.Solver, seed: int) -> None:
  """Configures `solver`'s `random_seed` from an arbitrary-width integer `seed`.

  Z3's `random_seed` parameter is an unsigned 32-bit integer, so wider (such as
  64-bit) or negative Python seeds are folded via `to_z3_uint32_seed` before
  calling `solver.set('random_seed', ...)`.

  Args:
    solver: The Z3 solver to configure.
    seed: Arbitrary Python integer seed.
  """
  solver.set('random_seed', to_z3_uint32_seed(seed))


def set_rlimit(solver: z3.Solver, rlimit: int) -> None:
  """Bounds `solver` by the deterministic resource limit `rlimit`.

  Also turns off Z3's nlsat back end for `solver`, because rlimit-bounded checks
  that reach nlsat can fail spuriously in Z3 4.16:
  `reslimit::push_child` caps nlsat's child resource limit
  (`nla::core::m_nra_lim`) at the parent check's remaining budget, never
  restores it, and does not charge nlsat's work to the parent until it returns.
  When the child limit runs out in polynomial code outside nlsat's `try`, Z3
  raises `Z3Exception('canceled')` from `Solver.check()` although neither the
  rlimit nor any timeout was reached; and once capped, every later nlsat call
  on the solver is starved. Without nlsat, nonlinear integer constraints are
  still handled by the rest of Z3's nla solver (Groebner bases, tangent, order
  and monotonicity lemmas) plus branch-and-bound.

  Args:
    solver: The solver to configure.
    rlimit: The resource limit per `check()`; 0 means unlimited.
  """
  solver.set('rlimit', rlimit)
  solver.set('smt.arith.nl.nra', False)


def string_from_attr(op: ir.Operation, attr_name: str) -> str:
  """Returns the string value of the given attribute, or None if it doesn't exist."""
  return ir.StringAttr(op.attributes[attr_name]).value


def subtag_matches_sort(
    supertype_sort: Any, val: z3.ExprRef, target_sort: Any
) -> z3.BoolRef:
  """Returns the predicate that `val`'s subtag falls in `target_sort`'s subtree.

  Constant-folds when `get_subtag(supertype_sort, val)` is a literal integer
  (for example, after upcasting a concrete subtype to its supertype).

  Args:
    supertype_sort: Registered supertype `z3.DatatypeSortRef` carrying
      `subtag_accessor`.
    val: A Z3 expression of `supertype_sort`.
    target_sort: Registered sort whose `type_id` subtree to match.

  Returns:
    A Z3 boolean expression asserting `val`'s runtime subtag belongs to
    `subtree_type_ids(target_sort)`, or `z3.BoolVal(False)` if empty.
  """
  target_ids = subtree_type_ids(target_sort)
  if not target_ids:
    return z3.BoolVal(False)
  subtag = get_subtag(supertype_sort, val)
  if isinstance(subtag, z3.IntNumRef):
    return z3.BoolVal(subtag.as_long() in target_ids)
  if len(target_ids) == 1:
    return subtag == target_ids[0]
  return z3.Or(*(subtag == tid for tid in target_ids))


def subtree_type_ids(sort: Any) -> tuple[int, ...]:
  """Returns `sort.type_id` followed by all descendant sort type IDs."""
  ids: list[int] = []
  tid = getattr(sort, 'type_id', None)
  if tid is not None:
    ids.append(tid)
  for child in getattr(sort, 'child_sorts', ()):
    ids.extend(subtree_type_ids(child))
  return tuple(ids)


def to_z3_uint32_seed(seed: int) -> int:
  """Maps an arbitrary-width integer seed into Z3's unsigned 32-bit range.

  Values already in `[0, 2**32)` are returned unchanged so existing 32-bit
  seeds keep identical solver behavior. Wider or negative seeds are mixed in
  32-bit chunks so high-order bits still perturb Z3's internal PRNG without
  canceling symmetric bit patterns.

  Args:
    seed: Arbitrary Python integer seed.

  Returns:
    Integer in `[0, 2**32 - 1]` suitable for Z3's `random_seed` parameter.
  """
  uint32_mask = 0xFFFFFFFF
  if 0 <= seed <= uint32_mask:
    return seed
  if seed < 0:
    bit_width = max(64, ((seed.bit_length() + 31) // 32) * 32)
    seed &= (1 << bit_width) - 1
  # Golden-ratio odd multiplier used to mix 32-bit chunks into uint32.
  seed_fold_multiplier = 0x9E3779B1
  folded = 0
  while seed:
    folded = ((folded * seed_fold_multiplier) & uint32_mask) ^ (
        seed & uint32_mask
    )
    seed >>= 32
  return folded


def z3_to_clover_member_name(name: str) -> str:
  """Converts a Z3 member name back to the original Clover member name."""
  if name.startswith('member_'):
    return name[7:]
  return name
