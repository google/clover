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

"""Compile-time unrolling of Clover constructs into flat Clover IR.

Several Clover DSL constructs have no direct representation in Clover IR and
are instead expanded by the frontend into the primitive ops the backends
already understand. `in`/`not in` established the pattern (an OR-chain of
`clover.compare`s); this module is where the rest of that machinery lives, so
that `cloverc_lib.py` keeps only thin visitor methods and the emitters need no
changes at all.
"""

import ast
from collections.abc import Sequence
from typing import Any, cast

from clover import clover_attrs
from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import ast_utils
from mlir import ir

# The value a boolean reduction takes over an empty sequence. `all([])` is
# vacuously `True` and `any([])` is vacuously `False`, matching Python.
VACUOUS_RESULT: dict[clover_attrs.BinOpKind, bool] = {
    clover_attrs.BinOpKind.LOGICAL_AND: True,
    clover_attrs.BinOpKind.LOGICAL_OR: False,
}


def emit_pow(converter: Any, node: ast.BinOp) -> None:
  """Compiles `base ** exponent` by unrolling it into multiplications.

  `clover.binop` intentionally has no `POW` variant because neither backend
  can lower a general `pow` op soundly:

  * Calling `std::pow` in C++ returns a `double` that is narrowed back into an
    `int64_t`, turning `2 ** -1` into `0` and losing precision above 2**53.
  * Z3's `**` on two `Int`s produces a value of the *Real* sort, even when the
    IR declares `si64`. `2 ** -1` is then the real `0.5`, which makes every
    integer equality assertion over it unsatisfiable.
  * Python's own `**` changes the result *type* for a negative exponent
    (`2 ** -1 == 0.5`), which Clover cannot express at all: `visit_BinOp`
    types the result as the operand type, and there are no float literals.

  Unrolling a compile-time-constant, non-negative exponent into a chain of
  `clover.binop{MUL}` sidesteps all three: it is exact in both backends by
  construction and needs no emitter changes. Exponents outside that domain
  are rejected rather than silently mislowered. This mirrors the frontend
  unrolling already used for `in` and for n-ary `and`/`or`.

  Args:
    converter: The active CloverConverter instance.
    node: The `ast.BinOp` whose operator is `ast.Pow`.

  Raises:
    ValueError: If the exponent is not a non-negative compile-time constant.
  """
  loc = converter._get_location(node)
  exponent = ast_utils.get_constant_int_value(node.right)
  if exponent is None:
    try:
      resolved_exp = converter._visit_node(node.right)
    except ValueError:
      resolved_exp = None
    if (
        resolved_exp is not None
        and resolved_exp.is_constant
        and isinstance(resolved_exp.constant_value, int)
        and not isinstance(resolved_exp.constant_value, bool)
    ):
      exponent = resolved_exp.constant_value
  if exponent is None:
    raise ValueError(
        'Exponentiation requires a compile-time constant exponent, because'
        ' `**` is unrolled into multiplications in the frontend; neither'
        f' backend can lower a runtime exponent soundly @ {loc}'
    )
  if exponent < 0:
    raise ValueError(
        f'Exponentiation with a negative exponent ({exponent}) is not'
        ' supported: Python returns a float there (`2 ** -1 == 0.5`), which'
        f' Clover has no way to represent @ {loc}'
    )

  resolved_base = converter._visit_node(node.left)
  base_type = resolved_base.type
  if base_type.is_unresolved():
    raise ValueError(f'Cannot infer the type of the base of `**` @ {loc}')
  # `**` lowers to `clover.binop{MUL}`, which accepts only non-bool integers
  # and floats.
  if not isinstance(base_type, (types_mod.IntegerType, types_mod.FloatType)):
    raise ValueError(
        'Exponentiation requires an integer or float base, but got'
        f' {base_type} @ {loc}'
    )

  if exponent == 0:
    converter._resolve_constant(node, 1, base_type)
    return

  if (
      resolved_base.is_constant
      and isinstance(resolved_base.constant_value, (int, float))
      and not isinstance(resolved_base.constant_value, bool)
  ):
    constant_value = resolved_base.constant_value**exponent
    converter._resolve_constant(node, constant_value, base_type)
    return

  # Square-and-multiply, so the emitted chain is logarithmic rather than
  # linear in the exponent.
  def multiply(lhs: ir.Value, rhs: ir.Value) -> ir.Value:
    return clover_ops.binop(
        result=base_type.to_mlir_type(),
        kind=clover_attrs.BinOpKind.MUL,
        lhs=lhs,
        rhs=rhs,
        loc=loc,
    )

  result: ir.Value | None = None
  running = cast(ir.Value, resolved_base.value)
  remaining = exponent
  while remaining:
    if remaining & 1:
      result = running if result is None else multiply(result, running)
    remaining >>= 1
    if remaining:
      running = multiply(running, running)

  converter._resolve_node(node, result, base_type)


def reduce_booleans(
    elements: Sequence[ir.Value],
    kind: clover_attrs.BinOpKind,
    bool_type: types_mod.Type,
    loc: ir.Location,
) -> ir.Value:
  """Folds already-resolved boolean values into one left-associative chain.

  This is the shared core of `all()` and `any()`. Clover IR has no variadic
  boolean op -- `clover.binop` is strictly binary -- but it does not need one:
  a statically-sized reduction is just a chain, exactly as `in` is already
  lowered to a chain of ORs. The backends therefore see nothing new, which is
  what keeps this feature free of emitter changes.

  The parameter is a sequence of resolved `ir.Value`s rather than an AST node
  on purpose: how the booleans were produced (a list literal, a named list
  symbol, or -- later -- a generator expression) is the caller's concern, so
  new producers can be added without touching the reduction.

  Args:
    elements: The boolean operands, in source order. May be empty.
    kind: `LOGICAL_AND` for `all()`, `LOGICAL_OR` for `any()`.
    bool_type: The Clover `bool` type, used for the result type.
    loc: Source location for the emitted operations.

  Returns:
    A single boolean `ir.Value`.

  Raises:
    ValueError: If `kind` is not a boolean reduction.
  """
  if kind not in VACUOUS_RESULT:
    raise ValueError(f'Not a boolean reduction: {kind}')

  mlir_type = bool_type.to_mlir_type()
  if not elements:
    return _as_value(
        clover_ops.literal(
            value=ir.IntegerAttr.get(
                ir.IntegerType.get_signless(1), VACUOUS_RESULT[kind]
            ),
            result=mlir_type,
            loc=loc,
        )
    )

  accumulator = elements[0]
  for element in elements[1:]:
    accumulator = _as_value(
        clover_ops.binop(
            result=mlir_type,
            kind=kind,
            lhs=accumulator,
            rhs=element,
            loc=loc,
        )
    )
  return accumulator


def _as_value(val: ir.Value | ir.OpView) -> ir.Value:
  """Normalizes an op-or-value to a value, as the `clover_ops` builders vary."""
  return val.result if isinstance(val, ir.OpView) else val
