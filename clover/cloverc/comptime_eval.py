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

"""Python AST visitor for evaluating interpret-time constant expressions.

We use the term "comptime" to refer to compile-time evaluation, even though
we're not actually "compiling", per se, since it's already used (Zig, Mojo)
to express this concept, just as "constexpr" is used in C++

Throughout this file, there are some correctness/validity checks that may
effectively duplicate checks elsewhere in the compiler (e.g., in
cloverc_lib.py). This is to ensure that we can always evaluate expressions
within this visitor without having to worry about the state of the broader
compilation context.
"""

# pylint: disable=invalid-name

# TODO: This is [currently] being lazily-implemented as needed.

import ast
from typing import Any

from absl import logging
from clover.cloverc import builtins
from clover.cloverc import ir_utils
from clover.cloverc import scope as scope_mod


class NotCompTimeError(ValueError):
  """Raised when an expression is not interpret/compile-time constant."""


class ComptimeEvaluator(ast.NodeVisitor):
  """AST visitor that evaluates constant expressions."""

  def __init__(self, resolved_nodes: dict[ast.AST, scope_mod.ResolvedNode]):
    super().__init__()

    resolved_dict = {
        node: ir_utils.get_constant_value(resolved_node)
        for node, resolved_node in resolved_nodes.items()
        if ir_utils.is_constant(resolved_node)
    }

    self.resolved_nodes = resolved_dict
    logging.vlog(
        2,
        f'ComptimeEvaluator.resolved_nodes: {self.resolved_nodes}',
    )

  def eval(self, node: ast.AST) -> Any:
    """Evaluates the given AST node."""
    logging.vlog(2, f'ComptimeEvaluator.eval: {ast.dump(node)}')
    if node in self.resolved_nodes:
      return self.resolved_nodes[node]

    self.visit(node)
    if node in self.resolved_nodes:
      return self.resolved_nodes[node]

    raise NotCompTimeError(
        f'Node {ast.dump(node)} is not a constant expression'
    )

  def visit_BinOp(self, node: ast.BinOp):
    """Visits an AST BinOp node."""
    logging.vlog(2, f'ComptimeEvaluator.visit_BinOp: {ast.dump(node)}')
    lhs = self.eval(node.left)
    rhs = self.eval(node.right)
    if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
      if type(lhs) is not type(rhs) or not isinstance(lhs, (int, bool)):
        raise TypeError(
            'Bitwise operator requires matching int or bool operands, got'
            f' {type(lhs)} and {type(rhs)}'
        )
      match node.op:
        case ast.BitAnd():
          self.resolved_nodes[node] = lhs & rhs
        case ast.BitOr():
          self.resolved_nodes[node] = lhs | rhs
        case ast.BitXor():
          self.resolved_nodes[node] = lhs ^ rhs
      return

    if (
        not isinstance(lhs, (int, float))
        or isinstance(lhs, bool)
        or not isinstance(rhs, (int, float))
        or isinstance(rhs, bool)
    ):
      raise TypeError(
          'Binary operator requires numeric operands, got'
          f' {type(lhs)} and {type(rhs)}'
      )
    match node.op:
      case ast.Add():
        self.resolved_nodes[node] = lhs + rhs
      case ast.Sub():
        self.resolved_nodes[node] = lhs - rhs
      case ast.Mult():
        self.resolved_nodes[node] = lhs * rhs
      case ast.FloorDiv():
        self.resolved_nodes[node] = lhs // rhs
      case ast.Mod():
        self.resolved_nodes[node] = lhs % rhs
      case ast.Pow():
        if not isinstance(rhs, int) or isinstance(rhs, bool) or rhs < 0:
          raise ValueError(
              'Exponentiation in constant expression requires non-negative'
              f' integer exponent, got {rhs}'
          )
        self.resolved_nodes[node] = lhs**rhs
      case _:
        raise NotImplementedError(
            'Unsupported binary operator for comptime evaluation:'
            f' {type(node.op)}'
        )

  def visit_BoolOp(self, node: ast.BoolOp):
    """Visits an AST BoolOp node."""
    logging.vlog(2, f'ComptimeEvaluator.visit_BoolOp: {ast.dump(node)}')
    if len(node.values) < 2:
      raise ValueError(
          'Boolean operator requires at least 2 operands, but got'
          f' {len(node.values)}'
      )

    evaluated_values = [self.eval(val) for val in node.values]
    for val in evaluated_values:
      if not isinstance(val, bool):
        raise TypeError(
            f'Boolean operator requires bool operands, got {type(val)}: {val}'
        )

    match node.op:
      case ast.And():
        self.resolved_nodes[node] = all(evaluated_values)
      case ast.Or():
        self.resolved_nodes[node] = any(evaluated_values)
      case _:
        raise NotImplementedError(
            f'Unsupported boolean operator: {type(node.op)}'
        )

  def visit_Call(self, node: ast.Call):
    """Visits an AST Call node."""
    logging.vlog(2, f'ComptimeEvaluator.visit_Call: {ast.dump(node)}')
    # We'll need to handle more cases here eventually.
    if not isinstance(node.func, ast.Name):
      raise NotImplementedError(
          'Only plain (non-attribute) function calls are supported'
      )

    callee_name = node.func.id
    if callee_name in [x.name for x in builtins.BUILTIN_FN_DATA]:
      try:
        self.resolved_nodes[node] = builtins.eval_comptime_builtin(
            callee_name, [self.eval(arg) for arg in node.args]
        )
      except (AssertionError, ValueError) as e:
        raise NotCompTimeError(
            f'Failed evaluating builtin {callee_name}: {e}'
        ) from e
      return

    raise NotImplementedError(
        'Only builtin functions are supported for comptime evaluation at the '
        f'present time, got {callee_name}'
    )

  def visit_Constant(self, node: ast.Constant):
    """Visits an AST Constant node.

    In normal usage, this function should never be called, since we should
    always resolve constants in the parent scope, but its presence helps with
    testing and "completeness" is nice to have.

    Args:
      node: The AST node to visit.
    """
    logging.vlog(2, f'ComptimeEvaluator.visit_Constant: {ast.dump(node)}')
    self.resolved_nodes[node] = node.value

  def visit_FormattedValue(self, node: ast.FormattedValue):
    """Visits an AST FormattedValue node."""
    logging.vlog(2, f'ComptimeEvaluator.visit_FormattedValue: {ast.dump(node)}')
    # Formats exactly as Python does, including conversions and format specs.
    val = self.eval(node.value)
    if node.conversion == ord('a'):
      val = ascii(val)
    elif node.conversion == ord('r'):
      val = repr(val)
    elif node.conversion == ord('s'):
      val = str(val)
    spec = '' if node.format_spec is None else self.eval(node.format_spec)
    if not isinstance(spec, str):
      raise NotCompTimeError(f'f-string format spec is not a str: {spec!r}')
    self.resolved_nodes[node] = format(val, spec)

  def visit_JoinedStr(self, node: ast.JoinedStr):
    """Visits an AST JoinedStr node."""
    logging.vlog(2, f'ComptimeEvaluator.visit_JoinedStr: {ast.dump(node)}')
    pieces: list[str] = []
    for item in node.values:
      if isinstance(item, ast.Constant) and isinstance(item.value, str):
        pieces.append(item.value)
      elif isinstance(item, ast.FormattedValue):
        val = self.eval(item)
        if not isinstance(val, str):
          raise NotCompTimeError(
              f'FormattedValue did not evaluate to str: {type(val)}'
          )
        pieces.append(val)
      else:
        raise NotCompTimeError(f'Unsupported JoinedStr component: {type(item)}')
    self.resolved_nodes[node] = ''.join(pieces)

  def visit_List(self, node: ast.List):
    """Visits an AST List node."""
    logging.vlog(2, f'ComptimeEvaluator.visit_List: {ast.dump(node)}')
    self.resolved_nodes[node] = [self.eval(elt) for elt in node.elts]

  def visit_Subscript(self, node: ast.Subscript):
    """Visits an AST Subscript node."""
    logging.vlog(2, f'ComptimeEvaluator.visit_Subscript: {ast.dump(node)}')
    seq = self.eval(node.value)
    if isinstance(node.slice, ast.Slice):
      if not isinstance(seq, list):
        raise TypeError(
            f'Subscript slice requires a list operand, got {type(seq)}'
        )
      lower = (
          self.eval(node.slice.lower) if node.slice.lower is not None else None
      )
      upper = (
          self.eval(node.slice.upper) if node.slice.upper is not None else None
      )
      step = self.eval(node.slice.step) if node.slice.step is not None else None
      for bound in (lower, upper, step):
        if bound is not None and (
            not isinstance(bound, int) or isinstance(bound, bool)
        ):
          raise TypeError(
              f'Slice indices must be integers or None, got {type(bound)}'
          )
      if step not in (None, 1):
        raise ValueError(
            'Slice step must be omitted or the compile-time constant 1,'
            f' got {step}'
        )
      self.resolved_nodes[node] = seq[lower:upper:step]
      return

    idx = self.eval(node.slice)
    if (
        not isinstance(seq, list)
        or not isinstance(idx, int)
        or isinstance(idx, bool)
    ):
      raise TypeError(
          f'Subscript requires list and int operands, got {type(seq)} and'
          f' {type(idx)}'
      )
    try:
      self.resolved_nodes[node] = seq[idx]
    except IndexError as exc:
      raise NotCompTimeError(
          'Subscript index out of range for comptime evaluation.'
      ) from exc

  def visit_UnaryOp(self, node: ast.UnaryOp):
    """Visits an AST UnaryOp node."""
    logging.vlog(2, f'ComptimeEvaluator.visit_UnaryOp: {ast.dump(node)}')
    operand = self.eval(node.operand)
    match node.op:
      case ast.Not():
        if not isinstance(operand, bool):
          raise TypeError(
              f'Not operator requires bool operand, got {type(operand)}:'
              f' {operand}'
          )
        self.resolved_nodes[node] = not operand
      case ast.USub():
        if not isinstance(operand, (int, float)) or isinstance(operand, bool):
          raise TypeError(
              f'Unary negation requires numeric operand, got {type(operand)}:'
              f' {operand}'
          )
        self.resolved_nodes[node] = -operand
      case ast.UAdd():
        if not isinstance(operand, (int, float)) or isinstance(operand, bool):
          raise TypeError(
              f'Unary plus requires numeric operand, got {type(operand)}:'
              f' {operand}'
          )
        self.resolved_nodes[node] = +operand
      case _:
        raise NotImplementedError(
            'Unsupported unary operator for comptime evaluation:'
            f' {type(node.op)}'
        )

  def generic_visit(self, node: ast.AST):
    logging.vlog(2, f'ComptimeEvaluator.generic_visit: {ast.dump(node)}')
    raise NotImplementedError(
        f'Unsupported AST node for comptime evaluation: {ast.dump(node)}'
    )


def eval_expr(
    node: ast.AST,
    resolved_nodes: dict[ast.AST, scope_mod.ResolvedNode],
) -> Any:
  """Evaluates a constant expression.

  Args:
    node: The AST node to evaluate.
    resolved_nodes: Mapping of AST nodes to their resolved compiler nodes.

  Returns:
    The evaluated compile-time constant value, or `scope_mod.NOT_CONSTANT`
    if the expression cannot be evaluated at compile time or is not yet
    implemented.
  """
  try:
    return ComptimeEvaluator(resolved_nodes).eval(node)
  except NotCompTimeError:
    logging.vlog(
        3,
        f'Node {ast.dump(node)} is not a constant expression',
    )
    return scope_mod.NOT_CONSTANT
  except (NotImplementedError, TypeError, ValueError) as e:
    logging.vlog(
        3,
        f'Node {ast.dump(node)} (or a sub-node therein) cannot be evaluated '
        f'at comptime: {e}',
    )
    return scope_mod.NOT_CONSTANT
