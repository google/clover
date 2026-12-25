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

"""Emits C++ code from the Clover MLIR dialect."""

from collections.abc import Callable, Mapping, Sequence, Set
import functools
from typing import Any, Union, cast

from absl import logging
from clover import clover_attrs
from clover import emitter_common
from clover import symbols
from clover import types as types_mod
from clover import utils
from clover.cpp_emitter import builtins
from clover.cpp_emitter import control_flow
from clover.cpp_emitter import formatting
from clover.cpp_emitter import member_access
from clover.cpp_emitter import namespaces
from clover.cpp_emitter import prologue
from clover.cpp_emitter import sequences
from clover.cpp_emitter import verbatim
from mlir import ir
from mlir.dialects import builtin
from mlir.dialects import emitc
from mlir.dialects import func

# Generated C++ is formatted to this many columns (Google style).
_MAX_COMMENT_COLUMNS = 80
# Snippet comments are never truncated below this many characters.
_MIN_COMMENT_LENGTH = 20


def extract_source_location(
    loc: Any,
) -> tuple[str, int] | None:
  """Extracts the first (basename, start_line) FileLineCol location from `loc`."""
  info = formatting.extract_assert_note_info(loc)
  return (info[0], info[1]) if info is not None else None


def extract_source_snippet(loc: Any) -> str | None:
  """Extracts the first statement snippet attached to `loc`, if any.

  `cloverc` attaches the one-line source text of each statement as
  `loc("<snippet>"(<FileLineColLoc>))`; this delegates to
  `formatting.extract_assert_note_info` so debug comments and assert notes
  resolve `FusedLoc` / `CallSiteLoc` / `NameLoc` consistently. Plain `NameLoc`s
  without a file location (e.g. the module-wide default location) are not
  snippets.

  Args:
    loc: The location to inspect.

  Returns:
    The snippet, or None if `loc` carries none.
  """
  info = formatting.extract_assert_note_info(loc)
  return info[3] if info is not None else None


def format_source_snippet_comment(snippet: str, indent: int) -> str:
  """Formats `snippet` as a `// ...` comment fitting within 80 columns.

  Args:
    snippet: The one-line statement snippet.
    indent: The number of columns the comment will be indented by.

  Returns:
    The comment text (without indentation), truncated with `...` if needed.
  """
  max_len = max(_MAX_COMMENT_COLUMNS - indent, _MIN_COMMENT_LENGTH)
  comment = f'// {snippet}'
  if len(comment) > max_len:
    # Never leave a trailing backslash, which would continue the comment.
    comment = comment[: max_len - len('...')].rstrip().rstrip('\\') + '...'
  return comment


class CppEmitter:
  """Translates one Clover function into EmitC IR, which prints as C++.

  `translate_module` creates one emitter per emitted function (helper or
  verifier), binds the function's arguments, and calls `translate`, which emits
  the verifier prologue and then walks the function, dispatching each op to its
  `@register_visitor` handler. Handlers live on this class and in the sibling
  modules (`control_flow`, `formatting`, `member_access`, `prologue`,
  `sequences`, `namespaces`), which read and update the emitter's state. Every
  attribute therefore lives exactly as long as one function's translation.

  Attributes:
    module: The `module` constructor argument; read-only.
    dialect_to_namespace: The normalized `dialect_to_namespace` argument;
      read-only, used by `namespaces` to qualify names.
    default_namespace: The normalized `default_namespace` argument; read-only.
    symbol_to_namespace: The normalized `symbol_to_namespace` argument (empty if
      not given); read-only.
    is_verifier: The `is_verifier` argument; read-only.
    has_op_receiver: The `has_op_receiver` argument; read-only.
    func_name: The `func_name` argument; read-only.
    target_namespace: The normalized `target_namespace` argument; read-only.
    emit_assert_notes: The `emit_assert_notes` argument; read-only, read by
      `formatting.emit_assert`.
    emit_source_locations: The `emit_source_locations` argument; read-only.
    emit_mutation_hooks: The `emit_mutation_hooks` argument; read-only, read by
      `formatting.emit_assert`.
    handlers: Op name to visitor, built once by `emitter_common.assign_handlers`
      and read by `dispatch`.
    value_map: Clover IR value to the EmitC value that holds it. Seeded with the
      function arguments by `translate_module`; written by every handler that
      produces a value and read through `get_emitc_value`.
    fn_args: The EmitC function's block arguments, in order. Appended by
      `translate_module`; `fn_args[0]` is the op receiver that the prologue and
      member-access handlers use.
    string_type: Cached `!emitc.opaque<"std::string">` type, used for string
      results.
    type_cache: Memo of Clover IR type to parsed Clover type AST, filled by
      `get_clover_type`.
    struct_attr_members: Per struct, the attribute members (name, type, C++
      type, ...) that the prologue attribute guards check.
    struct_member_types: Per struct, member name to Clover type; read by member
      access and the prologue.
    struct_member_cpp_types: Per struct, member name to declared C++ type.
    struct_member_ods_getters: Per struct, member name to ODS getter name.
    struct_num_operands: Per struct, the number of ODS operands.
    struct_num_results: Per struct, the number of ODS results.
    struct_min_operands: Per struct, the minimum operand count (variadics may be
      empty), for the operand-count guard.
    struct_min_results: Per struct, the minimum result count.
    struct_has_operand_segments: Per struct, whether the op has an
      `operandSegmentSizes` attribute.
    struct_has_result_segments: Per struct, whether the op has a
      `resultSegmentSizes` attribute.
    struct_operand_groups: Per struct, the ODS operand groups (name,
      variadic/optional, index range) used by the segment and group guards.
    struct_result_groups: Per struct, the ODS result groups.  All `struct_*`
      maps are keyed by `clover.declare_struct` symbol name and filled once by
      `prologue.populate_struct_metadata` in the constructor; they are read-only
      afterwards.

  Private state:
    `_assertion_sites_by_op` maps each `clover.assert_` op to its assert-site
    index, in emission order; `formatting.emit_assert` fills and reads it so
    the C++ site numbering matches the Z3 emitter's. `_last_source_snippet` is
    the last source comment emitted, so consecutive ops from one statement get
    one comment; `dispatch` updates it and `control_flow` clears it at region
    boundaries. `_func_source_loc` is the function's own source location, set
    by `translate`; `func.return` ops that carry it get no comment.
  """

  def __init__(
      self,
      module: ir.Module,
      dialect_to_namespace: dict[str, str],
      default_namespace: str,
      symbol_to_namespace: dict[str, str] | None = None,
      is_verifier: bool = False,
      has_op_receiver: bool = False,
      func_name: str = '',
      target_namespace: str = '',
      emit_assert_notes: bool = False,
      emit_source_locations: bool = False,
      emit_mutation_hooks: bool = False,
      fallible_helpers: set[str] | None = None,
      fallible_helpers_needing_op_arg: set[str] | None = None,
      is_fallible_helper: bool = False,
      returns_failure_or: bool = False,
      failure_or_type_str: str = '',
      failure_or_return_type: ir.Type | None = None,
  ):
    """Initializes the emitter and reads struct metadata from `module`.

    Args:
      module: The Clover IR module that contains the function; read for struct
        metadata (`prologue.populate_struct_metadata`) and symbol lookups.
      dialect_to_namespace: Maps a Clover dialect prefix to the C++ namespace of
        its types and ops. Stored normalized (`utils.normalize_cpp_namespace`).
      default_namespace: C++ namespace for symbols with no dialect mapping.
        Stored normalized.
      symbol_to_namespace: Optional per-symbol C++ namespace overrides, which
        take precedence over `dialect_to_namespace`. Stored normalized.
      is_verifier: Whether the function is a verifier (`verify_*`): it returns
        `::mlir::LogicalResult`, asserts become early `emitOpError` returns, and
        the prologue guards apply.
      has_op_receiver: Whether the verifier's first argument is the op being
        verified (a struct typeref or opaque op). Member accesses on it become
        ODS getter calls, and the prologue emits operand/result/attribute guards
        on it.
      func_name: The Clover function's symbol name (e.g. `verify_tfl.PadOp`).
        Used for diagnostics and, without the `verify_` prefix, as the op name
        in mutation-hook sites.
      target_namespace: C++ namespace the generated code lives in; qualified
        names inside it are shortened. Stored normalized.
      emit_assert_notes: Whether to attach a `.clover` `FileLineColLoc` +
        statement snippet diagnostic note via `InFlightDiagnostic::attachNote`
        to each emitted `emitOpError` on `clover.assert_` ops.
      emit_source_locations: Whether to emit a `//` comment with the Clover
        source snippet before the C++ for each statement.
      emit_mutation_hooks: Whether to guard each assert with the
        `CLOVER_SKIP_ASSERT` mutation hook (`verbatim.emit_skip_assert_hook`).
        Only `*_mutable` test targets set this.
    """
    self.module = module
    self.dialect_to_namespace = {
        k: utils.normalize_cpp_namespace(v)
        for k, v in dialect_to_namespace.items()
    }
    self.default_namespace = utils.normalize_cpp_namespace(default_namespace)
    self.symbol_to_namespace = {
        k: utils.normalize_cpp_namespace(v)
        for k, v in (symbol_to_namespace or {}).items()
    }
    self.is_verifier = is_verifier
    self.has_op_receiver = has_op_receiver
    self.func_name = func_name
    self.target_namespace = utils.normalize_cpp_namespace(target_namespace)
    self.emit_assert_notes = emit_assert_notes
    self.emit_source_locations = emit_source_locations
    self.emit_mutation_hooks = emit_mutation_hooks
    self.fallible_helpers: set[str] = fallible_helpers or set()
    self.fallible_helpers_needing_op_arg: set[str] = (
        fallible_helpers_needing_op_arg or set()
    )
    self.is_fallible_helper = is_fallible_helper
    self.returns_failure_or = returns_failure_or
    self.failure_or_type_str = failure_or_type_str
    self.failure_or_return_type = failure_or_return_type
    self._assertion_sites_by_op: dict[ir.Operation, int] = {}
    self._last_source_snippet: str | None = None
    # Source location of the function being translated; `func.return` ops that
    # carry it (rather than their own statement's location) get no comment.
    self._func_source_loc: tuple[str, int] | None = None

    self.handlers = emitter_common.assign_handlers(self)

    # Maps Clover IR values to EmitC IR values.
    self.value_map: dict[ir.Value, ir.Value] = {}
    self.fn_args: list[ir.Value] = []

    # TODO: What's the minimal required set of types we need to
    # forward-declare? How can we know this?
    self.string_type = ir.Type.parse('!emitc.opaque<"std::string">')
    self.type_cache: dict[ir.Type, types_mod.Type] = {}
    self.struct_metadata: dict[str, prologue.StructMetadata] = {}
    prologue.populate_struct_metadata(self, module)

  def get_clover_type(self, ir_t: ir.Type) -> types_mod.Type:
    """Parses and returns the Clover type AST for the given IR type."""
    if ir_t in self.type_cache:
      return self.type_cache[ir_t]
    clover_type = types_mod.parse_clover_type(str(ir_t))
    self.type_cache[ir_t] = clover_type
    return clover_type

  def get_value(self, val) -> ir.Value:
    """Returns the Value for the given val, traveling as few indirections as needed.

    Args:
      val: The value to get the Value for.
    """
    if isinstance(val, ir.Value):
      return val
    if hasattr(val, 'result'):
      return val.result
    if hasattr(val, 'results') and len(val.results) > 0:
      return val.results[0]
    if hasattr(val, 'operation') and len(val.operation.results) > 0:
      return val.operation.results[0]
    raise ValueError(f'Cannot get Value from {val} (type: {type(val)})')

  def get_emitc_value(self, clover_val: ir.Value) -> ir.Value:
    """Returns the EmitC value corresponding to the given Clover value."""
    emitc_node = self.value_map[clover_val]
    type_str = str(emitc_node.type)
    if type_str.startswith('!emitc.lvalue<'):
      pointee_str = type_str[len('!emitc.lvalue<') : -1]
      pointee_type = ir.Type.parse(pointee_str)
      load_op = emitc.LoadOp(pointee_type, emitc_node)
      return load_op.result
    return emitc_node

  _get_emitc_value = get_emitc_value

  def translate(self, target_op: Union[ir.Operation, ir.OpView]):
    """Driver for translating the given target operation to C++."""
    if isinstance(target_op, ir.OpView):
      target_op = target_op.operation
    self._func_source_loc = extract_source_location(target_op.location)
    prologue.emit_verifier_prologue(self, target_op)
    target_op.walk(self.dispatch, ir.WalkOrder.PRE_ORDER)

  def _current_cpp_indent(self) -> int:
    """Returns the indentation (in columns) of C++ emitted at this point.

    Assumes Google-style (2-space) indentation, with one level for the function
    body plus one per enclosing EmitC op (e.g. `emitc.if` / `emitc.for`).
    """
    depth = 1
    parent = ir.InsertionPoint.current.block.owner
    while parent is not None:
      # OpViews may shadow `name` (e.g. `FuncOp.name` is its symbol name).
      parent = parent.operation if hasattr(parent, 'operation') else parent
      if parent.name in ('builtin.module', 'emitc.func', 'func.func'):
        break
      depth += 1
      parent = parent.parent
    return 2 * depth

  def dispatch(self, op: Union[ir.Operation, ir.OpView]) -> ir.WalkResult:
    """Dispatches to the appropriate visitor method for the given Op."""
    if hasattr(op, 'operation'):
      op = op.operation
    logging.vlog(2, 'dispatch: %s', op)

    if self.emit_source_locations and op.name not in (
        'builtin.module',
        'func.func',
        'clover.declare_builtin_type',
        'clover.declare_struct',
        'clover.declare_enum',
        # Literals are hoisted and merged by canonicalization, so their
        # locations jump around and don't help readers.
        'clover.literal',
        'scf.yield',
    ):
      loc = extract_source_location(op.location)
      if op.name == 'func.return' and loc == self._func_source_loc:
        snippet = None
      else:
        snippet = extract_source_snippet(op.location)
      if snippet is not None and snippet != self._last_source_snippet:
        self._last_source_snippet = snippet
        comment = format_source_snippet_comment(
            snippet, self._current_cpp_indent()
        )
        # Without format arguments, verbatim prints braces as-is.
        verbatim.emit_raw_line(comment)

    handler = self.handlers.get(op.name, self.visit_unhandled)
    try:
      result = handler(op)
    except ValueError as err:
      if ' (at ' not in str(err):
        loc = extract_source_location(op.location)
        if loc is not None:
          snippet = extract_source_snippet(op.location)
          ctx = f'{loc[0]}:{loc[1]}'
          if snippet:
            ctx = f'{ctx}: {snippet}'
          raise ValueError(f'{err} (at {ctx})') from err
      raise
    if result is not None:
      return result
    return ir.WalkResult.ADVANCE

  @emitter_common.register_visitor('clover.assert_')
  def visit_assert(self, op: ir.Operation):
    """Emits EmitC operations for an assert operation."""
    formatting.emit_assert(self, op)

  def _emit_floor_div(
      self, op: ir.Operation, lhs: ir.Value, rhs: ir.Value
  ) -> ir.Value:
    """Emits `lhs // rhs` with Python's floor-division semantics.

    C's `/` truncates toward zero, while Python's `//` floors. The two
    disagree whenever exactly one operand is negative: `-7 / 2 == -3` in C++,
    but `-7 // 2 == -4` in Python. Lowering `floordiv` to `/` therefore
    produced verifiers that disagreed with both the source and the Z3 backend.
    To be clear: this implementation matches Python's semantics, not C's.

    Args:
      op: The `clover.binop` operation being lowered.
      lhs: The already-lowered dividend.
      rhs: The already-lowered divisor.

    Returns:
      The EmitC value holding the floored quotient.

    Raises:
      ValueError: If the result is neither an integer nor a float.
    """
    result_type = namespaces.map_type(self, op.result.type)
    try:
      clover_type = self.get_clover_type(op.result.type)
    except ValueError as e:
      raise ValueError(
          f'Unsupported type for floor division: {op.result.type}'
      ) from e

    if isinstance(clover_type, types_mod.IntegerType):
      # `llvm::divideFloorSigned` is the LLVM-blessed spelling of integer floor
      # division; it also asserts on division by zero and on the one overflow
      # case (`INT_MIN / -1`).
      return self.get_value(
          emitc.CallOpaqueOp(
              result=[result_type],
              callee='llvm::divideFloorSigned',
              arg_operands=[lhs, rhs],
          )
      )

    if isinstance(clover_type, types_mod.FloatType):
      # Python's `//` on floats floors the quotient and stays floating point.
      quotient = self.get_value(emitc.DivOp(op.result.type, lhs, rhs))
      return self.get_value(
          emitc.CallOpaqueOp(
              result=[result_type],
              callee='std::floor',
              arg_operands=[quotient],
          )
      )

    raise ValueError(f'Unsupported type for floor division: {op.result.type}')

  def _emit_mod(
      self, op: ir.Operation, lhs: ir.Value, rhs: ir.Value
  ) -> ir.Value:
    """Emits `lhs % rhs` with Python's modulo semantics.

    C's `%` takes the sign of the *dividend* (`7 % -2 == 1`); Python's takes
    the sign of the *divisor* (`7 % -2 == -1`). Rather than patch up C's
    remainder, this emits Python's defining identity
    `a % b == a - b * (a // b)` on top of `_emit_floor_div`, so `%` cannot
    drift out of agreement with `//` and the round-trip
    `a == (a // b) * b + (a % b)` holds by construction.

    Args:
      op: The `clover.binop` operation being lowered.
      lhs: The already-lowered dividend.
      rhs: The already-lowered divisor.

    Returns:
      The EmitC value holding the remainder.
    """
    quotient = self._emit_floor_div(op, lhs, rhs)
    product = self.get_value(emitc.MulOp(op.result.type, rhs, quotient))
    return self.get_value(emitc.SubOp(op.result.type, lhs, product))

  @emitter_common.register_visitor('clover.binop')
  def visit_binop(self, op: ir.Operation):
    """Emits EmitC operations for a binary operation."""
    logging.vlog(2, 'visit_binop: %s', op)
    kind = clover_attrs.BinOpKind(
        cast(ir.IntegerAttr, op.attributes['kind']).value
    )

    lhs = self._get_emitc_value(op.operands[0])
    rhs = self._get_emitc_value(op.operands[1])

    if kind == clover_attrs.BinOpKind.FLOORDIV:
      self.value_map[op.result] = self.get_value(
          self._emit_floor_div(op, lhs, rhs)
      )
      return

    if kind == clover_attrs.BinOpKind.MOD:
      self.value_map[op.result] = self.get_value(self._emit_mod(op, lhs, rhs))
      return

    if kind == clover_attrs.BinOpKind.ADD and isinstance(
        self.get_clover_type(op.result.type), types_mod.ListType
    ):
      sequences.emit_vector_concat(self, op, lhs, rhs)
      return

    kind_to_op = {
        clover_attrs.BinOpKind.ADD: emitc.AddOp,
        clover_attrs.BinOpKind.BITAND: emitc.BitwiseAndOp,
        clover_attrs.BinOpKind.BITOR: emitc.BitwiseOrOp,
        clover_attrs.BinOpKind.BITXOR: emitc.BitwiseXorOp,
        clover_attrs.BinOpKind.DIV: emitc.DivOp,
        clover_attrs.BinOpKind.LOGICAL_AND: emitc.LogicalAndOp,
        clover_attrs.BinOpKind.LOGICAL_OR: emitc.LogicalOrOp,
        clover_attrs.BinOpKind.LSHIFT: emitc.BitwiseLeftShiftOp,
        clover_attrs.BinOpKind.MUL: emitc.MulOp,
        clover_attrs.BinOpKind.RSHIFT: emitc.BitwiseRightShiftOp,
        clover_attrs.BinOpKind.SUB: emitc.SubOp,
    }
    if kind not in kind_to_op:
      raise ValueError(f'Unsupported binop kind: {kind}')

    op_emitter = kind_to_op[kind]
    self.value_map[op.result] = self.get_value(
        op_emitter(op.result.type, lhs, rhs)
    )

  @emitter_common.register_visitor('clover.call')
  def visit_call(self, op: ir.Operation):
    """Emits EmitC operations for a function call."""
    logging.vlog(2, 'visit_call: %s', op)
    args = []
    for operand in op.operands:
      args.append(self._get_emitc_value(operand))

    callee_attr = cast(ir.SymbolRefAttr, op.attributes['callee'])
    callee_val = callee_attr.value
    if isinstance(callee_val, list):
      callee = callee_val[-1]
    else:
      callee = callee_val

    assert isinstance(callee, str)

    if builtins.is_builtin(callee):
      self.value_map[op.result] = self.get_value(
          builtins.emit_builtin_call(
              builtins.EmitterContext(
                  map_type=functools.partial(namespaces.map_type, self),
                  qualify_cpp_name=functools.partial(
                      namespaces.qualify_cpp_name, self
                  ),
              ),
              callee,
              op,
              args,
          )
      )
      return

    # TODO: This seems like something to avoid; can we do this
    # more safely in cloverc?
    cpp_callee = symbols.qualify_cpp_callee(callee, self.target_namespace)
    callee_clean = _clean_sym(callee)

    if self._is_fallible_callee(callee_clean):
      self._emit_fallible_helper_call(op, callee_clean, cpp_callee, args)
    elif isinstance(self.get_clover_type(op.result.type), types_mod.NoneType):
      # For now, at least, a "none" return means return void in C++.
      emitc.CallOpaqueOp(
          result=[],
          callee=cpp_callee,
          arg_operands=args,
      )
    else:
      self.value_map[op.result] = self.get_value(
          emitc.CallOpaqueOp(
              result=[namespaces.map_type(self, op.result.type)],
              callee=cpp_callee,
              arg_operands=args,
          )
      )

  def _emit_fallible_helper_call(
      self,
      op: ir.Operation,
      callee_clean: str,
      cpp_callee: str,
      args: list[ir.Value],
  ) -> None:
    """Emits a call to a fallible helper with `failed(...)` propagation."""
    is_needing_op_arg = (
        callee_clean in self.fallible_helpers_needing_op_arg
        or symbols.unqualified_cpp_func_name(callee_clean)
        in self.fallible_helpers_needing_op_arg
    )
    if is_needing_op_arg and self.has_op_receiver:
      args = [self.fn_args[0]] + args

    failed_str = namespaces.strip_enclosing_namespaces(
        'mlir::failed', self.target_namespace
    )
    fail_str = namespaces.strip_enclosing_namespaces(
        'mlir::failure()', self.target_namespace
    )

    if isinstance(self.get_clover_type(op.result.type), types_mod.NoneType):
      logical_result_str = namespaces.strip_enclosing_namespaces(
          'mlir::LogicalResult', self.target_namespace
      )
      logical_result_type = ir.Type.parse(
          f'!emitc.opaque<"{logical_result_str}">'
      )
      call_op = emitc.CallOpaqueOp(
          result=[logical_result_type],
          callee=cpp_callee,
          arg_operands=args,
      )
      call_res = call_op.results[0]
      verbatim.emit_via_format_string(
          f'if ({failed_str}({{}})) return {fail_str};', [call_res]
      )
      return

    mapped_res_t = namespaces.map_type(self, op.result.type)
    inner_type_str = namespaces.get_cpp_type_name(self, mapped_res_t)
    failure_or_base = namespaces.strip_enclosing_namespaces(
        'mlir::FailureOr', self.target_namespace
    )
    failure_or_type_str = f'{failure_or_base}<{inner_type_str}>'
    failure_or_type = ir.Type.parse(f'!emitc.opaque<"{failure_or_type_str}">')
    call_op = emitc.CallOpaqueOp(
        result=[failure_or_type],
        callee=cpp_callee,
        arg_operands=args,
    )
    call_res = call_op.results[0]
    verbatim.emit_via_format_string(
        f'if ({failed_str}({{}})) return {fail_str};', [call_res]
    )
    unwrapped = control_flow.declare_local_var(self, op.result.type)
    verbatim.emit_via_format_string('{} = *{};', [unwrapped, call_res])
    self.value_map[op.result] = unwrapped

  def _is_fallible_callee(self, callee_clean: str) -> bool:
    """Returns whether `callee_clean` names a fallible helper function."""
    return (
        callee_clean in self.fallible_helpers
        or symbols.unqualified_cpp_func_name(callee_clean)
        in self.fallible_helpers
    )

  @emitter_common.register_visitor('clover.cast')
  def visit_cast(self, op: ir.Operation):
    """Emits an EmitC cast operation for a Clover cast."""
    logging.vlog(2, 'visit_cast: %s', op)
    source = self.get_value(self._get_emitc_value(op.operands[0]))
    dest_type = namespaces.map_type(self, op.result.type)
    if source.type == dest_type:
      self.value_map[op.result] = source
      return
    self.value_map[op.result] = emitc.CastOp(
        dest=dest_type, source=source
    ).result

  @emitter_common.register_visitor('clover.compare')
  def visit_compare(self, op: ir.Operation):
    """Emits EmitC operations for a comparison operation."""
    logging.vlog(2, 'visit_compare: %s', op)
    pred = clover_attrs.ComparePred(
        cast(ir.IntegerAttr, op.attributes['pred']).value
    )
    pred_to_emitc_val = {
        clover_attrs.ComparePred.EQ: 0,
        clover_attrs.ComparePred.GE: 5,
        clover_attrs.ComparePred.GT: 4,
        clover_attrs.ComparePred.LE: 3,
        clover_attrs.ComparePred.LT: 2,
        clover_attrs.ComparePred.NE: 1,
    }
    if pred not in pred_to_emitc_val:
      raise ValueError(f'Unsupported predicate: {pred}')

    if pred in (clover_attrs.ComparePred.EQ, clover_attrs.ComparePred.NE):
      lhs_is_str = member_access.is_str_global_symbol_val(op.operands[0])
      rhs_is_str = member_access.is_str_global_symbol_val(op.operands[1])
      if lhs_is_str and rhs_is_str:
        self.value_map[op.result] = self.get_value(
            emitc.ConstantOp(
                value=ir.BoolAttr.get(pred == clover_attrs.ComparePred.EQ),
                result=op.result.type,
            )
        )
        return
      other_ir: ir.Value | None = None
      if lhs_is_str and types_mod.TypeMetaType.matches(
          str(op.operands[1].type)
      ):
        other_ir = op.operands[1]
      elif rhs_is_str and types_mod.TypeMetaType.matches(
          str(op.operands[0].type)
      ):
        other_ir = op.operands[0]
      if other_ir is not None:
        other_emitc = self._get_emitc_value(other_ir)
        str_type_cpp = namespaces.qualify_cpp_name(
            self, 'mlir::clover::StringType'
        )
        is_str = emitc.CallOpaqueOp(
            result=[op.result.type],
            callee=f'llvm::isa_and_present<{str_type_cpp}>',
            arg_operands=[other_emitc],
        ).results[0]
        if pred == clover_attrs.ComparePred.NE:
          res = self.get_value(emitc.LogicalNotOp(op.result.type, is_str))
        else:
          res = self.get_value(is_str)
        self.value_map[op.result] = res
        return

    lhs = self._get_emitc_value(op.operands[0])
    rhs = self._get_emitc_value(op.operands[1])
    self.value_map[op.result] = self.get_value(
        emitc.CmpOp(
            lhs=lhs,
            rhs=rhs,
            result=op.result.type,
            predicate=ir.IntegerAttr.get(
                ir.IntegerType.get_signless(64), pred_to_emitc_val[pred]
            ),
        )
    )

  @emitter_common.register_visitor('clover.contains')
  def visit_contains(self, op: ir.Operation):
    """Emits an `llvm::is_contained(sequence, element)` call for `clover.contains`."""
    sequences.emit_contains(self, op)

  @emitter_common.register_visitor('clover.literal')
  def visit_literal(self, op: ir.Operation):
    """Emits EmitC operations for a literal."""
    logging.vlog(2, 'visit_literal: %s', op)
    # TODO: As above, in map_type(), this is a bit clumsy and
    # probably won't scale too well.

    value = op.attributes['value']
    result_type = None
    clover_t = self.get_clover_type(op.result.type)
    if isinstance(clover_t, types_mod.BoolType):
      result_type = ir.IntegerType.get_signless(1)
      bool_val = (
          cast(ir.BoolAttr, value).value
          if isinstance(value, ir.BoolAttr)
          else bool(cast(ir.IntegerAttr, value).value)
      )
      self.value_map[op.result] = self.get_value(
          self.get_value(
              emitc.ConstantOp(
                  value=ir.BoolAttr.get(bool_val), result=result_type
              )
          ),
      )
    elif isinstance(clover_t, types_mod.IntegerType):
      width = clover_t.width
      if width is None:
        raise ValueError('Generic IntegerType cannot be lowered to C++')
      result_type = namespaces.map_type(self, op.result.type)
      int_val = cast(ir.IntegerAttr, value).value
      if not clover_t.is_unsigned and int_val == -(1 << (width - 1)):
        cpp_type = namespaces.get_cpp_type_name(self, result_type)
        self.value_map[op.result] = self.get_value(
            emitc.LiteralOp(
                value=ir.StringAttr.get(
                    f'std::numeric_limits<{cpp_type}>::min()'
                ),
                result=result_type,
            )
        )
      else:
        int_attr = ir.IntegerAttr.get(result_type, int_val)
        self.value_map[op.result] = self.get_value(
            self.get_value(
                emitc.ConstantOp(value=int_attr, result=result_type)
            ),
        )
    elif isinstance(clover_t, types_mod.FloatType):
      result_type = namespaces.map_type(self, op.result.type)
      float_val = cast(ir.FloatAttr, value).value
      float_attr = ir.FloatAttr.get(result_type, float_val)
      self.value_map[op.result] = self.get_value(
          self.get_value(
              emitc.ConstantOp(value=float_attr, result=result_type)
          ),
      )
    elif isinstance(clover_t, types_mod.OptionalType):
      if isinstance(value, ir.UnitAttr):
        result_type = namespaces.map_type(self, op.result.type)
        self.value_map[op.result] = self.get_value(
            emitc.LiteralOp(
                value=ir.StringAttr.get('std::nullopt'), result=result_type
            )
        )
      else:
        raise ValueError(f'Unsupported optional constant value: {value}')
    else:
      result_type = self.string_type
      str_val = cast(ir.StringAttr, value).value
      escaped_val = verbatim.escape_cpp_string(str_val, for_verbatim=False)
      self.value_map[op.result] = self.get_value(
          self.get_value(
              emitc.LiteralOp(
                  value=ir.StringAttr.get(escaped_val), result=result_type
              )
          ),
      )

  @emitter_common.register_visitor('clover.declare_builtin_type')
  @emitter_common.register_visitor('clover.declare_struct')
  def visit_declare_builtin_type(self, op: ir.Operation):
    logging.vlog(2, 'visit_declare_builtin_type: %s', op)
    # Symbol declaration, no C++ output needed.
    pass

  @emitter_common.register_visitor('clover.declare_enum')
  def visit_declare_enum(self, op: ir.Operation):
    logging.vlog(2, 'visit_declare_enum: %s', op)
    # Symbol declaration, no C++ output needed.
    pass

  @emitter_common.register_visitor('clover.format')
  def visit_format(self, op: ir.Operation):
    """Emits EmitC operations for a clover.format op."""
    formatting.emit_format(self, op)

  @emitter_common.register_visitor('clover.get_global_symbol')
  def visit_get_global_symbol(self, op: ir.Operation):
    """Emits EmitC operations to retrieve a symbol defined at global scope."""
    logging.vlog(2, 'visit_get_global_symbol: %s', op)
    member_access.emit_get_global_symbol(self, op)

  @emitter_common.register_visitor('clover.get_element')
  def visit_get_element(self, op: ir.Operation):
    """Emits EmitC operations for a list element access."""
    sequences.emit_get_element(self, op)

  @emitter_common.register_visitor('clover.get_instance_member')
  def visit_get_instance_member(self, op: ir.Operation):
    """Emits EmitC operations to retrieve a member from an op instance."""
    logging.vlog(2, 'visit_get_instance_member: %s', op)
    member_access.emit_get_instance_member(self, op)

  @emitter_common.register_visitor('clover.get_scoped_member')
  def visit_get_scoped_member(self, op: ir.Operation):
    """Emits EmitC operations to retrieve a static member of some type."""
    logging.vlog(2, 'visit_get_scoped_member: %s', op)
    member_access.emit_get_scoped_member(self, op)

  @emitter_common.register_visitor('arith.select')
  def visit_select(self, op: ir.Operation):
    """Emits `cond ? a : b` for an `arith.select`."""
    control_flow.emit_select(self, op)

  @emitter_common.register_visitor('scf.for')
  def visit_for(self, op: ir.Operation) -> ir.WalkResult:
    """Emits an `emitc.for` loop with local variables for loop-carried state."""
    return control_flow.emit_for(self, op)

  @emitter_common.register_visitor('scf.if')
  def visit_if(self, op: ir.Operation) -> ir.WalkResult:
    """Emits EmitC operations for a scf.if."""
    return control_flow.emit_if(self, op)

  @emitter_common.register_visitor('clover.list')
  def visit_list(self, op: ir.Operation):
    """Emits EmitC operations for a list."""
    sequences.emit_list(self, op)

  @emitter_common.register_visitor('clover.slice')
  def visit_slice(self, op: ir.Operation):
    """Emits EmitC operations for a list slice (`clover.slice`)."""
    sequences.emit_slice(self, op)

  @emitter_common.register_visitor('clover.unaryop')
  def visit_unaryop(self, op: ir.Operation):
    """Emits EmitC operations for a unary op."""

    logging.vlog(2, 'visit_unaryop: %s', op)
    kind = clover_attrs.UnaryOpKind(
        cast(ir.IntegerAttr, op.attributes['kind']).value
    )

    if kind == clover_attrs.UnaryOpKind.NOT:
      self.value_map[op.result] = self.get_value(
          emitc.LogicalNotOp(
              op.result.type, self._get_emitc_value(op.operands[0])
          )
      )
    elif kind == clover_attrs.UnaryOpKind.NEG:
      self.value_map[op.result] = self.get_value(
          emitc.UnaryMinusOp(
              op.result.type, self._get_emitc_value(op.operands[0])
          )
      )
    else:
      raise ValueError(f'Unsupported unary op kind: {kind}')

  @emitter_common.register_visitor('func.return')
  def visit_return(self, op: ir.Operation):
    """Emits EmitC operations for a return operation."""
    control_flow.emit_return(self, op)

  @emitter_common.register_visitor('builtin.module')
  @emitter_common.register_visitor('func.func')
  def visit_dummy(self, op: ir.Operation):
    pass

  def visit_unhandled(self, op: ir.Operation):
    raise ValueError(f'Unhandled op: {op.name}')


def _analyze_fallible_helpers(
    helper_funcs: Sequence[func.FuncOp],
    verifier_funcs: Sequence[func.FuncOp],
    struct_parents: Mapping[str, str | None] | None = None,
    enum_names: Set[str] = frozenset(),
) -> tuple[set[str], set[str]]:
  """Classifies fallible helpers and those needing an implicit op receiver arg."""
  helper_map = {_clean_sym(f.name.value): f for f in helper_funcs}
  for f in helper_funcs:
    unq = symbols.unqualified_cpp_func_name(_clean_sym(f.name.value))
    if unq not in helper_map:
      helper_map[unq] = f

  fallible_helpers: set[str] = set()
  for name, f in helper_map.items():
    if _has_direct_assert(f):
      clean = _clean_sym(f.name.value)
      fallible_helpers.update(
          (name, clean, symbols.unqualified_cpp_func_name(clean))
      )

  changed = True
  while changed:
    changed = False
    for name, f in helper_map.items():
      if name not in fallible_helpers:
        if any(c in fallible_helpers for c in _get_direct_callees(f)):
          clean = _clean_sym(f.name.value)
          fallible_helpers.update(
              (name, clean, symbols.unqualified_cpp_func_name(clean))
          )
          changed = True

  module_has_verifier_with_op_receiver = any(
      symbols.is_verifier_func(f)
      and 'clover_base_op' in f.attributes
      and _has_op_receiver_arg(f, struct_parents, enum_names)
      for f in verifier_funcs
  )

  fallible_helpers_needing_op_arg: set[str] = set()
  if module_has_verifier_with_op_receiver:
    for name, f in helper_map.items():
      if name in fallible_helpers and not _has_op_receiver_arg(
          f, struct_parents, enum_names
      ):
        clean = _clean_sym(f.name.value)
        fallible_helpers_needing_op_arg.update(
            (name, clean, symbols.unqualified_cpp_func_name(clean))
        )

  return fallible_helpers, fallible_helpers_needing_op_arg


def _clean_sym(sym: str) -> str:
  """Strips leading `@` and surrounding quotes from an MLIR symbol name."""
  return sym.lstrip('@').strip('"')


def _classify_func_op_receiver(
    input_func: func.FuncOp,
    *,
    is_verifier: bool,
    fallible_helpers: set[str],
    fallible_helpers_needing_op_arg: set[str],
    struct_parents: Mapping[str, str | None] | None = None,
    enum_names: Set[str] = frozenset(),
) -> tuple[bool, bool, bool]:
  """Returns `(is_fallible, needs_op_arg, has_op_receiver)` for `input_func`."""
  clean_func_name = _clean_sym(input_func.name.value)
  unqualified_name = symbols.unqualified_cpp_func_name(clean_func_name)
  is_fallible = (not is_verifier) and (
      clean_func_name in fallible_helpers
      or unqualified_name in fallible_helpers
  )
  needs_op_arg = is_fallible and (
      clean_func_name in fallible_helpers_needing_op_arg
      or unqualified_name in fallible_helpers_needing_op_arg
  )
  if is_verifier:
    has_op_receiver = 'clover_base_op' in input_func.attributes and (
        _has_op_receiver_arg(input_func, struct_parents, enum_names)
    )
  elif is_fallible:
    has_op_receiver = needs_op_arg or _has_op_receiver_arg(
        input_func, struct_parents, enum_names
    )
  else:
    has_op_receiver = False
  return is_fallible, needs_op_arg, has_op_receiver


def _emit_function(
    module: ir.Module,
    input_func: func.FuncOp,
    *,
    cpp_func_name: str,
    emit_assert_notes: bool,
    emit_mutation_hooks: bool,
    emit_source_locations: bool,
    enum_names: Set[str] = frozenset(),
    fallible_helpers: set[str],
    fallible_helpers_needing_op_arg: set[str],
    is_verifier: bool,
    logical_result_type: ir.Type,
    resolved_default: str,
    resolved_map: dict[str, str],
    resolved_target: str,
    struct_parents: Mapping[str, str | None] | None = None,
    symbol_map: dict[str, str],
) -> None:
  """Lowers a single Clover `func.FuncOp` (helper or verifier) to EmitC."""
  clover_func_name = input_func.name.value
  is_fallible, needs_op_arg, has_op_receiver = _classify_func_op_receiver(
      input_func,
      is_verifier=is_verifier,
      fallible_helpers=fallible_helpers,
      fallible_helpers_needing_op_arg=fallible_helpers_needing_op_arg,
      struct_parents=struct_parents,
      enum_names=enum_names,
  )

  clover_result_types = ir.FunctionType(input_func.type).results
  has_value_return = any(
      not isinstance(types_mod.parse_clover_type(str(t)), types_mod.NoneType)
      for t in clover_result_types
  )
  returns_failure_or = is_fallible and has_value_return

  emitter = CppEmitter(
      module,
      resolved_map,
      resolved_default,
      symbol_to_namespace=symbol_map,
      is_verifier=is_verifier,
      has_op_receiver=has_op_receiver,
      func_name=clover_func_name,
      target_namespace=resolved_target,
      emit_assert_notes=emit_assert_notes,
      emit_source_locations=emit_source_locations,
      emit_mutation_hooks=emit_mutation_hooks,
      fallible_helpers=fallible_helpers,
      fallible_helpers_needing_op_arg=fallible_helpers_needing_op_arg,
      is_fallible_helper=is_fallible,
      returns_failure_or=returns_failure_or,
  )

  if returns_failure_or:
    inner_emitc_types = [
        namespaces.map_type(emitter, t)
        for t in clover_result_types
        if not isinstance(emitter.get_clover_type(t), types_mod.NoneType)
    ]
    inner_type_str = namespaces.get_cpp_type_name(emitter, inner_emitc_types[0])
    failure_or_base = namespaces.strip_enclosing_namespaces(
        'mlir::FailureOr', resolved_target
    )
    emitter.failure_or_type_str = f'{failure_or_base}<{inner_type_str}>'
    emitter.failure_or_return_type = ir.Type.parse(
        f'!emitc.opaque<"{emitter.failure_or_type_str}">'
    )

  clover_args = input_func.entry_block.arguments
  emitc_input_types = [
      namespaces.map_type(emitter, arg.type) for arg in clover_args
  ]
  if needs_op_arg:
    verbatim.emit_raw_line('template <typename CloverOpT>')
    emitc_input_types = [
        ir.Type.parse('!emitc.opaque<"CloverOpT">')
    ] + emitc_input_types

  if is_verifier or (is_fallible and not returns_failure_or):
    emitc_result_types: list[ir.Type] = [logical_result_type]
  elif is_fallible and returns_failure_or:
    assert emitter.failure_or_return_type is not None
    emitc_result_types = [emitter.failure_or_return_type]
  else:
    emitc_result_types = [
        namespaces.map_type(emitter, t)
        for t in clover_result_types
        if not isinstance(emitter.get_clover_type(t), types_mod.NoneType)
    ]

  func_type = ir.FunctionType.get(
      inputs=emitc_input_types,
      results=emitc_result_types,
  )
  main_func = func.FuncOp(name=cpp_func_name, type=func_type)
  entry_block = main_func.add_entry_block()
  emitc_args = entry_block.arguments

  if needs_op_arg:
    emitter.fn_args.append(emitc_args[0])
    for clover_arg, emitc_arg in zip(clover_args, emitc_args[1:]):
      emitter.value_map[clover_arg] = emitc_arg
      emitter.fn_args.append(emitc_arg)
  else:
    for clover_arg, emitc_arg in zip(clover_args, emitc_args):
      emitter.value_map[clover_arg] = emitc_arg
      emitter.fn_args.append(emitc_arg)

  with ir.InsertionPoint(entry_block):
    emitter.translate(input_func)


def _emit_helper_functions(
    helper_funcs: Sequence[func.FuncOp],
    resolved_target: str,
    emit_fn: Callable[[func.FuncOp, bool, str], None],
) -> None:
  """Emits non-verifier helper functions inside an anonymous namespace."""
  if not helper_funcs:
    return
  verbatim.emit_raw_line()
  verbatim.emit_raw_line('namespace {')

  groups = symbols.group_funcs_by_cpp_namespace(helper_funcs)
  for group_ns, group_funcs in groups:
    if group_ns is not None:
      symbols.validate_module_namespace(
          group_ns.split(symbols.MODULE_SEP),
          target_namespace=resolved_target,
          context=f'namespace "{group_ns}"',
      )
      verbatim.emit_raw_line()
      verbatim.emit_raw_line(f'namespace {group_ns} {{')
      sub_module = builtin.ModuleOp()
      with ir.InsertionPoint(sub_module.body):
        for f in group_funcs:
          verbatim.emit_raw_line()
          emit_fn(f, False, symbols.unqualified_cpp_func_name(f.name.value))
      verbatim.emit_raw_line()
      verbatim.emit_raw_line(f'}}  // namespace {group_ns}')
    else:
      for f in group_funcs:
        verbatim.emit_raw_line()
        emit_fn(f, False, symbols.unqualified_cpp_func_name(f.name.value))

  verbatim.emit_raw_line()
  verbatim.emit_raw_line('}  // namespace')


_MLIR_VALUE_OR_TYPE_OPAQUES = frozenset({
    '!emitc.opaque<"Type">',
    '!emitc.opaque<"Value">',
    '!emitc.opaque<"mlir::Type">',
    '!emitc.opaque<"mlir::Value">',
})


def _isinstance_subject_is_mlir(
    ir_type: ir.Type,
    struct_parents: Mapping[str, str | None] | None = None,
) -> bool:
  """Returns whether `ir_type` lowers to `mlir::Value` or `mlir::Type`."""
  type_str = str(ir_type)
  if type_str in _MLIR_VALUE_OR_TYPE_OPAQUES:
    return True
  try:
    clover_t = types_mod.parse_clover_type(type_str)
  except ValueError:
    return False
  if isinstance(
      clover_t,
      (
          types_mod.AnyType,
          types_mod.CloverType,
          types_mod.RuntimeType,
          types_mod.TypeMetaType,
          types_mod.ValueType,
      ),
  ):
    return True
  return isinstance(clover_t, types_mod.TypeRef) and (
      namespaces.is_value_struct_name(struct_parents, clover_t.name_val)
  )


def _skips_str_type_header(
    use: ir.OpOperand,
    struct_parents: Mapping[str, str | None] | None = None,
) -> bool:
  """Returns whether a `@str` use does not emit `mlir::clover::StringType`."""
  if builtins.is_isinstance_target_use(use):
    return not _isinstance_subject_is_mlir(
        use.owner.operands[0].type, struct_parents
    )
  if member_access.is_str_compare_use(use):
    other_idx = 1 - use.operand_number
    return member_access.is_str_global_symbol_val(use.owner.operands[other_idx])
  return False


def _emit_includes(
    module: ir.Module,
    headers: Sequence[str],
    banner_note: str | None,
    emit_mutation_hooks: bool,
    emit_assert_notes: bool = False,
    op_receiver_funcs: Sequence[func.FuncOp] = (),
    self_header: str | None = None,
    emitted_funcs: Sequence[func.FuncOp] | None = None,
    struct_parents: Mapping[str, str | None] | None = None,
    verified_structs: set[str] | None = None,
) -> None:
  """Emits file banner lines and `#include` directives for `module`."""
  for line in namespaces.format_banner_lines(banner_note):
    verbatim.emit_raw_line(line)
  if self_header:
    utils.validate_include_header(self_header, '--self_header')
    emitc.IncludeOp(include=self_header, is_standard_include=False)
    verbatim.emit_raw_line()
  emitc.IncludeOp(include='algorithm', is_standard_include=True)
  emitc.IncludeOp(include='cassert', is_standard_include=True)
  emitc.IncludeOp(include='cmath', is_standard_include=True)
  emitc.IncludeOp(include='cstddef', is_standard_include=True)
  emitc.IncludeOp(include='cstdint', is_standard_include=True)
  emitc.IncludeOp(include='limits', is_standard_include=True)
  emitc.IncludeOp(include='optional', is_standard_include=True)
  emitc.IncludeOp(include='string', is_standard_include=True)
  emitc.IncludeOp(include='vector', is_standard_include=True)
  for header in headers:
    utils.validate_include_header(header, 'header')
    emitc.IncludeOp(include=header, is_standard_include=False)
  emitc.IncludeOp(
      include='llvm/ADT/STLExtras.h',
      is_standard_include=False,
  )
  emitc.IncludeOp(
      include=(
          'llvm/Support/MathExtras.h'
      ),
      is_standard_include=False,
  )
  has_assert_notes = False
  has_clover_string = False
  has_constant_int = False
  has_quantized = False
  has_standalone_format = False

  if emit_assert_notes:

    def scan_for_assert_notes(op: ir.Operation) -> ir.WalkResult:
      nonlocal has_assert_notes
      if (
          op.name == 'clover.assert_'
          and formatting.extract_assert_note_info(op.location) is not None
      ):
        has_assert_notes = True
        return ir.WalkResult.INTERRUPT
      return ir.WalkResult.ADVANCE

    for func_op in op_receiver_funcs:
      func_op.operation.walk(scan_for_assert_notes)
      if has_assert_notes:
        break

  def scan_for_includes(op: ir.Operation) -> ir.WalkResult:
    nonlocal has_clover_string, has_constant_int, has_quantized
    nonlocal has_standalone_format
    if (
        op.name == 'clover.format'
        and not formatting.only_used_as_assert_message(op)
    ):
      has_standalone_format = True
    elif op.name == 'clover.call' and 'callee' in op.attributes:
      callee_attr = op.attributes['callee']
      callee_val = getattr(callee_attr, 'value', str(callee_attr))
      callee = callee_val[-1] if isinstance(callee_val, list) else callee_val
      if builtins.is_constant_matcher_builtin(callee):
        has_constant_int = True
      elif builtins.is_raw_ostream_builtin(callee):
        has_standalone_format = True
    elif op.name == 'clover.get_global_symbol' and 'name' in op.attributes:
      name_attr = op.attributes['name']
      name_val = getattr(name_attr, 'value', str(name_attr))
      raw_sym = name_val[-1] if isinstance(name_val, list) else str(name_val)
      sym = _clean_sym(raw_sym)
      if sym == 'quantized':
        has_quantized = True
      elif member_access.is_str_global_symbol_val(op.result):
        uses = list(op.result.uses)
        if not uses or any(
            not _skips_str_type_header(u, struct_parents) for u in uses
        ):
          has_clover_string = True
    elif op.name == 'clover.declare_struct':
      sym_attr = op.attributes.get('sym_name')
      struct_name = (
          ir.StringAttr(sym_attr).value if sym_attr is not None else None
      )
      if verified_structs is not None and struct_name not in verified_structs:
        return ir.WalkResult.ADVANCE
      members_attr = op.attributes.get('members')
      if isinstance(members_attr, ir.ArrayAttr):
        for member in members_attr:
          if not isinstance(member, ir.DictAttr) or 'type' not in member:
            continue
          member_type_str = str(member['type'])
          if '!clover.value<!clover.string>' in member_type_str:
            has_clover_string = True
          if '!clover.value<!clover.imported_mlir_type>' in member_type_str:
            has_quantized = True
    return ir.WalkResult.ADVANCE

  if emitted_funcs is None:
    # Walk (rather than scan top-level blocks) so ops nested in `scf.if` /
    # `scf.for` regions are found too.
    module.operation.walk(scan_for_includes)
  else:
    for top_op in module.body.operations:
      if top_op.name == 'clover.declare_struct':
        scan_for_includes(top_op.operation)
    for f in emitted_funcs:
      f.operation.walk(scan_for_includes)
  if has_standalone_format:
    emitc.IncludeOp(
        include=(
            'llvm/Support/raw_ostream.h'
        ),
        is_standard_include=False,
    )
  emitc.IncludeOp(
      include='mlir/AsmParser/AsmParser.h',
      is_standard_include=False,
  )
  if has_quantized:
    emitc.IncludeOp(
        include=(
            'mlir/Dialect/Quant/IR/QuantTypes.h'
        ),
        is_standard_include=False,
    )
  if has_assert_notes:
    emitc.IncludeOp(
        include=(
            'mlir/IR/Diagnostics.h'
        ),
        is_standard_include=False,
    )
    emitc.IncludeOp(
        include='mlir/IR/Location.h',
        is_standard_include=False,
    )
  if has_constant_int:
    emitc.IncludeOp(
        include='mlir/IR/Matchers.h',
        is_standard_include=False,
    )
  emitc.IncludeOp(
      include='mlir/IR/Value.h',
      is_standard_include=False,
  )
  emitc.IncludeOp(
      include='mlir/Support/LogicalResult.h',
      is_standard_include=False,
  )
  if emit_mutation_hooks:
    emitc.IncludeOp(
        include='clover/testing/differential/mutation_hook.h',
        is_standard_include=False,
    )
  if has_clover_string:
    # Callers compiling generated C++ that references `mlir::clover::StringType`
    # must depend on the Clover `ir:ir` target (not added to
    # `clover_verifier_library` unconditionally so standalone verifiers do not
    # pull in the Clover dialect; note `ir:ir` is currently scoped to Clover
    # subpackages).
    emitc.IncludeOp(
        include='clover/ir/types.h',
        is_standard_include=False,
    )


def _get_direct_callees(func_op: func.FuncOp) -> set[str]:
  """Returns the direct `clover.call` callee symbol names within `func_op`."""
  callees: set[str] = set()

  def check_call(op: ir.Operation) -> ir.WalkResult:
    if op.name == 'clover.call' and 'callee' in op.attributes:
      c_attr = op.attributes['callee']
      c_val = getattr(c_attr, 'value', str(c_attr))
      c_str = c_val[-1] if isinstance(c_val, list) else c_val
      clean = _clean_sym(c_str)
      callees.add(clean)
      callees.add(symbols.unqualified_cpp_func_name(clean))
    return ir.WalkResult.ADVANCE

  func_op.operation.walk(check_call)
  return callees


def _has_direct_assert(func_op: func.FuncOp) -> bool:
  """Returns whether `func_op` directly contains a `clover.assert_` op."""
  found = False

  def check_op(op: ir.Operation) -> ir.WalkResult:
    nonlocal found
    if op.name == 'clover.assert_':
      found = True
      return ir.WalkResult.INTERRUPT
    return ir.WalkResult.ADVANCE

  func_op.operation.walk(check_op)
  return found


def _has_op_receiver_arg(
    func_op: func.FuncOp,
    struct_parents: Mapping[str, str | None] | None = None,
    enum_names: Set[str] = frozenset(),
) -> bool:
  """Returns whether `func_op`'s first argument is an op receiver (not a value)."""
  if not func_op.entry_block.arguments:
    return False
  first_arg_type_str = str(func_op.entry_block.arguments[0].type)
  if types_mod.TypeRef.matches(first_arg_type_str):
    name = types_mod.TypeRef.parse(first_arg_type_str).name_val
    if name in enum_names:
      return False
    return not namespaces.is_value_struct_name(struct_parents, name)
  return first_arg_type_str.startswith('!emitc.opaque<')


def emit_cpp(
    module: ir.Module,
    headers: Sequence[str],
    banner_note: str | None = None,
    dialect_to_namespace: dict[str, str] | None = None,
    default_namespace: str | None = None,
    target_namespace: str | None = None,
    emit_source_locations: bool = False,
    emit_mutation_hooks: bool = False,
    emit_assert_notes: bool = False,
    self_header: str | None = None,
):
  """Emits C++ code from the given IR code."""
  if not headers:
    raise ValueError(
        'At least one header must be provided via headers / --headers.'
    )
  symbol_map, resolved_map, resolved_default, resolved_target = (
      namespaces.resolve_namespaces(
          module,
          dialect_to_namespace=dialect_to_namespace,
          default_namespace=default_namespace,
          target_namespace=target_namespace,
      )
  )
  funcs = [op for op in module.body.operations if isinstance(op, func.FuncOp)]
  if not funcs:
    raise ValueError('No function found in input module')

  helper_funcs = [
      f
      for f in funcs
      if not symbols.is_verifier_func(f)
      and not symbols.is_shadowed_symbol(f.name.value)
  ]
  struct_parents = namespaces.collect_struct_parents(module)
  enum_names = namespaces.collect_enum_names(module)
  verifier_funcs = [f for f in funcs if symbols.is_verifier_func(f)]
  fallible_helpers, fallible_helpers_needing_op_arg = _analyze_fallible_helpers(
      helper_funcs, verifier_funcs, struct_parents, enum_names
  )
  op_receiver_funcs = [
      f
      for f in helper_funcs
      if _classify_func_op_receiver(
          f,
          is_verifier=False,
          fallible_helpers=fallible_helpers,
          fallible_helpers_needing_op_arg=fallible_helpers_needing_op_arg,
          struct_parents=struct_parents,
          enum_names=enum_names,
      )[2]
  ] + [
      f
      for f in verifier_funcs
      if _classify_func_op_receiver(
          f,
          is_verifier=True,
          fallible_helpers=fallible_helpers,
          fallible_helpers_needing_op_arg=fallible_helpers_needing_op_arg,
          struct_parents=struct_parents,
          enum_names=enum_names,
      )[2]
  ]

  verified_structs = {
      ir.StringAttr(f.attributes['clover_base_op']).value
      for f in verifier_funcs
      if 'clover_base_op' in f.attributes
  }
  _emit_includes(
      module,
      headers,
      banner_note,
      emit_mutation_hooks,
      emit_assert_notes=emit_assert_notes,
      op_receiver_funcs=op_receiver_funcs,
      self_header=self_header,
      emitted_funcs=helper_funcs + verifier_funcs,
      struct_parents=struct_parents,
      verified_structs=verified_structs,
  )

  verbatim.emit_raw_line()
  verbatim.emit_raw_line(f'namespace {resolved_target} {{')
  # Generated verifiers mirror their Clover specs statement-for-statement, so
  # large specs yield long functions; exempt them from cpplint's length check.
  verbatim.emit_raw_line()
  verbatim.emit_raw_line('// NOLINTBEGIN(readability/fn_size)')

  logical_result_str = namespaces.strip_enclosing_namespaces(
      'mlir::LogicalResult', resolved_target
  )
  logical_result_type = ir.Type.parse(f'!emitc.opaque<"{logical_result_str}">')

  def emit_fn(
      input_func: func.FuncOp, is_verifier: bool, cpp_func_name: str
  ) -> None:
    _emit_function(
        module,
        input_func,
        cpp_func_name=cpp_func_name,
        emit_assert_notes=emit_assert_notes,
        emit_mutation_hooks=emit_mutation_hooks,
        emit_source_locations=emit_source_locations,
        enum_names=enum_names,
        fallible_helpers=fallible_helpers,
        fallible_helpers_needing_op_arg=fallible_helpers_needing_op_arg,
        is_verifier=is_verifier,
        logical_result_type=logical_result_type,
        resolved_default=resolved_default,
        resolved_map=resolved_map,
        resolved_target=resolved_target,
        struct_parents=struct_parents,
        symbol_map=symbol_map,
    )

  _emit_helper_functions(helper_funcs, resolved_target, emit_fn)

  for f in verifier_funcs:
    verbatim.emit_raw_line()
    emit_fn(f, True, symbols.unqualified_cpp_func_name(f.name.value))

  verbatim.emit_raw_line()
  verbatim.emit_raw_line('// NOLINTEND(readability/fn_size)')
  verbatim.emit_raw_line()
  verbatim.emit_raw_line(f'}}  // namespace {resolved_target}')
