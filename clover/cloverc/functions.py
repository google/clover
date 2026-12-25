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

"""Function and class definition compilation for cloverc."""

import ast
from collections.abc import Sequence
from typing import Any, cast

from absl import logging
from clover import clover_ops
from clover import symbols
from clover import types as types_mod
from clover.cloverc import ast_utils
from clover.cloverc import attributes
from clover.cloverc import builtins
from clover.cloverc import comptime_eval
from clover.cloverc import context as context_mod
from clover.cloverc import control_flow
from clover.cloverc import ir_utils
from clover.cloverc import narrowing
from clover.cloverc import scope as scope_mod
from clover.cloverc import value_resolver
from mlir import ir
from mlir.dialects import func

# TableGen `ConfinedAttr` integer constraints that `json_extractor` records in
# `StructType.member_constraints`, mapped to the comparison against zero that
# enforces each one and the word used in its diagnostic. See
# `emit_member_constraint_asserts`.
INT_CONFINEMENT_CHECKS: dict[str, tuple[type[ast.cmpop], str]] = {
    'IntNonNegative': (ast.GtE, 'whose value is non-negative'),
    'IntPositive': (ast.Gt, 'whose value is positive'),
}


def _canonicalize_class_constant(
    sym: scope_mod.ResolvedNode, loc: ir.Location
) -> scope_mod.ResolvedNode:
  """Canonicalizes constant-valued symbols to `clover.literal` operations."""
  if sym.is_constant and sym.constant_value is not None:
    const_op = ir_utils.emit_constant(
        sym.constant_value,
        sym.type,
        loc=loc,
    )
    return scope_mod.ResolvedNode(
        ir_utils.as_value(const_op),
        sym.type,
        constant_value=sym.constant_value,
    )
  return sym


def _check_verify_signature(
    verify_def: ast.FunctionDef,
    node: ast.ClassDef,
    ctx: context_mod.CompilationContext,
) -> None:
  """Enforces that verify() only accepts `(self)` as parameter."""
  if (
      len(verify_def.args.args) != 1
      or verify_def.args.args[0].arg != 'self'
      or verify_def.args.vararg
      or verify_def.args.kwonlyargs
      or verify_def.args.kwarg
      or verify_def.args.defaults
      or verify_def.args.kw_defaults
  ):
    raise ValueError(
        'verify() must only accept "self" parameter @ '
        f'{ctx.get_location_str(node)}'
    )


def _class_constant_targets(
    stmt: ast.Assign | ast.AnnAssign,
    enclosing_class_type: types_mod.StructType,
    node: ast.ClassDef,
    ctx: context_mod.CompilationContext,
) -> list[str]:
  """Extracts and validates target names for a class-constant assignment."""
  targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
  target_names: list[str] = []
  for target in targets:
    if not isinstance(target, ast.Name):
      raise ValueError(
          'Only simple name assignments are supported @'
          f' {ctx.get_location_str(stmt)}'
      )
    target_name = target.id
    is_shaped_type_member = (
        types_mod.is_shaped_struct(enclosing_class_type)
        and target_name == 'type'
    )
    if enclosing_class_type.has_member(target_name) or is_shaped_type_member:
      raise ValueError(
          f'Class constant `{target_name}` in verifier class `{node.name}`'
          f' collides with member `{target_name}` of'
          f' `{enclosing_class_type.mnemonic()}` @'
          f' {ctx.get_location_str(stmt)}'
      )
    target_names.append(target_name)
  return target_names


def _emit_getattr(converter: Any, node: ast.Call) -> None:
  """Lowers `getattr(obj, <comptime str>)` by synthesizing an attribute access."""
  loc = converter._get_location(node)
  if len(node.args) != 2 or node.keywords:
    raise ValueError(
        f'getattr() requires exactly 2 arguments, got {len(node.args)} @ {loc}'
    )

  attr_name = ast_utils.get_constant_str_value(node.args[1])
  if attr_name is None:
    resolved_attr = converter._visit_node(node.args[1])
    if resolved_attr.is_constant and isinstance(
        resolved_attr.constant_value, str
    ):
      attr_name = resolved_attr.constant_value

  if attr_name is None or not isinstance(attr_name, str) or not attr_name:
    raise ValueError(
        'getattr() attribute name must be a non-empty compile-time string'
        f' literal, got {ast.dump(node.args[1])} @'
        f' {converter._get_location(node.args[1])}'
    )

  synthetic_attr = ast.copy_location(
      ast.Attribute(value=node.args[0], attr=attr_name, ctx=ast.Load()), node
  )
  attributes.emit_attribute(converter, synthetic_attr)
  resolved = converter._get_resolved_node(synthetic_attr)
  converter.resolved_nodes[node] = resolved
  if synthetic_attr in converter.node_narrowings:
    converter.node_narrowings[node] = converter.node_narrowings[synthetic_attr]


def _evaluate_class_constants(
    const_stmts: Sequence[ast.Assign | ast.AnnAssign],
    enclosing_class_type: types_mod.StructType,
    node: ast.ClassDef,
    ctx: context_mod.CompilationContext,
    converter_cls: Any,
    const_block: ir.Block,
) -> None:
  """Evaluates class-body constants in staging block and binds to current scope."""
  ctx.current_scope.class_struct_mnemonic = enclosing_class_type.mnemonic()
  with ctx.insertion_guard(const_block):
    const_converter = converter_cls(ctx=ctx)
    for stmt in const_stmts:
      target_names = _class_constant_targets(
          stmt, enclosing_class_type, node, ctx
      )
      if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
        raise ValueError(
            f'Class constant `{target_names[0]}` in verifier class'
            f' `{node.name}` must have an initializer @'
            f' {ctx.get_location_str(stmt)}'
        )

      const_converter.visit(stmt)
      stmt_loc = ctx.get_ir_location(stmt)
      for target_name in target_names:
        sym = ctx.current_scope.get_symbol(target_name)
        if not value_resolver.is_compile_time_constant_node(sym):
          raise ValueError(
              f'Class constant `{target_name}` in verifier class'
              f' `{node.name}` must be a compile-time constant @'
              f' {ctx.get_location_str(stmt)}'
          )
        sym = _canonicalize_class_constant(sym, stmt_loc)
        ctx.current_scope.add_symbol(target_name, sym)
        ctx.current_scope.class_constants[target_name] = sym
  ctx.current_scope.symbol_table.clear()


def _validate_class_body(
    node: ast.ClassDef,
    ctx: context_mod.CompilationContext,
) -> list[ast.Assign | ast.AnnAssign]:
  """Validates verifier class body statements and returns constant assignments."""
  verify_stmt = [
      stmt
      for stmt in node.body
      if isinstance(stmt, ast.FunctionDef) and stmt.name == 'verify'
  ]
  if len(verify_stmt) != 1:
    raise ValueError(
        f'Verifier class {node.name} does not define exactly one "verify"'
        f' method. @ {ctx.get_location_str(node)}'
    )

  const_stmts: list[ast.Assign | ast.AnnAssign] = []
  for idx, stmt in enumerate(node.body):
    if (
        idx == 0
        and isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    ):
      continue
    if isinstance(stmt, ast.FunctionDef) and stmt.name == 'verify':
      continue
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
      const_stmts.append(stmt)
    else:
      raise ValueError(
          f'Unsupported statement in verifier class {node.name}:'
          f' {type(stmt).__name__}; only a docstring, constant assignments,'
          f' and verify(self) are allowed @ {ctx.get_location_str(stmt)}'
      )
  return const_stmts


def _verifier_op_struct(
    node: ast.ClassDef,
    ctx: context_mod.CompilationContext,
) -> types_mod.StructType:
  """Extracts and validates the target operation StructType from verifier class bases."""
  base_names = []
  for base in node.bases:
    if isinstance(base, ast.Attribute):
      if not isinstance(base.value, ast.Name):
        raise ValueError(
            f'Unsupported base type: {type(base.value)} @'
            f' {ctx.get_location_str(node)}'
        )
      base_names.append(f'{base.value.id}.{base.attr}')
    else:
      raise ValueError(
          f'Unsupported base type: {type(base)} @ {ctx.get_location_str(node)}'
      )

  if 'clover.Verifier' not in base_names:
    raise ValueError(
        f'Verifier class {node.name} does not inherit from clover.Verifier'
        f' @ {ctx.get_location_str(node)}'
    )
  total_bases = len(base_names)
  base_names.remove('clover.Verifier')
  if len(base_names) != 1:
    noun = 'base' if total_bases == 1 else 'bases'
    raise ValueError(
        f'Verifier class {node.name} has {total_bases} {noun}, expected 2:'
        ' clover.Verifier and one target op class @'
        f' {ctx.get_location_str(node)}'
    )
  op_class = base_names[0]

  try:
    enclosing_class_type = ctx.current_scope.get_type(op_class)
  except ValueError as e:
    raise ValueError(
        f'Target op class {op_class!r} was not found in the TableGen JSON'
        f' schema @ {ctx.get_location_str(node)}'
    ) from e
  if not isinstance(enclosing_class_type, types_mod.StructType):
    raise ValueError(
        f'Enclosing class {op_class} is not a struct type:'
        f' {enclosing_class_type} @ {ctx.get_location_str(node)}'
    )
  return enclosing_class_type


def _has_value_to_bare_any(
    expected: types_mod.Type, actual: types_mod.Type
) -> bool:
  """Returns whether `actual` supplies a `ValueType` for a bare `AnyType`.

  `ValueType(AnyType())` (`value[Any]`) is intentionally allowed because it
  preserves SSA value semantics rather than erasing the wrapper.

  Args:
    expected: The target Clover type annotation.
    actual: The supplied Clover value type.

  Returns:
    True if `actual` matches a `ValueType` (including inside `list` or
    `optional`) against a bare `AnyType` position in `expected`.
  """
  if isinstance(expected, types_mod.AnyType):
    return types_mod.contains_value_type(actual)
  if isinstance(expected, types_mod.ListType) and isinstance(
      actual, types_mod.ListType
  ):
    return _has_value_to_bare_any(expected.element_type, actual.element_type)
  if isinstance(expected, types_mod.OptionalType) and isinstance(
      actual, types_mod.OptionalType
  ):
    return _has_value_to_bare_any(expected.inner_type, actual.inner_type)
  return False


def collect_captured_entries(
    converter: Any,
    node: ast.FunctionDef,
    explicit_arg_names: set[str],
) -> list[tuple[str, types_mod.Type, Any]]:
  """Collects outer local symbols referenced by a nested `FunctionDef`.

  Walks `ast_utils.find_free_names(node)` (and any transitive captures of
  enclosing local functions it calls) and returns `(name, type,
  constant_value)` triples for symbols bound in enclosing function scopes.

  Args:
    converter: The CloverConverter instance.
    node: The nested `ast.FunctionDef` node.
    explicit_arg_names: Parameter names explicitly declared on `node`.

  Returns:
    A list of `(name, type, constant_value)` tuples in deterministic order.
  """
  module_scope = converter.scope.get_module_scope()
  root_scope = converter.scope.get_root_scope()
  seen_captures: set[str] = set()
  captured_entries: list[tuple[str, types_mod.Type, Any]] = []
  worklist = list(ast_utils.find_free_names(node))
  while worklist:
    free_name = worklist.pop(0)
    if free_name in seen_captures or free_name in explicit_arg_names:
      continue
    curr: scope_mod.Scope | None = converter.scope
    local_resolved: scope_mod.ResolvedNode | None = None
    while (
        curr is not None and curr is not module_scope and curr is not root_scope
    ):
      if free_name in curr.symbol_table:
        candidate = curr.symbol_table[free_name]
        if candidate.poison_error is None:
          local_resolved = candidate
        break
      curr = curr.parent
    if local_resolved is None:
      continue
    if isinstance(local_resolved.type, types_mod.FunctionType):
      for cap_name in local_resolved.type.captured_params:
        if cap_name not in seen_captures and cap_name not in explicit_arg_names:
          worklist.append(cap_name)
    elif isinstance(local_resolved.value, (ir.Value, ir.OpView)):
      seen_captures.add(free_name)
      captured_entries.append((
          free_name,
          local_resolved.type,
          local_resolved.constant_value,
      ))
  return captured_entries


def consider_classdef(
    node: ast.ClassDef,
    ctx: context_mod.CompilationContext,
    converter_cls: Any = None,
) -> None:
  """Determines if the ClassDef is a Clover Verifier and, if so, processes it.

  To be considered a Verifier, the class must inherit from "clover.Verifier" and
  some dialect-specific target class and define a "verify" method.

  Args:
    node: The ClassDef node to consider.
    ctx: The CompilationContext for compilation state and locations.
    converter_cls: Optional CloverConverter class or factory. If None, it is
      lazily imported from `cloverc_lib`.
  """
  enclosing_class_type = _verifier_op_struct(node, ctx)
  const_stmts = _validate_class_body(node, ctx)
  verify_def = next(
      stmt
      for stmt in node.body
      if isinstance(stmt, ast.FunctionDef) and stmt.name == 'verify'
  )
  _check_verify_signature(verify_def, node, ctx)

  if converter_cls is None:
    import importlib  # pylint: disable=g-import-not-at-top

    cloverc_lib_mod = importlib.import_module('clover.cloverc.cloverc_lib')
    converter_cls = cloverc_lib_mod.CloverConverter

  class_loc = ctx.get_ir_location(node)
  with ctx.scope_guard(), control_flow.staging_block(class_loc) as const_block:
    _evaluate_class_constants(
        const_stmts,
        enclosing_class_type,
        node,
        ctx,
        converter_cls,
        const_block,
    )
    converter = converter_cls(ctx=ctx, enclosing_class=enclosing_class_type)
    converter.visit(verify_def)


def emit_call(converter: Any, node: ast.Call) -> None:
  """Compiles a function call.

  For now, we only support returning a single value for easy C++'s sake,
  but we can consider somehow handling this later if it'd be beneficial.

  Args:
    converter: The CloverConverter instance.
    node: The AST node representing the function call.
  """
  logging.vlog(2, f'visit_Call: {ast.dump(node)}')

  if isinstance(node.func, ast.Name) and node.func.id == 'getattr':
    _emit_getattr(converter, node)
    return

  if node.keywords:
    kw_names = ', '.join(
        kw.arg if kw.arg is not None else '**kwargs' for kw in node.keywords
    )
    raise ValueError(
        f'Keyword arguments ({kw_names}) are not supported in function calls;'
        f' pass arguments positionally @ {converter._get_location(node)}'
    )

  resolved_func = converter._visit_node(node.func)
  func_val = cast(ir.Value, resolved_func.value)
  func_type = resolved_func.type

  if not isinstance(func_type, types_mod.FunctionType):
    raise ValueError(
        f'Called object is not a function (got {func_type}) @'
        f' {converter._get_location(node)}'
    )
  callee_name = ir.StringAttr(getattr(func_val, 'attributes')['sym_name']).value
  expected_inputs = builtins.get_expected_inputs(
      callee_name,
      len(node.args),
      func_type,
      converter._get_location(node),
      wrap_ssa_values=converter.ctx.wrap_ssa_values,
  )

  # `all()` and `any()` unroll their statically-sized sequence argument into
  # `clover.binop` chains rather than materializing a `clover.list` and
  # emitting a `clover.call`.
  if (kind := control_flow.BOOLEAN_REDUCTIONS.get(callee_name)) is not None:
    control_flow.emit_boolean_reduction(converter, node, callee_name, kind)
    return

  args = []
  arg_types = []
  for i, (arg, expected_type) in enumerate(zip(node.args, expected_inputs)):
    coerced = converter._coerce_constant(arg, expected_type)
    if coerced is not None:
      arg_value, arg_type = coerced
    else:
      resolved_arg = converter._visit_node(arg)
      arg_value = cast(ir.Value, resolved_arg.value)
      arg_type = resolved_arg.type
    if arg_type is None or not expected_type.describes(arg_type):
      raise ValueError(
          f'Function {callee_name} requires matching operand types, '
          f'but got {arg_type} instead of {expected_type} for arg #{i} @'
          f' {converter._get_location(node)}'
      )
    if callee_name not in builtins.BUILTIN_FN_MAP:
      reject_value_to_bare_any(
          expected_type,
          arg_type,
          f'Function {callee_name} arg #{i}',
          converter.ctx.get_ir_location(node),
      )
    assert arg_value is not None, (
        f'Expected SSA value for node: {ast.dump(arg)} @'
        f' {converter._get_location(arg)}'
    )
    arg_value = value_resolver.coerce_struct_value(
        arg_value,
        expected_type,
        converter.scope,
        converter.ctx.get_ir_location(arg),
        narrowed_type=arg_type,
    )
    args.append(arg_value)
    arg_types.append(arg_type)
  captured_args: list[ir.Value] = []
  for cap_name in func_type.captured_params:
    cap_sym = converter.scope.get_symbol(cap_name)
    cap_val = ir_utils.as_value(cap_sym.value)
    assert isinstance(cap_val, ir.Value), (
        f'Expected SSA value for captured symbol {cap_name} in call to'
        f' {callee_name}, got {type(cap_val)} @ {converter._get_location(node)}'
    )
    captured_args.append(cap_val)

  # TODO: Handle this or any builtin out-of-line.
  isinstance_target: types_mod.Type | None = None
  if callee_name == 'isinstance':
    subject_type = arg_types[0]
    unwrapped_subject, is_opt_subject = unwrap_optionals(subject_type)
    if isinstance(unwrapped_subject, types_mod.ValueType):
      if is_opt_subject:
        raise ValueError(
            'Cannot call isinstance() directly on optional SSA value'
            f' {subject_type}; check `is not None` and inspect its MLIR type'
            ' via `.type` (e.g., `x is not None and isinstance(x.type, ...)`)'
            f' @ {converter.ctx.get_ir_location(node)}'
        )
      raise ValueError(
          f'Cannot call isinstance() directly on SSA value {subject_type};'
          ' inspect its MLIR type via `.type` (e.g., `isinstance(x.type, ...)`)'
          f' @ {converter.ctx.get_ir_location(node)}'
      )

    target_type_meta = arg_types[1]
    if not isinstance(target_type_meta, types_mod.TypeMetaType):
      raise ValueError(
          'isinstance() second argument must be a type @'
          f' {converter._get_location(node)}'
      )
    target_type = target_type_meta.represented_type
    if (
        target_type is None
        or ir_utils.defining_op_name(args[1]) != 'clover.get_global_symbol'
    ):
      raise ValueError(
          'isinstance() second argument must be a valid static type symbol @'
          f' {converter._get_location(node)}'
      )
    isinstance_target = target_type

  constant_value = comptime_eval.eval_expr(node, converter.resolved_nodes)
  if constant_value is scope_mod.NOT_CONSTANT:
    converter._resolve_node(
        node,
        clover_ops.call(
            result=func_type.output().to_mlir_type(),
            callee=callee_name,
            args=captured_args + args,
            loc=converter._get_location(node),
        ),
        cloverc_type=func_type.output(),
    )
  else:
    converter._resolve_constant(node, constant_value, func_type.output())

  if callee_name == 'isinstance':
    assert isinstance_target is not None
    subject_node = node.args[0]
    subject_type = arg_types[0]
    if isinstance(subject_type, types_mod.TypeMetaType):
      new_type = types_mod.TypeMetaType(isinstance_target)
    else:
      new_type = isinstance_target

    # Record narrowing for the subject node so `assert`, `if`, `and`, etc.
    # refine its type in the appropriate control-flow branch.
    if (
        isinstance(subject_type, types_mod.RuntimeType)
        or (
            isinstance(subject_type, types_mod.TypeMetaType)
            and isinstance(new_type, types_mod.TypeMetaType)
            and (
                subject_type.represented_type is None
                or isinstance(
                    subject_type.represented_type, types_mod.RuntimeType
                )
                or types_mod.describes_exact_int(
                    subject_type.represented_type, isinstance_target
                )
            )
        )
        or subject_type.describes(new_type)
    ):
      converter.node_narrowings[node] = ([(subject_node, new_type)], [])
  elif func_type.narrowed_params:
    call_when_true: narrowing.NarrowingList = []
    for param_idx, narrowed_type in func_type.narrowed_params.items():
      if param_idx < len(node.args):
        arg_node = node.args[param_idx]
        arg_type = arg_types[param_idx]
        # A helper with an `Any`-annotated parameter narrows `param` directly
        # (e.g. to `IntegerType()` via `isinstance(param, int)`). When the
        # caller passes a `TypeMetaType` expression (such as
        # `t.type.element_type`), re-wrap the narrowed type in `TypeMetaType`
        # so the caller's attribute stays a `TypeMetaType`.
        if isinstance(arg_type, types_mod.TypeMetaType) and not isinstance(
            narrowed_type, types_mod.TypeMetaType
        ):
          narrowed_type = types_mod.TypeMetaType(narrowed_type)
        call_when_true.append((arg_node, narrowed_type))
    if call_when_true:
      converter.node_narrowings[node] = (call_when_true, [])


def emit_function_def(converter: Any, node: ast.FunctionDef) -> None:
  """Compiles an ast.FunctionDef into a func.FuncOp."""
  logging.vlog(2, f'visit_FunctionDef: {ast.dump(node)}')

  body_stmts = node.body
  if (
      body_stmts
      and isinstance(body_stmts[0], ast.Expr)
      and isinstance(body_stmts[0].value, ast.Constant)
      and isinstance(body_stmts[0].value.value, str)
  ):
    body_stmts = body_stmts[1:]

  if (
      len(body_stmts) == 1
      and isinstance(body_stmts[0], ast.Expr)
      and isinstance(body_stmts[0].value, ast.Constant)
      and body_stmts[0].value.value is Ellipsis
      and node.name in builtins.BUILTIN_FN_MAP
  ):
    builtin_sym = converter.ctx.root_scope.get_symbol(node.name)
    converter.scope.add_symbol(node.name, builtin_sym)
    converter.scope.add_type(node.name, builtin_sym.type)
    return

  if (
      node.args.defaults
      or node.args.posonlyargs
      or node.args.kwonlyargs
      or node.args.vararg is not None
      or node.args.kwarg is not None
  ):
    raise ValueError(
        f'Function {node.name} uses unsupported parameter syntax (default'
        ' values, positional-only arguments, keyword-only arguments, *args, or'
        f' **kwargs) @ {converter._get_location(node)}'
    )

  args: list[tuple[str, types_mod.Type]] = []
  for arg in node.args.args:
    if arg.arg == 'self':
      arg_type = converter.enclosing_class
      if arg_type is None:
        raise ValueError(
            f'Argument {arg.arg} must be in a class @'
            f' {converter._get_location(node)}'
        )
    else:
      if arg.annotation is None:
        raise ValueError(
            f'Argument {arg.arg} must have a type annotation @'
            f' {converter._get_location(node)}'
        )
      arg_type = value_resolver.resolve_annotation(
          annot=arg.annotation,
          kind=f'Argument {arg.arg}',
          loc_str=converter.ctx.get_location_str(arg.annotation),
          scope=converter.scope,
          visit_node_cb=converter._visit_node,
      )
    args.append((arg.arg, arg_type))

  # An omitted return annotation (`node.returns is None`) or an explicit
  # `-> None` annotation (parsed as `ast.Constant(value=None)` in Python's
  # AST) resolves to `NoneType`.
  if node.returns is None or (
      isinstance(node.returns, ast.Constant) and node.returns.value is None
  ):
    logging.vlog(2, 'No return type annotation found; assuming None.')
    return_type = converter.scope.get_type('none')
  else:
    return_type = value_resolver.resolve_annotation(
        annot=node.returns,
        kind='Return type',
        loc_str=converter.ctx.get_location_str(node.returns),
        scope=converter.scope,
        visit_node_cb=converter._visit_node,
    )

  is_local_func = bool(converter.enclosing_func_ops)
  captured_entries = (
      collect_captured_entries(
          converter, node, {arg_name for arg_name, _ in args}
      )
      if is_local_func
      else []
  )
  func_type = types_mod.FunctionType(
      inputs=[x[1] for x in args],
      output=return_type,
      captured_params={name: typ for name, typ, _ in captured_entries},
  )
  if is_local_func:
    func_name = symbols.format_local_func_symbol(
        converter.ctx.module_prefix, converter.enclosing_func_names, node.name
    )
    symbol_name = node.name
    with ir.InsertionPoint(converter.enclosing_func_ops[-1]):
      func_op = func.FuncOp(
          name=func_name,
          type=func_type.to_mlir_type(),
          loc=converter._get_location(node),
      )
      func_op.attributes['sym_visibility'] = ir.StringAttr.get('private')
      if converter.ctx.module_name:
        func_op.attributes['clover.module'] = ir.StringAttr.get(
            converter.ctx.module_name
        )
  else:
    func_name = node.name
    symbol_name = node.name
    if converter.enclosing_class is not None:
      func_name = f'{node.name}_{converter.enclosing_class.mnemonic()}'
      symbol_name = func_name
    elif converter.ctx.module_prefix:
      func_name = symbols.qualify_module_symbol(
          converter.ctx.module_prefix, node.name
      )
    if converter.ctx.module is not None:
      conflicting_ops = [
          op
          for op in converter.ctx.module.body.operations
          if isinstance(op, func.FuncOp)
          and 'sym_name' in op.attributes
          and ir.StringAttr(op.attributes['sym_name']).value == func_name
      ]
      if conflicting_ops:
        logging.warning(
            'Redefining function "%s" in %s',
            node.name,
            converter.ctx.get_location_str(node),
        )
        all_sym_names = {
            ir.StringAttr(op.attributes['sym_name']).value
            for op in converter.ctx.module.body.operations
            if isinstance(op, func.FuncOp) and 'sym_name' in op.attributes
        }
        for conflicting_op in conflicting_ops:
          shadowed_name = symbols.format_shadowed_symbol(
              func_name, all_sym_names
          )
          all_sym_names.add(shadowed_name)
          conflicting_op.attributes['sym_name'] = ir.StringAttr.get(
              shadowed_name
          )
          conflicting_op.attributes['sym_visibility'] = ir.StringAttr.get(
              'private'
          )
    func_op = func.FuncOp(
        name=func_name,
        type=func_type.to_mlir_type(),
        loc=converter._get_location(node),
    )
    if converter.enclosing_class is not None:
      func_op.attributes['clover_base_op'] = ir.StringAttr.get(
          converter.enclosing_class.mnemonic()
      )
    else:
      func_op.attributes['sym_visibility'] = ir.StringAttr.get('private')
    if converter.ctx.module_name:
      func_op.attributes['clover.module'] = ir.StringAttr.get(
          converter.ctx.module_name
      )
  entry_block = func_op.add_entry_block()

  converter.scope.add_symbol(
      symbol_name, scope_mod.ResolvedNode(func_op, func_type)
  )
  converter.enclosing_func_ops.append(func_op)
  converter.enclosing_func_names.append(func_name)
  prev_allowed_return = converter._allowed_return_node
  prev_loop_depth = converter.loop_depth
  converter._allowed_return_node = (
      node.body[-1]
      if node.body and isinstance(node.body[-1], ast.Return)
      else None
  )
  converter.loop_depth = 0
  try:
    with (
        converter.ctx.scope_guard(is_function_scope=True),
        converter.ctx.insertion_guard(entry_block),
    ):
      num_captured = len(captured_entries)
      for (cap_name, cap_type, cap_const), mlir_arg in zip(
          captured_entries, func_op.arguments[:num_captured]
      ):
        cap_val: ir.Value = mlir_arg
        if isinstance(cap_type, types_mod.IntegerType):
          cap_val, cap_type = value_resolver.widen_integer_to_default(
              cap_val, cap_type, converter._get_location(node)
          )
        converter.scope.add_symbol(
            name=cap_name,
            value=scope_mod.ResolvedNode(
                value=cap_val,
                type=cap_type,
                constant_value=cap_const,
            ),
        )
      initial_args: list[
          tuple[str, scope_mod.ResolvedValue, types_mod.Type]
      ] = []
      for clover_arg, mlir_arg in zip(args, func_op.arguments[num_captured:]):
        arg_name, arg_type = clover_arg
        arg_val: ir.Value = mlir_arg
        if isinstance(arg_type, types_mod.IntegerType):
          arg_val, arg_type = value_resolver.widen_integer_to_default(
              arg_val, arg_type, converter._get_location(node)
          )
        converter.scope.add_symbol(
            name=arg_name,
            value=scope_mod.ResolvedNode(value=arg_val, type=arg_type),
        )
        initial_args.append((arg_name, arg_val, arg_type))
      if return_type.mnemonic() == 'none':
        if (bad_ret := ast_utils.find_non_none_return(node.body)) is not None:
          raise ValueError(
              f'Function {node.name} has return type None, but returned a'
              f' value @ {converter._get_location(bad_ret)}'
          )

      if (
          not is_local_func
          and converter.enclosing_class is not None
          and node.name == 'verify'
      ):
        emit_member_constraint_asserts(converter, node)

      for stmt in node.body:
        converter.visit(stmt)

      if return_type.mnemonic() == 'none':
        func.ReturnOp([], loc=converter._get_location(node))
      else:
        last_node = node.body[-1]
        if not isinstance(last_node, ast.Return):
          raise ValueError(
              f'Function {node.name} must end with a return statement @'
              f' {converter._get_location(node)}'
          )
        if last_node.value is None:
          raise ValueError(
              f'Function {node.name} must return a value of type'
              f' {return_type} @ {converter._get_location(node)}'
          )
        resolved_return = converter._get_resolved_node(last_node.value)
        return_val = resolved_return.value
        return_val_type = resolved_return.type

        if return_val_type is None or not return_type.describes(
            return_val_type
        ):
          coerced = converter._coerce_constant(last_node.value, return_type)
          if coerced is not None:
            return_val, return_val_type = coerced
          else:
            raise ValueError(
                f'Function {node.name} expected return type {return_type}, '
                f'but got {return_val_type} @ {converter._get_location(node)}'
            )
        assert return_val_type is not None
        reject_value_to_bare_any(
            return_type,
            return_val_type,
            f'Function {node.name} return value',
            converter.ctx.get_ir_location(last_node),
        )

        assert return_val is not None
        if not isinstance(return_val, ir.Value):
          raise ValueError(
              f'Return value {return_val} is not a value; is'
              f' {type(return_val)} @ {converter._get_location(node)}'
          )
        return_val = value_resolver.coerce_struct_value(
            return_val,
            return_type,
            converter.scope,
            converter.ctx.get_ir_location(last_node),
            narrowed_type=return_val_type,
        )
        func.ReturnOp([return_val], loc=converter._get_location(node))
        # Early `return` statements are rejected in `visit_Return`, so boolean
        # helper narrowing only needs to inspect the final `return` expression
        # here; revisit if early returns gain control-flow support.
        if return_type == types_mod.BoolType():
          w_true, _ = narrowing.get_narrowings(
              converter.node_narrowings, last_node.value
          )
          narrowing.apply_narrowings(converter.scope, w_true)
          for i, (arg_name, init_val, init_type) in enumerate(initial_args):
            final_sym = converter.scope.get_symbol(arg_name)
            if final_sym.value == init_val and final_sym.type != init_type:
              func_type.narrowed_params[i] = final_sym.type
  finally:
    converter.enclosing_func_ops.pop()
    converter.enclosing_func_names.pop()
    converter._allowed_return_node = prev_allowed_return
    converter.loop_depth = prev_loop_depth


def emit_member_constraint_asserts(
    converter: Any, node: ast.FunctionDef
) -> None:
  """Emits prologue assertions enforcing TableGen integer confinements.

  TableGen lets an op declare that an integer attribute is confined, e.g.
  `ConfinedAttr<I32Attr, [IntNonNegative]>`. `json_extractor` records such
  confinements in `StructType.member_constraints` and their TableGen summaries
  in
  `StructType.member_constraint_summaries`, so verifier authors don't have to
  restate them. This method enforces them by prepending one assertion per
  confined member to the op's `verify(self)`, before the author's own
  statements. For example, for a non-negative `axis` and an optional positive
  `step`, it behaves as if the author had written:

      assert (
          self.axis >= 0
      ), "attribute 'axis' failed to satisfy constraint: 32-bit signless"
         " integer attribute whose value is non-negative"
      assert (
          self.step is None or self.step > 0
      ), "attribute 'step' failed to satisfy constraint: 32-bit signless"
         " integer attribute whose value is positive"

  The assertions are built as Python AST nodes and lowered with
  `converter.visit`, exactly as if they had appeared in the `.clover` source.
  Reusing the visitor keeps these checks identical to hand-written ones in both
  the C++ and Z3 backends.

  Args:
    converter: The CloverConverter instance.
    node: The `verify(self)` function definition being lowered.
  """
  cls = converter.enclosing_class
  if (
      cls is None
      or not cls.member_constraints
      or not node.args.args
      or node.args.args[0].arg != 'self'
  ):
    return

  def self_member(name: str) -> ast.Attribute:
    # Returns a fresh `self.<name>` node each time: AST nodes must not be
    # shared within a tree.
    return ast.Attribute(
        value=ast.Name(id='self', ctx=ast.Load()), attr=name, ctx=ast.Load()
    )

  for member_name, constraint in cls.member_constraints.items():
    if constraint not in INT_CONFINEMENT_CHECKS:
      continue
    cmp_op, default_summary = INT_CONFINEMENT_CHECKS[constraint]
    summary = (
        cls.member_constraint_summaries.get(member_name) or default_summary
    )

    test: ast.expr = ast.Compare(
        left=self_member(member_name),
        ops=[cmp_op()],
        comparators=[ast.Constant(0)],
    )
    if isinstance(cls.get_member(member_name), types_mod.OptionalType):
      # An absent optional attribute trivially satisfies its confinement.
      is_none = ast.Compare(
          left=self_member(member_name),
          ops=[ast.Is()],
          comparators=[ast.Constant(None)],
      )
      test = ast.BoolOp(op=ast.Or(), values=[is_none, test])

    stmt = ast_utils.ImplicitOdsAssert(
        test=test,
        msg=ast.Constant(
            f"attribute '{member_name}' failed to satisfy constraint: {summary}"
        ),
    )
    for child in ast.walk(stmt):
      ast.copy_location(child, node)
      setattr(child, 'end_lineno', node.lineno)
      setattr(child, 'end_col_offset', node.col_offset)
    converter.visit(stmt)


def emit_return(converter: Any, node: ast.Return) -> None:
  """Visits an ast.Return statement, ensuring it is at function scope."""
  logging.vlog(2, f'visit_Return: {ast.dump(node)}')
  loc = converter._get_location(node)
  if converter.loop_depth > 0:
    raise ValueError(f'"return" in a loop is not supported @ {loc}')
  if node is not converter._allowed_return_node:
    raise ValueError(
        'Early "return" is not supported; "return" must be the final'
        f' statement of a function @ {loc}'
    )
  if node.value:
    converter.visit(node.value)


def module_symbol_prefix(module_path: types_mod.ModulePath) -> str:
  """Returns the MLIR symbol prefix for top-level functions in `module_path`."""
  return symbols.module_symbol_prefix(module_path)


def reject_value_to_bare_any(
    expected: types_mod.Type,
    actual: types_mod.Type,
    context: str,
    loc: ir.Location,
) -> None:
  """Raises `ValueError` when `actual` supplies a `ValueType` for bare `Any`.

  Args:
    expected: The target Clover type annotation.
    actual: The supplied Clover value type.
    context: Short phrase naming the call argument, return value, or target.
    loc: Source location for the diagnostic.

  Raises:
    ValueError: If `actual` erases a `ValueType` into a bare `AnyType`.
  """
  if _has_value_to_bare_any(expected, actual):
    raise ValueError(
        f'{context} cannot accept SSA value type {actual} as bare `Any`'
        f' ({expected}); use `value[Any]` (or inspect `.type`) instead @ {loc}'
    )


def unwrap_optionals(
    clover_type: types_mod.Type,
) -> tuple[types_mod.Type, bool]:
  """Peels all outer `OptionalType` wrappers from `clover_type`.

  Args:
    clover_type: The Clover type to unwrap.

  Returns:
    A `(inner, was_optional)` pair where `inner` is not an `OptionalType`.
  """
  was_optional = False
  while isinstance(clover_type, types_mod.OptionalType):
    clover_type = clover_type.inner_type
    was_optional = True
  return clover_type, was_optional
