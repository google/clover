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

"""Member access, shaped type lowering, and optional unwrapping for C++ emitter."""

from collections.abc import Callable, Sequence
import dataclasses
import re
from typing import Any, cast

from clover import clover_attrs
from clover import floating_point as fp
from clover import types as types_mod
from clover import utils
from clover.cpp_emitter import builtins
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import namespaces
from clover.cpp_emitter import verbatim
from mlir import ir
from mlir.dialects import emitc


def _apint_ext_fn(is_unsigned: bool) -> str:
  """Returns the `llvm::APInt` bit-width extension method name."""
  return 'getZExtValue' if is_unsigned else 'getSExtValue'


def _verifier_op_val(emitter: Any) -> ir.Value | None:
  """Returns the verifier op `ir.Value` when in a verifier, else `None`."""
  if emitter.is_verifier and emitter.has_op_receiver:
    return emitter.fn_args[0]
  return None


def _emit_member_getter(
    emitter: Any,
    operand: ir.Value,
    getter: str,
    raw_cpp_type: str,
    *,
    is_optional: bool = False,
) -> ir.Value:
  """Emits an `emitc.MemberOp` reading `(std::optional<)raw_cpp_type>`."""
  cpp_t = f'std::optional<{raw_cpp_type}>' if is_optional else raw_cpp_type
  return emitter.get_value(
      emitc.MemberOp(
          result=ir.Type.parse(f'!emitc.opaque<"{cpp_t}">'),
          member=getter,
          operand=operand,
      )
  )


def _emit_vector_attr_extraction(
    dst_var: ir.Value,
    elem_cpp_type: str,
    *,
    is_optional: bool,
    present_cond: str = '',
    present_args: Sequence[ir.Value] = (),
    pre_loop_guard: str = '',
    pre_loop_guard_args: Sequence[ir.Value] = (),
    loop_body: Callable[[str], str],
    loop_args: Sequence[ir.Value],
) -> None:
  """Emits optional-or-direct vector extraction loop into `dst_var`."""
  if is_optional:
    guard_prefix = f'{pre_loop_guard} ' if pre_loop_guard else ''
    fmt = (
        f'if ({present_cond}) {{{{ {guard_prefix}'
        f'std::vector<{elem_cpp_type}> elements;'
        f' {loop_body("elements")} {{}} = std::move(elements); }}'
    )
    verbatim.emit_via_format_string(
        fmt, [*present_args, *pre_loop_guard_args, *loop_args, dst_var]
    )
  else:
    if pre_loop_guard:
      verbatim.emit_via_format_string(pre_loop_guard, pre_loop_guard_args)
    verbatim.emit_via_format_string(loop_body('{}'), [*loop_args, dst_var])


def _emit_shaped_type_cast(emitter: Any, operand: ir.Value) -> ir.Value:
  """Emits `llvm::cast<mlir::ShapedType>(...)` from a value or `mlir::Type`."""
  type_name = namespaces.qualify_cpp_name(emitter, 'mlir::Type')
  operand_type_str = str(operand.type)
  if operand_type_str in (
      f'!emitc.opaque<"{type_name}">',
      '!emitc.opaque<"mlir::Type">',
      '!emitc.opaque<"Type">',
  ):
    mlir_type_val = operand
  else:
    mlir_type_t = ir.Type.parse(f'!emitc.opaque<"{type_name}">')
    get_type_op = emitc.MemberCallOpaqueOp(
        result=[mlir_type_t],
        receiver=operand,
        callee=ir.StringAttr.get('getType'),
        arg_operands=[],
    )
    mlir_type_val = get_type_op.results[0]
  shaped_name = namespaces.qualify_cpp_name(emitter, 'mlir::ShapedType')
  shaped_type_t = ir.Type.parse(f'!emitc.opaque<"{shaped_name}">')
  cast_op = emitc.CallOpaqueOp(
      result=[shaped_type_t],
      callee=f'llvm::cast<{shaped_name}>',
      arg_operands=[mlir_type_val],
  )
  return cast_op.results[0]


def ap_scalar_conversion(
    scalar_type: types_mod.Type | None, cpp_type: str
) -> tuple[str, str] | None:
  """Returns `(raw_cpp_type, ext_fn)` if `scalar_type` is an `APInt`/`APFloat` attribute."""
  if isinstance(scalar_type, types_mod.FloatType) and utils.is_apfloat_cpp_type(
      cpp_type
  ):
    return ('llvm::APFloat', apfloat_convert_fn(scalar_type))
  if isinstance(scalar_type, types_mod.IntegerType) and utils.is_apint_cpp_type(
      cpp_type
  ):
    return ('llvm::APInt', _apint_ext_fn(scalar_type.is_unsigned))
  return None


def _emit_elements_attr_extraction(
    dst_var: ir.Value,
    attr_val: ir.Value,
    *,
    elem_cpp_type: str,
    ext_fn: str,
    is_optional: bool,
    op_val: ir.Value | None = None,
    member_name: str = '',
) -> None:
  """Emits integer vector extraction from `(optional) ElementsAttr` into `dst_var`.

  Args:
    dst_var: Destination `ir.Value` holding the extracted `std::vector<T>`.
    attr_val: The MLIR attribute `ir.Value` (or optional wrapper) being read.
    elem_cpp_type: C++ type of vector elements (e.g. `'int64_t'`).
    ext_fn: The `llvm::APInt` bit-width extension method name (`'getSExtValue'`
      for signed or signless target integer types, or `'getZExtValue'` for
      unsigned target integer types), invoked on each element prior to
      `static_cast`ing to `elem_cpp_type`.
    is_optional: Whether the attribute is wrapped in `std::optional`.
    op_val: Optional MLIR operation `ir.Value` for emitting op errors if the
      attribute elements are not integer/index types.
    member_name: Member name string used in op error diagnostics.
  """
  attr_ref = '(*{})' if is_optional else '{}'
  guard = ''
  guard_args: list[ir.Value] = []
  if op_val is not None:
    escaped_msg = verbatim.escape_cpp_string(
        f'{member_name} must hold integers.', for_verbatim=True
    )
    guard = (
        f'if (!{attr_ref}.getElementType().isIntOrIndex()) return'
        f' {{}}.emitOpError({escaped_msg});'
    )
    guard_args = [attr_val, op_val]

  def push_values_str(vector: str) -> str:
    return (
        'for (const llvm::APInt& element :'
        f' {attr_ref}.getValues<llvm::APInt>())'
        f' {vector}.push_back(static_cast<{elem_cpp_type}>(element.{ext_fn}()));'
    )

  _emit_vector_attr_extraction(
      dst_var,
      elem_cpp_type,
      is_optional=is_optional,
      present_cond='{}.has_value()',
      present_args=[attr_val],
      pre_loop_guard=guard,
      pre_loop_guard_args=guard_args,
      loop_body=push_values_str,
      loop_args=[attr_val],
  )


def _emit_optional_unwrap_or_default(
    dst_var: ir.Value,
    opt_val: ir.Value,
    cpp_res_type: str,
) -> None:
  """Emits `<dst> = <opt>.has_value() ? *(<opt>) : <cpp_res_type>();`.

  Args:
    dst_var: Destination `ir.Value` receiving the unwrapped value or default.
    opt_val: The `std::optional` `ir.Value` to unwrap.
    cpp_res_type: C++ result type whose default value is used when empty.
  """
  fmt = f'{{}} = {{}}.has_value() ? *({{}}) : {cpp_res_type}();'
  verbatim.emit_via_format_string(fmt, [dst_var, opt_val, opt_val])


def _emit_range_to_vector(
    dst_var: ir.Value,
    range_val: ir.Value,
    vec_cpp_type: str,
) -> None:
  """Emits `<dst> = <vec_cpp_type>(<range>.begin(), <range>.end());`.

  Args:
    dst_var: Destination `ir.Value` receiving the constructed vector.
    range_val: The range/container `ir.Value` whose iterator bounds are used.
    vec_cpp_type: C++ vector type to construct (e.g. `'std::vector<int64_t>'`).
  """
  fmt = f'{{}} = {vec_cpp_type}({{}}.begin(), {{}}.end());'
  verbatim.emit_via_format_string(fmt, [dst_var, range_val, range_val])


def apfloat_convert_fn(float_type: types_mod.FloatType) -> str:
  """Returns the `llvm::APFloat` conversion method for `float_type`."""
  if float_type.fmt == fp.FloatFormat.F32:
    return 'convertToFloat'
  if float_type.fmt == fp.FloatFormat.F64:
    return 'convertToDouble'
  raise ValueError(
      f'Unsupported FloatType format for APFloat conversion: {float_type}'
  )


def emit_attribute_type(
    emitter: Any,
    operand: ir.Value,
    result_type: ir.Type,
) -> ir.Value:
  """Emits `llvm::dyn_cast<mlir::TypedAttr>(attr).getType()` with a null check."""
  attr_name = namespaces.qualify_cpp_name(emitter, 'mlir::TypedAttr')
  typed_attr_t = ir.Type.parse(f'!emitc.opaque<"{attr_name}">')
  cast_op = emitc.CallOpaqueOp(
      result=[typed_attr_t],
      callee=f'llvm::dyn_cast<{attr_name}>',
      arg_operands=[operand],
  )
  typed_attr = cast_op.results[0]
  if not emitter.is_verifier:
    raise ValueError(
        'Attribute .type access is only supported inside verifier functions'
        ' until non-verifier error propagation (mlir::FailureOr<T>) is'
        ' implemented.'
    )
  if emitter.has_op_receiver:
    verbatim.emit_guard_return_error(
        '!{}',
        [typed_attr],
        emitter.fn_args[0],
        'Expected a TypedAttr',
    )
  else:
    fail_str = namespaces.qualify_cpp_name(emitter, 'mlir::failure') + '()'
    verbatim.emit_guard_return_failure('!{}', [typed_attr], fail_str)
  return emitter.get_value(
      emitc.MemberCallOpaqueOp(
          result=[result_type],
          receiver=typed_attr,
          callee=ir.StringAttr.get('getType'),
          arg_operands=[],
      )
  )


def emit_value_type(
    emitter: Any,
    operand: ir.Value,
    result_type: ir.Type,
) -> ir.Value:
  """Emits `<operand>.getType()` for a `!clover.value<T>` SSA value."""
  return emitter.get_value(
      emitc.MemberCallOpaqueOp(
          result=[result_type],
          receiver=operand,
          callee=ir.StringAttr.get('getType'),
          arg_operands=[],
      )
  )


def emit_elements_attr_values(
    emitter: Any,
    operand: ir.Value,
    getter: str,
    declared_type: types_mod.Type,
    cpp_type: str,
    result_type: ir.Type,
    member_name: str,
) -> ir.Value:
  """Emits integer vector extraction for an `ElementsAttr` op member.

  Values are read as `llvm::APInt`s and sign- (or, for unsigned element types,
  zero-) extended, so the attribute's element width need not match the declared
  `list[...]` element type (e.g. an untyped `ElementsAttr` holding `i32`s read
  as
  `list[i64]`). In verifiers, attributes with non-integer elements are rejected
  with `<member> must hold integers.` before any value is read.

  Args:
    emitter: The active `CppEmitter`.
    operand: The EmitC value of the op.
    getter: The getter call, e.g. `getSliceSize()`.
    declared_type: The member's declared `list[...]` or `optional[list[...]]`
      type.
    cpp_type: The normalized C++ attribute type, e.g. `mlir::ElementsAttr`.
    result_type: The EmitC type of the resulting (optional) vector.
    member_name: The op member's name, for diagnostics.

  Returns:
    The EmitC value of the (optional) vector.
  """
  list_info = _list_element_cpp_type(emitter, declared_type)
  raw_cpp_type = namespaces.qualify_cpp_name(emitter, cpp_type.lstrip(':'))
  attr_val = _emit_member_getter(
      emitter,
      operand,
      getter,
      raw_cpp_type,
      is_optional=list_info.is_optional,
  )
  var_val = emitc_utils.declare_emitc_var(result_type)
  _emit_elements_attr_extraction(
      var_val,
      attr_val,
      elem_cpp_type=list_info.elem_cpp_type,
      ext_fn=_apint_ext_fn(list_info.is_unsigned),
      is_optional=list_info.is_optional,
      op_val=_verifier_op_val(emitter),
      member_name=member_name,
  )
  return emitter.get_value(emitc.LoadOp(result_type, var_val))


@dataclasses.dataclass(frozen=True)
class _ListElementCppInfo:
  """C++ lowering info for a `list[T]` (or `optional[list[T]]`) member."""

  elem_cpp_type: str
  is_unsigned: bool
  is_optional: bool


def _list_element_cpp_type(
    emitter: Any, declared_type: types_mod.Type
) -> _ListElementCppInfo:
  """Returns C++ lowering info for a list (or optional list) member.

  Args:
    emitter: The active `CppEmitter`.
    declared_type: The member's declared `list[...]` or `optional[list[...]]`
      type.
  """
  unwrapped_type, is_optional = types_mod.unwrap_optional(declared_type)
  list_t = cast(types_mod.ListType, unwrapped_type)
  elem_emitc_type = namespaces.map_ast_type(emitter, list_t.element_type)
  elem_cpp = namespaces.get_cpp_type_name(emitter, elem_emitc_type)
  element_type = list_t.element_type
  is_unsigned = (
      isinstance(element_type, types_mod.IntegerType)
      and element_type.is_unsigned
  )
  return _ListElementCppInfo(
      elem_cpp_type=elem_cpp,
      is_unsigned=is_unsigned,
      is_optional=is_optional,
  )


def _emit_int_array_attr_extraction(
    emitter: Any,
    dst_var: ir.Value,
    attr_val: ir.Value,
    *,
    elem_cpp_type: str,
    ext_fn: str,
    is_optional: bool,
    op_val: ir.Value | None = None,
    member_name: str = '',
) -> None:
  """Emits integer vector extraction from `(optional) ArrayAttr` into `dst_var`.

  Args:
    emitter: The active `CppEmitter`.
    dst_var: Destination `ir.Value` holding the extracted `std::vector<T>`.
    attr_val: The MLIR `ArrayAttr` (or `std::optional<ArrayAttr>`) `ir.Value`.
    elem_cpp_type: C++ type of vector elements (e.g. `'int64_t'`).
    ext_fn: The `llvm::APInt` bit-width extension method name (`'getSExtValue'`
      or `'getZExtValue'`).
    is_optional: Whether `attr_val` is wrapped in `std::optional`.
    op_val: Optional MLIR operation `ir.Value` for emitting op errors if an
      element is not an `IntegerAttr`.
    member_name: Member name string used in op error diagnostics.
  """
  attribute = namespaces.qualify_cpp_name(emitter, 'mlir::Attribute')
  int_attr = namespaces.qualify_cpp_name(emitter, 'mlir::IntegerAttr')
  attr_ref = '*{}' if is_optional else '{}'
  if op_val is not None:
    escaped_msg = verbatim.escape_cpp_string(
        f'{member_name} must hold integers.', for_verbatim=True
    )
    cast_stmt = (
        f'auto int_element = llvm::dyn_cast<{int_attr}>(element);'
        f' if (!int_element) return {{}}.emitOpError({escaped_msg});'
    )
    cast_args = [op_val]
  else:
    cast_stmt = f'auto int_element = llvm::cast<{int_attr}>(element);'
    cast_args = []

  def push_values_str(vector: str) -> str:
    return (
        f'for ({attribute} element : {attr_ref}) {{{{ {cast_stmt}'
        f' {vector}.push_back(static_cast<{elem_cpp_type}>('
        f'int_element.getValue().{ext_fn}())); }}'
    )

  _emit_vector_attr_extraction(
      dst_var,
      elem_cpp_type,
      is_optional=is_optional,
      present_cond='{}.has_value() && *{}',
      present_args=[attr_val, attr_val],
      loop_body=push_values_str,
      loop_args=[attr_val, *cast_args],
  )


def emit_int_array_attr_values(
    emitter: Any,
    operand: ir.Value,
    getter: str,
    declared_type: types_mod.Type,
    cpp_type: str,
    result_type: ir.Type,
    member_name: str,
) -> ir.Value:
  """Emits integer vector extraction for an `ArrayAttr` of `IntegerAttr`s.

  Handles `TypedArrayAttrBase` members such as `I64ArrayAttr`. Each element is
  read as an `llvm::APInt` and sign- (or, for unsigned list element types,
  zero-) extended. In verifiers, a non-`IntegerAttr` element is rejected with
  `<member> must hold integers.`. An optional member is treated as absent when
  its getter returns either `std::nullopt` or a null `ArrayAttr` (as ODS
  getters of `OptionalAttr<...ArrayAttr>` do).

  Args:
    emitter: The active `CppEmitter`.
    operand: The EmitC value of the op.
    getter: The getter call, e.g. `getPermutation()`.
    declared_type: The member's declared `list[...]` or `optional[list[...]]`
      type.
    cpp_type: The normalized C++ attribute type, `mlir::ArrayAttr`.
    result_type: The EmitC type of the resulting (optional) vector.
    member_name: The op member's name, for diagnostics.

  Returns:
    The EmitC value of the (optional) vector.
  """
  list_info = _list_element_cpp_type(emitter, declared_type)
  array_attr = namespaces.qualify_cpp_name(emitter, cpp_type.lstrip(':'))
  attr_val = _emit_member_getter(
      emitter,
      operand,
      getter,
      array_attr,
      is_optional=list_info.is_optional,
  )
  var_val = emitc_utils.declare_emitc_var(result_type)
  _emit_int_array_attr_extraction(
      emitter,
      var_val,
      attr_val,
      elem_cpp_type=list_info.elem_cpp_type,
      ext_fn=_apint_ext_fn(list_info.is_unsigned),
      is_optional=list_info.is_optional,
      op_val=_verifier_op_val(emitter),
      member_name=member_name,
  )
  return emitter.get_value(emitc.LoadOp(result_type, var_val))


def emit_dense_array_attr_values(
    emitter: Any,
    operand: ir.Value,
    getter: str,
    declared_type: types_mod.Type,
    cpp_type: str,
    result_type: ir.Type,
    member_name: str,
) -> ir.Value:
  """Emits vector extraction for a built-in `DenseArrayAttrBase` attribute.

  Handles `DenseBoolArrayAttr`, `DenseI{8,16,32,64}ArrayAttr`, and
  `DenseF{32,64}ArrayAttr`, whose ODS getters return `llvm::ArrayRef<T>` (or
  `std::optional` thereof for `OptionalAttr<...>`), copying the elements into
  the `std::vector` that `list[...]` lowers to.

  Args:
    emitter: The active `CppEmitter`.
    operand: The EmitC value of the op.
    getter: The getter call, e.g. `getStrides()`.
    declared_type: The member's declared `list[...]` or `optional[list[...]]`
      type.
    cpp_type: The normalized C++ storage type, e.g. `mlir::DenseI64ArrayAttr`.
    result_type: The EmitC type of the resulting (optional) vector.
    member_name: The op member's name (unused).

  Returns:
    The EmitC value of the (optional) vector.
  """
  del member_name  # Unused.
  spec = utils.get_dense_array_attr_spec(cpp_type)
  if spec is None:
    raise ValueError(f'Unsupported dense array attribute type: {cpp_type!r}')
  list_info = _list_element_cpp_type(emitter, declared_type)
  attr_val = _emit_member_getter(
      emitter,
      operand,
      getter,
      f'llvm::ArrayRef<{spec.element_cpp_type}>',
      is_optional=list_info.is_optional,
  )
  var_val = emitc_utils.declare_emitc_var(result_type)
  vec_cpp = f'std::vector<{list_info.elem_cpp_type}>'
  if list_info.is_optional:
    verbatim.emit_via_format_string(
        f'if ({{}}.has_value()) {{{{ {{}} = {vec_cpp}({{}}->begin(),'
        ' {}->end()); }',
        [attr_val, var_val, attr_val, attr_val],
    )
  else:
    _emit_range_to_vector(var_val, attr_val, vec_cpp)
  return emitter.get_value(emitc.LoadOp(result_type, var_val))


def emit_get_global_symbol(emitter: Any, op: ir.Operation) -> None:
  """Emits EmitC operations to retrieve a symbol defined at global scope."""
  sym_name = cast(ir.FlatSymbolRefAttr, op.attributes['name']).value
  result_type = namespaces.map_type(emitter, op.result.type)

  ctx_provider = find_context_provider(emitter)

  uses = list(op.result.uses)
  # `@bool` in `isinstance` and `@str` in `isinstance` or `EQ`/`NE` compares are
  # lowered directly without reading the materialized `mlir::Type`. Dead ops
  # (`not uses`) still take the materialization path to match `_emit_includes`.
  skips_materialization = (
      sym_name in ('bool', 'str')
      and bool(uses)
      and all(
          builtins.is_isinstance_target_use(u)
          or (sym_name == 'str' and is_str_compare_use(u))
          for u in uses
      )
  )

  def _emit_get_context() -> ir.Value:
    if ctx_provider is None:
      raise ValueError(
          f'Cannot resolve MLIR type symbol {sym_name!r} in function'
          f' {emitter.func_name!r}: function has no op receiver, mlir::Value,'
          ' or mlir::Type argument providing getContext()'
      )
    ctx_name = namespaces.qualify_cpp_name(emitter, 'mlir::MLIRContext')
    ctx_type = ir.Type.parse(f'!emitc.ptr<!emitc.opaque<"{ctx_name}">>')
    return emitc.MemberCallOpaqueOp(
        result=[ctx_type],
        receiver=ctx_provider,
        callee=ir.StringAttr.get('getContext'),
        arg_operands=[],
    ).results[0]

  if sym_name == 'str' and not skips_materialization:
    ctx_val = _emit_get_context()
    str_type_cpp = namespaces.qualify_cpp_name(
        emitter, 'mlir::clover::StringType'
    )
    var_val = emitc_utils.declare_emitc_var(result_type)
    type_cpp = namespaces.qualify_cpp_name(emitter, 'mlir::Type')
    # Return a null `mlir::Type()` sentinel when the `clover` dialect is not
    # loaded; `StringType::get(ctx)` asserts the dialect is registered. Direct
    # `isinstance` and `EQ`/`NE` checks against `@str` use
    # `llvm::isa_and_present` so a null sentinel never matches `StringType`.
    verbatim.emit_ternary_assign(
        var_val,
        '{}->getLoadedDialect("clover")',
        [ctx_val],
        f'{str_type_cpp}::get({{}})',
        [ctx_val],
        f'{type_cpp}()',
    )
    emitter.value_map[op.result] = emitter.get_value(
        emitc.LoadOp(result_type, var_val)
    )
    return

  if (
      sym_name not in builtins.ISINSTANCE_TYPE_CLASSES
      and not skips_materialization
  ):
    try:
      clover_type = types_mod.parse_clover_type(sym_name)
      mnemonic = str(clover_type.to_mlir_type())
    except ValueError:
      mnemonic = None
    if mnemonic is not None and not mnemonic.startswith('!clover.'):
      ctx_val = _emit_get_context()

      string_ref_type = ir.Type.parse('!emitc.opaque<"llvm::StringRef">')
      sym_name_literal = emitc.LiteralOp(
          value=ir.StringAttr.get(f'llvm::StringRef("{mnemonic}")'),
          result=string_ref_type,
      )

      parse_type_name = namespaces.qualify_cpp_name(emitter, 'mlir::parseType')
      type_op = emitc.CallOpaqueOp(
          result=[result_type],
          callee=parse_type_name,
          arg_operands=[sym_name_literal.result, ctx_val],
      )
      emitter.value_map[op.result] = type_op.results[0]
      return

  cpp_sym_name = namespaces.qualify_symbol(emitter, sym_name)
  emitter.value_map[op.result] = emitter.get_value(
      emitter.get_value(
          emitc.LiteralOp(
              value=ir.StringAttr.get(cpp_sym_name),
              result=result_type,
          )
      )
  )


def _lookup_special_member_accessor(
    emitter: Any, operand_type_str: str, member_name: str
) -> Callable[..., ir.Value] | None:
  """Looks up a special member accessor, walking declared struct ancestors."""
  if (
      operand_type_str in SPECIAL_MEMBER_ACCESSORS
      and member_name in SPECIAL_MEMBER_ACCESSORS[operand_type_str]
  ):
    return SPECIAL_MEMBER_ACCESSORS[operand_type_str][member_name]
  if types_mod.TypeRef.matches(operand_type_str):
    struct_name = types_mod.TypeRef.parse(operand_type_str).name_val
    for ancestor in namespaces.struct_ancestors(emitter, struct_name)[1:]:
      ancestor_key = f'!clover.typeref<{ancestor}>'
      if (
          ancestor_key in SPECIAL_MEMBER_ACCESSORS
          and member_name in SPECIAL_MEMBER_ACCESSORS[ancestor_key]
      ):
        return SPECIAL_MEMBER_ACCESSORS[ancestor_key][member_name]
  return None


def emit_get_instance_member(emitter: Any, op: ir.Operation) -> None:
  """Emits EmitC operations to retrieve a member from an op instance."""
  member_name = cast(ir.StringAttr, op.attributes['member_name']).value
  operand = emitter._get_emitc_value(op.operands[0])
  operand_type_str = str(op.operands[0].type)
  result_type = namespaces.map_type(emitter, op.result.type)

  if (
      handler := _lookup_special_member_accessor(
          emitter, operand_type_str, member_name
      )
  ) is not None:
    emitter.value_map[op.result] = handler(emitter, operand, result_type)
  elif (
      types_mod.OptionalType.matches(operand_type_str)
      and member_name == 'value'
  ):
    emitter.value_map[op.result] = unwrap_optional(
        emitter, operand, result_type
    )
  elif (
      types_mod.AttributeType.matches(operand_type_str)
      and member_name == 'type'
  ):
    emitter.value_map[op.result] = emit_attribute_type(
        emitter, operand, result_type
    )
  elif types_mod.ValueType.matches(operand_type_str):
    if member_name != 'type':
      raise ValueError(
          f'Unsupported member {member_name!r} on ValueType'
          f' {operand_type_str}; only ".type" is supported'
      )
    emitter.value_map[op.result] = emit_value_type(
        emitter, operand, result_type
    )
  elif operand_type_str == '!clover.clover_type<TYPE_META>':
    if member_name not in ('element_type', 'shape'):
      raise ValueError(
          f'Unsupported member {member_name!r} on TypeMetaType'
          f' {operand_type_str}; only "element_type" and "shape" are supported'
      )
    emitter.value_map[op.result] = SHAPED_VALUE_MEMBER_ACCESSORS[member_name](
        emitter, operand, result_type
    )
  else:
    declared_member_type = None
    member_cpp_type = ''
    ods_getter = None
    try:
      operand_clover_t = emitter.get_clover_type(op.operands[0].type)
      result_clover_t = emitter.get_clover_type(op.result.type)
      if isinstance(operand_clover_t, types_mod.TypeRef):
        struct_name = operand_clover_t.name_val
        meta = (
            emitter.struct_metadata.get(struct_name)
            if hasattr(emitter, 'struct_metadata')
            else None
        )
        if meta is not None:
          declared_member_type = meta.member_types.get(member_name)
          member_cpp_type = meta.member_cpp_types.get(member_name, '')
          ods_getter = meta.member_ods_getters.get(member_name)
        else:
          declared_member_type = (
              getattr(emitter, 'struct_member_types', {})
              .get(struct_name, {})
              .get(member_name)
          )
          member_cpp_type = (
              getattr(emitter, 'struct_member_cpp_types', {})
              .get(struct_name, {})
              .get(member_name, '')
          )
          ods_getter = (
              getattr(emitter, 'struct_member_ods_getters', {})
              .get(struct_name, {})
              .get(member_name)
          )
    except ValueError:
      result_clover_t = None

    effective_type = declared_member_type or result_clover_t
    is_narrowed_optional = isinstance(
        declared_member_type, types_mod.OptionalType
    ) and not isinstance(result_clover_t, types_mod.OptionalType)
    member_emitc_type = (
        namespaces.map_ast_type(emitter, declared_member_type)
        if is_narrowed_optional
        else result_type
    )
    getter = 'get' + to_title_case(member_name) + '()'
    if isinstance(effective_type, types_mod.ListType):
      member_val = emit_list_member(
          emitter,
          operand,
          ods_getter or getter,
          effective_type,
          member_cpp_type,
          member_emitc_type,
          member_name,
      )
    elif isinstance(effective_type, types_mod.OptionalType):
      inner_type = effective_type.inner_type
      ap_conv = ap_scalar_conversion(inner_type, member_cpp_type)
      match inner_type:
        case types_mod.ListType():
          member_val = emit_list_member(
              emitter,
              operand,
              ods_getter or getter,
              effective_type,
              member_cpp_type,
              member_emitc_type,
              member_name,
          )
        case types_mod.StringType():
          member_val = emit_optional_string_member(
              emitter, operand, getter, member_emitc_type
          )
        case _ if (
            isinstance(inner_type, types_mod.ValueType)
            or member_cpp_type.removeprefix('::') == 'mlir::Value'
        ):
          member_val = emit_optional_value_member(
              emitter, operand, getter, member_emitc_type, ods_getter=ods_getter
          )
        case _ if ap_conv:
          raw_cpp_type, ext_fn = ap_conv
          member_val = emit_optional_ap_scalar_member(
              emitter,
              operand,
              getter,
              inner_type,
              raw_cpp_type,
              ext_fn,
              member_emitc_type,
          )
        case _:
          member_val = emitter.get_value(
              emitc.MemberOp(
                  result=member_emitc_type,
                  member=getter,
                  operand=operand,
              )
          )
    else:
      raw_emitc_type = member_emitc_type
      ap_conv = ap_scalar_conversion(effective_type, member_cpp_type)
      match effective_type:
        case types_mod.IntegerType() if ap_conv:
          getter = f'{getter}.{ap_conv[1]}()'
          raw_emitc_type = (
              ir.IntegerType.get_unsigned(64)
              if effective_type.is_unsigned
              else ir.IntegerType.get_signed(64)
          )
        case _ if ap_conv:  # `llvm::APFloat`.
          getter = f'{getter}.{ap_conv[1]}()'
        case types_mod.IntegerType(signed=None, width=width):
          # Signless `I<N>Attr` ODS getters (`TypedSignlessIntegerAttrBase`)
          # return `uint<N>_t`, whereas Clover maps signless `i<N>` to `int<N>_t`.
          raw_emitc_type = ir.IntegerType.get_unsigned(
              width or types_mod.DEFAULT_INT_WIDTH
          )
        case types_mod.StringType():
          # String attribute getters return `llvm::StringRef`.
          getter = f'{getter}.str()'
      if ods_getter:
        member_val = emitter.get_value(
            emitc_utils.emit_deref_first(operand, ods_getter, raw_emitc_type)
        )
      else:
        member_val = emitter.get_value(
            emitc.MemberOp(
                result=raw_emitc_type,
                member=getter,
                operand=operand,
            )
        )
      if raw_emitc_type != member_emitc_type:
        target_cpp = namespaces.get_cpp_type_name(emitter, member_emitc_type)
        member_val = emitter.get_value(
            emitc.CallOpaqueOp(
                result=[member_emitc_type],
                callee=f'static_cast<{target_cpp}>',
                arg_operands=[member_val],
            )
        )
    if is_narrowed_optional:
      member_val = unwrap_optional(emitter, member_val, result_type)
    emitter.value_map[op.result] = member_val


def emit_get_scoped_member(emitter: Any, op: ir.Operation) -> None:
  """Emits EmitC operations to retrieve a static member of some type."""
  operand = op.operands[0]
  defining_op = operand.owner
  raw_op = (
      defining_op.operation
      if hasattr(defining_op, 'operation')
      else defining_op
  )
  if (
      isinstance(raw_op, ir.Operation)
      and raw_op.name == 'clover.get_global_symbol'
  ):
    sym_name = cast(ir.FlatSymbolRefAttr, raw_op.attributes['name']).value
  else:
    type_str = str(operand.type)
    try:
      clover_t = emitter.get_clover_type(operand.type)
    except ValueError:
      clover_t = None
    if isinstance(clover_t, types_mod.TypeRef):
      sym_name = clover_t.name_val
    else:
      raise ValueError(
          f'Unexpected type format for get_scoped_member: {type_str}'
      )

  qualified_enum = namespaces.qualify_symbol(emitter, sym_name)
  member_name = cast(ir.StringAttr, op.attributes['member_name']).value
  cpp_value = f'{qualified_enum}::{member_name}'
  emitc_type = ir.Type.parse(f'!emitc.opaque<"{qualified_enum}">')
  emitter.value_map[op.result] = emitter.get_value(
      emitter.get_value(
          emitc.LiteralOp(
              value=ir.StringAttr.get(cpp_value),
              result=emitc_type,
          )
      ),
  )


def emit_list_member(
    emitter: Any,
    operand: ir.Value,
    getter: str,
    declared_type: types_mod.Type,
    cpp_type: str,
    result_type: ir.Type,
    member_name: str,
) -> ir.Value:
  """Dispatches list-typed op member extraction based on `cpp_type`."""
  if (
      isinstance(declared_type, types_mod.OptionalType)
      and isinstance(declared_type.inner_type, types_mod.ListType)
      and isinstance(declared_type.inner_type.element_type, types_mod.ValueType)
  ):
    raise ValueError(
        f'Unsupported optional list of ValueType member {member_name!r}'
        f' ({getter})'
    )
  if not cpp_type and (
      isinstance(declared_type, types_mod.ListType)
      and isinstance(declared_type.element_type, types_mod.ValueType)
  ):
    if getter.startswith('getODSOperands('):
      cpp_type = 'mlir::Operation::operand_range'
    elif getter.startswith('getODSResults('):
      cpp_type = 'mlir::Operation::result_range'
  normalized_cpp_type = cpp_type.removeprefix('::')
  converter = LIST_MEMBER_CONVERTERS.get(normalized_cpp_type)
  if converter is None:
    raise ValueError(
        f'Unsupported or missing C++ type for list member {getter}:'
        f' {cpp_type!r}'
    )
  return converter(
      emitter,
      operand,
      getter,
      declared_type,
      normalized_cpp_type,
      result_type,
      member_name,
  )


def emit_optional_ap_scalar_member(
    emitter: Any,
    operand: ir.Value,
    getter: str,
    inner_type: types_mod.Type,
    raw_cpp_type: str,
    ext_fn: str,
    result_type: ir.Type,
) -> ir.Value:
  """Extracts an optional `llvm::APInt` or `llvm::APFloat` scalar op member."""
  attr_val = _emit_member_getter(
      emitter, operand, getter, raw_cpp_type, is_optional=True
  )
  var_val = emitc_utils.declare_emitc_var(result_type)
  inner_cpp = namespaces.get_cpp_type_name(
      emitter, namespaces.map_ast_type(emitter, inner_type)
  )
  val_expr = f'{{}}->{ext_fn}()'
  if isinstance(inner_type, types_mod.IntegerType) and inner_type.width != 64:
    val_expr = f'static_cast<{inner_cpp}>({val_expr})'
  verbatim.emit_optional_from_cond(
      var_val,
      '{}.has_value()',
      [attr_val],
      inner_cpp,
      val_expr,
      [attr_val],
  )
  return emitter.get_value(emitc.LoadOp(result_type, var_val))


def emit_optional_string_member(
    emitter: Any,
    operand: ir.Value,
    getter: str,
    result_type: ir.Type,
) -> ir.Value:
  """Extracts an optional string attribute as a `std::optional<std::string>`.

  ODS getters of optional string attributes return
  `std::optional<llvm::StringRef>`.

  Args:
    emitter: The active `CppEmitter`.
    operand: The EmitC value of the op.
    getter: The getter call, e.g. `getName()`.
    result_type: The EmitC `std::optional<std::string>` result type.

  Returns:
    The EmitC value of the `std::optional<std::string>`.
  """
  attr_val = _emit_member_getter(
      emitter,
      operand,
      getter,
      namespaces.qualify_cpp_name(emitter, 'llvm::StringRef'),
      is_optional=True,
  )
  var_val = emitc_utils.declare_emitc_var(result_type)
  verbatim.emit_optional_from_cond(
      var_val,
      '{}.has_value()',
      [attr_val],
      'std::string',
      '{}->str()',
      [attr_val],
  )
  return emitter.get_value(emitc.LoadOp(result_type, var_val))


def emit_optional_value_member(
    emitter: Any,
    operand: ir.Value,
    getter: str,
    result_type: ir.Type,
    ods_getter: str | None = None,
) -> ir.Value:
  """Extracts an `Optional<...>` operand or result as a `std::optional`.

  The ODS getter returns a null `mlir::Value` when the operand (result) is
  absent; presence is tested via `static_cast<bool>(v)`, so `.getType()` is
  never called on a null value.

  Args:
    emitter: The active `CppEmitter`.
    operand: The EmitC value of the op.
    getter: The getter call, e.g. `getDynamicShape()`.
    result_type: The EmitC `std::optional<mlir::Value>` result type.
    ods_getter: Optional untyped ODS getter, e.g. `getODSOperands(0)`.

  Returns:
    The EmitC value of the `std::optional<mlir::Value>`.
  """
  value_name = namespaces.qualify_cpp_name(emitter, 'mlir::Value')
  if ods_getter:
    var_val = emitc_utils.declare_emitc_var(result_type)
    verbatim.emit_optional_from_cond(
        var_val,
        f'!{{}}.{ods_getter}.empty()',
        [operand],
        value_name,
        f'*{{}}.{ods_getter}.begin()',
        [operand],
    )
    return emitter.get_value(emitc.LoadOp(result_type, var_val))

  raw_val = _emit_member_getter(emitter, operand, getter, value_name)
  var_val = emitc_utils.declare_emitc_var(result_type)
  verbatim.emit_optional_from_cond(
      var_val,
      'static_cast<bool>({})',
      [raw_val],
      value_name,
      '{}',
      [raw_val],
  )
  return emitter.get_value(emitc.LoadOp(result_type, var_val))


def emit_shaped_type_member(
    emitter: Any,
    operand: ir.Value,
    callee_name: str,
    result_type: ir.Type,
) -> ir.Value:
  """Helper to emit shaped type member access."""
  shaped_val = _emit_shaped_type_cast(emitter, operand)
  return emitter.get_value(
      emitc.MemberCallOpaqueOp(
          result=[result_type],
          receiver=shaped_val,
          callee=ir.StringAttr.get(callee_name),
          arg_operands=[],
      )
  )


def emit_tensor_shape(
    emitter: Any,
    operand: ir.Value,
    result_type: ir.Type,
) -> ir.Value:
  """Emits a `hasRank()`-guarded tensor shape access (`optional` or `vector`)."""
  shaped_val = _emit_shaped_type_cast(emitter, operand)

  var_val = emitc_utils.declare_emitc_var(result_type)
  if str(result_type).startswith('!emitc.opaque<"std::optional<'):
    verbatim.emit_optional_from_cond(
        var_val,
        '{}.hasRank()',
        [shaped_val],
        'std::vector<int64_t>',
        '{}.getShape().vec()',
        [shaped_val],
    )
  else:
    verbatim.emit_ternary_assign(
        var_val,
        '{}.hasRank()',
        [shaped_val],
        '{}.getShape().vec()',
        [shaped_val],
        'std::vector<int64_t>()',
        [],
    )
  return emitter.get_value(emitc.LoadOp(result_type, var_val))


def emit_value_range_values(
    emitter: Any,
    operand: ir.Value,
    getter: str,
    declared_type: types_mod.Type,
    cpp_type: str,
    result_type: ir.Type,
    member_name: str,
) -> ir.Value:
  """Emits `std::vector<T>(r.begin(), r.end())` for a variadic op member.

  `Variadic<...>` operand (result) getters return an
  `mlir::Operation::operand_range` (`result_range`) of `mlir::Value`s (or
  `mlir::OpResult`s), which are copied into the `std::vector` that `list[...]`
  lowers to.

  Args:
    emitter: The active `CppEmitter`.
    operand: The EmitC value of the op.
    getter: The getter call, e.g. `getValues()`.
    declared_type: The member's declared `list[...]` type.
    cpp_type: The normalized C++ range type, e.g.
      `mlir::Operation::operand_range`.
    result_type: The EmitC type of the resulting vector.
    member_name: The op member's name (unused).

  Returns:
    The EmitC value of the vector.
  """
  del member_name  # Unused.
  list_t = cast(types_mod.ListType, declared_type)
  elem_emitc_type = namespaces.map_ast_type(emitter, list_t.element_type)
  elem_cpp = namespaces.get_cpp_type_name(emitter, elem_emitc_type)
  vec_cpp = f'std::vector<{elem_cpp}>'
  range_cpp = namespaces.qualify_cpp_name(emitter, cpp_type.lstrip(':'))
  range_val = _emit_member_getter(emitter, operand, getter, range_cpp)
  var_val = emitc_utils.declare_emitc_var(result_type)
  _emit_range_to_vector(var_val, range_val, vec_cpp)
  return emitter.get_value(emitc.LoadOp(result_type, var_val))


def find_context_provider(emitter: Any) -> ir.Value | None:
  """Returns a function argument that provides `.getContext()`, if any."""
  if getattr(emitter, 'has_op_receiver', False) and emitter.fn_args:
    return emitter.fn_args[0]
  type_arg: ir.Value | None = None
  for arg in emitter.fn_args:
    if is_opaque_type(arg.type, 'mlir::Value') or is_opaque_type(
        arg.type, 'Value'
    ):
      return arg
    if type_arg is None and (
        is_opaque_type(arg.type, 'mlir::Type')
        or is_opaque_type(arg.type, 'Type')
    ):
      type_arg = arg
  return type_arg


def is_opaque_type(ir_type: ir.Type, cpp_name: str) -> bool:
  """Returns whether `ir_type` is `!emitc.opaque<"<cpp_name>">`."""
  return ir_type == ir.Type.parse(
      f'!emitc.opaque<"{cpp_name}">', context=ir_type.context
  )


def is_str_compare_use(use: ir.OpOperand) -> bool:
  """Returns whether `use` compares against a `type_meta` operand via EQ/NE."""
  if use.owner.name != 'clover.compare' or 'pred' not in use.owner.attributes:
    return False
  pred_val = cast(ir.IntegerAttr, use.owner.attributes['pred']).value
  if pred_val not in (
      clover_attrs.ComparePred.EQ.value,
      clover_attrs.ComparePred.NE.value,
  ):
    return False
  other_idx = 1 - use.operand_number
  return types_mod.TypeMetaType.matches(str(use.owner.operands[other_idx].type))


def is_str_global_symbol_val(val: ir.Value) -> bool:
  """Returns whether `val` comes from `clover.get_global_symbol @str`."""
  owner = val.owner
  raw_op = owner.operation if hasattr(owner, 'operation') else owner
  if (
      not isinstance(raw_op, ir.Operation)
      or raw_op.name != 'clover.get_global_symbol'
      or 'name' not in raw_op.attributes
  ):
    return False
  name_attr = raw_op.attributes['name']
  return (
      isinstance(name_attr, ir.FlatSymbolRefAttr) and name_attr.value == 'str'
  )


def to_title_case(name: str) -> str:
  """Converts a snake_case name to TitleCase matching `llvm::convertToCamelFromSnakeCase`."""
  if not name:
    return ''
  return name[:1].upper() + re.sub(
      r'_([a-z])', lambda m: m.group(1).upper(), name[1:]
  )


def unwrap_optional(
    emitter: Any, opt_operand: ir.Value, result_type: ir.Type
) -> ir.Value:
  """Emits `opt.has_value() ? *opt : T()` to unwrap a narrowed optional."""
  cpp_res_type = namespaces.get_cpp_type_name(emitter, result_type)
  var_val = emitc_utils.declare_emitc_var(result_type)
  _emit_optional_unwrap_or_default(var_val, opt_operand, cpp_res_type)
  return emitter.get_value(emitc.LoadOp(result_type, var_val))


# Maps the normalized C++ attribute return/storage type of a list-typed op
# member to its C++ vector extraction helper.
LIST_MEMBER_CONVERTERS: dict[str, Callable[..., ir.Value]] = {
    'mlir::ArrayAttr': emit_int_array_attr_values,
    **{
        spec.attr_cpp_type: emit_dense_array_attr_values
        for spec in utils.DENSE_ARRAY_ATTR_SPECS
    },
    'mlir::DenseIntElementsAttr': emit_elements_attr_values,
    'mlir::ElementsAttr': emit_elements_attr_values,
    'mlir::Operation::operand_range': emit_value_range_values,
    'mlir::Operation::result_range': emit_value_range_values,
}

# Maps shaped/tensor member names to their C++ extraction functions.
SHAPED_VALUE_MEMBER_ACCESSORS: dict[str, Callable[..., ir.Value]] = {
    'element_type': lambda emitter, operand, res_type: (
        emit_shaped_type_member(emitter, operand, 'getElementType', res_type)
    ),
    'shape': emit_tensor_shape,
    'type': emit_value_type,
}

# Maps type + member name to a function that emits the member access.
SPECIAL_MEMBER_ACCESSORS: dict[str, dict[str, Callable[..., ir.Value]]] = {
    '!clover.clover_type<ANY>': SHAPED_VALUE_MEMBER_ACCESSORS,
    '!clover.runtime_type': SHAPED_VALUE_MEMBER_ACCESSORS,
    '!clover.typeref<Tensor>': SHAPED_VALUE_MEMBER_ACCESSORS,
    '!clover.typeref<shaped>': SHAPED_VALUE_MEMBER_ACCESSORS,
    '!clover.typeref<tensor>': SHAPED_VALUE_MEMBER_ACCESSORS,
}
