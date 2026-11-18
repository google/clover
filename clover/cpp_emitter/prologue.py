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

"""Helpers for emitting verifier prologue invariant guards.

Constructs C++ checks for result counts, operand counts, segment size
attributes, attribute presence and constraints, group sizes, and struct member
types via `cpp_emitter.verbatim`.
"""

from collections.abc import Sequence
import dataclasses
from typing import Any

from clover import floating_point as fp
from clover import types as types_mod
from clover.cpp_emitter import member_access
from clover.cpp_emitter import namespaces
from clover.cpp_emitter import verbatim
from mlir import ir


@dataclasses.dataclass(frozen=True)
class AttrMemberInfo:
  """Metadata for an ODS attribute member on an op struct."""

  cpp_type: str = ''
  is_optional: bool = False
  name: str = ''
  summary: str = ''
  type: types_mod.Type = dataclasses.field(default_factory=types_mod.NoneType)


@dataclasses.dataclass(frozen=True)
class OdsGroupInfo:
  """Metadata for an ODS operand or result group."""

  index: int = 0
  is_optional: bool = False
  is_variadic: bool = False
  name: str = ''


@dataclasses.dataclass
class StructMetadata:
  """Aggregated ODS metadata for a declared Clover op struct."""

  attr_members: list[AttrMemberInfo] = dataclasses.field(default_factory=list)
  has_operand_segments: bool = False
  has_result_segments: bool = False
  member_cpp_types: dict[str, str] = dataclasses.field(default_factory=dict)
  member_ods_getters: dict[str, str] = dataclasses.field(default_factory=dict)
  member_types: dict[str, types_mod.Type] = dataclasses.field(
      default_factory=dict
  )
  min_operands: int | None = None
  min_results: int | None = None
  num_operands: int | None = None
  num_results: int | None = None
  operand_groups: list[OdsGroupInfo] = dataclasses.field(default_factory=list)
  result_groups: list[OdsGroupInfo] = dataclasses.field(default_factory=list)


def _attr_constraint_check(
    emitter: Any,
    attr_member: AttrMemberInfo | dict[str, Any],
    deref_expr: str,
) -> tuple[str, str] | None:
  """Returns `(cond_expr, summary)` for an attribute's storage/type constraint."""
  if isinstance(attr_member, AttrMemberInfo):
    attr_type = attr_member.type
    cpp_type = attr_member.cpp_type.removeprefix('::')
    summary = attr_member.summary
  else:
    attr_type = attr_member['type']
    cpp_type = attr_member.get('cpp_type', '').removeprefix('::')
    summary = attr_member.get('summary', '')

  unwrapped_type, _ = types_mod.unwrap_optional(attr_type)

  if isinstance(unwrapped_type, types_mod.BoolType):
    bool_attr = namespaces.qualify_cpp_name(emitter, 'mlir::BoolAttr')
    return (
        f'llvm::isa<{bool_attr}>({deref_expr})',
        summary or 'boolean attribute',
    )

  if isinstance(unwrapped_type, types_mod.IntegerType):
    int_attr = namespaces.qualify_cpp_name(emitter, 'mlir::IntegerAttr')
    width = unwrapped_type.width or types_mod.DEFAULT_INT_WIDTH
    if bool(unwrapped_type.signed):
      type_method = f'isSignedInteger({width})'
      default_summary = f'{width}-bit signed integer attribute'
    elif unwrapped_type.is_unsigned:
      type_method = f'isUnsignedInteger({width})'
      default_summary = f'{width}-bit unsigned integer attribute'
    else:
      type_method = f'isSignlessInteger({width})'
      default_summary = f'{width}-bit signless integer attribute'
    cond = (
        f'llvm::isa<{int_attr}>({deref_expr}) &&'
        f' llvm::cast<{int_attr}>({deref_expr}).getType().{type_method}'
    )
    return (cond, summary or default_summary)

  if isinstance(unwrapped_type, types_mod.FloatType):
    float_attr = namespaces.qualify_cpp_name(emitter, 'mlir::FloatAttr')
    fmt = unwrapped_type.fmt
    if fmt == fp.FloatFormat.F16:
      type_method = 'isF16()'
      default_summary = '16-bit float attribute'
    elif fmt == fp.FloatFormat.BF16:
      type_method = 'isBF16()'
      default_summary = '16-bit bfloat attribute'
    elif fmt == fp.FloatFormat.F32:
      type_method = 'isF32()'
      default_summary = '32-bit float attribute'
    elif fmt == fp.FloatFormat.F64:
      type_method = 'isF64()'
      default_summary = '64-bit float attribute'
    else:
      return None
    cond = (
        f'llvm::isa<{float_attr}>({deref_expr}) &&'
        f' llvm::cast<{float_attr}>({deref_expr}).getType().{type_method}'
    )
    return (cond, summary or default_summary)

  if isinstance(unwrapped_type, types_mod.StringType):
    str_attr = namespaces.qualify_cpp_name(emitter, 'mlir::StringAttr')
    if unwrapped_type.values:
      val_checks = ' || '.join(
          f'llvm::cast<{str_attr}>({deref_expr}).getValue() =='
          f' {verbatim.escape_cpp_string(v, for_verbatim=True)}'
          for v in unwrapped_type.values
      )
      default_summary = 'string attribute whose value is ' + ', or '.join(
          unwrapped_type.values
      )
      return (
          f'llvm::isa<{str_attr}>({deref_expr}) && ({val_checks})',
          summary or default_summary,
      )
    return (
        f'llvm::isa<{str_attr}>({deref_expr})',
        summary or 'string attribute',
    )

  if isinstance(unwrapped_type, types_mod.ListType) and isinstance(
      unwrapped_type.element_type, types_mod.IntegerType
  ):
    if cpp_type == 'mlir::DenseIntElementsAttr':
      dense_attr = namespaces.qualify_cpp_name(
          emitter, 'mlir::DenseIntElementsAttr'
      )
      elem_t = unwrapped_type.element_type
      width = elem_t.width or types_mod.DEFAULT_INT_WIDTH
      if bool(elem_t.signed):
        type_method = f'isSignedInteger({width})'
        default_summary = f'{width}-bit signed integer elements attribute'
      elif elem_t.is_unsigned:
        type_method = f'isUnsignedInteger({width})'
        default_summary = f'{width}-bit unsigned integer elements attribute'
      else:
        type_method = f'isSignlessInteger({width})'
        default_summary = f'{width}-bit signless integer elements attribute'
      cond = (
          f'llvm::isa<{dense_attr}>({deref_expr}) &&'
          f' llvm::cast<{dense_attr}>({deref_expr}).getType().getElementType().{type_method}'
      )
      return (cond, summary or default_summary)
    if cpp_type == 'mlir::ElementsAttr':
      elem_attr = namespaces.qualify_cpp_name(emitter, 'mlir::ElementsAttr')
      return (
          f'llvm::isa<{elem_attr}>({deref_expr})',
          summary or 'constant vector/tensor attribute',
      )

  return None


def _is_tensor_type(clover_type: types_mod.Type) -> bool:
  """Returns whether `clover_type` is the builtin `tensor` struct type."""
  return isinstance(
      clover_type, types_mod.TypeRef
  ) and clover_type.name_val in ('Tensor', 'tensor')


def emit_attr_guards(
    emitter: Any,
    op_val: ir.Value,
    attr_members: Sequence[AttrMemberInfo | dict[str, Any]],
) -> None:
  """Emits attribute presence and storage/type constraint guards in verifier prologues.

  Fetches each attribute via `op->getInherentAttr("<name>")`, which is engaged
  on TableGen-generated MLIR operations (even when the underlying property is
  null) and `std::nullopt` on hand-written `E2eOpBase` C++ stubs. Mirrors
  upstream `genAttributeVerifier` and `OpOrAdaptorHelper::computeAttrMetadata`
  (`mlir/tools/mlir-tblgen/OpDefinitionsGen.cpp`) by emitting required-attribute
  presence checks in sorted attribute-name order followed by per-attribute
  storage/type constraint checks in declaration order.

  Args:
    emitter: The active `CppEmitter`.
    op_val: The MLIR operation `ir.Value` being verified.
    attr_members: Sequence of attribute metadata info/dicts from
      `populate_struct_metadata`.
  """
  if not attr_members:
    return

  def _attr_name(a: AttrMemberInfo | dict[str, Any]) -> str:
    return a.name if isinstance(a, AttrMemberInfo) else a['name']

  def _attr_is_opt(a: AttrMemberInfo | dict[str, Any]) -> bool:
    return (
        a.is_optional
        if isinstance(a, AttrMemberInfo)
        else a.get('is_optional', False)
    )

  checks_by_name: dict[str, tuple[str, str] | None] = {}
  for attr in attr_members:
    name = _attr_name(attr)
    checks_by_name[name] = _attr_constraint_check(
        emitter, attr, f'*tblgen_{name}'
    )

  for attr in sorted(attr_members, key=_attr_name):
    name = _attr_name(attr)
    is_optional = _attr_is_opt(attr)
    if is_optional and checks_by_name[name] is None:
      continue
    var_name = f'tblgen_{name}'
    escaped_name = verbatim.escape_cpp_string(name, for_verbatim=True)
    verbatim.emit_via_format_string(
        f'auto {var_name} = {{}}->getInherentAttr({escaped_name});',
        [op_val],
    )
    if not is_optional:
      verbatim.emit_guard_return_error(
          f'{var_name}.has_value() && !*{var_name}',
          [],
          op_val,
          f"requires attribute '{name}'",
      )

  for attr in attr_members:
    name = _attr_name(attr)
    check = checks_by_name[name]
    if check is None:
      continue
    cond_expr, summary = check
    var_name = f'tblgen_{name}'
    verbatim.emit_guard_return_error(
        f'{var_name}.has_value() && *{var_name} && !({cond_expr})',
        [],
        op_val,
        f"attribute '{name}' failed to satisfy constraint: {summary}",
    )


def emit_count_guard(
    op_val: ir.Value,
    *,
    kind: str,
    num_elements: int,
    min_elements: int,
    has_segments: bool,
) -> None:
  """Emits result or operand count guards in verifier prologues.

  The diagnostic strings generated here match MLIR's TableGen-generated op
  traits (`OpTrait::ZeroOperands`, `OneOperand`, `NOperands`,
  `AtLeastNOperands`,
  `ZeroResults`, `OneResult`, `NResults`, and `AtLeastNResults` in
  `mlir/IR/OpDefinition.h`). Note that MLIR's operand traits append
  `", but found " << op->getNumOperands()` to mismatch diagnostics whereas its
  result traits do not.

  Args:
    op_val: The MLIR operation `ir.Value` being verified.
    kind: Either `'operand'` or `'result'`.
    num_elements: Total declared count of operands or results.
    min_elements: Minimum required elements (accounting for variadics).
    has_segments: Whether the operation has segment size attributes.

  Raises:
    ValueError: If `kind` is neither `'operand'` nor `'result'`.
  """
  if kind == 'operand':
    method = 'getNumOperands'
    noun = 'operands'
    one_text = 'a single operand'
    found_suffix = f', but found " << {{}}->{method}()'
    found_args = [op_val]
  elif kind == 'result':
    method = 'getNumResults'
    noun = 'results'
    one_text = 'one result'
    found_suffix = '"'
    found_args = []
  else:
    raise ValueError(f"Unknown kind: {kind!r}; expected 'operand' or 'result'")

  stream_args = []
  if num_elements == min_elements and not has_segments:
    cond = f'{{}}->{method}() != {num_elements}'
    if num_elements == 0:
      stream_fmt = f' << "requires zero {noun}"'
    elif num_elements == 1:
      stream_fmt = f' << "requires {one_text}"'
    else:
      stream_fmt = f' << "expected {num_elements} {noun}{found_suffix}'
      stream_args = found_args
  elif min_elements > 0:
    cond = f'{{}}->{method}() < {min_elements}'
    stream_fmt = f' << "expected {min_elements} or more {noun}{found_suffix}'
    stream_args = found_args
  else:
    return

  verbatim.emit_guard_return_stream(
      cond, [op_val], op_val, stream_fmt, stream_args
  )


def emit_group_sizes_guard(
    op_val: ir.Value,
    *,
    kind: str,
    groups: Sequence[tuple[int, bool, bool]],
    has_segments: bool,
) -> None:
  """Emits the `flat_{operand,result}_idx` group-size validation loop.

  Args:
    op_val: The MLIR operation `ir.Value` being verified.
    kind: Either `'operand'` or `'result'`.
    groups: Sequence of `(ods_index, is_optional, is_variadic)` tuples for each
      group.
    has_segments: Whether segment size attributes are present on the op.

  Raises:
    ValueError: If `kind` is neither `'operand'` nor `'result'`.
  """
  if kind == 'operand':
    method = 'getODSOperands'
    flat_name = 'flat_operand_idx'
    target_word = 'operand'
  elif kind == 'result':
    method = 'getODSResults'
    flat_name = 'flat_result_idx'
    target_word = 'result'
  else:
    raise ValueError(f"Unknown kind: {kind!r}; expected 'operand' or 'result'")

  check_indices = [
      i
      for i, (_, is_opt, is_var) in enumerate(groups)
      if is_opt or (has_segments and not is_var)
  ]
  if not check_indices:
    return

  verbatim.emit_raw_line(f'unsigned {flat_name} = 0;')
  last_checked = check_indices[-1]
  for i, (idx, is_opt, is_var) in enumerate(groups):
    if is_opt or (has_segments and not is_var):
      cmp_op, expected = ('> 1', '0 or 1') if is_opt else ('!= 1', '1')
      verbatim.emit_guard_return_stream(
          f'{{}}.{method}({idx}).size() {cmp_op}',
          [op_val],
          op_val,
          f' << "{target_word} group starting at #" << {flat_name} << "'
          f' requires {expected} element, but found " <<'
          f' {{}}.{method}({idx}).size()',
          [op_val],
      )
    if i < last_checked:
      verbatim.emit_via_format_string(
          f'{flat_name} += {{}}.{method}({idx}).size();', [op_val]
      )


def emit_segment_sizes_guard(
    op_val: ir.Value,
    *,
    kind: str,
    expected_num_segments: int,
    dense_i32_array_type: str,
    attribute_type: str,
) -> None:
  """Emits the 5-statement `{operand,result}SegmentSizes` validation block.

  Args:
    op_val: The MLIR operation `ir.Value` being verified.
    kind: Either `'operand'` or `'result'`.
    expected_num_segments: Expected number of elements in the segment array.
    dense_i32_array_type: C++ type for `DenseI32ArrayAttr`.
    attribute_type: C++ type for `Attribute`.

  Raises:
    ValueError: If `kind` is neither `'operand'` nor `'result'`.
  """
  if kind == 'operand':
    attr_name = 'operandSegmentSizes'
    var_name = 'opSizeAttr'
    count_var = 'opTotalCount'
    get_num = 'getNumOperands'
    count_name = 'operand count'
  elif kind == 'result':
    attr_name = 'resultSegmentSizes'
    var_name = 'resSizeAttr'
    count_var = 'resTotalCount'
    get_num = 'getNumResults'
    count_name = 'result count'
  else:
    raise ValueError(f"Unknown kind: {kind!r}; expected 'operand' or 'result'")

  verbatim.emit_via_format_string(
      f'auto {var_name} = llvm::dyn_cast_or_null<{dense_i32_array_type}>('
      f'{{}}->getInherentAttr("{attr_name}").value_or({attribute_type}()));',
      [op_val],
  )
  verbatim.emit_guard_return_error(
      f'!{var_name} || {var_name}.size() != {expected_num_segments}',
      [],
      op_val,
      f"requires dense i32 array attribute '{attr_name}'",
  )
  verbatim.emit_for_each_guard_return_error(
      'int32_t element',
      f'{var_name}.asArrayRef()',
      [],
      'element < 0',
      [],
      op_val,
      f"'{attr_name}' attribute cannot have negative elements",
  )
  verbatim.emit_raw_line(
      f'size_t {count_var} = llvm::sum_of({var_name}.asArrayRef(), size_t(0));'
  )
  verbatim.emit_guard_return_stream(
      f'{count_var} != {{}}->{get_num}()',
      [op_val],
      op_val,
      f' << "{count_name} (" << {{}}->{get_num}() << ") does not match with the'
      f' total size (" << {count_var} << ") specified in attribute'
      f" '{attr_name}'\"",
      [op_val],
  )


def emit_tensor_member_guard(
    op_val: ir.Value,
    *,
    member_name: str,
    getter: str,
    ods_getter: str | None,
    tensor_type_name: str,
    is_optional: bool = False,
    is_variadic: bool = False,
    value_type_name: str = 'mlir::Value',
) -> None:
  """Emits the `llvm::isa<TensorType>` prologue guard for tensor members.

  Args:
    op_val: The MLIR operation `ir.Value` being verified.
    member_name: Identifier name of the member for diagnostic messages.
    getter: C++ getter method on the operation (e.g. `'getOperands()[0]'`).
    ods_getter: Name of the ODS accessor if applicable, or None.
    tensor_type_name: C++ type name of the required tensor type.
    is_optional: Whether the member is optional.
    is_variadic: Whether the member is variadic.
    value_type_name: C++ value type name (defaults to `'mlir::Value'`).
  """
  if is_variadic:
    effective_getter = ods_getter or getter
    verbatim.emit_for_each_guard_return_error(
        f'{value_type_name} element',
        f'{{}}.{effective_getter}',
        [op_val],
        f'!llvm::isa<{tensor_type_name}>(element.getType())',
        [],
        op_val,
        f'{member_name} must be tensors',
    )
    return

  if ods_getter:
    val_expr = verbatim.emit_deref_first('{}', ods_getter)
    presence_check = f'!{{}}.{ods_getter}.empty() &&'
  else:
    val_expr = f'{{}}.{getter}'
    presence_check = f'{{}}.{getter} &&'

  isa_check = f'!llvm::isa<{tensor_type_name}>({val_expr}.getType())'
  if is_optional:
    cond_fmt = f'{presence_check} {isa_check}'
    cond_args = [op_val, op_val]
  else:
    cond_fmt = isa_check
    cond_args = [op_val]

  verbatim.emit_guard_return_error(
      cond_fmt,
      cond_args,
      op_val,
      f'{member_name} must be a tensor',
  )


def emit_verifier_prologue(
    emitter: Any, target_op: ir.Operation | ir.OpView
) -> None:
  """Emits verifier prologue invariant guards for `target_op`."""
  target_op = (
      target_op.operation if isinstance(target_op, ir.OpView) else target_op
  )
  if not (
      emitter.is_verifier
      and emitter.has_op_receiver
      and 'clover_base_op' in target_op.attributes
  ):
    return

  base_op_name = ir.StringAttr(target_op.attributes['clover_base_op']).value
  meta = (
      emitter.struct_metadata.get(base_op_name)
      if hasattr(emitter, 'struct_metadata')
      else None
  )

  if meta is not None:
    num_operands = meta.num_operands
    num_results = meta.num_results
    min_operands = meta.min_operands if meta.min_operands is not None else 0
    min_results = meta.min_results if meta.min_results is not None else 0
    has_operand_segments = meta.has_operand_segments
    has_result_segments = meta.has_result_segments
    operand_groups = meta.operand_groups
    result_groups = meta.result_groups
    attr_members = meta.attr_members
    member_types = meta.member_types
    member_ods_getters = meta.member_ods_getters
  else:
    num_operands = getattr(emitter, 'struct_num_operands', {}).get(base_op_name)
    num_results = getattr(emitter, 'struct_num_results', {}).get(base_op_name)
    min_operands = getattr(emitter, 'struct_min_operands', {}).get(
        base_op_name, 0
    )
    min_results = getattr(emitter, 'struct_min_results', {}).get(
        base_op_name, 0
    )
    has_operand_segments = getattr(
        emitter, 'struct_has_operand_segments', {}
    ).get(base_op_name, False)
    has_result_segments = getattr(
        emitter, 'struct_has_result_segments', {}
    ).get(base_op_name, False)
    operand_groups = getattr(emitter, 'struct_operand_groups', {}).get(
        base_op_name, []
    )
    result_groups = getattr(emitter, 'struct_result_groups', {}).get(
        base_op_name, []
    )
    attr_members = getattr(emitter, 'struct_attr_members', {}).get(
        base_op_name, []
    )
    member_types = getattr(emitter, 'struct_member_types', {}).get(
        base_op_name, {}
    )
    member_ods_getters = getattr(emitter, 'struct_member_ods_getters', {}).get(
        base_op_name, {}
    )

  if num_operands is not None and num_results is not None:
    # 1. Result count check.
    emit_count_guard(
        emitter.fn_args[0],
        kind='result',
        num_elements=num_results,
        min_elements=min_results,
        has_segments=has_result_segments,
    )

    # 2. Operand count check.
    emit_count_guard(
        emitter.fn_args[0],
        kind='operand',
        num_elements=num_operands,
        min_elements=min_operands,
        has_segments=has_operand_segments,
    )

    # 3. Segment attribute check.
    if has_operand_segments:
      dense_i32_arr_type = namespaces.qualify_cpp_name(
          emitter, 'mlir::DenseI32ArrayAttr'
      )
      attr_type = namespaces.qualify_cpp_name(emitter, 'mlir::Attribute')
      emit_segment_sizes_guard(
          emitter.fn_args[0],
          kind='operand',
          expected_num_segments=num_operands,
          dense_i32_array_type=dense_i32_arr_type,
          attribute_type=attr_type,
      )

    if has_result_segments:
      dense_i32_arr_type = namespaces.qualify_cpp_name(
          emitter, 'mlir::DenseI32ArrayAttr'
      )
      attr_type = namespaces.qualify_cpp_name(emitter, 'mlir::Attribute')
      emit_segment_sizes_guard(
          emitter.fn_args[0],
          kind='result',
          expected_num_segments=num_results,
          dense_i32_array_type=dense_i32_arr_type,
          attribute_type=attr_type,
      )

  # 4. Attribute presence and storage/type constraint checks.
  emit_attr_guards(
      emitter,
      emitter.fn_args[0],
      attr_members,
  )

  if num_operands is not None and num_results is not None:
    # 5. Optional / segmented group size check.
    # Upstream genOperandResultVerifier (OpDefinitionsGen.cpp:3816-3832)
    # reports the flat value index (running count of preceding values),
    # not the ODS group index.
    emit_group_sizes_guard(
        emitter.fn_args[0],
        kind='operand',
        groups=[
            (g.index, g.is_optional, g.is_variadic)
            if isinstance(g, OdsGroupInfo)
            else (g['index'], g['is_optional'], g['is_variadic'])
            for g in operand_groups
        ],
        has_segments=has_operand_segments,
    )

    emit_group_sizes_guard(
        emitter.fn_args[0],
        kind='result',
        groups=[
            (g.index, g.is_optional, g.is_variadic)
            if isinstance(g, OdsGroupInfo)
            else (g['index'], g['is_optional'], g['is_variadic'])
            for g in result_groups
        ],
        has_segments=has_result_segments,
    )

  for member_name, member_type in member_types.items():
    getter = f'get{member_access.to_title_case(member_name)}()'
    ods_getter = member_ods_getters.get(member_name)
    tensor_type_name = namespaces.qualify_cpp_name(emitter, 'mlir::TensorType')
    if _is_tensor_type(member_type):
      emit_tensor_member_guard(
          emitter.fn_args[0],
          member_name=member_name,
          getter=getter,
          ods_getter=ods_getter,
          tensor_type_name=tensor_type_name,
      )
    elif isinstance(member_type, types_mod.OptionalType) and _is_tensor_type(
        member_type.inner_type
    ):
      # `Optional<...>` tensor operands/results: null when absent.
      emit_tensor_member_guard(
          emitter.fn_args[0],
          member_name=member_name,
          getter=getter,
          ods_getter=ods_getter,
          tensor_type_name=tensor_type_name,
          is_optional=True,
      )
    elif isinstance(member_type, types_mod.ListType) and _is_tensor_type(
        member_type.element_type
    ):
      # `Variadic<...>` tensor operands/results: check every element.
      value_name = namespaces.qualify_cpp_name(emitter, 'mlir::Value')
      emit_tensor_member_guard(
          emitter.fn_args[0],
          member_name=member_name,
          getter=getter,
          ods_getter=ods_getter,
          tensor_type_name=tensor_type_name,
          is_variadic=True,
          value_type_name=value_name,
      )


def _parse_member_metadata(
    emitter: Any, member_dict: ir.DictAttr, meta: StructMetadata
) -> None:
  """Populates `meta` with type, attribute, and ODS group info for one member."""
  m_name = ir.StringAttr(member_dict['name']).value
  type_attr = ir.TypeAttr(member_dict['type'])
  clover_t = emitter.get_clover_type(type_attr.value)
  if 'allowed_values' in member_dict:
    allowed = tuple(
        ir.StringAttr(v).value
        for v in ir.ArrayAttr(member_dict['allowed_values'])
    )
    clover_t = types_mod.with_string_values(clover_t, allowed)
  meta.member_types[m_name] = clover_t
  if 'cpp_type' in member_dict:
    meta.member_cpp_types[m_name] = ir.StringAttr(member_dict['cpp_type']).value
  if 'is_attr' in member_dict and bool(
      ir.BoolAttr(member_dict['is_attr']).value
  ):
    is_opt = (
        bool(ir.BoolAttr(member_dict['is_optional']).value)
        if 'is_optional' in member_dict
        else isinstance(clover_t, types_mod.OptionalType)
    )
    summary = (
        ir.StringAttr(member_dict['attr_summary']).value
        if 'attr_summary' in member_dict
        else ''
    )
    meta.attr_members.append(
        AttrMemberInfo(
            cpp_type=meta.member_cpp_types.get(m_name, ''),
            is_optional=is_opt,
            name=m_name,
            summary=summary,
            type=clover_t,
        )
    )
  if 'ods_operand_index' in member_dict:
    idx = ir.IntegerAttr(member_dict['ods_operand_index']).value
    meta.member_ods_getters[m_name] = f'getODSOperands({idx})'
    is_opt = (
        bool(ir.BoolAttr(member_dict['is_optional']).value)
        if 'is_optional' in member_dict
        else isinstance(clover_t, types_mod.OptionalType)
    )
    is_var = (
        bool(ir.BoolAttr(member_dict['is_variadic']).value)
        if 'is_variadic' in member_dict
        else isinstance(clover_t, types_mod.ListType)
    )
    meta.operand_groups.append(
        OdsGroupInfo(
            index=idx,
            is_optional=is_opt,
            is_variadic=is_var,
            name=m_name,
        )
    )
  elif 'ods_result_index' in member_dict:
    idx = ir.IntegerAttr(member_dict['ods_result_index']).value
    meta.member_ods_getters[m_name] = f'getODSResults({idx})'
    is_opt = (
        bool(ir.BoolAttr(member_dict['is_optional']).value)
        if 'is_optional' in member_dict
        else isinstance(clover_t, types_mod.OptionalType)
    )
    is_var = (
        bool(ir.BoolAttr(member_dict['is_variadic']).value)
        if 'is_variadic' in member_dict
        else isinstance(clover_t, types_mod.ListType)
    )
    meta.result_groups.append(
        OdsGroupInfo(
            index=idx,
            is_optional=is_opt,
            is_variadic=is_var,
            name=m_name,
        )
    )


def _parse_struct_counts_and_flags(
    raw_op: ir.Operation, meta: StructMetadata
) -> None:
  """Populates operand/result counts and segment flags on `meta` from `raw_op`."""
  if 'num_operands' in raw_op.attributes:
    meta.num_operands = ir.IntegerAttr(raw_op.attributes['num_operands']).value
  if 'num_results' in raw_op.attributes:
    meta.num_results = ir.IntegerAttr(raw_op.attributes['num_results']).value
  if 'min_operands' in raw_op.attributes:
    meta.min_operands = ir.IntegerAttr(raw_op.attributes['min_operands']).value
  if 'min_results' in raw_op.attributes:
    meta.min_results = ir.IntegerAttr(raw_op.attributes['min_results']).value
  if 'has_operand_segments' in raw_op.attributes:
    meta.has_operand_segments = bool(
        ir.BoolAttr(raw_op.attributes['has_operand_segments']).value
    )
  if 'has_result_segments' in raw_op.attributes:
    meta.has_result_segments = bool(
        ir.BoolAttr(raw_op.attributes['has_result_segments']).value
    )


def _populate_legacy_struct_maps(
    emitter: Any, struct_name: str, meta: StructMetadata
) -> None:
  """Populates legacy parallel `struct_*` dicts on `emitter` when present."""
  if hasattr(emitter, 'struct_attr_members'):
    emitter.struct_attr_members[struct_name] = [
        {
            'cpp_type': a.cpp_type,
            'is_optional': a.is_optional,
            'name': a.name,
            'summary': a.summary,
            'type': a.type,
        }
        for a in meta.attr_members
    ]
  if hasattr(emitter, 'struct_member_types'):
    emitter.struct_member_types[struct_name] = meta.member_types
  if hasattr(emitter, 'struct_member_cpp_types'):
    emitter.struct_member_cpp_types[struct_name] = meta.member_cpp_types
  if hasattr(emitter, 'struct_member_ods_getters'):
    emitter.struct_member_ods_getters[struct_name] = meta.member_ods_getters
  if hasattr(emitter, 'struct_operand_groups'):
    emitter.struct_operand_groups[struct_name] = [
        {
            'index': g.index,
            'is_optional': g.is_optional,
            'is_variadic': g.is_variadic,
            'name': g.name,
        }
        for g in meta.operand_groups
    ]
  if hasattr(emitter, 'struct_result_groups'):
    emitter.struct_result_groups[struct_name] = [
        {
            'index': g.index,
            'is_optional': g.is_optional,
            'is_variadic': g.is_variadic,
            'name': g.name,
        }
        for g in meta.result_groups
    ]


def populate_struct_metadata(emitter: Any, module: ir.Module) -> None:
  """Populates struct and ODS metadata on `emitter` from `clover.declare_struct` ops."""
  if not hasattr(emitter, 'struct_metadata'):
    emitter.struct_metadata = {}

  for op in module.body.operations:
    raw_op = op.operation if hasattr(op, 'operation') else op
    if (
        isinstance(raw_op, ir.Operation)
        and raw_op.name == 'clover.declare_struct'
    ):
      struct_name = ir.StringAttr(raw_op.attributes['sym_name']).value
      meta = StructMetadata()
      for member_attr in ir.ArrayAttr(raw_op.attributes['members']):
        _parse_member_metadata(emitter, ir.DictAttr(member_attr), meta)

      meta.operand_groups.sort(key=lambda g: g.index)
      meta.result_groups.sort(key=lambda g: g.index)
      _parse_struct_counts_and_flags(raw_op, meta)

      emitter.struct_metadata[struct_name] = meta
      _populate_legacy_struct_maps(emitter, struct_name, meta)
      if (
          hasattr(emitter, 'struct_num_operands')
          and meta.num_operands is not None
      ):
        emitter.struct_num_operands[struct_name] = meta.num_operands
      if (
          hasattr(emitter, 'struct_num_results')
          and meta.num_results is not None
      ):
        emitter.struct_num_results[struct_name] = meta.num_results
      if (
          hasattr(emitter, 'struct_min_operands')
          and meta.min_operands is not None
      ):
        emitter.struct_min_operands[struct_name] = meta.min_operands
      if (
          hasattr(emitter, 'struct_min_results')
          and meta.min_results is not None
      ):
        emitter.struct_min_results[struct_name] = meta.min_results
      if hasattr(emitter, 'struct_has_operand_segments'):
        emitter.struct_has_operand_segments[struct_name] = (
            meta.has_operand_segments
        )
      if hasattr(emitter, 'struct_has_result_segments'):
        emitter.struct_has_result_segments[struct_name] = (
            meta.has_result_segments
        )
