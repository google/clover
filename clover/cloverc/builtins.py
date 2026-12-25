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

"""Defines built-in types, attributes, and functions for the Clover IR."""

import dataclasses
from typing import Any

from clover import clover_ops
from clover import types as types_mod
from clover.cloverc import scope as scope_mod
from mlir import ir

# The modules that are built-in to Clover. Consider this the "stdlib" of Clover.
# (While they're "built-in", they're implemented in the Clover DSL.)
BUILTIN_MODULES = {
    'broadcast': 'clover/lib/broadcast.clover',
    'clover': 'clover/lib/stdlib.clover',
}

# Temporary pre-migration stdlib copies for `wrap_ssa_values=False` callers.
LEGACY_BUILTIN_MODULES = {
    'broadcast': 'clover/lib/legacy/broadcast.clover',
    'clover': 'clover/lib/legacy/stdlib.clover',
}


def builtin_modules(wrap_ssa_values: bool = False) -> dict[str, str]:
  """Returns the built-in module path map for the requested wrapping mode."""
  return BUILTIN_MODULES if wrap_ssa_values else LEGACY_BUILTIN_MODULES


def init_builtin_types(scope: scope_mod.Scope):
  """Initializes the built-in types in the [top-level] scope."""

  # Register type_meta first because other types reference it.
  scope.add_type('type_meta', types_mod.TypeMetaType())
  clover_ops.declare_builtin_type(
      sym_name=ir.StringAttr.get('type_meta'),
      loc=ir.Location.unknown(),
  )
  scope.add_symbol(
      'type_meta',
      scope_mod.ResolvedNode(
          value=None,
          type=types_mod.TypeMetaType(scope.get_type('type_meta')),
      ),
  )

  def register_primitive_type(name: str, cloverc_type: types_mod.Type):
    scope.add_type(name, cloverc_type)
    clover_ops.declare_builtin_type(
        sym_name=ir.StringAttr.get(name),
        loc=ir.Location.unknown(),
    )
    scope.add_symbol(
        name,
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(cloverc_type),
        ),
    )

  def register_builtin_struct(name: str, cloverc_type: types_mod.StructType):
    scope.add_type(name, cloverc_type)
    members = []
    for member_name, member_type in cloverc_type.transitive_members().items():
      member_attr = ir.DictAttr.get({
          'name': ir.StringAttr.get(member_name),
          'type': ir.TypeAttr.get(member_type.to_mlir_type()),
      })
      members.append(member_attr)

    parent_attr = (
        ir.StringAttr.get(cloverc_type.parent.mnemonic())
        if cloverc_type.parent is not None
        else None
    )
    clover_ops.declare_struct(
        sym_name=ir.StringAttr.get(name),
        members=ir.ArrayAttr.get(members),
        parent=parent_attr,
        loc=ir.Location.unknown(),
    )
    scope.add_symbol(
        name,
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(cloverc_type),
        ),
    )

  register_primitive_type('Any', types_mod.AnyType())
  register_primitive_type('bool', types_mod.BoolType())
  register_primitive_type('complex', types_mod.ComplexType())
  register_primitive_type('float', types_mod.FloatType(fmt=None))
  register_primitive_type('int', types_mod.IntegerType())
  register_primitive_type('none', types_mod.NoneType())
  register_primitive_type('quantized', types_mod.QuantizedType())
  register_primitive_type('str', types_mod.StringType())
  shaped_type = types_mod.StructType(
      name='shaped',
      members={
          'shape': types_mod.OptionalType(
              types_mod.ListType(types_mod.IntegerType())
          ),
          'element_type': types_mod.TypeMetaType(),
      },
  )
  tensor_type = types_mod.StructType(name='tensor', parent=shaped_type)
  register_builtin_struct('shaped', shaped_type)
  register_builtin_struct('tensor', tensor_type)
  scope.add_symbol(
      'None',
      scope_mod.ResolvedNode(
          value=None,
          type=scope.get_type('none'),
          constant_value=None,
      ),
  )


@dataclasses.dataclass
class FnData:
  inputs: list[types_mod.Type]
  name: str
  output: types_mod.Type
  min_args: int | None = None
  max_args: int | None = None


BUILTIN_FN_DATA = [
    FnData(
        inputs=[types_mod.ListType(types_mod.BoolType())],
        name='all',
        output=types_mod.BoolType(),
    ),
    FnData(
        inputs=[types_mod.ListType(types_mod.BoolType())],
        name='any',
        output=types_mod.BoolType(),
    ),
    FnData(
        inputs=[types_mod.ValueType(types_mod.StructType('tensor'))],
        name='constant_int',
        output=types_mod.OptionalType(types_mod.DEFAULT_INT_TYPE),
    ),
    FnData(
        inputs=[types_mod.ValueType(types_mod.StructType('tensor'))],
        name='constant_ints',
        output=types_mod.OptionalType(
            types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
        ),
    ),
    FnData(
        inputs=[types_mod.AnyType(), types_mod.TypeMetaType()],
        name='isinstance',
        output=types_mod.BoolType(),
    ),
    FnData(
        inputs=[types_mod.ListType(types_mod.AnyType())],
        name='len',
        output=types_mod.IntegerType(),
    ),
    FnData(
        inputs=[types_mod.IntegerType()],
        name='range',
        output=types_mod.ListType(types_mod.IntegerType()),
        min_args=1,
        max_args=3,
    ),
    # TODO: Temporary workaround until Clover supports `__str__` /
    # `__repr__` and structured type/shape formatting; delete `shape_str` and
    # `tensor_type_str` as soon as that support lands.
    FnData(
        inputs=[types_mod.ListType(types_mod.DEFAULT_INT_TYPE)],
        name='shape_str',
        output=types_mod.StringType(),
    ),
    FnData(
        inputs=[
            types_mod.ListType(types_mod.DEFAULT_INT_TYPE),
            types_mod.TypeMetaType(),
        ],
        name='tensor_type_str',
        output=types_mod.StringType(),
    ),
]

BUILTIN_FN_MAP = {data.name: data for data in BUILTIN_FN_DATA}

_CONSTANT_TENSOR_BUILTINS = frozenset({'constant_int', 'constant_ints'})
_LEGACY_CONSTANT_TENSOR_INPUTS: list[types_mod.Type] = [
    types_mod.StructType('tensor')
]


def _builtin_fn_inputs(
    fn_data: FnData, wrap_ssa_values: bool
) -> list[types_mod.Type]:
  """Returns expected inputs for `fn_data`, respecting `wrap_ssa_values`."""
  if not wrap_ssa_values and fn_data.name in _CONSTANT_TENSOR_BUILTINS:
    return _LEGACY_CONSTANT_TENSOR_INPUTS
  return fn_data.inputs


def get_expected_inputs(
    fn_name: str,
    num_args: int,
    func_type: types_mod.FunctionType | None = None,
    loc: ir.Location | None = None,
    wrap_ssa_values: bool = False,
) -> list[types_mod.Type]:
  """Returns expected input types for a function call, validating argument count.

  For builtins in `BUILTIN_FN_MAP`, enforces `[min_args, max_args]` and expands
  variadic parameter lists (such as `range`). For user-defined or local
  functions, falls back to `func_type.inputs`.

  Args:
    fn_name: The name of the called function.
    num_args: The number of arguments provided at the call site.
    func_type: Optional resolved `FunctionType` for non-builtin callees.
    loc: Optional MLIR location to append to any raised `ValueError`.
    wrap_ssa_values: If True, use `value[tensor]` parameter types for tensor
      builtins (`constant_int`, `constant_ints`); if False, keep bare `tensor`
      for callers not yet migrated.

  Returns:
    List of expected Clover types for the arguments.

  Raises:
    ValueError: If the function is unknown or the argument count is invalid.
  """
  loc_suffix = f' @ {loc}' if loc is not None else ''
  fn_data = BUILTIN_FN_MAP.get(fn_name)
  if fn_data is None:
    if func_type is None:
      raise ValueError(f'Unknown builtin function: {fn_name}{loc_suffix}')
    if num_args != len(func_type.inputs):
      raise ValueError(
          f'Function {fn_name} requires {len(func_type.inputs)} arguments, but'
          f' got {num_args}{loc_suffix}'
      )
    return list(func_type.inputs)

  min_args = (
      fn_data.min_args if fn_data.min_args is not None else len(fn_data.inputs)
  )
  max_args = (
      fn_data.max_args if fn_data.max_args is not None else len(fn_data.inputs)
  )
  if not min_args <= num_args <= max_args:
    if min_args == max_args:
      raise ValueError(
          f'Function {fn_name} requires {min_args} arguments, but got'
          f' {num_args}{loc_suffix}'
      )
    raise ValueError(
        f'Function {fn_name} requires {min_args} to {max_args} arguments, but'
        f' got {num_args}{loc_suffix}'
    )

  if fn_name == 'range':
    return [types_mod.IntegerType()] * num_args
  return _builtin_fn_inputs(fn_data, wrap_ssa_values)


def init_builtin_fns(scope: scope_mod.Scope, wrap_ssa_values: bool = False):
  """Initializes the built-in functions in the [top-level] scope."""
  # TODO: More, obviously.

  for data in BUILTIN_FN_DATA:
    fn_inputs = _builtin_fn_inputs(data, wrap_ssa_values)
    fn_clover_type = types_mod.FunctionType(
        inputs=fn_inputs,
        output=data.output,
    )
    scope.add_type(data.name, fn_clover_type)
    inputs = [x.to_mlir_type() for x in fn_inputs]
    output = data.output.to_mlir_type()
    fn_type = ir.FunctionType.get(inputs, [output])
    op = clover_ops.declare_fn(
        function_type=ir.TypeAttr.get(fn_type),
        loc=ir.Location.unknown(),
        sym_name=ir.StringAttr.get(data.name),
    )
    scope.add_symbol(
        data.name,
        scope_mod.ResolvedNode(
            type=fn_clover_type,
            value=op,
        ),
    )


def init_builtins(scope: scope_mod.Scope, wrap_ssa_values: bool = False):
  """Initializes the built-in stuff in the [top-level] scope."""
  # TODO: Assert that the scope is the top-level scope?
  scope.clear()
  global_ctx = scope_mod.get_global_context()
  global_ctx.modules.clear()
  global_ctx.importing.clear()
  global_ctx.module_files.clear()
  init_builtin_types(scope)
  init_builtin_fns(scope, wrap_ssa_values=wrap_ssa_values)


def eval_comptime_builtin(
    fn_name: str,
    args: list[Any],
) -> Any:
  """Evaluates a compile-time builtin function."""
  get_expected_inputs(fn_name, len(args))
  match fn_name:
    case 'all':
      return all(args[0])
    case 'any':
      return any(args[0])
    case 'isinstance':
      return isinstance(args[0], args[1])
    case 'len':
      return len(args[0])
    case 'range':
      return list(range(*args))
    case _:
      raise ValueError(
          f'Unsupported builtin function for constexpr evaluation: {fn_name}'
      )
