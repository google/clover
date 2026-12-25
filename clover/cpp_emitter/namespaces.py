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

"""C++ namespace resolution, symbol qualification, and header emission."""

from collections.abc import Mapping, Sequence
import re
from typing import Any, cast

from clover import floating_point as fp
from clover import symbols
from clover import types as types_mod
from clover import utils
from mlir import ir
from mlir.dialects import func


class _HeaderTypeEmitter:
  """Minimal type mapper context for C++ header generation."""

  def __init__(
      self,
      dialect_to_namespace: dict[str, str],
      default_namespace: str,
      symbol_to_namespace: dict[str, str],
      target_namespace: str = '',
  ):
    self.dialect_to_namespace = dialect_to_namespace
    self.default_namespace = default_namespace
    self.symbol_to_namespace = symbol_to_namespace
    self.target_namespace = utils.normalize_cpp_namespace(target_namespace)
    self.string_type = ir.Type.parse('!emitc.opaque<"std::string">')
    self.type_cache: dict[ir.Type, types_mod.Type] = {}

  def get_clover_type(self, ir_t: ir.Type) -> types_mod.Type:
    if ir_t in self.type_cache:
      return self.type_cache[ir_t]
    clover_type = types_mod.parse_clover_type(str(ir_t))
    self.type_cache[ir_t] = clover_type
    return clover_type


def derive_header_guard(header_path: str) -> str:
  """Derives a Google-style C++ header guard macro from `header_path`."""
  normalized = re.sub(
      r'^.*?(?:[a-z]+-out/[^/]+/(?:bin|genfiles)/)',
      '',
      header_path.replace('\\', '/'),
  ).lstrip('/')
  guard = re.sub(r'[^A-Za-z0-9]+', '_', normalized).upper().strip('_')
  if not guard:
    raise ValueError(
        f'Cannot derive a valid C++ header guard from path: {header_path!r}'
    )
  return f'{guard}_'


def emit_cpp_header(
    module: ir.Module,
    headers: Sequence[str],
    header_guard: str,
    banner_note: str | None = None,
    dialect_to_namespace: dict[str, str] | None = None,
    default_namespace: str | None = None,
    target_namespace: str | None = None,
    emitter_cls: Any | None = None,
    emit_mutation_hooks: bool = False,
) -> str:
  """Emits a C++ header declaring all verifier functions in `module`."""
  if not header_guard:
    raise ValueError('header_guard must be a non-empty string')
  if not headers:
    raise ValueError(
        'At least one header must be provided via headers / --headers.'
    )
  symbol_map, resolved_map, resolved_default, resolved_target = (
      resolve_namespaces(
          module,
          dialect_to_namespace=dialect_to_namespace,
          default_namespace=default_namespace,
          target_namespace=target_namespace,
      )
  )
  lines = [
      *format_banner_lines(banner_note),
      f'#ifndef {header_guard}',
      f'#define {header_guard}',
      '',
  ]
  all_headers = sorted(
      set(headers)
      | {
          'mlir/Support/LogicalResult.h'
      }
  )
  for header in all_headers:
    lines.append(f'#include "{header}"')
  lines.append('')
  lines.append(f'namespace {resolved_target} {{')
  lines.append('')

  if emitter_cls is None:
    emitter = _HeaderTypeEmitter(
        resolved_map,
        resolved_default,
        symbol_map,
        target_namespace=resolved_target,
    )
  else:
    try:
      emitter = emitter_cls(
          module,
          resolved_map,
          resolved_default,
          symbol_to_namespace=symbol_map,
          target_namespace=resolved_target,
      )
    except TypeError:
      emitter = emitter_cls(
          module,
          resolved_map,
          resolved_default,
          symbol_to_namespace=symbol_map,
      )
      if not hasattr(emitter, 'target_namespace'):
        emitter.target_namespace = resolved_target

  for op in module.body.operations:
    if isinstance(op, func.FuncOp):
      input_func = cast(func.FuncOp, op)
      # Skip imported module helpers and shadowed function definitions; only
      # emit declarations for root verifiers.
      if not symbols.is_verifier_func(input_func):
        continue
      cpp_func_name = symbols.unqualified_cpp_func_name(input_func.name.value)
      params = [
          f'{get_cpp_type_name(emitter, map_type(emitter, arg.type))} '
          f'{"op" if i == 0 else f"arg{i}"}'
          for i, arg in enumerate(input_func.entry_block.arguments)
      ]
      ret_cpp = strip_enclosing_namespaces(
          'mlir::LogicalResult', resolved_target
      )
      lines.append(f'{ret_cpp} {cpp_func_name}({", ".join(params)});')
      if emit_mutation_hooks:
        assert_count = 0

        def _count_asserts(w_op: ir.Operation) -> ir.WalkResult:
          nonlocal assert_count
          if w_op.name == 'clover.assert_':
            assert_count += 1
          return ir.WalkResult.ADVANCE

        input_func.operation.walk(_count_asserts)
        lines.append(
            f'inline constexpr int kCloverAssertCount_{cpp_func_name} ='
            f' {assert_count};'
        )

  lines.append('')
  lines.append(f'}}  // namespace {resolved_target}')
  lines.append('')
  lines.append(f'#endif  // {header_guard}')
  lines.append('')
  return '\n'.join(lines)


def format_banner_lines(banner_note: str | None = None) -> list[str]:
  """Returns the `//` comment banner lines for a generated C++ file."""
  lines = ['// Generated by Clover cpp_emitter; DO NOT EDIT.']
  if banner_note:
    for raw_line in banner_note.strip('\n').splitlines():
      stripped = raw_line.rstrip()
      lines.append(f'// {stripped}' if stripped else '//')
  return lines


def get_cpp_type_name(emitter: Any, ir_t: ir.Type) -> str:
  """Returns the C++ type name corresponding to the given EmitC type.

  Args:
    emitter: The `CppEmitter` instance.
    ir_t: The EmitC (or builtin) IR type to spell.

  Returns:
    The C++ spelling of `ir_t`, e.g. `uint16_t` or `std::string`.

  Raises:
    ValueError: If `ir_t` has no known C++ spelling.
  """
  try:
    clover_t = emitter.get_clover_type(ir_t)
    if isinstance(clover_t, types_mod.BoolType):
      return 'bool'
    elif isinstance(clover_t, types_mod.IntegerType):
      assert (
          clover_t.width is not None
      ), 'Generic IntegerType cannot be lowered to C++'
      prefix = 'uint' if clover_t.is_unsigned else 'int'
      return f'{prefix}{clover_t.width}_t'
    elif isinstance(clover_t, types_mod.FloatType):
      fmt = clover_t.fmt
      assert fmt is not None, 'Generic FloatType cannot be lowered to C++'
      if fmt == fp.FloatFormat.F32:
        return 'float'
      if fmt == fp.FloatFormat.F64:
        return 'double'
      raise ValueError(f'Unsupported float format for C++ emission: {fmt}')
  except ValueError as e:
    if 'Unsupported float format' in str(e):
      raise

  type_str = str(ir_t)
  if type_str.startswith('!emitc.opaque<"'):
    return type_str[len('!emitc.opaque<"') : -2]
  raise ValueError(f'Unsupported type for C++ type name: {type_str}')


def collect_enum_names(module: ir.Module) -> frozenset[str]:
  """Returns all `clover.declare_enum` symbol names declared in `module`."""
  names: set[str] = set()
  for op in module.body.operations:
    raw_op = op.operation if hasattr(op, 'operation') else op
    if (
        isinstance(raw_op, ir.Operation)
        and raw_op.name == 'clover.declare_enum'
        and 'sym_name' in raw_op.attributes
    ):
      names.add(ir.StringAttr(raw_op.attributes['sym_name']).value)
  return frozenset(names)


def collect_struct_parents(module: ir.Module) -> dict[str, str | None]:
  """Maps each `clover.declare_struct` symbol name in `module` to its parent."""
  parents: dict[str, str | None] = {}
  for op in module.body.operations:
    raw_op = op.operation if hasattr(op, 'operation') else op
    if (
        isinstance(raw_op, ir.Operation)
        and raw_op.name == 'clover.declare_struct'
        and 'sym_name' in raw_op.attributes
    ):
      sym_name = ir.StringAttr(raw_op.attributes['sym_name']).value
      parent = (
          ir.StringAttr(raw_op.attributes['parent']).value
          if 'parent' in raw_op.attributes
          else None
      )
      parents[sym_name] = parent
  return parents


def struct_ancestors(
    emitter_or_parents: Any, struct_name: str
) -> tuple[str, ...]:
  """Returns `(struct_name, parent, ...)` from emitter metadata or parent map."""
  if isinstance(emitter_or_parents, Mapping):
    parent_map = emitter_or_parents
    metadata = None
  else:
    parent_map = None
    metadata = getattr(emitter_or_parents, 'struct_metadata', None)
  chain: list[str] = []
  seen: set[str] = set()
  cur: str | None = struct_name
  while cur is not None and cur not in seen:
    seen.add(cur)
    chain.append(cur)
    if parent_map is not None:
      cur = parent_map.get(cur)
    else:
      meta = metadata.get(cur) if isinstance(metadata, Mapping) else None
      cur = getattr(meta, 'parent', None)
  return tuple(chain)


# Built-in MLIR value structs mapped to `(cpp_mlir_type, singular_desc,
# plural_desc)`.
# TODO: Replace this built-in table once Clover supports
# dialect-defined MLIR value types and interfaces directly.
BUILTIN_VALUE_STRUCT_MLIR_TYPES: Mapping[str, tuple[str, str, str]] = {
    'shaped': ('mlir::ShapedType', 'a shaped type', 'shaped types'),
    'tensor': ('mlir::TensorType', 'a tensor', 'tensors'),
}


def lookup_value_struct_mlir_type(
    emitter_or_parents: Any, struct_name: str
) -> tuple[str, str, str] | None:
  """Returns `(cpp_type, singular_desc, plural_desc)` for a value struct."""
  for ancestor in struct_ancestors(emitter_or_parents, struct_name):
    if ancestor in BUILTIN_VALUE_STRUCT_MLIR_TYPES:
      return BUILTIN_VALUE_STRUCT_MLIR_TYPES[ancestor]
  return None


def is_value_struct_name(emitter_or_parents: Any, struct_name: str) -> bool:
  """Returns whether `struct_name` lowers to `mlir::Value` (not an op class)."""
  return (
      lookup_value_struct_mlir_type(emitter_or_parents, struct_name) is not None
  )


def map_ast_type(emitter: Any, ast_t: types_mod.Type) -> ir.Type:
  """Maps a Clover AST type to its corresponding EmitC/C++ type."""
  if isinstance(ast_t, types_mod.StringType):
    return emitter.string_type
  elif isinstance(
      ast_t, (types_mod.AnyType, types_mod.RuntimeType, types_mod.ValueType)
  ):
    val_name = qualify_cpp_name(emitter, 'mlir::Value')
    return ir.Type.parse(f'!emitc.opaque<"{val_name}">')
  elif isinstance(ast_t, types_mod.AttributeType):
    cpp_type = ast_t.storage_type.lstrip(':')
    if '::' not in cpp_type:
      cpp_type = f'mlir::{cpp_type}'
    cpp_type = qualify_cpp_name(emitter, cpp_type)
    return ir.Type.parse(f'!emitc.opaque<"{cpp_type}">')
  elif isinstance(ast_t, (types_mod.CloverType, types_mod.TypeMetaType)):
    type_name = qualify_cpp_name(emitter, 'mlir::Type')
    return ir.Type.parse(f'!emitc.opaque<"{type_name}">')
  elif isinstance(ast_t, types_mod.NoneType):
    return ir.Type.parse('!emitc.opaque<"void">')
  elif isinstance(ast_t, types_mod.BoolType):
    return ir.IntegerType.get_signless(1)
  elif isinstance(ast_t, types_mod.IntegerType):
    width = (
        ast_t.width if ast_t.width is not None else types_mod.DEFAULT_INT_WIDTH
    )
    if ast_t.is_unsigned:
      return ir.IntegerType.get_unsigned(width)
    return ir.IntegerType.get_signed(width)
  elif isinstance(ast_t, types_mod.FloatType):
    if ast_t.fmt in (None, fp.FloatFormat.F32):
      return ir.F32Type.get()
    if ast_t.fmt == fp.FloatFormat.F64:
      return ir.F64Type.get()
    raise ValueError(f'Unsupported float format for C++ emission: {ast_t.fmt}')
  elif isinstance(ast_t, types_mod.OptionalType):
    mapped_inner = map_ast_type(emitter, ast_t.inner_type)
    cpp_name = get_cpp_type_name(emitter, mapped_inner)
    return ir.Type.parse(f'!emitc.opaque<"std::optional<{cpp_name}>">')
  elif isinstance(ast_t, types_mod.ListType):
    mapped_inner = map_ast_type(emitter, ast_t.element_type)
    cpp_name = get_cpp_type_name(emitter, mapped_inner)
    return ir.Type.parse(f'!emitc.opaque<"std::vector<{cpp_name}>">')
  elif isinstance(ast_t, types_mod.TypeRef):
    name = ast_t.name_val
    if is_value_struct_name(emitter, name):
      val_name = qualify_cpp_name(emitter, 'mlir::Value')
      return ir.Type.parse(f'!emitc.opaque<"{val_name}">')
    cpp_name = qualify_symbol(emitter, name)
    return ir.Type.parse(f'!emitc.opaque<"{cpp_name}">')
  else:
    raise ValueError(f'Unsupported AST type: {ast_t}')


def map_type(emitter: Any, clover_type: ir.Type) -> ir.Type:
  """Maps a Clover dialect type to its corresponding EmitC/C++ type."""
  try:
    t = emitter.get_clover_type(clover_type)
  except ValueError:
    type_str = str(clover_type)
    if type_str.startswith('!emitc.'):
      return clover_type
    return ir.Type.parse(f'!emitc.opaque<"{type_str}">')
  return map_ast_type(emitter, t)


def qualify_cpp_name(emitter: Any, cpp_name: str) -> str:
  """Qualifies or strips C++ type/function name relative to target namespace."""
  target_ns = getattr(emitter, 'target_namespace', '')
  return strip_enclosing_namespaces(cpp_name, target_ns)


def qualify_symbol(
    emitter_or_sym: Any,
    sym_name: str | None = None,
    *,
    symbol_to_namespace: Mapping[str, str] | None = None,
    dialect_to_namespace: Mapping[str, str] | None = None,
    default_namespace: str = '',
    target_namespace: str = '',
) -> str:
  """Returns the namespace-qualified C++ name for `sym_name`.

  Resolves the namespace in order:
  1. The exact per-symbol map (`symbol_to_namespace`).
  2. The dialect prefix map (`dialect_to_namespace`), for dotted names with no
     declaration.
  3. `default_namespace`, for undotted names with no declaration.

  The unqualified symbol spelling is preserved verbatim (without CamelCase
  conversion), matching the declared TableGen C++ class/enum name directly.
  Redundant prefixes corresponding to `target_namespace` or its enclosing
  namespaces are stripped.

  Args:
    emitter_or_sym: Either a `CppEmitter` instance or the symbol name string.
    sym_name: The symbol name when `emitter_or_sym` is an emitter.
    symbol_to_namespace: Optional mapping from symbol to C++ namespace.
    dialect_to_namespace: Optional mapping from dialect prefix to C++ namespace.
    default_namespace: Default C++ namespace.
    target_namespace: Target enclosing C++ namespace.

  Returns:
    The qualified C++ name relative to `target_namespace` (e.g.,
    `'mlir::TFL::OneHotOp'`, or `'OneHotOp'` if `target_namespace` is
    `'mlir::TFL'`).

  Raises:
    ValueError: If `sym_name` has a dialect prefix that is neither declared in
      `symbol_to_namespace` nor present in `dialect_to_namespace`.
  """
  if sym_name is None:
    sym = str(emitter_or_sym)
    sym_map = symbol_to_namespace or {}
    dialect_map = dialect_to_namespace or {}
    default_ns = default_namespace
    target_ns = target_namespace
  else:
    sym = sym_name
    sym_map = getattr(emitter_or_sym, 'symbol_to_namespace', {})
    dialect_map = getattr(emitter_or_sym, 'dialect_to_namespace', {})
    default_ns = getattr(emitter_or_sym, 'default_namespace', '')
    target_ns = getattr(emitter_or_sym, 'target_namespace', target_namespace)

  if sym in sym_map:
    ns = sym_map[sym]
    unqualified = sym.split('.', 1)[1] if '.' in sym else sym
    result = f'{ns}::{unqualified.replace(".", "::")}'
  elif '.' in sym:
    prefix, rest = sym.split('.', 1)
    if prefix not in dialect_map:
      known = ', '.join(sorted(dialect_map)) or '<none>'
      raise ValueError(
          f'Unknown dialect prefix {prefix!r}; known prefixes: {known}.'
      )
    dialect_ns = dialect_map[prefix]
    result = f'{dialect_ns}::{rest.replace(".", "::")}'
  else:
    result = f'{default_ns}::{sym}'
  return strip_enclosing_namespaces(result, target_ns)


def strip_enclosing_namespaces(cpp_name: str, target_namespace: str) -> str:
  """Strips `target_namespace` and its enclosing namespaces from `cpp_name`."""
  target_ns = utils.normalize_cpp_namespace(target_namespace)
  if not target_ns:
    return cpp_name
  parts = target_ns.split('::')
  prefixes = ['::'.join(parts[:i]) + '::' for i in range(len(parts), 0, -1)]
  pattern = (
      r'(?<![\w:])(?:::)?(?:' + '|'.join(re.escape(p) for p in prefixes) + r')'
  )
  return re.sub(pattern, '', cpp_name)


def resolve_namespaces(
    module: ir.Module,
    dialect_to_namespace: dict[str, str] | None = None,
    default_namespace: str | None = None,
    target_namespace: str | None = None,
) -> tuple[dict[str, str], dict[str, str], str, str]:
  """Resolves symbol map, prefix map, default namespace, and target namespace.

  Inspects `clover.declare_enum` / `clover.declare_struct` ops for per-symbol
  `cpp_namespace` attributes to populate the per-symbol namespace map and the
  unambiguous prefix-to-namespace fallback map. Any caller-provided
  `dialect_to_namespace` entry overrides both the prefix fallback map and the
  per-symbol namespace of every declared symbol with that prefix. The
  module-level `clover.cpp_namespace` attribute only supplies the
  default/target C++ namespace when `default_namespace` is omitted, taking
  precedence over per-record namespaces.

  Args:
    module: The Clover IR module being emitted.
    dialect_to_namespace: Optional explicit mapping from dialect prefix to C++
      namespace (overrides per-symbol namespaces for matching prefixes).
    default_namespace: Optional default C++ namespace override.
    target_namespace: Optional target C++ namespace override.

  Returns:
    A `(symbol_to_namespace, resolved_dialect_to_namespace,
    resolved_default_namespace, resolved_target_namespace)` tuple.

  Raises:
    ValueError: If no C++ namespace can be determined or multiple conflicting
      record namespaces are present without a module attribute or explicit
      `--default_namespace`.
  """
  module_ns = ''
  if 'clover.cpp_namespace' in module.operation.attributes:
    module_ns = utils.normalize_cpp_namespace(
        ir.StringAttr(module.operation.attributes['clover.cpp_namespace']).value
    )

  symbol_to_namespace: dict[str, str] = {}
  prefix_namespaces: dict[str, set[str]] = {}
  record_namespaces: set[str] = set()

  for op in module.body.operations:
    raw_op = op.operation if hasattr(op, 'operation') else op
    if (
        isinstance(raw_op, ir.Operation)
        and raw_op.name in ('clover.declare_enum', 'clover.declare_struct')
        and 'cpp_namespace' in raw_op.attributes
    ):
      sym_name = ir.StringAttr(raw_op.attributes['sym_name']).value
      cpp_ns = utils.normalize_cpp_namespace(
          ir.StringAttr(raw_op.attributes['cpp_namespace']).value
      )
      if cpp_ns:
        symbol_to_namespace[sym_name] = cpp_ns
        record_namespaces.add(cpp_ns)
        if '.' in sym_name:
          prefix = sym_name.split('.', 1)[0]
          prefix_namespaces.setdefault(prefix, set()).add(cpp_ns)

  resolved_map: dict[str, str] = {
      prefix: next(iter(namespaces))
      for prefix, namespaces in prefix_namespaces.items()
      if len(namespaces) == 1
  }
  if dialect_to_namespace:
    for k, v in dialect_to_namespace.items():
      norm_v = utils.normalize_cpp_namespace(v)
      resolved_map[k] = norm_v
      for sym_name in list(symbol_to_namespace):
        if sym_name.startswith(f'{k}.'):
          symbol_to_namespace[sym_name] = norm_v

  resolved_default = (
      utils.normalize_cpp_namespace(default_namespace) or module_ns
  )
  if not resolved_default:
    if len(record_namespaces) == 1:
      resolved_default = next(iter(record_namespaces))
    elif len(record_namespaces) > 1:
      names = ', '.join(sorted(record_namespaces))
      raise ValueError(
          f'Multiple C++ namespaces detected in module ({names}); pass'
          ' --default_namespace explicitly.'
      )
    else:
      unique_resolved = set(resolved_map.values())
      if len(unique_resolved) == 1:
        resolved_default = next(iter(unique_resolved))
      else:
        raise ValueError(
            'No C++ namespace detected in module (no clover.cpp_namespace'
            ' module attribute or cpp_namespace on clover.declare_struct /'
            ' clover.declare_enum); pass --default_namespace explicitly.'
        )

  resolved_target = (
      utils.normalize_cpp_namespace(target_namespace) or resolved_default
  )
  return symbol_to_namespace, resolved_map, resolved_default, resolved_target
