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

"""Parser and validator for Clover divergence markers.

Parses `# clover: <kind>(<DOC> #<N>[, <extra>])` directives attached as
`clover_divergence` attributes on `clover.assert_` operations and validates them
against documented findings in `FINDINGS_*.md`.
"""

import collections
from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import os
import re
from typing import Any

from clover import clover_dialect
from clover import symbols
from clover.cpp_emitter import namespaces
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
from mlir.dialects import func

_DIVERGENCE_PATTERN = re.compile(
    r'^\s*([a-z-]+)\s*\(\s*([A-Za-z0-9_-]+)\s*#\s*(\d+)(?:\s*,\s*([^)]*))?\s*\)\s*$'
)

_ASSERT_COUNT_PATTERN = re.compile(
    r'inline\s+constexpr\s+int\s+kCloverAssertCount_(\w+)\s*=\s*(\d+);'
)
_SKIP_ASSERT_PATTERN = re.compile(
    r'(?:(?:::)?clover::testing::ShouldSkipAssert|clover_should_skip_assert)'
    r'\(\s*"([^"]+)"\s*,\s*(\d+)\s*\)'
)
_VERIFIER_FUNC_PATTERN = re.compile(
    r'(?:(?:::)?mlir::)?LogicalResult\s+(verify_\w+)\s*\('
)

SUPPORTED_KINDS = frozenset({
    'kernel-derived',
    'runtime-constraint',
    'sampler-unviolable',
    'stricter-than-upstream',
    'truncated-diagnostic',
    'upstream-crash',
    'upstream-quirk',
})


@dataclasses.dataclass(frozen=True)
class DivergenceSpec:
  """Parsed specification of a Clover verifier divergence from upstream."""

  doc_name: str
  extra: str
  kind: str
  raw_str: str
  section_number: int


def parse_divergence(raw_str: str) -> DivergenceSpec:
  """Parses a raw divergence string into a `DivergenceSpec`.

  Args:
    raw_str: The raw string, e.g. `'kernel-derived(FINDINGS_TFL #21)'`.

  Returns:
    The parsed `DivergenceSpec`.

  Raises:
    ValueError: If the string does not match the divergence syntax or uses an
      unsupported kind.
  """
  m = _DIVERGENCE_PATTERN.match(raw_str.strip())
  if not m:
    raise ValueError(
        f'Invalid clover_divergence syntax: {raw_str!r}. Expected'
        ' <kind>(<DOC> #<N>[, <extra>]); the section separator must be `#`.'
    )
  kind, doc_name, sec_str, extra = m.groups()
  if kind not in SUPPORTED_KINDS:
    supported = ', '.join(sorted(SUPPORTED_KINDS))
    raise ValueError(
        f'Unsupported divergence kind: {kind!r} in {raw_str!r}. Supported'
        f' kinds are: {supported}.'
    )
  sec_num = int(sec_str)
  if sec_num <= 0:
    raise ValueError(
        f'Section number must be positive, got {sec_num} in {raw_str!r}.'
    )
  return DivergenceSpec(
      doc_name=doc_name,
      extra=extra.strip() if extra else '',
      kind=kind,
      raw_str=raw_str,
      section_number=sec_num,
  )


def validate_divergence_against_doc(
    divergence: DivergenceSpec, findings_doc_path: str, doc_text: str
) -> None:
  """Validates that `divergence` references an existing section in `doc_text`.

  Args:
    divergence: The parsed `DivergenceSpec`.
    findings_doc_path: Path to the findings Markdown document.
    doc_text: Full content of the findings document.

  Raises:
    ValueError: If the document name does not match `findings_doc_path` or the
      referenced section heading is missing from `doc_text`.
  """
  doc_basename = os.path.basename(findings_doc_path)
  expected_basename = f'{divergence.doc_name}.md'
  if doc_basename != expected_basename and doc_basename != divergence.doc_name:
    raise ValueError(
        f'Divergence references document {divergence.doc_name!r}, but findings'
        f' document is {findings_doc_path!r} (expected {expected_basename!r}).'
    )

  # Check for heading '### N.' or '## N.' or '# N.'
  pattern = rf'^\s*(?:#{{1,4}})\s+{re.escape(str(divergence.section_number))}\.'
  if not re.search(pattern, doc_text, re.MULTILINE):
    raise ValueError(
        f'Section #{divergence.section_number} not found in'
        f' {findings_doc_path!r} for divergence: {divergence.raw_str!r}.'
    )


def extract_cpp_assert_indices(cpp_text: str) -> dict[str, set[int]]:
  """Extracts per-op assertion index sets from C++ header or source text."""
  indices: dict[str, set[int]] = collections.defaultdict(set)

  # 1. First scan for all verifier function definitions, so that ops with no
  # asserts are registered.
  for m in _VERIFIER_FUNC_PATTERN.finditer(cpp_text):
    func_name = m.group(1)
    indices[func_name] = set()
    if func_name.startswith('verify_'):
      base_name = func_name[len('verify_') :]
      indices[base_name] = set()
      indices[base_name.replace('_', '.', 1)] = set()

  # 2. Parse header constants: kCloverAssertCount_<name> = N;
  for m in _ASSERT_COUNT_PATTERN.finditer(cpp_text):
    func_name, count_str = m.groups()
    count_val = int(count_str)
    s = set(range(count_val))
    indices[func_name] = s
    if func_name.startswith('verify_'):
      base_name = func_name[len('verify_') :]
      indices[base_name] = s
      indices[base_name.replace('_', '.', 1)] = s

  # 3. Parse hook calls: ::clover::testing::ShouldSkipAssert("<op>", <idx>)
  for m in _SKIP_ASSERT_PATTERN.finditer(cpp_text):
    op_name, idx_str = m.groups()
    idx = int(idx_str)
    indices[op_name].add(idx)
    indices[op_name.replace('.', '_')].add(idx)
    indices[f'verify_{op_name.replace(".", "_")}'].add(idx)

  return indices


def extract_cpp_assert_counts(cpp_text: str) -> dict[str, int]:
  """Extracts per-op assertion counts from C++ header or source text."""
  return {k: len(v) for k, v in extract_cpp_assert_indices(cpp_text).items()}


def unmatched_op_names(all_ops: Sequence[str], requested: str) -> list[str]:
  """Returns the names in `requested` (comma-separated) matching no op.

  A name matches an op if it equals the full name (`tfl.PadOp`) or the name
  without its dialect prefix (`PadOp`). `'*'` and `''` match everything.

  Args:
    all_ops: Candidate op names.
    requested: Comma-separated op names, or `'*'`.

  Returns:
    The unmatched names, sorted.
  """
  if not requested or requested == '*':
    return []
  full_names = set(all_ops)
  short_names = {op.split('.', 1)[-1] for op in all_ops}
  return sorted(
      t
      for t in {x.strip() for x in requested.split(',') if x.strip()}
      if t not in full_names and t not in short_names
  )


def filter_op_names(
    all_ops: Sequence[str], requested: str, *, strict: bool = True
) -> list[str]:
  """Filters `all_ops` using `requested` (comma-separated or '*').

  Args:
    all_ops: Candidate op names.
    requested: Comma-separated op names (full or without dialect prefix), or
      `'*'` for all ops.
    strict: If true, raise when a requested name matches no op in `all_ops`.

  Returns:
    The selected ops, in `all_ops` order.

  Raises:
    ValueError: If `strict` and a requested name matches no op.
  """
  if strict:
    unmatched = unmatched_op_names(all_ops, requested)
    if unmatched:
      raise ValueError(
          f'Requested ops {unmatched} match no op; available ops:'
          f' {sorted(all_ops)}'
      )
  if not requested or requested == '*':
    return list(all_ops)
  targets = {x.strip() for x in requested.split(',') if x.strip()}
  selected: list[str] = []
  for op in all_ops:
    short_name = op.split('.', 1)[-1]
    if op in targets or short_name in targets:
      selected.append(op)
  return selected


def find_all_op_names(module: ir.Module) -> list[str]:
  """Discovers all verified operation struct names declared in `module`."""
  verified_base_ops: set[str] = set()
  verifier_funcs: set[str] = set()
  for op in module.body.operations:
    if isinstance(op, func.FuncOp):
      if symbols.is_module_or_shadowed_func(op):
        continue
      if 'clover_base_op' in op.attributes:
        verified_base_ops.add(
            ir.StringAttr(op.attributes['clover_base_op']).value
        )
      verifier_funcs.add(op.name.value)

  struct_parents = namespaces.collect_struct_parents(module)
  op_names: list[str] = []
  for sym_name in struct_parents:
    if namespaces.is_value_struct_name(struct_parents, sym_name):
      continue
    expected_func = f"verify_{sym_name.replace('.', '_')}"
    if (
        sym_name in verified_base_ops
        or expected_func in verifier_funcs
        or f'verify_{sym_name}' in verifier_funcs
    ):
      op_names.append(sym_name)
  return op_names


def _collect_nested_helper_funcs(
    op_view: Any,
    prefix: tuple[str, ...],
    helper_funcs: dict[str, func.FuncOp],
    func_prefixes: dict[ir.Operation, tuple[str, ...]],
) -> None:
  """Collects nested `func.func` ops and their enclosing symbol-table prefixes."""
  if isinstance(op_view, func.FuncOp):
    qual_name = '::'.join((*prefix, op_view.name.value))
    helper_funcs.setdefault(qual_name, op_view)
    func_prefixes[op_view.operation] = prefix
    return
  raw = op_view.operation
  sym_prefix = prefix
  if 'sym_name' in raw.attributes:
    sym_name_attr = raw.attributes['sym_name']
    if isinstance(sym_name_attr, ir.StringAttr):
      sym_prefix = (*prefix, sym_name_attr.value)
  for region in raw.regions:
    for block in region.blocks:
      for child in block.operations:
        _collect_nested_helper_funcs(
            child, sym_prefix, helper_funcs, func_prefixes
        )


def _find_root_verifier_func(module: ir.Module, op_name: str) -> tuple[
    func.FuncOp | None,
    dict[str, func.FuncOp],
    dict[ir.Operation, tuple[str, ...]],
]:
  """Returns `(root_verifier, helper_funcs_by_name, func_prefixes)`."""
  root_func: func.FuncOp | None = None
  fallback_func: func.FuncOp | None = None
  expected_names = {
      f"verify_{op_name.replace('.', '_')}",
      f'verify_{op_name}',
  }
  helper_funcs: dict[str, func.FuncOp] = {}
  func_prefixes: dict[ir.Operation, tuple[str, ...]] = {}
  for op in module.body.operations:
    if not isinstance(op, func.FuncOp):
      _collect_nested_helper_funcs(op, (), helper_funcs, func_prefixes)
      continue
    func_prefixes[op.operation] = ()
    func_name = op.name.value
    if symbols.is_module_or_shadowed_func(op):
      helper_funcs[func_name] = op
      continue
    if 'clover_base_op' in op.attributes:
      if ir.StringAttr(op.attributes['clover_base_op']).value == op_name:
        root_func = op
        helper_funcs[func_name] = op
      continue
    helper_funcs[func_name] = op
    if func_name in expected_names and fallback_func is None:
      fallback_func = op
  return (root_func or fallback_func), helper_funcs, func_prefixes


def _extract_attr_symbol_refs(attr: ir.Attribute) -> Iterator[tuple[str, ...]]:
  """Yields `(root, *nested)` symbol tuples referenced inside `attr`."""
  if isinstance(attr, ir.FlatSymbolRefAttr):
    yield (attr.value,)
    return
  if isinstance(attr, ir.SymbolRefAttr):
    sym_parts = tuple(attr.value)
    if sym_parts:
      yield sym_parts
    return
  if isinstance(attr, ir.ArrayAttr):
    for idx in range(len(attr)):
      yield from _extract_attr_symbol_refs(attr[idx])
    return
  if isinstance(attr, ir.DictAttr):
    for idx in range(len(attr)):
      yield from _extract_attr_symbol_refs(attr[idx].attr)


def _resolve_helper_func(
    symbol_parts: tuple[str, ...],
    current_prefix: tuple[str, ...],
    helper_funcs: Mapping[str, func.FuncOp],
) -> func.FuncOp | None:
  """Resolves `symbol_parts` from nearest enclosing `current_prefix` outward."""
  if not symbol_parts:
    return None
  for k in range(len(current_prefix), -1, -1):
    cand = '::'.join((*current_prefix[:k], *symbol_parts))
    helper_op = helper_funcs.get(cand)
    if helper_op is not None:
      return helper_op
  if len(symbol_parts) > 1:
    helper_op = helper_funcs.get('.'.join(symbol_parts))
    if helper_op is not None:
      return helper_op
  return None


def iter_op_divergences(
    module: ir.Module, op_name: str
) -> Iterator[tuple[str, str]]:
  """Yields `(clover_divergence, loc_str)` for asserts reachable from `op_name`.

  Walks the MLIR verifier and transitively referenced helper `func.func`
  operations directly without constructing a Z3 solver, preserving Z3's global
  AST state. Follows symbol references across any call or symbol-bearing op
  form (including `clover.call`, `func.call`, custom dialect calls, nested
  `SymbolRefAttr`, and `func.constant` + `func.call_indirect`) using nearest-
  enclosing MLIR lexical symbol-table scoping.

  Args:
    module: The Clover IR module.
    op_name: Operation struct name to inspect.

  Yields:
    `(raw_divergence_str, location_str)` pairs in first-seen pre-order.
  """
  root_func, helper_funcs, func_prefixes = _find_root_verifier_func(
      module, op_name
  )
  if root_func is None:
    return
  seen_asserts: set[ir.Operation] = set()
  active_funcs: set[ir.Operation] = set()

  def _walk_region(
      region: ir.Region, current_prefix: tuple[str, ...]
  ) -> Iterator[tuple[str, str]]:
    for block in region.blocks:
      for child in block.operations:
        raw: ir.Operation = child.operation
        if raw.name == 'clover.assert_' and raw not in seen_asserts:
          seen_asserts.add(raw)
          if 'clover_divergence' in raw.attributes:
            yield (
                ir.StringAttr(raw.attributes['clover_divergence']).value,
                str(raw.location),
            )
        if not isinstance(child, func.FuncOp):
          sub_prefix = current_prefix
          if 'sym_name' in raw.attributes:
            sym_attr = raw.attributes['sym_name']
            if isinstance(sym_attr, ir.StringAttr):
              sub_prefix = (*current_prefix, sym_attr.value)
          for sub_region in raw.regions:
            yield from _walk_region(sub_region, sub_prefix)
        for idx in range(len(raw.attributes)):
          attr = raw.attributes[idx].attr
          for symbol_parts in _extract_attr_symbol_refs(attr):
            callee_op = _resolve_helper_func(
                symbol_parts, current_prefix, helper_funcs
            )
            if callee_op is None:
              continue
            callee_raw = callee_op.operation
            if callee_raw not in active_funcs:
              active_funcs.add(callee_raw)
              callee_prefix = func_prefixes.get(callee_raw, ())
              for callee_region in callee_raw.regions:
                yield from _walk_region(callee_region, callee_prefix)
              active_funcs.remove(callee_raw)

  root_raw = root_func.operation
  root_prefix = func_prefixes.get(root_raw, ())
  active_funcs.add(root_raw)
  for region in root_raw.regions:
    yield from _walk_region(region, root_prefix)


def validate_module_divergences(
    module: ir.Module,
    ops: Sequence[str],
    *,
    findings_doc_path: str | None,
    doc_text: str | None,
) -> None:
  """Validates `clover_divergence` markers across `ops` against `doc_text`."""
  for op_name in ops:
    for raw_div, loc_str in iter_op_divergences(module, op_name):
      if doc_text is None or findings_doc_path is None:
        raise ValueError(
            f'Operation {op_name} has divergence {raw_div!r} at {loc_str}, but'
            ' --findings_doc was not provided.'
        )
      spec = parse_divergence(raw_div)
      validate_divergence_against_doc(spec, findings_doc_path, doc_text)


def verify_cpp_z3_site_alignment(
    clover_module_or_path: Any,
    cpp_source_or_path: str,
    ops: Sequence[str] | None = None,
) -> None:
  """Verifies that assertion site indices match between C++ verifier and Z3 generator.

  Args:
    clover_module_or_path: An `ir.Module` or filesystem path to `.clover.mlir`.
    cpp_source_or_path: C++ source text or path to a C++ `.h` / `.cc` file.
    ops: Optional sequence of operation struct names to check. If None, checks
      all ops in the module.

  Raises:
    ValueError: If C++ and Z3 site counts/indices disagree, or if C++ sites
      cannot be found for an operation.
  """
  if os.path.isfile(cpp_source_or_path):
    with open(cpp_source_or_path, 'r', encoding='utf-8') as f:
      cpp_text = f.read()
  else:
    cpp_text = cpp_source_or_path

  indices_map = extract_cpp_assert_indices(cpp_text)

  if isinstance(clover_module_or_path, str):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      with open(clover_module_or_path, 'r', encoding='utf-8') as f:
        mod = ir.Module.parse(f.read(), ctx)
      verify_cpp_z3_site_alignment(mod, cpp_text, ops=ops)
      return

  module = clover_module_or_path
  if ops is None:
    ops = find_all_op_names(module)

  for op_name in ops:
    gen = z3_emitter_lib.Z3InputGenerator(
        module, op_name, default_bound=16, track_assertions=True
    )
    z3_count = len(gen.assertion_sites)
    expected_indices = set(range(z3_count))

    possible_keys = (
        op_name,
        op_name.split('.', 1)[-1],
        op_name.replace('.', '_'),
        f"verify_{op_name.replace('.', '_')}",
        f'verify_{op_name}',
    )
    actual_indices = None
    for k in possible_keys:
      if k in indices_map:
        actual_indices = indices_map[k]
        break

    if actual_indices is None:
      raise ValueError(
          f'Could not find C++ assertion indices for {op_name} in provided C++'
          f' source. Looked for keys: {possible_keys}'
      )

    if actual_indices != expected_indices:
      missing = sorted(expected_indices - actual_indices)
      extra = sorted(actual_indices - expected_indices)
      raise ValueError(
          f'C++ verifier and Z3 assertion site mismatch for {op_name}: expected'
          f' indices {sorted(expected_indices)} (count {z3_count}), got actual'
          f' indices {sorted(actual_indices)} (count {len(actual_indices)}).'
          f' Missing: {missing}, Extra: {extra}'
      )
