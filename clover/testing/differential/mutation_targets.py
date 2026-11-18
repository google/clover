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

"""Target/binary resolution and subprocess execution for `mutation_runner`."""

from collections.abc import Mapping, Sequence
import dataclasses
import fnmatch
import os
import pathlib
import subprocess
import sys


def resolve_file(path: str) -> str:
  """Resolves a file path across relative paths, runfiles, and workspace dirs."""
  if os.path.isfile(path):
    return os.path.abspath(path)

  manifest_candidates = []
  env_manifest = os.environ.get('RUNFILES_MANIFEST_FILE')
  if env_manifest:
    manifest_candidates.append(env_manifest)
  if sys.argv and sys.argv[0]:
    manifest_candidates.append(sys.argv[0] + '.runfiles_manifest')

  norm_rel = path.lstrip('/')
  for manifest_path in manifest_candidates:
    if os.path.isfile(manifest_path):
      with open(manifest_path, 'r', encoding='utf-8') as f:
        for line in f:
          parts = line.rstrip('\r\n').split(' ', 1)
          if len(parts) != 2:
            continue
          logical, physical = parts
          if (
              logical == norm_rel or logical.endswith('/' + norm_rel)
          ) and os.path.isfile(physical):
            return os.path.abspath(physical)

  runfile_bases = []
  for env_key in ('RUNFILES_DIR', 'TEST_SRCDIR', 'PYTHON_RUNFILES'):
    v = os.environ.get(env_key)
    if v:
      runfile_bases.append(v)
  if sys.argv and sys.argv[0]:
    runfile_bases.append(sys.argv[0] + '.runfiles')
    runfile_bases.append(
        os.path.join(os.path.dirname(sys.argv[0]), 'mutation_runner.runfiles')
    )

  test_ws = os.environ.get('TEST_WORKSPACE', '')
  for base in runfile_bases:
    if os.path.isdir(base):
      direct = os.path.join(base, path)
      if os.path.isfile(direct):
        return os.path.abspath(direct)
      if test_ws:
        ws_cand = os.path.join(base, test_ws, path)
        if os.path.isfile(ws_cand):
          return os.path.abspath(ws_cand)
      for entry in sorted(os.scandir(base), key=lambda e: e.name):
        if entry.is_dir():
          cand = os.path.join(entry.path, path)
          if os.path.isfile(cand):
            return os.path.abspath(cand)

  for env_key in ('BUILD_WORKSPACE_DIRECTORY', 'BUILD_WORKING_DIRECTORY'):
    ws_base = os.environ.get(env_key)
    if ws_base:
      cand = os.path.join(ws_base, path)
      if os.path.isfile(cand):
        return os.path.abspath(cand)
  return path


def resolve_clover_data_file(rel_path: str) -> str:
  """Resolves a Clover package-relative data file path under Bazel."""
  here_root = pathlib.Path(os.path.abspath(__file__)).parents[2]
  path = here_root / rel_path
  if path.exists():
    return str(path)
  srcdir = os.environ.get('TEST_SRCDIR', '')
  if srcdir and os.path.isdir(srcdir):
    suffix = os.path.sep.join(here_root.parts[-3:])
    roots = [pathlib.Path(srcdir)] + [
        pathlib.Path(entry.path)
        for entry in os.scandir(srcdir)
        if entry.is_dir()
    ]
    for root in roots:
      for rel_root in (root / 'clover', root / suffix, root):
        cand = rel_root / rel_path
        if cand.exists():
          return str(cand)
  return str(path)


def run_binary_checked(
    binary: str,
    args: Sequence[str] = (),
    env_vars: Mapping[str, str] | None = None,
    timeout_secs: int = 60,
) -> int:
  """Runs a test binary with strict execution and error validation.

  Args:
    binary: Path to the binary (resolved with `resolve_file`).
    args: Command-line arguments.
    env_vars: Extra environment variables.
    timeout_secs: Timeout in seconds.

  Returns:
    Process returncode (0 for pass, 1 for GUnit assertion failure).

  Raises:
    FileNotFoundError: if `binary` cannot be resolved to an existing file.
    RuntimeError: on timeout, signal crashes (< 0), or usage/flag errors (> 1).
  """
  resolved_bin = resolve_file(binary)
  if not os.path.isfile(resolved_bin):
    raise FileNotFoundError(
        f'Mutable test binary not found: {binary!r} (resolved:'
        f' {resolved_bin!r}). Ensure the target is staged in `data` of'
        ' `clover_mutation_runner` or passed as an existing path.'
    )
  cmd = [resolved_bin, *args]
  env = dict(os.environ)
  if env_vars:
    env.update(env_vars)
  try:
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_secs,
        check=False,
    )
  except subprocess.TimeoutExpired as e:
    raise RuntimeError(
        f'Binary {binary} timed out after {timeout_secs}s with env {env_vars}!'
    ) from e

  if proc.returncode < 0:
    raise RuntimeError(
        f'Binary {binary} crashed with signal {-proc.returncode} with env'
        f' {env_vars}!\nStderr:\n{proc.stderr}'
    )
  if proc.returncode > 1:
    raise RuntimeError(
        f'Binary {binary} exited with code {proc.returncode} (usage/runtime'
        ' error) with env'
        f' {env_vars}!\nStderr:\n{proc.stderr}\nStdout:\n{proc.stdout}'
    )
  return proc.returncode


@dataclasses.dataclass(frozen=True)
class OpBinaryRule:
  """Rule mapping an exact op name or fnmatch glob pattern to a binary path."""

  op_or_glob: str
  binary_path: str


@dataclasses.dataclass(frozen=True)
class OpTestBinaries:
  """Resolved generic and hand-written mutable test binary paths for an op."""

  generic_binary: str
  handwritten_binaries: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class OpControlTarget:
  """Test binaries and base corpus file verified in the unmutated control pass."""

  binaries: OpTestBinaries
  corpus_file: str


@dataclasses.dataclass(frozen=True)
class _GenericControlKey:
  """Deduplication key for unmutated generic test binary control runs."""

  binary_path: str
  corpus_file: str


def check_control_pass(
    control_targets: Mapping[str, OpControlTarget],
) -> None:
  """Requires every test binary to pass on unmutated control before running mutations."""
  checked_generic: set[_GenericControlKey] = set()
  checked_hw: set[str] = set()
  for target in control_targets.values():
    generic_key = _GenericControlKey(
        binary_path=target.binaries.generic_binary,
        corpus_file=target.corpus_file,
    )
    if generic_key not in checked_generic:
      checked_generic.add(generic_key)
      ret = run_binary_checked(
          generic_key.binary_path,
          [f'--corpus_file={generic_key.corpus_file}'],
          env_vars={'CLOVER_SKIP_ASSERT': ''},
      )
      if ret != 0:
        raise RuntimeError(
            f'Control pass failed for generic binary {generic_key.binary_path}'
            f' on {generic_key.corpus_file} (exit code {ret})!'
        )

    for hw_binary in target.binaries.handwritten_binaries:
      if hw_binary not in checked_hw:
        checked_hw.add(hw_binary)
        ret = run_binary_checked(
            hw_binary, [], env_vars={'CLOVER_SKIP_ASSERT': ''}
        )
        if ret != 0:
          raise RuntimeError(
              'Control pass failed for handwritten test binary'
              f' {hw_binary} (exit code {ret})!'
          )


def parse_mapping_spec(
    spec: str, *, flag_name: str = 'mapping'
) -> tuple[str, str]:
  """Parses a `<lhs>=<rhs>` flag entry and validates non-empty sides."""
  if '=' not in spec:
    raise ValueError(
        f'Invalid --{flag_name} value {spec!r}: expected "<lhs>=<rhs>"'
    )
  lhs, rhs = spec.split('=', 1)
  lhs = lhs.strip()
  rhs = rhs.strip()
  if not lhs or not rhs:
    raise ValueError(
        f'Invalid --{flag_name} value {spec!r}: both sides of "=" must be'
        ' non-empty'
    )
  return lhs, rhs


def parse_ir_to_cpp_specs(specs: Sequence[str]) -> dict[str, str]:
  """Parses repeatable `--ir_to_cpp=<ir_path>=<cpp_path>` entries."""
  ir_to_cpp: dict[str, str] = {}
  by_norm_ir: dict[str, tuple[str, str]] = {}
  for spec in specs:
    ir_path, cpp_path = parse_mapping_spec(spec, flag_name='ir_to_cpp')
    norm_ir = os.path.normpath(ir_path)
    norm_cpp = os.path.normpath(cpp_path)
    if norm_ir in by_norm_ir:
      prev_ir, prev_cpp = by_norm_ir[norm_ir]
      if os.path.normpath(prev_cpp) != norm_cpp:
        raise ValueError(
            f'Conflicting --ir_to_cpp mapping for {ir_path!r} (conflicts with'
            f' {prev_ir!r}={prev_cpp!r} vs {cpp_path!r})'
        )
      continue
    by_norm_ir[norm_ir] = (ir_path, cpp_path)
    ir_to_cpp[ir_path] = cpp_path
  return ir_to_cpp


def parse_op_binary_specs(
    specs: Sequence[str], *, flag_name: str = 'op_binary'
) -> tuple[OpBinaryRule, ...]:
  """Parses repeatable `<op_or_glob>=<binary_path>` CLI rules."""
  rules: list[OpBinaryRule] = []
  seen: set[OpBinaryRule] = set()
  for spec in specs:
    op_or_glob, binary_path = parse_mapping_spec(spec, flag_name=flag_name)
    rule = OpBinaryRule(op_or_glob=op_or_glob, binary_path=binary_path)
    if rule not in seen:
      seen.add(rule)
      rules.append(rule)
  return tuple(rules)


def _is_glob_pattern(pattern: str) -> bool:
  return any(ch in pattern for ch in ('*', '?', '['))


def _match_paths_by_specificity(
    candidates: Sequence[str], query: str
) -> list[str]:
  """Returns unique candidates matching `query` at the highest specificity tier."""
  norm_query = os.path.normpath(query)
  query_base = os.path.basename(norm_query)
  exact: list[str] = []
  suffix: list[str] = []
  basename: list[str] = []

  for cand in candidates:
    norm_cand = os.path.normpath(cand)
    if norm_cand == norm_query:
      exact.append(cand)
    elif norm_cand.endswith('/' + norm_query) or norm_query.endswith(
        '/' + norm_cand
    ):
      suffix.append(cand)
    elif os.path.basename(norm_cand) == query_base:
      basename.append(cand)

  for tier in (exact, suffix, basename):
    if tier:
      return list(dict.fromkeys(tier))
  return []


def match_ir_to_cpp(
    ir_path: str,
    ir_to_cpp: Mapping[str, str],
    cpp_sources: Sequence[str] = (),
) -> str:
  """Returns the mutable C++ source mapped from `ir_path` via `--ir_to_cpp`.

  Args:
    ir_path: Path to a compiled `.clover.mlir` file.
    ir_to_cpp: Mapping built by `parse_ir_to_cpp_specs` (`--ir_to_cpp`).
    cpp_sources: Optional explicit candidate mutable C++ source paths. When
      non-empty, the mapped C++ source must match an entry here uniquely.

  Raises:
    ValueError: If `ir_path` matches zero or multiple conflicting
      `--ir_to_cpp` entries, or if `cpp_sources` is non-empty and the mapped
      C++ source matches zero or multiple distinct entries in `cpp_sources`.
  """
  if not ir_to_cpp:
    raise ValueError(
        f'No --ir_to_cpp mapping provided when resolving {ir_path!r}'
    )
  matched_ir_keys = _match_paths_by_specificity(list(ir_to_cpp.keys()), ir_path)
  if not matched_ir_keys:
    raise ValueError(
        f'Unknown Clover IR {ir_path!r}: not matched by --ir_to_cpp'
        f' ({list(ir_to_cpp.keys())})'
    )
  mapped_cpp_candidates = list(
      dict.fromkeys(ir_to_cpp[k] for k in matched_ir_keys)
  )
  if len(mapped_cpp_candidates) > 1:
    matched_map = {k: ir_to_cpp[k] for k in matched_ir_keys}
    raise ValueError(
        f'Ambiguous --ir_to_cpp mapping for {ir_path!r}: {matched_map}'
    )
  mapped_cpp = mapped_cpp_candidates[0]

  if not cpp_sources:
    return mapped_cpp

  matches = _match_paths_by_specificity(cpp_sources, mapped_cpp)
  if len(matches) != 1:
    raise ValueError(
        f'Expected exactly one {mapped_cpp!r} for {ir_path!r} in'
        f' {list(cpp_sources)}, found {len(matches)}'
    )
  return matches[0]


def _resolve_rule_binary(
    spec_binary: str,
    override_binaries: Sequence[str],
    *,
    op_name: str,
    kind: str,
) -> str:
  """Resolves a rule's binary path directly or via explicit CLI overrides."""
  if override_binaries:
    matched = _match_paths_by_specificity(override_binaries, spec_binary)
    if not matched:
      raise ValueError(
          f'No {kind} mutable test binary found matching {spec_binary!r} for'
          f' {op_name} in {list(override_binaries)}'
      )
    if len(matched) > 1:
      raise ValueError(
          f'Multiple {kind} mutable test binaries matched {spec_binary!r} for'
          f' {op_name}: {matched}'
      )
    return resolve_file(matched[0])
  return resolve_file(spec_binary)


def map_op_to_binaries(
    op_name: str,
    generic_rules: Sequence[OpBinaryRule],
    handwritten_rules: Sequence[OpBinaryRule] = (),
    *,
    generic_binaries: Sequence[str] = (),
    handwritten_binaries: Sequence[str] = (),
) -> OpTestBinaries:
  """Maps an op to its generic and handwritten mutable test binaries.

  For `generic_rules`, exact `op_name` matches take precedence over `fnmatch`
  glob matches; zero matches or multiple matches of equal specificity pointing
  to distinct binaries raise `ValueError`. For `handwritten_rules`, all
  matching rules (exact and glob) are collected additively and deduplicated in
  rule order.

  Args:
    op_name: Operation name to resolve binaries for.
    generic_rules: Rules from `--op_generic_binary`.
    handwritten_rules: Optional additive rules from `--op_handwritten_binary`.
    generic_binaries: Optional explicit override paths for generic binaries.
    handwritten_binaries: Optional explicit override paths for handwritten
      binaries.

  Returns:
    Resolved `OpTestBinaries` for `op_name`.

  Raises:
    ValueError: If no generic rule matches, generic matches are ambiguous, or
      an explicit override path does not uniquely match a rule binary.
  """
  exact_generic = [
      r
      for r in generic_rules
      if not _is_glob_pattern(r.op_or_glob) and r.op_or_glob == op_name
  ]
  glob_generic = [
      r
      for r in generic_rules
      if _is_glob_pattern(r.op_or_glob)
      and fnmatch.fnmatchcase(op_name, r.op_or_glob)
  ]
  matched_generic = exact_generic or glob_generic
  if not matched_generic:
    raise ValueError(
        f'No --op_generic_binary rule matched op {op_name!r} in'
        f' {[r.op_or_glob for r in generic_rules]}'
    )

  resolved_generic = list(
      dict.fromkeys(
          _resolve_rule_binary(
              r.binary_path,
              generic_binaries,
              op_name=op_name,
              kind='generic',
          )
          for r in matched_generic
      )
  )
  if len(resolved_generic) > 1:
    specificity = 'exact' if exact_generic else 'glob'
    rule_strs = [f'{r.op_or_glob}={r.binary_path}' for r in matched_generic]
    raise ValueError(
        f'Ambiguous {specificity} --op_generic_binary rules matched op'
        f' {op_name!r}: {rule_strs}'
    )

  hw_bins: list[str] = []
  seen_hw: set[str] = set()
  for r in handwritten_rules:
    is_match = (
        r.op_or_glob == op_name
        if not _is_glob_pattern(r.op_or_glob)
        else fnmatch.fnmatchcase(op_name, r.op_or_glob)
    )
    if not is_match:
      continue
    resolved_hw = _resolve_rule_binary(
        r.binary_path,
        handwritten_binaries,
        op_name=op_name,
        kind='handwritten',
    )
    if resolved_hw not in seen_hw:
      seen_hw.add(resolved_hw)
      hw_bins.append(resolved_hw)

  return OpTestBinaries(
      generic_binary=resolved_generic[0],
      handwritten_binaries=tuple(hw_bins),
  )
