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

"""Subprocess execution, report deduplication, and fuzz loop orchestration.

This module drives end-to-end differential fuzzing sessions for Clover-verified
MLIR dialects:

1. Resolves a registered `DialectAdapter` (`register_adapter` /
   `create_adapter`) and its target compiler or optimizer `RunnerSpec`.
2. Runs `Z3OpSynthesizer` and `GraphGenerator` in a count- or time-budgeted
   loop, generating positive multi-op DAGs and single-fault negative leaves.
3. Evaluates each generated MLIR graph (`evaluate_graph`) in an isolated
   subprocess with a temporary report directory, parsing emitted verifier
   mismatch reports through a pluggable `ReportBackend` (JSONL by default) and
   classifying compiler crashes, timeouts, and non-mismatch positive rejections.
4. Deduplicates observed verifier mismatches across the session by
   `MismatchKey`, appends net-new mismatches to `report_dir`, saves
   self-contained `.mlir` reproducers with replay commands, and prints a final
   `FuzzScoreboard` summary.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import enum
import json
import math
import os
import pathlib
import shlex
import shutil
import tempfile
import time
from typing import Any, Protocol

from absl import logging
from clover import utils as clover_utils
from clover.testing.graph_fuzzer import dialect_adapter
from clover.testing.graph_fuzzer import graph_generator
from clover.testing.graph_fuzzer import worker_pool
from clover.testing.graph_fuzzer import z3_synthesizer

# Default environment variable telling a compiler in Clover report mode where to
# write per-process verifier mismatch reports.
DEFAULT_REPORT_DIR_ENV_VAR = 'CLOVER_VERIFIER_REPORT_DIR'
# Default command prefix used in saved reproducer headers when callers do not
# specify a custom CLI target in `RunConfig.repro_cmd_prefix`.
DEFAULT_REPRO_CMD_PREFIX = 'clover_graph_fuzzer'
# Default per-graph subprocess timeout in seconds; stalled compiler invocations
# exceeding this limit are killed and classified as compiler crashes.
DEFAULT_SUBPROCESS_TIMEOUT_SECS = 30.0
# Re-exported worker pool subprocess types and helpers for callers importing
# from `runner`.
SubprocessResult = worker_pool.SubprocessResult
SubprocessRunner = worker_pool.SubprocessRunner
WORKER_SEED_STRIDE = worker_pool.WORKER_SEED_STRIDE
default_num_workers = worker_pool.default_num_workers
worker_seed = worker_pool.worker_seed

# Private registry mapping short dialect names (such as `'tensor'`) to zero-arg
# `DialectAdapter` factories; mutated only via `register_adapter()`.
_DIALECT_ADAPTER_FACTORIES: dict[
    str, Callable[[], dialect_adapter.DialectAdapter]
] = {}
# Filename prefix and suffix written by `JsonlReportBackend`.
_JSONL_REPORT_PREFIX = 'clover_verifier_report.'
_JSONL_REPORT_SUFFIX = '.jsonl'
# Substrings on stderr that indicate an assertion failure, fatal LLVM error, or
# crash dump when paired with a non-zero subprocess exit code.
_NONZERO_CRASH_STDERR_MARKERS: tuple[str, ...] = (
    'Assertion `',
    'Check failed:',
    'FATAL',
    'LLVM ERROR:',
    'PLEASE submit a bug report',
    'Stack dump:',
)
# Sanitizer stderr markers treated as crashes regardless of exit code.
_SANITIZER_STDERR_MARKERS: tuple[str, ...] = (
    'AddressSanitizer',
    'MemorySanitizer',
    'UndefinedBehaviorSanitizer',
)
# Maximum number of non-empty stderr lines embedded into a saved reproducer's
# leading comment header.
_STDERR_HEADER_MAX_LINES = 12


def register_adapter(
    dialect: str,
    factory: Callable[[], dialect_adapter.DialectAdapter],
    *,
    allow_override: bool = False,
) -> None:
  """Registers a `DialectAdapter` factory under `dialect`.

  Args:
    dialect: Short dialect name (for example, `'tensor'` or `'tfl'`).
    factory: Zero-argument callable returning a configured `DialectAdapter`.
    allow_override: Whether replacing an already-registered dialect is allowed.

  Raises:
    ValueError: If `dialect` is empty or already registered and
      `allow_override` is False.
  """
  if not dialect:
    raise ValueError('dialect must be non-empty.')
  if not allow_override and dialect in _DIALECT_ADAPTER_FACTORIES:
    raise ValueError(f'Dialect {dialect!r} is already registered.')
  _DIALECT_ADAPTER_FACTORIES[dialect] = factory


def registered_dialects() -> tuple[str, ...]:
  """Returns the sorted tuple of registered dialect names."""
  return tuple(sorted(_DIALECT_ADAPTER_FACTORIES))


def create_adapter(dialect: str) -> dialect_adapter.DialectAdapter:
  """Instantiates the `DialectAdapter` registered for `dialect`.

  Args:
    dialect: Short dialect name.

  Returns:
    A configured `DialectAdapter` instance.

  Raises:
    ValueError: If `dialect` is unknown.
  """
  factory = _DIALECT_ADAPTER_FACTORIES.get(dialect)
  if factory is None:
    supported = ', '.join(sorted(_DIALECT_ADAPTER_FACTORIES)) or '(none)'
    raise ValueError(
        f'Unsupported dialect {dialect!r}; supported dialects: {supported}.'
    )
  return factory()


class MismatchKind(enum.IntEnum):
  """Classification of a verifier disagreement between handwritten and Clover."""

  UNSPECIFIED = 0
  HANDWRITTEN_OK_CLOVER_ERR = 1
  HANDWRITTEN_ERR_CLOVER_OK = 2


@dataclasses.dataclass(frozen=True)
class MismatchRecord:
  """Dialect- and wire-format-agnostic verifier mismatch record.

  Attributes:
    clover_spec_loc: `.clover` source location string, or empty if unavailable.
    dialect: Dialect name emitting this mismatch, if known.
    kind: `MismatchKind` (or compatible integer enum value) classifying whether
      handwritten or Clover rejected the op.
    normalized_diag: Normalized diagnostic string with numbers/IDs masked.
    op_name: Full MLIR operation mnemonic (for example, `'tensor.extract'`).
    raw_payload: Optional backend-specific object (for example, a parsed
      protobuf message) preserved verbatim for lossless persistence by the
      originating `ReportBackend`.
  """

  clover_spec_loc: str = ''
  dialect: str = ''
  kind: int = MismatchKind.UNSPECIFIED
  normalized_diag: str = ''
  op_name: str = ''
  raw_payload: Any = dataclasses.field(
      default=None, compare=False, hash=False, repr=False
  )


@dataclasses.dataclass(frozen=True)
class MismatchKey:
  """Session deduplication key for verifier mismatch records.

  Attributes:
    clover_spec_loc: `.clover` source location string, or empty if unavailable.
    kind: Numeric `MismatchKind` enum value.
    normalized_diag: Normalized diagnostic string with numbers/IDs masked.
    op_name: Full MLIR operation mnemonic.
  """

  clover_spec_loc: str
  kind: int
  normalized_diag: str
  op_name: str


def mismatch_key(mismatch: MismatchRecord) -> MismatchKey:
  """Constructs the session deduplication key for `mismatch`."""
  return MismatchKey(
      clover_spec_loc=mismatch.clover_spec_loc,
      kind=int(mismatch.kind),
      normalized_diag=mismatch.normalized_diag,
      op_name=mismatch.op_name,
  )


def format_mismatch_kind(kind: int) -> str:
  """Formats a numeric `MismatchKind` enum value for logs and headers."""
  try:
    return f'MISMATCH_KIND_{MismatchKind(kind).name}'
  except ValueError:
    return f'UNKNOWN_{kind}'


class ReportBackend(Protocol):
  """Pluggable wire-format adapter for reading and persisting mismatch reports."""

  @property
  def env_var_name(self) -> str:
    """Environment variable passed to subprocesses with the temp report dir."""

  def parse_report_dir(self, report_dir: str) -> tuple[MismatchRecord, ...]:
    """Reads and parses all mismatch reports written inside `report_dir`."""

  def append_mismatches(
      self, report_dir: str, new_mismatches: Sequence[MismatchRecord]
  ) -> None:
    """Persists deduplicated `new_mismatches` into `report_dir`."""


class JsonlReportBackend:
  """Default OSS `ReportBackend` storing mismatches as JSON Lines files."""

  def __init__(self, *, env_var_name: str = DEFAULT_REPORT_DIR_ENV_VAR) -> None:
    """Initializes the JSONL report backend.

    Args:
      env_var_name: Environment variable passed to compiler subprocesses
        pointing at the temporary per-graph report directory.
    """
    self._env_var_name = env_var_name

  @property
  def env_var_name(self) -> str:
    """Environment variable name for the temporary per-graph report dir."""
    return self._env_var_name

  def parse_report_dir(self, report_dir: str) -> tuple[MismatchRecord, ...]:
    """Reads all `clover_verifier_report.*.jsonl` records from `report_dir`."""
    mismatches: list[MismatchRecord] = []
    for entry in sorted(os.listdir(report_dir)):
      if not (
          entry.startswith(_JSONL_REPORT_PREFIX)
          and entry.endswith(_JSONL_REPORT_SUFFIX)
      ):
        continue
      file_path = os.path.join(report_dir, entry)
      if not os.path.isfile(file_path):
        continue
      text = pathlib.Path(file_path).read_text(encoding='utf-8')
      for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
          continue
        try:
          payload = json.loads(stripped)
        except json.JSONDecodeError as err:
          logging.warning(
              'Skipping corrupt JSONL report line %s:%d: %s',
              file_path,
              line_no,
              err,
          )
          continue
        if not isinstance(payload, Mapping):
          logging.warning(
              'Skipping non-object JSONL report line %s:%d', file_path, line_no
          )
          continue
        raw_kind = payload.get('kind', int(MismatchKind.UNSPECIFIED))
        if isinstance(raw_kind, str):
          norm_kind = raw_kind.removeprefix('MISMATCH_KIND_')
          kind = int(
              MismatchKind.__members__.get(norm_kind, MismatchKind.UNSPECIFIED)
          )
        elif isinstance(raw_kind, bool):
          logging.warning(
              'Invalid boolean kind %r in JSONL report %s:%d; defaulting to'
              ' UNSPECIFIED',
              raw_kind,
              file_path,
              line_no,
          )
          kind = int(MismatchKind.UNSPECIFIED)
        else:
          try:
            kind = int(raw_kind)
          except (TypeError, ValueError):
            logging.warning(
                'Invalid kind %r in JSONL report %s:%d; defaulting to'
                ' UNSPECIFIED',
                raw_kind,
                file_path,
                line_no,
            )
            kind = int(MismatchKind.UNSPECIFIED)
        mismatches.append(
            MismatchRecord(
                clover_spec_loc=str(payload.get('clover_spec_loc', '')),
                dialect=str(payload.get('dialect', '')),
                kind=kind,
                normalized_diag=str(payload.get('normalized_diag', '')),
                op_name=str(payload.get('op_name', '')),
                raw_payload=payload,
            )
        )
    return tuple(mismatches)

  def append_mismatches(
      self, report_dir: str, new_mismatches: Sequence[MismatchRecord]
  ) -> None:
    """Appends `new_mismatches` to `clover_verifier_report.fuzzer.<pid>.jsonl`."""
    if not report_dir or not new_mismatches:
      return
    os.makedirs(report_dir, exist_ok=True)
    out_path = os.path.join(
        report_dir,
        f'{_JSONL_REPORT_PREFIX}fuzzer.{os.getpid()}{_JSONL_REPORT_SUFFIX}',
    )
    with open(out_path, 'a', encoding='utf-8') as report_file:
      for mismatch in new_mismatches:
        row = {
            'clover_spec_loc': mismatch.clover_spec_loc,
            'dialect': mismatch.dialect,
            'kind': int(mismatch.kind),
            'normalized_diag': mismatch.normalized_diag,
            'op_name': mismatch.op_name,
        }
        report_file.write(json.dumps(row, sort_keys=True) + '\n')


class NullReportBackend:
  """No-op `ReportBackend` for crash-only or custom-instrumented sessions."""

  def __init__(self, *, env_var_name: str = DEFAULT_REPORT_DIR_ENV_VAR) -> None:
    """Initializes the no-op report backend.

    Args:
      env_var_name: Environment variable passed to compiler subprocesses
        pointing at the temporary per-graph report directory.
    """
    self._env_var_name = env_var_name

  @property
  def env_var_name(self) -> str:
    """Environment variable name for the temporary per-graph report dir."""
    return self._env_var_name

  def parse_report_dir(self, report_dir: str) -> tuple[MismatchRecord, ...]:
    del report_dir
    return ()

  def append_mismatches(
      self, report_dir: str, new_mismatches: Sequence[MismatchRecord]
  ) -> None:
    del report_dir, new_mismatches


@dataclasses.dataclass(frozen=True)
class GraphRunOutcome:
  """Structured evaluation outcome for a single synthesized MLIR graph.

  Attributes:
    crashed: True if the compiler crashed, aborted, hit a sanitizer, or timed
      out.
    graph: The evaluated `GeneratedGraph`.
    mismatches: All `MismatchRecord`s emitted during this graph evaluation.
    positive_rejected: True if a positive graph exited non-zero without a crash
      and without emitting any Clover mismatch report.
    returncode: Subprocess exit code.
    stderr: Subprocess standard error text.
    timed_out: True if execution timed out.
  """

  crashed: bool
  graph: graph_generator.GeneratedGraph
  mismatches: tuple[MismatchRecord, ...]
  positive_rejected: bool
  returncode: int
  stderr: str
  timed_out: bool


@dataclasses.dataclass(frozen=True)
class RunConfig:
  """Top-level configuration for a Clover multi-op graph fuzzing session.

  Attributes:
    clover_mlir_paths: Optional override `.clover.mlir` file paths (disk or
      runfiles). When empty, uses the dialect adapter's defaults.
    dialect: Target registered dialect name (ignored when an explicit `adapter`
      is passed to `run_fuzz_loop`).
    duration_secs: Optional wall-clock time budget in seconds (`<= 0` disables
      the time limit).
    extra_runner_args: Extra CLI flags appended to the runner binary command.
    generator_config: Graph topology and op-mix configuration.
    num_graphs: Maximum number of graphs to run (`<= 0` runs until
      `duration_secs` elapses).
    num_workers: Number of worker processes (`1` runs sequentially in-process;
      `> 1` spawns isolated worker processes via `multiprocessing` `spawn`).
    report_dir: Optional output directory where deduplicated net-new mismatches
      are persisted via the active `ReportBackend`.
    report_mismatch_kinds: Optional allowlist of numeric `MismatchKind` enum
      values to deduplicate, count in the scoreboard, persist to `report_dir`,
      and save under `mismatches/`. When `None`, all mismatch kinds are
      reported.
    repro_cmd_prefix: CLI command prefix written into saved reproducer headers
      (for example, `'bazel run //path/to:fuzzer_main --'`).
    runner_name: Runner binary identifier (empty selects the dialect default).
    save_interesting_mlir_dir: Optional directory for saving reproducer `.mlir`
      files under `{mismatches,crashes,positive_rejections}/`.
    save_positive_rejections: Whether to save positive-graph non-mismatch
      rejections (`None` uses `RunnerSpec.default_save_positive_rejections`).
    seed: Base integer seed (`graph_index` i uses `seed + i`).
    subprocess_timeout_secs: Per-graph subprocess timeout in seconds.
    synthesizer_config: Optional Z3 synthesizer configuration. When `None`,
      defaults to `SynthesizerConfig(seed=self.seed)` so Z3 sampling stays
      synchronized with `seed`.
  """

  clover_mlir_paths: tuple[str, ...] = ()
  dialect: str = ''
  duration_secs: float = 0.0
  extra_runner_args: tuple[str, ...] = ()
  generator_config: graph_generator.GraphGeneratorConfig = (
      graph_generator.GraphGeneratorConfig()
  )
  num_graphs: int = 0
  num_workers: int = 1
  report_dir: str = ''
  report_mismatch_kinds: frozenset[int] | None = None
  repro_cmd_prefix: str = DEFAULT_REPRO_CMD_PREFIX
  runner_name: str = ''
  save_interesting_mlir_dir: str = ''
  save_positive_rejections: bool | None = None
  seed: int = 42
  subprocess_timeout_secs: float = DEFAULT_SUBPROCESS_TIMEOUT_SECS
  synthesizer_config: z3_synthesizer.SynthesizerConfig | None = None

  def __post_init__(self) -> None:
    if self.num_graphs < 0:
      raise ValueError(f'num_graphs must be >= 0, got {self.num_graphs}.')
    if self.num_workers < 1:
      raise ValueError(f'num_workers must be >= 1, got {self.num_workers}.')
    if not (math.isfinite(self.duration_secs) and self.duration_secs >= 0.0):
      raise ValueError(
          f'duration_secs must be finite and >= 0.0, got {self.duration_secs}.'
      )
    if self.num_graphs == 0 and self.duration_secs <= 0.0:
      raise ValueError(
          'At least one of num_graphs > 0 or duration_secs > 0.0 must be set.'
      )
    if not (
        math.isfinite(self.subprocess_timeout_secs)
        and self.subprocess_timeout_secs > 0.0
    ):
      raise ValueError(
          'subprocess_timeout_secs must be finite and > 0.0, got'
          f' {self.subprocess_timeout_secs}.'
      )

  def resolved_synthesizer_config(self) -> z3_synthesizer.SynthesizerConfig:
    """Returns `synthesizer_config` or a default synchronized with `seed`."""
    if self.synthesizer_config is not None:
      return self.synthesizer_config
    return z3_synthesizer.SynthesizerConfig(seed=self.seed)


@dataclasses.dataclass(frozen=True)
class FuzzScoreboard:
  """Aggregated metrics from a completed fuzzing session.

  Attributes:
    adapters_emitted: Total non-constant adapter ops emitted across all graphs.
    compiler_crashes: Count of graphs triggering a compiler crash or timeout.
    elapsed_secs: Total wall-clock elapsed duration in seconds.
    graphs_run: Total graphs synthesized and executed.
    handwritten_err_clover_ok: Unique `HANDWRITTEN_ERR_CLOVER_OK` mismatches.
    handwritten_ok_clover_err: Unique `HANDWRITTEN_OK_CLOVER_ERR` mismatches.
    negative_graphs: Count of graphs containing a single-fault negative leaf.
    ops_emitted: Total primary synthesized ops emitted across all graphs.
    positive_graphs: Count of purely positive graphs evaluated.
    positive_rejections: Count of positive graphs rejected non-zero without a
      crash or Clover mismatch report.
    unique_mismatches_found: Total unique Clover mismatches recorded.
    z3_unsat_fallbacks: Total pinned Z3 solves that fell back to adapters.
  """

  adapters_emitted: int
  compiler_crashes: int
  elapsed_secs: float
  graphs_run: int
  handwritten_err_clover_ok: int
  handwritten_ok_clover_err: int
  negative_graphs: int
  ops_emitted: int
  positive_graphs: int
  positive_rejections: int
  unique_mismatches_found: int
  z3_unsat_fallbacks: int


@dataclasses.dataclass
class _ScoreboardAccumulator:
  """Mutable per-session counter accumulator for `FuzzScoreboard`."""

  adapters_emitted: int = 0
  compiler_crashes: int = 0
  graphs_run: int = 0
  handwritten_err_clover_ok: int = 0
  handwritten_ok_clover_err: int = 0
  negative_graphs: int = 0
  ops_emitted: int = 0
  positive_graphs: int = 0
  positive_rejections: int = 0
  z3_unsat_fallbacks: int = 0

  def record(
      self,
      outcome: GraphRunOutcome,
      new_mismatches: Sequence[MismatchRecord],
  ) -> None:
    """Incorporates one `GraphRunOutcome` and its net-new mismatches."""
    graph = outcome.graph
    self.graphs_run += 1
    if graph.is_negative:
      self.negative_graphs += 1
    else:
      self.positive_graphs += 1
    self.ops_emitted += graph.num_ops_emitted
    self.adapters_emitted += graph.num_adapters_emitted
    self.z3_unsat_fallbacks += graph.num_unsat_fallbacks

    for mismatch in new_mismatches:
      if int(mismatch.kind) == int(MismatchKind.HANDWRITTEN_OK_CLOVER_ERR):
        self.handwritten_ok_clover_err += 1
      elif int(mismatch.kind) == int(MismatchKind.HANDWRITTEN_ERR_CLOVER_OK):
        self.handwritten_err_clover_ok += 1

    if outcome.crashed:
      self.compiler_crashes += 1
    elif outcome.positive_rejected:
      self.positive_rejections += 1

  def build(
      self, *, elapsed_secs: float, unique_mismatches_found: int
  ) -> FuzzScoreboard:
    """Snapshots accumulated counters into an immutable `FuzzScoreboard`."""
    return FuzzScoreboard(
        adapters_emitted=self.adapters_emitted,
        compiler_crashes=self.compiler_crashes,
        elapsed_secs=elapsed_secs,
        graphs_run=self.graphs_run,
        handwritten_err_clover_ok=self.handwritten_err_clover_ok,
        handwritten_ok_clover_err=self.handwritten_ok_clover_err,
        negative_graphs=self.negative_graphs,
        ops_emitted=self.ops_emitted,
        positive_graphs=self.positive_graphs,
        positive_rejections=self.positive_rejections,
        unique_mismatches_found=unique_mismatches_found,
        z3_unsat_fallbacks=self.z3_unsat_fallbacks,
    )


def is_compiler_crash(result: SubprocessResult) -> bool:
  """Returns True if `result` indicates a crash, signal, sanitizer, or stall."""
  if result.timed_out or result.returncode < 0 or result.returncode >= 128:
    return True
  if any(marker in result.stderr for marker in _SANITIZER_STDERR_MARKERS):
    return True
  if result.returncode != 0 and any(
      marker in result.stderr for marker in _NONZERO_CRASH_STDERR_MARKERS
  ):
    return True
  return False


def resolve_binary_path(binary_resource_path: str) -> str:
  """Resolves `binary_resource_path` from disk or runfiles."""
  if os.path.isfile(binary_resource_path):
    return binary_resource_path
  return clover_utils.get_resource_filename(binary_resource_path)


def _resolve_effective_binary(
    runner_spec: dialect_adapter.RunnerSpec,
    binary_path: str | None,
    subprocess_runner: SubprocessRunner | None,
) -> str:
  """Resolves the runner executable path, skipping runfiles lookup for mocks."""
  if binary_path is not None:
    return binary_path
  if subprocess_runner is not None:
    return runner_spec.binary_resource_path
  return resolve_binary_path(runner_spec.binary_resource_path)


def _sanitize_comment_line(text: str) -> str:
  """Collapses embedded newlines so `text` stays inside a single `//` line."""
  return ' '.join(text.splitlines())


def _format_session_repro_cmd(
    config: RunConfig,
    dialect: str,
    runner_spec: dialect_adapter.RunnerSpec,
    graph_index: int,
    *,
    replay_seed: int | None = None,
) -> str:
  """Formats a single-worker CLI replay command preserving session flags."""
  effective_seed = config.seed if replay_seed is None else replay_seed
  parts: list[str] = [
      config.repro_cmd_prefix or DEFAULT_REPRO_CMD_PREFIX,
      f'--dialect={shlex.quote(dialect)}',
      f'--runner={shlex.quote(runner_spec.name)}',
      f'--seed={effective_seed}',
      f'--num_graphs={graph_index + 1}',
      '--num_workers=1',
  ]
  default_gen = graph_generator.GraphGeneratorConfig()
  gen_cfg = config.generator_config
  if gen_cfg.op_filter:
    parts.append(f'--ops={shlex.quote(",".join(gen_cfg.op_filter))}')
  if gen_cfg.ops_per_graph_min != default_gen.ops_per_graph_min:
    parts.append(f'--ops_per_graph_min={gen_cfg.ops_per_graph_min}')
  if gen_cfg.ops_per_graph_max != default_gen.ops_per_graph_max:
    parts.append(f'--ops_per_graph_max={gen_cfg.ops_per_graph_max}')
  if gen_cfg.negative_leaf_prob != default_gen.negative_leaf_prob:
    parts.append(f'--negative_leaf_prob={gen_cfg.negative_leaf_prob}')

  default_synth = z3_synthesizer.SynthesizerConfig()
  synth_cfg = config.resolved_synthesizer_config()
  if synth_cfg.max_dim != default_synth.max_dim:
    parts.append(f'--max_dim={synth_cfg.max_dim}')
  if synth_cfg.max_rank is not None:
    parts.append(f'--max_rank={synth_cfg.max_rank}')
  if synth_cfg.max_tensor_size is not None:
    parts.append(f'--max_tensor_size={synth_cfg.max_tensor_size}')
  if config.subprocess_timeout_secs != DEFAULT_SUBPROCESS_TIMEOUT_SECS:
    parts.append(f'--subprocess_timeout_secs={config.subprocess_timeout_secs}')

  for mlir_path in config.clover_mlir_paths:
    parts.append(f'--clover_mlir={shlex.quote(mlir_path)}')
  for extra_arg in config.extra_runner_args:
    parts.append(f'--extra_runner_args={shlex.quote(extra_arg)}')
  return ' '.join(parts)


def _build_reproducer_header(
    outcome: GraphRunOutcome,
    new_mismatches: Sequence[MismatchRecord],
    config: RunConfig,
    dialect: str,
    runner_spec: dialect_adapter.RunnerSpec,
    graph_index: int,
    *,
    replay_seed: int | None = None,
    worker_id: int | None = None,
) -> str:
  """Builds MLIR comment header metadata for a saved reproducer file."""
  graph = outcome.graph
  kind = 'negative' if graph.is_negative else 'positive'
  effective_replay_seed = config.seed if replay_seed is None else replay_seed
  session_repro_cmd = _sanitize_comment_line(
      _format_session_repro_cmd(
          config,
          dialect,
          runner_spec,
          graph_index,
          replay_seed=effective_replay_seed,
      )
  )
  env_prefix = _sanitize_comment_line(
      ' '.join(
          f'{key}={shlex.quote(val)}'
          for key, val in sorted(runner_spec.env_vars.items())
      )
  )
  runner_args = _sanitize_comment_line(shlex.join(runner_spec.base_args))
  if worker_id is None:
    seed_line = (
        f'// Seed: {graph.seed} (session base_seed={config.seed},'
        f' graph_index={graph_index})'
    )
  else:
    seed_line = (
        f'// Seed: {graph.seed} (session base_seed={config.seed},'
        f' worker_id={worker_id}, worker_seed={effective_replay_seed},'
        f' local_graph_index={graph_index})'
    )
  header_lines = [
      '// Reproducer saved by clover_graph_fuzzer',
      seed_line,
      f'// Kind: {kind}',
      f'// Dialect: {dialect}',
      f'// Runner: {runner_spec.name}',
      f'// Return code: {outcome.returncode} (timed_out={outcome.timed_out})',
      f'// Direct runner args: {env_prefix} {runner_spec.name} {runner_args}',
      f'// Session repro: {session_repro_cmd}',
  ]
  if graph.is_negative and graph.negative_target_op:
    header_lines.append(
        f'// Negative target: {graph.negative_target_op}'
        f' assertion #{graph.negative_assertion_index}'
        f' ({_sanitize_comment_line(graph.negative_assertion_hint)})'
    )
  for mismatch in new_mismatches:
    kind_name = format_mismatch_kind(int(mismatch.kind))
    header_lines.append(
        f'// Mismatch: [{kind_name}] {mismatch.op_name}'
        f' ({_sanitize_comment_line(mismatch.clover_spec_loc)}):'
        f' {_sanitize_comment_line(mismatch.normalized_diag)}'
    )
  stderr_lines = [
      line.strip() for line in outcome.stderr.splitlines() if line.strip()
  ]
  for line in stderr_lines[:_STDERR_HEADER_MAX_LINES]:
    header_lines.append(f'// Stderr: {line}')
  return '\n'.join(header_lines) + '\n\n'


def _save_reproducer(
    category: str,
    outcome: GraphRunOutcome,
    new_mismatches: Sequence[MismatchRecord],
    config: RunConfig,
    dialect: str,
    runner_spec: dialect_adapter.RunnerSpec,
    graph_index: int,
    *,
    replay_seed: int | None = None,
    worker_id: int | None = None,
) -> str:
  """Saves an annotated `.mlir` reproducer under `save_dir/category/`."""
  target_dir = os.path.join(config.save_interesting_mlir_dir, category)
  os.makedirs(target_dir, exist_ok=True)
  kind_tag = 'neg' if outcome.graph.is_negative else 'pos'
  out_path = os.path.join(
      target_dir, f'graph_seed_{outcome.graph.seed}_{kind_tag}.mlir'
  )
  header = _build_reproducer_header(
      outcome,
      new_mismatches,
      config,
      dialect,
      runner_spec,
      graph_index,
      replay_seed=replay_seed,
      worker_id=worker_id,
  )
  pathlib.Path(out_path).write_text(
      header + outcome.graph.mlir_text, encoding='utf-8'
  )
  return out_path


def _build_graph_outcome(
    graph: graph_generator.GeneratedGraph,
    sub_res: SubprocessResult,
    mismatches: tuple[MismatchRecord, ...],
) -> GraphRunOutcome:
  """Combines subprocess output and parsed mismatches into `GraphRunOutcome`."""
  crashed = is_compiler_crash(sub_res)
  positive_rejected = (
      not graph.is_negative
      and not crashed
      and sub_res.returncode != 0
      and not mismatches
  )
  return GraphRunOutcome(
      crashed=crashed,
      graph=graph,
      mismatches=mismatches,
      positive_rejected=positive_rejected,
      returncode=sub_res.returncode,
      stderr=sub_res.stderr,
      timed_out=sub_res.timed_out,
  )


def evaluate_graph(
    graph: graph_generator.GeneratedGraph,
    runner_spec: dialect_adapter.RunnerSpec,
    *,
    binary_path: str | None = None,
    report_backend: ReportBackend | None = None,
    subprocess_timeout_secs: float = DEFAULT_SUBPROCESS_TIMEOUT_SECS,
    subprocess_runner: SubprocessRunner | None = None,
) -> GraphRunOutcome:
  """Runs `runner_spec` on `graph` in an isolated temp report directory.

  Args:
    graph: Synthesized MLIR graph to evaluate.
    runner_spec: Runner binary, args, and report-mode env configuration.
    binary_path: Optional pre-resolved path to the runner executable. When
      `None`, resolves `runner_spec.binary_resource_path`.
    report_backend: Optional `ReportBackend` for parsing emitted reports.
      Defaults to `JsonlReportBackend()`.
    subprocess_timeout_secs: Timeout in seconds for this subprocess invocation.
    subprocess_runner: Optional callable overriding `default_subprocess_runner`
      (for hermetic unit tests).

  Returns:
    Structured `GraphRunOutcome` describing exit status, crashes, and parsed
    Clover verifier mismatch reports for this graph.
  """
  backend = (
      report_backend if report_backend is not None else JsonlReportBackend()
  )
  exec_runner = (
      subprocess_runner
      if subprocess_runner is not None
      else worker_pool.default_subprocess_runner
  )
  resolved_binary = _resolve_effective_binary(
      runner_spec, binary_path, subprocess_runner
  )

  with tempfile.TemporaryDirectory(prefix='clover_graph_fuzz_') as tmp_dir:
    sub_res = worker_pool.run_graph_subprocess(
        graph,
        runner_spec,
        binary_path=resolved_binary,
        report_dir=tmp_dir,
        report_dir_env_var=backend.env_var_name,
        subprocess_timeout_secs=subprocess_timeout_secs,
        subprocess_runner=exec_runner,
    )
    mismatches = backend.parse_report_dir(tmp_dir)

  return _build_graph_outcome(graph, sub_res, mismatches)


def format_scoreboard(scoreboard: FuzzScoreboard) -> str:
  """Formats `scoreboard` as a multi-line summary for terminal logging."""
  return (
      'Clover graph fuzzer scoreboard:\n'
      f'  graphs_run: {scoreboard.graphs_run}'
      f' (positive={scoreboard.positive_graphs},'
      f' negative={scoreboard.negative_graphs})\n'
      f'  ops_emitted: {scoreboard.ops_emitted}\n'
      f'  adapters_emitted: {scoreboard.adapters_emitted}\n'
      f'  z3_unsat_fallbacks: {scoreboard.z3_unsat_fallbacks}\n'
      f'  unique_mismatches_found: {scoreboard.unique_mismatches_found}'
      f' (HANDWRITTEN_OK_CLOVER_ERR={scoreboard.handwritten_ok_clover_err},'
      f' HANDWRITTEN_ERR_CLOVER_OK={scoreboard.handwritten_err_clover_ok})\n'
      f'  compiler_crashes: {scoreboard.compiler_crashes}\n'
      f'  positive_rejections: {scoreboard.positive_rejections}\n'
      f'  elapsed_secs: {scoreboard.elapsed_secs:.2f}'
  )


def _persist_interesting_outcome(
    outcome: GraphRunOutcome,
    new_mismatches: Sequence[MismatchRecord],
    config: RunConfig,
    dialect: str,
    runner_spec: dialect_adapter.RunnerSpec,
    graph_index: int,
    *,
    replay_seed: int | None = None,
    report_backend: ReportBackend,
    save_pos_rejections: bool,
    worker_id: int | None = None,
) -> None:
  """Logs and persists reports/reproducers for noteworthy graph outcomes."""
  graph = outcome.graph
  kind_label = 'neg' if graph.is_negative else 'pos'

  if new_mismatches:
    report_backend.append_mismatches(config.report_dir, new_mismatches)
    for mismatch in new_mismatches:
      logging.warning(
          'New Clover mismatch on seed=%d op=%s loc=%s diag=%s',
          graph.seed,
          mismatch.op_name,
          mismatch.clover_spec_loc,
          mismatch.normalized_diag,
      )
    if config.save_interesting_mlir_dir:
      _save_reproducer(
          'mismatches',
          outcome,
          new_mismatches,
          config,
          dialect,
          runner_spec,
          graph_index,
          replay_seed=replay_seed,
          worker_id=worker_id,
      )

  if outcome.crashed:
    logging.error(
        'Compiler crash on seed=%d kind=%s returncode=%d timed_out=%s',
        graph.seed,
        kind_label,
        outcome.returncode,
        outcome.timed_out,
    )
    if config.save_interesting_mlir_dir:
      _save_reproducer(
          'crashes',
          outcome,
          new_mismatches,
          config,
          dialect,
          runner_spec,
          graph_index,
          replay_seed=replay_seed,
          worker_id=worker_id,
      )
  elif outcome.positive_rejected:
    logging.warning(
        'Positive graph rejected without Clover mismatch on seed=%d'
        ' returncode=%d',
        graph.seed,
        outcome.returncode,
    )
    if config.save_interesting_mlir_dir and save_pos_rejections:
      _save_reproducer(
          'positive_rejections',
          outcome,
          new_mismatches,
          config,
          dialect,
          runner_spec,
          graph_index,
          replay_seed=replay_seed,
          worker_id=worker_id,
      )


def _record_and_persist_outcome(
    outcome: GraphRunOutcome,
    *,
    config: RunConfig,
    dialect: str,
    graph_index: int,
    replay_seed: int | None,
    report_backend: ReportBackend,
    runner_spec: dialect_adapter.RunnerSpec,
    save_pos_rejections: bool,
    seen_mismatches: set[MismatchKey],
    stats: _ScoreboardAccumulator,
    worker_id: int | None = None,
) -> None:
  """Deduplicates mismatches, updates scoreboard stats, and saves artifacts."""
  new_mismatches_list: list[MismatchRecord] = []
  for mismatch in outcome.mismatches:
    if (
        config.report_mismatch_kinds is not None
        and int(mismatch.kind) not in config.report_mismatch_kinds
    ):
      continue
    key = mismatch_key(mismatch)
    if key not in seen_mismatches:
      seen_mismatches.add(key)
      new_mismatches_list.append(mismatch)
  new_mismatches = tuple(new_mismatches_list)
  stats.record(outcome, new_mismatches)
  _persist_interesting_outcome(
      outcome,
      new_mismatches,
      config,
      dialect,
      runner_spec,
      graph_index,
      replay_seed=replay_seed,
      report_backend=report_backend,
      save_pos_rejections=save_pos_rejections,
      worker_id=worker_id,
  )


def _handle_worker_graph_result(
    msg: worker_pool.WorkerGraphResult,
    *,
    active_adapter: dialect_adapter.DialectAdapter,
    backend: ReportBackend,
    config: RunConfig,
    runner_spec: dialect_adapter.RunnerSpec,
    save_pos_rejections: bool,
    seen_mismatches: set[MismatchKey],
    stats: _ScoreboardAccumulator,
) -> None:
  """Parses, cleans up, records, and persists one worker graph outcome."""
  graph = msg.graph
  kind_label = 'neg' if graph.is_negative else 'pos'
  logging.info(
      'Evaluating graph %d (worker=%d local_index=%d): seed=%d'
      ' kind=%s ops=%d adapters=%d',
      stats.graphs_run,
      msg.worker_id,
      msg.local_graph_index,
      graph.seed,
      kind_label,
      graph.num_ops_emitted,
      graph.num_adapters_emitted,
  )
  try:
    mismatches = backend.parse_report_dir(msg.graph_tmp_dir)
  finally:
    shutil.rmtree(msg.graph_tmp_dir, ignore_errors=True)
  outcome = _build_graph_outcome(graph, msg.subprocess_result, mismatches)
  _record_and_persist_outcome(
      outcome,
      config=config,
      dialect=active_adapter.dialect_name,
      graph_index=msg.local_graph_index,
      replay_seed=msg.worker_seed,
      report_backend=backend,
      runner_spec=runner_spec,
      save_pos_rejections=save_pos_rejections,
      seen_mismatches=seen_mismatches,
      stats=stats,
      worker_id=msg.worker_id,
  )


def run_fuzz_loop(
    config: RunConfig,
    *,
    adapter: dialect_adapter.DialectAdapter | None = None,
    binary_path: str | None = None,
    clock: Callable[[], float] = time.monotonic,
    report_backend: ReportBackend | None = None,
    subprocess_runner: SubprocessRunner | None = None,
) -> FuzzScoreboard:
  """Executes the time- or count-budgeted Clover graph fuzzing session.

  Args:
    config: Session configuration.
    adapter: Optional pre-built `DialectAdapter` override. When `None`,
      instantiated from `config.dialect`.
    binary_path: Optional pre-resolved runner executable path (for testing).
    clock: Monotonic clock callable used for session timing and duration
      cutoffs (defaults to `time.monotonic`; injectable for deterministic unit
      tests).
    report_backend: Optional `ReportBackend` for reading and persisting
      mismatches. Defaults to `JsonlReportBackend()`.
    subprocess_runner: Optional subprocess execution override (for testing).

  Returns:
    Final `FuzzScoreboard` summarizing the completed (or interrupted) run.
  """
  backend = (
      report_backend if report_backend is not None else JsonlReportBackend()
  )
  active_adapter = (
      adapter if adapter is not None else create_adapter(config.dialect)
  )
  runner_name = config.runner_name or active_adapter.default_runner_name
  runner_spec = active_adapter.get_runner_spec(
      runner_name, extra_args=config.extra_runner_args
  )
  resolved_binary = _resolve_effective_binary(
      runner_spec, binary_path, subprocess_runner
  )
  save_pos_rejections = (
      config.save_positive_rejections
      if config.save_positive_rejections is not None
      else runner_spec.default_save_positive_rejections
  )

  seen_mismatches: set[MismatchKey] = set()
  stats = _ScoreboardAccumulator()
  start_time = clock()
  logging.info(
      'Starting Clover graph fuzzer: dialect=%s runner=%s seed=%d'
      ' num_workers=%d',
      active_adapter.dialect_name,
      runner_spec.name,
      config.seed,
      config.num_workers,
  )

  try:
    if config.num_workers > 1:
      pool_config = worker_pool.WorkerPoolConfig(
          clover_mlir_paths=config.clover_mlir_paths,
          duration_secs=config.duration_secs,
          extra_runner_args=config.extra_runner_args,
          generator_config=config.generator_config,
          num_graphs=config.num_graphs,
          num_workers=config.num_workers,
          runner_name=runner_spec.name,
          seed=config.seed,
          subprocess_timeout_secs=config.subprocess_timeout_secs,
          synthesizer_config=config.resolved_synthesizer_config(),
      )
      adapter_factory = (
          None
          if adapter is not None
          else _DIALECT_ADAPTER_FACTORIES[config.dialect]
      )
      worker_pool.run_parallel_pool(
          pool_config,
          adapter_factory=adapter_factory,
          adapter_instance=adapter,
          clock=clock,
          on_graph_result=lambda msg: _handle_worker_graph_result(
              msg,
              active_adapter=active_adapter,
              backend=backend,
              config=config,
              runner_spec=runner_spec,
              save_pos_rejections=save_pos_rejections,
              seen_mismatches=seen_mismatches,
              stats=stats,
          ),
          report_dir_env_var=backend.env_var_name,
          resolved_binary=resolved_binary,
          start_time=start_time,
          subprocess_runner=subprocess_runner,
      )
    else:
      with z3_synthesizer.Z3OpSynthesizer(
          active_adapter,
          config.resolved_synthesizer_config(),
          clover_mlir_paths=config.clover_mlir_paths,
      ) as synthesizer:
        generator = graph_generator.GraphGenerator(
            active_adapter, synthesizer, config.generator_config
        )
        graph_index = 0
        while True:
          if config.num_graphs > 0 and graph_index >= config.num_graphs:
            break
          if (
              config.duration_secs > 0.0
              and (clock() - start_time) >= config.duration_secs
          ):
            break

          graph = generator.generate(config.seed + graph_index)
          kind_label = 'neg' if graph.is_negative else 'pos'
          logging.info(
              'Evaluating graph %d: seed=%d kind=%s ops=%d adapters=%d',
              graph_index,
              graph.seed,
              kind_label,
              graph.num_ops_emitted,
              graph.num_adapters_emitted,
          )
          outcome = evaluate_graph(
              graph,
              runner_spec,
              binary_path=resolved_binary,
              report_backend=backend,
              subprocess_timeout_secs=config.subprocess_timeout_secs,
              subprocess_runner=subprocess_runner,
          )
          _record_and_persist_outcome(
              outcome,
              config=config,
              dialect=active_adapter.dialect_name,
              graph_index=graph_index,
              replay_seed=config.seed,
              report_backend=backend,
              runner_spec=runner_spec,
              save_pos_rejections=save_pos_rejections,
              seen_mismatches=seen_mismatches,
              stats=stats,
          )
          graph_index += 1
  except KeyboardInterrupt:
    logging.warning(
        'Fuzz loop interrupted after %d graphs; printing partial scoreboard.',
        stats.graphs_run,
    )

  scoreboard = stats.build(
      elapsed_secs=clock() - start_time,
      unique_mismatches_found=len(seen_mismatches),
  )
  logging.info('%s', format_scoreboard(scoreboard))
  return scoreboard
