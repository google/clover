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

"""Dialect-agnostic CLI flags and entrypoint for the Clover graph fuzzer."""

from collections.abc import Sequence
import random

from absl import app
from absl import flags
from clover import utils
from clover.testing.graph_fuzzer import graph_generator
from clover.testing.graph_fuzzer import runner
from clover.testing.graph_fuzzer import z3_synthesizer

_CLOVER_MLIR = flags.DEFINE_multi_string(
    'clover_mlir',
    default=[],
    help=(
        'Optional override path(s) (disk or runfiles) to cloverc-compiled'
        ' .clover.mlir verifier IR modules (not input target MLIR graphs).'
    ),
)
_DIALECT = flags.DEFINE_string(
    'dialect',
    default='',
    help=(
        'Target MLIR dialect to fuzz; selects the registered DialectAdapter'
        ' controlling element types, emitters, verifier specs, and runner'
        ' presets (empty uses the entrypoint default or sole registered'
        ' dialect).'
    ),
)
_DURATION_SECS = flags.DEFINE_float(
    'duration_secs',
    default=0.0,
    lower_bound=0.0,
    help=(
        'Optional wall-clock fuzzing budget in seconds (0 disables the time'
        ' limit; if --num_graphs is also 0, defaults to 10 graphs).'
    ),
)
_EXTRA_RUNNER_ARGS = flags.DEFINE_multi_string(
    'extra_runner_args',
    default=[],
    help=(
        'Additional flags appended to the compiler/optimizer runner command'
        ' (for example, --extra_runner_args=--mlir-print-ir-after-failure).'
    ),
)
_MAX_DIM = flags.DEFINE_integer(
    'max_dim',
    default=8,
    lower_bound=1,
    help='Maximum static tensor dimension size for synthesized ops.',
)
_MAX_RANK = flags.DEFINE_integer(
    'max_rank',
    default=None,
    lower_bound=0,
    help=(
        'Optional maximum tensor rank for synthesized ops (when unset, uses'
        ' the selected dialect adapter default).'
    ),
)
_MAX_TENSOR_SIZE = flags.DEFINE_integer(
    'max_tensor_size',
    default=0,
    lower_bound=0,
    help=(
        'Maximum total element count for static tensors (0 auto-scales to'
        ' max(4096, max_dim ** max_rank) so Z3 avoids nonlinear product'
        ' constraints).'
    ),
)
_NEGATIVE_LEAF_PROB = flags.DEFINE_float(
    'negative_leaf_prob',
    default=0.10,
    lower_bound=0.0,
    upper_bound=1.0,
    help=(
        'Probability of appending a negative leaf (one intentionally invalid'
        ' op at the end of an otherwise valid DAG to test that handwritten and'
        ' Clover verifiers agree on rejecting invalid IR).'
    ),
)
_NUM_GRAPHS = flags.DEFINE_integer(
    'num_graphs',
    default=0,
    lower_bound=0,
    help=(
        'Maximum number of graphs to run (0 runs until --duration_secs elapses,'
        ' or defaults to 10 graphs if --duration_secs is also 0).'
    ),
)
_NUM_WORKERS = flags.DEFINE_integer(
    'num_workers',
    default=0,
    lower_bound=0,
    help=(
        'Number of worker processes for parallel graph synthesis and compiler'
        ' evaluation (0 auto-scales to min(8, available CPUs); 1 runs'
        ' sequentially in-process for debugging; > 1 spawns that many isolated'
        ' worker processes).'
    ),
)
_OPS = flags.DEFINE_list(
    'ops',
    default=[],
    help=(
        'Optional comma-separated op allowlist (Clover struct name, short name,'
        ' or MLIR mnemonic).'
    ),
)
_OPS_PER_GRAPH_MAX = flags.DEFINE_integer(
    'ops_per_graph_max',
    default=32,
    lower_bound=1,
    help='Maximum primary synthesized ops per graph.',
)
_OPS_PER_GRAPH_MIN = flags.DEFINE_integer(
    'ops_per_graph_min',
    default=8,
    lower_bound=1,
    help='Minimum primary synthesized ops per graph.',
)
_REPORT_DIR = flags.DEFINE_string(
    'report_dir',
    default='',
    help=(
        'Optional directory where deduplicated net-new verifier mismatches are'
        ' appended via the active ReportBackend.'
    ),
)
_RUNNER = flags.DEFINE_string(
    'runner',
    default='',
    help=(
        'Named runner preset configured by the dialect adapter (empty selects'
        ' the dialect default). Not a filesystem path.'
    ),
)
_SAVE_INTERESTING_MLIR_DIR = flags.DEFINE_string(
    'save_interesting_mlir_dir',
    default='',
    help=(
        'Optional directory for saving annotated reproducer .mlir files under'
        ' {mismatches,crashes,positive_rejections}/.'
    ),
)
_SAVE_POSITIVE_REJECTIONS = flags.DEFINE_enum(
    'save_positive_rejections',
    default='auto',
    enum_values=['auto', 'false', 'true'],
    help=(
        'Whether to save positive-graph non-mismatch rejections (auto uses'
        ' RunnerSpec.default_save_positive_rejections).'
    ),
)
_SEED = flags.DEFINE_integer(
    'seed',
    default=None,
    help=(
        'Base integer RNG seed for graph synthesis. When omitted, a fresh'
        ' random seed is chosen and logged (and saved in reproducer headers)'
        ' for reproduction.'
    ),
)
_SUBPROCESS_TIMEOUT_SECS = flags.DEFINE_float(
    'subprocess_timeout_secs',
    default=runner.DEFAULT_SUBPROCESS_TIMEOUT_SECS,
    lower_bound=0.1,
    help=(
        'Per-graph compiler subprocess timeout in seconds (stalled invocations'
        ' are classified as compiler crashes; raise only for very large graphs'
        ' or slow pass pipelines).'
    ),
)


_CLI_FLAG_NAMES = (
    'clover_mlir',
    'dialect',
    'duration_secs',
    'extra_runner_args',
    'max_dim',
    'max_rank',
    'max_tensor_size',
    'negative_leaf_prob',
    'num_graphs',
    'num_workers',
    'ops',
    'ops_per_graph_max',
    'ops_per_graph_min',
    'report_dir',
    'runner',
    'save_interesting_mlir_dir',
    'save_positive_rejections',
    'seed',
    'subprocess_timeout_secs',
)
utils.register_main_key_flags(_CLI_FLAG_NAMES, flags.FLAGS)


# Exclusive upper bound for auto-generated random seeds (62 bits of entropy,
# leaving ample signed 64-bit headroom for per-graph / per-slice offsets).
DEFAULT_RANDOM_SEED_UPPER_BOUND = 1 << 62


def _resolve_dialect(default_dialect: str) -> str:
  """Resolves the active dialect from `--dialect`, default, or registry."""
  if _DIALECT.value:
    return _DIALECT.value
  if default_dialect:
    return default_dialect
  registered = runner.registered_dialects()
  if len(registered) == 1:
    return registered[0]
  return ''


def build_run_config(
    *,
    default_dialect: str = '',
    repro_cmd_prefix: str = runner.DEFAULT_REPRO_CMD_PREFIX,
) -> runner.RunConfig:
  """Constructs a `runner.RunConfig` from parsed command-line flags.

  Args:
    default_dialect: Fallback dialect name used when `--dialect` is unset.
    repro_cmd_prefix: CLI command prefix embedded in saved reproducer headers.

  Returns:
    Populated `runner.RunConfig`.
  """
  save_pos_mode = _SAVE_POSITIVE_REJECTIONS.value
  save_pos: bool | None = (
      None if save_pos_mode == 'auto' else save_pos_mode == 'true'
  )
  num_graphs = _NUM_GRAPHS.value
  duration_secs = _DURATION_SECS.value
  if num_graphs == 0 and duration_secs <= 0.0:
    num_graphs = 10
  seed = (
      _SEED.value
      if _SEED.value is not None
      else random.SystemRandom().randrange(0, DEFAULT_RANDOM_SEED_UPPER_BOUND)
  )
  max_dim = _MAX_DIM.value
  max_rank = _MAX_RANK.value
  max_tensor_size = _MAX_TENSOR_SIZE.value or None
  num_workers = _NUM_WORKERS.value or runner.default_num_workers()
  return runner.RunConfig(
      clover_mlir_paths=tuple(_CLOVER_MLIR.value),
      dialect=_resolve_dialect(default_dialect),
      duration_secs=duration_secs,
      extra_runner_args=tuple(_EXTRA_RUNNER_ARGS.value),
      generator_config=graph_generator.GraphGeneratorConfig(
          negative_leaf_prob=_NEGATIVE_LEAF_PROB.value,
          op_filter=tuple(op.strip() for op in _OPS.value if op.strip()),
          ops_per_graph_max=_OPS_PER_GRAPH_MAX.value,
          ops_per_graph_min=_OPS_PER_GRAPH_MIN.value,
      ),
      num_graphs=num_graphs,
      num_workers=num_workers,
      report_dir=_REPORT_DIR.value,
      repro_cmd_prefix=repro_cmd_prefix,
      runner_name=_RUNNER.value,
      save_interesting_mlir_dir=_SAVE_INTERESTING_MLIR_DIR.value,
      save_positive_rejections=save_pos,
      seed=seed,
      subprocess_timeout_secs=_SUBPROCESS_TIMEOUT_SECS.value,
      synthesizer_config=z3_synthesizer.SynthesizerConfig(
          max_dim=max_dim,
          max_rank=max_rank,
          max_seq_len=None,
          max_tensor_size=max_tensor_size,
          seed=seed,
      ),
  )


def run_main(
    argv: Sequence[str],
    *,
    default_dialect: str = '',
    report_backend: runner.ReportBackend | None = None,
    repro_cmd_prefix: str = runner.DEFAULT_REPRO_CMD_PREFIX,
) -> runner.FuzzScoreboard:
  """Validates CLI arguments and runs a Clover graph fuzzing session.

  Args:
    argv: Remaining positional CLI arguments from `absl.app.run`.
    default_dialect: Fallback dialect name used when `--dialect` is unset.
    report_backend: Optional `ReportBackend` override (defaults to JSONL).
    repro_cmd_prefix: CLI command prefix embedded in saved reproducer headers.

  Returns:
    Final `runner.FuzzScoreboard` from `runner.run_fuzz_loop`.

  Raises:
    app.UsageError: If unexpected positional arguments are passed or the
      selected dialect is not registered.
  """
  if len(argv) > 1:
    raise app.UsageError(f'Unexpected positional arguments: {argv[1:]}')
  try:
    config = build_run_config(
        default_dialect=default_dialect,
        repro_cmd_prefix=repro_cmd_prefix,
    )
  except ValueError as err:
    raise app.UsageError(str(err)) from err
  registered = runner.registered_dialects()
  if not config.dialect or config.dialect not in registered:
    supported = ', '.join(registered) or '(none)'
    raise app.UsageError(
        f'Unsupported --dialect={config.dialect!r}; registered dialects:'
        f' {supported}.'
    )
  print(
      f'Clover graph fuzzer: dialect={config.dialect}'
      f' runner={config.runner_name or "default"} seed={config.seed}'
      f' num_workers={config.num_workers}',
      flush=True,
  )
  try:
    scoreboard = runner.run_fuzz_loop(config, report_backend=report_backend)
  except ValueError as err:
    raise app.UsageError(str(err)) from err
  print(runner.format_scoreboard(scoreboard), flush=True)
  return scoreboard
