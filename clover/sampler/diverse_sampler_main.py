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

"""Command-line entry point for the Clover diverse input sampler."""

from collections.abc import Callable, Mapping, Sequence
import sys

from absl import app
from absl import flags
from clover import clover_dialect
from clover import utils
from clover.sampler import negative_sampler
from clover.sampler import sampler
from clover.sampler import schema as schema_lib
from clover.testing import mlir_bridge
from clover.z3_emitter import bounds as z3_bounds
from clover.z3_emitter import z3_emitter_lib
from mlir import ir

FallbackBoundsFn = Callable[
    [str, str, sampler.SamplerConfig], Mapping[str, int]
]

_DEFAULT_NUM_SAMPLES = 10

_CLOVER_IR_FILE = flags.DEFINE_string(
    'clover_ir_file', None, 'Input Clover MLIR file path.'
)
_GUARD_CHECK_RLIMIT = flags.DEFINE_integer(
    'guard_check_rlimit',
    sampler.DEFAULT_GUARD_CHECK_RLIMIT,
    'Deterministic Z3 rlimit for bucket-pruning guard checks.',
    lower_bound=0,
)
_GUARD_CHECK_TIMEOUT_MS = flags.DEFINE_integer(
    'guard_check_timeout_ms',
    sampler.DEFAULT_GUARD_CHECK_TIMEOUT_MS,
    'Z3 timeout in milliseconds for bucket-pruning guard checks.',
    lower_bound=0,
)
_LIST_OPS = flags.DEFINE_bool(
    'list_ops',
    False,
    'If true, list all verified operations in --clover_ir_file and exit.',
)
_MAX_ATTEMPTS_MULTIPLIER = flags.DEFINE_integer(
    'max_attempts_multiplier',
    sampler.DEFAULT_MAX_ATTEMPTS_MULTIPLIER,
    'Multiplier on num_samples for maximum solver attempts (attempts/sample).',
    lower_bound=1,
)
_MAX_DIM = flags.DEFINE_integer(
    'max_dim',
    schema_lib.DEFAULT_MAX_DIM,
    'Upper bound on static tensor dimensions (<= 0 disables the cap).',
)
_MAX_RANK = flags.DEFINE_integer(
    'max_rank',
    schema_lib.DEFAULT_MAX_RANK,
    'Evaluation-time maximum tensor rank.',
    lower_bound=0,
)
_MAX_RELAX_STEPS = flags.DEFINE_integer(
    'max_relax_steps',
    sampler.DEFAULT_MAX_RELAX_STEPS,
    'Maximum unsat-core relaxation steps per solver attempt (steps).',
    lower_bound=0,
)
_MAX_SEQ_LEN = flags.DEFINE_integer(
    'max_seq_len',
    schema_lib.DEFAULT_MAX_SEQ_LEN,
    'Evaluation-time maximum sequence length.',
    lower_bound=0,
)
_MAX_TENSOR_SIZE = flags.DEFINE_integer(
    'max_tensor_size',
    None,
    'Optional cap on static tensor element count.',
    lower_bound=1,
)
_MIN_DIM = flags.DEFINE_integer(
    'min_dim', None, 'Optional lower bound on static tensor dimensions.'
)
_NEGATIVE = flags.DEFINE_bool(
    'negative',
    False,
    'Synthesize verifier-violating negative samples instead of valid samples.',
)
_NUM_SAMPLES = flags.DEFINE_integer(
    'num_samples',
    _DEFAULT_NUM_SAMPLES,
    'Number of samples to generate.',
    lower_bound=0,
)
_OP_NAME = flags.DEFINE_string(
    'op_name',
    None,
    'Target Clover operation name (struct name, MLIR mnemonic, or short name).',
)
_OUTPUT_JSONL = flags.DEFINE_string(
    'output_jsonl', '', 'Optional path for JSONL output; stdout if empty.'
)
_OUTPUT_MLIR_JSONL = flags.DEFINE_string(
    'output_mlir_jsonl',
    '',
    'Optional path for dialect-generic MLIR spec JSONL output.',
)
_REQUIRE_STATIC_SHAPES = flags.DEFINE_bool(
    'require_static_shapes', False, 'Require ranked static tensor shapes.'
)
_SEED = flags.DEFINE_integer(
    'seed',
    sampler.DEFAULT_SEED,
    'Random seed for reproducible sampling. Reproducible within a process;'
    ' see DESIGN.md for cross-process caveats.',
)
_SOLVER_RLIMIT = flags.DEFINE_integer(
    'solver_rlimit',
    sampler.DEFAULT_SOLVER_RLIMIT,
    'Deterministic Z3 rlimit per solver check.',
    lower_bound=0,
)
_SOLVER_TIMEOUT_MS = flags.DEFINE_integer(
    'solver_timeout_ms',
    sampler.DEFAULT_SOLVER_TIMEOUT_MS,
    'Z3 solver timeout in milliseconds per check.',
    lower_bound=0,
)
_Z3_BOUND = flags.DEFINE_multi_string(
    'z3_bound',
    [],
    'Repeatable evaluation-time Z3 bound (<key>=<non-negative int>).',
)


def config_from_flags() -> sampler.SamplerConfig:
  """Builds and returns a `SamplerConfig` from command-line flags."""
  return sampler.SamplerConfig(
      guard_check_rlimit=_GUARD_CHECK_RLIMIT.value,
      guard_check_timeout_ms=_GUARD_CHECK_TIMEOUT_MS.value,
      max_attempts_multiplier=_MAX_ATTEMPTS_MULTIPLIER.value,
      max_dim=sampler.resolve_max_dim(_MAX_DIM.value),
      max_rank=_MAX_RANK.value,
      max_relax_steps=_MAX_RELAX_STEPS.value,
      max_seq_len=_MAX_SEQ_LEN.value,
      max_tensor_size=_MAX_TENSOR_SIZE.value,
      min_dim=_MIN_DIM.value,
      seed=_SEED.value,
      solver_rlimit=_SOLVER_RLIMIT.value,
      solver_timeout_ms=_SOLVER_TIMEOUT_MS.value,
      static_shapes_only=_REQUIRE_STATIC_SHAPES.value,
  )


def main(argv: Sequence[str]) -> None:
  """Runs the Clover diverse input sampler CLI and writes JSONL output."""
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  if _LIST_OPS.value:
    if not _CLOVER_IR_FILE.value:
      raise app.UsageError('--clover_ir_file is required.')
    ir_path = utils.resolve_cli_path(_CLOVER_IR_FILE.value)
    with open(ir_path, 'r', encoding='utf-8') as ir_file:
      clover_ir_text = ir_file.read()
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
      mod = ir.Module.parse(clover_ir_text, ctx)
      for base_op, mlir_name in z3_emitter_lib.list_verifier_ops(mod):
        print(f'{base_op} ({mlir_name})' if mlir_name else base_op)
    return
  run_from_flags()


def run_from_flags(
    *,
    fallback_bounds_fn: FallbackBoundsFn | None = None,
    suppress_stdout: bool = False,
) -> tuple[str, sampler.SamplingSuiteBase]:
  """Samples an operation from CLI flags and writes configured outputs."""
  if not _CLOVER_IR_FILE.value or not _OP_NAME.value:
    raise app.UsageError('--clover_ir_file and --op_name are required.')
  try:
    explicit_bounds = z3_bounds.parse_bound_flags(_Z3_BOUND.value)
  except ValueError as exc:
    raise app.UsageError(str(exc)) from exc
  ir_path = utils.resolve_cli_path(_CLOVER_IR_FILE.value)
  with open(ir_path, 'r', encoding='utf-8') as ir_file:
    clover_ir_text = ir_file.read()
  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown():
    mod = ir.Module.parse(clover_ir_text, ctx)
    op_name = z3_emitter_lib.resolve_verifier_op_name(mod, _OP_NAME.value)
  config = config_from_flags()
  merged_bounds = dict(explicit_bounds)
  if fallback_bounds_fn is not None:
    merged_bounds = (
        dict(fallback_bounds_fn(clover_ir_text, op_name, config))
        | merged_bounds
    )
  bounds = merged_bounds or None
  suite: sampler.SamplingSuiteBase
  if _NEGATIVE.value:
    suite = negative_sampler.load_and_sample_invalid_op(
        clover_ir_text,
        op_name,
        _NUM_SAMPLES.value,
        config=config,
        bounds=bounds,
    )
  else:
    suite = sampler.load_and_sample_op(
        clover_ir_text,
        op_name,
        _NUM_SAMPLES.value,
        config=config,
        bounds=bounds,
    )
  jsonl_output = sampler.results_to_jsonl(suite)
  if _OUTPUT_JSONL.value:
    out_path = utils.resolve_cli_output_path(_OUTPUT_JSONL.value)
    with open(out_path, 'w', encoding='utf-8') as out_file:
      out_file.write(f'{jsonl_output}\n' if jsonl_output else '')
  elif not _OUTPUT_MLIR_JSONL.value and not suppress_stdout and jsonl_output:
    print(jsonl_output)
  if _OUTPUT_MLIR_JSONL.value:
    mlir_specs = mlir_bridge.suite_to_mlir_specs(clover_ir_text, suite)
    mlir_jsonl = mlir_bridge.specs_to_jsonl(mlir_specs)
    mlir_out_path = utils.resolve_cli_output_path(_OUTPUT_MLIR_JSONL.value)
    with open(mlir_out_path, 'w', encoding='utf-8') as mlir_file:
      mlir_file.write(f'{mlir_jsonl}\n' if mlir_jsonl else '')
  return clover_ir_text, suite


if __name__ == '__main__':
  flags.mark_flag_as_required('clover_ir_file')
  try:
    app.run(main)
  except (OSError, ValueError, ir.MLIRError) as e:
    sys.stderr.write(f'error: {e}\n')
    sys.exit(1)
