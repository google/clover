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

"""Simple driver for the Z3 emitter library.

Unlike the C++ emitter, the Z3 emitter is usually called in-process to generate
fuzzer inputs one-at-a-time. Still, for development, testing, and probably
other purposes, it's handy to have a driver that can do this on the command
line (and print the results to the terminal).
"""

from collections.abc import Sequence
import sys

from absl import app
from absl import flags
from clover import clover_dialect
from clover import utils
from clover.z3_emitter import bounds as z3_bounds
from clover.z3_emitter import z3_emitter_lib
from mlir import ir

_INPUT_FILE = flags.DEFINE_string(
    'input_file',
    None,
    'The input [Clover IR] file to convert.',
    required=True,
)

_LIST_OPS = flags.DEFINE_bool(
    'list_ops',
    False,
    'If true, list all verified operations in --input_file and exit.',
    required=False,
)

_LIST_REQUIRED_BOUNDS = flags.DEFINE_bool(
    'list_required_bounds',
    False,
    'If true, print the evaluation-time loop bounds required by the target '
    'operation and exit without generating samples.',
    required=False,
)

_NUM_SAMPLES = flags.DEFINE_integer(
    'num_samples',
    1,
    'The number of samples to generate.',
    lower_bound=0,
    required=False,
)

_OP_NAME = flags.DEFINE_string(
    'op_name',
    None,
    'Target operation name (Clover struct name like tensor.ConcatOp, MLIR '
    'mnemonic like tensor.concat, or short name like ConcatOp).',
    required=False,
)

_Z3_BOUND = flags.DEFINE_multi_string(
    'z3_bound',
    [],
    'Repeatable <key>=<int> evaluation-time upper bound on a tensor rank '
    "(e.g. 'len(input.shape)=6'), tensor dimension extent or sequence element "
    "(e.g. 'max(input.shape)=64', 'max(block_size)=8'), sequence attribute "
    "length (e.g. 'len(block_size)=2'), integer attribute (e.g. axis=3), or "
    'runtime loop trip count (e.g. prelu:42=4).',
    required=False,
)


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')

  if not _LIST_OPS.value and not _OP_NAME.value:
    raise app.UsageError('--op_name is required unless --list_ops is set.')

  bounds = z3_bounds.parse_bound_flags(_Z3_BOUND.value)

  input_path = utils.resolve_cli_path(_INPUT_FILE.value)
  with open(input_path, 'r', encoding='utf-8') as f:
    ir_code = f.read()

  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown():
    ir_module = ir.Module.parse(ir_code, ctx)

    if _LIST_OPS.value:
      for base_op, mlir_name in z3_emitter_lib.list_verifier_ops(ir_module):
        if mlir_name:
          print(f'{base_op} ({mlir_name})')
        else:
          print(base_op)
      return

    op_arg = _OP_NAME.value
    if not op_arg:
      raise app.UsageError('--op_name is required unless --list_ops is set.')
    op_name = z3_emitter_lib.resolve_verifier_op_name(ir_module, op_arg)
    if _LIST_REQUIRED_BOUNDS.value:
      req_bounds = z3_emitter_lib.list_required_bounds(ir_module, op_name)
      print(
          z3_bounds.format_required_bounds_report(req_bounds, op_name=op_name)
      )
      return

    z3_input_generator = z3_emitter_lib.Z3InputGenerator(
        ir_module, op_name, bounds=bounds
    )
    for i in range(_NUM_SAMPLES.value):
      try:
        sample = z3_input_generator.next()
      except StopIteration:
        sys.stderr.write(
            f'Generated {i}/{_NUM_SAMPLES.value} distinct samples for'
            f' {op_name} (no more satisfying models).\n'
        )
        break
      print(f'Sample {i}: {sample}')


if __name__ == '__main__':
  try:
    app.run(main)
  except (OSError, ValueError, ir.MLIRError) as e:
    sys.stderr.write(f'error: {e}\n')
    sys.exit(1)
