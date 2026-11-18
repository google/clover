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

"""Generates valid and invalid TFLite fuzz samples from Clover verifiers.

Thin wrapper over the generic `sampler:fuzz` CLI (`fuzz_cli`) that
binds the compiled TFL Clover IR and `tfl_fuzz_config.json`.
"""

from collections.abc import Sequence

from clover.sampler import fuzz_cli

CLOVER_IR = "examples/tfl/tfl_verifiers.clover.mlir"
FUZZ_CONFIG = "examples/tfl/tfl_fuzz_config.json"
_DIALECT_LABEL = "TFL"
_OP_EXAMPLE = "'tfl.pad' or 'tfl.PadOp'"


def load_config() -> fuzz_cli.FuzzConfig:
  """Loads the TFL fuzz config (rank caps and `mlir_bridge` knobs)."""
  return fuzz_cli.load_fuzz_config(FUZZ_CONFIG)


def resolve_tfl_op(clover_ir_text: str, op_arg: str) -> str:
  """Resolves `'tfl.pad'`, `'tfl.PadOp'`, or `'PadOp'` to `'tfl.PadOp'`."""
  return fuzz_cli.resolve_op(
      clover_ir_text, op_arg, dialect_label=_DIALECT_LABEL
  )


def run_cli(argv: Sequence[str]) -> str:
  """Parses `argv` on an isolated `FlagValues` and returns rendered MLIR."""
  return fuzz_cli.run_fuzz_cli(
      argv,
      default_clover_ir=CLOVER_IR,
      default_config=FUZZ_CONFIG,
      dialect_label=_DIALECT_LABEL,
      op_example=_OP_EXAMPLE,
  )


if __name__ == "__main__":
  fuzz_cli.run_fuzz_main(
      default_clover_ir=CLOVER_IR,
      default_config=FUZZ_CONFIG,
      dialect_label=_DIALECT_LABEL,
      op_example=_OP_EXAMPLE,
  )
