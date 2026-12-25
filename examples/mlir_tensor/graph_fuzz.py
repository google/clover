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

"""CLI entry point for the upstream MLIR `tensor` multi-op graph fuzzer."""

from collections.abc import Sequence

from absl import app
from examples.mlir_tensor import tensor_adapter
from clover.testing.graph_fuzzer import cli
from clover.testing.graph_fuzzer import runner

# Rewritten on OSS export to `bazel run //examples/mlir_tensor:graph_fuzz --`.
REPRO_CMD_PREFIX = (
    'bazel run //examples/mlir_tensor:graph_fuzz --'
)

runner.register_adapter(
    'tensor', tensor_adapter.TensorAdapter, allow_override=True
)


def build_run_config() -> runner.RunConfig:
  """Constructs a `runner.RunConfig` with `tensor` dialect defaults."""
  return cli.build_run_config(
      default_dialect='tensor',
      repro_cmd_prefix=REPRO_CMD_PREFIX,
  )


def main(argv: Sequence[str]) -> None:
  """Runs the Clover multi-op MLIR `tensor` graph fuzzer."""
  cli.run_main(
      argv,
      default_dialect='tensor',
      repro_cmd_prefix=REPRO_CMD_PREFIX,
  )


if __name__ == '__main__':
  app.run(main)
