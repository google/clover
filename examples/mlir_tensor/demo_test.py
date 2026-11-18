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

"""End-to-end tests for the `examples/mlir_tensor:fuzz` demo."""

from absl.testing import absltest
from absl.testing import parameterized
from examples.mlir_tensor import fuzz
from mlir import ir


def _split_blocks(rendered: str) -> tuple[list[str], list[str]]:
  valid_blocks: list[str] = []
  invalid_blocks: list[str] = []
  for block in rendered.strip().split("\n\n"):
    if block.startswith("// Valid sample "):
      valid_blocks.append(block)
    elif block.startswith("// Invalid sample "):
      invalid_blocks.append(block)
  return valid_blocks, invalid_blocks


class DemoTest(parameterized.TestCase):

  # Keep this smoke test fast: two cheap ops, a few samples each. Exhaustive
  # per-op coverage lives in `tensor_ops_z3_test` and `tensor_ops_diff_test`.
  @parameterized.parameters(
      ("tensor.bitcast",),
      ("tensor.cast",),
  )
  def test_fuzz_emits_valid_and_labeled_invalid_mlir(self, op_name: str):
    out = fuzz.run_cli([
        "fuzz",
        f"--op={op_name}",
        "--num_valid=2",
        "--num_invalid=2",
        "--seed=42",
    ])
    valid_blocks, invalid_blocks = _split_blocks(out)
    self.assertLen(valid_blocks, 2)
    self.assertLen(invalid_blocks, 2)

    ctx = ir.Context()
    ctx.load_all_available_dialects()
    with ctx, ir.Location.unknown():
      for block in valid_blocks:
        _, mlir_src = block.split("\n", 1)
        mod = ir.Module.parse(mlir_src, ctx)
        self.assertTrue(mod.operation.verify())

      for block in invalid_blocks:
        header, mlir_src = block.split("\n", 1)
        self.assertIn("-- violates constraint #", header)
        self.assertIn(f'"{op_name}"', mlir_src)

  def test_unknown_op_raises_helpful_error(self):
    with self.assertRaisesRegex(ValueError, "Unknown tensor op"):
      fuzz.run_cli(["fuzz", "--op=tensor.does_not_exist"])


if __name__ == "__main__":
  absltest.main()
