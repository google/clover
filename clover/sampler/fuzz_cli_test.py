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

"""Tests for the dialect-generic fuzz CLI."""

import json

from absl.testing import absltest
from absl.testing import parameterized
from clover.sampler import fuzz_cli

_E2E_IR = "clover/test/e2e_mlir_ops_verifiers.clover.mlir"


class ParseFuzzConfigTest(parameterized.TestCase):

  def test_empty_config_uses_defaults(self):
    cfg = fuzz_cli.parse_fuzz_config({})
    self.assertEqual(cfg.default_max_rank, fuzz_cli.DEFAULT_MAX_RANK)
    self.assertEqual(cfg.max_rank_for("x.FooOp"), fuzz_cli.DEFAULT_MAX_RANK)
    self.assertEmpty(cfg.bridge_config.constant_operand_max_ranks)
    self.assertEmpty(cfg.bridge_config.packed_output_rank_deltas)

  def test_full_config_populates_ranks_and_bridge_knobs(self):
    cfg = fuzz_cli.parse_fuzz_config({
        "default_max_rank": 5,
        "ops": {
            "x.PadOp": {"constant_operand_max_ranks": {"padding": 2}},
            "x.PackOp": {"packed_output_rank_delta": 1},
            "x.ReshapeOp": {"max_rank": 3},
        },
    })
    self.assertEqual(cfg.max_rank_for("x.ReshapeOp"), 3)
    self.assertEqual(cfg.max_rank_for("x.PadOp"), 5)
    self.assertEqual(
        dict(cfg.bridge_config.constant_operand_max_ranks),
        {("x.PadOp", "padding"): 2},
    )
    self.assertEqual(
        dict(cfg.bridge_config.packed_output_rank_deltas), {"x.PackOp": 1}
    )

  @parameterized.named_parameters(
      ("not_an_object", [], "expected a JSON object"),
      ("unknown_top_level_key", {"bounds": {}}, "unknown keys"),
      ("unknown_op_key", {"ops": {"x.FooOp": {"rank": 1}}}, "unknown keys"),
      ("negative_rank", {"ops": {"x.FooOp": {"max_rank": -1}}}, "non-negative"),
      ("bool_rank", {"default_max_rank": True}, "non-negative"),
      (
          "operand_ranks_not_object",
          {"ops": {"x.FooOp": {"constant_operand_max_ranks": [1]}}},
          "expected a JSON object",
      ),
  )
  def test_rejects_malformed_config(self, data, error_regex):
    with self.assertRaisesRegex(ValueError, error_regex):
      fuzz_cli.parse_fuzz_config(data)

  def test_load_fuzz_config_reads_filesystem_path(self):
    path = self.create_tempfile(
        content=json.dumps({"ops": {"x.FooOp": {"max_rank": 2}}})
    ).full_path
    self.assertEqual(fuzz_cli.load_fuzz_config(path).max_rank_for("x.FooOp"), 2)

  def test_load_fuzz_config_empty_path_uses_defaults(self):
    self.assertEqual(fuzz_cli.load_fuzz_config(""), fuzz_cli.FuzzConfig())


class RunFuzzCliTest(absltest.TestCase):

  def test_emits_valid_and_labeled_invalid_samples(self):
    out = fuzz_cli.run_fuzz_cli(
        [
            "fuzz",
            f"--clover_ir={_E2E_IR}",
            "--op=test.ConfinedOp",
            "--num_valid=1",
            "--num_invalid=1",
            "--seed=7",
        ],
        default_clover_ir=None,
    )
    blocks = out.split("\n\n")
    self.assertLen(blocks, 2)
    self.assertStartsWith(blocks[0], "// Valid sample 1/1 (")
    self.assertRegex(
        blocks[1], r"^// Invalid sample 1/1 \(.+\) -- violates constraint #0"
    )

  def test_unknown_op_lists_available_ops(self):
    with self.assertRaisesRegex(ValueError, r"Unknown e2e op .*available ops"):
      fuzz_cli.run_fuzz_cli(
          ["fuzz", "--op=test.DoesNotExistOp"],
          default_clover_ir=_E2E_IR,
          dialect_label="e2e",
      )

  def test_list_ops_prints_available_ops(self):
    out = fuzz_cli.run_fuzz_cli(
        ["fuzz", f"--clover_ir={_E2E_IR}", "--list_ops"],
        default_clover_ir=None,
    )
    self.assertIn("test.ConfinedOp", out)


if __name__ == "__main__":
  absltest.main()
