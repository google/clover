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

"""Unit and end-to-end smoke tests for the `mlir_tensor` graph fuzzer.

The parallel (`num_workers > 1`) smoke test lives in
`graph_fuzz_parallel_test.py` so it always runs in a fresh, single-threaded
process; see that file for details.
"""

import dataclasses
import os
import subprocess
import types

from absl.testing import absltest
from absl.testing import flagsaver
from examples.mlir_tensor import graph_fuzz
from examples.mlir_tensor import tensor_adapter
from clover.testing.graph_fuzzer import graph_generator
from clover.testing.graph_fuzzer import runner
from clover.testing.graph_fuzzer import z3_synthesizer

# `tensor.bitcast` i128 -> f128 is accepted upstream but rejected by Clover
# (`FINDINGS_TENSOR.md` #2). The two ops differ only in shape.
_MISMATCH_MLIR = """module {
  func.func @main(%arg0: tensor<2xi128>, %arg1: tensor<3xi128>) -> (tensor<2xf128>, tensor<3xf128>) {
    %0 = "tensor.bitcast"(%arg0) : (tensor<2xi128>) -> tensor<2xf128>
    %1 = "tensor.bitcast"(%arg1) : (tensor<3xi128>) -> tensor<3xf128>
    func.return %0, %1 : tensor<2xf128>, tensor<3xf128>
  }
}
"""


def _make_graph(
    mlir_text: str,
    *,
    is_negative: bool = False,
    op_names: tuple[str, ...] = ('tensor.cast',),
) -> graph_generator.GeneratedGraph:
  return graph_generator.GeneratedGraph(
      is_negative=is_negative,
      mlir_text=mlir_text,
      negative_assertion_hint='bad op' if is_negative else '',
      negative_assertion_index=0 if is_negative else None,
      negative_target_op=op_names[-1] if is_negative else '',
      num_adapters_emitted=0,
      num_ops_emitted=len(op_names),
      num_unsat_fallbacks=0,
      op_names=op_names,
      seed=1,
  )


class GraphFuzzTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._adapter = tensor_adapter.TensorAdapter()
    self._opt_spec = self._adapter.get_runner_spec('tensor-clover-opt')

  def test_tensor_clover_opt_accepts_valid_and_rejects_invalid(self):
    valid_graph = _make_graph(
        """module {
  func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<2x3xf32>) -> tensor<4x3xi32> {
    %0 = tensor.concat dim(0) %arg0, %arg1 : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<4x3xf32>
    %1 = tensor.bitcast %0 : tensor<4x3xf32> to tensor<4x3xi32>
    func.return %1 : tensor<4x3xi32>
  }
}
""",
        op_names=('tensor.concat', 'tensor.bitcast'),
    )
    ok_outcome = runner.evaluate_graph(valid_graph, self._opt_spec)
    self.assertEqual(ok_outcome.returncode, 0)
    self.assertFalse(ok_outcome.crashed)
    self.assertEmpty(ok_outcome.mismatches)

    invalid_graph = _make_graph(
        """module {
  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x3xi32> {
    %0 = "tensor.cast"(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xi32>
    func.return %0 : tensor<2x3xi32>
  }
}
""",
        is_negative=True,
        op_names=('tensor.cast',),
    )
    bad_outcome = runner.evaluate_graph(invalid_graph, self._opt_spec)
    self.assertNotEqual(bad_outcome.returncode, 0)
    self.assertFalse(bad_outcome.crashed)
    self.assertEmpty(bad_outcome.mismatches)

  def test_tensor_clover_opt_verifier_modes_and_jsonl_reporting(self):
    # `tensor.bitcast` i128 -> f128 is accepted upstream but rejected by Clover
    # (`FINDINGS_TENSOR.md` #2). Both ops trip the same Clover rule, so the
    # report must dedup them into a single mismatch.
    mismatch_graph = _make_graph(
        _MISMATCH_MLIR,
        op_names=('tensor.bitcast', 'tensor.bitcast'),
    )
    verify_spec = self._adapter.get_runner_spec('tensor-clover-verify')

    report_outcome = runner.evaluate_graph(mismatch_graph, verify_spec)
    self.assertEqual(report_outcome.returncode, 0)
    self.assertFalse(report_outcome.crashed)
    self.assertLen(report_outcome.mismatches, 1)
    mismatch = report_outcome.mismatches[0]
    self.assertEqual(mismatch.dialect, 'tensor')
    self.assertEqual(mismatch.op_name, 'tensor.bitcast')
    self.assertEqual(
        mismatch.kind, int(runner.MismatchKind.HANDWRITTEN_OK_CLOVER_ERR)
    )
    self.assertIn('are cast incompatible', mismatch.normalized_diag)
    self.assertRegex(mismatch.clover_spec_loc, r'^tensor_ops\.clover:\d+:\d+$')

    compare_spec = dataclasses.replace(
        verify_spec,
        env_vars=types.MappingProxyType(
            {'TENSOR_CLOVER_VERIFIER_MODE': 'compare'}
        ),
    )
    compare_outcome = runner.evaluate_graph(mismatch_graph, compare_spec)
    self.assertNotEqual(compare_outcome.returncode, 0)
    self.assertFalse(compare_outcome.crashed)
    self.assertIn('[CloverVerify] Verifier mismatch', compare_outcome.stderr)

    clover_spec = dataclasses.replace(
        verify_spec,
        env_vars=types.MappingProxyType(
            {'TENSOR_CLOVER_VERIFIER_MODE': 'clover'}
        ),
    )
    clover_outcome = runner.evaluate_graph(mismatch_graph, clover_spec)
    self.assertNotEqual(clover_outcome.returncode, 0)
    self.assertFalse(clover_outcome.crashed)

    existing_spec = dataclasses.replace(
        verify_spec,
        env_vars=types.MappingProxyType(
            {'TENSOR_CLOVER_VERIFIER_MODE': 'existing'}
        ),
    )
    existing_outcome = runner.evaluate_graph(mismatch_graph, existing_spec)
    self.assertEqual(existing_outcome.returncode, 0)

    bad_mode_spec = dataclasses.replace(
        verify_spec,
        env_vars=types.MappingProxyType(
            {'TENSOR_CLOVER_VERIFIER_MODE': 'bogus'}
        ),
    )
    bad_mode_outcome = runner.evaluate_graph(mismatch_graph, bad_mode_spec)
    self.assertNotEqual(bad_mode_outcome.returncode, 0)
    self.assertIn('Invalid clover verifier mode', bad_mode_outcome.stderr)

  def test_tensor_clover_opt_retries_failed_report_writes(self):
    # Opening a report file in a missing directory always fails. A failed write
    # must not mark the mismatch as seen, so the second (deduplicated)
    # occurrence tries to write again instead of being silently dropped.
    missing_dir = os.path.join(self.create_tempdir().full_path, 'missing')
    verify_spec = self._adapter.get_runner_spec('tensor-clover-verify')
    env = dict(os.environ)
    env.update(verify_spec.env_vars)
    env['CLOVER_VERIFIER_REPORT_DIR'] = missing_dir
    result = subprocess.run(
        [
            runner.resolve_binary_path(verify_spec.binary_resource_path),
            *verify_spec.base_args,
        ],
        input=_MISMATCH_MLIR,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    self.assertEqual(result.returncode, 0, msg=result.stderr)
    self.assertEqual(
        result.stderr.count('[CloverVerify] Failed to open report file'),
        2,
        msg=result.stderr,
    )

  def test_run_fuzz_loop_positive_sequential(self):
    report_dir = self.create_tempdir('reports_w1').full_path
    repro_dir = self.create_tempdir('repros_w1').full_path
    scoreboard = runner.run_fuzz_loop(
        runner.RunConfig(
            dialect='tensor',
            generator_config=graph_generator.GraphGeneratorConfig(
                negative_leaf_prob=0.0,
                ops_per_graph_max=8,
                ops_per_graph_min=5,
            ),
            num_graphs=4,
            num_workers=1,
            report_dir=report_dir,
            runner_name='tensor-clover-opt',
            save_interesting_mlir_dir=repro_dir,
            seed=42,
            synthesizer_config=z3_synthesizer.SynthesizerConfig(seed=42),
        )
    )
    self.assertEqual(scoreboard.graphs_run, 4)
    self.assertEqual(scoreboard.positive_graphs, 4)
    self.assertEqual(scoreboard.negative_graphs, 0)
    self.assertEqual(scoreboard.compiler_crashes, 0)
    self.assertEqual(scoreboard.positive_rejections, 0)
    self.assertEqual(scoreboard.unique_mismatches_found, 0)
    self.assertGreaterEqual(scoreboard.ops_emitted, 20)
    self.assertGreater(scoreboard.adapters_emitted, 0)

  def test_run_fuzz_loop_negative_leaves_and_verify_preset(self):
    # Exclude `tensor.concat` here because upstream `ConcatOp::verify()`
    # reads out of bounds on negative `dim` (`FINDINGS_TENSOR.md` #1).
    scoreboard = runner.run_fuzz_loop(
        runner.RunConfig(
            dialect='tensor',
            generator_config=graph_generator.GraphGeneratorConfig(
                negative_leaf_prob=1.0,
                op_filter=('tensor.bitcast', 'tensor.cast', 'tensor.reshape'),
                ops_per_graph_max=5,
                ops_per_graph_min=4,
            ),
            num_graphs=3,
            runner_name='tensor-clover-verify',
            seed=99,
            synthesizer_config=z3_synthesizer.SynthesizerConfig(seed=99),
        )
    )
    self.assertEqual(scoreboard.graphs_run, 3)
    self.assertEqual(scoreboard.negative_graphs, 3)
    self.assertEqual(scoreboard.compiler_crashes, 0)
    self.assertEqual(scoreboard.unique_mismatches_found, 0)

  def test_cli_build_run_config_uses_tensor_defaults(self):
    with flagsaver.flagsaver(num_graphs=2, seed=123):
      cfg = graph_fuzz.build_run_config()
    self.assertEqual(cfg.dialect, 'tensor')
    self.assertEqual(cfg.num_graphs, 2)
    self.assertEqual(cfg.seed, 123)
    self.assertEqual(cfg.repro_cmd_prefix, graph_fuzz.REPRO_CMD_PREFIX)
    # Saved reproducer headers must name this example's `:graph_fuzz` target.
    self.assertRegex(
        cfg.repro_cmd_prefix, r' run //\S*examples/mlir_tensor:graph_fuzz --$'
    )


if __name__ == '__main__':
  absltest.main()
