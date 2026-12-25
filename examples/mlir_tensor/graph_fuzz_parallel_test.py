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

"""Parallel (`num_workers > 1`) smoke test for the `mlir_tensor` graph fuzzer.

On runtimes without a standalone Python executable for `multiprocessing`'s
`spawn` start method (embedded-Python binaries), `worker_pool` falls back to
POSIX `fork()`. Once `Z3OpSynthesizer` initializes in-process, Z3's native
threads make later `fork()` calls in the same process deadlock-prone. This test
therefore lives in its own `py_test` target (and must stay the only test in this
file) so it always starts from a fresh, single-threaded process, matching CLI
`--num_workers > 1` startup. `graph_fuzz` is imported only for its side effect
of registering the `tensor` adapter.
"""

from absl.testing import absltest
from examples.mlir_tensor import graph_fuzz  # pylint: disable=unused-import
from clover.testing.graph_fuzzer import graph_generator
from clover.testing.graph_fuzzer import runner
from clover.testing.graph_fuzzer import z3_synthesizer


class GraphFuzzParallelTest(absltest.TestCase):

  def test_run_fuzz_loop_parallel_positive(self):
    report_dir = self.create_tempdir('reports_w2').full_path
    repro_dir = self.create_tempdir('repros_w2').full_path
    scoreboard = runner.run_fuzz_loop(
        runner.RunConfig(
            dialect='tensor',
            generator_config=graph_generator.GraphGeneratorConfig(
                negative_leaf_prob=0.0,
                ops_per_graph_max=6,
                ops_per_graph_min=4,
            ),
            num_graphs=2,
            num_workers=2,
            report_dir=report_dir,
            runner_name='tensor-clover-opt',
            save_interesting_mlir_dir=repro_dir,
            seed=42,
            synthesizer_config=z3_synthesizer.SynthesizerConfig(seed=42),
        )
    )
    self.assertEqual(scoreboard.graphs_run, 2)
    self.assertEqual(scoreboard.positive_graphs, 2)
    self.assertEqual(scoreboard.negative_graphs, 0)
    self.assertEqual(scoreboard.compiler_crashes, 0)
    self.assertEqual(scoreboard.positive_rejections, 0)
    self.assertEqual(scoreboard.unique_mismatches_found, 0)
    self.assertGreaterEqual(scoreboard.ops_emitted, 8)


if __name__ == '__main__':
  absltest.main()
