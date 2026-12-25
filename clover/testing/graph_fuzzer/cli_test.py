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

"""Unit tests for the dialect-agnostic `cli` flag and config layer."""

import contextlib
import io
from unittest import mock

from absl import app
from absl import flags
from absl.testing import absltest
from absl.testing import flagsaver
from clover.testing.graph_fuzzer import cli
from clover.testing.graph_fuzzer import runner
from clover.testing.graph_fuzzer import test_helpers


class CliTest(absltest.TestCase):

  def test_defaults_to_ten_graphs_and_random_seed_when_unset(self):
    with flagsaver.flagsaver(num_graphs=0, duration_secs=0.0, seed=None):
      cfg = cli.build_run_config(default_dialect='test')
    self.assertEqual(cfg.dialect, 'test')
    self.assertEqual(cfg.num_graphs, 10)
    self.assertEqual(cfg.num_workers, runner.default_num_workers())
    self.assertGreaterEqual(cfg.num_workers, 1)
    self.assertIsNone(cfg.save_positive_rejections)
    self.assertGreaterEqual(cfg.seed, 0)
    self.assertLess(cfg.seed, cli.DEFAULT_RANDOM_SEED_UPPER_BOUND)
    self.assertEqual(cfg.resolved_synthesizer_config().seed, cfg.seed)
    self.assertIsNone(cfg.resolved_synthesizer_config().max_tensor_size)
    self.assertEqual(
        cfg.resolved_synthesizer_config().resolved_max_tensor_size, 4096
    )

  def test_auto_scales_max_tensor_size_with_max_dim(self):
    with flagsaver.flagsaver(
        dialect='custom',
        num_graphs=2,
        num_workers=4,
        max_dim=16,
        max_rank=4,
        max_tensor_size=0,
        ops=[' test.shape ', '', 'PadOp'],
        save_positive_rejections='false',
        seed=123,
    ):
      cfg = cli.build_run_config(
          default_dialect='ignored', repro_cmd_prefix='bazel run //my:fuzz --'
      )
    self.assertEqual(cfg.dialect, 'custom')
    self.assertEqual(cfg.repro_cmd_prefix, 'bazel run //my:fuzz --')
    self.assertEqual(cfg.num_graphs, 2)
    self.assertEqual(cfg.num_workers, 4)
    self.assertFalse(cfg.save_positive_rejections)
    self.assertEqual(cfg.generator_config.op_filter, ('test.shape', 'PadOp'))
    synth_cfg = cfg.resolved_synthesizer_config()
    self.assertEqual(synth_cfg.max_dim, 16)
    self.assertIsNone(synth_cfg.max_tensor_size)
    self.assertEqual(synth_cfg.resolved_max_tensor_size, 16**4)
    self.assertEqual(synth_cfg.seed, 123)

  def test_explicit_max_tensor_size_override_and_max_rank_leaves_seq_len_unset(
      self,
  ):
    with flagsaver.flagsaver(num_graphs=1, max_rank=6, max_tensor_size=512):
      cfg = cli.build_run_config()
    synth_cfg = cfg.resolved_synthesizer_config()
    self.assertEqual(synth_cfg.max_rank, 6)
    self.assertIsNone(synth_cfg.max_seq_len)
    self.assertEqual(synth_cfg.max_tensor_size, 512)
    self.assertEqual(synth_cfg.resolved_max_tensor_size, 512)

  def test_sole_registered_dialect_is_used_when_flag_and_default_empty(self):
    saved = dict(runner._DIALECT_ADAPTER_FACTORIES)
    runner._DIALECT_ADAPTER_FACTORIES.clear()
    self.addCleanup(
        lambda: (
            runner._DIALECT_ADAPTER_FACTORIES.clear(),
            runner._DIALECT_ADAPTER_FACTORIES.update(saved),
        )
    )
    runner.register_adapter('solo', test_helpers.TestDialectAdapter)
    with flagsaver.flagsaver(dialect='', num_graphs=1):
      cfg = cli.build_run_config()
    self.assertEqual(cfg.dialect, 'solo')

  def test_explicit_64bit_seed_propagates_to_synthesizer_config(self):
    wide_seed = cli.DEFAULT_RANDOM_SEED_UPPER_BOUND + 987654321
    with flagsaver.flagsaver(num_graphs=1, seed=wide_seed):
      cfg = cli.build_run_config(default_dialect='test')
    self.assertEqual(cfg.seed, wide_seed)
    self.assertEqual(cfg.resolved_synthesizer_config().seed, wide_seed)

  def test_num_workers_auto_and_explicit_single_worker(self):
    with (
        mock.patch.object(
            runner, 'default_num_workers', autospec=True, return_value=6
        ) as mock_default,
        flagsaver.flagsaver(num_graphs=2, num_workers=0),
    ):
      auto_cfg = cli.build_run_config(default_dialect='test')
    self.assertEqual(auto_cfg.num_workers, 6)
    mock_default.assert_called_once()

    with (
        mock.patch.object(
            runner, 'default_num_workers', autospec=True, return_value=6
        ) as mock_default,
        flagsaver.flagsaver(num_graphs=2, num_workers=1),
    ):
      seq_cfg = cli.build_run_config(default_dialect='test')
    self.assertEqual(seq_cfg.num_workers, 1)
    mock_default.assert_not_called()

  def test_run_main_rejects_positional_args_and_unknown_dialect(self):
    with self.assertRaisesRegex(app.UsageError, 'Unexpected positional'):
      cli.run_main(['prog', 'extra_arg'])
    with flagsaver.flagsaver(dialect='unknown_dialect', num_graphs=1):
      with self.assertRaisesRegex(app.UsageError, 'Unsupported --dialect'):
        cli.run_main(['prog'])

  def test_run_main_dispatches_to_run_fuzz_loop(self):
    expected = runner.FuzzScoreboard(
        adapters_emitted=0,
        compiler_crashes=0,
        elapsed_secs=0.0,
        graphs_run=1,
        handwritten_err_clover_ok=0,
        handwritten_ok_clover_err=0,
        negative_graphs=0,
        ops_emitted=0,
        positive_graphs=1,
        positive_rejections=0,
        unique_mismatches_found=0,
        z3_unsat_fallbacks=0,
    )
    buf = io.StringIO()
    with (
        mock.patch.object(
            runner, 'registered_dialects', return_value=('test',)
        ),
        mock.patch.object(
            runner, 'run_fuzz_loop', return_value=expected
        ) as mock_loop,
        flagsaver.flagsaver(dialect='test', num_graphs=1, seed=7),
        contextlib.redirect_stdout(buf),
    ):
      result = cli.run_main(['prog'])
    self.assertIs(result, expected)
    mock_loop.assert_called_once()
    called_cfg = mock_loop.call_args.args[0]
    self.assertEqual(called_cfg.dialect, 'test')
    self.assertEqual(called_cfg.seed, 7)
    self.assertIn('seed=7', buf.getvalue())
    self.assertIn('graphs_run', buf.getvalue())
    self.assertIn('--num_graphs', flags.FLAGS.main_module_help())


if __name__ == '__main__':
  absltest.main()
