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

"""Unit tests for the dialect-agnostic `runner` module."""

from collections.abc import Mapping, Sequence
import json
import os
import pathlib
import re
import time

from absl.testing import absltest
from absl.testing import parameterized
from clover.testing.graph_fuzzer import graph_generator
from clover.testing.graph_fuzzer import runner
from clover.testing.graph_fuzzer import test_helpers
from clover.testing.graph_fuzzer import z3_synthesizer


def _parallel_ok_exec(
    cmd: Sequence[str],
    env: Mapping[str, str],
    stdin_text: str | None,
    timeout_secs: float,
) -> runner.SubprocessResult:
  """Picklable fake runner succeeding and writing a shared mismatch."""
  del cmd, stdin_text, timeout_secs
  _write_jsonl_mismatch(
      env[runner.DEFAULT_REPORT_DIR_ENV_VAR],
      op_name='test.shape',
      kind=runner.MismatchKind.HANDWRITTEN_OK_CLOVER_ERR,
      normalized_diag='shared cross-worker mismatch',
      spec_loc='e2e_ops.clover:10:1',
  )
  return runner.SubprocessResult(
      returncode=0, stderr=f'pid={os.getpid()}', stdout=''
  )


def _parallel_crash_exec(
    cmd: Sequence[str],
    env: Mapping[str, str],
    stdin_text: str | None,
    timeout_secs: float,
) -> runner.SubprocessResult:
  """Picklable fake subprocess runner simulating a crash on every graph."""
  del cmd, env, stdin_text, timeout_secs
  return runner.SubprocessResult(
      returncode=-11, stderr=f'Stack dump:\npid={os.getpid()}', stdout=''
  )


def _parallel_fast_ok_exec(
    cmd: Sequence[str],
    env: Mapping[str, str],
    stdin_text: str | None,
    timeout_secs: float,
) -> runner.SubprocessResult:
  """Picklable fake subprocess runner succeeding immediately without sleep."""
  del cmd, env, stdin_text, timeout_secs
  return runner.SubprocessResult(returncode=0, stderr='', stdout='')


def _parallel_os_exit_exec(
    cmd: Sequence[str],
    env: Mapping[str, str],
    stdin_text: str | None,
    timeout_secs: float,
) -> runner.SubprocessResult:
  """Picklable fake subprocess runner that aborts the worker via os._exit."""
  del cmd, env, stdin_text, timeout_secs
  os._exit(1)  # pylint: disable=protected-access  # Simulate native crash.


def _parallel_raising_exec(
    cmd: Sequence[str],
    env: Mapping[str, str],
    stdin_text: str | None,
    timeout_secs: float,
) -> runner.SubprocessResult:
  """Picklable fake subprocess runner that raises an unhandled exception."""
  del cmd, env, stdin_text, timeout_secs
  raise RuntimeError('simulated worker failure')


def _parallel_custom_report_exec(
    cmd: Sequence[str],
    env: Mapping[str, str],
    stdin_text: str | None,
    timeout_secs: float,
) -> runner.SubprocessResult:
  """Picklable fake runner writing a custom marker for parent-only parsing."""
  del cmd, stdin_text, timeout_secs
  report_dir = env['CUSTOM_REPORT_DIR']
  pathlib.Path(os.path.join(report_dir, 'custom.marker')).write_text(
      f'pid={os.getpid()}', encoding='utf-8'
  )
  return runner.SubprocessResult(returncode=0, stderr='', stdout='')


def _make_graph(
    *, seed: int = 1, is_negative: bool = False
) -> graph_generator.GeneratedGraph:
  return graph_generator.GeneratedGraph(
      is_negative=is_negative,
      mlir_text=(
          'module {\n'
          '  func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {\n'
          '    func.return %arg0 : tensor<2xf32>\n'
          '  }\n'
          '}\n'
      ),
      negative_assertion_hint='bad dim' if is_negative else '',
      negative_assertion_index=0 if is_negative else None,
      negative_target_op='test.shape' if is_negative else '',
      num_adapters_emitted=1,
      num_ops_emitted=3,
      num_unsat_fallbacks=1,
      op_names=('test.shape', 'test.pad', 'test.slice_shape'),
      seed=seed,
  )


def _write_jsonl_mismatch(
    report_dir: str,
    *,
    op_name: str,
    kind: runner.MismatchKind,
    normalized_diag: str,
    spec_loc: str,
) -> None:
  out_path = os.path.join(report_dir, 'clover_verifier_report.1234.jsonl')
  row = {
      'clover_spec_loc': spec_loc,
      'dialect': 'test',
      'kind': int(kind),
      'normalized_diag': normalized_diag,
      'op_name': op_name,
  }
  with open(out_path, 'a', encoding='utf-8') as report_file:
    report_file.write(json.dumps(row) + '\n')


class RunnerTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self._adapter = test_helpers.TestDialectAdapter()
    self._stdin_spec = self._adapter.get_runner_spec('stdin-opt')
    self._file_spec = self._adapter.get_runner_spec('file-runner')

  def test_register_and_create_adapter(self):
    with self.assertRaisesRegex(ValueError, 'non-empty'):
      runner.register_adapter('', test_helpers.TestDialectAdapter)
    with self.assertRaisesRegex(ValueError, 'Unsupported dialect'):
      runner.create_adapter('nonexistent_dialect')
    self.addCleanup(
        runner._DIALECT_ADAPTER_FACTORIES.pop, 'oss_test_dialect', None
    )
    runner.register_adapter('oss_test_dialect', test_helpers.TestDialectAdapter)
    self.assertIn('oss_test_dialect', runner.registered_dialects())
    self.assertIsInstance(
        runner.create_adapter('oss_test_dialect'),
        test_helpers.TestDialectAdapter,
    )
    with self.assertRaisesRegex(ValueError, 'already registered'):
      runner.register_adapter(
          'oss_test_dialect', test_helpers.TestDialectAdapter
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='signal_segv',
          result=runner.SubprocessResult(returncode=-11, stderr='', stdout=''),
          expected=True,
      ),
      dict(
          testcase_name='shell_signal_abrt',
          result=runner.SubprocessResult(returncode=134, stderr='', stdout=''),
          expected=True,
      ),
      dict(
          testcase_name='timeout',
          result=runner.SubprocessResult(
              returncode=-1, stderr='', stdout='', timed_out=True
          ),
          expected=True,
      ),
      dict(
          testcase_name='llvm_fatal_stderr',
          result=runner.SubprocessResult(
              returncode=1, stderr='LLVM ERROR: out of memory', stdout=''
          ),
          expected=True,
      ),
      dict(
          testcase_name='asan_stderr_even_zero_exit',
          result=runner.SubprocessResult(
              returncode=0,
              stderr='ERROR: AddressSanitizer: heap-use-after-free',
              stdout='',
          ),
          expected=True,
      ),
      dict(
          testcase_name='zero_exit_benign_fatal_word',
          result=runner.SubprocessResult(
              returncode=0,
              stderr='note: non-FATAL warning emitted',
              stdout='',
          ),
          expected=False,
      ),
      dict(
          testcase_name='normal_verifier_error',
          result=runner.SubprocessResult(
              returncode=1,
              stderr='error: test.shape rank mismatch',
              stdout='',
          ),
          expected=False,
      ),
      dict(
          testcase_name='clean_success',
          result=runner.SubprocessResult(returncode=0, stderr='', stdout=''),
          expected=False,
      ),
  )
  def test_is_compiler_crash(
      self, result: runner.SubprocessResult, expected: bool
  ):
    self.assertEqual(runner.is_compiler_crash(result), expected)

  def test_jsonl_backend_skips_corrupt_lines_and_subdirs(self):
    report_dir = self.create_tempdir('jsonl_reports').full_path
    os.mkdir(os.path.join(report_dir, 'clover_verifier_report.dir.jsonl'))
    pathlib.Path(
        os.path.join(report_dir, 'clover_verifier_report.0001.jsonl')
    ).write_text(
        '{not valid json\n'
        '[1, 2, 3]\n'
        '{"op_name": "test.null_kind", "kind": null}\n'
        '{"op_name": "test.list_kind", "kind": [1]}\n'
        '{"op_name": "test.attr_kind", "kind": "name"}\n'
        '{"op_name": "test.bool_kind", "kind": true}\n',
        encoding='utf-8',
    )
    _write_jsonl_mismatch(
        report_dir,
        op_name='test.shape',
        kind=runner.MismatchKind.HANDWRITTEN_OK_CLOVER_ERR,
        normalized_diag='valid mismatch',
        spec_loc='e2e_ops.clover:10:1',
    )
    backend = runner.JsonlReportBackend()
    with self.assertLogs(level='WARNING') as log_ctx:
      mismatches = backend.parse_report_dir(report_dir)
    self.assertLen(mismatches, 5)
    by_op = {m.op_name: m.kind for m in mismatches}
    self.assertEqual(
        by_op['test.null_kind'], int(runner.MismatchKind.UNSPECIFIED)
    )
    self.assertEqual(
        by_op['test.list_kind'], int(runner.MismatchKind.UNSPECIFIED)
    )
    self.assertEqual(
        by_op['test.attr_kind'], int(runner.MismatchKind.UNSPECIFIED)
    )
    self.assertEqual(
        by_op['test.bool_kind'], int(runner.MismatchKind.UNSPECIFIED)
    )
    self.assertEqual(
        by_op['test.shape'], int(runner.MismatchKind.HANDWRITTEN_OK_CLOVER_ERR)
    )
    self.assertIn('Skipping corrupt JSONL report', '\n'.join(log_ctx.output))

  def test_evaluate_graph_file_runner_writes_temp_mlir(self):
    captured_input: list[str] = []

    def fake_exec(
        cmd: Sequence[str],
        env: Mapping[str, str],
        stdin_text: str | None,
        timeout_secs: float,
    ) -> runner.SubprocessResult:
      del env, timeout_secs
      self.assertIsNone(stdin_text)
      self.assertTrue(cmd[-1].endswith('input.mlir'))
      captured_input.append(pathlib.Path(cmd[-1]).read_text(encoding='utf-8'))
      return runner.SubprocessResult(returncode=0, stderr='', stdout='')

    graph = _make_graph(seed=5)
    outcome = runner.evaluate_graph(
        graph,
        self._file_spec,
        binary_path='/fake/file-runner',
        subprocess_runner=fake_exec,
    )
    self.assertFalse(outcome.crashed)
    self.assertEqual(captured_input, [graph.mlir_text])

  def test_run_fuzz_loop_dedup_filter_and_reproducers(self):
    report_dir = self.create_tempdir('reports').full_path
    repro_dir = self.create_tempdir('repros').full_path
    call_count = 0

    def fake_exec(
        cmd: Sequence[str],
        env: Mapping[str, str],
        stdin_text: str | None,
        timeout_secs: float,
    ) -> runner.SubprocessResult:
      nonlocal call_count
      del cmd, stdin_text, timeout_secs
      call_count += 1
      _write_jsonl_mismatch(
          env[runner.DEFAULT_REPORT_DIR_ENV_VAR],
          op_name='test.shape',
          kind=runner.MismatchKind.HANDWRITTEN_OK_CLOVER_ERR,
          normalized_diag='filtered mismatch',
          spec_loc='e2e_ops.clover:10:1',
      )
      _write_jsonl_mismatch(
          env[runner.DEFAULT_REPORT_DIR_ENV_VAR],
          op_name='test.shape',
          kind=runner.MismatchKind.HANDWRITTEN_ERR_CLOVER_OK,
          normalized_diag='kept mismatch\nline two',
          spec_loc='e2e_ops.clover:20:1',
      )
      if call_count == 2:
        return runner.SubprocessResult(
            returncode=-11, stderr='Stack dump:\nboom', stdout=''
        )
      return runner.SubprocessResult(returncode=1, stderr='', stdout='')

    cfg = runner.RunConfig(
        dialect='test',
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=1.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=2,
        report_dir=report_dir,
        report_mismatch_kinds=frozenset(
            {int(runner.MismatchKind.HANDWRITTEN_ERR_CLOVER_OK)}
        ),
        repro_cmd_prefix='bazel run //my:fuzzer --',
        runner_name='stdin-opt',
        save_interesting_mlir_dir=repro_dir,
        seed=50,
        synthesizer_config=z3_synthesizer.SynthesizerConfig(seed=50),
    )
    scoreboard = runner.run_fuzz_loop(
        cfg,
        adapter=self._adapter,
        binary_path='/fake/stdin-opt',
        subprocess_runner=fake_exec,
    )
    self.assertEqual(scoreboard.graphs_run, 2)
    self.assertEqual(scoreboard.unique_mismatches_found, 1)
    self.assertEqual(scoreboard.handwritten_ok_clover_err, 0)
    self.assertEqual(scoreboard.handwritten_err_clover_ok, 1)
    self.assertEqual(scoreboard.compiler_crashes, 1)

    persisted = runner.JsonlReportBackend().parse_report_dir(report_dir)
    self.assertLen(persisted, 1)
    self.assertEqual(
        persisted[0].kind, int(runner.MismatchKind.HANDWRITTEN_ERR_CLOVER_OK)
    )
    repro_path = os.path.join(repro_dir, 'mismatches', 'graph_seed_50_neg.mlir')
    self.assertTrue(os.path.isfile(repro_path))
    repro_text = pathlib.Path(repro_path).read_text(encoding='utf-8')
    self.assertIn('bazel run //my:fuzzer --', repro_text)
    self.assertIn('--seed=50 --num_graphs=1 --num_workers=1', repro_text)
    self.assertIn('MISMATCH_KIND_HANDWRITTEN_ERR_CLOVER_OK', repro_text)
    self.assertIn('kept mismatch line two', repro_text)

  def test_invalid_run_config_raises(self):
    with self.assertRaisesRegex(ValueError, 'num_graphs > 0 or duration_secs'):
      runner.RunConfig(num_graphs=0, duration_secs=0.0)
    with self.assertRaisesRegex(ValueError, 'num_workers'):
      runner.RunConfig(num_graphs=1, num_workers=0)
    with self.assertRaisesRegex(ValueError, 'num_workers'):
      runner.RunConfig(num_graphs=1, num_workers=-2)
    with self.assertRaisesRegex(ValueError, 'duration_secs'):
      runner.RunConfig(num_graphs=1, duration_secs=float('nan'))
    with self.assertRaisesRegex(ValueError, 'subprocess_timeout_secs'):
      runner.RunConfig(num_graphs=1, subprocess_timeout_secs=float('nan'))

  def test_worker_seed_reexported_from_worker_pool_module(self):
    self.assertEqual(runner.worker_seed(42, 0), 42)
    self.assertEqual(runner.worker_seed(42, 1), 42 + runner.WORKER_SEED_STRIDE)
    self.assertEqual(
        runner.worker_seed(1 << 61, 2),
        (1 << 61) + 2 * runner.WORKER_SEED_STRIDE,
    )

  @parameterized.named_parameters(
      dict(testcase_name='two_workers', num_workers=2, num_graphs=4),
      dict(testcase_name='four_workers', num_workers=4, num_graphs=4),
      dict(
          testcase_name='fewer_graphs_than_workers',
          num_workers=4,
          num_graphs=2,
      ),
  )
  def test_run_fuzz_loop_parallel_dedup_and_registered_factory(
      self, num_workers: int, num_graphs: int
  ):
    report_dir = self.create_tempdir('parallel_reports').full_path
    self.addCleanup(
        runner._DIALECT_ADAPTER_FACTORIES.pop, 'parallel_test_dialect', None
    )
    runner.register_adapter(
        'parallel_test_dialect', test_helpers.TestDialectAdapter
    )
    cfg = runner.RunConfig(
        dialect='parallel_test_dialect',
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=num_graphs,
        num_workers=num_workers,
        report_dir=report_dir,
        runner_name='stdin-opt',
        seed=100,
    )
    scoreboard = runner.run_fuzz_loop(
        cfg,
        binary_path='/fake/stdin-opt',
        subprocess_runner=_parallel_ok_exec,
    )
    self.assertEqual(scoreboard.graphs_run, num_graphs)
    self.assertEqual(scoreboard.positive_graphs, num_graphs)
    self.assertEqual(scoreboard.negative_graphs, 0)
    self.assertEqual(scoreboard.unique_mismatches_found, 1)
    self.assertEqual(scoreboard.handwritten_ok_clover_err, 1)
    persisted = runner.JsonlReportBackend().parse_report_dir(report_dir)
    self.assertLen(persisted, 1)
    self.assertEqual(
        persisted[0].normalized_diag, 'shared cross-worker mismatch'
    )

  def test_run_fuzz_loop_parallel_keeps_report_backend_in_parent(self):
    parsed_dirs: list[str] = []
    appended_batches: list[tuple[runner.MismatchRecord, ...]] = []

    class _UnpicklablePayload:

      def __reduce__(self):
        raise TypeError('raw_payload must stay in parent process')

    class _UnpicklableBackend:

      @property
      def env_var_name(self) -> str:
        return 'CUSTOM_REPORT_DIR'

      def parse_report_dir(
          self, report_dir: str
      ) -> tuple[runner.MismatchRecord, ...]:
        parsed_dirs.append(report_dir)
        marker = os.path.join(report_dir, 'custom.marker')
        if not os.path.isfile(marker):
          return ()
        return (
            runner.MismatchRecord(
                clover_spec_loc='spec.clover:1:1',
                dialect='test',
                kind=int(runner.MismatchKind.HANDWRITTEN_OK_CLOVER_ERR),
                normalized_diag='parent-only mismatch',
                op_name='test.shape',
                raw_payload=_UnpicklablePayload(),
            ),
        )

      def append_mismatches(
          self,
          report_dir: str,
          new_mismatches: Sequence[runner.MismatchRecord],
      ) -> None:
        del report_dir
        appended_batches.append(tuple(new_mismatches))

    cfg = runner.RunConfig(
        dialect='test',
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=3,
        num_workers=2,
        report_dir=self.create_tempdir('parent_reports').full_path,
        runner_name='stdin-opt',
        seed=200,
    )
    scoreboard = runner.run_fuzz_loop(
        cfg,
        adapter=self._adapter,
        binary_path='/fake/stdin-opt',
        report_backend=_UnpicklableBackend(),
        subprocess_runner=_parallel_custom_report_exec,
    )
    self.assertEqual(scoreboard.graphs_run, 3)
    self.assertEqual(scoreboard.unique_mismatches_found, 1)
    self.assertLen(parsed_dirs, 3)
    self.assertLen(appended_batches, 1)
    self.assertLen(appended_batches[0], 1)
    self.assertIsInstance(
        appended_batches[0][0].raw_payload, _UnpicklablePayload
    )

  def test_run_fuzz_loop_parallel_reproducer_replays_in_single_worker(self):
    repro_dir = self.create_tempdir('parallel_repros').full_path
    cfg = runner.RunConfig(
        dialect='test',
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.25,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=2,
        ),
        num_graphs=4,
        num_workers=2,
        runner_name='stdin-opt',
        save_interesting_mlir_dir=repro_dir,
        seed=77,
    )
    scoreboard = runner.run_fuzz_loop(
        cfg,
        adapter=self._adapter,
        binary_path='/fake/stdin-opt',
        subprocess_runner=_parallel_crash_exec,
    )
    self.assertEqual(scoreboard.graphs_run, 4)
    self.assertEqual(scoreboard.compiler_crashes, 4)

    crash_dir = os.path.join(repro_dir, 'crashes')
    repro_files = sorted(os.listdir(crash_dir))
    self.assertLen(repro_files, 4)

    # Verify every saved reproducer replays bit-for-bit identically in
    # single-worker mode using the emitted
    # `--seed=... --num_graphs=... --num_workers=1`.
    seen_worker_ids: set[int] = set()
    for fname in repro_files:
      text = pathlib.Path(os.path.join(crash_dir, fname)).read_text(
          encoding='utf-8'
      )
      wid_match = re.search(
          r'worker_id=(\d+), worker_seed=(\d+), local_graph_index=(\d+)', text
      )
      self.assertIsNotNone(wid_match, msg=f'Missing worker metadata in {text}')
      assert wid_match is not None
      wid = int(wid_match.group(1))
      w_seed = int(wid_match.group(2))
      local_idx = int(wid_match.group(3))
      seen_worker_ids.add(wid)
      self.assertEqual(w_seed, runner.worker_seed(77, wid))
      self.assertIn(
          f'--seed={w_seed} --num_graphs={local_idx + 1} --num_workers=1', text
      )

      # Verify single-worker replay with emitted
      # `--seed=... --num_graphs=... --num_workers=1` reproduces the same graph
      # seed, kind, op sequence, and negative target.
      # (Per `clover/sampler/DESIGN.md` §3.6, Z3's internal `get_ptr_hash` can
      # vary unconstrained leaf model tie-breaking across OS processes, while
      # Python-driven DAG topology and op/assertion selection remain identical.)
      expected_mlir = text.split('\n\n', 1)[1]
      expected_ops = re.findall(r'"(test\.[a-z_]+)"', expected_mlir)
      expected_kind_match = re.search(r'^// Kind: (\w+)$', text, re.MULTILINE)
      self.assertIsNotNone(expected_kind_match)
      assert expected_kind_match is not None

      replay_repro_dir = self.create_tempdir(
          f'replay_w{wid}_g{local_idx}'
      ).full_path
      replay_cfg = runner.RunConfig(
          dialect='test',
          generator_config=cfg.generator_config,
          num_graphs=local_idx + 1,
          num_workers=1,
          runner_name='stdin-opt',
          save_interesting_mlir_dir=replay_repro_dir,
          seed=w_seed,
      )
      runner.run_fuzz_loop(
          replay_cfg,
          adapter=self._adapter,
          binary_path='/fake/stdin-opt',
          subprocess_runner=_parallel_crash_exec,
      )
      replay_path = os.path.join(replay_repro_dir, 'crashes', fname)
      self.assertTrue(os.path.isfile(replay_path))
      replay_text = pathlib.Path(replay_path).read_text(encoding='utf-8')
      replay_mlir = replay_text.split('\n\n', 1)[1]
      self.assertIn(f'// Kind: {expected_kind_match.group(1)}', replay_text)
      self.assertEqual(
          re.findall(r'"(test\.[a-z_]+)"', replay_mlir), expected_ops
      )

    self.assertNotEmpty(seen_worker_ids)
    self.assertTrue(seen_worker_ids.issubset({0, 1}))

  def test_run_fuzz_loop_parallel_duration_cutoff_with_clock_seam(self):
    now = [1000.0]

    class _AdvanceClockAfterTwoGraphsBackend:

      def __init__(self) -> None:
        self._calls = 0

      @property
      def env_var_name(self) -> str:
        return runner.DEFAULT_REPORT_DIR_ENV_VAR

      def parse_report_dir(
          self, report_dir: str
      ) -> tuple[runner.MismatchRecord, ...]:
        del report_dir
        self._calls += 1
        if self._calls >= 2:
          now[0] = 1010.0
        return ()

      def append_mismatches(
          self,
          report_dir: str,
          new_mismatches: Sequence[runner.MismatchRecord],
      ) -> None:
        del report_dir, new_mismatches

    cfg = runner.RunConfig(
        dialect='test',
        duration_secs=5.0,
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=0,
        num_workers=2,
        runner_name='stdin-opt',
        seed=300,
    )
    scoreboard = runner.run_fuzz_loop(
        cfg,
        adapter=self._adapter,
        binary_path='/fake/stdin-opt',
        clock=lambda: now[0],
        report_backend=_AdvanceClockAfterTwoGraphsBackend(),
        subprocess_runner=_parallel_fast_ok_exec,
    )
    self.assertGreaterEqual(scoreboard.graphs_run, 2)
    self.assertEqual(scoreboard.elapsed_secs, 10.0)

  def test_run_fuzz_loop_parallel_abrupt_worker_exit_raises(self):
    cfg = runner.RunConfig(
        dialect='test',
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=4,
        num_workers=2,
        runner_name='stdin-opt',
        seed=405,
    )
    with self.assertRaisesRegex(
        RuntimeError, r'Fuzz worker \d+ exited unexpectedly with exit code 1\.'
    ):
      runner.run_fuzz_loop(
          cfg,
          adapter=self._adapter,
          binary_path='/fake/stdin-opt',
          subprocess_runner=_parallel_os_exit_exec,
      )

  def test_run_fuzz_loop_parallel_coordinator_error_aborts_workers(self):
    class _FailOnFirstParseBackend:

      @property
      def env_var_name(self) -> str:
        return runner.DEFAULT_REPORT_DIR_ENV_VAR

      def parse_report_dir(
          self, report_dir: str
      ) -> tuple[runner.MismatchRecord, ...]:
        del report_dir
        raise OSError('simulated coordinator disk error')

      def append_mismatches(
          self,
          report_dir: str,
          new_mismatches: Sequence[runner.MismatchRecord],
      ) -> None:
        del report_dir, new_mismatches

    cfg = runner.RunConfig(
        dialect='test',
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=20,
        num_workers=2,
        runner_name='stdin-opt',
        seed=410,
    )
    with self.assertRaisesRegex(OSError, 'simulated coordinator disk error'):
      runner.run_fuzz_loop(
          cfg,
          adapter=self._adapter,
          binary_path='/fake/stdin-opt',
          report_backend=_FailOnFirstParseBackend(),
          subprocess_runner=_parallel_fast_ok_exec,
      )

  def test_run_fuzz_loop_parallel_propagates_worker_exception(self):
    cfg = runner.RunConfig(
        dialect='test',
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=2,
        num_workers=2,
        runner_name='stdin-opt',
        seed=400,
    )
    with self.assertRaisesRegex(
        RuntimeError, r'Fuzz worker \d+ failed with RuntimeError: simulated'
    ):
      runner.run_fuzz_loop(
          cfg,
          adapter=self._adapter,
          binary_path='/fake/stdin-opt',
          subprocess_runner=_parallel_raising_exec,
      )

  def test_run_fuzz_loop_parallel_sigint_returns_partial_scoreboard(self):
    class _InterruptOnSecondParseBackend:

      def __init__(self) -> None:
        self._calls = 0

      @property
      def env_var_name(self) -> str:
        return runner.DEFAULT_REPORT_DIR_ENV_VAR

      def parse_report_dir(
          self, report_dir: str
      ) -> tuple[runner.MismatchRecord, ...]:
        del report_dir
        self._calls += 1
        if self._calls >= 2:
          raise KeyboardInterrupt()
        return ()

      def append_mismatches(
          self,
          report_dir: str,
          new_mismatches: Sequence[runner.MismatchRecord],
      ) -> None:
        del report_dir, new_mismatches

    cfg = runner.RunConfig(
        dialect='test',
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=20,
        num_workers=2,
        runner_name='stdin-opt',
        seed=600,
    )
    scoreboard = runner.run_fuzz_loop(
        cfg,
        adapter=self._adapter,
        binary_path='/fake/stdin-opt',
        report_backend=_InterruptOnSecondParseBackend(),
        subprocess_runner=_parallel_fast_ok_exec,
    )
    self.assertEqual(scoreboard.graphs_run, 1)

  def test_run_fuzz_loop_single_worker_duration_cutoff_and_sigint(self):
    now = [100.0]

    def advancing_exec(
        cmd: Sequence[str],
        env: Mapping[str, str],
        stdin_text: str | None,
        timeout_secs: float,
    ) -> runner.SubprocessResult:
      del cmd, env, stdin_text, timeout_secs
      now[0] += 3.0
      return runner.SubprocessResult(returncode=0, stderr='', stdout='')

    cfg = runner.RunConfig(
        dialect='test',
        duration_secs=5.0,
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=0,
        num_workers=1,
        runner_name='stdin-opt',
        seed=81,
    )
    scoreboard = runner.run_fuzz_loop(
        cfg,
        adapter=self._adapter,
        binary_path='/fake/stdin-opt',
        clock=lambda: now[0],
        subprocess_runner=advancing_exec,
    )
    self.assertEqual(scoreboard.graphs_run, 2)
    self.assertEqual(scoreboard.elapsed_secs, 6.0)

    def sigint_on_second_exec(
        cmd: Sequence[str],
        env: Mapping[str, str],
        stdin_text: str | None,
        timeout_secs: float,
    ) -> runner.SubprocessResult:
      del cmd, env, stdin_text, timeout_secs
      if len(calls) == 1:
        raise KeyboardInterrupt()
      calls.append(1)
      return runner.SubprocessResult(returncode=0, stderr='', stdout='')

    calls: list[int] = []
    interrupted = runner.run_fuzz_loop(
        runner.RunConfig(
            dialect='test',
            generator_config=cfg.generator_config,
            num_graphs=5,
            num_workers=1,
            runner_name='stdin-opt',
            seed=82,
        ),
        adapter=self._adapter,
        binary_path='/fake/stdin-opt',
        subprocess_runner=sigint_on_second_exec,
    )
    self.assertEqual(interrupted.graphs_run, 1)

  def test_run_fuzz_loop_parallel_rejects_unpicklable_subprocess_runner(self):
    cfg = runner.RunConfig(
        dialect='test',
        num_graphs=2,
        num_workers=2,
        runner_name='stdin-opt',
        seed=500,
    )
    with self.assertRaisesRegex(ValueError, 'picklable subprocess_runner'):
      runner.run_fuzz_loop(
          cfg,
          adapter=self._adapter,
          binary_path='/fake/stdin-opt',
          subprocess_runner=lambda cmd, env, stdin_text, timeout_secs: (
              runner.SubprocessResult(returncode=0, stderr='', stdout='')
          ),
      )


if __name__ == '__main__':
  absltest.main()
