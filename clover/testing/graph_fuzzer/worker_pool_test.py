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

"""Unit tests for subprocess management and parallel fuzz workers."""

from collections.abc import Mapping, Sequence
import dataclasses
import os
import pathlib
import queue
import subprocess
import threading
import time
from unittest import mock

from absl import logging
from absl.testing import absltest
from clover.testing.graph_fuzzer import graph_generator
from clover.testing.graph_fuzzer import test_helpers
from clover.testing.graph_fuzzer import worker_pool
from clover.testing.graph_fuzzer import z3_synthesizer


def _fast_ok_exec(
    cmd: Sequence[str],
    env: Mapping[str, str],
    stdin_text: str | None,
    timeout_secs: float,
) -> worker_pool.SubprocessResult:
  del cmd, env, stdin_text, timeout_secs
  return worker_pool.SubprocessResult(returncode=0, stderr='', stdout='')


class WorkerPoolTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._adapter = test_helpers.TestDialectAdapter()

  def test_worker_seed_preserves_64bit_seeds_and_rejects_negative_id(self):
    self.assertEqual(worker_pool.worker_seed(42, 0), 42)
    self.assertEqual(
        worker_pool.worker_seed(42, 1), 42 + worker_pool.WORKER_SEED_STRIDE
    )
    wide_base = (1 << 62) - 5
    seeds = [worker_pool.worker_seed(wide_base, wid) for wid in range(8)]
    self.assertLen(set(seeds), 8)
    for wid, derived in enumerate(seeds):
      self.assertEqual(
          derived, wide_base + wid * worker_pool.WORKER_SEED_STRIDE
      )
      self.assertGreaterEqual(derived, wide_base)
    with self.assertRaisesRegex(ValueError, 'worker_id'):
      worker_pool.worker_seed(42, -1)

  def test_default_subprocess_runner_captures_stdout_stderr_and_stdin(self):
    if os.name != 'posix' or not os.path.isfile('/bin/sh'):
      self.skipTest('Requires POSIX /bin/sh.')
    res = worker_pool.default_subprocess_runner(
        ['/bin/sh', '-c', 'cat; echo err_line >&2'],
        os.environ,
        'hello_stdin\n',
        timeout_secs=5.0,
    )
    self.assertEqual(res.returncode, 0)
    self.assertFalse(res.timed_out)
    self.assertEqual(res.stdout, 'hello_stdin\n')
    self.assertEqual(res.stderr, 'err_line\n')

  def test_default_subprocess_runner_reaps_process_group_on_timeout(self):
    if os.name != 'posix' or not os.path.isfile('/bin/sh'):
      self.skipTest('Requires POSIX /bin/sh.')
    pid_file = os.path.join(self.create_tempdir().full_path, 'grandchild.pid')
    script = (
        f'sleep 60 & echo $! > {pid_file}; '
        'while [ ! -s '
        f'{pid_file} ]; do :; done; sleep 60'
    )
    res = worker_pool.default_subprocess_runner(
        ['/bin/sh', '-c', script], os.environ, None, timeout_secs=0.3
    )
    self.assertTrue(res.timed_out)
    self.assertTrue(os.path.isfile(pid_file))
    grandchild_pid = int(
        pathlib.Path(pid_file).read_text(encoding='utf-8').strip()
    )
    deadline = time.monotonic() + 2.0
    still_alive = True
    while time.monotonic() < deadline:
      try:
        os.kill(grandchild_pid, 0)
      except ProcessLookupError:
        still_alive = False
        break
      time.sleep(0.02)
    self.assertFalse(still_alive)

  def test_default_subprocess_runner_replaces_invalid_utf8_output(self):
    if os.name != 'posix' or not os.path.isfile('/bin/sh'):
      self.skipTest('Requires POSIX /bin/sh.')
    res = worker_pool.default_subprocess_runner(
        ['/bin/sh', '-c', r"printf 'a\377b'; printf 'c\376d' >&2"],
        os.environ,
        None,
        timeout_secs=5.0,
    )
    self.assertEqual(res.returncode, 0)
    self.assertFalse(res.timed_out)
    self.assertEqual(res.stdout, 'a\ufffdb')
    self.assertEqual(res.stderr, 'c\ufffdd')

  def test_default_subprocess_runner_closes_pipes_on_base_exception(self):
    if os.name != 'posix' or not os.path.isfile('/bin/sh'):
      self.skipTest('Requires POSIX /bin/sh.')
    created: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen

    class _InterruptedPopen(real_popen):

      def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        created.append(self)

      def communicate(self, input=None, timeout=None):  # pylint: disable=redefined-builtin
        del input, timeout
        raise KeyboardInterrupt()

    with mock.patch.object(worker_pool.subprocess, 'Popen', _InterruptedPopen):
      with self.assertRaises(KeyboardInterrupt):
        worker_pool.default_subprocess_runner(
            ['/bin/sh', '-c', 'sleep 60'],
            os.environ,
            'stdin_text',
            timeout_secs=5.0,
        )
    self.assertLen(created, 1)
    proc = created[0]
    self.assertIsNotNone(proc.returncode)
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
      assert pipe is not None
      self.assertTrue(pipe.closed)

  def test_default_num_workers_scales_caps_and_falls_back(self):
    cases = (
        (64, worker_pool.DEFAULT_AUTO_MAX_WORKERS),
        (8, 8),
        (4, 4),
        (1, 1),
        (0, 1),
        (None, worker_pool.DEFAULT_FALLBACK_WORKERS),
    )
    for cpus, expected in cases:
      with self.subTest(cpus=cpus):
        with mock.patch.object(
            worker_pool,
            'available_cpu_count',
            autospec=True,
            return_value=cpus,
        ):
          self.assertEqual(worker_pool.default_num_workers(), expected)

  def test_available_cpu_count_and_oversubscription_warning(self):
    cpus = worker_pool.available_cpu_count()
    self.assertIsNotNone(cpus)
    assert cpus is not None
    self.assertGreaterEqual(cpus, 1)

    pool_cfg = worker_pool.WorkerPoolConfig(
        clover_mlir_paths=(),
        duration_secs=0.0,
        extra_runner_args=(),
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=2,
        num_workers=2,
        runner_name='stdin-opt',
        seed=17,
        subprocess_timeout_secs=5.0,
        synthesizer_config=z3_synthesizer.SynthesizerConfig(seed=17),
    )
    received: list[worker_pool.WorkerGraphResult] = []
    with (
        mock.patch.object(
            worker_pool, 'available_cpu_count', autospec=True, return_value=1
        ),
        mock.patch.object(logging, 'warning', autospec=True) as mock_warn,
    ):
      worker_pool.run_parallel_pool(
          pool_cfg,
          adapter_factory=None,
          adapter_instance=self._adapter,
          clock=time.monotonic,
          on_graph_result=received.append,
          report_dir_env_var='TEST_REPORT_DIR',
          resolved_binary='/fake/stdin-opt',
          start_time=time.monotonic(),
          subprocess_runner=_fast_ok_exec,
      )
    self.assertLen(received, 2)
    mock_warn.assert_called_once()
    self.assertIn('exceeds %d available CPUs', mock_warn.call_args.args[0])

  def test_worker_main_emits_done_metadata_for_stop_reasons(self):
    session_dir = self.create_tempdir('worker_meta').full_path
    mp_ctx = worker_pool._select_mp_context()
    base_spec = worker_pool._WorkerInitSpec(
        adapter_factory=None,
        adapter_instance=self._adapter,
        binary_path='/fake/stdin-opt',
        clover_mlir_paths=(),
        deadline_monotonic=None,
        extra_runner_args=(),
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=2,
        report_dir_env_var='TEST_REPORT_DIR',
        runner_name='stdin-opt',
        session_tmp_root=session_dir,
        subprocess_runner=_fast_ok_exec,
        subprocess_timeout_secs=5.0,
        synthesizer_config=z3_synthesizer.SynthesizerConfig(seed=99),
        worker_id=0,
        worker_seed=99,
    )

    def _run_in_child(spec, *, pre_set_stop: bool = False):
      claimed = mp_ctx.Value('q', 0)
      stop_event = mp_ctx.Event()
      if pre_set_stop:
        stop_event.set()
      result_queue = mp_ctx.Queue()
      proc = mp_ctx.Process(
          target=worker_pool._worker_main,
          args=(spec, claimed, stop_event, result_queue),
      )
      proc.start()
      items = []
      try:
        while True:
          item = result_queue.get(timeout=30.0)
          items.append(item)
          if isinstance(
              item, (worker_pool._WorkerDone, worker_pool._WorkerError)
          ):
            break
      finally:
        proc.join(timeout=5.0)
        if proc.is_alive():
          proc.kill()
          proc.join()
        result_queue.close()
        result_queue.join_thread()
      self.assertEqual(proc.exitcode, 0)
      return items

    # Budget reached after 2 graphs.
    items = _run_in_child(base_spec)
    self.assertLen(items, 3)
    done = items[-1]
    self.assertIsInstance(done, worker_pool._WorkerDone)
    assert isinstance(done, worker_pool._WorkerDone)
    self.assertEqual(done.graphs_completed, 2)
    self.assertEqual(
        done.stop_reason, worker_pool.WorkerStopReason.BUDGET_REACHED
    )

    # Pre-expired deadline exits cleanly with DEADLINE_EXCEEDED and 0 graphs.
    expired_spec = dataclasses.replace(
        base_spec, deadline_monotonic=time.monotonic() - 1.0, num_graphs=0
    )
    deadline_items = _run_in_child(expired_spec)
    self.assertLen(deadline_items, 1)
    done_deadline = deadline_items[0]
    self.assertIsInstance(done_deadline, worker_pool._WorkerDone)
    assert isinstance(done_deadline, worker_pool._WorkerDone)
    self.assertEqual(done_deadline.graphs_completed, 0)
    self.assertEqual(
        done_deadline.stop_reason,
        worker_pool.WorkerStopReason.DEADLINE_EXCEEDED,
    )

    # Pre-set stop_event exits cleanly with STOP_EVENT and 0 graphs.
    stopped_items = _run_in_child(base_spec, pre_set_stop=True)
    self.assertLen(stopped_items, 1)
    done_stop = stopped_items[0]
    self.assertIsInstance(done_stop, worker_pool._WorkerDone)
    assert isinstance(done_stop, worker_pool._WorkerDone)
    self.assertEqual(done_stop.graphs_completed, 0)
    self.assertEqual(
        done_stop.stop_reason, worker_pool.WorkerStopReason.STOP_EVENT
    )

  def test_run_parallel_pool_raises_on_worker_done_count_mismatch(self):
    class _FakeProc:
      exitcode = 0

      def is_alive(self) -> bool:
        return False

      def join(self, timeout: float | None = None) -> None:
        del timeout

    class _FakeQueue:

      def __init__(self) -> None:
        self._sent = False

      def get(self, timeout: float | None = None) -> object:
        del timeout
        if not self._sent:
          self._sent = True
          return worker_pool._WorkerDone(
              graphs_completed=3,
              stop_reason=worker_pool.WorkerStopReason.BUDGET_REACHED,
              worker_id=0,
          )
        raise queue.Empty()

      def get_nowait(self) -> object:
        raise queue.Empty()

      def cancel_join_thread(self) -> None:
        pass

      def close(self) -> None:
        pass

      def join_thread(self) -> None:
        pass

    class _FakeMpContext:

      # Match multiprocessing.context.BaseContext method names.
      def Value(  # pylint: disable=invalid-name
          self, typecode: str, init: int
      ) -> object:
        del typecode, init
        return object()

      def Event(self) -> threading.Event:  # pylint: disable=invalid-name
        return threading.Event()

      def Queue(self) -> _FakeQueue:  # pylint: disable=invalid-name
        return _FakeQueue()

    pool_cfg = worker_pool.WorkerPoolConfig(
        clover_mlir_paths=(),
        duration_secs=0.0,
        extra_runner_args=(),
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=3,
        num_workers=2,
        runner_name='stdin-opt',
        seed=17,
        subprocess_timeout_secs=5.0,
        synthesizer_config=z3_synthesizer.SynthesizerConfig(seed=17),
    )
    def fake_start(*args, workers, **kwargs):
      del args, kwargs
      workers.append(_FakeProc())

    with (
        mock.patch.object(
            worker_pool,
            '_select_mp_context',
            autospec=True,
            return_value=_FakeMpContext(),
        ),
        mock.patch.object(
            worker_pool,
            '_start_worker_pool',
            autospec=True,
            side_effect=fake_start,
        ),
    ):
      with self.assertRaisesRegex(
          RuntimeError,
          r'Fuzz worker 0 reported graphs_completed=3, but coordinator'
          r' received 0\.',
      ):
        worker_pool.run_parallel_pool(
            pool_cfg,
            adapter_factory=None,
            adapter_instance=self._adapter,
            clock=time.monotonic,
            on_graph_result=lambda msg: None,
            report_dir_env_var='TEST_REPORT_DIR',
            resolved_binary='/fake/stdin-opt',
            start_time=time.monotonic(),
            subprocess_runner=_fast_ok_exec,
        )

  def test_active_crash_check_does_not_discard_queued_messages(self):
    dummy_graph = graph_generator.GeneratedGraph(
        is_negative=False,
        mlir_text='module {}\n',
        negative_assertion_hint='',
        negative_assertion_index=None,
        negative_target_op='',
        num_adapters_emitted=0,
        num_ops_emitted=1,
        num_unsat_fallbacks=0,
        op_names=('test.ShapeOp',),
        seed=17,
    )
    healthy_result_1 = worker_pool.WorkerGraphResult(
        graph=dummy_graph,
        graph_tmp_dir='/tmp/unused_1',
        local_graph_index=0,
        subprocess_result=worker_pool.SubprocessResult(
            returncode=0, stderr='', stdout=''
        ),
        worker_id=0,
        worker_seed=17,
    )
    healthy_result_2 = worker_pool.WorkerGraphResult(
        graph=dummy_graph,
        graph_tmp_dir='/tmp/unused_2',
        local_graph_index=1,
        subprocess_result=worker_pool.SubprocessResult(
            returncode=0, stderr='', stdout=''
        ),
        worker_id=0,
        worker_seed=17,
    )

    class _FakeProc:

      def __init__(self, *, alive: bool, exitcode: int | None) -> None:
        self._alive = alive
        self.exitcode = exitcode

      def is_alive(self) -> bool:
        return self._alive

      def terminate(self) -> None:
        self._alive = False

      def kill(self) -> None:
        self._alive = False

      def join(self, timeout: float | None = None) -> None:
        del timeout
        self._alive = False

    class _CountingQueue:

      def __init__(self) -> None:
        self.items: list[object] = [healthy_result_1, healthy_result_2]
        self.get_calls = 0

      def get(self, timeout: float | None = None) -> object:
        del timeout
        self.get_calls += 1
        if self.items:
          return self.items.pop(0)
        raise queue.Empty()

      def get_nowait(self) -> object:
        raise queue.Empty()

      def cancel_join_thread(self) -> None:
        pass

      def close(self) -> None:
        pass

      def join_thread(self) -> None:
        pass

    fake_queue = _CountingQueue()

    class _FakeMpContext:

      # Match multiprocessing.context.BaseContext method names.
      def Value(  # pylint: disable=invalid-name
          self, typecode: str, init: int
      ) -> object:
        del typecode, init
        return object()

      def Event(self) -> threading.Event:  # pylint: disable=invalid-name
        return threading.Event()

      def Queue(self) -> _CountingQueue:  # pylint: disable=invalid-name
        return fake_queue

    pool_cfg = worker_pool.WorkerPoolConfig(
        clover_mlir_paths=(),
        duration_secs=0.0,
        extra_runner_args=(),
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=4,
        num_workers=2,
        runner_name='stdin-opt',
        seed=17,
        subprocess_timeout_secs=5.0,
        synthesizer_config=z3_synthesizer.SynthesizerConfig(seed=17),
    )

    def fake_start(*args, workers, **kwargs):
      del args, kwargs
      workers.extend([
          _FakeProc(alive=True, exitcode=None),
          _FakeProc(alive=False, exitcode=-11),
      ])

    delivered: list[worker_pool.WorkerGraphResult] = []
    with (
        mock.patch.object(
            worker_pool,
            '_select_mp_context',
            autospec=True,
            return_value=_FakeMpContext(),
        ),
        mock.patch.object(
            worker_pool,
            '_start_worker_pool',
            autospec=True,
            side_effect=fake_start,
        ),
    ):
      with self.assertRaisesRegex(
          RuntimeError,
          r'Fuzz worker 1 exited unexpectedly with exit code -11\.',
      ):
        worker_pool.run_parallel_pool(
            pool_cfg,
            adapter_factory=None,
            adapter_instance=self._adapter,
            clock=time.monotonic,
            on_graph_result=delivered.append,
            report_dir_env_var='TEST_REPORT_DIR',
            resolved_binary='/fake/stdin-opt',
            start_time=time.monotonic(),
            subprocess_runner=_fast_ok_exec,
        )
    # Only the first item was popped and delivered; the second queued message
    # from healthy worker 0 was NOT popped/discarded by the crash check.
    self.assertLen(delivered, 1)
    self.assertEqual(fake_queue.get_calls, 1)
    self.assertEqual(fake_queue.items, [healthy_result_2])

  def test_partial_start_failure_terminates_and_reaps_started_workers(self):
    class _FakeProc:

      def __init__(self, *, fail_on_start: bool) -> None:
        self._fail_on_start = fail_on_start
        self._alive = False
        self.exitcode: int | None = None
        self.joined = False
        self.terminated = False

      def start(self) -> None:
        if self._fail_on_start:
          raise OSError('simulated process limit reached')
        self._alive = True

      def is_alive(self) -> bool:
        return self._alive

      def terminate(self) -> None:
        self.terminated = True
        self._alive = False
        self.exitcode = -15

      def kill(self) -> None:
        self._alive = False
        self.exitcode = -9

      def join(self, timeout: float | None = None) -> None:
        del timeout
        self.joined = True

    created_procs: list[_FakeProc] = []

    class _FakeQueue:

      def get_nowait(self) -> object:
        raise queue.Empty()

      def cancel_join_thread(self) -> None:
        pass

      def close(self) -> None:
        pass

      def join_thread(self) -> None:
        pass

    class _FakeMpContext:

      # Match multiprocessing.context.BaseContext method names.
      def Value(  # pylint: disable=invalid-name
          self, typecode: str, init: int
      ) -> object:
        del typecode, init
        return object()

      def Event(self) -> threading.Event:  # pylint: disable=invalid-name
        return threading.Event()

      def Queue(self) -> _FakeQueue:  # pylint: disable=invalid-name
        return _FakeQueue()

      def Process(  # pylint: disable=invalid-name
          self, target, args, name
      ) -> _FakeProc:
        del target, args, name
        proc = _FakeProc(fail_on_start=len(created_procs) == 1)
        created_procs.append(proc)
        return proc

    pool_cfg = worker_pool.WorkerPoolConfig(
        clover_mlir_paths=(),
        duration_secs=0.0,
        extra_runner_args=(),
        generator_config=graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp',),
            ops_per_graph_min=1,
            ops_per_graph_max=1,
        ),
        num_graphs=4,
        num_workers=2,
        runner_name='stdin-opt',
        seed=17,
        subprocess_timeout_secs=5.0,
        synthesizer_config=z3_synthesizer.SynthesizerConfig(seed=17),
    )
    with (
        mock.patch.object(
            worker_pool,
            '_select_mp_context',
            autospec=True,
            return_value=_FakeMpContext(),
        ),
        mock.patch.object(worker_pool, '_WORKER_SHUTDOWN_GRACE_SECS', 0.0),
    ):
      with self.assertRaisesRegex(OSError, 'simulated process limit reached'):
        worker_pool.run_parallel_pool(
            pool_cfg,
            adapter_factory=None,
            adapter_instance=self._adapter,
            clock=time.monotonic,
            on_graph_result=lambda msg: None,
            report_dir_env_var='TEST_REPORT_DIR',
            resolved_binary='/fake/stdin-opt',
            start_time=time.monotonic(),
            subprocess_runner=_fast_ok_exec,
        )
    self.assertLen(created_procs, 2)
    first_proc = created_procs[0]
    self.assertTrue(first_proc.terminated)
    self.assertTrue(first_proc.joined)
    self.assertFalse(first_proc.is_alive())

  def test_shutdown_shares_one_kill_deadline_across_sigterm_deferring_workers(
      self,
  ):
    grace_secs = 0.2

    class _SigtermDeferringProc:
      """Fake worker that ignores `terminate()` and only dies on `kill()`."""

      def __init__(self) -> None:
        self.alive = True
        self.killed = False
        self.terminated = False
        self.post_terminate_join_timeouts: list[float] = []

      def is_alive(self) -> bool:
        return self.alive

      def terminate(self) -> None:
        self.terminated = True

      def kill(self) -> None:
        self.killed = True
        self.alive = False

      def join(self, timeout: float | None = None) -> None:
        if not self.alive:
          return
        if self.terminated and timeout is not None:
          self.post_terminate_join_timeouts.append(timeout)
        if timeout is not None:
          time.sleep(timeout)

    class _EmptyQueue:

      def get_nowait(self) -> object:
        raise queue.Empty()

      def cancel_join_thread(self) -> None:
        pass

      def close(self) -> None:
        pass

      def join_thread(self) -> None:
        pass

    procs = [_SigtermDeferringProc() for _ in range(4)]
    with mock.patch.object(
        worker_pool, '_WORKER_SHUTDOWN_GRACE_SECS', grace_secs
    ):
      worker_pool._shutdown_workers(  # pylint: disable=protected-access
          procs, threading.Event(), _EmptyQueue(), abort=True
      )
    for proc in procs:
      self.assertTrue(proc.terminated)
      self.assertTrue(proc.killed)
      self.assertFalse(proc.is_alive())
    # A per-worker timeout would total `len(procs) * grace_secs` here.
    total_post_terminate_wait = sum(
        sum(proc.post_terminate_join_timeouts) for proc in procs
    )
    self.assertLessEqual(total_post_terminate_wait, grace_secs + 1e-6)


if __name__ == '__main__':
  absltest.main()
