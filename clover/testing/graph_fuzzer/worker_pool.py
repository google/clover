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

"""Subprocess execution and multiprocessing worker pool for Clover fuzzing.

This module isolates per-graph compiler subprocess management and multi-worker
process-pool orchestration from `runner.py`:

- Subprocess execution (`default_subprocess_runner`, `run_graph_subprocess`)
  isolates each compiler invocation in its own POSIX session so timeouts and
  worker shutdown reliably reap grandchild processes.
- Multi-worker orchestration (`run_parallel_pool`) launches isolated worker
  processes (preferring `spawn` when a standalone Python executable is
  available and falling back to pre-Z3 `fork` on embedded-Python runtimes),
  assigns each worker a deterministic disjoint seed (`worker_seed`), claims
  graphs dynamically against shared count/duration budgets, and delivers raw
  `WorkerGraphResult` payloads back to the single-writer coordinator.
"""

import collections
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import enum
import gc
import multiprocessing
from multiprocessing import spawn as mp_spawn
import os
import pathlib
import pickle
import queue
import signal
import subprocess
import tempfile
import time
import traceback
from typing import Any, Protocol

from absl import logging
from clover.testing.graph_fuzzer import dialect_adapter
from clover.testing.graph_fuzzer import graph_generator
from clover.testing.graph_fuzzer import z3_synthesizer

# Upper bound for auto-selected CLI worker count (`--num_workers=0`) so large
# workstations avoid spawning dozens of Z3 + compiler processes by default.
DEFAULT_AUTO_MAX_WORKERS = 8
# Fallback CLI worker count when `available_cpu_count()` cannot determine the
# host's CPU count.
DEFAULT_FALLBACK_WORKERS = 4
# Prime stride separating per-worker base seeds in multi-worker mode so workers
# explore disjoint seed sequences without colliding on reproducer filenames.
WORKER_SEED_STRIDE = 1_000_003
# Poll interval in seconds while the coordinator waits for worker results.
_WORKER_POLL_INTERVAL_SECS = 0.2
# Grace period in seconds for worker processes to exit cleanly on abort before
# terminating them.
_WORKER_SHUTDOWN_GRACE_SECS = 2.0


@dataclasses.dataclass(frozen=True)
class SubprocessResult:
  """Outcome of invoking a compiler or optimizer subprocess on one MLIR graph.

  Attributes:
    returncode: Process exit code (negative when terminated by a signal; `-1` on
      timeout).
    stderr: Captured standard error output.
    stdout: Captured standard output.
    timed_out: True if the subprocess exceeded its configured timeout.
  """

  returncode: int
  stderr: str
  stdout: str
  timed_out: bool = False


class SubprocessRunner(Protocol):
  """Callable interface for executing a compiler subprocess on one graph.

  In production, `evaluate_graph` and worker processes invoke
  `default_subprocess_runner`; unit tests inject a fake implementation via this
  protocol to avoid spawning real compiler binaries.
  """

  def __call__(
      self,
      cmd: Sequence[str],
      env: Mapping[str, str],
      stdin_text: str | None,
      timeout_secs: float,
  ) -> SubprocessResult:
    """Executes `cmd` with `env`, optional `stdin_text`, and `timeout_secs`."""


class WorkerStopReason(enum.StrEnum):
  """Reason a fuzz worker exited its generation/evaluation loop cleanly."""

  BUDGET_REACHED = 'budget_reached'
  DEADLINE_EXCEEDED = 'deadline_exceeded'
  STOP_EVENT = 'stop_event'


@dataclasses.dataclass(frozen=True)
class WorkerPoolConfig:
  """Subset of session configuration required to run a worker pool."""

  clover_mlir_paths: tuple[str, ...]
  duration_secs: float
  extra_runner_args: tuple[str, ...]
  generator_config: graph_generator.GraphGeneratorConfig
  num_graphs: int
  num_workers: int
  runner_name: str
  seed: int
  subprocess_timeout_secs: float
  synthesizer_config: z3_synthesizer.SynthesizerConfig


@dataclasses.dataclass(frozen=True)
class WorkerGraphResult:
  """Raw per-graph worker evaluation transferred back to the coordinator."""

  graph: graph_generator.GeneratedGraph
  graph_tmp_dir: str
  local_graph_index: int
  subprocess_result: SubprocessResult
  worker_id: int
  worker_seed: int


@dataclasses.dataclass(frozen=True)
class _WorkerInitSpec:
  """Picklable configuration transferred to each spawned worker process."""

  adapter_factory: Callable[[], dialect_adapter.DialectAdapter] | None
  adapter_instance: dialect_adapter.DialectAdapter | None
  binary_path: str
  clover_mlir_paths: tuple[str, ...]
  deadline_monotonic: float | None
  extra_runner_args: tuple[str, ...]
  generator_config: graph_generator.GraphGeneratorConfig
  num_graphs: int
  report_dir_env_var: str
  runner_name: str
  session_tmp_root: str
  subprocess_runner: SubprocessRunner | None
  subprocess_timeout_secs: float
  synthesizer_config: z3_synthesizer.SynthesizerConfig
  worker_id: int
  worker_seed: int


@dataclasses.dataclass(frozen=True)
class _WorkerDone:
  """Sentinel sent by a worker process upon normal loop exit."""

  graphs_completed: int
  stop_reason: WorkerStopReason
  worker_id: int


@dataclasses.dataclass(frozen=True)
class _WorkerError:
  """Error report sent by a worker process when an unhandled exception fires."""

  exc_msg: str
  exc_type: str
  traceback_str: str
  worker_id: int


def available_cpu_count() -> int | None:
  """Returns usable CPU count (respecting POSIX CPU affinity when available)."""
  if hasattr(os, 'sched_getaffinity'):
    try:
      return len(os.sched_getaffinity(0))
    except OSError:
      pass
  return os.cpu_count()


def default_num_workers() -> int:
  """Returns the default CLI worker count for `--num_workers=0` (auto).

  Scales with `available_cpu_count()`, capped at `DEFAULT_AUTO_MAX_WORKERS`
  (with a floor of 1), and falls back to `DEFAULT_FALLBACK_WORKERS` if the CPU
  count cannot be determined.
  """
  cpus = available_cpu_count()
  if cpus is None:
    return DEFAULT_FALLBACK_WORKERS
  return max(1, min(DEFAULT_AUTO_MAX_WORKERS, cpus))


def worker_seed(base_seed: int, worker_id: int) -> int:
  """Derives a deterministic disjoint base seed for `worker_id`.

  Worker `0` uses `base_seed` directly so single-worker and multi-worker worker
  0 share the same prefix. Higher workers are offset by `WORKER_SEED_STRIDE`
  while preserving the full integer width of `base_seed` (for example, 64-bit
  auto-generated session seeds).

  Args:
    base_seed: Session base seed from `RunConfig.seed`.
    worker_id: Zero-based worker process index.

  Returns:
    Deterministic base seed for `worker_id`.

  Raises:
    ValueError: If `worker_id` is negative.
  """
  if worker_id < 0:
    raise ValueError(f'worker_id must be >= 0, got {worker_id}.')
  return base_seed + worker_id * WORKER_SEED_STRIDE


def _kill_subprocess_tree(proc: subprocess.Popen[str]) -> None:
  """Kills `proc` and its POSIX process group (if isolated in a new session)."""
  if os.name == 'posix':
    try:
      os.killpg(proc.pid, signal.SIGKILL)
      return
    except ProcessLookupError:
      return
    except PermissionError:
      pass
  try:
    proc.kill()
  except ProcessLookupError:
    pass


def default_subprocess_runner(
    cmd: Sequence[str],
    env: Mapping[str, str],
    stdin_text: str | None,
    timeout_secs: float,
) -> SubprocessResult:
  """Executes `cmd` in an isolated process group and captures stdout/stderr.

  Output is decoded as UTF-8 with `errors='replace'` so crashing or killed
  compilers that emit invalid UTF-8 bytes cannot raise `UnicodeDecodeError`.
  The `Popen` context manager closes all pipes on every exit path, including
  `BaseException` (for example, `KeyboardInterrupt`).
  """
  with subprocess.Popen(
      cmd,
      stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
      stdout=subprocess.PIPE,
      stderr=subprocess.PIPE,
      encoding='utf-8',
      errors='replace',
      env=dict(env),
      start_new_session=(os.name == 'posix'),
  ) as proc:
    try:
      stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout_secs)
      return SubprocessResult(
          returncode=proc.returncode,
          stderr=stderr or '',
          stdout=stdout or '',
          timed_out=False,
      )
    except subprocess.TimeoutExpired:
      _kill_subprocess_tree(proc)
      stdout, stderr = proc.communicate()
      return SubprocessResult(
          returncode=-1,
          stderr=stderr or '',
          stdout=stdout or '',
          timed_out=True,
      )
    except BaseException:
      _kill_subprocess_tree(proc)
      proc.wait()
      raise


def run_graph_subprocess(
    graph: graph_generator.GeneratedGraph,
    runner_spec: dialect_adapter.RunnerSpec,
    *,
    binary_path: str,
    report_dir: str,
    report_dir_env_var: str,
    subprocess_timeout_secs: float,
    subprocess_runner: SubprocessRunner,
) -> SubprocessResult:
  """Runs `runner_spec` on `graph`, directing reports to `report_dir`."""
  env = os.environ.copy()
  env.update(runner_spec.env_vars)
  env[report_dir_env_var] = report_dir

  if runner_spec.accepts_stdin:
    cmd = [binary_path, *runner_spec.base_args]
    stdin_text: str | None = graph.mlir_text
  else:
    input_path = os.path.join(report_dir, 'input.mlir')
    pathlib.Path(input_path).write_text(graph.mlir_text, encoding='utf-8')
    cmd = [binary_path, *runner_spec.base_args, input_path]
    stdin_text = None

  return subprocess_runner(cmd, env, stdin_text, subprocess_timeout_secs)


def _select_mp_context() -> Any:
  """Selects a process-isolated multiprocessing context for fuzz workers.

  Prefers `'spawn'` when a standalone Python executable is available (standard
  OSS Python runtimes) so worker processes never inherit parent Z3 or MLIR
  state. Falls back to `'fork'` on POSIX embedded-Python binaries where
  `multiprocessing.spawn.get_executable()` is unavailable; in `run_fuzz_loop`,
  workers are forked before any Z3 or MLIR `ir.Context` is initialized in the
  parent process.
  """
  available = multiprocessing.get_all_start_methods()
  spawn_exe = mp_spawn.get_executable()
  if (
      'spawn' in available
      and spawn_exe
      and os.path.isfile(spawn_exe)
      and os.access(spawn_exe, os.X_OK)
  ):
    return multiprocessing.get_context('spawn')
  if 'fork' in available:
    return multiprocessing.get_context('fork')
  return multiprocessing.get_context('spawn')


def _validate_picklable(obj: Any, *, label: str) -> None:
  """Fails fast if `obj` cannot be pickled across `spawn` worker processes."""
  try:
    pickle.dumps(obj)
  except (AttributeError, pickle.PicklingError, TypeError) as exc:
    raise ValueError(
        f'Multi-worker fuzzing (num_workers > 1) requires a picklable {label}'
        f' (for example, a top-level class or function): {exc}'
    ) from exc


def _handle_worker_sigterm(signum: int, frame: Any) -> None:
  """Converts worker SIGTERM into SystemExit to reap child process groups."""
  del frame
  raise SystemExit(128 + signum)


def _worker_main(
    spec: _WorkerInitSpec,
    claimed_graphs: Any,
    stop_event: Any,
    result_queue: Any,
) -> None:
  """Entry point for an isolated fuzzing worker process."""
  # Let the coordinator handle SIGINT cleanly so workers do not tear down
  # mid-queue write and leave corrupt pipe state; handle SIGTERM with
  # SystemExit so `default_subprocess_runner` kills active compiler process
  # groups before the worker exits.
  signal.signal(signal.SIGINT, signal.SIG_IGN)
  signal.signal(signal.SIGTERM, _handle_worker_sigterm)
  local_graph_index = 0
  stop_reason = WorkerStopReason.STOP_EVENT
  try:
    if spec.adapter_factory is not None:
      active_adapter = spec.adapter_factory()
    elif spec.adapter_instance is not None:
      active_adapter = spec.adapter_instance
    else:
      raise RuntimeError(
          'Worker spec missing both adapter factory and instance.'
      )
    runner_spec = active_adapter.get_runner_spec(
        spec.runner_name, extra_args=spec.extra_runner_args
    )
    exec_runner = (
        spec.subprocess_runner
        if spec.subprocess_runner is not None
        else default_subprocess_runner
    )
    with z3_synthesizer.Z3OpSynthesizer(
        active_adapter,
        spec.synthesizer_config,
        clover_mlir_paths=spec.clover_mlir_paths,
    ) as synthesizer:
      generator = graph_generator.GraphGenerator(
          active_adapter, synthesizer, spec.generator_config
      )
      while not stop_event.is_set():
        if (
            spec.deadline_monotonic is not None
            and time.monotonic() >= spec.deadline_monotonic
        ):
          stop_reason = WorkerStopReason.DEADLINE_EXCEEDED
          break
        if spec.num_graphs > 0:
          with claimed_graphs.get_lock():
            if claimed_graphs.value >= spec.num_graphs:
              stop_reason = WorkerStopReason.BUDGET_REACHED
              break
            claimed_graphs.value += 1
        graph = generator.generate(spec.worker_seed + local_graph_index)
        graph_tmp_dir = os.path.join(
            spec.session_tmp_root,
            f'w{spec.worker_id}_g{local_graph_index}',
        )
        os.makedirs(graph_tmp_dir, exist_ok=True)
        sub_res = run_graph_subprocess(
            graph,
            runner_spec,
            binary_path=spec.binary_path,
            report_dir=graph_tmp_dir,
            report_dir_env_var=spec.report_dir_env_var,
            subprocess_timeout_secs=spec.subprocess_timeout_secs,
            subprocess_runner=exec_runner,
        )
        result_queue.put(
            WorkerGraphResult(
                graph=graph,
                graph_tmp_dir=graph_tmp_dir,
                local_graph_index=local_graph_index,
                subprocess_result=sub_res,
                worker_id=spec.worker_id,
                worker_seed=spec.worker_seed,
            )
        )
        local_graph_index += 1
  # Forward any worker failure to the coordinator process before exiting.
  except Exception as exc:  # pylint: disable=broad-exception-caught
    stop_event.set()
    result_queue.put(
        _WorkerError(
            exc_msg=str(exc),
            exc_type=type(exc).__qualname__,
            traceback_str=traceback.format_exc(),
            worker_id=spec.worker_id,
        )
    )
    return
  result_queue.put(
      _WorkerDone(
          graphs_completed=local_graph_index,
          stop_reason=stop_reason,
          worker_id=spec.worker_id,
      )
  )


def _shutdown_workers(
    workers: Sequence[Any],
    stop_event: Any,
    result_queue: Any,
    *,
    abort: bool,
) -> None:
  """Signals workers to stop, drains pending queue items, and reaps children."""
  stop_event.set()
  deadline = time.monotonic() + _WORKER_SHUTDOWN_GRACE_SECS
  while any(proc.is_alive() for proc in workers):
    # Drain results while waiting so workers blocked on queue pipes can finish.
    while True:
      try:
        result_queue.get_nowait()
      except (queue.Empty, EOFError, OSError, ValueError):
        break
    remaining = deadline - time.monotonic()
    if abort and remaining <= 0.0:
      for proc in workers:
        if proc.is_alive():
          proc.terminate()
      break
    for proc in workers:
      if proc.is_alive():
        proc.join(timeout=min(0.05, max(0.01, remaining)) if abort else 0.05)

  # Share one grace deadline across all workers so teardown stays bounded by
  # `_WORKER_SHUTDOWN_GRACE_SECS` rather than scaling with `num_workers` when
  # workers defer SIGTERM (for example, inside native Z3 solves).
  kill_deadline = time.monotonic() + _WORKER_SHUTDOWN_GRACE_SECS
  for proc in workers:
    proc.join(timeout=max(0.0, kill_deadline - time.monotonic()))
  for proc in workers:
    if proc.is_alive():
      proc.kill()
  for proc in workers:
    proc.join()

  if abort:
    result_queue.cancel_join_thread()
  result_queue.close()
  if not abort:
    result_queue.join_thread()


def _start_worker_pool(
    pool_config: WorkerPoolConfig,
    *,
    adapter_factory: Callable[[], dialect_adapter.DialectAdapter] | None,
    adapter_instance: dialect_adapter.DialectAdapter | None,
    claimed_graphs: Any,
    mp_ctx: Any,
    report_dir_env_var: str,
    resolved_binary: str,
    result_queue: Any,
    session_tmp_root: str,
    stop_event: Any,
    subprocess_runner: SubprocessRunner | None,
    worker_deadline: float | None,
    workers: list[Any],
) -> None:
  """Validates picklability and populates `workers` with started processes.

  Appends each process to caller-owned `workers` immediately after starting it
  so `finally: _shutdown_workers(workers, ...)` terminates and reaps already
  started processes if a later `proc.start()` raises.
  """
  if adapter_instance is not None:
    _validate_picklable(adapter_instance, label='adapter')
  elif adapter_factory is not None:
    _validate_picklable(adapter_factory, label='registered adapter factory')
  else:
    raise ValueError(
        'Either adapter_factory or adapter_instance must be provided.'
    )
  if subprocess_runner is not None:
    _validate_picklable(subprocess_runner, label='subprocess_runner')

  effective_workers = (
      min(pool_config.num_workers, pool_config.num_graphs)
      if pool_config.num_graphs > 0
      else pool_config.num_workers
  )
  available_cpus = available_cpu_count()
  if available_cpus is not None and effective_workers > available_cpus:
    logging.warning(
        'Spawning %d fuzz workers exceeds %d available CPUs; contention may'
        ' reduce throughput.',
        effective_workers,
        available_cpus,
    )

  for worker_id in range(effective_workers):
    w_seed = worker_seed(pool_config.seed, worker_id)
    worker_synth_cfg = dataclasses.replace(
        pool_config.synthesizer_config, seed=w_seed
    )
    spec = _WorkerInitSpec(
        adapter_factory=adapter_factory,
        adapter_instance=adapter_instance,
        binary_path=resolved_binary,
        clover_mlir_paths=pool_config.clover_mlir_paths,
        deadline_monotonic=worker_deadline,
        extra_runner_args=pool_config.extra_runner_args,
        generator_config=pool_config.generator_config,
        num_graphs=pool_config.num_graphs,
        report_dir_env_var=report_dir_env_var,
        runner_name=pool_config.runner_name,
        session_tmp_root=session_tmp_root,
        subprocess_runner=subprocess_runner,
        subprocess_timeout_secs=pool_config.subprocess_timeout_secs,
        synthesizer_config=worker_synth_cfg,
        worker_id=worker_id,
        worker_seed=w_seed,
    )
    proc = mp_ctx.Process(
        target=_worker_main,
        args=(spec, claimed_graphs, stop_event, result_queue),
        name=f'clover-fuzz-worker-{worker_id}',
    )
    proc.start()
    workers.append(proc)


def _find_crashed_worker(
    workers: Sequence[Any],
    finished_workers: set[int],
) -> RuntimeError | None:
  """Returns an error if any unfinished worker exited with a non-zero status.

  Does not read from `result_queue`, because `_worker_main` always exits 0
  after enqueueing `_WorkerDone` or `_WorkerError`; skipping queue reads avoids
  ever popping or discarding messages from surviving healthy workers.
  """
  for wid, proc in enumerate(workers):
    if wid in finished_workers or proc.is_alive():
      continue
    if proc.exitcode != 0:
      return RuntimeError(
          f'Fuzz worker {wid} exited unexpectedly with exit code'
          f' {proc.exitcode}.'
      )
  return None


def _check_for_dead_worker_on_empty_queue(
    workers: Sequence[Any],
    finished_workers: set[int],
    result_queue: Any,
) -> tuple[Any, RuntimeError | None]:
  """Detects dead unfinished workers after `result_queue.get()` times out."""
  if (crash_err := _find_crashed_worker(workers, finished_workers)) is not None:
    return None, crash_err
  for wid, proc in enumerate(workers):
    if wid in finished_workers or proc.is_alive():
      continue
    # Drain briefly in case `_WorkerDone`/`_WorkerError` raced exit code 0.
    try:
      msg = result_queue.get(timeout=0.05)
      return msg, None
    except queue.Empty:
      return None, RuntimeError(
          f'Fuzz worker {wid} exited unexpectedly with exit code'
          f' {proc.exitcode}.'
      )
  return None, None


def run_parallel_pool(
    pool_config: WorkerPoolConfig,
    *,
    adapter_factory: Callable[[], dialect_adapter.DialectAdapter] | None,
    adapter_instance: dialect_adapter.DialectAdapter | None,
    clock: Callable[[], float],
    on_graph_result: Callable[[WorkerGraphResult], None],
    report_dir_env_var: str,
    resolved_binary: str,
    start_time: float,
    subprocess_runner: SubprocessRunner | None,
) -> None:
  """Runs multi-worker fuzzing across isolated worker processes.

  Each worker synthesizes and evaluates graphs independently and pushes raw
  `WorkerGraphResult` payloads to the coordinator, which invokes
  `on_graph_result` serially on the parent process.

  Args:
    pool_config: Worker pool sizing, seed, timeout, and generator settings.
    adapter_factory: Picklable zero-arg `DialectAdapter` factory (used when
      `adapter_instance` is `None`).
    adapter_instance: Optional pre-built picklable `DialectAdapter` override.
    clock: Monotonic clock callable controlling duration cutoffs.
    on_graph_result: Coordinator callback invoked serially for each completed
      `WorkerGraphResult`.
    report_dir_env_var: Environment variable pointing compilers at per-graph
      report directories.
    resolved_binary: Resolved executable path for the target compiler runner.
    start_time: Session start timestamp from `clock()`.
    subprocess_runner: Optional picklable subprocess runner override.

  Raises:
    RuntimeError: If a worker raises an unhandled exception, exits
      unexpectedly, or reports a mismatched completed graph count.
    KeyboardInterrupt: Re-raised after cleanly terminating and reaping workers.
  """
  deadline = (
      start_time + pool_config.duration_secs
      if pool_config.duration_secs > 0.0
      else None
  )
  # When using the real monotonic clock, pass the deadline to workers so they
  # can stop locally without waiting for a coordinator poll; when a custom
  # clock seam is injected (e.g. in unit tests), let the coordinator control
  # shutdown via `stop_event`.
  worker_deadline = deadline if clock is time.monotonic else None

  mp_ctx = _select_mp_context()
  get_start_method = getattr(mp_ctx, 'get_start_method', None)
  if callable(get_start_method) and get_start_method() == 'fork':
    # Collect unreachable cyclic native wrappers (for example, prior MLIR
    # `ir.Context` or Z3 objects from earlier single-worker runs in the same
    # process) before forking so child workers do not finalize parent handles
    # or thread pools during cyclic GC.
    gc.collect()
  claimed_graphs = mp_ctx.Value('q', 0)
  stop_event = mp_ctx.Event()
  result_queue = mp_ctx.Queue()
  workers: list[Any] = []
  worker_error: RuntimeError | None = None
  # Default to abort=True so any unexpected coordinator exception terminates
  # and reaps workers promptly instead of waiting unboundedly in `finally`.
  abort = True

  with tempfile.TemporaryDirectory(
      prefix='clover_graph_fuzz_pool_'
  ) as session_tmp_root:
    try:
      _start_worker_pool(
          pool_config,
          adapter_factory=adapter_factory,
          adapter_instance=adapter_instance,
          claimed_graphs=claimed_graphs,
          mp_ctx=mp_ctx,
          report_dir_env_var=report_dir_env_var,
          resolved_binary=resolved_binary,
          result_queue=result_queue,
          session_tmp_root=session_tmp_root,
          stop_event=stop_event,
          subprocess_runner=subprocess_runner,
          worker_deadline=worker_deadline,
          workers=workers,
      )
      finished_workers: set[int] = set()
      results_per_worker: collections.Counter[int] = collections.Counter()
      while len(finished_workers) < len(workers):
        if deadline is not None and clock() >= deadline:
          stop_event.set()
        msg: Any = None
        try:
          msg = result_queue.get(timeout=_WORKER_POLL_INTERVAL_SECS)
        except queue.Empty:
          msg, worker_error = _check_for_dead_worker_on_empty_queue(
              workers, finished_workers, result_queue
          )
          if worker_error is not None:
            break
          if msg is None:
            continue

        if isinstance(msg, _WorkerDone):
          finished_workers.add(msg.worker_id)
          received = results_per_worker[msg.worker_id]
          logging.debug(
              'Fuzz worker %d finished: graphs_completed=%d stop_reason=%s',
              msg.worker_id,
              msg.graphs_completed,
              msg.stop_reason,
          )
          if received != msg.graphs_completed:
            worker_error = RuntimeError(
                f'Fuzz worker {msg.worker_id} reported'
                f' graphs_completed={msg.graphs_completed}, but coordinator'
                f' received {received}.'
            )
            break
        elif isinstance(msg, _WorkerError):
          finished_workers.add(msg.worker_id)
          worker_error = RuntimeError(
              f'Fuzz worker {msg.worker_id} failed with {msg.exc_type}:'
              f' {msg.exc_msg}\n{msg.traceback_str}'
          )
          break
        elif isinstance(msg, WorkerGraphResult):
          results_per_worker[msg.worker_id] += 1
          on_graph_result(msg)
          # Check for non-zero worker crashes even while other workers stay
          # busy pushing results faster than `_WORKER_POLL_INTERVAL_SECS`.
          if (
              crash_err := _find_crashed_worker(workers, finished_workers)
          ) is not None:
            worker_error = crash_err
            break
      abort = worker_error is not None
    except KeyboardInterrupt:
      abort = True
      raise
    finally:
      _shutdown_workers(workers, stop_event, result_queue, abort=abort)

  if worker_error is not None:
    raise worker_error
