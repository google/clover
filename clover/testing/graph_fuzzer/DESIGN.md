# Clover Multi-Op MLIR Graph Fuzzer: Design

This document describes the architecture, synthesis strategy, DAG wiring,
parallel worker pool, and crash/mismatch handling of `testing/graph_fuzzer`. For
CLI usage, onboarding a dialect, and reproducer triage, see
[README.md](README.md).

## Motivation

Clover's per-op samplers (`DiverseSampler` and `NegativeSampler` in
[sampler/DESIGN.md](../../sampler/DESIGN.md)) and differential harness
([testing/differential/DESIGN.md](../differential/DESIGN.md)) synthesize and test
standalone single-op MLIR modules where every operand is an unconstrained
function argument. While effective at catching direct verifier mismatches,
single-op tests do not exercise multi-op compiler pipelines (canonicalization,
CSE, fusion, or lowering) where passes create, fold, or rewrite operations
mid-compilation.

`testing/graph_fuzzer` closes that gap by chaining Z3-synthesized ops into
multi-op `func.func @main` DAGs—optionally terminated by a single-fault
**negative leaf**—and executing real compiler/optimizer binaries in isolated
subprocesses.

## High-Level Architecture

```mermaid
flowchart TD
  AD["DialectAdapter (dialect_adapter.py)<br/>element types, .clover.mlir specs, constant/none/adapt emitters, RunnerSpecs"]
  SYN["Z3OpSynthesizer (z3_synthesizer.py)<br/>caches samplers, pins pool TensorTypes in Z3"]
  GEN["GraphGenerator (graph_generator.py)<br/>sink-biased SSA pool, 3-stage fallback, negative leaf"]
  POOL["WorkerPool & Runner (worker_pool.py, runner.py)<br/>spawn/fork workers, disjoint seeds, POSIX process-group isolation"]
  COMP["Compiler Subprocess<br/>reads MLIR (stdin or file), writes reports to $CLOVER_VERIFIER_REPORT_DIR"]
  COORD["Coordinator (runner.py)<br/>ReportBackend, MismatchKey dedup, FuzzScoreboard, .mlir reproducers"]

  AD --> SYN
  AD --> GEN
  SYN --> GEN
  GEN --> POOL
  AD --> POOL
  POOL --> COMP
  COMP --> COORD
```

| Module | Responsibility |
| :--- | :--- |
| [cli.py](cli.py) | Shared `absl.flags` definitions, `build_run_config()`, and `run_main()` entrypoint. |
| [dialect_adapter.py](dialect_adapter.py) | `DialectAdapter` ABC, context-free `TensorType`, `PoolValue`, `RunnerSpec`, `AdaptChainBuilder`, and `emit_standard_adapt_chain()`. |
| [graph_generator.py](graph_generator.py) | `GraphGenerator`: lazy sink-biased SSA pool, 3-stage positive solve/fallback, negative-leaf wiring, and `func.func @main` assembly. |
| [runner.py](runner.py) | Adapter registry, `ReportBackend` (`JsonlReportBackend`, `NullReportBackend`), `MismatchKey` deduplication, crash detection, reproducers, and `FuzzScoreboard`. |
| [test_helpers.py](test_helpers.py) | Minimal `TestDialectAdapter` fixture for hermetic unit tests. |
| [worker_pool.py](worker_pool.py) | POSIX process-group subprocess runner and `spawn`/`fork` multi-worker pool with disjoint seed striding and bounded shutdown. |
| [z3_synthesizer.py](z3_synthesizer.py) | `Z3OpSynthesizer`: caches `.clover.mlir` modules, `StructMeta`, bounds, and per-op samplers; translates pool types into Z3 schema pins. |

## Context-Free `TensorType` and Dialect Isolation

[dialect_adapter.py](dialect_adapter.py) defines a frozen `TensorType(shape,
dtype)` dataclass rather than using `mlir.ir.RankedTensorType` /
`mlir.ir.UnrankedTensorType` or `clover.types`:

*   **Unified ranked and unranked representation**: Upstream MLIR Python bindings
    split ranked and unranked tensors into separate classes and require an
    active `mlir.ir.Context` plus C++ dialect registration for custom element
    types. `clover.types` similarly has no standalone Python `TensorType`.
*   **Zero C++ dialect coupling**: Like [mlir_bridge.py](../mlir_bridge.py),
    `TensorType`, `AdaptChainBuilder`, and `DialectAdapter` exchange MLIR types
    and emit ops strictly as generic MLIR assembly strings. Because the fuzzer
    process never links or loads target C++ dialect libraries, compiler crashes
    in C++ passes stay isolated inside child subprocesses and cannot corrupt or
    abort the fuzzer coordinator.

## Per-Op Z3 Synthesis and Schema Pinning

`Z3OpSynthesizer` in [z3_synthesizer.py](z3_synthesizer.py) bridges Clover's
single-op samplers into multi-op DAG construction:

1.  **Session-wide caching**: Parses `.clover.mlir` verifier modules once into
    a shared `ir.Context` (closed deterministically via context manager),
    extracts `StructMeta` and `constant_operand_sources`, derives evaluation
    bounds via `mlir_bridge.derive_sampler_bounds`, and lazily instantiates
    per-op `DiverseSampler` (`assert_verifier=True`) and `NegativeSampler`
    (`assert_verifier=False`) instances. Any op whose verifier uses constructs
    unsupported by `z3_emitter` is logged and recorded in `skipped_ops` rather
    than aborting the session.
2.  **Schema pinning (`_build_pin_dict`, `_pin_single_tensor`)**: To consume an
    existing SSA value from the DAG pool, `synthesize_positive` translates each
    pinned `TensorType`, variadic arity (`len(<member>)`), and absent `none`
    operand (`<member>.is_some = False`) into Clover `OpSchema` path pins and
    calls `pos_sampler.sample_one(pinned=..., block_in_solver=False,
    allow_duplicate=True)`.
    *   Because `sample_one(..., pinned=...)` enforces pins inside a temporary
        Z3 `push()`/`pop()` frame with permanent bucket pruning disabled, a
        pin-specific `unsat` never pollutes later solves.
    *   Setting `block_in_solver=False` and `allow_duplicate=True` ensures
        long-running fuzzing sessions can revisit ops with small valid domains
        (such as a 1-D permutation) across thousands of graphs.
    *   When a constant-capable operand (one read via `clover.constant_int(s)`)
        is pinned to a dynamic SSA pool value, `_build_pin_dict` pins its
        auxiliary `<const_var>.is_some` schema gate to `False` so Z3 validates
        the dynamic-operand path and `mlir_bridge` does not materialize an
        `arith.constant`-style operand.
3.  **Linearizing Z3 tensor volume caps (`auto_max_tensor_size`)**: When
    `SynthesizerConfig.max_tensor_size` is `None` (default), it auto-scales to
    `max(4096, max_dim ** max_rank)` (`_DEFAULT_MAX_TENSOR_SIZE = 4096`).
    Keeping `max_tensor_size >= max_dim ** max_rank` lets `sampler/schema.py`
    omit expensive nonlinear degree-`max_rank` product constraints (`prod(dims)
    <= max_tensor_size`) from Z3 while still keeping synthesized tensors compact
    for compiler passes. `Z3OpSynthesizer` also caps `guard_check_rlimit` at
    `_MAX_GUARD_CHECK_RLIMIT = 250_000` to avoid stalling on hard guard checks
    and floors `max_int_attr` at `_MIN_INT_ATTR_BOUND = 8` so integer
    attributes keep a useful search range when `max_dim` is small.
4.  **Bounded negative-leaf probing (`synthesize_negative`)**: Shuffles live
    assertion indices for the chosen op and probes up to
    `_MAX_NEGATIVE_PROBES_PER_CALL = 8` assertions via
    `neg_sampler.sample_invalid_for_assertion(..., block_in_solver=False,
    allow_duplicate=True)` (with `min_dim=0`, `static_shapes_only=False`). Any
    assertion index that fails `_MAX_FAILED_NEGATIVE_PROBES = 2` consecutive
    times is retired for the remainder of that synthesizer's lifetime.

## Multi-Op DAG Generation and Adaptation Fallback

`GraphGenerator` in [graph_generator.py](graph_generator.py) builds each
`func.func @main` body step by step using a lazy SSA value pool:

*   **Lazy SSA pool and fresh-input decay**: Each graph starts with an empty
    pool. For each non-constant, non-`none` operand, the generator introduces a
    fresh `%argK` function parameter with probability `max(0.15, 1.0 / (1.0 +
    0.5 * len(pool)))` (`_MIN_FRESH_PROB = 0.15`, `_POOL_DECAY_FACTOR = 0.5`),
    and otherwise draws from statically-shaped pool values (`static_pool()`).
    The 15% floor prevents multi-op graphs from collapsing into single linear
    chains as the pool grows.
*   **Sink-biased pool selection**: Pool draws weight unconsumed SSA values
    (current DAG sinks) at `2.0` (`_UNCONSUMED_DRAW_WEIGHT`) versus `1.0`
    (`_CONSUMED_DRAW_WEIGHT`) for already-consumed values, favoring deeper
    chains while still producing multi-consumer fan-out DAGs.
*   **`none` and dynamic constant-capable operands**:
    *   `none`-capable operands (reported by `adapter.none_capable_operands`)
        substitute `adapter.emit_none_op` with probability `none_operand_prob`
        (`0.25`) when `adapter.supports_none` is `True`.
    *   Constant-capable operands (`constant_operand_members`) are wired from
        the pool (preferring `non_bool_int_dtypes` when available) with
        probability `dynamic_const_operand_prob` (`0.20`), and otherwise left
        for Z3/`mlir_bridge` to materialize via `adapter.emit_constant_op`.
*   **Three-stage positive solve and adaptation fallback**:
    1.  Attempt `synthesize_positive` with all drawn pool `TensorType`s pinned,
        plus `variadic_counts` and `none_operands`.
    2.  If Z3 returns `None` (`unsat`/`unknown`) when pins were present,
        increment `num_unsat_fallbacks` and retry **unpinned** (retaining
        `none_operands` and `variadic_counts`); if still `None` with
        `variadic_counts`, retry with `none_operands` only.
    3.  When wiring `_wire_and_emit_op`, if a drawn pool value `src_val` already
        equals the synthesized operand's `TensorType`, wire it directly.
        Otherwise, call `adapter.emit_adapt_chain(src_val, target_type,
        alloc_ssa)`. Any emitted intermediate and final adapted SSA values are
        appended to `pool` and marked consumed so they are not re-exported as
        extra function outputs. If adaptation returns `None`, the generator falls
        back cleanly to a fresh `%argK` parameter.
*   **Standard 5-branch static adaptation chain (`emit_standard_adapt_chain`)**:
    When element types differ, emits `emit_cast` first; if shapes already match,
    returns immediately. Otherwise picks the simplest of five legal shape
    conversions: (1) equal-element `emit_reshape`, (2) right-aligned
    `emit_broadcast`, (3) same-rank shrink via `emit_slice`, (4) same-rank grow
    via `emit_pad`, or (5) flatten to 1-D -> `emit_slice`/`emit_pad` ->
    `emit_reshape`. A `can_pad(target.dtype)` guard
    runs before any SSA names are allocated so unsupported dtypes fail cleanly
    with `None`.
*   **Negative leaf injection and module assembly**: With probability
    `negative_leaf_prob` (`0.10`), `generate()` emits `target_ops - 1` positive
    ops followed by one single-fault negative leaf whose static operands
    opportunistically draw from `static_pool()` (bridged via exact match or
    `emit_adapt_chain`, else `%argK`). Finally, `_assemble_module` returns all
    unconsumed pool sinks (or `pool[-1]` if every value was consumed) from
    `func.func @main` so dead-code elimination passes cannot discard the DAG.

## Subprocess Isolation and Parallel Worker Pool

[worker_pool.py](worker_pool.py) isolates both compiler execution and multi-core
synthesis:

*   **POSIX process-group isolation (`default_subprocess_runner`)**: Launches
    each compiler invocation in a fresh session (`start_new_session=True` on
    POSIX), decodes `stdout`/`stderr` with `errors='replace'` so crashing native
    binaries emitting non-UTF-8 bytes cannot raise `UnicodeDecodeError`, and
    reaps the entire process group (`os.killpg(..., signal.SIGKILL)`) on
    timeout or exception so grandchild processes never leak.
*   **Context selection (`spawn` vs. pre-Z3 `fork`)**: `_select_mp_context`
    prefers `'spawn'` whenever a standalone Python executable is available so
    workers never inherit parent Z3 or MLIR state; on POSIX embedded-Python
    binaries where `multiprocessing.spawn.get_executable()` is unavailable, it
    falls back to `'fork'`—safe because `run_fuzz_loop` launches the pool
    before any Z3 or `ir.Context` is created in the coordinator process.
*   **Disjoint per-worker seeds**: Worker `w` uses base seed
    `worker_seed(base_seed, w) = base_seed + w * 1_000_003`
    (`WORKER_SEED_STRIDE`). Worker `0` matches the single-worker seed sequence,
    while distinct workers explore disjoint seeds and never collide on
    `graph_seed_<seed>_{pos,neg}.mlir` reproducer filenames.
*   **Single-writer coordinator**: Workers dynamically claim graph slots via a
    shared lock-protected `Value('q', 0)` counter, synthesize and evaluate
    graphs into per-graph directories under a session temp root, and push
    `WorkerGraphResult` messages to `result_queue`. Only the coordinator parses
    reports, cleans up per-graph temp dirs, updates `seen_mismatches`,
    appends to `report_dir`, and writes reproducer files.
*   **Signal handling and bounded teardown**: Workers ignore `SIGINT` (leaving
    Ctrl-C handling to the coordinator) and translate `SIGTERM` to `SystemExit`
    so active compiler process groups are killed via `Popen`'s context manager.
    During teardown, `_shutdown_workers` drains `result_queue` while joining to
    prevent pipe deadlocks and shares a single `_WORKER_SHUTDOWN_GRACE_SECS`
    (`2.0` s) deadline before `SIGKILL`. The coordinator also detects silent
    worker deaths (`exitcode != 0`) and completed-graph count mismatches.

## Crash Classification, Deduplication, and Reproducibility

In [runner.py](runner.py):

*   **Crash classification (`is_compiler_crash`)**: Returns `True` on
    `timed_out`, signal/abnormal exit codes (`returncode < 0` or `returncode >=
    128`), sanitizer output (`AddressSanitizer`, `MemorySanitizer`,
    `UndefinedBehaviorSanitizer`) regardless of exit code, or non-zero exit
    accompanied by assertion/crash markers (`Assertion \``, `Check failed:`,
    `FATAL`, `LLVM ERROR:`, `PLEASE submit a bug report`, `Stack dump:`).
*   **Positive rejections**: A positive graph with `not crashed`, `returncode !=
    0`, and zero emitted mismatches is counted under `positive_rejections`.
*   **Session deduplication (`MismatchKey`)**: Mismatches (optionally filtered
    by `RunConfig.report_mismatch_kinds`) are deduplicated across the session by
    `(clover_spec_loc, kind, normalized_diag, op_name)`.
*   **Determinism and reproducibility**: Graph topology, op selection, and
    worker seed striding are deterministic functions of `seed`. Because Z3's
    internal C++ pointer hashing can vary across OS processes (see
    [sampler/DESIGN.md §3.6](../../sampler/DESIGN.md#36-determinism-and-reproducibility)),
    always treat saved `.mlir` reproducer files—rather than cross-process
    `--seed` replay alone—as the ground-truth reproducer for compiler bugs and
    verifier mismatches.
