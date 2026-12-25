# Clover Multi-Op MLIR Graph Fuzzer

Usage, dialect onboarding, and triage guide for `testing/graph_fuzzer`, a
dialect-agnostic, Z3-backed multi-op MLIR DAG fuzzer that compares
Clover-generated op verifiers against handwritten C++ verifiers across live
compiler and optimizer pass pipelines.

For architecture internals, Z3 pinning, DAG wiring heuristics, and worker-pool
design, see [DESIGN.md](DESIGN.md).

## When to Use `testing/graph_fuzzer`

| Tooling | Scope | What It Exercises |
| :--- | :--- | :--- |
| [Sampler (`sampler/`)](../../sampler/DESIGN.md) | Single-op MLIR modules | Coverage-guided positive and single-fault negative op samples with unconstrained `%argK` inputs. |
| [Differential Harness (`testing/differential/`)](../differential/DESIGN.md) | Single-op MLIR corpora | Agreement between Clover C++ verifiers and `mlir::verify` across valid, single-fault, and dual-fault Z3 corpora plus mutation testing. |
| **`testing/graph_fuzzer` (this package)** | **Multi-op `func.func @main` DAGs** | **Multi-op canonicalization, CSE, fusion, and lowering pass pipelines executed via real compiler/optimizer binaries in non-fatal report mode.** |

Single-op testing validates direct verifier agreement on freshly parsed ops,
whereas `testing/graph_fuzzer` feeds multi-op DAGs (with optional single-fault
**negative leaves** at the end) into real compiler binaries so rewrite patterns
that produce, transform, or eliminate ops mid-pipeline are also verified.

## Integration Overview

To fuzz a Clover-verified MLIR dialect with `testing/graph_fuzzer`, you provide:

1.  **Precompiled `.clover.mlir` verifier IR**: Produced by
    `clover_verifier_library` (`<name>.clover.mlir`).
2.  **A `DialectAdapter` subclass**: Declares allowed element types, `mlir_bridge`
    formatting config, constant/`none`/adaptation-chain emitters, and named
    compiler runner presets.
3.  **A compiler or optimizer binary under test**: Run in an isolated subprocess.
    To report verifier disagreements, the binary writes JSONL mismatch reports
    to `$CLOVER_VERIFIER_REPORT_DIR` (or a custom `ReportBackend`); for
    crash-only fuzzing, pass `NullReportBackend()`.
4.  **A thin CLI `py_binary` (or programmatic caller)**: Registers the adapter
    with `runner.register_adapter(...)` and delegates to `cli.run_main(...)` (or
    `runner.run_fuzz_loop(...)`).

## Onboarding a Dialect

### Step 1: Subclass `DialectAdapter`

Subclass `DialectAdapter` from [dialect_adapter.py](dialect_adapter.py). See
`TestDialectAdapter` in [test_helpers.py](test_helpers.py) for a complete,
self-contained minimal example.

#### Required Abstract Interface

| Member | Kind | Responsibility |
| :--- | :--- | :--- |
| `allowed_elem_types` | `@property` | Tuple of concrete Clover element types (`BoolType`, `FloatType`, `IntegerType`, `ComplexType`, `QuantizedType`) legal for plain tensors in this dialect. |
| `bridge_config` | `@property` | `mlir_bridge.DialectBridgeConfig` specifying `constant_operand_max_ranks`, `elem_type_overrides`, `enum_attr_prefixes`, `list_attr_max_lens`, `packed_output_rank_deltas`, and `pair_matrix_attrs`. |
| `default_clover_mlir_resources` | `@property` | Tuple of filesystem or runfiles paths to precompiled `.clover.mlir` verifier modules. |
| `default_runner_name` | `@property` | Default `--runner` preset name selected when `--runner` is empty. |
| `dialect_name` | `@property` | Short dialect identifier used with `--dialect` (for example, `'mydialect'`). |
| `emit_adapt_chain(src, target, alloc_ssa)` | method | Emits deterministic generic MLIR ops adapting `PoolValue` `src` to `TensorType` `target`, or returns `None` if unsupported (for example, non-static shapes). |
| `emit_constant_op(ssa_name, const_op)` | method | Formats a dialect constant op line producing `ssa_name` for `mlir_bridge.ConstantOperand`. |
| `get_runner_spec(runner_name, extra_args=())` | method | Returns a `RunnerSpec` for `runner_name` with `extra_args` appended (use `resolve_runner_spec(...)`), raising `ValueError` for unknown names. |

#### Optional Hooks and Derived Properties

| Member | Default | Purpose |
| :--- | :--- | :--- |
| `allowed_dtypes` | derived from `allowed_elem_types` | Sorted tuple of MLIR element-type strings. |
| `default_max_rank` | `4` | Default maximum tensor rank for positive synthesis when `--max_rank` is unset. |
| `default_max_seq_len` | `4` | Default maximum list/sequence attribute length (`SynthesizerConfig` floors at `max(default_max_seq_len, effective_max_rank)`). |
| `emit_none_op(ssa_name)` | returns `None` | Formats an MLIR `none` constant op line (`() -> none`). |
| `non_bool_int_dtypes` | derived from `allowed_elem_types` | Non-boolean integer MLIR element types preferred when wiring dynamic constant-capable operands. |
| `none_capable_operands(clover_op_name)` | empty `frozenset()` | Operand member names on `clover_op_name` that may take MLIR `none`. |
| `postprocess_attributes(...)` | returns `dict(attrs)` | Dialect-specific attribute fixups for unconstrained `AnyAttr`s before emitting an op line. |
| `supports_non_tensor_shaped` | `False` | Enables Z3 runtime `shaped` supertypes (`enable_runtime_supertypes`) when the dialect accepts non-tensor `shaped` operands/results. |
| `supports_none` | `False` | Set `True` when `emit_none_op` is implemented. |

#### Implementing `RunnerSpec` and `emit_adapt_chain`

`dialect_adapter.py` provides two helpers to keep adapters concise:

*   `resolve_runner_spec(runner_specs, runner_name, dialect_label=..., extra_args=...)`:
    Looks up a `RunnerSpec` and appends `extra_args` to `base_args`. On each
    `RunnerSpec`, set `default_save_positive_rejections=True` for verifier/opt
    pipelines where positive graphs should always verify, and `False` for
    lowering pipelines that legitimately reject unsupported dialect-valid op
    combinations.
*   `emit_standard_adapt_chain(...)` + `AdaptChainBuilder`: Plans a static
    tensor adaptation chain (optional `cast`, returning early if shapes match,
    else one of 5 branches: `reshape`, right-aligned `broadcast`, same-rank
    `slice`, same-rank `pad`, or 1-D flatten -> `slice`/`pad` -> `reshape`)
    using callbacks you supply for your dialect's ops.

```python
from collections.abc import Callable, Sequence
import types
from typing import override

from clover import types as clover_types
from clover.sampler import sampler
from clover.testing import mlir_bridge
from clover.testing.graph_fuzzer import dialect_adapter

_RUNNERS = types.MappingProxyType({
    'opt': dialect_adapter.RunnerSpec(
        name='opt',
        binary_resource_path='path/to/mydialect-opt',
        env_vars={'MYDIALECT_CLOVER_MODE': 'report'},
        base_args=('--canonicalize', '--cse'),
        accepts_stdin=True,
        default_save_positive_rejections=True,
    ),
})


class MyDialectAdapter(dialect_adapter.DialectAdapter):

  @property
  @override
  def allowed_elem_types(self) -> tuple[sampler.ElementType, ...]:
    return (
        clover_types.BoolType(),
        clover_types.FloatType(clover_types.FloatFormat.F32),
        clover_types.IntegerType(32),
    )

  @property
  @override
  def bridge_config(self) -> mlir_bridge.DialectBridgeConfig:
    return mlir_bridge.DialectBridgeConfig()

  @property
  @override
  def default_clover_mlir_resources(self) -> tuple[str, ...]:
    return ('path/to/mydialect_verifiers.clover.mlir',)

  @property
  @override
  def default_runner_name(self) -> str:
    return 'opt'

  @property
  @override
  def dialect_name(self) -> str:
    return 'mydialect'

  @override
  def get_runner_spec(
      self, runner_name: str, extra_args: Sequence[str] = ()
  ) -> dialect_adapter.RunnerSpec:
    return dialect_adapter.resolve_runner_spec(
        _RUNNERS,
        runner_name,
        dialect_label=self.dialect_name,
        extra_args=extra_args,
    )

  @override
  def emit_constant_op(
      self, ssa_name: str, const_op: mlir_bridge.ConstantOperand
  ) -> str:
    return (
        f'    {ssa_name} = "mydialect.constant"()'
        f' <{{value = {const_op.value_str}}}> : () -> {const_op.tensor_type}'
    )

  @override
  def emit_adapt_chain(
      self,
      src: dialect_adapter.PoolValue,
      target: dialect_adapter.TensorType,
      alloc_ssa: Callable[[], str],
  ) -> dialect_adapter.AdaptedValue | None:
    return dialect_adapter.emit_standard_adapt_chain(
        src,
        target,
        alloc_ssa,
        emit_cast=...,
        emit_reshape=...,
        emit_broadcast=...,
        emit_slice=...,
        emit_pad=...,
    )
```

> **Picklability requirement for `--num_workers > 1`:** Multi-worker fuzzing
> spawns isolated worker processes and validates picklability upfront. Register
> a top-level class or function in `register_adapter(...)` (never a `lambda` or
> local closure), and ensure any explicit `adapter` or `subprocess_runner`
> passed to `run_fuzz_loop(...)` is also picklable.

### Step 2: Register the Adapter and Wire a CLI Binary

Create a thin entrypoint module (for example, `my_graph_fuzzer_main.py`) that
registers your adapter and calls `cli.run_main(...)`:

```python
from collections.abc import Sequence

from absl import app
from clover.testing.graph_fuzzer import cli
from clover.testing.graph_fuzzer import runner
from my_pkg import my_adapter


def main(argv: Sequence[str]) -> None:
  runner.register_adapter('mydialect', my_adapter.MyDialectAdapter)
  cli.run_main(
      argv,
      default_dialect='mydialect',
      repro_cmd_prefix='bazel run //my_pkg:my_graph_fuzzer_main --',
  )


if __name__ == '__main__':
  app.run(main)
```

In your `BUILD` file, depend on `:cli`, `:runner` (and `:dialect_adapter` in
your adapter library), and include both the `.clover.mlir` spec(s) and runner
executable(s) in `data`:

```python
py_binary(
    name = "my_graph_fuzzer_main",
    srcs = ["my_graph_fuzzer_main.py"],
    data = [
        "//my_pkg:mydialect-opt",
        "//my_pkg:mydialect_verifiers.clover.mlir",
    ],
    deps = [
        ":my_adapter",
        "@abseil-py//absl:app",
        "//clover/testing/graph_fuzzer:cli",
        "//clover/testing/graph_fuzzer:runner",
    ],
)
```

If `--dialect` is omitted and `default_dialect` is empty, `cli.run_main`
automatically selects the sole registered dialect when exactly one adapter is
registered.

## Compiler Report Contract & `ReportBackend`

For each graph, `runner.py` creates an isolated temporary directory and passes
its path in `backend.env_var_name` (by default `CLOVER_VERIFIER_REPORT_DIR`),
merged with `runner_spec.env_vars`:

*   If `runner_spec.accepts_stdin` is `True`, the synthesized MLIR module is
    piped on `stdin` (`cmd = [binary_path, *base_args]`).
*   If `runner_spec.accepts_stdin` is `False`, the MLIR module is written to
    `<tmp_dir>/input.mlir` and passed positionally
    (`cmd = [binary_path, *base_args, input_path]`).

### Default `JsonlReportBackend` Format

By default (`report_backend=None`), `runner.py` uses `JsonlReportBackend`:

*   **Per-graph reports read from `$CLOVER_VERIFIER_REPORT_DIR`**: Files named
    `clover_verifier_report.<suffix>.jsonl` (one JSON object per line):

    ```json
    {"op_name": "mydialect.reshape", "kind": 1, "normalized_diag": "shape mismatch", "clover_spec_loc": "mydialect_ops.clover:42:5", "dialect": "mydialect"}
    ```

    `kind` accepts either an integer (`0` = `UNSPECIFIED`, `1` =
    `HANDWRITTEN_OK_CLOVER_ERR`, `2` = `HANDWRITTEN_ERR_CLOVER_OK`) or a string
    name with an optional `MISMATCH_KIND_` prefix (for example,
    `"HANDWRITTEN_OK_CLOVER_ERR"` or `"MISMATCH_KIND_HANDWRITTEN_ERR_CLOVER_OK"`).
*   **Session persistence (`--report_dir`)**: Net-new deduplicated mismatches
    are appended to
    `<report_dir>/clover_verifier_report.fuzzer.<pid>.jsonl`.

### Crash-Only or Custom Wire Formats

*   **Crash-only fuzzing (no compiler mismatch instrumentation)**: Pass
    `report_backend=runner.NullReportBackend()` to `cli.run_main` or
    `runner.run_fuzz_loop`. The fuzzer still checks crashes, timeouts, and
    positive rejections.
*   **Custom wire format (for example, protobuf)**: Implement the
    `runner.ReportBackend` protocol (`env_var_name`, `parse_report_dir`,
    `append_mismatches`) and pass it via `report_backend=...`. `ReportBackend`
    runs strictly in the parent coordinator process, so it does not need to be
    picklable.

## Running Fuzzing Sessions

### Common CLI Workflows

Smoke test with 10 graphs (the default when both `--num_graphs` and
`--duration_secs` are `0`), saving reports and annotated `.mlir` reproducers:

```bash
OUT_DIR="$(mktemp -d)"

bazel run //my_pkg:my_graph_fuzzer_main -- \
  --dialect=mydialect \
  --num_graphs=10 \
  --ops_per_graph_min=5 \
  --ops_per_graph_max=8 \
  --negative_leaf_prob=0.2 \
  --report_dir="$OUT_DIR/reports" \
  --save_interesting_mlir_dir="$OUT_DIR/repros" \
  --alsologtostderr
```

Focused op subset with a fixed seed and single-worker execution (handy for
debugging):

```bash
OUT_DIR="$(mktemp -d)"

bazel run //my_pkg:my_graph_fuzzer_main -- \
  --dialect=mydialect \
  --seed=42 \
  --num_graphs=20 \
  --num_workers=1 \
  --ops=mydialect.add,mydialect.reshape \
  --save_interesting_mlir_dir="$OUT_DIR/repros" \
  --alsologtostderr
```

Time-budgeted multi-worker sweep (auto-scaling `--num_workers=0` up to 8 CPUs):

```bash
OUT_DIR="$(mktemp -d)"

bazel run //my_pkg:my_graph_fuzzer_main -- \
  --dialect=mydialect \
  --duration_secs=120 \
  --num_workers=0 \
  --report_dir="$OUT_DIR/reports" \
  --save_interesting_mlir_dir="$OUT_DIR/repros" \
  --alsologtostderr
```

### CLI Flags Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--clover_mlir` | `[]` | Repeatable override path (disk or runfiles) to `cloverc`-compiled `.clover.mlir` verifier modules (not target IR graphs). Empty uses `adapter.default_clover_mlir_resources`. |
| `--dialect` | `""` | Registered `DialectAdapter` name (empty uses `default_dialect` or the sole registered dialect). |
| `--duration_secs` | `0.0` | Wall-clock fuzzing budget in seconds (`0` disables the time limit; if `--num_graphs` is also `0`, defaults to `10` graphs). |
| `--extra_runner_args` | `[]` | Repeatable extra flags appended to the runner command (for example, `--extra_runner_args=--mlir-print-ir-after-failure`). |
| `--max_dim` | `8` | Maximum static tensor dimension size for synthesized ops (`>= 1`). |
| `--max_rank` | `None` | Optional maximum tensor rank (`None` uses `adapter.default_max_rank`). |
| `--max_tensor_size` | `0` | Maximum total static tensor element count (`0` auto-scales to `max(4096, max_dim ** max_rank)` so Z3 avoids nonlinear product constraints). |
| `--negative_leaf_prob` | `0.10` | Probability (`[0.0, 1.0]`) of ending a graph with a single-fault negative leaf op. |
| `--num_graphs` | `0` | Maximum graphs to run (`0` runs until `--duration_secs` elapses, or defaults to `10` when `--duration_secs` is also `0`). |
| `--num_workers` | `0` | Worker process count (`0` auto-scales to `min(8, available CPUs)`; `1` runs sequentially in-process; `> 1` spawns isolated worker processes). |
| `--ops` | `[]` | Comma-separated op allowlist (Clover struct name, short struct name, or MLIR mnemonic). Empty enables all Z3-supported ops in the spec. |
| `--ops_per_graph_max` | `32` | Inclusive maximum primary synthesized ops per graph (excluding constants and adapters). |
| `--ops_per_graph_min` | `8` | Inclusive minimum primary synthesized ops per graph (excluding constants and adapters). |
| `--report_dir` | `""` | Optional directory where deduplicated net-new mismatches are persisted via `ReportBackend`. |
| `--runner` | `""` | Named runner preset from `adapter.get_runner_spec` (empty selects `adapter.default_runner_name`; not a filesystem path). |
| `--save_interesting_mlir_dir` | `""` | Optional root directory for saving annotated reproducers under `mismatches/`, `crashes/`, and `positive_rejections/`. |
| `--save_positive_rejections` | `auto` | Save non-mismatch positive rejections (`auto` delegates to `RunnerSpec.default_save_positive_rejections`; `true`/`false` overrides). |
| `--seed` | `None` | Base RNG seed (`graph_index` `i` uses `seed + i`; worker `w` starts at `seed + w * 1_000_003`). When omitted, picks a fresh random seed and logs it. |
| `--subprocess_timeout_secs` | `30.0` | Per-graph compiler subprocess timeout in seconds; timed-out runs are killed and classified as compiler crashes. |

### Programmatic Usage

For test harnesses or custom drivers, construct `runner.RunConfig` directly and
call `runner.run_fuzz_loop(...)`:

*   `RunConfig` exposes additional fields not wired as CLI flags, including
    `report_mismatch_kinds` (`frozenset[int] | None` to filter which
    `MismatchKind` values are deduplicated/reported), `SynthesizerConfig`
    options (`min_dim`, `max_seq_len`, `max_variadic_len`,
    `static_shapes_only`, `solver_rlimit`, `solver_timeout_ms`), and
    `GraphGeneratorConfig` options (`dynamic_const_operand_prob`,
    `none_operand_prob`).
*   `run_fuzz_loop(...)` accepts injectable `adapter`, `binary_path`, `clock`,
    `report_backend`, and `subprocess_runner` arguments for hermetic testing
    without spawning real compiler binaries.

## Interpreting Results & Reproducing Failures

### Scoreboard Output

At completion (or on `Ctrl-C`, which cleanly terminates workers and prints
partial stats), `runner.py` logs a `FuzzScoreboard`:

```text
Clover graph fuzzer scoreboard:
  graphs_run: 20 (positive=18, negative=2)
  ops_emitted: 245
  adapters_emitted: 31
  z3_unsat_fallbacks: 4
  unique_mismatches_found: 2 (HANDWRITTEN_OK_CLOVER_ERR=1, HANDWRITTEN_ERR_CLOVER_OK=1)
  compiler_crashes: 0
  positive_rejections: 0
  elapsed_secs: 14.37
```

*   `adapters_emitted`: Non-constant adapter ops inserted to bridge pool type
    mismatches.
*   `z3_unsat_fallbacks`: Times a pinned positive solve fell back to an unpinned
    solve (plus adapters during wiring).

### Reproducer Directory Layout and Triage

When `--save_interesting_mlir_dir` is set, noteworthy graphs are written as
`graph_seed_<graph_seed>_{pos,neg}.mlir`:

| Outcome | Directory | How to Triage |
| :--- | :--- | :--- |
| `HANDWRITTEN_OK_CLOVER_ERR` on `*_neg.mlir` | `mismatches/` | **Usually expected** when the negative leaf violates a Clover constraint that the handwritten verifier does not check yet. |
| `HANDWRITTEN_OK_CLOVER_ERR` on `*_pos.mlir` | `mismatches/` | **Investigate**: either Clover rejected valid IR (spec bug), a compiler pass produced invalid IR, or an adapter emitted an invalid op. |
| `HANDWRITTEN_ERR_CLOVER_OK` (either `pos` or `neg`) | `mismatches/` | **Investigate**: handwritten verifier rejected an op that Clover accepted (missing constraint in `.clover` spec or pass bug). |
| `compiler_crashes` (`crashed=True`) | `crashes/` | **Investigate**: signal exit (`< 0` or `>= 128`), sanitizer error, `Assertion`/`FATAL`/`LLVM ERROR:`/`Stack dump:`, or timeout exceeding `--subprocess_timeout_secs`. |
| `positive_rejections` | `positive_rejections/` | **Runner-dependent**: unexpected on verifier/opt passes; often expected on lowering pipelines that accept a narrower op subset. |

Every saved `.mlir` file starts with comment headers recording the exact graph
seed (plus `worker_id`, `worker_seed`, and `local_graph_index` in multi-worker
runs), direct runner args, a `--num_workers=1` session replay command, negative
target metadata, mismatch details, and up to 12 lines of compiler `stderr`. To
replay a crash or mismatch directly, invoke the configured runner binary with
the environment variables and flags recorded in `// Direct runner args:` on the
saved `.mlir` file (via `stdin` or as a positional argument depending on
`RunnerSpec.accepts_stdin`).

## Running Unit Tests

All core modules have hermetic unit tests using `TestDialectAdapter`:

```bash
bazel test //clover/testing/graph_fuzzer/...
```
