# Clover differential test harness: design

The harness checks generated Clover verifiers against upstream `mlir::verify`
(plus, for TFL, the dialect's runtime constraints). Assert-level divergence
pragmas (`# clover: <kind>(<DOC> #<N>)`, see
[docs/LANGUAGE.md](../../docs/LANGUAGE.md#directives-and-divergence-annotations))
say which disagreements are expected.

## Pipeline

1.  **Corpus generation** (`diff_corpus_gen_main.py`, run by the
    `clover_differential_test` genrule in
    `testing/differential/build_defs.bzl`). For each op in the compiled
    `.clover.mlir`, Z3 (`z3_emitter`, `sampler`) produces:

    -   *valid* records: inputs that satisfy every assert;
    -   *single-fault* records: inputs that violate exactly one assert site,
        with the asserts before it held (later asserts are relaxed through unsat
        cores when they conflict);
    -   *dual-fault* records: two violated sites, to check assert ordering;
    -   checked-in *seed* records (e.g. `dialects/tfl/tfl_reshape_pad_seeds.jsonl`).

    `testing/mlir_bridge.py` renders each sample as MLIR text. Every record
    carries `mode`, `divergence_kind`, the expected Clover and upstream
    diagnostic substrings, and its `source` (`sampler`, `probe`, `fault`,
    `seed`). Checked-in `clover_differential_test` targets use reduced valid
    sampling defaults (`samples_per_op = 4`, `probe_budget = 12`) while
    preserving full fault-site coverage; standalone `diff_corpus_gen_main` and
    `mutation_runner` keep the full settings (`12` valid + `24` probes).
    Per-dialect tuning lives in `*_diff_config.json` (`diff_config.py`).

    The macro splits generation into `corpus_shards` genrules (default 8, each
    with `--max_workers=2`): shard `i` covers the `i`-th round-robin share of
    the selected ops sorted by name, and a final genrule concatenates the shards
    in index order into `<name>_corpus.jsonl`. Every op runs in its own forked
    worker either way, so the concatenated corpus has the same records as an
    unsharded run. The slowest single op bounds the wall time (about 25 seconds
    for e2e `test.SegmentedOp`).
2.  **Harness** (`diff_harness.{h,cc}`, the generated `*_diff_test` cc_test).
    For each record it parses the MLIR, runs the Clover verifier, upstream
    `mlir::verify` and (if registered) runtime constraints, and checks the
    outcome against the record's mode and divergence kind (table below).
    `--result_json` writes per-record outcomes (`clover_ok`, `upstream_ok`,
    `runtime_ok`, `failed_check`).
3.  **Mutation runner** (`mutation_runner.py`, `spec_mutation.py`,
    `mutation_report.py`, `mutation_targets.py`). Measures how many mutants the
    harness catches. It preloads per-op base and seed corpora once across sites.
    C++ mutation (`--mode=cpp`) disables one C++ assert at a time
    (`CLOVER_SKIP_ASSERT`) on the cached per-op corpus. Spec mutation
    (`--mode=spec`) removes the site from the spec, regenerates only that op's
    corpus (`--base_corpus` reuses unchanged ops when generating multi-op
    corpora), and counts a catch when a mutant-valid input is rejected upstream
    (or an upstream-rejected fault is accepted by Clover). Surviving
    upstream-enforced sites are classified by a Z3 equivalence check.

## Divergence kinds

The harness's per-kind expectations apply to fault records (valid records carry
no kind: Clover, upstream and runtime constraints must all accept them). In
every fault record Clover must reject, with the assert's message as a substring.
"Upstream" below means `mlir::verify`; for `runtime-constraint` it also includes
the dialect runtime constraints.

| Kind                     | Upstream must  | Upstream    | Corpus / runner   |
:                          :                : substring   :                   :
:                          :                : checked     :                   :
| :----------------------- | :------------- | :---------- | :---------------- |
| *(none)*                 | reject         | yes         | upstream-enforced |
| `truncated-diagnostic`   | reject         | yes         | upstream-enforced |
:                          :                : (Clover's   :                   :
:                          :                : message, a  :                   :
:                          :                : truncation  :                   :
:                          :                : of          :                   :
:                          :                : upstream's) :                   :
| `runtime-constraint`     | reject (verify | yes, in     | upstream-enforced |
:                          : or runtime)    : either      :                   :
:                          :                : diagnostic  :                   :
| `stricter-than-upstream` | accept         | no          | Clover-only       |
:                          : (single-fault) :             :                   :
| `kernel-derived`         | anything       | no          | Clover-only       |
| `upstream-quirk`         | anything       | no          | upstream-enforced |
:                          :                :             : in spec mutation  :
| `upstream-crash`         | anything       | no          | Clover-only       |
| `sampler-unviolable`     | n/a: no fault  | n/a         | must be           |
:                          : record         :             : unviolable        :

A `stricter-than-upstream` single-fault record that upstream rejects fails as
`contradictory_stricter_than_upstream_marker`: the marker is wrong. A
`sampler-unviolable` site that Z3 can violate fails corpus generation.

### Examples

**`truncated-diagnostic`**: `dialects/tfl/tfl_ops.clover:1040`. Upstream's
`AreCastCompatible` diagnostic ends with a constructed type that Clover omits,
so Clover's message is a truncation that upstream's diagnostic contains:

```python
# clover: truncated-diagnostic(FINDINGS_TFL #20)
assert tfl_helpers.same_or_quantized_element_types(
    self.output.element_type, self.input.element_type
), (f"requires 'output' type {self.output.type} to be cast compatible"
    ' with expected type')
```

**`runtime-constraint`**: `dialects/tfl/tfl_ops.clover:965`. `tfl.reshape`'s shape
operand dtype; the harness accepts a rejection from either upstream verify or
`VerifyTflRuntimeConstraints`:

```python
# clover: runtime-constraint(FINDINGS_TFL #2)
assert self.shape.element_type == i32, (
    'operand #1 must be tensor of 32-bit signless integer values')
```

**`stricter-than-upstream`**: `test/e2e_ops.clover:16`. Upstream's
`IntNonNegative` confinement accepts 101; Clover caps the value at 100, so
upstream must accept the single-fault record:

```python
# clover: stricter-than-upstream(FINDINGS_TEST #1)
assert self.non_neg <= e2e_helpers.MAX_CONFINED_VALUE, 'non_neg exceeds 100'
```

**`kernel-derived`**: `dialects/tfl/tfl_ops.clover:766`. The TFLite pad kernel's
`Prepare` rejects paddings whose second dimension is not 2; upstream verify may
or may not:

```python
# clover: kernel-derived(FINDINGS_TFL #21)
assert tfl_helpers.padding_second_dim_is_2(self.padding), (
    'paddings second dimension must be 2 (from TFLite kernel Prepare)')
```

**`sampler-unviolable`**: `dialects/tfl/tfl_ops.clover:786`. Constant operands are
sampled with static shapes, so the paddings count always equals `2 * rank`; the
site gets no fault record, and the hand-written C++ tests cover it:

```python
# clover: sampler-unviolable(FINDINGS_TFL #21)
assert len(pad_vals) == 2 * len(self.input.shape), (
    'paddings element count must equal 2 * input rank (from TFLite'
    ' kernel Prepare)')
```

**`upstream-quirk`, `upstream-crash`**: no current uses. They mark asserts where
upstream verify behaves non-standardly (quirk) or crashes on the invalid input
(crash); the harness then checks only that Clover rejects. For example, a guard
Clover needs because upstream would dereference a missing operand:

```python
# clover: upstream-crash(FINDINGS_TFL #N)
assert self.bias is not None, 'bias must be present'
```

## Determinism

Corpus generation is deterministic for a fixed binary: workers are forked fresh
per op and start from an empty cyclic-GC state, and Z3 runs under resource
limits rather than timeouts. Corpora are not byte-stable across refactors of the
generator, though: Z3's models depend on AST-id reuse, which depends on when
Python releases Z3 objects. Verify such refactors with
`corpus_summary --corpus=new.jsonl --baseline=old.jsonl` (same fault-site
coverage, fault case ids and record sources) plus the mutation-runner tables,
not with SHAs. If byte-stable refactors become important, make Z3 object
lifetimes explicit (`gc.disable` plus keeping models and expressions alive for
the whole op) or give each assert site its own Z3 context.

## Adding a new dialect to the harness

The generic code (corpus generation, harness, mutation runner) has no
dialect-specific branches and no table of known dialects. A dialect plugs in
from BUILD:

1.  Compile its spec with `clover_verifier_library`, which also produces the
    `.clover.mlir` corpus input (and an `emit_mutation_hooks = True` sibling if
    measuring mutation scores). Op metadata comes from the dialect's TableGen
    through TableGen's JSON backend (`clover-tblgen`, via
    `gentbl_json_library`); a generic ODS-introspection extractor is out of
    scope.
2.  Add a `clover_differential_test` with `dialect_class` (the C++ dialect class
    the harness loads, e.g. `::mlir::TFL::TensorFlowLiteDialect`),
    `dialect_deps`, `op_header`, and optionally `findings_doc`, `seed_corpus`
    and `diff_config` (plus a `clover_mutable_differential_binary` sibling for
    mutation runs). Add a `clover_z3_test` for the Z3-side checks.
3.  Put op-specific tuning in a `*_diff_config.json` next to the spec (see
    `diff_config.py`): `bounds` sets the rank, size and int-attribute domain of
    the Z3 checks and MLIR rendering (corpus sampling only raises its own limits
    to match), and `upstream_diagnostics` maps a Clover assert message to the
    different diagnostic upstream reports for the same violation.
4.  To include a dialect in mutation runs, define a `clover_mutation_runner`
    target in the dialect package (for example `dialects/tfl:mutation_runner`
    or `dialects/tfl:combined_mutation_runner` where available;
    `testing/differential:mutation_runner` covers the core `test/` ops) with
    `ir_to_cpp`, `corpus_files`, `op_generic_binaries`, and optional
    `op_handwritten_binaries` / `diff_configs` / `seed_corpora`. No edits to
    `mutation_runner.py` or `mutation_targets.py` are needed.

In-tree examples: `test/BUILD` (`::mlir::test::TestDialect`),
`testing/differential/BUILD` (core e2e `clover_mutation_runner`), and
`dialects/tfl/BUILD` (`::mlir::TFL::TensorFlowLiteDialect` and TFL/combined
runners where present).
*(Note: the illustrative `dialects/tfl` package referenced in this document is
not yet included in the open-source release.)*

## Running the tests

Corpus generation and the Z3 checks take tens of seconds to a couple of minutes,
so the generated `*_diff_test` and `clover_z3_test` targets (plus
`diff_corpus_provenance_test`) are `size = "large"`, with `timeout = "short"` on
the `<0.1 s` corpus and provenance tests and `timeout = "moderate"` on
`clover_z3_test`; the macros set these by default. For the inner loop, skip them
and their corpus genrules:

```shell
bazel test --test_size_filters=small,medium --build_tests_only \
  -- //clover/...
```

Run the full suite (`bazel test -- //clover/...`) once at
the tip of a change.

### Running the mutation tables (on demand)

Mutation table runs (C++ and spec mutation) are an on-demand measurement rather
than a CI gate: `//clover/testing/differential:mutation_runner`
is a `testonly = True` binary defined with `clover_mutation_runner` covering the
core `test/` ops, so default `bazel test //clover/...`
invocations never run it (dialect-specific targets such as
`dialects/tfl:mutation_runner` and `dialects/tfl:combined_mutation_runner` live
in dialect `BUILD` files). The macro stages the `.clover.mlir` specs,
`_mutable.cc` files, corpora, configs, seeds, and the mutable C++ binaries
(`op_generic_binaries` from `clover_mutable_differential_binary` and
`op_handwritten_binaries` from `cc_binary(..., testonly = True)`) directly in
`data` via `$(rootpath ...)`, so a single `-c opt` command builds and runs
everything consistently:

```shell
bazel run -c opt \
  //clover/testing/differential:mutation_runner -- \
  --mode=both \
  --output_md=/tmp/clover_mutation_tables.md \
  --output_json=/tmp/clover_mutation_tables.json
```

Pass `--mode=cpp` for C++ mutation only, `--mode=spec` for spec mutation only,
or `--ops=test.ConfinedOp,test.TypedGettersOp` to scope the run to specific
operations.

## Layout

Everything specific to the differential and Z3 harnesses (corpus generation,
`divergence.py`, `diff_harness.{h,cc}`, `mutation_runner.py`, and the
`clover_differential_test` / `clover_mutable_differential_binary` /
`clover_mutation_runner` / `clover_z3_test` macros in `build_defs.bzl`) lives
together in `testing/differential/`, layered on `testing/mlir_bridge.py`. Core
Clover packages and shipped `emit_mutation_hooks = False` verifiers never
depend on `testing/differential/`; only testonly `emit_mutation_hooks = True`
builds add a `testing/differential:mutation_hook` dependency.
