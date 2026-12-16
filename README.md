# Clover: MLIR Op Constraints DSL

**Clover** is a Python-based domain-specific language (DSL) and verification
engine for expressing, compiling, and formally verifying MLIR operation
constraints.

In MLIR dialects, operation constraints live in declarative TableGen predicates
(which hit expressiveness limits across multiple operands, attributes, or
dynamic dimensions) and hand-written C++ `Op::verify()` methods (verbose and
opaque to tooling). Clover lets authors write those constraints once in a
statically analyzable Python subset (`.clover`)—for example, from
`examples/mlir_tensor/tensor_ops.clover`:

```python
class CastOp(clover.Verifier, tensor.CastOp):
  """Verifier for `tensor.cast`."""

  def verify(self):
    assert (
        self.source.element_type == self.dest.element_type
        and tensors_shapes_compatible(self.source, self.dest)
    ), 'are cast incompatible'
```

From a single `.clover` specification, Clover derives:

*   **Compiled C++17 `Op::verify()` functions** (`clover/cpp_emitter/`) that plug
    directly into MLIR dialect verifiers.
*   **Z3 SMT checks and fuzz samples** (`clover/z3_emitter/`, `clover/sampler/`) proving
    non-vacuity and single-fault violability and synthesizing coverage-guided
    valid and constraint-labeled invalid MLIR modules.
*   **Differential verification against `mlir::verify`**
    (`clover/testing/differential/`): compares generated C++ verifiers against upstream
    MLIR across valid, single-fault, and dual-fault Z3 corpora.

> **Finding in upstream MLIR:** Running Clover's differential harness on four
> upstream `tensor` ops agreed with `mlir::verify` on 113/114 Z3-synthesized
> cases and found a real upstream bug—`tensor.ConcatOp::verify()` never checks
> `dim < 0`, so negative `dim` values read out of bounds in `getDimSize(dim)`
> and crash, whereas Clover cleanly rejects them (see
> [`examples/mlir_tensor/FINDINGS_TENSOR.md`](examples/mlir_tensor/FINDINGS_TENSOR.md)).

Clover is adopted per op—it is **not** an all-or-nothing replacement for
TableGen or existing dialect definitions.

## Quickstart

```bash
bazel build //...
bazel test --test_tag_filters=-requires-network //...
```

Try the upstream MLIR `tensor` example (fuzz `tensor.concat` or run differential
verification against `mlir::verify`):

```bash
bazel run //examples/mlir_tensor:fuzz -- --op=tensor.concat --seed=42
bazel test //examples/mlir_tensor:tensor_ops_diff_test
```

## Examples

*   [`examples/mlir_tensor/`](examples/mlir_tensor/README.md): End-to-end
    showcase on upstream MLIR `tensor` (`bitcast`, `cast`, `concat`,
    `reshape`)—compiled C++ verifiers, Z3 fuzz samples, and differential
    verification against `mlir::verify`.
*   [`examples/tfl/`](examples/tfl/README.md): Standalone showcase on 16 LiteRT
    (`tfl.*`) ops via a checked-in TableGen JSON snapshot—Z3 fuzzing, C++ code
    generation, and per-op Z3 verifier suites.

## How It Works

Clover ingests TableGen definitions (dumped to JSON by `clover-tblgen`, matching
`llvm-tblgen --dump-json`) alongside `.clover` specs:

1.  **Frontend (`clover/cloverc/`)**: Compiles `.clover` files and TableGen JSON into
    **Clover IR** (`clover/ir/`, optimized by `clover/clover_opt/`).
2.  **C++ Backend (`clover/cpp_emitter/`)**: Lowers Clover IR to MLIR `emitc` and
    translates it via `mlir-translate --mlir-to-cpp` into C++17 verifiers.
3.  **Z3 Backend (`clover/z3_emitter/`)**: Lowers Clover IR into Z3 SMT constraints for
    formal checks and model generation.
4.  **Sampler (`clover/sampler/`)**: Synthesizes coverage-guided positive and
    single-fault negative suites and materializes MLIR modules.
5.  **Differential Harness (`clover/testing/differential/`)**: Tests generated C++
    verifiers against `mlir::verify` on valid, single-fault, and dual-fault
    corpora.

## Documentation and Repository Layout

*   [`clover/docs/LANGUAGE.md`](clover/docs/LANGUAGE.md): DSL syntax, cross-backend semantics,
    module imports, dialect namespaces/headers, and divergence annotations.
*   [`clover/docs/DESIGN.md`](clover/docs/DESIGN.md): Architecture, Z3 polymorphic type model,
    inlining, control-flow lowering, and evaluation-time bounds.
*   [`clover/docs/LIMITATIONS.md`](clover/docs/LIMITATIONS.md): Known DSL, backend, and
    tooling limitations with workarounds.
*   [`clover/sampler/DESIGN.md`](clover/sampler/DESIGN.md): Coverage-guided positive/negative
    sampling, unsat-core relaxation, and MLIR bridge.
*   [`clover/testing/differential/DESIGN.md`](clover/testing/differential/DESIGN.md):
    Differential test pipeline, divergence kinds, and mutation testing.

| Path | Contents |
| :--- | :--- |
| `clover/ir/`, `clover/clover_ops.clover` | C++ MLIR `clover` dialect implementation and self-hosted op spec. |
| `clover/cloverc/`, `clover/clover_opt/` | Python AST-to-Clover-IR frontend and IR cleanup pass driver. |
| `clover/cpp_emitter/`, `clover/z3_emitter/` | EmitC/C++17 verifier backend and Z3 SMT solver backend. |
| `clover/lib/` | Standard library (`clover/lib/stdlib.clover`, `clover/lib/broadcast.clover`). |
| `clover/sampler/`, `clover/testing/differential/` | Coverage-guided sampler and differential/mutation harness. |
| `clover/tools/` | `clover-tblgen` JSON schema extractor and snapshot helpers. |
| `examples/` | Standalone MLIR `tensor` and LiteRT (`tfl`) verifier examples. |

## Status and Supported Platforms

Early/experimental open-source release of Clover's core components.

*   **Linux (`x86_64`)**: Tested with Python 3.12 and a C++17 toolchain.
*   **macOS**: Untested.

## Disclaimer

This is not an officially supported Google product. Eligibility for the
[Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
is determined by the
[Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).
