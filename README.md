# Clover: MLIR Op Constraints DSL

**Clover** is a Python-based domain-specific language (DSL) and verification
engine for expressing, compiling, and formally verifying operation constraints
in MLIR (Multi-Level Intermediate Representation).

## Overview

In standard MLIR dialects, operation constraints live in two places: declarative
TableGen predicates (which quickly hit expressiveness limits when relationships
span multiple operands, attributes, or dynamic dimensions) and hand-written C++
`Op::verify()` methods (which are verbose, difficult to reuse across tooling,
and opaque to automated reasoning).

Clover bridges this gap by letting dialect authors write operation constraints
in a statically analyzable subset of Python (`.clover` files). From a single
specification, Clover can:

*   **Generate production C++ verifiers** that plug directly into existing MLIR
    `Op::verify()` hooks.

*   **Formally verify constraints and synthesize test cases** by lowering the
    same specification into Z3 SMT-LIB queries.

*   **Adopt incrementally**: Clover only models input, output, and attribute
    constraints on a per-op basis—it is **not** an all-or-nothing replacement
    for TableGen or existing dialect definitions.

## How It Works

Clover ingests an existing MLIR dialect's TableGen definitions (dumped to JSON
by `clover-tblgen`, which uses TableGen's JSON backend and so emits the same
format as `llvm-tblgen -dump-json`) alongside `.clover` constraint
specifications:

1.  **Frontend (`cloverc/`)**: Parses Python `.clover` files and TableGen JSON
    schemas, lowering them into **Clover IR** (the `clover` MLIR dialect).

2.  **C++ Backend (`cpp_emitter/`)**: Lowers Clover IR to the MLIR `emitc`
    dialect and translates it via `mlir-translate --mlir-to-cpp` into
    self-contained C++17 verifier functions.

3.  **Z3 Backend (`z3_emitter/`)**: Translates Clover IR into Z3 SMT constraints
    for formal verification, equivalence checking, and model generation.

4.  **Diverse & Negative Sampler (`sampler/`)**: Synthesizes coverage-guided
    positive and verifier-violating negative input suites over `z3_emitter` and
    materializes MLIR modules and `FuzzedOperation` records.

### Dialect Prefixes, C++ Namespaces, and Headers

Using TFLite (`tfl`) as an example:

*   **Dialect prefix** (`cloverc --dialect_prefix`, usually auto-detected): This
    is the MLIR dialect name. It prefixes Clover symbol names, so the TableGen
    op `TFL_OneHotOp` is written `tfl.OneHotOp` in `.clover` files.
*   **C++ namespace**: This comes from TableGen's `cppNamespace` (here,
    `::mlir::TFL`). It is never derived from the prefix, and no `mlir::` is
    added implicitly. So `tfl.OneHotOp` becomes `mlir::TFL::OneHotOp` in
    generated C++.
    *   `cpp_emitter --default_namespace` sets the namespace for symbols that
        have no dialect prefix and no declared `cpp_namespace`. It also sets the
        namespace that wraps the generated verifiers.
    *   `--target_namespace` overrides only the wrapping namespace.
*   **Headers** (`cpp_emitter --headers`, required, repeatable): These are the
    dialect's op headers (e.g.,
    `tensorflow/compiler/mlir/lite/ir/tfl_ops.h`). They are
    `#include`d by the generated `.cc` and `.h` files, because the verifiers
    name the dialect's op classes, attributes, and enums.

## Documentation

Most of Clover's detailed documentation lives in companion files in `docs/`
(plus package design notes):

*   [`clover/docs/DESIGN.md`](clover/docs/DESIGN.md): Deep dive into the
    architecture and design decisions of the verification engine, including
    DSL/IR bootstrapping, the Z3 polymorphic type model, function inlining, and
    control-flow lowering (with sampler architecture in
    [`clover/sampler/DESIGN.md`](clover/sampler/DESIGN.md)).

*   [`clover/docs/LANGUAGE.md`](clover/docs/LANGUAGE.md): Language reference
    and user guide detailing exact operational semantics across Python, C++, and
    Z3 (including integer division/modulo normalization, exponentiation, and
    floating-point handling).

*   [`clover/docs/LIMITATIONS.md`](clover/docs/LIMITATIONS.md): Known
    limitations across the Clover DSL, C++ and Z3 backends, and tooling, with
    workarounds where available.

## Key Files & Subdirectories

*   `ir/`: C++ MLIR dialect implementation and TableGen definitions
    (`clover_attrs.td`, `clover_dialect.td`, `clover_ops.td`,
    `clover_types.td`).

*   `clover_ops.clover`: Self-hosted Clover specification of Clover's own IR
    operations.

*   `cloverc/`: Python AST-to-Clover-IR compiler frontend.

*   `cpp_emitter/`: Clover-IR-to-EmitC/C++ verifier backend.

*   `lib/broadcast.clover`: Standard library tensor broadcasting helpers written
    in the Clover DSL (imported as `import broadcast`).

*   `lib/stdlib.clover`: Standard library and built-in type/helper declarations
    written in the Clover DSL (imported as `import clover`).

*   `sampler/`: Coverage-guided positive and negative input sampler and
    MLIR/fuzzer bridge on top of `z3_emitter`.

*   `z3_emitter/`: Clover-IR-to-Z3 SMT solver backend.

## Status and Supported Platforms

This is an early/experimental open-source release of Clover's core components:
the Clover DSL, `cloverc` compiler frontend, C++ (`cpp_emitter/`) and Z3
(`z3_emitter/`) backends, `clover-opt`, and the diverse input sampler
(`sampler/`).

*   **Linux (`x86_64`)**: Tested with Python 3.12 and a C++17 toolchain.
*   **macOS**: Untested.

## Examples

*   [`examples/mlir_tensor/`](examples/mlir_tensor/README.md): End-to-end,
    standalone showcase of Clover on upstream MLIR's `tensor` dialect
    (`tensor.bitcast`, `tensor.cast`, `tensor.concat`, and `tensor.reshape`)—
    generated C++ verifiers compiled against `TensorDialect`, Z3 fuzz-sample
    synthesis, and differential verification against `mlir::verify`.

*   [`examples/tfl/`](examples/tfl/README.md): Runnable, standalone showcase of
    Clover on 16 LiteRT (`tfl.*`) operations—Z3 fuzz-sample synthesis (valid and
    constraint-labeled invalid MLIR modules), C++ verifier code generation, and
    per-op Z3 verifier test suites.

## Building and Testing

To build and run the full Clover test suite (including frontend lit tests, C++
emitter tests, Z3 emitter tests, and dialect op verifier tests):

```bash
bazel build //clover/...
bazel test //clover/...
```

See [`clover/docs/DESIGN.md`](clover/docs/DESIGN.md) for architecture details and
[`clover/docs/LANGUAGE.md`](clover/docs/LANGUAGE.md) for Clover DSL semantics.

## Disclaimer

This is not an officially supported Google product. Eligibility for the
[Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security)
is determined by the
[Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).
