# Dialect Integration, Bazel Rules, and CLI Reference

This guide explains how to build Clover, integrate Clover verifiers into an
MLIR dialect using Bazel macros and checked-in snapshots, and invoke the
standalone compiler/emitter/Z3 CLI tools directly.

## Prerequisites and Building Clover

*   **Platform & toolchain:** Linux (`x86_64`), Python 3.12, a C++17 toolchain,
    and Bazelisk (which picks up `.bazelversion`).
*   **First-build note:** In standalone open-source Bazel builds, the first
    uncached build compiles LLVM/MLIR from source.

```bash
bazel build //...
bazel test --test_tag_filters=-requires-network //...
```

## Adopting Clover in Your Dialect

Clover is adopted **per operation**—you do not need to replace existing TableGen
definitions or other ops' C++ verifiers.

1.  **Depend on Clover in `MODULE.bazel` (external Bazel):** Add
    `bazel_dep(name = "clover", version = "0.1.0")` paired with a
    `git_override(...)` or `local_path_override(...)` until Clover is published
    to the Bazel Central Registry (BCR).
2.  **Write `.clover` verifier specs (and optional helper modules):** Author
    `class MyOp(clover.Verifier, mydialect.MyOp): def verify(self): ...` in a
    `<dialect>_ops.clover` file (see [LANGUAGE.md](LANGUAGE.md)). Shared
    pure-Clover functions and constants live in `<dialect>_helpers.clover`
    packaged via `clover_library`.
3.  **Declare `clover_verifier_library` in `BUILD`:** Wire your `.td` files
    (`td_file` + `td_deps`) or a pre-dumped TableGen JSON schema (`json_schema`)
    into `clover_verifier_library` (modeled on
    `//examples/mlir_tensor/BUILD`):

    ```python
    load(
        "@clover//clover:build_defs.bzl",  # or "<clover_root>:build_defs.bzl"
        "clover_library",
        "clover_verifier_library",
    )

    clover_library(
        name = "my_helpers",
        srcs = ["my_helpers.clover"],
    )

    clover_verifier_library(
        name = "my_verifiers",
        build_cc = True,
        clover_src = "my_ops.clover",
        deps = [":my_helpers"],
        op_deps = [":MyDialectOps"],
        op_header = "my/dialect/MyDialectOps.h",
        td_deps = [":MyDialectTdFiles"],
        td_file = ":MyDialectOps.td",
    )
    ```

4.  **Call generated C++ verifiers from `Op::verify()`:** To avoid a Bazel
    dependency cycle between your dialect library and `:my_verifiers`, use one
    of three patterns: (a) split op declarations (passed in `op_deps`, as in
    `:MyDialectOps` above) from the verifier implementation target that links
    `:my_verifiers`, (b) set `build_cc = False` (omitting `op_deps`) and add
    `:my_verifiers.h` / `:my_verifiers.cc` directly to your dialect library, or
    (c) use snapshot mode below. Then invoke
    `::mlir::mydialect::verify_mydialect_MyOp(*this)` inside each op's
    `LogicalResult MyOp::verify()`.
5.  **Add formal, differential, and multi-op verification:**
    *   Single-op Z3 non-vacuity and differential testing against `mlir::verify`:
        load `clover_z3_test` and `clover_differential_test` from
        `testing/differential:build_defs.bzl` (see
        [testing/differential/DESIGN.md](../testing/differential/DESIGN.md)).
    *   Multi-op compiler pass-pipeline fuzzing: implement a `DialectAdapter` for
        [testing/graph_fuzzer](../testing/graph_fuzzer/README.md).

## Bazel Rules Reference (`build_defs.bzl`)

Load rules from [`build_defs.bzl`](../build_defs.bzl) (in Clover's core
package, e.g., `@clover//clover:build_defs.bzl` in external Bazel builds):

### `clover_library`

Packages reusable `.clover` helper modules (functions, constants, and imports;
no `clover.Verifier` classes) and propagates `CloverLibraryInfo`.

| Attribute | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | yes | — | Target name. |
| `srcs` | yes | — | `.clover` source files in this library. Module names default to package-relative paths with `/` replaced by `.` (for example, `foo/helpers.clover` -> `import foo.helpers`). |
| `deps` | no | `[]` | Upstream `clover_library` dependencies. |
| `import_prefix` | no | `""` | Optional dotted prefix prepended to module names to prevent collisions across packages (for example, `import_prefix = "x"` makes `helpers.clover` importable as `import x.helpers`). |

Module path segments cannot use reserved C++ namespaces (`detail`, `llvm`,
`mlir`, `std`).

### `gentbl_json_library`

Dumps an MLIR TableGen `.td` file to JSON using
`//clover/tools:clover-tblgen` (matching `llvm-tblgen
-dump-json` without requiring visibility into `llvm-tblgen`).

| Attribute | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | yes | — | Target name. |
| `td_file` | yes | — | Label (`//...`, `@...`, `:...`) or workspace-relative path of the `.td` file (must be provided by `deps`). |
| `deps` | yes | — | `td_library` targets providing `td_file` and its includes. |
| `out_file` | no | `<td_filename>.json` (e.g., `MyOps.td.json`) | Optional output filename. |

### `clover_verifier_library`

Compiles a root `.clover` spec through `clover-tblgen` (unless `json_schema` is
given), `cloverc`, `clover-opt --clover-cleanup`, `cpp_emitter`, and
`clang-format -style=Google`, producing `<name>.clover.mlir`, `<name>.h`, and
`<name>.cc` (plus a `cc_library` `<name>` when `build_cc = True`).

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `name` | *(required)* | Base name for generated targets (`<name>_json` if `td_file` is set, `<name>_gen`, `<name>` when `build_cc = True`). |
| `clover_src` | *(required)* | Root `.clover` verifier specification file. |
| `op_header` | *(required)* | Header path `#include`d in generated `.h` and `.cc` files. |
| `op_deps` | `None` | C++ dialect dependencies providing `op_header`. Required when `build_cc = True`; forbidden when `build_cc = False`. |
| `deps` | `None` | `clover_library` targets providing imported `.clover` modules. |
| `json_schema` | `None` | Pre-dumped TableGen JSON file target. Mutually exclusive with `td_file` / `td_deps`. |
| `snapshot_hdr` | `None` | Checked-in header snapshot label (must be paired with `snapshot_src`). |
| `snapshot_src` | `None` | Checked-in `.cc` snapshot label (must be paired with `snapshot_hdr`). |
| `td_deps` | `None` | `td_library` targets for `td_file` (required when `td_file` is set; forbidden with `json_schema`). |
| `td_file` | `None` | Root TableGen `.td` file for the dialect (mutually exclusive with `json_schema`). |
| `emit_assert_notes` | `False` | Attach `mlir::FileLineColLoc` + assert snippet notes via `InFlightDiagnostic::attachNote`. |
| `emit_mutation_hooks` | `False` | **Test-only (do not enable on shipped verifiers):** emit `CLOVER_SKIP_ASSERT` runtime hooks (which allow an environment variable to bypass verifier assertions) and define `CLOVER_MUTABLE_VERIFIERS` for mutation testing. |
| `build_cc` | `True` | Emit `cc_library` `<name>`. Set `False` to emit only `<name>.h`, `<name>.cc`, and `<name>.clover.mlir` (for example, when compiling snapshots elsewhere or running Z3-only workflows). |
| `**kwargs` | `{}` | Common rule attributes (`visibility`, `testonly`, `tags`) forwarded to generated targets. |

## Checked-In Snapshot Workflow (`tools/`)

When downstream targets outside Clover's build graph consume generated C++
verifiers as checked-in source files, pass both `snapshot_hdr` and
`snapshot_src` to `clover_verifier_library`:

1.  **Automatic header guards and banners
    ([tools/snapshot_helpers.bzl](../tools/snapshot_helpers.bzl)):** Derives
    the Google-style `#ifndef` guard from `snapshot_hdr` and inserts
    regeneration and drift-check commands in the file header banner.
2.  **Drift test (`<name>_snapshot_test`):** Uses
    [tools/snapshot_test.sh](../tools/snapshot_test.sh) to compare freshly
    generated `.h`/`.cc` files against the checked-in snapshots:

    ```bash
    bazel test //my/pkg:my_verifiers_snapshot_test
    ```

3.  **Regeneration (`<name>_update_snapshot`):** Uses
    [tools/update_snapshot.sh](../tools/update_snapshot.sh) to copy the
    generated `.h`/`.cc` files over the checked-in workspace snapshots:

    ```bash
    bazel run //my/pkg:my_verifiers_update_snapshot
    ```

## Standalone CLI Pipeline Reference

When running tools outside `clover_verifier_library`, the end-to-end manual
pipeline is:

```bash
OUT_DIR="$(mktemp -d)"

bazel run //clover/tools:clover-tblgen -- \
  -I path/to/includes path/to/MyOps.td -o "$OUT_DIR/my_ops.td.json"

bazel run //clover/cloverc:cloverc -- \
  --input=path/to/my_ops.clover \
  --json_schema="$OUT_DIR/my_ops.td.json" \
  --output_file="$OUT_DIR/my_ops.raw.clover.mlir"

bazel run //clover/clover_opt:clover-opt -- \
  "$OUT_DIR/my_ops.raw.clover.mlir" --clover-cleanup --mlir-print-debuginfo \
  -o "$OUT_DIR/my_ops.clover.mlir"

bazel run //clover/cpp_emitter:cpp_emitter -- \
  --emit_source_locations \
  --headers=my/dialect/MyDialectOps.h \
  --input_file="$OUT_DIR/my_ops.clover.mlir" \
  --output_file="$OUT_DIR/my_verifiers.cc" \
  --output_header_file="$OUT_DIR/my_verifiers.h"
```

### `cloverc` Flags (`//clover/cloverc:cloverc`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--clover_ignore_environment` | `False` | Ignore `CLOVERPATH` when searching for imported `.clover` modules (set by hermetic Bazel builds). |
| `--clover_module` | `[]` | Repeatable `module_name=file_path` explicit module mapping. |
| `--clover_no_implicit_search` | `False` | Disable implicit directory search (root dir, `--clover_path`, `CLOVERPATH`) and resolve non-built-in imports strictly via `--clover_module`. |
| `--clover_path` | `[]` | Repeatable directory searched for imported `.clover` modules after the root file's directory and before `CLOVERPATH`. |
| `--dialect_prefix` | `None` | Override MLIR dialect prefix (and `Dialect.cppNamespace` lookup) instead of auto-detecting from `--json_schema`. |
| `--input` | `None` *(required)* | Input `.clover` source file. |
| `--json_schema` | `None` *(required)* | TableGen JSON schema file from `clover-tblgen`. |
| `--output_file` | `None` | Output Clover IR path (prints to stdout when unset). |
| `--split_input_file` | `False` | Split `--input` on `# -----` delimiters for Lit tests, printing per-case IR or compile diagnostics. |

### `clover-opt` Passes (`//clover/clover_opt:clover-opt`)

Standard `mlir-opt` driver pre-registering `arith`, `clover`, `func`, and `scf`
dialects plus:

*   `--clover-canonicalize`: MLIR canonicalization excluding `arith.select`
    patterns that assume signless integers.
*   `--clover-cleanup`: Registered pipeline running
    `builtin.module(func.func(cse,clover-canonicalize),symbol-dce)`.

### `cpp_emitter` Flags (`//clover/cpp_emitter:cpp_emitter`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--default_namespace` | `None` | Default C++ namespace for unqualified symbols and enclosing wrapper namespace (auto-detected from IR if unset). |
| `--emit_assert_notes` | `False` | Attach `FileLineColLoc` + snippet notes to `emitOpError` diagnostics. |
| `--emit_mutation_hooks` | `False` | **Test-only (do not enable on shipped verifiers):** emit `CLOVER_SKIP_ASSERT` hooks on verifier assertion sites (allows an environment variable to bypass verifier assertions). |
| `--emit_source_locations` | `False` | Emit `// <statement snippet>` comments above lowered statements. |
| `--headers` | *(required)* | Repeatable dialect op header(s) `#include`d in generated `.h` and `.cc` files. |
| `--input_file` | *(required)* | Input Clover IR `.mlir` file. |
| `--output_banner_note` | `None` | Optional multi-line note inserted in the generated file banner comment. |
| `--output_file` | `None` | Output `.cc` file path (prints to stdout when unset). |
| `--output_header_file` | `None` | Optional output `.h` file declaring verifier functions. |
| `--output_header_guard` | `None` | Header guard macro for `--output_header_file` (derived from path if unset). |
| `--target_namespace` | `None` | Override only the enclosing C++ namespace around verifier functions. |

### `z3_emitter` Flags (`//clover/z3_emitter:z3_emitter`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input_file` | *(required)* | Input Clover IR `.mlir` file. |
| `--list_required_bounds` | `False` | Print required runtime-loop bound keys for `--op_name` and exit without running Z3. |
| `--num_samples` | `1` | Number of valid Z3 input samples to print. |
| `--op_name` | *(required)* | Target Clover op struct name (for example, `tensor.ConcatOp`). |
| `--z3_bound` | `[]` | Repeatable `<key>=<int>` evaluation-time upper bound (`len(x.shape)`, `max(x.shape)`, `<attr>`, or `<stem>:<line>`). |
