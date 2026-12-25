# MLIR Python Bindings Shim

This package provides Clover's self-contained MLIR Python bindings (`_mlir`,
`_mlirRegisterEverything`, and core/dialect Python libraries) for open-source
Bazel builds.

## Why This Shim Exists

Upstream LLVM/MLIR's Bazel overlay cannot be consumed directly by Clover's
Python extensions for two reasons:

1.  **Hidden ELF visibility in upstream `MLIRBindingsPythonCore`:** Upstream's
    Bazel overlay builds `MLIRBindingsPythonCore` as a separate shared library
    from `_mlir.so` without `MLIR_PYTHON_API_EXPORTED` on `nanobind::module_&`
    registration helpers (`populateIRAffine`, `populateIRInterfaces`,
    `populatePassManagerSubmodule`). Those helpers inherit hidden ELF visibility
    inside `namespace nanobind`, so `dlopen` fails at runtime with
    `ImportError` (`undefined symbol`).
2.  **Missing `_mlirRegisterEverything` extension:** Upstream's Bazel overlay
    omits the `_mlirRegisterEverything` Python extension that Clover's tests and
    tools use to register standard MLIR dialects.

To avoid that visibility failure and share a single dynamic copy of `libCAPIIR`,
`libIR`, and `libnanobind` across `_mlir`, `_mlirRegisterEverything`, and
Clover's `_clover_ext` extension, `_mlir_libs/BUILD` compiles
`MLIRBindingsPythonSourceFiles` and `MainModule.cpp` directly into `_mlir` via
`py_extension` (`linkstatic = False`).

## Package Contents

| File | Purpose |
| :--- | :--- |
| `BUILD` | Exposes core (`core`, `extras`, `ir`, `mlir`, `mlir_libs`, `pass_manager`), dialect (`arithmetic_dialect`, `builtin_dialect`, `emitc_dialect`, `func_dialect`, `scf_dialect`), and `smoke_test` targets. |
| `mlir_py_library.bzl` | Stages upstream MLIR Python source files into the `mlir` import tree. |
| `py_extension.bzl` | Defines `py_extension` (`linkstatic = False`) for building nanobind C++ extensions against shared MLIR C++ libraries. |
| `_mlir_libs/BUILD` | Builds `_mlir`, `_mlirRegisterEverything`, and `mlir_capi_extensions_test`. |
| `smoke_test.py` | Verifies dialect registration and IR construction through the shimmed Python bindings. |

## Import Resolution and Smoke Test

Root Python targets (`core`, `mlir`, `mlir_libs`) set `imports = [".."]` (and
`_mlir_libs/BUILD` targets set `imports = ["../.."]`), which downstream dialect
targets inherit via `deps`, so `from mlir import ir` resolves to this package on
`sys.path`. Avoid installing a separate `mlir` wheel into the same Python
environment, which can shadow the Bazel-built bindings.

`smoke_test` is tagged `manual` to keep generic wildcard builds and tests lean.
Run it explicitly with:

```bash
bazel test //deps/mlir:smoke_test
```
