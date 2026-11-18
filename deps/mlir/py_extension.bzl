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
#
# Portions adapted from OpenXLA, Copyright The OpenXLA Authors, Apache-2.0.

"""Macro for building dynamic nanobind C++ Python extension modules.

Adapted from upstream MLIR/XLA Bazel py_extension rules for this
`deps/mlir` shim.
"""

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_python//python:py_library.bzl", "py_library")

def py_extension(
        name,
        srcs,
        copts = None,
        data = None,
        deps = None,
        features = None,
        imports = None,
        tags = None,
        testonly = None,
        visibility = None):
    """Defines a dynamic nanobind C++ Python extension target.

    Links C++ dependencies dynamically (`linkstatic = False`) so multiple MLIR
    and downstream dialect extensions share a single copy of the MLIR C API,
    `mlir::TypeID` storage, `llvm::cl` registries, and nanobind runtime.

    Args:
      name: Target name of the `py_library` wrapper; builds `<name>.so`.
      srcs: C++ source files implementing `NB_MODULE(<name>, ...)`.
      copts: Additional C++ compiler flags for `<name>.so`.
      data: Runtime data dependencies for `<name>.so`.
      deps: C++ library dependencies (`cc_library` targets).
      features: Toolchain feature flags (for example `["-use_header_modules"]`).
      imports: Import root paths forwarded to `py_library`.
      tags: Bazel target tags forwarded to both `<name>.so` and `<name>`.
      testonly: Whether both `<name>.so` and `<name>` are test-only targets.
      visibility: Bazel visibility for the `py_library` target.
    """
    so_name = name + ".so"
    cc_binary(
        name = so_name,
        testonly = testonly,
        srcs = srcs,
        copts = copts,
        data = data,
        features = features,
        linkshared = True,
        linkstatic = False,
        tags = tags,
        visibility = ["//visibility:private"],
        deps = deps,
    )
    py_library(
        name = name,
        testonly = testonly,
        data = [":" + so_name],
        imports = imports,
        tags = tags,
        visibility = visibility,
    )
