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

"""Macro for running LLVM lit tests in Bazel."""

load("@llvm-project//llvm:lit_test.bzl", "lit_test")

def glob_lit_tests(
        name,
        data,
        driver,  # @unused
        test_file_exts,
        default_size = "medium",
        size_override = None):
    """Globs test files and defines an LLVM `lit_test` target for each file.

    Defaults to `medium` (300s) rather than `small` (60s) because local and
    4-vCPU CI runs share CPU across concurrent `lit`, Python, and Z3 tests
    (where multi-invocation FileCheck suites like `namespaces_invalid.mlir`
    take ~45s unloaded).

    Args:
      name: Name of the enclosing `test_suite` target and per-test tag.
      data: Runtime data dependencies made available to each `lit` test.
      driver: Unused in open-source Bazel builds; accepted for compatibility.
      test_file_exts: File extensions (without leading dot) to glob recursively.
      default_size: Default Bazel test `size` (`"medium"` by default).
      size_override: Optional dict mapping relative test filename to `size`.
    """
    overrides = size_override or {}
    srcs = native.glob(["**/*." + ext for ext in test_file_exts])
    for src in srcs:
        lit_test(
            name = "%s.test" % src,
            size = overrides.get(src, default_size),
            srcs = [src],
            data = data + ["//clover:lit.cfg.py"],
            tags = [name],
            deps = ["@rules_python//python/runfiles"],
        )
    native.test_suite(
        name = name,
        tags = [name],
    )
