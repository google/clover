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

load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = ["//clover:__subpackages__"],
)

py_library(
    name = "mlir_bridge",
    srcs = ["mlir_bridge.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    visibility = ["//clover:users"],
    deps = [
        "//clover:clover_dialect_py",
        "//clover:floating_point",
        "//clover:types",
        "//clover:utils",
        "//clover/sampler",
        "//clover/sampler:negative_sampler",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_test(
    name = "mlir_bridge_test",
    srcs = ["mlir_bridge_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":mlir_bridge",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//clover:floating_point",
        "//clover:utils",
        "//clover/sampler",
        "//clover/sampler:metrics",
        "//clover/sampler:negative_sampler",
        "//clover/z3_emitter:types",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

filegroup(
    name = "all_files",
    srcs = ["BUILD"] + glob(
        ["**/*"],
        exclude = [
            "BUILD",
            "differential/**",
            "graph_fuzzer/**",
        ],
    ),
)
