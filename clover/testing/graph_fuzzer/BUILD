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
    name = "cli",
    srcs = ["cli.py"],
    visibility = ["//clover:users"],
    deps = [
        ":graph_generator",
        ":runner",
        ":z3_synthesizer",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "//clover:utils",
    ],
)

py_test(
    name = "cli_test",
    srcs = ["cli_test.py"],
    deps = [
        ":cli",
        ":runner",
        ":test_helpers",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:flagsaver",
    ],
)

py_library(
    name = "dialect_adapter",
    srcs = ["dialect_adapter.py"],
    visibility = ["//clover:users"],
    deps = [
        "//clover:types",
        "//clover/sampler",
        "//clover/testing:mlir_bridge",
    ],
)

py_test(
    name = "dialect_adapter_test",
    srcs = ["dialect_adapter_test.py"],
    deps = [
        ":dialect_adapter",
        ":test_helpers",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "//clover:types",
    ],
)

py_library(
    name = "graph_generator",
    srcs = ["graph_generator.py"],
    visibility = ["//clover:users"],
    deps = [
        ":dialect_adapter",
        ":z3_synthesizer",
        "//clover/testing:mlir_bridge",
    ],
)

py_test(
    name = "graph_generator_test",
    srcs = ["graph_generator_test.py"],
    data = [
        "//clover/test:e2e_ops_verifiers.clover.mlir",
    ],
    deps = [
        ":graph_generator",
        ":test_helpers",
        ":z3_synthesizer",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
    ],
)

py_library(
    name = "runner",
    srcs = ["runner.py"],
    visibility = ["//clover:users"],
    deps = [
        ":dialect_adapter",
        ":graph_generator",
        ":worker_pool",
        ":z3_synthesizer",
        "@abseil-py//absl/logging",
        "//clover:utils",
    ],
)

py_test(
    name = "runner_test",
    srcs = ["runner_test.py"],
    data = [
        "//clover/test:e2e_ops_verifiers.clover.mlir",
    ],
    deps = [
        ":graph_generator",
        ":runner",
        ":test_helpers",
        ":z3_synthesizer",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
    ],
)

py_library(
    name = "test_helpers",
    testonly = True,
    srcs = ["test_helpers.py"],
    data = [
        "//clover/test:e2e_ops_verifiers.clover.mlir",
    ],
    deps = [
        ":dialect_adapter",
        "//clover:types",
        "//clover/sampler",
        "//clover/testing:mlir_bridge",
    ],
)

py_library(
    name = "worker_pool",
    srcs = ["worker_pool.py"],
    visibility = ["//clover:users"],
    deps = [
        ":dialect_adapter",
        ":graph_generator",
        ":z3_synthesizer",
        "@abseil-py//absl/logging",
    ],
)

py_test(
    name = "worker_pool_test",
    srcs = ["worker_pool_test.py"],
    data = [
        "//clover/test:e2e_ops_verifiers.clover.mlir",
    ],
    deps = [
        ":graph_generator",
        ":test_helpers",
        ":worker_pool",
        ":z3_synthesizer",
        "@abseil-py//absl/logging",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_library(
    name = "z3_synthesizer",
    srcs = ["z3_synthesizer.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    visibility = ["//clover:users"],
    deps = [
        ":dialect_adapter",
        "@abseil-py//absl/logging",
        "//clover:clover_dialect_py",
        "//clover:utils",
        "//clover/sampler",
        "//clover/sampler:negative_sampler",
        "//clover/testing:mlir_bridge",
        "//clover/testing/differential:divergence",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_test(
    name = "z3_synthesizer_test",
    srcs = ["z3_synthesizer_test.py"],
    data = [
        "//clover/test:e2e_ops_verifiers.clover.mlir",
    ],
    deps = [
        ":dialect_adapter",
        ":test_helpers",
        ":z3_synthesizer",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "//clover:types",
    ],
)

filegroup(
    name = "all_files",
    srcs = ["BUILD"] + glob(
        ["**/*"],
        exclude = ["BUILD"],
    ),
)
