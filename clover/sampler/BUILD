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

load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = ["//clover:__subpackages__"],
)

py_library(
    name = "buckets",
    srcs = ["buckets.py"],
    deps = [
        ":schema",
        "//clover:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "buckets_test",
    srcs = ["buckets_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":buckets",
        ":schema",
        "@abseil-py//absl/testing:absltest",
        "//clover:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//clover/z3_emitter:z3_emitter_test_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_binary(
    name = "diverse_sampler_main",
    srcs = ["diverse_sampler_main.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    main = "diverse_sampler_main.py",
    visibility = ["//clover:users"],
    deps = [
        ":diverse_sampler_main_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "diverse_sampler_main_lib",
    srcs = ["diverse_sampler_main.py"],
    visibility = ["//clover:users"],
    deps = [
        ":negative_sampler",
        ":sampler",
        ":schema",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "//clover:clover_dialect_py",
        "//clover:utils",
        "//clover/testing:mlir_bridge",
        "//clover/z3_emitter:bounds",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "diverse_sampler_main_test",
    srcs = ["diverse_sampler_main_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":diverse_sampler_main_lib",
        ":sampler",
        "@abseil-py//absl:app",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:flagsaver",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_binary(
    name = "fuzz",
    srcs = ["fuzz_cli.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    main = "fuzz_cli.py",
    visibility = ["//clover:users"],
    deps = [
        ":fuzz_cli",
        "//deps/mlir:func_dialect",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "fuzz_cli",
    srcs = ["fuzz_cli.py"],
    visibility = ["//clover:users"],
    deps = [
        ":negative_sampler",
        ":sampler",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "//clover:clover_dialect_py",
        "//clover:utils",
        "//clover/testing:mlir_bridge",
        "//clover/testing/differential:divergence",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "fuzz_cli_test",
    srcs = ["fuzz_cli_test.py"],
    data = [
        "//clover/test:e2e_mlir_ops_verifiers.clover.mlir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":fuzz_cli",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "//deps/mlir:func_dialect",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "metrics",
    srcs = ["metrics.py"],
    deps = [
        ":buckets",
        ":schema",
    ],
)

py_test(
    name = "metrics_test",
    srcs = ["metrics_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":buckets",
        ":metrics",
        ":schema",
        "@abseil-py//absl/testing:absltest",
        "//clover:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//clover/z3_emitter:z3_emitter_test_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "negative_sampler",
    srcs = ["negative_sampler.py"],
    visibility = ["//clover:users"],
    deps = [
        ":sampler_engine",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "negative_sampler_test",
    srcs = ["negative_sampler_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":negative_sampler",
        ":sampler",
        ":sampler_engine",
        ":sampler_test_lib",
        ":schema",
        "@abseil-py//absl/testing:absltest",
        "//clover:utils",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//clover/z3_emitter:z3_emitter_test_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "sampler",
    srcs = ["sampler.py"],
    visibility = ["//clover:users"],
    deps = [
        ":sampler_engine",
        "//clover/z3_emitter:z3_emitter_lib",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "sampler_engine",
    srcs = ["sampler_engine.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":buckets",
        ":metrics",
        ":schema",
        "//clover:clover_dialect_py",
        "//clover:utils",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "sampler_test",
    srcs = ["sampler_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":buckets",
        ":metrics",
        ":sampler",
        ":sampler_engine",
        ":sampler_test_lib",
        ":schema",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover:utils",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//clover/z3_emitter:z3_emitter_test_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "sampler_test_lib",
    testonly = True,
    srcs = ["sampler_test_lib.py"],
)

py_library(
    name = "schema",
    srcs = ["schema.py"],
    visibility = ["//clover:users"],
    deps = [
        "//clover:types",
        "//clover:utils",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "schema_test",
    srcs = ["schema_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":sampler_engine",
        ":schema",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover:utils",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:z3_emitter_lib",
        "//clover/z3_emitter:z3_emitter_test_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "shaped_schema_test",
    srcs = ["shaped_schema_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":sampler",
        ":schema",
        "@abseil-py//absl/testing:absltest",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:z3_emitter_lib",
        "//clover/z3_emitter:z3_emitter_test_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

filegroup(
    name = "all_files",
    srcs = ["BUILD"] + glob(
        ["**/*"],
        exclude = ["BUILD"],
    ),
)
