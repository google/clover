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
    name = "ast_utils",
    srcs = ["ast_utils.py"],
    deps = [
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "ast_utils_test",
    srcs = ["ast_utils_test.py"],
    deps = [
        ":ast_utils",
        "@abseil-py//absl/testing:absltest",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "attributes",
    srcs = ["attributes.py"],
    deps = [
        ":ast_utils",
        ":ir_utils",
        ":scope",
        ":value_resolver",
        "@abseil-py//absl/logging",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "builtins",
    srcs = ["builtins.py"],
    data = [
        "//clover/lib:stdlib",
    ],
    visibility = ["//clover:friends"],
    deps = [
        ":scope",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "cloverc_main_lib",
    srcs = ["cloverc.py"],
    deps = [
        ":ast_utils",
        ":cloverc_lib",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "//clover:symbols",
        "//clover:utils",
    ],
)

py_binary(
    name = "cloverc",
    srcs = ["cloverc.py"],
    visibility = ["//clover:users"],
    deps = [
        ":ast_utils",
        ":cloverc_lib",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "//clover:symbols",
        "//clover:utils",
    ],
)

py_library(
    name = "cloverc_lib",
    srcs = ["cloverc_lib.py"],
    visibility = ["//clover:friends"],
    deps = [
        ":ast_utils",
        ":attributes",
        ":builtins",
        ":comptime_eval",
        ":context",
        ":control_flow",
        ":functions",
        ":ir_utils",
        ":json_extractor",
        ":narrowing",
        ":scope",
        ":sequences",
        ":unroll",
        ":value_resolver",
        "@abseil-py//absl/logging",
        "//clover:clover_attrs_py",
        "//clover:clover_dialect_py",
        "//clover:clover_ops_py",
        "//clover:symbols",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "cloverc_test",
    srcs = ["cloverc_test.py"],
    deps = [
        ":ast_utils",
        ":builtins",
        ":cloverc_lib",
        ":cloverc_main_lib",
        ":context",
        ":functions",
        ":scope",
        "@abseil-py//absl/flags",
        "@abseil-py//absl/logging",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:flagsaver",
        "//clover:clover_attrs_py",
        "//clover:clover_ops_py",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "comptime_eval",
    srcs = ["comptime_eval.py"],
    deps = [
        ":builtins",
        ":ir_utils",
        ":scope",
        "@abseil-py//absl/logging",
    ],
)

py_test(
    name = "comptime_eval_test",
    srcs = ["comptime_eval_test.py"],
    deps = [
        ":comptime_eval",
        ":ir_utils",
        ":scope",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "context",
    srcs = ["context.py"],
    deps = [
        ":ast_utils",
        ":builtins",
        ":scope",
        ":utils",
        "//clover:symbols",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "context_test",
    srcs = ["context_test.py"],
    deps = [
        ":context",
        ":scope",
        "@abseil-py//absl/testing:absltest",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "control_flow",
    srcs = ["control_flow.py"],
    deps = [
        ":ast_utils",
        ":builtins",
        ":comptime_eval",
        ":context",
        ":ir_utils",
        ":narrowing",
        ":scope",
        ":unroll",
        ":value_resolver",
        "@abseil-py//absl/logging",
        "//clover:clover_attrs_py",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
        "//deps/mlir:scf_dialect",
    ],
)

py_test(
    name = "control_flow_test",
    srcs = ["control_flow_test.py"],
    deps = [
        ":builtins",
        ":cloverc_lib",
        ":context",
        ":control_flow",
        ":scope",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_attrs_py",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
        "//deps/mlir:scf_dialect",
    ],
)

py_library(
    name = "functions",
    srcs = ["functions.py"],
    deps = [
        ":ast_utils",
        ":attributes",
        ":builtins",
        ":comptime_eval",
        ":context",
        ":control_flow",
        ":ir_utils",
        ":narrowing",
        ":scope",
        ":value_resolver",
        "@abseil-py//absl/logging",
        "//clover:clover_ops_py",
        "//clover:symbols",
        "//clover:types",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "functions_test",
    srcs = ["functions_test.py"],
    deps = [
        ":builtins",
        ":cloverc_lib",
        ":context",
        ":functions",
        ":scope",
        "@abseil-py//absl/testing:absltest",
        "//clover:symbols",
        "//clover:types",
        "//clover/cpp_emitter:cpp_emitter_lib",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir:pass_manager",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "ir_utils",
    srcs = ["ir_utils.py"],
    deps = [
        ":scope",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "ir_utils_test",
    srcs = ["ir_utils_test.py"],
    deps = [
        ":ir_utils",
        ":scope",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "json_extractor",
    srcs = ["json_extractor.py"],
    visibility = ["//clover:friends"],
    deps = [
        ":scope",
        "@abseil-py//absl/logging",
        "//clover:clover_ops_py",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "json_extractor_test",
    srcs = ["json_extractor_test.py"],
    data = [
        "//clover/test:e2e_ops_verifiers_json",
    ],
    deps = [
        ":builtins",
        ":json_extractor",
        ":scope",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "narrowing",
    srcs = ["narrowing.py"],
    deps = [
        ":ast_utils",
        ":scope",
        ":value_resolver",
        "@abseil-py//absl/logging",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "narrowing_test",
    srcs = ["narrowing_test.py"],
    deps = [
        ":narrowing",
        ":scope",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "scope",
    srcs = ["scope.py"],
    visibility = ["//clover:friends"],
    deps = [
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "scope_test",
    srcs = ["scope_test.py"],
    deps = [
        ":scope",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
    ],
)

py_library(
    name = "sequences",
    srcs = ["sequences.py"],
    deps = [
        ":ast_utils",
        ":comptime_eval",
        ":ir_utils",
        ":scope",
        ":value_resolver",
        "@abseil-py//absl/logging",
        "//clover:clover_attrs_py",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "sequences_test",
    srcs = ["sequences_test.py"],
    deps = [
        ":builtins",
        ":cloverc_lib",
        ":context",
        ":functions",
        ":ir_utils",
        ":scope",
        ":sequences",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_attrs_py",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "unroll",
    srcs = ["unroll.py"],
    deps = [
        ":ast_utils",
        "//clover:clover_attrs_py",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "utils",
    srcs = ["utils.py"],
)

py_test(
    name = "utils_test",
    srcs = ["utils_test.py"],
    deps = [
        ":utils",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_library(
    name = "value_resolver",
    srcs = ["value_resolver.py"],
    deps = [
        ":ast_utils",
        ":ir_utils",
        ":scope",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "value_resolver_test",
    srcs = ["value_resolver_test.py"],
    deps = [
        ":builtins",
        ":ir_utils",
        ":scope",
        ":value_resolver",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

filegroup(
    name = "all_files",
    srcs = ["BUILD"] + glob(
        ["**/*"],
        exclude = ["BUILD"],
    ),
    visibility = ["//clover:__subpackages__"],
)
