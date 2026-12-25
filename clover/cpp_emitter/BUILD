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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = ["//clover:__subpackages__"],
)

py_library(
    name = "builtins",
    srcs = ["builtins.py"],
    deps = [
        ":emitc_utils",
        ":verbatim",
        "@abseil-py//absl/logging",
        "//clover:types",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "control_flow",
    srcs = ["control_flow.py"],
    deps = [
        ":emitc_utils",
        ":namespaces",
        "@abseil-py//absl/logging",
        "//clover:types",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "control_flow_test",
    srcs = ["control_flow_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":control_flow",
        ":emitc_utils",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//clover:types",
        "//deps/mlir:arithmetic_dialect",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir:scf_dialect",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_binary(
    name = "cpp_emitter",
    srcs = ["cpp_emitter.py"],
    data = [
        "@llvm-project//mlir:mlir-translate",
    ],
    visibility = ["//clover:users"],
    deps = [
        ":cpp_emitter_lib",
        ":namespaces",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "//clover:clover_dialect_py",
        "//clover:utils",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "cpp_emitter_lib",
    srcs = ["cpp_emitter_lib.py"],
    visibility = ["//clover:friends"],
    deps = [
        ":builtins",
        ":control_flow",
        ":formatting",
        ":member_access",
        ":namespaces",
        ":prologue",
        ":sequences",
        ":verbatim",
        "@abseil-py//absl/logging",
        "//clover:clover_attrs_py",
        "//clover:clover_ops_py",
        "//clover:emitter_common",
        "//clover:symbols",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:builtin_dialect",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_test(
    name = "cpp_emitter_lib_test",
    srcs = ["cpp_emitter_lib_test.py"],
    deps = [
        ":builtins",
        ":cpp_emitter_lib",
        ":emitc_utils",
        ":namespaces",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "emitc_utils",
    srcs = ["emitc_utils.py"],
    deps = [
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "emitc_utils_test",
    srcs = ["emitc_utils_test.py"],
    deps = [
        ":emitc_utils",
        "@abseil-py//absl/testing:absltest",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "formatting",
    srcs = ["formatting.py"],
    deps = [
        ":control_flow",
        ":namespaces",
        ":verbatim",
        "@abseil-py//absl/logging",
        "//clover:emitter_common",
        "//clover:types",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "formatting_test",
    srcs = ["formatting_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":cpp_emitter_lib",
        ":emitc_utils",
        ":formatting",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

cc_test(
    name = "for_loop_cc_test",
    srcs = ["for_loop_cc_test.cc"],
    deps = [
        ":for_loop_verifiers",
        ":test_ops_stub",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

cc_library(
    name = "for_loop_verifiers",
    testonly = True,
    srcs = ["for_loop_verifiers.cc"],
    hdrs = ["for_loop_verifiers.h"],
    deps = [
        ":test_ops_stub",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AsmParser",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:Support",
    ],
)

genrule(
    name = "for_loop_verifiers_gen",
    testonly = True,
    srcs = ["//clover/cpp_emitter/test:for_loop.mlir"],
    outs = [
        "for_loop_verifiers.cc",
        "for_loop_verifiers.h",
    ],
    cmd = (
        "$(location :cpp_emitter)" +
        " --headers=clover/cpp_emitter/test_ops_stub.h" +
        " --input_file=$(location //clover/cpp_emitter/test:for_loop.mlir)" +
        " --output_file=$(location for_loop_verifiers.cc)" +
        " --output_header_file=$(location for_loop_verifiers.h)"
    ),
    tools = [":cpp_emitter"],
)

py_library(
    name = "member_access",
    srcs = ["member_access.py"],
    deps = [
        ":builtins",
        ":emitc_utils",
        ":namespaces",
        ":verbatim",
        "@abseil-py//absl/logging",
        "//clover:clover_attrs_py",
        "//clover:floating_point",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:builtin_dialect",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "member_access_test",
    srcs = ["member_access_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":emitc_utils",
        ":member_access",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//clover:floating_point",
        "//clover:types",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "namespaces",
    srcs = ["namespaces.py"],
    visibility = ["//clover:friends"],
    deps = [
        "//clover:floating_point",
        "//clover:symbols",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "namespaces_test",
    srcs = ["namespaces_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":namespaces",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//clover:types",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "prologue",
    srcs = ["prologue.py"],
    deps = [
        ":member_access",
        ":namespaces",
        ":verbatim",
        "//clover:floating_point",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "prologue_test",
    srcs = ["prologue_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":emitc_utils",
        ":prologue",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//clover:types",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "sequences",
    srcs = ["sequences.py"],
    deps = [
        ":control_flow",
        ":emitc_utils",
        ":namespaces",
        ":verbatim",
        "@abseil-py//absl/logging",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "sequences_test",
    srcs = ["sequences_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":cpp_emitter_lib",
        ":emitc_utils",
        ":sequences",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

cc_library(
    name = "test_ops_stub",
    testonly = True,
    hdrs = ["test_ops_stub.h"],
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

py_library(
    name = "verbatim",
    srcs = ["verbatim.py"],
    deps = [
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "verbatim_test",
    srcs = ["verbatim_test.py"],
    data = glob(["*.py"]) + [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":emitc_utils",
        ":verbatim",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "//deps/mlir:emitc_dialect",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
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
