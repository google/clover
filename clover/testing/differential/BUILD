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
load("@bazel_skylib//:bzl_library.bzl", "bzl_library")
load(":build_defs.bzl", "clover_mutation_runner")
load(":build_defs_test.bzl", "build_defs_test_suite")

package(
    default_visibility = ["//clover:__subpackages__"],
)

exports_files(
    [
        "build_defs.bzl",
        "mutation_runner_main.py",
        "z3_harness_test_main.py",
    ],
    visibility = ["//clover:users"],
)

py_library(
    name = "boundary_probes",
    srcs = ["boundary_probes.py"],
    deps = [
        "//clover/sampler",
        "//clover/sampler:schema",
        "//clover/testing:mlir_bridge",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:ir",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "boundary_probes_test",
    srcs = ["boundary_probes_test.py"],
    deps = [
        ":boundary_probes",
        "@abseil-py//absl/testing:absltest",
        "//clover/sampler:schema",
        "@pypi//z3_solver",
    ],
)

bzl_library(
    name = "build_defs_bzl",
    srcs = ["build_defs.bzl"],
    visibility = ["//clover:users"],
    deps = [
        "@rules_cc//cc:core_rules",
        "@rules_python//python:py_binary_bzl",
        "@rules_python//python:py_test_bzl",
        "@bazel_skylib//lib:paths",
    ],
)

build_defs_test_suite(name = "build_defs_test")

py_library(
    name = "corpus_io",
    srcs = ["corpus_io.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":divergence",
        "//clover/testing:mlir_bridge",
        "//clover/z3_emitter:assertions",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_test(
    name = "corpus_io_test",
    srcs = ["corpus_io_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":corpus_io",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_binary(
    name = "corpus_summary",
    srcs = ["corpus_summary.py"],
    deps = [":corpus_summary_lib"],
)

py_library(
    name = "corpus_summary_lib",
    srcs = ["corpus_summary.py"],
    deps = [
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
    ],
)

py_test(
    name = "corpus_summary_test",
    srcs = ["corpus_summary_test.py"],
    deps = [
        ":corpus_summary_lib",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_library(
    name = "diff_config",
    srcs = ["diff_config.py"],
    visibility = ["//clover:users"],
)

py_test(
    name = "diff_config_test",
    srcs = ["diff_config_test.py"],
    data = [
        "//clover/test:e2e_diff_config.json",
    ],
    deps = [
        ":diff_config",
        ":mutation_targets",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_binary(
    name = "diff_corpus_gen_main",
    srcs = ["diff_corpus_gen_main.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    visibility = ["//clover:users"],
    deps = [
        ":diff_corpus_gen_main_lib",
    ],
)

py_library(
    name = "diff_corpus_gen_main_lib",
    srcs = ["diff_corpus_gen_main.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":boundary_probes",
        ":corpus_io",
        ":diff_config",
        ":divergence",
        ":harness_codegen",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "@abseil-py//absl/logging",
        "//clover:clover_dialect_py",
        "//clover/sampler",
        "//clover/sampler:schema",
        "//clover/testing:mlir_bridge",
        "//clover/z3_emitter:assertions",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "diff_corpus_gen_test",
    srcs = ["diff_corpus_gen_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":boundary_probes",
        ":corpus_io",
        ":diff_config",
        ":diff_corpus_gen_main_lib",
        "@abseil-py//absl:app",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:flagsaver",
        "//clover:clover_dialect_py",
        "//clover/sampler:schema",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "diff_corpus_provenance_test",
    size = "large",
    timeout = "short",
    srcs = ["diff_corpus_provenance_test.py"],
    data = [
        "//clover/test:e2e_ops_diff_test_corpus.jsonl",
    ],
    deps = [
        ":mutation_targets",
        "@abseil-py//absl/testing:absltest",
    ],
)

cc_library(
    name = "diff_harness_lib",
    testonly = True,
    srcs = ["diff_harness.cc"],
    hdrs = ["diff_harness.h"],
    visibility = ["//clover:users"],
    deps = [
        "@googletest//:gtest",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/flags:parse",
        "@abseil-cpp//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:Support",
    ],
)

cc_library(
    name = "diff_harness_main",
    testonly = True,
    srcs = ["diff_harness_main.cc"],
    deps = [
        ":diff_harness_lib",
    ],
    alwayslink = True,
)

py_library(
    name = "divergence",
    srcs = ["divergence.py"],
    visibility = ["//clover:users"],
    deps = [
        "//clover:clover_dialect_py",
        "//clover:symbols",
        "//clover/cpp_emitter:namespaces",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "divergence_test",
    srcs = ["divergence_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":divergence",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "//clover:clover_dialect_py",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "harness_codegen",
    srcs = ["harness_codegen.py"],
    deps = [
        "//clover:symbols",
        "//clover:utils",
        "//clover/cpp_emitter:namespaces",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "harness_codegen_test",
    srcs = ["harness_codegen_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":harness_codegen",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

cc_library(
    name = "mutation_hook",
    testonly = True,
    hdrs = ["mutation_hook.h"],
    visibility = ["//clover:users"],
    deps = [
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "mutation_hook_test",
    srcs = ["mutation_hook_test.cc"],
    deps = [
        ":mutation_hook",
        "@googletest//:gtest_main",
    ],
)

py_library(
    name = "mutation_report",
    testonly = True,
    srcs = ["mutation_report.py"],
)

py_test(
    name = "mutation_report_test",
    srcs = ["mutation_report_test.py"],
    deps = [
        ":mutation_report",
        "@abseil-py//absl/testing:absltest",
    ],
)

clover_mutation_runner(
    name = "mutation_runner",
    corpus_files = [
        "//clover/test:e2e_ops_diff_test_corpus.jsonl",
    ],
    diff_configs = [
        "//clover/test:e2e_diff_config.json",
    ],
    ir_to_cpp = {
        "//clover/test:e2e_mlir_ops_verifiers.clover.mlir": (
            "//clover/test:e2e_mlir_ops_verifiers_mutable.cc"
        ),
    },
    op_generic_binaries = {
        "test.*": "//clover/test:e2e_ops_mutable_diff_test",
    },
    op_handwritten_binaries = {
        "test.*": "//clover/test:e2e_ops_mutable_cc_test",
        "test.BroadcastOp": "//clover/test:e2e_broadcast_mutable_cc_test",
    },
)

py_library(
    name = "mutation_runner_lib",
    testonly = True,
    srcs = ["mutation_runner.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    visibility = ["//clover:users"],
    deps = [
        ":corpus_io",
        ":diff_config",
        ":divergence",
        ":mutation_report",
        ":mutation_targets",
        ":spec_mutation",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "@abseil-py//absl/logging",
        "//clover:clover_dialect_py",
        "//clover:utils",
        "//clover/testing:mlir_bridge",
        "//clover/z3_emitter:assertions",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_test(
    name = "mutation_runner_test",
    srcs = ["mutation_runner_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":corpus_io",
        ":diff_corpus_gen_main_lib",
        ":mutation_runner_lib",
        ":mutation_targets",
        ":spec_mutation",
        "@abseil-py//absl:app",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:flagsaver",
        "//clover:clover_dialect_py",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "mutation_targets",
    testonly = True,
    srcs = ["mutation_targets.py"],
)

py_test(
    name = "mutation_targets_test",
    srcs = ["mutation_targets_test.py"],
    deps = [
        ":mutation_targets",
        "@abseil-py//absl/testing:absltest",
    ],
)

py_library(
    name = "spec_mutation",
    testonly = True,
    srcs = ["spec_mutation.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":corpus_io",
        ":diff_config",
        ":diff_corpus_gen_main_lib",
        ":divergence",
        "//clover/testing:mlir_bridge",
        "//clover/z3_emitter:assertions",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "spec_mutation_test",
    srcs = ["spec_mutation_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":corpus_io",
        ":diff_config",
        ":diff_corpus_gen_main_lib",
        ":spec_mutation",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_binary(
    name = "z3_harness_main",
    srcs = ["z3_harness_main.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    visibility = ["//clover:users"],
    deps = [
        ":z3_harness_main_lib",
    ],
)

py_library(
    name = "z3_harness_main_lib",
    srcs = ["z3_harness_main.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    visibility = ["//clover:users"],
    deps = [
        ":diff_config",
        ":divergence",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "@abseil-py//absl/logging",
        "//clover:clover_dialect_py",
        "//clover/sampler:schema",
        "//clover/testing:mlir_bridge",
        "//clover/z3_emitter:assertions",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "z3_harness_test",
    srcs = ["z3_harness_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":z3_harness_main_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//clover/z3_emitter:utils",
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
