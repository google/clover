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

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load(
    "//clover:build_defs.bzl",
    "clover_verifier_library",
)
load(
    "//clover/testing/differential:build_defs.bzl",
    "clover_differential_test",
    "clover_z3_test",
)

package(
    default_visibility = [
        "//clover:__subpackages__",
    ],
)

exports_files([
    "FINDINGS_TENSOR.md",
    "tensor_diff_config.json",
])

filegroup(
    name = "all_files",
    srcs = ["BUILD"] + glob(
        ["**/*"],
        exclude = ["BUILD"],
    ),
)

py_test(
    name = "demo_test",
    srcs = ["demo_test.py"],
    deps = [
        ":fuzz_lib",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_binary(
    name = "fuzz",
    srcs = ["fuzz.py"],
    main = "fuzz.py",
    deps = [
        ":fuzz_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "fuzz_lib",
    srcs = ["fuzz.py"],
    data = [
        ":tensor_fuzz_config.json",
        ":tensor_verifiers.clover.mlir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = ["//clover/sampler:fuzz_cli"],
)

py_binary(
    name = "graph_fuzz",
    srcs = ["graph_fuzz.py"],
    main = "graph_fuzz.py",
    deps = [
        ":graph_fuzz_lib",
        "@abseil-py//absl:app",
    ],
)

py_library(
    name = "graph_fuzz_lib",
    srcs = ["graph_fuzz.py"],
    deps = [
        ":tensor_adapter",
        "@abseil-py//absl:app",
        "//clover/testing/graph_fuzzer:cli",
        "//clover/testing/graph_fuzzer:runner",
    ],
)

py_test(
    name = "graph_fuzz_parallel_test",
    size = "medium",
    srcs = ["graph_fuzz_parallel_test.py"],
    deps = [
        ":graph_fuzz_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover/testing/graph_fuzzer:graph_generator",
        "//clover/testing/graph_fuzzer:runner",
        "//clover/testing/graph_fuzzer:z3_synthesizer",
    ],
)

py_test(
    name = "graph_fuzz_test",
    size = "medium",
    srcs = ["graph_fuzz_test.py"],
    deps = [
        ":graph_fuzz_lib",
        ":tensor_adapter",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:flagsaver",
        "//clover/testing/graph_fuzzer:graph_generator",
        "//clover/testing/graph_fuzzer:runner",
        "//clover/testing/graph_fuzzer:z3_synthesizer",
    ],
)

cc_binary(
    name = "tensor-clover-opt",
    srcs = ["tensor_clover_opt.cc"],
    deps = [
        ":tensor_verifiers",
        ":verifier_report_utils",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:MlirOptLib",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:Transforms",
    ],
)

py_library(
    name = "tensor_adapter",
    srcs = ["tensor_adapter.py"],
    data = [
        ":tensor-clover-opt",
        ":tensor_verifiers.clover.mlir",
    ],
    deps = [
        "//clover:types",
        "//clover/sampler",
        "//clover/testing:mlir_bridge",
        "//clover/testing/graph_fuzzer:dialect_adapter",
    ],
)

py_test(
    name = "tensor_adapter_test",
    srcs = ["tensor_adapter_test.py"],
    deps = [
        ":tensor_adapter",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "//clover/testing:mlir_bridge",
        "//clover/testing/graph_fuzzer:dialect_adapter",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

cc_test(
    name = "tensor_ops_cc_test",
    srcs = ["tensor_ops_cc_test.cc"],
    deps = [
        ":tensor_verifiers",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
    ],
)

clover_differential_test(
    name = "tensor_ops_diff_test",
    dialect_class = "::mlir::tensor::TensorDialect",
    dialect_deps = [
        "@llvm-project//mlir:TensorDialect",
    ],
    diff_config = ":tensor_diff_config.json",
    findings_doc = ":FINDINGS_TENSOR.md",
    op_header = "mlir/Dialect/Tensor/IR/Tensor.h",
    verifier_lib = ":tensor_verifiers",
)

clover_z3_test(
    name = "tensor_ops_z3_test",
    diff_config = ":tensor_diff_config.json",
    findings_doc = ":FINDINGS_TENSOR.md",
    verifier_lib = ":tensor_verifiers",
)

clover_verifier_library(
    name = "tensor_verifiers",
    build_cc = True,
    clover_src = "tensor_ops.clover",
    # Attach `.clover` source-location notes so `tensor-clover-opt` can report
    # `clover_spec_loc` for verifier mismatches.
    emit_assert_notes = True,
    op_deps = [
        "@llvm-project//mlir:TensorDialect",
    ],
    op_header = "mlir/Dialect/Tensor/IR/Tensor.h",
    td_deps = [
        "@llvm-project//mlir:TensorOpsTdFiles",
    ],
    td_file = "@llvm-project//mlir:include/mlir/Dialect/Tensor/IR/TensorOps.td",
    wrap_ssa_values = True,
)

cc_library(
    name = "verifier_report_utils",
    srcs = ["verifier_report_utils.cc"],
    hdrs = ["verifier_report_utils.h"],
    deps = ["@llvm-project//llvm:Support"],
)

cc_test(
    name = "verifier_report_utils_test",
    srcs = ["verifier_report_utils_test.cc"],
    deps = [
        ":verifier_report_utils",
        "@googletest//:gtest_main",
    ],
)
