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
    op_deps = [
        "@llvm-project//mlir:TensorDialect",
    ],
    op_header = "mlir/Dialect/Tensor/IR/Tensor.h",
    td_deps = [
        "@llvm-project//mlir:TensorOpsTdFiles",
    ],
    td_file = "@llvm-project//mlir:include/mlir/Dialect/Tensor/IR/TensorOps.td",
)
