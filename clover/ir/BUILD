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
load(
    "//clover:build_defs.bzl",
    "clover_attrs",
    "clover_dialect",
    "clover_ops",
    "clover_types",
)

package(
    default_visibility = ["//clover:__subpackages__"],
)

exports_files(
    [
        "clover_attrs.td",
        "clover_ops.td",
    ],
    visibility = ["//clover:__pkg__"],
)

filegroup(
    name = "all_files",
    srcs = ["BUILD"] + glob(
        ["**/*"],
        exclude = ["BUILD"],
    ),
)

clover_attrs(
    name = "clover_attrs",
    build_cc = True,
    td_deps = [
        ":clover_dialect_td_files",
        "@llvm-project//mlir:OpBaseTdFiles",
    ],
    td_file = "clover_attrs.td",
)

clover_dialect(
    name = "clover_dialect",
    build_cc = True,
    td_deps = [
        "@llvm-project//mlir:OpBaseTdFiles",
    ],
    td_file = "clover_dialect.td",
)

clover_ops(
    name = "clover_ops",
    build_cc = True,
    td_deps = [
        ":clover_attrs_td_files",
        ":clover_types_td_files",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
    td_file = "clover_ops.td",
)

clover_types(
    name = "clover_types",
    build_cc = True,
    td_deps = [
        ":clover_attrs_td_files",
        ":clover_dialect_td_files",
        "@llvm-project//mlir:OpBaseTdFiles",
    ],
    td_file = "clover_types.td",
)

cc_library(
    name = "dialect_reg",
    srcs = ["dialect_reg.cc"],
    hdrs = ["dialect_reg.h"],
    deps = [
        ":ir",
        ":upstream_dialects",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:CAPIIRHeaders",
        "@llvm-project//mlir:IR",
    ],
)

cc_library(
    name = "ir",
    srcs = [
        "attrs.cc",
        "dialect.cc",
        "ops.cc",
        "types.cc",
    ],
    hdrs = [
        "attrs.h",
        "dialect.h",
        "ops.h",
        "types.h",
    ],
    deps = [
        ":clover_attrs_cc",
        ":clover_dialect_cc",
        ":clover_ops_cc",
        ":clover_types_cc",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
    ],
)

cc_test(
    name = "ir_test",
    srcs = ["ir_test.cc"],
    deps = [
        ":ir",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AsmParser",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
    ],
)

cc_library(
    name = "upstream_dialects",
    srcs = ["upstream_dialects.cc"],
    hdrs = ["upstream_dialects.h"],
    deps = [
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SCFDialect",
    ],
)
