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
load("@rules_python//python:py_test.bzl", "py_test")
load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "td_library")
load(
    "//clover:build_defs.bzl",
    "clover_library",
    "clover_verifier_library",
)
load(
    "//clover/testing/differential:build_defs.bzl",
    "clover_differential_test",
    "clover_mutable_differential_binary",
    "clover_z3_test",
)
load(":build_defs_test.bzl", "build_defs_test_suite")

package(
    default_visibility = ["//clover:__subpackages__"],
)

exports_files(
    [
        "FINDINGS_TEST.md",
        "e2e_diff_config.json",
    ],
    visibility = ["//clover:__subpackages__"],
)

gentbl_cc_library(
    name = "e2e_ops_inc_gen",
    testonly = True,
    tbl_outs = {
        "e2e_ops.h.inc": [
            "-gen-op-decls",
            "-op-include-regex=test\\.(binary_one_result|confined|nullary|segmented|typed_getters|unary_two_results|variadic_result)",
        ],
        "e2e_ops.cc.inc": [
            "-gen-op-defs",
            "-op-include-regex=test\\.(binary_one_result|confined|nullary|segmented|typed_getters|unary_two_results|variadic_result)",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "e2e_ops.td",
    deps = [":e2e_ops_td_files"],
)

cc_test(
    name = "e2e_broadcast_cc_test",
    srcs = ["e2e_broadcast_cc_test.cc"],
    deps = [
        ":e2e_ops_stub",
        ":e2e_ops_verifiers",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:Dialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

cc_test(
    name = "e2e_ops_cc_test",
    srcs = ["e2e_ops_cc_test.cc"],
    deps = [
        ":e2e_ops_stub",
        ":e2e_ops_verifiers",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

gentbl_cc_library(
    name = "e2e_dialect_inc_gen",
    testonly = True,
    tbl_outs = {
        "e2e_dialect.h.inc": [
            "-gen-dialect-decls",
            "-dialect=test",
        ],
        "e2e_dialect.cc.inc": [
            "-gen-dialect-defs",
            "-dialect=test",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "e2e_ops.td",
    deps = [":e2e_ops_td_files"],
)

cc_library(
    name = "e2e_ops_stub",
    testonly = True,
    srcs = ["e2e_ops_stub.cc"],
    hdrs = ["e2e_ops_stub.h"],
    deps = [
        ":e2e_dialect_inc_gen",
        ":e2e_ops_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

td_library(
    name = "e2e_ops_td_files",
    testonly = True,
    srcs = ["e2e_ops.td"],
    deps = ["@llvm-project//mlir:OpBaseTdFiles"],
)

build_defs_test_suite(name = "build_defs_test")

clover_library(
    name = "e2e_base_helpers",
    testonly = True,
    srcs = ["e2e_base_helpers.clover"],
)

clover_library(
    name = "e2e_helpers",
    testonly = True,
    srcs = ["e2e_helpers.clover"],
    deps = [":e2e_base_helpers"],
)

clover_library(
    name = "e2e_prefixed_helpers",
    testonly = True,
    srcs = ["e2e_prefixed_helpers.clover"],
    import_prefix = "custom_pkg",
)

clover_verifier_library(
    name = "e2e_ops_verifiers",
    testonly = True,
    clover_src = "e2e_ops.clover",
    op_deps = [":e2e_ops_stub"],
    op_header = "clover/test/e2e_ops_stub.h",
    td_deps = [":e2e_ops_td_files"],
    td_file = "clover/test/e2e_ops.td",
    wrap_ssa_values = True,
    deps = [
        ":e2e_helpers",
        ":e2e_prefixed_helpers",
    ],
)

clover_verifier_library(
    name = "e2e_ops_verifiers_mutable",
    testonly = True,
    clover_src = "e2e_ops.clover",
    emit_mutation_hooks = True,
    json_schema = ":e2e_ops.td.json",
    op_deps = [":e2e_ops_stub"],
    op_header = "clover/test/e2e_ops_stub.h",
    wrap_ssa_values = True,
    deps = [
        ":e2e_helpers",
        ":e2e_prefixed_helpers",
    ],
)

py_test(
    name = "e2e_ops_z3_test",
    srcs = ["e2e_ops_z3_test.py"],
    data = [
        ":e2e_ops_verifiers.clover.mlir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        "@abseil-py//absl/testing:absltest",
        "//clover/z3_emitter:z3_emitter_lib",
        "//clover/z3_emitter:z3_emitter_test_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:scf_dialect",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

gentbl_cc_library(
    name = "e2e_mlir_ops_inc_gen",
    testonly = True,
    tbl_outs = {
        "e2e_mlir_ops.h.inc": ["-gen-op-decls"],
        "e2e_mlir_ops.cc.inc": ["-gen-op-defs"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "e2e_ops.td",
    deps = [":e2e_ops_td_files"],
)

cc_library(
    name = "e2e_mlir_ops",
    testonly = True,
    srcs = ["e2e_mlir_ops.cc"],
    hdrs = ["e2e_mlir_ops.h"],
    deps = [
        ":e2e_dialect_inc_gen",
        ":e2e_mlir_ops_inc_gen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

clover_verifier_library(
    name = "e2e_mlir_ops_verifiers",
    testonly = True,
    clover_src = "e2e_ops.clover",
    json_schema = ":e2e_ops.td.json",
    op_deps = [":e2e_mlir_ops"],
    op_header = "clover/test/e2e_mlir_ops.h",
    wrap_ssa_values = True,
    deps = [
        ":e2e_helpers",
        ":e2e_prefixed_helpers",
    ],
)

clover_verifier_library(
    name = "e2e_mlir_ops_verifiers_assert_notes",
    testonly = True,
    clover_src = "e2e_ops.clover",
    emit_assert_notes = True,
    json_schema = ":e2e_ops.td.json",
    op_deps = [":e2e_mlir_ops"],
    op_header = "clover/test/e2e_mlir_ops.h",
    wrap_ssa_values = True,
    deps = [
        ":e2e_helpers",
        ":e2e_prefixed_helpers",
    ],
)

cc_test(
    name = "e2e_assert_notes_cc_test",
    srcs = ["e2e_assert_notes_cc_test.cc"],
    deps = [
        ":e2e_mlir_ops",
        ":e2e_mlir_ops_verifiers_assert_notes",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

clover_verifier_library(
    name = "e2e_mlir_ops_verifiers_mutable",
    testonly = True,
    clover_src = "e2e_ops.clover",
    emit_mutation_hooks = True,
    json_schema = ":e2e_ops.td.json",
    op_deps = [":e2e_mlir_ops"],
    op_header = "clover/test/e2e_mlir_ops.h",
    wrap_ssa_values = True,
    deps = [
        ":e2e_helpers",
        ":e2e_prefixed_helpers",
    ],
)

clover_z3_test(
    name = "e2e_ops_generic_z3_test",
    findings_doc = ":FINDINGS_TEST.md",
    verifier_lib = ":e2e_mlir_ops_verifiers",
)

clover_differential_test(
    name = "e2e_ops_diff_test",
    dialect_class = "::mlir::test::TestDialect",
    dialect_deps = [":e2e_mlir_ops"],
    diff_config = ":e2e_diff_config.json",
    findings_doc = ":FINDINGS_TEST.md",
    op_header = "clover/test/e2e_mlir_ops.h",
    verifier_lib = ":e2e_mlir_ops_verifiers",
)

cc_binary(
    name = "e2e_broadcast_mutable_cc_test",
    testonly = True,
    srcs = ["e2e_broadcast_cc_test.cc"],
    deps = [
        ":e2e_ops_stub",
        ":e2e_ops_verifiers_mutable",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:Dialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

cc_binary(
    name = "e2e_ops_mutable_cc_test",
    testonly = True,
    srcs = ["e2e_ops_cc_test.cc"],
    deps = [
        ":e2e_ops_stub",
        ":e2e_ops_verifiers_mutable",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

clover_mutable_differential_binary(
    name = "e2e_ops_mutable_diff_test",
    dialect_class = "::mlir::test::TestDialect",
    dialect_deps = [":e2e_mlir_ops"],
    diff_config = ":e2e_diff_config.json",
    findings_doc = ":FINDINGS_TEST.md",
    op_header = "clover/test/e2e_mlir_ops.h",
    verifier_lib = ":e2e_mlir_ops_verifiers_mutable",
)

clover_verifier_library(
    name = "e2e_ops_verifiers_no_cc",
    testonly = True,
    build_cc = False,
    clover_src = "e2e_ops.clover",
    json_schema = ":e2e_ops.td.json",
    op_header = "clover/test/e2e_ops_stub.h",
    wrap_ssa_values = True,
    deps = [
        ":e2e_helpers",
        ":e2e_prefixed_helpers",
    ],
)

cc_library(
    name = "e2e_ops_verifiers_no_cc_lib",
    testonly = True,
    srcs = [":e2e_ops_verifiers_no_cc.cc"],
    hdrs = [":e2e_ops_verifiers_no_cc.h"],
    defines = ["CLOVER_NO_CC_VERIFIERS"],
    deps = [
        ":e2e_ops_stub",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AsmParser",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:Support",
    ],
)

cc_test(
    name = "e2e_ops_no_cc_cc_test",
    testonly = True,
    srcs = ["e2e_ops_cc_test.cc"],
    deps = [
        ":e2e_ops_stub",
        ":e2e_ops_verifiers_no_cc_lib",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

clover_verifier_library(
    name = "e2e_shaped_ops_verifiers",
    testonly = True,
    clover_src = "e2e_shaped_ops.clover",
    json_schema = ":e2e_ops.td.json",
    op_deps = [":e2e_mlir_ops"],
    op_header = "clover/test/e2e_mlir_ops.h",
    wrap_ssa_values = True,
)

cc_test(
    name = "e2e_shaped_cc_test",
    srcs = ["e2e_shaped_cc_test.cc"],
    deps = [
        ":e2e_mlir_ops",
        ":e2e_shaped_ops_verifiers",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

py_test(
    name = "e2e_shaped_ops_z3_test",
    srcs = ["e2e_shaped_ops_z3_test.py"],
    data = [
        ":e2e_shaped_ops_verifiers.clover.mlir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover/sampler",
        "//clover/sampler:negative_sampler",
        "//clover/sampler:schema",
        "//clover/testing:mlir_bridge",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//clover/z3_emitter:z3_emitter_test_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir:scf_dialect",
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
