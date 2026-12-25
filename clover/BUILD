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

load("@bazel_skylib//:bzl_library.bzl", "bzl_library")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load("//deps/mlir:py_extension.bzl", "py_extension")
load(":build_defs.bzl", "clover_attrs", "clover_ops")

package(
    default_visibility = [
        "//clover:__subpackages__",
    ],
)

exports_files(["lit.cfg.py"])

package_group(
    name = "friends",
    includes = [":internal"],
    packages = [
    ],
)

package_group(
    name = "internal",
    packages = [
        "//clover/...",
        "//examples/...",
    ],
)

package_group(
    name = "users",
    includes = [":friends"],
    packages = ["public"],
)

exports_files(
    ["build_defs.bzl"],
    visibility = [":users"],
)

exports_files(
    glob([
        "*.clover",
        "docs/*.md",
    ]),
    visibility = ["//clover:__subpackages__"],
)

filegroup(
    name = "all_files",
    srcs = ["BUILD"] + glob(
        ["**/*"],
        exclude = ["BUILD"],
    ),
)

filegroup(
    name = "exportable_srcs",
    srcs = [
        ":all_files",
        "//clover/clover_opt:all_files",
        "//clover/clover_opt/test:all_files",
        "//clover/cloverc:all_files",
        "//clover/cloverc/test:all_files",
        "//clover/cpp_emitter:all_files",
        "//clover/cpp_emitter/test:all_files",
        "//clover/dialects:all_files",
        "//examples/mlir_tensor:all_files",
        "//examples/tfl:all_files",
        "//clover/ir:all_files",
        "//clover/lib:all_files",
        "//clover/sampler:all_files",
        "//clover/test:all_files",
        "//clover/testing:all_files",
        "//clover/testing/differential:all_files",
        "//clover/testing/graph_fuzzer:all_files",
        "//clover/tools:all_files",
        "//clover/tools/testdata:all_files",
        "//clover/z3_emitter:all_files",
    ],
)

# TODO: Define a way (per language) to get all of clover IR,
# C++, Python, etc. from one target.

py_extension(
    name = "_clover_ext",
    srcs = ["clover_py_ext.cc"],
    copts = [
        "-fexceptions",
        "-fno-strict-aliasing",
    ],
    features = ["-use_header_modules"],
    deps = [
        "@llvm-project//mlir:CAPIIRHeaders",
        "@llvm-project//mlir:MLIRBindingsPythonNanobindHeadersAndDeps",
        "@nanobind",
        "//clover/ir:dialect_reg",
    ],
)

py_library(
    name = "_runfiles",
    srcs = ["_runfiles.py"],
    deps = ["@rules_python//python/runfiles"],
)

py_test(
    name = "_runfiles_test",
    srcs = ["_runfiles_test.py"],
    deps = [
        ":_runfiles",
        "@abseil-py//absl/testing:absltest",
    ],
)

bzl_library(
    name = "build_defs_bzl",
    srcs = ["build_defs.bzl"],
    visibility = [":users"],
    deps = [
        "@rules_cc//cc:core_rules",
        "@rules_python//python:py_library_bzl",
        "@rules_shell//shell:rules_bzl",
        "@bazel_skylib//lib:paths",
    ],
)

clover_attrs(
    name = "clover_attrs",
    build_py = True,
    build_td = False,
    td_deps = [
        "//clover/ir:clover_attrs_td_files",
    ],
    td_file = "//clover/ir:clover_attrs.td",
)

py_library(
    name = "clover_dialect_py",
    srcs = [
        "clover_dialect.py",
        "//clover/dialects:clover.py",
    ],
    visibility = [":users"],
    deps = [
        ":_clover_ext",
        "//deps/mlir:builtin_dialect",
        "//deps/mlir:core",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir:scf_dialect",
    ],
)

py_test(
    name = "clover_dialect_test",
    srcs = ["clover_dialect_test.py"],
    deps = [
        ":_clover_ext",
        ":clover_dialect_py",
        ":floating_point",
        ":types",
        "@abseil-py//absl/testing:absltest",
        "//deps/mlir:core",
        "//deps/mlir:ir",
    ],
)

clover_ops(
    name = "clover_ops",
    build_py = True,
    build_td = False,
    td_deps = [
        "//clover/ir:clover_ops_td_files",
    ],
    td_file = "//clover/ir:clover_ops.td",
)

py_library(
    name = "emitter_common",
    srcs = ["emitter_common.py"],
    deps = ["//deps/mlir:ir"],
)

py_library(
    name = "floating_point",
    srcs = ["floating_point.py"],
    deps = [
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "license_header_test",
    srcs = ["license_header_test.py"],
    data = [":exportable_srcs"],
    deps = ["@abseil-py//absl/testing:absltest"],
)

py_library(
    name = "symbols",
    srcs = ["symbols.py"],
    deps = [
        ":types",
        "//deps/mlir:func_dialect",
    ],
)

py_test(
    name = "symbols_test",
    srcs = ["symbols_test.py"],
    deps = [
        ":symbols",
        ":types",
        "@abseil-py//absl/testing:absltest",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "types",
    srcs = ["types.py"],
    visibility = [":users"],
    deps = [
        ":floating_point",
        "//deps/mlir:ir",
    ],
)

py_test(
    name = "types_test",
    srcs = ["types_test.py"],
    deps = [
        ":floating_point",
        ":types",
        "@abseil-py//absl/testing:absltest",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "utils",
    srcs = ["utils.py"],
    visibility = [":users"],
    deps = [":_runfiles"],
)

py_test(
    name = "utils_test",
    srcs = ["utils_test.py"],
    data = ["//:LICENSE"],
    deps = [
        ":utils",
        "@abseil-py//absl/flags",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
    ],
)
