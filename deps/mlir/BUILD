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
load("//deps/mlir:mlir_py_library.bzl", "mlir_py_library")

package(default_visibility = ["//visibility:public"])

exports_files([
    "mlir_py_library.bzl",
    "py_extension.bzl",
])

# Core non-dialect MLIR Python libraries (alphabetized).

mlir_py_library(
    name = "core",
    srcs = ["@llvm-project//mlir/python:DialectCorePyFiles"],
    imports = [".."],
    subdir = "dialects",
)

mlir_py_library(
    name = "extras",
    srcs = ["@llvm-project//mlir/python:ExtrasPyFiles"],
    subdir = "extras",
    deps = [
        ":core",
        ":ir",
        ":mlir",
    ],
)

mlir_py_library(
    name = "ir",
    srcs = ["@llvm-project//mlir/python:IRPyFiles"],
    deps = [":mlir"],
)

py_library(
    name = "mlir",
    imports = [".."],
    deps = [
        ":mlir_libs",
        "//deps/mlir/_mlir_libs:_mlir",
    ],
)

mlir_py_library(
    name = "mlir_libs",
    srcs = ["@llvm-project//mlir/python:MlirLibsPyFiles"],
    imports = [".."],
    subdir = "_mlir_libs",
)

mlir_py_library(
    name = "pass_manager",
    srcs = ["@llvm-project//mlir/python:PassManagerPyFiles"],
    deps = [":mlir"],
)

# Dialect MLIR Python libraries consumed by Clover (alphabetized).

mlir_py_library(
    name = "arithmetic_dialect",
    srcs = ["@llvm-project//mlir/python:ArithOpsPyFiles"],
    subdir = "dialects",
    deps = [
        ":core",
        ":ir",
        ":mlir",
    ],
)

mlir_py_library(
    name = "builtin_dialect",
    srcs = ["@llvm-project//mlir/python:BuiltinOpsPyFiles"],
    subdir = "dialects",
    deps = [
        ":core",
        ":extras",
        ":ir",
        ":mlir",
    ],
)

mlir_py_library(
    name = "emitc_dialect",
    srcs = ["@llvm-project//mlir/python:EmitCPyFiles"],
    subdir = "dialects",
    deps = [
        ":core",
        ":ir",
        ":mlir",
    ],
)

mlir_py_library(
    name = "func_dialect",
    srcs = ["@llvm-project//mlir/python:FuncPyFiles"],
    subdir = "dialects",
    deps = [
        ":core",
        ":ir",
        ":mlir",
    ],
)

mlir_py_library(
    name = "scf_dialect",
    srcs = ["@llvm-project//mlir/python:SCFPyFiles"],
    subdir = "dialects",
    deps = [
        ":arithmetic_dialect",
        ":core",
        ":ir",
        ":mlir",
    ],
)

py_test(
    name = "smoke_test",
    srcs = ["smoke_test.py"],
    tags = ["manual"],
    deps = [
        ":arithmetic_dialect",
        ":builtin_dialect",
        ":emitc_dialect",
        ":func_dialect",
        ":ir",
        ":mlir",
        ":pass_manager",
        ":scf_dialect",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)
