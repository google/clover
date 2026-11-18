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

load("@bazel_skylib//rules:build_test.bzl", "build_test")
load("//deps/mlir:py_extension.bzl", "py_extension")

package(default_visibility = ["//visibility:public"])

COPTS = [
    "-fexceptions",
    "-frtti",
]

FEATURES = ["-use_header_modules"]

py_extension(
    name = "_mlir",
    srcs = [
        "@llvm-project//mlir:MLIRBindingsPythonSourceFiles",
        "@llvm-project//mlir:lib/Bindings/Python/MainModule.cpp",
    ],
    copts = COPTS,
    features = FEATURES,
    imports = ["../.."],
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:CAPIAsync",
        "@llvm-project//mlir:CAPIDebug",
        "@llvm-project//mlir:CAPIIR",
        "@llvm-project//mlir:CAPIInterfaces",
        "@llvm-project//mlir:CAPITransforms",
        "@llvm-project//mlir:MLIRBindingsPythonHeadersAndDeps",
        "@llvm-project//mlir:MLIRBindingsPythonLibHeaders",
        "@llvm-project//mlir:MLIRBindingsPythonNanobindHeadersAndDeps",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:config",
        "@nanobind",
    ],
)

py_extension(
    name = "_mlirRegisterEverything",
    srcs = ["@llvm-project//mlir:lib/Bindings/Python/RegisterEverything.cpp"],
    copts = COPTS,
    features = FEATURES,
    imports = ["../.."],
    tags = ["manual"],
    deps = [
        "@llvm-project//mlir:CAPIRegisterEverything",
        "@llvm-project//mlir:MLIRBindingsPythonNanobindHeadersAndDeps",
        "@nanobind",
    ],
)

build_test(
    name = "mlir_capi_extensions_test",
    targets = [":_mlir"],
)
