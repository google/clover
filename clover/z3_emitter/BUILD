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
    name = "assertions",
    srcs = ["assertions.py"],
    deps = [
        "//deps/mlir:ir",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "assertions_test",
    srcs = ["assertions_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":assertions",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_ops_py",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "bounds",
    srcs = ["bounds.py"],
    deps = [
        ":domain",
        ":types",
        ":utils",
        "//clover:types",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "bounds_test",
    srcs = ["bounds_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":bounds",
        ":proxies",
        ":types",
        ":utils",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "builtins",
    srcs = ["builtins.py"],
    deps = [
        ":utils",
        "@abseil-py//absl/logging",
        "//clover:types",
        "//deps/mlir:ir",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "domain",
    srcs = ["domain.py"],
    visibility = ["//clover:friends"],
    deps = [
        ":proxies",
        ":types",
        ":utils",
        "@abseil-py//absl/logging",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:ir",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "domain_test",
    srcs = ["domain_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":domain",
        ":types",
        ":utils",
        ":z3_emitter_lib",
        ":z3_emitter_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "proxies",
    srcs = ["proxies.py"],
    deps = [
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "types",
    srcs = ["types.py"],
    visibility = ["//clover:friends"],
    deps = [
        "//clover:types",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "utils",
    srcs = ["utils.py"],
    visibility = ["//clover:friends"],
    deps = [
        ":proxies",
        ":types",
        "//clover:clover_attrs_py",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:ir",
        "@pypi//z3_solver",
    ],
)

py_binary(
    name = "z3_emitter",
    srcs = ["z3_emitter.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    visibility = ["//clover:users"],
    deps = [
        ":bounds",
        ":z3_emitter_lib",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "//clover:clover_dialect_py",
        "//clover:utils",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "z3_emitter_lib",
    srcs = ["z3_emitter_lib.py"],
    visibility = ["//clover:users"],
    deps = [
        ":assertions",
        ":bounds",
        ":builtins",
        ":domain",
        ":proxies",
        ":types",
        ":utils",
        "@abseil-py//absl/logging",
        "//clover:clover_attrs_py",
        "//clover:emitter_common",
        "//clover:symbols",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "utils_test",
    srcs = ["utils_test.py"],
    deps = [
        ":types",
        ":utils",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "z3_emitter_broadcast_test",
    srcs = ["z3_emitter_broadcast_test.py"],
    data = [
        "//clover/lib:stdlib",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":domain",
        ":utils",
        ":z3_emitter_lib",
        ":z3_emitter_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover/cloverc:cloverc_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "z3_emitter_e2e_test",
    srcs = ["z3_emitter_e2e_test.py"],
    data = [
        "//clover/lib:stdlib",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":builtins",
        ":domain",
        ":types",
        ":utils",
        ":z3_emitter_lib",
        ":z3_emitter_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover:utils",
        "//clover/cloverc:cloverc_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "z3_emitter_input_bounds_test",
    srcs = ["z3_emitter_input_bounds_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":bounds",
        ":domain",
        ":z3_emitter_lib",
        ":z3_emitter_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:utils",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "z3_emitter_loops_test",
    srcs = ["z3_emitter_loops_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":bounds",
        ":z3_emitter_lib",
        ":z3_emitter_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "z3_emitter_seq_bounds_test",
    srcs = ["z3_emitter_seq_bounds_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":utils",
        ":z3_emitter_lib",
        ":z3_emitter_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "z3_emitter_test",
    srcs = ["z3_emitter_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":builtins",
        ":domain",
        ":utils",
        ":z3_emitter_lib",
        ":z3_emitter_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_ops_py",
        "//clover:types",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_library(
    name = "z3_emitter_test_lib",
    testonly = True,
    srcs = ["z3_emitter_test_lib.py"],
    visibility = ["//clover:friends"],
    deps = [
        ":types",
        ":utils",
        ":z3_emitter_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//clover:types",
        "//clover:utils",
        "//deps/mlir:ir",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "z3_emitter_types_test",
    srcs = ["z3_emitter_types_test.py"],
    data = [
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":builtins",
        ":domain",
        ":utils",
        ":z3_emitter_lib",
        ":z3_emitter_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_attrs_py",
        "//clover:types",
        "//clover:utils",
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
    visibility = ["//clover:__subpackages__"],
)
