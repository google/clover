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
load(
    "//clover:build_defs.bzl",
    "clover_library",
    "clover_verifier_library",
)

package(
    default_visibility = [
        "//clover:__subpackages__",
    ],
)

exports_files(
    [
        "FINDINGS_TFL.md",
        "tfl_helpers.clover",
        "tfl_ops.clover",
        "tfl_ops_schema.json",
    ],
    visibility = ["//clover:friends"],
)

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
        ":gen_cpp_lib",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "//clover:clover_dialect_py",
        "//clover:types",
        "//clover:utils",
        "//clover/testing:mlir_bridge",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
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
        ":tfl_fuzz_config.json",
        ":tfl_verifiers.clover.mlir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = ["//clover/sampler:fuzz_cli"],
)

py_binary(
    name = "gen_cpp",
    srcs = ["gen_cpp.py"],
    main = "gen_cpp.py",
    deps = [
        ":gen_cpp_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
)

py_library(
    name = "gen_cpp_lib",
    srcs = ["gen_cpp.py"],
    data = [
        ":tfl_verifiers.cc",
        ":tfl_verifiers.clover.mlir",
        ":tfl_verifiers.h",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        ":fuzz_lib",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "//clover:utils",
        "//clover/sampler:fuzz_cli",
    ],
)

py_test(
    name = "tfl_batch_matmul_test",
    srcs = ["tfl_batch_matmul_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_concatenation_test",
    srcs = ["tfl_concatenation_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:utils",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_fully_connected_test",
    srcs = ["tfl_fully_connected_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_gather_test",
    srcs = ["tfl_gather_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:utils",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

clover_library(
    name = "tfl_helpers",
    srcs = ["tfl_helpers.clover"],
    visibility = ["//clover:friends"],
)

py_test(
    name = "tfl_one_hot_test",
    srcs = ["tfl_one_hot_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover:utils",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_ops_test",
    srcs = ["tfl_ops_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover/cpp_emitter:cpp_emitter_lib",
        "//clover/cpp_emitter:namespaces",
        "//deps/mlir:ir",
    ],
)

py_library(
    name = "tfl_ops_test_lib",
    testonly = True,
    srcs = ["tfl_ops_test_lib.py"],
    data = [
        ":tfl_helpers.clover",
        ":tfl_ops.clover",
        ":tfl_ops_schema.json",
        ":tfl_verifiers.clover.mlir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ],
    deps = [
        "@abseil-py//absl/testing:absltest",
        "//clover:clover_dialect_py",
        "//clover:types",
        "//clover:utils",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:types",
        "//clover/z3_emitter:utils",
        "//clover/z3_emitter:z3_emitter_lib",
        "//clover/z3_emitter:z3_emitter_test_lib",
        "//deps/mlir:func_dialect",
        "//deps/mlir:ir",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_pack_test",
    srcs = ["tfl_pack_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_pad_test",
    srcs = ["tfl_pad_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_pad_v2_test",
    srcs = ["tfl_pad_v2_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_prelu_test",
    srcs = ["tfl_prelu_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover:utils",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_reshape_test",
    srcs = ["tfl_reshape_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_scatter_nd_test",
    srcs = ["tfl_scatter_nd_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_slice_test",
    srcs = ["tfl_slice_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_split_test",
    srcs = ["tfl_split_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover:utils",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_split_v_test",
    srcs = ["tfl_split_v_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover:utils",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_strided_slice_test",
    srcs = ["tfl_strided_slice_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover/z3_emitter:domain",
        "@pypi//z3_solver",
    ],
)

py_test(
    name = "tfl_transpose_test",
    srcs = ["tfl_transpose_test.py"],
    deps = [
        ":tfl_ops_test_lib",
        "@abseil-py//absl/testing:absltest",
        "//clover:types",
        "//clover/z3_emitter:domain",
        "//clover/z3_emitter:utils",
        "@pypi//z3_solver",
    ],
)

clover_verifier_library(
    name = "tfl_verifiers",
    build_cc = False,
    clover_src = "tfl_ops.clover",
    json_schema = ":tfl_ops_schema.json",
    op_header = "tensorflow/compiler/mlir/lite/ir/tfl_ops.h",
    wrap_ssa_values = True,
    deps = [
        ":tfl_helpers",
    ],
)
