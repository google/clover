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

load("//clover:lit.bzl", "glob_lit_tests")

package(
    default_visibility = ["//clover:__subpackages__"],
)

exports_files(
    ["for_loop.mlir"],
    visibility = ["//clover:__subpackages__"],
)

glob_lit_tests(
    name = "all_tests",
    data = [":test_utilities"],
    driver = ":run_lit.sh",
    test_file_exts = ["mlir"],
)

filegroup(
    name = "test_utilities",
    testonly = True,
    data = [
        "@llvm-project//llvm:FileCheck",
        "@llvm-project//llvm:not",
        "//clover/cpp_emitter",
    ],
    visibility = ["//visibility:private"],
)

filegroup(
    name = "all_files",
    srcs = ["BUILD"] + glob(
        ["**/*"],
        exclude = ["BUILD"],
    ),
    visibility = ["//clover:__subpackages__"],
)
