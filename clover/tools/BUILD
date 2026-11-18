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
load("@rules_shell//shell:sh_test.bzl", "sh_test")
load(":snapshot_helpers_test.bzl", "snapshot_helpers_test_suite")

package(
    default_visibility = ["//clover:__subpackages__"],
)

exports_files(
    [
        "snapshot_helpers.bzl",
        "snapshot_test.sh",
        "update_snapshot.sh",
    ],
    visibility = ["//clover:users"],
)

# `tools/` is the home for small, shared Clover dev and build tools.

# Dumps TableGen records as JSON for `gentbl_json_library` in
# //clover:build_defs.bzl, so it must be visible to every
# package that calls that macro.
cc_binary(
    name = "clover-tblgen",
    srcs = ["clover_tblgen.cc"],
    visibility = ["//clover:users"],
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TableGen",
    ],
)

snapshot_helpers_test_suite(
    name = "snapshot_helpers_test",
)

sh_test(
    name = "snapshot_tools_test",
    srcs = ["snapshot_tools_test.sh"],
    data = [
        "snapshot_test.sh",
        "update_snapshot.sh",
        "//clover/tools/testdata:fixtures",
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
