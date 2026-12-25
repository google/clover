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
load("@rules_python//python:pip.bzl", "compile_pip_requirements")

exports_files([
    "AUTHORS",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "README.md",
    "requirements.in",
    "requirements_lock.txt",
    "SECURITY.md",
])

# Generates //:requirements.update and //:requirements.test (tagged requires-network by rules_python).
compile_pip_requirements(
    name = "requirements",
    src = "requirements.in",
    requirements_txt = "requirements_lock.txt",
)

build_test(
    name = "root_files_test",
    targets = [
        ":AUTHORS",
        ":CODE_OF_CONDUCT.md",
        ":CONTRIBUTING.md",
        ":LICENSE",
        ":README.md",
        ":requirements.in",
        ":requirements_lock.txt",
        ":SECURITY.md",
    ],
)
