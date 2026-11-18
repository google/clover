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

"""LLVM lit configuration for Clover open-source Bazel tests."""

# pylint: disable=undefined-variable

import os

import lit.formats
import lit.llvm
from python.runfiles import runfiles

lit.llvm.initialize(lit_config, config)

config.name = "CLOVER"
config.test_format = lit.formats.ShTest()
config.suffixes = [".clover", ".mlir"]

clover_dir = os.path.dirname(os.path.abspath(__file__))
config.test_source_root = clover_dir
config.test_exec_root = os.environ.get("TEST_TMPDIR", clover_dir)
config.environment["FILECHECK_OPTS"] = "-enable-var-scope"

lit.llvm.llvm_config.with_system_environment([
    "JAVA_RUNFILES",
    "PYTHON_RUNFILES",
    "RUNFILES_DIR",
    "RUNFILES_MANIFEST_FILE",
    "TEST_SRCDIR",
    "TEST_TMPDIR",
    "TEST_UNDECLARED_OUTPUTS_DIR",
    "TEST_WORKSPACE",
    "USER",
])

tool_dirs = []
r = runfiles.Create()
if r is not None:
  filecheck = r.Rlocation("llvm-project/llvm/FileCheck")
  if filecheck:
    tool_dirs.append(os.path.dirname(filecheck))

tool_dirs.append(clover_dir)
for sub in ("clover_opt", "cpp_emitter", "cloverc"):
  sub_dir = os.path.join(clover_dir, sub)
  if os.path.isdir(sub_dir):
    tool_dirs.append(sub_dir)

existing_path = config.environment.get("PATH", "")
config.environment["PATH"] = os.pathsep.join(
    tool_dirs + ([existing_path] if existing_path else [])
)

config.substitutions.append((
    "%cpp_emitter_test",
    "cpp_emitter --headers=clover/test/test_ops.h"
    + " --default_namespace=mlir::test",
))
