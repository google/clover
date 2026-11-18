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

"""Stages `@llvm-project//mlir/python` filegroups into `py_library` packages.

Derived from Google's internal `third_party/py/mlir/symlink_files.bzl`,
specialized to staging `@llvm-project//mlir/python` sources.
"""

load("@rules_python//python:py_library.bzl", "py_library")

def _stage_py_srcs_impl(ctx):
    subdir = ctx.attr.subdir
    staged = []
    for src in ctx.files.srcs:
        rel_path = subdir + "/" + src.basename if subdir else src.basename
        out = ctx.actions.declare_file(rel_path)
        ctx.actions.symlink(output = out, target_file = src)
        staged.append(out)
    staged_files = depset(staged)
    return [DefaultInfo(
        files = staged_files,
        runfiles = ctx.runfiles(transitive_files = staged_files),
    )]

_stage_py_srcs = rule(
    implementation = _stage_py_srcs_impl,
    attrs = {
        "srcs": attr.label_list(
            allow_files = True,
            doc = "Upstream MLIR Python filegroup labels to stage.",
            mandatory = True,
        ),
        "subdir": attr.string(
            default = "",
            doc = "Optional package-relative subdirectory (e.g. `dialects`).",
        ),
    },
)

def mlir_py_library(
        name,
        srcs,
        deps = None,
        imports = None,
        subdir = "",
        tags = None,
        testonly = None,
        visibility = None):
    """Mirrors upstream `@llvm-project//mlir/python` filegroups as `py_library`.

    Args:
      name: Name of the `py_library` target.
      srcs: Filegroup labels from `@llvm-project//mlir/python:*`.
      deps: Optional `py_library` dependencies.
      imports: Optional Python import root paths forwarded to `py_library`.
      subdir: Optional subdirectory under `deps/mlir` to stage `srcs`.
      tags: Optional Bazel target tags forwarded to staged and library targets.
      testonly: Optional test-only flag forwarded to staged and library targets.
      visibility: Optional Bazel visibility for the `py_library` target.
    """
    staged_name = name + "_staged_srcs"
    _stage_py_srcs(
        name = staged_name,
        testonly = testonly,
        srcs = srcs,
        subdir = subdir,
        tags = tags,
        visibility = ["//visibility:private"],
    )
    py_library(
        name = name,
        testonly = testonly,
        srcs = [":" + staged_name],
        deps = deps,
        imports = imports,
        tags = tags,
        visibility = visibility,
    )
