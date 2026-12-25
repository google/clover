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

"""Unit tests for snapshot_helpers.bzl."""

load("@bazel_skylib//lib:unittest.bzl", "asserts", "unittest")
load(
    ":snapshot_helpers.bzl",
    "snapshot_banner_note",
    "snapshot_header_guard",
    "snapshot_workspace_path",
)

def _snapshot_header_guard_test(ctx):
    env = unittest.begin(ctx)

    # Standard path in subpackage.
    asserts.equals(
        env,
        "CLOVER_DIALECTS_TFL_TFL_OPS_VERIFIERS_H_",
        snapshot_header_guard("//clover/dialects/tfl:tfl_ops_verifiers.h"),
    )

    # Simple package and target.
    asserts.equals(
        env,
        "FOO_BAR_BAZ_H_",
        snapshot_header_guard("//foo/bar:baz.h"),
    )

    # Special characters (hyphens, dots) are converted to underscores.
    asserts.equals(
        env,
        "FOO_BAR_BAZ_QUX_H_",
        snapshot_header_guard("//foo-bar:baz.qux.h"),
    )

    # Root package.
    asserts.equals(
        env,
        "TOP_H_",
        snapshot_header_guard("//:top.h"),
    )

    # Leading underscores are stripped to avoid reserved C++ identifiers.
    asserts.equals(
        env,
        "PRIV_H_",
        snapshot_header_guard("//:_priv.h"),
    )
    asserts.equals(
        env,
        "PKG__FOO_H_",
        snapshot_header_guard("//_pkg:_foo.h"),
    )

    return unittest.end(env)

def _snapshot_workspace_path_test(ctx):
    env = unittest.begin(ctx)

    asserts.equals(
        env,
        "clover/dialects/tfl/tfl_ops_verifiers.h",
        snapshot_workspace_path("//clover/dialects/tfl:tfl_ops_verifiers.h"),
    )
    asserts.equals(
        env,
        "foo/bar/baz.h",
        snapshot_workspace_path("//foo/bar:baz.h"),
    )
    asserts.equals(
        env,
        "top.h",
        snapshot_workspace_path("//:top.h"),
    )

    return unittest.end(env)

def _snapshot_banner_note_test(ctx):
    env = unittest.begin(ctx)

    # Short targets fit on single lines.
    short_note = snapshot_banner_note(
        clover_src = "//a:b.clover",
        update_target = "//a:update",
        test_target = "//a:test",
    )
    expected_short = (
        "Source: //a:b.clover\n" +
        "Regenerate: bazel run //a:update\n" +
        "Drift check: //a:test"
    )
    asserts.equals(env, expected_short, short_note)

    # Medium targets wrap command to an indented line.
    medium_note = snapshot_banner_note(
        clover_src = "//some/medium/pkg:foo.clover",
        update_target = "//some/medium/length/package/path/to/module:update_snapshot",
        test_target = "//some/medium/length/package/path/to/module:snapshot_test",
    )
    expected_medium = (
        "Source: //some/medium/pkg:foo.clover\n" +
        "Regenerate:\n" +
        "  bazel run //some/medium/length/package/path/to/module:update_snapshot\n" +
        "Drift check: //some/medium/length/package/path/to/module:snapshot_test"
    )
    asserts.equals(env, expected_medium, medium_note)

    # Long targets split command and target label across lines.
    long_note = snapshot_banner_note(
        clover_src = "//some/very/long/nested/package/directory/path/to/dialect:ops.clover",
        update_target = "//some/very/long/nested/package/directory/path/to/dialect:ops_verifiers_update_snapshot",
        test_target = "//some/very/long/nested/package/directory/path/to/dialect:ops_verifiers_snapshot_test",
    )
    expected_long = (
        "Source: //some/very/long/nested/package/directory/path/to/dialect:ops.clover\n" +
        "Regenerate:\n" +
        "  bazel run \\\n" +
        "    //some/very/long/nested/package/directory/path/to/dialect:ops_verifiers_update_snapshot\n" +
        "Drift check:\n" +
        "  //some/very/long/nested/package/directory/path/to/dialect:ops_verifiers_snapshot_test"
    )
    asserts.equals(env, expected_long, long_note)

    return unittest.end(env)

snapshot_header_guard_test = unittest.make(_snapshot_header_guard_test)
snapshot_workspace_path_test = unittest.make(_snapshot_workspace_path_test)
snapshot_banner_note_test = unittest.make(_snapshot_banner_note_test)

def snapshot_helpers_test_suite(name = "snapshot_helpers_test"):
    """Creates the test suite for snapshot_helpers.bzl."""
    unittest.suite(
        name,
        snapshot_header_guard_test,
        snapshot_workspace_path_test,
        snapshot_banner_note_test,
    )
