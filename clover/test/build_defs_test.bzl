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

"""Tests for clover build definitions in build_defs.bzl."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts", "unittest")
load(
    "//clover:build_defs.bzl",
    "clover_library",
    "clover_verifier_library",
    "gentbl_json_library",
    "is_valid_clover_module_name",
)

def _is_valid_clover_module_name_test(ctx):
    env = unittest.begin(ctx)

    # Valid module names.
    asserts.true(env, is_valid_clover_module_name("helpers"))
    asserts.true(env, is_valid_clover_module_name("a.b_1"))
    asserts.true(env, is_valid_clover_module_name("_priv.mod"))

    # Invalid module names.
    asserts.false(env, is_valid_clover_module_name(""))
    asserts.false(env, is_valid_clover_module_name("my-helpers"))
    asserts.false(env, is_valid_clover_module_name("pkg.my-helpers"))
    asserts.false(env, is_valid_clover_module_name("123mod"))
    asserts.false(env, is_valid_clover_module_name("a..b"))
    asserts.false(env, is_valid_clover_module_name(".a"))
    asserts.false(env, is_valid_clover_module_name("a."))

    # Reserved C++ namespaces are rejected.
    asserts.false(env, is_valid_clover_module_name("detail"))
    asserts.false(env, is_valid_clover_module_name("llvm"))
    asserts.false(env, is_valid_clover_module_name("mlir"))
    asserts.false(env, is_valid_clover_module_name("std"))
    asserts.false(env, is_valid_clover_module_name("mlir.sub"))
    asserts.false(env, is_valid_clover_module_name("pkg.std"))

    return unittest.end(env)

is_valid_clover_module_name_test = unittest.make(_is_valid_clover_module_name_test)

def _invalid_clover_module_name_analysis_test(ctx):
    env = analysistest.begin(ctx)
    asserts.expect_failure(env, "Invalid Clover module name")
    return analysistest.end(env)

invalid_clover_module_name_analysis_test = analysistest.make(
    _invalid_clover_module_name_analysis_test,
    expect_failure = True,
)

def _gentbl_json_label_td_file_analysis_test(ctx):
    env = analysistest.begin(ctx)
    target = analysistest.target_under_test(env)
    outs = target[DefaultInfo].files.to_list()
    asserts.equals(env, 1, len(outs))
    asserts.equals(env, ctx.attr.expected_out, outs[0].basename)

    actions = analysistest.target_actions(env)
    asserts.equals(env, 1, len(actions))
    cmd_str = " ".join(actions[0].argv)
    expected_td_path = ctx.label.package + "/e2e_ops.td"
    asserts.true(
        env,
        expected_td_path in cmd_str,
        "Expected %r in genrule command %r" % (expected_td_path, cmd_str),
    )
    expected_pkg_include = "-I" + ctx.label.package
    asserts.true(
        env,
        expected_pkg_include in cmd_str,
        "Expected caller package include %r in genrule command %r" % (
            expected_pkg_include,
            cmd_str,
        ),
    )
    return analysistest.end(env)

gentbl_json_label_td_file_analysis_test = analysistest.make(
    _gentbl_json_label_td_file_analysis_test,
    attrs = {
        "expected_out": attr.string(mandatory = True),
    },
)

def _emit_assert_notes_analysis_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    emit_actions = [a for a in actions if a.mnemonic == "CloverEmitCpp"]
    asserts.equals(env, 1, len(emit_actions))
    has_flag = "--emit_assert_notes" in emit_actions[0].argv
    asserts.equals(
        env,
        ctx.attr.expect_flag,
        has_flag,
        "Unexpected --emit_assert_notes presence in %r" % (emit_actions[0].argv,),
    )
    return analysistest.end(env)

emit_assert_notes_analysis_test = analysistest.make(
    _emit_assert_notes_analysis_test_impl,
    attrs = {
        "expect_flag": attr.bool(mandatory = True),
    },
)

def _wrap_ssa_values_analysis_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    compile_actions = [a for a in actions if a.mnemonic == "CloverCompile"]
    asserts.equals(env, 1, len(compile_actions))
    has_flag = "--wrap_ssa_values" in compile_actions[0].argv
    asserts.equals(
        env,
        ctx.attr.expect_flag,
        has_flag,
        "Unexpected --wrap_ssa_values presence in %r" % (compile_actions[0].argv,),
    )
    return analysistest.end(env)

wrap_ssa_values_analysis_test = analysistest.make(
    _wrap_ssa_values_analysis_test_impl,
    attrs = {
        "expect_flag": attr.bool(mandatory = True),
    },
)

def build_defs_test_suite(name = "build_defs_test"):
    """Creates the test suite for clover build definitions.

    Args:
      name: Name of the generated `test_suite` target and prefix for its tests.
    """
    invalid_target_name = name + "_invalid_clover_library"
    clover_library(
        name = invalid_target_name,
        testonly = True,
        import_prefix = "bad-prefix",
        srcs = ["e2e_helpers.clover"],
        tags = ["manual"],
    )

    invalid_test_name = name + "_invalid_module_name_test"
    invalid_clover_module_name_analysis_test(
        name = invalid_test_name,
        target_under_test = ":" + invalid_target_name,
    )

    full_label_json_name = name + "_full_label_td_json"
    gentbl_json_library(
        name = full_label_json_name,
        testonly = True,
        deps = [":e2e_ops_td_files"],
        out_file = full_label_json_name + "_e2e_ops.td.json",
        tags = ["manual"],
        td_file = "//clover/test:e2e_ops.td",
    )

    full_label_test_name = name + "_full_label_td_file_test"
    gentbl_json_label_td_file_analysis_test(
        name = full_label_test_name,
        expected_out = full_label_json_name + "_e2e_ops.td.json",
        target_under_test = ":" + full_label_json_name,
    )

    rel_label_json_name = name + "_rel_label_td_json"
    gentbl_json_library(
        name = rel_label_json_name,
        testonly = True,
        deps = [":e2e_ops_td_files"],
        out_file = rel_label_json_name + "_e2e_ops.td.json",
        tags = ["manual"],
        td_file = ":e2e_ops.td",
    )

    rel_label_test_name = name + "_rel_label_td_file_test"
    gentbl_json_label_td_file_analysis_test(
        name = rel_label_test_name,
        expected_out = rel_label_json_name + "_e2e_ops.td.json",
        target_under_test = ":" + rel_label_json_name,
    )

    valid_test_name = name + "_is_valid_module_name_test"
    is_valid_clover_module_name_test(
        name = valid_test_name,
    )

    assert_notes_on_name = name + "_emit_assert_notes_on"
    clover_verifier_library(
        name = assert_notes_on_name,
        testonly = True,
        build_cc = False,
        clover_src = "e2e_ops.clover",
        emit_assert_notes = True,
        json_schema = ":e2e_ops.td.json",
        op_header = "clover/test/e2e_mlir_ops.h",
        tags = ["manual"],
        wrap_ssa_values = True,
        deps = [
            ":e2e_helpers",
            ":e2e_prefixed_helpers",
        ],
    )
    assert_notes_on_test_name = name + "_emit_assert_notes_on_test"
    emit_assert_notes_analysis_test(
        name = assert_notes_on_test_name,
        expect_flag = True,
        target_under_test = ":" + assert_notes_on_name + "_gen",
    )

    assert_notes_off_name = name + "_emit_assert_notes_off"
    clover_verifier_library(
        name = assert_notes_off_name,
        testonly = True,
        build_cc = False,
        clover_src = "e2e_ops.clover",
        json_schema = ":e2e_ops.td.json",
        op_header = "clover/test/e2e_mlir_ops.h",
        tags = ["manual"],
        wrap_ssa_values = True,
        deps = [
            ":e2e_helpers",
            ":e2e_prefixed_helpers",
        ],
    )
    assert_notes_off_test_name = name + "_emit_assert_notes_off_test"
    emit_assert_notes_analysis_test(
        name = assert_notes_off_test_name,
        expect_flag = False,
        target_under_test = ":" + assert_notes_off_name + "_gen",
    )

    wrap_ssa_values_on_test_name = name + "_wrap_ssa_values_on_test"
    wrap_ssa_values_analysis_test(
        name = wrap_ssa_values_on_test_name,
        expect_flag = True,
        target_under_test = ":" + assert_notes_on_name + "_gen",
    )

    wrap_ssa_values_off_name = name + "_wrap_ssa_values_off"
    clover_verifier_library(
        name = wrap_ssa_values_off_name,
        testonly = True,
        build_cc = False,
        clover_src = "e2e_ops.clover",
        json_schema = ":e2e_ops.td.json",
        op_header = "clover/test/e2e_mlir_ops.h",
        tags = ["manual"],
        deps = [
            ":e2e_helpers",
            ":e2e_prefixed_helpers",
        ],
    )
    wrap_ssa_values_off_test_name = name + "_wrap_ssa_values_off_test"
    wrap_ssa_values_analysis_test(
        name = wrap_ssa_values_off_test_name,
        expect_flag = False,
        target_under_test = ":" + wrap_ssa_values_off_name + "_gen",
    )

    native.test_suite(
        name = name,
        tests = [
            ":" + assert_notes_off_test_name,
            ":" + assert_notes_on_test_name,
            ":" + full_label_test_name,
            ":" + invalid_test_name,
            ":" + rel_label_test_name,
            ":" + valid_test_name,
            ":" + wrap_ssa_values_off_test_name,
            ":" + wrap_ssa_values_on_test_name,
        ],
    )
