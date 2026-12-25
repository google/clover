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

"""Tests for Clover differential and Z3 harness macros in build_defs.bzl."""

load("@bazel_skylib//lib:paths.bzl", "paths")
load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts", "unittest")
load(
    ":build_defs.bzl",
    "clover_differential_test",
    "clover_mutable_differential_binary",
    "clover_mutation_runner",
    "clover_z3_test",
    "resolve_verifier_targets",
)

_E2E_OP_HEADER_LABEL = Label("//clover/test:e2e_mlir_ops.h")
_E2E_OP_HEADER = paths.join(
    _E2E_OP_HEADER_LABEL.package,
    _E2E_OP_HEADER_LABEL.name,
)
_EXPECT_TYPE_CHECKING = False
_EXPECTED_HARNESS_HEADER_LABEL = Label(
    "//clover/testing/differential:diff_harness.h",
)
_EXPECTED_HARNESS_HEADER = paths.join(
    _EXPECTED_HARNESS_HEADER_LABEL.package,
    _EXPECTED_HARNESS_HEADER_LABEL.name,
)
_TYPE_CHECKING_OVERRIDE_KWARGS = {}

def _diff_test_ci_defaults_analysis_test(ctx):
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    asserts.equals(env, 1, len(actions))
    cmd = " ".join(actions[0].argv)
    asserts.true(env, "--samples_per_op=4" in cmd, cmd)
    asserts.true(env, "--probe_budget=12" in cmd, cmd)
    asserts.true(
        env,
        "--harness_header=" + _EXPECTED_HARNESS_HEADER in cmd,
        cmd,
    )
    return analysistest.end(env)

diff_test_ci_defaults_analysis_test = analysistest.make(
    _diff_test_ci_defaults_analysis_test,
)

def _diff_test_custom_budget_analysis_test(ctx):
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    asserts.equals(env, 1, len(actions))
    cmd = " ".join(actions[0].argv)
    asserts.true(env, "--samples_per_op=7" in cmd, cmd)
    asserts.true(env, "--probe_budget=9" in cmd, cmd)
    asserts.true(
        env,
        "--runtime_constraints_header=" + _E2E_OP_HEADER in cmd,
        cmd,
    )
    return analysistest.end(env)

diff_test_custom_budget_analysis_test = analysistest.make(
    _diff_test_custom_budget_analysis_test,
)

def _macro_timeout_defaults_test(ctx):
    env = unittest.begin(ctx)
    asserts.equals(env, "large", ctx.attr.diff_default_size)
    asserts.equals(env, "short", ctx.attr.diff_default_timeout)
    asserts.equals(env, "large", ctx.attr.diff_override_size)
    asserts.equals(env, "long", ctx.attr.diff_override_timeout)
    asserts.equals(env, "large", ctx.attr.z3_default_size)
    asserts.equals(env, "moderate", ctx.attr.z3_default_timeout)
    asserts.equals(env, _EXPECT_TYPE_CHECKING, ctx.attr.z3_default_type_checking)
    asserts.equals(env, "large", ctx.attr.z3_override_size)
    asserts.equals(env, "long", ctx.attr.z3_override_timeout)
    asserts.false(env, ctx.attr.z3_override_type_checking)
    return unittest.end(env)

macro_timeout_defaults_test = unittest.make(
    _macro_timeout_defaults_test,
    attrs = {
        "diff_default_size": attr.string(),
        "diff_default_timeout": attr.string(),
        "diff_override_size": attr.string(),
        "diff_override_timeout": attr.string(),
        "z3_default_size": attr.string(),
        "z3_default_timeout": attr.string(),
        "z3_default_type_checking": attr.bool(),
        "z3_override_size": attr.string(),
        "z3_override_timeout": attr.string(),
        "z3_override_type_checking": attr.bool(),
    },
)

def _mutable_diff_binary_codegen_analysis_test(ctx):
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    asserts.equals(env, 1, len(actions))
    cmd = " ".join(actions[0].argv)
    asserts.true(env, "--output_dispatch_inc=" in cmd, cmd)
    asserts.true(env, "--output_main_cc=" in cmd, cmd)
    asserts.true(
        env,
        "--harness_header=" + _EXPECTED_HARNESS_HEADER in cmd,
        cmd,
    )
    asserts.false(env, "--output_corpus" in cmd, cmd)
    return analysistest.end(env)

mutable_diff_binary_codegen_analysis_test = analysistest.make(
    _mutable_diff_binary_codegen_analysis_test,
)

def _mutation_runner_macro_test(ctx):
    env = unittest.begin(ctx)
    asserts.true(env, ctx.attr.runner_testonly, "testonly should default to True")
    asserts.equals(
        env,
        _EXPECT_TYPE_CHECKING,
        ctx.attr.runner_type_checking,
        "type_checking should match expected platform default",
    )
    asserts.equals(env, "cc_binary", ctx.attr.mutable_bin_kind)
    asserts.true(env, ctx.attr.mutable_bin_testonly, "mutable binary must be testonly")
    asserts.false(
        env,
        ctx.attr.mutable_has_corpus_gen,
        "mutable differential binary must not generate duplicate corpus shards",
    )
    local_bin = ":" + ctx.attr.mutable_bin_name
    args = ctx.attr.runner_args
    for expected in [
        "--ir_to_cpp=$(rootpath //clover/test:e2e_mlir_ops_verifiers.clover.mlir)=$(rootpath //clover/test:e2e_mlir_ops_verifiers_mutable.cc)",
        "--corpus_files=$(rootpath //clover/test:e2e_ops_diff_test_corpus.jsonl)",
        "--diff_config=$(rootpath //clover/test:e2e_diff_config.json)",
        "--seed_corpus=$(rootpath //clover/test:e2e_ops_diff_test_corpus.jsonl)",
        "--op_generic_binary=rel.Op=$(rootpath " + local_bin + ")",
        "--op_generic_binary=test.*=$(rootpath //clover/test:e2e_ops_mutable_diff_test)",
        "--op_handwritten_binary=test.*=$(rootpath //clover/test:e2e_ops_mutable_cc_test)",
        "--op_handwritten_binary=test.BroadcastOp=$(rootpath //clover/test:e2e_broadcast_mutable_cc_test)",
        "--mode=cpp",
    ]:
        asserts.true(env, expected in args, "Missing arg %r in %r" % (expected, args))

    data = ctx.attr.runner_data
    for expected_dep in [
        local_bin,
        "//clover/test:e2e_broadcast_mutable_cc_test",
        "//clover/test:e2e_diff_config.json",
        "//clover/test:e2e_mlir_ops_verifiers.clover.mlir",
        "//clover/test:e2e_mlir_ops_verifiers_mutable.cc",
        "//clover/test:e2e_ops_diff_test_corpus.jsonl",
        "//clover/test:e2e_ops_mutable_cc_test",
        "//clover/test:e2e_ops_mutable_diff_test",
        "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
    ]:
        asserts.true(env, expected_dep in data, "Missing data dep %r in %r" % (expected_dep, data))
    return unittest.end(env)

mutation_runner_macro_test = unittest.make(
    _mutation_runner_macro_test,
    attrs = {
        "mutable_bin_kind": attr.string(),
        "mutable_bin_name": attr.string(),
        "mutable_bin_testonly": attr.bool(),
        "mutable_has_corpus_gen": attr.bool(),
        "runner_args": attr.string_list(),
        "runner_data": attr.string_list(),
        "runner_testonly": attr.bool(),
        "runner_type_checking": attr.bool(),
    },
)

def _resolve_verifier_targets_test(ctx):
    env = unittest.begin(ctx)
    asserts.equals(env, ctx.attr.expected, ctx.attr.actual)
    return unittest.end(env)

resolve_verifier_targets_test = unittest.make(
    _resolve_verifier_targets_test,
    attrs = {
        "actual": attr.string_list(),
        "expected": attr.string_list(),
    },
)

def build_defs_test_suite(name = "build_defs_test"):
    """Creates the test suite for Clover differential and Z3 harness macros."""
    custom_diff_name = name + "_custom_diff_test"
    clover_differential_test(
        name = custom_diff_name,
        testonly = True,
        corpus_shards = 1,
        dialect_class = "::mlir::test::TestDialect",
        dialect_deps = ["//clover/test:e2e_mlir_ops"],
        diff_config = "//clover/test:e2e_diff_config.json",
        findings_doc = "//clover/test:FINDINGS_TEST.md",
        op_header = _E2E_OP_HEADER,
        probe_budget = 9,
        runtime_constraints_header = _E2E_OP_HEADER,
        samples_per_op = 7,
        tags = ["manual"],
        verifier_lib = "//clover/test:e2e_mlir_ops_verifiers",
    )

    override_diff_name = name + "_override_timeout_diff_test"
    clover_differential_test(
        name = override_diff_name,
        testonly = True,
        timeout = "long",
        corpus_shards = 1,
        dialect_class = "::mlir::test::TestDialect",
        dialect_deps = ["//clover/test:e2e_mlir_ops"],
        diff_config = "//clover/test:e2e_diff_config.json",
        findings_doc = "//clover/test:FINDINGS_TEST.md",
        op_header = _E2E_OP_HEADER,
        tags = ["manual"],
        verifier_lib = "//clover/test:e2e_mlir_ops_verifiers",
    )

    default_z3_name = name + "_default_z3_test"
    clover_z3_test(
        name = default_z3_name,
        testonly = True,
        diff_config = "//clover/test:e2e_diff_config.json",
        findings_doc = "//clover/test:FINDINGS_TEST.md",
        tags = ["manual"],
        verifier_lib = "//clover/test:e2e_mlir_ops_verifiers",
    )

    override_z3_name = name + "_override_timeout_z3_test"
    clover_z3_test(
        name = override_z3_name,
        testonly = True,
        timeout = "long",
        diff_config = "//clover/test:e2e_diff_config.json",
        findings_doc = "//clover/test:FINDINGS_TEST.md",
        tags = ["manual"],
        verifier_lib = "//clover/test:e2e_mlir_ops_verifiers",
        **_TYPE_CHECKING_OVERRIDE_KWARGS
    )

    mutable_diff_name = name + "_sample_mutable_diff_bin"
    clover_mutable_differential_binary(
        name = mutable_diff_name,
        dialect_class = "::mlir::test::TestDialect",
        dialect_deps = ["//clover/test:e2e_mlir_ops"],
        op_header = _E2E_OP_HEADER,
        tags = ["manual"],
        verifier_lib = "//clover/test:e2e_mlir_ops_verifiers_mutable",
    )

    runner_name = name + "_sample_mutation_runner"
    clover_mutation_runner(
        name = runner_name,
        corpus_files = [
            "//clover/test:e2e_ops_diff_test_corpus.jsonl",
        ],
        data = [
            "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
        ],
        deps = [
            "@abseil-py//absl:app",
        ],
        diff_configs = [
            "//clover/test:e2e_diff_config.json",
        ],
        extra_args = ["--mode=cpp"],
        ir_to_cpp = {
            "//clover/test:e2e_mlir_ops_verifiers.clover.mlir": (
                "//clover/test:e2e_mlir_ops_verifiers_mutable.cc"
            ),
        },
        op_generic_binaries = {
            "rel.Op": ":" + mutable_diff_name,
            "test.*": "//clover/test:e2e_ops_mutable_diff_test",
        },
        op_handwritten_binaries = {
            "test.*": "//clover/test:e2e_ops_mutable_cc_test",
            "test.BroadcastOp": [
                "//clover/test:e2e_broadcast_mutable_cc_test",
            ],
        },
        seed_corpora = [
            "//clover/test:e2e_ops_diff_test_corpus.jsonl",
        ],
        tags = ["manual"],
    )

    custom_diff_rule = native.existing_rule(custom_diff_name) or {}
    override_diff_rule = native.existing_rule(override_diff_name) or {}
    default_z3_rule = native.existing_rule(default_z3_name) or {}
    override_z3_rule = native.existing_rule(override_z3_name) or {}
    mutable_diff_rule = native.existing_rule(mutable_diff_name) or {}
    runner_rule = native.existing_rule(runner_name) or {}

    timeout_test_name = name + "_macro_timeout_defaults_test"
    macro_timeout_defaults_test(
        name = timeout_test_name,
        diff_default_size = custom_diff_rule.get("size") or "",
        diff_default_timeout = custom_diff_rule.get("timeout") or "",
        diff_override_size = override_diff_rule.get("size") or "",
        diff_override_timeout = override_diff_rule.get("timeout") or "",
        z3_default_size = default_z3_rule.get("size") or "",
        z3_default_timeout = default_z3_rule.get("timeout") or "",
        z3_default_type_checking = bool(default_z3_rule.get("type_checking")),
        z3_override_size = override_z3_rule.get("size") or "",
        z3_override_timeout = override_z3_rule.get("timeout") or "",
        z3_override_type_checking = bool(override_z3_rule.get("type_checking")),
    )

    runner_test_name = name + "_mutation_runner_macro_test"
    mutation_runner_macro_test(
        name = runner_test_name,
        mutable_bin_kind = mutable_diff_rule.get("kind") or "",
        mutable_bin_name = mutable_diff_name,
        mutable_bin_testonly = bool(mutable_diff_rule.get("testonly")),
        mutable_has_corpus_gen = native.existing_rule(mutable_diff_name + "_corpus_gen") != None,
        runner_args = runner_rule.get("args") or [],
        runner_data = runner_rule.get("data") or [],
        runner_testonly = bool(runner_rule.get("testonly")),
        runner_type_checking = bool(runner_rule.get("type_checking")),
    )

    ci_defaults_test_name = name + "_diff_ci_defaults_test"
    diff_test_ci_defaults_analysis_test(
        name = ci_defaults_test_name,
        target_under_test = ":" + override_diff_name + "_corpus_gen_shard_0",
    )

    custom_budget_test_name = name + "_diff_custom_budget_test"
    diff_test_custom_budget_analysis_test(
        name = custom_budget_test_name,
        target_under_test = ":" + custom_diff_name + "_corpus_gen_shard_0",
    )

    mutable_codegen_test_name = name + "_mutable_diff_codegen_test"
    mutable_diff_binary_codegen_analysis_test(
        name = mutable_codegen_test_name,
        target_under_test = ":" + mutable_diff_name + "_codegen",
    )

    pkg = native.package_name()
    resolved_cases = [
        ("bare_name", "foo", [":foo.clover.mlir", paths.join(pkg, "foo.h"), ":foo"]),
        ("colon_name", ":foo", [":foo.clover.mlir", paths.join(pkg, "foo.h"), ":foo"]),
        ("same_pkg_abs", "//" + pkg + ":foo", [":foo.clover.mlir", paths.join(pkg, "foo.h"), ":foo"]),
        ("explicit_pkg", "//pkg/sub:verifiers", ["//pkg/sub:verifiers.clover.mlir", "pkg/sub/verifiers.h", "//pkg/sub:verifiers"]),
        ("shorthand_pkg", "//pkg/sub", ["//pkg/sub:sub.clover.mlir", "pkg/sub/sub.h", "//pkg/sub:sub"]),
        (
            "canonical_ext_repo",
            "@@ext_repo+//pkg/sub:verifiers",
            [
                "@@ext_repo+//pkg/sub:verifiers.clover.mlir",
                "external/ext_repo+/pkg/sub/verifiers.h",
                "@@ext_repo+//pkg/sub:verifiers",
            ],
        ),
    ]
    resolve_test_names = []
    for suffix, label_arg, expected in resolved_cases:
        t_name = "%s_resolve_verifier_targets_%s_test" % (name, suffix)
        resolve_test_names.append(":" + t_name)
        resolve_verifier_targets_test(
            name = t_name,
            actual = list(resolve_verifier_targets(label_arg)),
            expected = expected,
        )

    native.test_suite(
        name = name,
        tests = [
            ":" + ci_defaults_test_name,
            ":" + custom_budget_test_name,
            ":" + mutable_codegen_test_name,
            ":" + runner_test_name,
            ":" + timeout_test_name,
        ] + resolve_test_names,
    )
