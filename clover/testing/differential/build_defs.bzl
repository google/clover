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

"""Starlark macros for Clover differential and Z3 verifier tests."""

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_test.bzl", "py_test")
load("@bazel_skylib//lib:paths.bzl", "paths")

# Resolve macro-emitted labels relative to Clover's repository so callers in
# external Bzlmod modules do not resolve them in the caller's repository.
_ABSL_APP = Label("@abseil-py//absl:app")
_DIFF_CORPUS_GEN_MAIN = Label(
    "//clover/testing/differential:diff_corpus_gen_main",
)
_DIFF_HARNESS_HEADER_LABEL = Label(
    "//clover/testing/differential:diff_harness.h",
)
_DIFF_HARNESS_HEADER = paths.join(
    _DIFF_HARNESS_HEADER_LABEL.package,
    _DIFF_HARNESS_HEADER_LABEL.name,
)
_DIFF_HARNESS_LIB = Label(
    "//clover/testing/differential:diff_harness_lib",
)
_MLIR_REGISTER_EVERYTHING = Label(
    "//deps/mlir/_mlir_libs:_mlirRegisterEverything",
)
_MUTATION_RUNNER_LIB = Label(
    "//clover/testing/differential:mutation_runner_lib",
)
_MUTATION_RUNNER_MAIN = Label(
    "//clover/testing/differential:mutation_runner_main.py",
)
_Z3_HARNESS_MAIN_LIB = Label(
    "//clover/testing/differential:z3_harness_main_lib",
)
_Z3_HARNESS_TEST_MAIN = Label(
    "//clover/testing/differential:z3_harness_test_main.py",
)

def _append_unique_label(items, seen, label):
    """Appends `label` to `items` if its resolved `Label` is not in `seen`."""
    resolved = native.package_relative_label(label)
    if resolved not in seen:
        seen[resolved] = True
        items.append(label)

def resolve_verifier_targets(verifier_lib):
    """Returns `(mlir_target, verifier_hdr_path, verifier_dep)` for `verifier_lib`."""
    lbl = native.package_relative_label(verifier_lib)
    caller_repo = native.package_relative_label(":" + lbl.name).workspace_name
    if lbl.workspace_name == caller_repo and lbl.package == native.package_name():
        mlir_target = ":" + lbl.name + ".clover.mlir"
        verifier_dep = ":" + lbl.name
    else:
        repo_prefix = "" if lbl.workspace_name == caller_repo else "@@" + lbl.workspace_name
        pkg_prefix = repo_prefix + "//" + lbl.package
        mlir_target = pkg_prefix + ":" + lbl.name + ".clover.mlir"
        verifier_dep = pkg_prefix + ":" + lbl.name
    hdr_base = (
        paths.join(lbl.workspace_root, lbl.package) if lbl.workspace_root else lbl.package
    )
    verifier_hdr_path = paths.join(hdr_base, lbl.name + ".h")
    return mlir_target, verifier_hdr_path, verifier_dep

def clover_differential_test(
        name,
        verifier_lib,
        op_header,
        dialect_deps,
        dialect_class,
        ops = ["*"],
        probe_budget = 12,
        samples_per_op = 4,
        seed = 42,
        findings_doc = None,
        seed_corpus = [],
        diff_config = None,
        runtime_constraints_header = None,
        corpus_gen_workers = 2,
        corpus_shards = 8,
        **kwargs):
    """Builds and runs generic differential verifier test comparing Clover vs upstream.

    Args:
        name: Name for the generated cc_test rule.
        verifier_lib: Label of the clover_verifier_library target.
        op_header: Header path providing the dialect op definitions.
        dialect_deps: C++ dependencies providing dialect op implementations.
        dialect_class: Fully qualified C++ dialect class that the harness loads
            before parsing (e.g. "::mlir::test::TestDialect"). Required: the
            harness has no built-in table of dialects.
        ops: List of op names to test.
        probe_budget: Maximum number of boundary-probe valid records per op
            (reduced from `diff_corpus_gen_main`'s standalone default of 24 for
            faster CI builds).
        samples_per_op: Number of valid samples to generate per op (reduced from
            `diff_corpus_gen_main`'s standalone default of 12 for faster CI
            builds; `mutation_runner` keeps the full 12 + 24 settings).
        seed: Seed for deterministic sampling.
        findings_doc: Optional label to FINDINGS_<DIALECT>.md document.
        seed_corpus: Optional list of labels to hand-written JSONL seed corpus files.
        diff_config: Optional label of the dialect's `*_diff_config.json` with
            op-specific harness tuning (see `testing/differential/diff_config.py`).
        runtime_constraints_header: Optional header path specializing
            `clover::testing::RuntimeConstraintVerifier` for dialect runtime
            constraint checks.
        corpus_gen_workers: Worker processes per corpus shard genrule. Kept
            small: the shards already run in parallel, each worker holds a Z3
            context, and remote build actions may be OOM-killed above 12 GiB.
        corpus_shards: Number of corpus generation genrules. Shard `i`
            generates the records of the `i`-th round-robin share of the
            selected ops, sorted by name (shards beyond the op count are
            empty), and a final genrule concatenates the shards in index order
            into `<name>_corpus.jsonl`.
        **kwargs: Rule attributes forwarded to cc_test. `size` defaults to
            "large" and `timeout` to "short": the test itself runs in <0.1 s,
            but building its corpus takes tens of seconds, so the inner loop
            (`--test_size_filters=small,medium --build_tests_only`) skips it.
    """
    mlir_target, verifier_hdr_path, verifier_dep = resolve_verifier_targets(verifier_lib)

    corpus_file = name + "_corpus.jsonl"
    dispatch_inc = name + "_dispatch.inc"
    main_cc = name + "_main.cc"

    if corpus_shards < 1:
        fail("corpus_shards must be at least 1, got %d" % corpus_shards)

    genrule_srcs = [mlir_target]
    genrule_cmd = [
        "$(location %s)" % _DIFF_CORPUS_GEN_MAIN,
        "--clover_ir=$(location " + mlir_target + ")",
        "--ops=" + ",".join(ops),
        "--probe_budget=" + str(probe_budget),
        "--samples_per_op=" + str(samples_per_op),
        "--seed=" + str(seed),
        "--dialect_class=" + dialect_class,
        "--harness_header=" + _DIFF_HARNESS_HEADER,
        "--max_workers=" + str(corpus_gen_workers),
        "--num_shards=" + str(corpus_shards),
        "--op_header=" + op_header,
        "--verifier_header=" + verifier_hdr_path,
    ]
    if findings_doc != None:
        genrule_srcs.append(findings_doc)
        genrule_cmd.append("--findings_doc=$(location " + findings_doc + ")")

    for sc in seed_corpus:
        genrule_srcs.append(sc)
        genrule_cmd.append("--seed_corpus=$(location " + sc + ")")

    if diff_config != None:
        genrule_srcs.append(diff_config)
        genrule_cmd.append("--diff_config=$(location " + diff_config + ")")

    if runtime_constraints_header != None:
        genrule_cmd.append(
            "'--runtime_constraints_header=" +
            runtime_constraints_header.replace("'", "'\\''") +
            "'",
        )

    testonly = kwargs.get("testonly", True)
    tags = kwargs.get("tags", [])

    # Each shard writes its own corpus; shard 0 also writes the dispatch table
    # and test main, which cover every selected op.
    shard_files = []
    for shard_index in range(corpus_shards):
        shard_file = "%s_corpus_shard_%d.jsonl" % (name, shard_index)
        shard_files.append(shard_file)
        shard_outs = [shard_file]
        shard_cmd = genrule_cmd + [
            "--shard_index=" + str(shard_index),
            "--output_corpus=$(location " + shard_file + ")",
        ]
        if shard_index == 0:
            shard_outs += [dispatch_inc, main_cc]
            shard_cmd += [
                "--output_dispatch_inc=$(location " + dispatch_inc + ")",
                "--output_main_cc=$(location " + main_cc + ")",
            ]
        native.genrule(
            name = "%s_corpus_gen_shard_%d" % (name, shard_index),
            srcs = genrule_srcs,
            outs = shard_outs,
            cmd = " ".join(shard_cmd),
            tags = tags,
            testonly = testonly,
            tools = [_DIFF_CORPUS_GEN_MAIN],
        )

    native.genrule(
        name = name + "_corpus_gen",
        srcs = shard_files,
        outs = [corpus_file],
        cmd = "cat " + " ".join(["$(location " + f + ")" for f in shard_files]) + " > $@",
        tags = tags,
        testonly = testonly,
    )

    kwargs.setdefault("size", "large")
    kwargs.setdefault("timeout", "short")
    cc_test(
        name = name,
        srcs = [
            ":" + main_cc,
            ":" + dispatch_inc,
        ],
        args = ["--corpus_file=$(location :" + corpus_file + ")"],
        data = [":" + corpus_file],
        deps = [
            verifier_dep,
            _DIFF_HARNESS_LIB,
        ] + dialect_deps,
        **kwargs
    )

def clover_mutable_differential_binary(
        name,
        verifier_lib,
        op_header,
        dialect_deps,
        dialect_class,
        ops = ["*"],
        diff_config = None,
        findings_doc = None,
        runtime_constraints_header = None,
        **kwargs):
    """Builds a codegen-only mutable differential `cc_binary` for `mutation_runner`.

    Generates `<name>_dispatch.inc` and `<name>_main.cc` in a single codegen-only
    genrule without running Z3 corpus sampling (avoiding duplicate corpus shards),
    and links a `testonly = True` `cc_binary` staged directly in
    `clover_mutation_runner`'s `data`.

    Args:
        name: Name for the generated `cc_binary` rule.
        verifier_lib: Label of the `emit_mutation_hooks = True`
            `clover_verifier_library` target.
        op_header: Header path providing the dialect op definitions.
        dialect_deps: C++ dependencies providing dialect op implementations.
        dialect_class: Fully qualified C++ dialect class loaded before parsing.
        ops: List of op names to include in the dispatch table.
        diff_config: Optional label of the dialect's `*_diff_config.json`.
        findings_doc: Optional label to `FINDINGS_<DIALECT>.md` document.
        runtime_constraints_header: Optional header path specializing
            `clover::testing::RuntimeConstraintVerifier` for dialect runtime
            constraint checks.
        **kwargs: Rule attributes forwarded to `cc_binary`. `testonly` defaults
            to `True`.
    """
    mlir_target, verifier_hdr_path, verifier_dep = resolve_verifier_targets(verifier_lib)

    dispatch_inc = name + "_dispatch.inc"
    main_cc = name + "_main.cc"
    genrule_srcs = [mlir_target]
    genrule_cmd = [
        "$(location %s)" % _DIFF_CORPUS_GEN_MAIN,
        "--clover_ir=$(location " + mlir_target + ")",
        "--ops=" + ",".join(ops),
        "--dialect_class=" + dialect_class,
        "--harness_header=" + _DIFF_HARNESS_HEADER,
        "--op_header=" + op_header,
        "--verifier_header=" + verifier_hdr_path,
        "--output_dispatch_inc=$(location " + dispatch_inc + ")",
        "--output_main_cc=$(location " + main_cc + ")",
    ]
    if findings_doc != None:
        genrule_srcs.append(findings_doc)
        genrule_cmd.append("--findings_doc=$(location " + findings_doc + ")")
    if diff_config != None:
        genrule_srcs.append(diff_config)
        genrule_cmd.append("--diff_config=$(location " + diff_config + ")")
    if runtime_constraints_header != None:
        genrule_cmd.append(
            "'--runtime_constraints_header=" +
            runtime_constraints_header.replace("'", "'\\''") +
            "'",
        )

    testonly = kwargs.pop("testonly", True)
    tags = kwargs.get("tags", [])

    native.genrule(
        name = name + "_codegen",
        srcs = genrule_srcs,
        outs = [
            dispatch_inc,
            main_cc,
        ],
        cmd = " ".join(genrule_cmd),
        tags = tags,
        testonly = testonly,
        tools = [_DIFF_CORPUS_GEN_MAIN],
    )

    cc_binary(
        name = name,
        testonly = testonly,
        srcs = [
            ":" + dispatch_inc,
            ":" + main_cc,
        ],
        deps = [
            verifier_dep,
            _DIFF_HARNESS_LIB,
        ] + dialect_deps,
        **kwargs
    )

def clover_mutation_runner(
        name,
        ir_to_cpp,
        corpus_files,
        op_generic_binaries,
        op_handwritten_binaries = {},
        diff_configs = [],
        seed_corpora = [],
        extra_args = [],
        **kwargs):
    """Builds a standalone `mutation_runner` binary wired declaratively from BUILD.

    IR specs, mutable C++ verifier sources, corpora, configs, seed corpora, and
    mutable `cc_binary` targets (`op_generic_binaries` and
    `op_handwritten_binaries`) are all staged in `data` and passed via
    `$(rootpath ...)`, so `bazel run -c opt :mutation_runner` builds every input
    under one consistent compilation mode without falling back to build output
    directories.

    Args:
        name: Name for the generated `py_binary` rule.
        ir_to_cpp: Dict mapping each `.clover.mlir` target label to its mutable
            C++ verifier source label (`*_verifiers_mutable.cc`).
        corpus_files: List of labels to generated differential corpus JSONL
            targets.
        op_generic_binaries: Dict mapping an exact op name (e.g. `"tfl.PadOp"`)
            or fnmatch glob (e.g. `"test.*"`) to its generic mutable
            differential `cc_binary` label.
        op_handwritten_binaries: Optional dict mapping an exact op name or
            fnmatch glob to one label or a list/tuple of labels for hand-written
            mutable `cc_binary` targets. Applied additively across all matching
            rules.
        diff_configs: Optional list of `*_diff_config.json` labels.
        seed_corpora: Optional list of `*_seeds.jsonl` labels.
        extra_args: Optional extra CLI flags appended after generated args.
        **kwargs: Additional rule attributes forwarded to `py_binary`.
            `testonly` defaults to `True`.
    """
    if not ir_to_cpp:
        fail("clover_mutation_runner requires non-empty ir_to_cpp")
    if not corpus_files:
        fail("clover_mutation_runner requires non-empty corpus_files")
    if not op_generic_binaries:
        fail("clover_mutation_runner requires non-empty op_generic_binaries")

    args = []
    data = [_MLIR_REGISTER_EVERYTHING]
    data_seen = {_MLIR_REGISTER_EVERYTHING: True}

    for ir_label, cpp_label in ir_to_cpp.items():
        _append_unique_label(data, data_seen, ir_label)
        _append_unique_label(data, data_seen, cpp_label)
        args.append(
            "--ir_to_cpp=$(rootpath " + ir_label + ")=$(rootpath " + cpp_label + ")",
        )

    for corpus_label in corpus_files:
        _append_unique_label(data, data_seen, corpus_label)
        args.append("--corpus_files=$(rootpath " + corpus_label + ")")

    for cfg_label in diff_configs:
        _append_unique_label(data, data_seen, cfg_label)
        args.append("--diff_config=$(rootpath " + cfg_label + ")")

    for seed_label in seed_corpora:
        _append_unique_label(data, data_seen, seed_label)
        args.append("--seed_corpus=$(rootpath " + seed_label + ")")

    for op_or_glob, bin_label in op_generic_binaries.items():
        _append_unique_label(data, data_seen, bin_label)
        args.append(
            "--op_generic_binary=" + op_or_glob + "=$(rootpath " + bin_label + ")",
        )

    for op_or_glob, bin_or_list in op_handwritten_binaries.items():
        bin_labels = [bin_or_list] if type(bin_or_list) == "string" else bin_or_list
        for bin_label in bin_labels:
            _append_unique_label(data, data_seen, bin_label)
            args.append(
                "--op_handwritten_binary=" + op_or_glob + "=$(rootpath " + bin_label + ")",
            )

    for extra_data in kwargs.pop("data", []):
        _append_unique_label(data, data_seen, extra_data)

    deps = [
        _MUTATION_RUNNER_LIB,
        _ABSL_APP,
    ]
    deps_seen = {dep: True for dep in deps}
    for extra_dep in kwargs.pop("deps", []):
        _append_unique_label(deps, deps_seen, extra_dep)

    args.extend(extra_args)
    args.extend(kwargs.pop("args", []))
    kwargs.setdefault("testonly", True)

    py_binary(
        name = name,
        srcs = [_MUTATION_RUNNER_MAIN],
        main = _MUTATION_RUNNER_MAIN,
        args = args,
        data = data,
        deps = deps,
        **kwargs
    )

def clover_z3_test(
        name,
        verifier_lib,
        ops = ["*"],
        findings_doc = None,
        num_samples = 3,
        diff_config = None,
        **kwargs):
    """Checks a Clover verifier's Z3 model, op by op, without running any C++.

    For each selected op in the verifier's `.clover.mlir`, `z3_harness_main`
    checks that:

    - every `# clover:` divergence annotation names a section that exists in
      `findings_doc`;
    - every assert site is non-vacuous: its guard is reachable with all asserts
      held, or at least with the asserts before it (sat-when-true);
    - every assert site is violable while the asserts before it hold
      (sat-when-false), except `sampler-unviolable` sites, which must not be;
    - Z3 can draw `num_samples` valid inputs with all asserts held.

    It does not compare against upstream `mlir::verify`; that is
    `clover_differential_test`.

    Args:
        name: Name for the generated test rule.
        verifier_lib: Label of the clover_verifier_library target.
        ops: List of op names to check (e.g. ["*"] or ["ReshapeOp", "PadOp"]).
        findings_doc: Optional label to FINDINGS_<DIALECT>.md document.
        num_samples: Number of valid samples to generate per op.
        diff_config: Optional label of the dialect's `*_diff_config.json`; its
            `bounds` entries apply (see `testing/differential/diff_config.py`).
        **kwargs: Rule attributes forwarded to py_test. `size` defaults to
            "large" and `timeout` to "moderate" (300 s): the Z3 checks take
            ~30-140 s per dialect.
    """
    mlir_target, _, _ = resolve_verifier_targets(verifier_lib)

    kwargs.setdefault("size", "large")
    kwargs.setdefault("timeout", "moderate")
    args = [
        "--clover_ir=$(location " + mlir_target + ")",
        "--ops=" + ",".join(ops),
        "--num_samples=" + str(num_samples),
    ]
    data = [mlir_target]
    if findings_doc != None:
        args.append("--findings_doc=$(location " + findings_doc + ")")
        data.append(findings_doc)
    if diff_config != None:
        args.append("--diff_config=$(location " + diff_config + ")")
        data.append(diff_config)

    py_test(
        name = name,
        srcs = [_Z3_HARNESS_TEST_MAIN],
        main = _Z3_HARNESS_TEST_MAIN,
        args = args,
        data = data,
        deps = [
            _Z3_HARNESS_MAIN_LIB,
            _ABSL_APP,
        ],
        **kwargs
    )
