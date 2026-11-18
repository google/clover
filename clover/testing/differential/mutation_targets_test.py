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

"""Unit tests for `testing/differential/mutation_targets.py`."""

import os
import subprocess
from unittest import mock

from absl.testing import absltest
from clover.testing.differential import mutation_targets


class MutationTargetsTest(absltest.TestCase):

  @mock.patch.object(subprocess, "run")
  def test_run_binary_checked_success(self, mock_run):
    fake_bin = self.create_tempfile().full_path
    mock_run.return_value = subprocess.CompletedProcess(
        args=[fake_bin], returncode=0, stdout="OK", stderr=""
    )
    code = mutation_targets.run_binary_checked(fake_bin)
    self.assertEqual(code, 0)

    mock_run.return_value = subprocess.CompletedProcess(
        args=[fake_bin], returncode=1, stdout="", stderr="FAILED"
    )
    code = mutation_targets.run_binary_checked(fake_bin)
    self.assertEqual(code, 1)

  def test_run_binary_checked_missing_binary_raises_file_not_found(self):
    with self.assertRaisesRegex(
        FileNotFoundError, "Mutable test binary not found"
    ):
      mutation_targets.run_binary_checked("nonexistent/mutable_bin")

  @mock.patch.object(subprocess, "run")
  def test_run_binary_checked_timeout_raises_runtime_error(self, mock_run):
    fake_bin = self.create_tempfile().full_path
    mock_run.side_effect = subprocess.TimeoutExpired(cmd=fake_bin, timeout=10)
    with self.assertRaisesRegex(RuntimeError, "timed out after"):
      mutation_targets.run_binary_checked(fake_bin, timeout_secs=10)

  @mock.patch.object(subprocess, "run")
  def test_run_binary_checked_signal_crash_raises_runtime_error(self, mock_run):
    fake_bin = self.create_tempfile().full_path
    mock_run.return_value = subprocess.CompletedProcess(
        args=[fake_bin], returncode=-11, stdout="", stderr="SIGSEGV"
    )
    with self.assertRaisesRegex(RuntimeError, "crashed with signal 11"):
      mutation_targets.run_binary_checked(fake_bin)

  @mock.patch.object(subprocess, "run")
  def test_run_binary_checked_exit_code_gt_one_raises_runtime_error(
      self, mock_run
  ):
    fake_bin = self.create_tempfile().full_path
    mock_run.return_value = subprocess.CompletedProcess(
        args=[fake_bin], returncode=2, stdout="", stderr="Usage error"
    )
    with self.assertRaisesRegex(RuntimeError, "exited with code 2"):
      mutation_targets.run_binary_checked(fake_bin)

  @mock.patch.object(mutation_targets, "run_binary_checked")
  def test_check_control_pass_success(self, mock_run_bin):
    mock_run_bin.return_value = 0
    mutation_targets.check_control_pass({
        "op_a": mutation_targets.OpControlTarget(
            binaries=mutation_targets.OpTestBinaries(
                generic_binary="bin_g",
                handwritten_binaries=("bin_hw",),
            ),
            corpus_file="corpus_g",
        ),
    })
    self.assertEqual(mock_run_bin.call_count, 2)

  @mock.patch.object(mutation_targets, "run_binary_checked")
  def test_check_control_pass_failure_raises(self, mock_run_bin):
    mock_run_bin.return_value = 1
    with self.assertRaisesRegex(RuntimeError, "Control pass failed"):
      mutation_targets.check_control_pass({
          "op_a": mutation_targets.OpControlTarget(
              binaries=mutation_targets.OpTestBinaries(
                  generic_binary="bin_g",
                  handwritten_binaries=("bin_hw",),
              ),
              corpus_file="corpus_g",
          ),
      })

  def test_parse_ir_to_cpp_specs_validation(self):
    parsed = mutation_targets.parse_ir_to_cpp_specs([
        "pkg_a/foo.clover.mlir=pkg_a/foo_mutable.cc",
        "pkg_a/foo.clover.mlir=pkg_a/foo_mutable.cc",
        "pkg_b/bar.clover.mlir=pkg_b/bar_mutable.cc",
    ])
    self.assertEqual(
        parsed,
        {
            "pkg_a/foo.clover.mlir": "pkg_a/foo_mutable.cc",
            "pkg_b/bar.clover.mlir": "pkg_b/bar_mutable.cc",
        },
    )
    for bad in ("missing_equals", "=rhs.cc", "lhs.mlir=", "  =rhs.cc"):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          mutation_targets.parse_ir_to_cpp_specs([bad])
    with self.assertRaisesRegex(ValueError, "Conflicting --ir_to_cpp mapping"):
      mutation_targets.parse_ir_to_cpp_specs([
          "pkg_a/foo.clover.mlir=pkg_a/foo_1.cc",
          "./pkg_a/foo.clover.mlir=pkg_a/foo_2.cc",
      ])

  def test_parse_op_binary_specs_validation(self):
    rules = mutation_targets.parse_op_binary_specs(
        ["foo.*=path/foo_diff", "foo.*=path/foo_diff", "foo.BarOp=path/bar"]
    )
    self.assertEqual(
        rules,
        (
            mutation_targets.OpBinaryRule("foo.*", "path/foo_diff"),
            mutation_targets.OpBinaryRule("foo.BarOp", "path/bar"),
        ),
    )
    for bad in ("no_equals", "=bin", "foo.*="):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          mutation_targets.parse_op_binary_specs(
              [bad], flag_name="op_generic_binary"
          )

  def test_map_op_to_binaries_synthetic_dialect_and_overrides(self):
    gen_rules = mutation_targets.parse_op_binary_specs([
        "foo.*=pkg/foo/foo_diff_test",
        "foo.SpecialOp=pkg/foo/special_diff_test",
        "bar.BazOp=pkg/bar/baz_diff_test",
    ])
    hw_rules = mutation_targets.parse_op_binary_specs([
        "foo.*=pkg/foo/foo_cc_test",
        "foo.SpecialOp=pkg/foo/special_cc_test",
        "foo.BroadcastLikeOp=pkg/foo/foo_cc_test",
        "foo.BroadcastLikeOp=pkg/foo/bcast_cc_test",
    ])

    # Glob match + 1 handwritten rule.
    reg = mutation_targets.map_op_to_binaries(
        "foo.RegularOp", gen_rules, hw_rules
    )
    self.assertEqual(reg.generic_binary, "pkg/foo/foo_diff_test")
    self.assertEqual(reg.handwritten_binaries, ("pkg/foo/foo_cc_test",))

    # Exact generic rule overrides glob rule; handwritten rules stay additive.
    spec = mutation_targets.map_op_to_binaries(
        "foo.SpecialOp", gen_rules, hw_rules
    )
    self.assertEqual(spec.generic_binary, "pkg/foo/special_diff_test")
    self.assertEqual(
        spec.handwritten_binaries,
        ("pkg/foo/foo_cc_test", "pkg/foo/special_cc_test"),
    )

    # Duplicate handwritten rule is deduplicated while keeping flag order.
    bcast = mutation_targets.map_op_to_binaries(
        "foo.BroadcastLikeOp", gen_rules, hw_rules
    )
    self.assertEqual(
        bcast.handwritten_binaries,
        ("pkg/foo/foo_cc_test", "pkg/foo/bcast_cc_test"),
    )

    # Zero handwritten rules is valid.
    no_hw = mutation_targets.map_op_to_binaries(
        "bar.BazOp", gen_rules, hw_rules
    )
    self.assertEqual(no_hw.generic_binary, "pkg/bar/baz_diff_test")
    self.assertEqual(no_hw.handwritten_binaries, ())

    # Override binary lists still match by path/basename cleanly.
    gen_override = ["custom/foo_diff_test", "custom/special_diff_test"]
    hw_override = ["custom/foo_cc_test", "custom/foo_cc_v2_test"]
    overridden = mutation_targets.map_op_to_binaries(
        "foo.RegularOp",
        gen_rules,
        hw_rules,
        generic_binaries=gen_override,
        handwritten_binaries=hw_override,
    )
    self.assertEqual(overridden.generic_binary, "custom/foo_diff_test")
    self.assertEqual(overridden.handwritten_binaries, ("custom/foo_cc_test",))

    # Missing match in explicit override raises.
    with self.assertRaisesRegex(ValueError, "No generic mutable test binary"):
      mutation_targets.map_op_to_binaries(
          "bar.BazOp", gen_rules, generic_binaries=gen_override
      )

  def test_map_op_to_binaries_resolves_real_files_and_rejects_ambiguity(self):
    tmp = self.create_tempdir().full_path
    gen_bin = os.path.join(tmp, "pkg", "foo_diff_test")
    os.makedirs(os.path.dirname(gen_bin))
    with open(gen_bin, "w", encoding="utf-8") as f:
      f.write("#!/bin/sh\n")

    with mock.patch.dict(
        os.environ,
        {
            "BUILD_WORKSPACE_DIRECTORY": tmp,
            "TEST_SRCDIR": "",
            "RUNFILES_DIR": "",
            "PYTHON_RUNFILES": "",
            "RUNFILES_MANIFEST_FILE": "",
        },
        clear=False,
    ):
      resolved = mutation_targets.map_op_to_binaries(
          "foo.BarOp",
          mutation_targets.parse_op_binary_specs(["foo.*=pkg/foo_diff_test"]),
      )
      self.assertEqual(resolved.generic_binary, os.path.abspath(gen_bin))

    # Zero matching generic rules raises.
    with self.assertRaisesRegex(ValueError, "No --op_generic_binary rule"):
      mutation_targets.map_op_to_binaries(
          "unknown.Op",
          mutation_targets.parse_op_binary_specs(["foo.*=pkg/foo_diff_test"]),
      )

    # Ambiguous globs pointing to different binaries raises.
    with self.assertRaisesRegex(ValueError, "Ambiguous glob"):
      mutation_targets.map_op_to_binaries(
          "foo.BarOp",
          mutation_targets.parse_op_binary_specs([
              "foo.*=pkg/bin_a",
              "*.BarOp=pkg/bin_b",
          ]),
      )

    # Conflicting exact rules pointing to different binaries raises.
    with self.assertRaisesRegex(ValueError, "Ambiguous exact"):
      mutation_targets.map_op_to_binaries(
          "foo.BarOp",
          mutation_targets.parse_op_binary_specs([
              "foo.BarOp=pkg/bin_a",
              "foo.BarOp=pkg/bin_b",
          ]),
      )

  def test_match_ir_to_cpp(self):
    ir_to_cpp = mutation_targets.parse_ir_to_cpp_specs([
        (
            "third_party/a/alpha_verifiers.clover.mlir="
            "third_party/a/alpha_verifiers_mutable.cc"
        ),
        (
            "third_party/b/beta_verifiers.clover.mlir="
            "third_party/b/beta_verifiers_mutable.cc"
        ),
    ])
    # Exact, suffix, and basename lookups without explicit cpp_sources.
    self.assertEqual(
        mutation_targets.match_ir_to_cpp(
            "third_party/a/alpha_verifiers.clover.mlir", ir_to_cpp
        ),
        "third_party/a/alpha_verifiers_mutable.cc",
    )
    self.assertEqual(
        mutation_targets.match_ir_to_cpp(
            "build_out/k8-opt/bin/third_party/b/beta_verifiers.clover.mlir",
            ir_to_cpp,
        ),
        "third_party/b/beta_verifiers_mutable.cc",
    )
    self.assertEqual(
        mutation_targets.match_ir_to_cpp(
            "x/alpha_verifiers.clover.mlir", ir_to_cpp
        ),
        "third_party/a/alpha_verifiers_mutable.cc",
    )

    # Filtering against explicit candidate cpp_sources.
    cpp_sources = [
        "alt/alpha_verifiers_mutable.cc",
        "alt/beta_verifiers_mutable.cc",
    ]
    self.assertEqual(
        mutation_targets.match_ir_to_cpp(
            "x/beta_verifiers.clover.mlir", ir_to_cpp, cpp_sources
        ),
        "alt/beta_verifiers_mutable.cc",
    )
    with self.assertRaisesRegex(ValueError, "not matched by --ir_to_cpp"):
      mutation_targets.match_ir_to_cpp(
          "x/unknown_verifiers.clover.mlir", ir_to_cpp, []
      )
    with self.assertRaisesRegex(ValueError, "found 0"):
      mutation_targets.match_ir_to_cpp(
          "x/beta_verifiers.clover.mlir", ir_to_cpp, cpp_sources[:1]
      )
    with self.assertRaisesRegex(ValueError, "No --ir_to_cpp mapping"):
      mutation_targets.match_ir_to_cpp("x/alpha_verifiers.clover.mlir", {})

    # Same basename across two dialects: suffix disambiguates, bare errors.
    shared_base_map = mutation_targets.parse_ir_to_cpp_specs([
        "dialects/foo/ops.clover.mlir=dialects/foo/ops_mutable.cc",
        "dialects/bar/ops.clover.mlir=dialects/bar/ops_mutable.cc",
    ])
    self.assertEqual(
        mutation_targets.match_ir_to_cpp(
            "build_out/opt/bin/dialects/bar/ops.clover.mlir", shared_base_map
        ),
        "dialects/bar/ops_mutable.cc",
    )
    with self.assertRaisesRegex(ValueError, "Ambiguous --ir_to_cpp mapping"):
      mutation_targets.match_ir_to_cpp("other/ops.clover.mlir", shared_base_map)

  def test_removed_hardcoded_maps_absent(self):
    for removed in (
        "EXPLICIT_OP_BINARY_MAP",
        "EXPLICIT_IR_CPP_MAP",
        "DefaultRunnerPaths",
        "OpBinaryTargets",
        "get_default_paths",
    ):
      self.assertFalse(hasattr(mutation_targets, removed), removed)

  def test_resolve_file_test_srcdir_and_workspace_priority(self):
    tmp = self.create_tempdir().full_path
    ws_a = os.path.join(tmp, "aaa_other_ws", "pkg")
    ws_main = os.path.join(tmp, "_main", "pkg")
    os.makedirs(ws_a)
    os.makedirs(ws_main)
    other_file = os.path.join(ws_a, "target.txt")
    main_file = os.path.join(ws_main, "target.txt")
    with open(other_file, "w", encoding="utf-8") as f:
      f.write("other")
    with open(main_file, "w", encoding="utf-8") as f:
      f.write("main")

    with mock.patch.dict(
        os.environ,
        {
            "TEST_SRCDIR": tmp,
            "TEST_WORKSPACE": "_main",
            "RUNFILES_DIR": "",
            "PYTHON_RUNFILES": "",
            "RUNFILES_MANIFEST_FILE": "",
            "BUILD_WORKSPACE_DIRECTORY": "",
            "BUILD_WORKING_DIRECTORY": "",
        },
        clear=False,
    ):
      self.assertEqual(
          mutation_targets.resolve_file("pkg/target.txt"),
          os.path.abspath(main_file),
      )
      # Directory path must not match as a file.
      self.assertEqual(mutation_targets.resolve_file("pkg"), "pkg")

  def test_resolve_file_manifest_and_workspace_directory(self):
    tmp = self.create_tempdir().full_path
    phys_file = os.path.join(tmp, "real_artifact.bin")
    with open(phys_file, "w", encoding="utf-8") as f:
      f.write("bin")
    manifest = os.path.join(tmp, "MANIFEST")
    with open(manifest, "w", encoding="utf-8") as f:
      f.write(f"_main/foo/artifact.bin {phys_file}\n")

    ws_root = os.path.join(tmp, "ws")
    direct_src = os.path.join(ws_root, "src", "input.txt")
    stale_out_dir = os.path.join(ws_root, "bazel-bin", "pkg")
    os.makedirs(os.path.dirname(direct_src))
    os.makedirs(stale_out_dir)
    stale_out = os.path.join(stale_out_dir, "stale_cc_bin")
    with open(direct_src, "w", encoding="utf-8") as f:
      f.write("src")
    with open(stale_out, "w", encoding="utf-8") as f:
      f.write("stale")

    with mock.patch.dict(
        os.environ,
        {
            "RUNFILES_MANIFEST_FILE": manifest,
            "TEST_SRCDIR": "",
            "RUNFILES_DIR": "",
            "PYTHON_RUNFILES": "",
            "BUILD_WORKSPACE_DIRECTORY": ws_root,
            "BUILD_WORKING_DIRECTORY": "",
        },
        clear=False,
    ):
      self.assertEqual(
          mutation_targets.resolve_file("foo/artifact.bin"),
          os.path.abspath(phys_file),
      )
      self.assertEqual(
          mutation_targets.resolve_file("src/input.txt"),
          os.path.abspath(direct_src),
      )
      # Unstaged build-output subdirectories must not be resolved implicitly.
      self.assertEqual(
          mutation_targets.resolve_file("pkg/stale_cc_bin"),
          "pkg/stale_cc_bin",
      )

  def test_resolve_clover_data_file_direct_and_test_srcdir(self):
    tmp = self.create_tempdir().full_path
    fake_here_mod = os.path.join(
        tmp,
        "ws",
        "pkg",
        "clover",
        "testing",
        "differential",
        "mutation_targets.py",
    )
    os.makedirs(os.path.dirname(fake_here_mod))
    direct_file = os.path.join(
        tmp, "ws", "pkg", "clover", "test", "direct.json"
    )
    os.makedirs(os.path.dirname(direct_file))
    with open(direct_file, "w", encoding="utf-8") as f:
      f.write("{}")

    srcdir = os.path.join(tmp, "runfiles")
    clover_fallback = os.path.join(
        srcdir, "_main", "clover", "test", "cfg.json"
    )
    suffix_fallback = os.path.join(
        srcdir, "pkg", "clover", "test", "suffix_only.json"
    )
    os.makedirs(os.path.dirname(clover_fallback))
    os.makedirs(os.path.dirname(suffix_fallback))
    with open(clover_fallback, "w", encoding="utf-8") as f:
      f.write("{}")
    with open(suffix_fallback, "w", encoding="utf-8") as f:
      f.write("{}")

    with (
        mock.patch.object(mutation_targets, "__file__", fake_here_mod),
        mock.patch.dict(os.environ, {"TEST_SRCDIR": srcdir}, clear=False),
    ):
      self.assertEqual(
          mutation_targets.resolve_clover_data_file("test/direct.json"),
          os.path.abspath(direct_file),
      )
      self.assertEqual(
          mutation_targets.resolve_clover_data_file("test/cfg.json"),
          os.path.abspath(clover_fallback),
      )
      self.assertEqual(
          mutation_targets.resolve_clover_data_file("test/suffix_only.json"),
          os.path.abspath(suffix_fallback),
      )


if __name__ == "__main__":
  absltest.main()
