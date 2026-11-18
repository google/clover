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

"""Unit tests for `testing/differential/mutation_runner.py`."""

import json
import os
import tempfile
from unittest import mock

from absl import app
from absl.testing import absltest
from absl.testing import flagsaver
from clover import clover_dialect
from clover.testing.differential import corpus_io
from clover.testing.differential import diff_corpus_gen_main
from clover.testing.differential import mutation_runner
from clover.testing.differential import mutation_targets
from clover.testing.differential import spec_mutation
from clover.z3_emitter import z3_emitter_lib
from mlir import ir


class MutationRunnerTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True

  def test_discover_target_ops(self):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.list<si64>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OpA",
        cpp_namespace = "mlir::test",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OpB",
        cpp_namespace = "mlir::test",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test_OpA(%arg0: !clover.typeref<test.OpA>) attributes {clover_base_op = "test.OpA"} {
        func.return
      }
      func.func @verify_test_OpB(%arg0: !clover.typeref<test.OpB>) attributes {clover_base_op = "test.OpB"} {
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
      f.write(json.dumps({"clover_op_name": "test.OpA"}) + "\n")
      corpus_path = f.name

    try:
      discovery = mutation_runner.discover_target_ops(
          module, [corpus_path], ops_filter="*"
      )
      self.assertIsInstance(discovery, mutation_runner.DiscoveredTargetOps)
      self.assertEqual(discovery.selected_ops, ("test.OpA",))
      self.assertEqual(discovery.corpus_path_by_op["test.OpA"], corpus_path)
    finally:
      if os.path.exists(corpus_path):
        os.remove(corpus_path)

  @mock.patch.object(mutation_targets, "run_binary_checked")
  def test_evaluate_mutation_for_op_cpp_mutation(self, mock_run_bin):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.list<si64>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.SimpleOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
        %cond = "clover.compare"(%rank, %c3) {pred = 3 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "rank must be <= 3"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) {clover_divergence = "kernel-derived(FINDINGS_TEST #1)"} : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    # When mutated, binary exits 1 (failure caught)
    mock_run_bin.return_value = 1

    res = mutation_runner.evaluate_mutation_for_op(
        module=module,
        op_name="test.SimpleOp",
        generic_bin="gen_bin",
        corpus_file="corpus.jsonl",
        hw_bins=["hw_bin"],
        mode="cpp",
    )
    self.assertEqual(res.total_sites, 1)
    self.assertEqual(res.cpp_mutation_generic_caught, 1)
    self.assertEqual(res.cpp_mutation_handwritten_caught, 1)

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_evaluate_mutation_for_op_spec_mutation(
      self, mock_gen_records, mock_run_bin
  ):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.list<si64>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.SimpleOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
        %cond = "clover.compare"(%rank, %c3) {pred = 3 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "rank must be <= 3"} : () -> !clover.string
        "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    mock_gen_records.return_value = [{"clover_op_name": "test.SimpleOp"}]

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del bin_name, env_vars, kwargs  # Unused.
      for arg in args:
        if arg.startswith("--result_json="):
          res_path = arg.split("=", 1)[1]
          with open(res_path, "w", encoding="utf-8") as f:
            json.dump(
                [{
                    "case_id": "test_case",
                    "clover_op_name": "test.SimpleOp",
                    "mode": "valid",
                    "divergence_kind": "",
                    "assert_index": None,
                    "is_seed": False,
                    "clover_ok": True,
                    "upstream_ok": False,
                    "runtime_ok": False,
                    "failed_check": "upstream_disagreement_on_valid",
                }],
                f,
            )
      return 1

    mock_run_bin.side_effect = fake_run

    res = mutation_runner.evaluate_mutation_for_op(
        module=module,
        op_name="test.SimpleOp",
        generic_bin="gen_bin",
        corpus_file="corpus.jsonl",
        hw_bins=["hw_bin"],
        mode="spec",
    )
    self.assertEqual(res.total_sites, 1)
    self.assertEqual(res.spec_mutation_generic_caught, 1)
    self.assertEqual(res.spec_mutation_probed_caught, 1)
    self.assertEqual(res.spec_mutation_seeded_caught, 0)
    self.assertEqual(res.sites[0].spec_mutation_catch_kind, "probed")

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_evaluate_mutation_for_op_spec_mutation_substring_mismatch_not_caught(
      self, mock_gen_records, mock_run_bin
  ):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = []
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %c1 = "clover.literal"() {value = 1 : i1} : () -> i1
        %msg = "clover.literal"() {value = "msg"} : () -> !clover.string
        "clover.assert_"(%c1, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    mock_gen_records.return_value = [{"clover_op_name": "test.SimpleOp"}]

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del bin_name, env_vars, kwargs  # Unused.
      for arg in args:
        if arg.startswith("--result_json="):
          res_path = arg.split("=", 1)[1]
          with open(res_path, "w", encoding="utf-8") as f:
            json.dump(
                [{
                    "case_id": "test_case",
                    "clover_op_name": "test.SimpleOp",
                    "mode": "single_fault",
                    "divergence_kind": "",
                    "assert_index": 0,
                    "is_seed": False,
                    "clover_ok": False,
                    "upstream_ok": False,
                    "runtime_ok": False,
                    "failed_check": "clover_diagnostic_substring_mismatch",
                }],
                f,
            )
      return 1

    mock_run_bin.side_effect = fake_run

    res = mutation_runner.evaluate_mutation_for_op(
        module=module,
        op_name="test.SimpleOp",
        generic_bin="gen_bin",
        corpus_file="corpus.jsonl",
        hw_bins=["hw_bin"],
        mode="spec",
    )
    self.assertEqual(res.spec_mutation_generic_caught, 0)
    self.assertEqual(res.sites[0].spec_mutation_catch_kind, "")

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_evaluate_mutation_for_op_spec_mutation_clover_only_fault_not_caught(
      self, mock_gen_records, mock_run_bin
  ):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = []
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %c1 = "clover.literal"() {value = 1 : i1} : () -> i1
        %msg = "clover.literal"() {value = "msg"} : () -> !clover.string
        "clover.assert_"(%c1, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    mock_gen_records.return_value = [{"clover_op_name": "test.SimpleOp"}]

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del bin_name, env_vars, kwargs  # Unused.
      for arg in args:
        if arg.startswith("--result_json="):
          res_path = arg.split("=", 1)[1]
          with open(res_path, "w", encoding="utf-8") as f:
            json.dump(
                [{
                    "case_id": "test_case",
                    "clover_op_name": "test.SimpleOp",
                    "mode": "single_fault",
                    "divergence_kind": "stricter-than-upstream",
                    "assert_index": 0,
                    "is_seed": False,
                    "clover_ok": True,
                    "upstream_ok": True,
                    "runtime_ok": True,
                    "failed_check": "clover_accepted_clover_only_fault",
                }],
                f,
            )
      return 1

    mock_run_bin.side_effect = fake_run

    res = mutation_runner.evaluate_mutation_for_op(
        module=module,
        op_name="test.SimpleOp",
        generic_bin="gen_bin",
        corpus_file="corpus.jsonl",
        hw_bins=["hw_bin"],
        mode="spec",
    )
    self.assertEqual(res.spec_mutation_generic_caught, 0)
    self.assertEqual(res.sites[0].spec_mutation_catch_kind, "")

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_evaluate_mutation_for_op_spec_mutation_skips_clover_only_site_generation(
      self, mock_gen_records, mock_run_bin
  ):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = []
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %c1 = "clover.literal"() {value = 1 : i1} : () -> i1
        %msg = "clover.literal"() {value = "msg"} : () -> !clover.string
        "clover.assert_"(%c1, %msg) {clover_divergence = "stricter-than-upstream(FINDINGS_TEST #1)"} : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    res = mutation_runner.evaluate_mutation_for_op(
        module=module,
        op_name="test.SimpleOp",
        generic_bin="gen_bin",
        corpus_file="corpus.jsonl",
        hw_bins=["hw_bin"],
        mode="spec",
    )
    mock_gen_records.assert_not_called()
    mock_run_bin.assert_not_called()
    self.assertEqual(res.spec_mutation_generic_caught, 0)
    self.assertIsNone(res.sites[0].spec_mutation_generic_caught)
    self.assertEqual(res.sites[0].spec_mutation_catch_kind, "")
    self.assertIn("Expected survival", res.sites[0].surviving_explanation)

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_evaluate_mutation_for_op_spec_mutation_seeded_catch(
      self, mock_gen_records, mock_run_bin
  ):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = []
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %c1 = "clover.literal"() {value = 1 : i1} : () -> i1
        %msg = "clover.literal"() {value = "msg"} : () -> !clover.string
        "clover.assert_"(%c1, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    mock_gen_records.return_value = [{"clover_op_name": "test.SimpleOp"}]

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del bin_name, env_vars, kwargs  # Unused.
      for arg in args:
        if arg.startswith("--result_json="):
          res_path = arg.split("=", 1)[1]
          with open(res_path, "w", encoding="utf-8") as f:
            json.dump(
                [{
                    "case_id": "seed_case",
                    "clover_op_name": "test.SimpleOp",
                    "mode": "single_fault",
                    "divergence_kind": "",
                    "assert_index": 0,
                    "is_seed": True,
                    "clover_ok": True,
                    "upstream_ok": False,
                    "runtime_ok": False,
                    "failed_check": "clover_accepted_upstream_rejected_fault",
                }],
                f,
            )
      return 1

    mock_run_bin.side_effect = fake_run

    res = mutation_runner.evaluate_mutation_for_op(
        module=module,
        op_name="test.SimpleOp",
        generic_bin="gen_bin",
        corpus_file="corpus.jsonl",
        hw_bins=["hw_bin"],
        mode="spec",
    )
    self.assertEqual(res.spec_mutation_generic_caught, 1)
    self.assertEqual(res.spec_mutation_probed_caught, 0)
    self.assertEqual(res.spec_mutation_seeded_caught, 1)
    self.assertEqual(res.sites[0].spec_mutation_catch_kind, "seeded")

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_evaluate_mutation_for_op_spec_mutation_unexpected_failure_raises(
      self, mock_gen_records, mock_run_bin
  ):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = []
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %c1 = "clover.literal"() {value = 1 : i1} : () -> i1
        %msg = "clover.literal"() {value = "msg"} : () -> !clover.string
        "clover.assert_"(%c1, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    mock_gen_records.return_value = [{"clover_op_name": "test.SimpleOp"}]

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del bin_name, env_vars, kwargs  # Unused.
      for arg in args:
        if arg.startswith("--result_json="):
          res_path = arg.split("=", 1)[1]
          with open(res_path, "w", encoding="utf-8") as f:
            json.dump(
                [{
                    "case_id": "bad_case",
                    "clover_op_name": "test.SimpleOp",
                    "mode": "valid",
                    "divergence_kind": "",
                    "assert_index": None,
                    "is_seed": False,
                    "clover_ok": False,
                    "upstream_ok": True,
                    "runtime_ok": True,
                    "failed_check": "clover_rejected_valid",
                }],
                f,
            )
      return 1

    mock_run_bin.side_effect = fake_run

    with self.assertRaisesRegex(RuntimeError, "clover_rejected_valid"):
      mutation_runner.evaluate_mutation_for_op(
          module=module,
          op_name="test.SimpleOp",
          generic_bin="gen_bin",
          corpus_file="corpus.jsonl",
          hw_bins=["hw_bin"],
          mode="spec",
      )

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_evaluate_mutation_for_op_spec_mutation_exit_code_2_raises(
      self, mock_gen_records, mock_run_bin
  ):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = []
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %c1 = "clover.literal"() {value = 1 : i1} : () -> i1
        %msg = "clover.literal"() {value = "msg"} : () -> !clover.string
        "clover.assert_"(%c1, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    mock_gen_records.return_value = [{"clover_op_name": "test.SimpleOp"}]
    mock_run_bin.side_effect = RuntimeError("Binary gen_bin exited with code 2")

    with self.assertRaisesRegex(RuntimeError, "exited with code 2"):
      mutation_runner.evaluate_mutation_for_op(
          module=module,
          op_name="test.SimpleOp",
          generic_bin="gen_bin",
          corpus_file="corpus.jsonl",
          hw_bins=["hw_bin"],
          mode="spec",
      )

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_evaluate_mutation_for_op_spec_mutation_empty_corpus_raises(
      self, mock_gen_records, mock_run_bin
  ):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = []
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %c1 = "clover.literal"() {value = 1 : i1} : () -> i1
        %msg = "clover.literal"() {value = "msg"} : () -> !clover.string
        "clover.assert_"(%c1, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    mock_gen_records.return_value = [{"clover_op_name": "test.SimpleOp"}]
    mock_run_bin.side_effect = RuntimeError(
        "Binary gen_bin exited with code 2: Error: Corpus is empty!"
    )

    with self.assertRaisesRegex(RuntimeError, "Corpus is empty"):
      mutation_runner.evaluate_mutation_for_op(
          module=module,
          op_name="test.SimpleOp",
          generic_bin="gen_bin",
          corpus_file="corpus.jsonl",
          hw_bins=["hw_bin"],
          mode="spec",
      )

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(diff_corpus_gen_main, "generate_corpus_records")
  def test_evaluate_mutation_for_op_spec_mutation_unparseable_record_raises(
      self, mock_gen_records, mock_run_bin
  ):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SimpleOp",
        members = []
      } : () -> ()
      func.func @verify_test.SimpleOp(%arg0: !clover.typeref<test.SimpleOp>) attributes {clover_base_op = "test.SimpleOp"} {
        %c1 = "clover.literal"() {value = 1 : i1} : () -> i1
        %msg = "clover.literal"() {value = "msg"} : () -> !clover.string
        "clover.assert_"(%c1, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(mlir_text, self.ctx)

    mock_gen_records.return_value = [{"clover_op_name": "test.SimpleOp"}]
    mock_run_bin.side_effect = RuntimeError(
        "Binary gen_bin exited with code 2: Error: Failed to parse MLIR module"
    )

    with self.assertRaisesRegex(RuntimeError, "Failed to parse MLIR module"):
      mutation_runner.evaluate_mutation_for_op(
          module=module,
          op_name="test.SimpleOp",
          generic_bin="gen_bin",
          corpus_file="corpus.jsonl",
          hw_bins=["hw_bin"],
          mode="spec",
      )

  def test_validate_ops_filter(self):
    all_ops = ["test.OpA", "test.OpB", "tfl.PadOp"]
    with_corpus = ["test.OpA", "tfl.PadOp"]
    mutation_runner.validate_ops_filter("*", all_ops, with_corpus)
    mutation_runner.validate_ops_filter("OpA,tfl.PadOp", all_ops, with_corpus)
    with self.assertRaisesRegex(ValueError, r"\['tfl\.\*'\] match no op"):
      mutation_runner.validate_ops_filter("OpA,tfl.*", all_ops, with_corpus)
    with self.assertRaisesRegex(
        ValueError, r"\['OpB'\] match ops with no records"
    ):
      mutation_runner.validate_ops_filter("OpA,OpB", all_ops, with_corpus)

  def test_discover_target_ops_is_not_strict(self):
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
      f.write(json.dumps({"clover_op_name": "test.SitesOp"}) + "\n")
      corpus_path = f.name
    try:
      # Names from other IR files are validated globally by
      # `validate_ops_filter`, not per file.
      discovery = mutation_runner.discover_target_ops(
          module, [corpus_path], ops_filter="SitesOp,tfl.PadOp"
      )
      self.assertEqual(discovery.selected_ops, ("test.SitesOp",))
    finally:
      os.remove(corpus_path)

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(spec_mutation, "regenerate_spec_mutant_corpora")
  def test_evaluate_spec_mutation_precomputed_corpora_and_seeds(
      self, mock_regen, mock_run_bin
  ):
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
    written: dict[str, list[dict[str, object]]] = {}

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del bin_name, kwargs  # Unused.
      corpus = [a.split("=", 1)[1] for a in args if a.startswith("--corpus_")]
      result = [a.split("=", 1)[1] for a in args if a.startswith("--result_")]
      with open(corpus[0], encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
      assert env_vars is not None
      written[env_vars["CLOVER_SKIP_ASSERT"]] = recs
      results = []
      for r in recs:
        caught = r["case_id"] == "cfg_case"
        results.append({
            "case_id": r["case_id"],
            "mode": "valid",
            "divergence_kind": "",
            "clover_ok": True,
            "upstream_ok": not caught,
            "runtime_ok": True,
            "failed_check": "upstream_disagreement_on_valid" if caught else "",
        })
      with open(result[0], "w", encoding="utf-8") as f:
        json.dump(results, f)
      return 1 if any(not x["upstream_ok"] for x in results) else 0

    mock_run_bin.side_effect = fake_run
    seed = {"case_id": "seed_case", "clover_op_name": "test.SitesOp"}
    corpora = spec_mutation.OpSpecMutantCorpora(
        records_by_site_index={
            0: ({"case_id": "p0", "source": "probe", "mode": "valid"},),
            1: ({"case_id": "cfg_case", "source": "seed", "mode": "valid"},),
            2: ({"case_id": "p2", "source": "sampler", "mode": "valid"},),
        }
    )
    phases: dict[str, float] = {}
    res = mutation_runner.evaluate_mutation_for_op(
        module=module,
        op_name="test.SitesOp",
        generic_bin="gen_bin",
        corpus_file="corpus.jsonl",
        hw_bins=["hw_bin"],
        mode="spec",
        phase_seconds=phases,
        seed_records=[seed],
        spec_mutant_corpora=corpora,
    )
    mock_regen.assert_not_called()
    # Every site's corpus has the seed appended.
    for idx in range(3):
      self.assertEqual(
          [r["case_id"] for r in written[f"test.SitesOp:{idx}"]],
          [corpora.for_site(idx)[0]["case_id"], "seed_case"],
      )
    self.assertEqual(res.spec_mutation_probed_caught, 0)
    self.assertEqual(res.spec_mutation_seeded_caught, 1)
    self.assertEqual(res.sites[1].spec_mutation_catch_kind, "seeded")
    # Survivors are classified by the equivalence check.
    self.assertEqual(res.sites[0].equivalence, "equivalent")
    self.assertIn("Equivalent mutant", res.sites[0].surviving_explanation)
    self.assertEqual(res.sites[2].equivalence, "distinguishable")
    self.assertIn("not caught", res.sites[2].surviving_explanation)
    self.assertIn("Spec mutation harness runs", phases)
    self.assertIn("Spec mutation equivalence checks", phases)

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(spec_mutation, "regenerate_spec_mutant_corpora")
  def test_evaluate_spec_mutation_regenerates_missing_sites(
      self, mock_regen, mock_run_bin
  ):
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
    missing_site = corpus_io.AssertSiteId("test.SitesOp", 2)
    mock_regen.return_value = spec_mutation.SpecMutantCorpora.from_site_records(
        {missing_site: ()}
    )
    mutation_runner.evaluate_mutation_for_op(
        module=module,
        op_name="test.SitesOp",
        generic_bin="gen_bin",
        corpus_file="corpus.jsonl",
        hw_bins=["hw_bin"],
        mode="spec",
        spec_mutant_corpora=spec_mutation.OpSpecMutantCorpora(
            records_by_site_index={0: (), 1: ()}
        ),
        spec_mutation_workers=7,
    )
    mock_regen.assert_called_once()
    self.assertEqual(mock_regen.call_args.args[1], [missing_site])
    self.assertEqual(mock_regen.call_args.kwargs["max_workers"], 7)
    mock_run_bin.assert_not_called()

  def test_load_base_corpora_and_preloaded_discovery(self):
    f1 = self.create_tempfile(
        content=(
            json.dumps({"case_id": "a0", "clover_op_name": "test.SitesOp"})
            + "\n"
        )
    )
    f2 = self.create_tempfile(
        content=(
            json.dumps(
                {"case_id": "a_ignored", "clover_op_name": "test.SitesOp"}
            )
            + "\n"
            + json.dumps({"case_id": "b0", "clover_op_name": "test.OtherOp"})
            + "\n"
        )
    )
    corpora = mutation_runner.load_base_corpora(
        ["/nonexistent/missing.jsonl", f1.full_path, f2.full_path]
    )
    self.assertIsInstance(corpora, mutation_runner.BaseCorpora)
    self.assertEqual(
        {
            op: [r["case_id"] for r in recs]
            for op, recs in corpora.corpus_by_op.records_by_op.items()
        },
        {"test.SitesOp": ["a0"], "test.OtherOp": ["b0"]},
    )
    self.assertEqual(corpora.corpus_path_for_op("test.SitesOp"), f1.full_path)
    self.assertEqual(corpora.corpus_path_for_op("test.OtherOp"), f2.full_path)
    self.assertIsNone(corpora.corpus_path_for_op("test.MissingOp"))
    self.assertEqual(
        [r["case_id"] for r in corpora.records_for_op("test.SitesOp")], ["a0"]
    )
    self.assertEqual(corpora.records_for_op("test.MissingOp"), ())

    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
    discovery = mutation_runner.discover_target_ops(
        module,
        ["/nonexistent/not_read.jsonl"],
        ops_filter="*",
        preloaded_corpora=corpora,
    )
    self.assertEqual(discovery.selected_ops, ("test.SitesOp",))
    self.assertEqual(discovery.corpus_path_by_op["test.SitesOp"], f1.full_path)

  @mock.patch.object(mutation_targets, "run_binary_checked")
  def test_evaluate_mutation_uses_cached_base_corpus_without_disk_read(
      self, mock_run_bin
  ):
    with self.ctx, ir.Location.unknown(self.ctx):
      module = ir.Module.parse(_SITES_IR, self.ctx)
    seen_corpora: dict[str, list[dict[str, object]]] = {}

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del kwargs  # Unused.
      assert env_vars is not None
      if bin_name == "gen_bin":
        corpus = [a.split("=", 1)[1] for a in args if a.startswith("--corpus_")]
        with open(corpus[0], encoding="utf-8") as f:
          seen_corpora[env_vars["CLOVER_SKIP_ASSERT"]] = [
              json.loads(line) for line in f
          ]
      return 1

    mock_run_bin.side_effect = fake_run
    res = mutation_runner.evaluate_mutation_for_op(
        module=module,
        op_name="test.SitesOp",
        generic_bin="gen_bin",
        corpus_file="/nonexistent/does_not_exist.jsonl",
        hw_bins=["hw_bin"],
        mode="cpp",
        base_corpus_records=[
            {"case_id": "cached_0", "clover_op_name": "test.SitesOp"}
        ],
    )
    self.assertEqual(res.cpp_mutation_generic_caught, 3)
    for idx in range(3):
      self.assertEqual(
          seen_corpora[f"test.SitesOp:{idx}"],
          [{"case_id": "cached_0", "clover_op_name": "test.SitesOp"}],
      )

  def test_main_missing_required_inputs_raises_usage_error(self):
    with flagsaver.flagsaver():
      with self.assertRaisesRegex(app.UsageError, "ir_to_cpp"):
        mutation_runner.main(["mutation_runner"])

    with flagsaver.flagsaver(ir_to_cpp=["a.clover.mlir=a.cc"]):
      with self.assertRaisesRegex(app.UsageError, "corpus_files"):
        mutation_runner.main(["mutation_runner"])

    with flagsaver.flagsaver(
        clover_ir_file=["a.clover.mlir"],
        corpus_files=["a_corpus.jsonl"],
    ):
      with self.assertRaisesRegex(app.UsageError, "ir_to_cpp"):
        mutation_runner.main(["mutation_runner"])

    with flagsaver.flagsaver(
        ir_to_cpp=["a.clover.mlir=a.cc"],
        corpus_files=["a_corpus.jsonl"],
    ):
      with self.assertRaisesRegex(app.UsageError, "op_generic_binary"):
        mutation_runner.main(["mutation_runner"])

    with flagsaver.flagsaver(
        ir_to_cpp=["malformed_without_equals"],
        corpus_files=["a_corpus.jsonl"],
        op_generic_binary=["foo.*=foo_diff"],
    ):
      with self.assertRaisesRegex(app.UsageError, "Invalid --ir_to_cpp"):
        mutation_runner.main(["mutation_runner"])

  @mock.patch.object(mutation_targets, "run_binary_checked")
  def test_main_runs_synthetic_dialect_purely_via_flags(self, mock_run_bin):
    tmp = self.create_tempdir().full_path
    ir_file = os.path.join(tmp, "foo_verifiers.clover.mlir")
    cpp_file = os.path.join(tmp, "foo_verifiers_mutable.cc")
    corpus_file = os.path.join(tmp, "foo_corpus.jsonl")
    out_json = os.path.join(tmp, "out", "report.json")
    out_md = os.path.join(tmp, "out", "report.md")

    with open(ir_file, "w", encoding="utf-8") as f:
      f.write(_SYNTHETIC_FOO_IR)
    with open(cpp_file, "w", encoding="utf-8") as f:
      f.write(
          "bool verify_foo_BarOp() {\n"
          '  if (::clover::testing::ShouldSkipAssert("foo.BarOp", 0)) return'
          " true;\n"
          "  return false;\n"
          "}\n"
      )
    with open(corpus_file, "w", encoding="utf-8") as f:
      f.write(json.dumps({"case_id": "bar_0", "clover_op_name": "foo.BarOp"}))
      f.write("\n")

    invocations: list[tuple[str, str]] = []

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del args, kwargs
      skip = (env_vars or {}).get("CLOVER_SKIP_ASSERT", "")
      invocations.append((bin_name, skip))
      # Control runs have an empty skip env var and pass (0); mutated catch (1).
      return 0 if not skip else 1

    mock_run_bin.side_effect = fake_run

    with flagsaver.flagsaver(
        ir_to_cpp=[f"{ir_file}={cpp_file}"],
        corpus_files=[corpus_file],
        op_generic_binary=["foo.*=fake/foo_mutable_diff_test"],
        op_handwritten_binary=[
            "foo.*=fake/foo_cc_test",
            "foo.BarOp=fake/foo_bar_cc_test",
        ],
        mode="cpp",
        output_json=out_json,
        output_md=out_md,
    ):
      mutation_runner.main(["mutation_runner"])

    with open(out_json, "r", encoding="utf-8") as f:
      report = json.load(f)
    self.assertIn("foo.BarOp", report["operations"])
    bar_entry = report["operations"]["foo.BarOp"]
    self.assertEqual(bar_entry["total_sites"], 1)
    self.assertEqual(bar_entry["cpp_mutation_generic_caught"], 1)
    self.assertEqual(bar_entry["cpp_mutation_handwritten_caught"], 1)
    self.assertTrue(os.path.isfile(out_md))
    with open(out_md, "r", encoding="utf-8") as f:
      self.assertIn("foo.BarOp", f.read())

    self.assertIn(("fake/foo_mutable_diff_test", ""), invocations)
    self.assertIn(("fake/foo_cc_test", ""), invocations)
    self.assertIn(("fake/foo_bar_cc_test", ""), invocations)
    self.assertIn(("fake/foo_mutable_diff_test", "foo.BarOp:0"), invocations)

  @mock.patch.object(mutation_targets, "run_binary_checked")
  def test_main_explicit_cli_overrides_subset_ir_and_binary_paths(
      self, mock_run_bin
  ):
    tmp = self.create_tempdir().full_path
    ir_foo = os.path.join(tmp, "foo_verifiers.clover.mlir")
    ir_baz = os.path.join(tmp, "baz_verifiers.clover.mlir")
    override_dir = os.path.join(tmp, "override")
    os.makedirs(override_dir, exist_ok=True)
    override_cpp_foo = os.path.join(override_dir, "foo_verifiers_mutable.cc")
    corpus_file = os.path.join(tmp, "combined_corpus.jsonl")
    out_json = os.path.join(tmp, "out", "report.json")

    with open(ir_foo, "w", encoding="utf-8") as f:
      f.write(_SYNTHETIC_FOO_IR)
    with open(ir_baz, "w", encoding="utf-8") as f:
      f.write(
          _SYNTHETIC_FOO_IR.replace("foo.", "baz.").replace(
              "mlir::foo", "mlir::baz"
          )
      )
    with open(override_cpp_foo, "w", encoding="utf-8") as f:
      f.write(
          "bool verify_foo_BarOp() {\n"
          '  if (::clover::testing::ShouldSkipAssert("foo.BarOp", 0)) return'
          " true;\n"
          "  return false;\n"
          "}\n"
      )
    with open(corpus_file, "w", encoding="utf-8") as f:
      f.write(json.dumps({"case_id": "bar_0", "clover_op_name": "foo.BarOp"}))
      f.write("\n")
      f.write(json.dumps({"case_id": "qux_0", "clover_op_name": "baz.BarOp"}))
      f.write("\n")

    invocations: list[tuple[str, str]] = []

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del args, kwargs
      skip = (env_vars or {}).get("CLOVER_SKIP_ASSERT", "")
      invocations.append((bin_name, skip))
      return 0 if not skip else 1

    mock_run_bin.side_effect = fake_run

    with flagsaver.flagsaver(
        ir_to_cpp=[
            f"{ir_foo}=nonexistent/foo_verifiers_mutable.cc",
            f"{ir_baz}=nonexistent/baz_verifiers_mutable.cc",
        ],
        clover_ir_file=[ir_foo],
        mutable_cpp_sources=[override_cpp_foo],
        corpus_files=[corpus_file],
        op_generic_binary=[
            "foo.*=default/foo_mutable_diff_test",
            "baz.*=default/baz_mutable_diff_test",
        ],
        op_handwritten_binary=["foo.BarOp=default/foo_bar_cc_test"],
        generic_test_binaries=["override/foo_mutable_diff_test"],
        handwritten_test_binaries=["override/foo_bar_cc_test"],
        mode="cpp",
        output_json=out_json,
    ):
      mutation_runner.main(["mutation_runner"])

    with open(out_json, "r", encoding="utf-8") as f:
      report = json.load(f)
    self.assertEqual(list(report["operations"].keys()), ["foo.BarOp"])
    self.assertIn(("override/foo_mutable_diff_test", ""), invocations)
    self.assertIn(("override/foo_bar_cc_test", ""), invocations)
    self.assertIn(
        ("override/foo_mutable_diff_test", "foo.BarOp:0"), invocations
    )
    self.assertFalse(any("default/" in b for b, _ in invocations))
    self.assertFalse(any("baz" in b for b, _ in invocations))

  @mock.patch.object(mutation_targets, "run_binary_checked")
  @mock.patch.object(
      spec_mutation, "regenerate_spec_mutant_corpora_for_modules"
  )
  def test_main_runs_z3_preflight_off_process_before_spec_mutation(
      self, mock_regen_mods, mock_run_bin
  ):
    tmp = self.create_tempdir().full_path
    ir_file = os.path.join(tmp, "foo_verifiers.clover.mlir")
    cpp_file = os.path.join(tmp, "foo_verifiers_mutable.cc")
    corpus_file = os.path.join(tmp, "foo_corpus.jsonl")
    diff_config_file = os.path.join(tmp, "foo_diff_config.json")
    z3_pids_file = os.path.join(tmp, "z3_pids.txt")
    out_json = os.path.join(tmp, "out", "report.json")

    with open(ir_file, "w", encoding="utf-8") as f:
      f.write(_SYNTHETIC_FOO_DIVERGENCE_IR)
    with open(cpp_file, "w", encoding="utf-8") as f:
      f.write(
          "bool verify_foo_BarOp() {\n"
          '  if (::clover::testing::ShouldSkipAssert("foo.BarOp", 0)) return'
          " true;\n"
          '  if (::clover::testing::ShouldSkipAssert("foo.BarOp", 1)) return'
          " true;\n"
          "  return false;\n"
          "}\n"
      )
    with open(corpus_file, "w", encoding="utf-8") as f:
      f.write(json.dumps({"case_id": "bar_0", "clover_op_name": "foo.BarOp"}))
      f.write("\n")
    with open(diff_config_file, "w", encoding="utf-8") as f:
      json.dump(
          {
              "ops": {
                  "foo.BarOp": {
                      "upstream_diagnostics": {
                          "rank must be <= 2": "upstream rank"
                      }
                  }
              }
          },
          f,
      )

    parent_pid = os.getpid()
    real_z3_gen = z3_emitter_lib.Z3InputGenerator

    def recording_z3_gen(*args, **kwargs):
      with open(z3_pids_file, "a", encoding="utf-8") as pid_log:
        pid_log.write(f"{os.getpid()}\n")
      return real_z3_gen(*args, **kwargs)

    seen_spec_mutation_sites: list[tuple[corpus_io.AssertSiteId, ...]] = []

    def fake_regen_mods(module_jobs, **kwargs):
      del kwargs  # Unused.
      self.assertEqual(mock_z3_gen.call_count, 0)
      with open(z3_pids_file, "r", encoding="utf-8") as pid_log:
        child_pids = [int(line.strip()) for line in pid_log if line.strip()]
      self.assertNotEmpty(child_pids)
      self.assertTrue(all(pid != parent_pid for pid in child_pids), child_pids)
      seen_spec_mutation_sites.extend(j.sites for j in module_jobs)
      return spec_mutation.SpecMutantCorpora.from_site_records({
          corpus_io.AssertSiteId("foo.BarOp", 0): [{
              "case_id": "spec_mutation_probe_0",
              "clover_op_name": "foo.BarOp",
              "mode": "valid",
              "source": "probe",
          }]
      })

    mock_regen_mods.side_effect = fake_regen_mods

    def fake_run(bin_name, args=(), env_vars=None, **kwargs):
      del bin_name, kwargs  # Unused.
      skip = (env_vars or {}).get("CLOVER_SKIP_ASSERT", "")
      if not skip:
        return 0
      result = [a.split("=", 1)[1] for a in args if a.startswith("--result_")]
      with open(result[0], "w", encoding="utf-8") as f:
        json.dump(
            [{
                "case_id": "spec_mutation_probe_0",
                "mode": "valid",
                "divergence_kind": "",
                "clover_ok": True,
                "upstream_ok": False,
                "runtime_ok": True,
                "failed_check": "upstream_disagreement_on_valid",
            }],
            f,
        )
      return 1

    mock_run_bin.side_effect = fake_run

    with mock.patch.object(
        z3_emitter_lib, "Z3InputGenerator", side_effect=recording_z3_gen
    ) as mock_z3_gen:
      with flagsaver.flagsaver(
          ir_to_cpp=[f"{ir_file}={cpp_file}"],
          corpus_files=[corpus_file],
          diff_config=[diff_config_file],
          op_generic_binary=["foo.*=fake/foo_mutable_diff_test"],
          mode="spec",
          output_json=out_json,
      ):
        mutation_runner.main(["mutation_runner"])

    self.assertEqual(
        seen_spec_mutation_sites, [(corpus_io.AssertSiteId("foo.BarOp", 0),)]
    )
    with open(out_json, "r", encoding="utf-8") as f:
      report = json.load(f)
    self.assertEqual(
        report["operations"]["foo.BarOp"]["spec_mutation_generic_caught"], 1
    )

  def test_main_z3_preflight_propagates_diff_config_site_error(self):
    tmp = self.create_tempdir().full_path
    ir_file = os.path.join(tmp, "foo_verifiers.clover.mlir")
    cpp_file = os.path.join(tmp, "foo_verifiers_mutable.cc")
    corpus_file = os.path.join(tmp, "foo_corpus.jsonl")
    diff_config_file = os.path.join(tmp, "bad_diff_config.json")

    with open(ir_file, "w", encoding="utf-8") as f:
      f.write(_SYNTHETIC_FOO_IR)
    with open(cpp_file, "w", encoding="utf-8") as f:
      f.write(
          "bool verify_foo_BarOp() {\n"
          '  if (::clover::testing::ShouldSkipAssert("foo.BarOp", 0)) return'
          " true;\n"
          "  return false;\n"
          "}\n"
      )
    with open(corpus_file, "w", encoding="utf-8") as f:
      f.write(json.dumps({"case_id": "bar_0", "clover_op_name": "foo.BarOp"}))
      f.write("\n")
    with open(diff_config_file, "w", encoding="utf-8") as f:
      json.dump(
          {
              "ops": {
                  "foo.BarOp": {
                      "upstream_diagnostics": {"missing assert": "err"}
                  }
              }
          },
          f,
      )

    with flagsaver.flagsaver(
        ir_to_cpp=[f"{ir_file}={cpp_file}"],
        corpus_files=[corpus_file],
        diff_config=[diff_config_file],
        op_generic_binary=["foo.*=fake/foo_mutable_diff_test"],
        mode="spec",
    ):
      with self.assertRaisesRegex(
          ValueError, "diff config upstream_diagnostics"
      ):
        mutation_runner.main(["mutation_runner"])


_SYNTHETIC_FOO_IR = """
module {
  "clover.declare_struct"() {
    sym_name = "tensor",
    members = [
      {name = "element_type", type = !clover.clover_type<TYPE_META>},
      {name = "shape", type = !clover.list<si64>}
    ]
  } : () -> ()
  "clover.declare_struct"() {
    sym_name = "foo.BarOp",
    cpp_namespace = "mlir::foo",
    members = [
      {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ]
  } : () -> ()
  func.func @verify_foo.BarOp(%arg0: !clover.typeref<foo.BarOp>) attributes {clover_base_op = "foo.BarOp"} {
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<foo.BarOp>) -> !clover.typeref<tensor>
    %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
    %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
    %cond = "clover.compare"(%rank, %c2) {pred = 3 : i32} : (si64, si64) -> i1
    %msg = "clover.literal"() {value = "rank must be <= 2"} : () -> !clover.string
    "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""


_SYNTHETIC_FOO_DIVERGENCE_IR = """
module {
  "clover.declare_struct"() {
    sym_name = "tensor",
    members = [
      {name = "element_type", type = !clover.clover_type<TYPE_META>},
      {name = "shape", type = !clover.list<si64>}
    ]
  } : () -> ()
  "clover.declare_struct"() {
    sym_name = "foo.BarOp",
    cpp_namespace = "mlir::foo",
    members = [
      {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ]
  } : () -> ()
  func.func @verify_foo.BarOp(%arg0: !clover.typeref<foo.BarOp>) attributes {clover_base_op = "foo.BarOp"} {
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<foo.BarOp>) -> !clover.typeref<tensor>
    %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
    %cond0 = "clover.compare"(%rank, %c2) {pred = 3 : i32} : (si64, si64) -> i1
    %msg0 = "clover.literal"() {value = "rank must be <= 2"} : () -> !clover.string
    "clover.assert_"(%cond0, %msg0) : (i1, !clover.string) -> ()
    %cond1 = "clover.compare"(%rank, %c1) {pred = 5 : i32} : (si64, si64) -> i1
    %msg1 = "clover.literal"() {value = "rank must be >= 1"} : () -> !clover.string
    "clover.assert_"(%cond1, %msg1) {clover_divergence = "stricter-than-upstream(FINDINGS_TEST #1)"} : (i1, !clover.string) -> ()
    func.return
  }
}
"""


# Three sites on one tensor: rank <= 3, rank <= 2, rank >= 1.
_SITES_IR = """
module {
  "clover.declare_struct"() {
    sym_name = "tensor",
    members = [
      {name = "element_type", type = !clover.clover_type<TYPE_META>},
      {name = "shape", type = !clover.list<si64>}
    ]
  } : () -> ()
  "clover.declare_struct"() {
    sym_name = "test.SitesOp",
    cpp_namespace = "mlir::test",
    members = [
      {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ]
  } : () -> ()
  func.func @verify_test.SitesOp(%arg0: !clover.typeref<test.SitesOp>) attributes {clover_base_op = "test.SitesOp"} {
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.SitesOp>) -> !clover.typeref<tensor>
    %shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
    %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
    %cond0 = "clover.compare"(%rank, %c3) {pred = 3 : i32} : (si64, si64) -> i1
    %msg0 = "clover.literal"() {value = "rank must be <= 3"} : () -> !clover.string
    "clover.assert_"(%cond0, %msg0) : (i1, !clover.string) -> ()
    %cond1 = "clover.compare"(%rank, %c2) {pred = 3 : i32} : (si64, si64) -> i1
    %msg1 = "clover.literal"() {value = "rank must be <= 2"} : () -> !clover.string
    "clover.assert_"(%cond1, %msg1) : (i1, !clover.string) -> ()
    %cond2 = "clover.compare"(%rank, %c1) {pred = 5 : i32} : (si64, si64) -> i1
    %msg2 = "clover.literal"() {value = "rank must be >= 1"} : () -> !clover.string
    "clover.assert_"(%cond2, %msg2) : (i1, !clover.string) -> ()
    func.return
  }
}
"""


if __name__ == "__main__":
  absltest.main()
