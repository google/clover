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

"""Tests for the diverse_sampler_main CLI entry point and flag propagation."""

import contextlib
import dataclasses
import io
import json

from absl import app
from absl.testing import absltest
from absl.testing import flagsaver
from clover.sampler import diverse_sampler_main
from clover.sampler import sampler
from mlir import ir

_SIMPLE_CLOVER_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_struct"() {sym_name = "tensor", members = [
    {name = "shape", type = !clover.optional<!clover.list<si64>>},
    {name = "element_type", type = !clover.clover_type<TYPE_META>}
  ]} : () -> ()
  "clover.declare_struct"() {sym_name = "test.AxisOp", members = [
    {name = "axis", type = si64},
    {name = "input", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
  ]} : () -> ()
  func.func @verify_test.AxisOp(%arg0: !clover.typeref<test.AxisOp>)
      attributes {clover_base_op = "test.AxisOp"} {
    %msg = "clover.literal"() {value = "axis must be >= 0"} : () -> !clover.string
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %axis = "clover.get_instance_member"(%arg0) {member_name = "axis"}
        : (!clover.typeref<test.AxisOp>) -> si64
    %ok = "clover.compare"(%axis, %c0) {pred = 5 : i32} : (si64, si64) -> i1
    "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""


class DiverseSamplerMainTest(absltest.TestCase):
  """Unit tests for `diverse_sampler_main` flags and `main()` execution."""

  def _write_ir_file(self) -> str:
    """Writes `_SIMPLE_CLOVER_IR` to a temporary file and returns its path."""
    return self.create_tempfile(content=_SIMPLE_CLOVER_IR).full_path

  def test_config_from_flags_forwards_all_overrides(self) -> None:
    """Verifies `config_from_flags` forwards all flag overrides to config."""
    with flagsaver.flagsaver(
        guard_check_rlimit=500_000,
        guard_check_timeout_ms=750,
        max_attempts_multiplier=12,
        max_dim=128,
        max_rank=4,
        max_relax_steps=32,
        max_seq_len=8,
        max_tensor_size=16384,
        min_dim=2,
        require_static_shapes=True,
        seed=12345,
        solver_rlimit=1_000_000,
        solver_timeout_ms=5000,
    ):
      cfg = diverse_sampler_main.config_from_flags()
      self.assertEqual(cfg.guard_check_rlimit, 500_000)
      self.assertEqual(cfg.guard_check_timeout_ms, 750)
      self.assertEqual(cfg.max_attempts_multiplier, 12)
      self.assertEqual(cfg.max_dim, 128)
      self.assertEqual(cfg.max_rank, 4)
      self.assertEqual(cfg.max_relax_steps, 32)
      self.assertEqual(cfg.max_seq_len, 8)
      self.assertEqual(cfg.max_tensor_size, 16384)
      self.assertEqual(cfg.min_dim, 2)
      self.assertEqual(cfg.seed, 12345)
      self.assertEqual(cfg.solver_rlimit, 1_000_000)
      self.assertEqual(cfg.solver_timeout_ms, 5000)
      self.assertTrue(cfg.static_shapes_only)

    with flagsaver.flagsaver(max_dim=0):
      cfg_zero = diverse_sampler_main.config_from_flags()
      self.assertIsNone(cfg_zero.max_dim)

  def test_flag_defaults_match_sampler_config_defaults(self) -> None:
    """Verifies that flag defaults equal `SamplerConfig` dataclass defaults."""
    cfg = diverse_sampler_main.config_from_flags()
    for field in dataclasses.fields(sampler.SamplerConfig):
      self.assertEqual(
          getattr(cfg, field.name),
          field.default,
          msg=f'Field {field.name} default mismatch.',
      )

  def test_main_empty_suite_writes_no_blank_lines(self) -> None:
    """Verifies `--num_samples=0` writes empty files and prints nothing."""
    ir_path = self._write_ir_file()
    out_file = self.create_tempfile()
    mlir_file = self.create_tempfile()
    with flagsaver.flagsaver(
        clover_ir_file=ir_path,
        num_samples=0,
        op_name='test.AxisOp',
        output_jsonl=out_file.full_path,
        output_mlir_jsonl=mlir_file.full_path,
    ):
      diverse_sampler_main.main(['prog'])
    self.assertEqual(out_file.read_text(), '')
    self.assertEqual(mlir_file.read_text(), '')

    buf = io.StringIO()
    with (
        flagsaver.flagsaver(
            clover_ir_file=ir_path,
            num_samples=0,
            op_name='test.AxisOp',
            output_jsonl='',
        ),
        contextlib.redirect_stdout(buf),
    ):
      diverse_sampler_main.main(['prog'])
    self.assertEqual(buf.getvalue(), '')

  def test_main_negative_and_z3_bound_flags(self) -> None:
    """Verifies `--negative` and repeatable `--z3_bound` in `main()`."""
    ir_path = self._write_ir_file()
    out_file = self.create_tempfile()
    with flagsaver.flagsaver(
        clover_ir_file=ir_path,
        negative=True,
        num_samples=2,
        op_name='test.AxisOp',
        output_jsonl=out_file.full_path,
        z3_bound=['axis=3', 'len(input.shape)=2'],
    ):
      diverse_sampler_main.main(['prog'])

    lines = out_file.read_text().splitlines()
    self.assertNotEmpty(lines)
    for line in lines:
      record = json.loads(line)
      self.assertEqual(record['op_name'], 'test.AxisOp')
      self.assertEqual(record['target_assertion_index'], 0)
      self.assertLess(record['sample']['axis'], 0)
      self.assertGreaterEqual(record['sample']['axis'], -3)
      shape = record['sample']['input'].get('shape')
      if shape is not None:
        self.assertLessEqual(len(shape), 2)

  def test_main_output_mlir_jsonl_flag(self) -> None:
    """Verifies `--output_mlir_jsonl` writes parsable MLIR spec JSONL."""
    ir_path = self._write_ir_file()
    mlir_file = self.create_tempfile()
    buf = io.StringIO()
    with (
        flagsaver.flagsaver(
            clover_ir_file=ir_path,
            num_samples=3,
            op_name='test.AxisOp',
            output_jsonl='',
            output_mlir_jsonl=mlir_file.full_path,
        ),
        contextlib.redirect_stdout(buf),
    ):
      diverse_sampler_main.main(['prog'])
    self.assertEqual(buf.getvalue(), '')
    mlir_lines = mlir_file.read_text().splitlines()
    self.assertLen(mlir_lines, 3)

    ctx = ir.Context()
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    for line in mlir_lines:
      spec = json.loads(line)
      self.assertEqual(spec['clover_op_name'], 'test.AxisOp')
      self.assertEqual(spec['mlir_op_name'], 'test.axis')
      self.assertIn('"test.axis"', spec['mlir_module'])
      self.assertIsNotNone(ir.Module.parse(spec['mlir_module'], ctx))

    neg_mlir_file = self.create_tempfile()
    with flagsaver.flagsaver(
        clover_ir_file=ir_path,
        negative=True,
        num_samples=2,
        op_name='test.AxisOp',
        output_mlir_jsonl=neg_mlir_file.full_path,
        z3_bound=['axis=3', 'len(input.shape)=2'],
    ):
      diverse_sampler_main.main(['prog'])
    neg_specs = [
        json.loads(line) for line in neg_mlir_file.read_text().splitlines()
    ]
    self.assertNotEmpty(neg_specs)
    for spec in neg_specs:
      self.assertEqual(spec['target_assertion_index'], 0)
      self.assertIsNotNone(ir.Module.parse(spec['mlir_module'], ctx))

  def test_main_stdout_and_output_jsonl_file(self) -> None:
    """Verifies positive JSONL output to stdout and `--output_jsonl`."""
    ir_path = self._write_ir_file()
    buf = io.StringIO()
    with (
        flagsaver.flagsaver(
            clover_ir_file=ir_path,
            num_samples=3,
            op_name='test.AxisOp',
            output_jsonl='',
        ),
        contextlib.redirect_stdout(buf),
    ):
      diverse_sampler_main.main(['prog'])
    stdout_lines = buf.getvalue().splitlines()
    self.assertLen(stdout_lines, 3)
    for line in stdout_lines:
      parsed = json.loads(line)
      self.assertEqual(parsed['op_name'], 'test.AxisOp')
      self.assertGreaterEqual(parsed['sample']['axis'], 0)

    out_file = self.create_tempfile()
    with flagsaver.flagsaver(
        clover_ir_file=ir_path,
        num_samples=3,
        op_name='test.AxisOp',
        output_jsonl=out_file.full_path,
    ):
      diverse_sampler_main.main(['prog'])
    file_text = out_file.read_text()
    self.assertTrue(file_text.endswith('\n'))
    file_lines = file_text.splitlines()
    self.assertLen(file_lines, 3)
    for line in file_lines:
      self.assertGreaterEqual(json.loads(line)['sample']['axis'], 0)

  def test_main_usage_errors(self) -> None:
    """Verifies `UsageError` on extra args, missing flags, or bad bounds."""
    ir_path = self._write_ir_file()
    with self.assertRaisesRegex(app.UsageError, 'Too many command-line'):
      diverse_sampler_main.main(['prog', 'extra'])

    with (
        flagsaver.flagsaver(clover_ir_file=None, op_name='test.AxisOp'),
        self.assertRaisesRegex(app.UsageError, 'required'),
    ):
      diverse_sampler_main.main(['prog'])

    with (
        flagsaver.flagsaver(
            clover_ir_file=ir_path,
            op_name='test.AxisOp',
            z3_bound=['malformed_bound'],
        ),
        self.assertRaisesRegex(app.UsageError, 'Invalid --z3_bound'),
    ):
      diverse_sampler_main.main(['prog'])

  def test_list_ops_and_mnemonic_resolution_and_unknown_op(self) -> None:
    """Verifies `--list_ops`, MLIR mnemonic resolution, and unknown op error."""
    ir_path = self._write_ir_file()
    buf = io.StringIO()
    with (
        flagsaver.flagsaver(clover_ir_file=ir_path, list_ops=True),
        contextlib.redirect_stdout(buf),
    ):
      diverse_sampler_main.main(['prog'])
    self.assertIn('test.AxisOp (test.axis)', buf.getvalue())

    out_file = self.create_tempfile()
    with flagsaver.flagsaver(
        clover_ir_file=ir_path,
        num_samples=1,
        op_name='test.axis',
        output_jsonl=out_file.full_path,
    ):
      diverse_sampler_main.main(['prog'])
    parsed = json.loads(out_file.read_text().splitlines()[0])
    self.assertEqual(parsed['op_name'], 'test.AxisOp')

    with (
        flagsaver.flagsaver(
            clover_ir_file=ir_path, num_samples=1, op_name='test.NoSuchOp'
        ),
        self.assertRaisesRegex(ValueError, 'Unknown op .*test.AxisOp'),
    ):
      diverse_sampler_main.main(['prog'])


if __name__ == '__main__':
  absltest.main()
