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

"""Tests for utils."""

import os
import sys
from unittest import mock

from absl import flags
from absl.testing import absltest
from absl.testing import parameterized
from clover import utils


class DenseArrayAttrSpecTest(parameterized.TestCase):
  """Tests for `utils.DenseArrayAttrSpec` metadata and lookup helpers."""

  def test_lookup_tables_cover_all_specs(self):
    self.assertLen(utils.DENSE_ARRAY_ATTR_SPECS, 7)
    self.assertLen(utils.DENSE_ARRAY_ATTR_BY_CPP_TYPE, 7)
    self.assertLen(utils.DENSE_ARRAY_ATTR_BY_ELEMENT_CPP_TYPE, 7)
    for spec in utils.DENSE_ARRAY_ATTR_SPECS:
      self.assertEqual(
          utils.DENSE_ARRAY_ATTR_BY_CPP_TYPE[spec.attr_cpp_type], spec
      )
      self.assertEqual(
          utils.DENSE_ARRAY_ATTR_BY_ELEMENT_CPP_TYPE[spec.element_cpp_type],
          spec,
      )

  @parameterized.named_parameters(
      (
          "bool_unprefixed",
          "mlir::DenseBoolArrayAttr",
          "bool",
          "i1",
          None,
          False,
      ),
      (
          "f32_global",
          "::mlir::DenseF32ArrayAttr",
          "float",
          "f32",
          None,
          True,
      ),
      (
          "i64_global",
          "::mlir::DenseI64ArrayAttr",
          "int64_t",
          "i64",
          64,
          False,
      ),
      (
          "i8_unprefixed",
          "mlir::DenseI8ArrayAttr",
          "int8_t",
          "i8",
          8,
          False,
      ),
  )
  def test_get_dense_array_attr_spec(
      self,
      cpp_type,
      expected_elem_cpp,
      expected_mlir_elem,
      expected_bits,
      expected_is_float,
  ):
    spec = utils.get_dense_array_attr_spec(cpp_type)
    self.assertIsNotNone(spec)
    assert spec is not None
    self.assertEqual(spec.element_cpp_type, expected_elem_cpp)
    self.assertEqual(spec.mlir_element_type, expected_mlir_elem)
    self.assertEqual(spec.int_bit_width, expected_bits)
    self.assertEqual(spec.is_float, expected_is_float)

  @parameterized.named_parameters(
      ("array_attr", "::mlir::ArrayAttr"),
      ("empty", ""),
      ("unknown_dense", "mlir::DenseI128ArrayAttr"),
  )
  def test_get_dense_array_attr_spec_unknown_returns_none(self, cpp_type):
    self.assertIsNone(utils.get_dense_array_attr_spec(cpp_type))


class GetResourceFilenameTest(absltest.TestCase):
  """Tests for `utils.get_resource_filename`."""

  def test_resolves_workspace_relative_path(self):
    resolved = utils.get_resource_filename("LICENSE")
    self.assertTrue(os.path.isfile(resolved), resolved)
    with open(resolved, "r", encoding="utf-8") as f:
      self.assertIn("Apache License", f.read())

  def test_missing_resource_raises_os_error(self):
    with self.assertRaises(OSError):
      utils.get_resource_filename("clover/nonexistent_file.txt")


class CliHelpersTest(absltest.TestCase):
  """Tests for CLI path resolution and key-flag registration helpers."""

  def test_resolve_cli_path_checks_build_working_directory(self):
    tmpdir = self.create_tempdir().full_path
    other_dir = self.create_tempdir().full_path
    rel = "sub/input.clover"
    full = os.path.join(tmpdir, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
      f.write("# user copy\n")
    shadow = os.path.join(other_dir, rel)
    os.makedirs(os.path.dirname(shadow), exist_ok=True)
    with open(shadow, "w", encoding="utf-8") as f:
      f.write("# runfiles copy\n")
    prev_cwd = os.getcwd()
    try:
      os.chdir(other_dir)
      with mock.patch.dict(
          os.environ, {"BUILD_WORKING_DIRECTORY": tmpdir}, clear=False
      ):
        # BUILD_WORKING_DIRECTORY takes precedence over a same-named cwd file.
        self.assertEqual(utils.resolve_cli_path(rel), full)
        self.assertEqual(utils.resolve_cli_path(full), full)
        self.assertEqual(
            utils.resolve_cli_path("does_not_exist.clover"),
            "does_not_exist.clover",
        )
    finally:
      os.chdir(prev_cwd)

  def test_resolve_cli_output_path_joins_build_working_directory(self):
    with mock.patch.dict(
        os.environ, {"BUILD_WORKING_DIRECTORY": "/tmp/user_cwd"}, clear=False
    ):
      self.assertEqual(
          utils.resolve_cli_output_path("out/foo.cc"),
          "/tmp/user_cwd/out/foo.cc",
      )
      self.assertEqual(
          utils.resolve_cli_output_path("/abs/foo.cc"), "/abs/foo.cc"
      )
    with mock.patch.dict(os.environ, {}, clear=True):
      self.assertEqual(
          utils.resolve_cli_output_path("out/foo.cc"), "out/foo.cc"
      )

  def test_register_main_key_flags_exposes_flags_in_main_module_help(self):
    fv = flags.FlagValues()
    flags.DEFINE_string(
        "sample_flag", "x", "help text", module_name="some_lib", flag_values=fv
    )
    with mock.patch.object(sys, "argv", ["my_entrypoint.py"]):
      self.assertNotIn("--sample_flag", fv.main_module_help())
      utils.register_main_key_flags(["sample_flag"], fv)
      self.assertIn("--sample_flag", fv.main_module_help())


class NormalizeCppNamespaceTest(parameterized.TestCase):
  """Tests for `utils` constants and `normalize_cpp_namespace`."""

  def test_int64_constants_and_dynamic_dim(self):
    """Verifies shared 64-bit signed integer bounds and `DYNAMIC_DIM`."""
    self.assertEqual(utils.INT64_MIN, -(1 << 63))
    self.assertEqual(utils.INT64_MAX, (1 << 63) - 1)
    self.assertEqual(utils.DYNAMIC_DIM, utils.INT64_MIN)

  @parameterized.named_parameters(
      ("empty", "", ""),
      ("global_qualified", "::mlir::TFL", "mlir::TFL"),
      ("none", None, ""),
      ("unqualified", "mlir::TFL", "mlir::TFL"),
      ("whitespace", "  ::mlir::TFL ", "mlir::TFL"),
  )
  def test_normalizes(self, cpp_namespace, expected):
    self.assertEqual(utils.normalize_cpp_namespace(cpp_namespace), expected)

  @parameterized.named_parameters(
      ("single_colon", ":mlir"),
      ("triple_colon", ":::mlir"),
  )
  def test_rejects_malformed(self, cpp_namespace):
    with self.assertRaisesRegex(ValueError, "Malformed C\\+\\+ namespace"):
      utils.normalize_cpp_namespace(cpp_namespace)


class ValidateIncludeHeaderTest(absltest.TestCase):
  """Tests for `utils.validate_include_header`."""

  def test_validate_include_header(self):
    utils.validate_include_header("pkg/ops.h", "--op_header")
    utils.validate_include_header(
        "clover/testing/differential/diff_harness.h",
        "--harness_header",
    )
    for bad in (
        "",
        "/abs/path.h",
        "../escape.h",
        "a/../b.h",
        'foo.h"\n#include "evil.h',
        "foo\\bar.h",
        "foo<bar>.h",
        "foo\x00bar.h",
    ):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          utils.validate_include_header(bad, "--test_header")


if __name__ == "__main__":
  absltest.main()
