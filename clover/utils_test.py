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

from absl.testing import absltest
from absl.testing import parameterized
from clover import utils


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


if __name__ == "__main__":
  absltest.main()
