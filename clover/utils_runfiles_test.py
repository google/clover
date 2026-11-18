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

"""Unit tests for open-source Bazel runfiles resolution in `utils_runfiles`."""

import os
import tempfile
from unittest import mock

from absl.testing import absltest
from clover import utils_runfiles


class UtilsRunfilesTest(absltest.TestCase):
  """Unit tests for `utils_runfiles.get_resource_filename`."""

  def test_resolves_repo_qualified_path(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      target = os.path.join(tmpdir, "foo.txt")
      with open(target, "w", encoding="utf-8") as fp:
        fp.write("ok\n")
      fake_runfiles = mock.MagicMock()
      fake_runfiles.CurrentRepository.return_value = "clover+"
      fake_runfiles.Rlocation.side_effect = (
          lambda p: target if p == "clover+/clover/foo.txt" else None
      )
      with mock.patch.object(
          utils_runfiles.runfiles, "Create", return_value=fake_runfiles
      ):
        self.assertEqual(
            utils_runfiles.get_resource_filename("clover/foo.txt"), target
        )
      fake_runfiles.Rlocation.assert_called_once_with("clover+/clover/foo.txt")

  def test_empty_current_repository_falls_back_to_main(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      target = os.path.join(tmpdir, "foo.txt")
      with open(target, "w", encoding="utf-8") as fp:
        fp.write("ok\n")
      fake_runfiles = mock.MagicMock()
      fake_runfiles.CurrentRepository.return_value = ""
      fake_runfiles.Rlocation.side_effect = (
          lambda p: target if p == "_main/clover/foo.txt" else None
      )
      with mock.patch.object(
          utils_runfiles.runfiles, "Create", return_value=fake_runfiles
      ):
        self.assertEqual(
            utils_runfiles.get_resource_filename("clover/foo.txt"), target
        )

  def test_current_repository_value_error_falls_back_to_main(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      target = os.path.join(tmpdir, "foo.txt")
      with open(target, "w", encoding="utf-8") as fp:
        fp.write("ok\n")
      fake_runfiles = mock.MagicMock()
      fake_runfiles.CurrentRepository.side_effect = ValueError(
          "caller does not lie under the runfiles root"
      )
      fake_runfiles.Rlocation.side_effect = (
          lambda p: target if p == "_main/clover/foo.txt" else None
      )
      with mock.patch.object(
          utils_runfiles.runfiles, "Create", return_value=fake_runfiles
      ):
        self.assertEqual(
            utils_runfiles.get_resource_filename("clover/foo.txt"), target
        )

  def test_falls_back_to_apparent_external_repo_path(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      target = os.path.join(tmpdir, "mlir-translate")
      with open(target, "w", encoding="utf-8") as fp:
        fp.write("#!/bin/sh\n")
      fake_runfiles = mock.MagicMock()
      fake_runfiles.CurrentRepository.return_value = ""
      fake_runfiles.Rlocation.side_effect = (
          lambda p: target if p == "llvm-project/mlir/mlir-translate" else None
      )
      with mock.patch.object(
          utils_runfiles.runfiles, "Create", return_value=fake_runfiles
      ):
        self.assertEqual(
            utils_runfiles.get_resource_filename(
                "llvm-project/mlir/mlir-translate"
            ),
            target,
        )

  def test_create_returns_none_raises_file_not_found(self):
    with mock.patch.object(
        utils_runfiles.runfiles, "Create", return_value=None
    ):
      with self.assertRaises(FileNotFoundError):
        utils_runfiles.get_resource_filename("clover/missing.txt")

  def test_missing_file_on_disk_raises_file_not_found(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      missing_target = os.path.join(tmpdir, "does_not_exist.txt")
      fake_runfiles = mock.MagicMock()
      fake_runfiles.CurrentRepository.return_value = "_main"
      fake_runfiles.Rlocation.return_value = missing_target
      with mock.patch.object(
          utils_runfiles.runfiles, "Create", return_value=fake_runfiles
      ):
        with self.assertRaises(FileNotFoundError):
          utils_runfiles.get_resource_filename("clover/missing.txt")


if __name__ == "__main__":
  absltest.main()
