#!/usr/bin/env python3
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

"""Tests that all Clover source files carry the required SPDX license header."""

import os

from absl.testing import absltest

SPDX_MARKER = "SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception"
COPYRIGHT_MARKER = "Copyright 2026 The Clover authors"

CHECK_EXTENSIONS = frozenset(
    {".bzl", ".cc", ".clover", ".h", ".mlir", ".py", ".sh", ".td"}
)
CHECK_FILENAMES = frozenset({"BUILD"})


def find_clover_root() -> str:
  """Locates the root directory of the Clover source or runfiles tree."""
  here = os.path.dirname(os.path.abspath(__file__))
  if os.path.isdir(here):
    return here

  test_srcdir = os.environ.get("TEST_SRCDIR", "")
  test_workspace = os.environ.get("TEST_WORKSPACE", "_main")
  if test_srcdir:
    for rel in ("clover", ""):
      candidate = os.path.join(test_srcdir, test_workspace, rel)
      if os.path.isfile(os.path.join(candidate, "license_header_test.py")):
        return candidate

  raise RuntimeError("Could not locate Clover root directory.")


def has_license_header(text: str) -> bool:
  """Returns True if `text` has the Copyright and SPDX header in top comments."""
  head_comments = [
      line
      for line in text.splitlines()[:25]
      if line.lstrip().startswith(("#", "//"))
  ]
  header_text = "\n".join(head_comments)
  return SPDX_MARKER in header_text and COPYRIGHT_MARKER in header_text


def scan_clover_root(clover_root: str) -> tuple[list[str], int, int]:
  """Scans `clover_root` and returns `(missing_headers, total_checked, builds)`.

  Skips hidden directories, caches, internal-only `leakr/`, and `rules_python`
  synthesized runfiles artifacts (`*.venv` trees, `*_stage2_bootstrap.py`
  entrypoints, and empty `__init__.py` markers).

  Args:
    clover_root: Root directory of the Clover source or runfiles tree to scan.

  Returns:
    A 3-tuple of `(missing_header_relpaths, total_checked_files,
    checked_build_files)`.
  """
  missing_header = []
  checked_builds = 0
  total_checked = 0

  for dirpath, dirnames, filenames in os.walk(clover_root):
    # Skip internal-only leakr/ config, hidden dirs, caches, and rules_python
    # runfiles virtualenvs.
    dirnames[:] = [
        d
        for d in dirnames
        if not d.startswith(".")
        and not d.endswith(".venv")
        and d not in ("__pycache__", "leakr")
    ]

    for f in filenames:
      base = os.path.basename(f)
      _, ext = os.path.splitext(f)
      path = os.path.join(dirpath, f)

      # Skip synthesized runfiles __init__.py markers and rules_python stage2
      # bootstrap scripts.
      if f == "__init__.py" and os.path.getsize(path) == 0:
        continue
      if f.endswith("_stage2_bootstrap.py"):
        continue

      if base in CHECK_FILENAMES or ext in CHECK_EXTENSIONS:
        total_checked += 1
        if base == "BUILD":
          checked_builds += 1
        with open(path, "r", encoding="utf-8", errors="ignore") as fp:
          content = fp.read()

        if not has_license_header(content):
          rel = os.path.relpath(path, clover_root).replace(os.sep, "/")
          missing_header.append(rel)

  return missing_header, total_checked, checked_builds


class LicenseHeaderTest(absltest.TestCase):

  def test_has_license_header_rejects_body_only_literals(self):
    no_header = (
        "#!/usr/bin/env python3\n"
        '"""Docstring without comment license header."""\n'
        f'A = "{COPYRIGHT_MARKER}"\n'
        f'B = "{SPDX_MARKER}"\n'
    )
    self.assertFalse(has_license_header(no_header))

    with_py_header = f"# {COPYRIGHT_MARKER}\n# {SPDX_MARKER}\n\nx = 1\n"
    self.assertTrue(has_license_header(with_py_header))

    with_cc_header = f"// {COPYRIGHT_MARKER}\n// {SPDX_MARKER}\n\nint x = 1;\n"
    self.assertTrue(has_license_header(with_cc_header))

  def test_scan_skips_synthesized_runfiles_artifacts(self):
    header = f"# {COPYRIGHT_MARKER}\n# {SPDX_MARKER}\n"
    root = self.create_tempdir()
    root.create_file("BUILD", content=header)
    root.create_file("valid.py", content=f"{header}\nx = 1\n")
    root.create_file("missing.py", content="x = 2\n")
    root.create_file("__init__.py", content="")
    root.create_file(
        "_license_header_test_stage2_bootstrap.py",
        content="# synthesized stage2 bootstrap without SPDX\n",
    )
    root.create_file(
        "_license_header_test.venv/lib/python3.12/_bazel_site_init.py",
        content="# synthesized venv helper without SPDX\n",
    )

    missing, total_checked, checked_builds = scan_clover_root(root.full_path)
    self.assertEqual(missing, ["missing.py"])
    self.assertEqual(total_checked, 3)
    self.assertEqual(checked_builds, 1)

  def test_all_files_have_spdx_header(self):
    clover_root = find_clover_root()
    self.assertTrue(
        os.path.isdir(clover_root), f"Directory not found: {clover_root}"
    )

    missing_header, total_checked, checked_builds = scan_clover_root(
        clover_root
    )
    sibling_examples = os.path.join(os.path.dirname(clover_root), "examples")
    if not os.path.isdir(os.path.join(clover_root, "examples")) and (
        os.path.isdir(sibling_examples)
    ):
      ex_missing, ex_total, ex_builds = scan_clover_root(sibling_examples)
      missing_header.extend(f"../examples/{rel}" for rel in ex_missing)
      total_checked += ex_total
      checked_builds += ex_builds

    self.assertGreater(total_checked, 0, "No source files were checked!")
    self.assertGreater(checked_builds, 0, "No BUILD files were checked!")
    self.assertEqual(
        missing_header,
        [],
        f"The following {len(missing_header)} files under {clover_root} are"
        " missing the required SPDX license header:\n"
        + "\n".join(f"  - {f}" for f in sorted(missing_header)),
    )


if __name__ == "__main__":
  absltest.main()
