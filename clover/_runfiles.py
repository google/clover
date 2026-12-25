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

"""Open-source Bazel runfiles lookup helper for `clover.utils`."""

import os

from python.runfiles import runfiles


def _validate_resource_path(path: str) -> None:
  """Rejects absolute, traversal, backslash, or NUL resource paths."""
  if (
      not path
      or os.path.isabs(path)
      or path.startswith('/')
      or '\\' in path
      or '\0' in path
      or '..' in path.split('/')
  ):
    raise ValueError(f'Invalid resource path: {path!r}')


def get_resource_filename(path: str, *, include_main_repo: bool = False) -> str:
  """Returns the filesystem path for a workspace-relative runfile or resource.

  Args:
    path: Relative runfiles resource path.
    include_main_repo: When True, also checks `_main/{path}` after Clover's own
      repository when Clover is consumed as an external Bzlmod repo. Leave False
      for Clover-internal resources so consumer files cannot shadow them.
  """
  _validate_resource_path(path)
  r = runfiles.Create()
  if r is not None:
    try:
      repo = r.CurrentRepository() or '_main'
    except ValueError:
      repo = '_main'
    if repo != '_main' and include_main_repo:
      candidates = (f'{repo}/{path}', f'_main/{path}', path)
    else:
      candidates = (f'{repo}/{path}', path)
    for candidate in candidates:
      resolved = r.Rlocation(candidate)
      if resolved and os.path.exists(resolved):
        return resolved
  raise FileNotFoundError(f'Resource not found: {path}')
