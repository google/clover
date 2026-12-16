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


def get_resource_filename(path: str) -> str:
  """Returns the filesystem path for a workspace-relative runfile or resource."""
  r = runfiles.Create()
  if r is not None:
    try:
      repo = r.CurrentRepository() or '_main'
    except ValueError:
      repo = '_main'
    for candidate in (f'{repo}/{path}', path):
      resolved = r.Rlocation(candidate)
      if resolved and os.path.exists(resolved):
        return resolved
  raise FileNotFoundError(f'Resource not found: {path}')
