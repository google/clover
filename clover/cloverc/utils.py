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

"""Helper functions for the CloverC compiler that don't fit anywhere else."""

import re


def normalize_source_path(path: str) -> str:
  """Normalizes a source file path by stripping runfiles or sandbox prefixes."""
  # Build actions use `<bin>.runfiles/<ws>/...`; remote test actions may
  # mount the runfiles root at `/build/work/<hash>/<ws>/runfiles/<ws>/...`.
  path = re.sub(
      r'^(?:/build/work/[^/]+/[^/]+/runfiles|(?:.*/)?[^/]+\.runfiles)/[^/]+/',
      '',
      path,
  )
  path = re.sub(
      r'^.*?(?:[a-z]+-out/[^/]+/(?:bin|genfiles)/)',
      '',
      path,
  )
  for pfx in ('__main__/', '_main/'):
    path = path.removeprefix(pfx)
  return path

