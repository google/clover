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

"""Proxy wrappers and monkey-patches for Z3 sort and expr members.

This module intercepts attribute access on Z3 Sorts and Expressions to support
transparent member access (e.g. enum constants and struct fields) while
avoiding naming collisions in Z3 (such as the 'name' field collision).
"""

from typing import Any

import z3

# A global mapping of Z3 sorts to their members/fields.
_SORT_MEMBERS_REGISTRY: dict[z3.SortRef, dict[str, Any]] = {}


def register_sort_members(sort: z3.SortRef, members: dict[str, Any]):
  """Registers the members dictionary for a given Z3 sort."""
  _SORT_MEMBERS_REGISTRY[sort] = members


class CloverSortMembersProxy:
  """Wraps a z3.SortRef to provide attribute-style access to its members.

  This proxy allows accessing members (such as enum constants or struct
  accessors) of a Z3 sort via a global registry, mapping clean names (e.g.,
  'shape') to their corresponding internal Z3 symbols.
  """

  def __init__(self, sort: z3.SortRef):
    self._sort = sort

  def __getattr__(self, name: str) -> Any:
    if self._sort in _SORT_MEMBERS_REGISTRY:
      members = _SORT_MEMBERS_REGISTRY[self._sort]
      if name in members:
        return members[name]
    raise AttributeError(f"Member '{name}' not found on sort {self._sort}")


class CloverMembersProxy:
  """Wraps a z3.ExprRef and delegates attribute access to its sort's members.

  This proxy wraps a Z3 expression (value) and dynamically delegates attribute
  access to the accessor functions of its sort's member proxy, automatically
  applying them to the wrapped value (e.g., mapping `val.members.shape` to
  `accessor(val)`).
  """

  def __init__(self, val: z3.ExprRef):
    self._val = val

  def __getattr__(self, name: str) -> z3.ExprRef:
    accessor = getattr(self._val.sort().members, name)
    return accessor(self._val)


# Apply monkeypatches at module scope to intercept attribute access.
z3.SortRef.members = property(CloverSortMembersProxy)
z3.ExprRef.members = property(CloverMembersProxy)
