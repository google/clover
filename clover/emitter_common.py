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

"""Common functionality for emitters."""

import os
from typing import Any, Callable

from mlir import ir

_INVALID_FILENAMES = frozenset(('', '-', '<unknown>', '<string>'))

# The name of the attribute that stores the visitor method names in the
# visitor class.
VISITOR_HANDLER_ATTR = 'visitor_op_names'


def register_visitor(op_name: str):
  """Decorator to register a visitor method for an MLIR Op.

  This decorator can be applied to a function to mark it as a visitor method for
  the given MLIR Op. The decorator stores the op name in the function's
  metadata.

  For example:

    @register_visitor('clover.call')
    def visit_call(self, op: ir.Operation):
      ...

  This would register the `visit_call` function as the visitor method for the
  'clover.call' Op in a `visitor_op_names` attribute of the enclosing class.

  Args:
    op_name: The name of the MLIR Op to register the visitor method for.

  Returns:
    A decorator function that can be applied to a visitor method.
  """

  def decorator(visitor_fn):
    if not hasattr(visitor_fn, VISITOR_HANDLER_ATTR):
      visitor_fn.visitor_op_names = []

    visitor_fn.visitor_op_names.append(op_name)
    return visitor_fn

  return decorator


def assign_handlers(obj) -> dict[str, Callable[..., Any]]:
  """Class decorator to assign visitor methods to their handler functions.

  To be used in tandem with register_visitor above; they both key off of
  `visitor_op_names`.

  Args:
    obj: The object to assign handlers for.

  Returns:
    A dictionary of MLIR Op names to their handler functions.
  """

  handlers = {}
  for attr_name in dir(obj):
    attr = getattr(obj, attr_name)
    if hasattr(attr, VISITOR_HANDLER_ATTR):
      for op_name in attr.visitor_op_names:
        handlers[op_name] = attr
  return handlers


def _extract_file_line_col(loc: Any) -> tuple[str, int, int] | None:
  """Extracts `(basename, line, col)` from a `FileLineColLoc`, if valid."""
  if isinstance(loc, ir.FileLineColLoc) or (
      hasattr(loc, 'filename') and hasattr(loc, 'start_line')
  ):
    basename = os.path.basename(loc.filename)
    line = loc.start_line
    col = max(0, getattr(loc, 'start_col', 0))
    if line > 0 and basename not in _INVALID_FILENAMES:
      return (basename, line, col)
  return None


def extract_location_info(
    loc: Any,
) -> tuple[str, int, int, str | None] | None:
  """Extracts `(basename, line, col, snippet)` from an MLIR location.

  Unwraps `NameLoc`, `FusedLoc`, and `CallSiteLoc` while filtering placeholder
  filenames (`''`, `'-'`, `'<unknown>'`, `'<string>'`). Prefers a location that
  carries a `NameLoc` snippet when multiple locations are fused.

  Args:
    loc: The MLIR location to inspect.

  Returns:
    `(basename, line, col, snippet)` or `None`.
  """
  if loc is None:
    return None
  if isinstance(loc, ir.NameLoc):
    child = loc.child_loc
    file_loc = _extract_file_line_col(child)
    if file_loc is not None:
      return (*file_loc, loc.name_str or None)
    return extract_location_info(child)
  if isinstance(loc, ir.FusedLoc):
    fallback: tuple[str, int, int, str | None] | None = None
    for sub in loc.locations:
      res = extract_location_info(sub)
      if res is not None:
        if res[3] is not None:
          return res
        if fallback is None:
          fallback = res
    return fallback
  if isinstance(loc, ir.CallSiteLoc):
    return extract_location_info(loc.callee) or extract_location_info(
        loc.caller
    )
  file_loc = _extract_file_line_col(loc)
  if file_loc is not None:
    return (*file_loc, None)
  return None
