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

"""Clover dialect Python integration and registration."""

from mlir import ir
from mlir.dialects import builtin  # pylint: disable=unused-import
from mlir.dialects import func  # pylint: disable=unused-import
from mlir.dialects import scf  # pylint: disable=unused-import
from mlir.dialects._ods_common import _cext

from clover import _clover_ext

# MLIR's Python bindings look up a Python module for a dialect (e.g.,
# `mlir.dialects.builtin`) every time they wrap one of its ops, types, or
# attributes. They cache only successful lookups, so a missing module costs a
# failed import, which searches `sys.path`, on every wrap. That can make
# Clover tools take minutes instead of seconds. To keep every lookup
# succeeding:
#   - The `builtin`, `func`, and `scf` imports above make sure the upstream
#     dialect modules used in Clover IR are present.
#   - This search prefix lets the `clover` lookup find `dialects/clover.py`.
_cext.globals.append_dialect_search_prefix("clover.dialects")


def register_dialect(
    context: ir.Context | None = None, load: bool = True
) -> None:
  """Registers the Clover dialect into the specified (or current) MLIR Context."""
  if context is None:
    context = ir.Context.current
  _clover_ext.register_dialect(context, load)


def register_upstream_dialects(context: ir.Context | None = None) -> None:
  """Registers and loads the upstream dialects used in Clover IR.

  Registers `arith`, `func`, and `scf` (the same set `clover-opt` registers) so
  their ops are verified rather than treated as unregistered.

  Args:
    context: The MLIR context to register into; defaults to the current one.
  """
  if context is None:
    context = ir.Context.current
  _clover_ext.register_upstream_dialects(context)
