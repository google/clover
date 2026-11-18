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

"""Tests for Clover dialect Python registration."""

from absl.testing import absltest
from clover import _clover_ext
from clover import clover_dialect
from mlir import ir
from mlir.dialects._ods_common import _cext


class CloverDialectTest(absltest.TestCase):

  def test_dialect_module_lookups_succeed(self):
    # MLIR's bindings cache only successful dialect-module lookups; a failing
    # lookup is retried (as a slow failed import) every time an op, type, or
    # attribute of that dialect is wrapped.
    for dialect in ("builtin", "clover", "func", "scf"):
      with self.subTest(dialect=dialect):
        self.assertTrue(_cext.globals._check_dialect_module_loaded(dialect))

  def test_register_dialect(self):
    ctx = ir.Context()
    self.assertFalse(hasattr(ctx.dialects, "clover"))
    clover_dialect.register_dialect(ctx)
    self.assertTrue(hasattr(ctx.dialects, "clover"))

  def test_clover_ext_registers_verifies_and_prints_op(self):
    ctx = ir.Context()
    _clover_ext.register_dialect(ctx)
    module = ir.Module.parse(
        "module { clover.declare_builtin_type @ui16 }", ctx
    )
    self.assertTrue(module.operation.verify())
    self.assertIn("clover.declare_builtin_type @ui16", str(module))

  def test_parse_custom_assembly_format(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    custom_ir = """
    module {
      clover.declare_builtin_type @ui16
    }
    """
    module = ir.Module.parse(custom_ir, ctx)
    self.assertIsNotNone(module)

  def test_parse_custom_assembly_format_unregistered_fails(self):
    ctx = ir.Context()
    custom_ir = """
    module {
      clover.declare_builtin_type @ui16
    }
    """
    with self.assertRaises(ir.MLIRError):
      ir.Module.parse(custom_ir, ctx)


if __name__ == "__main__":
  absltest.main()
