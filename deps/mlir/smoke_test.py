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

"""Smoke tests for the MLIR Python bindings and shared CAPI dynamic linkage."""

import unittest

from mlir import ir
from mlir import passmanager
from mlir._mlir_libs import _mlirRegisterEverything
from mlir.dialects import arith
from mlir.dialects import builtin
from mlir.dialects import emitc
from mlir.dialects import func
from mlir.dialects import scf

_MODULE_ASM = """\
module {
  emitc.verbatim "// emitc check"
  func.func @add_twice(%x: i32, %cond: i1) -> i32 {
    %sum1 = arith.addi %x, %x : i32
    %sum2 = arith.addi %x, %x : i32
    %res = scf.if %cond -> (i32) {
      scf.yield %sum1 : i32
    } else {
      scf.yield %sum2 : i32
    }
    return %res : i32
  }
}
"""


class MlirBindingsSmokeTest(unittest.TestCase):
  """Verifies MLIR Python imports, dialect registration, and pass execution."""

  def test_dialects_and_pass_manager_share_type_ids(self):
    """Checks DialectRegistry registration and CSE pass execution."""
    ctx = ir.Context()
    registry = ir.DialectRegistry()
    _mlirRegisterEverything.register_dialects(registry)
    ctx.append_dialect_registry(registry)
    ctx.load_all_available_dialects()

    opaque_int = ir.Type.parse('!emitc.opaque<"int">', context=ctx)
    self.assertEqual(str(opaque_int), '!emitc.opaque<"int">')

    module = ir.Module.parse(_MODULE_ASM, context=ctx)
    self.assertIsInstance(module.operation.opview, builtin.ModuleOp)
    top_ops = list(module.body.operations)
    self.assertIsInstance(top_ops[0], emitc.VerbatimOp)
    self.assertIsInstance(top_ops[1], func.FuncOp)

    func_ops = list(top_ops[1].entry_block.operations)
    self.assertIsInstance(func_ops[0], arith.AddIOp)
    self.assertIsInstance(func_ops[2], scf.IfOp)
    self.assertEqual(str(module).count("arith.addi"), 2)

    pm = passmanager.PassManager.parse("builtin.module(cse)", context=ctx)
    pm.run(module.operation)
    self.assertEqual(str(module).count("arith.addi"), 1)


if __name__ == "__main__":
  unittest.main()
