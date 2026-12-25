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
from clover import floating_point as fp
from clover import types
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

  def test_register_upstream_dialects_registers_and_verifies(self):
    """`arith`, `func`, and `scf` are registered, loaded, and verified."""
    ctx = ir.Context()
    for op_name in ("arith.addi", "func.func", "scf.if"):
      with self.subTest(op_name=op_name, registered=False):
        self.assertFalse(ctx.is_registered_operation(op_name))

    clover_dialect.register_upstream_dialects(ctx)
    for op_name in ("arith.addi", "func.func", "scf.if"):
      with self.subTest(op_name=op_name, registered=True):
        self.assertTrue(ctx.is_registered_operation(op_name))

    valid_ir = """
    func.func @f(%c: i1, %a: i32) -> i32 {
      %0 = scf.if %c -> (i32) {
        %1 = arith.addi %a, %a : i32
        scf.yield %1 : i32
      } else {
        scf.yield %a : i32
      }
      return %0 : i32
    }
    """
    self.assertTrue(ir.Module.parse(valid_ir, ctx).operation.verify())

    # `scf.yield` must yield the `scf.if` result types, so its verifier runs.
    invalid_ir = """
    func.func @f(%c: i1, %a: i32, %b: i64) -> i32 {
      %0 = scf.if %c -> (i32) {
        scf.yield %b : i64
      } else {
        scf.yield %a : i32
      }
      return %0 : i32
    }
    """
    with self.assertRaises(ir.MLIRError):
      ir.Module.parse(invalid_ir, ctx)

  def test_value_type_with_registered_dialect(self):
    """Python `ValueType.to_mlir_type()` matches the registered C++ verifier."""
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    cases = (
        (types.ValueType(types.BoolType()), types.ValueType(types.BoolType())),
        (
            types.ValueType(types.IntegerType(64, signed=True)),
            types.ValueType(types.IntegerType(64, signed=True)),
        ),
        (
            types.ValueType(types.FloatType(fp.FloatFormat.F32)),
            types.ValueType(types.FloatType(fp.FloatFormat.F32)),
        ),
        (
            types.ValueType(
                types.ComplexType(types.FloatType(fp.FloatFormat.F32))
            ),
            types.ValueType(
                types.ComplexType(types.FloatType(fp.FloatFormat.F32))
            ),
        ),
        (
            types.ValueType(types.IntegerType()),
            types.ValueType(types.AnyType()),
        ),
        (
            types.ValueType(types.FloatType(None)),
            types.ValueType(types.AnyType()),
        ),
        (
            types.ValueType(types.ComplexType()),
            types.ValueType(types.AnyType()),
        ),
        (
            types.ValueType(types.QuantizedType()),
            types.ValueType(types.QuantizedType()),
        ),
        (
            types.ValueType(types.RuntimeType()),
            types.ValueType(types.RuntimeType()),
        ),
        (types.ValueType(types.AnyType()), types.ValueType(types.AnyType())),
        (
            types.ValueType(types.StringType()),
            types.ValueType(types.StringType()),
        ),
        (
            types.ValueType(types.StructType("tensor")),
            types.ValueType(types.TypeRef("tensor")),
        ),
        (
            types.OptionalType(types.ValueType(types.BoolType())),
            types.OptionalType(types.ValueType(types.BoolType())),
        ),
    )
    with ctx:
      for clover_type, expected_parsed in cases:
        with self.subTest(clover_type=clover_type):
          mlir_type = clover_type.to_mlir_type()
          self.assertEqual(
              types.parse_clover_type(str(mlir_type)), expected_parsed
          )
      for bad_str in (
          "!clover.value<index>",
          "!clover.value<tensor<4xf32>>",
          "!clover.value<i0>",
          "!clover.value<!clover.none>",
          "!clover.value<!clover.clover_type<TYPE_META>>",
      ):
        with self.subTest(bad_str=bad_str):
          with self.assertRaises(ir.MLIRError):
            ir.Type.parse(bad_str)


if __name__ == "__main__":
  absltest.main()
