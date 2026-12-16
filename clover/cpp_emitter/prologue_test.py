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

"""Unit tests for `cpp_emitter/prologue.py`."""

from absl.testing import absltest
from mlir import ir
from mlir.dialects import emitc  # pylint: disable=unused-import
from mlir.dialects import func

from clover import clover_dialect
from clover import types as types_mod
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import prologue


class PrologueTest(absltest.TestCase):
  """Tests for verifier prologue snippet helpers in `prologue.py`."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.load_all_available_dialects()
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())
    self.module = ir.Module.create()
    with ir.InsertionPoint(self.module.body):
      func_type = ir.FunctionType.get([], [])
      self.func_op = func.FuncOp('test_fn', func_type)
      self.block = self.func_op.add_entry_block()

  def _make_val(self, type_str: str = 'i32') -> ir.Value:
    with ir.InsertionPoint.at_block_begin(self.block):
      return emitc_utils.declare_emitc_var(ir.Type.parse(type_str))

  def _verify_module(self):
    with ir.InsertionPoint(self.block):
      func.ReturnOp([])
    self.assertTrue(self.module.operation.verify())

  def test_attr_constraint_check_int_array_attrs(self):
    class DummyEmitter:
      default_namespace = 'test'
      target_namespace = 'test'
      symbol_to_namespace = {}
      dialect_to_namespace = {}

    emitter = DummyEmitter()
    i64_list = types_mod.ListType(types_mod.IntegerType(width=64, signed=None))
    si32_list = types_mod.ListType(types_mod.IntegerType(width=32, signed=True))

    with self.subTest('array_attr'):
      self.assertEqual(
          prologue._attr_constraint_check(
              emitter,
              {'cpp_type': '::mlir::ArrayAttr', 'type': i64_list},
              '*tblgen_perm',
          ),
          (
              (
                  'llvm::isa<mlir::ArrayAttr>(*tblgen_perm) &&'
                  ' llvm::all_of(llvm::cast<mlir::ArrayAttr>(*tblgen_perm),'
                  ' [](mlir::Attribute element) {{ return element &&'
                  ' llvm::isa<mlir::IntegerAttr>(element) &&'
                  ' llvm::cast<mlir::IntegerAttr>(element).getType()'
                  '.isSignlessInteger(64); })'
              ),
              '64-bit integer array attribute',
          ),
      )
    with self.subTest('optional_signed_array_attr_with_summary'):
      check = prologue._attr_constraint_check(
          emitter,
          {
              'cpp_type': '::mlir::ArrayAttr',
              'summary': 'custom summary',
              'type': types_mod.OptionalType(si32_list),
          },
          '*tblgen_opt',
      )
      assert check is not None
      cond, summary = check
      self.assertIn('.isSignedInteger(32)', cond)
      self.assertEqual(summary, 'custom summary')
    with self.subTest('dense_array_attr'):
      self.assertEqual(
          prologue._attr_constraint_check(
              emitter,
              {'cpp_type': '::mlir::DenseI64ArrayAttr', 'type': i64_list},
              '*tblgen_strides',
          ),
          (
              'llvm::isa<mlir::DenseI64ArrayAttr>(*tblgen_strides)',
              'i64 dense array attribute',
          ),
      )
    with self.subTest('dense_bool_array_attr'):
      self.assertEqual(
          prologue._attr_constraint_check(
              emitter,
              {
                  'cpp_type': '::mlir::DenseBoolArrayAttr',
                  'type': types_mod.ListType(types_mod.BoolType()),
              },
              '*tblgen_flags',
          ),
          (
              'llvm::isa<mlir::DenseBoolArrayAttr>(*tblgen_flags)',
              'i1 dense array attribute',
          ),
      )
    with self.subTest('dense_float_array_attrs'):
      self.assertEqual(
          prologue._attr_constraint_check(
              emitter,
              {
                  'cpp_type': '::mlir::DenseF32ArrayAttr',
                  'type': types_mod.ListType(types_mod.FloatType.parse('f32')),
              },
              '*tblgen_scales',
          ),
          (
              'llvm::isa<mlir::DenseF32ArrayAttr>(*tblgen_scales)',
              'f32 dense array attribute',
          ),
      )
      self.assertEqual(
          prologue._attr_constraint_check(
              emitter,
              {
                  'cpp_type': '::mlir::DenseF64ArrayAttr',
                  'type': types_mod.OptionalType(
                      types_mod.ListType(types_mod.FloatType.parse('f64'))
                  ),
              },
              '*tblgen_weights',
          ),
          (
              'llvm::isa<mlir::DenseF64ArrayAttr>(*tblgen_weights)',
              'f64 dense array attribute',
          ),
      )

  def test_attr_constraint_check(self):
    class DummyEmitter:
      default_namespace = 'test'
      target_namespace = 'test'
      symbol_to_namespace = {}
      dialect_to_namespace = {}

    emitter = DummyEmitter()

    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.BoolType()},
            '*tblgen_flag',
        ),
        ('llvm::isa<mlir::BoolAttr>(*tblgen_flag)', 'boolean attribute'),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.IntegerType(width=32, signed=None)},
            '*tblgen_axis',
        ),
        (
            (
                'llvm::isa<mlir::IntegerAttr>(*tblgen_axis) &&'
                ' llvm::cast<mlir::IntegerAttr>(*tblgen_axis).getType().isSignlessInteger(32)'
            ),
            '32-bit signless integer attribute',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {
                'summary': 'custom signed summary',
                'type': types_mod.IntegerType(width=64, signed=True),
            },
            '*tblgen_pos',
        ),
        (
            (
                'llvm::isa<mlir::IntegerAttr>(*tblgen_pos) &&'
                ' llvm::cast<mlir::IntegerAttr>(*tblgen_pos).getType().isSignedInteger(64)'
            ),
            'custom signed summary',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.IntegerType(width=16, signed=False)},
            '*tblgen_u',
        ),
        (
            (
                'llvm::isa<mlir::IntegerAttr>(*tblgen_u) &&'
                ' llvm::cast<mlir::IntegerAttr>(*tblgen_u).getType().isUnsignedInteger(16)'
            ),
            '16-bit unsigned integer attribute',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.FloatType.parse('f16')},
            '*tblgen_f16',
        ),
        (
            (
                'llvm::isa<mlir::FloatAttr>(*tblgen_f16) &&'
                ' llvm::cast<mlir::FloatAttr>(*tblgen_f16).getType().isF16()'
            ),
            '16-bit float attribute',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.FloatType.parse('bf16')},
            '*tblgen_bf16',
        ),
        (
            (
                'llvm::isa<mlir::FloatAttr>(*tblgen_bf16) &&'
                ' llvm::cast<mlir::FloatAttr>(*tblgen_bf16).getType().isBF16()'
            ),
            '16-bit bfloat attribute',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.FloatType.parse('f32')},
            '*tblgen_f32',
        ),
        (
            (
                'llvm::isa<mlir::FloatAttr>(*tblgen_f32) &&'
                ' llvm::cast<mlir::FloatAttr>(*tblgen_f32).getType().isF32()'
            ),
            '32-bit float attribute',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.FloatType.parse('f64')},
            '*tblgen_f64',
        ),
        (
            (
                'llvm::isa<mlir::FloatAttr>(*tblgen_f64) &&'
                ' llvm::cast<mlir::FloatAttr>(*tblgen_f64).getType().isF64()'
            ),
            '64-bit float attribute',
        ),
    )
    self.assertIsNone(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.FloatType.parse('f8E4M3FN')},
            '*tblgen_f8',
        )
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.StringType()},
            '*tblgen_s',
        ),
        ('llvm::isa<mlir::StringAttr>(*tblgen_s)', 'string attribute'),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.StringType(('A"B\\C', 'X\nY'))},
            '*tblgen_str_enum',
        ),
        (
            (
                'llvm::isa<mlir::StringAttr>(*tblgen_str_enum) &&'
                ' (llvm::cast<mlir::StringAttr>(*tblgen_str_enum).getValue() =='
                ' "A\\"B\\\\C" ||'
                ' llvm::cast<mlir::StringAttr>(*tblgen_str_enum).getValue() =='
                ' "X\\nY")'
            ),
            'string attribute whose value is A"B\\C, or X\nY',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {
                'cpp_type': '::mlir::DenseIntElementsAttr',
                'type': types_mod.ListType(
                    types_mod.IntegerType(width=32, signed=None)
                ),
            },
            '*tblgen_dense',
        ),
        (
            (
                'llvm::isa<mlir::DenseIntElementsAttr>(*tblgen_dense) &&'
                ' llvm::cast<mlir::DenseIntElementsAttr>(*tblgen_dense).getType().getElementType().isSignlessInteger(32)'
            ),
            '32-bit signless integer elements attribute',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {
                'cpp_type': '::mlir::DenseIntElementsAttr',
                'type': types_mod.ListType(
                    types_mod.IntegerType(width=64, signed=True)
                ),
            },
            '*tblgen_dense_s',
        ),
        (
            (
                'llvm::isa<mlir::DenseIntElementsAttr>(*tblgen_dense_s) &&'
                ' llvm::cast<mlir::DenseIntElementsAttr>(*tblgen_dense_s).getType().getElementType().isSignedInteger(64)'
            ),
            '64-bit signed integer elements attribute',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {
                'cpp_type': '::mlir::DenseIntElementsAttr',
                'type': types_mod.ListType(
                    types_mod.IntegerType(width=8, signed=False)
                ),
            },
            '*tblgen_dense_u',
        ),
        (
            (
                'llvm::isa<mlir::DenseIntElementsAttr>(*tblgen_dense_u) &&'
                ' llvm::cast<mlir::DenseIntElementsAttr>(*tblgen_dense_u).getType().getElementType().isUnsignedInteger(8)'
            ),
            '8-bit unsigned integer elements attribute',
        ),
    )
    self.assertEqual(
        prologue._attr_constraint_check(
            emitter,
            {
                'cpp_type': '::mlir::ElementsAttr',
                'type': types_mod.ListType(
                    types_mod.IntegerType(width=64, signed=None)
                ),
            },
            '*tblgen_elems',
        ),
        (
            'llvm::isa<mlir::ElementsAttr>(*tblgen_elems)',
            'constant vector/tensor attribute',
        ),
    )
    self.assertIsNone(
        prologue._attr_constraint_check(
            emitter,
            {'type': types_mod.AttributeType('::mlir::Attribute')},
            '*tblgen_any',
        )
    )

  def test_emit_attr_guards(self):
    class DummyEmitter:
      default_namespace = 'mlir::test'
      target_namespace = 'mlir::test'
      symbol_to_namespace = {}
      dialect_to_namespace = {}

    emitter = DummyEmitter()
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      prologue.emit_attr_guards(emitter, op, [])
      prologue.emit_attr_guards(
          emitter,
          op,
          [
              {
                  'cpp_type': '',
                  'is_optional': False,
                  'name': 'z_req',
                  'summary': '32-bit signless integer attribute',
                  'type': types_mod.IntegerType(width=32, signed=None),
              },
              {
                  'cpp_type': '',
                  'is_optional': True,
                  'name': 'a_opt',
                  'summary': 'string attribute',
                  'type': types_mod.OptionalType(types_mod.StringType()),
              },
              {
                  'cpp_type': '',
                  'is_optional': True,
                  'name': 'm_opt_untyped',
                  'summary': '',
                  'type': types_mod.OptionalType(
                      types_mod.AttributeType('::mlir::Attribute')
                  ),
              },
          ],
      )
    self._verify_module()
    mod_str = str(self.module)
    self.assertIn('getInherentAttr(\\22a_opt\\22)', mod_str)
    self.assertIn('getInherentAttr(\\22z_req\\22)', mod_str)
    self.assertNotIn('m_opt_untyped', mod_str)
    self.assertIn("requires attribute 'z_req'", mod_str)
    self.assertNotIn("requires attribute 'a_opt'", mod_str)
    # Presence fetches are emitted in sorted name order (`a_opt` before
    # `z_req`), while constraint checks follow declaration order (`z_req`
    # before `a_opt`).
    self.assertLess(
        mod_str.index('getInherentAttr(\\22a_opt\\22)'),
        mod_str.index('getInherentAttr(\\22z_req\\22)'),
    )
    self.assertLess(
        mod_str.index("attribute 'z_req' failed to satisfy constraint"),
        mod_str.index("attribute 'a_opt' failed to satisfy constraint"),
    )

  def test_emit_count_guard_invalid_kind(self):
    op = self._make_val()
    with self.assertRaisesRegex(ValueError, "Unknown kind: 'invalid'"):
      prologue.emit_count_guard(
          op,
          kind='invalid',
          num_elements=1,
          min_elements=1,
          has_segments=False,
      )

  def test_emit_count_guard_operand(self):
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      prologue.emit_count_guard(
          op,
          kind='operand',
          num_elements=0,
          min_elements=0,
          has_segments=False,
      )
      prologue.emit_count_guard(
          op,
          kind='operand',
          num_elements=1,
          min_elements=1,
          has_segments=False,
      )
      prologue.emit_count_guard(
          op,
          kind='operand',
          num_elements=3,
          min_elements=3,
          has_segments=False,
      )
      prologue.emit_count_guard(
          op,
          kind='operand',
          num_elements=2,
          min_elements=1,
          has_segments=True,
      )
    self._verify_module()
    self.assertIn('requires zero operands', str(self.module))
    self.assertIn('requires a single operand', str(self.module))
    self.assertIn('expected 3 operands', str(self.module))
    self.assertIn('expected 1 or more operands', str(self.module))

  def test_emit_count_guard_result(self):
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      prologue.emit_count_guard(
          op,
          kind='result',
          num_elements=0,
          min_elements=0,
          has_segments=False,
      )
      prologue.emit_count_guard(
          op,
          kind='result',
          num_elements=1,
          min_elements=1,
          has_segments=False,
      )
      prologue.emit_count_guard(
          op,
          kind='result',
          num_elements=4,
          min_elements=4,
          has_segments=False,
      )
      prologue.emit_count_guard(
          op,
          kind='result',
          num_elements=3,
          min_elements=2,
          has_segments=True,
      )
    self._verify_module()
    self.assertIn('requires zero results', str(self.module))
    self.assertIn('requires one result', str(self.module))
    self.assertIn('expected 4 results', str(self.module))
    self.assertIn('expected 2 or more results', str(self.module))

  def test_emit_group_sizes_guard_invalid_kind(self):
    op = self._make_val()
    with self.assertRaisesRegex(ValueError, "Unknown kind: 'invalid'"):
      prologue.emit_group_sizes_guard(
          op,
          kind='invalid',
          groups=[(0, True, False)],
          has_segments=True,
      )

  def test_emit_group_sizes_guard_operand(self):
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      prologue.emit_group_sizes_guard(
          op,
          kind='operand',
          groups=[(0, True, False), (1, False, False)],
          has_segments=True,
      )
    self._verify_module()
    self.assertIn('flat_operand_idx', str(self.module))
    self.assertIn('getODSOperands(0).size() > 1', str(self.module))

  def test_emit_group_sizes_guard_result(self):
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      prologue.emit_group_sizes_guard(
          op,
          kind='result',
          groups=[(0, True, False)],
          has_segments=False,
      )
    self._verify_module()
    self.assertIn('flat_result_idx', str(self.module))
    self.assertIn('getODSResults(0).size() > 1', str(self.module))

  def test_emit_segment_sizes_guard(self):
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      prologue.emit_segment_sizes_guard(
          op,
          kind='operand',
          expected_num_segments=2,
          dense_i32_array_type='mlir::DenseI32ArrayAttr',
          attribute_type='mlir::Attribute',
      )
      prologue.emit_segment_sizes_guard(
          op,
          kind='result',
          expected_num_segments=3,
          dense_i32_array_type='mlir::DenseI32ArrayAttr',
          attribute_type='mlir::Attribute',
      )
    self._verify_module()
    self.assertIn('operandSegmentSizes', str(self.module))
    self.assertIn('resultSegmentSizes', str(self.module))
    self.assertIn(
        'for (int32_t element : opSizeAttr.asArrayRef())', str(self.module)
    )

  def test_emit_segment_sizes_guard_invalid_kind(self):
    op = self._make_val()
    with self.assertRaisesRegex(ValueError, "Unknown kind: 'invalid'"):
      prologue.emit_segment_sizes_guard(
          op,
          kind='invalid',
          expected_num_segments=2,
          dense_i32_array_type='mlir::DenseI32ArrayAttr',
          attribute_type='mlir::Attribute',
      )

  def test_emit_tensor_member_guard(self):
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      prologue.emit_tensor_member_guard(
          op,
          member_name='x',
          getter='getX()',
          ods_getter=None,
          tensor_type_name='mlir::RankedTensorType',
      )
      prologue.emit_tensor_member_guard(
          op,
          member_name='y',
          getter='getY()',
          ods_getter='getYODS()',
          tensor_type_name='mlir::RankedTensorType',
      )
      prologue.emit_tensor_member_guard(
          op,
          member_name='opt_z',
          getter='getZ()',
          ods_getter=None,
          tensor_type_name='mlir::RankedTensorType',
          is_optional=True,
      )
      prologue.emit_tensor_member_guard(
          op,
          member_name='opt_ods_v',
          getter='getV()',
          ods_getter='getODSOperands(0)',
          tensor_type_name='mlir::RankedTensorType',
          is_optional=True,
      )
      prologue.emit_tensor_member_guard(
          op,
          member_name='var_w',
          getter='getW()',
          ods_getter=None,
          tensor_type_name='mlir::RankedTensorType',
          is_variadic=True,
      )
    self._verify_module()
    self.assertIn('x must be a tensor', str(self.module))
    self.assertIn('opt_z must be a tensor', str(self.module))
    self.assertIn('opt_ods_v must be a tensor', str(self.module))
    self.assertIn('var_w must be tensors', str(self.module))

  def test_emit_verifier_prologue(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            has_operand_segments = false,
            has_result_segments = false,
            members = [
              {attr_summary = "32-bit signless integer attribute", is_attr = true, is_optional = false, name = "axis", type = i32},
              {name = "val", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
            ],
            min_operands = 1 : i64,
            min_results = 0 : i64,
            num_operands = 1 : i64,
            num_results = 0 : i64,
            sym_name = "test.FooOp"
          } : () -> ()
          func.func @verify_test_FooOp(%arg0: !emitc.opaque<"test::FooOp">) attributes {clover_base_op = "test.FooOp"} {
            return
          }
        }
        """,
        self.ctx,
    )

    class DummyEmitter:

      def __init__(self):
        self.is_verifier = True
        self.has_op_receiver = True
        self.fn_args = []
        self.type_cache = {}
        self.struct_metadata = {}
        self.default_namespace = 'mlir::test'
        self.target_namespace = 'mlir::test'
        self.symbol_to_namespace = {}
        self.dialect_to_namespace = {}

      def get_clover_type(self, ir_t: ir.Type) -> types_mod.Type:
        if ir_t in self.type_cache:
          return self.type_cache[ir_t]
        clover_t = types_mod.parse_clover_type(str(ir_t))
        self.type_cache[ir_t] = clover_t
        return clover_t

    emitter = DummyEmitter()
    prologue.populate_struct_metadata(emitter, mod)
    func_op = [op for op in mod.body.operations if isinstance(op, func.FuncOp)][
        0
    ]
    entry_block = func_op.entry_block
    emitter.fn_args.append(entry_block.arguments[0])
    with ir.InsertionPoint.at_block_begin(entry_block):
      prologue.emit_verifier_prologue(emitter, func_op)
    mod_str = str(mod)
    self.assertIn('requires zero results', mod_str)
    self.assertIn('requires a single operand', mod_str)
    self.assertIn("requires attribute 'axis'", mod_str)
    self.assertIn(
        "attribute 'axis' failed to satisfy constraint: 32-bit signless integer"
        ' attribute',
        mod_str,
    )
    self.assertIn('val must be a tensor', mod_str)

  def test_required_value_mlir_type(self):
    parents = {'tensor': 'shaped', 'custom_shaped': 'shaped'}
    self.assertEqual(
        prologue._required_value_mlir_type(
            parents, types_mod.parse_clover_type('!clover.typeref<tensor>')
        ),
        ('mlir::TensorType', 'a tensor', 'tensors'),
    )
    self.assertEqual(
        prologue._required_value_mlir_type(
            parents, types_mod.TypeRef('tensor')
        ),
        ('mlir::TensorType', 'a tensor', 'tensors'),
    )
    self.assertEqual(
        prologue._required_value_mlir_type(
            parents, types_mod.TypeRef('shaped')
        ),
        ('mlir::ShapedType', 'a shaped type', 'shaped types'),
    )
    self.assertEqual(
        prologue._required_value_mlir_type(
            parents, types_mod.TypeRef('custom_shaped')
        ),
        ('mlir::ShapedType', 'a shaped type', 'shaped types'),
    )
    self.assertIsNone(
        prologue._required_value_mlir_type(
            parents, types_mod.parse_clover_type('si32')
        )
    )
    self.assertIsNone(
        prologue._required_value_mlir_type(
            parents, types_mod.parse_clover_type('!clover.list<si32>')
        )
    )

  def test_populate_struct_metadata(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            has_operand_segments = true,
            has_result_segments = false,
            members = [
              {is_optional = false, is_variadic = true, name = "var0", ods_operand_index = 0 : i64, type = !clover.list<!clover.typeref<tensor>>},
              {is_optional = true, is_variadic = false, name = "opt1", ods_operand_index = 1 : i64, type = !clover.optional<!clover.typeref<tensor>>},
              {is_optional = false, is_variadic = false, name = "req2", ods_operand_index = 2 : i64, type = !clover.typeref<tensor>},
              {is_optional = false, is_variadic = false, name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
            ],
            min_operands = 1 : i64,
            min_results = 1 : i64,
            num_operands = 3 : i64,
            num_results = 1 : i64,
            sym_name = "test.SegmentOp"
          } : () -> ()
        }
        """,
        self.ctx,
    )

    class DummyEmitter:

      def __init__(self):
        self.type_cache = {}
        self.struct_metadata = {}

      def get_clover_type(self, ir_t: ir.Type) -> types_mod.Type:
        if ir_t in self.type_cache:
          return self.type_cache[ir_t]
        clover_t = types_mod.parse_clover_type(str(ir_t))
        self.type_cache[ir_t] = clover_t
        return clover_t

    emitter = DummyEmitter()
    prologue.populate_struct_metadata(emitter, mod)
    self.assertIn('test.SegmentOp', emitter.struct_metadata)
    meta = emitter.struct_metadata['test.SegmentOp']
    self.assertEqual(meta.num_operands, 3)
    self.assertEqual(meta.num_results, 1)
    self.assertEqual(meta.min_operands, 1)
    self.assertEqual(meta.min_results, 1)
    self.assertTrue(meta.has_operand_segments)
    self.assertFalse(meta.has_result_segments)
    self.assertIn('var0', meta.member_types)
    self.assertEqual(
        meta.member_ods_getters['var0'],
        'getODSOperands(0)',
    )

  def test_emit_verifier_prologue_string_enum(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            has_operand_segments = false,
            has_result_segments = false,
            members = [
              {allowed_values = ["NONE", "RELU", "RELU6"], is_attr = true, is_optional = false, name = "act_fn", type = !clover.string},
              {allowed_values = ["DEFAULT", "SHUFFLED"], attr_summary = "custom format summary", is_attr = true, is_optional = true, name = "format", type = !clover.optional<!clover.string>}
            ],
            min_operands = 0 : i64,
            min_results = 0 : i64,
            num_operands = 0 : i64,
            num_results = 0 : i64,
            sym_name = "test.StrEnumOp"
          } : () -> ()
          func.func @verify_test_StrEnumOp(%arg0: !emitc.opaque<"test::StrEnumOp">) attributes {clover_base_op = "test.StrEnumOp"} {
            return
          }
        }
        """,
        self.ctx,
    )

    class DummyEmitter:

      def __init__(self):
        self.is_verifier = True
        self.has_op_receiver = True
        self.fn_args = []
        self.type_cache = {}
        self.struct_attr_members = {}
        self.struct_member_types = {}
        self.struct_member_cpp_types = {}
        self.struct_member_ods_getters = {}
        self.struct_num_operands = {}
        self.struct_num_results = {}
        self.struct_min_operands = {}
        self.struct_min_results = {}
        self.struct_has_operand_segments = {}
        self.struct_has_result_segments = {}
        self.struct_operand_groups = {}
        self.struct_result_groups = {}
        self.default_namespace = 'mlir::test'
        self.target_namespace = 'mlir::test'
        self.symbol_to_namespace = {}
        self.dialect_to_namespace = {}

      def get_clover_type(self, ir_t: ir.Type) -> types_mod.Type:
        if ir_t in self.type_cache:
          return self.type_cache[ir_t]
        clover_t = types_mod.parse_clover_type(str(ir_t))
        self.type_cache[ir_t] = clover_t
        return clover_t

    emitter = DummyEmitter()
    prologue.populate_struct_metadata(emitter, mod)

    # Verify struct_member_types has constrained StringType
    self.assertEqual(
        emitter.struct_member_types['test.StrEnumOp']['act_fn'],
        types_mod.StringType(('NONE', 'RELU', 'RELU6')),
    )
    self.assertEqual(
        emitter.struct_member_types['test.StrEnumOp']['format'],
        types_mod.OptionalType(types_mod.StringType(('DEFAULT', 'SHUFFLED'))),
    )

    func_op = [op for op in mod.body.operations if isinstance(op, func.FuncOp)][
        0
    ]
    entry_block = func_op.entry_block
    emitter.fn_args.append(entry_block.arguments[0])
    with ir.InsertionPoint.at_block_begin(entry_block):
      prologue.emit_verifier_prologue(emitter, func_op)
    mod_str = str(mod)

    self.assertIn("requires attribute 'act_fn'", mod_str)
    self.assertNotIn("requires attribute 'format'", mod_str)
    self.assertIn(
        "attribute 'act_fn' failed to satisfy constraint: string attribute"
        ' whose value is',
        mod_str,
    )
    self.assertIn(
        "attribute 'format' failed to satisfy constraint: custom format"
        ' summary',
        mod_str,
    )
    self.assertIn(r'getValue() == \22NONE\22', mod_str)
    self.assertIn(r'getValue() == \22RELU\22', mod_str)
    self.assertIn(r'getValue() == \22RELU6\22', mod_str)
    self.assertIn(r'getValue() == \22DEFAULT\22', mod_str)
    self.assertIn(r'getValue() == \22SHUFFLED\22', mod_str)

  def test_populate_struct_metadata_records_parent(self):
    mod = ir.Module.parse(
        """
        module {
          "clover.declare_struct"() {members = [], sym_name = "shaped"} : () -> ()
          "clover.declare_struct"() {members = [], parent = "shaped", sym_name = "tensor"} : () -> ()
        }
        """,
        self.ctx,
    )

    class MinimalEmitter:

      def __init__(self):
        self.struct_metadata: dict[str, prologue.StructMetadata] = {}

    emitter = MinimalEmitter()
    prologue.populate_struct_metadata(emitter, mod)
    self.assertIsNone(emitter.struct_metadata['shaped'].parent)
    self.assertEqual(emitter.struct_metadata['tensor'].parent, 'shaped')

  def test_emit_verifier_prologue_guards_shaped_members(self):
    """Emits `llvm::isa<mlir::ShapedType>` guards for `shaped` and subtypes."""
    mod = ir.Module.parse(
        """
        module {
          "clover.declare_struct"() {members = [], sym_name = "shaped"} : () -> ()
          "clover.declare_struct"() {
            members = [], parent = "shaped", sym_name = "custom_shaped"
          } : () -> ()
          "clover.declare_struct"() {
            sym_name = "test.ShapedGuardOp",
            members = [
              {name = "inp", type = !clover.typeref<shaped>, ods_operand_index = 0 : i64},
              {name = "opt_in", type = !clover.optional<!clover.typeref<shaped>>, ods_operand_index = 1 : i64, is_optional = true},
              {name = "var_in", type = !clover.list<!clover.typeref<shaped>>, ods_operand_index = 2 : i64, is_variadic = true},
              {name = "sub_in", type = !clover.typeref<custom_shaped>, ods_operand_index = 3 : i64}
            ]
          } : () -> ()
          func.func @verify(%arg0: !emitc.opaque<"test::ShapedGuardOp">)
              attributes {clover_base_op = "test.ShapedGuardOp"} {
            func.return
          }
        }
        """,
        self.ctx,
    )

    class GuardEmitter:

      def __init__(self):
        self.is_verifier = True
        self.has_op_receiver = True
        self.fn_args: list[ir.Value] = []
        self.target_namespaces: tuple[str, ...] = ()
        self.struct_metadata: dict[str, prologue.StructMetadata] = {}
        self.struct_num_operands: dict[str, int] = {}
        self.struct_num_results: dict[str, int] = {}
        self.struct_min_operands: dict[str, int] = {}
        self.struct_min_results: dict[str, int] = {}
        self.struct_has_operand_segments: dict[str, bool] = {}
        self.struct_has_result_segments: dict[str, bool] = {}
        self.struct_operand_groups = {}
        self.struct_result_groups = {}
        self.struct_attr_members = {}
        self.struct_member_types = {}
        self.struct_member_ods_getters = {}

      def get_clover_type(self, ir_t: ir.Type) -> types_mod.Type:
        return types_mod.parse_clover_type(str(ir_t))

    emitter = GuardEmitter()
    prologue.populate_struct_metadata(emitter, mod)
    func_op = [op for op in mod.body.operations if isinstance(op, func.FuncOp)][
        0
    ]
    entry_block = func_op.entry_block
    emitter.fn_args.append(entry_block.arguments[0])
    with ir.InsertionPoint.at_block_begin(entry_block):
      prologue.emit_verifier_prologue(emitter, func_op)
    mod_str = str(mod)
    self.assertEqual(mod_str.count('!llvm::isa<mlir::ShapedType>'), 4)
    self.assertIn('inp must be a shaped type', mod_str)
    self.assertIn('opt_in must be a shaped type', mod_str)
    self.assertIn('var_in must be shaped types', mod_str)
    self.assertIn('sub_in must be a shaped type', mod_str)


if __name__ == '__main__':
  absltest.main()
