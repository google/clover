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

"""Unit tests for C++ member access and shaped type lowering."""

from absl.testing import absltest
from clover import clover_dialect
from clover import floating_point as fp
from clover import types as types_mod
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import member_access
from mlir import ir
from mlir.dialects import func


class DummyMemberEmitter:
  """Minimal mock emitter for testing member access functions."""

  def __init__(self):
    self.is_verifier = True
    self.fn_args = []
    self.has_op_receiver = True
    self.value_map = {}
    self.struct_metadata = {}
    self.struct_member_types = {}
    self.struct_member_cpp_types = {}
    self.struct_member_ods_getters = {}
    self.default_namespace = 'my_ns'
    self.dialect_to_namespace = {}
    self.symbol_to_namespace = {}
    self.string_type = ir.Type.parse('!emitc.opaque<"std::string">')
    self.type_cache = {}

  def _get_emitc_value(self, val: ir.Value) -> ir.Value:
    return self.value_map.get(val, val)

  def get_clover_type(self, ir_t: ir.Type) -> types_mod.Type:
    return types_mod.parse_clover_type(str(ir_t))

  def get_value(self, op_or_val):
    if isinstance(op_or_val, ir.Value):
      return op_or_val
    if hasattr(op_or_val, 'result'):
      return op_or_val.result
    if hasattr(op_or_val, 'results') and op_or_val.results:
      return op_or_val.results[0]
    return op_or_val


class MemberAccessTest(absltest.TestCase):
  """Tests member access helpers, scalar conversion, and title casing."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.allow_unregistered_dialects = True
    self.ctx_manager = self.ctx.__enter__()
    self.loc = ir.Location.unknown()
    self.loc_manager = self.loc.__enter__()
    self.emitter = DummyMemberEmitter()

  def tearDown(self):
    self.loc.__exit__(None, None, None)
    self.ctx.__exit__(None, None, None)
    super().tearDown()

  def test_ap_scalar_conversion(self):
    f32_t = types_mod.FloatType(fp.FloatFormat.F32)
    self.assertEqual(
        member_access.ap_scalar_conversion(f32_t, '::llvm::APFloat'),
        ('llvm::APFloat', 'convertToFloat'),
    )
    ui32_t = types_mod.IntegerType(32, signed=False)
    self.assertEqual(
        member_access.ap_scalar_conversion(ui32_t, '::llvm::APInt'),
        ('llvm::APInt', 'getZExtValue'),
    )
    si32_t = types_mod.IntegerType(32, signed=True)
    self.assertEqual(
        member_access.ap_scalar_conversion(si32_t, '::llvm::APInt'),
        ('llvm::APInt', 'getSExtValue'),
    )
    self.assertIsNone(member_access.ap_scalar_conversion(si32_t, 'int32_t'))

  def test_apfloat_convert_fn(self):
    f32_t = types_mod.FloatType(fp.FloatFormat.F32)
    self.assertEqual(member_access.apfloat_convert_fn(f32_t), 'convertToFloat')
    f64_t = types_mod.FloatType(fp.FloatFormat.F64)
    self.assertEqual(member_access.apfloat_convert_fn(f64_t), 'convertToDouble')

  def test_is_opaque_type(self):
    val_t = ir.Type.parse('!emitc.opaque<"mlir::Value">')
    self.assertTrue(member_access.is_opaque_type(val_t, 'mlir::Value'))
    self.assertFalse(member_access.is_opaque_type(val_t, 'mlir::Type'))

  def test_special_member_accessors(self):
    for type_key in ('!clover.typeref<shaped>', '!clover.typeref<tensor>'):
      self.assertIn(type_key, member_access.SPECIAL_MEMBER_ACCESSORS)
      accessors = member_access.SPECIAL_MEMBER_ACCESSORS[type_key]
      self.assertIn('element_type', accessors)
      self.assertIn('shape', accessors)
      self.assertIn('type', accessors)

  def test_emit_get_instance_member_inherits_shaped_accessors(self):
    class FakeMeta:

      def __init__(self, parent: str | None = None):
        self.parent = parent

    mod = ir.Module.parse(
        """
        module {
          func.func @test(%arg0: !clover.typeref<custom_shaped>) {
            %0 = "clover.get_instance_member"(%arg0) {member_name = "element_type"} : (!clover.typeref<custom_shaped>) -> !clover.clover_type<TYPE_META>
            return
          }
        }
        """,
        self.ctx,
    )
    block = mod.body.operations[0].operation.regions[0].blocks[0]
    op = block.operations[0]
    self.emitter.struct_metadata = {'custom_shaped': FakeMeta(parent='shaped')}
    with ir.InsertionPoint(op):
      member_access.emit_get_instance_member(self.emitter, op)
    self.assertIn(op.result, self.emitter.value_map)

  def test_to_title_case(self):
    self.assertEqual(member_access.to_title_case('stride'), 'Stride')
    self.assertEqual(
        member_access.to_title_case('dilation_rate'), 'DilationRate'
    )
    self.assertEqual(member_access.to_title_case(''), '')

  def test_emit_get_instance_member_ods_single(self):
    mod = ir.Module.parse(
        """
        module {
          func.func @test(%arg0: !clover.typeref<test.MyOp>) {
            %0 = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.MyOp>) -> !clover.typeref<tensor>
            return
          }
        }
        """,
        self.ctx,
    )
    block = mod.body.operations[0].operation.regions[0].blocks[0]
    op = block.operations[0]
    with ir.InsertionPoint(op):
      self.emitter.struct_member_types['test.MyOp'] = {
          'input': types_mod.TypeRef('tensor')
      }
      self.emitter.struct_member_ods_getters['test.MyOp'] = {
          'input': 'getODSOperands(0)'
      }
      member_access.emit_get_instance_member(self.emitter, op)
    self.assertIn(op.result, self.emitter.value_map)
    expr_op = self.emitter.value_map[op.result].owner
    self.assertEqual(expr_op.name, 'emitc.expression')
    expr_block = expr_op.regions[0].blocks[0]
    ops = list(expr_block.operations)
    self.assertEqual(len(ops), 3)
    begin_op = ops[0]
    self.assertEqual(begin_op.name, 'emitc.member')
    self.assertEqual(
        ir.StringAttr(begin_op.attributes['member']).value,
        'getODSOperands(0).begin()',
    )
    call_op = ops[1]
    self.assertEqual(call_op.name, 'emitc.call_opaque')
    self.assertEqual(ir.StringAttr(call_op.attributes['callee']).value, '*')
    yield_op = ops[2]
    self.assertEqual(yield_op.name, 'emitc.yield')

  def test_emit_get_instance_member_ods_optional(self):
    mod = ir.Module.parse(
        """
        module {
          func.func @test(%arg0: !clover.typeref<test.MyOp>) {
            %0 = "clover.get_instance_member"(%arg0) {member_name = "opt"} : (!clover.typeref<test.MyOp>) -> !clover.optional<!clover.typeref<tensor>>
            return
          }
        }
        """,
        self.ctx,
    )
    block = mod.body.operations[0].operation.regions[0].blocks[0]
    op = block.operations[0]
    with ir.InsertionPoint(op):
      self.emitter.struct_member_types['test.MyOp'] = {
          'opt': types_mod.OptionalType(types_mod.TypeRef('tensor'))
      }
      self.emitter.struct_member_cpp_types['test.MyOp'] = {
          'opt': '::mlir::Value'
      }
      self.emitter.struct_member_ods_getters['test.MyOp'] = {
          'opt': 'getODSOperands(1)'
      }
      member_access.emit_get_instance_member(self.emitter, op)
    self.assertIn(op.result, self.emitter.value_map)
    load_op = self.emitter.value_map[op.result].owner
    self.assertEqual(load_op.name, 'emitc.load')
    verbatim_ops = [
        o for o in block.operations if o.operation.name == 'emitc.verbatim'
    ]
    self.assertTrue(
        any(
            '!{}.getODSOperands(1).empty()' in ir.StringAttr(
                o.attributes['value']
            ).value
            for o in verbatim_ops
        )
    )

  def test_emit_get_instance_member_ods_variadic(self):
    mod = ir.Module.parse(
        """
        module {
          func.func @test(%arg0: !clover.typeref<test.MyOp>) {
            %0 = "clover.get_instance_member"(%arg0) {member_name = "vars"} : (!clover.typeref<test.MyOp>) -> !clover.list<!clover.typeref<tensor>>
            return
          }
        }
        """,
        self.ctx,
    )
    block = mod.body.operations[0].operation.regions[0].blocks[0]
    op = block.operations[0]
    with ir.InsertionPoint(op):
      self.emitter.struct_member_types['test.MyOp'] = {
          'vars': types_mod.ListType(types_mod.TypeRef('tensor'))
      }
      self.emitter.struct_member_cpp_types['test.MyOp'] = {
          'vars': '::mlir::Operation::operand_range'
      }
      self.emitter.struct_member_ods_getters['test.MyOp'] = {
          'vars': 'getODSOperands(2)'
      }
      member_access.emit_get_instance_member(self.emitter, op)
    self.assertIn(op.result, self.emitter.value_map)
    member_ops = [
        o for o in block.operations if o.operation.name == 'emitc.member'
    ]
    self.assertTrue(
        any(
            ir.StringAttr(o.attributes['member']).value == 'getODSOperands(2)'
            for o in member_ops
        )
    )


class MemberAccessVerbatimSnippetsTest(absltest.TestCase):
  """Tests for private snippet helpers in member_access.py."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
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

  def test_emit_elements_attr_extraction_scalar(self):
    dst = self._make_val()
    attr = self._make_val()
    with ir.InsertionPoint(self.block):
      member_access._emit_elements_attr_extraction(
          dst,
          attr,
          elem_cpp_type='int32_t',
          ext_fn='getZExtValue',
          is_optional=False,
      )
    self._verify_module()
    self.assertIn('getValues<llvm::APInt>()', str(self.module))

  def test_emit_elements_attr_extraction_optional(self):
    dst = self._make_val()
    attr = self._make_val()
    with ir.InsertionPoint(self.block):
      member_access._emit_elements_attr_extraction(
          dst,
          attr,
          elem_cpp_type='int64_t',
          ext_fn='getSExtValue',
          is_optional=True,
      )
    self._verify_module()
    self.assertIn('has_value()', str(self.module))

  def test_emit_elements_attr_extraction_with_guard(self):
    dst = self._make_val()
    attr = self._make_val()
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      member_access._emit_elements_attr_extraction(
          dst,
          attr,
          elem_cpp_type='int32_t',
          ext_fn='getZExtValue',
          is_optional=False,
          op_val=op,
          member_name='foo',
      )
    self._verify_module()
    self.assertIn('isIntOrIndex()', str(self.module))
    self.assertIn('foo must hold integers.', str(self.module))

  def test_emit_int_array_attr_extraction_scalar(self):
    emitter = DummyMemberEmitter()
    dst = self._make_val()
    attr = self._make_val()
    with ir.InsertionPoint(self.block):
      member_access._emit_int_array_attr_extraction(
          emitter,
          dst,
          attr,
          elem_cpp_type='int64_t',
          ext_fn='getSExtValue',
          is_optional=False,
      )
    self._verify_module()
    mod_str = str(self.module)
    self.assertIn('llvm::cast<mlir::IntegerAttr>(element)', mod_str)
    self.assertIn('int_element.getValue().getSExtValue()', mod_str)
    self.assertNotIn('has_value()', mod_str)

  def test_emit_int_array_attr_extraction_optional(self):
    emitter = DummyMemberEmitter()
    dst = self._make_val()
    attr = self._make_val()
    with ir.InsertionPoint(self.block):
      member_access._emit_int_array_attr_extraction(
          emitter,
          dst,
          attr,
          elem_cpp_type='int32_t',
          ext_fn='getZExtValue',
          is_optional=True,
      )
    self._verify_module()
    mod_str = str(self.module)
    self.assertIn('.has_value() && *', mod_str)
    self.assertIn('std::vector<int32_t> elements;', mod_str)
    self.assertIn('int_element.getValue().getZExtValue()', mod_str)
    self.assertIn('std::move(elements)', mod_str)

  def test_emit_int_array_attr_extraction_with_guard(self):
    emitter = DummyMemberEmitter()
    dst = self._make_val()
    attr = self._make_val()
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      member_access._emit_int_array_attr_extraction(
          emitter,
          dst,
          attr,
          elem_cpp_type='int64_t',
          ext_fn='getSExtValue',
          is_optional=False,
          op_val=op,
          member_name='perm',
      )
    self._verify_module()
    mod_str = str(self.module)
    self.assertIn('llvm::dyn_cast<mlir::IntegerAttr>(element)', mod_str)
    self.assertIn('perm must hold integers.', mod_str)

  def test_emit_optional_unwrap_or_default(self):
    dst = self._make_val()
    opt = self._make_val()
    with ir.InsertionPoint(self.block):
      member_access._emit_optional_unwrap_or_default(dst, opt, 'int64_t')
    self._verify_module()
    self.assertIn('has_value() ? *({}) : int64_t()', str(self.module))

  def test_emit_range_to_vector(self):
    dst = self._make_val()
    rng = self._make_val()
    with ir.InsertionPoint(self.block):
      member_access._emit_range_to_vector(dst, rng, 'std::vector<int64_t>')
    self._verify_module()
    self.assertIn(
        'std::vector<int64_t>({}.begin(), {}.end())', str(self.module)
    )


if __name__ == '__main__':
  absltest.main()
