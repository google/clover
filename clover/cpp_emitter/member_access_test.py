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
    self.func_name = 'test_fn'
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

  def test_emit_value_type_calls_get_type(self):
    emitter = DummyMemberEmitter()
    val_t = ir.Type.parse('!emitc.opaque<"mlir::Value">')
    type_t = ir.Type.parse('!emitc.opaque<"mlir::Type">')
    raw_var = self._make_val('!emitc.opaque<"mlir::Value">')
    with ir.InsertionPoint(self.block):
      operand = ir.Operation.create(
          'emitc.load', results=[val_t], operands=[raw_var]
      ).result
      member_access.emit_value_type(emitter, operand, type_t)
    self._verify_module()
    self.assertIn('getType', str(self.module))

  def test_emit_get_instance_member_on_value_type_and_optional_value_type(self):
    class FakeMeta:

      def __init__(self, member_types, member_ods_getters):
        self.member_cpp_types = {}
        self.member_ods_getters = member_ods_getters
        self.member_types = member_types
        self.parent = None

    clover_ctx = ir.Context()
    clover_dialect.register_dialect(clover_ctx)
    clover_ctx.allow_unregistered_dialects = True
    emitter = DummyMemberEmitter()
    mod = ir.Module.parse(
        """
        module {
          func.func @verify(%arg0: !clover.typeref<test.ValOp>) {
            %0 = "clover.get_instance_member"(%arg0) {member_name = "cond"}
                : (!clover.typeref<test.ValOp>) -> !clover.value<i1>
            %1 = "clover.get_instance_member"(%0) {member_name = "type"}
                : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
            %2 = "clover.get_instance_member"(%arg0) {member_name = "opt_cond"}
                : (!clover.typeref<test.ValOp>) -> !clover.optional<!clover.value<i1>>
            func.return
          }
        }
        """,
        clover_ctx,
    )
    func_op = list(mod.body.operations)[0]
    ops = list(func_op.regions[0].blocks[0].operations)
    emitter.struct_metadata['test.ValOp'] = FakeMeta(
        member_types={
            'cond': types_mod.ValueType(types_mod.BoolType()),
            'opt_cond': types_mod.OptionalType(
                types_mod.ValueType(types_mod.BoolType())
            ),
        },
        member_ods_getters={
            'cond': 'getODSOperands(0)',
            'opt_cond': 'getODSOperands(1)',
        },
    )
    op_emitc_t = ir.Type.parse('!emitc.opaque<"test::ValOp">')
    raw_op_var = self._make_val('!emitc.opaque<"test::ValOp">')
    with ir.InsertionPoint(self.block):
      emitter.value_map[ops[0].operands[0]] = ir.Operation.create(
          'emitc.load', results=[op_emitc_t], operands=[raw_op_var]
      ).result
      member_access.emit_get_instance_member(emitter, ops[0])
      member_access.emit_get_instance_member(emitter, ops[1])
      member_access.emit_get_instance_member(emitter, ops[2])
    self._verify_module()
    mod_str = str(self.module)
    self.assertIn('getODSOperands(0).begin()', mod_str)
    self.assertIn('getType', mod_str)
    self.assertIn('std::optional<mlir::Value>', mod_str)
    self.assertIn('getODSOperands(1).empty()', mod_str)

  def _parse_first_op(self, mlir_text: str) -> ir.Operation:
    """Parses `mlir_text` and returns the first op in its first function."""
    clover_ctx = ir.Context()
    clover_dialect.register_dialect(clover_ctx)
    clover_ctx.allow_unregistered_dialects = True
    mod = ir.Module.parse(mlir_text, clover_ctx)
    # Keep the module and its context alive for the lifetime of the test.
    if not hasattr(self, '_parsed_modules'):
      self._parsed_modules: list[tuple[ir.Context, ir.Module]] = []
      self.addCleanup(self._parsed_modules.clear)
    self._parsed_modules.append((clover_ctx, mod))
    return list(list(mod.body.operations)[0].regions[0].blocks[0].operations)[0]

  def _make_helper_emitter(
      self,
      func_name: str,
      *,
      is_verifier: bool = False,
      has_op_receiver: bool = False,
  ) -> DummyMemberEmitter:
    emitter = DummyMemberEmitter()
    emitter.func_name = func_name
    emitter.is_verifier = is_verifier
    emitter.has_op_receiver = has_op_receiver
    return emitter

  def _load_dummy_val(self, type_str: str) -> ir.Value:
    ir_t = ir.Type.parse(type_str)
    raw_var = self._make_val(type_str)
    return ir.Operation.create(
        'emitc.load', results=[ir_t], operands=[raw_var]
    ).result

  def test_emit_get_global_symbol_bool_compare(self):
    """`@bool` used in `clover.compare` emits `mlir::parseType("i1", ctx)`."""
    sym_op = self._parse_first_op("""
        module {
          func.func @cmp(%t: !clover.clover_type<TYPE_META>) -> i1 {
            %b = "clover.get_global_symbol"() {name = @bool}
                : () -> !clover.clover_type<TYPE_META>
            %eq = "clover.compare"(%t, %b) {pred = 0 : i32}
                : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            return %eq : i1
          }
        }
        """)
    emitter = self._make_helper_emitter('cmp')
    with ir.InsertionPoint(self.block):
      emitter.fn_args = [self._load_dummy_val('!emitc.opaque<"mlir::Type">')]
      member_access.emit_get_global_symbol(emitter, sym_op)
    self._verify_module()
    self.assertIn('parseType', str(self.module))
    self.assertIn('llvm::StringRef(\\22i1\\22)', str(self.module))

  def test_emit_get_global_symbol_bool_mixed_requires_context(self):
    """`@bool` shared by `isinstance` and `compare` needs a context provider."""
    sym_op = self._parse_first_op("""
        module {
          func.func @mixed(%t: !clover.clover_type<TYPE_META>) -> i1 {
            %b = "clover.get_global_symbol"() {name = @bool}
                : () -> !clover.clover_type<TYPE_META>
            %is_b = "clover.call"(%t, %b) <{callee = @isinstance}>
                : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            %eq = "clover.compare"(%t, %b) {pred = 0 : i32}
                : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            return %eq : i1
          }
        }
        """)
    emitter = self._make_helper_emitter('mixed')
    with ir.InsertionPoint(self.block):
      emitter.fn_args = [
          self._load_dummy_val('!emitc.opaque<"std::vector<mlir::Value>">')
      ]
      with self.assertRaisesRegex(
          ValueError, "Cannot resolve MLIR type symbol 'bool'"
      ):
        member_access.emit_get_global_symbol(emitter, sym_op)

  def test_emit_get_global_symbol_bool_isinstance_only(self):
    """`@bool` used only as `isinstance` arg 1 needs no context provider."""
    sym_op = self._parse_first_op("""
        module {
          func.func @only_isinstance(%t: !clover.clover_type<TYPE_META>) -> i1 {
            %b = "clover.get_global_symbol"() {name = @bool}
                : () -> !clover.clover_type<TYPE_META>
            %is_b = "clover.call"(%t, %b) <{callee = @isinstance}>
                : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            return %is_b : i1
          }
        }
        """)
    emitter = self._make_helper_emitter('only_isinstance')
    with ir.InsertionPoint(self.block):
      member_access.emit_get_global_symbol(emitter, sym_op)
    self._verify_module()
    self.assertIn('my_ns::bool', str(self.module))

  def test_emit_get_global_symbol_str_compare(self):
    """`@str` used only in `clover.compare` skips `getContext()`."""
    sym_op = self._parse_first_op("""
        module {
          func.func @cmp_str(%t: !clover.clover_type<TYPE_META>) -> i1 {
            %s = "clover.get_global_symbol"() {name = @str}
                : () -> !clover.clover_type<TYPE_META>
            %eq = "clover.compare"(%t, %s) {pred = 0 : i32}
                : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            return %eq : i1
          }
        }
        """)
    emitter = self._make_helper_emitter('cmp_str')
    with ir.InsertionPoint(self.block):
      member_access.emit_get_global_symbol(emitter, sym_op)
    self._verify_module()
    self.assertIn('my_ns::str', str(self.module))

  def test_emit_get_global_symbol_str_materialized(self):
    """Materialized `@str` guards `StringType::get` with `getLoadedDialect`."""
    sym_op = self._parse_first_op("""
        module {
          func.func @ret_str() -> !clover.clover_type<TYPE_META> {
            %s = "clover.get_global_symbol"() {name = @str}
                : () -> !clover.clover_type<TYPE_META>
            return %s : !clover.clover_type<TYPE_META>
          }
        }
        """)
    emitter = self._make_helper_emitter('ret_str')
    with ir.InsertionPoint(self.block):
      emitter.fn_args = [self._load_dummy_val('!emitc.opaque<"mlir::Type">')]
      member_access.emit_get_global_symbol(emitter, sym_op)
    self._verify_module()
    mod_str = str(self.module)
    self.assertIn('getLoadedDialect(\\22clover\\22)', mod_str)
    self.assertIn('mlir::clover::StringType::get', mod_str)
    self.assertIn('mlir::Type()', mod_str)

  def test_emit_get_global_symbol_str_materialized_requires_context(self):
    """Materialized `@str` without a context provider raises `ValueError`."""
    sym_op = self._parse_first_op("""
        module {
          func.func @ret_str() -> !clover.clover_type<TYPE_META> {
            %s = "clover.get_global_symbol"() {name = @str}
                : () -> !clover.clover_type<TYPE_META>
            return %s : !clover.clover_type<TYPE_META>
          }
        }
        """)
    emitter = self._make_helper_emitter('ret_str_no_ctx')
    with ir.InsertionPoint(self.block):
      emitter.fn_args = [
          self._load_dummy_val('!emitc.opaque<"std::vector<mlir::Value>">')
      ]
      with self.assertRaisesRegex(
          ValueError, "Cannot resolve MLIR type symbol 'str'"
      ):
        member_access.emit_get_global_symbol(emitter, sym_op)

  def test_emit_get_global_symbol_str_isinstance_only(self):
    """`@str` used only as `isinstance` arg 1 needs no context provider."""
    sym_op = self._parse_first_op("""
        module {
          func.func @only_isinstance_str(%t: !clover.clover_type<TYPE_META>) -> i1 {
            %s = "clover.get_global_symbol"() {name = @str}
                : () -> !clover.clover_type<TYPE_META>
            %is_s = "clover.call"(%t, %s) <{callee = @isinstance}>
                : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            return %is_s : i1
          }
        }
        """)
    emitter = self._make_helper_emitter('only_isinstance_str')
    with ir.InsertionPoint(self.block):
      member_access.emit_get_global_symbol(emitter, sym_op)
    self._verify_module()
    self.assertIn('my_ns::str', str(self.module))

  def test_find_context_provider(self):
    """Checks `has_op_receiver` and `mlir::Value` > `mlir::Type` preference."""
    with ir.InsertionPoint(self.block):
      op_val = self._load_dummy_val('!emitc.opaque<"CloverOpT">')
      type_val = self._load_dummy_val('!emitc.opaque<"mlir::Type">')
      val_val = self._load_dummy_val('!emitc.opaque<"mlir::Value">')
      vec_val = self._load_dummy_val(
          '!emitc.opaque<"std::vector<mlir::Value>">'
      )

    emitter = self._make_helper_emitter(
        'h', is_verifier=False, has_op_receiver=True
    )
    emitter.fn_args = [op_val, val_val]
    self.assertEqual(member_access.find_context_provider(emitter), op_val)

    emitter = self._make_helper_emitter(
        'h', is_verifier=False, has_op_receiver=False
    )
    emitter.fn_args = [type_val, val_val]
    self.assertEqual(member_access.find_context_provider(emitter), val_val)

    emitter.fn_args = [vec_val, type_val]
    self.assertEqual(member_access.find_context_provider(emitter), type_val)

    emitter = self._make_helper_emitter(
        'v', is_verifier=True, has_op_receiver=False
    )
    emitter.fn_args = [vec_val]
    self.assertIsNone(member_access.find_context_provider(emitter))

    emitter.fn_args = []
    self.assertIsNone(member_access.find_context_provider(emitter))

  def test_non_value_type_member_named_type_uses_member_dispatch(self):
    """A struct member named `type` uses attribute dispatch, not `.getType()`."""
    op = self._parse_first_op("""
        module {
          func.func @get_type_attr(%op: !clover.typeref<test.AttrOp>) -> !clover.string {
            %s = "clover.get_instance_member"(%op) {member_name = "type"}
                : (!clover.typeref<test.AttrOp>) -> !clover.string
            return %s : !clover.string
          }
        }
        """)
    emitter = DummyMemberEmitter()
    emitter.struct_member_types['test.AttrOp'] = {
        'type': types_mod.StringType()
    }
    with ir.InsertionPoint(self.block):
      emitter.value_map[op.operands[0]] = self._load_dummy_val(
          '!emitc.opaque<"test::AttrOp">'
      )
      member_access.emit_get_instance_member(emitter, op)
    self._verify_module()
    self.assertIn('getType().str()', str(self.module))

  def test_value_type_invalid_member_raises(self):
    """Malformed IR accessing a non-`.type` member on `ValueType` raises."""
    op = self._parse_first_op("""
        module {
          func.func @bad(%v: !clover.value<i1>) -> !clover.clover_type<TYPE_META> {
            %x = "clover.get_instance_member"(%v) {member_name = "shape"}
                : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
            return %x : !clover.clover_type<TYPE_META>
          }
        }
        """)
    emitter = DummyMemberEmitter()
    with ir.InsertionPoint(self.block):
      emitter.value_map[op.operands[0]] = self._load_dummy_val(
          '!emitc.opaque<"mlir::Value">'
      )
      with self.assertRaisesRegex(
          ValueError, "Unsupported member 'shape' on ValueType"
      ):
        member_access.emit_get_instance_member(emitter, op)

  def test_optional_list_value_type_member_raises(self):
    """`OptionalType(ListType(ValueType))` raises a clear `ValueError`."""
    emitter = DummyMemberEmitter()
    opt_list_val = types_mod.OptionalType(
        types_mod.ListType(types_mod.ValueType(types_mod.FloatType()))
    )
    with ir.InsertionPoint(self.block):
      op_val = self._load_dummy_val('!emitc.opaque<"my_ns::MyOp">')
      res_t = ir.Type.parse(
          '!emitc.opaque<"std::optional<std::vector<mlir::Value>>">'
      )
      with self.assertRaisesRegex(
          ValueError, 'Unsupported optional list of ValueType member'
      ):
        member_access.emit_list_member(
            emitter,
            op_val,
            'getODSOperands(0)',
            opt_list_val,
            '',
            res_t,
            'opt_inputs',
        )

  def test_list_value_result_and_optional_value_without_ods_getter(self):
    """Infers `result_range` without `cpp_type` and typed optional getters."""
    emitter = DummyMemberEmitter()
    res_op = self._parse_first_op("""
        module {
          func.func @var_res(%op: !clover.typeref<test.VarResOp>) -> !clover.list<!clover.value<f32>> {
            %xs = "clover.get_instance_member"(%op) {member_name = "outputs"}
                : (!clover.typeref<test.VarResOp>) -> !clover.list<!clover.value<f32>>
            return %xs : !clover.list<!clover.value<f32>>
          }
        }
        """)
    opt_op = self._parse_first_op("""
        module {
          func.func @opt_val(%op: !clover.typeref<test.OptOp>) -> !clover.optional<!clover.value<i1>> {
            %x = "clover.get_instance_member"(%op) {member_name = "cond"}
                : (!clover.typeref<test.OptOp>) -> !clover.optional<!clover.value<i1>>
            return %x : !clover.optional<!clover.value<i1>>
          }
        }
        """)
    emitter.struct_member_ods_getters['test.VarResOp'] = {
        'outputs': 'getODSResults(0)'
    }
    emitter.struct_member_types['test.VarResOp'] = {
        'outputs': types_mod.ListType(
            types_mod.ValueType(types_mod.FloatType())
        ),
    }
    emitter.struct_member_types['test.OptOp'] = {
        'cond': types_mod.OptionalType(
            types_mod.ValueType(types_mod.BoolType())
        ),
    }
    with ir.InsertionPoint(self.block):
      op_val = self._load_dummy_val('!emitc.opaque<"my_ns::MyOp">')
      emitter.value_map[res_op.operands[0]] = op_val
      emitter.value_map[opt_op.operands[0]] = op_val
      member_access.emit_get_instance_member(emitter, res_op)
      member_access.emit_get_instance_member(emitter, opt_op)
    self._verify_module()
    mod_str = str(self.module)
    self.assertIn('mlir::Operation::result_range', mod_str)
    self.assertIn('getODSResults(0)', mod_str)
    self.assertIn('getCond()', mod_str)
    self.assertIn('static_cast<bool>', mod_str)

  def test_attribute_type_and_list_value_member_without_cpp_type(self):
    """Tests AttributeType `.type` and variadic ValueType list inference."""
    clover_ctx = ir.Context()
    clover_dialect.register_dialect(clover_ctx)
    clover_ctx.allow_unregistered_dialects = True
    attr_mod = ir.Module.parse(
        """
        module {
          func.func @attr_dot_type(%a: !clover.attribute<::mlir::Attribute>) -> !clover.clover_type<TYPE_META> {
            %t = "clover.get_instance_member"(%a) {member_name = "type"}
                : (!clover.attribute<::mlir::Attribute>) -> !clover.clover_type<TYPE_META>
            return %t : !clover.clover_type<TYPE_META>
          }
        }
        """,
        clover_ctx,
    )
    attr_op = list(
        list(attr_mod.body.operations)[0].regions[0].blocks[0].operations
    )[0]
    emitter = DummyMemberEmitter()
    attr_t = ir.Type.parse('!emitc.opaque<"mlir::Attribute">')
    raw_attr = self._make_val('!emitc.opaque<"mlir::Attribute">')
    op_t = ir.Type.parse('!emitc.opaque<"my_ns::MyOp">')
    raw_op = self._make_val('!emitc.opaque<"my_ns::MyOp">')
    with ir.InsertionPoint(self.block):
      op_val = ir.Operation.create(
          'emitc.load', results=[op_t], operands=[raw_op]
      ).result
      attr_val = ir.Operation.create(
          'emitc.load', results=[attr_t], operands=[raw_attr]
      ).result
      emitter.fn_args = [op_val]
      emitter.value_map[attr_op.operands[0]] = attr_val
      member_access.emit_get_instance_member(emitter, attr_op)
    mod_str = str(self.module)
    self.assertIn('llvm::dyn_cast<mlir::TypedAttr>', mod_str)
    self.assertIn('getType', mod_str)

    # Variadic ValueType list member without `cpp_type` infers `operand_range`.
    list_mod = ir.Module.parse(
        """
        module {
          func.func @var_list(%op: !clover.typeref<test.VarOp>) -> !clover.list<!clover.value<f32>> {
            %xs = "clover.get_instance_member"(%op) {member_name = "inputs"}
                : (!clover.typeref<test.VarOp>) -> !clover.list<!clover.value<f32>>
            return %xs : !clover.list<!clover.value<f32>>
          }
        }
        """,
        clover_ctx,
    )
    list_op = list(
        list(list_mod.body.operations)[0].regions[0].blocks[0].operations
    )[0]
    emitter.struct_member_ods_getters['test.VarOp'] = {
        'inputs': 'getODSOperands(0)'
    }
    emitter.struct_member_types['test.VarOp'] = {
        'inputs': types_mod.ListType(types_mod.ValueType(types_mod.FloatType()))
    }
    with ir.InsertionPoint(self.block):
      emitter.value_map[list_op.operands[0]] = op_val
      member_access.emit_get_instance_member(emitter, list_op)
    self.assertIn('getODSOperands(0)', str(self.module))

  def test_emit_get_instance_member_shape_and_elem_type_on_type_meta(self):
    clover_ctx = ir.Context()
    clover_dialect.register_dialect(clover_ctx)
    clover_ctx.allow_unregistered_dialects = True
    emitter = DummyMemberEmitter()
    mod = ir.Module.parse(
        """
        module {
          func.func @verify(%ty: !clover.clover_type<TYPE_META>) {
            %0 = "clover.get_instance_member"(%ty) {member_name = "shape"}
                : (!clover.clover_type<TYPE_META>) -> !clover.optional<!clover.list<si64>>
            %1 = "clover.get_instance_member"(%ty) {member_name = "element_type"}
                : (!clover.clover_type<TYPE_META>) -> !clover.clover_type<TYPE_META>
            func.return
          }
        }
        """,
        clover_ctx,
    )
    func_op = list(mod.body.operations)[0]
    ops = list(func_op.regions[0].blocks[0].operations)
    type_emitc_t = ir.Type.parse('!emitc.opaque<"mlir::Type">')
    raw_type_var = self._make_val('!emitc.opaque<"mlir::Type">')
    with ir.InsertionPoint(self.block):
      emitter.value_map[ops[0].operands[0]] = ir.Operation.create(
          'emitc.load', results=[type_emitc_t], operands=[raw_type_var]
      ).result
      member_access.emit_get_instance_member(emitter, ops[0])
      member_access.emit_get_instance_member(emitter, ops[1])
    self._verify_module()
    mod_str = str(self.module)
    self.assertIn('llvm::cast<mlir::ShapedType>', mod_str)
    self.assertIn('getElementType', mod_str)
    self.assertNotIn('getType', mod_str)

  def test_emit_get_instance_member_rejects_unknown_type_meta_member(self):
    clover_ctx = ir.Context()
    clover_dialect.register_dialect(clover_ctx)
    clover_ctx.allow_unregistered_dialects = True
    emitter = DummyMemberEmitter()
    mod = ir.Module.parse(
        """
        module {
          func.func @verify(%ty: !clover.clover_type<TYPE_META>) {
            %0 = "clover.get_instance_member"(%ty) {member_name = "layout"}
                : (!clover.clover_type<TYPE_META>) -> si64
            func.return
          }
        }
        """,
        clover_ctx,
    )
    func_op = list(mod.body.operations)[0]
    op = list(func_op.regions[0].blocks[0].operations)[0]
    type_emitc_t = ir.Type.parse('!emitc.opaque<"mlir::Type">')
    raw_type_var = self._make_val('!emitc.opaque<"mlir::Type">')
    with ir.InsertionPoint(self.block):
      emitter.value_map[op.operands[0]] = ir.Operation.create(
          'emitc.load', results=[type_emitc_t], operands=[raw_type_var]
      ).result
      with self.assertRaisesRegex(
          ValueError, r"Unsupported member 'layout' on TypeMetaType"
      ):
        member_access.emit_get_instance_member(emitter, op)


if __name__ == '__main__':
  absltest.main()
