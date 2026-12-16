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

"""Tests for clover types parser."""

from absl.testing import absltest
from clover import floating_point as fp
from clover import types
from mlir import ir


class TypesTest(absltest.TestCase):

  def test_parse_standard_types(self):
    # i1
    t_i1 = types.parse_clover_type('i1')
    self.assertIsInstance(t_i1, types.BoolType)
    self.assertEqual(t_i1.name(), 'bool')

    # si64
    t_si64 = types.parse_clover_type('si64')
    self.assertIsInstance(t_si64, types.IntegerType)
    self.assertEqual(t_si64.width, 64)
    self.assertEqual(t_si64.name(), 'int<64>')

    # f32
    t_f32 = types.parse_clover_type('f32')
    self.assertEqual(t_f32.name(), 'f32')
    self.assertIsInstance(t_f32, types.FloatType)
    self.assertEqual(t_f32.fmt, fp.FloatFormat.F32)

    # f64
    t_f64 = types.parse_clover_type('f64')
    self.assertEqual(t_f64.name(), 'f64')
    self.assertIsInstance(t_f64, types.FloatType)
    self.assertEqual(t_f64.fmt, fp.FloatFormat.F64)

    # test more float types
    t_f16 = types.parse_clover_type('f16')
    self.assertEqual(t_f16.name(), 'f16')
    self.assertIsInstance(t_f16, types.FloatType)
    self.assertEqual(t_f16.fmt, fp.FloatFormat.F16)

    t_bf16 = types.parse_clover_type('bf16')
    self.assertEqual(t_bf16.name(), 'bf16')
    self.assertIsInstance(t_bf16, types.FloatType)
    self.assertEqual(t_bf16.fmt, fp.FloatFormat.BF16)

    t_f8 = types.parse_clover_type('f8E4M3FNUZ')
    self.assertEqual(t_f8.name(), 'f8E4M3FNUZ')
    self.assertIsInstance(t_f8, types.FloatType)
    self.assertEqual(t_f8.fmt, fp.FloatFormat.F8_E4M3FNUZ)

    # test integer signedness parsing
    t_ui16 = types.parse_clover_type('ui16')
    self.assertIsInstance(t_ui16, types.IntegerType)
    self.assertEqual(t_ui16.width, 16)
    self.assertFalse(t_ui16.signed)
    self.assertTrue(t_ui16.is_unsigned)
    self.assertEqual(t_ui16.name(), 'int<16>')

    t_i32 = types.parse_clover_type('i32')
    self.assertIsInstance(t_i32, types.IntegerType)
    self.assertEqual(t_i32.width, 32)
    self.assertIsNone(t_i32.signed)
    self.assertFalse(t_i32.is_unsigned)
    self.assertFalse(types.IntegerType(32, signed=True).is_unsigned)
    self.assertEqual(t_i32.name(), 'int<32>')

    # test wildcard parsing
    t_f_wildcard = types.parse_clover_type('f*')
    self.assertIsInstance(t_f_wildcard, types.FloatType)
    self.assertIsNone(t_f_wildcard.fmt)
    self.assertEqual(t_f_wildcard.name(), 'float<*>')

    t_i_wildcard = types.parse_clover_type('i*')
    self.assertIsInstance(t_i_wildcard, types.IntegerType)
    self.assertIsNone(t_i_wildcard.width)
    self.assertIsNone(t_i_wildcard.signed)
    self.assertEqual(t_i_wildcard.name(), 'int<*>')

    t_si_wildcard = types.parse_clover_type('si*')
    self.assertIsInstance(t_si_wildcard, types.IntegerType)
    self.assertIsNone(t_si_wildcard.width)
    self.assertTrue(t_si_wildcard.signed)
    self.assertEqual(t_si_wildcard.name(), 'int<*>')

  def test_parse_aliases(self):
    # int -> i64
    t_int = types.parse_clover_type('int')
    self.assertIsInstance(t_int, types.IntegerType)
    self.assertEqual(t_int.width, 64)
    self.assertEqual(t_int.name(), 'int<64>')

    # float -> f32
    t_float = types.parse_clover_type('float')
    self.assertIsInstance(t_float, types.FloatType)
    self.assertEqual(t_float.fmt, fp.FloatFormat.F32)
    self.assertEqual(t_float.name(), 'f32')

    # str -> !clover.string
    t_str = types.parse_clover_type('str')
    self.assertIsInstance(t_str, types.StringType)
    self.assertEqual(t_str.name(), 'string')

  def test_parse_dialect_types(self):
    # !clover.string
    t_str = types.parse_clover_type('!clover.string')
    self.assertIsInstance(t_str, types.StringType)
    self.assertEqual(t_str.name(), 'string')

    # !clover.runtime_type
    t_rt = types.parse_clover_type('!clover.runtime_type')
    self.assertIsInstance(t_rt, types.RuntimeType)
    self.assertEqual(t_rt.name(), 'runtime_type')

    # !clover.none
    t_none = types.parse_clover_type('!clover.none')
    self.assertEqual(t_none.name(), 'none')

    # !clover.attribute<::mlir::ElementsAttr>
    t_attr = types.parse_clover_type('!clover.attribute<::mlir::ElementsAttr>')
    self.assertIsInstance(t_attr, types.AttributeType)
    self.assertEqual(t_attr.storage_type, '::mlir::ElementsAttr')
    self.assertEqual(t_attr.get_member('type'), types.TypeMetaType())
    self.assertEqual(t_attr.get_member_type('type'), types.TypeMetaType())
    with self.assertRaisesRegex(ValueError, 'Member nonexistent not found'):
      t_attr.get_member('nonexistent')

  def test_parse_parameterized_types(self):
    # !clover.optional<si64>
    t_opt = types.parse_clover_type('!clover.optional<si64>')
    self.assertIsInstance(t_opt, types.OptionalType)
    self.assertIsInstance(t_opt.inner_type, types.IntegerType)
    self.assertEqual(t_opt.inner_type.width, 64)
    self.assertEqual(t_opt.name(), 'optional<int<64>>')

    # !clover.list<!clover.string>
    t_list = types.parse_clover_type('!clover.list<!clover.string>')
    self.assertEqual(t_list.name(), 'list<string>')

  def test_parse_nested_types(self):
    # !clover.optional<!clover.list<i1>>
    t_nested = types.parse_clover_type('!clover.optional<!clover.list<i1>>')
    self.assertEqual(t_nested.name(), 'optional<list<bool>>')

  def test_parse_function_types(self):
    # (si64, !clover.string) -> !clover.none
    t_func1 = types.parse_clover_type('(si64, !clover.string) -> !clover.none')
    self.assertEqual(t_func1.name(), 'func<(int<64>, string) -> none>')
    self.assertEqual(t_func1.mnemonic(), 'function<si64, str -> none>')

    # () -> ()
    t_func2 = types.parse_clover_type('() -> ()')
    self.assertEqual(t_func2.name(), 'func<() -> void>')
    self.assertEqual(t_func2.mnemonic(), 'function< -> none>')

    wildcard_func = types.FunctionType(
        inputs=[types.IntegerType(None, signed=True), types.AnyType()],
        output=types.FloatType(None),
    )
    concrete_func = types.FunctionType(
        inputs=[types.IntegerType(32, signed=True), types.StringType()],
        output=types.FloatType(fp.FloatFormat.F32),
    )
    mismatch_func = types.FunctionType(
        inputs=[types.IntegerType(32, signed=False), types.StringType()],
        output=types.FloatType(fp.FloatFormat.F32),
    )
    self.assertTrue(wildcard_func.describes(concrete_func))
    self.assertFalse(wildcard_func.describes(mismatch_func))
    self.assertFalse(concrete_func.describes(wildcard_func))

  def test_parse_user_types(self):
    # !clover.my_enum
    t_enum = types.parse_clover_type('!clover.typeref<my_enum>')
    self.assertIsInstance(t_enum, types.TypeRef)
    self.assertEqual(t_enum.name(), 'my_enum')

    # !clover.clover.compare_op
    t_comp = types.parse_clover_type('!clover.typeref<clover.compare_op>')
    self.assertIsInstance(t_comp, types.TypeRef)
    self.assertEqual(t_comp.name(), 'clover.compare_op')

  def test_parse_struct_types(self):
    # 1. Parsing an empty struct
    t_empty = types.parse_clover_type('!clover.struct<EmptyStruct>')
    self.assertIsInstance(t_empty, types.StructType)
    self.assertEqual(t_empty._name, 'EmptyStruct')
    self.assertEqual(t_empty.members, {})

    # 2. Parsing a simple struct with primitive members
    t_simple = types.parse_clover_type(
        '!clover.struct<MyStruct, count: si32, flag: i1>'
    )
    self.assertIsInstance(t_simple, types.StructType)
    self.assertEqual(t_simple._name, 'MyStruct')
    self.assertLen(t_simple.members, 2)
    self.assertIsInstance(t_simple.members['count'], types.IntegerType)
    self.assertEqual(t_simple.members['count'].width, 32)
    self.assertIsInstance(t_simple.members['flag'], types.BoolType)

    # 3. Parsing a nested struct
    t_nested = types.parse_clover_type(
        '!clover.struct<Outer, nested: !clover.struct<Inner, val: f32>>'
    )
    self.assertIsInstance(t_nested, types.StructType)
    self.assertEqual(t_nested._name, 'Outer')
    self.assertIn('nested', t_nested.members)
    t_inner = t_nested.members['nested']
    self.assertIsInstance(t_inner, types.StructType)
    self.assertEqual(t_inner._name, 'Inner')
    self.assertIsInstance(t_inner.members['val'], types.FloatType)
    self.assertEqual(t_inner.members['val'].fmt, fp.FloatFormat.F32)

    # 4. Structural equality
    # Identical structs are equal
    t_simple2 = types.parse_clover_type(
        '!clover.struct<MyStruct, count: si32, flag: i1>'
    )
    self.assertEqual(t_simple, t_simple2)

    # Structs with different names but same members are not equal
    t_diff_name = types.parse_clover_type(
        '!clover.struct<OtherStruct, count: si32, flag: i1>'
    )
    self.assertNotEqual(t_simple, t_diff_name)

    # Structs with same name but different member names or types are not equal
    t_diff_member_name = types.parse_clover_type(
        '!clover.struct<MyStruct, amount: si32, flag: i1>'
    )
    self.assertNotEqual(t_simple, t_diff_member_name)

    t_diff_member_type = types.parse_clover_type(
        '!clover.struct<MyStruct, count: si64, flag: i1>'
    )
    self.assertNotEqual(t_simple, t_diff_member_type)

    t_diff_member_count = types.parse_clover_type(
        '!clover.struct<MyStruct, count: si32>'
    )
    self.assertNotEqual(t_simple, t_diff_member_count)

    # 5. Hashing
    self.assertEqual(hash(t_simple), hash(t_simple2))

  def test_structural_equality(self):
    self.assertEqual(
        types.parse_clover_type('i1'), types.parse_clover_type('i1')
    )
    self.assertEqual(
        types.parse_clover_type('si64'), types.parse_clover_type('si64')
    )
    self.assertNotEqual(
        types.parse_clover_type('si64'), types.parse_clover_type('si32')
    )
    self.assertEqual(
        types.parse_clover_type('!clover.optional<si64>'),
        types.parse_clover_type('!clover.optional<si64>'),
    )
    self.assertEqual(
        types.parse_clover_type('(si64, !clover.string) -> !clover.none'),
        types.parse_clover_type('(si64, !clover.string) -> !clover.none'),
    )
    self.assertEqual(
        hash(types.parse_clover_type('!clover.optional<si64>')),
        hash(types.parse_clover_type('!clover.optional<si64>')),
    )

  def test_runtime_type_equality(self):
    rt1 = types.RuntimeType()
    rt2 = types.RuntimeType()
    int_type = types.IntegerType()
    str_type = types.StringType()

    self.assertEqual(rt1, rt2)
    self.assertNotEqual(rt1, int_type)
    self.assertNotEqual(rt1, str_type)

  def test_struct_type_equality_programmatic(self):
    int_type = types.IntegerType()
    str_type = types.StringType()

    s1 = types.StructType('MyStruct', {'a': int_type})
    s2 = types.StructType('MyStruct', {'a': int_type})
    s3 = types.StructType('MyStruct', {'a': str_type})
    s4 = types.StructType('MyStruct', {'b': int_type})
    s5 = types.StructType('OtherStruct', {'a': int_type})

    self.assertEqual(s1, s2)
    self.assertNotEqual(s1, s3)
    self.assertNotEqual(s1, s4)
    self.assertNotEqual(s1, s5)

  def test_runtime_type_member_access(self):
    rt = types.RuntimeType()
    with self.assertRaises(ValueError):
      rt.get_member_type('member')

  def test_integer_type_parametrization(self):
    int_default = types.IntegerType()
    int_signed_32 = types.IntegerType(width=32, signed=True)
    int_unsigned_64 = types.IntegerType(width=64, signed=False)
    int_signless_16 = types.IntegerType(width=16, signed=None)

    self.assertIsNone(int_default.width)
    self.assertIsNone(int_default.signed)
    self.assertEqual(int_default.name(), 'int<*>')
    self.assertEqual(int_default.mnemonic(), 'i*')
    self.assertEqual(
        int_default.concretize(), types.IntegerType(width=64, signed=True)
    )
    self.assertEqual(
        types.IntegerType(width=None, signed=True).concretize(),
        types.IntegerType(width=64, signed=True),
    )
    self.assertEqual(
        types.IntegerType(width=None, signed=False).concretize(),
        types.IntegerType(width=64, signed=False),
    )

    for invalid_int in ('i0', 'si0', 'ui0', 'i²', 'si²', 'ui²', 'x32', 'i-8'):
      with self.subTest(invalid_int=invalid_int):
        self.assertFalse(types.IntegerType.matches(invalid_int))
        with self.assertRaises(ValueError):
          types.IntegerType.parse(invalid_int)

    self.assertEqual(int_signed_32.mnemonic(), 'si32')
    self.assertEqual(int_unsigned_64.mnemonic(), 'ui64')
    self.assertEqual(int_signless_16.mnemonic(), 'i16')

    self.assertEqual(int_signed_32, types.IntegerType(width=32, signed=True))
    self.assertNotEqual(int_signed_32, int_unsigned_64)
    self.assertNotEqual(
        int_signed_32, types.IntegerType(width=32, signed=False)
    )

  def test_float_type_parametrization(self):
    float_32 = types.FloatType(fp.FloatFormat.F32)
    float_64 = types.FloatType(fp.FloatFormat.F64)

    self.assertEqual(float_32.mnemonic(), 'f32')
    self.assertEqual(float_64.mnemonic(), 'f64')

    self.assertEqual(float_32, types.FloatType(fp.FloatFormat.F32))
    self.assertNotEqual(float_32, float_64)

  def test_type_meta_type_equality_and_hash(self):
    meta_f32_1 = types.TypeMetaType(types.FloatType(fp.FloatFormat.F32))
    meta_f32_2 = types.TypeMetaType(types.FloatType(fp.FloatFormat.F32))
    meta_none = types.TypeMetaType(None)
    meta_f64 = types.TypeMetaType(types.FloatType(fp.FloatFormat.F64))

    self.assertEqual(meta_f32_1, meta_f32_2)
    self.assertEqual(hash(meta_f32_1), hash(meta_f32_2))

    self.assertNotEqual(meta_f32_1, meta_none)
    self.assertNotEqual(meta_f32_1, meta_f64)

  def test_type_meta_type_string_representation(self):
    self.assertEqual(
        str(types.TypeMetaType(types.FloatType(fp.FloatFormat.F32))),
        'type_meta<f32>',
    )
    self.assertEqual(str(types.TypeMetaType()), 'type_meta')

  def test_wildcard_matching(self):
    # Width wildcard matches any width
    int_wildcard = types.IntegerType(width=None, signed=True)
    self.assertTrue(int_wildcard.describes(types.IntegerType(32, signed=True)))
    self.assertTrue(int_wildcard.describes(types.IntegerType(64, signed=True)))
    self.assertFalse(
        int_wildcard.describes(types.IntegerType(64, signed=False))
    )
    self.assertFalse(int_wildcard.describes(types.IntegerType(64, signed=None)))

    # Format wildcard matches any float format
    float_wildcard = types.FloatType(None)
    self.assertTrue(
        float_wildcard.describes(types.FloatType(fp.FloatFormat.F32))
    )
    self.assertTrue(
        float_wildcard.describes(types.FloatType(fp.FloatFormat.F64))
    )
    self.assertTrue(
        float_wildcard.describes(types.FloatType(fp.FloatFormat.F8_E4M3FNUZ))
    )

  def test_list_type_describes(self):
    any_list = types.ListType(types.AnyType())
    int64_list = types.ListType(types.IntegerType(64))
    int_list = types.ListType(types.IntegerType(32))
    signed_int_list = types.ListType(types.IntegerType(32, signed=True))
    str_list = types.ListType(types.StringType())
    unsigned_int_list = types.ListType(types.IntegerType(32, signed=False))
    wildcard_int_list = types.ListType(types.IntegerType(None, signed=True))

    self.assertTrue(int_list.describes(int_list))
    self.assertFalse(int_list.describes(int64_list))
    self.assertFalse(int_list.describes(types.IntegerType(32)))

    # Wildcard and AnyType element describes
    self.assertTrue(any_list.describes(int_list))
    self.assertTrue(any_list.describes(str_list))
    self.assertTrue(wildcard_int_list.describes(signed_int_list))
    self.assertFalse(wildcard_int_list.describes(unsigned_int_list))

    # Nested list types
    nested_any_list = types.ListType(any_list)
    nested_int_list = types.ListType(int_list)
    nested_str_list = types.ListType(str_list)

    self.assertTrue(nested_any_list.describes(nested_int_list))
    self.assertTrue(nested_any_list.describes(nested_str_list))
    self.assertFalse(nested_int_list.describes(nested_str_list))

  def test_optional_type_describes(self):
    any_opt = types.OptionalType(types.AnyType())
    int64_opt = types.OptionalType(types.IntegerType(64))
    int_opt = types.OptionalType(types.IntegerType(32))

    self.assertTrue(any_opt.describes(int_opt))
    self.assertTrue(
        types.OptionalType(types.AnyType()).describes(
            types.OptionalType(types.IntegerType(32))
        )
    )
    self.assertTrue(int_opt.describes(int_opt))
    self.assertFalse(int_opt.describes(int64_opt))
    self.assertFalse(int_opt.describes(types.IntegerType(32)))

  def test_mlir_lowering(self):
    with ir.Context():
      # Integers
      self.assertEqual(
          str(types.IntegerType(8, signed=True).to_mlir_type()), 'si8'
      )
      self.assertEqual(
          str(types.IntegerType(16, signed=False).to_mlir_type()), 'ui16'
      )
      self.assertEqual(
          str(types.IntegerType(32, signed=None).to_mlir_type()), 'i32'
      )

      # Floats
      self.assertEqual(
          str(types.FloatType(fp.FloatFormat.F16).to_mlir_type()), 'f16'
      )
      self.assertEqual(
          str(types.FloatType(fp.FloatFormat.BF16).to_mlir_type()), 'bf16'
      )
      self.assertEqual(
          str(types.FloatType(fp.FloatFormat.F32).to_mlir_type()), 'f32'
      )
      self.assertEqual(
          str(types.FloatType(fp.FloatFormat.F8_E4M3FNUZ).to_mlir_type()),
          'f8E4M3FNUZ',
      )

      # Wildcard lowering auto-concretizes
      self.assertEqual(
          str(types.IntegerType(width=None, signed=True).to_mlir_type()),
          'si64',
      )
      self.assertEqual(str(types.FloatType(None).to_mlir_type()), 'f32')

  def test_compute_lub(self):
    # Same types
    self.assertEqual(
        types.compute_lub(types.IntegerType(32), types.IntegerType(32)),
        types.IntegerType(32),
    )

    # Different represented types for TypeMetaType
    self.assertEqual(
        types.compute_lub(
            types.TypeMetaType(types.IntegerType(32)),
            types.TypeMetaType(types.FloatType()),
        ),
        types.TypeMetaType(None),
    )

    # Integer types with different width / signedness
    self.assertEqual(
        types.compute_lub(
            types.IntegerType(32, signed=True),
            types.IntegerType(64, signed=True),
        ),
        types.IntegerType(None, signed=True),
    )
    self.assertEqual(
        types.compute_lub(
            types.IntegerType(32, signed=True),
            types.IntegerType(32, signed=False),
        ),
        types.IntegerType(32, signed=None),
    )

    # Float types
    self.assertEqual(
        types.compute_lub(
            types.FloatType(fp.FloatFormat.F32),
            types.FloatType(fp.FloatFormat.F64),
        ),
        types.FloatType(None),
    )

    # Optionals and NoneType
    self.assertEqual(
        types.compute_lub(
            types.OptionalType(types.IntegerType(32)),
            types.OptionalType(types.IntegerType(64)),
        ),
        types.OptionalType(types.IntegerType(None)),
    )
    self.assertEqual(
        types.compute_lub(
            types.OptionalType(types.IntegerType(32)),
            types.IntegerType(32),
        ),
        types.OptionalType(types.IntegerType(32)),
    )
    self.assertEqual(
        types.compute_lub(
            types.OptionalType(types.IntegerType(32)),
            types.NoneType(),
        ),
        types.OptionalType(types.IntegerType(32)),
    )
    self.assertEqual(
        types.compute_lub(
            types.NoneType(),
            types.OptionalType(types.IntegerType(32)),
        ),
        types.OptionalType(types.IntegerType(32)),
    )
    self.assertEqual(
        types.compute_lub(types.IntegerType(32), types.NoneType()),
        types.OptionalType(types.IntegerType(32)),
    )
    self.assertEqual(
        types.compute_lub(types.NoneType(), types.IntegerType(32)),
        types.OptionalType(types.IntegerType(32)),
    )
    with self.assertRaises(ValueError):
      types.compute_lub(types.NoneType(), types.UnresolvedListType())
    with self.assertRaises(ValueError):
      types.compute_lub(types.UnresolvedListType(), types.NoneType())

    # AnyType fallback
    self.assertEqual(
        types.compute_lub(types.IntegerType(32), types.AnyType()),
        types.AnyType(),
    )

    # No common supertype
    with self.assertRaises(ValueError):
      types.compute_lub(types.IntegerType(32), types.FloatType())

  def test_integer_check_range(self):
    si8 = types.IntegerType(8, signed=True)
    self.assertTrue(si8.check_range(-128))
    self.assertTrue(si8.check_range(127))
    self.assertFalse(si8.check_range(-129))
    self.assertFalse(si8.check_range(128))

    ui8 = types.IntegerType(8, signed=False)
    self.assertTrue(ui8.check_range(0))
    self.assertTrue(ui8.check_range(255))
    self.assertFalse(ui8.check_range(-1))
    self.assertFalse(ui8.check_range(256))

    i8 = types.IntegerType(8, signed=None)
    self.assertTrue(i8.check_range(-128))
    self.assertTrue(i8.check_range(255))
    self.assertFalse(i8.check_range(-129))
    self.assertFalse(i8.check_range(256))

    int_unbounded = types.IntegerType(None)
    self.assertTrue(int_unbounded.check_range(1000000000))

  def test_can_compare_with(self):
    int32 = types.IntegerType(32)
    int64 = types.IntegerType(64)
    int_generic = types.IntegerType(None)
    float32 = types.FloatType(fp.FloatFormat.F32)
    float_generic = types.FloatType(None)
    meta_int32 = types.TypeMetaType(int32)
    meta_float32 = types.TypeMetaType(float32)

    self.assertTrue(int32.can_compare_with(int32))
    self.assertFalse(int32.can_compare_with(int64))
    self.assertTrue(int32.can_compare_with(int_generic))
    self.assertFalse(int32.can_compare_with(float32))

    self.assertTrue(float32.can_compare_with(float32))
    self.assertTrue(float32.can_compare_with(float_generic))

    # TypeMetaType behavior (can compare with any TypeMetaType)
    self.assertTrue(meta_int32.can_compare_with(meta_int32))
    self.assertTrue(meta_int32.can_compare_with(meta_float32))
    self.assertFalse(meta_int32.can_compare_with(int32))

  def test_unresolved_list_type(self):
    unresolved = types.UnresolvedListType()
    self.assertEqual(unresolved.name(), 'unresolved_list')
    self.assertEqual(unresolved.mnemonic(), 'unresolved_list')
    self.assertFalse(types.UnresolvedListType.matches('unresolved_list'))
    with self.assertRaisesRegex(
        NotImplementedError, 'cannot be parsed from string'
    ):
      types.UnresolvedListType.parse('unresolved_list')
    self.assertEqual(unresolved, types.UnresolvedListType())
    self.assertNotEqual(unresolved, types.ListType(types.IntegerType(32)))
    self.assertIs(unresolved.__eq__(types.IntegerType(32)), NotImplemented)
    self.assertEqual(hash(unresolved), hash(types.UnresolvedListType()))
    with self.assertRaisesRegex(
        ValueError, 'Cannot convert unresolved list to MLIR type'
    ):
      unresolved.to_mlir_type()
    self.assertFalse(
        unresolved.describes(types.ListType(types.IntegerType(32)))
    )
    self.assertFalse(
        types.ListType(types.IntegerType(32)).describes(unresolved)
    )
    self.assertTrue(unresolved.is_unresolved())
    self.assertTrue(types.ListType(unresolved).is_unresolved())
    self.assertFalse(types.ListType(types.IntegerType(32)).is_unresolved())
    self.assertFalse(unresolved.can_compare_with(unresolved))
    self.assertFalse(
        types.ListType(unresolved).can_compare_with(types.ListType(unresolved))
    )
    self.assertFalse(types.AnyType().describes(unresolved))
    self.assertFalse(types.AnyType().describes(types.ListType(unresolved)))

  def test_compute_lub_with_unresolved_list(self):
    unresolved = types.UnresolvedListType()
    int64_list = types.ListType(types.IntegerType(64))
    self.assertEqual(types.compute_lub(int64_list, unresolved), int64_list)
    self.assertEqual(types.compute_lub(unresolved, int64_list), int64_list)
    nested_int64 = types.ListType(int64_list)
    nested_unresolved = types.ListType(unresolved)
    self.assertEqual(
        types.compute_lub(nested_int64, nested_unresolved), nested_int64
    )
    self.assertEqual(
        types.compute_lub(nested_unresolved, nested_int64), nested_int64
    )
    with self.assertRaisesRegex(ValueError, 'No common supertype'):
      types.compute_lub(types.AnyType(), unresolved)
    with self.assertRaisesRegex(ValueError, 'No common supertype'):
      types.compute_lub(unresolved, types.AnyType())

  def test_complex_and_quantized_types(self):
    for spell in ('complex', 'Complex'):
      with self.subTest(spell=spell):
        self.assertTrue(types.ComplexType.matches(spell))
        t_complex = types.parse_clover_type(spell)
        self.assertIsInstance(t_complex, types.ComplexType)
        self.assertIsNone(t_complex.element_type)
        self.assertEqual(t_complex.name(), 'complex')
        self.assertEqual(t_complex.mnemonic(), 'complex')

    for spell in ('ComplexF32', 'complex<f32>'):
      with self.subTest(spell=spell):
        self.assertTrue(types.ComplexType.matches(spell))
        t_complex = types.parse_clover_type(spell)
        self.assertIsInstance(t_complex, types.ComplexType)
        self.assertEqual(
            t_complex.element_type, types.FloatType(fp.FloatFormat.F32)
        )
        self.assertEqual(t_complex.name(), 'complex<f32>')
        self.assertEqual(t_complex.mnemonic(), 'complex<f32>')

    with ir.Context():
      self.assertEqual(
          str(
              types.ComplexType(
                  types.FloatType(fp.FloatFormat.F32)
              ).to_mlir_type()
          ),
          'complex<f32>',
      )

    t_quant = types.parse_clover_type('quantized')
    self.assertIsInstance(t_quant, types.QuantizedType)
    self.assertIsNone(t_quant.storage_type)
    self.assertIsNone(t_quant.expressed_type)
    self.assertEqual(t_quant.name(), 'quantized')
    self.assertEqual(t_quant.mnemonic(), 'quantized')

    t_quant_concrete = types.parse_clover_type('quantized<si8, f32>')
    self.assertIsInstance(t_quant_concrete, types.QuantizedType)
    self.assertEqual(
        t_quant_concrete.storage_type, types.IntegerType(8, signed=True)
    )
    self.assertEqual(
        t_quant_concrete.expressed_type, types.FloatType(fp.FloatFormat.F32)
    )
    self.assertEqual(t_quant_concrete.name(), 'quantized<int<8>, f32>')
    self.assertEqual(t_quant_concrete.mnemonic(), 'quantized<si8, f32>')
    self.assertTrue(t_quant.describes(t_quant_concrete))
    self.assertFalse(t_quant_concrete.describes(t_quant))
    self.assertEqual(
        types.compute_lub(
            types.parse_clover_type('quantized<si8, f32>'),
            types.parse_clover_type('quantized<si16, f32>'),
        ),
        types.QuantizedType(
            storage_type=types.IntegerType(None, signed=True),
            expressed_type=types.FloatType(fp.FloatFormat.F32),
        ),
    )

  def test_integer_is_signless(self):
    self.assertFalse(types.IntegerType(32, signed=True).is_signless)
    self.assertFalse(types.IntegerType(32, signed=False).is_signless)
    self.assertTrue(types.IntegerType(32, signed=None).is_signless)
    self.assertFalse(types.IntegerType(None, signed=True).is_signless)
    self.assertFalse(types.IntegerType(None, signed=False).is_signless)
    self.assertTrue(types.IntegerType(None, signed=None).is_signless)

  def test_unwrap_optional(self):
    non_opt = types.IntegerType(32, signed=True)
    unwrapped, is_opt = types.unwrap_optional(non_opt)
    self.assertEqual(unwrapped, types.IntegerType(32, signed=True))
    self.assertFalse(is_opt)

    non_opt_str = types.StringType()
    unwrapped_str, is_opt_str = types.unwrap_optional(non_opt_str)
    self.assertEqual(unwrapped_str, types.StringType())
    self.assertFalse(is_opt_str)

    opt = types.OptionalType(types.StringType())
    unwrapped_opt, is_opt_opt = types.unwrap_optional(opt)
    self.assertEqual(unwrapped_opt, types.StringType())
    self.assertTrue(is_opt_opt)

    nested_opt = types.OptionalType(
        types.OptionalType(types.FloatType(fp.FloatFormat.F32))
    )
    unwrapped_nested, is_opt_nested = types.unwrap_optional(nested_opt)
    self.assertEqual(
        unwrapped_nested,
        types.OptionalType(types.FloatType(fp.FloatFormat.F32)),
    )
    self.assertTrue(is_opt_nested)

    unwrapped_none, is_opt_none = types.unwrap_optional(None)
    self.assertIsNone(unwrapped_none)
    self.assertFalse(is_opt_none)

  def test_constrained_string_type(self):
    t_unconstrained = types.StringType()
    self.assertEqual(t_unconstrained.values, ())
    self.assertEqual(t_unconstrained.name(), 'string')
    self.assertEqual(t_unconstrained.mnemonic(), 'str')

    t_ab = types.StringType(('A', 'B'))
    self.assertEqual(t_ab.values, ('A', 'B'))
    self.assertEqual(t_ab.name(), "string<'A', 'B'>")
    self.assertEqual(t_ab.mnemonic(), 'str')

    t_ab_list = types.StringType(['A', 'B'])
    self.assertEqual(t_ab, t_ab_list)
    self.assertEqual(hash(t_ab), hash(t_ab_list))

    t_a = types.StringType(('A',))
    self.assertNotEqual(t_ab, t_a)
    self.assertNotEqual(t_ab, t_unconstrained)
    self.assertNotEqual(t_a, t_unconstrained)

    self.assertTrue(t_ab.can_compare_with(t_unconstrained))
    self.assertTrue(t_ab.can_compare_with(t_a))
    self.assertTrue(t_unconstrained.can_compare_with(t_ab))
    self.assertFalse(t_ab.can_compare_with(types.IntegerType(32)))

    # describes (subset semantics)
    self.assertTrue(t_unconstrained.describes(t_a))
    self.assertTrue(t_unconstrained.describes(t_ab))
    self.assertTrue(t_unconstrained.describes(t_unconstrained))
    self.assertTrue(t_ab.describes(t_a))
    self.assertTrue(t_ab.describes(t_ab))
    self.assertFalse(t_a.describes(t_ab))
    self.assertFalse(t_a.describes(t_unconstrained))
    self.assertFalse(t_ab.describes(t_unconstrained))
    self.assertFalse(t_ab.describes(types.IntegerType(32)))

    # compute_lub
    self.assertEqual(types.compute_lub(t_a, t_a), t_a)
    self.assertEqual(types.compute_lub(t_a, t_ab), t_unconstrained)
    self.assertEqual(
        types.compute_lub(t_a, types.StringType(('B',))), t_unconstrained
    )
    self.assertEqual(types.compute_lub(t_ab, t_unconstrained), t_unconstrained)

  def test_string_values_helpers(self):
    allowed = ('X', 'Y')
    str_unconstrained = types.StringType()
    str_constrained = types.StringType(allowed)

    # with_string_values
    self.assertEqual(
        types.with_string_values(str_unconstrained, allowed), str_constrained
    )
    self.assertEqual(
        types.with_string_values(
            types.OptionalType(str_unconstrained), allowed
        ),
        types.OptionalType(str_constrained),
    )
    self.assertEqual(
        types.with_string_values(types.ListType(str_unconstrained), allowed),
        types.ListType(str_constrained),
    )
    self.assertEqual(
        types.with_string_values(types.IntegerType(32), allowed),
        types.IntegerType(32),
    )

    # without_string_values
    self.assertEqual(
        types.without_string_values(str_constrained), str_unconstrained
    )
    self.assertEqual(
        types.without_string_values(types.OptionalType(str_constrained)),
        types.OptionalType(str_unconstrained),
    )
    self.assertEqual(
        types.without_string_values(types.ListType(str_constrained)),
        types.ListType(str_unconstrained),
    )
    self.assertEqual(
        types.without_string_values(types.IntegerType(32)),
        types.IntegerType(32),
    )

  def test_struct_hierarchy_and_inherited_members(self):
    shape_t = types.OptionalType(types.ListType(types.IntegerType()))
    elem_t = types.TypeMetaType()
    shaped = types.StructType(
        'shaped',
        members={'element_type': elem_t, 'shape': shape_t},
    )
    tensor = types.StructType('tensor', parent=shaped)
    ranked_tensor = types.StructType(
        'ranked_tensor',
        members={'shape': types.ListType(types.IntegerType())},
        parent=tensor,
    )
    unrelated = types.StructType('other')

    # Ancestors & subtyping.
    self.assertEqual(shaped.ancestors(), (shaped,))
    self.assertEqual(tensor.ancestors(), (tensor, shaped))
    self.assertEqual(ranked_tensor.ancestors(), (ranked_tensor, tensor, shaped))
    self.assertTrue(shaped.is_subtype_of(shaped))
    self.assertTrue(tensor.is_subtype_of(shaped))
    self.assertTrue(ranked_tensor.is_subtype_of(shaped))
    self.assertTrue(ranked_tensor.is_subtype_of(tensor))
    self.assertFalse(shaped.is_subtype_of(tensor))
    self.assertFalse(tensor.is_subtype_of(unrelated))
    self.assertFalse(tensor.is_subtype_of(types.IntegerType(32)))

    # describes() delegates to is_subtype_of().
    self.assertTrue(shaped.describes(tensor))
    self.assertTrue(shaped.describes(ranked_tensor))
    self.assertTrue(types.StructType('shaped').describes(tensor))
    self.assertFalse(tensor.describes(shaped))
    self.assertFalse(types.StructType('').describes(tensor))

    # Inherited members & child override.
    self.assertTrue(tensor.has_member('shape'))
    self.assertTrue(tensor.has_member('element_type'))
    self.assertFalse(tensor.has_member('missing'))
    self.assertEqual(tensor.get_member('shape'), shape_t)
    self.assertEqual(tensor.get_member('element_type'), elem_t)
    self.assertEqual(
        ranked_tensor.get_member('shape'),
        types.ListType(types.IntegerType()),
    )
    self.assertEqual(ranked_tensor.get_member('element_type'), elem_t)
    self.assertEqual(
        tensor.transitive_members(), {'element_type': elem_t, 'shape': shape_t}
    )
    self.assertTrue(ranked_tensor.has_ancestor('shaped'))
    self.assertTrue(ranked_tensor.has_ancestor('tensor'))
    self.assertFalse(unrelated.has_ancestor('shaped'))

    # concretize() preserves parent hierarchy.
    concrete_tensor = tensor.concretize()
    self.assertIsNotNone(concrete_tensor.parent)
    self.assertTrue(concrete_tensor.is_subtype_of(shaped))
    self.assertEqual(
        concrete_tensor.get_member('shape'),
        types.OptionalType(types.ListType(types.DEFAULT_INT_TYPE)),
    )

    # Equality and hashing include parent.
    bare_tensor = types.StructType('tensor')
    self.assertNotEqual(tensor, bare_tensor)
    self.assertEqual(tensor, types.StructType('tensor', parent=shaped))
    self.assertEqual(
        hash(tensor), hash(types.StructType('tensor', parent=shaped))
    )

    # Centralized `is_shaped_struct` helper and `with_members`.
    self.assertTrue(types.is_shaped_struct(shaped))
    self.assertTrue(types.is_shaped_struct(tensor))
    self.assertTrue(types.is_shaped_struct(ranked_tensor))
    self.assertTrue(types.is_shaped_struct(bare_tensor))
    self.assertFalse(types.is_shaped_struct(unrelated))
    self.assertFalse(types.is_shaped_struct(types.IntegerType(32)))
    updated_tensor = tensor.with_members(
        {'shape': types.ListType(types.IntegerType(64))}
    )
    self.assertEqual(updated_tensor.parent, shaped)
    self.assertEqual(
        updated_tensor.get_member('shape'),
        types.ListType(types.IntegerType(64)),
    )

    # Container types (`list`, `optional`) are invariant in `StructType`
    # identity.
    self.assertFalse(types.ListType(shaped).describes(types.ListType(tensor)))
    self.assertFalse(
        types.OptionalType(shaped).describes(types.OptionalType(tensor))
    )
    self.assertTrue(types.ListType(shaped).describes(types.ListType(shaped)))
    self.assertTrue(
        types.OptionalType(tensor).describes(types.OptionalType(updated_tensor))
    )


if __name__ == '__main__':
  absltest.main()
