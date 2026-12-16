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

"""Unit tests for Z3 emitter TypeMeta, bitwise ops, domain, and types."""

from absl.testing import absltest
from clover import clover_attrs
from clover import types as types_mod
from clover import utils as clover_utils
from clover.z3_emitter import builtins
from clover.z3_emitter import domain
from clover.z3_emitter import utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3

_BITWISE_OPERATORS = z3_emitter_test_lib._BITWISE_OPERATORS
_BITWISE_SIGN_CASES = z3_emitter_test_lib._BITWISE_SIGN_CASES


class Z3EmitterTypesTest(z3_emitter_test_lib.Z3EmitterTestBase):

  def test_type_meta_isinstance_float(self):
    meta_f32 = self._to_z3_metasort(
        types_mod.FloatType(types_mod.FloatFormat.F32)
    )
    meta_f16 = self._to_z3_metasort(
        types_mod.FloatType(types_mod.FloatFormat.F16)
    )
    float_meta_term = self._to_z3_metasort(types_mod.FloatType(None))

    is_inst_f32 = builtins.handle_isinstance(
        self.generator.to_sort_goblin(), None, [meta_f32, float_meta_term]
    )
    self.generator.solver.push()
    self.generator.solver.add(is_inst_f32)
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    self.generator.solver.pop()

    is_inst_f16 = builtins.handle_isinstance(
        self.generator.to_sort_goblin(), None, [meta_f16, float_meta_term]
    )
    self.generator.solver.push()
    self.generator.solver.add(is_inst_f16)
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    self.generator.solver.pop()

    meta_i8 = self._to_z3_metasort(types_mod.IntegerType(8, signed=True))
    is_inst_i8_float = builtins.handle_isinstance(
        self.generator.to_sort_goblin(), None, [meta_i8, float_meta_term]
    )
    self.generator.solver.push()
    self.generator.solver.add(is_inst_i8_float)
    self.assertEqual(self._check(self.generator.solver), z3.unsat)
    self.generator.solver.pop()

  def test_type_meta_isinstance_int(self):
    meta_i8 = self._to_z3_metasort(types_mod.IntegerType(8, signed=True))
    meta_ui16 = self._to_z3_metasort(types_mod.IntegerType(16, signed=False))
    int_meta_term = self._to_z3_metasort(types_mod.IntegerType(64, signed=None))

    is_inst_i8 = builtins.handle_isinstance(
        self.generator.to_sort_goblin(), None, [meta_i8, int_meta_term]
    )
    self.generator.solver.push()
    self.generator.solver.add(is_inst_i8)
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    self.generator.solver.pop()

    is_inst_ui16 = builtins.handle_isinstance(
        self.generator.to_sort_goblin(), None, [meta_ui16, int_meta_term]
    )
    self.generator.solver.push()
    self.generator.solver.add(is_inst_ui16)
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    self.generator.solver.pop()

  def test_type_meta_equality(self):
    meta_f32 = self._to_z3_metasort(
        types_mod.FloatType(types_mod.FloatFormat.F32)
    )
    meta_f16 = self._to_z3_metasort(
        types_mod.FloatType(types_mod.FloatFormat.F16)
    )

    self.generator.solver.push()
    self.generator.solver.add(meta_f32 == meta_f16)
    self.assertEqual(self._check(self.generator.solver), z3.unsat)
    self.generator.solver.pop()

  def test_type_meta_deconstruction(self):
    meta_f32 = self._to_z3_metasort(
        types_mod.FloatType(types_mod.FloatFormat.F32)
    )
    meta_i8 = self._to_z3_metasort(types_mod.IntegerType(8, signed=True))
    meta_ui16 = self._to_z3_metasort(types_mod.IntegerType(16, signed=False))
    meta_list_int = self._to_z3_metasort(
        types_mod.ListType(types_mod.IntegerType(64, signed=None)),
    )

    self.generator.solver.push()
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    model = self.generator.solver.model()

    registered_sorts = list(self.generator.clover_to_z3_sort.values())

    dec_f32 = utils.deconstruct_val(
        meta_f32, model, self.generator.opaque_runtime_sort, registered_sorts
    )
    self.assertEqual(dec_f32, 'f32')

    dec_i8 = utils.deconstruct_val(
        meta_i8, model, self.generator.opaque_runtime_sort, registered_sorts
    )
    self.assertEqual(dec_i8, 'si8')

    dec_ui16 = utils.deconstruct_val(
        meta_ui16, model, self.generator.opaque_runtime_sort, registered_sorts
    )
    self.assertEqual(dec_ui16, 'ui16')

    dec_list = utils.deconstruct_val(
        meta_list_int,
        model,
        self.generator.opaque_runtime_sort,
        registered_sorts,
    )
    self.assertEqual(dec_list, 'list<i64>')

    self.generator.solver.pop()

  def test_bitwise_ops_match_python(self):
    """`&`, `|`, and `^` agree with Python across all sign quadrants."""
    for lhs, rhs in _BITWISE_SIGN_CASES:
      for keyword, py_op in _BITWISE_OPERATORS:
        with self.subTest(lhs=lhs, op=keyword, rhs=rhs):
          self._assert_binop_equals(lhs, keyword, rhs, py_op(lhs, rhs))

  def test_bitwise_ops_honor_the_declared_signedness(self):
    """`200 | 55` (`0b11111111`) evaluates to `255` on `ui8` and `-1` on `si8`/`i8`."""
    self._assert_binop_equals(200, 'bitor', 55, 255, mlir_type='ui8')
    self._assert_binop_equals(200, 'bitand', 240, 192, mlir_type='ui8')
    self._assert_binop_equals(200, 'bitxor', 255, 55, mlir_type='ui8')

    self._assert_binop_equals(-56, 'bitor', 55, -1, mlir_type='si8')
    self._assert_binop_equals(-56, 'bitand', -16, -64, mlir_type='si8')
    self._assert_binop_equals(-56, 'bitxor', -1, 55, mlir_type='si8')

    self._assert_binop_equals(-56, 'bitor', 55, -1, mlir_type='i8')

  def test_bitwise_ops_are_exact_for_in_range_operands(self):
    """Proves bitwise identities over all in-range 8-bit operands."""
    si8 = types_mod.IntegerType(8, signed=True)
    x, y = z3.Ints('x y')
    zero, minus_one = z3.IntVal(0), z3.IntVal(-1)
    in_range = z3.And(-(2**7) <= x, x < 2**7, -(2**7) <= y, y < 2**7)

    def bitwise(kind: clover_attrs.BinOpKind, lhs, rhs):
      return utils.bitwise(kind, lhs, rhs, si8)

    self._prove(
        bitwise(clover_attrs.BinOpKind.BITAND, x, minus_one) == x, in_range
    )
    self._prove(bitwise(clover_attrs.BinOpKind.BITAND, x, zero) == 0, in_range)
    self._prove(bitwise(clover_attrs.BinOpKind.BITOR, x, zero) == x, in_range)
    self._prove(
        bitwise(clover_attrs.BinOpKind.BITOR, x, minus_one) == -1, in_range
    )
    self._prove(bitwise(clover_attrs.BinOpKind.BITXOR, x, zero) == x, in_range)
    self._prove(bitwise(clover_attrs.BinOpKind.BITXOR, x, x) == 0, in_range)

    self._prove(
        bitwise(clover_attrs.BinOpKind.BITXOR, x, y)
        == bitwise(clover_attrs.BinOpKind.BITOR, x, y)
        - bitwise(clover_attrs.BinOpKind.BITAND, x, y),
        in_range,
    )

    for kind in (
        clover_attrs.BinOpKind.BITAND,
        clover_attrs.BinOpKind.BITOR,
        clover_attrs.BinOpKind.BITXOR,
    ):
      self._prove(bitwise(kind, x, y) == bitwise(kind, y, x), in_range)

    si4 = types_mod.IntegerType(4, signed=True)
    small = z3.And(-(2**3) <= x, x < 2**3, -(2**3) <= y, y < 2**3)

    def bitwise4(kind: clover_attrs.BinOpKind, lhs, rhs):
      return utils.bitwise(kind, lhs, rhs, si4)

    self._prove(
        bitwise4(
            clover_attrs.BinOpKind.BITXOR,
            bitwise4(clover_attrs.BinOpKind.BITXOR, x, y),
            y,
        )
        == x,
        small,
    )

  def test_bitwise_results_stay_within_the_declared_range(self):
    """Proves the `BV2Int` result always fits its declared signed/unsigned range."""
    si8 = types_mod.IntegerType(8, signed=True)
    ui8 = types_mod.IntegerType(8, signed=False)
    x, y = z3.Ints('x y')

    for kind in (
        clover_attrs.BinOpKind.BITAND,
        clover_attrs.BinOpKind.BITOR,
        clover_attrs.BinOpKind.BITXOR,
    ):
      with self.subTest(kind=kind):
        signed = utils.bitwise(kind, x, y, si8)
        self._prove(z3.And(-(2**7) <= signed, signed < 2**7))

        unsigned = utils.bitwise(kind, x, y, ui8)
        self._prove(z3.And(0 <= unsigned, unsigned < 2**8))

  def test_bitwise_reduces_out_of_range_operands_modulo_the_width(self):
    """Pins modular reduction (`x % 256`) when unconstrained `Int`s cross `Int2BV`."""
    ui8 = types_mod.IntegerType(8, signed=False)
    x = z3.Int('x')
    masked = utils.bitwise(
        clover_attrs.BinOpKind.BITAND, x, z3.IntVal(255), ui8
    )
    self._prove(masked == x % 256)

  def test_bitwise_single_and_low_bit_masks_at_64_bits(self):
    """Proves 64-bit single-bit and low-`k`-bit `BITAND` masks stay in `Int`."""
    si64 = types_mod.IntegerType(64, signed=True)
    ui64 = types_mod.IntegerType(64, signed=False)
    x, y = z3.Ints('x y')

    # Symbolic operands and non-power-of-two/non-contiguous masks return None
    # from bitwise_and_integer so bitwise() falls back to BitVec.
    self.assertIsNone(utils.bitwise_and_integer(x, y, si64))
    self.assertIsNone(utils.bitwise_and_integer(x, z3.IntVal(5), si64))

    # Zero mask always yields 0.
    self.assertTrue(
        utils.bitwise(clover_attrs.BinOpKind.BITAND, x, z3.IntVal(0), si64).eq(
            z3.IntVal(0)
        )
    )

    # Single-bit masks across low, mid, and sign bit positions.
    for bit in (0, 1, 7, 16, 62):
      mask_val = 1 << bit
      for lhs, rhs in ((x, z3.IntVal(mask_val)), (z3.IntVal(mask_val), x)):
        masked = utils.bitwise(clover_attrs.BinOpKind.BITAND, lhs, rhs, si64)
        self._prove(z3.Or(masked == 0, masked == mask_val))
        self._prove((masked != 0) == ((x / mask_val) % 2 == 1))

    # Sign bit (bit 63) decodes to `-2**63` on `si64` and `+2**63` on `ui64`.
    sign_mask = z3.IntVal(1 << 63)
    signed_sign = utils.bitwise(
        clover_attrs.BinOpKind.BITAND, x, sign_mask, si64
    )
    unsigned_sign = utils.bitwise(
        clover_attrs.BinOpKind.BITAND, x, sign_mask, ui64
    )
    self._prove(z3.Or(signed_sign == 0, signed_sign == -(1 << 63)))
    self._prove(z3.Or(unsigned_sign == 0, unsigned_sign == (1 << 63)))
    self._prove((signed_sign != 0) == (unsigned_sign != 0))

    # Low-k-bit masks (`(1 << k) - 1`) reduce to `x % (1 << k)`.
    for k in (1, 8, 32):
      low_mask = z3.IntVal((1 << k) - 1)
      self._prove(
          utils.bitwise(clover_attrs.BinOpKind.BITAND, x, low_mask, si64)
          == x % (1 << k)
      )
    full_u64 = z3.IntVal((1 << 64) - 1)
    self._prove(
        utils.bitwise(clover_attrs.BinOpKind.BITAND, x, full_u64, ui64)
        == x % (1 << 64)
    )

  def test_extract_additive_delta(self):
    """Tests `utils.extract_additive_delta` on single and chained sums."""
    base, d1, d2 = z3.Ints('base d1 d2')
    delta1 = utils.extract_additive_delta(base + d1, base)
    self.assertIsNotNone(delta1)
    self.assertTrue(delta1.eq(d1))

    chained_base = base + d1
    delta2 = utils.extract_additive_delta(chained_base + d2, chained_base)
    self.assertIsNotNone(delta2)
    self.assertTrue(delta2.eq(d2))

    # Zero base and non-additive expressions return None.
    self.assertIsNone(
        utils.extract_additive_delta(z3.IntVal(0) + d1, z3.IntVal(0))
    )
    self.assertIsNone(utils.extract_additive_delta(base - d1, base))

  def test_bitwise_ops_on_booleans_are_logical(self):
    """Bitwise `&`, `|`, and `^` on `i1` lower to logical `And`, `Or`, and `Xor`."""
    for lhs in (0, 1):
      for rhs in (0, 1):
        with self.subTest(lhs=lhs, rhs=rhs):
          self._assert_binop_equals(
              lhs, 'bitand', rhs, lhs & rhs, mlir_type='i1'
          )
          self._assert_binop_equals(
              lhs, 'bitor', rhs, lhs | rhs, mlir_type='i1'
          )
          self._assert_binop_equals(
              lhs, 'bitxor', rhs, lhs ^ rhs, mlir_type='i1'
          )

  def test_complex_and_quantized_type_meta(self):
    """Tests ComplexType and QuantizedType in Z3 TypeMetaSort and isinstance."""
    goblin = self.generator.to_sort_goblin()
    complex_f32 = types_mod.ComplexType(
        types_mod.FloatType(types_mod.FloatFormat.F32)
    )
    complex_f64 = types_mod.ComplexType(
        types_mod.FloatType(types_mod.FloatFormat.F64)
    )
    complex_unparam = types_mod.ComplexType()
    quantized = types_mod.QuantizedType()
    quantized_si8_f32 = types_mod.QuantizedType(
        storage_type=types_mod.IntegerType(8, signed=True),
        expressed_type=types_mod.FloatType(types_mod.FloatFormat.F32),
    )
    f32 = types_mod.FloatType(types_mod.FloatFormat.F32)

    complex_term = z3_emitter_lib.z3_types.clover_metatype_to_z3(
        complex_f32,
        self.generator.name_to_clover_type,
        self.generator.clover_to_z3_sort,
    )
    complex_f64_term = z3_emitter_lib.z3_types.clover_metatype_to_z3(
        complex_f64,
        self.generator.name_to_clover_type,
        self.generator.clover_to_z3_sort,
    )
    complex_unparam_term = z3_emitter_lib.z3_types.clover_metatype_to_z3(
        complex_unparam,
        self.generator.name_to_clover_type,
        self.generator.clover_to_z3_sort,
    )
    quantized_term = z3_emitter_lib.z3_types.clover_metatype_to_z3(
        quantized,
        self.generator.name_to_clover_type,
        self.generator.clover_to_z3_sort,
    )
    quantized_si8_f32_term = z3_emitter_lib.z3_types.clover_metatype_to_z3(
        quantized_si8_f32,
        self.generator.name_to_clover_type,
        self.generator.clover_to_z3_sort,
    )
    f32_term = z3_emitter_lib.z3_types.clover_metatype_to_z3(
        f32,
        self.generator.name_to_clover_type,
        self.generator.clover_to_z3_sort,
    )

    self._prove(
        builtins.handle_isinstance(
            goblin, None, [quantized_term, quantized_term]
        )
    )
    self._prove(
        builtins.handle_isinstance(
            goblin, None, [quantized_si8_f32_term, quantized_term]
        )
    )
    self._prove(
        z3.Not(
            builtins.handle_isinstance(goblin, None, [f32_term, quantized_term])
        )
    )
    self._prove(
        z3.Not(
            builtins.handle_isinstance(
                goblin, None, [complex_term, quantized_term]
            )
        )
    )
    self._prove(
        builtins.handle_isinstance(
            goblin, None, [complex_term, complex_unparam_term]
        )
    )
    self._prove(
        builtins.handle_isinstance(goblin, None, [complex_term, complex_term])
    )
    self._prove(
        z3.Not(
            builtins.handle_isinstance(
                goblin, None, [complex_term, complex_f64_term]
            )
        )
    )
    self._prove(
        z3.Not(
            builtins.handle_isinstance(
                goblin, None, [f32_term, complex_unparam_term]
            )
        )
    )

    self.generator.solver.push()
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    model = self.generator.solver.model()
    self.assertEqual(
        utils.deconstruct_val(
            complex_term,
            model,
            self.generator.opaque_runtime_sort,
            list(self.generator.clover_to_z3_sort.values()),
        ),
        'complex<f32>',
    )
    self.assertEqual(
        utils.deconstruct_val(
            quantized_term,
            model,
            self.generator.opaque_runtime_sort,
            list(self.generator.clover_to_z3_sort.values()),
        ),
        'quantized',
    )
    self.assertEqual(
        utils.deconstruct_val(
            quantized_si8_f32_term,
            model,
            self.generator.opaque_runtime_sort,
            list(self.generator.clover_to_z3_sort.values()),
        ),
        'quantized<si8, f32>',
    )
    self.generator.solver.pop()

  def test_contains_and_has_static_shape(self):
    """Tests `clover.contains` (`z3.Contains`) and `has_static_shape` in Z3."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.list<si64>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.TestOp",
        members = [{name = "input", type = !clover.typeref<tensor>}]
      } : () -> ()

      func.func @verify_test.TestOp(%arg0: !clover.typeref<test.TestOp>) attributes {clover_base_op = "test.TestOp"} {
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.TestOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %four = "clover.literal"() {value = 4 : si64} : () -> si64
        %is_4d = "clover.compare"(%rank, %four) {pred = 0 : i32} : (si64, si64) -> i1
        %msg0 = "clover.literal"() {value = "must be 4D"} : () -> !clover.string
        "clover.assert_"(%is_4d, %msg0) : (i1, !clover.string) -> ()

        %dyn = "clover.literal"() {value = -9223372036854775808 : si64} : () -> si64
        %has_dyn = "clover.contains"(%shape, %dyn) : (!clover.list<si64>, si64) -> i1
        %is_static = "clover.unaryop"(%has_dyn) {kind = 0 : i32} : (i1) -> i1
        %msg1 = "clover.literal"() {value = "must have static shape"} : () -> !clover.string
        "clover.assert_"(%is_static, %msg1) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.TestOp')
    block = list(module.body.operations)[-1].regions[0].blocks[0]
    shape_ssa = list(block.operations)[1].result
    has_dyn_ssa = list(block.operations)[8].result
    shape_z3 = generator.value_map[shape_ssa]
    has_dyn_z3 = generator.value_map[has_dyn_ssa]

    # 1. With `not (DYNAMIC_DIM in shape)` asserted, `has_dyn` must be unsat.
    generator.solver.push()
    generator.solver.add(has_dyn_z3)
    self.assertEqual(self._check(generator.solver), z3.unsat)
    generator.solver.pop()

    # 2. Generating a model must produce a 4-element shape without DYNAMIC_DIM.
    generator.solver.push()
    self.assertEqual(self._check(generator.solver), z3.sat)
    model = generator.solver.model()
    shape_list = utils.deconstruct_val(
        shape_z3,
        model,
        generator.opaque_runtime_sort,
        list(generator.clover_to_z3_sort.values()),
    )
    generator.solver.pop()
    self.assertLen(shape_list, 4)
    self.assertNotIn(-9223372036854775808, shape_list)

    sample_str = generator.next()
    self.assertNotIn('-9223372036854775808', sample_str)

    # 3. Also prove that an empty sequence (0-D scalar tensor) never contains
    # DYNAMIC_DIM, and that asserting z3.Contains(seq, z3.Unit(dyn)) forces
    # membership.
    empty_shape = z3.Empty(z3.SeqSort(z3.IntSort()))
    dyn_val = z3.IntVal(-9223372036854775808)
    self._prove(z3.Not(z3.Contains(empty_shape, z3.Unit(dyn_val))))

    two_d_seq = z3.Const('two_d_seq', z3.SeqSort(z3.IntSort()))
    self._prove(
        z3.Implies(
            z3.And(
                z3.Length(two_d_seq) == 2,
                z3.Contains(two_d_seq, z3.Unit(dyn_val)),
            ),
            z3.Or(two_d_seq[0] == dyn_val, two_d_seq[1] == dyn_val),
        )
    )

  def test_space_to_depth_verifier_z3(self):
    """Tests Z3 constraint solving on the `test.SpaceToDepthOp` verifier IR."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.list<si64>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.SpaceToDepthOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>},
          {name = "output", type = !clover.typeref<tensor>},
          {name = "block_size", type = i32}
        ]
      } : () -> ()

      func.func @verify_test.SpaceToDepthOp(%arg0: !clover.typeref<test.SpaceToDepthOp>) attributes {clover_base_op = "test.SpaceToDepthOp"} {
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.SpaceToDepthOp>) -> !clover.typeref<tensor>
        %output = "clover.get_instance_member"(%arg0) {member_name = "output"} : (!clover.typeref<test.SpaceToDepthOp>) -> !clover.typeref<tensor>
        %in_shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %out_shape = "clover.get_instance_member"(%output) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %bs_i32 = "clover.get_instance_member"(%arg0) {member_name = "block_size"} : (!clover.typeref<test.SpaceToDepthOp>) -> i32
        %bs = "clover.cast"(%bs_i32) : (i32) -> si64

        %one = "clover.literal"() {value = 1 : si64} : () -> si64
        %bs_ge_1 = "clover.compare"(%bs, %one) {pred = 5 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        "clover.assert_"(%bs_ge_1, %msg) : (i1, !clover.string) -> ()

        %in_rank = "clover.call"(%in_shape) {callee = @len} : (!clover.list<si64>) -> si64
        %out_rank = "clover.call"(%out_shape) {callee = @len} : (!clover.list<si64>) -> si64
        %four = "clover.literal"() {value = 4 : si64} : () -> si64
        %in_4d = "clover.compare"(%in_rank, %four) {pred = 0 : i32} : (si64, si64) -> i1
        %out_4d = "clover.compare"(%out_rank, %four) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%in_4d, %msg) : (i1, !clover.string) -> ()
        "clover.assert_"(%out_4d, %msg) : (i1, !clover.string) -> ()

        %dyn = "clover.literal"() {value = -9223372036854775808 : si64} : () -> si64
        %in_has_dyn = "clover.contains"(%in_shape, %dyn) : (!clover.list<si64>, si64) -> i1
        %in_static = "clover.unaryop"(%in_has_dyn) {kind = 0 : i32} : (i1) -> i1
        "clover.assert_"(%in_static, %msg) : (i1, !clover.string) -> ()

        %idx0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %idx1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %idx2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %idx3 = "clover.literal"() {value = 3 : si64} : () -> si64

        %in_b = "clover.get_element"(%in_shape, %idx0) : (!clover.list<si64>, si64) -> si64
        %in_h = "clover.get_element"(%in_shape, %idx1) : (!clover.list<si64>, si64) -> si64
        %in_w = "clover.get_element"(%in_shape, %idx2) : (!clover.list<si64>, si64) -> si64
        %in_c = "clover.get_element"(%in_shape, %idx3) : (!clover.list<si64>, si64) -> si64

        %out_b = "clover.get_element"(%out_shape, %idx0) : (!clover.list<si64>, si64) -> si64
        %out_h = "clover.get_element"(%out_shape, %idx1) : (!clover.list<si64>, si64) -> si64
        %out_w = "clover.get_element"(%out_shape, %idx2) : (!clover.list<si64>, si64) -> si64
        %out_c = "clover.get_element"(%out_shape, %idx3) : (!clover.list<si64>, si64) -> si64

        %b_eq = "clover.compare"(%out_b, %in_b) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%b_eq, %msg) : (i1, !clover.string) -> ()

        %zero = "clover.literal"() {value = 0 : si64} : () -> si64
        %rem_h = "clover.binop"(%in_h, %bs) {kind = 5 : i32} : (si64, si64) -> si64
        %div_h = "clover.compare"(%rem_h, %zero) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%div_h, %msg) : (i1, !clover.string) -> ()

        %rem_w = "clover.binop"(%in_w, %bs) {kind = 5 : i32} : (si64, si64) -> si64
        %div_w = "clover.compare"(%rem_w, %zero) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%div_w, %msg) : (i1, !clover.string) -> ()

        %exp_h = "clover.binop"(%in_h, %bs) {kind = 4 : i32} : (si64, si64) -> si64
        %h_eq = "clover.compare"(%out_h, %exp_h) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%h_eq, %msg) : (i1, !clover.string) -> ()

        %exp_w = "clover.binop"(%in_w, %bs) {kind = 4 : i32} : (si64, si64) -> si64
        %w_eq = "clover.compare"(%out_w, %exp_w) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%w_eq, %msg) : (i1, !clover.string) -> ()

        %c_bs = "clover.binop"(%in_c, %bs) {kind = 2 : i32} : (si64, si64) -> si64
        %exp_c = "clover.binop"(%c_bs, %bs) {kind = 2 : i32} : (si64, si64) -> si64
        %c_eq = "clover.compare"(%out_c, %exp_c) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%c_eq, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.SpaceToDepthOp')
    block = list(module.body.operations)[-1].regions[0].blocks[0]
    ops = list(block.operations)
    in_shape_z3 = generator.value_map[ops[2].result]
    out_shape_z3 = generator.value_map[ops[3].result]
    bs_z3 = generator.value_map[ops[5].result]

    # Fix block_size == 2 and input.shape == [1, 6, 8, 3], and verify that Z3
    # uniquely deduces output.shape == [1, 3, 4, 12].
    generator.solver.push()
    generator.solver.add(bs_z3 == 2)
    generator.solver.add(in_shape_z3[0] == 1)
    generator.solver.add(in_shape_z3[1] == 6)
    generator.solver.add(in_shape_z3[2] == 8)
    generator.solver.add(in_shape_z3[3] == 3)
    self.assertEqual(self._check(generator.solver), z3.sat)
    model = generator.solver.model()
    out_shape = utils.deconstruct_val(
        out_shape_z3,
        model,
        generator.opaque_runtime_sort,
        list(generator.clover_to_z3_sort.values()),
    )
    self.assertEqual(out_shape, [1, 3, 4, 12])
    generator.solver.pop()

  def test_integer_bounds(self):
    """Signless types take the signed range, matching the C++ emitter."""
    self.assertEqual(
        domain.integer_bounds(types_mod.IntegerType(8, signed=False)),
        (0, 255),
    )
    self.assertEqual(
        domain.integer_bounds(types_mod.IntegerType(8, signed=True)),
        (-128, 127),
    )
    self.assertEqual(
        domain.integer_bounds(types_mod.IntegerType(32)),
        (-(2**31), 2**31 - 1),
    )
    self.assertIsNone(domain.integer_bounds(types_mod.IntegerType()))

  def test_input_integer_members_stay_in_declared_range(self):
    """An `i32` attribute can never be sampled as, e.g., `2**40`."""
    generator = self._domain_generator(
        '{name = "block_size", type = i32},'
        ' {name = "count", type = ui8},'
        ' {name = "maybe", type = !clover.optional<si16>}'
    )
    op = generator.inputs[0].expr
    block_size = op.members.block_size
    count = op.members.count
    maybe = op.members.maybe
    maybe_sort = domain.get_or_create_sort(generator, '!clover.optional<si16>')

    self._assert_admits(generator, block_size == 2**31 - 1, z3.sat)
    self._assert_admits(generator, block_size == 2**31, z3.unsat)
    self._assert_admits(generator, block_size == -(2**31) - 1, z3.unsat)
    self._assert_admits(generator, count == 255, z3.sat)
    self._assert_admits(generator, count == -1, z3.unsat)
    self._assert_admits(
        generator, maybe_sort.val(maybe) == 2**15, z3.sat
    )  # Unconstrained unless present.
    self._assert_admits(
        generator,
        z3.And(maybe_sort.is_some(maybe), maybe_sort.val(maybe) == 2**15),
        z3.unsat,
    )

  def test_tensor_extents_are_non_negative_or_dynamic(self):
    """Enforces MLIR's `ShapedType` invariant on every extent of a tensor."""
    generator = self._domain_generator(
        '{name = "input", type = !clover.typeref<tensor>}'
    )
    shape = generator.inputs[0].expr.members.input.members.shape
    rank_two = z3.Length(shape) == 2

    self._assert_admits(generator, z3.And(rank_two, shape[1] == 0), z3.sat)
    self._assert_admits(
        generator,
        z3.And(rank_two, shape[1] == clover_utils.DYNAMIC_DIM),
        z3.sat,
    )
    self._assert_admits(generator, z3.And(rank_two, shape[1] == -3), z3.unsat)
    self._assert_admits(
        generator, z3.And(rank_two, shape[0] == 2**63), z3.unsat
    )

  def test_opaque_tensor_operands_keep_the_extent_invariant(self):
    """The invariant still holds once a `runtime_type` operand is a tensor."""
    generator = self._domain_generator(
        '{name = "input", type = !clover.runtime_type}'
    )
    tensor_sort = generator.clover_to_z3_sort[
        generator.name_to_clover_type['tensor']
    ]
    operand = generator.inputs[0].expr.members.input
    shape = tensor_sort.unwrap_fn(operand).members.shape
    is_tensor = tensor_sort.is_fn(operand)

    self._assert_admits(
        generator,
        z3.And(is_tensor, utils.seq_eq(shape, [5])),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(is_tensor, utils.seq_eq(shape, [-5])),
        z3.unsat,
    )

  def test_dynamic_extents_print_as_question_marks(self):
    """`kDynamic` renders as `?`, as MLIR spells it, not as `INT64_MIN`."""
    generator = self._domain_generator(
        '{name = "input", type = !clover.typeref<tensor>}'
    )
    shape = generator.inputs[0].expr.members.input.members.shape
    generator.solver.add(
        utils.seq_eq(shape, [clover_utils.DYNAMIC_DIM, 3]),
    )
    sample = generator.next()
    self.assertIn('shape=[?, 3]', sample)
    self.assertNotIn(str(clover_utils.DYNAMIC_DIM), sample)

  def _pad_op_generator(self) -> z3_emitter_lib.Z3InputGenerator:
    """Returns a generator mirroring `PoolingOp`'s padding constraint.

    The verifier requires `custom != 0` and asserts
    `(custom == 1) == (amt is not None)`. Several differently-typed optional
    members (one sharing the opaque payload sort) coexist.
    """
    opt_attr = '!clover.optional<!clover.attribute<::mlir::ElementsAttr>>'
    mlir_text = f"""
    module {{
      "clover.declare_struct"() {{
        sym_name = "test.PadOp",
        members = [
          {{name = "custom", type = i32}},
          {{name = "amt", type = {opt_attr}}},
          {{name = "info", type = !clover.optional<!clover.runtime_type>}},
          {{name = "other", type = !clover.optional<si16>}}
        ]
      }} : () -> ()
      func.func @verify_test.PadOp(%arg0: !clover.typeref<test.PadOp>) attributes {{clover_base_op = "test.PadOp"}} {{
        %msg = "clover.literal"() {{value = "ok"}} : () -> !clover.string
        %none = "clover.literal"() {{value = unit}} : () -> {opt_attr}
        %zero = "clover.literal"() {{value = 0 : i32}} : () -> i32
        %one = "clover.literal"() {{value = 1 : i32}} : () -> i32
        %custom = "clover.get_instance_member"(%arg0) {{member_name = "custom"}} : (!clover.typeref<test.PadOp>) -> i32
        %nonzero = "clover.compare"(%custom, %zero) {{pred = 1 : i32}} : (i32, i32) -> i1
        "clover.assert_"(%nonzero, %msg) : (i1, !clover.string) -> ()
        %is_custom = "clover.compare"(%custom, %one) {{pred = 0 : i32}} : (i32, i32) -> i1
        %amt = "clover.get_instance_member"(%arg0) {{member_name = "amt"}} : (!clover.typeref<test.PadOp>) -> {opt_attr}
        %has_amt = "clover.compare"(%amt, %none) {{pred = 1 : i32}} : ({opt_attr}, {opt_attr}) -> i1
        %ok = "clover.compare"(%is_custom, %has_amt) {{pred = 0 : i32}} : (i1, i1) -> i1
        "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    return z3_emitter_lib.Z3InputGenerator(module, 'test.PadOp')

  def test_optional_sorts_have_distinct_names(self):
    """Z3 registers datatypes by name; shared names clobber earlier sorts."""
    generator = self._pad_op_generator()
    names = {
        domain.get_or_create_sort(generator, t).name()
        for t in (
            '!clover.optional<!clover.attribute<::mlir::ElementsAttr>>',
            '!clover.optional<!clover.runtime_type>',
            '!clover.optional<si16>',
        )
    }
    self.assertLen(names, 3)

  def test_padding_amount_present_iff_custom(self):
    """Non-`CUSTOM` samples omit `amt`; `CUSTOM` samples must supply it."""
    generator = self._pad_op_generator()
    custom = generator.inputs[0].expr.members.custom

    generator.solver.push()
    generator.solver.add(custom == 2)
    self.assertIn('amt=None', generator.next())
    generator.solver.pop()

    generator.solver.add(custom == 1)
    sample = generator.next()
    self.assertIn('custom=1', sample)
    self.assertNotIn('amt=None', sample)

  def test_optional_tensor_shape_and_all_ranks_match_or_unranked(self):
    """`tensor.shape: optional<list<si64>>` supports `AllRanksMatchOrUnranked`."""
    opt_shape = '!clover.optional<!clover.list<si64>>'
    mlir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = {opt_shape}}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.RankMatchOp",
        members = [
          {{name = "input", type = !clover.typeref<tensor>}},
          {{name = "output", type = !clover.typeref<tensor>}}
        ]
      }} : () -> ()
      func.func @verify_test.RankMatchOp(%arg0: !clover.typeref<test.RankMatchOp>) attributes {{clover_base_op = "test.RankMatchOp"}} {{
        %msg = "clover.literal"() {{value = "ranks must match"}} : () -> !clover.string
        %none = "clover.literal"() {{value = unit}} : () -> {opt_shape}
        %in = "clover.get_instance_member"(%arg0) {{member_name = "input"}} : (!clover.typeref<test.RankMatchOp>) -> !clover.typeref<tensor>
        %out = "clover.get_instance_member"(%arg0) {{member_name = "output"}} : (!clover.typeref<test.RankMatchOp>) -> !clover.typeref<tensor>
        %in_opt = "clover.get_instance_member"(%in) {{member_name = "shape"}} : (!clover.typeref<tensor>) -> {opt_shape}
        %out_opt = "clover.get_instance_member"(%out) {{member_name = "shape"}} : (!clover.typeref<tensor>) -> {opt_shape}
        %in_unranked = "clover.compare"(%in_opt, %none) {{pred = 0 : i32}} : ({opt_shape}, {opt_shape}) -> i1
        %out_unranked = "clover.compare"(%out_opt, %none) {{pred = 0 : i32}} : ({opt_shape}, {opt_shape}) -> i1
        %in_shape = "clover.get_instance_member"(%in) {{member_name = "shape"}} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %out_shape = "clover.get_instance_member"(%out_opt) {{member_name = "value"}} : ({opt_shape}) -> !clover.list<si64>
        %in_rank = "clover.call"(%in_shape) {{callee = @len}} : (!clover.list<si64>) -> si64
        %out_rank = "clover.call"(%out_shape) {{callee = @len}} : (!clover.list<si64>) -> si64
        %same_rank = "clover.compare"(%in_rank, %out_rank) {{pred = 0 : i32}} : (si64, si64) -> i1
        %or1 = clover.binop %in_unranked logical_or %out_unranked : i1
        %ok = clover.binop %or1 logical_or %same_rank : i1
        "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.RankMatchOp')
    opt_sort = domain.get_or_create_sort(generator, opt_shape)
    in_shape_opt = generator.inputs[0].expr.members.input.members.shape
    out_shape_opt = generator.inputs[0].expr.members.output.members.shape

    # Unranked input with ranked output is admitted and prints `shape=None`.
    generator.solver.push()
    generator.solver.add(
        opt_sort.is_none(in_shape_opt),
        opt_sort.is_some(out_shape_opt),
        z3.Length(opt_sort.val(out_shape_opt)) == 3,
    )
    self.assertIn('shape=None', generator.next())
    generator.solver.pop()

    # Mismatched ranks when both are ranked is rejected.
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_some(in_shape_opt),
            opt_sort.is_some(out_shape_opt),
            z3.Length(opt_sort.val(in_shape_opt)) == 3,
            z3.Length(opt_sort.val(out_shape_opt)) == 4,
        ),
        z3.unsat,
    )

    # Negative non-dynamic extents inside `some(shape)` are still rejected by
    # the `ShapedType` domain constraint.
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_some(in_shape_opt),
            z3.Length(opt_sort.val(in_shape_opt)) == 1,
            opt_sort.val(in_shape_opt)[0] == -3,
        ),
        z3.unsat,
    )

  def test_optional_elements_attr_list_padding_amount(self):
    """`padding_amount: optional<list<i32>>` supports CUSTOM shape inference."""
    opt_pad = '!clover.optional<!clover.list<i32>>'
    mlir_text = f"""
    module {{
      "clover.declare_struct"() {{
        sym_name = "test.CustomPadOp",
        members = [
          {{name = "in_y", type = si64}},
          {{name = "kernel_y", type = si64}},
          {{name = "out_y", type = si64}},
          {{cpp_type = "::mlir::ElementsAttr", name = "padding_amount", type = {opt_pad}}},
          {{name = "stride_y", type = si64}},
          {{name = "total_y_pad", type = si64}}
        ]
      }} : () -> ()
      func.func @verify_test.CustomPadOp(%arg0: !clover.typeref<test.CustomPadOp>) attributes {{clover_base_op = "test.CustomPadOp"}} {{
        %msg = "clover.literal"() {{value = "ok"}} : () -> !clover.string
        %none = "clover.literal"() {{value = unit}} : () -> {opt_pad}
        %pad_opt = "clover.get_instance_member"(%arg0) {{member_name = "padding_amount"}} : (!clover.typeref<test.CustomPadOp>) -> {opt_pad}
        %has_pad = "clover.compare"(%pad_opt, %none) {{pred = 1 : i32}} : ({opt_pad}, {opt_pad}) -> i1
        "clover.assert_"(%has_pad, %msg) : (i1, !clover.string) -> ()
        %pad = "clover.get_instance_member"(%arg0) {{member_name = "padding_amount"}} : (!clover.typeref<test.CustomPadOp>) -> !clover.list<i32>
        %len = "clover.call"(%pad) {{callee = @len}} : (!clover.list<i32>) -> si64
        %four = "clover.literal"() {{value = 4 : si64}} : () -> si64
        %len_ok = "clover.compare"(%len, %four) {{pred = 0 : i32}} : (si64, si64) -> i1
        "clover.assert_"(%len_ok, %msg) : (i1, !clover.string) -> ()
        %c0 = "clover.literal"() {{value = 0 : si64}} : () -> si64
        %c1 = "clover.literal"() {{value = 1 : si64}} : () -> si64
        %p0_i32 = clover.get_element %pad[%c0] : (!clover.list<i32>, si64) -> i32
        %p1_i32 = clover.get_element %pad[%c1] : (!clover.list<i32>, si64) -> i32
        %p0 = clover.cast %p0_i32 : i32 to si64
        %p1 = clover.cast %p1_i32 : i32 to si64
        %sum_y = clover.binop %p0 add %p1 : si64
        %total_y = "clover.get_instance_member"(%arg0) {{member_name = "total_y_pad"}} : (!clover.typeref<test.CustomPadOp>) -> si64
        %sum_ok = "clover.compare"(%sum_y, %total_y) {{pred = 0 : i32}} : (si64, si64) -> i1
        "clover.assert_"(%sum_ok, %msg) : (i1, !clover.string) -> ()
        %in_y = "clover.get_instance_member"(%arg0) {{member_name = "in_y"}} : (!clover.typeref<test.CustomPadOp>) -> si64
        %kernel_y = "clover.get_instance_member"(%arg0) {{member_name = "kernel_y"}} : (!clover.typeref<test.CustomPadOp>) -> si64
        %stride_y = "clover.get_instance_member"(%arg0) {{member_name = "stride_y"}} : (!clover.typeref<test.CustomPadOp>) -> si64
        %out_y = "clover.get_instance_member"(%arg0) {{member_name = "out_y"}} : (!clover.typeref<test.CustomPadOp>) -> si64
        %stride_pos = "clover.compare"(%stride_y, %c0) {{pred = 4 : i32}} : (si64, si64) -> i1
        "clover.assert_"(%stride_pos, %msg) : (i1, !clover.string) -> ()
        %in_padded = clover.binop %in_y add %sum_y : si64
        %num0 = clover.binop %in_padded sub %kernel_y : si64
        %num = clover.binop %num0 add %c1 : si64
        %neg_num = clover.unaryop neg %num : si64
        %floor = clover.binop %neg_num floordiv %stride_y : si64
        %inferred_out_y = clover.unaryop neg %floor : si64
        %out_ok = "clover.compare"(%out_y, %inferred_out_y) {{pred = 0 : i32}} : (si64, si64) -> i1
        "clover.assert_"(%out_ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.CustomPadOp')
    opt_sort = domain.get_or_create_sort(generator, opt_pad)
    members = generator.inputs[0].expr.members
    pad_opt = members.padding_amount
    pad_seq = opt_sort.val(pad_opt)
    total_y = members.total_y_pad

    # Must have length 4 and elements must stay within i32 bounds.
    self._assert_admits(generator, z3.Length(pad_seq) == 3, z3.unsat)
    self._assert_admits(generator, pad_seq[0] == 2**31, z3.unsat)
    # ceil((7 + (2 + 3) - 3 + 1) / 2) = ceil(10 / 2) = 5.
    self._assert_admits(
        generator,
        z3.And(
            pad_seq[0] == 2,
            pad_seq[1] == 3,
            total_y == 5,
            members.in_y == 7,
            members.kernel_y == 3,
            members.stride_y == 2,
            members.out_y == 5,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            pad_seq[0] == 2,
            pad_seq[1] == 3,
            total_y == 5,
            members.in_y == 7,
            members.kernel_y == 3,
            members.stride_y == 2,
            members.out_y == 4,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(pad_seq[0] == 2, pad_seq[1] == 3, total_y == 6),
        z3.unsat,
    )

  def test_slice_and_leading_dims_shape_equality(self):
    """`clover.slice` and `clover.compare` model `output.shape[:-3] == input.shape[:-3]`."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.list<si64>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.LeadingDimsOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>},
          {name = "output", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.LeadingDimsOp(%arg0: !clover.typeref<test.LeadingDimsOp>) attributes {clover_base_op = "test.LeadingDimsOp"} {
        %msg = "clover.literal"() {value = "leading dims must match"} : () -> !clover.string
        %in = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.LeadingDimsOp>) -> !clover.typeref<tensor>
        %out = "clover.get_instance_member"(%arg0) {member_name = "output"} : (!clover.typeref<test.LeadingDimsOp>) -> !clover.typeref<tensor>
        %in_shape = "clover.get_instance_member"(%in) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %out_shape = "clover.get_instance_member"(%out) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %cn3 = "clover.literal"() {value = -3 : si64} : () -> si64
        %in_lead = clover.slice %in_shape[%c0, %cn3] : (!clover.list<si64>, si64, si64) -> !clover.list<si64>
        %out_lead = clover.slice %out_shape[%c0, %cn3] : (!clover.list<si64>, si64, si64) -> !clover.list<si64>
        %eq = "clover.compare"(%out_lead, %in_lead) {pred = 0 : i32} : (!clover.list<si64>, !clover.list<si64>) -> i1
        "clover.assert_"(%eq, %msg) : (i1, !clover.string) -> ()

        // Also verify Python clamping semantics on literal slices:
        // [10, 20][:-3] == [] and [10, 20, 30][-10:10] == [10, 20, 30] and [10, 20, 30][2:1] == [].
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %c10 = "clover.literal"() {value = 10 : si64} : () -> si64
        %c20 = "clover.literal"() {value = 20 : si64} : () -> si64
        %c30 = "clover.literal"() {value = 30 : si64} : () -> si64
        %cn10 = "clover.literal"() {value = -10 : si64} : () -> si64
        %empty = "clover.list"() : () -> !clover.list<si64>
        %pair = "clover.list"(%c10, %c20) : (si64, si64) -> !clover.list<si64>
        %triple = "clover.list"(%c10, %c20, %c30) : (si64, si64, si64) -> !clover.list<si64>
        %s_under = clover.slice %pair[%c0, %cn3] : (!clover.list<si64>, si64, si64) -> !clover.list<si64>
        %s_clamp = clover.slice %triple[%cn10, %c10] : (!clover.list<si64>, si64, si64) -> !clover.list<si64>
        %s_inv = clover.slice %triple[%c2, %c1] : (!clover.list<si64>, si64, si64) -> !clover.list<si64>
        %ok1 = "clover.compare"(%s_under, %empty) {pred = 0 : i32} : (!clover.list<si64>, !clover.list<si64>) -> i1
        %ok2 = "clover.compare"(%s_clamp, %triple) {pred = 0 : i32} : (!clover.list<si64>, !clover.list<si64>) -> i1
        %ok3 = "clover.compare"(%s_inv, %empty) {pred = 0 : i32} : (!clover.list<si64>, !clover.list<si64>) -> i1
        "clover.assert_"(%ok1, %msg) : (i1, !clover.string) -> ()
        "clover.assert_"(%ok2, %msg) : (i1, !clover.string) -> ()
        "clover.assert_"(%ok3, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.LeadingDimsOp')
    in_shape = generator.inputs[0].expr.members.input.members.shape
    out_shape = generator.inputs[0].expr.members.output.members.shape

    # Rank-3 tensors have empty leading dims `[:-3] == []`, so any trailing
    # spatial/channel dims are compatible with `[:-3]` equality.
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(in_shape) == 3,
            z3.Length(out_shape) == 3,
            in_shape[0] == 8,
            out_shape[0] == 4,
        ),
        z3.sat,
    )

    # Rank-5 tensors must agree on dims 0 and 1 (`[:-3]`).
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(in_shape) == 5,
            z3.Length(out_shape) == 5,
            in_shape[0] == 2,
            in_shape[1] == 7,
            out_shape[0] == 2,
            out_shape[1] == 7,
            in_shape[2] == 16,
            out_shape[2] == 8,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(in_shape) == 5,
            z3.Length(out_shape) == 5,
            in_shape[0] == 2,
            in_shape[1] == 7,
            out_shape[0] == 2,
            out_shape[1] == 6,
        ),
        z3.unsat,
    )

  def test_slice_symbolic_start_bound(self):
    """Symbolic slice bound `shape[i:]` with `Length(shape) == 5` and `Length(shape[i:]) == 2`."""
    symbolic_mlir = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.list<si64>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.SymbolicSliceOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>},
          {name = "start_idx", type = si64}
        ]
      } : () -> ()
      func.func @verify_test.SymbolicSliceOp(%arg0: !clover.typeref<test.SymbolicSliceOp>) attributes {clover_base_op = "test.SymbolicSliceOp"} {
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        %in = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.SymbolicSliceOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%in) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %i = "clover.get_instance_member"(%arg0) {member_name = "start_idx"} : (!clover.typeref<test.SymbolicSliceOp>) -> si64
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c5 = "clover.literal"() {value = 5 : si64} : () -> si64
        %is_rank5 = "clover.compare"(%rank, %c5) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%is_rank5, %msg) : (i1, !clover.string) -> ()
        %tail = clover.slice %shape[%i, %rank] : (!clover.list<si64>, si64, si64) -> !clover.list<si64>
        %tail_len = "clover.call"(%tail) {callee = @len} : (!clover.list<si64>) -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %is_len2 = "clover.compare"(%tail_len, %c2) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%is_len2, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    sym_module = ir.Module.parse(symbolic_mlir, context=self.ctx)
    sym_gen = z3_emitter_lib.Z3InputGenerator(
        sym_module, 'test.SymbolicSliceOp'
    )
    start_idx = sym_gen.inputs[0].expr.members.start_idx
    self._assert_admits(sym_gen, start_idx == 3, z3.sat)
    self._assert_admits(sym_gen, start_idx == -2, z3.sat)
    self._assert_admits(sym_gen, start_idx == 1, z3.unsat)
    self._assert_admits(sym_gen, start_idx == 100, z3.unsat)

  def test_declare_enum_across_multiple_generators(self):
    """Instantiating multiple generators on a module with enums succeeds."""
    mlir_text = """
    module {
      "clover.declare_enum"() {sym_name = "SharedEnum", values = ["FIRST", "SECOND"]} : () -> ()
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    gen1 = z3_emitter_lib.Z3InputGenerator(module, None)
    gen2 = z3_emitter_lib.Z3InputGenerator(module, None)
    sort1 = domain.get_or_create_sort(gen1, '!clover.typeref<SharedEnum>')
    sort2 = domain.get_or_create_sort(gen2, '!clover.typeref<SharedEnum>')
    self.assertEqual(sort1, sort2)

  def test_next_raises_on_unknown(self):
    """Z3InputGenerator.next raises RuntimeError on z3.unknown."""
    mlir_text = """
    module {
      func.func @test_fn(%arg0: si64) {
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, None)
    # Force solver.check() to return z3.unknown via rlimit = 1 on a quantified
    # formula.
    generator.solver.set('rlimit', 1)
    x = z3.Int('x')
    f = z3.Function('f', z3.IntSort(), z3.IntSort())
    generator.solver.add(z3.ForAll([x], f(x) == f(x + 1) + x))
    with self.assertRaisesRegex(RuntimeError, 'Z3 solver returned unknown'):
      generator.next()

  def test_seq_sentinel_caching(self):
    """get_seq_sentinel caches per sort and isolates different sorts."""
    s_int1 = utils.get_seq_sentinel(z3.IntSort())
    s_int2 = utils.get_seq_sentinel(z3.IntSort())
    self.assertIs(s_int1, s_int2)
    s_bool = utils.get_seq_sentinel(z3.BoolSort())
    self.assertIsNot(s_int1, s_bool)
    self.assertEqual(s_bool.sort(), z3.BoolSort())

  def test_seq_nth_in_bounds(self):
    """seq_nth accesses elements in-bounds matching sequence elements."""
    seq = z3.Concat(z3.Unit(z3.IntVal(10)), z3.Unit(z3.IntVal(20)))
    solver = z3.Solver()
    solver.add(z3.Not(utils.seq_nth(seq, 0) == 10))
    self.assertEqual(self._check(solver), z3.unsat)
    solver.reset()
    solver.add(z3.Not(utils.seq_nth(seq, 1) == 20))
    self.assertEqual(self._check(solver), z3.unsat)

  def test_seq_nth_out_of_bounds_empty_sequence(self):
    """seq_nth on an empty sequence yields the sentinel for any index."""
    empty = z3.Empty(z3.SeqSort(z3.IntSort()))
    sentinel = utils.get_seq_sentinel(z3.IntSort())
    solver = z3.Solver()
    solver.add(z3.Not(utils.seq_nth(empty, 0) == sentinel))
    self.assertEqual(self._check(solver), z3.unsat)
    solver.reset()
    solver.add(z3.Not(utils.seq_nth(empty, -1) == sentinel))
    self.assertEqual(self._check(solver), z3.unsat)

  def test_seq_nth_out_of_bounds_routes_to_sentinel(self):
    """seq_nth routes past-length and negative indices to sentinel."""
    seq = z3.Unit(z3.IntVal(42))
    sentinel = utils.get_seq_sentinel(z3.IntSort())
    solver = z3.Solver()
    solver.add(z3.Not(utils.seq_nth(seq, 1) == sentinel))
    self.assertEqual(self._check(solver), z3.unsat)
    solver.reset()
    solver.add(z3.Not(utils.seq_nth(seq, 5) == sentinel))
    self.assertEqual(self._check(solver), z3.unsat)
    solver.reset()
    solver.add(z3.Not(utils.seq_nth(seq, -2) == sentinel))
    self.assertEqual(self._check(solver), z3.unsat)

  def test_seq_eq_empty_sequence(self):
    """seq_eq constructs structural equality for empty sequences."""
    s = z3.Const('s', z3.SeqSort(z3.IntSort()))
    solver = z3.Solver()
    solver.add(utils.seq_eq(s, []))
    solver.push()
    solver.add(z3.Length(s) == 0)
    self.assertEqual(self._check(solver), z3.sat)
    solver.pop()
    solver.add(z3.Length(s) > 0)
    self.assertEqual(self._check(solver), z3.unsat)

  def test_seq_eq_single_element(self):
    """seq_eq handles single element sequences with type auto-wrapping."""
    s = z3.Const('s', z3.SeqSort(z3.IntSort()))
    solver = z3.Solver()
    solver.add(utils.seq_eq(s, [42]))
    solver.push()
    solver.add(z3.Length(s) == 1, s[0] == 42)
    self.assertEqual(self._check(solver), z3.sat)
    solver.pop()
    solver.push()
    solver.add(s[0] == 43)
    self.assertEqual(self._check(solver), z3.unsat)
    solver.pop()
    solver.add(z3.Length(s) == 2)
    self.assertEqual(self._check(solver), z3.unsat)

  def test_seq_eq_multiple_elements(self):
    """seq_eq handles multi-element sequences with Concat(Unit(...))."""
    s = z3.Const('s', z3.SeqSort(z3.IntSort()))
    solver = z3.Solver()
    solver.add(utils.seq_eq(s, [10, 20, 30]))
    solver.push()
    solver.add(z3.Length(s) == 3, s[0] == 10, s[1] == 20, s[2] == 30)
    self.assertEqual(self._check(solver), z3.sat)
    solver.pop()
    solver.push()
    solver.add(s[1] == 99)
    self.assertEqual(self._check(solver), z3.unsat)
    solver.pop()
    solver.add(z3.Length(s) != 3)
    self.assertEqual(self._check(solver), z3.unsat)

  def test_seq_eq_bool_elements(self):
    """seq_eq handles bool sequences with BoolVal conversion."""
    s = z3.Const('s', z3.SeqSort(z3.BoolSort()))
    solver = z3.Solver()
    solver.add(utils.seq_eq(s, [True, False]))
    solver.push()
    solver.add(z3.Length(s) == 2, s[0], z3.Not(s[1]))
    self.assertEqual(self._check(solver), z3.sat)
    solver.pop()
    solver.add(s[1])
    self.assertEqual(self._check(solver), z3.unsat)

  def test_cast_runtime_type_to_tensor_struct(self):
    """`clover.cast` unwraps `!clover.runtime_type` to `!clover.typeref<tensor>`."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.list<si64>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.CastOp",
        members = [{name = "x", type = !clover.runtime_type}]
      } : () -> ()
      func.func @verify_test.CastOp(%arg0: !clover.typeref<test.CastOp>) attributes {clover_base_op = "test.CastOp"} {
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.CastOp>) -> !clover.runtime_type
        %t = clover.cast %x : !clover.runtime_type to !clover.typeref<tensor>
        %t_same = clover.cast %t : !clover.typeref<tensor> to !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%t_same) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %ok = "clover.compare"(%rank, %c2) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.CastOp')
    tensor_sort = gen.clover_to_z3_sort[gen.name_to_clover_type['tensor']]
    x_shape = tensor_sort.unwrap_fn(gen.inputs[0].expr.members.x).members.shape
    self._assert_admits(gen, z3.Length(x_shape) == 2, z3.sat)
    self._assert_admits(gen, z3.Length(x_shape) == 3, z3.unsat)

  def test_scf_if_bool_short_circuit_simplification(self):
    """Boolean short-circuit `scf.if` simplifies to `And`/`Or` instead of `If`."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.ShortCircuitOp",
        members = [{name = "a", type = i1}, {name = "b", type = i1}]
      } : () -> ()
      func.func @verify_test.ShortCircuitOp(%arg0: !clover.typeref<test.ShortCircuitOp>) attributes {clover_base_op = "test.ShortCircuitOp"} {
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        %t = clover.literal true -> i1
        %f = clover.literal false -> i1
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.ShortCircuitOp>) -> i1
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.ShortCircuitOp>) -> i1
        %and_res = scf.if %a -> (i1) {
          scf.yield %b : i1
        } else {
          scf.yield %f : i1
        }
        %or_res = scf.if %a -> (i1) {
          scf.yield %t : i1
        } else {
          scf.yield %b : i1
        }
        clover.assert_ %and_res : i1, %msg
        clover.assert_ %or_res : i1, %msg
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.ShortCircuitOp', assert_verifier=False
    )
    a = gen.inputs[0].expr.members.a
    b = gen.inputs[0].expr.members.b
    self.assertEqual(gen.verifier_assertions[0], z3.And(a, b))
    self.assertEqual(gen.verifier_assertions[1], z3.Or(a, b))


if __name__ == '__main__':
  absltest.main()
