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

"""Unit tests for the dialect-agnostic `Z3OpSynthesizer`."""

import random
import textwrap

from absl.testing import absltest
from absl.testing import parameterized
from clover import types as clover_types
from clover.testing.graph_fuzzer import dialect_adapter
from clover.testing.graph_fuzzer import test_helpers
from clover.testing.graph_fuzzer import z3_synthesizer

_VARIADIC_TENSOR_CLOVER_MLIR = textwrap.dedent("""\
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.MockVariadicOp",
        mlir_op_name = "test.mock_variadic",
        members = [
          {
            name = "inputs",
            type = !clover.list<!clover.typeref<tensor>>,
            ods_operand_index = 0 : i64,
            is_variadic = true
          },
          {
            name = "output",
            type = !clover.typeref<tensor>,
            ods_result_index = 0 : i64
          }
        ]
      } : () -> ()
      func.func @verify_test.MockVariadicOp(
          %arg0: !clover.typeref<test.MockVariadicOp>)
          attributes {clover_base_op = "test.MockVariadicOp"} {
        func.return
      }
    }
    """)


class Z3OpSynthesizerTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._adapter = test_helpers.TestDialectAdapter()
    cls._synth = z3_synthesizer.Z3OpSynthesizer(
        cls._adapter, z3_synthesizer.SynthesizerConfig(seed=101)
    )

  @classmethod
  def tearDownClass(cls):
    cls._synth.close()
    super().tearDownClass()

  def test_discovers_e2e_ops(self):
    self.assertIn('test.ShapeOp', self._synth.op_names)
    self.assertIn('test.SliceShapeOp', self._synth.op_names)
    self.assertIn('test.PadOp', self._synth.op_names)
    self.assertIn('test.VariadicOp', self._synth.op_names)

  def test_pinned_positive_shape_op_honors_input_type(self):
    pinned_type = dialect_adapter.TensorType((2, 3), 'f32')
    spec = self._synth.synthesize_positive(
        'test.ShapeOp', pinned_operands={'input': pinned_type}
    )
    self.assertIsNotNone(spec)
    assert spec is not None
    self.assertEqual(spec.operand_type_strings, ('tensor<2x3xf32>',))
    out_type = dialect_adapter.TensorType.from_mlir(spec.result_type_strings[0])
    self.assertIsNotNone(out_type)
    assert out_type is not None
    self.assertEqual(out_type.static_shape, (2, 3))

  def test_pinned_variadic_operand_slots_and_arity(self):
    with z3_synthesizer.Z3OpSynthesizer(
        self._adapter,
        z3_synthesizer.SynthesizerConfig(seed=11),
        clover_mlir_texts=(_VARIADIC_TENSOR_CLOVER_MLIR,),
    ) as var_synth:
      slot0 = dialect_adapter.TensorType((2, 3), 'i32')
      slot2 = dialect_adapter.TensorType((4,), 'f32')
      spec = var_synth.synthesize_positive(
          'test.MockVariadicOp',
          pinned_operands={'inputs': (slot0, None, slot2)},
          variadic_counts={'inputs': 3},
      )
      self.assertIsNotNone(spec)
      assert spec is not None
      self.assertLen(spec.operand_type_strings, 3)
      self.assertEqual(spec.operand_type_strings[0], 'tensor<2x3xi32>')
      self.assertEqual(spec.operand_type_strings[2], 'tensor<4xf32>')

  def test_pinned_constant_capable_operand_disables_const_emission(self):
    self.assertEqual(
        self._synth.constant_operand_members('test.PadOp'),
        frozenset({'paddings'}),
    )
    paddings_type = dialect_adapter.TensorType((2, 2), 'i32')
    spec = self._synth.synthesize_positive(
        'test.PadOp', pinned_operands={'paddings': paddings_type}
    )
    self.assertIsNotNone(spec)
    assert spec is not None
    self.assertEqual(spec.operand_type_strings[1], 'tensor<2x2xi32>')
    const_members = {c.member_name for c in spec.constant_operands}
    self.assertNotIn('paddings', const_members)

  def test_invalid_pin_arguments_raise_value_error(self):
    sample_type = dialect_adapter.TensorType((2, 3), 'f32')
    with self.assertRaisesRegex(ValueError, 'Unknown pinned operand'):
      self._synth.synthesize_positive(
          'test.ShapeOp', pinned_operands={'bogus': sample_type}
      )
    with self.assertRaisesRegex(ValueError, 'Variadic operand'):
      self._synth.synthesize_positive(
          'test.VariadicOp', pinned_operands={'values': sample_type}
      )
    with self.assertRaisesRegex(ValueError, 'Non-variadic operand'):
      self._synth.synthesize_positive(
          'test.ShapeOp', pinned_operands={'input': (sample_type,)}
      )
    with self.assertRaisesRegex(ValueError, 'both pinned and marked none'):
      self._synth.synthesize_positive(
          'test.OptionalOp',
          pinned_operands={'mask': sample_type},
          none_operands=('mask',),
      )

  def test_out_of_bounds_pin_returns_none_without_corrupting_solver(self):
    too_large = dialect_adapter.TensorType((2, 3, 4, 5, 6), 'f32')
    self.assertIsNone(
        self._synth.synthesize_positive(
            'test.ShapeOp', pinned_operands={'input': too_large}
        )
    )
    self.assertIsNotNone(self._synth.synthesize_positive('test.ShapeOp'))

  def test_synthesizes_negative_sample(self):
    rng = random.Random(7)
    spec = self._synth.synthesize_negative('test.ShapeOp', rng)
    self.assertIsNotNone(spec)
    assert spec is not None
    self.assertIsNotNone(spec.target_assertion_index)
    self.assertNotEmpty(spec.target_assertion_hint)

  def test_closed_synthesizer_raises_runtime_error(self):
    with z3_synthesizer.Z3OpSynthesizer(
        self._adapter, clover_mlir_texts=(_VARIADIC_TENSOR_CLOVER_MLIR,)
    ) as local_synth:
      self.assertNotEmpty(local_synth.op_names)
    with self.assertRaisesRegex(RuntimeError, 'closed'):
      local_synth.synthesize_positive('test.MockVariadicOp')

  def test_invalid_synthesizer_config_raises(self):
    with self.assertRaisesRegex(ValueError, 'max_dim'):
      z3_synthesizer.SynthesizerConfig(min_dim=5, max_dim=2)
    with self.assertRaisesRegex(ValueError, 'max_tensor_size'):
      z3_synthesizer.SynthesizerConfig(max_tensor_size=0)

  def test_auto_max_tensor_size(self):
    self.assertEqual(z3_synthesizer.auto_max_tensor_size(8, 4), 4096)
    self.assertEqual(z3_synthesizer.auto_max_tensor_size(4, 2), 4096)
    self.assertEqual(z3_synthesizer.auto_max_tensor_size(16, 4), 16**4)
    self.assertEqual(
        z3_synthesizer.SynthesizerConfig().resolved_max_tensor_size, 4096
    )
    self.assertEqual(
        z3_synthesizer.SynthesizerConfig(max_dim=16).resolved_max_tensor_size,
        16**4,
    )
    self.assertEqual(
        z3_synthesizer.SynthesizerConfig(
            max_dim=16, max_tensor_size=512
        ).resolved_max_tensor_size,
        512,
    )

  def test_uses_adapter_default_max_rank_and_seq_len_when_unset(self):
    class _HighRankAdapter(test_helpers.TestDialectAdapter):

      @property
      def default_max_rank(self) -> int:
        return 5

      @property
      def default_max_seq_len(self) -> int:
        return 10

    with z3_synthesizer.Z3OpSynthesizer(
        _HighRankAdapter(),
        z3_synthesizer.SynthesizerConfig(seed=7),
        clover_mlir_texts=(_VARIADIC_TENSOR_CLOVER_MLIR,),
    ) as synth:
      self.assertEqual(synth.effective_max_rank, 5)
      self.assertEqual(synth.effective_max_seq_len, 10)
      self.assertEqual(synth.effective_max_tensor_size, 8**5)

    with z3_synthesizer.Z3OpSynthesizer(
        _HighRankAdapter(),
        z3_synthesizer.SynthesizerConfig(max_tensor_size=512, seed=7),
        clover_mlir_texts=(_VARIADIC_TENSOR_CLOVER_MLIR,),
    ) as synth:
      self.assertEqual(synth.effective_max_tensor_size, 512)

    # Explicit `max_rank` with unset `max_seq_len` preserves a larger adapter
    # `default_max_seq_len`, and scales up when `max_rank` exceeds it.
    with z3_synthesizer.Z3OpSynthesizer(
        _HighRankAdapter(),
        z3_synthesizer.SynthesizerConfig(max_rank=6, max_seq_len=None, seed=7),
        clover_mlir_texts=(_VARIADIC_TENSOR_CLOVER_MLIR,),
    ) as synth:
      self.assertEqual(synth.effective_max_rank, 6)
      self.assertEqual(synth.effective_max_seq_len, 10)

    with z3_synthesizer.Z3OpSynthesizer(
        _HighRankAdapter(),
        z3_synthesizer.SynthesizerConfig(max_rank=12, max_seq_len=None, seed=7),
        clover_mlir_texts=(_VARIADIC_TENSOR_CLOVER_MLIR,),
    ) as synth:
      self.assertEqual(synth.effective_max_rank, 12)
      self.assertEqual(synth.effective_max_seq_len, 12)

  @parameterized.named_parameters(
      ('signed_i8', True, '!quant.uniform<i8:f32, 0.1>'),
      ('signless_i8', None, '!quant.uniform<i8:f32, 0.1>'),
      ('unsigned_u8', False, '!quant.uniform<u8:f32, 0.1>'),
  )
  def test_pins_quantized_operand_across_storage_signedness(
      self, signed: bool | None, mlir_dtype: str
  ):
    quant_elem = clover_types.QuantizedType(
        clover_types.IntegerType(8, signed=signed),
        clover_types.FloatType(clover_types.FloatFormat.F32),
    )

    class _QuantAdapter(test_helpers.TestDialectAdapter):

      @property
      def allowed_elem_types(self):
        return (quant_elem,)

    quant_mlir = textwrap.dedent("""\
        module {
          "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
          "clover.declare_struct"() {sym_name = "tensor", members = [
            {name = "shape", type = !clover.optional<!clover.list<si64>>},
            {name = "element_type", type = !clover.clover_type<TYPE_META>}
          ]} : () -> ()
          "clover.declare_struct"() {sym_name = "test.QuantOp", members = [
            {name = "input", type = !clover.typeref<tensor>, ods_operand_index = 0 : i64},
            {name = "output", type = !clover.typeref<tensor>, ods_result_index = 0 : i64}
          ]} : () -> ()
          func.func @verify_test.QuantOp(%arg0: !clover.typeref<test.QuantOp>)
              attributes {clover_base_op = "test.QuantOp"} {
            func.return
          }
        }
        """)
    adapter = _QuantAdapter()
    self.assertEqual(adapter.allowed_dtypes, (mlir_dtype,))
    with z3_synthesizer.Z3OpSynthesizer(
        adapter,
        z3_synthesizer.SynthesizerConfig(max_rank=2, max_dim=4, seed=7),
        clover_mlir_texts=(quant_mlir,),
    ) as synth:
      pinned = dialect_adapter.TensorType((2, 3), mlir_dtype)
      spec = synth.synthesize_positive(
          'test.QuantOp', pinned_operands={'input': pinned}
      )
      self.assertIsNotNone(spec)
      assert spec is not None
      self.assertEqual(
          spec.operand_type_strings, (f'tensor<2x3x{mlir_dtype}>',)
      )

  def test_shaped_verifier_synthesizes_tensors_only_by_default(self):
    shaped_mlir = textwrap.dedent("""\
        module {
          "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
          "clover.declare_struct"() {sym_name = "shaped", members = [
            {name = "shape", type = !clover.optional<!clover.list<si64>>},
            {name = "element_type", type = !clover.clover_type<TYPE_META>}
          ]} : () -> ()
          "clover.declare_struct"() {sym_name = "tensor", parent = "shaped", members = [
            {name = "shape", type = !clover.optional<!clover.list<si64>>},
            {name = "element_type", type = !clover.clover_type<TYPE_META>}
          ]} : () -> ()
          "clover.declare_struct"() {
            sym_name = "test.ShapedRuntimeOp",
            mlir_op_name = "test.shaped_runtime",
            members = [
              {name = "input", type = !clover.runtime_type, ods_operand_index = 0 : i64},
              {name = "bias", type = !clover.runtime_type, ods_operand_index = 1 : i64},
              {name = "output", type = !clover.runtime_type, ods_result_index = 0 : i64}
            ]
          } : () -> ()
          func.func @verify_test.ShapedRuntimeOp(
              %arg0: !clover.typeref<test.ShapedRuntimeOp>)
              attributes {clover_base_op = "test.ShapedRuntimeOp"} {
            %in = "clover.get_instance_member"(%arg0) {member_name = "input"}
                : (!clover.typeref<test.ShapedRuntimeOp>) -> !clover.runtime_type
            %out = "clover.get_instance_member"(%arg0) {member_name = "output"}
                : (!clover.typeref<test.ShapedRuntimeOp>) -> !clover.runtime_type
            %shaped_tm = "clover.get_global_symbol"() {name = @shaped}
                : () -> !clover.clover_type<TYPE_META>
            %in_ok = "clover.call"(%in, %shaped_tm) {callee = @isinstance}
                : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
            %out_ok = "clover.call"(%out, %shaped_tm) {callee = @isinstance}
                : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
            %msg = "clover.literal"() {value = "must be shaped"} : () -> !clover.string
            "clover.assert_"(%in_ok, %msg) : (i1, !clover.string) -> ()
            "clover.assert_"(%out_ok, %msg) : (i1, !clover.string) -> ()
            func.return
          }
        }
        """)
    self.assertFalse(self._adapter.supports_non_tensor_shaped)
    with z3_synthesizer.Z3OpSynthesizer(
        self._adapter,
        z3_synthesizer.SynthesizerConfig(max_rank=2, max_dim=4, seed=17),
        clover_mlir_texts=(shaped_mlir,),
    ) as synth:
      for _ in range(5):
        spec = synth.synthesize_positive(
            'test.ShapedRuntimeOp', none_operands=('bias',)
        )
        self.assertIsNotNone(spec)
        for type_str in (*spec.operand_type_strings, *spec.result_type_strings):
          self.assertIsNotNone(
              dialect_adapter.TensorType.from_mlir(type_str),
              msg=f'Unexpected non-tensor type {type_str}',
          )

    class _ShapedAdapter(test_helpers.TestDialectAdapter):

      @property
      def supports_non_tensor_shaped(self) -> bool:
        return True

    # Even when a dialect enables non-tensor shaped values, marking a
    # multi-variant RuntimeType operand in `none_operands` must not force
    # `is_tensor=False` (which would pin it to `is_shaped=True`).
    with z3_synthesizer.Z3OpSynthesizer(
        _ShapedAdapter(),
        z3_synthesizer.SynthesizerConfig(max_rank=2, max_dim=4, seed=17),
        clover_mlir_texts=(shaped_mlir,),
    ) as shaped_synth:
      pos_sampler = shaped_synth._get_positive_sampler('test.ShapedRuntimeOp')
      meta = shaped_synth.get_struct_meta('test.ShapedRuntimeOp')
      pins = z3_synthesizer._build_pin_dict(
          pos_sampler,
          meta,
          pinned_operands=None,
          variadic_counts=None,
          none_operands=('bias',),
      )
      self.assertIsNotNone(pins)
      self.assertNotIn('bias.is_tensor', pins)


if __name__ == '__main__':
  absltest.main()
