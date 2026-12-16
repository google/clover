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

"""Unit tests for the dialect-agnostic `GraphGenerator`."""

import textwrap
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from clover.testing.graph_fuzzer import graph_generator
from clover.testing.graph_fuzzer import test_helpers
from clover.testing.graph_fuzzer import z3_synthesizer

_NO_ASSERT_CLOVER_MLIR = textwrap.dedent("""\
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.NoAssertOp",
        mlir_op_name = "test.no_assert",
        members = [
          {
            name = "input",
            type = !clover.typeref<tensor>,
            ods_operand_index = 0 : i64
          },
          {
            name = "output",
            type = !clover.typeref<tensor>,
            ods_result_index = 0 : i64
          }
        ]
      } : () -> ()
      func.func @verify_test.NoAssertOp(
          %arg0: !clover.typeref<test.NoAssertOp>)
          attributes {clover_base_op = "test.NoAssertOp"} {
        func.return
      }
    }
    """)

_SINGLE_VARIADIC_CLOVER_MLIR = textwrap.dedent("""\
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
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

_DISJOINT_DTYPE_CLOVER_MLIR = textwrap.dedent("""\
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.ProduceIntOp",
        mlir_op_name = "test.produce_int",
        members = [
          {
            name = "input",
            type = !clover.typeref<tensor>,
            ods_operand_index = 0 : i64
          },
          {
            name = "output",
            type = !clover.typeref<tensor>,
            ods_result_index = 0 : i64
          }
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.ConsumeFloatOp",
        mlir_op_name = "test.consume_float",
        members = [
          {
            name = "input",
            type = !clover.typeref<tensor>,
            ods_operand_index = 0 : i64
          },
          {
            name = "output",
            type = !clover.typeref<tensor>,
            ods_result_index = 0 : i64
          }
        ]
      } : () -> ()
      func.func @verify_test.ProduceIntOp(
          %arg0: !clover.typeref<test.ProduceIntOp>)
          attributes {clover_base_op = "test.ProduceIntOp"} {
        %msg = clover.literal "output must be i32" -> !clover.string
        %0 = clover.get_instance_member %arg0["output"] : (!clover.typeref<test.ProduceIntOp>) -> !clover.typeref<tensor>
        %1 = clover.get_instance_member %0["element_type"] : (!clover.typeref<tensor>) -> !clover.clover_type<TYPE_META>
        %2 = clover.get_global_symbol @i32 : !clover.clover_type<TYPE_META>
        %3 = clover.compare %1 eq %2 : !clover.clover_type<TYPE_META>
        clover.assert_ %3 : i1, %msg
        func.return
      }
      func.func @verify_test.ConsumeFloatOp(
          %arg0: !clover.typeref<test.ConsumeFloatOp>)
          attributes {clover_base_op = "test.ConsumeFloatOp"} {
        %msg_in = clover.literal "input must be f32" -> !clover.string
        %msg_out = clover.literal "output must be i32" -> !clover.string
        %0 = clover.get_instance_member %arg0["input"] : (!clover.typeref<test.ConsumeFloatOp>) -> !clover.typeref<tensor>
        %1 = clover.get_instance_member %0["element_type"] : (!clover.typeref<tensor>) -> !clover.clover_type<TYPE_META>
        %2 = clover.get_global_symbol @f32 : !clover.clover_type<TYPE_META>
        %3 = clover.compare %1 eq %2 : !clover.clover_type<TYPE_META>
        clover.assert_ %3 : i1, %msg_in
        %4 = clover.get_instance_member %arg0["output"] : (!clover.typeref<test.ConsumeFloatOp>) -> !clover.typeref<tensor>
        %5 = clover.get_instance_member %4["element_type"] : (!clover.typeref<tensor>) -> !clover.clover_type<TYPE_META>
        %6 = clover.get_global_symbol @i32 : !clover.clover_type<TYPE_META>
        %7 = clover.compare %5 eq %6 : !clover.clover_type<TYPE_META>
        clover.assert_ %7 : i1, %msg_out
        func.return
      }
    }
    """)


class GraphGeneratorTest(parameterized.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._adapter = test_helpers.TestDialectAdapter()
    cls._synth = z3_synthesizer.Z3OpSynthesizer(
        cls._adapter, z3_synthesizer.SynthesizerConfig(seed=42)
    )

  @classmethod
  def tearDownClass(cls):
    cls._synth.close()
    super().tearDownClass()

  def test_generates_positive_multi_op_graph(self):
    gen = graph_generator.GraphGenerator(
        self._adapter,
        self._synth,
        graph_generator.GraphGeneratorConfig(
            negative_leaf_prob=0.0,
            op_filter=('test.ShapeOp', 'test.SliceShapeOp', 'test.PadOp'),
            ops_per_graph_min=5,
            ops_per_graph_max=7,
        ),
    )
    graph = gen.generate(seed=123, force_negative=False)
    self.assertFalse(graph.is_negative)
    self.assertBetween(graph.num_ops_emitted, 5, 7)
    self.assertLen(graph.op_names, graph.num_ops_emitted)
    self.assertIn('module {', graph.mlir_text)
    self.assertIn('func.func @main(', graph.mlir_text)
    self.assertIn('func.return', graph.mlir_text)
    self.assertEqual(graph.negative_target_op, '')
    self.assertIsNone(graph.negative_assertion_index)

  def test_generates_negative_leaf_graph(self):
    gen = graph_generator.GraphGenerator(
        self._adapter,
        self._synth,
        graph_generator.GraphGeneratorConfig(
            op_filter=('test.ShapeOp', 'test.SliceShapeOp'),
            ops_per_graph_min=4,
            ops_per_graph_max=4,
        ),
    )
    graph = gen.generate(seed=99, force_negative=True)
    self.assertTrue(graph.is_negative)
    self.assertEqual(graph.num_ops_emitted, 4)
    self.assertNotEmpty(graph.negative_target_op)
    self.assertIsNotNone(graph.negative_assertion_index)
    self.assertEqual(graph.op_names[-1], graph.negative_target_op)

  def test_single_op_negative_fallback_does_not_emit_empty_graph(self):
    with z3_synthesizer.Z3OpSynthesizer(
        self._adapter,
        z3_synthesizer.SynthesizerConfig(seed=7),
        clover_mlir_texts=(_NO_ASSERT_CLOVER_MLIR,),
    ) as no_assert_synth:
      gen = graph_generator.GraphGenerator(
          self._adapter,
          no_assert_synth,
          graph_generator.GraphGeneratorConfig(
              ops_per_graph_min=1,
              ops_per_graph_max=1,
          ),
      )
      graph = gen.generate(seed=3, force_negative=True)
      self.assertFalse(graph.is_negative)
      self.assertEqual(graph.num_ops_emitted, 1)
      self.assertEqual(graph.op_names, ('test.no_assert',))

  def test_variadic_op_respects_max_variadic_len_one(self):
    with z3_synthesizer.Z3OpSynthesizer(
        self._adapter,
        z3_synthesizer.SynthesizerConfig(max_variadic_len=1, seed=19),
        clover_mlir_texts=(_SINGLE_VARIADIC_CLOVER_MLIR,),
    ) as single_var_synth:
      gen = graph_generator.GraphGenerator(
          self._adapter,
          single_var_synth,
          graph_generator.GraphGeneratorConfig(
              negative_leaf_prob=0.0,
              ops_per_graph_min=2,
              ops_per_graph_max=2,
          ),
      )
      graph = gen.generate(seed=5, force_negative=False)
      self.assertEqual(
          graph.op_names, ('test.mock_variadic', 'test.mock_variadic')
      )

  def test_unsat_pin_triggers_adapter_fallback(self):
    # Every op in `_DISJOINT_DTYPE_CLOVER_MLIR` produces `i32` tensors, whereas
    # `ConsumeFloatOp` requires an `f32` input; drawing from the pool into
    # `ConsumeFloatOp` deterministically hits UNSAT fallback + `test.adapt`.
    with z3_synthesizer.Z3OpSynthesizer(
        self._adapter,
        z3_synthesizer.SynthesizerConfig(seed=17),
        clover_mlir_texts=(_DISJOINT_DTYPE_CLOVER_MLIR,),
    ) as disjoint_synth:
      gen = graph_generator.GraphGenerator(
          self._adapter,
          disjoint_synth,
          graph_generator.GraphGeneratorConfig(
              negative_leaf_prob=0.0,
              ops_per_graph_min=10,
              ops_per_graph_max=10,
          ),
      )
      graph = gen.generate(seed=17, force_negative=False)
    self.assertGreater(graph.num_unsat_fallbacks, 0)
    self.assertGreater(graph.num_adapters_emitted, 0)
    self.assertIn('"test.adapt"', graph.mlir_text)

  @parameterized.named_parameters(
      dict(
          testcase_name='clover_full_name',
          op_filter=('test.ShapeOp',),
          expected=('test.ShapeOp',),
      ),
      dict(
          testcase_name='short_name',
          op_filter=('SliceShapeOp',),
          expected=('test.SliceShapeOp',),
      ),
      dict(
          testcase_name='mlir_mnemonic',
          op_filter=('test.pad',),
          expected=('test.PadOp',),
      ),
  )
  def test_op_filter_aliases(
      self, op_filter: tuple[str, ...], expected: tuple[str, ...]
  ):
    gen = graph_generator.GraphGenerator(
        self._adapter,
        self._synth,
        graph_generator.GraphGeneratorConfig(op_filter=op_filter),
    )
    self.assertEqual(gen.available_ops, expected)

  def test_unknown_op_filter_raises(self):
    with self.assertRaisesRegex(ValueError, 'Unknown ops in op_filter'):
      graph_generator.GraphGenerator(
          self._adapter,
          self._synth,
          graph_generator.GraphGeneratorConfig(
              op_filter=('test.does_not_exist',)
          ),
      )

  @parameterized.named_parameters(
      dict(
          testcase_name='min_lt_1',
          kwargs={'ops_per_graph_min': 0},
          regex='ops_per_graph_min',
      ),
      dict(
          testcase_name='max_lt_min',
          kwargs={'ops_per_graph_min': 5, 'ops_per_graph_max': 3},
          regex='ops_per_graph_max',
      ),
      dict(
          testcase_name='bad_prob',
          kwargs={'negative_leaf_prob': 1.5},
          regex='negative_leaf_prob',
      ),
  )
  def test_invalid_config_raises(self, kwargs: dict[str, Any], regex: str):
    with self.assertRaisesRegex(ValueError, regex):
      graph_generator.GraphGeneratorConfig(**kwargs)


if __name__ == '__main__':
  absltest.main()
