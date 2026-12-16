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

"""Unit tests for `dialect_adapter` types and default hooks."""

from absl.testing import absltest
from absl.testing import parameterized
from clover import types as clover_types
from clover.testing.graph_fuzzer import dialect_adapter
from clover.testing.graph_fuzzer import test_helpers


class TensorTypeTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='static_2d_f32',
          mlir_str='tensor<2x3xf32>',
          expected_shape=(2, 3),
          expected_dtype='f32',
          expected_ranked=True,
          expected_static=True,
          expected_rank=2,
          expected_num_elements=6,
      ),
      dict(
          testcase_name='scalar_0d_bf16',
          mlir_str='tensor<bf16>',
          expected_shape=(),
          expected_dtype='bf16',
          expected_ranked=True,
          expected_static=True,
          expected_rank=0,
          expected_num_elements=1,
      ),
      dict(
          testcase_name='zero_dim_i64',
          mlir_str='tensor<0x4xi64>',
          expected_shape=(0, 4),
          expected_dtype='i64',
          expected_ranked=True,
          expected_static=True,
          expected_rank=2,
          expected_num_elements=0,
      ),
      dict(
          testcase_name='dynamic_dim_ui8',
          mlir_str='tensor<?x4xui8>',
          expected_shape=(None, 4),
          expected_dtype='ui8',
          expected_ranked=True,
          expected_static=False,
          expected_rank=2,
          expected_num_elements=None,
      ),
      dict(
          testcase_name='unranked_f16',
          mlir_str='tensor<*xf16>',
          expected_shape=None,
          expected_dtype='f16',
          expected_ranked=False,
          expected_static=False,
          expected_rank=None,
          expected_num_elements=None,
      ),
      dict(
          testcase_name='complex_scalar',
          mlir_str='tensor<complex<f32>>',
          expected_shape=(),
          expected_dtype='complex<f32>',
          expected_ranked=True,
          expected_static=True,
          expected_rank=0,
          expected_num_elements=1,
      ),
  )
  def test_from_mlir_round_trip(
      self,
      mlir_str: str,
      expected_shape: tuple[int | None, ...] | None,
      expected_dtype: str,
      expected_ranked: bool,
      expected_static: bool,
      expected_rank: int | None,
      expected_num_elements: int | None,
  ):
    parsed = dialect_adapter.TensorType.from_mlir(mlir_str)
    self.assertIsNotNone(parsed)
    assert parsed is not None
    self.assertEqual(parsed.shape, expected_shape)
    self.assertEqual(parsed.dtype, expected_dtype)
    self.assertEqual(parsed.is_ranked, expected_ranked)
    self.assertEqual(parsed.is_static, expected_static)
    self.assertEqual(parsed.rank, expected_rank)
    self.assertEqual(parsed.num_elements, expected_num_elements)
    self.assertEqual(parsed.to_mlir(), mlir_str)

  @parameterized.named_parameters(
      dict(testcase_name='none_type', type_str='none'),
      dict(
          testcase_name='custom_dialect_type',
          type_str='!custom.quant<tensor<2xi8>, 0.1 : f32, 0 : i8>',
      ),
      dict(testcase_name='empty_tensor', type_str='tensor<>'),
      dict(testcase_name='missing_dtype', type_str='tensor<2x3x>'),
      dict(testcase_name='unranked_missing_dtype', type_str='tensor<*x>'),
      dict(testcase_name='unranked_dim_prefix', type_str='tensor<*x2xf32>'),
  )
  def test_from_mlir_rejects_non_plain_tensor(self, type_str: str):
    self.assertIsNone(dialect_adapter.TensorType.from_mlir(type_str))

  def test_negative_dimension_raises(self):
    with self.assertRaisesRegex(ValueError, 'non-negative'):
      dialect_adapter.TensorType(shape=(-1, 2), dtype='f32')

  def test_empty_dtype_raises(self):
    with self.assertRaisesRegex(ValueError, 'non-empty'):
      dialect_adapter.TensorType(shape=(2,), dtype='')

  def test_adapter_derived_dtype_properties(self):
    adapter = test_helpers.TestDialectAdapter()
    self.assertEqual(adapter.allowed_dtypes, ('f32', 'i1', 'i32', 'i64'))
    self.assertEqual(adapter.non_bool_int_dtypes, frozenset({'i32', 'i64'}))
    self.assertEqual(adapter.default_max_rank, 4)
    self.assertEqual(adapter.default_max_seq_len, 4)
    attrs = adapter.postprocess_attributes(
        'test.shape',
        {'axis': '1 : i64'},
        operand_types=('tensor<2xf32>',),
        result_types=('tensor<2xf32>',),
        is_positive=True,
    )
    self.assertEqual(attrs, {'axis': '1 : i64'})

  def test_adapter_allowed_dtypes_formats_quantized_type(self):
    class _QuantAdapter(test_helpers.TestDialectAdapter):

      @property
      def allowed_elem_types(self):
        return (
            clover_types.FloatType(clover_types.FloatFormat.F32),
            clover_types.QuantizedType(
                clover_types.IntegerType(8, signed=False),
                clover_types.FloatType(clover_types.FloatFormat.F32),
            ),
        )

    adapter = _QuantAdapter()
    self.assertEqual(
        adapter.allowed_dtypes,
        ('!quant.uniform<u8:f32, 0.1>', 'f32'),
    )


class SharedAdaptHelpersTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='identical',
          src=(2, 3),
          dst=(2, 3),
          expected=True,
      ),
      dict(
          testcase_name='right_aligned_rank_increase',
          src=(1, 3),
          dst=(2, 4, 3),
          expected=True,
      ),
      dict(
          testcase_name='scalar_to_any',
          src=(),
          dst=(2, 0),
          expected=True,
      ),
      dict(
          testcase_name='higher_src_rank_false',
          src=(1, 2, 3),
          dst=(2, 3),
          expected=False,
      ),
      dict(
          testcase_name='incompatible_dim_false',
          src=(2, 3),
          dst=(4, 3),
          expected=False,
      ),
  )
  def test_is_right_aligned_broadcastable(
      self, src: tuple[int, ...], dst: tuple[int, ...], expected: bool
  ):
    self.assertEqual(
        dialect_adapter.is_right_aligned_broadcastable(src, dst), expected
    )

  def test_resolve_runner_spec(self):
    opt = dialect_adapter.RunnerSpec(
        name='opt',
        binary_resource_path='bin/opt',
        env_vars={'MODE': 'report'},
        base_args=('--cse',),
        accepts_stdin=True,
    )
    specs = {'opt': opt}
    self.assertIs(
        dialect_adapter.resolve_runner_spec(specs, 'opt', dialect_label='Test'),
        opt,
    )
    with_extra = dialect_adapter.resolve_runner_spec(
        specs, 'opt', dialect_label='Test', extra_args=('--verify-each',)
    )
    self.assertEqual(with_extra.base_args, ('--cse', '--verify-each'))
    with self.assertRaisesRegex(ValueError, 'Unknown Test runner'):
      dialect_adapter.resolve_runner_spec(specs, 'bogus', dialect_label='Test')

  def test_emit_standard_adapt_chain_paths_and_guards(self):
    counter = 0

    def alloc() -> str:
      nonlocal counter
      name = f'%t{counter}'
      counter += 1
      return name

    def emit_cast(chain: dialect_adapter.AdaptChainBuilder, dtype: str) -> None:
      chain.emit_unary(
          'test.cast', dialect_adapter.TensorType(chain.cur_type.shape, dtype)
      )

    def emit_reshape(
        chain: dialect_adapter.AdaptChainBuilder,
        dst: dialect_adapter.TensorType,
    ) -> None:
      chain.emit_unary('test.reshape', dst)

    def emit_broadcast(
        chain: dialect_adapter.AdaptChainBuilder,
        dst: dialect_adapter.TensorType,
    ) -> None:
      chain.emit_unary('test.broadcast', dst)

    def emit_slice(
        chain: dialect_adapter.AdaptChainBuilder, dst_shape: tuple[int, ...]
    ) -> None:
      chain.emit_unary(
          'test.slice',
          dialect_adapter.TensorType(dst_shape, chain.cur_type.dtype),
      )

    def emit_pad(
        chain: dialect_adapter.AdaptChainBuilder, dst_shape: tuple[int, ...]
    ) -> None:
      chain.emit_unary(
          'test.pad',
          dialect_adapter.TensorType(dst_shape, chain.cur_type.dtype),
      )

    # General fallback: cast -> flatten -> pad -> reshape.
    adapted = dialect_adapter.emit_standard_adapt_chain(
        dialect_adapter.PoolValue(
            '%src', dialect_adapter.TensorType((2, 3), 'i8')
        ),
        dialect_adapter.TensorType((2, 2, 2), 'f32'),
        alloc,
        emit_cast=emit_cast,
        emit_reshape=emit_reshape,
        emit_broadcast=emit_broadcast,
        emit_slice=emit_slice,
        emit_pad=emit_pad,
    )
    self.assertIsNotNone(adapted)
    assert adapted is not None
    self.assertLen(adapted.emitted_ops, 4)
    self.assertIn('"test.cast"', adapted.emitted_ops[0])
    self.assertIn('"test.reshape"', adapted.emitted_ops[1])
    self.assertIn('"test.pad"', adapted.emitted_ops[2])
    self.assertIn('"test.reshape"', adapted.emitted_ops[3])
    self.assertEqual(
        adapted.produced_values[-1].tensor_type,
        dialect_adapter.TensorType((2, 2, 2), 'f32'),
    )

    # `can_pad=False` bails out before allocating any SSA names.
    before_counter = counter
    self.assertIsNone(
        dialect_adapter.emit_standard_adapt_chain(
            dialect_adapter.PoolValue(
                '%src', dialect_adapter.TensorType((2, 3), 'f32')
            ),
            dialect_adapter.TensorType((4, 3), 'complex<f32>'),
            alloc,
            emit_cast=emit_cast,
            emit_reshape=emit_reshape,
            emit_broadcast=emit_broadcast,
            emit_slice=emit_slice,
            emit_pad=emit_pad,
            can_pad=lambda dtype: dtype != 'complex<f32>',
        )
    )
    self.assertEqual(counter, before_counter)

    # `max_rank` guard rejects over-rank targets.
    self.assertIsNone(
        dialect_adapter.emit_standard_adapt_chain(
            dialect_adapter.PoolValue(
                '%src', dialect_adapter.TensorType((1,), 'f32')
            ),
            dialect_adapter.TensorType((1, 1, 1, 1, 1), 'f32'),
            alloc,
            emit_cast=emit_cast,
            emit_reshape=emit_reshape,
            emit_broadcast=emit_broadcast,
            emit_slice=emit_slice,
            emit_pad=emit_pad,
            max_rank=4,
        )
    )


if __name__ == '__main__':
  absltest.main()
