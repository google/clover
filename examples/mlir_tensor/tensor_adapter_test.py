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

"""Unit tests for `tensor_adapter`."""

from collections.abc import Sequence
import pickle
import re

from absl.testing import absltest
from absl.testing import parameterized
from examples.mlir_tensor import tensor_adapter
from clover.testing import mlir_bridge
from clover.testing.graph_fuzzer import dialect_adapter
from mlir import ir

_ALL_CASTABLE_DTYPES: tuple[str, ...] = (
    'i1',
    'i8',
    'si8',
    'ui8',
    'i16',
    'si16',
    'ui16',
    'i32',
    'si32',
    'ui32',
    'i64',
    'si64',
    'ui64',
    'bf16',
    'f16',
    'f32',
    'f64',
    'index',
)


# Matches the op name in an emitted line such as `%v1 = "tensor.reshape"(...)`
# or `%v2 = arith.sitofp %v1 : ...`.
_OP_NAME_RE = re.compile(r'^\s*%\w+\s*=\s*"?(\w+\.\w+)')


def _op_names(emitted_ops: Sequence[str]) -> tuple[str, ...]:
  """Returns the op names of `emitted_ops`, in emission order."""
  names = []
  for line in emitted_ops:
    match = _OP_NAME_RE.match(line)
    if match is None:
      raise ValueError(f'Cannot parse op name from {line!r}.')
    names.append(match.group(1))
  return tuple(names)


def _wrap_in_func(
    src_type: str, dst_type: str, body_lines: tuple[str, ...], ret_ssa: str
) -> str:
  body = '\n'.join(body_lines)
  if body:
    body += '\n'
  return (
      'module {\n'
      f'  func.func @main(%src: {src_type}) -> {dst_type} {{\n'
      f'{body}'
      f'    func.return {ret_ssa} : {dst_type}\n'
      '  }\n'
      '}\n'
  )


class TensorAdapterTest(parameterized.TestCase):
  _ctx: ir.Context

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls._ctx = ir.Context()
    cls._ctx.load_all_available_dialects()
    cls._adapter = tensor_adapter.TensorAdapter()

  def _verify_mlir(self, mlir_text: str) -> None:
    with self._ctx, ir.Location.unknown():
      mod = ir.Module.parse(mlir_text, self._ctx)
      self.assertTrue(mod.operation.verify(), msg=mlir_text)

  def test_adapter_properties_and_picklability(self):
    self.assertEqual(self._adapter.dialect_name, 'tensor')
    self.assertEqual(self._adapter.default_runner_name, 'tensor-clover-opt')
    self.assertEqual(self._adapter.default_max_rank, 3)
    self.assertEqual(
        self._adapter.default_clover_mlir_resources,
        (tensor_adapter.TENSOR_CLOVER_MLIR,),
    )
    self.assertIn('f32', self._adapter.allowed_dtypes)
    self.assertIn('si32', self._adapter.allowed_dtypes)
    self.assertIn('ui64', self._adapter.allowed_dtypes)
    self.assertIn('i1', self._adapter.allowed_dtypes)
    self.assertIs(
        pickle.loads(pickle.dumps(tensor_adapter.TensorAdapter)),
        tensor_adapter.TensorAdapter,
    )
    restored = pickle.loads(pickle.dumps(self._adapter))
    self.assertIsInstance(restored, tensor_adapter.TensorAdapter)
    self.assertEqual(restored.dialect_name, 'tensor')
    self.assertEqual(restored.allowed_dtypes, self._adapter.allowed_dtypes)
    self.assertEqual(restored.bridge_config, self._adapter.bridge_config)

  def test_get_runner_spec(self):
    opt_spec = self._adapter.get_runner_spec('tensor-clover-opt')
    self.assertEqual(opt_spec.name, 'tensor-clover-opt')
    self.assertTrue(opt_spec.accepts_stdin)
    self.assertTrue(opt_spec.default_save_positive_rejections)
    self.assertIn('--canonicalize', opt_spec.base_args)

    verify_spec = self._adapter.get_runner_spec(
        'tensor-clover-verify', extra_args=('--clover-verifier-mode=compare',)
    )
    self.assertEqual(verify_spec.name, 'tensor-clover-verify')
    self.assertIn('--clover-verifier-mode=compare', verify_spec.base_args)

    with self.assertRaisesRegex(ValueError, 'Unknown tensor runner'):
      self._adapter.get_runner_spec('missing-runner')

  def test_emit_constant_op_verifies(self):
    const_op = mlir_bridge.ConstantOperand(
        operand_index=0,
        tensor_type='tensor<2xi64>',
        value_str='dense<[3, 4]> : tensor<2xi64>',
    )
    line = self._adapter.emit_constant_op('%c0', const_op)
    mlir_text = (
        'module {\n'
        '  func.func @main() -> tensor<2xi64> {\n'
        f'{line}\n'
        '    func.return %c0 : tensor<2xi64>\n'
        '  }\n'
        '}\n'
    )
    self._verify_mlir(mlir_text)

  @parameterized.product(
      src_dtype=_ALL_CASTABLE_DTYPES, dst_dtype=_ALL_CASTABLE_DTYPES
  )
  def test_emit_adapt_chain_all_dtype_pairs_verify(
      self, src_dtype: str, dst_dtype: str
  ):
    counter = 0

    def alloc() -> str:
      nonlocal counter
      name = f'%v{counter}'
      counter += 1
      return name

    src_type = dialect_adapter.TensorType((2, 3), src_dtype)
    dst_type = dialect_adapter.TensorType((2, 3), dst_dtype)
    adapted = self._adapter.emit_adapt_chain(
        dialect_adapter.PoolValue('%src', src_type), dst_type, alloc
    )
    self.assertIsNotNone(adapted)
    if src_dtype == dst_dtype:
      self.assertEmpty(adapted.emitted_ops)
      self.assertEqual(adapted.ssa_name, '%src')
    else:
      self.assertNotEmpty(adapted.emitted_ops)
      self.assertEqual(adapted.produced_values[-1].tensor_type, dst_type)
    mlir_text = _wrap_in_func(
        src_type.to_mlir(),
        dst_type.to_mlir(),
        adapted.emitted_ops,
        adapted.ssa_name,
    )
    self._verify_mlir(mlir_text)

  @parameterized.named_parameters(
      dict(
          testcase_name='noop',
          src_shape=(2, 3),
          src_dtype='f32',
          dst_shape=(2, 3),
          dst_dtype='f32',
          expected_ops=(),
      ),
      dict(
          testcase_name='reshape_same_elements',
          src_shape=(2, 3),
          src_dtype='f32',
          dst_shape=(3, 2),
          dst_dtype='f32',
          expected_ops=('arith.constant', 'tensor.reshape'),
      ),
      dict(
          testcase_name='reshape_to_scalar_0d',
          src_shape=(1, 1),
          src_dtype='i32',
          dst_shape=(),
          dst_dtype='i32',
          expected_ops=('arith.constant', 'tensor.reshape'),
      ),
      dict(
          testcase_name='reshape_from_scalar_0d',
          src_shape=(),
          src_dtype='i32',
          dst_shape=(1, 1),
          dst_dtype='i32',
          expected_ops=('arith.constant', 'tensor.reshape'),
      ),
      dict(
          testcase_name='reshape_zero_elements',
          src_shape=(0, 3),
          src_dtype='f16',
          dst_shape=(2, 0),
          dst_dtype='f16',
          expected_ops=('arith.constant', 'tensor.reshape'),
      ),
      dict(
          testcase_name='broadcast_prepend_rank',
          src_shape=(3,),
          src_dtype='bf16',
          dst_shape=(2, 3),
          dst_dtype='bf16',
          expected_ops=('arith.constant', 'tensor.reshape', 'tensor.concat'),
      ),
      dict(
          testcase_name='broadcast_multiaxis',
          src_shape=(1, 3),
          src_dtype='si16',
          dst_shape=(2, 4, 3),
          dst_dtype='si16',
          expected_ops=(
              'arith.constant',
              'tensor.reshape',
              'tensor.concat',
              'tensor.concat',
          ),
      ),
      dict(
          testcase_name='broadcast_scalar_to_nonzero',
          src_shape=(),
          src_dtype='ui8',
          dst_shape=(2, 3),
          dst_dtype='ui8',
          expected_ops=(
              'arith.constant',
              'tensor.reshape',
              'tensor.concat',
              'tensor.concat',
          ),
      ),
      dict(
          testcase_name='broadcast_scalar_to_zero_dim',
          src_shape=(),
          src_dtype='f32',
          dst_shape=(2, 0),
          dst_dtype='f32',
          expected_ops=(
              'arith.constant',
              'tensor.reshape',
              'tensor.concat',
              'tensor.extract_slice',
          ),
      ),
      dict(
          testcase_name='broadcast_at_direct_repeat_limit',
          src_shape=(1,),
          src_dtype='f32',
          dst_shape=(16,),
          dst_dtype='f32',
          expected_ops=('tensor.concat',),
      ),
      dict(
          testcase_name='broadcast_just_past_direct_repeat_limit',
          src_shape=(1,),
          src_dtype='f32',
          dst_shape=(17,),
          dst_dtype='f32',
          expected_ops=('tensor.empty', 'tensor.concat'),
      ),
      dict(
          testcase_name='broadcast_large_axis_uses_empty',
          src_shape=(1,),
          src_dtype='i1',
          dst_shape=(20,),
          dst_dtype='i1',
          expected_ops=('tensor.empty', 'tensor.concat'),
      ),
      dict(
          testcase_name='direct_slice_shrink',
          src_shape=(4, 6),
          src_dtype='f64',
          dst_shape=(2, 3),
          dst_dtype='f64',
          expected_ops=('tensor.extract_slice',),
      ),
      dict(
          testcase_name='direct_slice_to_zero_dim',
          src_shape=(4, 6),
          src_dtype='f32',
          dst_shape=(0, 3),
          dst_dtype='f32',
          expected_ops=('tensor.extract_slice',),
      ),
      dict(
          testcase_name='direct_pad_grow',
          src_shape=(2, 3),
          src_dtype='i64',
          dst_shape=(4, 5),
          dst_dtype='i64',
          expected_ops=(
              'tensor.empty',
              'tensor.concat',
              'tensor.empty',
              'tensor.concat',
          ),
      ),
      dict(
          testcase_name='direct_pad_from_zero_dim',
          src_shape=(0, 3),
          src_dtype='si8',
          dst_shape=(2, 3),
          dst_dtype='si8',
          expected_ops=('tensor.empty', 'tensor.concat'),
      ),
      dict(
          testcase_name='direct_pad_all_zero_dims',
          src_shape=(0, 0),
          src_dtype='ui32',
          dst_shape=(2, 3),
          dst_dtype='ui32',
          expected_ops=(
              'tensor.empty',
              'tensor.concat',
              'tensor.empty',
              'tensor.concat',
          ),
      ),
      dict(
          testcase_name='general_flatten_slice_reshape',
          src_shape=(2, 4),
          src_dtype='f32',
          dst_shape=(3, 2),
          dst_dtype='f32',
          expected_ops=(
              'arith.constant',
              'tensor.reshape',
              'tensor.extract_slice',
              'arith.constant',
              'tensor.reshape',
          ),
      ),
      dict(
          testcase_name='general_flatten_pad_reshape',
          src_shape=(2, 3),
          src_dtype='f32',
          dst_shape=(4, 2),
          dst_dtype='f32',
          expected_ops=(
              'arith.constant',
              'tensor.reshape',
              'tensor.empty',
              'tensor.concat',
              'arith.constant',
              'tensor.reshape',
          ),
      ),
      dict(
          testcase_name='general_3d_to_1d_shrink',
          src_shape=(3, 2, 2),
          src_dtype='i32',
          dst_shape=(5,),
          dst_dtype='i32',
          expected_ops=(
              'arith.constant',
              'tensor.reshape',
              'tensor.extract_slice',
          ),
      ),
      dict(
          testcase_name='cast_and_shape_adapt_combined',
          src_shape=(2, 3),
          src_dtype='si8',
          dst_shape=(3, 3),
          dst_dtype='f32',
          expected_ops=(
              'tensor.bitcast',
              'arith.sitofp',
              'tensor.empty',
              'tensor.concat',
          ),
      ),
  )
  def test_emit_adapt_chain_shape_matrix_verifies(
      self,
      src_shape: tuple[int, ...],
      src_dtype: str,
      dst_shape: tuple[int, ...],
      dst_dtype: str,
      expected_ops: tuple[str, ...],
  ):
    counter = 0

    def alloc() -> str:
      nonlocal counter
      name = f'%v{counter}'
      counter += 1
      return name

    src_type = dialect_adapter.TensorType(src_shape, src_dtype)
    dst_type = dialect_adapter.TensorType(dst_shape, dst_dtype)
    adapted = self._adapter.emit_adapt_chain(
        dialect_adapter.PoolValue('%src', src_type), dst_type, alloc
    )
    self.assertIsNotNone(adapted)
    self.assertSequenceEqual(_op_names(adapted.emitted_ops), expected_ops)
    final_type = (
        adapted.produced_values[-1].tensor_type
        if adapted.produced_values
        else src_type
    )
    self.assertEqual(final_type, dst_type)
    mlir_text = _wrap_in_func(
        src_type.to_mlir(),
        dst_type.to_mlir(),
        adapted.emitted_ops,
        adapted.ssa_name,
    )
    self._verify_mlir(mlir_text)

  @parameterized.named_parameters(
      dict(
          testcase_name='dynamic_src',
          src=dialect_adapter.TensorType((None, 3), 'f32'),
          dst=dialect_adapter.TensorType((2, 3), 'f32'),
      ),
      dict(
          testcase_name='unranked_dst',
          src=dialect_adapter.TensorType((2, 3), 'f32'),
          dst=dialect_adapter.TensorType(None, 'f32'),
      ),
      dict(
          testcase_name='unsupported_complex_cast',
          src=dialect_adapter.TensorType((2, 3), 'complex<f32>'),
          dst=dialect_adapter.TensorType((2, 3), 'f32'),
      ),
      dict(
          testcase_name='unsupported_quantized_cast',
          src=dialect_adapter.TensorType((2, 3), 'f32'),
          dst=dialect_adapter.TensorType((2, 3), '!quant.uniform<u8:f32, 0.1>'),
      ),
  )
  def test_emit_adapt_chain_rejects_unsupported_without_allocating(
      self,
      src: dialect_adapter.TensorType,
      dst: dialect_adapter.TensorType,
  ):
    alloc_count = 0

    def alloc() -> str:
      nonlocal alloc_count
      alloc_count += 1
      return f'%v{alloc_count}'

    self.assertIsNone(
        self._adapter.emit_adapt_chain(
            dialect_adapter.PoolValue('%src', src), dst, alloc
        )
    )
    self.assertEqual(alloc_count, 0)


if __name__ == '__main__':
  absltest.main()
