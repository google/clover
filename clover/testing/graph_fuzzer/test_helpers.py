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

"""Minimal `DialectAdapter` fixture for hermetic graph fuzzer unit tests."""

from collections.abc import Callable, Sequence
import dataclasses
import types
from typing import override

from clover import types as clover_types
from clover.sampler import sampler
from clover.testing import mlir_bridge
from clover.testing.graph_fuzzer import dialect_adapter

E2E_OPS_CLOVER_MLIR_PATH = (
    'clover/test/e2e_ops_verifiers.clover.mlir'
)

_TEST_ELEM_TYPES: tuple[sampler.ElementType, ...] = (
    clover_types.BoolType(),
    clover_types.FloatType(clover_types.FloatFormat.F32),
    clover_types.IntegerType(32),
    clover_types.IntegerType(64),
)

_TEST_ENV = types.MappingProxyType({'TEST_CLOVER_VERIFIER_MODE': 'report'})

_TEST_RUNNERS = types.MappingProxyType({
    'file-runner': dialect_adapter.RunnerSpec(
        name='file-runner',
        binary_resource_path='/fake/file-runner',
        env_vars=_TEST_ENV,
        base_args=('--passes=middle',),
        accepts_stdin=False,
        default_save_positive_rejections=False,
    ),
    'stdin-opt': dialect_adapter.RunnerSpec(
        name='stdin-opt',
        binary_resource_path='/fake/stdin-opt',
        env_vars=_TEST_ENV,
        base_args=('--canonicalize',),
        accepts_stdin=True,
        default_save_positive_rejections=True,
    ),
})


class TestDialectAdapter(dialect_adapter.DialectAdapter):
  """Minimal `test` dialect adapter for standalone OSS unit tests."""

  def __init__(self, *, supports_none: bool = True) -> None:
    self._bridge_config = mlir_bridge.DialectBridgeConfig(
        constant_operand_max_ranks={('test.PadOp', 'paddings'): 2}
    )
    self._supports_none = supports_none

  @property
  @override
  def allowed_elem_types(self) -> tuple[sampler.ElementType, ...]:
    return _TEST_ELEM_TYPES

  @property
  @override
  def bridge_config(self) -> mlir_bridge.DialectBridgeConfig:
    return self._bridge_config

  @property
  @override
  def default_clover_mlir_resources(self) -> tuple[str, ...]:
    return (E2E_OPS_CLOVER_MLIR_PATH,)

  @property
  @override
  def default_runner_name(self) -> str:
    return 'stdin-opt'

  @property
  @override
  def dialect_name(self) -> str:
    return 'test'

  @property
  @override
  def supports_none(self) -> bool:
    return self._supports_none

  @override
  def get_runner_spec(
      self, runner_name: str, extra_args: Sequence[str] = ()
  ) -> dialect_adapter.RunnerSpec:
    spec = _TEST_RUNNERS.get(runner_name)
    if spec is None:
      supported = ', '.join(sorted(_TEST_RUNNERS))
      raise ValueError(
          f'Unknown test runner {runner_name!r}; supported: {supported}.'
      )
    if not extra_args:
      return spec
    return dataclasses.replace(spec, base_args=(*spec.base_args, *extra_args))

  @override
  def emit_constant_op(
      self, ssa_name: str, const_op: mlir_bridge.ConstantOperand
  ) -> str:
    return (
        f'    {ssa_name} = "test.constant"() <{{value = {const_op.value_str}}}>'
        f' : () -> {const_op.tensor_type}'
    )

  @override
  def emit_none_op(self, ssa_name: str) -> str | None:
    if not self._supports_none:
      return None
    return f'    {ssa_name} = "test.const_none"() : () -> none'

  @override
  def none_capable_operands(self, clover_op_name: str) -> frozenset[str]:
    if clover_op_name.endswith('OptionalOp'):
      return frozenset({'mask'})
    return frozenset()

  @override
  def emit_adapt_chain(
      self,
      src: dialect_adapter.PoolValue,
      target: dialect_adapter.TensorType,
      alloc_ssa: Callable[[], str],
  ) -> dialect_adapter.AdaptedValue | None:
    if not src.tensor_type.is_static or not target.is_static:
      return None
    if src.tensor_type == target:
      return dialect_adapter.AdaptedValue(
          ssa_name=src.ssa_name, emitted_ops=(), produced_values=()
      )
    out_ssa = alloc_ssa()
    line = (
        f'    {out_ssa} = "test.adapt"({src.ssa_name}) :'
        f' ({src.tensor_type.to_mlir()}) -> {target.to_mlir()}'
    )
    return dialect_adapter.AdaptedValue(
        ssa_name=out_ssa,
        emitted_ops=(line,),
        produced_values=(dialect_adapter.PoolValue(out_ssa, target),),
    )
