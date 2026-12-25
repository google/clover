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

"""Unit tests for `testing/mlir_bridge.py`."""

import json
import math
from typing import Any, cast

from absl.testing import absltest
from clover import clover_dialect
from clover import floating_point as fp
from clover import utils as clover_utils
from clover.sampler import metrics
from clover.sampler import negative_sampler
from clover.sampler import sampler
from clover.testing import mlir_bridge
from clover.z3_emitter import types as z3_types
from mlir import ir

_AUTO_CONST_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_struct"() {
    sym_name = "tensor",
    members = [
      {name = "element_type", type = !clover.clover_type<TYPE_META>},
      {name = "shape", type = !clover.optional<!clover.list<si64>>}
    ]
  } : () -> ()
  "clover.declare_struct"() {
    sym_name = "test.AutoConstOp",
    members = [
      {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
      {name = "axis", ods_operand_index = 1 : i64, type = !clover.typeref<tensor>},
      {name = "perm", ods_operand_index = 2 : i64, type = !clover.typeref<tensor>},
      {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
      {name = "keep_dims", type = i1},
      {name = "scale_shift", type = i32}
    ]
  } : () -> ()
  func.func @verify_test.AutoConstOp(%arg0: !clover.typeref<test.AutoConstOp>)
      attributes {clover_base_op = "test.AutoConstOp"} {
    %ax = "clover.get_instance_member"(%arg0) {member_name = "axis"}
        : (!clover.typeref<test.AutoConstOp>) -> !clover.typeref<tensor>
    %c0 = "clover.call"(%ax) {callee = @constant_int}
        : (!clover.typeref<tensor>) -> !clover.optional<si64>
    %pm = "clover.get_instance_member"(%arg0) {member_name = "perm"}
        : (!clover.typeref<test.AutoConstOp>) -> !clover.typeref<tensor>
    %c1 = "clover.call"(%pm) {callee = @constant_ints}
        : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
    func.return
  }
}
"""


class MlirBridgeTest(absltest.TestCase):
  """Tests for dialect-generic MLIR formatting, configs, and bounds."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True
    self.ctx.__enter__()
    self.loc = ir.Location.unknown(self.ctx)
    self.loc.__enter__()

  def tearDown(self):
    self.loc.__exit__(None, None, None)
    self.ctx.__exit__(None, None, None)
    super().tearDown()

  def _parse_float_attr(self, mnemonic: str, val: float) -> ir.FloatAttr:
    """Formats `val` for `mnemonic` and parses it back as `ir.FloatAttr`."""
    res = sampler.SampleResult(
        op_name='test.FloatOp', sample={}, flat_assignment={}, num_repairs=0
    )
    lit = mlir_bridge._format_attr_value(
        'alpha',
        mnemonic,
        '',
        val,
        (),
        res,
        mlir_bridge.DEFAULT_BRIDGE_CONFIG,
    )
    attr = ir.Attribute.parse(lit, self.ctx)
    self.assertIsInstance(attr, ir.FloatAttr)
    return ir.FloatAttr(attr)

  def test_absent_optional_io_and_unsegmented_variadic_guard(self):
    """Verifies `{'tensor': None}` handling and multi-variadic segment checks."""
    seg_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.OptIoOp",
        has_operand_segments = true,
        has_result_segments = true,
        members = [
          {name = "a", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "opt_in1", ods_operand_index = 1 : i64, is_optional = true,
           type = !clover.optional<!clover.typeref<tensor>>},
          {name = "opt_in2", ods_operand_index = 2 : i64, is_optional = true,
           type = !clover.optional<!clover.typeref<tensor>>},
          {name = "bias_or_none", ods_operand_index = 3 : i64,
           type = !clover.optional<!clover.typeref<tensor>>},
          {name = "out0", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "opt_out1", ods_result_index = 1 : i64, is_optional = true,
           type = !clover.optional<!clover.typeref<tensor>>}
        ]
      } : () -> ()
    }
    """
    sample = {
        'a': {'element_type': 'f32', 'shape': [2]},
        'opt_in1': None,
        'opt_in2': {'tensor': None},
        'bias_or_none': {'tensor': None},
        'out0': {'element_type': 'f32', 'shape': [2]},
        'opt_out1': {'tensor': None},
    }
    spec = mlir_bridge.sample_to_mlir_spec(
        seg_ir, sample, clover_op_name='test.OptIoOp'
    )
    self.assertEqual(spec.operand_type_strings, ('tensor<2xf32>', 'none'))
    self.assertEqual(spec.result_type_strings, ('tensor<2xf32>',))
    self.assertEqual(spec.operand_group_counts, (1, 0, 0, 1))
    self.assertEqual(
        spec.attributes['operandSegmentSizes'], 'array<i32: 1, 0, 0, 1>'
    )
    self.assertEqual(spec.attributes['resultSegmentSizes'], 'array<i32: 1, 0>')
    self.assertIsNotNone(ir.Module.parse(spec.to_mlir_module(), self.ctx))

    bad_in_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.BadInOp",
        members = [
          {name = "v0", ods_operand_index = 0 : i64,
           type = !clover.list<!clover.typeref<tensor>>},
          {name = "opt1", ods_operand_index = 1 : i64, is_optional = true,
           type = !clover.optional<!clover.typeref<tensor>>}
        ]
      } : () -> ()
    }
    """
    with self.assertRaisesRegex(ValueError, 'has_operand_segments'):
      mlir_bridge.extract_struct_meta(bad_in_ir, 'test.BadInOp')

    bad_out_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.BadOutOp",
        members = [
          {name = "r0", ods_result_index = 0 : i64,
           type = !clover.list<!clover.typeref<tensor>>},
          {name = "r1", ods_result_index = 1 : i64, is_optional = true,
           type = !clover.optional<!clover.typeref<tensor>>}
        ]
      } : () -> ()
    }
    """
    with self.assertRaisesRegex(ValueError, 'has_result_segments'):
      mlir_bridge.extract_struct_meta(bad_out_ir, 'test.BadOutOp')

  def test_arbitrary_width_int_clamping_and_signless_constant_guard(self):
    """Verifies arbitrary `(s|u)?i<w>` attr clamping and signless constant guard."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.NarrowIntOp",
        members = [
          {name = "c_i4", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "c_si32", ods_operand_index = 1 : i64, type = !clover.typeref<tensor>},
          {name = "c_ui8", ods_operand_index = 2 : i64, type = !clover.typeref<tensor>},
          {name = "c_i1", ods_operand_index = 3 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "a_i4", type = i4},
          {name = "a_ui4", type = ui4},
          {name = "a_si8", type = si8},
          {name = "l_i4", type = !clover.list<i4>},
          {name = "l_ui4", type = !clover.list<ui4>}
        ]
      } : () -> ()
    }
    """
    const_map = {
        'constant_ints_0': z3_types.ConstantOperandSource(
            z3_types.ConstantOperandKind.INTS, 'c_i4'
        ),
        'constant_int_0': z3_types.ConstantOperandSource(
            z3_types.ConstantOperandKind.INT, 'c_si32'
        ),
        'constant_ints_1': z3_types.ConstantOperandSource(
            z3_types.ConstantOperandKind.INTS, 'c_ui8'
        ),
        'constant_ints_2': z3_types.ConstantOperandSource(
            z3_types.ConstantOperandKind.INTS, 'c_i1'
        ),
    }
    base_sample = {
        'c_i4': {'element_type': 'i4', 'shape': [2]},
        'c_si32': {'element_type': 'si32', 'shape': []},
        'c_ui8': {'element_type': 'ui8', 'shape': [2]},
        'c_i1': {'element_type': 'i1', 'shape': [2]},
        'out': {'element_type': 'i32', 'shape': [2]},
        'a_i4': 99,
        'a_ui4': -5,
        'a_si8': -300,
        'l_i4': [-20, 0, 20],
        'l_ui4': [-3, 10, 99],
        'constant_int_0': 3,
        'constant_ints_1': [1, 2],
    }

    # In-range signless `i4` ([-8, 7]) materializes; `si32`, `ui8`, and `c_i1`
    # stay block arguments (signless guard for `si32`/`ui8` and boolean tensor
    # block argument convention for `i1`).
    spec_ok = mlir_bridge.sample_to_mlir_spec(
        ir_text,
        base_sample | {'constant_ints_0': [-8, 7], 'constant_ints_2': [0, 1]},
        clover_op_name='test.NarrowIntOp',
        constant_operand_sources=const_map,
    )
    self.assertEqual(spec_ok.attributes['a_i4'], '7 : i4')
    self.assertEqual(spec_ok.attributes['a_ui4'], '0 : ui4')
    self.assertEqual(spec_ok.attributes['a_si8'], '-128 : si8')
    self.assertEqual(
        spec_ok.attributes['l_i4'], 'dense<[-8, 0, 7]> : tensor<3xi4>'
    )
    self.assertEqual(
        spec_ok.attributes['l_ui4'], 'dense<[0, 10, 15]> : tensor<3xui4>'
    )
    self.assertEqual(
        [(c.operand_index, c.value_str) for c in spec_ok.constant_operands],
        [(0, 'dense<[-8, 7]> : tensor<2xi4>')],
    )
    mod_ok = spec_ok.to_mlir_module()
    self.assertIn('"test.narrow_int"(%const0, %arg0, %arg1, %arg2)', mod_ok)
    self.assertIsNotNone(ir.Module.parse(mod_ok, self.ctx))

    # Out-of-range `i4` (8 > 7) and `i1` (2 > 1) must NOT clamp: both fall back
    # to block arguments so MLIR agrees with Z3's unmutated value.
    spec_overflow = mlir_bridge.sample_to_mlir_spec(
        ir_text,
        base_sample | {'constant_ints_0': [-8, 8], 'constant_ints_2': [0, 2]},
        clover_op_name='test.NarrowIntOp',
        constant_operand_sources=const_map,
    )
    self.assertEmpty(spec_overflow.constant_operands)
    mod_overflow = spec_overflow.to_mlir_module()
    self.assertIn('"test.narrow_int"(%arg0, %arg1, %arg2, %arg3)', mod_overflow)
    self.assertIsNotNone(ir.Module.parse(mod_overflow, self.ctx))

  def test_automatic_constant_discovery_flat_fallback_and_1d_unit_shape(self):
    """Verifies `constant_operand_sources=None`, `flat_assignment`, & `(1,)`."""
    mod = ir.Module.parse(_AUTO_CONST_IR, self.ctx)

    # 1. Automatic discovery (`constant_operand_sources=None`) + 1-D `(1,)`
    # shape formatting (`dense<[7]> : tensor<1xi32>`).
    sample_res = sampler.SampleResult(
        op_name='test.AutoConstOp',
        sample={
            'x': {'element_type': 'f32', 'shape': [2, 3]},
            'axis': {'element_type': 'i32', 'shape': [1]},
            'perm': {'element_type': 'i32', 'shape': [2]},
            'out': {'element_type': 'f32', 'shape': [3, 2]},
            'constant_int_0': 7,
            'constant_ints_0': [1, 0],
        },
        flat_assignment={},
        num_repairs=0,
    )
    spec = mlir_bridge.sample_to_mlir_spec(mod, sample_res)
    self.assertEqual(
        [(c.operand_index, c.value_str) for c in spec.constant_operands],
        [
            (1, 'dense<[7]> : tensor<1xi32>'),
            (2, 'dense<[1, 0]> : tensor<2xi32>'),
        ],
    )
    self.assertIsNotNone(ir.Module.parse(spec.to_mlir_module(), self.ctx))

    # Passing an explicit empty mapping `{}` suppresses auto-discovery.
    spec_suppressed = mlir_bridge.sample_to_mlir_spec(
        mod, sample_res, constant_operand_sources={}
    )
    self.assertEmpty(spec_suppressed.constant_operands)

    # Legacy string-value shorthand in `constant_operand_sources` is rejected.
    with self.assertRaisesRegex(
        ValueError, 'Unsupported constant_operand_sources entry'
    ):
      mlir_bridge.sample_to_mlir_spec(
          mod,
          sample_res,
          constant_operand_sources=cast(Any, {'constant_int_0': 'axis'}),
      )

    # 2. Fallback to `flat_assignment` when `sample` omits `constant_int*`.
    flat_present = sampler.SampleResult(
        op_name='test.AutoConstOp',
        sample={
            'x': {'element_type': 'f32', 'shape': [2, 3]},
            'axis': {'element_type': 'i32', 'shape': [3]},
            'perm': {'element_type': 'i32', 'shape': [2]},
            'out': {'element_type': 'f32', 'shape': [3, 2]},
        },
        flat_assignment={
            'constant_int_0.is_some': True,
            'constant_int_0': -2,
            'constant_ints_0.is_some': True,
            'len(constant_ints_0)': 2,
            'constant_ints_0[0]': 1,
            'constant_ints_0[1]': 0,
        },
        num_repairs=0,
    )
    spec_flat = mlir_bridge.sample_to_mlir_spec(mod, flat_present)
    self.assertEqual(
        [(c.operand_index, c.value_str) for c in spec_flat.constant_operands],
        [
            (1, 'dense<-2> : tensor<3xi32>'),
            (2, 'dense<[1, 0]> : tensor<2xi32>'),
        ],
    )

    # 3. `is_some == False` in `flat_assignment` keeps operands as block args.
    flat_absent = sampler.SampleResult(
        op_name='test.AutoConstOp',
        sample=flat_present.sample,
        flat_assignment=flat_present.flat_assignment | {
            'constant_int_0.is_some': False,
            'constant_ints_0.is_some': False,
        },
        num_repairs=0,
    )
    self.assertEmpty(
        mlir_bridge.sample_to_mlir_spec(mod, flat_absent).constant_operands
    )

  def test_clover_op_to_mlir_name(self):
    self.assertEqual(
        mlir_bridge.clover_op_to_mlir_name('test.BroadcastOp'),
        'test.broadcast',
    )
    self.assertEqual(
        mlir_bridge.clover_op_to_mlir_name('tfl.ReshapeOp'),
        'tfl.reshape',
    )
    self.assertEqual(
        mlir_bridge.clover_op_to_mlir_name('test.BatchToSpaceOp'),
        'test.batch_to_space',
    )

  def test_complex_elem_type_rendering(self):
    fmt = mlir_bridge._format_mlir_elem_type
    self.assertEqual(fmt('t.Op', 'x', 'complex<f32>'), 'complex<f32>')
    self.assertEqual(fmt('t.Op', 'x', 'complex<f64>'), 'complex<f64>')
    self.assertEqual(fmt('t.Op', 'x', 'complex<i16>'), 'complex<i16>')
    self.assertEqual(fmt('t.Op', 'x', 'ComplexF32'), 'complex<f32>')
    # Types that used to collapse silently to complex<f32> now raise.
    for lossy in (
        'complex<complex<f32>>',
        'complex<any>',
        'complex<NoneType>',
        'complex<f8E4M3FN>',
    ):
      with self.assertRaisesRegex(ValueError, 'Cannot render element type'):
        fmt('t.Op', 'x', lossy)

  def test_constant_int_materialization_multi_dim(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.MultiDimOp",
        members = [
          {name = "pad", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
    }
    """
    sample = {
        'pad': {'element_type': 'i32', 'shape': [2, 3]},
        'out': {'element_type': 'f32', 'shape': [2, 3]},
        'constant_ints_0': [1, 2, 3, 4, 5, 6],
    }
    spec = mlir_bridge.sample_to_mlir_spec(
        ir_text,
        sample,
        clover_op_name='test.MultiDimOp',
        constant_operand_sources={
            'constant_ints_0': z3_types.ConstantOperandSource(
                z3_types.ConstantOperandKind.INTS, 'pad'
            )
        },
    )
    self.assertLen(spec.constant_operands, 1)
    c = spec.constant_operands[0]
    self.assertEqual(c.operand_index, 0)
    self.assertEqual(c.tensor_type, 'tensor<2x3xi32>')
    self.assertEqual(
        c.value_str, 'dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>'
    )
    self.assertEqual(c.kind, z3_types.ConstantOperandKind.INTS)
    self.assertEqual(c.shape, (2, 3))
    self.assertEqual(c.values, (1, 2, 3, 4, 5, 6))
    func_text = spec.to_mlir_func()
    self.assertIn('func.func @main() -> tensor<2x3xf32>', func_text)
    self.assertIn(
        '%const0 = "arith.constant"() <{value = dense<[[1, 2, 3], [4, 5, 6]]> :'
        ' tensor<2x3xi32>}>',
        func_text,
    )
    self.assertIn('"test.multi_dim"(%const0)', func_text)

  def test_constant_int_materialization_scalar_splat(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SplatOp",
        members = [
          {name = "axis", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
    }
    """
    sample = {
        'axis': {'element_type': 'i32', 'shape': []},
        'out': {'element_type': 'i32', 'shape': [4]},
        'constant_int_0': 1,
    }
    spec = mlir_bridge.sample_to_mlir_spec(
        ir_text,
        sample,
        clover_op_name='test.SplatOp',
        constant_operand_sources={
            'constant_int_0': z3_types.ConstantOperandSource(
                z3_types.ConstantOperandKind.INT, 'axis'
            )
        },
    )
    self.assertLen(spec.constant_operands, 1)
    self.assertEqual(
        spec.constant_operands[0].value_str, 'dense<1> : tensor<i32>'
    )
    func_text = spec.to_mlir_func()
    self.assertIn('func.func @main() -> tensor<4xi32>', func_text)
    self.assertIn('"test.splat"(%const0)', func_text)

  def test_constant_int_zero_dim(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.EmptyOp",
        members = [
          {name = "empty", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
    }
    """
    sample = {
        'empty': {'element_type': 'i32', 'shape': [0]},
        'out': {'element_type': 'i32', 'shape': [1]},
        'constant_ints_0': [],
    }
    spec = mlir_bridge.sample_to_mlir_spec(
        ir_text,
        sample,
        clover_op_name='test.EmptyOp',
        constant_operand_sources={
            'constant_ints_0': z3_types.ConstantOperandSource(
                z3_types.ConstantOperandKind.INTS, 'empty'
            )
        },
    )
    self.assertLen(spec.constant_operands, 1)
    self.assertEqual(
        spec.constant_operands[0].value_str, 'dense<> : tensor<0xi32>'
    )

  def test_default_bounds_variadic_tensors(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "element_type", type = !clover.clover_type<TYPE_META>},
          {name = "shape", type = !clover.optional<!clover.list<si64>>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.VariadicOp",
        members = [
          {name = "values", ods_operand_index = 0 : i64, is_variadic = true, type = !clover.list<!clover.typeref<tensor>>},
          {name = "output", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "extras", ods_result_index = 1 : i64, is_variadic = true, type = !clover.list<!clover.typeref<tensor>>}
        ]
      } : () -> ()
      func.func @verify_test.VariadicOp(%arg0: !clover.typeref<test.VariadicOp>) attributes {clover_base_op = "test.VariadicOp"} {
        func.return
      }
    }
    """
    bounds = mlir_bridge.default_bounds(ir_text, 'test.VariadicOp')
    self.assertEqual(bounds['len(values)'], 4)
    self.assertEqual(bounds['len(values.shape)'], 3)
    self.assertEqual(bounds['max(values.shape)'], 16)
    self.assertEqual(bounds['len(output.shape)'], 6)
    self.assertEqual(bounds['max(output.shape)'], 16)
    self.assertEqual(bounds['len(extras)'], 4)
    self.assertEqual(bounds['len(extras.shape)'], 3)
    self.assertEqual(bounds['max(extras.shape)'], 16)

    tighter = mlir_bridge.default_bounds(
        ir_text, 'test.VariadicOp', max_int_attr=8, max_rank=2, max_seq_len=2
    )
    self.assertEqual(tighter['len(values)'], 2)
    self.assertEqual(tighter['len(values.shape)'], 2)
    self.assertEqual(tighter['max(values.shape)'], 8)
    self.assertEqual(tighter['len(extras.shape)'], 2)

  def test_derive_sampler_bounds_and_negative_shape_bounds(self):
    """Verifies `derive_sampler_bounds` 1-D/2-D constant & variadic rank caps."""
    neg_cfg = mlir_bridge.DEFAULT_NEGATIVE_SHAPE_BOUNDS
    self.assertEqual(neg_cfg.max_dim, 64)
    self.assertEqual(neg_cfg.max_rank, 6)
    self.assertEqual(neg_cfg.max_tensor_size, 4096)
    self.assertEqual(neg_cfg.min_dim, 0)
    self.assertFalse(neg_cfg.static_shapes_only)
    sampler_cfg = neg_cfg.to_sampler_config(seed=7)
    self.assertEqual(sampler_cfg.max_dim, 64)
    self.assertEqual(sampler_cfg.min_dim, 0)
    self.assertEqual(sampler_cfg.seed, 7)

    # 1. Default 1-D `constant_ints` (`perm`) vs scalar `constant_int` (`axis`).
    mod = ir.Module.parse(_AUTO_CONST_IR, self.ctx)
    bounds_1d = mlir_bridge.derive_sampler_bounds(
        mod, 'test.AutoConstOp', max_dim=16, max_int_attr=20, max_rank=6
    )
    self.assertEqual(bounds_1d['len(x.shape)'], 6)
    self.assertEqual(bounds_1d['max(x.shape)'], 16)
    self.assertEqual(bounds_1d['len(axis.shape)'], 0)
    self.assertEqual(bounds_1d['constant_int_0'], 20)
    self.assertEqual(bounds_1d['len(perm.shape)'], 1)
    self.assertEqual(bounds_1d['max(perm.shape)'], 6)
    self.assertEqual(bounds_1d['len(constant_ints_0)'], 6)
    self.assertEqual(bounds_1d['max(constant_ints_0)'], 20)
    self.assertEqual(bounds_1d['scale_shift'], 20)
    self.assertNotIn('keep_dims', bounds_1d)

    # 2. 2-D `constant_operand_max_ranks` override (e.g. `[rank, 2]` paddings).
    cfg_2d = mlir_bridge.DialectBridgeConfig(
        constant_operand_max_ranks={('test.AutoConstOp', 'perm'): 2}
    )
    bounds_2d = mlir_bridge.derive_sampler_bounds(
        mod,
        'test.AutoConstOp',
        config=cfg_2d,
        max_dim=16,
        max_int_attr=20,
        max_rank=6,
    )
    self.assertEqual(bounds_2d['len(perm.shape)'], 2)
    self.assertEqual(bounds_2d['max(perm.shape)'], 6)
    self.assertEqual(bounds_2d['len(constant_ints_0)'], 12)
    self.assertEqual(bounds_2d['max(constant_ints_0)'], 20)

    # 3. Variadic rank cap (`min(max_rank, 4)`) + `packed_output_rank_deltas`.
    pack_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "tfl.PackOp",
        members = [
          {name = "values", ods_operand_index = 0 : i64, is_variadic = true,
           type = !clover.list<!clover.typeref<tensor>>},
          {name = "output", ods_result_index = 0 : i64,
           type = !clover.typeref<tensor>},
          {name = "axis", type = i32}
        ]
      } : () -> ()
    }
    """
    pack_cfg = mlir_bridge.DialectBridgeConfig(
        packed_output_rank_deltas={'tfl.PackOp': 1}
    )
    pack_bounds = mlir_bridge.derive_sampler_bounds(
        pack_ir,
        'tfl.PackOp',
        config=pack_cfg,
        max_dim=16,
        max_int_attr=12,
        max_rank=6,
        max_seq_len=6,
        max_variadic_len=3,
    )
    self.assertEqual(pack_bounds['len(values)'], 3)
    self.assertEqual(pack_bounds['len(values.shape)'], 4)
    self.assertEqual(pack_bounds['len(output.shape)'], 5)
    self.assertEqual(pack_bounds['axis'], 12)

    list_attr_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.PadAttrOp",
        members = [
          {name = "input", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "output", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "paddings", type = !clover.list<i32>},
          {name = "axes", type = !clover.list<i32>}
        ]
      } : () -> ()
    }
    """
    list_cfg = mlir_bridge.DialectBridgeConfig(
        list_attr_max_lens={('test.PadAttrOp', 'paddings'): 10}
    )
    list_bounds = mlir_bridge.derive_sampler_bounds(
        list_attr_ir,
        'test.PadAttrOp',
        config=list_cfg,
        max_rank=5,
        max_seq_len=5,
    )
    self.assertEqual(list_bounds['len(paddings)'], 10)
    self.assertEqual(list_bounds['len(axes)'], 5)

  def test_dialect_bridge_config_formatting_hooks(self):
    """Verifies `enum_attr_prefixes`, `pair_matrix_attrs`, & `elem_type_overrides`."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.ConfigOp",
        members = [
          {name = "cond", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "x", ods_operand_index = 1 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "padding", type = !clover.typeref<Padding>},
          {name = "mode", type = !clover.typeref<Mode>},
          {name = "paddings", type = !clover.list<i64>},
          {name = "strides", type = !clover.list<i64>},
          {name = "pad_val", type = !clover.attribute<mlir::Attribute>}
        ]
      } : () -> ()
    }
    """
    cfg = mlir_bridge.DialectBridgeConfig(
        elem_type_overrides={
            (
                'test.ConfigOp',
                'cond',
                'quantized',
            ): '!quant.uniform<u8:f32, 0.1>',
            (
                'test.ConfigOp',
                'out',
                'quantized',
            ): '!quant.uniform<u8:f32, 0.1>',
        },
        enum_attr_prefixes={'Padding': '#test.pad'},
        pair_matrix_attrs=frozenset({('test.ConfigOp', 'paddings')}),
    )
    dyn = clover_utils.DYNAMIC_DIM
    res = sampler.SampleResult(
        op_name='test.ConfigOp',
        sample={
            'cond': {'element_type': 'quantized', 'shape': [dyn, 2]},
            'x': {'element_type': 'quantized', 'shape': [2, 2]},
            'out': {'element_type': 'quantized', 'shape': [2, 2]},
            'padding': 'SAME',
            'mode': 'FAST',
            'paddings': [1, 2, 3, 4],
            'strides': [1, 2, 3, 4],
            'pad_val': 'tok',
        },
        flat_assignment={'pad_val.type': 'i32'},
        num_repairs=0,
    )
    spec = mlir_bridge.sample_to_mlir_spec(ir_text, res, config=cfg)
    self.assertEqual(
        spec.operand_type_strings,
        (
            'tensor<?x2x!quant.uniform<u8:f32, 0.1>>',
            'tensor<2x2x!quant.uniform<i8:f32, 0.1>>',
        ),
    )
    self.assertEqual(
        spec.result_type_strings,
        ('tensor<2x2x!quant.uniform<u8:f32, 0.1>>',),
    )
    self.assertEqual(spec.attributes['padding'], '#test.pad<SAME>')
    self.assertEqual(spec.attributes['mode'], '#test.mode<FAST>')
    self.assertEqual(
        spec.attributes['paddings'], 'dense<[[1, 2], [3, 4]]> : tensor<2x2xi64>'
    )
    self.assertEqual(
        spec.attributes['strides'], 'dense<[1, 2, 3, 4]> : tensor<4xi64>'
    )
    self.assertEqual(spec.attributes['pad_val'], '0 : ui8')
    self.assertIsNotNone(ir.Module.parse(spec.to_mlir_module(), self.ctx))

    # Empty `pair_matrix_attrs` -> `dense<> : tensor<0x2xi64>`; odd length in
    # negative sample -> 1-D fallback `dense<[1, 2, 3]> : tensor<3xi64>`.
    empty_spec = mlir_bridge.sample_to_mlir_spec(
        ir_text,
        res.sample | {
            'paddings': [],
            'out': {'element_type': 'f32', 'shape': [1]},
        },
        clover_op_name='test.ConfigOp',
        config=cfg,
    )
    self.assertEqual(
        empty_spec.attributes['paddings'], 'dense<> : tensor<0x2xi64>'
    )
    self.assertIsNotNone(
        ir.Attribute.parse(empty_spec.attributes['paddings'], self.ctx)
    )

    odd_spec = mlir_bridge.sample_to_mlir_spec(
        ir_text,
        res.sample | {
            'paddings': [1, 2, 3],
            'out': {'element_type': 'f32', 'shape': [1]},
        },
        clover_op_name='test.ConfigOp',
        config=cfg,
    )
    self.assertEqual(
        odd_spec.attributes['paddings'], 'dense<[1, 2, 3]> : tensor<3xi64>'
    )
    self.assertIsNotNone(
        ir.Attribute.parse(odd_spec.attributes['paddings'], self.ctx)
    )

  def test_extract_struct_meta_attributes_and_segments(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SegmentedOp",
        mlir_op_name = "test.custom_segmented",
        has_operand_segments = true,
        has_result_segments = true,
        members = [
          {name = "a", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "opt_b", ods_operand_index = 1 : i64, is_optional = true, type = !clover.optional<!clover.typeref<tensor>>},
          {name = "var_c", ods_operand_index = 2 : i64, is_variadic = true, type = !clover.list<!clover.typeref<tensor>>},
          {name = "out0", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "out1", ods_result_index = 1 : i64, type = !clover.typeref<tensor>},
          {name = "stride", type = i32},
          {name = "counts", cpp_type = "::mlir::DenseI32ArrayAttr", type = !clover.list<i32>}
        ]
      } : () -> ()
    }
    """
    meta = mlir_bridge.extract_struct_meta(ir_text, 'test.SegmentedOp')
    self.assertEqual(meta.clover_op_name, 'test.SegmentedOp')
    self.assertEqual(meta.mlir_op_name, 'test.custom_segmented')
    self.assertTrue(meta.has_operand_segments)
    self.assertTrue(meta.has_result_segments)
    self.assertLen(meta.operands, 3)
    self.assertEqual(meta.operands[0].name, 'a')
    self.assertFalse(meta.operands[0].is_optional)
    self.assertEqual(meta.operands[1].name, 'opt_b')
    self.assertTrue(meta.operands[1].is_optional)
    self.assertEqual(meta.operands[2].name, 'var_c')
    self.assertTrue(meta.operands[2].is_variadic)
    self.assertLen(meta.results, 2)
    self.assertIn('stride', meta.attributes)
    self.assertIn('counts', meta.attributes)

  def test_float_formats_clamping_and_special_values(self):
    """Verifies all 15 `FloatFormat`s parse and clamp to exact IEEE/OCP domains."""
    self.assertLen(fp.FloatFormat, 15)
    res = sampler.SampleResult(
        op_name='test.FloatOp', sample={}, flat_assignment={}, num_repairs=0
    )
    probe_vals = (
        0.0,
        -0.0,
        1.5,
        -1.5,
        100.0,
        -100.0,
        1e6,
        -1e6,
        1e300,
        -1e300,
        math.inf,
        -math.inf,
        math.nan,
    )
    for props in fp.FLOAT_FORMAT_PROPERTIES.values():
      for val in probe_vals:
        with self.subTest(mnemonic=props.mnemonic, val=val):
          lit = mlir_bridge._format_attr_value(
              'alpha',
              props.mnemonic,
              '',
              val,
              (),
              res,
              mlir_bridge.DEFAULT_BRIDGE_CONFIG,
          )
          self.assertIsInstance(ir.Attribute.parse(lit, self.ctx), ir.FloatAttr)

    self.assertEqual(self._parse_float_attr('f8E4M3FN', 1e6).value, 448.0)
    self.assertEqual(self._parse_float_attr('f8E4M3FN', -1e6).value, -448.0)
    self.assertEqual(self._parse_float_attr('f8E4M3FN', math.inf).value, 448.0)
    self.assertTrue(
        math.isnan(self._parse_float_attr('f8E4M3FN', math.nan).value)
    )
    self.assertEqual(self._parse_float_attr('f8E8M0FNU', 0.0).value, 2.0**-127)
    self.assertEqual(self._parse_float_attr('f8E8M0FNU', -0.0).value, 2.0**-127)
    self.assertEqual(
        self._parse_float_attr('f8E8M0FNU', math.inf).value, 2.0**127
    )
    self.assertEqual(self._parse_float_attr('f4E2M1FN', 100.0).value, 6.0)
    self.assertEqual(self._parse_float_attr('f4E2M1FN', -100.0).value, -6.0)
    self.assertEqual(self._parse_float_attr('f4E2M1FN', math.nan).value, 0.0)
    self.assertEqual(self._parse_float_attr('f6E2M3FN', 100.0).value, 7.5)
    self.assertEqual(self._parse_float_attr('f6E3M2FN', 100.0).value, 28.0)
    self.assertEqual(self._parse_float_attr('f8E4M3B11FNUZ', 100.0).value, 30.0)

  def test_multi_result_formatting(self):
    spec = mlir_bridge.MlirOpSpec(
        clover_op_name='test.MultiOutOp',
        mlir_op_name='test.multi_out',
        operand_type_strings=('tensor<2xi32>',),
        result_type_strings=('tensor<2xi32>', 'tensor<2xf32>'),
        attributes={},
    )
    func_text = spec.to_mlir_func()
    self.assertIn(
        'func.func @main(%arg0: tensor<2xi32>) -> (tensor<2xi32>,'
        ' tensor<2xf32>)',
        func_text,
    )
    self.assertIn(
        '%0:2 = "test.multi_out"(%arg0) : (tensor<2xi32>) -> (tensor<2xi32>,'
        ' tensor<2xf32>)',
        func_text,
    )
    self.assertIn(
        'func.return %0#0, %0#1 : tensor<2xi32>, tensor<2xf32>', func_text
    )

  def test_non_ascii_string_escaping_and_spec_metadata(self):
    """Verifies `ir.StringAttr` hex escaping and `MlirOpSpec` metadata keys."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.MetaOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "vars", ods_operand_index = 1 : i64, is_variadic = true,
           type = !clover.list<!clover.typeref<tensor>>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "label", type = !clover.string},
          {name = "empty_i32", cpp_type = "::mlir::DenseI32ArrayAttr",
           type = !clover.list<i32>},
          {name = "empty_i64", cpp_type = "::mlir::DenseI64ArrayAttr",
           type = !clover.list<i64>}
        ]
      } : () -> ()
    }
    """
    sample = {
        'x': {'element_type': 'f32', 'shape': [1]},
        'vars': [
            {'element_type': 'f32', 'shape': [2]},
            {'element_type': 'f32', 'shape': [3]},
        ],
        'out': {'element_type': 'f32', 'shape': [1]},
        'label': 'café\n"λ"\x07',
        'empty_i32': [],
        'empty_i64': [],
    }
    valid_res = sampler.SampleResult(
        op_name='test.MetaOp', sample=sample, flat_assignment={}, num_repairs=0
    )
    valid_spec = mlir_bridge.sample_to_mlir_spec(ir_text, valid_res)
    self.assertNotIn('\\u', valid_spec.attributes['label'])
    parsed_label = ir.Attribute.parse(valid_spec.attributes['label'], self.ctx)
    self.assertEqual(ir.StringAttr(parsed_label).value, 'café\n"λ"\x07')
    self.assertEqual(valid_spec.attributes['empty_i32'], 'array<i32>')
    self.assertEqual(valid_spec.attributes['empty_i64'], 'array<i64>')
    self.assertEqual(valid_spec.operand_group_counts, (1, 2))
    self.assertIsNone(valid_spec.target_assertion_index)
    self.assertNotIn('target_assertion_index', valid_spec.to_dict())
    self.assertIsNotNone(ir.Module.parse(valid_spec.to_mlir_module(), self.ctx))

    invalid_res = negative_sampler.InvalidSampleResult(
        op_name='test.MetaOp',
        sample=sample,
        flat_assignment={},
        num_repairs=1,
        target_assertion_index=4,
        target_assertion_hint='rank must match',
    )
    report = metrics.DiversityReport('test.MetaOp', 1, 1, 1, 0, 0.0)
    suite = negative_sampler.InvalidSamplingSuiteResult(
        op_name='test.MetaOp',
        results=(invalid_res,),
        num_attempted=1,
        diversity_report=report,
        num_assertions_total=5,
        num_assertions_covered=1,
        infeasible_assertions=(),
        unknown_assertions=(),
    )
    (invalid_spec,) = mlir_bridge.suite_to_mlir_specs(ir_text, suite)
    self.assertEqual(invalid_spec.target_assertion_index, 4)
    self.assertEqual(invalid_spec.target_assertion_hint, 'rank must match')
    self.assertEqual(invalid_spec.operand_group_counts, (1, 2))
    parsed_json = json.loads(mlir_bridge.specs_to_jsonl([invalid_spec]))
    self.assertEqual(parsed_json['target_assertion_index'], 4)
    self.assertEqual(parsed_json['target_assertion_hint'], 'rank must match')

  def test_optional_and_variadic_operands_with_segments(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SegmentOp",
        has_operand_segments = true,
        has_result_segments = false,
        members = [
          {name = "a", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "opt", ods_operand_index = 1 : i64, is_optional = true, type = !clover.optional<!clover.typeref<tensor>>},
          {name = "var", ods_operand_index = 2 : i64, is_variadic = true, type = !clover.list<!clover.typeref<tensor>>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
    }
    """
    # Case 1: optional present, variadic has 2 items.
    sample1 = {
        'a': {'element_type': 'f32', 'shape': [2]},
        'opt': {'element_type': 'f32', 'shape': [2]},
        'var': [
            {'element_type': 'f32', 'shape': [3]},
            {'element_type': 'f32', 'shape': [4]},
        ],
        'out': {'element_type': 'f32', 'shape': [2]},
    }
    spec1 = mlir_bridge.sample_to_mlir_spec(
        ir_text, sample1, clover_op_name='test.SegmentOp'
    )
    self.assertLen(spec1.operand_type_strings, 4)
    self.assertEqual(
        spec1.attributes.get('operandSegmentSizes'), 'array<i32: 1, 1, 2>'
    )
    func_text1 = spec1.to_mlir_func()
    self.assertIn(
        '%arg0: tensor<2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<3xf32>,'
        ' %arg3: tensor<4xf32>',
        func_text1,
    )

    # Case 2: optional absent (None), variadic has 0 items.
    sample2 = {
        'a': {'element_type': 'f32', 'shape': [2]},
        'opt': None,
        'var': [],
        'out': {'element_type': 'f32', 'shape': [2]},
    }
    spec2 = mlir_bridge.sample_to_mlir_spec(
        ir_text, sample2, clover_op_name='test.SegmentOp'
    )
    self.assertLen(spec2.operand_type_strings, 1)
    self.assertEqual(
        spec2.attributes.get('operandSegmentSizes'), 'array<i32: 1, 0, 0>'
    )
    func_text2 = spec2.to_mlir_func()
    self.assertIn('func.func @main(%arg0: tensor<2xf32>)', func_text2)

  def test_quantized_storage_types_and_clover_attribute_edge_cases(self):
    """Verifies all 11 quantized storage types and `!clover.attribute` cases."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.QuantPadOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "pad_val", type = !clover.attribute<mlir::Attribute>}
        ]
      } : () -> ()
    }
    """
    quant_cases = (
        ('qi2', 'i2', 'i2'),
        ('qi4', 'i4', 'i4'),
        ('qi8', 'i8', 'i8'),
        ('qi16', 'i16', 'i16'),
        ('qi32', 'i32', 'i32'),
        ('quantized', 'i8', 'i8'),
        ('qui2', 'u2', 'ui2'),
        ('qui4', 'u4', 'ui4'),
        ('qui8', 'u8', 'ui8'),
        ('qui16', 'u16', 'ui16'),
        ('qui32', 'u32', 'ui32'),
        ('quantized<ui8, f32>', 'u8', 'ui8'),
        ('quantized<si8, f32>', 'i8', 'i8'),
        ('quantized<i8, f32>', 'i8', 'i8'),
        ('quantized<ui16, f32>', 'u16', 'ui16'),
        ('quantized<f32, f32>', 'i8', 'i8'),
    )
    self.assertIsNone(mlir_bridge._parse_parameterized_quant('quantized<bad>'))
    self.assertEqual(mlir_bridge._parse_quant_storage('ui_bad'), ('i8', 'i8'))
    self.assertEqual(mlir_bridge._parse_quant_storage('x8'), ('i8', 'i8'))
    for clover_q, q_store, attr_int in quant_cases:
      with self.subTest(clover_q=clover_q):
        res = sampler.SampleResult(
            op_name='test.QuantPadOp',
            sample={
                'x': {'element_type': clover_q, 'shape': [2]},
                'out': {'element_type': clover_q, 'shape': [2]},
                'pad_val': 'tok',
            },
            flat_assignment={'pad_val.type': 'i32'},
            num_repairs=0,
        )
        spec = mlir_bridge.sample_to_mlir_spec(ir_text, res)
        expected_tensor = f'tensor<2x!quant.uniform<{q_store}:f32, 0.1>>'
        self.assertEqual(spec.operand_type_strings, (expected_tensor,))
        self.assertEqual(spec.result_type_strings, (expected_tensor,))
        self.assertEqual(spec.attributes['pad_val'], f'0 : {attr_int}')
        self.assertIsNotNone(ir.Module.parse(spec.to_mlir_module(), self.ctx))

    edge_cases = (
        ('bool', 'bool', 'true'),
        ('f32', 'i1', 'true'),
        ('f8E8M0FNU', 'f8E8M0FNU', '1.0 : f8E8M0FNU'),
        ('f32', 'f8E4M3FN', '0.0 : f8E4M3FN'),
        ('f32', 'complex<f32>', '"invalid"'),
        ('f32', 'str', '"invalid"'),
        ('f32', 'none', '"invalid"'),
        ('f32', 'NoneType', '"invalid"'),
        ('f32', 'list<i32>', '"invalid"'),
        ('quantized', 'quantized', '"invalid"'),
    )
    for out_elem, attr_elem, expected in edge_cases:
      with self.subTest(out_elem=out_elem, attr_elem=attr_elem):
        res = sampler.SampleResult(
            op_name='test.QuantPadOp',
            sample={
                'x': {'element_type': out_elem, 'shape': [2]},
                'out': {'element_type': out_elem, 'shape': [2]},
                'pad_val': 'tok',
            },
            flat_assignment={'pad_val.type': attr_elem},
            num_repairs=0,
        )
        spec = mlir_bridge.sample_to_mlir_spec(ir_text, res)
        self.assertEqual(spec.attributes['pad_val'], expected)
        self.assertIsNotNone(
            ir.Attribute.parse(spec.attributes['pad_val'], self.ctx)
        )

    no_results_res = sampler.SampleResult(
        op_name='test.QuantPadOp',
        sample={'pad_val': 'tok'},
        flat_assignment={'pad_val.type': 'i32'},
        num_repairs=0,
    )
    self.assertEqual(
        mlir_bridge._format_attr_value(
            'pad_val',
            '!clover.attribute<mlir::Attribute>',
            '',
            'tok',
            (),
            no_results_res,
        ),
        '0 : i32',
    )

  def test_typed_attribute_formatting(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.AttrsOp",
        members = [
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "flag", type = i1},
          {name = "i32_val", type = i32},
          {name = "i64_val", type = i64},
          {name = "name_str", type = !clover.string},
          {name = "dense_i32", cpp_type = "::mlir::DenseI32ArrayAttr", type = !clover.list<i32>},
          {name = "dense_i64", cpp_type = "::mlir::DenseI64ArrayAttr", type = !clover.list<i64>},
          {name = "elem_attr", cpp_type = "::mlir::ElementsAttr", type = !clover.list<i64>},
          {name = "raw_si64", type = !clover.list<si64>},
          {name = "signed_dense", cpp_type = "::mlir::DenseIntElementsAttr", type = !clover.list<si64>}
        ]
      } : () -> ()
    }
    """
    sample = {
        'out': {'element_type': 'f32', 'shape': [1]},
        'flag': True,
        'i32_val': 42,
        'i64_val': 100,
        'name_str': 'hello',
        'dense_i32': [1, 2, 3],
        'dense_i64': [4, 5],
        'elem_attr': [6, 7],
        'raw_si64': [-1, 8],
        'signed_dense': [-1, 8],
    }
    spec = mlir_bridge.sample_to_mlir_spec(
        ir_text, sample, clover_op_name='test.AttrsOp'
    )
    attrs = spec.attributes
    self.assertEqual(attrs['flag'], 'true')
    self.assertEqual(attrs['i32_val'], '42 : i32')
    self.assertEqual(attrs['i64_val'], '100 : i64')
    self.assertEqual(attrs['name_str'], '"hello"')
    self.assertEqual(attrs['dense_i32'], 'array<i32: 1, 2, 3>')
    self.assertEqual(attrs['dense_i64'], 'array<i64: 4, 5>')
    self.assertEqual(attrs['elem_attr'], 'dense<[6, 7]> : tensor<2xi64>')
    self.assertEqual(attrs['raw_si64'], 'dense<[-1, 8]> : tensor<2xi64>')
    self.assertEqual(attrs['signed_dense'], 'dense<[-1, 8]> : tensor<2xsi64>')

  def test_array_and_dense_array_attr_formatting(self):
    """Formats `::mlir::ArrayAttr` and all built-in `Dense*ArrayAttr` kinds."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.AllArrayAttrsOp",
        members = [
          {name = "perm_i64", type = !clover.list<i64>,
           cpp_type = "::mlir::ArrayAttr"},
          {name = "perm_si32", type = !clover.list<si32>,
           cpp_type = "::mlir::ArrayAttr"},
          {name = "empty_perm", type = !clover.list<i64>,
           cpp_type = "::mlir::ArrayAttr"},
          {name = "dense_bool", type = !clover.list<i1>,
           cpp_type = "::mlir::DenseBoolArrayAttr"},
          {name = "empty_bool", type = !clover.list<i1>,
           cpp_type = "::mlir::DenseBoolArrayAttr"},
          {name = "dense_i8", type = !clover.list<i8>,
           cpp_type = "::mlir::DenseI8ArrayAttr"},
          {name = "dense_i16", type = !clover.list<i16>,
           cpp_type = "::mlir::DenseI16ArrayAttr"},
          {name = "dense_f32", type = !clover.list<f32>,
           cpp_type = "::mlir::DenseF32ArrayAttr"},
          {name = "dense_f64", type = !clover.list<f64>,
           cpp_type = "::mlir::DenseF64ArrayAttr"},
          {name = "empty_f32", type = !clover.list<f32>,
           cpp_type = "::mlir::DenseF32ArrayAttr"}
        ]
      } : () -> ()
    }
    """
    sample = {
        'perm_i64': [1, -2],
        'perm_si32': [-3, 4],
        'empty_perm': [],
        'dense_bool': [True, False],
        'empty_bool': [],
        'dense_i8': [-200, 200],
        'dense_i16': [-40000, 40000],
        'dense_f32': [1.5, -2.25],
        'dense_f64': [0.5, float('inf')],
        'empty_f32': [],
    }
    spec = mlir_bridge.sample_to_mlir_spec(
        ir_text, sample, clover_op_name='test.AllArrayAttrsOp'
    )
    attrs = spec.attributes
    self.assertEqual(attrs['perm_i64'], '[1 : i64, -2 : i64]')
    self.assertEqual(attrs['perm_si32'], '[-3 : si32, 4 : si32]')
    self.assertEqual(attrs['empty_perm'], '[]')
    self.assertEqual(attrs['dense_bool'], 'array<i1: true, false>')
    self.assertEqual(attrs['empty_bool'], 'array<i1>')
    self.assertEqual(attrs['dense_i8'], 'array<i8: -128, 127>')
    self.assertEqual(attrs['dense_i16'], 'array<i16: -32768, 32767>')
    self.assertEqual(attrs['empty_f32'], 'array<f32>')
    # Every formatted attribute parses back cleanly with MLIR's parser.
    for name, lit in attrs.items():
      parsed = ir.Attribute.parse(lit, self.ctx)
      self.assertIsNotNone(parsed, f'{name} failed to parse: {lit}')
    self.assertIsInstance(
        ir.Attribute.parse(attrs['perm_i64'], self.ctx), ir.ArrayAttr
    )
    self.assertIsInstance(
        ir.Attribute.parse(attrs['dense_bool'], self.ctx), ir.DenseBoolArrayAttr
    )
    self.assertIsInstance(
        ir.Attribute.parse(attrs['dense_f32'], self.ctx), ir.DenseF32ArrayAttr
    )
    self.assertIsInstance(
        ir.Attribute.parse(attrs['dense_f64'], self.ctx), ir.DenseF64ArrayAttr
    )

  def test_zero_result_formatting(self):
    spec = mlir_bridge.MlirOpSpec(
        clover_op_name='test.SinkOp',
        mlir_op_name='test.sink',
        operand_type_strings=('tensor<2xi32>',),
        result_type_strings=(),
        attributes={'mode': '"fast"'},
    )
    func_text = spec.to_mlir_func()
    self.assertIn('func.func @main(%arg0: tensor<2xi32>) {', func_text)
    self.assertIn(
        '"test.sink"(%arg0) <{mode = "fast"}> : (tensor<2xi32>) -> ()',
        func_text,
    )
    self.assertIn('func.return\n  }', func_text)

  def test_format_non_tensor_shaped_as_memref(self):
    """Renders non-tensor `shaped` samples as valid MLIR `memref<...>` types."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.ShapedBridgeOp",
        has_operand_segments = true,
        members = [
          {name = "static_in", ods_operand_index = 0 : i64, type = !clover.runtime_type},
          {name = "dyn_in", ods_operand_index = 1 : i64, type = !clover.runtime_type},
          {name = "scalar_in", ods_operand_index = 2 : i64, type = !clover.runtime_type},
          {name = "unranked_in", ods_operand_index = 3 : i64, type = !clover.runtime_type},
          {name = "complex_in", ods_operand_index = 4 : i64, type = !clover.runtime_type},
          {name = "opt_absent", ods_operand_index = 5 : i64, is_optional = true, type = !clover.optional<!clover.runtime_type>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.runtime_type}
        ]
      } : () -> ()
    }
    """
    sample = {
        'static_in': {'shaped': {'element_type': 'i32', 'shape': [2, 3]}},
        'dyn_in': {
            'shaped': {
                'element_type': 'f32',
                'shape': [2, clover_utils.DYNAMIC_DIM],
            }
        },
        'scalar_in': {'shaped': {'element_type': 'f32', 'shape': []}},
        'unranked_in': {'shaped': {'element_type': 'f32', 'shape': None}},
        'complex_in': {
            'shaped': {'element_type': 'complex<f32>', 'shape': [4]}
        },
        'opt_absent': {'shaped': None},
        'out': {'tensor': {'element_type': 'f32', 'shape': [2, 3]}},
        'constant_int_0': 1,
    }
    spec = mlir_bridge.sample_to_mlir_spec(
        ir_text,
        sample,
        clover_op_name='test.ShapedBridgeOp',
        constant_operand_sources={
            'constant_int_0': z3_types.ConstantOperandSource(
                z3_types.ConstantOperandKind.INT, 'static_in'
            )
        },
    )
    self.assertEqual(
        spec.operand_type_strings,
        (
            'memref<2x3xi32>',
            'memref<2x?xf32>',
            'memref<f32>',
            'memref<*xf32>',
            'memref<4xcomplex<f32>>',
        ),
    )
    self.assertEqual(spec.result_type_strings, ('tensor<2x3xf32>',))
    # Constant materialization (`dense<...> : tensor<...>`) is skipped for
    # non-tensor `shaped` (`memref<...>`) operands.
    self.assertEmpty(spec.constant_operands)
    parsed = ir.Module.parse(spec.to_mlir_func(), self.ctx)
    self.assertIsNotNone(parsed)

    # Quantized element types cannot be rendered faithfully as MLIR `memref`.
    quant_sample = dict(sample)
    quant_sample['complex_in'] = {
        'shaped': {'element_type': 'qi8', 'shape': [4]}
    }
    with self.assertRaisesRegex(
        ValueError, 'Cannot render quantized element type'
    ):
      mlir_bridge.sample_to_mlir_spec(
          ir_text, quant_sample, clover_op_name='test.ShapedBridgeOp'
      )

  def test_default_and_derive_bounds_for_shaped_operand(self):
    """Populates rank and dimension bounds for `shaped` and `list<shaped>`."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "shaped",
        members = [
          {name = "shape", type = !clover.optional<!clover.list<i64>>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_enum"() {
        sym_name = "my_reshaped_attr",
        values = ["A", "B"]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.ShapedBoundsOp",
        members = [
          {name = "inp", ods_operand_index = 0 : i64, type = !clover.typeref<shaped>},
          {name = "extras", ods_operand_index = 1 : i64, is_variadic = true, type = !clover.list<!clover.typeref<shaped>>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<shaped>},
          {name = "cfg", type = !clover.typeref<my_reshaped_attr>}
        ]
      } : () -> ()
    }
    """
    def_bounds = mlir_bridge.default_bounds(
        ir_text, 'test.ShapedBoundsOp', max_rank=4, max_int_attr=16
    )
    self.assertEqual(def_bounds['len(inp.shape)'], 4)
    self.assertEqual(def_bounds['max(inp.shape)'], 16)
    self.assertEqual(def_bounds['len(extras.shape)'], 3)
    self.assertEqual(def_bounds['len(out.shape)'], 4)
    self.assertNotIn('len(cfg.shape)', def_bounds)
    self.assertNotIn('max(cfg.shape)', def_bounds)

    derived = mlir_bridge.derive_sampler_bounds(
        ir_text, 'test.ShapedBoundsOp', max_rank=5, max_dim=8
    )
    self.assertEqual(derived['len(inp.shape)'], 4)
    self.assertEqual(derived['max(inp.shape)'], 8)
    self.assertEqual(derived['len(extras.shape)'], 4)
    self.assertEqual(derived['len(out.shape)'], 4)
    self.assertNotIn('len(cfg.shape)', derived)
    self.assertNotIn('max(cfg.shape)', derived)

  def test_value_type_operands_format_without_tensor_dict(self):
    """Formats `!clover.value<T>` operands/results directly as MLIR types."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.ScalarValOp",
        has_operand_segments = true,
        has_result_segments = false,
        members = [
          {name = "cond", ods_operand_index = 0 : i64, type = !clover.value<i1>},
          {name = "msg", ods_operand_index = 1 : i64, type = !clover.value<!clover.string>},
          {name = "any_val", ods_operand_index = 2 : i64, type = !clover.value<!clover.runtime_type>},
          {name = "opt_n", ods_operand_index = 3 : i64, is_optional = true, type = !clover.optional<!clover.value<si32>>},
          {name = "extras", ods_operand_index = 4 : i64, is_variadic = true, type = !clover.list<!clover.value<f32>>},
          {name = "res", ods_result_index = 0 : i64, type = !clover.value<i1>}
        ]
      } : () -> ()
    }
    """
    sample = {
        'cond': {'type': 'bool'},
        'msg': {'type': 'str'},
        'any_val': {'type': 'i32'},
        'opt_n': {'type': 'si32'},
        'extras': [{'type': 'f32'}, {'type': 'f32'}],
        'res': {'type': 'bool'},
    }
    spec = mlir_bridge.sample_to_mlir_spec(
        ir_text, sample, clover_op_name='test.ScalarValOp'
    )
    self.assertEqual(
        spec.operand_type_strings,
        ('i1', '!clover.string', 'i32', 'si32', 'f32', 'f32'),
    )
    self.assertEqual(spec.result_type_strings, ('i1',))
    self.assertEqual(
        spec.attributes.get('operandSegmentSizes'),
        'array<i32: 1, 1, 1, 1, 2>',
    )
    derived = mlir_bridge.derive_sampler_bounds(ir_text, 'test.ScalarValOp')
    self.assertIn('len(extras)', derived)
    self.assertNotIn('len(extras.shape)', derived)
    self.assertNotIn('max(extras.shape)', derived)

    absent_sample = {
        'cond': {'type': 'bool'},
        'msg': {'type': 'str'},
        'any_val': 'opaque_runtime_type!val!0',
        'opt_n': None,
        'extras': [],
        'res': {'type': 'bool'},
    }
    absent_spec = mlir_bridge.sample_to_mlir_spec(
        ir_text, absent_sample, clover_op_name='test.ScalarValOp'
    )
    self.assertEqual(
        absent_spec.operand_type_strings,
        ('i1', '!clover.string', 'none'),
    )
    self.assertIsNotNone(ir.Module.parse(absent_spec.to_mlir_func(), self.ctx))

    # Exercise `{'tensor': None}` and `None` on `!clover.value<runtime_type>`
    # (e.g., `TFL_TensorOfOrNone` bias operands) through `sample_to_mlir_spec`.
    for absent_runtime in ({'tensor': None}, None):
      none_tensor_sample = {
          **absent_sample,
          'any_val': absent_runtime,
      }
      none_tensor_spec = mlir_bridge.sample_to_mlir_spec(
          ir_text, none_tensor_sample, clover_op_name='test.ScalarValOp'
      )
      self.assertEqual(
          none_tensor_spec.operand_type_strings,
          ('i1', '!clover.string', 'none'),
      )
      self.assertIsNotNone(
          ir.Module.parse(none_tensor_spec.to_mlir_func(), self.ctx)
      )

    # Positional `!clover.optional<!clover.value<...>>` (`is_optional=False`).
    pos_opt_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.PosOptValOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.optional<!clover.value<si32>>}
        ]
      } : () -> ()
    }
    """
    pos_opt_spec = mlir_bridge.sample_to_mlir_spec(
        pos_opt_ir, {'x': None}, clover_op_name='test.PosOptValOp'
    )
    self.assertEqual(pos_opt_spec.operand_type_strings, ('none',))
    self.assertIsNotNone(ir.Module.parse(pos_opt_spec.to_mlir_func(), self.ctx))

    parsed = ir.Module.parse(spec.to_mlir_func(), self.ctx)
    self.assertIsNotNone(parsed)

  def test_format_value_type_fallback_and_variadic_runtime_bounds(self):
    """Formats absent scalar ValueTypes via config and bounds runtime variadics."""
    custom_cfg = mlir_bridge.DialectBridgeConfig(
        elem_type_overrides={('test.VarRtOp', 's', 'si32'): 'i32'}
    )
    self.assertEqual(
        mlir_bridge._format_value_type(
            'test.VarRtOp', 's', '!clover.value<si32>', None, custom_cfg
        ),
        'i32',
    )
    for clover_inner in (
        '!clover.value<!clover.imported_mlir_type>',
        '!clover.value<!clover.list<i32>>',
        '!clover.value<!clover.clover_type<ANY>>',
        '!clover.value<!clover.runtime_type>',
        '!clover.value<complex<f8E4M3FN>>',
        '!clover.value<complex<str>>',
    ):
      self.assertEqual(
          mlir_bridge._format_value_type(
              'test.VarRtOp', 'x', clover_inner, None
          ),
          'none',
          clover_inner,
      )
    for non_mlir_sample in (
        {'type': 'MyEnum'},
        {'type': 'unknown_nominal_0'},
        {'type': 'list<i32>'},
        {'type': 'complex<f8E4M3FN>'},
        {'type': 'complex<str>'},
        {'type': 'complex<MyEnum>'},
        {'type': 'NoneType'},
        {'type': 'any'},
        {'type': '*'},
        {'type': 'none'},
    ):
      self.assertEqual(
          mlir_bridge._format_value_type(
              'test.VarRtOp',
              'x',
              '!clover.value<!clover.runtime_type>',
              non_mlir_sample,
          ),
          'none',
          non_mlir_sample,
      )

    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.VarRtOp",
        has_operand_segments = true,
        has_result_segments = true,
        members = [
          {name = "rt_in", ods_operand_index = 0 : i64, is_variadic = true, type = !clover.list<!clover.runtime_type>},
          {name = "custom_in", ods_operand_index = 1 : i64, is_variadic = true, type = !clover.list<!clover.typeref<custom_shaped>>},
          {name = "val_rt_in", ods_operand_index = 2 : i64, is_variadic = true, type = !clover.list<!clover.value<!clover.runtime_type>>},
          {name = "rt_out", ods_result_index = 0 : i64, is_variadic = true, type = !clover.list<!clover.value<!clover.runtime_type>>}
        ]
      } : () -> ()
    }
    """
    derived = mlir_bridge.derive_sampler_bounds(
        ir_text, 'test.VarRtOp', max_rank=5, max_dim=8
    )
    for name in ('rt_in', 'custom_in'):
      self.assertEqual(derived[f'len({name}.shape)'], 4, name)
      self.assertEqual(derived[f'max({name}.shape)'], 8, name)
    for name in ('val_rt_in', 'rt_out'):
      self.assertEqual(derived[f'len({name})'], 4, name)
      self.assertNotIn(f'len({name}.shape)', derived, name)
      self.assertNotIn(f'max({name}.shape)', derived, name)

    shaped_ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "shaped",
        members = [
          {name = "shape", type = !clover.optional<!clover.list<si64>>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        parent = "shaped",
        members = []
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "custom_shaped",
        parent = "shaped",
        members = []
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.VarRtOp",
        has_operand_segments = true,
        has_result_segments = true,
        members = [
          {name = "rt_in", ods_operand_index = 0 : i64, is_variadic = true, type = !clover.list<!clover.runtime_type>},
          {name = "val_rt_in", ods_operand_index = 1 : i64, is_variadic = true, type = !clover.list<!clover.value<!clover.runtime_type>>},
          {name = "val_custom_in", ods_operand_index = 2 : i64, is_variadic = true, type = !clover.list<!clover.value<!clover.typeref<custom_shaped>>>},
          {name = "rt_out", ods_result_index = 0 : i64, is_variadic = true, type = !clover.list<!clover.value<!clover.runtime_type>>},
          {name = "val_custom_out", ods_result_index = 1 : i64, type = !clover.value<!clover.typeref<custom_shaped>>}
        ]
      } : () -> ()
    }
    """
    shaped_derived = mlir_bridge.derive_sampler_bounds(
        shaped_ir_text, 'test.VarRtOp', max_rank=5, max_dim=8
    )
    for name in ('val_rt_in', 'val_custom_in', 'rt_out', 'val_custom_out'):
      self.assertEqual(shaped_derived[f'len({name}.shape)'], 4, name)
      self.assertEqual(shaped_derived[f'max({name}.shape)'], 8, name)

  def test_value_type_tensor_and_shaped_formatting(self):
    """Formats `!clover.value` wrapping `tensor` or `shaped` (and defaults)."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.WrappedShapedOp",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.value<!clover.typeref<tensor>>},
          {name = "s", ods_operand_index = 1 : i64, type = !clover.value<!clover.typeref<shaped>>},
          {name = "s_absent", ods_operand_index = 2 : i64, type = !clover.value<!clover.typeref<shaped>>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.value<!clover.typeref<tensor>>}
        ]
      } : () -> ()
    }
    """
    spec = mlir_bridge.sample_to_mlir_spec(
        ir_text,
        {
            'x': {'element_type': 'f32', 'shape': [2, 3]},
            's': {'shaped': {'element_type': 'i32', 'shape': [4]}},
            's_absent': None,
            'out': None,
        },
        clover_op_name='test.WrappedShapedOp',
    )
    self.assertEqual(
        spec.operand_type_strings,
        ('tensor<2x3xf32>', 'memref<4xi32>', 'memref<f32>'),
    )
    self.assertEqual(spec.result_type_strings, ('tensor<f32>',))
    self.assertEqual(
        mlir_bridge._format_value_type(
            'test.WrappedShapedOp',
            'cap_t',
            '!clover.value<!clover.typeref<Tensor>>',
            None,
        ),
        'tensor<f32>',
    )
    self.assertIsNotNone(ir.Module.parse(spec.to_mlir_func(), self.ctx))


if __name__ == '__main__':
  absltest.main()
