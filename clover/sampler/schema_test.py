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

"""Unit tests for causal decision-variable schema extraction."""

import fractions
import json
from typing import Any, cast

from absl.testing import absltest
from clover import types as clover_types
from clover import utils as clover_utils
from clover.sampler import sampler_engine
from clover.sampler import schema as schema_lib
from clover.z3_emitter import domain
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3

_RICH_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
  "clover.declare_enum"() {sym_name = "Padding", values = ["SAME", "VALID"]} : () -> ()
  "clover.declare_struct"() {sym_name = "tensor", members = [
    {name = "shape", type = !clover.optional<!clover.list<si64>>},
    {name = "element_type", type = !clover.clover_type<TYPE_META>}
  ]} : () -> ()
  "clover.declare_struct"() {sym_name = "test.RichOp", members = [
    {name = "lhs", type = !clover.typeref<tensor>},
    {name = "rhs", type = !clover.runtime_type},
    {name = "bias", type = !clover.optional<!clover.typeref<tensor>>},
    {name = "inputs", type = !clover.list<!clover.typeref<tensor>>},
    {name = "axes", type = !clover.optional<!clover.list<i32>>},
    {name = "scales", type = !clover.list<f32>},
    {name = "val", type = !clover.attribute<::mlir::TypedAttr>},
    {name = "keep_dims", type = i1},
    {name = "pad", type = !clover.typeref<Padding>},
    {name = "axis", type = i32},
    {name = "alpha", type = f32},
    {name = "tag", type = !clover.string}
  ]} : () -> ()
  func.func @verify_test.RichOp(%arg0: !clover.typeref<test.RichOp>)
      attributes {clover_base_op = "test.RichOp"} {
    %lhs = "clover.get_instance_member"(%arg0) {member_name = "lhs"}
        : (!clover.typeref<test.RichOp>) -> !clover.typeref<tensor>
    %c1 = "clover.call"(%lhs) {callee = @constant_int}
        : (!clover.typeref<tensor>) -> !clover.optional<si64>
    %c2 = "clover.call"(%lhs) {callee = @constant_ints}
        : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
    func.return
  }
}
"""


class SchemaTest(z3_emitter_test_lib.Z3EmitterTestBase):
  """Tests schema construction, gating, round-trip constraints, and axioms."""

  def _make_rich_gen(self) -> z3_emitter_lib.Z3InputGenerator:
    """Builds a `Z3InputGenerator` for `test.RichOp` with small bounds."""
    b = {'axis': 10, 'len(axes)': 2, 'len(inputs)': 2, 'len(scales)': 2}
    b |= {'len(lhs.shape)': 3, 'max(lhs.shape)': 16}
    module = ir.Module.parse(_RICH_IR, context=self.ctx)
    return z3_emitter_lib.Z3InputGenerator(module, 'test.RichOp', bounds=b)

  def test_build_schema_and_causal_ordering(self):
    """Verifies variable kinds, bounds, and causal gate ordering."""
    gen = self._make_rich_gen()
    sc = schema_lib.build_schema(gen, max_rank=2, max_seq_len=2)
    self.assertEqual(sc.op_name, 'test.RichOp')
    with self.assertRaises(TypeError):
      cast(Any, sc.by_path)['x'] = sc.variables[0]
    idx, vp = [v.path for v in sc.variables].index, sc.by_path
    self.assertLess(idx('lhs.is_ranked'), idx('len(lhs.shape)'))
    self.assertLess(idx('len(lhs.shape)'), idx('lhs.shape[0]'))
    self.assertIn('lhs.shape[2]', vp)
    self.assertNotIn('lhs.shape[3]', vp)
    self.assertEqual(vp['lhs.shape[0]'].int_bounds, (0, 16))
    self.assertEqual(
        vp['rhs.is_ranked'].kind, schema_lib.VariableKind.TENSOR_IS_RANKED
    )
    self.assertLess(idx('bias.is_some'), idx('bias.is_ranked'))
    self.assertLess(idx('len(inputs)'), idx('inputs[0].is_ranked'))
    self.assertLess(idx('axes.is_some'), idx('len(axes)'))
    self.assertLess(idx('len(axes)'), idx('axes[0]'))
    self.assertEqual(
        vp['val.type'].kind, schema_lib.VariableKind.TENSOR_ELEM_TYPE
    )
    self.assertEqual(vp['lhs.element_type'].enum_values, ('f32', 'i32'))
    self.assertEqual(vp['keep_dims'].kind, schema_lib.VariableKind.BOOL)
    self.assertEqual(vp['pad'].enum_values, ('SAME', 'VALID'))
    self.assertEqual(vp['axis'].int_bounds, (-10, 10))
    self.assertEqual(vp['alpha'].kind, schema_lib.VariableKind.FLOAT)
    self.assertEqual(vp['tag'].kind, schema_lib.VariableKind.STRING)
    self.assertIn('constant_int_0.is_some', vp)
    self.assertIn('constant_ints_0[0]', vp)

  def test_is_structural_gate_inactive(self):
    """Checks structural gating across optionals, ranks, sequences, and lists."""
    gen = self._make_rich_gen()
    sc = schema_lib.build_schema(gen, max_rank=2, max_seq_len=2)
    chk, vp = schema_lib.is_structural_gate_inactive, sc.by_path
    p = {'axes.is_some': True, 'bias.is_some': False, 'lhs.is_ranked': False}
    p |= {'constant_int_0.is_some': False, 'inputs[0].is_ranked': True}
    p |= {'len(axes)': 1, 'len(inputs)': 1, 'len(inputs[0].shape)': 1}
    self.assertTrue(chk(vp['len(lhs.shape)'], p))
    self.assertTrue(chk(vp['lhs.shape[0]'], p))
    self.assertFalse(chk(vp['lhs.element_type'], p))
    self.assertTrue(chk(vp['bias.is_ranked'], p))
    self.assertTrue(chk(vp['bias.element_type'], p))
    self.assertFalse(chk(vp['inputs[0].shape[0]'], p))
    self.assertTrue(chk(vp['inputs[0].shape[1]'], p))
    self.assertTrue(chk(vp['inputs[1].is_ranked'], p))
    self.assertTrue(chk(vp['inputs[1].element_type'], p))
    self.assertFalse(chk(vp['axes[0]'], p))
    self.assertTrue(chk(vp['axes[1]'], p))
    self.assertTrue(chk(vp['constant_int_0'], p))
    self.assertFalse(chk(vp['lhs.shape[0]'], {'lhs.is_ranked': None}))

  def test_roundtrip_assignment_and_sample_to_dict(self):
    """Tests round-trip assignment constraints and `sample_to_dict`."""
    gen = self._make_rich_gen()
    sc = schema_lib.build_schema(gen, max_rank=2, max_seq_len=2)
    t = {'alpha': 1.5, 'axes.is_some': True, 'axes[0]': 3, 'axis': 2}
    t |= {'bias.is_some': False, 'keep_dims': True, 'len(axes)': 1}
    t |= {'len(lhs.shape)': 2, 'lhs.element_type': 'f32', 'lhs.is_ranked': True}
    t |= {'lhs.shape[0]': 4, 'lhs.shape[1]': clover_utils.DYNAMIC_DIM_MARKER}
    t |= {'len(scales)': 1, 'scales[0]': 0.25}
    t |= {'pad': 'SAME', 'tag': 'op_a', 'val.type': 'i32'}
    gen.solver.add(*schema_lib.assignment_to_z3_constraints(gen, sc, t))
    self.assertEqual(gen.solver.check(), z3.sat)
    model = gen.solver.model()
    flat = schema_lib.extract_flat_assignment(gen, sc, model)
    self.assertEqual(flat['lhs.shape[0]'], 4)
    self.assertEqual(flat['lhs.shape[1]'], clover_utils.DYNAMIC_DIM)
    self.assertIsNone(flat['lhs.shape[2]'])
    self.assertIsNone(flat['bias.is_ranked'])
    self.assertEqual(flat['val.type'], 'i32')
    self.assertAlmostEqual(flat['alpha'], 1.5)
    cs = schema_lib.assignment_to_z3_constraints(gen, sc, flat)
    self.assertEqual(gen.solver.check(*cs), z3.sat)

    sample = schema_lib.sample_to_dict(gen, model)
    self.assertEqual(sample['val.type'], 'i32')
    self.assertAlmostEqual(sample['alpha'], 1.5)
    self.assertEqual(sample['scales'], [0.25])
    self.assertIn('constant_int_0', sample)
    self.assertIn('constant_ints_0', sample)

  def test_add_domain_axioms(self):
    """Tests static-shape, dim-range, tensor-size, and `Contains` axioms."""
    gen = self._make_rich_gen()
    sc = schema_lib.build_schema(gen, max_rank=2, max_seq_len=2)
    kw = dict(static_shapes_only=True, min_dim=2, max_dim=8, max_tensor_size=24)
    schema_lib.add_domain_axioms(gen, sc, **kw)
    vp = sc.by_path
    r_ex = vp['len(lhs.shape)'].z3_expr
    d0, d1 = vp['lhs.shape[0]'].z3_expr, vp['lhs.shape[1]'].z3_expr
    is_r = vp['lhs.is_ranked'].z3_expr
    self.assertEqual(gen.solver.check(is_r == z3.BoolVal(False)), z3.unsat)
    self.assertEqual(gen.solver.check(r_ex == 2, d0 == 6, d1 == 5), z3.unsat)
    self.assertEqual(gen.solver.check(r_ex == 2, d0 == 6, d1 == 4), z3.sat)
    str_dt = schema_lib.assignment_to_z3_constraints(
        gen, sc, {'lhs.element_type': 'str'}
    )
    self.assertEqual(gen.solver.check(*str_dt), z3.unsat)
    self.assertEqual(gen.solver.check(vp['axis'].z3_expr == -11), z3.unsat)
    self.assertEqual(gen.solver.check(vp['axis'].z3_expr == -10), z3.sat)

    gen_dyn = self._make_rich_gen()
    sc_dyn = schema_lib.build_schema(gen_dyn, max_rank=2, max_seq_len=2)
    schema_lib.add_domain_axioms(gen_dyn, sc_dyn, static_shapes_only=False)
    opt_sort = domain.get_or_create_sort(
        gen_dyn, '!clover.optional<!clover.list<si64>>'
    )
    shape_seq = opt_sort.val(gen_dyn.inputs[0].expr.members.lhs.members.shape)
    dyn_unit = z3.Unit(z3.IntVal(clover_utils.DYNAMIC_DIM))
    vd = sc_dyn.by_path
    c0 = (vd['lhs.is_ranked'].z3_expr, vd['len(lhs.shape)'].z3_expr == 2)
    c1 = (vd['lhs.shape[0]'].z3_expr == 4, vd['lhs.shape[1]'].z3_expr == 4)
    has_dyn = z3.Contains(shape_seq, dyn_unit)
    self.assertEqual(gen_dyn.solver.check(*c0, *c1, has_dyn), z3.unsat)

  def test_add_domain_axioms_enforces_post_construction_constant_bounds(self):
    """Verifies constant-var bounds set after construction bound both sides."""
    gen = self._make_rich_gen()
    gen.bounds['constant_int_0'] = 5
    gen.bounds['max(constant_ints_0)'] = 7
    sc = schema_lib.build_schema(gen, max_rank=2, max_seq_len=2)
    vp = sc.by_path
    self.assertEqual(vp['constant_int_0'].int_bounds, (-5, 5))
    self.assertEqual(vp['constant_ints_0[0]'].int_bounds, (-7, 7))
    schema_lib.add_domain_axioms(gen, sc)

    for path, high in (('constant_int_0', 5), ('constant_ints_0[0]', 7)):
      var = vp[path]
      with self.subTest(path=path):
        for val, want in (
            (-high - 1, z3.unsat),
            (-high, z3.sat),
            (high, z3.sat),
            (high + 1, z3.unsat),
        ):
          self.assertEqual(
              gen.solver.check(*var.guards, var.z3_expr == val), want, val
          )

  def test_signed_and_unsigned_integer_bounds_and_axioms(self):
    """Verifies magnitude bounds for signed ints and standard unsigned bounds."""
    ir_text = """
    module {
      "clover.declare_struct"() {sym_name = "test.IntOp", members = [
        {name = "s_val", type = si32},
        {name = "s_seq", type = !clover.list<si32>},
        {name = "u_val", type = ui32},
        {name = "unbounded_s", type = si8}
      ]} : () -> ()
      func.func @verify_test.IntOp(%arg0: !clover.typeref<test.IntOp>)
          attributes {clover_base_op = "test.IntOp"} {
        func.return
      }
    }
    """
    bounds = {
        's_val': 16,
        'max(s_seq)': 16,
        'len(s_seq)': 2,
        'u_val': 16,
    }
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.IntOp', bounds=bounds)
    sc = schema_lib.build_schema(gen, max_seq_len=2)
    vp = sc.by_path

    self.assertEqual(vp['s_val'].int_bounds, (-16, 16))
    self.assertEqual(vp['s_seq[0]'].int_bounds, (-16, 16))
    self.assertEqual(vp['u_val'].int_bounds, (0, 16))
    self.assertEqual(vp['unbounded_s'].int_bounds, (-128, 127))

    schema_lib.add_domain_axioms(gen, sc)

    self.assertEqual(gen.solver.check(vp['s_val'].z3_expr == -17), z3.unsat)
    self.assertEqual(gen.solver.check(vp['s_val'].z3_expr == -16), z3.sat)
    self.assertEqual(gen.solver.check(vp['s_val'].z3_expr == 16), z3.sat)
    self.assertEqual(gen.solver.check(vp['s_val'].z3_expr == 17), z3.unsat)

    # Signed sequence element cannot be -17, but can be -16
    self.assertEqual(
        gen.solver.check(*vp['s_seq[0]'].guards, vp['s_seq[0]'].z3_expr == -17),
        z3.unsat,
    )
    self.assertEqual(
        gen.solver.check(*vp['s_seq[0]'].guards, vp['s_seq[0]'].z3_expr == -16),
        z3.sat,
    )

    self.assertEqual(gen.solver.check(vp['u_val'].z3_expr == -1), z3.unsat)
    self.assertEqual(gen.solver.check(vp['u_val'].z3_expr == 0), z3.sat)
    self.assertEqual(gen.solver.check(vp['u_val'].z3_expr == 16), z3.sat)
    self.assertEqual(gen.solver.check(vp['u_val'].z3_expr == 17), z3.unsat)

    self.assertEqual(
        gen.solver.check(vp['unbounded_s'].z3_expr == -129), z3.unsat
    )
    self.assertEqual(
        gen.solver.check(vp['unbounded_s'].z3_expr == -128), z3.sat
    )
    self.assertEqual(gen.solver.check(vp['unbounded_s'].z3_expr == 127), z3.sat)
    self.assertEqual(
        gen.solver.check(vp['unbounded_s'].z3_expr == 128), z3.unsat
    )

  def test_negative_int_bound_preserves_valid_range(self):
    """Verifies a negative bound keeps (type_low, high) without low > high."""
    ir_text = """
    module {
      "clover.declare_struct"() {sym_name = "test.NegBoundOp", members = [
        {name = "s_val", type = si32}
      ]} : () -> ()
      func.func @verify_test.NegBoundOp(%arg0: !clover.typeref<test.NegBoundOp>)
          attributes {clover_base_op = "test.NegBoundOp"} {
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.NegBoundOp')
    gen.bounds['s_val'] = -5
    sc = schema_lib.build_schema(gen)
    var = sc.by_path['s_val']
    self.assertIsNotNone(var.int_bounds)
    self.assertEqual(var.int_bounds, (-(2**31), -5))
    low, high = var.int_bounds
    self.assertLessEqual(low, high)

  def test_shape_volume_axiom_skipped_when_max_dim_power_within_limit(self):
    """Verifies nonlinear product axioms are omitted when max_dim**r <= limit."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {sym_name = "test.VolOp", members = [
        {name = "x", type = !clover.typeref<tensor>}
      ]} : () -> ()
      func.func @verify_test.VolOp(%arg0: !clover.typeref<test.VolOp>)
          attributes {clover_base_op = "test.VolOp"} {
        func.return
      }
    }
    """
    bounds = {'len(x.shape)': 4, 'max(x.shape)': 16}
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.VolOp', bounds=bounds)
    sc = schema_lib.build_schema(gen, max_rank=4)
    schema_lib.add_domain_axioms(
        gen,
        sc,
        static_shapes_only=True,
        min_dim=1,
        max_dim=16,
        max_tensor_size=4096,
    )
    vp = sc.by_path
    assertions_text = [str(a) for a in gen.solver.assertions()]
    prod_4096_assertions = [
        s for s in assertions_text if '4096' in s and '*' in s
    ]
    self.assertLen(prod_4096_assertions, 1)

    r_var = vp['len(x.shape)'].z3_expr
    d0, d1, d2, d3 = (vp[f'x.shape[{i}]'].z3_expr for i in range(4))

    self.assertEqual(
        gen.solver.check(r_var == 3, d0 == 16, d1 == 16, d2 == 16), z3.sat
    )
    self.assertEqual(
        gen.solver.check(r_var == 4, d0 == 16, d1 == 16, d2 == 16, d3 == 16),
        z3.unsat,
    )
    self.assertEqual(
        gen.solver.check(r_var == 4, d0 == 2, d1 == 2, d2 == 2, d3 == 2),
        z3.sat,
    )

  def test_variadic_tensor_shape_bounds_fallback(self):
    """Verifies variadic tensor elements inherit parent shape bounds."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {sym_name = "test.VariadicOp", members = [
        {name = "values", type = !clover.list<!clover.typeref<tensor>>}
      ]} : () -> ()
      func.func @verify_test.VariadicOp(%arg0: !clover.typeref<test.VariadicOp>)
          attributes {clover_base_op = "test.VariadicOp"} {
        func.return
      }
    }
    """
    bounds = {
        'len(values)': 2,
        'len(values.shape)': 2,
        'max(values.shape)': 8,
    }
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.VariadicOp', bounds=bounds
    )
    sc = schema_lib.build_schema(gen, max_rank=5, max_seq_len=2)
    vp = sc.by_path

    self.assertEqual(vp['len(values[0].shape)'].int_bounds, (0, 2))
    self.assertEqual(vp['len(values[1].shape)'].int_bounds, (0, 2))
    self.assertEqual(vp['values[0].shape[0]'].int_bounds, (0, 8))
    self.assertEqual(vp['values[1].shape[0]'].int_bounds, (0, 8))

  def test_type_meta_axiom_restricts_to_declared_dtypes(self):
    """Tests TypeMeta axioms constrain to declared dtypes, excluding String."""
    gen = self._make_rich_gen()
    f16_tm = schema_lib._type_str_to_z3(gen, 'f16')
    f32_tm = schema_lib._type_str_to_z3(gen, 'f32')
    i8_tm = schema_lib._type_str_to_z3(gen, 'i8')

    # (a) TENSOR_ELEM_TYPE with declared enum_values=('f32', 'i8').
    elem_expr = z3.Const('elem_dtype', gen.type_meta_sort)
    elem_var = schema_lib.Variable(
        path='elem_dtype',
        kind=schema_lib.VariableKind.TENSOR_ELEM_TYPE,
        z3_expr=elem_expr,
        enum_values=('f32', 'i8'),
    )
    sc = schema_lib.OpSchema(
        op_name='test.RichOp',
        by_path={'elem_dtype': elem_var},
    )
    schema_lib.add_domain_axioms(gen, sc)

    self.assertEqual(gen.solver.check(elem_expr == f32_tm), z3.sat)
    self.assertEqual(gen.solver.check(elem_expr == i8_tm), z3.sat)
    self.assertEqual(gen.solver.check(elem_expr == f16_tm), z3.unsat)
    self.assertEqual(
        gen.solver.check(elem_expr == gen.type_meta_sort.Any), z3.unsat
    )
    self.assertEqual(
        gen.solver.check(elem_expr == gen.type_meta_sort.NoneType), z3.unsat
    )
    self.assertEqual(
        gen.solver.check(elem_expr == gen.type_meta_sort.String), z3.unsat
    )

    # (b) TENSOR_ELEM_TYPE with enum_values=('f32', 'i8', 'str') filters 'str'.
    gen_seq = self._make_rich_gen()
    seq_expr = z3.Const('seq_elem_dtype', gen_seq.type_meta_sort)
    seq_var = schema_lib.Variable(
        path='dtypes[0]',
        kind=schema_lib.VariableKind.TENSOR_ELEM_TYPE,
        z3_expr=seq_expr,
        enum_values=('f32', 'i8', 'str'),
    )
    sc_seq = schema_lib.OpSchema(
        op_name='test.RichOp',
        by_path={'dtypes[0]': seq_var},
    )
    schema_lib.add_domain_axioms(gen_seq, sc_seq)

    self.assertEqual(gen_seq.solver.check(seq_expr == f32_tm), z3.sat)
    self.assertEqual(gen_seq.solver.check(seq_expr == i8_tm), z3.sat)
    self.assertEqual(gen_seq.solver.check(seq_expr == f16_tm), z3.unsat)
    self.assertEqual(
        gen_seq.solver.check(seq_expr == gen_seq.type_meta_sort.Any), z3.unsat
    )
    self.assertEqual(
        gen_seq.solver.check(seq_expr == gen_seq.type_meta_sort.NoneType),
        z3.unsat,
    )
    self.assertEqual(
        gen_seq.solver.check(seq_expr == gen_seq.type_meta_sort.String),
        z3.unsat,
    )

    # (c) Empty or String-only enum_values raises ValueError.
    for empty_vals in (None, (), ('str',)):
      gen_empty = self._make_rich_gen()
      fb_expr = z3.Const('fb_dtype', gen_empty.type_meta_sort)
      fb_var = schema_lib.Variable(
          path='fb_dtype',
          kind=schema_lib.VariableKind.TENSOR_ELEM_TYPE,
          z3_expr=fb_expr,
          enum_values=empty_vals,
      )
      sc_empty = schema_lib.OpSchema(
          op_name='test.RichOp',
          by_path={'fb_dtype': fb_var},
      )
      with self.assertRaisesRegex(ValueError, 'No concrete element types'):
        schema_lib.add_domain_axioms(gen_empty, sc_empty)

  def test_build_schema_constrained_string(self):
    """Checks enum_values population on Variable for constrained string."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
      "clover.declare_struct"() {sym_name = "test.StrOp", members = [
        {allowed_values = ["FAST", "ACCURATE"], name = "mode", type = !clover.string},
        {allowed_values = ["A", "B"], name = "opt_mode", type = !clover.optional<!clover.string>},
        {name = "plain", type = !clover.string}
      ]} : () -> ()
      func.func @verify_test.StrOp(%arg0: !clover.typeref<test.StrOp>)
          attributes {clover_base_op = "test.StrOp"} {
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.StrOp')
    sc = schema_lib.build_schema(gen)
    vp = sc.by_path

    self.assertEqual(vp['mode'].kind, schema_lib.VariableKind.STRING)
    self.assertEqual(vp['mode'].enum_values, ('FAST', 'ACCURATE'))

    self.assertEqual(vp['opt_mode'].kind, schema_lib.VariableKind.STRING)
    self.assertEqual(vp['opt_mode'].enum_values, ('A', 'B'))

    self.assertEqual(vp['plain'].kind, schema_lib.VariableKind.STRING)
    self.assertIsNone(vp['plain'].enum_values)

  def test_composite_list_elements_and_nested_optionals(self):
    """Tests composite `ListType` recursion and nested `OptionalType` paths."""
    opt_si64 = '!clover.optional<si64>'
    opt_opt_si64 = f'!clover.optional<{opt_si64}>'
    tm_list = '!clover.list<!clover.clover_type<TYPE_META>>'
    ir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "f32"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "i32"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{sym_name = "test.CompositeOp", members = [
        {{name = "axes", type = !clover.list<si64>}},
        {{name = "opt_list", type = !clover.list<{opt_si64}>}},
        {{name = "dtypes", type = {tm_list}}},
        {{name = "nested_opt", type = {opt_opt_si64}}}
      ]}} : () -> ()
      "clover.declare_struct"() {{sym_name = "test.MatrixOp", members = [
        {{name = "matrix", type = !clover.list<!clover.list<i32>>}}
      ]}} : () -> ()
      func.func @verify_test.CompositeOp(
          %arg0: !clover.typeref<test.CompositeOp>
      ) attributes {{clover_base_op = "test.CompositeOp"}} {{
        func.return
      }}
      func.func @verify_test.MatrixOp(
          %arg0: !clover.typeref<test.MatrixOp>
      ) attributes {{clover_base_op = "test.MatrixOp"}} {{
        func.return
      }}
    }}
    """
    bounds = {
        'len(axes)': 2,
        'len(dtypes)': 2,
        'len(opt_list)': 2,
        'max(axes)': 12,
    }
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.CompositeOp', bounds=bounds
    )
    sc = schema_lib.build_schema(gen, max_seq_len=2)
    vp = sc.by_path

    mat_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.MatrixOp', bounds={'len(matrix)': 2}
    )
    mat_sc = schema_lib.build_schema(mat_gen, max_seq_len=2)
    mvp = mat_sc.by_path

    # Composite ListType elements recurse cleanly with no SEQUENCE_ELEM.
    self.assertEqual(vp['axes[0]'].kind, schema_lib.VariableKind.INTEGER)
    self.assertEqual(vp['axes[0]'].int_bounds, (-12, 12))
    self.assertEqual(
        vp['opt_list[0].is_some'].kind, schema_lib.VariableKind.OPTIONAL_IS_SOME
    )
    self.assertEqual(vp['opt_list[0]'].kind, schema_lib.VariableKind.INTEGER)
    self.assertEqual(vp['opt_list[0]'].int_bounds, (-(1 << 63), (1 << 63) - 1))
    self.assertEqual(
        mvp['len(matrix[0])'].kind, schema_lib.VariableKind.SEQUENCE_LEN
    )
    self.assertEqual(mvp['matrix[0][1]'].kind, schema_lib.VariableKind.INTEGER)
    self.assertEqual(
        mvp['matrix[0][1]'].int_bounds, (-(1 << 31), (1 << 31) - 1)
    )
    self.assertEqual(
        vp['dtypes[0]'].kind, schema_lib.VariableKind.TENSOR_ELEM_TYPE
    )
    self.assertEqual(vp['dtypes[0]'].enum_values, ('f32', 'i32'))

    # Nested OptionalType produces distinct gate and leaf paths.
    self.assertIn('nested_opt.is_some', vp)
    self.assertIn('nested_opt.val.is_some', vp)
    self.assertIn('nested_opt.val', vp)
    self.assertEqual(
        vp['nested_opt.val'].int_bounds, (-(1 << 63), (1 << 63) - 1)
    )

    chk = schema_lib.is_structural_gate_inactive
    self.assertTrue(
        chk(vp['nested_opt.val.is_some'], {'nested_opt.is_some': False})
    )
    self.assertTrue(chk(vp['nested_opt.val'], {'nested_opt.is_some': False}))
    self.assertTrue(
        chk(
            vp['nested_opt.val'],
            {'nested_opt.is_some': True, 'nested_opt.val.is_some': False},
        )
    )
    self.assertFalse(
        chk(
            vp['nested_opt.val'],
            {'nested_opt.is_some': True, 'nested_opt.val.is_some': True},
        )
    )
    self.assertTrue(
        chk(mvp['matrix[0][0]'], {'len(matrix)': 1, 'len(matrix[0])': 0})
    )
    self.assertFalse(
        chk(mvp['matrix[0][0]'], {'len(matrix)': 1, 'len(matrix[0])': 1})
    )

    # Evaluate nested `list<list<i32>>` against a concrete Z3 matrix model.
    row0 = z3.Concat(z3.Unit(z3.IntVal(3)), z3.Unit(z3.IntVal(-4)))
    mat_solver = z3.Solver()
    mat_solver.add(mat_gen.inputs[0].expr.members.matrix == z3.Unit(row0))
    self.assertEqual(self._check(mat_solver, expected=z3.sat), z3.sat)
    mat_flat = schema_lib.extract_flat_assignment(
        mat_gen, mat_sc, mat_solver.model()
    )
    self.assertEqual(mat_flat['len(matrix)'], 1)
    self.assertEqual(mat_flat['len(matrix[0])'], 2)
    self.assertEqual(mat_flat['matrix[0][0]'], 3)
    self.assertEqual(mat_flat['matrix[0][1]'], -4)
    self.assertIsNone(mat_flat['len(matrix[1])'])
    self.assertIsNone(mat_flat['matrix[1][0]'])

    schema_lib.add_domain_axioms(gen, sc)
    assign = {
        'len(axes)': 2,
        'axes[0]': 5,
        'axes[1]': -5,
        'len(dtypes)': 1,
        'dtypes[0]': 'f32',
        'len(opt_list)': 2,
        'opt_list[0].is_some': True,
        'opt_list[0]': 7,
        'opt_list[1].is_some': False,
        'nested_opt.is_some': True,
        'nested_opt.val.is_some': True,
        'nested_opt.val': 15,
    }
    clauses = schema_lib.assignment_to_z3_constraints(gen, sc, assign)
    gen.solver.push()
    try:
      gen.solver.add(*clauses)
      self.assertEqual(self._check(gen.solver, expected=z3.sat), z3.sat)
      flat = schema_lib.extract_flat_assignment(gen, sc, gen.solver.model())
    finally:
      gen.solver.pop()
    self.assertEqual(flat['axes[1]'], -5)
    self.assertEqual(flat['opt_list[0]'], 7)
    self.assertIsNone(flat['opt_list[1]'])
    self.assertEqual(flat['nested_opt.val'], 15)

  def test_constant_operand_sources_domain_axioms(self):
    """Verifies domain axioms enforce ranked, static int for constant sources."""
    gen = self._make_rich_gen()
    sc = schema_lib.build_schema(gen, max_rank=2, max_seq_len=2)
    schema_lib.add_domain_axioms(gen, sc, static_shapes_only=False)

    vp = sc.by_path
    const_is_some = vp['constant_int_0.is_some'].z3_expr
    lhs_is_ranked = vp['lhs.is_ranked'].z3_expr
    lhs_d0 = vp['lhs.shape[0]'].z3_expr
    rank_expr = vp['len(lhs.shape)'].z3_expr
    dyn_val = z3.IntVal(clover_utils.DYNAMIC_DIM)

    # When constant_int_0.is_some is True, lhs cannot be unranked.
    self.assertEqual(
        gen.solver.check(const_is_some, z3.Not(lhs_is_ranked)),
        z3.unsat,
    )

    # When constant_int_0.is_some is True, active dimensions cannot be dynamic.
    self.assertEqual(
        gen.solver.check(const_is_some, rank_expr >= 1, lhs_d0 == dyn_val),
        z3.unsat,
    )

    # When constant_int_0.is_some is True, element type must be an integer.
    f32_dt = schema_lib.assignment_to_z3_constraints(
        gen, sc, {'lhs.element_type': 'f32'}
    )
    self.assertEqual(
        gen.solver.check(const_is_some, *f32_dt),
        z3.unsat,
    )
    i32_dt = schema_lib.assignment_to_z3_constraints(
        gen, sc, {'lhs.element_type': 'i32'}
    )
    self.assertEqual(
        gen.solver.check(const_is_some, *i32_dt),
        z3.sat,
    )

    # Constant operands materialized via `arith.constant` must use signless
    # integer element types in `{i2, i4, i8, i16, i32, i64}` whose signed range
    # holds the sampled constant values (even when `restrict_elem_types` is
    # off).
    unrestricted_gen = self._make_rich_gen()
    unrestricted_sc = schema_lib.build_schema(
        unrestricted_gen, max_rank=2, max_seq_len=2
    )
    schema_lib.add_domain_axioms(
        unrestricted_gen,
        unrestricted_sc,
        restrict_elem_types_to_declared=False,
        static_shapes_only=False,
    )
    uvp = unrestricted_sc.by_path
    u_is_some = uvp['constant_int_0.is_some'].z3_expr
    u_elem = uvp['lhs.element_type'].z3_expr
    u_cval = uvp['constant_int_0'].z3_expr
    for bad_dt in ('si32', 'ui8', 'i1', 'i83'):
      bad_tm = schema_lib._type_str_to_z3(unrestricted_gen, bad_dt)
      self.assertEqual(
          unrestricted_gen.solver.check(u_is_some, u_elem == bad_tm),
          z3.unsat,
          bad_dt,
      )
    i2_tm = schema_lib._type_str_to_z3(unrestricted_gen, 'i2')
    self.assertEqual(
        unrestricted_gen.solver.check(u_is_some, u_elem == i2_tm, u_cval == 1),
        z3.sat,
    )
    self.assertEqual(
        unrestricted_gen.solver.check(u_is_some, u_elem == i2_tm, u_cval == -2),
        z3.sat,
    )
    self.assertEqual(
        unrestricted_gen.solver.check(u_is_some, u_elem == i2_tm, u_cval == 2),
        z3.unsat,
    )
    self.assertEqual(
        unrestricted_gen.solver.check(u_is_some, u_elem == i2_tm, u_cval == -3),
        z3.unsat,
    )
    i8_tm = schema_lib._type_str_to_z3(unrestricted_gen, 'i8')
    self.assertEqual(
        unrestricted_gen.solver.check(
            u_is_some, u_elem == i8_tm, u_cval == 200
        ),
        z3.unsat,
    )
    self.assertEqual(
        unrestricted_gen.solver.check(
            u_is_some, u_elem == i8_tm, u_cval == 100
        ),
        z3.sat,
    )

    # Constant integer values and sequence elements are bounded to 32-bit int.
    c_int_var = vp['constant_int_0']
    self.assertEqual(
        gen.solver.check(*c_int_var.guards, c_int_var.z3_expr == 2**31),
        z3.unsat,
    )
    self.assertEqual(
        gen.solver.check(*c_int_var.guards, c_int_var.z3_expr == 2**31 - 1),
        z3.sat,
    )
    c_ints_elem = vp['constant_ints_0[0]']
    self.assertEqual(
        gen.solver.check(
            *c_ints_elem.guards, c_ints_elem.z3_expr == -(2**31) - 1
        ),
        z3.unsat,
    )
    self.assertEqual(
        gen.solver.check(*c_ints_elem.guards, c_ints_elem.z3_expr == -(2**31)),
        z3.sat,
    )

  def test_constant_operand_sources_optional_helper_and_none_member(self):
    """Covers optional, helper-forwarded, and `member_name=None` sources."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {sym_name = "test.ExtConstOp", members = [
        {name = "axis", type = !clover.typeref<tensor>},
        {name = "opt_pad", type = !clover.optional<!clover.typeref<tensor>>},
        {name = "variadic", type = !clover.list<!clover.typeref<tensor>>}
      ]} : () -> ()
      func.func @helper(%t: !clover.typeref<tensor>) -> !clover.optional<si64> {
        %c = "clover.call"(%t) {callee = @constant_int}
            : (!clover.typeref<tensor>) -> !clover.optional<si64>
        func.return %c : !clover.optional<si64>
      }
      func.func @verify_test.ExtConstOp(%arg0: !clover.typeref<test.ExtConstOp>)
          attributes {clover_base_op = "test.ExtConstOp"} {
        %axis = "clover.get_instance_member"(%arg0) {member_name = "axis"}
            : (!clover.typeref<test.ExtConstOp>) -> !clover.typeref<tensor>
        %c_axis = "clover.call"(%axis) {callee = @helper}
            : (!clover.typeref<tensor>) -> !clover.optional<si64>
        %opt = "clover.get_instance_member"(%arg0) {member_name = "opt_pad"}
            : (!clover.typeref<test.ExtConstOp>)
            -> !clover.optional<!clover.typeref<tensor>>
        %opt_val = "clover.get_instance_member"(%opt) {member_name = "value"}
            : (!clover.optional<!clover.typeref<tensor>>)
            -> !clover.typeref<tensor>
        %c_opt = "clover.call"(%opt_val) {callee = @constant_ints}
            : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        %vars = "clover.get_instance_member"(%arg0) {member_name = "variadic"}
            : (!clover.typeref<test.ExtConstOp>)
            -> !clover.list<!clover.typeref<tensor>>
        %idx0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %elem = "clover.get_element"(%vars, %idx0)
            : (!clover.list<!clover.typeref<tensor>>, si64)
            -> !clover.typeref<tensor>
        %c_none = "clover.call"(%elem) {callee = @constant_int}
            : (!clover.typeref<tensor>) -> !clover.optional<si64>
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    bounds = {
        'len(axis.shape)': 2,
        'max(axis.shape)': 4,
        'len(opt_pad.shape)': 2,
        'max(opt_pad.shape)': 4,
        'len(variadic)': 1,
    }
    gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.ExtConstOp', bounds=bounds
    )
    # Register a standalone non-member constant operand (`member_name=None`).
    standalone = gen.get_or_create_constant_int(z3.Int('standalone_expr'))
    self.assertEqual(
        dict(gen.constant_operand_sources),
        {
            'constant_int_0': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INT, member_name='axis'
            ),
            'constant_ints_0': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INTS, member_name='opt_pad'
            ),
            'constant_int_1': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INT, member_name=None
            ),
            str(standalone): z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INT, member_name=None
            ),
        },
    )

    sc = schema_lib.build_schema(gen, max_rank=2, max_seq_len=4)
    schema_lib.add_domain_axioms(gen, sc, static_shapes_only=False)
    vp = sc.by_path
    dyn_val = z3.IntVal(clover_utils.DYNAMIC_DIM)

    # Helper-forwarded `self.axis`: active constant enforces ranked/static/int.
    ax_c = vp['constant_int_0.is_some'].z3_expr
    self.assertEqual(
        gen.solver.check(ax_c, z3.Not(vp['axis.is_ranked'].z3_expr)), z3.unsat
    )
    self.assertEqual(
        gen.solver.check(
            ax_c,
            vp['len(axis.shape)'].z3_expr == 1,
            vp['axis.shape[0]'].z3_expr == dyn_val,
        ),
        z3.unsat,
    )
    self.assertEqual(
        gen.solver.check(
            ax_c,
            *schema_lib.assignment_to_z3_constraints(
                gen, sc, {'axis.element_type': 'f32'}
            ),
        ),
        z3.unsat,
    )

    # Optional constant tensor operand `opt_pad`: active constant enforces
    # presence, rankedness, static shape, integer type, and element count.
    opt_c = vp['constant_ints_0.is_some'].z3_expr
    self.assertEqual(
        gen.solver.check(opt_c, z3.Not(vp['opt_pad.is_some'].z3_expr)),
        z3.unsat,
    )
    self.assertEqual(
        gen.solver.check(opt_c, z3.Not(vp['opt_pad.is_ranked'].z3_expr)),
        z3.unsat,
    )
    self.assertEqual(
        gen.solver.check(
            opt_c,
            vp['len(opt_pad.shape)'].z3_expr == 1,
            vp['opt_pad.shape[0]'].z3_expr == 3,
            vp['len(constant_ints_0)'].z3_expr == 2,
        ),
        z3.unsat,
    )
    self.assertEqual(
        gen.solver.check(
            opt_c,
            *schema_lib.assignment_to_z3_constraints(
                gen,
                sc,
                {
                    'opt_pad.element_type': 'i32',
                    'len(opt_pad.shape)': 1,
                    'opt_pad.shape[0]': 3,
                    'len(constant_ints_0)': 3,
                },
            ),
        ),
        z3.sat,
    )

    # Non-member sources (`member_name=None`) stay safely unconstrained.
    self.assertEqual(
        gen.solver.check(
            vp['constant_int_1.is_some'].z3_expr,
            vp['constant_int_2.is_some'].z3_expr,
        ),
        z3.sat,
    )

  def test_exact_rational_float_roundtrip_and_model_blocking(self):
    """Tests exact `1/3` `RealSort` round-trip, JSON, and model blocking."""
    ir_text = """
    module {
      "clover.declare_struct"() {sym_name = "test.RationalOp", members = [
        {name = "alpha", type = f32},
        {name = "flag", type = i1}
      ]} : () -> ()
      func.func @verify_test.RationalOp(%arg0: !clover.typeref<test.RationalOp>)
          attributes {clover_base_op = "test.RationalOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %c1 = "clover.literal"() {value = 1.0 : f32} : () -> f32
        %c3 = "clover.literal"() {value = 3.0 : f32} : () -> f32
        %a = "clover.get_instance_member"(%arg0) {member_name = "alpha"}
            : (!clover.typeref<test.RationalOp>) -> f32
        %prod = "clover.binop"(%c3, %a) {kind = 2 : i32} : (f32, f32) -> f32
        %eq = "clover.compare"(%prod, %c1) {pred = 0 : i32} : (f32, f32) -> i1
        "clover.assert_"(%eq, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.RationalOp')
    sc = schema_lib.build_schema(gen)
    self.assertEqual(gen.solver.check(), z3.sat)
    flat = schema_lib.extract_flat_assignment(gen, sc, gen.solver.model())
    self.assertEqual(flat['alpha'], fractions.Fraction(1, 3))
    self.assertIsInstance(json.loads(json.dumps(flat))['alpha'], float)

    # Exact rational constraint must be satisfiable under `3.0 * alpha == 1.0`.
    roundtrip = schema_lib.assignment_to_z3_constraints(gen, sc, flat)
    self.assertEqual(gen.solver.check(*roundtrip), z3.sat)

    # Invalid float values (NaN, Inf, bool) raise ValueError.
    alpha_var = sc.by_path['alpha']
    for invalid_val in (float('nan'), float('inf'), float('-inf'), True):
      with self.assertRaises(ValueError):
        schema_lib.variable_value_to_z3(gen, alpha_var, invalid_val)

    # SamplingEngine.record_model blocks exact `1/3` so only 2 models exist.
    eng_gen = z3_emitter_lib.Z3InputGenerator(module, 'test.RationalOp')
    eng = sampler_engine.SamplingEngine(eng_gen, allow_pruning=True)
    seen_flags: set[bool] = set()
    for _ in range(2):
      self.assertEqual(eng.gen.solver.check(), z3.sat)
      res = eng.record_model(eng.gen.solver.model(), num_repairs=0)
      self.assertIsNotNone(res)
      seen_flags.add(bool(res.flat_assignment['flag']))
    self.assertEqual(seen_flags, {False, True})
    self.assertEqual(eng.gen.solver.check(), z3.unsat)

  def test_recursive_struct_and_runtime_type_unwrapping(self):
    """Tests recursive `StructType` termination and `RuntimeType` tag axioms."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {sym_name = "Node", members = [
        {name = "head", type = si64}
      ]} : () -> ()
      "clover.declare_struct"() {sym_name = "test.RuntimeNodeOp", members = [
        {name = "x", type = !clover.runtime_type},
        {name = "node", type = !clover.typeref<Node>}
      ]} : () -> ()
      func.func @verify_test.RuntimeNodeOp(
          %arg0: !clover.typeref<test.RuntimeNodeOp>
      ) attributes {clover_base_op = "test.RuntimeNodeOp"} {
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.RuntimeNodeOp')
    # Inject a direct self-reference cycle on `Node` to verify termination.
    node_struct = gen.name_to_clover_type['Node']
    assert isinstance(node_struct, domain.types_mod.StructType)
    node_sort = gen.clover_to_z3_sort[node_struct]
    node_struct.members['next'] = domain.types_mod.TypeRef('Node')
    domain.register_sort(
        gen,
        node_struct,
        node_sort,
        {
            'head': node_sort.member_head,
            'next': z3.Function('member_next', node_sort, node_sort),
        },
    )

    sc = schema_lib.build_schema(gen, max_rank=2)
    self.assertIn('node.head', sc.by_path)
    self.assertNotIn('node.next.head', sc.by_path)
    self.assertNotEmpty(sc.runtime_tag_axioms)

    schema_lib.add_domain_axioms(gen, sc)
    x_expr = gen.inputs[0].expr.members.x
    tensor_sort = gen.clover_to_z3_sort[gen.name_to_clover_type['tensor']]
    self.assertEqual(
        gen.solver.check(z3.Not(tensor_sort.is_fn(x_expr))), z3.unsat
    )
    self.assertEqual(gen.solver.check(), z3.sat)
    sample = schema_lib.sample_to_dict(gen, gen.solver.model())
    self.assertIsInstance(sample['x'], dict)
    self.assertIn('tensor', sample['x'])
    self.assertEqual(sample['x']['tensor']['element_type'], 'f32')

  def test_runtime_type_empty_single_and_multiple_value_structs(self):
    """Tests `RuntimeType` with 0, 1, and 2 registered value structs."""
    empty_ir = """
    module {
      "clover.declare_struct"() {sym_name = "test.EmptyRuntimeOp", members = [
        {name = "x", type = !clover.runtime_type}
      ]} : () -> ()
      func.func @verify_test.EmptyRuntimeOp(
          %arg0: !clover.typeref<test.EmptyRuntimeOp>
      ) attributes {clover_base_op = "test.EmptyRuntimeOp"} {
        func.return
      }
    }
    """
    empty_gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(empty_ir, context=self.ctx), 'test.EmptyRuntimeOp'
    )
    with self.assertRaisesRegex(
        ValueError, 'no runtime value structs are registered'
    ):
      schema_lib.build_schema(empty_gen)

    single_ir = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {sym_name = "test.SingleRuntimeOp", members = [
        {name = "x", type = !clover.runtime_type}
      ]} : () -> ()
      func.func @verify_test.SingleRuntimeOp(
          %arg0: !clover.typeref<test.SingleRuntimeOp>
      ) attributes {clover_base_op = "test.SingleRuntimeOp"} {
        func.return
      }
    }
    """
    single_gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(single_ir, context=self.ctx), 'test.SingleRuntimeOp'
    )
    single_sc = schema_lib.build_schema(single_gen, max_rank=1)
    self.assertNotIn('x.is_tensor', single_sc.by_path)
    self.assertIn('x.element_type', single_sc.by_path)
    self.assertEqual(single_sc.by_path['x.element_type'].gate_conditions, ())

    multi_ir = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "Buffer", members = [
        {name = "size", type = si64}
      ]} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {sym_name = "test.MultiRuntimeOp", members = [
        {name = "x", type = !clover.runtime_type}
      ]} : () -> ()
      func.func @verify_test.MultiRuntimeOp(
          %arg0: !clover.typeref<test.MultiRuntimeOp>
      ) attributes {clover_base_op = "test.MultiRuntimeOp"} {
        func.return
      }
    }
    """
    multi_gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(multi_ir, context=self.ctx), 'test.MultiRuntimeOp'
    )
    multi_sc = schema_lib.build_schema(multi_gen, max_rank=1)
    self.assertIn('x.is_Buffer', multi_sc.by_path)
    self.assertIn('x.is_tensor', multi_sc.by_path)
    self.assertEqual(
        multi_sc.by_path['x.Buffer.size'].gate_conditions,
        (('x.is_Buffer', True),),
    )
    self.assertEqual(
        multi_sc.by_path['x.tensor.element_type'].gate_conditions,
        (('x.is_tensor', True),),
    )
    schema_lib.add_domain_axioms(multi_gen, multi_sc)
    self.assertEqual(
        multi_gen.solver.check(multi_sc.by_path['x.is_Buffer'].z3_expr), z3.sat
    )
    self.assertEqual(
        multi_gen.solver.check(multi_sc.by_path['x.is_tensor'].z3_expr), z3.sat
    )

  def test_sample_to_dict_non_struct_arg0_and_nested_attributes(self):
    """Tests `sample_to_dict` on scalar `arg0` and nested `AttributeType`s."""
    attr_t = '!clover.attribute<::mlir::TypedAttr>'
    ir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "f32"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "i32"}} : () -> ()
      "clover.declare_struct"() {{sym_name = "SubAttr", members = [
        {{name = "inner", type = {attr_t}}}
      ]}} : () -> ()
      "clover.declare_struct"() {{sym_name = "test.NestedAttrOp", members = [
        {{name = "sub", type = !clover.typeref<SubAttr>}},
        {{name = "attrs", type = !clover.list<{attr_t}>}},
        {{name = "opt_attr", type = !clover.optional<{attr_t}>}}
      ]}} : () -> ()
      func.func @verify_test.NestedAttrOp(
          %arg0: !clover.typeref<test.NestedAttrOp>
      ) attributes {{clover_base_op = "test.NestedAttrOp"}} {{
        func.return
      }}
      func.func @verify_test.ScalarAttrOp(%arg0: {attr_t})
          attributes {{clover_base_op = "test.ScalarAttrOp"}} {{
        func.return
      }}
    }}
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    nested_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.NestedAttrOp', bounds={'len(attrs)': 2}
    )
    nested_sc = schema_lib.build_schema(nested_gen, max_seq_len=2)
    schema_lib.add_domain_axioms(nested_gen, nested_sc)
    clauses = schema_lib.assignment_to_z3_constraints(
        nested_gen,
        nested_sc,
        {
            'sub.inner.type': 'f32',
            'len(attrs)': 2,
            'attrs[0].type': 'i32',
            'attrs[1].type': 'f32',
            'opt_attr.is_some': True,
            'opt_attr.type': 'i32',
        },
    )
    self.assertEqual(nested_gen.solver.check(*clauses), z3.sat)
    sample = schema_lib.sample_to_dict(nested_gen, nested_gen.solver.model())
    self.assertEqual(sample['sub.inner.type'], 'f32')
    self.assertEqual(sample['attrs[0].type'], 'i32')
    self.assertEqual(sample['attrs[1].type'], 'f32')
    self.assertEqual(sample['opt_attr.type'], 'i32')

    scalar_gen = z3_emitter_lib.Z3InputGenerator(module, 'test.ScalarAttrOp')
    scalar_sc = schema_lib.build_schema(scalar_gen)
    schema_lib.add_domain_axioms(scalar_gen, scalar_sc)
    c_scalar = schema_lib.variable_value_to_z3(
        scalar_gen, scalar_sc.by_path['arg0.type'], 'f32'
    )
    self.assertEqual(scalar_gen.solver.check(c_scalar), z3.sat)
    scalar_sample = schema_lib.sample_to_dict(
        scalar_gen, scalar_gen.solver.model()
    )
    self.assertIn('arg0', scalar_sample)
    self.assertEqual(scalar_sample['arg0.type'], 'f32')

  def test_type_meta_axiom_unrestricted_allows_undeclared_dtypes(self):
    """Tests `restrict_elem_types_to_declared=False` for negative sampling."""
    gen = self._make_rich_gen()
    f16_tm = schema_lib._type_str_to_z3(gen, 'f16')
    f32_tm = schema_lib._type_str_to_z3(gen, 'f32')
    elem_expr = z3.Const('elem_dtype', gen.type_meta_sort)
    elem_var = schema_lib.Variable(
        path='elem_dtype',
        kind=schema_lib.VariableKind.TENSOR_ELEM_TYPE,
        z3_expr=elem_expr,
        enum_values=('f32', 'i8'),
    )
    sc = schema_lib.OpSchema(
        op_name='test.RichOp',
        by_path={'elem_dtype': elem_var},
    )
    schema_lib.add_domain_axioms(gen, sc, restrict_elem_types_to_declared=False)

    self.assertEqual(gen.solver.check(elem_expr == f32_tm), z3.sat)
    # Undeclared dtypes stay reachable so dtype asserts can be violated.
    self.assertEqual(gen.solver.check(elem_expr == f16_tm), z3.sat)
    for excluded in (
        gen.type_meta_sort.Any,
        gen.type_meta_sort.Float(z3_types.float_format_map['ANY']),
        gen.type_meta_sort.Integer(0, z3_types.signedness_map['Signless']),
        gen.type_meta_sort.Integer(7, z3_types.signedness_map['Signed']),
        gen.type_meta_sort.Integer(32, z3_types.signedness_map['AnySign']),
        gen.type_meta_sort.List(f32_tm),
        gen.type_meta_sort.Nominal(0),
        gen.type_meta_sort.NoneType,
        gen.type_meta_sort.Quantized(f32_tm, f16_tm),
        gen.type_meta_sort.String,
    ):
      self.assertEqual(gen.solver.check(elem_expr == excluded), z3.unsat)
    self.assertEqual(
        gen.solver.check(
            elem_expr == gen.type_meta_sort.Quantized(
                gen.type_meta_sort.Any, gen.type_meta_sort.Any
            )
        ),
        z3.sat,
    )

  def test_type_meta_axiom_unrestricted_excludes_unrenderable_complex(self):
    """Complex dtypes must have an inner type `mlir_bridge` renders faithfully."""
    gen = self._make_rich_gen()
    tm = gen.type_meta_sort
    elem_expr = z3.Const('elem_dtype', tm)
    elem_var = schema_lib.Variable(
        path='elem_dtype',
        kind=schema_lib.VariableKind.TENSOR_ELEM_TYPE,
        z3_expr=elem_expr,
        enum_values=('f32',),
    )
    sc = schema_lib.OpSchema(
        op_name='test.RichOp',
        by_path={'elem_dtype': elem_var},
    )
    schema_lib.add_domain_axioms(gen, sc, restrict_elem_types_to_declared=False)

    f32 = schema_lib._type_str_to_z3(gen, 'f32')
    for ok in (
        tm.Complex(f32),
        tm.Complex(schema_lib._type_str_to_z3(gen, 'f64')),
        tm.Complex(schema_lib._type_str_to_z3(gen, 'i16')),
    ):
      self.assertEqual(gen.solver.check(elem_expr == ok), z3.sat, ok)
    for lossy in (
        tm.Complex(tm.Complex(f32)),
        tm.Complex(tm.Any),
        tm.Complex(tm.NoneType),
        tm.Complex(tm.Float(z3_types.float_format_map['F8_E4M3FN'])),
    ):
      self.assertEqual(gen.solver.check(elem_expr == lossy), z3.unsat, lossy)

  def test_wildcard_element_types_excluded_and_ui_star_bounds(self):
    """Excludes wildcard builtin types and clamps `ui*` lower bound to `0`."""
    decl_b = '"clover.declare_builtin_type"()'
    ir_text = f"""
    module {{
      {decl_b} {{sym_name = "bool"}} : () -> ()
      {decl_b} {{sym_name = "ComplexF32"}} : () -> ()
      {decl_b} {{sym_name = "f*"}} : () -> ()
      {decl_b} {{sym_name = "f32"}} : () -> ()
      {decl_b} {{sym_name = "i*"}} : () -> ()
      {decl_b} {{sym_name = "i8"}} : () -> ()
      {decl_b} {{sym_name = "quantized"}} : () -> ()
      {decl_b} {{sym_name = "quantized<i8, f32>"}} : () -> ()
      {decl_b} {{sym_name = "si*"}} : () -> ()
      {decl_b} {{sym_name = "str"}} : () -> ()
      {decl_b} {{sym_name = "type_meta"}} : () -> ()
      {decl_b} {{sym_name = "ui*"}} : () -> ()
      "clover.declare_struct"() {{sym_name = "tensor", members = [
        {{name = "shape", type = !clover.optional<!clover.list<si64>>}},
        {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
      ]}} : () -> ()
      "clover.declare_struct"() {{sym_name = "test.WildcardOp", members = [
        {{name = "x", type = !clover.typeref<tensor>}},
        {{name = "u_any", type = si64}}
      ]}} : () -> ()
      func.func @verify_test.WildcardOp(%arg0: !clover.typeref<test.WildcardOp>)
          attributes {{clover_base_op = "test.WildcardOp"}} {{
        func.return
      }}
    }}
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.WildcardOp')
    op_struct = gen.name_to_clover_type['test.WildcardOp']
    assert isinstance(op_struct, domain.types_mod.StructType)
    op_struct.members['u_any'] = domain.types_mod.IntegerType(
        None, signed=False
    )
    self.assertEqual(
        gen.solver.check(gen.inputs[0].expr.members.u_any == -1), z3.sat
    )
    sc = schema_lib.build_schema(gen, max_rank=2)
    vp = sc.by_path

    self.assertEqual(
        vp['x.element_type'].enum_values,
        ('bool', 'complex<f32>', 'f32', 'i8', 'quantized<i8, f32>'),
    )
    u_var = vp['u_any']
    self.assertIsNotNone(u_var.int_bounds)
    self.assertEqual(u_var.int_bounds[0], 0)
    schema_lib.add_domain_axioms(gen, sc)
    self.assertEqual(gen.solver.check(u_var.z3_expr == -1), z3.unsat)
    self.assertEqual(gen.solver.check(u_var.z3_expr == 0), z3.sat)

    # Empty concrete `TypeMeta` domain raises ValueError in `add_domain_axioms`.
    empty_elem_var = schema_lib.Variable(
        path='x.element_type',
        kind=schema_lib.VariableKind.TENSOR_ELEM_TYPE,
        z3_expr=vp['x.element_type'].z3_expr,
        enum_values=(),
    )
    empty_sc = schema_lib.OpSchema(
        'test.WildcardOp', {'x.element_type': empty_elem_var}
    )
    with self.assertRaises(ValueError):
      schema_lib.add_domain_axioms(gen, empty_sc)

  def test_allowed_elem_types_override_supports_all_mlir_dtypes(self):
    """Verifies `allowed_elem_types` overrides declared dtypes in Z3."""
    all_mlir_types: tuple[schema_lib.ElementType, ...] = (
        clover_types.BoolType(),
        clover_types.FloatType(clover_types.FloatFormat.BF16),
        clover_types.FloatType(clover_types.FloatFormat.F16),
        clover_types.FloatType(clover_types.FloatFormat.F32),
        clover_types.IntegerType(8),
        clover_types.IntegerType(8, signed=False),
        clover_types.IntegerType(16),
        clover_types.IntegerType(16, signed=False),
        clover_types.IntegerType(32),
        clover_types.IntegerType(32, signed=False),
        clover_types.IntegerType(64),
        clover_types.IntegerType(64, signed=False),
    )
    gen = self._make_rich_gen()
    sc = schema_lib.build_schema(
        gen, allowed_elem_types=all_mlir_types, max_rank=2, max_seq_len=2
    )
    expected = tuple(sorted(t.mnemonic() for t in all_mlir_types))
    self.assertEqual(sc.by_path['lhs.element_type'].enum_values, expected)
    self.assertEqual(sc.by_path['rhs.element_type'].enum_values, expected)
    self.assertEqual(sc.by_path['val.type'].enum_values, expected)
    schema_lib.add_domain_axioms(gen, sc)

    elem_var = sc.by_path['lhs.element_type']
    for elem_type in all_mlir_types:
      dtype = elem_type.mnemonic()
      with self.subTest(dtype=dtype):
        clause = schema_lib.variable_value_to_z3(gen, elem_var, dtype)
        self.assertEqual(gen.solver.check(clause), z3.sat)
        flat = schema_lib.extract_flat_assignment(gen, sc, gen.solver.model())
        self.assertEqual(flat['lhs.element_type'], dtype)

    # `i1` also resolves to `bool` when `BoolType()` is allowed.
    i1_clause = schema_lib.variable_value_to_z3(gen, elem_var, 'i1')
    self.assertEqual(gen.solver.check(i1_clause), z3.sat)
    self.assertEqual(
        schema_lib.extract_flat_assignment(gen, sc, gen.solver.model())[
            'lhs.element_type'
        ],
        'bool',
    )

    disallowed = schema_lib.variable_value_to_z3(gen, elem_var, 'f64')
    self.assertEqual(gen.solver.check(disallowed), z3.unsat)

    for empty in ((), []):
      with self.assertRaisesRegex(ValueError, 'allowed_elem_types'):
        schema_lib.build_schema(self._make_rich_gen(), allowed_elem_types=empty)

    # Signless `IntegerType(1)` (`i1`) canonicalizes to `'bool'` and dedups with
    # `BoolType()`, while signed `si1` stays distinct.
    i1_sc = schema_lib.build_schema(
        self._make_rich_gen(),
        allowed_elem_types=(
            clover_types.BoolType(),
            clover_types.IntegerType(1),
            clover_types.IntegerType(1, signed=True),
            clover_types.ComplexType(clover_types.FloatType()),
            clover_types.QuantizedType(
                clover_types.IntegerType(8), clover_types.FloatType()
            ),
        ),
        max_rank=2,
        max_seq_len=2,
    )
    self.assertEqual(
        i1_sc.by_path['lhs.element_type'].enum_values,
        ('bool', 'complex<f32>', 'quantized<i8, f32>', 'si1'),
    )

    invalid_elem_types: tuple[Any, ...] = (
        clover_types.ComplexType(),
        clover_types.ComplexType(cast(Any, clover_types.BoolType())),
        clover_types.ComplexType(
            cast(Any, clover_types.ComplexType(clover_types.FloatType()))
        ),
        clover_types.FloatType(None),
        clover_types.IntegerType(),
        clover_types.IntegerType(0),
        clover_types.QuantizedType(),
        clover_types.QuantizedType(
            cast(Any, clover_types.FloatType()),
            cast(Any, clover_types.BoolType()),
        ),
        clover_types.QuantizedType(
            clover_types.IntegerType(), clover_types.FloatType()
        ),
        clover_types.StringType(),
        'f32',
    )
    for bad in invalid_elem_types:
      with self.subTest(bad=bad):
        with self.assertRaisesRegex(ValueError, 'concrete Clover element'):
          schema_lib.build_schema(
              self._make_rich_gen(), allowed_elem_types=(bad,)
          )

  def test_fallback_dtypes_and_canonicalize_element_type_str(self):
    """Empty-type fallback uses canonical `'bool'`, and alias strings normalize."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {sym_name = "tensor", members = [
        {name = "shape", type = !clover.optional<!clover.list<si64>>},
        {name = "element_type", type = !clover.clover_type<TYPE_META>}
      ]} : () -> ()
      "clover.declare_struct"() {sym_name = "test.NoTypesOp", members = [
        {name = "x", type = !clover.typeref<tensor>}
      ]} : () -> ()
      func.func @verify_test.NoTypesOp(%arg0: !clover.typeref<test.NoTypesOp>)
          attributes {clover_base_op = "test.NoTypesOp"} {
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.NoTypesOp')
    sc = schema_lib.build_schema(gen, max_rank=2)
    self.assertEqual(
        sc.by_path['x.element_type'].enum_values, ('bool', 'f32', 'i32', 'i64')
    )
    self.assertEqual(schema_lib.canonicalize_element_type_str('i1'), 'bool')
    self.assertEqual(schema_lib.canonicalize_element_type_str('bool'), 'bool')
    self.assertEqual(schema_lib.canonicalize_element_type_str('si1'), 'si1')
    self.assertEqual(schema_lib.canonicalize_element_type_str('float'), 'f32')
    self.assertEqual(schema_lib.canonicalize_element_type_str('int'), 'i64')
    self.assertEqual(
        schema_lib.canonicalize_element_type_str('complex<i1>'),
        'complex<i1>',
    )
    self.assertEqual(
        schema_lib.canonicalize_element_type_str('quantized<i8, f32>'),
        'quantized<i8, f32>',
    )
    self.assertEqual(
        schema_lib.canonicalize_element_type_str('!quant.uniform<u8:f32, 0.1>'),
        'quantized<ui8, f32>',
    )
    self.assertEqual(
        schema_lib.canonicalize_element_type_str('!quant.uniform<u8:f32>'),
        'quantized<ui8, f32>',
    )
    self.assertEqual(
        schema_lib.canonicalize_element_type_str(
            '!quant.uniform<i8:f32, 0.1:0>'
        ),
        'quantized<si8, f32>',
    )
    self.assertEqual(
        schema_lib.canonicalize_element_type_str('!quant.uniform<malformed>'),
        'quantized',
    )
    self.assertEqual(
        schema_lib.resolve_element_type_str(
            '!quant.uniform<i8:f32, 0.1>', ('quantized<si8, f32>',)
        ),
        'quantized<si8, f32>',
    )
    self.assertEqual(
        schema_lib.resolve_element_type_str(
            '!quant.uniform<i8:f32, 0.1>', ('quantized<i8, f32>',)
        ),
        'quantized<i8, f32>',
    )
    self.assertEqual(
        schema_lib.resolve_element_type_str(
            'quantized<i8, f32>', ('quantized<si8, f32>',)
        ),
        'quantized<i8, f32>',
    )

  def test_value_type_emits_type_meta_variables(self):
    """`ValueType` members emit `TENSOR_ELEM_TYPE` vars for `.type`."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.ValueSchemaOp",
        members = [
          {name = "cond", type = !clover.value<i1>},
          {name = "msg", type = !clover.value<!clover.string>},
          {name = "any_val", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify_test.ValueSchemaOp(
          %arg0: !clover.typeref<test.ValueSchemaOp>
      ) attributes {clover_base_op = "test.ValueSchemaOp"} {
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(mod, 'test.ValueSchemaOp')
    sc = schema_lib.build_schema(gen)
    self.assertIn('cond.type', sc.by_path)
    self.assertEqual(
        sc.by_path['cond.type'].kind, schema_lib.VariableKind.TENSOR_ELEM_TYPE
    )
    self.assertEqual(sc.by_path['cond.type'].enum_values, ('bool',))
    self.assertEqual(sc.by_path['msg.type'].enum_values, ('str',))
    self.assertTrue(sc.by_path['msg.type'].allow_string)
    self.assertIn('any_val.type', sc.by_path)
    self.assertEqual(
        sc.by_path['any_val.type'].kind,
        schema_lib.VariableKind.TENSOR_ELEM_TYPE,
    )
    self.assertNotIn('cond', sc.by_path)
    self.assertNotIn('msg', sc.by_path)

    # Positive sampling (`restrict_elem_types_to_declared=True`).
    schema_lib.add_domain_axioms(gen, sc)
    self.assertEqual(gen.solver.check(), z3.sat)
    flat = schema_lib.extract_flat_assignment(gen, sc, gen.solver.model())
    self.assertEqual(flat['msg.type'], 'str')
    self.assertEqual(flat['cond.type'], 'bool')
    sample = schema_lib.sample_to_dict(gen, gen.solver.model())
    self.assertEqual(sample['cond'], {'type': 'bool'})
    self.assertEqual(sample['msg'], {'type': 'str'})

    # Negative sampling (`restrict_elem_types_to_declared=False`).
    neg_gen = z3_emitter_lib.Z3InputGenerator(mod, 'test.ValueSchemaOp')
    neg_sc = schema_lib.build_schema(neg_gen)
    schema_lib.add_domain_axioms(
        neg_gen, neg_sc, restrict_elem_types_to_declared=False
    )
    self.assertEqual(neg_gen.solver.check(), z3.sat)

  def test_value_type_containers_and_skips(self):
    """Covers optional/list ValueType and skipped nominal inner types."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
      "clover.declare_enum"() {sym_name = "MyMode", values = ["A", "B"]} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OtherOp",
        members = []
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.RichValOp",
        members = [
          {name = "opt_b", type = !clover.optional<!clover.value<i1>>},
          {name = "list_i32", type = !clover.list<!clover.value<i32>>},
          {name = "q_val", type = !clover.value<!clover.imported_mlir_type>},
          {name = "cplx_val", type = !clover.value<complex<f32>>},
          {name = "enum_inner", type = !clover.value<!clover.typeref<MyMode>>},
          {name = "struct_inner", type = !clover.value<!clover.typeref<test.OtherOp>>}
        ]
      } : () -> ()
      func.func @verify_test.RichValOp(
          %arg0: !clover.typeref<test.RichValOp>
      ) attributes {clover_base_op = "test.RichValOp"} {
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.RichValOp', bounds={'len(list_i32)': 2}
    )
    sc = schema_lib.build_schema(
        gen, allowed_elem_types=(clover_types.BoolType(),)
    )
    self.assertIn('opt_b.is_some', sc.by_path)
    self.assertIn('opt_b.type', sc.by_path)
    self.assertIn('len(list_i32)', sc.by_path)
    self.assertIn('list_i32[0].type', sc.by_path)
    # QuantizedType has no match in `allowed_elem_types=(BoolType(),)` so it
    # must fall back to its concretized mnemonic instead of `self._dtypes`.
    self.assertEqual(
        sc.by_path['q_val.type'].enum_values, ('quantized<si8, f32>',)
    )
    self.assertEqual(sc.by_path['cplx_val.type'].enum_values, ('complex<f32>',))
    # EnumType and StructType inside ValueType are skipped.
    self.assertNotIn('enum_inner.type', sc.by_path)
    self.assertNotIn('struct_inner.type', sc.by_path)

    schema_lib.add_domain_axioms(gen, sc)
    self.assertEqual(gen.solver.check(), z3.sat)
    sample = schema_lib.sample_to_dict(gen, gen.solver.model())
    self.assertEqual(sample['cplx_val'], {'type': 'complex<f32>'})
    self.assertIn('quantized', sample['q_val']['type'])

  def test_value_type_wildcard_fallback(self):
    """Wildcard int/float/complex fall back cleanly under declared dtypes."""
    wild_mod = ir.Module.parse(
        """
        module {
          "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
          "clover.declare_struct"() {
            sym_name = "test.WildValOp",
            members = [
              {name = "i_any", type = !clover.value<i32>},
              {name = "si_any", type = !clover.value<si32>},
              {name = "ui_any", type = !clover.value<ui32>},
              {name = "f_any", type = !clover.value<f32>},
              {name = "c_any", type = !clover.value<complex<f32>>}
            ]
          } : () -> ()
          func.func @verify_test.WildValOp(
              %arg0: !clover.typeref<test.WildValOp>
          ) attributes {clover_base_op = "test.WildValOp"} {
            func.return
          }
        }
        """,
        context=self.ctx,
    )
    wild_gen = z3_emitter_lib.Z3InputGenerator(wild_mod, 'test.WildValOp')
    wild_struct = clover_types.StructType(
        'test.WildValOp',
        members={
            'i_any': clover_types.ValueType(
                clover_types.IntegerType(width=None, signed=None)
            ),
            'si_any': clover_types.ValueType(
                clover_types.IntegerType(width=None, signed=True)
            ),
            'ui_any': clover_types.ValueType(
                clover_types.IntegerType(width=None, signed=False)
            ),
            'f_any': clover_types.ValueType(clover_types.FloatType(fmt=None)),
            'c_any': clover_types.ValueType(
                clover_types.ComplexType(element_type=None)
            ),
        },
    )
    wild_gen.name_to_clover_type['test.WildValOp'] = wild_struct
    wild_gen.inputs[0] = wild_gen.inputs[0].__class__(
        wild_gen.inputs[0].expr, wild_struct
    )
    wild_sc = schema_lib.build_schema(
        wild_gen, allowed_elem_types=(clover_types.BoolType(),)
    )
    self.assertEqual(wild_sc.by_path['i_any.type'].enum_values, ('si64',))
    self.assertEqual(wild_sc.by_path['si_any.type'].enum_values, ('si64',))
    self.assertEqual(wild_sc.by_path['ui_any.type'].enum_values, ('ui64',))
    self.assertEqual(wild_sc.by_path['f_any.type'].enum_values, ('f32',))
    self.assertEqual(
        wild_sc.by_path['c_any.type'].enum_values, ('complex<f32>',)
    )
    wild_gen.solver.reset()
    for m_name, m_type in wild_struct.members.items():
      wild_gen.solver.add(
          *domain.domain_constraints(
              wild_gen, getattr(wild_gen.inputs[0].expr.members, m_name), m_type
          )
      )
    schema_lib.add_domain_axioms(wild_gen, wild_sc)
    self.assertEqual(wild_gen.solver.check(), z3.sat)

  def test_complex_i1_and_quantized_negative_sampling(self):
    """Enforces compound i1 and expressed-float bounds in negative sampling."""
    self.assertEqual(
        schema_lib.canonicalize_element_type_str('complex<i1>'),
        'complex<i1>',
    )
    self.assertEqual(
        schema_lib.canonicalize_element_type_str('quantized<i1, f32>'),
        'quantized<i1, f32>',
    )
    gen = self._make_rich_gen()
    tm = gen.type_meta_sort
    complex_i1 = z3_types.type_meta_str_to_z3(tm, 'complex<i1>')
    self.assertEqual(gen.solver.check(tm.is_Complex(complex_i1)), z3.sat)
    self.assertEqual(
        gen.solver.check(complex_i1 == tm.Complex(tm.Bool)), z3.unsat
    )
    v_q = z3.Const('v_q', tm)
    v_qp = z3.Const('v_qp', tm)
    v_c = z3.Const('v_c', tm)
    op_sc = schema_lib.OpSchema(
        op_name='test.RichOp',
        by_path={
            'q.type': schema_lib.Variable(
                path='q.type',
                kind=schema_lib.VariableKind.TENSOR_ELEM_TYPE,
                z3_expr=v_q,
                enum_values=('quantized',),
            ),
            'qp.type': schema_lib.Variable(
                path='qp.type',
                kind=schema_lib.VariableKind.TENSOR_ELEM_TYPE,
                z3_expr=v_qp,
                enum_values=('quantized<i8, f32>',),
                allow_parameterized_quantized=True,
            ),
            'c.type': schema_lib.Variable(
                path='c.type',
                kind=schema_lib.VariableKind.TENSOR_ELEM_TYPE,
                z3_expr=v_c,
                enum_values=('complex<i1>',),
            ),
        },
    )
    schema_lib.add_domain_axioms(
        gen, op_sc, restrict_elem_types_to_declared=False
    )
    self.assertEqual(gen.solver.check(), z3.sat)
    f32_tm = z3_types.type_meta_str_to_z3(tm, 'f32')
    q_i8_f32 = z3_types.type_meta_str_to_z3(tm, 'quantized<i8, f32>')
    q_i8_f4 = z3_types.type_meta_str_to_z3(tm, 'quantized<i8, f4E2M1FN>')
    self.assertEqual(
        gen.solver.check(v_q == tm.Quantized(tm.Any, f32_tm)), z3.unsat
    )
    self.assertEqual(gen.solver.check(v_q == q_i8_f32), z3.unsat)
    self.assertEqual(
        gen.solver.check(v_q == tm.Quantized(tm.Any, tm.Any)), z3.sat
    )
    self.assertEqual(
        gen.solver.check(v_qp == tm.Quantized(tm.Any, f32_tm)), z3.unsat
    )
    self.assertEqual(gen.solver.check(v_qp == q_i8_f32), z3.sat)
    # f4E2M1FN min scale (0.5) exceeds bridge _DEFAULT_QUANT_SCALE (0.1).
    self.assertEqual(gen.solver.check(v_qp == q_i8_f4), z3.unsat)
    self.assertEqual(gen.solver.check(v_c == complex_i1), z3.sat)

  def test_parameterized_quantized_wildcard_storage_clamping(self):
    """Clamps wildcard quant storage to 8 bits and rejects 64-bit storage."""
    q_mod = ir.Module.parse(
        """
        module {
          "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
          "clover.declare_struct"() {
            sym_name = "test.QuantParamOp",
            members = [
              {name = "q_conc", type = !clover.value<!clover.imported_mlir_type>},
              {name = "q_si_wild", type = !clover.value<!clover.imported_mlir_type>},
              {name = "q_ui_wild", type = !clover.value<!clover.imported_mlir_type>},
              {name = "q_i_wild", type = !clover.value<!clover.imported_mlir_type>},
              {name = "q_unparam", type = !clover.value<!clover.imported_mlir_type>}
            ]
          } : () -> ()
          func.func @verify_test.QuantParamOp(
              %arg0: !clover.typeref<test.QuantParamOp>
          ) attributes {clover_base_op = "test.QuantParamOp"} {
            func.return
          }
        }
        """,
        context=self.ctx,
    )
    q_gen = z3_emitter_lib.Z3InputGenerator(q_mod, 'test.QuantParamOp')
    q_struct = clover_types.StructType(
        'test.QuantParamOp',
        members={
            'q_conc': clover_types.ValueType(
                clover_types.QuantizedType(
                    storage_type=clover_types.IntegerType(width=8, signed=True),
                    expressed_type=clover_types.FloatType(),
                )
            ),
            'q_si_wild': clover_types.ValueType(
                clover_types.QuantizedType(
                    storage_type=clover_types.IntegerType(
                        width=None, signed=True
                    ),
                    expressed_type=clover_types.FloatType(),
                )
            ),
            'q_ui_wild': clover_types.ValueType(
                clover_types.QuantizedType(
                    storage_type=clover_types.IntegerType(
                        width=None, signed=False
                    ),
                    expressed_type=clover_types.FloatType(),
                )
            ),
            'q_i_wild': clover_types.ValueType(
                clover_types.QuantizedType(
                    storage_type=clover_types.IntegerType(
                        width=None, signed=None
                    ),
                    expressed_type=clover_types.FloatType(),
                )
            ),
            'q_unparam': clover_types.ValueType(clover_types.QuantizedType()),
        },
    )
    q_gen.name_to_clover_type['test.QuantParamOp'] = q_struct
    q_gen.inputs[0] = q_gen.inputs[0].__class__(q_gen.inputs[0].expr, q_struct)
    q_sc = schema_lib.build_schema(
        q_gen, allowed_elem_types=(clover_types.BoolType(),)
    )
    self.assertEqual(
        q_sc.by_path['q_si_wild.type'].enum_values, ('quantized<si8, f32>',)
    )
    self.assertEqual(
        q_sc.by_path['q_ui_wild.type'].enum_values, ('quantized<ui8, f32>',)
    )
    self.assertEqual(
        q_sc.by_path['q_i_wild.type'].enum_values, ('quantized<i8, f32>',)
    )
    for var_name in (
        'q_conc.type',
        'q_si_wild.type',
        'q_ui_wild.type',
        'q_i_wild.type',
        'q_unparam.type',
    ):
      self.assertTrue(q_sc.by_path[var_name].allow_parameterized_quantized)

    # Positive sampling must be SAT and emit MLIR-valid quantized types.
    q_gen.solver.reset()
    for m_name, m_type in q_struct.members.items():
      q_gen.solver.add(
          *domain.domain_constraints(
              q_gen, getattr(q_gen.inputs[0].expr.members, m_name), m_type
          )
      )
    q_gen.solver.push()
    schema_lib.add_domain_axioms(q_gen, q_sc)
    self.assertEqual(q_gen.solver.check(), z3.sat)
    pos_sample = schema_lib.sample_to_dict(q_gen, q_gen.solver.model())
    quant_ctx = ir.Context()
    quant_ctx.load_all_available_dialects()
    for m_name in q_struct.members:
      q_parsed = clover_types.QuantizedType.parse(pos_sample[m_name]['type'])
      self.assertIsNotNone(q_parsed.storage_type)
      self.assertIsNotNone(q_parsed.expressed_type)
      prefix = 'u' if q_parsed.storage_type.is_unsigned else 'i'
      mlir_q = (
          f'!quant.uniform<{prefix}{q_parsed.storage_type.width}:'
          f'{q_parsed.expressed_type.mnemonic()}, 0.1>'
      )
      self.assertIsNotNone(ir.Type.parse(mlir_q, context=quant_ctx))
    q_gen.solver.pop()

    # Negative sampling must keep every enum_values entry SAT while rejecting
    # >32-bit storage for each wildcard signedness.
    schema_lib.add_domain_axioms(
        q_gen, q_sc, restrict_elem_types_to_declared=False
    )
    self.assertEqual(q_gen.solver.check(), z3.sat)
    for var_name in (
        'q_conc.type',
        'q_si_wild.type',
        'q_ui_wild.type',
        'q_i_wild.type',
        'q_unparam.type',
    ):
      var = q_sc.by_path[var_name]
      for ev in var.enum_values or ():
        ev_tm = z3_types.type_meta_str_to_z3(q_gen.type_meta_sort, str(ev))
        self.assertEqual(q_gen.solver.check(var.z3_expr == ev_tm), z3.sat)
    for var_name, bad_q in (
        ('q_si_wild.type', 'quantized<si64, f32>'),
        ('q_ui_wild.type', 'quantized<ui64, f32>'),
        ('q_i_wild.type', 'quantized<i64, f32>'),
    ):
      bad_tm = z3_types.type_meta_str_to_z3(q_gen.type_meta_sort, bad_q)
      self.assertEqual(
          q_gen.solver.check(q_sc.by_path[var_name].z3_expr == bad_tm),
          z3.unsat,
          bad_q,
      )

  def test_wildcard_quantized_filters_overwide_allowed_elem_types(self):
    """Excludes >32-bit quantized dtypes when matching wildcard storage."""
    f32 = clover_types.FloatType(clover_types.fp.FloatFormat.F32)
    q_si64 = clover_types.QuantizedType(
        storage_type=clover_types.IntegerType(width=64, signed=True),
        expressed_type=f32,
    )
    q_si32 = clover_types.QuantizedType(
        storage_type=clover_types.IntegerType(width=32, signed=True),
        expressed_type=f32,
    )
    q_si16 = clover_types.QuantizedType(
        storage_type=clover_types.IntegerType(width=16, signed=True),
        expressed_type=f32,
    )
    q_mod = ir.Module.parse(
        """
        module {
          "clover.declare_struct"() {
            sym_name = "test.QuantWideOp",
            members = [
              {name = "q_none_st", type = !clover.value<!clover.imported_mlir_type>},
              {name = "q_si_wild", type = !clover.value<!clover.imported_mlir_type>},
              {name = "q_unparam", type = !clover.value<!clover.imported_mlir_type>}
            ]
          } : () -> ()
          func.func @verify_test.QuantWideOp(
              %arg0: !clover.typeref<test.QuantWideOp>
          ) attributes {clover_base_op = "test.QuantWideOp"} {
            func.return
          }
        }
        """,
        context=self.ctx,
    )
    q_gen = z3_emitter_lib.Z3InputGenerator(q_mod, 'test.QuantWideOp')
    q_struct = clover_types.StructType(
        'test.QuantWideOp',
        members={
            'q_none_st': clover_types.ValueType(
                clover_types.QuantizedType(
                    storage_type=None,
                    expressed_type=clover_types.FloatType(),
                )
            ),
            'q_si_wild': clover_types.ValueType(
                clover_types.QuantizedType(
                    storage_type=clover_types.IntegerType(
                        width=None, signed=True
                    ),
                    expressed_type=clover_types.FloatType(),
                )
            ),
            'q_unparam': clover_types.ValueType(clover_types.QuantizedType()),
        },
    )
    q_gen.name_to_clover_type['test.QuantWideOp'] = q_struct
    q_gen.inputs[0] = q_gen.inputs[0].__class__(q_gen.inputs[0].expr, q_struct)

    only_wide = schema_lib.build_schema(q_gen, allowed_elem_types=(q_si64,))
    for path in ('q_none_st.type', 'q_si_wild.type', 'q_unparam.type'):
      self.assertEqual(
          only_wide.by_path[path].enum_values, ('quantized<si8, f32>',)
      )
    q_gen.solver.reset()
    for m_name, m_type in q_struct.members.items():
      q_gen.solver.add(
          *domain.domain_constraints(
              q_gen, getattr(q_gen.inputs[0].expr.members, m_name), m_type
          )
      )
    schema_lib.add_domain_axioms(q_gen, only_wide)
    self.assertEqual(q_gen.solver.check(), z3.sat)

    mixed = schema_lib.build_schema(
        q_gen, allowed_elem_types=(q_si64, q_si32, q_si16)
    )
    for path in ('q_none_st.type', 'q_si_wild.type', 'q_unparam.type'):
      self.assertCountEqual(
          mixed.by_path[path].enum_values or (),
          ('quantized<si16, f32>', 'quantized<si32, f32>'),
      )

  def test_negative_sampling_edge_types_and_runtime_str(self):
    """Covers i128, complex<f4>, signless quant, and RuntimeType str gating."""
    neg_mod = ir.Module.parse(
        """
        module {
          "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
          "clover.declare_struct"() {
            sym_name = "test.NegEdgeOp",
            members = [
              {name = "big_i", type = !clover.value<i128>},
              {name = "f4_c", type = !clover.value<complex<f4E2M1FN>>},
              {name = "q_signless", type = !clover.value<!clover.imported_mlir_type>},
              {name = "rt_str", type = !clover.value<!clover.runtime_type>}
            ]
          } : () -> ()
          func.func @verify_test.NegEdgeOp(
              %arg0: !clover.typeref<test.NegEdgeOp>
          ) attributes {clover_base_op = "test.NegEdgeOp"} {
            func.return
          }
        }
        """,
        context=self.ctx,
    )
    neg_gen = z3_emitter_lib.Z3InputGenerator(neg_mod, 'test.NegEdgeOp')
    neg_struct = clover_types.StructType(
        'test.NegEdgeOp',
        members={
            'big_i': clover_types.ValueType(clover_types.IntegerType(128)),
            'f4_c': clover_types.ValueType(
                clover_types.ComplexType(
                    clover_types.FloatType(
                        clover_types.fp.FloatFormat.F4_E2M1FN
                    )
                )
            ),
            'q_signless': clover_types.ValueType(
                clover_types.QuantizedType(
                    storage_type=clover_types.IntegerType(8, signed=None),
                    expressed_type=None,
                )
            ),
            'rt_str': clover_types.ValueType(clover_types.RuntimeType()),
        },
    )
    neg_gen.name_to_clover_type['test.NegEdgeOp'] = neg_struct
    neg_gen.inputs[0] = neg_gen.inputs[0].__class__(
        neg_gen.inputs[0].expr, neg_struct
    )
    neg_sc = schema_lib.build_schema(
        neg_gen,
        allowed_elem_types=(
            clover_types.QuantizedType(
                clover_types.IntegerType(8, signed=True),
                clover_types.FloatType(),
            ),
            clover_types.FloatType(),
        ),
    )
    self.assertEqual(
        neg_sc.by_path['q_signless.type'].enum_values,
        ('quantized<i8, f32>',),
    )
    self.assertTrue(neg_sc.by_path['rt_str.type'].allow_string)
    self.assertIn('str', neg_sc.by_path['rt_str.type'].enum_values or ())
    neg_gen.solver.reset()
    for m_name, m_type in neg_struct.members.items():
      neg_gen.solver.add(
          *domain.domain_constraints(
              neg_gen, getattr(neg_gen.inputs[0].expr.members, m_name), m_type
          )
      )
    schema_lib.add_domain_axioms(
        neg_gen, neg_sc, restrict_elem_types_to_declared=False
    )
    self.assertEqual(neg_gen.solver.check(), z3.sat)
    self.assertEqual(
        neg_gen.solver.check(
            neg_sc.by_path['rt_str.type'].z3_expr
            == neg_gen.type_meta_sort.String
        ),
        z3.sat,
    )

    # Without declaring `str`, RuntimeType must disallow tm.String.
    no_str_mod = ir.Module.parse(
        """
        module {
          "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
          "clover.declare_struct"() {
            sym_name = "test.NoStrRtOp",
            members = [
              {name = "rt_val", type = !clover.value<!clover.runtime_type>}
            ]
          } : () -> ()
          func.func @verify_test.NoStrRtOp(
              %arg0: !clover.typeref<test.NoStrRtOp>
          ) attributes {clover_base_op = "test.NoStrRtOp"} {
            func.return
          }
        }
        """,
        context=self.ctx,
    )
    no_str_gen = z3_emitter_lib.Z3InputGenerator(no_str_mod, 'test.NoStrRtOp')
    no_str_sc = schema_lib.build_schema(
        no_str_gen, allowed_elem_types=(clover_types.BoolType(),)
    )
    self.assertFalse(no_str_sc.by_path['rt_val.type'].allow_string)
    self.assertNotIn('str', no_str_sc.by_path['rt_val.type'].enum_values or ())
    schema_lib.add_domain_axioms(
        no_str_gen, no_str_sc, restrict_elem_types_to_declared=False
    )
    self.assertEqual(
        no_str_gen.solver.check(
            no_str_sc.by_path['rt_val.type'].z3_expr
            == no_str_gen.type_meta_sort.String
        ),
        z3.unsat,
    )

  def test_value_type_tensor_reuses_shaped_schema(self):
    """`ValueType(tensor|shaped|runtime_type)` reuses shaped/runtime schemas."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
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
        sym_name = "test.WrappedTensorOp",
        members = [
          {name = "x", type = !clover.value<!clover.typeref<tensor>>},
          {name = "s", type = !clover.value<!clover.typeref<shaped>>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify_test.WrappedTensorOp(
          %arg0: !clover.typeref<test.WrappedTensorOp>
      ) attributes {clover_base_op = "test.WrappedTensorOp"} {
        func.return
      }
    }
    """
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.WrappedTensorOp'
    )
    sc = schema_lib.build_schema(gen, max_rank=2, allow_runtime_scalars=True)
    self.assertIn('x.is_ranked', sc.by_path)
    self.assertIn('len(x.shape)', sc.by_path)
    self.assertIn('x.element_type', sc.by_path)
    self.assertIn('s.is_ranked', sc.by_path)
    self.assertIn('s.element_type', sc.by_path)
    self.assertIn('rt.is_tensor', sc.by_path)
    self.assertIn('rt.is_scalar', sc.by_path)
    self.assertIn('rt.type', sc.by_path)
    schema_lib.add_domain_axioms(gen, sc)
    self.assertEqual(gen.solver.check(), z3.sat)
    model = gen.solver.model()
    flat = schema_lib.extract_flat_assignment(gen, sc, model)
    self.assertIn('x.element_type', flat)
    self.assertIn('s.element_type', flat)
    sample = schema_lib.sample_to_dict(gen, model)
    self.assertIn('tensor', sample['x'])
    self.assertIn('s.is_tensor', flat)
    expected_s_key = 'tensor' if flat['s.is_tensor'] else 'shaped'
    self.assertIn(expected_s_key, sample['s'])

  def test_value_type_runtime_samples_and_decodes_scalar_with_tensor(self):
    """Samples and decodes untagged scalar `value<runtime_type>` as dict."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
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
        sym_name = "test.ScalarRtOp",
        members = [
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify_test.ScalarRtOp(
          %arg0: !clover.typeref<test.ScalarRtOp>
      ) attributes {clover_base_op = "test.ScalarRtOp"} {
        %rt = "clover.get_instance_member"(%arg0) {member_name = "rt"}
            : (!clover.typeref<test.ScalarRtOp>) -> !clover.value<!clover.runtime_type>
        %ty = "clover.get_instance_member"(%rt) {member_name = "type"}
            : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
        %bool_tm = "clover.get_global_symbol"() {name = @bool}
            : () -> !clover.clover_type<TYPE_META>
        %eq = "clover.compare"(%ty, %bool_tm) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "must be bool"} : () -> !clover.string
        "clover.assert_"(%eq, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.ScalarRtOp'
    )
    sc = schema_lib.build_schema(
        gen,
        allowed_elem_types=(clover_types.BoolType(), clover_types.FloatType()),
        allow_runtime_scalars=True,
    )
    self.assertIn('rt.is_scalar', sc.by_path)
    self.assertIn('rt.type', sc.by_path)
    schema_lib.add_domain_axioms(gen, sc)
    self.assertEqual(gen.solver.check(), z3.sat)
    sample = schema_lib.sample_to_dict(gen, gen.solver.model())
    self.assertEqual(sample['rt'], {'type': 'bool'})

  def test_value_type_runtime_disables_scalars_by_default(self):
    """Omits `is_scalar` / scalar `.type` under default settings."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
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
        sym_name = "test.NoScalarRtOp",
        members = [
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify_test.NoScalarRtOp(
          %arg0: !clover.typeref<test.NoScalarRtOp>
      ) attributes {clover_base_op = "test.NoScalarRtOp"} {
        func.return
      }
    }
    """
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.NoScalarRtOp'
    )
    sc = schema_lib.build_schema(
        gen,
        allowed_elem_types=(clover_types.BoolType(), clover_types.FloatType()),
    )
    self.assertNotIn('rt.is_tensor', sc.by_path)
    self.assertNotIn('rt.is_scalar', sc.by_path)
    self.assertNotIn('rt.type', sc.by_path)
    self.assertIn('rt.is_ranked', sc.by_path)
    schema_lib.add_domain_axioms(gen, sc)
    self.assertEqual(gen.solver.check(), z3.sat)
    sample = schema_lib.sample_to_dict(gen, gen.solver.model())
    self.assertIn('tensor', sample['rt'])

if __name__ == '__main__':
  absltest.main()
