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

"""End-to-end integration and sample generation tests for Z3 emitter."""

import ast
import json
import re
from typing import Any, cast

from absl.testing import absltest
from clover import types as types_mod
from clover import utils as clover_utils
from clover.cloverc import cloverc_lib
from clover.z3_emitter import builtins
from clover.z3_emitter import domain
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3


def _py_verify_pad_op(
    input_shape: list[int] | None,
    paddings_shape: list[int] | None,
    output_shape: list[int] | None,
    pads: list[int] | None,
) -> bool:
  """Python reference verifier for PadOp."""
  if input_shape is None or paddings_shape is None or output_shape is None:
    return False
  rank = len(input_shape)
  if len(paddings_shape) != 2:
    return False
  if paddings_shape[0] != rank or paddings_shape[1] != 2:
    return False
  if len(output_shape) != rank:
    return False
  if pads is not None:
    if len(pads) != 2 * rank:
      return False
    for i in range(rank):
      before = pads[2 * i]
      after = pads[2 * i + 1]
      if before < 0 or after < 0:
        return False
      if input_shape[i] != clover_utils.DYNAMIC_DIM:
        if output_shape[i] != input_shape[i] + before + after:
          return False
  return True


class Z3EmitterE2ETest(z3_emitter_test_lib.Z3EmitterTestBase):

  def test_opaque_runtime_input_never_yields_duplicate_samples(self):
    """Blocking an opaque `runtime_type` or `attribute` compares unwrapped fields."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_enum"() {
        sym_name = "Padding",
        values = ["SAME", "VALID"]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.list<si64>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OpaqueFiniteOp",
        members = [
          {name = "input", type = !clover.runtime_type},
          {name = "attr", type = !clover.attribute<::mlir::TypedAttrInterface>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OpaqueListFiniteOp",
        members = [{name = "inputs", type = !clover.list<!clover.runtime_type>}]
      } : () -> ()
      func.func @verify_test.OpaqueFiniteOp(%arg0: !clover.typeref<test.OpaqueFiniteOp>) attributes {clover_base_op = "test.OpaqueFiniteOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %raw_in = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.OpaqueFiniteOp>) -> !clover.runtime_type
        %tensor_meta = "clover.get_global_symbol"() {name = @tensor} : () -> !clover.clover_type<TYPE_META>
        %is_tensor = "clover.call"(%raw_in, %tensor_meta) {callee = @isinstance} : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%is_tensor, %msg) : (i1, !clover.string) -> ()

        %in = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.OpaqueFiniteOp>) -> !clover.typeref<tensor>
        %dt = "clover.get_instance_member"(%in) {member_name = "element_type"} : (!clover.typeref<tensor>) -> !clover.clover_type<TYPE_META>
        %i32_meta = "clover.get_global_symbol"() {name = @i32} : () -> !clover.clover_type<TYPE_META>
        %dt_ok = "clover.compare"(%dt, %i32_meta) {pred = 0 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%dt_ok, %msg) : (i1, !clover.string) -> ()

        %shape = "clover.get_instance_member"(%in) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %c4 = "clover.literal"() {value = 4 : si64} : () -> si64
        %s2 = "clover.list"(%c2) : (si64) -> !clover.list<si64>
        %s4 = "clover.list"(%c4) : (si64) -> !clover.list<si64>
        %is_s2 = "clover.compare"(%shape, %s2) {pred = 0 : i32} : (!clover.list<si64>, !clover.list<si64>) -> i1
        %is_s4 = "clover.compare"(%shape, %s4) {pred = 0 : i32} : (!clover.list<si64>, !clover.list<si64>) -> i1
        %shape_ok = "clover.binop"(%is_s2, %is_s4) {kind = 12 : i32} : (i1, i1) -> i1
        "clover.assert_"(%shape_ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
      func.func @verify_test.OpaqueListFiniteOp(%arg0: !clover.typeref<test.OpaqueListFiniteOp>) attributes {clover_base_op = "test.OpaqueListFiniteOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %inputs = "clover.get_instance_member"(%arg0) {member_name = "inputs"} : (!clover.typeref<test.OpaqueListFiniteOp>) -> !clover.list<!clover.runtime_type>
        %len = "clover.call"(%inputs) {callee = @len} : (!clover.list<!clover.runtime_type>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %len_ok = "clover.compare"(%len, %c1) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%len_ok, %msg) : (i1, !clover.string) -> ()
        %elem = "clover.get_element"(%inputs, %c0) : (!clover.list<!clover.runtime_type>, si64) -> !clover.runtime_type
        %tensor_meta = "clover.get_global_symbol"() {name = @tensor} : () -> !clover.clover_type<TYPE_META>
        %is_tensor = "clover.call"(%elem, %tensor_meta) {callee = @isinstance} : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%is_tensor, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.OpaqueFiniteOp')
    samples = list(generator)
    self.assertEqual(
        set(samples),
        {
            (
                'test.OpaqueFiniteOp(input=tensor(shape=[2],'
                ' element_type="i32"), attr="opaque_runtime_type!val!1")'
            ),
            (
                'test.OpaqueFiniteOp(input=tensor(shape=[4],'
                ' element_type="i32"), attr="opaque_runtime_type!val!1")'
            ),
        },
    )
    self.assertLen(samples, 2)

    list_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.OpaqueListFiniteOp'
    )
    tensor_sort = list_gen.clover_to_z3_sort[
        list_gen.name_to_clover_type['tensor']
    ]
    elem0 = list_gen.inputs[0].expr.members.inputs[0]
    unwrapped0 = tensor_sort.unwrap_fn(elem0)
    i32_meta = z3_types.clover_metatype_to_z3(
        list_gen.name_to_clover_type['i32'],
        list_gen.name_to_clover_type,
        list_gen.clover_to_z3_sort,
    )
    list_gen.solver.add(
        unwrapped0.members.element_type == i32_meta,
        utils.seq_eq(unwrapped0.members.shape, [2]),
    )
    list_samples = list(list_gen)
    self.assertEqual(
        list_samples,
        [
            'test.OpaqueListFiniteOp(inputs=[tensor(shape=[2],'
            ' element_type="i32")])'
        ],
    )

  def test_sample_diversity_covers_ranked_unranked_and_enums(self):
    """`next()` yields distinct satisfying samples on `test.DiversePoolOp`."""
    opt_shape = '!clover.optional<!clover.list<si64>>'
    opt_pad = '!clover.optional<!clover.list<i32>>'
    mlir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "f32"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "i8"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_enum"() {{
        sym_name = "Padding",
        values = ["SAME", "VALID", "CUSTOM"]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = {opt_shape}}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.DiversePoolOp",
        members = [
          {{name = "input", type = !clover.typeref<tensor>}},
          {{name = "kernel_x", type = i32}},
          {{name = "pad", type = !clover.typeref<Padding>}},
          {{name = "padding_amount", type = {opt_pad}}},
          {{name = "stride_x", type = i32}}
        ]
      }} : () -> ()
      func.func @verify_test.DiversePoolOp(%arg0: !clover.typeref<test.DiversePoolOp>) attributes {{clover_base_op = "test.DiversePoolOp"}} {{
        %msg = "clover.literal"() {{value = "err"}} : () -> !clover.string
        %c0_i32 = "clover.literal"() {{value = 0 : i32}} : () -> i32
        %c1_i32 = "clover.literal"() {{value = 1 : i32}} : () -> i32
        %kx = "clover.get_instance_member"(%arg0) {{member_name = "kernel_x"}} : (!clover.typeref<test.DiversePoolOp>) -> i32
        %sx = "clover.get_instance_member"(%arg0) {{member_name = "stride_x"}} : (!clover.typeref<test.DiversePoolOp>) -> i32
        %kx_pos = "clover.compare"(%kx, %c1_i32) {{pred = 5 : i32}} : (i32, i32) -> i1
        %sx_pos = "clover.compare"(%sx, %c1_i32) {{pred = 5 : i32}} : (i32, i32) -> i1
        "clover.assert_"(%kx_pos, %msg) : (i1, !clover.string) -> ()
        "clover.assert_"(%sx_pos, %msg) : (i1, !clover.string) -> ()

        %pad = "clover.get_instance_member"(%arg0) {{member_name = "pad"}} : (!clover.typeref<test.DiversePoolOp>) -> !clover.typeref<Padding>
        %pad_meta = "clover.get_global_symbol"() {{name = @Padding}} : () -> !clover.clover_type<TYPE_META>
        %custom_val = "clover.get_scoped_member"(%pad_meta) {{member_name = "CUSTOM"}} : (!clover.clover_type<TYPE_META>) -> !clover.typeref<Padding>
        %is_custom = "clover.compare"(%pad, %custom_val) {{pred = 0 : i32}} : (!clover.typeref<Padding>, !clover.typeref<Padding>) -> i1

        %pad_amt_opt = "clover.get_instance_member"(%arg0) {{member_name = "padding_amount"}} : (!clover.typeref<test.DiversePoolOp>) -> {opt_pad}
        %none_pad = "clover.literal"() {{value = unit}} : () -> {opt_pad}
        %has_pad_amt = "clover.compare"(%pad_amt_opt, %none_pad) {{pred = 1 : i32}} : ({opt_pad}, {opt_pad}) -> i1
        %pad_match = "clover.compare"(%is_custom, %has_pad_amt) {{pred = 0 : i32}} : (i1, i1) -> i1
        "clover.assert_"(%pad_match, %msg) : (i1, !clover.string) -> ()

        "scf.if"(%has_pad_amt) ({{
          %pad_amt = "clover.get_instance_member"(%arg0) {{member_name = "padding_amount"}} : (!clover.typeref<test.DiversePoolOp>) -> !clover.list<i32>
          %len_pad = "clover.call"(%pad_amt) {{callee = @len}} : (!clover.list<i32>) -> si64
          %c2_si64 = "clover.literal"() {{value = 2 : si64}} : () -> si64
          %len_ok = "clover.compare"(%len_pad, %c2_si64) {{pred = 0 : i32}} : (si64, si64) -> i1
          "clover.assert_"(%len_ok, %msg) : (i1, !clover.string) -> ()
          "scf.yield"() : () -> ()
        }}, {{
          "scf.yield"() : () -> ()
        }}) : (i1) -> ()
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.DiversePoolOp',
        bounds={
            'kernel_x': 8,
            'len(input.shape)': 4,
            'max(input.shape)': 16,
            'max(padding_amount)': 4,
            'stride_x': 8,
        },
    )
    samples = [generator.next() for _ in range(6)]
    self.assertLen(set(samples), 6)

    for sample in samples:
      pad_match = re.search(r'pad="([A-Z]+)"', sample)
      self.assertIsNotNone(pad_match, sample)
      pad_val = pad_match.group(1)
      self.assertIn(pad_val, {'SAME', 'VALID', 'CUSTOM'})
      kx_match = re.search(r'kernel_x=(\d+)', sample)
      sx_match = re.search(r'stride_x=(\d+)', sample)
      self.assertIsNotNone(kx_match, sample)
      self.assertIsNotNone(sx_match, sample)
      self.assertBetween(int(kx_match.group(1)), 1, 8, sample)
      self.assertBetween(int(sx_match.group(1)), 1, 8, sample)
      if pad_val == 'CUSTOM':
        amt_match = re.search(r'padding_amount=\[([^\]]*)\]', sample)
        self.assertIsNotNone(amt_match, sample)
        self.assertLen(amt_match.group(1).split(','), 2, sample)
      else:
        self.assertIn('padding_amount=None', sample)

  def test_short_circuit_or_tensor_shape(self):
    """`t.shape is None or len(t.shape) == 0 or t.shape[0] == 3` short-circuits."""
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
        sym_name = "test.ShortCircuitShapeOp",
        members = [
          {{name = "input", type = !clover.typeref<tensor>}}
        ]
      }} : () -> ()
      func.func @verify_test.ShortCircuitShapeOp(%arg0: !clover.typeref<test.ShortCircuitShapeOp>) attributes {{clover_base_op = "test.ShortCircuitShapeOp"}} {{
        %msg = "clover.literal"() {{value = "err"}} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {{member_name = "input"}} : (!clover.typeref<test.ShortCircuitShapeOp>) -> !clover.typeref<tensor>
        %dims_opt = "clover.get_instance_member"(%input) {{member_name = "shape"}} : (!clover.typeref<tensor>) -> {opt_shape}
        %none_lit = "clover.literal"() {{value}} : () -> {opt_shape}
        %is_none = "clover.compare"(%dims_opt, %none_lit) {{pred = 0 : i32}} : ({opt_shape}, {opt_shape}) -> i1
        %dims = "clover.get_instance_member"(%input) {{member_name = "shape"}} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %len = "clover.call"(%dims) {{callee = @len}} : (!clover.list<si64>) -> si64
        %c0 = "clover.literal"() {{value = 0 : si64}} : () -> si64
        %len_eq_0 = "clover.compare"(%len, %c0) {{pred = 0 : i32}} : (si64, si64) -> i1
        %p1 = "clover.binop"(%is_none, %len_eq_0) {{kind = 12 : i32}} : (i1, i1) -> i1
        %ok = "scf.if"(%p1) ({{
          %true = "clover.literal"() {{value = true}} : () -> i1
          "scf.yield"(%true) : (i1) -> ()
        }}, {{
          %c3 = "clover.literal"() {{value = 3 : si64}} : () -> si64
          %d0 = "clover.get_element"(%dims, %c0) : (!clover.list<si64>, si64) -> si64
          %d0_eq_3 = "clover.compare"(%d0, %c3) {{pred = 0 : i32}} : (si64, si64) -> i1
          "scf.yield"(%d0_eq_3) : (i1) -> ()
        }}) : (i1) -> i1
        "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.ShortCircuitShapeOp'
    )
    opt_sort = domain.get_or_create_sort(generator, opt_shape)
    in_shape_opt = generator.inputs[0].expr.members.input.members.shape

    # 1. Unranked (shape=None) is admitted.
    self._assert_admits(generator, opt_sort.is_none(in_shape_opt), z3.sat)

    # 2. 0-D (shape=[]) is admitted.
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_some(in_shape_opt),
            z3.Length(opt_sort.val(in_shape_opt)) == 0,
        ),
        z3.sat,
    )

    # 3. shape=[3, 5] is admitted.
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_some(in_shape_opt),
            z3.Length(opt_sort.val(in_shape_opt)) == 2,
            opt_sort.val(in_shape_opt)[0] == 3,
            opt_sort.val(in_shape_opt)[1] == 5,
        ),
        z3.sat,
    )

    # 4. shape=[4] is rejected.
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_some(in_shape_opt),
            z3.Length(opt_sort.val(in_shape_opt)) == 1,
            opt_sort.val(in_shape_opt)[0] == 4,
        ),
        z3.unsat,
    )

  def test_short_circuit_any_guards_out_of_bounds(self):
    """`any(xs[i] == 1 for i in range(n))` guards fallible get_element."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.ShortCircuitAnyOp",
        members = [
          {name = "xs", type = !clover.list<si64>},
          {name = "n", type = si64}
        ]
      } : () -> ()
      func.func @verify_test.ShortCircuitAnyOp(%arg0: !clover.typeref<test.ShortCircuitAnyOp>) attributes {clover_base_op = "test.ShortCircuitAnyOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %xs = "clover.get_instance_member"(%arg0) {member_name = "xs"} : (!clover.typeref<test.ShortCircuitAnyOp>) -> !clover.list<si64>
        %n = "clover.get_instance_member"(%arg0) {member_name = "n"} : (!clover.typeref<test.ShortCircuitAnyOp>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %lb = "clover.cast"(%c0) : (si64) -> i64
        %ub = "clover.cast"(%n) : (si64) -> i64
        %step = "clover.cast"(%c1) : (si64) -> i64
        %init = "clover.literal"() {value = false} : () -> i1
        %any_ok = "scf.for"(%lb, %ub, %step, %init) ({
        ^bb0(%iv: i64, %acc: i1):
          %iv_si64 = "clover.cast"(%iv) : (i64) -> si64
          %next_acc = "scf.if"(%acc) ({
            %true = "clover.literal"() {value = true} : () -> i1
            "scf.yield"(%true) : (i1) -> ()
          }, {
            %d = "clover.get_element"(%xs, %iv_si64) : (!clover.list<si64>, si64) -> si64
            %eq1 = "clover.compare"(%d, %c1) {pred = 0 : i32} : (si64, si64) -> i1
            "scf.yield"(%eq1) : (i1) -> ()
          }) : (i1) -> i1
          "scf.yield"(%next_acc) : (i1) -> ()
        }) : (i64, i64, i64, i1) -> i1
        "clover.assert_"(%any_ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.ShortCircuitAnyOp', bounds={'n': 3, 'len(xs)': 3}
    )
    members = generator.inputs[0].expr.members
    xs_seq = members.xs
    n_val = members.n

    # xs == [1] and n == 3 is sat (without tripping OOB on xs[1]).
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(xs_seq) == 1,
            xs_seq[0] == 1,
            n_val == 3,
        ),
        z3.sat,
    )

    # xs == [2] and n == 1 is unsat (no element equals 1).
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(xs_seq) == 1,
            xs_seq[0] == 2,
            n_val == 1,
        ),
        z3.unsat,
    )

  def test_format_op_in_assert_no_constraints(self):
    """Tests that clover.format evaluates operands, adds no constraints, and solver works."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.FormatOp",
        members = [{name = "val", type = si64}]
      } : () -> ()
      func.func @verify_test.FormatOp(%arg0: !clover.typeref<test.FormatOp>) attributes {clover_base_op = "test.FormatOp"} {
        %val = "clover.get_instance_member"(%arg0) {member_name = "val"} : (!clover.typeref<test.FormatOp>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %cond = "clover.compare"(%val, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        %msg = "clover.format"(%val) {fmt_pieces = ["val must be > 0, got ", ""]} : (si64) -> !clover.string
        "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.FormatOp')
    val_expr = generator.inputs[0].expr.members.val
    self._assert_admits(generator, val_expr == 5, z3.sat)
    self._assert_admits(generator, val_expr == -5, z3.unsat)
    sample = next(iter(generator))
    self.assertIsInstance(sample, str)
    self.assertIn('test.FormatOp', sample)

  def test_standalone_format_op_is_unconstrained_string(self):
    """Standalone clover.format lowers to a fresh unconstrained Z3 string."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.StandaloneFormatOp",
        members = [{name = "val", type = si64}]
      } : () -> ()
      func.func @verify_test.StandaloneFormatOp(%arg0: !clover.typeref<test.StandaloneFormatOp>) attributes {clover_base_op = "test.StandaloneFormatOp"} {
        %val = "clover.get_instance_member"(%arg0) {member_name = "val"} : (!clover.typeref<test.StandaloneFormatOp>) -> si64
        %msg = "clover.format"(%val) {fmt_pieces = ["val=", ""]} : (si64) -> !clover.string
        %empty = "clover.literal"() {value = ""} : () -> !clover.string
        %not_empty = "clover.compare"(%msg, %empty) {pred = 1 : i32} : (!clover.string, !clover.string) -> i1
        "clover.assert_"(%not_empty, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.StandaloneFormatOp'
    )
    val_expr = generator.inputs[0].expr.members.val
    self._assert_admits(generator, val_expr == 1, z3.sat)

  def test_constant_int_builtin(self):
    """Tests constant_int builtin shares Z3 variable per operand and samples."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "a", type = !clover.typeref<tensor>},
          {name = "b", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c1 = "clover.call"(%a) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        %c2 = "clover.call"(%a) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        %c3 = "clover.call"(%b) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    block = list(module.body.operations)[2].regions[0].blocks[0]
    c1 = list(block.operations)[2].result
    c2 = list(block.operations)[3].result
    c3 = list(block.operations)[4].result

    c1_var = generator.value_map[c1]
    c2_var = generator.value_map[c2]
    c3_var = generator.value_map[c3]

    # Two calls on operand %a share the exact same Z3 variable.
    self.assertIs(c1_var, c2_var)
    # The call on operand %b gets a distinct Z3 variable.
    self.assertIsNot(c1_var, c3_var)
    self.assertNotEqual(str(c1_var), str(c3_var))

    opt_sort = domain.get_or_create_sort_for_type(
        generator, types_mod.OptionalType(types_mod.DEFAULT_INT_TYPE)
    )

    # Both is_some and is_none are satisfiable.
    self._assert_admits(generator, opt_sort.is_some(c1_var), z3.sat)
    self._assert_admits(generator, opt_sort.is_none(c1_var), z3.sat)
    self._assert_admits(generator, opt_sort.is_some(c3_var), z3.sat)
    self._assert_admits(generator, opt_sort.is_none(c3_var), z3.sat)

    # c1 == c2 is always true (same variable).
    self._assert_admits(generator, c1_var != c2_var, z3.unsat)

    # Fuzzer sample generation succeeds without error.
    sample = generator.next()
    self.assertIsInstance(sample, str)
    self.assertIn('test.Op', sample)

  def test_constant_int_standalone(self):
    """Tests handle_constant_int with SortGoblin and Z3 expressions."""
    goblin = self.generator.to_sort_goblin()
    sym_a = z3.Int('a')
    sym_b = z3.Int('b')
    res_a1 = builtins.handle_constant_int(goblin, None, [sym_a])
    res_a2 = builtins.handle_constant_int(goblin, None, [sym_a])
    res_b = builtins.handle_constant_int(goblin, None, [sym_b])
    self.assertIs(res_a1, res_a2)
    self.assertIsNot(res_a1, res_b)

  def test_constant_ints_builtin(self):
    """constant_ints shares an unconstrained optional list per operand."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "a", type = !clover.typeref<tensor>},
          {name = "b", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c1 = "clover.call"(%a) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        %c2 = "clover.call"(%a) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        %c3 = "clover.call"(%b) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    block = list(module.body.operations)[2].regions[0].blocks[0]
    c1_var, c2_var, c3_var = (
        generator.value_map[list(block.operations)[i].result] for i in (2, 3, 4)
    )
    # Calls on the same operand share a variable; distinct operands don't.
    self.assertIs(c1_var, c2_var)
    self.assertIsNot(c1_var, c3_var)
    self.assertNotEqual(str(c1_var), str(c3_var))

    opt_sort = domain.get_or_create_sort_for_type(
        generator,
        types_mod.OptionalType(types_mod.ListType(types_mod.DEFAULT_INT_TYPE)),
    )
    # Absent, empty, and non-empty constants are all satisfiable.
    self._assert_admits(generator, opt_sort.is_none(c1_var), z3.sat)
    self._assert_admits(
        generator,
        z3.And(opt_sort.is_some(c1_var), z3.Length(opt_sort.val(c1_var)) == 0),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(opt_sort.is_some(c3_var), z3.Length(opt_sort.val(c3_var)) == 3),
        z3.sat,
    )
    self.assertIn('test.Op', generator.next())

  def test_constant_ints_standalone(self):
    """Tests handle_constant_ints with SortGoblin and Z3 expressions."""
    goblin = self.generator.to_sort_goblin()
    sym_a = z3.Int('a')
    sym_b = z3.Int('b')
    res_a1 = builtins.handle_constant_ints(goblin, None, [sym_a])
    res_a2 = builtins.handle_constant_ints(goblin, None, [sym_a])
    res_b = builtins.handle_constant_ints(goblin, None, [sym_b])
    self.assertIs(res_a1, res_a2)
    self.assertIsNot(res_a1, res_b)

  def test_constant_operand_sources_single_constant_int(self):
    """Single constant_int on an op member records provenance and is read-only."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [{name = "filter", type = !clover.typeref<tensor>}]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %f = "clover.get_instance_member"(%arg0) {member_name = "filter"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c = "clover.call"(%f) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    sources = generator.constant_operand_sources
    self.assertIs(
        z3_emitter_lib.ConstantOperandKind, z3_types.ConstantOperandKind
    )
    self.assertEqual(
        dict(sources),
        {
            'constant_int_0': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INT, member_name='filter'
            )
        },
    )
    with self.assertRaises(TypeError):
      cast(Any, sources)['constant_int_0'] = z3_types.ConstantOperandSource(
          kind=z3_types.ConstantOperandKind.INT, member_name='other'
      )

  def test_constant_operand_sources_single_constant_ints(self):
    """Single constant_ints on an op member records 'ints' provenance."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [{name = "paddings", type = !clover.typeref<tensor>}]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %p = "clover.get_instance_member"(%arg0) {member_name = "paddings"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c = "clover.call"(%p) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    self.assertEqual(
        dict(generator.constant_operand_sources),
        {
            'constant_ints_0': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INTS, member_name='paddings'
            )
        },
    )

  def test_constant_operand_sources_interleaved_kinds_and_order(self):
    """Interleaved constant_int and constant_ints preserve creation order."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "a", type = !clover.typeref<tensor>},
          {name = "b", type = !clover.typeref<tensor>},
          {name = "c", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c = "clover.get_instance_member"(%arg0) {member_name = "c"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c0 = "clover.call"(%a) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        %c1 = "clover.call"(%b) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        %c2 = "clover.call"(%c) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        %c3 = "clover.call"(%a) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    expected_items = [
        (
            'constant_int_0',
            z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INT, member_name='a'
            ),
        ),
        (
            'constant_ints_0',
            z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INTS, member_name='b'
            ),
        ),
        (
            'constant_int_1',
            z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INT, member_name='c'
            ),
        ),
        (
            'constant_ints_1',
            z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INTS, member_name='a'
            ),
        ),
    ]
    self.assertEqual(
        list(generator.constant_operand_sources.items()), expected_items
    )

  def test_constant_operand_sources_deduplication(self):
    """Repeated calls on same member across distinct get_instance_member share entry."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [{name = "a", type = !clover.typeref<tensor>}]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %a1 = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c1 = "clover.call"(%a1) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        %a2 = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c2 = "clover.call"(%a2) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    self.assertEqual(
        dict(generator.constant_operand_sources),
        {
            'constant_int_0': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INT, member_name='a'
            )
        },
    )

  def test_constant_operand_sources_non_member_operands(self):
    """Non-member operands (variadic element or standalone Z3) resolve to member_name=None."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [{name = "inputs", type = !clover.list<!clover.typeref<tensor>>}]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %inputs = "clover.get_instance_member"(%arg0) {member_name = "inputs"} : (!clover.typeref<test.Op>) -> !clover.list<!clover.typeref<tensor>>
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %elem = "clover.get_element"(%inputs, %c0) : (!clover.list<!clover.typeref<tensor>>, si64) -> !clover.typeref<tensor>
        %c = "clover.call"(%elem) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    # IR non-member operand:
    self.assertEqual(
        generator.constant_operand_sources['constant_int_0'],
        z3_types.ConstantOperandSource(
            kind=z3_types.ConstantOperandKind.INT, member_name=None
        ),
    )

    # Standalone Z3 expressions via get_or_create_constant_int /
    # get_or_create_constant_ints:
    standalone_int_var = generator.get_or_create_constant_int(
        z3.Int('standalone_x')
    )
    standalone_ints_var = generator.get_or_create_constant_ints(
        z3.Int('standalone_y')
    )

    self.assertEqual(
        generator.constant_operand_sources[str(standalone_int_var)],
        z3_types.ConstantOperandSource(
            kind=z3_types.ConstantOperandKind.INT, member_name=None
        ),
    )
    self.assertEqual(
        generator.constant_operand_sources[str(standalone_ints_var)],
        z3_types.ConstantOperandSource(
            kind=z3_types.ConstantOperandKind.INTS, member_name=None
        ),
    )

  def test_constant_operand_sources_helper_functions(self):
    """Helper functions preserve member_name for op members and yield None for non-members."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "a", type = !clover.typeref<tensor>},
          {name = "inputs", type = !clover.list<!clover.typeref<tensor>>}
        ]
      } : () -> ()
      func.func @helper_operand(%t: !clover.typeref<tensor>) -> !clover.optional<si64> {
        %c1 = "clover.call"(%t) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        %c2 = "clover.call"(%t) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        func.return %c1 : !clover.optional<si64>
      }
      func.func @helper_op(%op: !clover.typeref<test.Op>) -> !clover.optional<si64> {
        %member = "clover.get_instance_member"(%op) {member_name = "a"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c3 = "clover.call"(%member) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        func.return %c3 : !clover.optional<si64>
      }
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %r1 = "clover.call"(%a) {callee = @helper_operand} : (!clover.typeref<tensor>) -> !clover.optional<si64>

        %inputs = "clover.get_instance_member"(%arg0) {member_name = "inputs"} : (!clover.typeref<test.Op>) -> !clover.list<!clover.typeref<tensor>>
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %elem = "clover.get_element"(%inputs, %c0) : (!clover.list<!clover.typeref<tensor>>, si64) -> !clover.typeref<tensor>
        %r2 = "clover.call"(%elem) {callee = @helper_operand} : (!clover.typeref<tensor>) -> !clover.optional<si64>

        %r3 = "clover.call"(%arg0) {callee = @helper_op} : (!clover.typeref<test.Op>) -> !clover.optional<si64>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    self.assertEqual(
        dict(generator.constant_operand_sources),
        {
            'constant_int_0': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INT, member_name='a'
            ),
            'constant_ints_0': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INTS, member_name='a'
            ),
            'constant_int_1': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INT, member_name=None
            ),
            'constant_ints_1': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INTS, member_name=None
            ),
        },
    )

  def test_constant_ints_ranked_1d_shape_length_constraint(self):
    """For a ranked 1-D tensor operand with a static extent, is_some(c) => Length(val(c)) == shape[0]."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "shape", type = !clover.optional<!clover.list<si64>>}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "a", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c = "clover.call"(%a) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    a_expr = generator.inputs[0].expr.members.a
    shape_opt = a_expr.members.shape
    c_var = generator.get_or_create_constant_ints(a_expr)
    opt_sort = domain.get_or_create_sort_for_type(
        generator,
        types_mod.OptionalType(types_mod.ListType(types_mod.DEFAULT_INT_TYPE)),
    )
    shape_seq = opt_sort.val(shape_opt)
    c_seq = opt_sort.val(c_var)
    ranked_1d_len = lambda n: z3.And(
        opt_sort.is_some(shape_opt),
        utils.seq_eq(shape_seq, [n]),
    )

    # Absent constant on a ranked 1-D operand is sat.
    self._assert_admits(
        generator,
        z3.And(ranked_1d_len(3), opt_sort.is_none(c_var)),
        z3.sat,
    )
    # Empty constant on a 0-length ranked 1-D shape is sat.
    self._assert_admits(
        generator,
        z3.And(
            ranked_1d_len(0),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 0,
        ),
        z3.sat,
    )
    # Matching constant length on a ranked 1-D shape is sat.
    self._assert_admits(
        generator,
        z3.And(
            ranked_1d_len(3),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 3,
        ),
        z3.sat,
    )
    # Mismatched constant lengths on a ranked 1-D shape are unsat.
    self._assert_admits(
        generator,
        z3.And(
            ranked_1d_len(3),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 2,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            ranked_1d_len(0),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 1,
        ),
        z3.unsat,
    )
    # Dynamic 1-D extent with a present constant is sat (unconstrained).
    self._assert_admits(
        generator,
        z3.And(
            ranked_1d_len(clover_utils.DYNAMIC_DIM),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 0,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            ranked_1d_len(clover_utils.DYNAMIC_DIM),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 3,
        ),
        z3.sat,
    )
    # Unranked or non-1-D shapes remain unconstrained.
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_none(shape_opt),
            opt_sort.is_none(c_var),
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_none(shape_opt),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 3,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_some(shape_opt),
            z3.Length(shape_seq) == 2,
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 3,
        ),
        z3.sat,
    )

  def test_constant_ints_multidimensional_static_shape_length_constraint(self):
    """Multidimensional static shapes enforce Length(val(c)) == prod(shape)."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "shape", type = !clover.optional<!clover.list<si64>>}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "a", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.Op>) -> !clover.typeref<tensor>
        %c = "clover.call"(%a) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')

    a_expr = generator.inputs[0].expr.members.a
    shape_opt = a_expr.members.shape
    c_var = generator.get_or_create_constant_ints(a_expr)
    opt_sort = domain.get_or_create_sort_for_type(
        generator,
        types_mod.OptionalType(types_mod.ListType(types_mod.DEFAULT_INT_TYPE)),
    )
    shape_seq = opt_sort.val(shape_opt)
    c_seq = opt_sort.val(c_var)
    ranked_shape = lambda *dims: z3.And(
        opt_sort.is_some(shape_opt),
        utils.seq_eq(shape_seq, list(dims)),
    )

    # Rank 0 (scalar): prod([]) == 1.
    self._assert_admits(
        generator,
        z3.And(ranked_shape(), opt_sort.is_some(c_var), z3.Length(c_seq) == 1),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(ranked_shape(), opt_sort.is_some(c_var), z3.Length(c_seq) == 0),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(ranked_shape(), opt_sort.is_some(c_var), z3.Length(c_seq) == 2),
        z3.unsat,
    )

    # Rank 2 static {2, 3}: prod([2, 3]) == 6.
    self._assert_admits(
        generator,
        z3.And(
            ranked_shape(2, 3), opt_sort.is_some(c_var), z3.Length(c_seq) == 6
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            ranked_shape(2, 3), opt_sort.is_some(c_var), z3.Length(c_seq) == 5
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            ranked_shape(2, 3), opt_sort.is_some(c_var), z3.Length(c_seq) == 7
        ),
        z3.unsat,
    )

    # Rank 2 static with zero extent {0, 2}: prod([0, 2]) == 0.
    self._assert_admits(
        generator,
        z3.And(
            ranked_shape(0, 2), opt_sort.is_some(c_var), z3.Length(c_seq) == 0
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            ranked_shape(0, 2), opt_sort.is_some(c_var), z3.Length(c_seq) == 1
        ),
        z3.unsat,
    )

    # Rank 3 static {2, 1, 3}: prod([2, 1, 3]) == 6.
    self._assert_admits(
        generator,
        z3.And(
            ranked_shape(2, 1, 3),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 6,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            ranked_shape(2, 1, 3),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 4,
        ),
        z3.unsat,
    )

    # Dynamic dimension in rank 2: {2, DYNAMIC_DIM} does not constrain length.
    self._assert_admits(
        generator,
        z3.And(
            ranked_shape(2, clover_utils.DYNAMIC_DIM),
            opt_sort.is_some(c_var),
            z3.Length(c_seq) == 10,
        ),
        z3.sat,
    )

  def test_constant_ints_optional_and_helper_rank_bound_lookup(self):
    """Rank bounds lookup applies to optional and helper-forwarded operands."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "shape", type = !clover.optional<!clover.list<si64>>}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OptBoundOp",
        members = [{name = "opt_a", type = !clover.optional<!clover.typeref<tensor>>}]
      } : () -> ()
      func.func @helper(%t: !clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>> {
        %c = "clover.call"(%t) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        func.return %c : !clover.optional<!clover.list<si64>>
      }
      func.func @verify_test.OptBoundOp(%arg0: !clover.typeref<test.OptBoundOp>) attributes {clover_base_op = "test.OptBoundOp"} {
        %opt = "clover.get_instance_member"(%arg0) {member_name = "opt_a"} : (!clover.typeref<test.OptBoundOp>) -> !clover.optional<!clover.typeref<tensor>>
        %unwrapped = "clover.get_instance_member"(%opt) {member_name = "value"} : (!clover.optional<!clover.typeref<tensor>>) -> !clover.typeref<tensor>
        %r = "clover.call"(%unwrapped) {callee = @helper} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.OptBoundOp', bounds={'len(opt_a.shape)': 1}
    )
    self.assertEqual(
        dict(generator.constant_operand_sources),
        {
            'constant_ints_0': z3_types.ConstantOperandSource(
                kind=z3_types.ConstantOperandKind.INTS,
                member_name='opt_a',
            )
        },
    )

    opt_tensor_type = types_mod.OptionalType(types_mod.TypeRef('tensor'))
    opt_tensor_sort = domain.get_or_create_sort_for_type(
        generator, opt_tensor_type
    )
    unwrapped_a = opt_tensor_sort.val(generator.inputs[0].expr.members.opt_a)
    shape_opt = unwrapped_a.members.shape
    c_var = generator.get_or_create_constant_ints(unwrapped_a)
    opt_list_sort = domain.get_or_create_sort_for_type(
        generator,
        types_mod.OptionalType(types_mod.ListType(types_mod.DEFAULT_INT_TYPE)),
    )
    shape_seq = opt_list_sort.val(shape_opt)
    c_seq = opt_list_sort.val(c_var)

    # Rank 1 static [3] is within len(opt_a.shape)=1 and enforces length == 3.
    self._assert_admits(
        generator,
        z3.And(
            opt_list_sort.is_some(shape_opt),
            utils.seq_eq(shape_seq, [3]),
            opt_list_sort.is_some(c_var),
            z3.Length(c_seq) == 2,
        ),
        z3.unsat,
    )
    # Rank 2 static [2, 3] exceeds len(opt_a.shape)=1 and stays unconstrained.
    self._assert_admits(
        generator,
        z3.And(
            opt_list_sort.is_some(shape_opt),
            utils.seq_eq(shape_seq, [2, 3]),
            opt_list_sort.is_some(c_var),
            z3.Length(c_seq) == 5,
        ),
        z3.sat,
    )

  def test_constant_ints_pad_like_sampling_matches_python_reference(self):
    """Pad-like op with 2-D constant paddings samples inputs satisfying Python reference."""
    schema = {
        'test_Dialect': {
            '!superclasses': ['Dialect'],
            'cppNamespace': '::test',
            'name': 'test',
        },
        'Tensor': {
            '!superclasses': ['TypeConstraint', 'Type', 'TensorOf'],
            'cppClassName': '::mlir::TensorType',
        },
        'test_PadOp': {
            '!superclasses': ['Op'],
            'opDialect': {'def': 'test_Dialect'},
            'arguments': {
                'args': [
                    [{'def': 'Tensor'}, 'input'],
                    [{'def': 'Tensor'}, 'paddings'],
                ]
            },
            'results': {
                'args': [
                    [{'def': 'Tensor'}, 'output'],
                ]
            },
        },
    }
    schema_file = self.create_tempfile(content=json.dumps(schema))
    source = """
import clover

class PadOp(clover.Verifier, test.PadOp):
  def verify(self):
    assert (
        self.input.type.shape is not None
        and self.paddings.type.shape is not None
        and self.output.type.shape is not None
    ), 'operands must be ranked'
    rank = len(self.input.type.shape)
    assert len(self.paddings.type.shape) == 2, 'paddings must be 2D'
    assert (
        self.paddings.type.shape[0] == rank and self.paddings.type.shape[1] == 2
    ), 'paddings shape must be [rank, 2]'
    assert (
        len(self.output.type.shape) == rank
    ), 'output rank must match input rank'
    pads = clover.constant_ints(self.paddings)
    if pads is not None:
      for i in range(rank):
        before = pads[2 * i]
        after = pads[2 * i + 1]
        assert before >= 0 and after >= 0, 'non-negative pads'
        if not clover.is_dynamic_dim(self.input.type.shape[i]):
          assert self.output.type.shape[i] == self.input.type.shape[i] + before + after, 'output dim mismatch'
"""
    tree = ast.parse(source, filename='pad_test.clover')
    mlir_str = cloverc_lib.translate_verifier_module(
        tree,
        'pad_test.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    module = ir.Module.parse(mlir_str, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(module, 'test.PadOp')
    bounds = {b.key: 3 for b in bounds_list}
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.PadOp',
        bounds=bounds,
    )

    opt_sort = domain.get_or_create_sort(
        generator, '!clover.optional<!clover.list<si64>>'
    )
    members = generator.inputs[0].expr.members
    c_var = generator.get_or_create_constant_ints(members.paddings)

    def eval_shape(tensor_expr, model):
      shape_opt = utils.unwrap_value_expr(tensor_expr).members.shape
      if not z3.is_true(
          model.eval(opt_sort.is_some(shape_opt), model_completion=True)
      ):
        return None
      seq = opt_sort.val(shape_opt)
      length = model.eval(z3.Length(seq), model_completion=True).as_long()
      return [
          model.eval(utils.seq_nth(seq, i), model_completion=True).as_long()
          for i in range(length)
      ]

    def eval_pads(model):
      if not z3.is_true(
          model.eval(opt_sort.is_some(c_var), model_completion=True)
      ):
        return None
      seq = opt_sort.val(c_var)
      length = model.eval(z3.Length(seq), model_completion=True).as_long()
      return [
          model.eval(utils.seq_nth(seq, i), model_completion=True).as_long()
          for i in range(length)
      ]

    for _ in range(10):
      sample = generator.next()
      self.assertIn('test.PadOp', sample)
      model = generator._prior_models[-1]
      in_s = eval_shape(members.input, model)
      pads_s = eval_shape(members.paddings, model)
      out_s = eval_shape(members.output, model)
      pads_val = eval_pads(model)
      self.assertTrue(
          _py_verify_pad_op(in_s, pads_s, out_s, pads_val),
          f'Sample failed Python reference: in={in_s}, paddings={pads_s},'
          f' out={out_s}, pads={pads_val}',
      )

    generator.solver.push()
    generator.solver.add(opt_sort.is_some(c_var))
    self.assertEqual(self._check(generator.solver), z3.sat)
    model = generator.solver.model()
    in_s = eval_shape(members.input, model)
    pads_s = eval_shape(members.paddings, model)
    out_s = eval_shape(members.output, model)
    pads_val = eval_pads(model)
    self.assertIsNotNone(pads_val)
    self.assertTrue(_py_verify_pad_op(in_s, pads_s, out_s, pads_val))
    generator.solver.pop()

  def test_inline_transpose_pattern_z3(self):
    """Tests Z3 bounds and constraints for the inline transpose permutation verifier."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.TransposeOp",
        members = [
          {name = "perm", type = !clover.list<si64>},
          {name = "rank", type = si64}
        ]
      } : () -> ()
      func.func @verify_test.TransposeOp(%arg0: !clover.typeref<test.TransposeOp>) attributes {clover_base_op = "test.TransposeOp"} {
        %perm = "clover.get_instance_member"(%arg0) {member_name = "perm"} : (!clover.typeref<test.TransposeOp>) -> !clover.list<si64>
        %rank = "clover.get_instance_member"(%arg0) {member_name = "rank"} : (!clover.typeref<test.TransposeOp>) -> si64
        %n_si64 = "clover.call"(%perm) {callee = @len} : (!clover.list<si64>) -> si64
        %n = "clover.cast"(%n_si64) : (si64) -> i64
        %c0_i64 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1_i64 = "clover.literal"() {value = 1 : i64} : () -> i64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        scf.for %i = %c0_i64 to %n step %c1_i64 : i64 {
          %i_si64 = "clover.cast"(%i) : (i64) -> si64
          %p_i = "clover.get_element"(%perm, %i_si64) : (!clover.list<si64>, si64) -> si64
          %ge0 = "clover.compare"(%p_i, %c0) {pred = 5 : i32} : (si64, si64) -> i1
          %lt_rank = "clover.compare"(%p_i, %rank) {pred = 2 : i32} : (si64, si64) -> i1
          %valid_axis = "clover.binop"(%ge0, %lt_rank) {kind = 11 : i32} : (i1, i1) -> i1
          %msg1 = "clover.literal"() {value = "invalid axis"} : () -> !clover.string
          "clover.assert_"(%valid_axis, %msg1) : (i1, !clover.string) -> ()

          %init_false = "clover.literal"() {value = false} : () -> i1
          %has_dup = scf.for %j = %c0_i64 to %i step %c1_i64 iter_args(%acc = %init_false) -> (i1) : i64 {
            %j_si64 = "clover.cast"(%j) : (i64) -> si64
            %p_j = "clover.get_element"(%perm, %j_si64) : (!clover.list<si64>, si64) -> si64
            %eq = "clover.compare"(%p_j, %p_i) {pred = 0 : i32} : (si64, si64) -> i1
            %next = "clover.binop"(%acc, %eq) {kind = 12 : i32} : (i1, i1) -> i1
            scf.yield %next : i1
          } loc("transpose.clover":16:7)
          %no_dup = "clover.unaryop"(%has_dup) {kind = 0 : i32} : (i1) -> i1
          %msg2 = "clover.literal"() {value = "dup axis"} : () -> !clover.string
          "clover.assert_"(%no_dup, %msg2) : (i1, !clover.string) -> ()
        } loc("transpose.clover":12:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.TransposeOp'
    )
    self.assertEqual(
        [b.key for b in bounds_list],
        ['len(perm)'],
    )
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.TransposeOp',
        bounds={'len(perm)': 3},
    )
    members = generator.inputs[0].expr.members
    perm_seq = members.perm
    rank_val = members.rank

    # Permutation [1, 0, 2] with rank 3 is valid (sat).
    self._assert_admits(
        generator,
        z3.And(
            rank_val == 3,
            z3.Length(perm_seq) == 3,
            perm_seq[0] == 1,
            perm_seq[1] == 0,
            perm_seq[2] == 2,
        ),
        z3.sat,
    )

    # Permutation [0, 0, 1] with duplicate axes is unsat.
    self._assert_admits(
        generator,
        z3.And(
            rank_val == 3,
            z3.Length(perm_seq) == 3,
            perm_seq[0] == 0,
            perm_seq[1] == 0,
            perm_seq[2] == 1,
        ),
        z3.unsat,
    )

    # Permutation [3, 0, 1] with out-of-range axis for rank 3 is unsat.
    self._assert_admits(
        generator,
        z3.And(
            rank_val == 3,
            z3.Length(perm_seq) == 3,
            perm_seq[0] == 3,
            perm_seq[1] == 0,
            perm_seq[2] == 1,
        ),
        z3.unsat,
    )

  def test_stdlib_helpers_z3(self):
    """Tests Z3 reasoning for dims_compatible, dynamic dimension helpers, and right_aligned_dim."""
    dyn_val = z3.IntVal(-9223372036854775808)
    d1 = z3.Int('d1')
    d2 = z3.Int('d2')
    dims_compat = z3.Or(d1 == dyn_val, d2 == dyn_val, d1 == d2)

    # Dynamic dim is compatible with any dim.
    self._prove(z3.Implies(d1 == dyn_val, dims_compat))
    self._prove(z3.Implies(d2 == dyn_val, dims_compat))
    # Equal dims are compatible.
    self._prove(z3.Implies(d1 == d2, dims_compat))
    # Distinct non-dynamic dims are not compatible.
    solver = z3.Solver()
    solver.add(d1 != dyn_val)
    solver.add(d2 != dyn_val)
    solver.add(d1 != d2)
    solver.add(dims_compat)
    self.assertEqual(self._check(solver), z3.unsat)

    # is_static_dim predicate.
    is_static = d1 != dyn_val
    self._prove(z3.Implies(d1 == dyn_val, z3.Not(is_static)))
    self._prove(z3.Implies(d1 != dyn_val, is_static))

    # dim_at_least_if_static predicate.
    lower_bound = z3.Int('lower_bound')
    at_least = z3.Or(d1 == dyn_val, d1 >= lower_bound)
    self._prove(z3.Implies(d1 == dyn_val, at_least))
    self._prove(z3.Implies(z3.And(d1 != dyn_val, d1 >= lower_bound), at_least))
    solver_least = z3.Solver()
    solver_least.add(d1 != dyn_val)
    solver_least.add(d1 < lower_bound)
    solver_least.add(at_least)
    self.assertEqual(solver_least.check(), z3.unsat)

    # dim_at_most_if_static predicate.
    upper_bound = z3.Int('upper_bound')
    at_most = z3.Or(d1 == dyn_val, d1 <= upper_bound)
    self._prove(z3.Implies(d1 == dyn_val, at_most))
    self._prove(z3.Implies(z3.And(d1 != dyn_val, d1 <= upper_bound), at_most))
    solver_most = z3.Solver()
    solver_most.add(d1 != dyn_val)
    solver_most.add(d1 > upper_bound)
    solver_most.add(at_most)
    self.assertEqual(solver_most.check(), z3.unsat)

    # right_aligned_dim logic: target_rank = 4, rank = 2.
    # axis < 4 - 2 (axis 0, 1) -> dim is 1.
    # axis >= 2 (axis 2, 3) -> dim is shape[axis - 2].
    axis = z3.Int('axis')
    target_rank = z3.IntVal(4)
    rank = z3.IntVal(2)
    offset = target_rank - rank
    shape = z3.Const('shape', z3.SeqSort(z3.IntSort()))
    rad = z3.If(axis < offset, z3.IntVal(1), shape[axis - offset])

    solver = z3.Solver()
    solver.add(z3.Length(shape) == 2)
    solver.add(shape[0] == 7)
    solver.add(shape[1] == 9)
    # Axis 0 (aligned from left, padding) must be 1.
    solver.push()
    solver.add(axis == 0)
    solver.add(rad != 1)
    self.assertEqual(self._check(solver), z3.unsat)
    solver.pop()
    # Axis 2 (shape[0]) must be 7.
    solver.push()
    solver.add(axis == 2)
    solver.add(rad != 7)
    self.assertEqual(self._check(solver), z3.unsat)
    solver.pop()
    # Axis 3 (shape[1]) must be 9.
    solver.push()
    solver.add(axis == 3)
    solver.add(rad != 9)
    self.assertEqual(self._check(solver), z3.unsat)
    solver.pop()

  def test_stdlib_axis_shape_helpers_z3_no_location_keys(self):
    """stdlib axis and shape helpers lower and resolve bounds without location keys."""
    schema = {
        'test_Dialect': {
            '!superclasses': ['Dialect'],
            'cppNamespace': '::test',
            'name': 'test',
        },
        'Tensor': {
            '!superclasses': ['TypeConstraint', 'Type', 'TensorOf'],
            'cppClassName': '::mlir::TensorType',
        },
        'i64_pred': {
            '!superclasses': ['Pred', 'CPred'],
            'predExpr': 'isSignedInteger(64)',
        },
        'I64ElementsAttr': {
            '!superclasses': [
                'Attr',
                'ElementsAttrBase',
                'IntElementsAttrBase',
            ],
            'predicate': {'def': 'i64_pred'},
            'storageType': '::mlir::DenseIntElementsAttr',
        },
        'test_AxisShapeOp': {
            '!superclasses': ['Op'],
            'opDialect': {'def': 'test_Dialect'},
            'arguments': {
                'args': [
                    [{'def': 'Tensor'}, 'input'],
                    [{'def': 'I64ElementsAttr'}, 'perm'],
                    [{'def': 'Tensor'}, 'output'],
                ]
            },
            'results': {'args': []},
        },
    }
    schema_file = self.create_tempfile(content=json.dumps(schema))
    source = """
import clover

class AxisShapeOp(clover.Verifier, test.AxisShapeOp):
  def verify(self):
    assert self.input.type.shape is not None and self.output.type.shape is not None, "ranked"
    assert clover.unique_valid_axes(self.perm, len(self.input.type.shape)), "axes"
    assert clover.shapes_compatible(self.input.type.shape, self.input.type.shape), "shapes"
    assert clover.is_permuted_shape(self.input.type.shape, self.perm, self.output.type.shape), "permuted"
    assert clover.permuted_shapes_compatible(self.input.type.shape, self.perm, self.output.type.shape), "permuted_compat"
"""
    tree = ast.parse(source, filename='axis_shape.clover')
    mlir_str = cloverc_lib.translate_verifier_module(
        tree,
        'axis_shape.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    module = ir.Module.parse(mlir_str, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.AxisShapeOp'
    )
    # Every required bound must be an input key; none should be a location key.
    self.assertNotEmpty(bounds_list)
    for b in bounds_list:
      self.assertNotIn(':', b.key)

    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.AxisShapeOp',
        bounds={b.key: 3 for b in bounds_list},
    )
    self.assertEqual(self._check(generator.solver), z3.sat)

  def test_variadic_tensor_operands_sample_as_lists(self):
    """`Variadic<AnyTensor>` operands lower to `list[tensor]` and sample."""
    schema = {
        'test_Dialect': {
            '!superclasses': ['Dialect'],
            'cppNamespace': '::test',
            'name': 'test',
        },
        'Tensor': {
            '!superclasses': ['TypeConstraint', 'Type', 'TensorOf'],
            'cppClassName': '::mlir::TensorType',
        },
        'VariadicTensor': {
            '!superclasses': ['TypeConstraint', 'Variadic'],
            'baseType': {'def': 'Tensor'},
            'cppType': '::mlir::TensorType',
        },
        'test_ConcatOp': {
            '!superclasses': ['Op'],
            'opDialect': {'def': 'test_Dialect'},
            'arguments': {'args': [[{'def': 'VariadicTensor'}, 'values']]},
            'results': {'args': [[{'def': 'Tensor'}, 'output']]},
        },
    }
    schema_file = self.create_tempfile(content=json.dumps(schema))
    source = """
class ConcatOp(clover.Verifier, test.ConcatOp):
  def verify(self):
    assert len(self.values) >= 2, "at least two values"
    for v in self.values:
      assert v.type.shape is not None and len(v.type.shape) == 1, "rank 1"
"""
    mlir_str = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'concat.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    module = ir.Module.parse(mlir_str, context=self.ctx)
    bound_keys = {
        b.key
        for b in z3_emitter_lib.list_required_bounds(module, 'test.ConcatOp')
    }
    self.assertEqual(bound_keys, {'len(values)'})
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.ConcatOp', bounds={'len(values)': 3}
    )
    for _ in range(3):
      sample = generator.next()
      values = re.search(r'values=\[(.*)\], output=', sample)
      self.assertIsNotNone(values, sample)
      num_values = values.group(1).count('shape=')
      self.assertBetween(num_values, 2, 3, sample)
      self.assertEqual(values.group(1).count('shape=['), num_values, sample)

  def test_optional_tensor_operands_sample_present_and_absent(self):
    """`Optional<AnyTensor>` operands lower to `optional[tensor]` and sample."""
    schema = {
        'test_Dialect': {
            '!superclasses': ['Dialect'],
            'cppNamespace': '::test',
            'name': 'test',
        },
        'Tensor': {
            '!superclasses': ['TypeConstraint', 'Type', 'TensorOf'],
            'cppClassName': '::mlir::TensorType',
        },
        'OptionalTensor': {
            '!superclasses': ['TypeConstraint', 'Optional'],
            'baseType': {'def': 'Tensor'},
            'cppType': '::mlir::TensorType',
        },
        'test_MaskOp': {
            '!superclasses': ['Op'],
            'opDialect': {'def': 'test_Dialect'},
            'arguments': {
                'args': [
                    [{'def': 'Tensor'}, 'input'],
                    [{'def': 'OptionalTensor'}, 'mask'],
                ]
            },
            'results': {'args': []},
        },
    }
    schema_file = self.create_tempfile(content=json.dumps(schema))
    source = """
class MaskOp(clover.Verifier, test.MaskOp):
  def verify(self):
    assert self.input.type.shape is not None and len(self.input.type.shape) == 1, "1D"
    assert self.mask is None or (
        self.mask.type.shape is not None and len(self.mask.type.shape) == 2
    ), "2D mask"
"""
    mlir_str = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'mask.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    module = ir.Module.parse(mlir_str, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.MaskOp')
    samples = [generator.next() for _ in range(4)]
    self.assertLen(set(samples), 4)
    for sample in samples:
      inp = re.search(r'input=tensor\(shape=\[([^\]]*)\]', sample)
      self.assertIsNotNone(inp, sample)
      self.assertLen(inp.group(1).split(','), 1, sample)
      if 'mask=None' not in sample:
        mask = re.search(r'mask=.*shape=\[([^\]]*)\]', sample)
        self.assertIsNotNone(mask, sample)
        self.assertLen(mask.group(1).split(','), 2, sample)

    absent_gen = z3_emitter_lib.Z3InputGenerator(module, 'test.MaskOp')
    op_struct = cast(
        types_mod.StructType, absent_gen.name_to_clover_type['test.MaskOp']
    )
    absent_mask_sort = domain.get_or_create_sort_for_type(
        absent_gen, op_struct.members['mask']
    )
    absent_gen.solver.add(
        absent_mask_sort.is_none(absent_gen.inputs[0].expr.members.mask)
    )
    self.assertIn('mask=None', absent_gen.next())

    present_gen = z3_emitter_lib.Z3InputGenerator(module, 'test.MaskOp')
    present_op_struct = cast(
        types_mod.StructType, present_gen.name_to_clover_type['test.MaskOp']
    )
    present_mask_sort = domain.get_or_create_sort_for_type(
        present_gen, present_op_struct.members['mask']
    )
    present_gen.solver.add(
        present_mask_sort.is_some(present_gen.inputs[0].expr.members.mask)
    )
    present_sample = present_gen.next()
    mask_match = re.search(r'mask=.*shape=\[([^\]]*)\]', present_sample)
    self.assertIsNotNone(mask_match, present_sample)
    self.assertLen(mask_match.group(1).split(','), 2, present_sample)

  def test_tensor_type_and_int_list_fstrings_sample(self):
    """`t.type` is a function of the tensor; f-string args don't constrain."""
    schema = {
        'test_Dialect': {
            '!superclasses': ['Dialect'],
            'cppNamespace': '::test',
            'name': 'test',
        },
        'Tensor': {
            '!superclasses': ['TypeConstraint', 'Type', 'TensorOf'],
            'cppClassName': '::mlir::TensorType',
        },
        'test_ShapeOp': {
            '!superclasses': ['Op'],
            'opDialect': {'def': 'test_Dialect'},
            'arguments': {'args': [[{'def': 'Tensor'}, 'input']]},
            'results': {'args': [[{'def': 'Tensor'}, 'output']]},
        },
    }
    schema_file = self.create_tempfile(content=json.dumps(schema))
    source = """
class ShapeOp(clover.Verifier, test.ShapeOp):
  def verify(self):
    assert self.input.type == self.input.type, "reflexive"
    assert self.input.type.shape is not None and len(self.input.type.shape) == 2, "2D"
    assert self.output.type.shape is not None, "ranked"
    assert self.output.type.shape == self.input.type.shape, (
        f"result type {self.output.type} mismatches {self.input.type.shape}"
    )
"""
    mlir_str = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'shape.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    module = ir.Module.parse(mlir_str, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.ShapeOp')
    self.assertLen(generator.tensor_type_fns, 1)
    for _ in range(3):
      shapes = re.findall(r'shape=(\[[^\]]*\])', generator.next())
      self.assertLen(shapes, 2)
      self.assertEqual(shapes[0], shapes[1])

  def test_list_concatenation_samples(self):
    """List `+` lowers to `z3.Concat`, constraining samples."""
    schema = {
        'test_Dialect': {
            '!superclasses': ['Dialect'],
            'cppNamespace': '::test',
            'name': 'test',
        },
        'Tensor': {
            '!superclasses': ['TypeConstraint', 'Type', 'TensorOf'],
            'cppClassName': '::mlir::TensorType',
        },
        'test_PadOp': {
            '!superclasses': ['Op'],
            'opDialect': {'def': 'test_Dialect'},
            'arguments': {'args': [[{'def': 'Tensor'}, 'input']]},
            'results': {'args': [[{'def': 'Tensor'}, 'output']]},
        },
    }
    schema_file = self.create_tempfile(content=json.dumps(schema))
    source = """
class PadOp(clover.Verifier, test.PadOp):
  def verify(self):
    assert self.input.type.shape is not None and len(self.input.type.shape) == 2, "2D"
    assert self.output.type.shape is not None, "ranked"
    assert self.output.type.shape == [1] + self.input.type.shape + [7], "padded"
"""
    mlir_str = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'pad.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    module = ir.Module.parse(mlir_str, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.PadOp')
    for _ in range(3):
      shapes = re.findall(r'shape=\[([^\]]*)\]', generator.next())
      self.assertLen(shapes, 2)
      in_dims = [d.strip() for d in shapes[0].split(',')]
      out_dims = [d.strip() for d in shapes[1].split(',')]
      self.assertEqual(out_dims, ['1', *in_dims, '7'])

  def test_arith_select_lowers_to_if(self):
    """`arith.select` (from `clover-canonicalize`d `scf.if`s) lowers to `z3.If`."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.SelectOp",
        members = [{name = "mode", type = si64}]
      } : () -> ()
      func.func @verify_test.SelectOp(%arg0: !clover.typeref<test.SelectOp>) attributes {clover_base_op = "test.SelectOp"} {
        %mode = "clover.get_instance_member"(%arg0) {member_name = "mode"} : (!clover.typeref<test.SelectOp>) -> si64
        %zero = "clover.literal"() {value = 0 : si64} : () -> si64
        %one = "clover.literal"() {value = 1 : si64} : () -> si64
        %pos = "clover.compare"(%mode, %zero) {pred = 4 : i32} : (si64, si64) -> i1
        %n = arith.select %pos, %one, %zero : si64
        %ok = "clover.compare"(%n, %one) {pred = 0 : i32} : (si64, si64) -> i1
        %msg = "clover.literal"() {value = "mode must be positive"} : () -> !clover.string
        "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.SelectOp')
    for _ in range(3):
      mode = re.search(r'mode=(-?\d+)', generator.next())
      self.assertIsNotNone(mode)
      self.assertGreater(int(mode.group(1)), 0)

  def test_default_valued_optional_attr_is_never_none(self):
    """`DefaultValuedOptionalAttr<T>` resolves to `T`: Z3 never samples None."""
    schema = {
        'test_Dialect': {
            '!superclasses': ['Dialect'],
            'cppNamespace': '::test',
            'name': 'test',
        },
        'I32': {
            '!superclasses': ['Type', 'BuildableType', 'I'],
            'bitwidth': 32,
        },
        'I32Attr': {
            '!superclasses': ['Attr', 'TypedAttrBase'],
            'returnType': 'uint32_t',
            'storageType': '::mlir::IntegerAttr',
            'valueType': {'def': 'I32'},
        },
        'DefaultBatchDims': {
            '!superclasses': ['Attr', 'DefaultValuedOptionalAttr'],
            'baseAttr': {'def': 'I32Attr'},
            'defaultValue': '0',
            'returnType': 'uint32_t',
            'storageType': '::mlir::IntegerAttr',
        },
        'test_GatherOp': {
            '!superclasses': ['Op'],
            'opDialect': {'def': 'test_Dialect'},
            'arguments': {
                'args': [[{'def': 'DefaultBatchDims'}, 'batch_dims']]
            },
            'results': {'args': []},
        },
    }
    schema_file = self.create_tempfile(content=json.dumps(schema))
    source = """
class GatherOp(clover.Verifier, test.GatherOp):
  def verify(self):
    assert self.batch_dims < 3, "batch_dims"
"""
    mlir_str = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'gather.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    self.assertIn(
        '{is_attr = true, is_optional = true, name = "batch_dims", type = i32}',
        mlir_str,
    )
    module = ir.Module.parse(mlir_str, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.GatherOp')
    for _ in range(4):
      sample = generator.next()
      self.assertNotIn('None', sample)
      batch_dims = re.search(r'batch_dims=(-?\d+)', sample)
      self.assertIsNotNone(batch_dims, sample)
      self.assertLess(int(batch_dims.group(1)), 3)

  def test_module_level_negative_pow_constant_folded(self):
    """Module-level `-(2**31)` folds into a literal constraint in Z3."""
    schema = {
        'test_Dialect': {
            '!name': 'test_Dialect',
            '!superclasses': ['Dialect'],
            'cppNamespace': 'test',
            'name': 'test',
        },
        'SI32': {
            '!superclasses': ['Type', 'BuildableType', 'I', 'SI'],
            'bitwidth': 32,
        },
        'SI32Attr': {
            '!superclasses': ['Attr', 'TypedAttrBase'],
            'returnType': 'int32_t',
            'storageType': '::mlir::IntegerAttr',
            'valueType': {'def': 'SI32'},
        },
        'DefaultStride': {
            '!superclasses': ['Attr', 'DefaultValuedOptionalAttr'],
            'baseAttr': {'def': 'SI32Attr'},
            'defaultValue': '0',
            'returnType': 'int32_t',
            'storageType': '::mlir::IntegerAttr',
        },
        'test_StridedSliceOp': {
            '!superclasses': ['Op'],
            'opDialect': {'def': 'test_Dialect'},
            'arguments': {'args': [[{'def': 'DefaultStride'}, 'stride']]},
            'results': {'args': []},
        },
    }
    schema_file = self.create_tempfile(content=json.dumps(schema))
    source = """
import clover

INT32_MIN = -(2**31)

class StridedSliceOp(clover.Verifier, test.StridedSliceOp):
  def verify(self):
    assert self.stride != INT32_MIN, "stride must not be INT32_MIN"
"""
    mlir_str = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'strided_slice.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    self.assertNotIn('@INT32_MIN', mlir_str)
    self.assertIn('-2147483648', mlir_str)
    module = ir.Module.parse(mlir_str, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.StridedSliceOp')
    stride_var = generator.inputs[0].expr.members.stride
    generator.solver.push()
    generator.solver.add(stride_var == 0)
    self.assertEqual(self._check(generator.solver), z3.sat)
    generator.solver.pop()
    generator.solver.push()
    generator.solver.add(stride_var == -2147483648)
    self.assertEqual(self._check(generator.solver), z3.unsat)
    generator.solver.pop()

  def test_class_constants_e2e_z3(self):
    """Class-level scalar and type-list constants fold and solve in Z3."""
    schema = {
        'test_Dialect': {
            '!superclasses': ['Dialect'],
            'name': 'test',
            'cppNamespace': '::mlir::test',
        },
        'AnyTensor': {
            '!superclasses': ['Type', 'TypeConstraint', 'TensorOf'],
            'cppClassName': '::mlir::TensorType',
        },
        'SI32': {
            '!superclasses': ['Type', 'BuildableType', 'I', 'SI'],
            'bitwidth': 32,
        },
        'SI32Attr': {
            '!superclasses': ['Attr'],
            'returnType': 'int32_t',
            'storageType': '::mlir::IntegerAttr',
            'valueType': {'def': 'SI32'},
        },
        'test_ClassConstOp': {
            '!superclasses': ['Op'],
            'opDialect': {'def': 'test_Dialect'},
            'arguments': {
                'args': [
                    [{'def': 'AnyTensor'}, 'input'],
                    [{'def': 'SI32Attr'}, 'stride'],
                ]
            },
            'results': {'args': []},
        },
    }
    schema_file = self.create_tempfile(content=json.dumps(schema))
    source = """
import clover

class ClassConstOp(clover.Verifier, test.ClassConstOp):
  ALLOWED_TYPES = [f32, i32]
  INT32_MIN = -(2**31)

  def verify(self):
    assert self.input.type.element_type in self.ALLOWED_TYPES, "unsupported type"
    assert self.stride != self.INT32_MIN, "stride must not be INT32_MIN"
"""
    mlir_str = cloverc_lib.translate_verifier_module(
        ast.parse(source),
        'class_const.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    self.assertNotIn('@INT32_MIN', mlir_str)
    self.assertNotIn('member_name = "INT32_MIN"', mlir_str)
    self.assertNotIn('member_name = "ALLOWED_TYPES"', mlir_str)
    self.assertIn('-2147483648', mlir_str)
    module = ir.Module.parse(mlir_str, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.ClassConstOp')
    members = generator.inputs[0].expr.members
    self._assert_admits(generator, members.stride == 1, z3.sat)
    self._assert_admits(generator, members.stride == -2147483648, z3.unsat)
    f16_meta = z3_types.TypeMetaSort.Float(z3_types.float_format_map['F16'])
    self._assert_admits(
        generator,
        utils.unwrap_value_expr(members.input).members.element_type == f16_meta,
        z3.unsat,
    )

  def test_variadic_tensor_list_unroll_past_length_does_not_hang(self):
    """Bounded loop unrolling over variadic tensors with K > len."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.optional<!clover.list<si64>>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.PackOp",
        members = [
          {name = "values", type = !clover.list<!clover.typeref<tensor>>}
        ]
      } : () -> ()
      func.func @verify_test.PackOp(%arg0: !clover.typeref<test.PackOp>) attributes {clover_base_op = "test.PackOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %values = "clover.get_instance_member"(%arg0) {member_name = "values"} : (!clover.typeref<test.PackOp>) -> !clover.list<!clover.typeref<tensor>>
        %len = "clover.call"(%values) {callee = @len} : (!clover.list<!clover.typeref<tensor>>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        %v0 = "clover.get_element"(%values, %c0) : (!clover.list<!clover.typeref<tensor>>, i64) -> !clover.typeref<tensor>
        %v0_shape = "clover.get_instance_member"(%v0) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%v0_shape) {callee = @len} : (!clover.list<si64>) -> i64
        scf.for %iv = %c0 to %len step %c1 : i64 {
          %t = "clover.get_element"(%values, %iv) : (!clover.list<!clover.typeref<tensor>>, i64) -> !clover.typeref<tensor>
          %shape = "clover.get_instance_member"(%t) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
          %cur_rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
          %rank_eq = "clover.compare"(%cur_rank, %rank) {pred = 0 : i32} : (i64, i64) -> i1
          "clover.assert_"(%rank_eq, %msg) : (i1, !clover.string) -> ()
          scf.for %d = %c0 to %rank step %c1 : i64 {
            %dim_i = "clover.get_element"(%shape, %d) : (!clover.list<si64>, i64) -> si64
            %dim_0 = "clover.get_element"(%v0_shape, %d) : (!clover.list<si64>, i64) -> si64
            %dim_eq = "clover.compare"(%dim_i, %dim_0) {pred = 0 : i32} : (si64, si64) -> i1
            "clover.assert_"(%dim_eq, %msg) : (i1, !clover.string) -> ()
            scf.yield
          } loc("pack_op.clover":12:7)
          scf.yield
        } loc("pack_op.clover":10:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds = {
        b.key: 3
        for b in z3_emitter_lib.list_required_bounds(module, 'test.PackOp')
    }
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.PackOp', bounds=bounds
    )
    members = generator.inputs[0].expr.members
    values = members.values
    tensor_type = generator.name_to_clover_type['tensor']
    assert isinstance(tensor_type, types_mod.StructType)
    opt_shape_sort = domain.get_or_create_sort_for_type(
        generator,
        tensor_type.members['shape'],
    )
    v0_shape = opt_shape_sort.val(values[0].members.shape)
    v1_shape = opt_shape_sort.val(values[1].members.shape)
    query = z3.And(
        z3.Length(values) == 2,
        opt_shape_sort.is_some(values[0].members.shape),
        opt_shape_sort.is_some(values[1].members.shape),
        utils.seq_eq(v0_shape, [2, 3]),
        utils.seq_eq(v1_shape, [2, 3]),
    )
    self._assert_admits(generator, query, z3.sat)

    # Domain constraints must reject invalid shape extents (e.g. negative
    # dim != -1).
    invalid_dim_query = z3.And(
        z3.Length(values) >= 1,
        opt_shape_sort.is_some(values[0].members.shape),
        z3.Length(v0_shape) >= 1,
        v0_shape[0] == -3,
    )
    self._assert_admits(generator, invalid_dim_query, z3.unsat)

    # Dynamic dim (-1) is admitted.
    dynamic_dim_query = z3.And(
        z3.Length(values) == 1,
        opt_shape_sort.is_some(values[0].members.shape),
        z3.Length(v0_shape) == 1,
        v0_shape[0] == clover_utils.DYNAMIC_DIM,
    )
    self._assert_admits(generator, dynamic_dim_query, z3.sat)

  def test_split_op_multi_tensor_shape_consistency(self):
    """Verifies SplitOp (1 input tensor, list of output tensors) with bounded loops."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.optional<!clover.list<si64>>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.SplitOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>},
          {name = "outputs", type = !clover.list<!clover.typeref<tensor>>}
        ]
      } : () -> ()
      func.func @verify_test.SplitOp(%arg0: !clover.typeref<test.SplitOp>) attributes {clover_base_op = "test.SplitOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.SplitOp>) -> !clover.typeref<tensor>
        %outputs = "clover.get_instance_member"(%arg0) {member_name = "outputs"} : (!clover.typeref<test.SplitOp>) -> !clover.list<!clover.typeref<tensor>>
        %in_shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %in_rank = "clover.call"(%in_shape) {callee = @len} : (!clover.list<si64>) -> i64
        %num_outputs = "clover.call"(%outputs) {callee = @len} : (!clover.list<!clover.typeref<tensor>>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %iv = %c0 to %num_outputs step %c1 : i64 {
          %t = "clover.get_element"(%outputs, %iv) : (!clover.list<!clover.typeref<tensor>>, i64) -> !clover.typeref<tensor>
          %out_shape = "clover.get_instance_member"(%t) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
          %out_rank = "clover.call"(%out_shape) {callee = @len} : (!clover.list<si64>) -> i64
          %rank_eq = "clover.compare"(%out_rank, %in_rank) {pred = 0 : i32} : (i64, i64) -> i1
          "clover.assert_"(%rank_eq, %msg) : (i1, !clover.string) -> ()
          scf.yield
        } loc("split_op.clover":10:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds = {
        b.key: 3
        for b in z3_emitter_lib.list_required_bounds(module, 'test.SplitOp')
    }
    bounds['len(input.shape)'] = 3
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.SplitOp', bounds=bounds
    )
    members = generator.inputs[0].expr.members
    outputs = members.outputs
    tensor_type = generator.name_to_clover_type['tensor']
    assert isinstance(tensor_type, types_mod.StructType)
    opt_shape_sort = domain.get_or_create_sort_for_type(
        generator,
        tensor_type.members['shape'],
    )
    in_shape = opt_shape_sort.val(members.input.members.shape)
    out0_shape = opt_shape_sort.val(outputs[0].members.shape)
    query = z3.And(
        z3.Length(outputs) == 2,
        opt_shape_sort.is_some(members.input.members.shape),
        opt_shape_sort.is_some(outputs[0].members.shape),
        utils.seq_eq(in_shape, [4, 6]),
        z3.Length(out0_shape) == 2,
    )
    self._assert_admits(generator, query, z3.sat)

  def test_bounded_sequence_is_quantifier_free(self):
    """Sequence with an asserted length bound emits only quantifier-free constraints."""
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
        sym_name = "test.BoundedOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.BoundedOp(%arg0: !clover.typeref<test.BoundedOp>) attributes {clover_base_op = "test.BoundedOp"} {
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds = {'len(input.shape)': 3}
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.BoundedOp', bounds=bounds
    )

    def _has_quantifier(expr: Any) -> bool:
      if z3.is_quantifier(expr):
        return True
      return any(_has_quantifier(child) for child in expr.children())

    self.assertFalse(
        any(_has_quantifier(a) for a in generator.solver.assertions())
    )

  def test_assert_verifier_invalid_type_raises(self):
    """Non-boolean assert_verifier argument raises ValueError."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [{name = "val", type = si64}]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    with self.assertRaises(ValueError):
      z3_emitter_lib.Z3InputGenerator(
          module, 'test.Op', assert_verifier=cast(Any, 'false')
      )

  def test_assert_verifier_false_records_assertions_in_program_order(self):
    """Verifier assertions are recorded in program order when assert_verifier=False."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "val1", type = si64},
          {name = "val2", type = si64}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %val1 = "clover.get_instance_member"(%arg0) {member_name = "val1"} : (!clover.typeref<test.Op>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %cmp1 = "clover.compare"(%val1, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        "clover.assert_"(%cmp1, %msg) : (i1, !clover.string) -> ()

        %val2 = "clover.get_instance_member"(%arg0) {member_name = "val2"} : (!clover.typeref<test.Op>) -> si64
        %c10 = "clover.literal"() {value = 10 : si64} : () -> si64
        %cmp2 = "clover.compare"(%val2, %c10) {pred = 2 : i32} : (si64, si64) -> i1
        "clover.assert_"(%cmp2, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.Op', assert_verifier=False
    )
    self.assertFalse(generator.assert_verifier)
    self.assertLen(generator.verifier_assertions, 2)
    self.assertLen(generator.assertion_preconditions, 2)
    self.assertEqual(generator.assertion_preconditions, ((), ()))

    # Order check: first assertion compares val1 > 0, second compares val2 < 10.
    v1_assert = generator.verifier_assertions[0]
    v2_assert = generator.verifier_assertions[1]
    self.assertIn('val1', str(v1_assert))
    self.assertIn('val2', str(v2_assert))

  def test_assert_verifier_false_guarded_assert_folds_path_guard(self):
    """Assertions inside conditional blocks fold path guards via Implies."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "flag", type = i1},
          {name = "val", type = si64}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %flag = "clover.get_instance_member"(%arg0) {member_name = "flag"} : (!clover.typeref<test.Op>) -> i1
        %val = "clover.get_instance_member"(%arg0) {member_name = "val"} : (!clover.typeref<test.Op>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %cmp = "clover.compare"(%val, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        scf.if %flag {
          "clover.assert_"(%cmp, %msg) : (i1, !clover.string) -> ()
        }
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.Op', assert_verifier=False
    )
    self.assertLen(generator.verifier_assertions, 1)
    clause = generator.verifier_assertions[0]
    self.assertTrue(z3.is_app_of(clause, z3.Z3_OP_IMPLIES))
    self.assertIn('flag', str(clause.arg(0)))
    self.assertIn('val', str(clause.arg(1)))

  def test_assert_verifier_false_records_element_preconditions(self):
    """Element access bounds preceding an assertion are recorded in assertion_preconditions."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "items", type = !clover.list<si64>}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %items = "clover.get_instance_member"(%arg0) {member_name = "items"} : (!clover.typeref<test.Op>) -> !clover.list<si64>
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %elem = "clover.get_element"(%items, %c0) : (!clover.list<si64>, si64) -> si64
        %c5 = "clover.literal"() {value = 5 : si64} : () -> si64
        %cmp = "clover.compare"(%elem, %c5) {pred = 4 : i32} : (si64, si64) -> i1
        "clover.assert_"(%cmp, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.Op', assert_verifier=False
    )
    self.assertLen(generator.verifier_assertions, 1)
    self.assertLen(generator.assertion_preconditions, 1)
    preconds = generator.assertion_preconditions[0]
    self.assertLen(preconds, 1)
    # The precondition is 0 <= 0 and 0 < Length(items).
    self.assertIn('items', str(preconds[0]))
    self.assertIn('Length', str(preconds[0]))
    # Preconditions are cleared from pending and not on the base solver.
    self.assertNotIn(preconds[0], generator.solver.assertions())

  def test_assert_verifier_false_incremental_preconditions_per_assertion(
      self,
  ):
    """assertion_preconditions[k] contains only bounds between k-1 and k."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "items1", type = !clover.list<si64>},
          {name = "items2", type = !clover.list<si64>}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %items1 = "clover.get_instance_member"(%arg0) {member_name = "items1"} : (!clover.typeref<test.Op>) -> !clover.list<si64>
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %elem1 = "clover.get_element"(%items1, %c0) : (!clover.list<si64>, si64) -> si64
        %c5 = "clover.literal"() {value = 5 : si64} : () -> si64
        %cmp1 = "clover.compare"(%elem1, %c5) {pred = 4 : i32} : (si64, si64) -> i1
        "clover.assert_"(%cmp1, %msg) : (i1, !clover.string) -> ()

        %items2 = "clover.get_instance_member"(%arg0) {member_name = "items2"} : (!clover.typeref<test.Op>) -> !clover.list<si64>
        %elem2 = "clover.get_element"(%items2, %c0) : (!clover.list<si64>, si64) -> si64
        %c10 = "clover.literal"() {value = 10 : si64} : () -> si64
        %cmp2 = "clover.compare"(%elem2, %c10) {pred = 2 : i32} : (si64, si64) -> i1
        "clover.assert_"(%cmp2, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.Op', assert_verifier=False
    )
    self.assertLen(generator.verifier_assertions, 2)
    self.assertLen(generator.assertion_preconditions, 2)

    # Slice 0 contains only items1 bounds:
    pre0 = generator.assertion_preconditions[0]
    self.assertLen(pre0, 1)
    self.assertIn('items1', str(pre0[0]))
    self.assertNotIn('items2', str(pre0[0]))

    # Slice 1 contains ONLY items2 bounds (cleared after assertion 0):
    pre1 = generator.assertion_preconditions[1]
    self.assertLen(pre1, 1)
    self.assertIn('items2', str(pre1[0]))
    self.assertNotIn('items1', str(pre1[0]))

  def test_assert_verifier_false_flushes_trailing_element_bounds_to_solver(
      self,
  ):
    """Element bounds evaluated after the last assertion are asserted on the base solver."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "val", type = si64},
          {name = "items", type = !clover.list<si64>}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %val = "clover.get_instance_member"(%arg0) {member_name = "val"} : (!clover.typeref<test.Op>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %cmp = "clover.compare"(%val, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        "clover.assert_"(%cmp, %msg) : (i1, !clover.string) -> ()

        %items = "clover.get_instance_member"(%arg0) {member_name = "items"} : (!clover.typeref<test.Op>) -> !clover.list<si64>
        %elem = "clover.get_element"(%items, %c0) : (!clover.list<si64>, si64) -> si64
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.Op', assert_verifier=False
    )
    self.assertLen(generator.verifier_assertions, 1)
    # The assert came before the get_element, so assertion_preconditions
    # is empty.
    self.assertEqual(generator.assertion_preconditions, ((),))
    # The trailing bound for %elem (0 < Length(items)) must be present on
    # the base solver.
    items_seq = generator.inputs[0].expr.members.items
    self._assert_admits(generator, z3.Length(items_seq) == 0, z3.unsat)
    self._assert_admits(generator, z3.Length(items_seq) == 1, z3.sat)

  def test_assert_verifier_default_true_maintains_original_behavior(self):
    """Default assert_verifier=True asserts assertions directly on the solver."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "val", type = si64}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %val = "clover.get_instance_member"(%arg0) {member_name = "val"} : (!clover.typeref<test.Op>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %cmp = "clover.compare"(%val, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        "clover.assert_"(%cmp, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.Op')
    self.assertTrue(generator.assert_verifier)
    self.assertEqual(generator.verifier_assertions, ())
    self.assertEqual(generator.assertion_preconditions, ())

    # Assertion is directly enforced on base solver: val <= 0 is unsat.
    val_expr = generator.inputs[0].expr.members.val
    self._assert_admits(generator, val_expr <= 0, z3.unsat)
    self._assert_admits(generator, val_expr > 0, z3.sat)

  def test_assert_verifier_false_base_solver_enforces_domain_and_admits_negation(
      self,
  ):
    """assert_verifier=False admits input violating assertion, while base solver remains sound."""
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.Op",
        members = [
          {name = "items", type = !clover.list<si64>},
          {name = "val", type = si64}
        ]
      } : () -> ()
      func.func @verify_test.Op(%arg0: !clover.typeref<test.Op>) attributes {clover_base_op = "test.Op"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %val = "clover.get_instance_member"(%arg0) {member_name = "val"} : (!clover.typeref<test.Op>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %cmp = "clover.compare"(%val, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        "clover.assert_"(%cmp, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.Op', assert_verifier=False
    )
    val_expr = generator.inputs[0].expr.members.val
    items_seq = generator.inputs[0].expr.members.items

    # Base solver does not enforce val > 0, so val <= 0 is sat.
    self._assert_admits(generator, val_expr <= 0, z3.sat)

    # But base solver still enforces structural domain constraints
    # (e.g. list length >= 0).
    self._assert_admits(generator, z3.Length(items_seq) < 0, z3.unsat)

    # Negative sampling conjunction: base solver + preconditions +
    # Not(assertion) is sat.
    neg_solver = z3.Solver()
    for clause in generator.solver.assertions():
      neg_solver.add(clause)
    for precond in generator.assertion_preconditions[0]:
      neg_solver.add(precond)
    neg_solver.add(z3.Not(generator.verifier_assertions[0]))
    self.assertEqual(self._check(neg_solver), z3.sat)
    model = neg_solver.model()
    val_sampled = model.eval(val_expr).as_long()
    self.assertLessEqual(val_sampled, 0)


if __name__ == '__main__':
  absltest.main()
