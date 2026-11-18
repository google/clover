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

"""Unit tests for Z3 emitter loop unrolling and loop bounds."""

from absl.testing import absltest
from clover.z3_emitter import bounds as z3_bounds
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3


class Z3EmitterLoopsTest(z3_emitter_test_lib.Z3EmitterTestBase):

  def _carried_loop_module(
      self, *, min_rank: int = 2, broken_body: bool = False
  ) -> ir.Module:
    """Returns a `test.CarriedLoopOp` module with a carried `scf.for` loop."""
    body_target = 99 if broken_body else 1
    mlir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = !clover.list<si64>}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.CarriedLoopOp",
        members = [
          {{name = "input", type = !clover.typeref<tensor>}}
        ]
      }} : () -> ()
      func.func @verify_test.CarriedLoopOp(%arg0: !clover.typeref<test.CarriedLoopOp>) attributes {{clover_base_op = "test.CarriedLoopOp"}} {{
        %msg = "clover.literal"() {{value = "err"}} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {{member_name = "input"}} : (!clover.typeref<test.CarriedLoopOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {{member_name = "shape"}} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %len = "clover.call"(%shape) {{callee = @len}} : (!clover.list<si64>) -> i64
        %min_r = "clover.literal"() {{value = {min_rank} : i64}} : () -> i64
        %ge_min = "clover.compare"(%len, %min_r) {{pred = 5 : i32}} : (i64, i64) -> i1
        "clover.assert_"(%ge_min, %msg) : (i1, !clover.string) -> ()
        %c0 = "clover.literal"() {{value = 0 : i64}} : () -> i64
        %c1 = "clover.literal"() {{value = 1 : i64}} : () -> i64
        %true = "clover.literal"() {{value = 1 : i1}} : () -> i1
        %res = scf.for %iv = %c0 to %len step %c1 iter_args(%acc = %true) -> (i1) : i64 {{
          %dim = "clover.get_element"(%shape, %iv) : (!clover.list<si64>, i64) -> si64
          %one = "clover.literal"() {{value = 1 : si64}} : () -> si64
          %is_one = "clover.compare"(%dim, %one) {{pred = 0 : i32}} : (si64, si64) -> i1
          "clover.assert_"(%is_one, %msg) : (i1, !clover.string) -> ()
          %target = "clover.literal"() {{value = {body_target} : si64}} : () -> si64
          %matches = "clover.compare"(%dim, %target) {{pred = 0 : i32}} : (si64, si64) -> i1
          %next_acc = "clover.binop"(%acc, %matches) {{kind = 11 : i32}} : (i1, i1) -> i1
          scf.yield %next_acc : i1
        }} loc("carried_loop.clover":18:5)
        "clover.assert_"(%res, %msg) : (i1, !clover.string) -> ()
        func.return
      }}
    }}
    """
    return ir.Module.parse(mlir_text, context=self.ctx)

  def _multi_loop_module(self) -> ir.Module:
    """Returns a `test.MultiLoopOp` module with three distinct runtime loops."""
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
        sym_name = "test.MultiLoopOp",
        members = [
          {name = "axis", type = i64},
          {name = "block_size", type = !clover.list<i32>},
          {name = "extra", type = i64},
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.MultiLoopOp(%arg0: !clover.typeref<test.MultiLoopOp>) attributes {clover_base_op = "test.MultiLoopOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.MultiLoopOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %shape_len = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %iv0 = %c0 to %shape_len step %c1 : i64 {
          %dim = "clover.get_element"(%shape, %iv0) : (!clover.list<si64>, i64) -> si64
          %zero_si64 = "clover.literal"() {value = 0 : si64} : () -> si64
          %pos = "clover.compare"(%dim, %zero_si64) {pred = 4 : i32} : (si64, si64) -> i1
          "clover.assert_"(%pos, %msg) : (i1, !clover.string) -> ()
        } loc("multi_loop.clover":12:5)

        %bs = "clover.get_instance_member"(%arg0) {member_name = "block_size"} : (!clover.typeref<test.MultiLoopOp>) -> !clover.list<i32>
        %bs_len = "clover.call"(%bs) {callee = @len} : (!clover.list<i32>) -> i64
        scf.for %iv1 = %c0 to %bs_len step %c1 : i64 {
          %elem = "clover.get_element"(%bs, %iv1) : (!clover.list<i32>, i64) -> i32
          %zero_i32 = "clover.literal"() {value = 0 : i32} : () -> i32
          %pos_bs = "clover.compare"(%elem, %zero_i32) {pred = 4 : i32} : (i32, i32) -> i1
          "clover.assert_"(%pos_bs, %msg) : (i1, !clover.string) -> ()
        } loc("multi_loop.clover":24:5)

        %axis = "clover.get_instance_member"(%arg0) {member_name = "axis"} : (!clover.typeref<test.MultiLoopOp>) -> i64
        %extra = "clover.get_instance_member"(%arg0) {member_name = "extra"} : (!clover.typeref<test.MultiLoopOp>) -> i64
        %combined = "clover.binop"(%axis, %extra) {kind = 0 : i32} : (i64, i64) -> i64
        scf.for %iv2 = %c0 to %combined step %c1 : i64 {
          %non_neg = "clover.compare"(%iv2, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%non_neg, %msg) : (i1, !clover.string) -> ()
        } loc("prelu.clover":42:5)
        func.return
      }
    }
    """
    return ir.Module.parse(mlir_text, context=self.ctx)

  def test_scf_for_carried_loop_generates_satisfying_samples(self):
    """A verifier with a carried `scf.for` loop yields satisfying samples."""
    module = self._carried_loop_module(min_rank=2, broken_body=False)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.CarriedLoopOp', bounds={'len(input.shape)': 3}
    )
    sample = generator.next()
    self.assertRegex(sample, r'shape=\[(1, 1|1, 1, 1)\]')

  def test_scf_for_broken_body_rejected(self):
    """A loop body with contradictory carried/asserted conditions is unsat."""
    module = self._carried_loop_module(min_rank=1, broken_body=True)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.CarriedLoopOp', bounds={'len(input.shape)': 3}
    )
    self.assertEqual(self._check(generator.solver), z3.unsat)
    with self.assertRaises(StopIteration):
      generator.next()

  def test_scf_for_bound_smaller_than_valid_rank_produces_no_sample(self):
    """When `K` is smaller than the minimum valid rank, no sample is produced."""
    module = self._carried_loop_module(min_rank=4, broken_body=False)
    small_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.CarriedLoopOp', bounds={'len(input.shape)': 2}
    )
    self.assertEqual(self._check(small_gen.solver), z3.unsat)
    with self.assertRaises(StopIteration):
      small_gen.next()

    sufficient_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.CarriedLoopOp', bounds={'len(input.shape)': 4}
    )
    sample = sufficient_gen.next()
    self.assertIn('shape=[1, 1, 1, 1]', sample)

  def test_scf_for_missing_bounds_error_lists_all_missing_with_meanings(self):
    """Omitting required loop bounds raises ValueError listing all of them."""
    module = self._multi_loop_module()
    with self.assertRaises(ValueError) as cm:
      z3_emitter_lib.Z3InputGenerator(module, 'test.MultiLoopOp')
    msg = str(cm.exception)
    self.assertIn('Missing required Z3 loop bound(s) for test.MultiLoopOp', msg)
    self.assertIn('key: len(input.shape)', msg)
    self.assertIn('meaning: rank of `input` (tensor)', msg)
    self.assertIn('location: multi_loop.clover:12', msg)
    self.assertIn("example: --z3_bound='len(input.shape)=4'", msg)
    self.assertIn('key: len(block_size)', msg)
    self.assertIn('meaning: length of `block_size` (list<i32>)', msg)
    self.assertIn('location: multi_loop.clover:24', msg)
    self.assertIn("example: --z3_bound='len(block_size)=4'", msg)
    self.assertIn('key: prelu:42', msg)
    self.assertIn(
        'meaning: trip count of loop at prelu.clover:42 (depends on `axis`'
        ' (i64), `extra` (i64); not traceable to a single input)',
        msg,
    )
    self.assertIn('location: prelu.clover:42', msg)
    self.assertIn("example: --z3_bound='prelu:42=4'", msg)

  def test_scf_for_non_positive_or_symbolic_step_raises_value_error(self):
    """Non-positive or symbolic `scf.for` step raises ValueError."""
    for bad_step_ir in (
        '%step = "clover.literal"() {value = 0 : i64} : () -> i64',
        '%step = "clover.literal"() {value = -2 : i64} : () -> i64',
        (
            '%step = "clover.get_instance_member"(%arg0)'
            ' {member_name = "n"} : (!clover.typeref<test.StepOp>) -> i64'
        ),
    ):
      with self.subTest(bad_step_ir=bad_step_ir):
        mlir_text = f"""
        module {{
          "clover.declare_struct"() {{
            sym_name = "test.StepOp",
            members = [{{name = "n", type = i64}}]
          }} : () -> ()
          func.func @verify_test.StepOp(%arg0: !clover.typeref<test.StepOp>) attributes {{clover_base_op = "test.StepOp"}} {{
            %n = "clover.get_instance_member"(%arg0) {{member_name = "n"}} : (!clover.typeref<test.StepOp>) -> i64
            %c0 = "clover.literal"() {{value = 0 : i64}} : () -> i64
            {bad_step_ir}
            scf.for %iv = %c0 to %n step %step : i64 {{
            }} loc("step.clover":10:5)
            func.return
          }}
        }}
        """
        module = ir.Module.parse(mlir_text, context=self.ctx)
        with self.assertRaisesRegex(
            (ValueError, RuntimeError),
            r'scf\.for step in Z3 emitter must be a positive integer constant',
        ):
          z3_emitter_lib.Z3InputGenerator(
              module, 'test.StepOp', bounds={'n': 4}
          )

  def test_scf_for_step_greater_than_one_and_zero_bound(self):
    """Verifies `step > 1` trip-count ceiling and `unroll_limit == 0` dry run."""
    # 1. `step == 2` over `0..len(shape)` visits only even indices (0 and 2 when
    # rank == 3) and requires at most `ceil(rank / 2) <= rank` iterations.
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
        sym_name = "test.StepTwoOp",
        members = [{name = "input", type = !clover.typeref<tensor>}]
      } : () -> ()
      func.func @verify_test.StepTwoOp(%arg0: !clover.typeref<test.StepTwoOp>) attributes {clover_base_op = "test.StepTwoOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.StepTwoOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %len = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c2 = "clover.literal"() {value = 2 : i64} : () -> i64
        scf.for %iv = %c0 to %len step %c2 : i64 {
          %dim = "clover.get_element"(%shape, %iv) : (!clover.list<si64>, i64) -> si64
          %seven = "clover.literal"() {value = 7 : si64} : () -> si64
          %is_seven = "clover.compare"(%dim, %seven) {pred = 0 : i32} : (si64, si64) -> i1
          "clover.assert_"(%is_seven, %msg) : (i1, !clover.string) -> ()
        } loc("step_two.clover":12:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.StepTwoOp', bounds={'len(input.shape)': 3}
    )
    in_shape = generator.inputs[0].expr.members.input.members.shape
    # At rank 3, even indices 0 and 2 must be 7, while odd index 1 is free.
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(in_shape) == 3,
            in_shape[0] == 7,
            in_shape[1] == 5,
            in_shape[2] == 7,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(z3.Length(in_shape) == 3, in_shape[2] == 5),
        z3.unsat,
    )

    # 2. `bounds={'len(input.shape)': 0}` suppresses body assertions (`shape[0]`
    # in-bounds check and `dim == 7`) during dry-run traversal so rank 0 (`[]`)
    # remains satisfiable.
    zero_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.StepTwoOp', bounds={'len(input.shape)': 0}
    )
    self.assertIn('shape=[]', zero_gen.next())

  def test_list_required_bounds_standalone_report(self):
    """`list_required_bounds` and `format_required_bounds_report` list all loops."""
    module = self._multi_loop_module()
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.MultiLoopOp'
    )
    self.assertEqual(
        bounds_list,
        [
            z3_bounds.RequiredBound(
                key='len(input.shape)',
                meaning='rank of `input` (tensor)',
                location='multi_loop.clover:12',
                example_flag="--z3_bound='len(input.shape)=4'",
            ),
            z3_bounds.RequiredBound(
                key='len(block_size)',
                meaning='length of `block_size` (list<i32>)',
                location='multi_loop.clover:24',
                example_flag="--z3_bound='len(block_size)=4'",
            ),
            z3_bounds.RequiredBound(
                key='prelu:42',
                meaning=(
                    'trip count of loop at prelu.clover:42 (depends on `axis`'
                    ' (i64), `extra` (i64); not traceable to a single input)'
                ),
                location='prelu.clover:42',
                example_flag="--z3_bound='prelu:42=4'",
            ),
        ],
    )
    report = z3_bounds.format_required_bounds_report(
        bounds_list, op_name='test.MultiLoopOp'
    )
    self.assertIn('Required Z3 loop bound(s) for test.MultiLoopOp:', report)
    self.assertIn('key: prelu:42', report)
    self.assertIn('bounds={"prelu:42": 4}', report)

    # Also verify that supplying all three bounds allows sample generation.
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.MultiLoopOp',
        bounds={'len(input.shape)': 2, 'len(block_size)': 2, 'prelu:42': 3},
    )
    sample = generator.next()
    self.assertIn('test.MultiLoopOp(', sample)

  def test_scf_for_in_helper_called_on_multiple_operands(self):
    """A helper with `scf.for` called on `a` and `b` reports both `len(a.shape)` and `len(b.shape)`."""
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
        sym_name = "test.HelperLoopOp",
        members = [
          {name = "a", type = !clover.typeref<tensor>},
          {name = "b", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @all_dims_one(%t: !clover.typeref<tensor>) -> i1 {
        %shape = "clover.get_instance_member"(%t) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %len = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        %true = "clover.literal"() {value = 1 : i1} : () -> i1
        %res = scf.for %iv = %c0 to %len step %c1 iter_args(%acc = %true) -> (i1) : i64 {
          %dim = "clover.get_element"(%shape, %iv) : (!clover.list<si64>, i64) -> si64
          %one = "clover.literal"() {value = 1 : si64} : () -> si64
          %is_one = "clover.compare"(%dim, %one) {pred = 0 : i32} : (si64, si64) -> i1
          %next_acc = "clover.binop"(%acc, %is_one) {kind = 11 : i32} : (i1, i1) -> i1
          scf.yield %next_acc : i1
        } loc("helper_loop.clover":10:5)
        func.return %res : i1
      }
      func.func @verify_test.HelperLoopOp(%arg0: !clover.typeref<test.HelperLoopOp>) attributes {clover_base_op = "test.HelperLoopOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.HelperLoopOp>) -> !clover.typeref<tensor>
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.HelperLoopOp>) -> !clover.typeref<tensor>
        %a_ok = "clover.call"(%a) {callee = @all_dims_one} : (!clover.typeref<tensor>) -> i1
        "clover.assert_"(%a_ok, %msg) : (i1, !clover.string) -> ()
        %b_ok = "clover.call"(%b) {callee = @all_dims_one} : (!clover.typeref<tensor>) -> i1
        "clover.assert_"(%b_ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.HelperLoopOp'
    )
    self.assertEqual(
        [b.key for b in bounds_list], ['len(a.shape)', 'len(b.shape)']
    )
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.HelperLoopOp',
        bounds={'len(a.shape)': 2, 'len(b.shape)': 3},
    )
    a_shape = generator.inputs[0].expr.members.a.members.shape
    b_shape = generator.inputs[0].expr.members.b.members.shape
    self._assert_admits(
        generator,
        z3.And(z3.Length(a_shape) == 2, z3.Length(b_shape) == 3),
        z3.sat,
    )
    self._assert_admits(generator, z3.Length(a_shape) == 3, z3.unsat)

  def test_scf_for_input_bound_implication_and_unknown_location_ordinals(self):
    """Tests `trip_count <= K` proof for input keys and `<stem>:0#N` ordinals."""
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
        sym_name = "test.ImplicationOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>},
          {name = "n", type = i64}
        ]
      } : () -> ()
      func.func @verify_test.ImplicationOp(%arg0: !clover.typeref<test.ImplicationOp>) attributes {clover_base_op = "test.ImplicationOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.ImplicationOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %n = "clover.get_instance_member"(%arg0) {member_name = "n"} : (!clover.typeref<test.ImplicationOp>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64

        // 1. `range(n)` has trip_count <= n, so `n <= K` implies `trip_count <= K` -> keyed by `n`.
        scf.for %iv0 = %c0 to %n step %c1 : i64 {
          %ge0 = "clover.compare"(%iv0, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
        } loc("imp.clover":10:5)

        // 2. `range(len(input.shape) + 1)` has trip_count = rank + 1, so `rank <= K` does NOT imply `trip_count <= K` -> location key.
        %rank_plus_1 = "clover.binop"(%rank, %c1) {kind = 0 : i32} : (i64, i64) -> i64
        scf.for %iv1 = %c0 to %rank_plus_1 step %c1 : i64 {
          %ge0 = "clover.compare"(%iv1, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
        } loc(unknown)

        // 3. `range(n + 1)` has trip_count = max(n + 1, 0), so `n <= K` does NOT imply `trip_count <= K` -> second unknown-loc ordinal key.
        %n_plus_1 = "clover.binop"(%n, %c1) {kind = 0 : i32} : (i64, i64) -> i64
        scf.for %iv2 = %c0 to %n_plus_1 step %c1 : i64 {
          %ge0 = "clover.compare"(%iv2, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
        } loc(unknown)

        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.ImplicationOp'
    )
    self.assertEqual(
        [b.key for b in bounds_list],
        ['n', 'implication:0#1', 'implication:0#2'],
    )
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.ImplicationOp',
        bounds={'n': 3, 'implication:0#1': 4, 'implication:0#2': 4},
    )
    op = generator.inputs[0].expr
    in_shape = op.members.input.members.shape
    # Because loop 2 is keyed by `implication:0#1 = 4` (not `len(input.shape)`),
    # `rank == 3` (`trip_count == 4 <= 4`) is admitted and `rank == 4` fails.
    self._assert_admits(generator, z3.Length(in_shape) == 3, z3.sat)
    self._assert_admits(generator, z3.Length(in_shape) == 4, z3.unsat)
    # `n == 3` is admitted (`n <= 3` and `n + 1 <= 4`); `n == 4` is rejected.
    self._assert_admits(generator, op.members.n == 3, z3.sat)
    self._assert_admits(generator, op.members.n == 4, z3.unsat)

  def test_scf_for_input_bound_implication_ignores_unsat_ambient_assertions(
      self,
  ):
    """Unsat earlier assertions do not vacuously make `rank + 1 <= K` true."""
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
        sym_name = "test.UnsatImplicationOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.UnsatImplicationOp(%arg0: !clover.typeref<test.UnsatImplicationOp>) attributes {clover_base_op = "test.UnsatImplicationOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %false = "clover.literal"() {value = 0 : i1} : () -> i1
        "clover.assert_"(%false, %msg) : (i1, !clover.string) -> ()
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.UnsatImplicationOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        %rank_plus_1 = "clover.binop"(%rank, %c1) {kind = 0 : i32} : (i64, i64) -> i64
        scf.for %iv = %c0 to %rank_plus_1 step %c1 : i64 {
          %ge0 = "clover.compare"(%iv, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
        } loc("unsat_imp.clover":12:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.UnsatImplicationOp'
    )
    self.assertEqual([b.key for b in bounds_list], ['unsat_imp:12'])

  def test_inner_loop_bounded_by_outer_iv_gets_location_key(self):
    """Inner loop for j in range(i) resolves to input key."""
    # (a) When inner loop is bounded by `range(i)`, it resolves to
    # `len(input.shape)` without location keys.
    mlir_text_implied = """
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
        sym_name = "test.NestedIvOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.NestedIvOp(%arg0: !clover.typeref<test.NestedIvOp>) attributes {clover_base_op = "test.NestedIvOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.NestedIvOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %i = %c0 to %rank step %c1 : i64 {
          scf.for %j = %c0 to %i step %c1 : i64 {
            %ge0 = "clover.compare"(%j, %c0) {pred = 5 : i32} : (i64, i64) -> i1
            "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
          } loc("nested_iv.clover":14:7)
          scf.for %u = %c0 to %i step %c1 : i64 {
            %ge0 = "clover.compare"(%u, %c0) {pred = 5 : i32} : (i64, i64) -> i1
            "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
          } loc(unknown)
        } loc("nested_iv.clover":12:5)
        func.return
      }
    }
    """
    module_implied = ir.Module.parse(mlir_text_implied, context=self.ctx)
    bounds_implied = z3_emitter_lib.list_required_bounds(
        module_implied, 'test.NestedIvOp'
    )
    self.assertEqual([b.key for b in bounds_implied], ['len(input.shape)'])
    gen_implied = z3_emitter_lib.Z3InputGenerator(
        module_implied,
        'test.NestedIvOp',
        bounds={'len(input.shape)': 2},
    )
    self.assertEqual(self._check(gen_implied.solver), z3.sat)

    # (b) When inner loop is bounded by `range(i + 2)`, it is not implied by
    # `len(input.shape) <= K` and gets location keys.
    mlir_text_unimplied = """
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
        sym_name = "test.NestedIvOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.NestedIvOp(%arg0: !clover.typeref<test.NestedIvOp>) attributes {clover_base_op = "test.NestedIvOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.NestedIvOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        %c2 = "clover.literal"() {value = 2 : i64} : () -> i64
        scf.for %i = %c0 to %rank step %c1 : i64 {
          %i2 = "clover.binop"(%i, %c2) {kind = 0 : i32} : (i64, i64) -> i64
          scf.for %j = %c0 to %i2 step %c1 : i64 {
            %ge0 = "clover.compare"(%j, %c0) {pred = 5 : i32} : (i64, i64) -> i1
            "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
          } loc("nested_iv.clover":14:7)
          scf.for %u = %c0 to %i2 step %c1 : i64 {
            %ge0 = "clover.compare"(%u, %c0) {pred = 5 : i32} : (i64, i64) -> i1
            "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
          } loc(unknown)
        } loc("nested_iv.clover":12:5)
        func.return
      }
    }
    """
    module_unimplied = ir.Module.parse(mlir_text_unimplied, context=self.ctx)
    bounds_unimplied = z3_emitter_lib.list_required_bounds(
        module_unimplied, 'test.NestedIvOp'
    )
    self.assertEqual(
        [b.key for b in bounds_unimplied],
        ['len(input.shape)', 'nested_iv:14', 'nestediv:0#1'],
    )
    gen_unimplied = z3_emitter_lib.Z3InputGenerator(
        module_unimplied,
        'test.NestedIvOp',
        bounds={'len(input.shape)': 2, 'nested_iv:14': 4, 'nestediv:0#1': 4},
    )
    self.assertEqual(self._check(gen_unimplied.solver), z3.sat)

  def test_inner_loop_bounded_by_outer_iv_through_helper_gets_location_key(
      self,
  ):
    """Inner loop through helper resolves to input key with `i`, gets location keys with `i + 2`."""
    # (a) When called with `i`, helper loops resolve to `len(input.shape)`.
    mlir_text_implied = """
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
        sym_name = "test.NestedHelperIvOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @identity_idx(%x: i64) -> i64 {
        func.return %x : i64
      }
      func.func @forward_idx(%y: i64) -> i64 {
        %res = "clover.call"(%y) {callee = @identity_idx} : (i64) -> i64
        func.return %res : i64
      }
      func.func @loop_in_helper(%n: i64) -> i1 {
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        %true = "clover.literal"() {value = 1 : i1} : () -> i1
        %ok = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
          %ge0 = "clover.compare"(%k, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          %next = "clover.binop"(%acc, %ge0) {kind = 11 : i32} : (i1, i1) -> i1
          scf.yield %next : i1
        } loc("nested_helper_iv.clover":12:5)
        func.return %ok : i1
      }
      func.func @verify_test.NestedHelperIvOp(%arg0: !clover.typeref<test.NestedHelperIvOp>) attributes {clover_base_op = "test.NestedHelperIvOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.NestedHelperIvOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %i = %c0 to %rank step %c1 : i64 {
          %ub = "clover.call"(%i) {callee = @forward_idx} : (i64) -> i64
          scf.for %j = %c0 to %ub step %c1 : i64 {
            %ge0 = "clover.compare"(%j, %c0) {pred = 5 : i32} : (i64, i64) -> i1
            "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
          } loc("nested_helper_iv.clover":18:7)
          %helper_ok = "clover.call"(%i) {callee = @loop_in_helper} : (i64) -> i1
          "clover.assert_"(%helper_ok, %msg) : (i1, !clover.string) -> ()
        } loc("nested_helper_iv.clover":15:5)
        func.return
      }
    }
    """
    module_implied = ir.Module.parse(mlir_text_implied, context=self.ctx)
    bounds_implied = z3_emitter_lib.list_required_bounds(
        module_implied, 'test.NestedHelperIvOp'
    )
    self.assertEqual([b.key for b in bounds_implied], ['len(input.shape)'])
    gen_implied = z3_emitter_lib.Z3InputGenerator(
        module_implied,
        'test.NestedHelperIvOp',
        bounds={'len(input.shape)': 2},
    )
    self.assertEqual(self._check(gen_implied.solver), z3.sat)

    # (b) When called with `i + 2`, helper loops are not implied and get
    # location keys.
    mlir_text_unimplied = """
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
        sym_name = "test.NestedHelperIvOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @identity_idx(%x: i64) -> i64 {
        func.return %x : i64
      }
      func.func @forward_idx(%y: i64) -> i64 {
        %res = "clover.call"(%y) {callee = @identity_idx} : (i64) -> i64
        func.return %res : i64
      }
      func.func @loop_in_helper(%n: i64) -> i1 {
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        %true = "clover.literal"() {value = 1 : i1} : () -> i1
        %ok = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
          %ge0 = "clover.compare"(%k, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          %next = "clover.binop"(%acc, %ge0) {kind = 11 : i32} : (i1, i1) -> i1
          scf.yield %next : i1
        } loc("nested_helper_iv.clover":12:5)
        func.return %ok : i1
      }
      func.func @verify_test.NestedHelperIvOp(%arg0: !clover.typeref<test.NestedHelperIvOp>) attributes {clover_base_op = "test.NestedHelperIvOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.NestedHelperIvOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        %c2 = "clover.literal"() {value = 2 : i64} : () -> i64
        scf.for %i = %c0 to %rank step %c1 : i64 {
          %i2 = "clover.binop"(%i, %c2) {kind = 0 : i32} : (i64, i64) -> i64
          %ub = "clover.call"(%i2) {callee = @forward_idx} : (i64) -> i64
          scf.for %j = %c0 to %ub step %c1 : i64 {
            %ge0 = "clover.compare"(%j, %c0) {pred = 5 : i32} : (i64, i64) -> i1
            "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
          } loc("nested_helper_iv.clover":18:7)
          %helper_ok = "clover.call"(%i2) {callee = @loop_in_helper} : (i64) -> i1
          "clover.assert_"(%helper_ok, %msg) : (i1, !clover.string) -> ()
        } loc("nested_helper_iv.clover":15:5)
        func.return
      }
    }
    """
    module_unimplied = ir.Module.parse(mlir_text_unimplied, context=self.ctx)
    bounds_unimplied = z3_emitter_lib.list_required_bounds(
        module_unimplied, 'test.NestedHelperIvOp'
    )
    self.assertEqual(
        [b.key for b in bounds_unimplied],
        ['len(input.shape)', 'nested_helper_iv:18', 'nested_helper_iv:12'],
    )
    gen_unimplied = z3_emitter_lib.Z3InputGenerator(
        module_unimplied,
        'test.NestedHelperIvOp',
        bounds={
            'len(input.shape)': 2,
            'nested_helper_iv:18': 4,
            'nested_helper_iv:12': 4,
        },
    )
    self.assertEqual(self._check(gen_unimplied.solver), z3.sat)

  def test_loop_bounded_by_looping_helper_result_gets_location_key(self):
    """`n = count_ones(t); for k in range(n)` gets a location key for the second loop."""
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
        sym_name = "test.LoopingHelperBoundOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @count_ones(%t: !clover.typeref<tensor>) -> i64 {
        %shape = "clover.get_instance_member"(%t) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        %count = scf.for %iv = %c0 to %rank step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
          %dim = "clover.get_element"(%shape, %iv) : (!clover.list<si64>, i64) -> si64
          %one = "clover.literal"() {value = 1 : si64} : () -> si64
          %is_one = "clover.compare"(%dim, %one) {pred = 0 : i32} : (si64, si64) -> i1
          %inc = "clover.binop"(%acc, %c1) {kind = 0 : i32} : (i64, i64) -> i64
          %next = "scf.if"(%is_one) ({
            "scf.yield"(%inc) : (i64) -> ()
          }, {
            "scf.yield"(%acc) : (i64) -> ()
          }) : (i1) -> i64
          scf.yield %next : i64
        } loc("looping_helper.clover":10:5)
        func.return %count : i64
      }
      func.func @verify_test.LoopingHelperBoundOp(%arg0: !clover.typeref<test.LoopingHelperBoundOp>) attributes {clover_base_op = "test.LoopingHelperBoundOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.LoopingHelperBoundOp>) -> !clover.typeref<tensor>
        %n = "clover.call"(%input) {callee = @count_ones} : (!clover.typeref<tensor>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %k = %c0 to %n step %c1 : i64 {
          %ge0 = "clover.compare"(%k, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
        } loc("looping_helper.clover":25:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.LoopingHelperBoundOp'
    )
    self.assertEqual(
        [b.key for b in bounds_list],
        ['len(input.shape)', 'looping_helper:25'],
    )
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.LoopingHelperBoundOp',
        bounds={'len(input.shape)': 2, 'looping_helper:25': 2},
    )
    self.assertEqual(self._check(generator.solver), z3.sat)

  def test_loop_bounded_by_non_looping_helper_is_input_keyed(self):
    """`n = rank_of(t)` (no loop in `rank_of`) is input-keyed as `len(input.shape)`."""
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
        sym_name = "test.NonLoopingHelperBoundOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @rank_of(%t: !clover.typeref<tensor>) -> i64 {
        %shape = "clover.get_instance_member"(%t) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        func.return %rank : i64
      }
      func.func @verify_test.NonLoopingHelperBoundOp(%arg0: !clover.typeref<test.NonLoopingHelperBoundOp>) attributes {clover_base_op = "test.NonLoopingHelperBoundOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.NonLoopingHelperBoundOp>) -> !clover.typeref<tensor>
        %n = "clover.call"(%input) {callee = @rank_of} : (!clover.typeref<tensor>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %k = %c0 to %n step %c1 : i64 {
          %ge0 = "clover.compare"(%k, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
        } loc("non_looping_helper.clover":15:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.NonLoopingHelperBoundOp'
    )
    self.assertEqual([b.key for b in bounds_list], ['len(input.shape)'])
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.NonLoopingHelperBoundOp',
        bounds={'len(input.shape)': 2},
    )
    self.assertEqual(self._check(generator.solver), z3.sat)

  def test_inner_loop_bounded_by_scf_if_with_loop_dependent_cond_gets_location_key(
      self,
  ):
    """Loop whose end value is an `scf.if` result with outer-IV condition gets a location key."""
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
        sym_name = "test.ScfIfCondIvOp",
        members = [
          {name = "input", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.ScfIfCondIvOp(%arg0: !clover.typeref<test.ScfIfCondIvOp>) attributes {clover_base_op = "test.ScfIfCondIvOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.ScfIfCondIvOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %rank = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %i = %c0 to %rank step %c1 : i64 {
          %is_zero = "clover.compare"(%i, %c0) {pred = 0 : i32} : (i64, i64) -> i1
          %ub = "scf.if"(%is_zero) ({
            "scf.yield"(%c0) : (i64) -> ()
          }, {
            "scf.yield"(%rank) : (i64) -> ()
          }) : (i1) -> i64
          scf.for %j = %c0 to %ub step %c1 : i64 {
            %ge0 = "clover.compare"(%j, %c0) {pred = 5 : i32} : (i64, i64) -> i1
            "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
          } loc("scf_if_cond_iv.clover":20:7)
        } loc("scf_if_cond_iv.clover":12:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.ScfIfCondIvOp'
    )
    self.assertEqual(
        [b.key for b in bounds_list], ['len(input.shape)', 'scf_if_cond_iv:20']
    )
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.ScfIfCondIvOp',
        bounds={'len(input.shape)': 2, 'scf_if_cond_iv:20': 2},
    )
    self.assertEqual(self._check(generator.solver), z3.sat)

  def _reduction_loop_module(
      self,
      *,
      kind: str,
      exact_rank: int,
      first_dim: int | None = None,
  ) -> ir.Module:
    """Returns a `test.ReductionOp` module for `all()` or `any()` over `shape`."""
    init_bit = 1 if kind == 'all' else 0
    binop_kind = 11 if kind == 'all' else 12
    first_dim_check = ''
    if first_dim is not None:
      first_dim_check = f"""
        %d0 = "clover.get_element"(%shape, %c0) : (!clover.list<si64>, i64) -> si64
        %want_d0 = "clover.literal"() {{value = {first_dim} : si64}} : () -> si64
        %d0_ok = "clover.compare"(%d0, %want_d0) {{pred = 0 : i32}} : (si64, si64) -> i1
        "clover.assert_"(%d0_ok, %msg) : (i1, !clover.string) -> ()
      """
    mlir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = !clover.list<si64>}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.ReductionOp",
        members = [
          {{name = "input", type = !clover.typeref<tensor>}}
        ]
      }} : () -> ()
      func.func @verify_test.ReductionOp(%arg0: !clover.typeref<test.ReductionOp>) attributes {{clover_base_op = "test.ReductionOp"}} {{
        %msg = "clover.literal"() {{value = "err"}} : () -> !clover.string
        %input = "clover.get_instance_member"(%arg0) {{member_name = "input"}} : (!clover.typeref<test.ReductionOp>) -> !clover.typeref<tensor>
        %shape = "clover.get_instance_member"(%input) {{member_name = "shape"}} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %len = "clover.call"(%shape) {{callee = @len}} : (!clover.list<si64>) -> i64
        %want_r = "clover.literal"() {{value = {exact_rank} : i64}} : () -> i64
        %eq_r = "clover.compare"(%len, %want_r) {{pred = 0 : i32}} : (i64, i64) -> i1
        "clover.assert_"(%eq_r, %msg) : (i1, !clover.string) -> ()
        %c0 = "clover.literal"() {{value = 0 : i64}} : () -> i64
        %c1 = "clover.literal"() {{value = 1 : i64}} : () -> i64
        {first_dim_check}
        %init = "clover.literal"() {{value = {init_bit} : i1}} : () -> i1
        %res = scf.for %iv = %c0 to %len step %c1 iter_args(%acc = %init) -> (i1) : i64 {{
          %dim = "clover.get_element"(%shape, %iv) : (!clover.list<si64>, i64) -> si64
          %one = "clover.literal"() {{value = 1 : si64}} : () -> si64
          %is_one = "clover.compare"(%dim, %one) {{pred = 0 : i32}} : (si64, si64) -> i1
          %next_acc = "clover.binop"(%acc, %is_one) {{kind = {binop_kind} : i32}} : (i1, i1) -> i1
          scf.yield %next_acc : i1
        }} loc("reduction.clover":10:5)
        "clover.assert_"(%res, %msg) : (i1, !clover.string) -> ()
        func.return
      }}
    }}
    """
    return ir.Module.parse(mlir_text, context=self.ctx)

  def test_all_and_any_reduction_empty_single_and_failing_sequences(self):
    """Verifies `all()` and `any()` over empty, single-element, and failing sequences."""
    # Empty sequence (rank 0): `all` is vacuously True; `any` is vacuously
    # False.
    all_empty = z3_emitter_lib.Z3InputGenerator(
        self._reduction_loop_module(kind='all', exact_rank=0),
        'test.ReductionOp',
        bounds={'len(input.shape)': 2},
    )
    self.assertIn('shape=[]', all_empty.next())

    any_empty = z3_emitter_lib.Z3InputGenerator(
        self._reduction_loop_module(kind='any', exact_rank=0),
        'test.ReductionOp',
        bounds={'len(input.shape)': 2},
    )
    self.assertEqual(self._check(any_empty.solver), z3.unsat)

    # Single-element sequence (rank 1): both `all` and `any` require dim 0 == 1.
    for kind in ('all', 'any'):
      with self.subTest(kind=kind):
        single_ok = z3_emitter_lib.Z3InputGenerator(
            self._reduction_loop_module(kind=kind, exact_rank=1),
            'test.ReductionOp',
            bounds={'len(input.shape)': 2},
        )
        self.assertIn('shape=[1]', single_ok.next())

        single_fail = z3_emitter_lib.Z3InputGenerator(
            self._reduction_loop_module(kind=kind, exact_rank=1, first_dim=2),
            'test.ReductionOp',
            bounds={'len(input.shape)': 2},
        )
        self.assertEqual(self._check(single_fail.solver), z3.unsat)

    # Multi-element with first_dim == 2: `all` fails; `any` succeeds via
    # dim 1 == 1.
    all_multi_fail = z3_emitter_lib.Z3InputGenerator(
        self._reduction_loop_module(kind='all', exact_rank=2, first_dim=2),
        'test.ReductionOp',
        bounds={'len(input.shape)': 2},
    )
    self.assertEqual(self._check(all_multi_fail.solver), z3.unsat)

    any_multi_ok = z3_emitter_lib.Z3InputGenerator(
        self._reduction_loop_module(kind='any', exact_rank=2, first_dim=2),
        'test.ReductionOp',
        bounds={'len(input.shape)': 2},
    )
    self.assertIn('shape=[2, 1]', any_multi_ok.next())

  def test_two_same_basename_imported_modules_distinct_bound_keys(self):
    """Verifies that clover.module attribute disambiguates same-basename modules."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.TwoHelpersOp",
        members = [
          {name = "axis", type = i64},
          {name = "extra", type = i64}
        ]
      } : () -> ()
      func.func private @pkg_a_helpers_loop(%arg0: i64) -> i64 attributes {"clover.module" = "pkg_a.helpers"} {
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %iv = %c0 to %arg0 step %c1 : i64 {
        } loc("helpers.clover":20:5)
        %res = "clover.literal"() {value = 1 : i64} : () -> i64
        func.return %res : i64
      }
      func.func private @pkg_b_helpers_loop(%arg0: i64) -> i64 attributes {"clover.module" = "pkg_b.helpers"} {
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %iv = %c0 to %arg0 step %c1 : i64 {
        } loc("helpers.clover":20:5)
        %res = "clover.literal"() {value = 1 : i64} : () -> i64
        func.return %res : i64
      }
      func.func @verify_test.TwoHelpersOp(%arg0: !clover.typeref<test.TwoHelpersOp>) attributes {clover_base_op = "test.TwoHelpersOp"} {
        %axis = "clover.get_instance_member"(%arg0) {member_name = "axis"} : (!clover.typeref<test.TwoHelpersOp>) -> i64
        %extra = "clover.get_instance_member"(%arg0) {member_name = "extra"} : (!clover.typeref<test.TwoHelpersOp>) -> i64
        %combined = "clover.binop"(%axis, %extra) {kind = 0 : i32} : (i64, i64) -> i64
        %r1 = "clover.call"(%combined) {callee = @pkg_a_helpers_loop} : (i64) -> i64
        %r2 = "clover.call"(%combined) {callee = @pkg_b_helpers_loop} : (i64) -> i64
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.TwoHelpersOp'
    )
    keys = [b.key for b in bounds_list]
    self.assertEqual(keys, ['pkg_a.helpers:20', 'pkg_b.helpers:20'])

    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.TwoHelpersOp',
        bounds={'pkg_a.helpers:20': 4, 'pkg_b.helpers:20': 4},
    )
    sample = generator.next()
    self.assertIsNotNone(sample)

  def test_duplicate_location_key_raises_value_error(self):
    """Verifies that distinct untraceable loops from different sources with same key raise ValueError."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.DupKeyOp",
        members = [
          {name = "axis", type = i64},
          {name = "extra", type = i64}
        ]
      } : () -> ()
      func.func private @helpers_loop(%arg0: i64) -> i64 attributes {"clover.module" = "helpers"} {
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %iv = %c0 to %arg0 step %c1 : i64 {
        } loc("dir2/helpers.clover":25:5)
        %res = "clover.literal"() {value = 1 : i64} : () -> i64
        func.return %res : i64
      }
      func.func @verify_test.DupKeyOp(%arg0: !clover.typeref<test.DupKeyOp>) attributes {clover_base_op = "test.DupKeyOp"} {
        %axis = "clover.get_instance_member"(%arg0) {member_name = "axis"} : (!clover.typeref<test.DupKeyOp>) -> i64
        %extra = "clover.get_instance_member"(%arg0) {member_name = "extra"} : (!clover.typeref<test.DupKeyOp>) -> i64
        %combined = "clover.binop"(%axis, %extra) {kind = 0 : i32} : (i64, i64) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %iv1 = %c0 to %combined step %c1 : i64 {
        } loc("dir1/helpers.clover":25:5)
        %r1 = "clover.call"(%combined) {callee = @helpers_loop} : (i64) -> i64
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    with self.assertRaisesRegex(
        (ValueError, RuntimeError),
        r"Duplicate Z3 loop-bound location key 'helpers:25' for loops from"
        r' different sources at helpers\.clover:25 and helpers\.clover:25',
    ):
      z3_emitter_lib.list_required_bounds(module, 'test.DupKeyOp')

  def test_two_untraceable_loops_on_same_line_share_single_bound(self):
    """Verifies that two untraceable loops on same line of same file share one bound."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.SameLineOp",
        members = [
          {name = "a", type = i64},
          {name = "b", type = i64},
          {name = "c", type = i64},
          {name = "d", type = i64}
        ]
      } : () -> ()
      func.func @verify_test.SameLineOp(%arg0: !clover.typeref<test.SameLineOp>) attributes {clover_base_op = "test.SameLineOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.SameLineOp>) -> i64
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.SameLineOp>) -> i64
        %c = "clover.get_instance_member"(%arg0) {member_name = "c"} : (!clover.typeref<test.SameLineOp>) -> i64
        %d = "clover.get_instance_member"(%arg0) {member_name = "d"} : (!clover.typeref<test.SameLineOp>) -> i64
        %ab = "clover.binop"(%a, %b) {kind = 0 : i32} : (i64, i64) -> i64
        %cd = "clover.binop"(%c, %d) {kind = 0 : i32} : (i64, i64) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        %three = "clover.literal"() {value = 3 : i64} : () -> i64
        %two = "clover.literal"() {value = 2 : i64} : () -> i64
        scf.for %iv1 = %c0 to %ab step %c1 : i64 {
          %lt3 = "clover.compare"(%iv1, %three) {pred = 2 : i32} : (i64, i64) -> i1
          "clover.assert_"(%lt3, %msg) : (i1, !clover.string) -> ()
        } loc("same_line.clover":12:5)
        scf.for %iv2 = %c0 to %cd step %c1 : i64 {
          %lt2 = "clover.compare"(%iv2, %two) {pred = 2 : i32} : (i64, i64) -> i1
          "clover.assert_"(%lt2, %msg) : (i1, !clover.string) -> ()
        } loc("same_line.clover":12:40)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds_list = z3_emitter_lib.list_required_bounds(module, 'test.SameLineOp')
    self.assertLen(bounds_list, 1)
    self.assertEqual(bounds_list[0].key, 'same_line:12')

    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.SameLineOp',
        bounds={'same_line:12': 4},
    )
    inputs = generator.inputs[0].expr.members
    a = inputs.a
    b = inputs.b
    c = inputs.c
    d = inputs.d
    self._assert_admits(generator, a + b == 3, z3.sat)
    self._assert_admits(generator, a + b == 4, z3.unsat)
    self._assert_admits(generator, c + d == 2, z3.sat)
    self._assert_admits(generator, c + d == 3, z3.unsat)
    self._assert_admits(generator, a + b == 5, z3.unsat)


if __name__ == '__main__':
  absltest.main()
