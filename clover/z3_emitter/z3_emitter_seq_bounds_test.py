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

"""Unit tests for Z3 emitter path-guarded and bounded-instantiation sequence bounds."""

from absl.testing import absltest
from clover.z3_emitter import utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3


class Z3EmitterSeqBoundsTest(z3_emitter_test_lib.Z3EmitterTestBase):
  """Tests for path-guarded sequence bounds and bounded element instantiation."""

  def test_loop_indexing_different_sequence_does_not_bound_it(self):
    """Indexing b[i] inside for i in range(len(a)) must not bound b."""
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
        sym_name = "test.CrossIndexOp",
        members = [
          {name = "a", type = !clover.list<si64>},
          {name = "b", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.CrossIndexOp(%arg0: !clover.typeref<test.CrossIndexOp>) attributes {clover_base_op = "test.CrossIndexOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.CrossIndexOp>) -> !clover.list<si64>
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.CrossIndexOp>) -> !clover.typeref<tensor>
        %b_shape = "clover.get_instance_member"(%b) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %len_a = "clover.call"(%a) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %iv = %c0 to %len_a step %c1 : i64 {
          %elem = "clover.get_element"(%b_shape, %iv) : (!clover.list<si64>, i64) -> si64
          scf.yield
        } loc("cross_index.clover":10:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds = {
        b.key: 2
        for b in z3_emitter_lib.list_required_bounds(
            module, 'test.CrossIndexOp'
        )
    }
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.CrossIndexOp', bounds=bounds
    )
    members = generator.inputs[0].expr.members
    b_shape = members.b.members.shape
    query = z3.And(
        z3.Length(members.a) == 1,
        z3.Length(b_shape) == 4,
        b_shape[3] == -5,
    )
    self._assert_admits(generator, query, z3.unsat)

  def test_path_guarded_length_equality_does_not_bound_sequence(self):
    """Length equality inside scf.if must not propagate bounds."""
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
        sym_name = "test.GuardedLenOp",
        members = [
          {name = "flag", type = i1},
          {name = "y", type = !clover.list<si64>},
          {name = "x", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.GuardedLenOp(%arg0: !clover.typeref<test.GuardedLenOp>) attributes {clover_base_op = "test.GuardedLenOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %flag = "clover.get_instance_member"(%arg0) {member_name = "flag"} : (!clover.typeref<test.GuardedLenOp>) -> i1
        %y = "clover.get_instance_member"(%arg0) {member_name = "y"} : (!clover.typeref<test.GuardedLenOp>) -> !clover.list<si64>
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.GuardedLenOp>) -> !clover.typeref<tensor>
        %x_shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        scf.if %flag {
          %len_x = "clover.call"(%x_shape) {callee = @len} : (!clover.list<si64>) -> i64
          %len_y = "clover.call"(%y) {callee = @len} : (!clover.list<si64>) -> i64
          %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
          %len_y_plus_1 = clover.binop %len_y add %c1 : i64
          %eq = clover.compare %len_x eq %len_y_plus_1 : i64
          "clover.assert_"(%eq, %msg) : (i1, !clover.string) -> ()
        } loc("guarded_len.clover":10:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    bounds = {'len(y)': 2}
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.GuardedLenOp', bounds=bounds
    )
    members = generator.inputs[0].expr.members
    x_shape = members.x.members.shape
    query = z3.And(
        z3.Not(members.flag),
        z3.Length(x_shape) == 4,
        x_shape[3] == -5,
    )
    self._assert_admits(generator, query, z3.unsat)

    # Soundness on the bounded path (`flag == True`) for indices `< bound` and
    # `>= bound` (`bound == 3`), and quantifier-freedom when conditioned on
    # `flag == True`.
    self._assert_admits(
        generator,
        z3.And(members.flag, z3.Length(x_shape) == 3, x_shape[2] == -5),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(members.flag, z3.Length(x_shape) == 4, x_shape[3] == -5),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            members.flag,
            z3.Length(x_shape) == 3,
            x_shape[0] == 1,
            x_shape[1] == 2,
            x_shape[2] == 3,
        ),
        z3.sat,
    )

    def _has_quantifier(expr: z3.ExprRef) -> bool:
      if z3.is_quantifier(expr):
        return True
      return any(_has_quantifier(child) for child in expr.children())

    simplified_bounded = [
        z3.simplify(z3.substitute(a, (members.flag, z3.BoolVal(True))))
        for a in generator.solver.assertions()
    ]
    self.assertFalse(any(_has_quantifier(a) for a in simplified_bounded))

  def test_path_guarded_loop_sound_and_quantifier_free_on_bounded_path(self):
    """Loop over sequence under `scf.if` bounds it on the guarded path."""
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
        sym_name = "test.GuardedLoopOp",
        members = [
          {name = "flag", type = i1},
          {name = "values", type = !clover.list<!clover.typeref<tensor>>}
        ]
      } : () -> ()
      func.func @verify_test.GuardedLoopOp(%arg0: !clover.typeref<test.GuardedLoopOp>) attributes {clover_base_op = "test.GuardedLoopOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %flag = "clover.get_instance_member"(%arg0) {member_name = "flag"} : (!clover.typeref<test.GuardedLoopOp>) -> i1
        %values = "clover.get_instance_member"(%arg0) {member_name = "values"} : (!clover.typeref<test.GuardedLoopOp>) -> !clover.list<!clover.typeref<tensor>>
        %c0_idx = "clover.literal"() {value = 0 : i64} : () -> i64
        %v0 = "clover.get_element"(%values, %c0_idx) : (!clover.list<!clover.typeref<tensor>>, i64) -> !clover.typeref<tensor>
        %v0_shape = "clover.get_instance_member"(%v0) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        scf.if %flag {
          %len_v0 = "clover.call"(%v0_shape) {callee = @len} : (!clover.list<si64>) -> i64
          %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
          %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
          scf.for %iv = %c0_idx to %len_v0 step %c1 : i64 {
            %elem = "clover.get_element"(%v0_shape, %iv) : (!clover.list<si64>, i64) -> si64
            %gt0 = "clover.compare"(%elem, %c0) {pred = 4 : i32} : (si64, si64) -> i1
            "clover.assert_"(%gt0, %msg) : (i1, !clover.string) -> ()
          } loc("guarded_loop.clover":14:7)
        } loc("guarded_loop.clover":10:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.GuardedLoopOp',
        bounds={'len(values)': 1, 'guarded_loop:14': 2},
    )
    members = generator.inputs[0].expr.members
    v0_shape = members.values[0].members.shape

    # Domain violations at index `3 >= bound` (`bound == 2`) stay `unsat` on
    # both the guarded (`flag`) and unguarded (`Not(flag)`) paths.
    for path_cond in (members.flag, z3.Not(members.flag)):
      with self.subTest(path_cond=str(path_cond)):
        self._assert_admits(
            generator,
            z3.And(
                path_cond,
                z3.Length(members.values) == 1,
                z3.Length(v0_shape) == 4,
                v0_shape[3] == -5,
            ),
            z3.unsat,
        )
    self._assert_admits(
        generator,
        z3.And(
            members.flag,
            z3.Length(members.values) == 1,
            z3.Length(v0_shape) == 2,
            v0_shape[0] == -5,
        ),
        z3.unsat,
    )
    # Valid inputs on the unguarded (`Not(flag)`) path with `Length > bound`
    # remain satisfiable, proving the guarded bound `2` does not leak onto
    # `Not(flag)`.
    self._assert_admits(
        generator,
        z3.And(
            z3.Not(members.flag),
            z3.Length(members.values) == 1,
            z3.Length(v0_shape) == 4,
            v0_shape[0] == 1,
            v0_shape[1] == 2,
            v0_shape[2] == 3,
            v0_shape[3] == 4,
        ),
        z3.sat,
    )
    # On the guarded (`flag`) path, the trip-count bound `2` excludes
    # `Length(v0_shape) == 3` while admitting valid `Length(v0_shape) == 2`.
    self._assert_admits(
        generator,
        z3.And(
            members.flag,
            z3.Length(members.values) == 1,
            z3.Length(v0_shape) == 3,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            members.flag,
            z3.Length(members.values) == 1,
            z3.Length(v0_shape) == 2,
            v0_shape[0] == 1,
            v0_shape[1] == 2,
        ),
        z3.sat,
    )

    def _has_quantifier(expr: z3.ExprRef) -> bool:
      if z3.is_quantifier(expr):
        return True
      return any(_has_quantifier(child) for child in expr.children())

    simplified_bounded = [
        z3.simplify(z3.substitute(a, (members.flag, z3.BoolVal(True))))
        for a in generator.solver.assertions()
    ]
    self.assertFalse(any(_has_quantifier(a) for a in simplified_bounded))

  def test_exhaustively_guarded_sequence_bounds_are_top_level_quantifier_free(
      self,
  ):
    """Sequences bounded across all valid paths omit `ForAll`."""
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
        sym_name = "test.RankedGuardedOp",
        members = [
          {name = "flag", type = i1},
          {name = "y", type = !clover.list<si64>},
          {name = "x", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.RankedGuardedOp(%arg0: !clover.typeref<test.RankedGuardedOp>) attributes {clover_base_op = "test.RankedGuardedOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %flag = "clover.get_instance_member"(%arg0) {member_name = "flag"} : (!clover.typeref<test.RankedGuardedOp>) -> i1
        %y = "clover.get_instance_member"(%arg0) {member_name = "y"} : (!clover.typeref<test.RankedGuardedOp>) -> !clover.list<si64>
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.RankedGuardedOp>) -> !clover.typeref<tensor>
        %x_shape_opt = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        %none = "clover.literal"() {value = unit} : () -> !clover.optional<!clover.list<si64>>
        %is_ranked = "clover.compare"(%x_shape_opt, %none) {pred = 1 : i32} : (!clover.optional<!clover.list<si64>>, !clover.optional<!clover.list<si64>>) -> i1
        scf.if %is_ranked {
          %x_shape = "clover.get_instance_member"(%x_shape_opt) {member_name = "value"} : (!clover.optional<!clover.list<si64>>) -> !clover.list<si64>
          %len_x = "clover.call"(%x_shape) {callee = @len} : (!clover.list<si64>) -> i64
          %len_y = "clover.call"(%y) {callee = @len} : (!clover.list<si64>) -> i64
          scf.if %flag {
            %eq_same = clover.compare %len_x eq %len_y : i64
            "clover.assert_"(%eq_same, %msg) : (i1, !clover.string) -> ()
          } else {
            %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
            %len_y_plus_1 = clover.binop %len_y add %c1 : i64
            %eq_plus_1 = clover.compare %len_x eq %len_y_plus_1 : i64
            "clover.assert_"(%eq_plus_1, %msg) : (i1, !clover.string) -> ()
          } loc("ranked_guarded.clover":14:7)
        } loc("ranked_guarded.clover":10:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.RankedGuardedOp', bounds={'len(y)': 2}
    )

    def _has_quantifier(expr: z3.ExprRef) -> bool:
      if z3.is_quantifier(expr):
        return True
      return any(_has_quantifier(child) for child in expr.children())

    self.assertFalse(
        any(_has_quantifier(a) for a in generator.solver.assertions())
    )
    members = generator.inputs[0].expr.members
    x_shape_opt = members.x.members.shape
    opt_sort = next(
        s
        for t, s in generator.clover_to_z3_sort.items()
        if 'optional' in str(t) and 'list' in str(t)
    )
    x_shape = opt_sort.val(x_shape_opt)
    # Valid ranked (`Length == 3` on `Not(flag)`) and unranked (`Not(is_some)`)
    # inputs are admitted.
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_some(x_shape_opt),
            z3.Not(members.flag),
            z3.Length(x_shape) == 3,
            x_shape[0] == 1,
            x_shape[1] == 2,
            x_shape[2] == 3,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.Not(opt_sort.is_some(x_shape_opt)),
        z3.sat,
    )
    # Index `2` (above the `flag`-branch bound `2`, covered by `max(2, 3) == 3`)
    # still rejects invalid extents on `Not(flag)`, while `flag` enforces its
    # stricter `len(x_shape) == len(y) <= 2` bound.
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_some(x_shape_opt),
            z3.Not(members.flag),
            z3.Length(x_shape) == 3,
            x_shape[2] == -5,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            opt_sort.is_some(x_shape_opt),
            members.flag,
            z3.Length(x_shape) == 3,
            x_shape[0] == 1,
            x_shape[1] == 2,
            x_shape[2] == 3,
        ),
        z3.unsat,
    )

  def test_propagated_conditional_sequence_bound_applies_only_under_conjoined_guards(
      self,
  ):
    """Length equality under `p` and bound under `q` combine as `And(p, q)`."""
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
        sym_name = "test.PropagatedGuardOp",
        members = [
          {name = "p", type = i1},
          {name = "q", type = i1},
          {name = "x", type = !clover.typeref<tensor>},
          {name = "values", type = !clover.list<!clover.typeref<tensor>>}
        ]
      } : () -> ()
      func.func @verify_test.PropagatedGuardOp(%arg0: !clover.typeref<test.PropagatedGuardOp>) attributes {clover_base_op = "test.PropagatedGuardOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %p = "clover.get_instance_member"(%arg0) {member_name = "p"} : (!clover.typeref<test.PropagatedGuardOp>) -> i1
        %q = "clover.get_instance_member"(%arg0) {member_name = "q"} : (!clover.typeref<test.PropagatedGuardOp>) -> i1
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.PropagatedGuardOp>) -> !clover.typeref<tensor>
        %values = "clover.get_instance_member"(%arg0) {member_name = "values"} : (!clover.typeref<test.PropagatedGuardOp>) -> !clover.list<!clover.typeref<tensor>>
        %c0_idx = "clover.literal"() {value = 0 : i64} : () -> i64
        %y = "clover.get_element"(%values, %c0_idx) : (!clover.list<!clover.typeref<tensor>>, i64) -> !clover.typeref<tensor>
        %x_shape = "clover.get_instance_member"(%x) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %y_shape = "clover.get_instance_member"(%y) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        scf.if %p {
          %len_x = "clover.call"(%x_shape) {callee = @len} : (!clover.list<si64>) -> i64
          %len_y = "clover.call"(%y_shape) {callee = @len} : (!clover.list<si64>) -> i64
          %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
          %len_y_plus_1 = clover.binop %len_y add %c1 : i64
          %eq = clover.compare %len_x eq %len_y_plus_1 : i64
          "clover.assert_"(%eq, %msg) : (i1, !clover.string) -> ()
        } loc("propagated_guard.clover":10:5)
        scf.if %q {
          %len_y = "clover.call"(%y_shape) {callee = @len} : (!clover.list<si64>) -> i64
          %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
          %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
          scf.for %iv = %c0_idx to %len_y step %c1 : i64 {
            %elem = "clover.get_element"(%y_shape, %iv) : (!clover.list<si64>, i64) -> si64
            %gt0 = "clover.compare"(%elem, %c0) {pred = 4 : i32} : (si64, si64) -> i1
            "clover.assert_"(%gt0, %msg) : (i1, !clover.string) -> ()
          } loc("propagated_guard.clover":24:7)
        } loc("propagated_guard.clover":20:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.PropagatedGuardOp',
        bounds={'len(values)': 1, 'propagated_guard:24': 2},
    )
    members = generator.inputs[0].expr.members
    x_shape = members.x.members.shape
    y_shape = utils.seq_nth(members.values, 0).members.shape
    self.assertLen(generator.get_conditional_seq_bounds(y_shape), 1)
    self.assertLen(generator.get_conditional_seq_bounds(x_shape), 1)

    def _has_quantifier(expr: z3.ExprRef) -> bool:
      if z3.is_quantifier(expr):
        return True
      return any(_has_quantifier(child) for child in expr.children())

    simplified_p_and_q = [
        z3.simplify(
            z3.substitute(
                a,
                (members.p, z3.BoolVal(True)),
                (members.q, z3.BoolVal(True)),
            )
        )
        for a in generator.solver.assertions()
    ]
    self.assertFalse(any(_has_quantifier(a) for a in simplified_p_and_q))

    # Under `p and q`, `len(y_shape) <= 2` and
    # `len(x_shape) == len(y_shape) + 1` bound `x_shape` to at most `3`.
    self._assert_admits(
        generator,
        z3.And(
            members.p,
            members.q,
            z3.Length(members.values) == 1,
            z3.Length(y_shape) == 2,
            y_shape[0] == 1,
            y_shape[1] == 2,
            z3.Length(x_shape) == 3,
            x_shape[0] == 1,
            x_shape[1] == 2,
            x_shape[2] == 3,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            members.p,
            members.q,
            z3.Length(members.values) == 1,
            z3.Length(y_shape) == 2,
            y_shape[0] == 1,
            y_shape[1] == 2,
            z3.Length(x_shape) == 3,
            x_shape[2] == -5,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            members.p,
            members.q,
            z3.Length(members.values) == 1,
            z3.Length(x_shape) == 4,
        ),
        z3.unsat,
    )

    # Under `p and Not(q)`, the equality `len(x_shape) == len(y_shape) + 1`
    # holds, but `y_shape` is unbounded, so `Length(x_shape) == 5` is admitted
    # for valid extents and rejected for negative extents.
    self._assert_admits(
        generator,
        z3.And(
            members.p,
            z3.Not(members.q),
            z3.Length(members.values) == 1,
            z3.Length(y_shape) == 4,
            y_shape[0] == 1,
            y_shape[1] == 2,
            y_shape[2] == 3,
            y_shape[3] == 4,
            z3.Length(x_shape) == 5,
            x_shape[0] == 1,
            x_shape[1] == 2,
            x_shape[2] == 3,
            x_shape[3] == 4,
            x_shape[4] == 5,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            members.p,
            z3.Not(members.q),
            z3.Length(members.values) == 1,
            z3.Length(y_shape) == 4,
            z3.Length(x_shape) == 5,
            x_shape[4] == -5,
        ),
        z3.unsat,
    )

    # Under `Not(p) and q`, `y_shape` is bounded by `2`, but `x_shape` is not
    # tied to `y_shape`, so `Length(x_shape) == 5` is admitted for valid extents
    # and rejected for negative extents.
    self._assert_admits(
        generator,
        z3.And(
            z3.Not(members.p),
            members.q,
            z3.Length(members.values) == 1,
            z3.Length(y_shape) == 2,
            y_shape[0] == 1,
            y_shape[1] == 2,
            z3.Length(x_shape) == 5,
            x_shape[0] == 1,
            x_shape[1] == 2,
            x_shape[2] == 3,
            x_shape[3] == 4,
            x_shape[4] == 5,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            z3.Not(members.p),
            members.q,
            z3.Length(members.values) == 1,
            z3.Length(y_shape) == 2,
            y_shape[0] == 1,
            y_shape[1] == 2,
            z3.Length(x_shape) == 5,
            x_shape[4] == -5,
        ),
        z3.unsat,
    )


if __name__ == '__main__':
  absltest.main()
