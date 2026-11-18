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

"""Shared Clover MLIR fixtures for sampler unit tests."""

COUPLED_DIMS_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
  "clover.declare_struct"() {sym_name = "tensor", members = [
    {name = "shape", type = !clover.optional<!clover.list<si64>>},
    {name = "element_type", type = !clover.clover_type<TYPE_META>}
  ]} : () -> ()
  "clover.declare_struct"() {sym_name = "test.CoupledDimsOp", members = [
    {name = "x", type = !clover.typeref<tensor>}
  ]} : () -> ()
  func.func @verify_test.CoupledDimsOp(
      %arg0: !clover.typeref<test.CoupledDimsOp>)
      attributes {clover_base_op = "test.CoupledDimsOp"} {
    %msg = "clover.literal"() {value = "err"} : () -> !clover.string
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
    %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
    %c4 = "clover.literal"() {value = 4 : si64} : () -> si64
    %c50 = "clover.literal"() {value = 50 : si64} : () -> si64
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"}
        : (!clover.typeref<test.CoupledDimsOp>) -> !clover.typeref<tensor>
    %sh = "clover.get_instance_member"(%x) {member_name = "shape"}
        : (!clover.typeref<tensor>) -> !clover.list<si64>
    %d0 = "clover.get_element"(%sh, %c0) : (!clover.list<si64>, si64) -> si64
    %d1 = "clover.get_element"(%sh, %c1) : (!clover.list<si64>, si64) -> si64
    %d2 = "clover.get_element"(%sh, %c2) : (!clover.list<si64>, si64) -> si64
    %d3 = "clover.get_element"(%sh, %c3) : (!clover.list<si64>, si64) -> si64
    %d4 = "clover.get_element"(%sh, %c4) : (!clover.list<si64>, si64) -> si64
    %s1 = clover.binop %d0 add %d1 : si64
    %s2 = clover.binop %d0 add %d2 : si64
    %s3 = clover.binop %d0 add %d3 : si64
    %s4 = clover.binop %d0 add %d4 : si64
    %ok1 = "clover.compare"(%s1, %c50) {pred = 0 : i32} : (si64, si64) -> i1
    %ok2 = "clover.compare"(%s2, %c50) {pred = 0 : i32} : (si64, si64) -> i1
    %ok3 = "clover.compare"(%s3, %c50) {pred = 0 : i32} : (si64, si64) -> i1
    %ok4 = "clover.compare"(%s4, %c50) {pred = 0 : i32} : (si64, si64) -> i1
    "clover.assert_"(%ok1, %msg) : (i1, !clover.string) -> ()
    "clover.assert_"(%ok2, %msg) : (i1, !clover.string) -> ()
    "clover.assert_"(%ok3, %msg) : (i1, !clover.string) -> ()
    "clover.assert_"(%ok4, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""

COUPLED_POOL_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "f16"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
  "clover.declare_enum"() {
    sym_name = "PadMode", values = ["SAME", "VALID", "INVALID_MODE"]
  } : () -> ()
  "clover.declare_struct"() {sym_name = "tensor", members = [
    {name = "shape", type = !clover.optional<!clover.list<si64>>},
    {name = "element_type", type = !clover.clover_type<TYPE_META>}
  ]} : () -> ()
  "clover.declare_struct"() {sym_name = "test.CoupledPoolOp", members = [
    {name = "lhs", type = !clover.typeref<tensor>},
    {name = "rhs", type = !clover.typeref<tensor>},
    {name = "output", type = !clover.typeref<tensor>},
    {name = "bias", type = !clover.optional<!clover.typeref<tensor>>},
    {name = "pad", type = !clover.typeref<PadMode>},
    {name = "stride", type = si64},
    {name = "axis", type = si64},
    {name = "alpha", type = f32},
    {name = "keep_dims", type = i1}
  ]} : () -> ()
  func.func @verify_test.CoupledPoolOp(
      %arg0: !clover.typeref<test.CoupledPoolOp>)
      attributes {clover_base_op = "test.CoupledPoolOp"} {
    %msg = "clover.literal"() {value = "err"} : () -> !clover.string
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %pad = "clover.get_instance_member"(%arg0) {member_name = "pad"}
        : (!clover.typeref<test.CoupledPoolOp>) -> !clover.typeref<PadMode>
    %p_meta = "clover.get_global_symbol"() {name = @PadMode}
        : () -> !clover.clover_type<TYPE_META>
    %inv_p = "clover.get_scoped_member"(%p_meta) {member_name = "INVALID_MODE"}
        : (!clover.clover_type<TYPE_META>) -> !clover.typeref<PadMode>
    %pad_ok = "clover.compare"(%pad, %inv_p) {pred = 1 : i32}
        : (!clover.typeref<PadMode>, !clover.typeref<PadMode>) -> i1
    "clover.assert_"(%pad_ok, %msg) : (i1, !clover.string) -> ()
    %stride = "clover.get_instance_member"(%arg0) {member_name = "stride"}
        : (!clover.typeref<test.CoupledPoolOp>) -> si64
    %st_lo = "clover.compare"(%stride, %c1) {pred = 5 : i32}
        : (si64, si64) -> i1
    "clover.assert_"(%st_lo, %msg) : (i1, !clover.string) -> ()
    %lhs = "clover.get_instance_member"(%arg0) {member_name = "lhs"}
        : (!clover.typeref<test.CoupledPoolOp>) -> !clover.typeref<tensor>
    %rhs = "clover.get_instance_member"(%arg0) {member_name = "rhs"}
        : (!clover.typeref<test.CoupledPoolOp>) -> !clover.typeref<tensor>
    %out = "clover.get_instance_member"(%arg0) {member_name = "output"}
        : (!clover.typeref<test.CoupledPoolOp>) -> !clover.typeref<tensor>
    %l_dt = "clover.get_instance_member"(%lhs) {member_name = "element_type"}
        : (!clover.typeref<tensor>) -> !clover.clover_type<TYPE_META>
    %r_dt = "clover.get_instance_member"(%rhs) {member_name = "element_type"}
        : (!clover.typeref<tensor>) -> !clover.clover_type<TYPE_META>
    %o_dt = "clover.get_instance_member"(%out) {member_name = "element_type"}
        : (!clover.typeref<tensor>) -> !clover.clover_type<TYPE_META>
    %dt_lr = "clover.compare"(%l_dt, %r_dt) {pred = 0 : i32}
        : (!clover.clover_type<TYPE_META>,
           !clover.clover_type<TYPE_META>) -> i1
    %dt_lo = "clover.compare"(%l_dt, %o_dt) {pred = 0 : i32}
        : (!clover.clover_type<TYPE_META>,
           !clover.clover_type<TYPE_META>) -> i1
    "clover.assert_"(%dt_lr, %msg) : (i1, !clover.string) -> ()
    "clover.assert_"(%dt_lo, %msg) : (i1, !clover.string) -> ()
    %l_opt = "clover.get_instance_member"(%lhs) {member_name = "shape"}
        : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
    %r_opt = "clover.get_instance_member"(%rhs) {member_name = "shape"}
        : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
    %o_opt = "clover.get_instance_member"(%out) {member_name = "shape"}
        : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
    %lr_sh = "clover.compare"(%l_opt, %r_opt) {pred = 0 : i32}
        : (!clover.optional<!clover.list<si64>>,
           !clover.optional<!clover.list<si64>>) -> i1
    "clover.assert_"(%lr_sh, %msg) : (i1, !clover.string) -> ()
    %none_sh = "clover.literal"() {value = unit}
        : () -> !clover.optional<!clover.list<si64>>
    %l_rk = "clover.compare"(%l_opt, %none_sh) {pred = 1 : i32}
        : (!clover.optional<!clover.list<si64>>,
           !clover.optional<!clover.list<si64>>) -> i1
    %o_rk = "clover.compare"(%o_opt, %none_sh) {pred = 1 : i32}
        : (!clover.optional<!clover.list<si64>>,
           !clover.optional<!clover.list<si64>>) -> i1
    %rk_eq = "clover.compare"(%l_rk, %o_rk) {pred = 0 : i32} : (i1, i1) -> i1
    "clover.assert_"(%rk_eq, %msg) : (i1, !clover.string) -> ()
    "scf.if"(%l_rk) ({
      %l_sh = "clover.get_instance_member"(%lhs) {member_name = "shape"}
          : (!clover.typeref<tensor>) -> !clover.list<si64>
      %o_sh = "clover.get_instance_member"(%out) {member_name = "shape"}
          : (!clover.typeref<tensor>) -> !clover.list<si64>
      %l_len = "clover.call"(%l_sh) {callee = @len}
          : (!clover.list<si64>) -> si64
      %o_len = "clover.call"(%o_sh) {callee = @len}
          : (!clover.list<si64>) -> si64
      %len_ok = "clover.compare"(%l_len, %o_len) {pred = 0 : i32}
          : (si64, si64) -> i1
      %ge1 = "clover.compare"(%l_len, %c1) {pred = 5 : i32} : (si64, si64) -> i1
      "clover.assert_"(%len_ok, %msg) : (i1, !clover.string) -> ()
      "clover.assert_"(%ge1, %msg) : (i1, !clover.string) -> ()
      %l_d0 = "clover.get_element"(%l_sh, %c0)
          : (!clover.list<si64>, si64) -> si64
      %o_d0 = "clover.get_element"(%o_sh, %c0)
          : (!clover.list<si64>, si64) -> si64
      %quot = clover.binop %l_d0 floordiv %stride : si64
      %d0_ok = "clover.compare"(%o_d0, %quot) {pred = 0 : i32}
          : (si64, si64) -> i1
      "clover.assert_"(%d0_ok, %msg) : (i1, !clover.string) -> ()
      "scf.yield"() : () -> ()
    }, {
      "scf.yield"() : () -> ()
    }) : (i1) -> ()
    func.return
  }
}
"""
