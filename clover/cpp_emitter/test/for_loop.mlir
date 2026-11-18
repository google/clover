// Copyright 2026 The Clover authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: %cpp_emitter_test --input_file=%s | FileCheck %s

// CHECK: #include "clover/test/test_ops.h"
// CHECK: namespace mlir::test {
// CHECK: LogicalResult verify_test_LoopOp(
// CHECK-SAME: LoopOp [[OP:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   for (int64_t [[IV0:i[0-9]+]] = {{v[0-9]+}}; [[IV0]] < {{v[0-9]+}}; [[IV0]] += {{v[0-9]+}}) {
// CHECK:     bool [[NEG0:v[0-9]+]] = !{{v[0-9]+}};
// CHECK:     if ([[NEG0]]) {
// CHECK:       LogicalResult [[ERR0:v[0-9]+]] = [[OP]].emitOpError("dim must be positive");
// CHECK:       return [[ERR0]];
// CHECK:     }
// CHECK:   }
// CHECK:   int64_t [[ACC:v[0-9]+]] = 0;
// CHECK:   [[ACC]] = {{v[0-9]+}};
// CHECK:   bool [[OK:v[0-9]+]] = false;
// CHECK:   [[OK]] = {{v[0-9]+}};
// CHECK:   int64_t [[PREV:v[0-9]+]] = 0;
// CHECK:   [[PREV]] = {{v[0-9]+}};
// CHECK:   for (int64_t [[IV1:i[0-9]+]] = {{v[0-9]+}}; [[IV1]] < {{v[0-9]+}}; [[IV1]] += {{v[0-9]+}}) {
// CHECK:     int64_t [[ACC_NEXT:v[0-9]+]] = {{v[0-9]+}} + {{v[0-9]+}};
// CHECK:     int64_t [[ACC_SNAP:v[0-9]+]] = [[ACC]];
// CHECK:     [[ACC]] = [[ACC_NEXT]];
// CHECK:     [[OK]] = {{v[0-9]+}};
// CHECK:     [[PREV]] = [[ACC_SNAP]];
// CHECK:   }
// CHECK:   bool [[NEG1:v[0-9]+]] = !{{v[0-9]+}};
// CHECK:   if ([[NEG1]]) {
// CHECK:     LogicalResult [[ERR1:v[0-9]+]] = [[OP]].emitOpError("loop invariant failed");
// CHECK:     return [[ERR1]];
// CHECK:   }
// CHECK:   LogicalResult [[RES:v[0-9]+]] = success();
// CHECK:   return [[RES]];
// CHECK: }

module {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "input", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ],
    sym_name = "test.LoopOp"
  } : () -> ()

  func.func @verify_test.LoopOp(%arg0: !clover.typeref<test.LoopOp>) attributes {clover_base_op = "test.LoopOp"} {
    %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.LoopOp>) -> !clover.typeref<tensor>
    %dims = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
    %c18 = "clover.literal"() {value = 18 : si64} : () -> si64
    %n = "clover.call"(%dims) {callee = @len} : (!clover.list<si64>) -> si64
    %lb = "clover.cast"(%c0) : (si64) -> i64
    %ub = "clover.cast"(%n) : (si64) -> i64
    %step = "clover.cast"(%c1) : (si64) -> i64

    scf.for %iv = %lb to %ub step %step : i64 {
      %iv_si64 = "clover.cast"(%iv) : (i64) -> si64
      %d = "clover.get_element"(%dims, %iv_si64) : (!clover.list<si64>, si64) -> si64
      %pos = "clover.compare"(%d, %c0) {pred = 4 : i32} : (si64, si64) -> i1
      %msg0 = "clover.literal"() {value = "dim must be positive"} : () -> !clover.string
      "clover.assert_"(%pos, %msg0) : (i1, !clover.string) -> ()
    }

    %true = "clover.literal"() {value = true} : () -> i1
    %sum, %ok, %prev_sum = scf.for %iv = %lb to %ub step %step iter_args(%acc = %c0, %flag = %true, %prev = %c0) -> (si64, i1, si64) : i64 {
      %iv_si64 = "clover.cast"(%iv) : (i64) -> si64
      %d = "clover.get_element"(%dims, %iv_si64) : (!clover.list<si64>, si64) -> si64
      %next_acc = "clover.binop"(%acc, %d) {kind = 0 : i32} : (si64, si64) -> si64
      %d_ok = "clover.compare"(%d, %c2) {pred = 5 : i32} : (si64, si64) -> i1
      %next_flag = "clover.binop"(%flag, %d_ok) {kind = 11 : i32} : (i1, i1) -> i1
      scf.yield %next_acc, %next_flag, %acc : si64, i1, si64
    }

    %sum_ok = "clover.compare"(%sum, %c18) {pred = 5 : i32} : (si64, si64) -> i1
    %prev_lt_sum = "clover.compare"(%prev_sum, %sum) {pred = 2 : i32} : (si64, si64) -> i1
    %sum_and_prev = "clover.binop"(%sum_ok, %prev_lt_sum) {kind = 11 : i32} : (i1, i1) -> i1
    %both_ok = "clover.binop"(%sum_and_prev, %ok) {kind = 11 : i32} : (i1, i1) -> i1
    %msg1 = "clover.literal"() {value = "loop invariant failed"} : () -> !clover.string
    "clover.assert_"(%both_ok, %msg1) : (i1, !clover.string) -> ()
    return
  }

  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "input", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ],
    sym_name = "test.AllEqualOneOp"
  } : () -> ()

  func.func @verify_test.AllEqualOneOp(%arg0: !clover.typeref<test.AllEqualOneOp>) attributes {clover_base_op = "test.AllEqualOneOp"} {
    %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.AllEqualOneOp>) -> !clover.typeref<tensor>
    %dims = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %n = "clover.call"(%dims) {callee = @len} : (!clover.list<si64>) -> si64
    %lb = "clover.cast"(%c0) : (si64) -> i64
    %ub = "clover.cast"(%n) : (si64) -> i64
    %step = "clover.cast"(%c1) : (si64) -> i64
    %init = "clover.literal"() {value = true} : () -> i1
    %all_ok = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (i1) : i64 {
      %iv_si64 = "clover.cast"(%iv) : (i64) -> si64
      %d = "clover.get_element"(%dims, %iv_si64) : (!clover.list<si64>, si64) -> si64
      %eq1 = "clover.compare"(%d, %c1) {pred = 0 : i32} : (si64, si64) -> i1
      %next = "clover.binop"(%acc, %eq1) {kind = 11 : i32} : (i1, i1) -> i1
      scf.yield %next : i1
    }
    %msg = "clover.literal"() {value = "all dims must be 1"} : () -> !clover.string
    "clover.assert_"(%all_ok, %msg) : (i1, !clover.string) -> ()
    return
  }

  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "input", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ],
    sym_name = "test.AnyEqualOneOp"
  } : () -> ()

  func.func @verify_test.AnyEqualOneOp(%arg0: !clover.typeref<test.AnyEqualOneOp>) attributes {clover_base_op = "test.AnyEqualOneOp"} {
    %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.AnyEqualOneOp>) -> !clover.typeref<tensor>
    %dims = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %n = "clover.call"(%dims) {callee = @len} : (!clover.list<si64>) -> si64
    %lb = "clover.cast"(%c0) : (si64) -> i64
    %ub = "clover.cast"(%n) : (si64) -> i64
    %step = "clover.cast"(%c1) : (si64) -> i64
    %init = "clover.literal"() {value = false} : () -> i1
    %any_ok = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (i1) : i64 {
      %iv_si64 = "clover.cast"(%iv) : (i64) -> si64
      %d = "clover.get_element"(%dims, %iv_si64) : (!clover.list<si64>, si64) -> si64
      %eq1 = "clover.compare"(%d, %c1) {pred = 0 : i32} : (si64, si64) -> i1
      %next = "clover.binop"(%acc, %eq1) {kind = 12 : i32} : (i1, i1) -> i1
      scf.yield %next : i1
    }
    %msg = "clover.literal"() {value = "at least one dim must be 1"} : () -> !clover.string
    "clover.assert_"(%any_ok, %msg) : (i1, !clover.string) -> ()
    return
  }

  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "input", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
      {name = "n", type = si64}
    ],
    sym_name = "test.ShortCircuitAnyOp"
  } : () -> ()

  func.func @verify_test.ShortCircuitAnyOp(%arg0: !clover.typeref<test.ShortCircuitAnyOp>) attributes {clover_base_op = "test.ShortCircuitAnyOp"} {
    %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.ShortCircuitAnyOp>) -> !clover.typeref<tensor>
    %n = "clover.get_instance_member"(%arg0) {member_name = "n"} : (!clover.typeref<test.ShortCircuitAnyOp>) -> si64
    %dims = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %lb = "clover.cast"(%c0) : (si64) -> i64
    %ub = "clover.cast"(%n) : (si64) -> i64
    %step = "clover.cast"(%c1) : (si64) -> i64
    %init = "clover.literal"() {value = false} : () -> i1
    %any_ok = scf.for %iv = %lb to %ub step %step iter_args(%acc = %init) -> (i1) : i64 {
      %iv_si64 = "clover.cast"(%iv) : (i64) -> si64
      %next_acc = scf.if %acc -> (i1) {
        %true = "clover.literal"() {value = true} : () -> i1
        scf.yield %true : i1
      } else {
        %d = "clover.get_element"(%dims, %iv_si64) : (!clover.list<si64>, si64) -> si64
        %eq1 = "clover.compare"(%d, %c1) {pred = 0 : i32} : (si64, si64) -> i1
        scf.yield %eq1 : i1
      }
      scf.yield %next_acc : i1
    }
    %msg = "clover.literal"() {value = "at least one dim must be 1"} : () -> !clover.string
    "clover.assert_"(%any_ok, %msg) : (i1, !clover.string) -> ()
    return
  }

  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "input", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ],
    sym_name = "test.ShortCircuitShapeOp"
  } : () -> ()

  func.func @verify_test.ShortCircuitShapeOp(%arg0: !clover.typeref<test.ShortCircuitShapeOp>) attributes {clover_base_op = "test.ShortCircuitShapeOp"} {
    %input = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.ShortCircuitShapeOp>) -> !clover.typeref<tensor>
    %dims_opt = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
    %none_lit = "clover.literal"() {value} : () -> !clover.optional<!clover.list<si64>>
    %is_none = "clover.compare"(%dims_opt, %none_lit) {pred = 0 : i32} : (!clover.optional<!clover.list<si64>>, !clover.optional<!clover.list<si64>>) -> i1
    %dims = "clover.get_instance_member"(%input) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %len = "clover.call"(%dims) {callee = @len} : (!clover.list<si64>) -> si64
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %len_eq_0 = "clover.compare"(%len, %c0) {pred = 0 : i32} : (si64, si64) -> i1
    %p1 = "clover.binop"(%is_none, %len_eq_0) {kind = 12 : i32} : (i1, i1) -> i1
    %ok = scf.if %p1 -> (i1) {
      %true = "clover.literal"() {value = true} : () -> i1
      scf.yield %true : i1
    } else {
      %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
      %d0 = "clover.get_element"(%dims, %c0) : (!clover.list<si64>, si64) -> si64
      %d0_eq_3 = "clover.compare"(%d0, %c3) {pred = 0 : i32} : (si64, si64) -> i1
      scf.yield %d0_eq_3 : i1
    }
    %msg = "clover.literal"() {value = "shape condition failed"} : () -> !clover.string
    "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
    return
  }

  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "mode", type = si64},
      {name = "rank", type = si64}
    ],
    sym_name = "test.FormatOp"
  } : () -> ()

  func.func @verify_test.FormatOp(%arg0: !clover.typeref<test.FormatOp>) attributes {clover_base_op = "test.FormatOp"} {
    %mode = "clover.get_instance_member"(%arg0) {member_name = "mode"} : (!clover.typeref<test.FormatOp>) -> si64
    %rank = "clover.get_instance_member"(%arg0) {member_name = "rank"} : (!clover.typeref<test.FormatOp>) -> si64
    %cond = "clover.literal"() {value = false} : () -> i1
    %msg = "clover.format"(%mode, %rank) {fmt_pieces = ["invalid slice mode (mode ", ", input rank ", ")"]} : (si64, si64) -> !clover.string
    "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
    return
  }

  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "value", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ],
    sym_name = "test.ConstantIntOp"
  } : () -> ()

  func.func @verify_test.ConstantIntOp(%arg0: !clover.typeref<test.ConstantIntOp>) attributes {clover_base_op = "test.ConstantIntOp"} {
    %val = "clover.get_instance_member"(%arg0) {member_name = "value"} : (!clover.typeref<test.ConstantIntOp>) -> !clover.typeref<tensor>
    %opt = "clover.call"(%val) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
    %none = "clover.literal"() {value} : () -> !clover.optional<si64>
    %has = "clover.compare"(%opt, %none) {pred = 1 : i32} : (!clover.optional<si64>, !clover.optional<si64>) -> i1
    %msg = "clover.literal"() {value = "value must be constant"} : () -> !clover.string
    "clover.assert_"(%has, %msg) : (i1, !clover.string) -> ()
    return
  }
}
