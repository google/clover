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

// CHECK: #include <string>
// CHECK: #include "llvm/Support/raw_ostream.h"
// CHECK: namespace mlir::test {
// CHECK: std::string format_helper(
// CHECK-SAME: Type [[DT:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   std::string [[OUT:v[0-9]+]] = {};
// CHECK:   { llvm::raw_string_ostream os([[OUT]]); os << [[DT]] << " is invalid"; }
// CHECK:   std::string [[RET:v[0-9]+]] = [[OUT]];
// CHECK:   return [[RET]];
// CHECK: }
// CHECK: LogicalResult verify_test_FormatOp(
// CHECK-SAME: FormatOp [[OP:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   int64_t [[MODE:v[0-9]+]] = [[OP]].getMode();
// CHECK:   int64_t [[RANK:v[0-9]+]] = [[OP]].getRank();
// CHECK:   bool [[COND:v[0-9]+]] = false;
// CHECK:   bool [[NEG:v[0-9]+]] = ![[COND]];
// CHECK:   if ([[NEG]]) {
// CHECK:     return [[OP]].emitOpError() << "invalid slice mode (mode " << [[MODE]] << ", input rank " << [[RANK]] << ")";
// CHECK:   }
// CHECK:   LogicalResult [[RES:v[0-9]+]] = success();
// CHECK:   return [[RES]];
// CHECK: }

module {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "mode", type = si64},
      {name = "rank", type = si64}
    ],
    sym_name = "test.FormatOp"
  } : () -> ()

  func.func @format_helper(%dt: !clover.clover_type<TYPE_META>) -> !clover.string {
    %msg = "clover.format"(%dt) {fmt_pieces = ["", " is invalid"]} : (!clover.clover_type<TYPE_META>) -> !clover.string
    return %msg : !clover.string
  }

  func.func @verify_test.FormatOp(%arg0: !clover.typeref<test.FormatOp>) attributes {clover_base_op = "test.FormatOp"} {
    %mode = "clover.get_instance_member"(%arg0) {member_name = "mode"} : (!clover.typeref<test.FormatOp>) -> si64
    %rank = "clover.get_instance_member"(%arg0) {member_name = "rank"} : (!clover.typeref<test.FormatOp>) -> si64
    %cond = "clover.literal"() {value = false} : () -> i1
    %msg = "clover.format"(%mode, %rank) {fmt_pieces = ["invalid slice mode (mode ", ", input rank ", ")"]} : (si64, si64) -> !clover.string
    "clover.assert_"(%cond, %msg) : (i1, !clover.string) -> ()
    return
  }
}
