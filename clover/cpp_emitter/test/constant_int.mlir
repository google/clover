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

// CHECK: #include "mlir/IR/Matchers.h"
// CHECK: namespace mlir::test {
// CHECK: LogicalResult verify_test_ConstantIntOp(
// CHECK-SAME: ConstantIntOp [[OP:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   Value [[VAL:v[0-9]+]] = *([[OP]].getODSOperands(0).begin());
// CHECK:   std::optional<int64_t> [[OPT:v[0-9]+]] = {};
// CHECK:   {
// CHECK:     DenseIntElementsAttr attr;
// CHECK:     if (matchPattern([[VAL]], m_Constant(&attr)) && attr.isSplat()) {
// CHECK:       const std::optional<int64_t> num_elements = attr.getType().tryGetNumElements();
// CHECK:       if (num_elements.has_value() && *num_elements > 0) {
// CHECK:         const llvm::APInt splat = attr.getSplatValue<llvm::APInt>();
// CHECK:         const bool is_unsigned = attr.getElementType().isUnsignedInteger();
// CHECK:         if (splat.getBitWidth() > 0 && (is_unsigned ? splat.getActiveBits() <= 63 : (splat.getBitWidth() <= 64 || splat.getSignificantBits() <= 64))) {
// CHECK:           [[OPT]] = is_unsigned ? static_cast<int64_t>(splat.getZExtValue()) : splat.getSExtValue();
// CHECK:         }
// CHECK:       }
// CHECK:     }
// CHECK:   }
// CHECK:   bool [[HAS:v[0-9]+]] = {{v[0-9]+}} != std::nullopt;
// CHECK:   bool [[NEG:v[0-9]+]] = ![[HAS]];
// CHECK:   if ([[NEG]]) {
// CHECK:     LogicalResult [[ERR:v[0-9]+]] = [[OP]].emitOpError("value must be constant");
// CHECK:     return [[ERR]];
// CHECK:   }
// CHECK:   LogicalResult [[RES:v[0-9]+]] = success();
// CHECK:   return [[RES]];
// CHECK: }

module {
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
