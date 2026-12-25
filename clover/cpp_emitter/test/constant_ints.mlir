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

// `clover.constant_ints` matches a constant `DenseIntElementsAttr` operand
// of any rank and extracts its elements into a `std::optional<std::vector<int64_t>>`.

// CHECK: #include "mlir/IR/Matchers.h"
// CHECK: namespace mlir::test {
// CHECK: LogicalResult verify_test_ConstantIntsOp(
// CHECK-SAME: ConstantIntsOp [[OP:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   Value [[VAL:v[0-9]+]] = *([[OP]].getODSOperands(0).begin());
// CHECK:   std::optional<std::vector<int64_t>> [[OPT:v[0-9]+]] = {};
// CHECK:   {
// CHECK:     DenseIntElementsAttr attr;
// CHECK:     constexpr int64_t kMaxConstantIntsElements = 4096;
// CHECK:     if (matchPattern([[VAL]], m_Constant(&attr))) {
// CHECK:       const std::optional<int64_t> num_elements = attr.getType().tryGetNumElements();
// CHECK:       if (num_elements.has_value() && *num_elements >= 0 && *num_elements <= kMaxConstantIntsElements) {
// CHECK:         std::vector<int64_t> values;
// CHECK:         values.reserve(static_cast<size_t>(*num_elements));
// CHECK:         const bool is_unsigned = attr.getElementType().isUnsignedInteger();
// CHECK:         bool fits_int64 = true;
// CHECK:         for (const llvm::APInt& value : attr.getValues<llvm::APInt>()) {
// CHECK:           if (value.getBitWidth() == 0 || (is_unsigned ? value.getActiveBits() > 63 : (value.getBitWidth() > 64 && value.getSignificantBits() > 64))) {
// CHECK:             fits_int64 = false;
// CHECK:             break;
// CHECK:           }
// CHECK:           values.push_back(is_unsigned ? static_cast<int64_t>(value.getZExtValue()) : value.getSExtValue());
// CHECK:         }
// CHECK:         if (fits_int64) {
// CHECK:           [[OPT]] = std::move(values);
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

module {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "value", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
    ],
    sym_name = "test.ConstantIntsOp"
  } : () -> ()

  func.func @verify_test.ConstantIntsOp(%arg0: !clover.typeref<test.ConstantIntsOp>) attributes {clover_base_op = "test.ConstantIntsOp"} {
    %val = "clover.get_instance_member"(%arg0) {member_name = "value"} : (!clover.typeref<test.ConstantIntsOp>) -> !clover.typeref<tensor>
    %opt = "clover.call"(%val) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
    %none = "clover.literal"() {value} : () -> !clover.optional<!clover.list<si64>>
    %has = "clover.compare"(%opt, %none) {pred = 1 : i32} : (!clover.optional<!clover.list<si64>>, !clover.optional<!clover.list<si64>>) -> i1
    %msg = "clover.literal"() {value = "value must be constant"} : () -> !clover.string
    "clover.assert_"(%has, %msg) : (i1, !clover.string) -> ()
    return
  }
}
