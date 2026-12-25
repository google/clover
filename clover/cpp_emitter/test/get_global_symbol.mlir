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

// CHECK: #include <cstdint>
// CHECK: #include <limits>
// CHECK: #include "mlir/AsmParser/AsmParser.h"
// CHECK: #include "mlir/Dialect/Quant/IR/QuantTypes.h"
// CHECK: namespace mlir::test {
// CHECK: namespace {
// CHECK: bool is_f16_tensor(Value [[H_ARG:v[0-9]+]]) {
// CHECK:   MLIRContext* [[H_CTX:v[0-9]+]] = [[H_ARG]].getContext();
// CHECK:   Type [[H_TYPE:v[0-9]+]] = parseType(llvm::StringRef("f16"), [[H_CTX]]);
// CHECK:   bool [[MIN_CMP:v[0-9]+]] = std::numeric_limits<int64_t>::min() == std::numeric_limits<int64_t>::min();
// CHECK: }
// CHECK: }  // namespace
// CHECK: LogicalResult verify_test_PoolingOp(
// CHECK-SAME: PoolingOp [[ARG0:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   MLIRContext* [[CTX:v[0-9]+]] = [[ARG0]].getContext();
// CHECK:   Type [[VAL:v[0-9]+]] = parseType(llvm::StringRef("f16"), [[CTX]]);
// CHECK:   MLIRContext* [[CTX2:v[0-9]+]] = [[ARG0]].getContext();
// CHECK:   Type [[VAL2:v[0-9]+]] = parseType(llvm::StringRef("complex<f32>"), [[CTX2]]);
// CHECK-NOT: parseType(llvm::StringRef("f32")
// CHECK:   bool [[IS_QUANT:v[0-9]+]] = llvm::isa_and_present<quant::QuantizedType>([[VAL2]]);
// CHECK:   bool [[IS_FLOAT:v[0-9]+]] = llvm::isa_and_present<FloatType>([[VAL2]]);
// CHECK:   bool [[IS_COMPLEX:v[0-9]+]] = llvm::isa_and_present<ComplexType>([[VAL2]]);
// CHECK:   MLIRContext* [[CTX3:v[0-9]+]] = [[ARG0]].getContext();
// CHECK:   Type [[VAL3:v[0-9]+]] = parseType(llvm::StringRef("complex<f32>"), [[CTX3]]);
// CHECK:   bool [[IS_COMPLEX_F32:v[0-9]+]] = [[VAL2]] == [[VAL3]];
// Exercises dotted global-symbol namespace mapping only (not valid C++).
// CHECK:   bool [[DOTTED_CMP:v[0-9]+]] = TFL::OneHotOp == TFL::OneHotOp;
// CHECK:   LogicalResult [[RES:v[0-9]+]] = success();
// CHECK:   return [[RES]];
// CHECK: }

module {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    sym_name = "test.PoolingOp",
    members = []
  } : () -> ()
  "clover.declare_struct"() {
    cpp_namespace = "::mlir::TFL",
    sym_name = "tfl.OneHotOp",
    members = []
  } : () -> ()
  func.func @is_f16_tensor(%arg0: !clover.typeref<tensor>) -> i1 {
    %0 = "clover.get_global_symbol"() {name = @f16} : () -> !clover.clover_type<TYPE_META>
    %1 = "clover.literal"() {value = -9223372036854775808 : si64} : () -> si64
    %2 = "clover.compare"(%0, %0) {pred = 0 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    %3 = "clover.compare"(%1, %1) {pred = 0 : i32} : (si64, si64) -> i1
    func.return %2 : i1
  }
  func.func @verify_test.PoolingOp(%arg0: !clover.typeref<test.PoolingOp>) attributes {clover_base_op = "test.PoolingOp"} {
    %0 = "clover.get_global_symbol"() {name = @f16} : () -> !clover.clover_type<TYPE_META>
    %1 = "clover.get_global_symbol"() {name = @ComplexF32} : () -> !clover.clover_type<TYPE_META>
    %2 = "clover.get_global_symbol"() {name = @quantized} : () -> !clover.clover_type<TYPE_META>
    %3 = "clover.call"(%1, %2) {callee = @isinstance} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    %4 = "clover.get_global_symbol"() {name = @float} : () -> !clover.clover_type<TYPE_META>
    %5 = "clover.call"(%1, %4) {callee = @isinstance} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    %6 = "clover.get_global_symbol"() {name = @complex} : () -> !clover.clover_type<TYPE_META>
    %7 = "clover.call"(%1, %6) {callee = @isinstance} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    %8 = "clover.get_global_symbol"() {name = @"complex<f32>"} : () -> !clover.clover_type<TYPE_META>
    %9 = "clover.call"(%1, %8) {callee = @isinstance} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    // Exercises dotted global-symbol namespace mapping only (not valid C++).
    %10 = "clover.get_global_symbol"() {name = @tfl.OneHotOp} : () -> !clover.clover_type<TYPE_META>
    %11 = "clover.compare"(%10, %10) {pred = 0 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    func.return
  }
}

