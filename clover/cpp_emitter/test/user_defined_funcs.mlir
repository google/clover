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

// CHECK: #include <cmath>
// CHECK: #include <optional>
// CHECK: #include <string>
// CHECK: #include <vector>
// CHECK: namespace mlir::test {

// CHECK: namespace {
// CHECK: LogicalResult fallible_void_helper(
// CHECK-SAME: bool [[VOID_COND:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   bool [[NOT_COND:v[0-9]+]] = ![[VOID_COND]];
// CHECK:   if ([[NOT_COND]]) {
// CHECK:     return failure();
// CHECK:   }
// CHECK:   LogicalResult [[SUCCESS:v[0-9]+]] = success();
// CHECK:   return [[SUCCESS]];
// CHECK: }
// CHECK: FailureOr<int64_t> fallible_int_helper(
// CHECK-SAME: bool [[INT_COND:v[0-9]+]],
// CHECK-SAME: int64_t [[INT_VAL:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   bool [[NOT_INT_COND:v[0-9]+]] = ![[INT_COND]];
// CHECK:   if ([[NOT_INT_COND]]) {
// CHECK:     return failure();
// CHECK:   }
// CHECK:   FailureOr<int64_t> [[RET_INT:v[0-9]+]] = FailureOr<int64_t>([[INT_VAL]]);
// CHECK:   return [[RET_INT]];
// CHECK: }
// CHECK: void my_void_func() {
// CHECK:   return;
// CHECK: }
// CHECK: int64_t my_int_func(
// CHECK-SAME: int64_t [[ARG0:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   return [[ARG0]];
// CHECK: }
// CHECK: std::optional<int64_t> my_optional_func(
// CHECK-SAME: std::optional<int64_t> [[OPT_ARG0:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   return [[OPT_ARG0]];
// CHECK: }
// CHECK: std::vector<int64_t> my_list_func(
// CHECK-SAME: std::vector<int64_t> [[LIST_ARG0:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   return [[LIST_ARG0]];
// CHECK: }
// CHECK: }  // namespace

// CHECK: LogicalResult verify_clover_Op(
// CHECK-SAME: int64_t [[VAR0:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   int64_t [[VAR1:v[0-9]+]] = ::mlir::test::my_int_func([[VAR0]]);
// CHECK:   ::mlir::test::my_void_func();
// CHECK:   LogicalResult [[CALL_VOID:v[0-9]+]] = ::mlir::test::fallible_void_helper(
// CHECK:   if (failed([[CALL_VOID]])) return failure();
// CHECK:   FailureOr<int64_t> [[CALL_INT:v[0-9]+]] = ::mlir::test::fallible_int_helper(
// CHECK:   if (failed([[CALL_INT]])) return failure();
// CHECK:   int64_t [[UNWRAPPED:v[0-9]+]] = 0;
// CHECK:   [[UNWRAPPED]] = *[[CALL_INT]];
// CHECK:   LogicalResult [[RES:v[0-9]+]] = success();
// CHECK:   return [[RES]];
// CHECK: }

// CHECK: } // namespace mlir::test

module {
  func.func @fallible_void_helper(%arg0: i1) {
    %msg = "clover.literal"() {value = "void failure"} : () -> !clover.string
    "clover.assert_"(%arg0, %msg) : (i1, !clover.string) -> ()
    return
  }

  func.func @fallible_int_helper(%arg0: i1, %arg1: si64) -> si64 {
    %msg = "clover.literal"() {value = "int failure"} : () -> !clover.string
    "clover.assert_"(%arg0, %msg) : (i1, !clover.string) -> ()
    return %arg1 : si64
  }

  func.func @my_void_func() {
    return
  }

  func.func @my_int_func(%arg0: si64) -> si64 {
    return %arg0 : si64
  }

  func.func @my_optional_func(%arg0: !clover.optional<si64>) -> !clover.optional<si64> {
    return %arg0 : !clover.optional<si64>
  }

  func.func @my_list_func(%arg0: !clover.list<si64>) -> !clover.list<si64> {
    return %arg0 : !clover.list<si64>
  }

  func.func @verify_clover.Op(%arg0: si64) attributes {clover_base_op = "clover.Op"} {
    %0 = "clover.call"(%arg0) {callee = @my_int_func} : (si64) -> si64
    %1 = "clover.call"() {callee = @my_void_func} : () -> !clover.none
    %true = "clover.literal"() {value = true} : () -> i1
    "clover.call"(%true) {callee = @fallible_void_helper} : (i1) -> !clover.none
    %2 = "clover.call"(%true, %arg0) {callee = @fallible_int_helper} : (i1, si64) -> si64
    return
  }
}
