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

// Backend-parity coverage for `clover.cast` integer widening.

// CHECK: LogicalResult verify_widened_compare(int32_t [[NARROW:v[0-9]+]],
// CHECK-SAME: int64_t [[WIDE:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   int64_t [[WIDENED:v[0-9]+]] = (int64_t) [[NARROW]];
// CHECK:   bool {{v[0-9]+}} = [[WIDENED]] < [[WIDE]];

// CHECK: LogicalResult verify_widened_arithmetic(int64_t [[A:v[0-9]+]],
// CHECK-SAME: int32_t [[B:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   int64_t [[BW:v[0-9]+]] = (int64_t) [[B]];
// CHECK:   int64_t {{v[0-9]+}} = [[A]] * [[BW]];

module {
  func.func @verify_widened_compare(%narrow: i32, %wide: si64) attributes {clover_base_op = "test.CastOp"} {
    %widened = clover.cast %narrow : i32 to si64
    %lt = clover.compare %widened lt %wide : si64
    return
  }

  func.func @verify_widened_arithmetic(%a: si64, %b: i32) attributes {clover_base_op = "test.CastOp"} {
    %bw = clover.cast %b : i32 to si64
    %product = clover.binop %a mul %bw : si64
    return
  }
}
