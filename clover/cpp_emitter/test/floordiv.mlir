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

// Python's `//` floors; C's `/` truncates toward zero. They disagree whenever
// exactly one operand is negative (`-7 // 2 == -4`, but `-7 / 2 == -3`), so
// integer `floordiv` lowers to `llvm::divideFloorSigned` rather than `/`.
// Float `//` floors the quotient, matching Python's float floor division.

// CHECK: #include "llvm/Support/MathExtras.h"
// CHECK: LogicalResult verify_floordiv(
// CHECK: int64_t [[A:v[0-9]+]] = -7;
// CHECK: int64_t [[B:v[0-9]+]] = 2;
// CHECK: int64_t [[Q:v[0-9]+]] = llvm::divideFloorSigned([[A]], [[B]]);
// CHECK: float [[FA:v[0-9]+]] = -7
// CHECK: float [[FB:v[0-9]+]] = 2
// CHECK: float [[FQ:v[0-9]+]] = [[FA]] / [[FB]];
// CHECK: float [[FF:v[0-9]+]] = std::floor([[FQ]]);

// Plain `/` is unaffected.
// CHECK: int64_t [[D:v[0-9]+]] = [[A]] / [[B]];

module {
  func.func @verify_floordiv() attributes {clover_base_op = "test.FloordivOp"} {
    %a = "clover.literal"() {value = -7 : si64} : () -> si64
    %b = "clover.literal"() {value = 2 : si64} : () -> si64
    %q = clover.binop %a floordiv %b : si64
    %fa = "clover.literal"() {value = -7.0 : f32} : () -> f32
    %fb = "clover.literal"() {value = 2.0 : f32} : () -> f32
    %fq = clover.binop %fa floordiv %fb : f32
    %d = clover.binop %a div %b : si64
    return
  }
}
