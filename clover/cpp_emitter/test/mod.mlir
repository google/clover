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

// Python's `%` takes the sign of the divisor (`7 % -2 == -1`); C's `%` takes
// the sign of the dividend (`7 % -2 == 1`). `mod` is therefore emitted as
// `a - b * (a // b)`, which reuses the `floordiv` lowering and so is
// consistent with it by construction -- the identity
// `a == (a // b) * b + (a % b)` holds for free.

// CHECK: LogicalResult verify_mod(
// CHECK: int64_t [[A:v[0-9]+]] = -7;
// CHECK: int64_t [[B:v[0-9]+]] = 2;
// CHECK: int64_t [[Q:v[0-9]+]] = llvm::divideFloorSigned([[A]], [[B]]);
// CHECK: int64_t [[P:v[0-9]+]] = [[B]] * [[Q]];
// CHECK: int64_t [[R:v[0-9]+]] = [[A]] - [[P]];

// CHECK: float [[FA:v[0-9]+]] = -7
// CHECK: float [[FB:v[0-9]+]] = 2
// CHECK: float [[FD:v[0-9]+]] = [[FA]] / [[FB]];
// CHECK: float [[FQ:v[0-9]+]] = std::floor([[FD]]);
// CHECK: float [[FP:v[0-9]+]] = [[FB]] * [[FQ]];
// CHECK: float [[FR:v[0-9]+]] = [[FA]] - [[FP]];

module {
  func.func @verify_mod() attributes {clover_base_op = "test.ModOp"} {
    %a = "clover.literal"() {value = -7 : si64} : () -> si64
    %b = "clover.literal"() {value = 2 : si64} : () -> si64
    %r = clover.binop %a mod %b : si64
    %fa = "clover.literal"() {value = -7.0 : f32} : () -> f32
    %fb = "clover.literal"() {value = 2.0 : f32} : () -> f32
    %fr = clover.binop %fa mod %fb : f32
    return
  }
}
