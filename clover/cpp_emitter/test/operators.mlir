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
// CHECK: #include <string>
// CHECK: namespace mlir::test {
// CHECK: LogicalResult verify_test_ops(
// CHECK-SAME: int64_t [[ARG0:v[0-9]+]],
// CHECK-SAME: int64_t [[ARG1:v[0-9]+]]
// CHECK-SAME: ) {

// CHECK: [[ADD:v[0-9]+]] = [[ARG0]] + [[ARG1]];
// CHECK: [[SUB:v[0-9]+]] = [[ARG0]] - [[ARG1]];
// CHECK: [[MUL:v[0-9]+]] = [[ARG0]] * [[ARG1]];
// CHECK: [[DIV:v[0-9]+]] = [[ARG0]] / [[ARG1]];
// CHECK: [[FLOORDIV:v[0-9]+]] = llvm::divideFloorSigned([[ARG0]], [[ARG1]]);
// `%` expands to Python's `a - b * (a // b)`; see mod.mlir.
// CHECK: [[MODQ:v[0-9]+]] = llvm::divideFloorSigned([[ARG0]], [[ARG1]]);
// CHECK: [[MODP:v[0-9]+]] = [[ARG1]] * [[MODQ]];
// CHECK: [[MOD:v[0-9]+]] = [[ARG0]] - [[MODP]];
// CHECK: [[LSHIFT:v[0-9]+]] = [[ARG0]] << [[ARG1]];
// CHECK: [[RSHIFT:v[0-9]+]] = [[ARG0]] >> [[ARG1]];
// CHECK: [[BITOR:v[0-9]+]] = [[ARG0]] | [[ARG1]];
// CHECK: [[BITXOR:v[0-9]+]] = [[ARG0]] ^ [[ARG1]];
// CHECK: [[BITAND:v[0-9]+]] = [[ARG0]] & [[ARG1]];
// CHECK: [[C32:v[0-9]+]] = 42;
// CHECK: [[C64:v[0-9]+]] = 100;
// CHECK: [[CBOOL:v[0-9]+]] = true;
// CHECK: [[RES:v[0-9]+]] = success();
// CHECK: return [[RES]];

module {
  func.func @verify_test_ops(%arg0: si64, %arg1: si64) attributes {clover_base_op = "test.OpsOp"} {
    %0 = clover.binop %arg0 add %arg1 : si64
    %1 = clover.binop %arg0 sub %arg1 : si64
    %2 = clover.binop %arg0 mul %arg1 : si64
    %3 = clover.binop %arg0 div %arg1 : si64
    %4 = clover.binop %arg0 floordiv %arg1 : si64
    %5 = clover.binop %arg0 mod %arg1 : si64
    %6 = clover.binop %arg0 lshift %arg1 : si64
    %7 = clover.binop %arg0 rshift %arg1 : si64
    %8 = clover.binop %arg0 bitor %arg1 : si64
    %9 = clover.binop %arg0 bitxor %arg1 : si64
    %10 = clover.binop %arg0 bitand %arg1 : si64
    %11 = clover.literal 42 : i32 -> i32
    %12 = clover.literal 100 : si64 -> si64
    %13 = clover.literal true -> i1
    return
  }
}
