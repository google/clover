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

// `range(n)` for a compile-time-constant `n` unrolls to a concrete initializer
// list, matching the Z3 backend, which likewise only accepts a concrete range.

// CHECK: #include <vector>
// CHECK: namespace mlir::test {
// CHECK: LogicalResult verify_range_ops(
// CHECK: int64_t [[N:v[0-9]+]] = 4;
// CHECK: std::vector<int64_t> [[R1:v[0-9]+]] = {};
// CHECK: [[R1]] = { 0, 1, 2, 3 };
// `len()` copies its operand into a temporary before calling `.size()`.
// CHECK: std::vector<int64_t> [[TMP:v[0-9]+]] = [[R1]];
// CHECK: size_t [[RAW_LEN:v[0-9]+]] = [[TMP]].size();
// CHECK: int64_t [[LEN:v[0-9]+]] = static_cast<int64_t>([[RAW_LEN]]);
// CHECK: int64_t [[Z:v[0-9]+]] = 0;
// CHECK: std::vector<int64_t> [[R2:v[0-9]+]] = {};
// CHECK: [[R2]] = { };
// CHECK: LogicalResult [[RES:v[0-9]+]] = success();
// CHECK: return [[RES]];
// CHECK: }

module {
  func.func @verify_range_ops() attributes {clover_base_op = "test.RangeOp"} {
    %n = "clover.literal"() {value = 4 : si64} : () -> si64
    %r1 = "clover.call"(%n) {callee = @range} : (si64) -> !clover.list<si64>
    %len = "clover.call"(%r1) {callee = @len} : (!clover.list<si64>) -> si64
    %z = "clover.literal"() {value = 0 : si64} : () -> si64
    %r2 = "clover.call"(%z) {callee = @range} : (si64) -> !clover.list<si64>
    return
  }
}
