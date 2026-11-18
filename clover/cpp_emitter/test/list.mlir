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

// CHECK: #include <algorithm>
// CHECK: #include <vector>
// CHECK: #include "llvm/ADT/STLExtras.h"
// CHECK: namespace mlir::test {
// CHECK: LogicalResult verify_list_ops(
// CHECK-SAME: int64_t [[ARG0:v[0-9]+]],
// CHECK-SAME: int64_t [[ARG1:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   std::vector<int64_t> [[VAR1:v[0-9]+]] = {};
// CHECK:   [[VAR1]] = { [[ARG0]], [[ARG1]] };
// CHECK:   std::vector<int64_t> [[VAR2:v[0-9]+]] = {};
// CHECK:   [[VAR2]] = { };
// CHECK:   std::vector<int64_t> [[VAR3:v[0-9]+]] = [[VAR1]];
// CHECK:   size_t [[RAW_LEN:v[0-9]+]] = [[VAR3]].size();
// CHECK:   int64_t [[VAR4:v[0-9]+]] = static_cast<int64_t>([[RAW_LEN]]);
// CHECK:   std::vector<int64_t> [[VAR5:v[0-9]+]] = [[VAR1]];
// CHECK:   bool [[VAR6:v[0-9]+]] = llvm::is_contained([[VAR5]], [[ARG0]]);
// CHECK:   std::vector<int64_t> [[VAR7:v[0-9]+]] = [[VAR1]];
// CHECK:   std::vector<int64_t> [[SLICE:v[0-9]+]] = {};
// CHECK:   {
// CHECK:   const int64_t n = static_cast<int64_t>([[VAR7]].size());
// CHECK:   const int64_t s_raw = [[ARG0]], e_raw = [[ARG1]];
// CHECK:   const int64_t s = std::clamp(s_raw < 0 ? s_raw + n : s_raw, int64_t{0}, n);
// CHECK:   const int64_t e = std::clamp(e_raw < 0 ? e_raw + n : e_raw, s, n);
// CHECK:   [[SLICE]] = std::vector<int64_t>([[VAR7]].begin() + s, [[VAR7]].begin() + e);
// CHECK:   }
// CHECK:   std::vector<int64_t> [[SLICE_VAL:v[0-9]+]] = [[SLICE]];
// CHECK:   std::vector<int64_t> [[VAR8:v[0-9]+]] = [[VAR1]];
// CHECK:   bool [[CMP:v[0-9]+]] = [[SLICE_VAL]] == [[VAR8]];
// CHECK:   LogicalResult [[RES:v[0-9]+]] = success();
// CHECK:   return [[RES]];
// CHECK: }

module {
  func.func @verify_list_ops(%arg0: si64, %arg1: si64) attributes {clover_base_op = "test.ListOp"} {
    %0 = "clover.list"(%arg0, %arg1) : (si64, si64) -> !clover.list<si64>
    %1 = "clover.list"() : () -> !clover.list<si64>
    %2 = "clover.call"(%0) {callee = @len} : (!clover.list<si64>) -> si64
    %3 = "clover.contains"(%0, %arg0) : (!clover.list<si64>, si64) -> i1
    %4 = "clover.slice"(%0, %arg0, %arg1) : (!clover.list<si64>, si64, si64) -> !clover.list<si64>
    %5 = "clover.compare"(%4, %0) {pred = 0 : i32} : (!clover.list<si64>, !clover.list<si64>) -> i1
    return
  }
}
