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

// RUN: clover-opt %s --clover-cleanup | FileCheck %s

// Verify that the `--clover-cleanup` pipeline runs CSE, clover-canonicalize,
// and symbol-dce in sequence.

module {
  // 1. Used private helper is retained.
  // CHECK-LABEL: func.func private @used_helper(
  // CHECK:         return
  func.func private @used_helper(%arg0: i32) -> i32 {
    return %arg0 : i32
  }

  // 2. Unreferenced private helper is removed by symbol-dce.
  // CHECK-NOT: @unused_helper
  func.func private @unused_helper(%arg0: i32) -> i32 {
    return %arg0 : i32
  }

  // 3. Public entry point exercises CSE, clover-canonicalize, and call to used helper.
  // CHECK-LABEL: func.func @entry(
  // CHECK-SAME:    %[[C:.*]]: i1, %[[A:.*]]: i32, %[[B:.*]]: i32) -> (si64, i32, i32) {
  // CHECK-DAG:     %[[ONE:.*]] = clover.literal 1 : si64 -> si64
  // CHECK-DAG:     %[[ZERO:.*]] = clover.literal 0 : si64 -> si64
  // CHECK:         %[[SEL:.*]] = arith.select %[[C]], %[[ONE]], %[[ZERO]] : si64
  // CHECK-NOT:     arith.extui
  // CHECK:         %[[ADD:.*]] = clover.binop %[[A]] add %[[B]] : i32
  // CHECK-NOT:     clover.binop
  // CHECK:         %[[CALL:.*]] = clover.call @used_helper(%[[ADD]]) : (i32) -> i32
  // CHECK:         return %[[SEL]], %[[ADD]], %[[CALL]]
  func.func @entry(%c: i1, %a: i32, %b: i32) -> (si64, i32, i32) {
    // clover-canonicalize: value-only scf.if -> arith.select
    %one = clover.literal 1 : si64 -> si64
    %zero = clover.literal 0 : si64 -> si64
    %sel = scf.if %c -> (si64) {
      scf.yield %one : si64
    } else {
      scf.yield %zero : si64
    }

    // CSE: duplicate binop reduced to single op
    %add0 = clover.binop %a add %b : i32
    %add1 = clover.binop %a add %b : i32

    // Retained call to private helper
    %call = clover.call @used_helper(%add0) : (i32) -> i32

    return %sel, %add1, %call : si64, i32, i32
  }
}
