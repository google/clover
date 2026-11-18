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

// Backend-parity coverage for `all()` / `any()`. cloverc unrolls them entirely
// in the frontend, so what actually reaches a backend is just a chain of
// `clover.binop{logical_and|logical_or}` plus, for the empty case, a
// `clover.literal`. This pins the C++ side of that contract; the Z3 side is
// pinned by `z3_emitter_test.test_boolean_reduction_chains_lower`.

// CHECK: LogicalResult verify_reductions(
// CHECK-SAME: bool [[A:v[0-9]+]],
// CHECK-SAME: bool [[B:v[0-9]+]],
// CHECK-SAME: bool [[C:v[0-9]+]]
// CHECK-SAME: ) {

// all([a, b, c])
// CHECK: bool [[AND1:v[0-9]+]] = [[A]] && [[B]];
// CHECK: bool [[AND2:v[0-9]+]] = [[AND1]] && [[C]];

// any([a, b, c])
// CHECK: bool [[OR1:v[0-9]+]] = [[A]] || [[B]];
// CHECK: bool [[OR2:v[0-9]+]] = [[OR1]] || [[C]];

// all([]) and any([]) are plain constants.
// CHECK: bool [[VACTRUE:v[0-9]+]] = true;
// CHECK: bool [[VACFALSE:v[0-9]+]] = false;

// CHECK: LogicalResult [[RES:v[0-9]+]] = success();
// CHECK: return [[RES]];

module {
  func.func @verify_reductions(%a: i1, %b: i1, %c: i1) attributes {clover_base_op = "test.ReductionOp"} {
    %and1 = clover.binop %a logical_and %b : i1
    %and2 = clover.binop %and1 logical_and %c : i1
    %or1 = clover.binop %a logical_or %b : i1
    %or2 = clover.binop %or1 logical_or %c : i1
    %vac_true = "clover.literal"() {value = true} : () -> i1
    %vac_false = "clover.literal"() {value = false} : () -> i1
    return
  }
}
