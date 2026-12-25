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

// RUN: clover-opt %s --pass-pipeline='builtin.module(func.func(clover-canonicalize))' | FileCheck %s

// `clover-canonicalize` turns value-only `scf.if`s into `arith.select` but
// skips `arith.select`'s own patterns, which would rewrite a signed
// `select(%c, 1, 0)` into an invalid `arith.extui ... -> si64`.

module {
  // CHECK-LABEL: func.func @signed_select_of_constants(
  // CHECK-SAME:    %[[C:.*]]: i1) -> si64 {
  // CHECK-DAG:    %[[ONE:.*]] = clover.literal 1 : si64 -> si64
  // CHECK-DAG:    %[[ZERO:.*]] = clover.literal 0 : si64 -> si64
  // CHECK:        %[[SEL:.*]] = arith.select %[[C]], %[[ONE]], %[[ZERO]] : si64
  // CHECK-NOT:    arith.extui
  // CHECK:        return %[[SEL]] : si64
  func.func @signed_select_of_constants(%c: i1) -> si64 {
    %one = clover.literal 1 : si64 -> si64
    %zero = clover.literal 0 : si64 -> si64
    %r = scf.if %c -> (si64) {
      scf.yield %one : si64
    } else {
      scf.yield %zero : si64
    }
    return %r : si64
  }

  // Other canonicalizations (here, folding a constant-condition `scf.if`)
  // still apply.
  // CHECK-LABEL: func.func @constant_condition(
  // CHECK-NOT:    scf.if
  // CHECK:        return %arg0 : si64
  func.func @constant_condition(%a: si64, %b: si64) -> si64 {
    %true = arith.constant true
    %r = scf.if %true -> (si64) {
      scf.yield %a : si64
    } else {
      scf.yield %b : si64
    }
    return %r : si64
  }

  // Constant and reflexive integer comparisons fold to `clover.literal`
  // (avoiding tautological `v == v` after unrolling + CSE) and unlock dead
  // `scf.if` branch elimination.
  // CHECK-LABEL: func.func @fold_unrolled_compare_and_if(
  // CHECK-NOT:    clover.compare
  // CHECK-NOT:    scf.if
  // CHECK:        return %arg0 : si64
  func.func @fold_unrolled_compare_and_if(%a: si64, %b: si64) -> si64 {
    %c0 = clover.literal 0 : si64 -> si64
    %cmp = clover.compare %c0 eq %c0 : si64
    %r = scf.if %cmp -> (si64) {
      scf.yield %a : si64
    } else {
      scf.yield %b : si64
    }
    return %r : si64
  }

  // Non-constant reflexive integer comparison folds to `true`.
  // CHECK-LABEL: func.func @fold_reflexive_int_compare(
  // CHECK-NOT:    clover.compare
  // CHECK:        %[[TRUE:.*]] = clover.literal true -> i1
  // CHECK:        return %[[TRUE]] : i1
  func.func @fold_reflexive_int_compare(%x: si64) -> i1 {
    %cmp = clover.compare %x eq %x : si64
    return %cmp : i1
  }

  // Reflexive float comparison must NOT fold because `NaN != NaN`.
  // CHECK-LABEL: func.func @keep_reflexive_float_compare(
  // CHECK:        %[[CMP:.*]] = clover.compare %arg0 eq %arg0 : f32
  // CHECK:        return %[[CMP]] : i1
  func.func @keep_reflexive_float_compare(%x: f32) -> i1 {
    %cmp = clover.compare %x eq %x : f32
    return %cmp : i1
  }
}
