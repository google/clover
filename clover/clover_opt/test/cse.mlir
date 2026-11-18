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

// RUN: clover-opt %s --pass-pipeline='builtin.module(func.func(cse))' | FileCheck %s

module {
  clover.declare_fn @side_effect_fn : (i32) -> i32

  // 1. Binary operations: two identical clover.binop calls in the same block are reduced to one.
  // CHECK-LABEL: func.func @test_cse_binop(
  // CHECK-SAME:    %[[A:.*]]: i32, %[[B:.*]]: i32) -> (i32, i32) {
  // CHECK-NEXT:   %[[BINOP:.*]] = clover.binop %[[A]] add %[[B]] : i32
  // CHECK-NOT:    clover.binop
  // CHECK:        return %[[BINOP]], %[[BINOP]] : i32, i32
  func.func @test_cse_binop(%a: i32, %b: i32) -> (i32, i32) {
    %0 = clover.binop %a add %b : i32
    %1 = clover.binop %a add %b : i32
    return %0, %1 : i32, i32
  }

  // 2. Comparisons: two identical clover.compare calls are reduced to one.
  // CHECK-LABEL: func.func @test_cse_compare(
  // CHECK-SAME:    %[[A:.*]]: i32, %[[B:.*]]: i32) -> (i1, i1) {
  // CHECK-NEXT:   %[[CMP:.*]] = clover.compare %[[A]] eq %[[B]] : i32
  // CHECK-NOT:    clover.compare
  // CHECK:        return %[[CMP]], %[[CMP]] : i1, i1
  func.func @test_cse_compare(%a: i32, %b: i32) -> (i1, i1) {
    %0 = clover.compare %a eq %b : i32
    %1 = clover.compare %a eq %b : i32
    return %0, %1 : i1, i1
  }

  // 3. Unary operations: two identical clover.unaryop calls are reduced to one.
  // CHECK-LABEL: func.func @test_cse_unaryop(
  // CHECK-SAME:    %[[A:.*]]: i32) -> (i32, i32) {
  // CHECK-NEXT:   %[[UNARY:.*]] = clover.unaryop neg %[[A]] : i32
  // CHECK-NOT:    clover.unaryop
  // CHECK:        return %[[UNARY]], %[[UNARY]] : i32, i32
  func.func @test_cse_unaryop(%a: i32) -> (i32, i32) {
    %0 = clover.unaryop neg %a : i32
    %1 = clover.unaryop neg %a : i32
    return %0, %1 : i32, i32
  }

  // 4. Member accessors: duplicate get_instance_member and get_scoped_member calls are deduplicated.
  // CHECK-LABEL: func.func @test_cse_get_instance_member(
  // CHECK-SAME:    %[[STRUCT:.*]]: !clover.clover_type<STRUCT>) -> (i32, i32) {
  // CHECK-NEXT:   %[[MEM:.*]] = clover.get_instance_member %[[STRUCT]]["field1"] : (!clover.clover_type<STRUCT>) -> i32
  // CHECK-NOT:    clover.get_instance_member
  // CHECK:        return %[[MEM]], %[[MEM]] : i32, i32
  func.func @test_cse_get_instance_member(%struct_val: !clover.clover_type<STRUCT>) -> (i32, i32) {
    %0 = clover.get_instance_member %struct_val["field1"] : (!clover.clover_type<STRUCT>) -> i32
    %1 = clover.get_instance_member %struct_val["field1"] : (!clover.clover_type<STRUCT>) -> i32
    return %0, %1 : i32, i32
  }

  // CHECK-LABEL: func.func @test_cse_get_scoped_member(
  // CHECK-SAME:    %[[STRUCT:.*]]: !clover.clover_type<STRUCT>) -> (i32, i32) {
  // CHECK-NEXT:   %[[MEM:.*]] = clover.get_scoped_member %[[STRUCT]]["field2"] : (!clover.clover_type<STRUCT>) -> i32
  // CHECK-NOT:    clover.get_scoped_member
  // CHECK:        return %[[MEM]], %[[MEM]] : i32, i32
  func.func @test_cse_get_scoped_member(%struct_val: !clover.clover_type<STRUCT>) -> (i32, i32) {
    %0 = clover.get_scoped_member %struct_val["field2"] : (!clover.clover_type<STRUCT>) -> i32
    %1 = clover.get_scoped_member %struct_val["field2"] : (!clover.clover_type<STRUCT>) -> i32
    return %0, %1 : i32, i32
  }

  // 5. Lists: duplicate clover.list calls with identical elements are deduplicated.
  // CHECK-LABEL: func.func @test_cse_list(
  // CHECK-SAME:    %[[A:.*]]: i32, %[[B:.*]]: i32) -> (!clover.clover_type<TUPLE>, !clover.clover_type<TUPLE>) {
  // CHECK-NEXT:   %[[LIST:.*]] = clover.list %[[A]], %[[B]] : i32, i32 : !clover.clover_type<TUPLE>
  // CHECK-NOT:    clover.list
  // CHECK:        return %[[LIST]], %[[LIST]] : !clover.clover_type<TUPLE>, !clover.clover_type<TUPLE>
  func.func @test_cse_list(%a: i32, %b: i32) -> (!clover.clover_type<TUPLE>, !clover.clover_type<TUPLE>) {
    %0 = clover.list %a, %b : i32, i32 : !clover.clover_type<TUPLE>
    %1 = clover.list %a, %b : i32, i32 : !clover.clover_type<TUPLE>
    return %0, %1 : !clover.clover_type<TUPLE>, !clover.clover_type<TUPLE>
  }

  // 6. Dominating blocks: redundant pure operations across nested dominating blocks are eliminated.
  // CHECK-LABEL: func.func @test_cse_dominating_blocks(
  // CHECK-SAME:    %[[COND:.*]]: i1, %[[A:.*]]: i32, %[[B:.*]]: i32) -> (i32, i32) {
  // CHECK-NEXT:   %[[BINOP:.*]] = clover.binop %[[A]] add %[[B]] : i32
  // CHECK-NEXT:   %[[RES:.*]] = scf.if %[[COND]] -> (i32) {
  // CHECK-NOT:      clover.binop
  // CHECK:          scf.yield %[[BINOP]] : i32
  // CHECK:        } else {
  // CHECK-NOT:      clover.binop
  // CHECK:          scf.yield %[[BINOP]] : i32
  // CHECK:        }
  // CHECK-NEXT:   return %[[BINOP]], %[[RES]] : i32, i32
  func.func @test_cse_dominating_blocks(%cond: i1, %a: i32, %b: i32) -> (i32, i32) {
    %0 = clover.binop %a add %b : i32
    %res = scf.if %cond -> (i32) {
      %1 = clover.binop %a add %b : i32
      scf.yield %1 : i32
    } else {
      %2 = clover.binop %a add %b : i32
      scf.yield %2 : i32
    }
    return %0, %res : i32, i32
  }

  // 7. Side-effect safety check: duplicate clover.call operations are preserved.
  // CHECK-LABEL: func.func @test_cse_impure_call_preserved(
  // CHECK-SAME:    %[[A:.*]]: i32) -> (i32, i32) {
  // CHECK-NEXT:   %[[C1:.*]] = clover.call @side_effect_fn(%[[A]]) : (i32) -> i32
  // CHECK-NEXT:   %[[C2:.*]] = clover.call @side_effect_fn(%[[A]]) : (i32) -> i32
  // CHECK-NEXT:   return %[[C1]], %[[C2]] : i32, i32
  func.func @test_cse_impure_call_preserved(%a: i32) -> (i32, i32) {
    %0 = clover.call @side_effect_fn(%a) : (i32) -> i32
    %1 = clover.call @side_effect_fn(%a) : (i32) -> i32
    return %0, %1 : i32, i32
  }

  // 8. Side-effect safety check: duplicate clover.assert_ operations are preserved.
  // CHECK-LABEL: func.func @test_cse_impure_assert_preserved(
  // CHECK-SAME:    %[[COND:.*]]: i1, %[[MSG:.*]]: !clover.string) {
  // CHECK-NEXT:   clover.assert_ %[[COND]] : i1, %[[MSG]]
  // CHECK-NEXT:   clover.assert_ %[[COND]] : i1, %[[MSG]]
  // CHECK-NEXT:   return
  func.func @test_cse_impure_assert_preserved(%cond: i1, %msg: !clover.string) {
    clover.assert_ %cond : i1, %msg
    clover.assert_ %cond : i1, %msg
    return
  }
}
