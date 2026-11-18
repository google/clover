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

// RUN: clover-opt %s --canonicalize | FileCheck %s

module {
  clover.declare_fn @side_effect_fn : (i32) -> i32

  // 1. Dead pure ops with zero uses are pruned.
  // CHECK-LABEL: func.func @test_dce_pure_ops(
  // CHECK-SAME:    %[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[STRUCT:.*]]: !clover.clover_type<STRUCT>) {
  // CHECK-NOT:    clover.binop
  // CHECK-NOT:    clover.compare
  // CHECK-NOT:    clover.unaryop
  // CHECK-NOT:    clover.literal
  // CHECK-NOT:    clover.get_instance_member
  // CHECK-NOT:    clover.get_scoped_member
  // CHECK-NOT:    clover.list
  // CHECK-NOT:    clover.get_global_symbol
  // CHECK:        return
  func.func @test_dce_pure_ops(%arg0: i32, %arg1: i32, %struct_val: !clover.clover_type<STRUCT>) {
    %binop = clover.binop %arg0 add %arg1 : i32
    %cmp = clover.compare %arg0 eq %arg1 : i32
    %unary = clover.unaryop neg %arg0 : i32
    %lit_int = clover.literal 42 : i32 -> i32
    %lit_str = clover.literal "dead" -> !clover.string
    %inst_mem = clover.get_instance_member %struct_val["field1"] : (!clover.clover_type<STRUCT>) -> i32
    %scoped_mem = clover.get_scoped_member %struct_val["field2"] : (!clover.clover_type<STRUCT>) -> i32
    %list = clover.list %arg0, %arg1 : i32, i32 : !clover.clover_type<TUPLE>
    %sym = clover.get_global_symbol @side_effect_fn : !clover.clover_type<ANY>
    return
  }

  // 2. Dead impure ops are strictly preserved.
  // CHECK-LABEL: func.func @test_dce_impure_ops(
  // CHECK-SAME:    %[[ARG:.*]]: i32, %[[COND:.*]]: i1, %[[MSG:.*]]: !clover.string) {
  // CHECK-NEXT:   %[[UNUSED_CALL:.*]] = clover.call @side_effect_fn(%[[ARG]]) : (i32) -> i32
  // CHECK-NEXT:   clover.assert_ %[[COND]] : i1, %[[MSG]]
  // CHECK-NEXT:   return
  func.func @test_dce_impure_ops(%arg: i32, %cond: i1, %msg: !clover.string) {
    %unused_call = clover.call @side_effect_fn(%arg) : (i32) -> i32
    clover.assert_ %cond : i1, %msg
    return
  }
}
