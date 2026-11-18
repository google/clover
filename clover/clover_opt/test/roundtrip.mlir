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

// RUN: clover-opt %s | FileCheck %s

// CHECK-LABEL: module {
module {
  // CHECK: clover.declare_builtin_type @MyType
  clover.declare_builtin_type @MyType

  // CHECK: clover.declare_enum @MyEnum(["A", "B"])
  clover.declare_enum @MyEnum(["A", "B"])

  // CHECK: clover.declare_fn @MyFn : (i32) -> i32
  clover.declare_fn @MyFn : (i32) -> i32

  // CHECK: clover.declare_struct @MyStruct(["field1", "field2"])
  clover.declare_struct @MyStruct(["field1", "field2"])

  // CHECK-LABEL: func.func @test_roundtrip(
  // CHECK-SAME: %[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1, %[[MSG:.*]]: !clover.string, %[[STRUCT_VAL:.*]]: !clover.clover_type<STRUCT>, %[[IMPORTED:.*]]: !clover.imported_mlir_type)
  func.func @test_roundtrip(%arg0: i32, %arg1: i32, %cond: i1, %msg: !clover.string, %struct_val: !clover.clover_type<STRUCT>, %imported: !clover.imported_mlir_type) {
    // CHECK: %[[LIT_STR:.*]] = clover.literal "hello" -> !clover.string
    %lit_str = clover.literal "hello" -> !clover.string

    // CHECK: %[[LIT_INT:.*]] = clover.literal 42 : i32 -> i32
    %lit_int = clover.literal 42 : i32 -> i32

    // CHECK: %[[LIT_BOOL:.*]] = clover.literal true -> i1
    %lit_bool = clover.literal true -> i1

    // CHECK: %[[BINOP:.*]] = clover.binop %[[ARG0]] add %[[ARG1]] : i32
    %binop = clover.binop %arg0 add %arg1 : i32

    // CHECK: %[[CMP:.*]] = clover.compare %[[ARG0]] eq %[[ARG1]] : i32
    %cmp = clover.compare %arg0 eq %arg1 : i32

    // CHECK: %[[UNARY:.*]] = clover.unaryop neg %[[ARG0]] : i32
    %unary = clover.unaryop neg %arg0 : i32

    // CHECK: %[[LIST:.*]] = clover.list %[[ARG0]], %[[ARG1]] : i32, i32 : !clover.clover_type<TUPLE>
    %list = clover.list %arg0, %arg1 : i32, i32 : !clover.clover_type<TUPLE>

    // CHECK: %[[EMPTY_LIST:.*]] = clover.list : !clover.clover_type<TUPLE>
    %empty_list = clover.list : !clover.clover_type<TUPLE>

    // CHECK: %[[ELEMENT:.*]] = clover.get_element %[[LIST]][%[[ARG0]]] : (!clover.clover_type<TUPLE>, i32) -> i32
    %element = clover.get_element %list[%arg0] : (!clover.clover_type<TUPLE>, i32) -> i32

    // CHECK: %[[SLICE:.*]] = clover.slice %[[LIST]][%[[ARG0]], %[[ARG1]]] : (!clover.clover_type<TUPLE>, i32, i32) -> !clover.clover_type<TUPLE>
    %slice = clover.slice %list[%arg0, %arg1] : (!clover.clover_type<TUPLE>, i32, i32) -> !clover.clover_type<TUPLE>

    // CHECK: %[[CONTAINS:.*]] = clover.contains %[[LIST]], %[[ARG0]] : (!clover.clover_type<TUPLE>, i32) -> i1
    %contains = clover.contains %list, %arg0 : (!clover.clover_type<TUPLE>, i32) -> i1

    // CHECK: %[[INST_MEM:.*]] = clover.get_instance_member %[[STRUCT_VAL]]["field1"] : (!clover.clover_type<STRUCT>) -> i32
    %inst_mem = clover.get_instance_member %struct_val["field1"] : (!clover.clover_type<STRUCT>) -> i32

    // CHECK: %[[SCOPED_MEM:.*]] = clover.get_scoped_member %[[STRUCT_VAL]]["field2"] : (!clover.clover_type<STRUCT>) -> i32
    %scoped_mem = clover.get_scoped_member %struct_val["field2"] : (!clover.clover_type<STRUCT>) -> i32

    // CHECK: %[[GLOBAL_SYM:.*]] = clover.get_global_symbol @MyFn : !clover.clover_type<ANY>
    %global_sym = clover.get_global_symbol @MyFn : !clover.clover_type<ANY>

    // CHECK: %[[CALL:.*]] = clover.call @MyFn(%[[ARG0]]) : (i32) -> i32
    %call = clover.call @MyFn(%arg0) : (i32) -> i32

    // CHECK: clover.assert_ %[[COND]] : i1, %[[MSG]]
    clover.assert_ %cond : i1, %msg

    return
  }
}
