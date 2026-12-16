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

// Verifies C++ lowering for built-in `shaped` (`mlir::ShapedType`), hierarchy
// inheritance from `parent = "shaped"`, identity `clover.cast` elision between
// `mlir::Value`-backed types, and `isinstance` checks for `shaped` vs `tensor`.

// CHECK: bool check_shaped(Value [[S:v[0-9]+]]) {
// CHECK:   Type [[ST:v[0-9]+]] = [[S]].getType();
// CHECK:   bool [[IS_T:v[0-9]+]] = llvm::isa<TensorType>([[ST]]);
// CHECK:   return [[IS_T]];
// CHECK: }

// CHECK: bool check_custom_subtype(Value [[CS:v[0-9]+]]) {
// CHECK:   Type [[CST:v[0-9]+]] = [[CS]].getType();
// CHECK:   ShapedType [[SHAPED:v[0-9]+]] = llvm::cast<ShapedType>([[CST]]);
// CHECK:   Type [[ELEM:v[0-9]+]] = [[SHAPED]].getElementType();
// CHECK:   bool [[RES:v[0-9]+]] = {{.*}}check_shaped([[CS]]);
// CHECK:   return [[RES]];
// CHECK: }

// CHECK: LogicalResult verify_test_ShapedOp(
// CHECK-SAME: ShapedOp [[OP:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   Type [[IN_T:v[0-9]+]] = {{v[0-9]+}}.getType();
// CHECK:   bool [[IS_SHAPED:v[0-9]+]] = llvm::isa<ShapedType>([[IN_T]]);
// CHECK:   if ([[IS_SHAPED]]) {
// CHECK-NOT: (Value)
// CHECK-NOT: (mlir::Value)
// CHECK:     bool {{v[0-9]+}} = {{.*}}check_shaped({{v[0-9]+}});
// CHECK:   }
// CHECK:   LogicalResult [[OK:v[0-9]+]] = success();
// CHECK:   return [[OK]];
// CHECK: }

module {
  "clover.declare_struct"() {
    members = [
      {name = "shape", type = !clover.optional<!clover.list<si64>>},
      {name = "element_type", type = !clover.clover_type<TYPE_META>}
    ],
    sym_name = "shaped"
  } : () -> ()

  "clover.declare_struct"() {
    members = [
      {name = "shape", type = !clover.optional<!clover.list<si64>>},
      {name = "element_type", type = !clover.clover_type<TYPE_META>}
    ],
    parent = "shaped",
    sym_name = "tensor"
  } : () -> ()

  "clover.declare_struct"() {
    members = [
      {name = "shape", type = !clover.optional<!clover.list<si64>>},
      {name = "element_type", type = !clover.clover_type<TYPE_META>}
    ],
    parent = "shaped",
    sym_name = "custom_shaped"
  } : () -> ()

  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [
      {name = "input", ods_operand_index = 0 : i64, type = !clover.runtime_type}
    ],
    sym_name = "test.ShapedOp"
  } : () -> ()

  func.func @check_shaped(%s: !clover.typeref<shaped>) -> i1 {
    %tensor_sym = "clover.get_global_symbol"() {name = @tensor} : () -> !clover.clover_type<TYPE_META>
    %is_t = "clover.call"(%s, %tensor_sym) {callee = @isinstance} : (!clover.typeref<shaped>, !clover.clover_type<TYPE_META>) -> i1
    return %is_t : i1
  }

  func.func @check_custom_subtype(%cs: !clover.typeref<custom_shaped>) -> i1 {
    %elem = "clover.get_instance_member"(%cs) {member_name = "element_type"} : (!clover.typeref<custom_shaped>) -> !clover.clover_type<TYPE_META>
    %up = "clover.cast"(%cs) : (!clover.typeref<custom_shaped>) -> !clover.typeref<shaped>
    %res = "clover.call"(%up) {callee = @check_shaped} : (!clover.typeref<shaped>) -> i1
    return %res : i1
  }

  func.func @verify_test.ShapedOp(%arg0: !clover.typeref<test.ShapedOp>) attributes {clover_base_op = "test.ShapedOp"} {
    %raw_in = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.ShapedOp>) -> !clover.runtime_type
    %shaped_sym = "clover.get_global_symbol"() {name = @shaped} : () -> !clover.clover_type<TYPE_META>
    %is_shaped = "clover.call"(%raw_in, %shaped_sym) {callee = @isinstance} : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
    scf.if %is_shaped {
      %casted = "clover.cast"(%raw_in) : (!clover.runtime_type) -> !clover.typeref<shaped>
      %unused = "clover.call"(%casted) {callee = @check_shaped} : (!clover.typeref<shaped>) -> i1
    }
    return
  }
}
