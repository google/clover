// Copyright 2026 The Clover authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://llvm.org/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// RUN: %cpp_emitter_test --input_file=%s | FileCheck %s

// CHECK: #include "{{.*}}mlir/Dialect/Quant/IR/QuantTypes.h"
// CHECK: #include "{{.*}}clover/ir/types.h"
// CHECK: namespace mlir::test {

// CHECK-LABEL: bool is_bool_val(
// CHECK-SAME: Value [[V:v[0-9]+]]) {
// CHECK:   Type [[VT:v[0-9]+]] = [[V]].getType();
// CHECK:   bool [[RES:v[0-9]+]] = [[VT]].isSignlessInteger(1);
// CHECK:   return [[RES]];
// CHECK: }

// CHECK-LABEL: bool is_str_rt(
// CHECK-SAME: Value [[RT:v[0-9]+]]) {
// CHECK:   Type [[RTT:v[0-9]+]] = [[RT]].getType();
// CHECK:   bool [[RES:v[0-9]+]] = llvm::isa<clover::StringType>([[RTT]]);
// CHECK:   return [[RES]];
// CHECK: }

// CHECK-LABEL: bool cmp_str_type(
// CHECK-SAME: Value [[V:v[0-9]+]]) {
// CHECK:   Type [[VT:v[0-9]+]] = [[V]].getType();
// CHECK:   bool [[EQ:v[0-9]+]] = llvm::isa_and_present<clover::StringType>([[VT]]);
// CHECK:   bool [[NE_RAW:v[0-9]+]] = llvm::isa_and_present<clover::StringType>([[VT]]);
// CHECK:   bool [[NE:v[0-9]+]] = ![[NE_RAW]];
// CHECK:   return [[EQ]];
// CHECK: }

// CHECK-LABEL: bool str_eq_ne_str() {
// CHECK:   bool [[T:v[0-9]+]] = true;
// CHECK:   bool [[F:v[0-9]+]] = false;
// CHECK:   return [[T]];
// CHECK: }

// CHECK-LABEL: Type materialize_str(
// CHECK-SAME: Value [[V:v[0-9]+]]) {
// CHECK:   MLIRContext* [[CTX:v[0-9]+]] = [[V]].getContext();
// CHECK:   Type [[OUT:v[0-9]+]] = {};
// CHECK:   [[OUT]] = [[CTX]]->getLoadedDialect("clover") ? clover::StringType::get([[CTX]]) : Type();
// CHECK:   return [[RET:v[0-9]+]];
// CHECK: }

// CHECK-LABEL: LogicalResult verify_test_ValOp(
// CHECK-SAME: ValOp [[OP:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   if (!(*[[OP]].getODSOperands(0).begin()).getType().isSignlessInteger(1)) return [[OP]].emitOpError("cond must be a 1-bit signless integer (i1)");
// CHECK:   if (!llvm::isa<clover::StringType>((*[[OP]].getODSOperands(1).begin()).getType())) return [[OP]].emitOpError("msg must be a Clover string");
// CHECK:   if ([](Type ty) { auto c = llvm::dyn_cast<ComplexType>(ty); return !c || (!c.getElementType().isF64()); }((*[[OP]].getODSOperands(2).begin()).getType())) return [[OP]].emitOpError("cplx_f64 must be a complex value of 64-bit floats");
// CHECK:   if (![[OP]].getODSOperands(3).empty() && [](Type ty) { auto c = llvm::dyn_cast<ComplexType>(ty); return !c || (!c.getElementType().isSignlessInteger(32)); }((*[[OP]].getODSOperands(3).begin()).getType())) return [[OP]].emitOpError("opt_cplx_i32 must be a complex value of 32-bit signless integers");
// CHECK:   for (Value element : [[OP]].getODSOperands(4)) if (!llvm::isa<quant::QuantizedType>(element.getType())) return [[OP]].emitOpError("var_q must be quantized values");
// CHECK:   if (!llvm::isa<Float8E4M3FNType>((*[[OP]].getODSOperands(5).begin()).getType())) return [[OP]].emitOpError("f8 must be an f8E4M3FN float");
// CHECK:   LogicalResult [[OK:v[0-9]+]] = success();
// CHECK:   return [[OK]];
// CHECK: }

module attributes {clover.cpp_namespace = "mlir::test"} {
  "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    sym_name = "test.ValOp",
    members = [
      {name = "cond", ods_operand_index = 0 : i64, type = !clover.value<i1>},
      {name = "msg", ods_operand_index = 1 : i64, type = !clover.value<!clover.string>},
      {name = "cplx_f64", ods_operand_index = 2 : i64, type = !clover.value<complex<f64>>},
      {name = "opt_cplx_i32", ods_operand_index = 3 : i64, is_optional = true, type = !clover.optional<!clover.value<complex<i32>>>},
      {name = "var_q", ods_operand_index = 4 : i64, is_variadic = true, type = !clover.list<!clover.value<!clover.imported_mlir_type>>},
      {name = "f8", ods_operand_index = 5 : i64, type = !clover.value<f8E4M3FN>}
    ]
  } : () -> ()
  func.func @is_bool_val(%v: !clover.value<i1>) -> i1 {
    %b = "clover.get_global_symbol"() {name = @bool} : () -> !clover.clover_type<TYPE_META>
    %r = "clover.call"(%v, %b) <{callee = @isinstance}> : (!clover.value<i1>, !clover.clover_type<TYPE_META>) -> i1
    return %r : i1
  }
  func.func @is_str_rt(%rt: !clover.runtime_type) -> i1 {
    %s = "clover.get_global_symbol"() {name = @str} : () -> !clover.clover_type<TYPE_META>
    %r = "clover.call"(%rt, %s) <{callee = @isinstance}> : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
    return %r : i1
  }
  func.func @cmp_str_type(%v: !clover.value<!clover.runtime_type>) -> i1 {
    %vt = "clover.get_instance_member"(%v) {member_name = "type"} : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
    %s = "clover.get_global_symbol"() {name = @str} : () -> !clover.clover_type<TYPE_META>
    %eq = "clover.compare"(%vt, %s) {pred = 0 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    %ne = "clover.compare"(%s, %vt) {pred = 1 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    return %eq : i1
  }
  func.func @str_eq_ne_str() -> i1 {
    %s1 = "clover.get_global_symbol"() {name = @str} : () -> !clover.clover_type<TYPE_META>
    %s2 = "clover.get_global_symbol"() {name = @str} : () -> !clover.clover_type<TYPE_META>
    %t = "clover.compare"(%s1, %s2) {pred = 0 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    %f = "clover.compare"(%s1, %s2) {pred = 1 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    return %t : i1
  }
  func.func @materialize_str(%v: !clover.value<i1>) -> !clover.clover_type<TYPE_META> {
    %s = "clover.get_global_symbol"() {name = @str} : () -> !clover.clover_type<TYPE_META>
    return %s : !clover.clover_type<TYPE_META>
  }
  func.func @verify_test_ValOp(%arg0: !clover.typeref<test.ValOp>) attributes {clover_base_op = "test.ValOp"} {
    return
  }
}
