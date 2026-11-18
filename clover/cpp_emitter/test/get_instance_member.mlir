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

// RUN: cpp_emitter --input_file=%s --headers=clover/test/test_ops.h | FileCheck %s

// Verifies `visit_get_instance_member` lowers:
// 1. Underscore-digit member names (`padding_3d_amount`) to TableGen's
//    `llvm::convertToCamelFromSnakeCase` convention (`getPadding_3dAmount()`).
// 2. Integer and float attributes whose C++ getter returns `APInt` or
//    `APFloat` (scalar or `std::optional`) with `.getSExtValue()`,
//    `.getZExtValue()`, or `.convertToFloat()`.

// CHECK: LogicalResult verify_member_getters(TestGettersOp [[OP:v[0-9]+]])
// CHECK-NEXT: if (!llvm::isa<TensorType>((*[[OP]].getODSOperands(0).begin()).getType())) return [[OP]].emitOpError("input must be a tensor");
// CHECK: std::optional<ElementsAttr> [[PAD:v[0-9]+]] = [[OP]].getPadding_3dAmount();
// CHECK: uint32_t [[BS_RAW:v[0-9]+]] = [[OP]].getBlockSize();
// CHECK-NEXT: int32_t [[BS:v[0-9]+]] = static_cast<int32_t>([[BS_RAW]]);
// CHECK: int64_t [[MODE_RAW:v[0-9]+]] = [[OP]].getMode().getSExtValue();
// CHECK-NEXT: int32_t [[MODE:v[0-9]+]] = static_cast<int32_t>([[MODE_RAW]]);
// CHECK: uint64_t [[COUNT_RAW:v[0-9]+]] = [[OP]].getCount().getZExtValue();
// CHECK-NEXT: uint32_t [[COUNT:v[0-9]+]] = static_cast<uint32_t>([[COUNT_RAW]]);
// CHECK: float [[SCALE:v[0-9]+]] = [[OP]].getScale().convertToFloat();
// CHECK: double [[SCALE64:v[0-9]+]] = [[OP]].getScale_64().convertToDouble();
// CHECK: std::optional<llvm::APFloat> [[ALPHA_RAW:v[0-9]+]] = [[OP]].getAlpha();
// CHECK-NEXT: std::optional<float> [[ALPHA:v[0-9]+]] = {};
// CHECK-NEXT: [[ALPHA]] = [[ALPHA_RAW]].has_value() ? std::optional<float>([[ALPHA_RAW]]->convertToFloat()) : std::nullopt;
// CHECK: std::optional<llvm::APInt> [[OPT_MODE_RAW:v[0-9]+]] = [[OP]].getOptMode();
// CHECK-NEXT: std::optional<int32_t> [[OPT_MODE:v[0-9]+]] = {};
// CHECK-NEXT: [[OPT_MODE]] = [[OPT_MODE_RAW]].has_value() ? std::optional<int32_t>(static_cast<int32_t>([[OPT_MODE_RAW]]->getSExtValue())) : std::nullopt;
// CHECK: Attribute [[PAD_VAL:v[0-9]+]] = [[OP]].getPaddingValue();
// CHECK-NEXT: TypedAttr [[TYPED_ATTR:v[0-9]+]] = llvm::dyn_cast<TypedAttr>([[PAD_VAL]]);
// CHECK-NEXT: if (![[TYPED_ATTR]]) return [[OP]].emitOpError("Expected a TypedAttr");
// CHECK-NEXT: Type [[PAD_VAL_TYPE:v[0-9]+]] = [[TYPED_ATTR]].getType();

module {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    sym_name = "test.TestGettersOp",
    members = [
      {name = "input", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
      {name = "padding_3d_amount", type = !clover.optional<!clover.list<i32>>, cpp_type = "::mlir::ElementsAttr"},
      {name = "block_size", type = i32},
      {name = "mode", type = i32, cpp_type = "APInt"},
      {name = "count", type = ui32, cpp_type = "::llvm::APInt"},
      {name = "scale", type = f32, cpp_type = "::llvm::APFloat"},
      {name = "scale_64", type = f64, cpp_type = "::llvm::APFloat"},
      {name = "alpha", type = !clover.optional<f32>, cpp_type = "::llvm::APFloat"},
      {name = "opt_mode", type = !clover.optional<i32>, cpp_type = "::llvm::APInt"},
      {name = "padding_value", type = !clover.attribute<Attribute>}
    ]
  } : () -> ()

  func.func @verify_member_getters(%op: !clover.typeref<test.TestGettersOp>) attributes {clover_base_op = "test.TestGettersOp"} {
    %pad = "clover.get_instance_member"(%op) {member_name = "padding_3d_amount"} : (!clover.typeref<test.TestGettersOp>) -> !clover.optional<!clover.list<i32>>
    %bs = "clover.get_instance_member"(%op) {member_name = "block_size"} : (!clover.typeref<test.TestGettersOp>) -> i32
    %mode = "clover.get_instance_member"(%op) {member_name = "mode"} : (!clover.typeref<test.TestGettersOp>) -> i32
    %count = "clover.get_instance_member"(%op) {member_name = "count"} : (!clover.typeref<test.TestGettersOp>) -> ui32
    %scale = "clover.get_instance_member"(%op) {member_name = "scale"} : (!clover.typeref<test.TestGettersOp>) -> f32
    %scale_64 = "clover.get_instance_member"(%op) {member_name = "scale_64"} : (!clover.typeref<test.TestGettersOp>) -> f64
    %alpha = "clover.get_instance_member"(%op) {member_name = "alpha"} : (!clover.typeref<test.TestGettersOp>) -> !clover.optional<f32>
    %opt_mode = "clover.get_instance_member"(%op) {member_name = "opt_mode"} : (!clover.typeref<test.TestGettersOp>) -> !clover.optional<i32>
    %pad_val = "clover.get_instance_member"(%op) {member_name = "padding_value"} : (!clover.typeref<test.TestGettersOp>) -> !clover.attribute<Attribute>
    %pad_val_type = "clover.get_instance_member"(%pad_val) {member_name = "type"} : (!clover.attribute<Attribute>) -> !clover.clover_type<TYPE_META>
    return
  }
}
