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

// Backend-parity coverage for `clover.get_element`. cloverc normalizes the
// index before it gets here, so the C++ side only ever has to lower a plain
// `operator[]`; the Z3 side is pinned by
// `z3_emitter_test.test_get_element_lowers_to_nth`.

// CHECK: LogicalResult verify_get_element(
// CHECK-SAME: int64_t [[A:v[0-9]+]],
// CHECK-SAME: int64_t [[B:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   std::vector<int64_t> [[LIST:v[0-9]+]] = {};
// CHECK:   [[LIST]] = { [[A]], [[B]] };
// CHECK:   int64_t [[IDX:v[0-9]+]] = 1;
// CHECK:   std::vector<int64_t> [[LOADED:v[0-9]+]] = [[LIST]];
// CHECK:   if ([[IDX]] < 0 || static_cast<size_t>([[IDX]]) >= [[LOADED]].size()) return failure();
// CHECK:   int64_t [[ELT:v[0-9]+]] = [[LOADED]]{{\[}}[[IDX]]];
// CHECK:   int64_t {{v[0-9]+}} = [[ELT]] + [[ELT]];

// A shape-like list, whose length is only known at runtime, indexed with the
// `len(shape) + -1` that cloverc emits for `shape[-1]`.
// CHECK: LogicalResult verify_computed_index(
// CHECK-SAME: std::vector<int64_t> [[SHAPE:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   size_t [[RAW_LEN:v[0-9]+]] = [[SHAPE]].size();
// CHECK:   int64_t [[LEN:v[0-9]+]] = static_cast<int64_t>([[RAW_LEN]]);
// CHECK:   int64_t [[NEG:v[0-9]+]] = -1;
// CHECK:   int64_t [[SUM:v[0-9]+]] = [[LEN]] + [[NEG]];
// CHECK:   if ([[SUM]] < 0 || static_cast<size_t>([[SUM]]) >= [[SHAPE]].size()) return failure();
// CHECK:   int64_t [[LAST:v[0-9]+]] = [[SHAPE]]{{\[}}[[SUM]]];
// CHECK:   bool {{v[0-9]+}} = [[LAST]] == [[NEG]];

// CHECK: LogicalResult verify_tensor_shape_optional(
// CHECK-SAME: Value [[T:v[0-9]+]],
// CHECK-SAME: Value [[ANY_T:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   ShapedType [[ST1:v[0-9]+]] = llvm::cast<ShapedType>
// CHECK:   std::optional<std::vector<int64_t>> [[OPT:v[0-9]+]] = {};
// CHECK:   [[OPT]] = [[ST1]].hasRank() ? std::optional<std::vector<int64_t>>([[ST1]].getShape().vec()) : std::nullopt;
// CHECK:   std::optional<std::vector<int64_t>> [[OPT_VAL:v[0-9]+]] = [[OPT]];
// CHECK:   std::vector<int64_t> [[UNWRAPPED:v[0-9]+]] = {};
// CHECK:   [[UNWRAPPED]] = [[OPT_VAL]].has_value() ? *([[OPT_VAL]]) : std::vector<int64_t>();
// CHECK:   ShapedType [[ST2:v[0-9]+]] = llvm::cast<ShapedType>
// CHECK:   std::vector<int64_t> [[VEC:v[0-9]+]] = {};
// CHECK:   [[VEC]] = [[ST2]].hasRank() ? [[ST2]].getShape().vec() : std::vector<int64_t>();
// CHECK:   ShapedType [[ST3:v[0-9]+]] = llvm::cast<ShapedType>
// CHECK:   std::vector<int64_t> [[ANY_VEC:v[0-9]+]] = {};
// CHECK:   [[ANY_VEC]] = [[ST3]].hasRank() ? [[ST3]].getShape().vec() : std::vector<int64_t>();

// CHECK: LogicalResult verify_narrowed_optional_attr(
// CHECK-SAME: OptAttrOp [[OP:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   std::optional<int64_t> [[ATTR_OPT:v[0-9]+]] = [[OP]].getOptDim();
// CHECK:   int64_t [[ATTR_VAL:v[0-9]+]] = {};
// CHECK:   [[ATTR_VAL]] = [[ATTR_OPT]].has_value() ? *([[ATTR_OPT]]) : int64_t();

// Integer elements attributes are read as `llvm::APInt`s.
// CHECK: LogicalResult verify_elements_attr_list(
// CHECK-SAME: OptAttrOp [[OP2:v[0-9]+]]
// CHECK-SAME: ) {
// CHECK:   std::optional<ElementsAttr> [[PAD_ATTR1:v[0-9]+]] = [[OP2]].getPaddingAmount();
// CHECK:   std::optional<std::vector<int32_t>> [[PAD_OPT:v[0-9]+]] = {};
// CHECK:   if ([[PAD_ATTR1]].has_value()) { if (!(*[[PAD_ATTR1]]).getElementType().isIntOrIndex()) return [[OP2]].emitOpError("padding_amount must hold integers."); std::vector<int32_t> elements; for (const llvm::APInt& element : (*[[PAD_ATTR1]]).getValues<llvm::APInt>()) elements.push_back(static_cast<int32_t>(element.getSExtValue())); [[PAD_OPT]] = std::move(elements); }
// CHECK:   std::optional<ElementsAttr> [[PAD_ATTR2:v[0-9]+]] = [[OP2]].getPaddingAmount();
// CHECK:   std::optional<std::vector<int32_t>> [[PAD_OPT2:v[0-9]+]] = {};
// CHECK:   if ([[PAD_ATTR2]].has_value()) { if (!(*[[PAD_ATTR2]]).getElementType().isIntOrIndex()) return [[OP2]].emitOpError("padding_amount must hold integers."); std::vector<int32_t> elements; for (const llvm::APInt& element : (*[[PAD_ATTR2]]).getValues<llvm::APInt>()) elements.push_back(static_cast<int32_t>(element.getSExtValue())); [[PAD_OPT2]] = std::move(elements); }
// CHECK:   std::optional<std::vector<int32_t>> [[PAD_OPT2_VAL:v[0-9]+]] = [[PAD_OPT2]];
// CHECK:   std::vector<int32_t> [[PAD_VEC:v[0-9]+]] = {};
// CHECK:   [[PAD_VEC]] = [[PAD_OPT2_VAL]].has_value() ? *([[PAD_OPT2_VAL]]) : std::vector<int32_t>();
// CHECK:   DenseIntElementsAttr [[AXES_ATTR:v[0-9]+]] = [[OP2]].getAxes();
// CHECK:   std::vector<int32_t> [[AXES_VEC:v[0-9]+]] = {};
// CHECK:   for (const llvm::APInt& element : [[AXES_ATTR]].getValues<llvm::APInt>()) [[AXES_VEC]].push_back(static_cast<int32_t>(element.getSExtValue()));

module {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    sym_name = "test.OptAttrOp",
    members = [
      {cpp_type = "::mlir::DenseIntElementsAttr", name = "axes", type = !clover.list<i32>},
      {name = "opt_dim", type = !clover.optional<si64>},
      {cpp_type = "::mlir::ElementsAttr", name = "padding_amount", type = !clover.optional<!clover.list<i32>>}
    ]
  } : () -> ()

  func.func @verify_get_element(%arg0: si64, %arg1: si64) attributes {clover_base_op = "test.GetElementOp"} {
    %list = "clover.list"(%arg0, %arg1) : (si64, si64) -> !clover.list<si64>
    %idx = "clover.literal"() {value = 1 : si64} : () -> si64
    %elt = clover.get_element %list[%idx] : (!clover.list<si64>, si64) -> si64
    %sum = clover.binop %elt add %elt : si64
    return
  }

  func.func @verify_computed_index(%shape: !clover.list<si64>) attributes {clover_base_op = "test.GetElementOp"} {
    %len = "clover.call"(%shape) {callee = @len} : (!clover.list<si64>) -> si64
    %neg = "clover.literal"() {value = -1 : si64} : () -> si64
    %idx = clover.binop %len add %neg : si64
    %elt = clover.get_element %shape[%idx] : (!clover.list<si64>, si64) -> si64
    %chk = clover.compare %elt eq %neg : si64
    return
  }

  func.func @verify_tensor_shape_optional(%t: !clover.typeref<tensor>, %any_t: !clover.clover_type<ANY>) attributes {clover_base_op = "test.GetElementOp"} {
    %opt = "clover.get_instance_member"(%t) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
    %unwrapped = "clover.get_instance_member"(%opt) {member_name = "value"} : (!clover.optional<!clover.list<si64>>) -> !clover.list<si64>
    %vec = "clover.get_instance_member"(%t) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
    %any_vec = "clover.get_instance_member"(%any_t) {member_name = "shape"} : (!clover.clover_type<ANY>) -> !clover.list<si64>
    return
  }

  func.func @verify_narrowed_optional_attr(%op: !clover.typeref<test.OptAttrOp>) attributes {clover_base_op = "test.OptAttrOp"} {
    %dim = "clover.get_instance_member"(%op) {member_name = "opt_dim"} : (!clover.typeref<test.OptAttrOp>) -> si64
    return
  }

  func.func @verify_elements_attr_list(%op: !clover.typeref<test.OptAttrOp>) attributes {clover_base_op = "test.OptAttrOp"} {
    %pad_opt = "clover.get_instance_member"(%op) {member_name = "padding_amount"} : (!clover.typeref<test.OptAttrOp>) -> !clover.optional<!clover.list<i32>>
    %pad_vec = "clover.get_instance_member"(%op) {member_name = "padding_amount"} : (!clover.typeref<test.OptAttrOp>) -> !clover.list<i32>
    %axes_vec = "clover.get_instance_member"(%op) {member_name = "axes"} : (!clover.typeref<test.OptAttrOp>) -> !clover.list<i32>
    return
  }
}
