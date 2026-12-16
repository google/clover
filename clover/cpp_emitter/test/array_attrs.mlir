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

// Verifies array attribute members:
// 1. `ArrayAttr` of `IntegerAttr`s (`I64ArrayAttr`, `cpp_type =
//    "::mlir::ArrayAttr"`) emits an attribute guard mirroring upstream ODS and
//    copies each element into a `std::vector`, rejecting non-integer elements.
//    The optional form also treats a null `ArrayAttr` as absent.
// 2. Built-in dense array attributes (`DenseBoolArrayAttr`,
//    `DenseI{8..64}ArrayAttr`, `DenseF{32,64}ArrayAttr`) emit an `isa` guard
//    and copy the getter's `llvm::ArrayRef<T>` into a `std::vector`.

// CHECK: LogicalResult verify_int_array_attrs(TestIntArrayAttrsOp [[OP:v[0-9]+]])
// CHECK: auto tblgen_perm = [[OP]]->getInherentAttr("perm");
// CHECK: if (tblgen_perm.has_value() && !*tblgen_perm) return [[OP]].emitOpError("requires attribute 'perm'");
// CHECK: if (tblgen_perm.has_value() && *tblgen_perm && !(llvm::isa<ArrayAttr>(*tblgen_perm) && llvm::all_of(llvm::cast<ArrayAttr>(*tblgen_perm), [](Attribute element) { return element && llvm::isa<IntegerAttr>(element) && llvm::cast<IntegerAttr>(element).getType().isSignlessInteger(64); }))) return [[OP]].emitOpError("attribute 'perm' failed to satisfy constraint: 64-bit integer array attribute");
// CHECK: if (tblgen_strides.has_value() && *tblgen_strides && !(llvm::isa<DenseI64ArrayAttr>(*tblgen_strides))) return [[OP]].emitOpError("attribute 'strides' failed to satisfy constraint: i64 dense array attribute");
// CHECK: if (tblgen_flags.has_value() && *tblgen_flags && !(llvm::isa<DenseBoolArrayAttr>(*tblgen_flags))) return [[OP]].emitOpError("attribute 'flags' failed to satisfy constraint: i1 dense array attribute");
// CHECK: if (tblgen_scales.has_value() && *tblgen_scales && !(llvm::isa<DenseF32ArrayAttr>(*tblgen_scales))) return [[OP]].emitOpError("attribute 'scales' failed to satisfy constraint: f32 dense array attribute");
// CHECK: if (tblgen_weights.has_value() && *tblgen_weights && !(llvm::isa<DenseF64ArrayAttr>(*tblgen_weights))) return [[OP]].emitOpError("attribute 'weights' failed to satisfy constraint: f64 dense array attribute");
// CHECK: ArrayAttr [[PERM_ATTR:v[0-9]+]] = [[OP]].getPerm();
// CHECK: std::vector<int64_t> [[PERM:v[0-9]+]] = {};
// CHECK: for (Attribute element : [[PERM_ATTR]]) { auto int_element = llvm::dyn_cast<IntegerAttr>(element); if (!int_element) return [[OP]].emitOpError("perm must hold integers."); [[PERM]].push_back(static_cast<int64_t>(int_element.getValue().getSExtValue())); }
// CHECK: std::optional<ArrayAttr> [[OPT_ATTR:v[0-9]+]] = [[OP]].getOptPerm();
// CHECK: std::optional<std::vector<int32_t>> [[OPT:v[0-9]+]] = {};
// CHECK: if ([[OPT_ATTR]].has_value() && *[[OPT_ATTR]]) { std::vector<int32_t> elements; for (Attribute element : *[[OPT_ATTR]]) { auto int_element = llvm::dyn_cast<IntegerAttr>(element); if (!int_element) return [[OP]].emitOpError("opt_perm must hold integers."); elements.push_back(static_cast<int32_t>(int_element.getValue().getSExtValue())); } [[OPT]] = std::move(elements); }
// CHECK: llvm::ArrayRef<int64_t> [[STRIDES_REF:v[0-9]+]] = [[OP]].getStrides();
// CHECK: std::vector<int64_t> [[STRIDES:v[0-9]+]] = {};
// CHECK: [[STRIDES]] = std::vector<int64_t>([[STRIDES_REF]].begin(), [[STRIDES_REF]].end());
// CHECK: std::optional<llvm::ArrayRef<int32_t>> [[DILATION_REF:v[0-9]+]] = [[OP]].getDilation();
// CHECK: std::optional<std::vector<int32_t>> [[DILATION:v[0-9]+]] = {};
// CHECK: if ([[DILATION_REF]].has_value()) { [[DILATION]] = std::vector<int32_t>([[DILATION_REF]]->begin(), [[DILATION_REF]]->end()); }
// CHECK: llvm::ArrayRef<bool> [[FLAGS_REF:v[0-9]+]] = [[OP]].getFlags();
// CHECK: std::vector<bool> [[FLAGS:v[0-9]+]] = {};
// CHECK: [[FLAGS]] = std::vector<bool>([[FLAGS_REF]].begin(), [[FLAGS_REF]].end());
// CHECK: llvm::ArrayRef<float> [[SCALES_REF:v[0-9]+]] = [[OP]].getScales();
// CHECK: std::vector<float> [[SCALES:v[0-9]+]] = {};
// CHECK: [[SCALES]] = std::vector<float>([[SCALES_REF]].begin(), [[SCALES_REF]].end());
// CHECK: std::optional<llvm::ArrayRef<double>> [[WEIGHTS_REF:v[0-9]+]] = [[OP]].getWeights();
// CHECK: std::optional<std::vector<double>> [[WEIGHTS:v[0-9]+]] = {};
// CHECK: if ([[WEIGHTS_REF]].has_value()) { [[WEIGHTS]] = std::vector<double>([[WEIGHTS_REF]]->begin(), [[WEIGHTS_REF]]->end()); }

module {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    sym_name = "test.TestIntArrayAttrsOp",
    members = [
      {attr_summary = "64-bit integer array attribute", cpp_type = "::mlir::ArrayAttr", is_attr = true, is_optional = false, name = "perm", type = !clover.list<i64>},
      {cpp_type = "::mlir::ArrayAttr", is_attr = true, is_optional = true, name = "opt_perm", type = !clover.optional<!clover.list<i32>>},
      {attr_summary = "i64 dense array attribute", cpp_type = "::mlir::DenseI64ArrayAttr", is_attr = true, is_optional = false, name = "strides", type = !clover.list<i64>},
      {cpp_type = "::mlir::DenseI32ArrayAttr", is_attr = true, is_optional = true, name = "dilation", type = !clover.optional<!clover.list<i32>>},
      {cpp_type = "::mlir::DenseBoolArrayAttr", is_attr = true, is_optional = false, name = "flags", type = !clover.list<i1>},
      {cpp_type = "::mlir::DenseF32ArrayAttr", is_attr = true, is_optional = false, name = "scales", type = !clover.list<f32>},
      {cpp_type = "::mlir::DenseF64ArrayAttr", is_attr = true, is_optional = true, name = "weights", type = !clover.optional<!clover.list<f64>>}
    ]
  } : () -> ()

  func.func @verify_int_array_attrs(%op: !clover.typeref<test.TestIntArrayAttrsOp>) attributes {clover_base_op = "test.TestIntArrayAttrsOp"} {
    %perm = "clover.get_instance_member"(%op) {member_name = "perm"} : (!clover.typeref<test.TestIntArrayAttrsOp>) -> !clover.list<i64>
    %opt_perm = "clover.get_instance_member"(%op) {member_name = "opt_perm"} : (!clover.typeref<test.TestIntArrayAttrsOp>) -> !clover.optional<!clover.list<i32>>
    %strides = "clover.get_instance_member"(%op) {member_name = "strides"} : (!clover.typeref<test.TestIntArrayAttrsOp>) -> !clover.list<i64>
    %dilation = "clover.get_instance_member"(%op) {member_name = "dilation"} : (!clover.typeref<test.TestIntArrayAttrsOp>) -> !clover.optional<!clover.list<i32>>
    %flags = "clover.get_instance_member"(%op) {member_name = "flags"} : (!clover.typeref<test.TestIntArrayAttrsOp>) -> !clover.list<i1>
    %scales = "clover.get_instance_member"(%op) {member_name = "scales"} : (!clover.typeref<test.TestIntArrayAttrsOp>) -> !clover.list<f32>
    %weights = "clover.get_instance_member"(%op) {member_name = "weights"} : (!clover.typeref<test.TestIntArrayAttrsOp>) -> !clover.optional<!clover.list<f64>>
    return
  }
}
