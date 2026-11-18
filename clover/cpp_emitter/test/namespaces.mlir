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

// RUN: cpp_emitter --headers=clover/test/test_ops.h --output_header_file=%t.h --input_file=%s | FileCheck %s --check-prefix=MODULE_NS
// RUN: FileCheck %s --input-file=%t.h --check-prefix=HEADER
// RUN: %cpp_emitter_test --input_file=%s | FileCheck %s --check-prefix=EXPLICIT_NS
// RUN: sed -e 's/attributes {clover.cpp_namespace = "::mlir::module_default"} //' -e 's/mlir::custom::ops/::mlir::enum_ns/' -e 's/::mlir::TFL/::mlir::enum_ns/' -e 's/mlir::test/::mlir::enum_ns/' %s > %t.unanimous.mlir
// RUN: cpp_emitter --headers=clover/test/test_ops.h --input_file=%t.unanimous.mlir | FileCheck %s --check-prefix=UNANIMOUS_NS

// MODULE_NS: namespace mlir::module_default {
// MODULE_NS: LogicalResult verify_namespaces(
// MODULE_NS-SAME: custom::ops::CustomOp [[CUSTOM:v[0-9]+]],
// MODULE_NS-SAME: TFL::FallbackOp [[FALLBACK:v[0-9]+]],
// MODULE_NS-SAME: enum_ns::Algorithm [[ALGO:v[0-9]+]],
// MODULE_NS-SAME: UnqualifiedType [[UNQUAL:v[0-9]+]],
// MODULE_NS-SAME: test::UndeclaredOp [[UNDECL:v[0-9]+]]
// MODULE_NS-SAME: ) {
// MODULE_NS:   bool [[ENUM_CMP:v[0-9]+]] = enum_ns::Algorithm::FAST == enum_ns::Algorithm::ACCURATE;
// MODULE_NS:   bool [[CUSTOM_CMP:v[0-9]+]] = custom::ops::CustomOp == custom::ops::CustomOp;
// MODULE_NS:   bool [[FALLBACK_CMP:v[0-9]+]] = TFL::FallbackOp == TFL::FallbackOp;
// MODULE_NS: } // namespace mlir::module_default

// HEADER: namespace mlir::module_default {
// HEADER: LogicalResult verify_namespaces(custom::ops::CustomOp op, TFL::FallbackOp arg1, enum_ns::Algorithm arg2, UnqualifiedType arg3, test::UndeclaredOp arg4);
// HEADER: }  // namespace mlir::module_default

// EXPLICIT_NS: namespace mlir::test {
// EXPLICIT_NS: LogicalResult verify_namespaces(
// EXPLICIT_NS-SAME: custom::ops::CustomOp [[CUSTOM:v[0-9]+]],
// EXPLICIT_NS-SAME: TFL::FallbackOp [[FALLBACK:v[0-9]+]],
// EXPLICIT_NS-SAME: enum_ns::Algorithm [[ALGO:v[0-9]+]],
// EXPLICIT_NS-SAME: UnqualifiedType [[UNQUAL:v[0-9]+]],
// EXPLICIT_NS-SAME: UndeclaredOp [[UNDECL:v[0-9]+]]
// EXPLICIT_NS-SAME: ) {
// EXPLICIT_NS: } // namespace mlir::test

// UNANIMOUS_NS: namespace mlir::enum_ns {
// UNANIMOUS_NS: LogicalResult verify_namespaces(
// UNANIMOUS_NS-SAME: CustomOp [[CUSTOM:v[0-9]+]],
// UNANIMOUS_NS-SAME: FallbackOp [[FALLBACK:v[0-9]+]],
// UNANIMOUS_NS-SAME: Algorithm [[ALGO:v[0-9]+]],
// UNANIMOUS_NS-SAME: UnqualifiedType [[UNQUAL:v[0-9]+]],
// UNANIMOUS_NS-SAME: UndeclaredOp [[UNDECL:v[0-9]+]]
// UNANIMOUS_NS-SAME: ) {
// UNANIMOUS_NS:   bool [[ENUM_CMP:v[0-9]+]] = Algorithm::FAST == Algorithm::ACCURATE;
// UNANIMOUS_NS: } // namespace mlir::enum_ns

module attributes {clover.cpp_namespace = "::mlir::module_default"} {
  "clover.declare_enum"() {
    cpp_namespace = "::mlir::enum_ns",
    sym_name = "Algorithm",
    values = ["FAST", "ACCURATE"]
  } : () -> ()
  "clover.declare_struct"() {
    cpp_namespace = "mlir::custom::ops",
    sym_name = "tfl.CustomOp",
    members = []
  } : () -> ()
  "clover.declare_struct"() {
    cpp_namespace = "::mlir::TFL",
    sym_name = "tfl.FallbackOp",
    members = []
  } : () -> ()
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    sym_name = "test.KnownOp",
    members = []
  } : () -> ()
  func.func @verify_namespaces(
      %custom: !clover.typeref<tfl.CustomOp>,
      %fallback: !clover.typeref<tfl.FallbackOp>,
      %algo: !clover.typeref<Algorithm>,
      %unqualified: !clover.typeref<UnqualifiedType>,
      %undeclared: !clover.typeref<test.UndeclaredOp>) attributes {clover_base_op = "test.KnownOp"} {
    %sym_enum = "clover.get_global_symbol"() {name = @Algorithm} : () -> !clover.clover_type<TYPE_META>
    %fast = "clover.get_scoped_member"(%sym_enum) {member_name = "FAST"} : (!clover.clover_type<TYPE_META>) -> !clover.typeref<Algorithm>
    %accurate = "clover.get_scoped_member"(%algo) {member_name = "ACCURATE"} : (!clover.typeref<Algorithm>) -> !clover.typeref<Algorithm>
    %cmp_enum = "clover.compare"(%fast, %accurate) {pred = 0 : i32} : (!clover.typeref<Algorithm>, !clover.typeref<Algorithm>) -> i1
    // Exercises per-symbol global-symbol namespace mapping only (not valid C++).
    %custom_sym = "clover.get_global_symbol"() {name = @tfl.CustomOp} : () -> !clover.clover_type<TYPE_META>
    %fallback_sym = "clover.get_global_symbol"() {name = @tfl.FallbackOp} : () -> !clover.clover_type<TYPE_META>
    %cmp_custom = "clover.compare"(%custom_sym, %custom_sym) {pred = 0 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    %cmp_fallback = "clover.compare"(%fallback_sym, %fallback_sym) {pred = 0 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
    func.return
  }
}
