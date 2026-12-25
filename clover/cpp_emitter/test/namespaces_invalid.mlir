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

// RUN: not cpp_emitter --headers=clover/test/test_ops.h --input_file=%s 2>&1 | FileCheck %s --check-prefix=CONFLICT
// RUN: not %cpp_emitter_test --input_file=%s 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PREFIX
// RUN: sed 's/!clover.typeref<bogus.MyEnum>/!clover.string/g' %s > %t.bad_format.mlir
// RUN: not %cpp_emitter_test --input_file=%t.bad_format.mlir 2>&1 | FileCheck %s --check-prefix=BAD_FORMAT
// RUN: sed 's/!clover.typeref<test.KnownOp>/!clover.typeref<bogus.UnknownOp>/' %s > %t.bad_typeref.mlir
// RUN: not %cpp_emitter_test --input_file=%t.bad_typeref.mlir 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PREFIX

// Conflicting record namespaces without a module attribute or
// `--default_namespace` fail in `_resolve_namespaces`. When
// `--default_namespace` is supplied via `%cpp_emitter_test`, `_resolve_namespaces`
// succeeds and `visit_get_scoped_member` / `map_ast_type` reject unknown
// dialect prefixes or malformed scoped-member operand types.

// CONFLICT: Multiple C++ namespaces detected in module (mlir::TFL, mlir::test); pass --default_namespace explicitly.
// UNKNOWN_PREFIX: Unknown dialect prefix 'bogus'; known prefixes: test, tfl.
// BAD_FORMAT: Unexpected type format for get_scoped_member: !clover.string

module {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    sym_name = "test.KnownOp",
    members = []
  } : () -> ()
  "clover.declare_struct"() {
    cpp_namespace = "mlir::TFL",
    sym_name = "tfl.OtherOp",
    members = []
  } : () -> ()
  func.func @verify_bad(%arg0: !clover.typeref<test.KnownOp>) attributes {clover_base_op = "test.KnownOp"} {
    %0 = "clover.cast"(%arg0) : (!clover.typeref<test.KnownOp>) -> !clover.typeref<bogus.MyEnum>
    %1 = "clover.get_scoped_member"(%0) {member_name = "A"} : (!clover.typeref<bogus.MyEnum>) -> !clover.typeref<test.KnownOp>
    func.return
  }
}
