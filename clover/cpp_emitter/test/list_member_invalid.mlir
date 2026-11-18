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

// RUN: not %cpp_emitter_test --input_file=%s 2>&1 | FileCheck %s

// Accessing a list-typed op member without a registered `cpp_type` converter
// must fail loudly instead of guessing an MLIR attribute extraction call.

// CHECK: Unsupported or missing C++ type for list member getAxes(): ''

module {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    sym_name = "test.MissingCppTypeOp",
    members = [
      {name = "axes", type = !clover.list<i32>}
    ]
  } : () -> ()

  func.func @verify_missing_cpp_type(%op: !clover.typeref<test.MissingCppTypeOp>) {
    %axes = "clover.get_instance_member"(%op) {member_name = "axes"} : (!clover.typeref<test.MissingCppTypeOp>) -> !clover.list<i32>
    return
  }
}
