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

// Container element types (`std::vector<T>`, `std::optional<T>`) must preserve
// explicit unsignedness (`uiN` -> `uintN_t`) while keeping signed (`siN`) and
// signless (`iN`) element types signed (`intN_t`).

// CHECK: LogicalResult verify_unsigned_list(std::vector<uint16_t> {{v[0-9]+}})
// CHECK: LogicalResult verify_unsigned_optional(std::optional<uint32_t> {{v[0-9]+}})
// CHECK: LogicalResult verify_signed_list(std::vector<int16_t> {{v[0-9]+}})
// CHECK: LogicalResult verify_signless_list(std::vector<int64_t> {{v[0-9]+}})

module {
  func.func @verify_unsigned_list(%arg0: !clover.list<ui16>) attributes {clover_base_op = "test.UnsignedOp"} {
    return
  }

  func.func @verify_unsigned_optional(%arg0: !clover.optional<ui32>) attributes {clover_base_op = "test.UnsignedOp"} {
    return
  }

  func.func @verify_signed_list(%arg0: !clover.list<si16>) attributes {clover_base_op = "test.UnsignedOp"} {
    return
  }

  func.func @verify_signless_list(%arg0: !clover.list<i64>) attributes {clover_base_op = "test.UnsignedOp"} {
    return
  }
}
