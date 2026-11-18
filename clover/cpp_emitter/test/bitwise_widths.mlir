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

// C++ emission coverage for `&`, `|`, and `^` across unsigned (`ui8`), signed
// (`si8`), signless (`i32`), and boolean (`i1`) types.

// CHECK: LogicalResult verify_unsigned_bitwise(uint8_t [[UA:v[0-9]+]], uint8_t [[UB:v[0-9]+]])
// CHECK: uint8_t {{v[0-9]+}} = [[UA]] | [[UB]];
// CHECK: uint8_t {{v[0-9]+}} = [[UA]] ^ [[UB]];
// CHECK: uint8_t {{v[0-9]+}} = [[UA]] & [[UB]];

// CHECK: LogicalResult verify_signed_bitwise(int8_t [[SA:v[0-9]+]], int8_t [[SB:v[0-9]+]])
// CHECK-NOT: uint8_t
// CHECK: int8_t {{v[0-9]+}} = [[SA]] | [[SB]];
// CHECK: int8_t {{v[0-9]+}} = [[SA]] ^ [[SB]];
// CHECK: int8_t {{v[0-9]+}} = [[SA]] & [[SB]];

// CHECK: LogicalResult verify_signless_bitwise(int32_t [[NA:v[0-9]+]], int32_t [[NB:v[0-9]+]])
// CHECK-NOT: uint32_t
// CHECK: int32_t {{v[0-9]+}} = [[NA]] & [[NB]];

// CHECK: LogicalResult verify_bool_bitwise(bool [[BA:v[0-9]+]], bool [[BB:v[0-9]+]])
// CHECK: bool {{v[0-9]+}} = [[BA]] & [[BB]];
// CHECK: bool {{v[0-9]+}} = [[BA]] ^ [[BB]];

module {
  func.func @verify_unsigned_bitwise(%a: ui8, %b: ui8) attributes {clover_base_op = "test.BitwiseOp"} {
    %0 = clover.binop %a bitor %b : ui8
    %1 = clover.binop %a bitxor %b : ui8
    %2 = clover.binop %a bitand %b : ui8
    return
  }

  func.func @verify_signed_bitwise(%a: si8, %b: si8) attributes {clover_base_op = "test.BitwiseOp"} {
    %0 = clover.binop %a bitor %b : si8
    %1 = clover.binop %a bitxor %b : si8
    %2 = clover.binop %a bitand %b : si8
    return
  }

  func.func @verify_signless_bitwise(%a: i32, %b: i32) attributes {clover_base_op = "test.BitwiseOp"} {
    %0 = clover.binop %a bitand %b : i32
    return
  }

  func.func @verify_bool_bitwise(%a: i1, %b: i1) attributes {clover_base_op = "test.BitwiseOp"} {
    %0 = clover.binop %a bitand %b : i1
    %1 = clover.binop %a bitxor %b : i1
    return
  }
}
