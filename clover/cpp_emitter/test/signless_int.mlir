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

// Signless Clover integers (`iN`, e.g. imported `I32Attr`s) must lower to
// signed `intN_t` in C++, while explicitly unsigned `uiN` types lower to
// `uintN_t`.

// CHECK-NOT: uint32_t

// CHECK: LogicalResult verify_signless_negative(int32_t [[ATTR:v[0-9]+]])
// CHECK: int32_t [[ZERO:v[0-9]+]] = 0;
// CHECK: bool {{v[0-9]+}} = [[ATTR]] < [[ZERO]];

// CHECK: LogicalResult verify_signless_widened(int32_t [[NARROW:v[0-9]+]])
// CHECK: int64_t [[WIDE:v[0-9]+]] = (int64_t) [[NARROW]];

// CHECK: LogicalResult verify_explicitly_unsigned(uint16_t {{v[0-9]+}})

module {
  func.func @verify_signless_negative(%attr: i32) attributes {clover_base_op = "test.SignlessOp"} {
    %zero = "clover.literal"() {value = 0 : i32} : () -> i32
    %neg = clover.compare %attr lt %zero : i32
    return
  }

  func.func @verify_signless_widened(%narrow: i32) attributes {clover_base_op = "test.SignlessOp"} {
    %wide = clover.cast %narrow : i32 to si64
    return
  }

  func.func @verify_explicitly_unsigned(%u: ui16) attributes {clover_base_op = "test.SignlessOp"} {
    return
  }
}
