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

// RUN: clover-opt %s --pass-pipeline='builtin.module(func.func(cse,canonicalize),symbol-dce)' | FileCheck %s

module {
  // Public verifier entry point is kept.
  // CHECK-LABEL: func.func @verify_op(
  // CHECK:         clover.call @helper_a
  // CHECK:         return
  func.func @verify_op(%arg0: i32) {
    %0 = clover.call @helper_a(%arg0) : (i32) -> i32
    return
  }

  // Transitively referenced private helper A is kept.
  // CHECK-LABEL: func.func private @helper_a(
  // CHECK:         clover.call @helper_b
  // CHECK:         return
  func.func private @helper_a(%arg0: i32) -> i32 {
    %0 = clover.call @helper_b(%arg0) : (i32) -> i32
    return %0 : i32
  }

  // Transitively referenced leaf helper B is kept.
  // CHECK-LABEL: func.func private @helper_b(
  // CHECK:         return
  func.func private @helper_b(%arg0: i32) -> i32 {
    return %arg0 : i32
  }

  // Unreferenced private helper is eliminated by symbol-dce.
  // CHECK-NOT: @unreferenced_helper
  func.func private @unreferenced_helper(%arg0: i32) -> i32 {
    return %arg0 : i32
  }
}
