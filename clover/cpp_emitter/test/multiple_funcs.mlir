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

// CHECK: #include "clover/test/test_ops.h"
// CHECK: namespace mlir::test {
// CHECK: LogicalResult verify_clover_PoolingOp(
// CHECK:   LogicalResult [[RES1:v[0-9]+]] = success();
// CHECK:   return [[RES1]];
// CHECK: }
// CHECK: LogicalResult verify_clover_ConvOp(
// CHECK:   LogicalResult [[RES2:v[0-9]+]] = success();
// CHECK:   return [[RES2]];
// CHECK: }
// CHECK: } // namespace mlir::test

module {
  func.func @verify_clover.PoolingOp() attributes {clover_base_op = "clover.PoolingOp"} {
    return
  }
  func.func @verify_clover.ConvOp() attributes {clover_base_op = "clover.ConvOp"} {
    return
  }
}
