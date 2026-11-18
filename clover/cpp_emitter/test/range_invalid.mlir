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
// RUN: not cpp_emitter --input_file=%s --headers=clover/test/test_ops.h 2>&1 | FileCheck %s --check-prefix=NO_NS

// `range()` unrolls its argument, so a runtime-valued bound has to be
// diagnosed rather than silently emitted as a call to a nonexistent
// `range()` C++ function.

// CHECK: range() argument 'stop' must be a compile-time constant integer
// NO_NS: No C++ namespace detected in module

module {
  func.func @verify_dynamic_range(%arg0: si64) {
    %r = "clover.call"(%arg0) {callee = @range} : (si64) -> !clover.list<si64>
    return
  }
}
