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

// RUN: cpp_emitter --emit_source_locations --headers=clover/test/test_ops.h --default_namespace=mlir::test --input_file=%s | FileCheck %s

// Statement snippets attached by cloverc (`loc("<snippet>"(<file loc>))`) are
// emitted as `// <snippet>` comments whenever the snippet changes, found
// through fused and call-site locations and truncated to fit 80 columns.
// Literals (hoisted/merged by canonicalization), returns located at the
// function definition, and ops without a snippet (e.g. from builtin modules,
// which only carry plain file locations) get no comment.

// CHECK: namespace mlir::test {
// CHECK: LogicalResult verify_source_locs(
// CHECK-NOT: literal_stmt
// CHECK: // x = a + 7
// CHECK-NEXT: int64_t [[V1:v[0-9]+]] = {{v[0-9]+}} + {{v[0-9]+}};
// CHECK-NEXT: int64_t [[V2:v[0-9]+]] = [[V1]] + {{v[0-9]+}};
// CHECK-NEXT: // y = x + a  # fused
// CHECK-NEXT: int64_t [[V3:v[0-9]+]] = [[V2]] + {{v[0-9]+}};
// CHECK-NEXT: // z = f(y)  # callsite
// CHECK-NEXT: int64_t [[V4:v[0-9]+]] = [[V3]] + {{v[0-9]+}};
// CHECK-NEXT: int64_t {{v[0-9]+}} = [[V4]] + {{v[0-9]+}};
// CHECK-NEXT: // assert a_very_long_condition_name_that_keeps_on_going_and_going_and_goin...{{$}}
// CHECK-NEXT: int64_t {{v[0-9]+}} = [[V4]] + [[V4]];
// CHECK-NEXT: // braces {{[{]}}x{{[}]}}{{$}}
// CHECK-NEXT: int64_t {{v[0-9]+}} = [[V1]] + [[V1]];
// CHECK-NOT: def verify
// CHECK: LogicalResult [[RES:v[0-9]+]] = success();
// CHECK: return [[RES]];
// CHECK: } // namespace mlir::test

#file_loc = loc("my_op.clover":12:3)
#plain_loc = loc("x = a + 7"(#file_loc))
#same_snippet_loc = loc("x = a + 7"("my_op.clover":12:9))
#fused_loc = loc(fused["unrelated_name", "y = x + a  # fused"("my_op.clover":13:3)])
#callsite_loc = loc(callsite("z = f(y)  # callsite"("my_op.clover":14:3) at "my_op.clover":2:1))
#builtin_loc = loc("stdlib.clover":40:3)
#long_loc = loc("assert a_very_long_condition_name_that_keeps_on_going_and_going_and_going, 'msg'"("my_op.clover":15:3))
#braces_loc = loc("braces {x}"("my_op.clover":16:3))
#literal_loc = loc("literal_stmt"("my_op.clover":99:1))
#func_loc = loc("def verify(self):"("my_op.clover":1:1))

module {
  func.func @verify_source_locs(%arg0: si64) attributes {clover_base_op = "test.LocOp"} {
    %c = clover.literal 7 : si64 -> si64 loc(#literal_loc)
    %0 = clover.binop %arg0 add %c : si64 loc(#plain_loc)
    %1 = clover.binop %0 add %arg0 : si64 loc(#same_snippet_loc)
    %2 = clover.binop %1 add %arg0 : si64 loc(#fused_loc)
    %3 = clover.binop %2 add %arg0 : si64 loc(#callsite_loc)
    %4 = clover.binop %3 add %arg0 : si64 loc(#builtin_loc)
    %5 = clover.binop %3 add %3 : si64 loc(#long_loc)
    %6 = clover.binop %0 add %0 : si64 loc(#braces_loc)
    return loc(#func_loc)
  } loc(#func_loc)
}
