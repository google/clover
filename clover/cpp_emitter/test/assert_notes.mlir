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

// RUN: cpp_emitter --emit_assert_notes --headers=clover/test/test_ops.h --default_namespace=mlir::test --input_file=%s | FileCheck %s --check-prefix=MLIR_NS
// RUN: cpp_emitter --emit_assert_notes --headers=clover/test/test_ops.h --default_namespace=mlir::test --target_namespace=custom::ns --input_file=%s | FileCheck %s --check-prefix=CUSTOM_NS

// MLIR_NS: #include "{{.*}}mlir/IR/Diagnostics.h"
// MLIR_NS: #include "{{.*}}mlir/IR/Location.h"
// MLIR_NS: namespace mlir::test {
// MLIR_NS: template <typename CloverOpT>
// MLIR_NS-NEXT: FailureOr<int64_t> check_nonzero(CloverOpT [[HOP:v[0-9]+]], int64_t {{v[0-9]+}}, bool {{v[0-9]+}})
// MLIR_NS: InFlightDiagnostic clover_diag = [[HOP]].emitOpError("zero");
// MLIR_NS-NEXT: clover_diag.attachNote(FileLineColLoc::get([[HOP]]->getContext(), "my_ops.clover", 5, 6)) << "assert x != 0, 'zero'";
// MLIR_NS-NEXT: return failure();
// MLIR_NS: LogicalResult verify_test_NoteOp(NoteOp [[OP:v[0-9]+]],
// MLIR_NS: InFlightDiagnostic clover_diag = [[OP]].emitOpError();
// MLIR_NS-NEXT: clover_diag << "bad " << {{v[0-9]+}};
// MLIR_NS-NEXT: clover_diag.attachNote(FileLineColLoc::get([[OP]]->getContext(), "my_ops.clover", 12, 4)) << "assert val > 0, f\"bad {val}\"";
// MLIR_NS-NEXT: return clover_diag;
// MLIR_NS: InFlightDiagnostic clover_diag = [[OP]].emitOpError({{v[0-9]+}});
// MLIR_NS-NEXT: clover_diag.attachNote(FileLineColLoc::get([[OP]]->getContext(), "stdlib.clover", 40, 2));
// MLIR_NS-NEXT: return clover_diag;
// MLIR_NS: LogicalResult [[PLAIN_RES:v[0-9]+]] = [[OP]].emitOpError({{v[0-9]+}});
// MLIR_NS-NEXT: return [[PLAIN_RES]];

// CUSTOM_NS: #include "{{.*}}mlir/IR/Diagnostics.h"
// CUSTOM_NS: #include "{{.*}}mlir/IR/Location.h"
// CUSTOM_NS: namespace custom::ns {
// CUSTOM_NS: mlir::InFlightDiagnostic clover_diag = {{v[0-9]+}}.emitOpError("zero");
// CUSTOM_NS-NEXT: clover_diag.attachNote(mlir::FileLineColLoc::get({{v[0-9]+}}->getContext(), "my_ops.clover", 5, 6)) << "assert x != 0, 'zero'";
// CUSTOM_NS-NEXT: return mlir::failure();
// CUSTOM_NS: mlir::InFlightDiagnostic clover_diag = {{v[0-9]+}}.emitOpError();
// CUSTOM_NS-NEXT: clover_diag << "bad " << {{v[0-9]+}};
// CUSTOM_NS-NEXT: clover_diag.attachNote(mlir::FileLineColLoc::get({{v[0-9]+}}->getContext(), "my_ops.clover", 12, 4)) << "assert val > 0, f\"bad {val}\"";
// CUSTOM_NS-NEXT: return clover_diag;

#helper_loc = loc("assert x != 0, 'zero'"("dir/my_ops.clover":5:6))
#fmt_loc = loc("assert val > 0, f\"bad {val}\""("dir/my_ops.clover":12:4))
#bare_loc = loc("lib/stdlib.clover":40:2)

module attributes {clover.cpp_namespace = "mlir::test"} {
  "clover.declare_struct"() {
    cpp_namespace = "mlir::test",
    members = [],
    sym_name = "test.NoteOp"
  } : () -> ()

  func.func @check_nonzero(%x: si64, %ok: i1) -> si64 {
    %msg = "clover.literal"() {value = "zero"} : () -> !clover.string
    "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> () loc(#helper_loc)
    return %x : si64
  }

  func.func @verify_test_NoteOp(
      %arg0: !clover.typeref<test.NoteOp>,
      %cond: i1,
      %val: si64,
      %plain_msg: !clover.string) attributes {clover_base_op = "test.NoteOp"} {
    %checked = "clover.call"(%val, %cond) {callee = @check_nonzero} : (si64, i1) -> si64
    %fmt_msg = "clover.format"(%checked) {fmt_pieces = ["bad ", ""]} : (si64) -> !clover.string
    "clover.assert_"(%cond, %fmt_msg) : (i1, !clover.string) -> () loc(#fmt_loc)
    "clover.assert_"(%cond, %plain_msg) : (i1, !clover.string) -> () loc(#bare_loc)
    "clover.assert_"(%cond, %plain_msg) : (i1, !clover.string) -> ()
    return
  }
}
