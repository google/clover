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

#include "clover/ir/ops.h"

#include "llvm/ADT/TypeSwitch.h"  // IWYU pragma: keep
#include "mlir/IR/DialectImplementation.h"  // IWYU pragma: keep
#include "mlir/IR/OpDefinition.h"

// Include auto-generated TableGen definitions for operations.
#define GET_OP_CLASSES
#include "clover/ir/clover_ops_cc.cc.inc"

namespace mlir::clover {

::mlir::OpFoldResult LiteralOp::fold(FoldAdaptor adaptor) {
  return getValueAttr();
}

}  // namespace mlir::clover
