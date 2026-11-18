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

#ifndef CLOVER_IR_DIALECT_H_
#define CLOVER_IR_DIALECT_H_

#include "llvm/ADT/StringRef.h"  // IWYU pragma: keep
#include "mlir/IR/Dialect.h"  // IWYU pragma: keep
#include "mlir/IR/DialectRegistry.h"  // IWYU pragma: keep
#include "mlir/Support/TypeID.h"  // IWYU pragma: keep

// Include auto-generated TableGen declarations for dialect.
#include "clover/ir/clover_dialect_cc.h.inc"  // IWYU pragma: export

namespace mlir::clover {

void RegisterCloverDialect(::mlir::DialectRegistry& registry);

}  // namespace mlir::clover

#endif  // CLOVER_IR_DIALECT_H_
