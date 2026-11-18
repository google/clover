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

#include "clover/ir/dialect.h"

#include "mlir/IR/DialectRegistry.h"
#include "clover/ir/ops.h"  // IWYU pragma: keep

// Include auto-generated TableGen definitions for dialect.
#include "clover/ir/clover_dialect_cc.cc.inc"

namespace mlir::clover {

void CloverDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "clover/ir/clover_ops_cc.cc.inc"
      >();
  registerTypes();
}

void RegisterCloverDialect(::mlir::DialectRegistry& registry) {
  registry.insert<CloverDialect>();
}

}  // namespace mlir::clover
