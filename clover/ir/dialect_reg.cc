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

#include "clover/ir/dialect_reg.h"

#include "llvm/ADT/StringRef.h"
#include "mlir-c/IR.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "clover/ir/dialect.h"
#include "clover/ir/upstream_dialects.h"

extern "C" {

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Clover, clover,
                                      ::mlir::clover::CloverDialect);

void mlirCloverRegisterUpstreamDialects(MlirContext context) {
  ::mlir::DialectRegistry registry;
  ::mlir::clover::RegisterUpstreamDialects(registry);
  ::mlir::MLIRContext* ctx = unwrap(context);
  ctx->appendDialectRegistry(registry);
  // Load only the dialects registered here, leaving any other lazily
  // registered dialects in `context` unloaded.
  for (::llvm::StringRef name : registry.getRegisteredDialectNames()) {
    ctx->getOrLoadDialect(name);
  }
}

}  // extern "C"
