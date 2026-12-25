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

#ifndef CLOVER_IR_DIALECT_REG_H_
#define CLOVER_IR_DIALECT_REG_H_

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Clover, clover);

// Registers and loads the upstream dialects that Clover IR uses alongside the
// Clover dialect (`arith`, `func`, and `scf`), matching `clover-opt`.
MLIR_CAPI_EXPORTED void mlirCloverRegisterUpstreamDialects(MlirContext context);

#ifdef __cplusplus
}
#endif

#endif  // CLOVER_IR_DIALECT_REG_H_
