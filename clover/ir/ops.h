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

#ifndef CLOVER_IR_OPS_H_
#define CLOVER_IR_OPS_H_

#include <cstdint>
#include <optional>
#include <utility>

#include "llvm/ADT/ArrayRef.h"  // IWYU pragma: keep
#include "llvm/ADT/StringRef.h"  // IWYU pragma: keep
#include "mlir/Bytecode/BytecodeOpInterface.h"  // IWYU pragma: keep
#include "mlir/IR/Builders.h"  // IWYU pragma: keep
#include "mlir/IR/BuiltinAttributes.h"  // IWYU pragma: keep
#include "mlir/IR/BuiltinTypes.h"  // IWYU pragma: keep
#include "mlir/IR/Dialect.h"  // IWYU pragma: keep
#include "mlir/IR/OpDefinition.h"  // IWYU pragma: keep
#include "mlir/IR/OpImplementation.h"  // IWYU pragma: keep
#include "mlir/IR/Operation.h"  // IWYU pragma: keep
#include "mlir/IR/OperationSupport.h"  // IWYU pragma: keep
#include "mlir/IR/SymbolTable.h"  // IWYU pragma: keep
#include "mlir/IR/Types.h"  // IWYU pragma: keep
#include "mlir/IR/Value.h"  // IWYU pragma: keep
#include "mlir/IR/ValueRange.h"  // IWYU pragma: keep
#include "mlir/Interfaces/ControlFlowInterfaces.h"  // IWYU pragma: keep
#include "mlir/Interfaces/InferTypeOpInterface.h"  // IWYU pragma: keep
#include "mlir/Interfaces/SideEffectInterfaces.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"  // IWYU pragma: keep
#include "clover/ir/attrs.h"
#include "clover/ir/dialect.h"
#include "clover/ir/types.h"

// Include auto-generated TableGen declarations for operations.
#define GET_OP_CLASSES
#include "clover/ir/clover_ops_cc.h.inc"  // IWYU pragma: export

#endif  // CLOVER_IR_OPS_H_
