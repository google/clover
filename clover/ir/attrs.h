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

#ifndef CLOVER_IR_ATTRS_H_
#define CLOVER_IR_ATTRS_H_

#include <cstdint>
#include <optional>

#include "llvm/ADT/StringRef.h"  // IWYU pragma: keep
#include "mlir/IR/Attributes.h"  // IWYU pragma: keep
#include "mlir/IR/BuiltinAttributes.h"  // IWYU pragma: keep
#include "mlir/IR/MLIRContext.h"  // IWYU pragma: keep
#include "mlir/IR/OpImplementation.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"  // IWYU pragma: keep

// Include auto-generated TableGen declarations for enums.
#include "clover/ir/clover_attrs_cc.h.inc"  // IWYU pragma: export

#endif  // CLOVER_IR_ATTRS_H_
