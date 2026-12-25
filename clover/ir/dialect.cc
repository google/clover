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

#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "clover/ir/ops.h"  // IWYU pragma: keep
#include "clover/ir/types.h"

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

::mlir::Operation* CloverDialect::materializeConstant(
    ::mlir::OpBuilder& builder, ::mlir::Attribute value, ::mlir::Type type,
    ::mlir::Location loc) {
  if (auto int_attr = ::mlir::dyn_cast<::mlir::IntegerAttr>(value)) {
    if (int_attr.getType() == type) {
      return LiteralOp::create(builder, loc, type, value);
    }
    return nullptr;
  }
  if (auto float_attr = ::mlir::dyn_cast<::mlir::FloatAttr>(value)) {
    if (float_attr.getType() == type) {
      return LiteralOp::create(builder, loc, type, value);
    }
    return nullptr;
  }
  if (::mlir::isa<::mlir::StringAttr>(value) && ::mlir::isa<StringType>(type)) {
    return LiteralOp::create(builder, loc, type, value);
  }
  return nullptr;
}

void RegisterCloverDialect(::mlir::DialectRegistry& registry) {
  registry.insert<CloverDialect>();
}

}  // namespace mlir::clover
