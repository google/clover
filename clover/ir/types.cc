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

#include "clover/ir/types.h"

#include <tuple>    // IWYU pragma: keep
#include <utility>  // IWYU pragma: keep

#include "llvm/ADT/Hashing.h"  // IWYU pragma: keep
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"  // IWYU pragma: keep
#include "llvm/Support/Casting.h"
#include "mlir/IR/Builders.h"  // IWYU pragma: keep
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"  // IWYU pragma: keep
#include "mlir/IR/OpImplementation.h"  // IWYU pragma: keep
#include "mlir/Support/LogicalResult.h"
#include "clover/ir/dialect.h"

// Include auto-generated TableGen definitions for types.
#define GET_TYPEDEF_CLASSES
#include "clover/ir/clover_types_cc.cc.inc"

namespace mlir::clover {

void CloverDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "clover/ir/clover_types_cc.cc.inc"
      >();
}

::mlir::Type CloverDialect::parseType(::mlir::DialectAsmParser& parser) const {
  ::llvm::StringRef mnemonic;
  ::mlir::Type genType;
  auto parseResult = generatedTypeParser(parser, &mnemonic, genType);
  if (parseResult.has_value()) {
    if (::mlir::succeeded(*parseResult)) return genType;
    return {};
  }

  return ::mlir::OpaqueType::get(
      ::mlir::StringAttr::get(getContext(), getNamespace()),
      parser.getFullSymbolSpec());
}

void CloverDialect::printType(::mlir::Type type,
                              ::mlir::DialectAsmPrinter& printer) const {
  if (::mlir::succeeded(generatedTypePrinter(type, printer))) return;
  if (auto opaqueType = ::llvm::dyn_cast<::mlir::OpaqueType>(type)) {
    printer << opaqueType.getTypeData();
    return;
  }
}

}  // namespace mlir::clover
