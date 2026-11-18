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

#include "clover/ir/attrs.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"  // IWYU pragma: keep
#include "llvm/Support/Casting.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"  // IWYU pragma: keep
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LogicalResult.h"
#include "clover/ir/dialect.h"

// Include auto-generated TableGen definitions for enums.
#include "clover/ir/clover_attrs_cc.cc.inc"

namespace mlir::clover {

::mlir::Attribute CloverDialect::parseAttribute(
    ::mlir::DialectAsmParser& parser, ::mlir::Type type) const {
  ::llvm::StringRef attrTag;
  if (failed(parser.parseKeyword(&attrTag))) return {};

  if (attrTag == "runtime_type_kind") {
    bool hasAngle = parser.parseOptionalLess().succeeded();
    ::llvm::StringRef enumStr;
    if (failed(parser.parseKeyword(&enumStr))) return {};
    if (hasAngle && failed(parser.parseGreater())) return {};
    auto val = symbolizeRuntimeTypeKind(enumStr);
    if (!val) {
      parser.emitError(parser.getCurrentLocation(),
                       "invalid runtime type kind: ")
          << enumStr;
      return {};
    }
    return RuntimeTypeKindAttr::get(getContext(), *val);
  }

  return ::mlir::OpaqueAttr::get(
      ::mlir::StringAttr::get(getContext(), getNamespace()),
      parser.getFullSymbolSpec(), type);
}

void CloverDialect::printAttribute(::mlir::Attribute attr,
                                   ::mlir::DialectAsmPrinter& printer) const {
  if (auto a = ::llvm::dyn_cast<RuntimeTypeKindAttr>(attr)) {
    printer << "runtime_type_kind<" << stringifyRuntimeTypeKind(a.getValue())
            << ">";
    return;
  }
  if (auto opaqueAttr = ::llvm::dyn_cast<::mlir::OpaqueAttr>(attr)) {
    printer << opaqueAttr.getAttrData();
    return;
  }
}

}  // namespace mlir::clover
