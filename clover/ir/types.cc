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

#include <string>
#include <tuple>    // IWYU pragma: keep
#include <utility>  // IWYU pragma: keep

#include "llvm/ADT/Hashing.h"  // IWYU pragma: keep
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"  // IWYU pragma: keep
#include "llvm/Support/Casting.h"  // IWYU pragma: keep
#include "llvm/Support/SMLoc.h"
#include "mlir/IR/Builders.h"  // IWYU pragma: keep
#include "mlir/IR/BuiltinTypes.h"  // IWYU pragma: keep
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectImplementation.h"  // IWYU pragma: keep
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LogicalResult.h"
#include "clover/ir/attrs.h"
#include "clover/ir/dialect.h"

// Include auto-generated TableGen definitions for types.
#define GET_TYPEDEF_CLASSES
#include "clover/ir/clover_types_cc.cc.inc"

namespace mlir::clover {
namespace {

// Returns whether `segment` is a non-empty identifier
// (`[A-Za-z_][A-Za-z0-9_]*`).
bool IsValidIdentifierSegment(::llvm::StringRef segment) {
  if (segment.empty()) {
    return false;
  }
  if (!::llvm::isAlpha(segment.front()) && segment.front() != '_') {
    return false;
  }
  for (char ch : segment.drop_front()) {
    if (!::llvm::isAlnum(ch) && ch != '_') {
      return false;
    }
  }
  return true;
}

// Returns whether `storage_type` is a valid C++ qualified type identifier
// (`(::)?ident(::ident)*`).
bool IsValidCppQualifiedName(::llvm::StringRef storage_type) {
  if (storage_type.empty()) {
    return false;
  }
  if (storage_type.starts_with("::")) {
    storage_type = storage_type.drop_front(2);
    if (storage_type.empty()) {
      return false;
    }
  }
  while (true) {
    auto [segment, rest] = storage_type.split("::");
    if (!IsValidIdentifierSegment(segment)) {
      return false;
    }
    if (rest.empty()) {
      // Reject a trailing "::" (e.g., "mlir::").
      return !storage_type.ends_with("::");
    }
    storage_type = rest;
  }
}

// Returns whether `name` is a valid dotted identifier (`ident(.ident)*`).
bool IsValidTypeRefName(::llvm::StringRef name) {
  if (name.empty()) {
    return false;
  }
  while (true) {
    auto [segment, rest] = name.split('.');
    if (!IsValidIdentifierSegment(segment)) {
      return false;
    }
    if (rest.empty()) {
      // Reject a trailing "." (e.g., "tfl.").
      return !name.ends_with(".");
    }
    name = rest;
  }
}

// Returns whether `type` is a valid scalar integer or float inside
// `!clover.value<...>` (or inside `complex<...>` wrapped by it).
bool IsValidValueScalarType(::mlir::Type type) {
  if (auto int_type = ::llvm::dyn_cast<::mlir::IntegerType>(type)) {
    return int_type.getWidth() > 0;
  }
  return ::llvm::isa<::mlir::FloatType>(type);
}

// Returns whether `type` is permitted as the inner type of `!clover.value<T>`.
// Uses an allowlist so unsupported builtin/foreign types and future Clover
// TypeDefs fail closed instead of escaping past the verifier.
bool IsValidValueInnerType(::mlir::Type type) {
  if (IsValidValueScalarType(type)) {
    return true;
  }
  if (auto complex_type = ::llvm::dyn_cast<::mlir::ComplexType>(type)) {
    return IsValidValueScalarType(complex_type.getElementType());
  }
  if (::llvm::isa<ImportedMlirType, RuntimeType, StringType, TypeRefType>(
          type)) {
    return true;
  }
  if (auto clover_type = ::llvm::dyn_cast<TypeType>(type)) {
    return clover_type.getKind() == RuntimeTypeKind::ANY;
  }
  return false;
}

}  // namespace

::mlir::LogicalResult AttributeType::verify(
    ::llvm::function_ref<::mlir::InFlightDiagnostic()> emit_error,
    ::llvm::StringRef storage_type) {
  if (!IsValidCppQualifiedName(storage_type)) {
    return emit_error() << "invalid clover attribute storage type: '"
                        << storage_type << "'";
  }
  return ::mlir::success();
}

::mlir::Type AttributeType::parse(::mlir::AsmParser& parser) {
  if (::mlir::failed(parser.parseLess())) {
    return {};
  }
  ::llvm::SMLoc loc = parser.getCurrentLocation();
  std::string storage_type;
  if (::mlir::succeeded(parser.parseOptionalColon())) {
    if (::mlir::failed(parser.parseColon())) {
      return {};
    }
    storage_type += "::";
  }
  ::llvm::StringRef segment;
  if (::mlir::failed(parser.parseKeyword(&segment))) {
    return {};
  }
  storage_type += segment;
  while (::mlir::succeeded(parser.parseOptionalColon())) {
    if (::mlir::failed(parser.parseColon()) ||
        ::mlir::failed(parser.parseKeyword(&segment))) {
      return {};
    }
    storage_type += "::";
    storage_type += segment;
  }
  if (::mlir::failed(parser.parseGreater())) {
    return {};
  }
  return getChecked([&]() { return parser.emitError(loc); },
                    parser.getContext(), storage_type);
}

void AttributeType::print(::mlir::AsmPrinter& printer) const {
  printer << "<" << getStorageType() << ">";
}

::mlir::LogicalResult TypeRefType::verify(
    ::llvm::function_ref<::mlir::InFlightDiagnostic()> emit_error,
    ::llvm::StringRef name) {
  if (!IsValidTypeRefName(name)) {
    return emit_error() << "invalid clover typeref name: '" << name << "'";
  }
  return ::mlir::success();
}

::mlir::Type TypeRefType::parse(::mlir::AsmParser& parser) {
  if (::mlir::failed(parser.parseLess())) {
    return {};
  }
  ::llvm::SMLoc loc = parser.getCurrentLocation();
  ::llvm::StringRef name;
  if (::mlir::failed(parser.parseKeyword(&name)) ||
      ::mlir::failed(parser.parseGreater())) {
    return {};
  }
  return getChecked([&]() { return parser.emitError(loc); },
                    parser.getContext(), name);
}

void TypeRefType::print(::mlir::AsmPrinter& printer) const {
  printer << "<" << getName() << ">";
}

::mlir::LogicalResult ValueType::verify(
    ::llvm::function_ref<::mlir::InFlightDiagnostic()> emit_error,
    ::mlir::Type inner_type) {
  if (!inner_type) {
    return emit_error() << "clover value type requires a non-null inner type";
  }
  if (!IsValidValueInnerType(inner_type)) {
    return emit_error() << "invalid inner type for clover value type: "
                        << inner_type;
  }
  return ::mlir::success();
}

void CloverDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "clover/ir/clover_types_cc.cc.inc"
      >();
}

}  // namespace mlir::clover
