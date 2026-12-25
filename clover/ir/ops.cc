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

#include "clover/ir/ops.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"  // IWYU pragma: keep
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"  // IWYU pragma: keep
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "clover/ir/attrs.h"
#include "clover/ir/types.h"

// Include auto-generated TableGen definitions for operations.
#define GET_OP_CLASSES
#include "clover/ir/clover_ops_cc.cc.inc"

namespace mlir::clover {
namespace {

bool EvalIntCompare(ComparePred pred, const llvm::APInt& lhs,
                    const llvm::APInt& rhs, bool is_unsigned) {
  switch (pred) {
    case ComparePred::EQ:
      return lhs == rhs;
    case ComparePred::NE:
      return lhs != rhs;
    case ComparePred::LT:
      return is_unsigned ? lhs.ult(rhs) : lhs.slt(rhs);
    case ComparePred::LE:
      return is_unsigned ? lhs.ule(rhs) : lhs.sle(rhs);
    case ComparePred::GT:
      return is_unsigned ? lhs.ugt(rhs) : lhs.sgt(rhs);
    case ComparePred::GE:
      return is_unsigned ? lhs.uge(rhs) : lhs.sge(rhs);
  }
  llvm_unreachable("Unhandled ComparePred");
}

bool EvalFloatCompare(ComparePred pred, const llvm::APFloat& lhs,
                      const llvm::APFloat& rhs) {
  const llvm::APFloat::cmpResult cmp = lhs.compare(rhs);
  switch (pred) {
    case ComparePred::EQ:
      return cmp == llvm::APFloat::cmpEqual;
    case ComparePred::NE:
      return cmp != llvm::APFloat::cmpEqual;
    case ComparePred::LT:
      return cmp == llvm::APFloat::cmpLessThan;
    case ComparePred::LE:
      return cmp == llvm::APFloat::cmpLessThan ||
             cmp == llvm::APFloat::cmpEqual;
    case ComparePred::GT:
      return cmp == llvm::APFloat::cmpGreaterThan;
    case ComparePred::GE:
      return cmp == llvm::APFloat::cmpGreaterThan ||
             cmp == llvm::APFloat::cmpEqual;
  }
  llvm_unreachable("Unhandled ComparePred");
}

bool EvalStringCompare(ComparePred pred, llvm::StringRef lhs,
                       llvm::StringRef rhs) {
  switch (pred) {
    case ComparePred::EQ:
      return lhs == rhs;
    case ComparePred::NE:
      return lhs != rhs;
    case ComparePred::LT:
      return lhs < rhs;
    case ComparePred::LE:
      return lhs <= rhs;
    case ComparePred::GT:
      return lhs > rhs;
    case ComparePred::GE:
      return lhs >= rhs;
  }
  llvm_unreachable("Unhandled ComparePred");
}

bool EvalReflexiveCompare(ComparePred pred) {
  switch (pred) {
    case ComparePred::EQ:
    case ComparePred::LE:
    case ComparePred::GE:
      return true;
    case ComparePred::NE:
    case ComparePred::LT:
    case ComparePred::GT:
      return false;
  }
  llvm_unreachable("Unhandled ComparePred");
}

// Returns whether `type` is `i1`, Clover's `bool`.
bool IsBool(::mlir::Type type) { return type.isSignlessInteger(1); }

// Returns whether `type` is an integer other than `i1`.
bool IsNonBoolInteger(::mlir::Type type) {
  return ::llvm::isa<::mlir::IntegerType>(type) && !IsBool(type);
}

}  // namespace

::mlir::LogicalResult BinOp::verify() {
  ::mlir::Type operand_type = getLhs().getType();
  switch (getKind()) {
    case BinOpKind::ADD:
      if (IsBool(operand_type)) {
        return emitOpError("'add' does not support i1 operands");
      }
      return ::mlir::success();
    case BinOpKind::SUB:
    case BinOpKind::MUL:
    case BinOpKind::DIV:
    case BinOpKind::FLOORDIV:
    case BinOpKind::MOD:
      if (!IsNonBoolInteger(operand_type) &&
          !::llvm::isa<::mlir::FloatType>(operand_type)) {
        return emitOpError("'")
               << stringifyBinOpKind(getKind())
               << "' requires non-i1 integer or float operands, got "
               << operand_type;
      }
      return ::mlir::success();
    case BinOpKind::LSHIFT:
    case BinOpKind::RSHIFT:
      if (!IsNonBoolInteger(operand_type)) {
        return emitOpError("'")
               << stringifyBinOpKind(getKind())
               << "' requires non-i1 integer operands, got " << operand_type;
      }
      return ::mlir::success();
    case BinOpKind::BITOR:
    case BinOpKind::BITXOR:
    case BinOpKind::BITAND:
      if (!::llvm::isa<::mlir::IntegerType>(operand_type)) {
        return emitOpError("'")
               << stringifyBinOpKind(getKind())
               << "' requires integer operands, got " << operand_type;
      }
      return ::mlir::success();
    case BinOpKind::LOGICAL_AND:
    case BinOpKind::LOGICAL_OR:
      if (!IsBool(operand_type)) {
        return emitOpError("'")
               << stringifyBinOpKind(getKind())
               << "' requires i1 operands, got " << operand_type;
      }
      return ::mlir::success();
  }
  llvm_unreachable("unhandled BinOpKind");
}

::mlir::OpFoldResult CompareOp::fold(FoldAdaptor adaptor) {
  const ComparePred pred = getPred();
  const ::mlir::Type operand_type = getLhs().getType();

  if (auto lhs_int =
          ::mlir::dyn_cast_if_present<::mlir::IntegerAttr>(adaptor.getLhs()),
      rhs_int =
          ::mlir::dyn_cast_if_present<::mlir::IntegerAttr>(adaptor.getRhs());
      lhs_int && rhs_int &&
      lhs_int.getValue().getBitWidth() == rhs_int.getValue().getBitWidth()) {
    auto int_type = ::mlir::dyn_cast<::mlir::IntegerType>(operand_type);
    // 1-bit signless `i1` represents `bool` (`false = 0 < true = 1`).
    const bool is_unsigned =
        int_type && (int_type.isUnsigned() ||
                     (int_type.isSignless() && int_type.getWidth() == 1));
    return ::mlir::BoolAttr::get(
        getContext(), EvalIntCompare(pred, lhs_int.getValue(),
                                     rhs_int.getValue(), is_unsigned));
  }

  if (auto lhs_fp =
          ::mlir::dyn_cast_if_present<::mlir::FloatAttr>(adaptor.getLhs()),
      rhs_fp = ::mlir::dyn_cast_if_present<::mlir::FloatAttr>(adaptor.getRhs());
      lhs_fp && rhs_fp &&
      &lhs_fp.getValue().getSemantics() == &rhs_fp.getValue().getSemantics()) {
    return ::mlir::BoolAttr::get(
        getContext(),
        EvalFloatCompare(pred, lhs_fp.getValue(), rhs_fp.getValue()));
  }

  if (auto lhs_str =
          ::mlir::dyn_cast_if_present<::mlir::StringAttr>(adaptor.getLhs()),
      rhs_str =
          ::mlir::dyn_cast_if_present<::mlir::StringAttr>(adaptor.getRhs());
      lhs_str && rhs_str) {
    return ::mlir::BoolAttr::get(
        getContext(),
        EvalStringCompare(pred, lhs_str.getValue(), rhs_str.getValue()));
  }

  // Fold reflexive comparisons (`x <pred> x`) only on totally ordered types
  // without NaN (integers, booleans, and strings). Floating-point values are
  // intentionally skipped because `NaN != NaN`.
  if (getLhs() == getRhs() &&
      ::mlir::isa<::mlir::IntegerType, StringType>(operand_type)) {
    return ::mlir::BoolAttr::get(getContext(), EvalReflexiveCompare(pred));
  }

  return {};
}

::mlir::LogicalResult ContainsOp::verify() {
  ::mlir::Type element_type = getElement().getType();
  ::mlir::Type sequence_element_type = getSequence().getType().getElementType();
  if (element_type == sequence_element_type) {
    return ::mlir::success();
  }
  // Mirrors the frontend's `in` contract: integers of different widths or
  // signedness may be compared, but `i1` is a distinct `bool` type.
  if (IsNonBoolInteger(element_type) &&
      IsNonBoolInteger(sequence_element_type)) {
    return ::mlir::success();
  }
  return emitOpError("element type ")
         << element_type << " is not comparable with sequence element type "
         << sequence_element_type;
}

::mlir::LogicalResult FormatOp::verify() {
  if (getFmtPieces().size() != getArgs().size() + 1) {
    return emitOpError("expected fmt_pieces length (")
           << getFmtPieces().size() << ") to equal args count + 1 ("
           << (getArgs().size() + 1) << ")";
  }
  return ::mlir::success();
}

::mlir::LogicalResult GetElementOp::verify() {
  ::mlir::Type expected_type = getSequence().getType().getElementType();
  if (getResult().getType() != expected_type) {
    return emitOpError("result type ")
           << getResult().getType() << " does not match sequence element type "
           << expected_type;
  }
  return ::mlir::success();
}

::mlir::LogicalResult ListOp::verify() {
  ::mlir::Type element_type = getResult().getType().getElementType();
  for (::mlir::Value element : getElements()) {
    if (element.getType() != element_type) {
      return emitOpError("element type ")
             << element.getType() << " does not match list element type "
             << element_type;
    }
  }
  return ::mlir::success();
}

::mlir::OpFoldResult LiteralOp::fold(FoldAdaptor adaptor) {
  return getValueAttr();
}

::mlir::LogicalResult UnaryOp::verify() {
  ::mlir::Type operand_type = getOperand().getType();
  switch (getKind()) {
    case UnaryOpKind::NOT:
      if (!IsBool(operand_type)) {
        return emitOpError("'not' requires an i1 operand, got ")
               << operand_type;
      }
      return ::mlir::success();
    case UnaryOpKind::NEG:
      if (IsBool(operand_type)) {
        return emitOpError("'neg' does not support i1 operands");
      }
      if (operand_type.isUnsignedInteger()) {
        return emitOpError("'neg' does not support unsigned operands, got ")
               << operand_type;
      }
      return ::mlir::success();
  }
  llvm_unreachable("unhandled UnaryOpKind");
}

}  // namespace mlir::clover
