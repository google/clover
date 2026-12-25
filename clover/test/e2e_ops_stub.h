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

#ifndef CLOVER_TEST_E2E_OPS_STUB_H_
#define CLOVER_TEST_E2E_OPS_STUB_H_

#include <cstdint>
#include <optional>
#include <string>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LogicalResult.h"

// Auto-generated TableGen declarations for the test dialect and ops.
#include "clover/test/e2e_dialect.h.inc"

#define GET_OP_CLASSES
#include "clover/test/e2e_ops.h.inc"

// Hand-written stand-ins for the C++ op classes ODS would generate from
// `e2e_ops.td`, exposing the same getter names and return types (alongside
// the auto-generated `TestDialect` and ops above). Verifiers emitted
// from `e2e_ops.clover` are compiled and run against them in
// `e2e_ops_cc_test.cc`.

namespace mlir::test {

// Collects the diagnostic streamed into `emitOpError() << ...`.
struct E2eDiagnosticStream {
  std::string* error_out = nullptr;
  std::string buffer;

  // Like `mlir::Diagnostic`, wraps streamed types in single quotes.
  E2eDiagnosticStream& operator<<(mlir::Type type) {
    llvm::raw_string_ostream os(buffer);
    os << '\'' << type << '\'';
    if (error_out != nullptr) {
      *error_out = buffer;
    }
    return *this;
  }

  template <typename T>
  E2eDiagnosticStream& operator<<(const T& val) {
    llvm::raw_string_ostream os(buffer);
    os << val;
    if (error_out != nullptr) {
      *error_out = buffer;
    }
    return *this;
  }

  operator mlir::LogicalResult() const { return mlir::failure(); }
};

// Diagnostic plumbing shared by the stub ops.
struct E2eOpBase {
  std::string* error_out = nullptr;

  virtual ~E2eOpBase() = default;

  const E2eOpBase* operator->() const { return this; }
  E2eOpBase* operator->() { return this; }
  virtual unsigned getNumOperands() const { return 0; }
  virtual unsigned getNumResults() const { return 0; }
  std::optional<mlir::Attribute> getInherentAttr(llvm::StringRef) const {
    return std::nullopt;
  }

  E2eDiagnosticStream emitOpError() const {
    return E2eDiagnosticStream{error_out};
  }

  mlir::LogicalResult emitOpError(llvm::StringRef msg) const {
    if (error_out != nullptr) {
      *error_out = std::string(msg);
    }
    return mlir::failure();
  }
};

// `test.array_attrs`: getters return attributes/ArrayRefs like ODS's would.
struct ArrayAttrsOp : E2eOpBase {
  llvm::SmallVector<bool> flags;
  std::optional<llvm::SmallVector<int32_t>> opt_dilation;
  std::optional<mlir::ArrayAttr> opt_perm;
  mlir::ArrayAttr perm;
  llvm::SmallVector<float> scales;
  llvm::SmallVector<int64_t> strides;

  llvm::ArrayRef<bool> getFlags() const { return flags; }
  std::optional<llvm::ArrayRef<int32_t>> getOptDilation() const {
    if (!opt_dilation.has_value()) return std::nullopt;
    return llvm::ArrayRef<int32_t>(*opt_dilation);
  }
  std::optional<mlir::ArrayAttr> getOptPerm() const { return opt_perm; }
  mlir::ArrayAttr getPerm() const { return perm; }
  llvm::ArrayRef<float> getScales() const { return scales; }
  llvm::ArrayRef<int64_t> getStrides() const { return strides; }
};

// `test.broadcast`.
struct BroadcastOp : E2eOpBase {
  mlir::Value lhs;
  uint32_t mode = 0;
  mlir::Value output;
  mlir::Value rhs;

  uint32_t getMode() const { return mode; }

  unsigned getNumOperands() const override {
    return (lhs ? 1 : 0) + (rhs ? 1 : 0);
  }
  unsigned getNumResults() const override { return output ? 1 : 0; }

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return lhs;
    if (index == 1) return rhs;
    return {};
  }

  llvm::ArrayRef<mlir::Value> getODSResults(unsigned index) const {
    if (index == 0) return output;
    return {};
  }
};

// `test.constant`: `strides` may be produced by a constant op.
struct ConstantOp : E2eOpBase {
  mlir::Value input;
  mlir::Value strides;
  unsigned extra_operands = 0;
  unsigned extra_results = 0;

  unsigned getNumOperands() const override {
    return (input ? 1 : 0) + (strides ? 1 : 0) + extra_operands;
  }
  unsigned getNumResults() const override { return extra_results; }

  mlir::MLIRContext* getContext() const { return input.getContext(); }
  mlir::Value getInput() const { return input; }
  mlir::Value getStrides() const { return strides; }

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    if (index == 1) return strides;
    return {};
  }
};

// `test.constant_int`: `value` may be produced by a constant splat op.
struct ConstantIntOp : E2eOpBase {
  mlir::Value value;
  unsigned extra_operands = 0;
  unsigned extra_results = 0;

  unsigned getNumOperands() const override {
    return (value ? 1 : 0) + extra_operands;
  }
  unsigned getNumResults() const override { return extra_results; }

  mlir::MLIRContext* getContext() const { return value.getContext(); }
  mlir::Value getValue() const { return value; }

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return value;
    return {};
  }
};

// `test.elements`: getters return attributes like ODS's would.
struct ElementsOp : E2eOpBase {
  std::optional<mlir::ElementsAttr> opt_sizes;
  mlir::ElementsAttr sizes;
  mlir::DenseIntElementsAttr typed;

  std::optional<mlir::ElementsAttr> getOptSizes() const { return opt_sizes; }
  mlir::ElementsAttr getSizes() const { return sizes; }
  mlir::DenseIntElementsAttr getTyped() const { return typed; }
};

// `test.messages`.
struct MessagesOp : E2eOpBase {
  bool flag = false;
  uint32_t mode = 0;

  bool getFlag() const { return flag; }
  uint32_t getMode() const { return mode; }
};

// `test.optional`: `mask` and `aux` are null when absent.
struct OptionalOp : E2eOpBase {
  mlir::Value aux;
  mlir::Value input;
  mlir::Value mask;
  mlir::Value output;

  unsigned getNumOperands() const override {
    return (input ? 1 : 0) + (mask ? 1 : 0);
  }
  unsigned getNumResults() const override {
    return (output ? 1 : 0) + (aux ? 1 : 0);
  }

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    if (index == 1) {
      return mask ? llvm::ArrayRef<mlir::Value>(mask)
                  : llvm::ArrayRef<mlir::Value>();
    }
    return {};
  }

  llvm::ArrayRef<mlir::Value> getODSResults(unsigned index) const {
    if (index == 0) return output;
    if (index == 1) {
      return aux ? llvm::ArrayRef<mlir::Value>(aux)
                 : llvm::ArrayRef<mlir::Value>();
    }
    return {};
  }
};

// `test.pad`: `paddings` may be produced by a constant op.
struct PadOp : E2eOpBase {
  mlir::Value input;
  mlir::Value paddings;
  mlir::Value output;

  unsigned getNumOperands() const override {
    return (input ? 1 : 0) + (paddings ? 1 : 0);
  }
  unsigned getNumResults() const override { return output ? 1 : 0; }

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    if (index == 1) return paddings;
    return {};
  }

  llvm::ArrayRef<mlir::Value> getODSResults(unsigned index) const {
    if (index == 0) return output;
    return {};
  }
};

// `test.select`.
struct SelectOp : E2eOpBase {
  mlir::Value input;
  uint32_t mode = 0;

  uint32_t getMode() const { return mode; }

  unsigned getNumOperands() const override { return input ? 1 : 0; }
  unsigned getNumResults() const override { return 0; }

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    return {};
  }
};

// `test.shape`.
struct ShapeOp : E2eOpBase {
  mlir::Value input;
  mlir::Value output;
  unsigned extra_operands = 0;
  unsigned extra_results = 0;

  unsigned getNumOperands() const override {
    return (input ? 1 : 0) + extra_operands;
  }
  unsigned getNumResults() const override {
    return (output ? 1 : 0) + extra_results;
  }

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    return {};
  }

  llvm::ArrayRef<mlir::Value> getODSResults(unsigned index) const {
    if (index == 0) return output;
    return {};
  }
};

// `test.slice_shape`.
struct SliceShapeOp : E2eOpBase {
  uint32_t axis = 0;
  mlir::Value input;
  mlir::Value output;
  uint32_t size = 0;

  uint32_t getAxis() const { return axis; }
  uint32_t getSize() const { return size; }

  unsigned getNumOperands() const override { return input ? 1 : 0; }
  unsigned getNumResults() const override { return output ? 1 : 0; }

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    return {};
  }

  llvm::ArrayRef<mlir::Value> getODSResults(unsigned index) const {
    if (index == 0) return output;
    return {};
  }
};

// `test.string`:
// Default-valued attributes: like ODS getters, return the default ("NONE")
// when absent, and are never `std::optional` (so Clover types them `str`).
struct StringOp : E2eOpBase {
  llvm::StringRef activation;
  llvm::StringRef fused = "NONE";
  std::optional<llvm::StringRef> label;
  llvm::StringRef padding = "NONE";

  llvm::StringRef getActivation() const { return activation; }
  llvm::StringRef getFused() const { return fused; }
  std::optional<llvm::StringRef> getLabel() const { return label; }
  llvm::StringRef getPadding() const { return padding; }
};

// `test.variadic`: `values` operands and `output` + `extras` results are read
// from a real `holder` operation (variadic getters return its ranges).
struct VariadicOp : E2eOpBase {
  mlir::Operation* holder = nullptr;
  uint32_t axis = 0;

  uint32_t getAxis() const { return axis; }

  unsigned getNumOperands() const override {
    return holder ? holder->getNumOperands() : 0;
  }
  unsigned getNumResults() const override {
    return holder ? holder->getNumResults() : 0;
  }

  mlir::Operation::operand_range getODSOperands(unsigned index) const {
    if (index == 0) return holder->getOperands();
    return holder->getOperands().take_front(0);
  }

  mlir::Operation::result_range getODSResults(unsigned index) const {
    if (index == 0) return holder->getResults().take_front(1);
    if (index == 1) return holder->getResults().drop_front(1);
    return holder->getResults().take_front(0);
  }
};

}  // namespace mlir::test

#endif  // CLOVER_TEST_E2E_OPS_STUB_H_
