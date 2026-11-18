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

#ifndef CLOVER_CPP_EMITTER_TEST_OPS_STUB_H_
#define CLOVER_CPP_EMITTER_TEST_OPS_STUB_H_

#include <string>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::test {

// Mock diagnostic streaming object for stub ops in unit tests.
struct DiagnosticStreamStub {
  std::string* error_out = nullptr;
  std::string buffer;

  template <typename T>
  DiagnosticStreamStub& operator<<(const T& val) {
    llvm::raw_string_ostream os(buffer);
    os << val;
    if (error_out != nullptr) {
      *error_out = buffer;
    }
    return *this;
  }

  operator mlir::LogicalResult() const { return mlir::failure(); }
};

// Minimal dialect-neutral op stub used to compile and execute C++ verifiers
// emitted from Clover IR in unit tests.
struct AllEqualOneOp {
  mlir::Value input;
  std::string* error_out = nullptr;

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    return {};
  }

  DiagnosticStreamStub emitOpError() const {
    return DiagnosticStreamStub{error_out};
  }

  mlir::LogicalResult emitOpError(llvm::StringRef msg) const {
    if (error_out != nullptr) {
      *error_out = std::string(msg);
    }
    return mlir::failure();
  }
};

struct AnyEqualOneOp {
  mlir::Value input;
  std::string* error_out = nullptr;

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    return {};
  }

  DiagnosticStreamStub emitOpError() const {
    return DiagnosticStreamStub{error_out};
  }

  mlir::LogicalResult emitOpError(llvm::StringRef msg) const {
    if (error_out != nullptr) {
      *error_out = std::string(msg);
    }
    return mlir::failure();
  }
};

struct ConstantIntOp {
  mlir::Value value;
  std::string* error_out = nullptr;

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return value;
    return {};
  }

  DiagnosticStreamStub emitOpError() const {
    return DiagnosticStreamStub{error_out};
  }

  mlir::LogicalResult emitOpError(llvm::StringRef msg) const {
    if (error_out != nullptr) {
      *error_out = std::string(msg);
    }
    return mlir::failure();
  }
};

struct FormatOp {
  int64_t mode = 0;
  int64_t rank = 0;
  std::string* error_out = nullptr;

  int64_t getMode() const { return mode; }
  int64_t getRank() const { return rank; }

  DiagnosticStreamStub emitOpError() const {
    return DiagnosticStreamStub{error_out};
  }

  mlir::LogicalResult emitOpError(llvm::StringRef msg) const {
    if (error_out != nullptr) {
      *error_out = std::string(msg);
    }
    return mlir::failure();
  }
};

struct LoopOp {
  mlir::Value input;
  std::string* error_out = nullptr;

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    return {};
  }

  DiagnosticStreamStub emitOpError() const {
    return DiagnosticStreamStub{error_out};
  }

  mlir::LogicalResult emitOpError(llvm::StringRef msg) const {
    if (error_out != nullptr) {
      *error_out = std::string(msg);
    }
    return mlir::failure();
  }
};

struct ShortCircuitAnyOp {
  mlir::Value input;
  int64_t n = 0;
  std::string* error_out = nullptr;

  int64_t getN() const { return n; }
  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    return {};
  }

  DiagnosticStreamStub emitOpError() const {
    return DiagnosticStreamStub{error_out};
  }

  mlir::LogicalResult emitOpError(llvm::StringRef msg) const {
    if (error_out != nullptr) {
      *error_out = std::string(msg);
    }
    return mlir::failure();
  }
};

struct ShortCircuitShapeOp {
  mlir::Value input;
  std::string* error_out = nullptr;

  llvm::ArrayRef<mlir::Value> getODSOperands(unsigned index) const {
    if (index == 0) return input;
    return {};
  }

  DiagnosticStreamStub emitOpError() const {
    return DiagnosticStreamStub{error_out};
  }

  mlir::LogicalResult emitOpError(llvm::StringRef msg) const {
    if (error_out != nullptr) {
      *error_out = std::string(msg);
    }
    return mlir::failure();
  }
};

}  // namespace mlir::test

#endif  // CLOVER_CPP_EMITTER_TEST_OPS_STUB_H_
