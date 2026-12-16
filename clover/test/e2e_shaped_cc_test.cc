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

#include <cstdint>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "clover/test/e2e_mlir_ops.h"
#include "clover/test/e2e_shaped_ops_verifiers.h"

namespace mlir::test {
namespace {

using ::testing::HasSubstr;

constexpr int64_t kDyn = mlir::ShapedType::kDynamic;

class E2eShapedCcTest : public ::testing::Test {
 protected:
  E2eShapedCcTest()
      : context_(mlir::MLIRContext::Threading::DISABLED), builder_(&context_) {
    context_.loadDialect<mlir::test::TestDialect>();
  }

  mlir::Value MakeArg(mlir::Type type) {
    return block_.addArgument(type, mlir::UnknownLoc::get(&context_));
  }

  mlir::LogicalResult VerifyPair(mlir::Type in_type, mlir::Type out_type,
                                 mlir::Type opt_extra_type, std::string* err) {
    err->clear();
    mlir::ScopedDiagnosticHandler handler(&context_,
                                          [err](mlir::Diagnostic& diag) {
                                            if (!err->empty()) *err += '\n';
                                            *err += diag.str();
                                          });
    mlir::Value in_val = MakeArg(in_type);
    mlir::Value opt_val = opt_extra_type ? MakeArg(opt_extra_type) : nullptr;
    builder_.setInsertionPointToEnd(&block_);
    auto op = ShapedPairOp::create(builder_, mlir::UnknownLoc::get(&context_),
                                   out_type, in_val, opt_val);
    mlir::LogicalResult res = verify_test_ShapedPairOp(op);
    op.erase();
    return res;
  }

  mlir::LogicalResult VerifyVariadic(llvm::ArrayRef<mlir::Type> in_types,
                                     mlir::Type out_type, std::string* err) {
    err->clear();
    mlir::ScopedDiagnosticHandler handler(&context_,
                                          [err](mlir::Diagnostic& diag) {
                                            if (!err->empty()) *err += '\n';
                                            *err += diag.str();
                                          });
    llvm::SmallVector<mlir::Value> in_vals;
    for (mlir::Type t : in_types) {
      in_vals.push_back(MakeArg(t));
    }
    builder_.setInsertionPointToEnd(&block_);
    auto op = ShapedVariadicOp::create(
        builder_, mlir::UnknownLoc::get(&context_), out_type, in_vals);
    mlir::LogicalResult res = verify_test_ShapedVariadicOp(op);
    op.erase();
    return res;
  }

  mlir::MLIRContext context_;
  mlir::OpBuilder builder_;
  mlir::Block block_;
};

TEST_F(E2eShapedCcTest, AcceptsMatchingPlainTensors) {
  auto f32 = builder_.getF32Type();
  auto t_in = mlir::RankedTensorType::get({2, kDyn, 4}, f32);
  auto t_out = mlir::RankedTensorType::get({2, 3, 4}, f32);
  std::string err;
  EXPECT_TRUE(mlir::succeeded(
      VerifyPair(t_in, t_out, /*opt_extra_type=*/nullptr, &err)))
      << err;
}

TEST_F(E2eShapedCcTest, NarrowedTensorCheckRejectsNonF32PlainTensor) {
  auto i8 = builder_.getIntegerType(8);
  auto t = mlir::RankedTensorType::get({2, 3}, i8);
  std::string err;
  EXPECT_TRUE(mlir::failed(VerifyPair(t, t, /*opt_extra_type=*/nullptr, &err)));
  EXPECT_THAT(err, HasSubstr("plain tensor must have f32 element type"));
}

TEST_F(E2eShapedCcTest, AcceptsMatchingNonTensorShapedTypes) {
  auto i8 = builder_.getIntegerType(8);
  auto m_in = mlir::MemRefType::get({2, kDyn}, i8);
  auto m_out = mlir::MemRefType::get({2, 5}, i8);
  std::string err;
  // MemRef (non-tensor ShapedType) skips the narrowed `tensor`-only f32 check
  // while still running the shared `shaped` rank, shape, and dtype checks.
  EXPECT_TRUE(mlir::succeeded(
      VerifyPair(m_in, m_out, /*opt_extra_type=*/nullptr, &err)))
      << err;

  auto v = mlir::VectorType::get({2, 5}, i8);
  EXPECT_TRUE(
      mlir::succeeded(VerifyPair(v, v, /*opt_extra_type=*/nullptr, &err)))
      << err;

  auto unranked_m = mlir::UnrankedMemRefType::get(i8, /*memorySpace=*/0);
  EXPECT_TRUE(mlir::succeeded(
      VerifyPair(unranked_m, m_out, /*opt_extra_type=*/nullptr, &err)))
      << err;
}

TEST_F(E2eShapedCcTest, RejectsNonTensorShapedShapeAndDtypeMismatch) {
  auto i8 = builder_.getIntegerType(8);
  auto i16 = builder_.getIntegerType(16);
  std::string err;

  EXPECT_TRUE(mlir::failed(VerifyPair(mlir::MemRefType::get({2, 3}, i8),
                                      mlir::MemRefType::get({2, 4}, i8),
                                      /*opt_extra_type=*/nullptr, &err)));
  EXPECT_THAT(err, HasSubstr("dimension 1 mismatch"));

  EXPECT_TRUE(mlir::failed(VerifyPair(mlir::MemRefType::get({2, 3}, i8),
                                      mlir::MemRefType::get({2, 3}, i16),
                                      /*opt_extra_type=*/nullptr, &err)));
  EXPECT_THAT(err, HasSubstr("element types must match"));
}

TEST_F(E2eShapedCcTest, RejectsMixedTensorAndNonTensorShaped) {
  auto f32 = builder_.getF32Type();
  auto t = mlir::RankedTensorType::get({2, 3}, f32);
  auto m = mlir::MemRefType::get({2, 3}, f32);
  std::string err;
  EXPECT_TRUE(mlir::failed(VerifyPair(t, m, /*opt_extra_type=*/nullptr, &err)));
  EXPECT_THAT(err, HasSubstr("input and output must both be plain tensors or "
                             "both be non-tensor shaped"));
}

TEST_F(E2eShapedCcTest, RejectsNonShapedScalar) {
  auto i32 = builder_.getIntegerType(32);
  std::string err;
  EXPECT_TRUE(
      mlir::failed(VerifyPair(i32, i32, /*opt_extra_type=*/nullptr, &err)));
  EXPECT_THAT(err, HasSubstr("input must be a shaped type"));
}

TEST_F(E2eShapedCcTest, ChecksOptionalShapedOperand) {
  auto i8 = builder_.getIntegerType(8);
  auto i16 = builder_.getIntegerType(16);
  auto m = mlir::MemRefType::get({2, 3}, i8);
  std::string err;

  EXPECT_TRUE(mlir::succeeded(VerifyPair(m, m, m, &err))) << err;
  EXPECT_TRUE(
      mlir::failed(VerifyPair(m, m, mlir::MemRefType::get({2, 3}, i16), &err)));
  EXPECT_THAT(err, HasSubstr("opt_extra element type must match input"));
}

TEST_F(E2eShapedCcTest, VariadicShapedAndTensorUpcast) {
  auto f32 = builder_.getF32Type();
  auto i8 = builder_.getIntegerType(8);
  auto t_out = mlir::RankedTensorType::get({2, 3}, f32);
  auto m_ok = mlir::MemRefType::get({4, 5}, f32);
  auto t_ok = mlir::RankedTensorType::get({6, 7}, f32);
  std::string err;

  EXPECT_TRUE(mlir::succeeded(VerifyVariadic({m_ok, t_ok}, t_out, &err)))
      << err;

  EXPECT_TRUE(mlir::failed(
      VerifyVariadic({mlir::MemRefType::get({4}, f32)}, t_out, &err)));
  EXPECT_THAT(err, HasSubstr("variadic input rank must match output rank"));

  EXPECT_TRUE(mlir::failed(
      VerifyVariadic({mlir::MemRefType::get({4, 5}, i8)}, t_out, &err)));
  EXPECT_THAT(err, HasSubstr("variadic input element type must match output"));
}

}  // namespace
}  // namespace mlir::test
