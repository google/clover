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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "clover/test/e2e_ops_stub.h"
#ifdef CLOVER_MUTABLE_VERIFIERS
#include "clover/test/e2e_ops_verifiers_mutable.h"
#else
#include "clover/test/e2e_ops_verifiers.h"
#endif
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Traits.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::test {
namespace {

using ::testing::HasSubstr;

constexpr int64_t kDyn = mlir::ShapedType::kDynamic;

class E2eBroadcastCcTest : public ::testing::Test {
 protected:
  E2eBroadcastCcTest() : context_(mlir::MLIRContext::Threading::DISABLED) {
    context_.allowUnregisteredDialects();
    context_.loadDialect<mlir::test::TestDialect>();
  }

  mlir::Value MakeValue(mlir::Type type) {
    return block_.addArgument(type, mlir::UnknownLoc::get(&context_));
  }

  mlir::UnrankedTensorType UnrankedType() {
    return mlir::UnrankedTensorType::get(mlir::Float32Type::get(&context_));
  }

  mlir::RankedTensorType TensorType(llvm::ArrayRef<int64_t> shape) {
    return mlir::RankedTensorType::get(shape,
                                       mlir::Float32Type::get(&context_));
  }

  mlir::LogicalResult RunBroadcast(mlir::Value lhs, mlir::Value rhs,
                                   mlir::Value output, uint32_t mode,
                                   std::string* err) {
    err->clear();
    BroadcastOp op;
    op.error_out = err;
    op.lhs = lhs;
    op.mode = mode;
    op.output = output;
    op.rhs = rhs;
    return verify_test_BroadcastOp(op);
  }

  mlir::Block block_;
  mlir::MLIRContext context_;
};

// Exhaustively compares `broadcast.shapes_compatible` (mode 1) and
// `broadcast.right_aligned_dim` / `broadcast.dim` (mode 4) against upstream
// `mlir::OpTrait::util::getBroadcastedShape` across static, dynamic, unit (1),
// zero (0), scalar, and rank-extended shape combinations.
TEST_F(E2eBroadcastCcTest,
       ShapesCompatibleAndBroadcastDimMatchUpstreamGetBroadcastedShape) {
  const std::vector<std::vector<int64_t>> shapes = {
      {},           {0},          {1},       {2},          {3},
      {4},          {kDyn},       {1, 1},    {1, 4},       {3, 1},
      {3, 4},       {3, 0},       {1, 0},    {kDyn, 0},    {0, kDyn},
      {kDyn, 1},    {1, kDyn},    {kDyn, 4}, {3, kDyn},    {kDyn, kDyn},
      {2, 3, 4},    {1, 3, 1},    {2, 1, 4}, {kDyn, 3, 1}, {2, kDyn, 4},
      {1, kDyn, 1}, {2, 3, kDyn},
  };

  std::string err;
  for (const auto& s1 : shapes) {
    for (const auto& s2 : shapes) {
      llvm::SmallVector<int64_t, 4> expected_result;
      const bool upstream_ok =
          mlir::OpTrait::util::getBroadcastedShape(s1, s2, expected_result);

      mlir::Value lhs = MakeValue(TensorType(s1));
      mlir::Value rhs = MakeValue(TensorType(s2));
      mlir::Value dummy_out = MakeValue(TensorType({}));

      const bool clover_compat =
          mlir::succeeded(RunBroadcast(lhs, rhs, dummy_out, /*mode=*/1, &err));
      EXPECT_EQ(clover_compat, upstream_ok)
          << "s1 size=" << s1.size() << ", s2 size=" << s2.size();
      if (!upstream_ok) {
        EXPECT_THAT(err, HasSubstr("shapes are not broadcast-compatible"));
        continue;
      }

      // Mode 4 checks that `broadcast.right_aligned_dim` produces the exact
      // broadcasted extent (including `kDynamic` vs static) at every axis.
      mlir::Value exact_out = MakeValue(TensorType(expected_result));
      EXPECT_TRUE(
          mlir::succeeded(RunBroadcast(lhs, rhs, exact_out, /*mode=*/4, &err)))
          << err;

      // Perturbing any dimension of `expected_result` must be rejected by mode
      // 4 (`==` check on `right_aligned_dim`).
      for (size_t i = 0; i < expected_result.size(); ++i) {
        std::vector<int64_t> bad_result(expected_result.begin(),
                                        expected_result.end());
        bad_result[i] = (bad_result[i] == kDyn) ? 7 : bad_result[i] + 1;
        mlir::Value bad_out = MakeValue(TensorType(bad_result));
        EXPECT_TRUE(
            mlir::failed(RunBroadcast(lhs, rhs, bad_out, /*mode=*/4, &err)));
        EXPECT_THAT(err, HasSubstr("broadcast dim"));
      }
    }
  }
}

// Exhaustively compares `broadcast.shapes_statically_compatible` (mode 3)
// against upstream `mlir::OpTrait::util::staticallyKnownBroadcastable`.
TEST_F(E2eBroadcastCcTest,
       ShapesStaticallyCompatibleMatchesUpstreamStaticallyKnownBroadcastable) {
  const std::vector<std::vector<int64_t>> shapes = {
      {},        {0},       {1},       {3},       {4},          {kDyn},
      {1, 1},    {1, 4},    {3, 1},    {3, 4},    {kDyn, 1},    {1, kDyn},
      {kDyn, 4}, {3, kDyn}, {kDyn, 0}, {0, kDyn}, {kDyn, kDyn}, {2, 3, 4},
      {1, 3, 1}, {2, 1, 4}, {2, 3, 1}, {2, 4, 4}, {2, kDyn, 4}, {1, kDyn, 4},
  };

  std::string err;
  for (const auto& s1 : shapes) {
    for (const auto& s2 : shapes) {
      const bool upstream_static_ok =
          mlir::OpTrait::util::staticallyKnownBroadcastable(s1, s2);

      mlir::Value lhs = MakeValue(TensorType(s1));
      mlir::Value rhs = MakeValue(TensorType(s2));
      mlir::Value dummy_out = MakeValue(TensorType({}));

      const bool clover_static_ok =
          mlir::succeeded(RunBroadcast(lhs, rhs, dummy_out, /*mode=*/3, &err));
      EXPECT_EQ(clover_static_ok, upstream_static_ok);
      if (!upstream_static_ok) {
        EXPECT_THAT(err, HasSubstr("shapes are not statically broadcastable"));
      }
    }
  }

  // Highlight the key distinction: `(?, 4)` is optimistically compatible under
  // `getBroadcastedShape` (mode 1) because `?` could be 1 or 4 at runtime, but
  // is rejected by `staticallyKnownBroadcastable` (mode 3) because `?` is not
  // guaranteed to equal 1 or 4 at runtime. Conversely, `(?, 1)` succeeds in
  // both because 1 broadcasts to any runtime extent.
  mlir::Value dyn_vec = MakeValue(TensorType({kDyn}));
  mlir::Value four_vec = MakeValue(TensorType({4}));
  mlir::Value one_vec = MakeValue(TensorType({1}));
  mlir::Value dummy = MakeValue(TensorType({}));

  EXPECT_TRUE(mlir::succeeded(
      RunBroadcast(dyn_vec, four_vec, dummy, /*mode=*/1, &err)));
  EXPECT_TRUE(
      mlir::failed(RunBroadcast(dyn_vec, four_vec, dummy, /*mode=*/3, &err)));
  EXPECT_TRUE(
      mlir::succeeded(RunBroadcast(dyn_vec, one_vec, dummy, /*mode=*/1, &err)));
  EXPECT_TRUE(
      mlir::succeeded(RunBroadcast(dyn_vec, one_vec, dummy, /*mode=*/3, &err)));
}

TEST_F(E2eBroadcastCcTest, ShapesOutputCompatibleHandlesStaticDynamicAndRanks) {
  std::string err;
  mlir::Value lhs = MakeValue(TensorType({2, 1, 4}));
  mlir::Value rhs = MakeValue(TensorType({3, 1}));

  // Exact broadcasted output `[2, 3, 4]` and dynamic-compatible output
  // `[2, ?, 4]` both succeed.
  EXPECT_TRUE(mlir::succeeded(RunBroadcast(
      lhs, rhs, MakeValue(TensorType({2, 3, 4})), /*mode=*/2, &err)));
  EXPECT_TRUE(mlir::succeeded(RunBroadcast(
      lhs, rhs, MakeValue(TensorType({2, kDyn, 4})), /*mode=*/2, &err)));

  // Dynamic broadcasted dim `[2, ?, 4]` is compatible with static output
  // `[2, 5, 4]`.
  mlir::Value dyn_rhs = MakeValue(TensorType({kDyn, 1}));
  EXPECT_TRUE(mlir::succeeded(RunBroadcast(
      lhs, dyn_rhs, MakeValue(TensorType({2, 5, 4})), /*mode=*/2, &err)));

  // Rank mismatch on output (`[3, 4]` or `[1, 2, 3, 4]` instead of rank 3) is
  // rejected by `shapes_output_compatible`.
  EXPECT_TRUE(mlir::failed(RunBroadcast(lhs, rhs, MakeValue(TensorType({3, 4})),
                                        /*mode=*/2, &err)));
  EXPECT_THAT(err, HasSubstr("output shape is not broadcast-compatible"));
  EXPECT_TRUE(mlir::failed(RunBroadcast(
      lhs, rhs, MakeValue(TensorType({1, 2, 3, 4})), /*mode=*/2, &err)));

  // Dimension mismatch on output (`[2, 5, 4]` for static `[2, 3, 4]`) is
  // rejected.
  EXPECT_TRUE(mlir::failed(RunBroadcast(
      lhs, rhs, MakeValue(TensorType({2, 5, 4})), /*mode=*/2, &err)));
  EXPECT_THAT(err, HasSubstr("output shape is not broadcast-compatible"));
}

// Exhaustively compares `broadcast.tensors_broadcastable` (mode 0) against
// upstream `mlir::OpTrait::impl::verifyCompatibleOperandBroadcast` across all
// `(shapes ∪ {unranked})^3` triples.
TEST_F(E2eBroadcastCcTest,
       TensorsBroadcastableMatchesResultsBroadcastableShapeTrait) {
  const std::vector<std::vector<int64_t>> shapes = {
      {},        {0},       {1},          {2},          {3},          {4},
      {kDyn},    {1, 1},    {1, 4},       {3, 1},       {3, 4},       {3, 0},
      {1, 0},    {kDyn, 0}, {kDyn, 1},    {kDyn, 4},    {kDyn, kDyn}, {2, 3, 4},
      {1, 3, 1}, {2, 1, 4}, {kDyn, 3, 1}, {2, kDyn, 4},
  };

  std::vector<mlir::Value> candidates;
  candidates.reserve(shapes.size() + 1);
  candidates.push_back(MakeValue(UnrankedType()));
  for (const auto& s : shapes) {
    candidates.push_back(MakeValue(TensorType(s)));
  }

  mlir::ScopedDiagnosticHandler diag_handler(
      &context_, [](mlir::Diagnostic&) { return mlir::success(); });

  std::string err;
  const mlir::Location loc = mlir::UnknownLoc::get(&context_);
  for (mlir::Value lhs : candidates) {
    for (mlir::Value rhs : candidates) {
      for (mlir::Value out : candidates) {
        mlir::OperationState state(loc, "test.bcast_oracle");
        state.addOperands({lhs, rhs});
        state.addTypes({out.getType()});
        mlir::Operation* oracle_op = mlir::Operation::create(state);
        const mlir::LogicalResult oracle =
            mlir::OpTrait::impl::verifyCompatibleOperandBroadcast(oracle_op);
        oracle_op->destroy();

        const mlir::LogicalResult clover_mode_0 =
            RunBroadcast(lhs, rhs, out, /*mode=*/0, &err);
        EXPECT_EQ(mlir::succeeded(oracle), mlir::succeeded(clover_mode_0))
            << "lhs=" << mlir::debugString(lhs.getType())
            << " rhs=" << mlir::debugString(rhs.getType())
            << " out=" << mlir::debugString(out.getType());
        if (mlir::failed(oracle)) {
          EXPECT_THAT(err, HasSubstr("tensors are not broadcastable"));
        }
      }
    }
  }
}

}  // namespace
}  // namespace mlir::test
