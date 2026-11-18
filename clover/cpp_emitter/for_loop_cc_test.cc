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
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LogicalResult.h"
#include "clover/cpp_emitter/for_loop_verifiers.h"
#include "clover/cpp_emitter/test_ops_stub.h"

namespace mlir::test {
namespace {

using ::testing::HasSubstr;

class ForLoopCcTest : public ::testing::Test {
 protected:
  ForLoopCcTest() : context_(mlir::MLIRContext::Threading::DISABLED) {
    context_.loadDialect<mlir::arith::ArithDialect>();
  }

  mlir::Value MakeTensorValue(llvm::ArrayRef<int64_t> shape) {
    auto tensor_type =
        mlir::RankedTensorType::get(shape, mlir::Float32Type::get(&context_));
    return block_.addArgument(tensor_type, mlir::UnknownLoc::get(&context_));
  }

  mlir::Value MakeUnrankedTensorValue() {
    auto tensor_type =
        mlir::UnrankedTensorType::get(mlir::Float32Type::get(&context_));
    return block_.addArgument(tensor_type, mlir::UnknownLoc::get(&context_));
  }

  mlir::MLIRContext context_;
  mlir::Block block_;
};

TEST_F(ForLoopCcTest, Rank9TensorPassesBothLoops) {
  // Rank 9 exceeds old unroll caps (e.g. TFL_MAX_BROADCAST_RANK = 4). All 9
  // iterations must execute for the carried sum (9 * 2 = 18) to reach 18.
  std::string err;
  LoopOp op{MakeTensorValue({2, 2, 2, 2, 2, 2, 2, 2, 2}), &err};
  EXPECT_TRUE(mlir::succeeded(verify_test_LoopOp(op)));
  EXPECT_EQ(err, "");
}

TEST_F(ForLoopCcTest, Rank9TensorFailsBodyAssertionOnNinthDimension) {
  // The 9th dimension (index 8) is dynamic (-1), which a rank-8 cap would miss.
  std::string err;
  LoopOp op{
      MakeTensorValue({2, 2, 2, 2, 2, 2, 2, 2, mlir::ShapedType::kDynamic}),
      &err};
  EXPECT_TRUE(mlir::failed(verify_test_LoopOp(op)));
  EXPECT_THAT(err, HasSubstr("dim must be positive"));
}

TEST_F(ForLoopCcTest, Rank9TensorFailsCarriedBooleanOnNinthDimension) {
  // First 8 dims are 3 (sum = 24 >= 18, all >= 2); the 9th dim is 1 (> 0 so the
  // first loop passes, but < 2 so the carried boolean flips to false on the 9th
  // iteration).
  std::string err;
  LoopOp op{MakeTensorValue({3, 3, 3, 3, 3, 3, 3, 3, 1}), &err};
  EXPECT_TRUE(mlir::failed(verify_test_LoopOp(op)));
  EXPECT_THAT(err, HasSubstr("loop invariant failed"));
}

TEST_F(ForLoopCcTest, Rank8TensorFailsCarriedSumBelowThreshold) {
  // Rank 8 with all dims = 2 has carried sum 16 < 18, proving the rank-9 pass
  // above needed the 9th iteration.
  std::string err;
  LoopOp op{MakeTensorValue({2, 2, 2, 2, 2, 2, 2, 2}), &err};
  EXPECT_TRUE(mlir::failed(verify_test_LoopOp(op)));
  EXPECT_THAT(err, HasSubstr("loop invariant failed"));
}

TEST_F(ForLoopCcTest, AllReductionEmptySingleAndFailingSequences) {
  {
    std::string err;
    AllEqualOneOp empty_op{MakeTensorValue({}), &err};
    EXPECT_TRUE(mlir::succeeded(verify_test_AllEqualOneOp(empty_op)));
  }
  {
    std::string err;
    AllEqualOneOp single_ok_op{MakeTensorValue({1}), &err};
    EXPECT_TRUE(mlir::succeeded(verify_test_AllEqualOneOp(single_ok_op)));
  }
  {
    std::string err;
    AllEqualOneOp single_fail_op{MakeTensorValue({2}), &err};
    EXPECT_TRUE(mlir::failed(verify_test_AllEqualOneOp(single_fail_op)));
    EXPECT_THAT(err, HasSubstr("all dims must be 1"));
  }
  {
    std::string err;
    AllEqualOneOp multi_fail_op{MakeTensorValue({1, 1, 2}), &err};
    EXPECT_TRUE(mlir::failed(verify_test_AllEqualOneOp(multi_fail_op)));
    EXPECT_THAT(err, HasSubstr("all dims must be 1"));
  }
}

TEST_F(ForLoopCcTest, AnyReductionEmptySingleAndFailingSequences) {
  {
    std::string err;
    AnyEqualOneOp empty_op{MakeTensorValue({}), &err};
    EXPECT_TRUE(mlir::failed(verify_test_AnyEqualOneOp(empty_op)));
    EXPECT_THAT(err, HasSubstr("at least one dim must be 1"));
  }
  {
    std::string err;
    AnyEqualOneOp single_ok_op{MakeTensorValue({1}), &err};
    EXPECT_TRUE(mlir::succeeded(verify_test_AnyEqualOneOp(single_ok_op)));
  }
  {
    std::string err;
    AnyEqualOneOp multi_ok_op{MakeTensorValue({2, 3, 1}), &err};
    EXPECT_TRUE(mlir::succeeded(verify_test_AnyEqualOneOp(multi_ok_op)));
  }
  {
    std::string err;
    AnyEqualOneOp failing_op{MakeTensorValue({2, 3}), &err};
    EXPECT_TRUE(mlir::failed(verify_test_AnyEqualOneOp(failing_op)));
    EXPECT_THAT(err, HasSubstr("at least one dim must be 1"));
  }
}

TEST_F(ForLoopCcTest, ShortCircuitShapeOpAcceptsUnrankedEmptyAndPrefixThree) {
  {
    std::string err;
    ShortCircuitShapeOp unranked_op{MakeUnrankedTensorValue(), &err};
    EXPECT_TRUE(mlir::succeeded(verify_test_ShortCircuitShapeOp(unranked_op)));
    EXPECT_EQ(err, "");
  }
  {
    std::string err;
    ShortCircuitShapeOp empty_op{MakeTensorValue({}), &err};
    EXPECT_TRUE(mlir::succeeded(verify_test_ShortCircuitShapeOp(empty_op)));
    EXPECT_EQ(err, "");
  }
  {
    std::string err;
    ShortCircuitShapeOp prefix3_op{MakeTensorValue({3, 5}), &err};
    EXPECT_TRUE(mlir::succeeded(verify_test_ShortCircuitShapeOp(prefix3_op)));
    EXPECT_EQ(err, "");
  }
  {
    std::string err;
    ShortCircuitShapeOp fail_op{MakeTensorValue({4}), &err};
    EXPECT_TRUE(mlir::failed(verify_test_ShortCircuitShapeOp(fail_op)));
    EXPECT_THAT(err, HasSubstr("shape condition failed"));
  }
}

TEST_F(ForLoopCcTest, ShortCircuitAnyOpGuardsOutOfBoundsIndex) {
  {
    std::string err;
    ShortCircuitAnyOp ok_op{MakeTensorValue({1}), /*n=*/3, &err};
    EXPECT_TRUE(mlir::succeeded(verify_test_ShortCircuitAnyOp(ok_op)));
    EXPECT_EQ(err, "");
  }
  {
    std::string err;
    ShortCircuitAnyOp fail_op{MakeTensorValue({2, 3}), /*n=*/2, &err};
    EXPECT_TRUE(mlir::failed(verify_test_ShortCircuitAnyOp(fail_op)));
    EXPECT_THAT(err, HasSubstr("at least one dim must be 1"));
  }
}

TEST_F(ForLoopCcTest, FormatOpEmitsInterpolatedDiagnostic) {
  std::string err;
  FormatOp op{/*mode=*/2, /*rank=*/1, &err};
  EXPECT_TRUE(mlir::failed(verify_test_FormatOp(op)));
  EXPECT_EQ(err, "invalid slice mode (mode 2, input rank 1)");
}

TEST_F(ForLoopCcTest, ConstantIntOpSplatConstantPasses) {
  mlir::OpBuilder builder(&context_);
  builder.setInsertionPointToEnd(&block_);
  auto tensor_type = mlir::RankedTensorType::get({}, builder.getI32Type());
  auto attr =
      mlir::DenseIntElementsAttr::get(tensor_type, llvm::ArrayRef<int32_t>{42});
  auto const_op =
      builder.create<mlir::arith::ConstantOp>(builder.getUnknownLoc(), attr);
  std::string err;
  ConstantIntOp op{const_op.getResult(), &err};
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op)));
  EXPECT_EQ(err, "");
}

TEST_F(ForLoopCcTest, ConstantIntOpBlockArgFails) {
  std::string err;
  ConstantIntOp op{MakeTensorValue({1}), &err};
  EXPECT_TRUE(mlir::failed(verify_test_ConstantIntOp(op)));
  EXPECT_THAT(err, HasSubstr("value must be constant"));
}

TEST_F(ForLoopCcTest, ConstantIntOpNonSplatConstantFails) {
  mlir::OpBuilder builder(&context_);
  builder.setInsertionPointToEnd(&block_);
  auto tensor_type = mlir::RankedTensorType::get({2}, builder.getI32Type());
  auto attr = mlir::DenseIntElementsAttr::get(tensor_type,
                                              llvm::ArrayRef<int32_t>{1, 2});
  auto const_op =
      builder.create<mlir::arith::ConstantOp>(builder.getUnknownLoc(), attr);
  std::string err;
  ConstantIntOp op{const_op.getResult(), &err};
  EXPECT_TRUE(mlir::failed(verify_test_ConstantIntOp(op)));
  EXPECT_THAT(err, HasSubstr("value must be constant"));
}

}  // namespace
}  // namespace mlir::test
