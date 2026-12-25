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
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "clover/test/e2e_ops_stub.h"
#if defined(CLOVER_MUTABLE_VERIFIERS)
#include "clover/test/e2e_ops_verifiers_mutable.h"
#elif defined(CLOVER_NO_CC_VERIFIERS)
#include "clover/test/e2e_ops_verifiers_no_cc.h"
#else
#include "clover/test/e2e_ops_verifiers.h"
#endif
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::test {
namespace {

using ::testing::HasSubstr;

class E2eOpsCcTest : public ::testing::Test {
 protected:
  E2eOpsCcTest() : context_(mlir::MLIRContext::Threading::DISABLED) {
    context_.allowUnregisteredDialects();
    context_.loadDialect<mlir::arith::ArithDialect>();
    context_.loadDialect<mlir::test::TestDialect>();
  }

  ~E2eOpsCcTest() override {
    for (mlir::Operation* op : holders_) {
      op->destroy();
    }
  }

  // Returns a new block argument of type `type`.
  mlir::Value MakeValue(mlir::Type type) {
    return block_.addArgument(type, mlir::UnknownLoc::get(&context_));
  }

  // Returns an unranked f32 (or `element_type`) tensor type.
  mlir::UnrankedTensorType UnrankedType(mlir::Type element_type = nullptr) {
    return mlir::UnrankedTensorType::get(
        element_type ? element_type : mlir::Float32Type::get(&context_));
  }

  // Returns a ranked f32 (or `element_type`) tensor type of shape `shape`.
  mlir::RankedTensorType TensorType(llvm::ArrayRef<int64_t> shape,
                                    mlir::Type element_type = nullptr) {
    return mlir::RankedTensorType::get(
        shape, element_type ? element_type : mlir::Float32Type::get(&context_));
  }

  // Returns a 1-D `element_type` elements attribute holding `values`.
  mlir::DenseIntElementsAttr Elements(llvm::ArrayRef<int64_t> values,
                                      mlir::Type element_type) {
    auto type = mlir::RankedTensorType::get(
        {static_cast<int64_t>(values.size())}, element_type);
    llvm::SmallVector<llvm::APInt> ints;
    for (int64_t value : values) {
      ints.push_back(llvm::APInt(element_type.getIntOrFloatBitWidth(), value,
                                 /*isSigned=*/true));
    }
    return mlir::DenseIntElementsAttr::get(type, ints);
  }

  // Returns a 1-D i32 elements attribute holding `values`.
  mlir::DenseIntElementsAttr I32Elements(llvm::ArrayRef<int64_t> values) {
    return Elements(values, mlir::IntegerType::get(&context_, 32));
  }

  // Returns an N-D `element_type` elements attribute holding `values`.
  mlir::DenseIntElementsAttr ElementsND(llvm::ArrayRef<int64_t> shape,
                                        llvm::ArrayRef<int64_t> values,
                                        mlir::Type element_type) {
    auto type = mlir::RankedTensorType::get(shape, element_type);
    llvm::SmallVector<llvm::APInt> ints;
    for (int64_t value : values) {
      ints.push_back(
          llvm::APInt(element_type.getIntOrFloatBitWidth(), value,
                      /*isSigned=*/!element_type.isUnsignedInteger()));
    }
    return mlir::DenseIntElementsAttr::get(type, ints);
  }

  // Returns an N-D splat `element_type` elements attribute holding `value`.
  mlir::DenseIntElementsAttr SplatND(llvm::ArrayRef<int64_t> shape,
                                     int64_t value, mlir::Type element_type) {
    auto type = mlir::RankedTensorType::get(shape, element_type);
    return mlir::DenseIntElementsAttr::get(
        type, llvm::APInt(element_type.getIntOrFloatBitWidth(), value,
                          /*isSigned=*/!element_type.isUnsignedInteger()));
  }

  // Returns the result of a new `arith.constant` holding `value`, destroyed
  // with the fixture.
  mlir::Value MakeConstant(mlir::DenseIntElementsAttr value) {
    mlir::OpBuilder builder(&context_);
    auto op = mlir::arith::ConstantOp::create(
        builder, mlir::UnknownLoc::get(&context_), value);
    holders_.push_back(op.getOperation());
    return op.getResult();
  }

  // Returns an unregistered `test.holder` op with the given operands and
  // result types, destroyed with the fixture.
  mlir::Operation* MakeHolder(llvm::ArrayRef<mlir::Value> operands,
                              llvm::ArrayRef<mlir::Type> result_types) {
    mlir::OperationState state(mlir::UnknownLoc::get(&context_), "test.holder");
    state.addOperands(operands);
    state.addTypes(result_types);
    mlir::Operation* op = mlir::Operation::create(state);
    holders_.push_back(op);
    return op;
  }

  // Constructs a real `test.confined` operation holding the given attributes,
  // destroyed with the fixture.
  ConfinedOp MakeConfinedOp(int32_t non_neg, std::optional<int32_t> opt_non_neg,
                            int64_t pos) {
    mlir::OpBuilder builder(&context_);
    mlir::OperationState state(mlir::UnknownLoc::get(&context_),
                               "test.confined");
    state.addAttribute("non_neg", builder.getI32IntegerAttr(non_neg));
    if (opt_non_neg.has_value()) {
      state.addAttribute("opt_non_neg",
                         builder.getI32IntegerAttr(*opt_non_neg));
    }
    state.addAttribute("pos",
                       builder.getIntegerAttr(
                           builder.getIntegerType(64, /*isSigned=*/true), pos));
    mlir::Operation* op = mlir::Operation::create(state);
    holders_.push_back(op);
    return llvm::cast<ConfinedOp>(op);
  }

  std::pair<mlir::LogicalResult, std::string> RunCloverVerifier(ConfinedOp op) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      llvm::raw_string_ostream os(diag);
      os << d;
      return mlir::success();
    });
    mlir::LogicalResult result = verify_test_ConfinedOp(op);
    return {result, diag};
  }

  std::pair<mlir::LogicalResult, std::string> RunUpstreamVerifier(
      ConfinedOp op) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      llvm::raw_string_ostream os(diag);
      os << d;
      return mlir::success();
    });
    mlir::LogicalResult result = op.verifyInvariants();
    return {result, diag};
  }

  // Returns a real `test.typed_getters` op, destroyed with the fixture.
  TypedGettersOp MakeTypedGettersOp(
      int32_t axis, mlir::Value ranked, mlir::Value tensor,
      std::optional<mlir::Value> opt_ranked,
      llvm::ArrayRef<mlir::Value> variadic_tensors, mlir::Type output_type) {
    mlir::OpBuilder builder(&context_);
    llvm::SmallVector<mlir::Value> operands;
    operands.push_back(ranked);
    operands.push_back(tensor);
    int32_t num_opt_ranked = 0;
    if (opt_ranked.has_value()) {
      operands.push_back(*opt_ranked);
      num_opt_ranked = 1;
    }
    int32_t num_variadic = static_cast<int32_t>(variadic_tensors.size());
    operands.append(variadic_tensors.begin(), variadic_tensors.end());

    mlir::OperationState state(mlir::UnknownLoc::get(&context_),
                               "test.typed_getters");
    state.addOperands(operands);
    state.addTypes({output_type});
    state.addAttribute("axis", builder.getI32IntegerAttr(axis));
    state.addAttribute(
        "operandSegmentSizes",
        builder.getDenseI32ArrayAttr({1, 1, num_opt_ranked, num_variadic}));
    mlir::Operation* op = mlir::Operation::create(state);
    holders_.push_back(op);
    return llvm::cast<TypedGettersOp>(op);
  }

  // Returns a real `test.typed_getters` op with raw operands, results, and
  // optional operandSegmentSizes attribute, destroyed with the fixture.
  TypedGettersOp MakeRawTypedGettersOp(llvm::ArrayRef<mlir::Value> operands,
                                       llvm::ArrayRef<mlir::Type> result_types,
                                       std::optional<llvm::ArrayRef<int32_t>>
                                           operand_segment_sizes = std::nullopt,
                                       int32_t axis = 0) {
    mlir::OpBuilder builder(&context_);
    mlir::OperationState state(mlir::UnknownLoc::get(&context_),
                               "test.typed_getters");
    state.addOperands(operands);
    state.addTypes(result_types);
    state.addAttribute("axis", builder.getI32IntegerAttr(axis));
    if (operand_segment_sizes.has_value()) {
      state.addAttribute("operandSegmentSizes",
                         builder.getDenseI32ArrayAttr(*operand_segment_sizes));
    }
    mlir::Operation* op = mlir::Operation::create(state);
    holders_.push_back(op);
    return llvm::cast<TypedGettersOp>(op);
  }

  BinaryOneResultOp MakeRawBinaryOneResultOp(
      llvm::ArrayRef<mlir::Value> operands,
      llvm::ArrayRef<mlir::Type> result_types) {
    mlir::OperationState state(mlir::UnknownLoc::get(&context_),
                               "test.binary_one_result");
    state.addOperands(operands);
    state.addTypes(result_types);
    mlir::Operation* op = mlir::Operation::create(state);
    holders_.push_back(op);
    return llvm::cast<BinaryOneResultOp>(op);
  }

  NullaryOp MakeRawNullaryOp(llvm::ArrayRef<mlir::Value> operands,
                             llvm::ArrayRef<mlir::Type> result_types) {
    mlir::OperationState state(mlir::UnknownLoc::get(&context_),
                               "test.nullary");
    state.addOperands(operands);
    state.addTypes(result_types);
    mlir::Operation* op = mlir::Operation::create(state);
    holders_.push_back(op);
    return llvm::cast<NullaryOp>(op);
  }

  SegmentedOp MakeRawSegmentedOp(
      llvm::ArrayRef<mlir::Value> operands,
      llvm::ArrayRef<mlir::Type> result_types,
      std::optional<llvm::ArrayRef<int32_t>> operand_segment_sizes =
          std::nullopt,
      std::optional<llvm::ArrayRef<int32_t>> result_segment_sizes =
          std::nullopt) {
    mlir::OpBuilder builder(&context_);
    mlir::OperationState state(mlir::UnknownLoc::get(&context_),
                               "test.segmented");
    state.addOperands(operands);
    state.addTypes(result_types);
    if (operand_segment_sizes.has_value()) {
      state.addAttribute("operandSegmentSizes",
                         builder.getDenseI32ArrayAttr(*operand_segment_sizes));
    }
    if (result_segment_sizes.has_value()) {
      state.addAttribute("resultSegmentSizes",
                         builder.getDenseI32ArrayAttr(*result_segment_sizes));
    }
    mlir::Operation* op = mlir::Operation::create(state);
    holders_.push_back(op);
    return llvm::cast<SegmentedOp>(op);
  }

  UnaryTwoResultsOp MakeRawUnaryTwoResultsOp(
      llvm::ArrayRef<mlir::Value> operands,
      llvm::ArrayRef<mlir::Type> result_types) {
    mlir::OperationState state(mlir::UnknownLoc::get(&context_),
                               "test.unary_two_results");
    state.addOperands(operands);
    state.addTypes(result_types);
    mlir::Operation* op = mlir::Operation::create(state);
    holders_.push_back(op);
    return llvm::cast<UnaryTwoResultsOp>(op);
  }

  VariadicResultOp MakeRawVariadicResultOp(
      llvm::ArrayRef<mlir::Value> operands,
      llvm::ArrayRef<mlir::Type> result_types) {
    mlir::OperationState state(mlir::UnknownLoc::get(&context_),
                               "test.variadic_result");
    state.addOperands(operands);
    state.addTypes(result_types);
    mlir::Operation* op = mlir::Operation::create(state);
    holders_.push_back(op);
    return llvm::cast<VariadicResultOp>(op);
  }

  // Runs upstream TableGen-generated `verifyInvariants()` and returns captured
  // diagnostic string.
  template <typename OpT>
  std::string UpstreamVerify(OpT op) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      diag += d.str();
      return mlir::success();
    });
    (void)op->getName().verifyInvariants(op.getOperation());
    return diag;
  }

  // Runs Clover-emitted `verify_test_<Op>()` and returns captured
  // diagnostic string.
  std::string CloverVerify(TypedGettersOp op) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      diag += d.str();
      return mlir::success();
    });
    (void)verify_test_TypedGettersOp(op);
    return diag;
  }

  std::string CloverVerify(BinaryOneResultOp op) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      diag += d.str();
      return mlir::success();
    });
    (void)verify_test_BinaryOneResultOp(op);
    return diag;
  }

  std::string CloverVerify(NullaryOp op) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      diag += d.str();
      return mlir::success();
    });
    (void)verify_test_NullaryOp(op);
    return diag;
  }

  std::string CloverVerify(SegmentedOp op) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      diag += d.str();
      return mlir::success();
    });
    (void)verify_test_SegmentedOp(op);
    return diag;
  }

  std::string CloverVerify(UnaryTwoResultsOp op) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      diag += d.str();
      return mlir::success();
    });
    (void)verify_test_UnaryTwoResultsOp(op);
    return diag;
  }

  std::string CloverVerify(VariadicResultOp op) {
    std::string diag;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      diag += d.str();
      return mlir::success();
    });
    (void)verify_test_VariadicResultOp(op);
    return diag;
  }

  mlir::MLIRContext context_;
  mlir::Block block_;
  std::vector<mlir::Operation*> holders_;
};

TEST_F(E2eOpsCcTest, ConfinedOpAcceptsValidAttributes) {
  {
    ConfinedOp op = MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/std::nullopt,
                                   /*pos=*/1);
    auto [clover_res, clover_diag] = RunCloverVerifier(op);
    auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
    EXPECT_TRUE(mlir::succeeded(clover_res)) << clover_diag;
    EXPECT_TRUE(mlir::succeeded(upstream_res)) << upstream_diag;
    EXPECT_EQ(clover_diag, "");
    EXPECT_EQ(upstream_diag, "");
  }
  {
    ConfinedOp op = MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/0, /*pos=*/1);
    auto [clover_res, clover_diag] = RunCloverVerifier(op);
    auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
    EXPECT_TRUE(mlir::succeeded(clover_res)) << clover_diag;
    EXPECT_TRUE(mlir::succeeded(upstream_res)) << upstream_diag;
    EXPECT_EQ(clover_diag, "");
    EXPECT_EQ(upstream_diag, "");
  }
  {
    // `DefaultValuedAttr<I32Attr, "0">:$def_val` is non-required in upstream
    // `OpOrAdaptorHelper::computeAttrMetadata` (`hasDefaultValue()`), so both
    // upstream and Clover accept an op when `def_val` is absent.
    ConfinedOp op =
        MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/std::nullopt, /*pos=*/1);
    op->removeAttr("def_val");
    auto [clover_res, clover_diag] = RunCloverVerifier(op);
    auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
    EXPECT_TRUE(mlir::succeeded(clover_res)) << clover_diag;
    EXPECT_TRUE(mlir::succeeded(upstream_res)) << upstream_diag;
    EXPECT_EQ(clover_diag, upstream_diag);
    EXPECT_EQ(clover_diag, "");
  }
}

TEST_F(E2eOpsCcTest, ConfinedOpRejectsMissingAndWrongTypeAttributes) {
  mlir::OpBuilder builder(&context_);
  {
    ConfinedOp op =
        MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/std::nullopt, /*pos=*/1);
    op->removeAttr("non_neg");
    auto [clover_res, clover_diag] = RunCloverVerifier(op);
    auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
    EXPECT_TRUE(mlir::failed(clover_res));
    EXPECT_TRUE(mlir::failed(upstream_res));
    EXPECT_EQ(clover_diag, upstream_diag);
    EXPECT_THAT(clover_diag, HasSubstr("requires attribute 'non_neg'"));
  }
  {
    // When present, `DefaultValuedAttr` still undergoes storage/type constraint
    // verification.
    ConfinedOp op =
        MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/std::nullopt, /*pos=*/1);
    op->setAttr("def_val", builder.getI64IntegerAttr(0));
    auto [clover_res, clover_diag] = RunCloverVerifier(op);
    auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
    EXPECT_TRUE(mlir::failed(clover_res));
    EXPECT_TRUE(mlir::failed(upstream_res));
    EXPECT_EQ(clover_diag, upstream_diag);
    EXPECT_THAT(
        clover_diag,
        HasSubstr("attribute 'def_val' failed to satisfy constraint: 32-bit"
                  " signless integer attribute"));
  }
  {
    ConfinedOp op =
        MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/std::nullopt, /*pos=*/1);
    op->setAttr("non_neg", builder.getI64IntegerAttr(0));
    auto [clover_res, clover_diag] = RunCloverVerifier(op);
    auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
    EXPECT_TRUE(mlir::failed(clover_res));
    EXPECT_TRUE(mlir::failed(upstream_res));
    EXPECT_EQ(clover_diag, upstream_diag);
    EXPECT_THAT(
        clover_diag,
        HasSubstr("attribute 'non_neg' failed to satisfy constraint: 32-bit"
                  " signless integer attribute whose value is non-negative"));
  }
  {
    ConfinedOp op = MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/0, /*pos=*/1);
    op->setAttr("opt_non_neg", builder.getI64IntegerAttr(0));
    auto [clover_res, clover_diag] = RunCloverVerifier(op);
    auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
    EXPECT_TRUE(mlir::failed(clover_res));
    EXPECT_TRUE(mlir::failed(upstream_res));
    EXPECT_EQ(clover_diag, upstream_diag);
    EXPECT_THAT(
        clover_diag,
        HasSubstr("attribute 'opt_non_neg' failed to satisfy constraint: 32-bit"
                  " signless integer attribute whose value is non-negative"));
  }
  {
    ConfinedOp op =
        MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/std::nullopt, /*pos=*/1);
    op->setAttr("pos", builder.getI64IntegerAttr(1));
    auto [clover_res, clover_diag] = RunCloverVerifier(op);
    auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
    EXPECT_TRUE(mlir::failed(clover_res));
    EXPECT_TRUE(mlir::failed(upstream_res));
    EXPECT_EQ(clover_diag, upstream_diag);
    EXPECT_THAT(clover_diag,
                HasSubstr("attribute 'pos' failed to satisfy constraint: 64-bit"
                          " signed integer attribute whose value is positive"));
  }
  {
    // All required-attribute presence checks run before any per-attribute
    // storage/type constraint check: when an earlier attribute (`non_neg`) has
    // a wrong integer type and a later attribute (`pos`) is missing, both
    // upstream and Clover report the missing `pos` attribute first.
    ConfinedOp op =
        MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/std::nullopt, /*pos=*/1);
    op->setAttr("non_neg", builder.getI64IntegerAttr(0));
    op->removeAttr("pos");
    auto [clover_res, clover_diag] = RunCloverVerifier(op);
    auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
    EXPECT_TRUE(mlir::failed(clover_res));
    EXPECT_TRUE(mlir::failed(upstream_res));
    EXPECT_EQ(clover_diag, upstream_diag);
    EXPECT_THAT(clover_diag, HasSubstr("requires attribute 'pos'"));
  }
}

TEST_F(E2eOpsCcTest, ConfinedOpRejectsNegativeNonNeg) {
  ConfinedOp op =
      MakeConfinedOp(/*non_neg=*/-1, /*opt_non_neg=*/std::nullopt, /*pos=*/1);
  auto [clover_res, clover_diag] = RunCloverVerifier(op);
  auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
  EXPECT_TRUE(mlir::failed(clover_res));
  EXPECT_TRUE(mlir::failed(upstream_res));
  EXPECT_EQ(clover_diag, upstream_diag);
  EXPECT_THAT(
      clover_diag,
      HasSubstr("attribute 'non_neg' failed to satisfy constraint: 32-bit"
                " signless integer attribute whose value is non-negative"));
}

TEST_F(E2eOpsCcTest, ConfinedOpRejectsNegativeOptionalNonNeg) {
  ConfinedOp op = MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/-1, /*pos=*/1);
  auto [clover_res, clover_diag] = RunCloverVerifier(op);
  auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
  EXPECT_TRUE(mlir::failed(clover_res));
  EXPECT_TRUE(mlir::failed(upstream_res));
  EXPECT_EQ(clover_diag, upstream_diag);
  EXPECT_THAT(
      clover_diag,
      HasSubstr("attribute 'opt_non_neg' failed to satisfy constraint: 32-bit"
                " signless integer attribute whose value is non-negative"));
}

TEST_F(E2eOpsCcTest, ConfinedOpRejectsNonPositivePos) {
  ConfinedOp op =
      MakeConfinedOp(/*non_neg=*/0, /*opt_non_neg=*/std::nullopt, /*pos=*/0);
  auto [clover_res, clover_diag] = RunCloverVerifier(op);
  auto [upstream_res, upstream_diag] = RunUpstreamVerifier(op);
  EXPECT_TRUE(mlir::failed(clover_res));
  EXPECT_TRUE(mlir::failed(upstream_res));
  EXPECT_EQ(clover_diag, upstream_diag);
  EXPECT_THAT(clover_diag,
              HasSubstr("attribute 'pos' failed to satisfy constraint: 64-bit"
                        " signed integer attribute whose value is positive"));
}

TEST_F(E2eOpsCcTest, ConfinedOpAcceptsNonNegAtMax) {
  ConfinedOp op =
      MakeConfinedOp(/*non_neg=*/100, /*opt_non_neg=*/std::nullopt, /*pos=*/1);
  auto [clover_res, clover_diag] = RunCloverVerifier(op);
  EXPECT_TRUE(mlir::succeeded(clover_res)) << clover_diag;
}

TEST_F(E2eOpsCcTest, ConfinedOpRejectsNonNegExceedingMax) {
  ConfinedOp op =
      MakeConfinedOp(/*non_neg=*/101, /*opt_non_neg=*/std::nullopt, /*pos=*/1);
  auto [clover_res, clover_diag] = RunCloverVerifier(op);
  EXPECT_TRUE(mlir::failed(clover_res));
  EXPECT_THAT(clover_diag, HasSubstr("non_neg exceeds 100"));
}

TEST_F(E2eOpsCcTest, ConstantOpAcceptsNonConstantStrides) {
  std::string err;
  ConstantOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({4}));
  op.strides =
      MakeValue(TensorType({2}, mlir::IntegerType::get(&context_, 32)));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, ConstantOpAcceptsNonZeroConstantStrides) {
  std::string err;
  ConstantOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({4}));
  op.strides =
      MakeConstant(Elements({1, -2}, mlir::IntegerType::get(&context_, 64)));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, ConstantOpRejectsZeroConstantStride) {
  std::string err;
  ConstantOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({4}));
  op.strides = MakeConstant(I32Elements({1, 0}));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "strides must be non-zero");
}

TEST_F(E2eOpsCcTest, ConstantOpRejectsInt32MinConstantStride) {
  std::string err;
  ConstantOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({4}));
  op.strides = MakeConstant(I32Elements({1, -2147483648}));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "strides must not be INT32_MIN");
}

TEST_F(E2eOpsCcTest, ConstantOpReadsEveryConstantStride) {
  std::string err;
  ConstantOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({4}));
  op.strides = MakeConstant(I32Elements({1, 2, 3}));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "expected 2 strides, got 3");
}

TEST_F(E2eOpsCcTest, ConstantOpChecksClassConstantInputTypes) {
  std::string err;
  ConstantOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({4}, mlir::IntegerType::get(&context_, 32)));
  op.strides =
      MakeValue(TensorType({2}, mlir::IntegerType::get(&context_, 32)));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");

  op.input = MakeValue(TensorType({4}, mlir::Float16Type::get(&context_)));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "unsupported input element type");
}

TEST_F(E2eOpsCcTest, ConstantOpReads2DAnd3DConstantStrides) {
  std::string err;
  ConstantOp op;
  op.error_out = &err;
  // 2-D {1, 2} constant containing zeros is no longer ignored, so the
  // `strides must be non-zero` check fires.
  auto type_2d = mlir::RankedTensorType::get(
      {1, 2}, mlir::IntegerType::get(&context_, 32));
  op.input = MakeValue(TensorType({4}));
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      type_2d, llvm::ArrayRef<int32_t>({0, 0})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "strides must be non-zero");

  // 3-D constant {2, 1, 3} matching a 6-D input shape.
  err.clear();
  auto type_3d = mlir::RankedTensorType::get(
      {2, 1, 3}, mlir::IntegerType::get(&context_, 32));
  op.input = MakeValue(TensorType({10, 20, 30, 40, 50, 60}));
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      type_3d, llvm::ArrayRef<int32_t>({10, 20, 30, 40, 50, 60})));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");

  // Mismatch in stride value reports the expected error.
  err.clear();
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      type_3d, llvm::ArrayRef<int32_t>({10, 20, 40, 30, 50, 60})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "stride 2 mismatch: got 40, expected 30");
}

TEST_F(E2eOpsCcTest, ConstantOpHandlesWideAndOversizedConstants) {
  std::string err;
  ConstantOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({4}));

  // i128 elements exceeding 64 significant bits bail out cleanly to nullopt.
  // Use 0 as the second element so any failure to bail out fails on
  // "strides must be non-zero".
  auto i128_type = mlir::RankedTensorType::get(
      {2}, mlir::IntegerType::get(&context_, 128));
  llvm::APInt zero_i128(128, 0);
  llvm::APInt one_i128(128, 1);
  llvm::APInt i64_max_i128 = (llvm::APInt(128, 1) << 63) - 1;
  llvm::APInt over_i64_max_i128 = llvm::APInt(128, 1) << 63;
  llvm::APInt i64_min_i128 = -(llvm::APInt(128, 1) << 63);
  llvm::APInt under_i64_min_i128 = -(llvm::APInt(128, 1) << 63) - 1;
  llvm::APInt big_i128 = llvm::APInt(128, 1) << 64;

  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type, llvm::ArrayRef<llvm::APInt>({big_i128, zero_i128})));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");

  // Exact i128 boundary: 2^63 (65 significant bits) bails out; 2^63 - 1 (64)
  // extracts.
  err.clear();
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type, llvm::ArrayRef<llvm::APInt>({over_i64_max_i128, zero_i128})));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");

  err.clear();
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type, llvm::ArrayRef<llvm::APInt>({i64_max_i128, zero_i128})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "strides must be non-zero");

  // Exact i128 boundary: -2^63 - 1 (65 significant bits) bails out; -2^63 (64)
  // extracts.
  err.clear();
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type, llvm::ArrayRef<llvm::APInt>({under_i64_min_i128, zero_i128})));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");

  err.clear();
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type, llvm::ArrayRef<llvm::APInt>({i64_min_i128, zero_i128})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "strides must be non-zero");

  // In-range i128 elements still extract and run stride checks.
  err.clear();
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type, llvm::ArrayRef<llvm::APInt>({one_i128, zero_i128})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "strides must be non-zero");

  // ui64 >= 2^63 cannot fit in int64_t without signed wrap, so bails out;
  // 2^63 - 1 (63 active bits) extracts and fails on the trailing 0 element.
  err.clear();
  auto ui64_type = mlir::RankedTensorType::get(
      {2},
      mlir::IntegerType::get(&context_, 64, mlir::IntegerType::Unsigned));
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      ui64_type, llvm::ArrayRef<uint64_t>({uint64_t{1} << 63, uint64_t{0}})));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");

  err.clear();
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      ui64_type,
      llvm::ArrayRef<uint64_t>({(uint64_t{1} << 63) - 1, uint64_t{0}})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "strides must be non-zero");

  // Exact cap boundary: 4096 extracts (fails on zero stride), 4097 bails out.
  err.clear();
  auto i32_type = mlir::IntegerType::get(&context_, 32);
  op.strides = MakeConstant(SplatND({4096}, 0, i32_type));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "strides must be non-zero");

  err.clear();
  op.strides = MakeConstant(SplatND({4097}, 0, i32_type));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");

  // 0-bit integer types (`i0`, `si0`, `ui0`) bail out without aborting.
  for (auto signedness :
       {mlir::IntegerType::Signless, mlir::IntegerType::Signed,
        mlir::IntegerType::Unsigned}) {
    err.clear();
    auto i0_type = mlir::RankedTensorType::get(
        {1}, mlir::IntegerType::get(&context_, 0, signedness));
    op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
        i0_type,
        llvm::ArrayRef<llvm::APInt>({llvm::APInt(0U, uint64_t{0})})));
    EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
    EXPECT_EQ(err, "");
  }

  // `index` element type extracts cleanly without asserting on bitwidth lookup.
  err.clear();
  auto index_type =
      mlir::RankedTensorType::get({2}, mlir::IndexType::get(&context_));
  op.strides = MakeConstant(mlir::DenseIntElementsAttr::get(
      index_type,
      llvm::ArrayRef<llvm::APInt>({llvm::APInt(64, 1), llvm::APInt(64, 0)})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(op)));
  EXPECT_EQ(err, "strides must be non-zero");

#ifdef NDEBUG
  // Multi-dim splat whose shape product overflows signed int64_t: in debug
  // builds DenseTypedElementsAttr::getRaw hits `assert(isValidRawBuffer)`,
  // while in -c opt builds `tryGetNumElements()` must bail out cleanly without
  // crashing or mis-extracting `{0, 0}`.
  err.clear();
  op.strides =
      MakeConstant(SplatND({3037000500LL, 3037000500LL}, 0, i32_type));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");

  err.clear();
  op.strides =
      MakeConstant(SplatND({2, 3, 3074457345618258603LL}, 0, i32_type));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantOp(op))) << err;
  EXPECT_EQ(err, "");
#endif
}

TEST_F(E2eOpsCcTest, ConstantIntOpHandlesUnsignedWideAndEdgeConstants) {
  std::string err;
  ConstantIntOp op;
  op.error_out = &err;

  // Dynamic / non-constant operand and non-splat tensor return nullopt.
  op.value = MakeValue(TensorType({2}));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
  EXPECT_EQ(err, "");

  err.clear();
  op.value = MakeConstant(I32Elements({10, 20}));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
  EXPECT_EQ(err, "");

  // Valid in-range splat passes.
  err.clear();
  auto i32_type = mlir::IntegerType::get(&context_, 32);
  op.value = MakeConstant(SplatND({2, 2}, 42, i32_type));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
  EXPECT_EQ(err, "");

  // ui8 splat 200 zero-extends to 200 (not sign-extended -56).
  err.clear();
  auto ui8_type = mlir::RankedTensorType::get(
      {1}, mlir::IntegerType::get(&context_, 8, mlir::IntegerType::Unsigned));
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      ui8_type, llvm::ArrayRef<uint8_t>({200})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantIntOp(op)));
  EXPECT_EQ(err, "constant value must be < 100, got 200");

  // ui64 splat 2^63 - 1 extracts via getZExtValue(); 2^63 bails out.
  err.clear();
  auto ui64_type = mlir::RankedTensorType::get(
      {1}, mlir::IntegerType::get(&context_, 64, mlir::IntegerType::Unsigned));
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      ui64_type, llvm::ArrayRef<uint64_t>({(uint64_t{1} << 63) - 1})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantIntOp(op)));
  EXPECT_EQ(err, "constant value must be < 100, got 9223372036854775807");

  err.clear();
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      ui64_type, llvm::ArrayRef<uint64_t>({uint64_t{1} << 63})));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
  EXPECT_EQ(err, "");

  // Exact i128 signed boundaries.
  auto i128_type = mlir::RankedTensorType::get(
      {1}, mlir::IntegerType::get(&context_, 128));
  err.clear();
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type,
      llvm::ArrayRef<llvm::APInt>({(llvm::APInt(128, 1) << 63) - 1})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantIntOp(op)));
  EXPECT_EQ(err, "constant value must be < 100, got 9223372036854775807");

  err.clear();
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type, llvm::ArrayRef<llvm::APInt>({llvm::APInt(128, 1) << 63})));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
  EXPECT_EQ(err, "");

  err.clear();
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type, llvm::ArrayRef<llvm::APInt>({-(llvm::APInt(128, 1) << 63)})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantIntOp(op)));
  EXPECT_EQ(err,
            "constant value must be positive, got -9223372036854775808");

  err.clear();
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      i128_type,
      llvm::ArrayRef<llvm::APInt>({-(llvm::APInt(128, 1) << 63) - 1})));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
  EXPECT_EQ(err, "");

  // 0-bit `i0` / `si0` / `ui0` bail out without aborting.
  for (auto signedness :
       {mlir::IntegerType::Signless, mlir::IntegerType::Signed,
        mlir::IntegerType::Unsigned}) {
    err.clear();
    auto i0_type = mlir::RankedTensorType::get(
        {1}, mlir::IntegerType::get(&context_, 0, signedness));
    op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
        i0_type,
        llvm::ArrayRef<llvm::APInt>({llvm::APInt(0U, uint64_t{0})})));
    EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
    EXPECT_EQ(err, "");
  }

  // `ui128` boundary: 2^63 - 1 extracts, 2^63 bails out.
  auto ui128_type = mlir::RankedTensorType::get(
      {1}, mlir::IntegerType::get(&context_, 128, mlir::IntegerType::Unsigned));
  err.clear();
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      ui128_type,
      llvm::ArrayRef<llvm::APInt>({(llvm::APInt(128, 1) << 63) - 1})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantIntOp(op)));
  EXPECT_EQ(err, "constant value must be < 100, got 9223372036854775807");

  err.clear();
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      ui128_type, llvm::ArrayRef<llvm::APInt>({llvm::APInt(128, 1) << 63})));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
  EXPECT_EQ(err, "");

  // `index` splat extracts cleanly without asserting on bitwidth lookup.
  err.clear();
  auto index_type =
      mlir::RankedTensorType::get({1}, mlir::IndexType::get(&context_));
  op.value = MakeConstant(mlir::DenseIntElementsAttr::get(
      index_type, llvm::ArrayRef<llvm::APInt>({llvm::APInt(64, 0)})));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantIntOp(op)));
  EXPECT_EQ(err, "constant value must be non-zero");

  // 0-element splat tensors (1-D and multi-dim) bail out cleanly rather than
  // extracting the splat value.
  for (int64_t splat_val : {0, 200}) {
    for (const std::vector<int64_t>& shape :
         {std::vector<int64_t>{0}, std::vector<int64_t>{2, 0}}) {
      err.clear();
      op.value = MakeConstant(SplatND(shape, splat_val, i32_type));
      EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
      EXPECT_EQ(err, "");
    }
  }

#ifdef NDEBUG
  // Multi-dim splat whose shape product overflows signed int64_t: in -c opt
  // builds `tryGetNumElements()` must bail out cleanly without hitting
  // `getNumElements()` overflow or extracting `0`.
  err.clear();
  op.value = MakeConstant(SplatND({3037000500LL, 3037000500LL}, 0, i32_type));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
  EXPECT_EQ(err, "");

  err.clear();
  op.value =
      MakeConstant(SplatND({2, 3, 3074457345618258603LL}, 0, i32_type));
  EXPECT_TRUE(mlir::succeeded(verify_test_ConstantIntOp(op))) << err;
  EXPECT_EQ(err, "");
#endif
}

TEST_F(E2eOpsCcTest, ArrayAttrsOpReadsIntArrayAndDenseArrayAttrs) {
  std::string err;
  ArrayAttrsOp op;
  op.error_out = &err;
  mlir::Builder builder(&context_);
  op.perm = builder.getI64ArrayAttr({1, 0});
  op.opt_perm = builder.getI32ArrayAttr({0, 1});
  op.strides = {1, 2};
  op.opt_dilation = llvm::SmallVector<int32_t>{1, 1};
  op.flags = {true, false};
  op.scales = {1.5f, 2.5f};
  EXPECT_TRUE(mlir::succeeded(verify_test_ArrayAttrsOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, ArrayAttrsOpRejectsInvalidValuesAndNonIntegerElements) {
  mlir::Builder builder(&context_);
  auto make_valid = [&](std::string* err) {
    ArrayAttrsOp op;
    op.error_out = err;
    op.perm = builder.getI64ArrayAttr({1, 0});
    op.strides = {1, 2};
    op.flags = {true, false};
    op.scales = {1.0f, 2.0f};
    return op;
  };

  {
    std::string err;
    ArrayAttrsOp op = make_valid(&err);
    op.perm = builder.getI64ArrayAttr({-1, 0});
    EXPECT_TRUE(mlir::failed(verify_test_ArrayAttrsOp(op)));
    EXPECT_EQ(err, "perm must be non-negative, got -1");
  }
  {
    std::string err;
    ArrayAttrsOp op = make_valid(&err);
    op.perm = builder.getArrayAttr({builder.getF32FloatAttr(1.0f),
                                    builder.getI64IntegerAttr(0)});
    EXPECT_TRUE(mlir::failed(verify_test_ArrayAttrsOp(op)));
    EXPECT_EQ(err, "perm must hold integers.");
  }
  {
    std::string err;
    ArrayAttrsOp op = make_valid(&err);
    // Null ArrayAttr inside std::optional is treated as absent (matching ODS).
    op.opt_perm = mlir::ArrayAttr();
    EXPECT_TRUE(mlir::succeeded(verify_test_ArrayAttrsOp(op))) << err;
    op.opt_perm = builder.getI32ArrayAttr({0});
    EXPECT_TRUE(mlir::failed(verify_test_ArrayAttrsOp(op)));
    EXPECT_EQ(err, "opt_perm length mismatch");
    op.opt_perm = builder.getArrayAttr(
        {builder.getStringAttr("x"), builder.getI32IntegerAttr(1)});
    EXPECT_TRUE(mlir::failed(verify_test_ArrayAttrsOp(op)));
    EXPECT_EQ(err, "opt_perm must hold integers.");
  }
  {
    std::string err;
    ArrayAttrsOp op = make_valid(&err);
    op.strides = {0, 1};
    EXPECT_TRUE(mlir::failed(verify_test_ArrayAttrsOp(op)));
    EXPECT_EQ(err, "strides[0] must be positive");
  }
  {
    std::string err;
    ArrayAttrsOp op = make_valid(&err);
    op.opt_dilation = llvm::SmallVector<int32_t>{1};
    EXPECT_TRUE(mlir::failed(verify_test_ArrayAttrsOp(op)));
    EXPECT_EQ(err, "opt_dilation length mismatch");
  }
  {
    std::string err;
    ArrayAttrsOp op = make_valid(&err);
    op.flags = {true};
    EXPECT_TRUE(mlir::failed(verify_test_ArrayAttrsOp(op)));
    EXPECT_EQ(err, "flags length mismatch");
  }
  {
    std::string err;
    ArrayAttrsOp op = make_valid(&err);
    op.scales = {1.0f};
    EXPECT_TRUE(mlir::failed(verify_test_ArrayAttrsOp(op)));
    EXPECT_EQ(err, "scales length mismatch");
  }
}

TEST_F(E2eOpsCcTest, ElementsOpReadsIntegerElementsOfAnyWidth) {
  std::string err;
  ElementsOp op;
  op.error_out = &err;
  // Untyped `ElementsAttr`s holding i32 (and i8) values read as `list[i64]`.
  op.sizes = I32Elements({3, 10});
  op.typed = I32Elements({7});
  op.opt_sizes = Elements({1, 2}, mlir::IntegerType::get(&context_, 8));
  EXPECT_TRUE(mlir::succeeded(verify_test_ElementsOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, ElementsOpSignExtendsNegativeValues) {
  std::string err;
  ElementsOp op;
  op.error_out = &err;
  op.sizes = I32Elements({-1, 2});
  op.typed = I32Elements({3});
  EXPECT_TRUE(mlir::failed(verify_test_ElementsOp(op)));
  EXPECT_EQ(err, "sizes must be non-negative, got -1");
}

TEST_F(E2eOpsCcTest, ElementsOpRejectsNonIntegerElements) {
  std::string err;
  ElementsOp op;
  op.error_out = &err;
  op.sizes = mlir::DenseElementsAttr::get(TensorType({2}),
                                          llvm::ArrayRef<float>({1.0f, 2.0f}));
  op.typed = I32Elements({1});
  EXPECT_TRUE(mlir::failed(verify_test_ElementsOp(op)));
  EXPECT_EQ(err, "sizes must hold integers.");
}

TEST_F(E2eOpsCcTest, ElementsOpChecksOptionalElements) {
  std::string err;
  ElementsOp op;
  op.error_out = &err;
  op.sizes = I32Elements({3, 10});
  op.typed = I32Elements({7});
  op.opt_sizes = I32Elements({1});
  EXPECT_TRUE(mlir::failed(verify_test_ElementsOp(op)));
  EXPECT_EQ(err, "opt_sizes length mismatch");

  op.opt_sizes = mlir::DenseElementsAttr::get(
      TensorType({2}), llvm::ArrayRef<float>({1.0f, 2.0f}));
  EXPECT_TRUE(mlir::failed(verify_test_ElementsOp(op)));
  EXPECT_EQ(err, "opt_sizes must hold integers.");
}

TEST_F(E2eOpsCcTest, MessagesOpFormatsMessagesLikePython) {
  const std::string expected[] = {
      "",
      "literal {braces} }{",
      "comptime {escaped} {x} 007 's' True",
      "runtime {escaped} 3 True 3 }",
      "nested 4",
  };
  for (uint32_t mode = 0; mode < std::size(expected); ++mode) {
    std::string err;
    MessagesOp op;
    op.error_out = &err;
    op.flag = true;
    op.mode = mode;
    EXPECT_EQ(mlir::succeeded(verify_test_MessagesOp(op)), mode == 0);
    EXPECT_EQ(err, expected[mode]) << "mode " << mode;
  }
}

TEST_F(E2eOpsCcTest, OptionalOpAcceptsAbsentOptionalValues) {
  std::string err;
  OptionalOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({2}));
  op.output = MakeValue(TensorType({2}));
  EXPECT_TRUE(mlir::succeeded(verify_test_OptionalOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, OptionalOpAcceptsMatchingPresentOptionalValues) {
  std::string err;
  OptionalOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({2}));
  op.mask = MakeValue(TensorType({3}));
  op.output = MakeValue(TensorType({2}));
  op.aux = MakeValue(TensorType({1}));
  EXPECT_TRUE(mlir::succeeded(verify_test_OptionalOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, OptionalOpRejectsNonTensorOptionalOperand) {
  std::string err;
  OptionalOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({2}));
  op.mask = MakeValue(mlir::Float32Type::get(&context_));
  op.output = MakeValue(TensorType({2}));
  EXPECT_TRUE(mlir::failed(verify_test_OptionalOp(op)));
  EXPECT_EQ(err, "mask must be a tensor");
}

TEST_F(E2eOpsCcTest, OptionalOpRejectsMismatchedOptionalOperand) {
  std::string err;
  OptionalOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({2}));
  op.mask = MakeValue(TensorType({2}, mlir::IntegerType::get(&context_, 1)));
  op.output = MakeValue(TensorType({2}));
  EXPECT_TRUE(mlir::failed(verify_test_OptionalOp(op)));
  EXPECT_EQ(err, "mask element type must match input");
}

TEST_F(E2eOpsCcTest, OptionalOpRejectsMismatchedOptionalResult) {
  std::string err;
  OptionalOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({2}));
  op.output = MakeValue(TensorType({2}));
  op.aux = MakeValue(TensorType({2}, mlir::IntegerType::get(&context_, 8)));
  EXPECT_TRUE(mlir::failed(verify_test_OptionalOp(op)));
  EXPECT_EQ(err, "aux element type must match output");
}

TEST_F(E2eOpsCcTest, PadOpAcceptsNonConstantPaddings) {
  std::string err;
  PadOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({2, 3}));
  op.paddings =
      MakeValue(TensorType({2, 2}, mlir::IntegerType::get(&context_, 32)));
  op.output = MakeValue(TensorType({4, 7}));
  EXPECT_TRUE(mlir::succeeded(verify_test_PadOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, PadOpVerifies2DConstantPaddingsRowMajor) {
  std::string err;
  PadOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({2, 3}));
  // paddings: {{1, 2}, {3, 4}}
  // dim 0: 2 + 1 + 2 = 5
  // dim 1: 3 + 3 + 4 = 10
  op.paddings = MakeConstant(
      ElementsND({2, 2}, {1, 2, 3, 4}, mlir::IntegerType::get(&context_, 32)));
  op.output = MakeValue(TensorType({5, 10}));
  EXPECT_TRUE(mlir::succeeded(verify_test_PadOp(op))) << err;
  EXPECT_EQ(err, "");

  err.clear();
  op.output = MakeValue(TensorType({5, 9}));
  EXPECT_TRUE(mlir::failed(verify_test_PadOp(op)));
  EXPECT_EQ(err, "output dim 1 mismatch: got 9, expected 10");
}

TEST_F(E2eOpsCcTest, PadOpExpandsSplat2DPaddings) {
  std::string err;
  PadOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({2, 3}));
  // splat of 1: dim 0 -> 2 + 1 + 1 = 4; dim 1 -> 3 + 1 + 1 = 5
  op.paddings =
      MakeConstant(SplatND({2, 2}, 1, mlir::IntegerType::get(&context_, 32)));
  op.output = MakeValue(TensorType({4, 5}));
  EXPECT_TRUE(mlir::succeeded(verify_test_PadOp(op))) << err;
  EXPECT_EQ(err, "");

  err.clear();
  op.output = MakeValue(TensorType({4, 6}));
  EXPECT_TRUE(mlir::failed(verify_test_PadOp(op)));
  EXPECT_EQ(err, "output dim 1 mismatch: got 6, expected 5");
}

TEST_F(E2eOpsCcTest, PadOpAcceptsI8I32AndI64ElementWidths) {
  for (unsigned width : {8, 32, 64}) {
    std::string err;
    PadOp op;
    op.error_out = &err;
    op.input = MakeValue(TensorType({1, 1}));
    op.paddings = MakeConstant(
        SplatND({2, 2}, 1, mlir::IntegerType::get(&context_, width)));
    op.output = MakeValue(TensorType({3, 3}));
    EXPECT_TRUE(mlir::succeeded(verify_test_PadOp(op)))
        << "failed for width " << width << ": " << err;
    EXPECT_EQ(err, "");
  }
}

TEST_F(E2eOpsCcTest, PadOpSignExtendsNegativeValues) {
  std::string err;
  PadOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({2, 3}));
  op.paddings = MakeConstant(
      ElementsND({2, 2}, {1, -1, 0, 0}, mlir::IntegerType::get(&context_, 32)));
  op.output = MakeValue(TensorType({2, 3}));
  EXPECT_TRUE(mlir::failed(verify_test_PadOp(op)));
  EXPECT_EQ(err, "padding values must be non-negative, got [1, -1] at dim 0");
}

TEST_F(E2eOpsCcTest, PadOpZeroExtendsUnsignedElementTypes) {
  std::string err;
  PadOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({1, 1}));
  // Unsigned 8-bit integer with 255. If sign-extended, this would be -1 and
  // fail. When zero-extended, it is 255, so dim 0 becomes 1 + 255 + 0 = 256.
  auto u8_type =
      mlir::IntegerType::get(&context_, 8, mlir::IntegerType::Unsigned);
  op.paddings = MakeConstant(ElementsND({2, 2}, {255, 0, 0, 0}, u8_type));
  op.output = MakeValue(TensorType({256, 1}));
  EXPECT_TRUE(mlir::succeeded(verify_test_PadOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, PadOpAcceptsEmpty0x2Paddings) {
  std::string err;
  PadOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({}));
  op.paddings = MakeConstant(
      ElementsND({0, 2}, {}, mlir::IntegerType::get(&context_, 32)));
  op.output = MakeValue(TensorType({}));
  EXPECT_TRUE(mlir::succeeded(verify_test_PadOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, SelectOpHandlesTernariesAndConditionalAssignments) {
  std::string err;
  SelectOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({1, 2, 3}));
  EXPECT_TRUE(mlir::succeeded(verify_test_SelectOp(op))) << err;
  EXPECT_EQ(err, "");

  op.mode = 7;
  EXPECT_TRUE(mlir::failed(verify_test_SelectOp(op)));
  EXPECT_EQ(err, "mode must be non-positive, got n=1");

  op.mode = 0;
  op.input = MakeValue(TensorType({9, 2, 5, 1}));
  EXPECT_TRUE(mlir::failed(verify_test_SelectOp(op)));
  EXPECT_EQ(err, "dim 2 exceeds 4");
}

TEST_F(E2eOpsCcTest, ShapeOpAcceptsMatchingShapes) {
  std::string err;
  ShapeOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({4, 1}));
  op.output = MakeValue(TensorType({4, 1}));
  EXPECT_TRUE(mlir::succeeded(verify_test_ShapeOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, ShapeOpFormatsTypeAndShapeLikeUpstream) {
  std::string err;
  ShapeOp op;
  op.error_out = &err;
  op.input = MakeValue(TensorType({5, 1}));
  op.output = MakeValue(TensorType({4, 1}));
  EXPECT_TRUE(mlir::failed(verify_test_ShapeOp(op)));
  EXPECT_EQ(err,
            "result type 'tensor<4x1xf32>' mismatches from the inferred shape "
            "[5, 1]");
}

TEST_F(E2eOpsCcTest, SliceShapeOpConcatenatesInferredShape) {
  std::string err;
  SliceShapeOp op;
  op.error_out = &err;
  op.axis = 1;
  op.size = 2;
  op.input = MakeValue(TensorType({4, 8, 3}));
  op.output = MakeValue(TensorType({4, 2, 3}));
  EXPECT_TRUE(mlir::succeeded(verify_test_SliceShapeOp(op))) << err;
  EXPECT_EQ(err, "");

  op.output = MakeValue(TensorType({4, 3, 3}));
  EXPECT_TRUE(mlir::failed(verify_test_SliceShapeOp(op)));
  EXPECT_EQ(err,
            "result type 'tensor<4x3x3xf32>' mismatches from the inferred "
            "shape [4, 2, 3]");

  // Concatenating at either end (empty slices).
  op.axis = 0;
  op.output = MakeValue(TensorType({2, 8, 3}));
  EXPECT_TRUE(mlir::succeeded(verify_test_SliceShapeOp(op))) << err;
  op.axis = 2;
  op.output = MakeValue(TensorType({4, 8, 2}));
  EXPECT_TRUE(mlir::succeeded(verify_test_SliceShapeOp(op))) << err;
}

TEST_F(E2eOpsCcTest, StringOpReadsStringAttributes) {
  std::string err;
  StringOp op;
  op.error_out = &err;
  op.activation = "NONE";
  EXPECT_TRUE(mlir::succeeded(verify_test_StringOp(op))) << err;
  op.label = "x";
  EXPECT_TRUE(mlir::succeeded(verify_test_StringOp(op))) << err;
  EXPECT_EQ(err, "");

  op.label = "";
  EXPECT_TRUE(mlir::failed(verify_test_StringOp(op)));
  EXPECT_EQ(err, "label must be non-empty");

  op.activation = "RELU";
  EXPECT_TRUE(mlir::failed(verify_test_StringOp(op)));
  EXPECT_EQ(err, "unsupported activation RELU");
}

TEST_F(E2eOpsCcTest, StringOpReadsDefaultValuedStringAttributes) {
  std::string err;
  StringOp op;
  op.error_out = &err;
  op.activation = "NONE";
  // Absent default-valued attributes read as their default ("NONE").
  EXPECT_TRUE(mlir::succeeded(verify_test_StringOp(op))) << err;

  op.fused = "RELU";
  EXPECT_TRUE(mlir::failed(verify_test_StringOp(op)));
  EXPECT_EQ(err, "unsupported fused RELU");

  op.fused = "NONE";
  op.padding = "SAME";
  EXPECT_TRUE(mlir::failed(verify_test_StringOp(op)));
  EXPECT_EQ(err, "unsupported padding");
}

TEST_F(E2eOpsCcTest, VariadicOpAcceptsValidOperands) {
  std::string err;
  VariadicOp op;
  op.error_out = &err;
  op.axis = 1;
  op.holder =
      MakeHolder({MakeValue(TensorType({2})), MakeValue(TensorType({3, 4}))},
                 {TensorType({5}), TensorType({1})});
  EXPECT_TRUE(mlir::succeeded(verify_test_VariadicOp(op))) << err;
  EXPECT_EQ(err, "");
}

TEST_F(E2eOpsCcTest, VariadicOpRejectsEmptyValues) {
  std::string err;
  VariadicOp op;
  op.error_out = &err;
  op.holder = MakeHolder({}, {TensorType({5})});
  EXPECT_TRUE(mlir::failed(verify_test_VariadicOp(op)));
  EXPECT_THAT(err, HasSubstr("requires at least one value"));
}

TEST_F(E2eOpsCcTest, VariadicOpRejectsNonTensorValue) {
  std::string err;
  VariadicOp op;
  op.error_out = &err;
  op.holder = MakeHolder({MakeValue(TensorType({2})),
                          MakeValue(mlir::Float32Type::get(&context_))},
                         {TensorType({5})});
  EXPECT_TRUE(mlir::failed(verify_test_VariadicOp(op)));
  EXPECT_THAT(err, HasSubstr("values must be tensors"));
}

TEST_F(E2eOpsCcTest, VariadicOpRejectsUnrankedValue) {
  std::string err;
  VariadicOp op;
  op.error_out = &err;
  op.holder = MakeHolder(
      {MakeValue(TensorType({2})), MakeValue(mlir::UnrankedTensorType::get(
                                       mlir::Float32Type::get(&context_)))},
      {TensorType({5})});
  EXPECT_TRUE(mlir::failed(verify_test_VariadicOp(op)));
  EXPECT_THAT(err, HasSubstr("values must be ranked"));
}

TEST_F(E2eOpsCcTest, VariadicOpRejectsOutOfRangeAxis) {
  std::string err;
  VariadicOp op;
  op.error_out = &err;
  op.axis = 2;
  op.holder =
      MakeHolder({MakeValue(TensorType({2})), MakeValue(TensorType({3}))},
                 {TensorType({5})});
  EXPECT_TRUE(mlir::failed(verify_test_VariadicOp(op)));
  EXPECT_EQ(err, "axis 2 must be less than the number of values 2");
}

TEST_F(E2eOpsCcTest, VariadicOpRejectsElementTypeMismatchAtAxis) {
  std::string err;
  VariadicOp op;
  op.error_out = &err;
  op.axis = 1;
  op.holder = MakeHolder(
      {MakeValue(TensorType({2})),
       MakeValue(TensorType({3}, mlir::IntegerType::get(&context_, 32)))},
      {TensorType({5})});
  EXPECT_TRUE(mlir::failed(verify_test_VariadicOp(op)));
  EXPECT_THAT(err, HasSubstr("element type mismatch"));
}

TEST_F(E2eOpsCcTest, VariadicOpRejectsTooManyVariadicResults) {
  std::string err;
  VariadicOp op;
  op.error_out = &err;
  op.holder = MakeHolder({MakeValue(TensorType({2}))},
                         {TensorType({5}), TensorType({1}), TensorType({1})});
  EXPECT_TRUE(mlir::failed(verify_test_VariadicOp(op)));
  EXPECT_THAT(err, HasSubstr("too many extras"));
}

TEST_F(E2eOpsCcTest, TypedGettersOpAcceptsValidRankedTensors) {
  auto op = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(TensorType({4})),
      /*tensor=*/MakeValue(TensorType({2, 3})),
      /*opt_ranked=*/MakeValue(TensorType({2})),
      /*variadic_tensors=*/{MakeValue(TensorType({3}))},
      /*output_type=*/TensorType({4}));
  EXPECT_TRUE(mlir::succeeded(verify_test_TypedGettersOp(op)));

  // Also valid with opt_ranked omitted.
  auto op_no_opt = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(TensorType({4})),
      /*tensor=*/MakeValue(TensorType({2, 3})),
      /*opt_ranked=*/std::nullopt,
      /*variadic_tensors=*/{},
      /*output_type=*/TensorType({4}));
  EXPECT_TRUE(mlir::succeeded(verify_test_TypedGettersOp(op_no_opt)));
}

// Negative tests demonstrating that Clover verifiers emitted using untyped
// `getODSOperands(i)` and `getODSResults(i)` accessors handle unverified IR
// safely without crashing on unranked or non-tensor operands/results
// (avoiding TableGen typed-getter casts on unverified IR).

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsUnrankedRankedOperand) {
  auto op = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(UnrankedType()),
      /*tensor=*/MakeValue(TensorType({2, 3})),
      /*opt_ranked=*/std::nullopt,
      /*variadic_tensors=*/{},
      /*output_type=*/TensorType({4}));
  std::string diag;
  mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
    diag += d.str();
    return mlir::success();
  });
  EXPECT_TRUE(mlir::failed(verify_test_TypedGettersOp(op)));
  EXPECT_THAT(diag, HasSubstr("ranked must be ranked"));
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsUnrankedOptRankedOperand) {
  auto op = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(TensorType({4})),
      /*tensor=*/MakeValue(TensorType({2, 3})),
      /*opt_ranked=*/MakeValue(UnrankedType()),
      /*variadic_tensors=*/{},
      /*output_type=*/TensorType({4}));
  std::string diag;
  mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
    diag += d.str();
    return mlir::success();
  });
  EXPECT_TRUE(mlir::failed(verify_test_TypedGettersOp(op)));
  EXPECT_THAT(diag, HasSubstr("opt_ranked must be ranked"));
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsUnrankedOutputResult) {
  auto op = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(TensorType({4})),
      /*tensor=*/MakeValue(TensorType({2, 3})),
      /*opt_ranked=*/std::nullopt,
      /*variadic_tensors=*/{},
      /*output_type=*/UnrankedType());
  std::string diag;
  mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
    diag += d.str();
    return mlir::success();
  });
  EXPECT_TRUE(mlir::failed(verify_test_TypedGettersOp(op)));
  EXPECT_THAT(diag, HasSubstr("output must be ranked"));
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsNonTensorTensorOperand) {
  auto op = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(TensorType({4})),
      /*tensor=*/MakeValue(mlir::IntegerType::get(&context_, 32)),
      /*opt_ranked=*/std::nullopt,
      /*variadic_tensors=*/{},
      /*output_type=*/TensorType({4}));
  std::string diag;
  mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
    diag += d.str();
    return mlir::success();
  });
  EXPECT_TRUE(mlir::failed(verify_test_TypedGettersOp(op)));
  EXPECT_THAT(diag, HasSubstr("tensor must be a tensor"));
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsNonTensorInVariadicTensors) {
  auto op = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(TensorType({4})),
      /*tensor=*/MakeValue(TensorType({2, 3})),
      /*opt_ranked=*/std::nullopt,
      /*variadic_tensors=*/{MakeValue(mlir::IntegerType::get(&context_, 32))},
      /*output_type=*/TensorType({4}));
  std::string diag;
  mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
    diag += d.str();
    return mlir::success();
  });
  EXPECT_TRUE(mlir::failed(verify_test_TypedGettersOp(op)));
  EXPECT_THAT(diag, HasSubstr("variadic_tensors must be tensors"));
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsTooFewOperands) {
  // Test_TypedGettersOp requires at least 2 operands. 1 operand triggers the
  // count guard before any getODSOperands(i) slice or attribute access.
  auto op = MakeRawTypedGettersOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 0, 0, 0}));
  std::string upstream_diag = UpstreamVerify(op);
  std::string clover_diag = CloverVerify(op);
  EXPECT_THAT(clover_diag,
              HasSubstr("expected 2 or more operands, but found 1"));
  EXPECT_EQ(clover_diag, upstream_diag);

  // ConstantOp requires exactly 2 operands.
  std::string const_err;
  ConstantOp const_op;
  const_op.error_out = &const_err;
  const_op.input = MakeValue(TensorType({4}));
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(const_op)));
  EXPECT_EQ(const_err, "expected 2 operands, but found 1");

  // ShapeOp requires a single operand.
  std::string shape_err;
  ShapeOp shape_op;
  shape_op.error_out = &shape_err;
  shape_op.output = MakeValue(TensorType({4}));
  EXPECT_TRUE(mlir::failed(verify_test_ShapeOp(shape_op)));
  EXPECT_EQ(shape_err, "requires a single operand");
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsTooManyOperands) {
  // 3 operands passed with segment sizes specifying total size 2.
  auto op = MakeRawTypedGettersOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({2, 3})),
                    MakeValue(TensorType({1}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 1, 0, 0}));
  std::string upstream_diag = UpstreamVerify(op);
  std::string clover_diag = CloverVerify(op);
  EXPECT_THAT(clover_diag,
              HasSubstr("operand count (3) does not match with the total size "
                        "(2) specified in attribute 'operandSegmentSizes'"));
  EXPECT_EQ(clover_diag, upstream_diag);

  // Segment sizes allocating 2 elements to opt_ranked (group #2 requires 0 or
  // 1).
  auto op_group = MakeRawTypedGettersOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({2, 3})),
                    MakeValue(TensorType({1})), MakeValue(TensorType({1}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 1, 2, 0}));
  std::string upstream_group_diag = UpstreamVerify(op_group);
  std::string clover_group_diag = CloverVerify(op_group);
  EXPECT_THAT(clover_group_diag,
              HasSubstr("operand group starting at #2 requires 0 or 1 element, "
                        "but found 2"));
  EXPECT_EQ(clover_group_diag, upstream_group_diag);

  // ConstantOp with 3 operands (extra operand beyond 2).
  std::string const_err;
  ConstantOp const_op;
  const_op.error_out = &const_err;
  const_op.input = MakeValue(TensorType({4}));
  const_op.strides = MakeValue(TensorType({2}));
  const_op.extra_operands = 1;
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(const_op)));
  EXPECT_EQ(const_err, "expected 2 operands, but found 3");

  // ShapeOp with 2 operands (extra operand beyond 1).
  std::string shape_err;
  ShapeOp shape_op;
  shape_op.error_out = &shape_err;
  shape_op.input = MakeValue(TensorType({4}));
  shape_op.output = MakeValue(TensorType({4}));
  shape_op.extra_operands = 1;
  EXPECT_TRUE(mlir::failed(verify_test_ShapeOp(shape_op)));
  EXPECT_EQ(shape_err, "requires a single operand");
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsMissingSegmentAttribute) {
  // When operandSegmentSizes is omitted, default properties has all zeros.
  // Clover detects total size 0 mismatching operand count 2.
  auto op = MakeRawTypedGettersOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({2, 3}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/std::nullopt);
  std::string upstream_diag = UpstreamVerify(op);
  std::string clover_diag = CloverVerify(op);
  EXPECT_THAT(clover_diag,
              HasSubstr("operand count (2) does not match with the total size "
                        "(0) specified in attribute 'operandSegmentSizes'"));
  EXPECT_EQ(clover_diag, upstream_diag);
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsWrongSizedSegmentAttribute) {
  // Segment sizes summing to 4 when only 2 operands provided.
  auto op = MakeRawTypedGettersOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({2, 3}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 1, 1, 1}));
  std::string upstream_diag = UpstreamVerify(op);
  std::string clover_diag = CloverVerify(op);
  EXPECT_THAT(clover_diag,
              HasSubstr("operand count (2) does not match with the total size "
                        "(4) specified in attribute 'operandSegmentSizes'"));
  EXPECT_EQ(clover_diag, upstream_diag);

  // Negative element in operandSegmentSizes.
  auto op_neg = MakeRawTypedGettersOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({2, 3}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 2, -1, 0}));
  std::string upstream_neg_diag = UpstreamVerify(op_neg);
  std::string clover_neg_diag = CloverVerify(op_neg);
  EXPECT_THAT(clover_neg_diag,
              HasSubstr("'operandSegmentSizes' attribute cannot have negative "
                        "elements"));
  EXPECT_EQ(clover_neg_diag, upstream_neg_diag);
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsWrongResultCount) {
  // 0 results on Test_TypedGettersOp (requires 1 result).
  auto op_zero = MakeRawTypedGettersOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({2, 3}))},
      /*result_types=*/{},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 1, 0, 0}));
  std::string upstream_zero_diag = UpstreamVerify(op_zero);
  std::string clover_zero_diag = CloverVerify(op_zero);
  EXPECT_THAT(clover_zero_diag, HasSubstr("requires one result"));
  EXPECT_EQ(clover_zero_diag, upstream_zero_diag);

  // 2 results on Test_TypedGettersOp (requires 1 result).
  auto op_two = MakeRawTypedGettersOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({2, 3}))},
      /*result_types=*/{TensorType({4}), TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 1, 0, 0}));
  std::string upstream_two_diag = UpstreamVerify(op_two);
  std::string clover_two_diag = CloverVerify(op_two);
  EXPECT_THAT(clover_two_diag, HasSubstr("requires one result"));
  EXPECT_EQ(clover_two_diag, upstream_two_diag);

  // ConstantOp requires 0 results; 1 result fails.
  std::string const_err;
  ConstantOp const_op;
  const_op.error_out = &const_err;
  const_op.input = MakeValue(TensorType({4}));
  const_op.strides = MakeValue(TensorType({2}));
  const_op.extra_results = 1;
  EXPECT_TRUE(mlir::failed(verify_test_ConstantOp(const_op)));
  EXPECT_EQ(const_err, "requires zero results");
}

TEST_F(E2eOpsCcTest, ArityGuardsOperandCountMismatches) {
  // requires zero operands (NullaryOp)
  auto op_zero = MakeRawNullaryOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{});
  std::string upstream_zero = UpstreamVerify(op_zero);
  std::string clover_zero = CloverVerify(op_zero);
  EXPECT_THAT(clover_zero, HasSubstr("requires zero operands"));
  EXPECT_EQ(clover_zero, upstream_zero);

  // requires a single operand (UnaryTwoResultsOp) with 0 operands
  auto op_single_zero = MakeRawUnaryTwoResultsOp(
      /*operands=*/{},
      /*result_types=*/{TensorType({4}), TensorType({4})});
  std::string upstream_single_zero = UpstreamVerify(op_single_zero);
  std::string clover_single_zero = CloverVerify(op_single_zero);
  EXPECT_THAT(clover_single_zero, HasSubstr("requires a single operand"));
  EXPECT_EQ(clover_single_zero, upstream_single_zero);

  // requires a single operand (UnaryTwoResultsOp) with 2 operands
  auto op_single_two = MakeRawUnaryTwoResultsOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4}), TensorType({4})});
  std::string upstream_single_two = UpstreamVerify(op_single_two);
  std::string clover_single_two = CloverVerify(op_single_two);
  EXPECT_THAT(clover_single_two, HasSubstr("requires a single operand"));
  EXPECT_EQ(clover_single_two, upstream_single_two);

  // expected 2 operands, but found 1 (BinaryOneResultOp)
  auto op_bin_one = MakeRawBinaryOneResultOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})});
  std::string upstream_bin_one = UpstreamVerify(op_bin_one);
  std::string clover_bin_one = CloverVerify(op_bin_one);
  EXPECT_THAT(clover_bin_one, HasSubstr("expected 2 operands, but found 1"));
  EXPECT_EQ(clover_bin_one, upstream_bin_one);

  // expected 2 operands, but found 3 (BinaryOneResultOp)
  auto op_bin_three = MakeRawBinaryOneResultOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({4})),
                    MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})});
  std::string upstream_bin_three = UpstreamVerify(op_bin_three);
  std::string clover_bin_three = CloverVerify(op_bin_three);
  EXPECT_THAT(clover_bin_three, HasSubstr("expected 2 operands, but found 3"));
  EXPECT_EQ(clover_bin_three, upstream_bin_three);
}

TEST_F(E2eOpsCcTest, ArityGuardsResultCountMismatches) {
  // requires zero results (NullaryOp)
  auto op_zero = MakeRawNullaryOp(
      /*operands=*/{},
      /*result_types=*/{TensorType({4})});
  std::string upstream_zero = UpstreamVerify(op_zero);
  std::string clover_zero = CloverVerify(op_zero);
  EXPECT_THAT(clover_zero, HasSubstr("requires zero results"));
  EXPECT_EQ(clover_zero, upstream_zero);

  // requires one result (BinaryOneResultOp) with 0 results
  auto op_one_zero = MakeRawBinaryOneResultOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({4}))},
      /*result_types=*/{});
  std::string upstream_one_zero = UpstreamVerify(op_one_zero);
  std::string clover_one_zero = CloverVerify(op_one_zero);
  EXPECT_THAT(clover_one_zero, HasSubstr("requires one result"));
  EXPECT_EQ(clover_one_zero, upstream_one_zero);

  // requires one result (BinaryOneResultOp) with 2 results
  auto op_one_two = MakeRawBinaryOneResultOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4}), TensorType({4})});
  std::string upstream_one_two = UpstreamVerify(op_one_two);
  std::string clover_one_two = CloverVerify(op_one_two);
  EXPECT_THAT(clover_one_two, HasSubstr("requires one result"));
  EXPECT_EQ(clover_one_two, upstream_one_two);

  // expected 2 results, but found 1 (UnaryTwoResultsOp)
  auto op_two_one = MakeRawUnaryTwoResultsOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})});
  std::string upstream_two_one = UpstreamVerify(op_two_one);
  std::string clover_two_one = CloverVerify(op_two_one);
  EXPECT_THAT(clover_two_one, HasSubstr("expected 2 results"));
  EXPECT_EQ(clover_two_one, upstream_two_one);

  // expected 1 or more results (VariadicResultOp) with 0 results
  auto op_at_least = MakeRawVariadicResultOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{});
  std::string upstream_at_least = UpstreamVerify(op_at_least);
  std::string clover_at_least = CloverVerify(op_at_least);
  EXPECT_THAT(clover_at_least, HasSubstr("expected 1 or more results"));
  EXPECT_EQ(clover_at_least, upstream_at_least);
}

TEST_F(E2eOpsCcTest, SegmentedOpRejectsResultSegmentSizesErrors) {
  // Missing resultSegmentSizes attribute (total size 0 mismatching result count
  // 1).
  auto op_missing = MakeRawSegmentedOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({0, 0, 1}),
      /*result_segment_sizes=*/std::nullopt);
  std::string upstream_missing = UpstreamVerify(op_missing);
  std::string clover_missing = CloverVerify(op_missing);
  EXPECT_THAT(clover_missing,
              HasSubstr("result count (1) does not match with the total size "
                        "(0) specified in attribute 'resultSegmentSizes'"));
  EXPECT_EQ(clover_missing, upstream_missing);

  // Negative element in resultSegmentSizes attribute.
  auto op_neg = MakeRawSegmentedOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({0, 0, 1}),
      /*result_segment_sizes=*/llvm::ArrayRef<int32_t>({0, -1, 2}));
  std::string upstream_neg = UpstreamVerify(op_neg);
  std::string clover_neg = CloverVerify(op_neg);
  EXPECT_THAT(clover_neg,
              HasSubstr("'resultSegmentSizes' attribute cannot have negative "
                        "elements"));
  EXPECT_EQ(clover_neg, upstream_neg);

  // Segment sum mismatch in resultSegmentSizes (sum 3 != result count 1).
  auto op_sum = MakeRawSegmentedOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({0, 0, 1}),
      /*result_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 1, 1}));
  std::string upstream_sum = UpstreamVerify(op_sum);
  std::string clover_sum = CloverVerify(op_sum);
  EXPECT_THAT(clover_sum,
              HasSubstr("result count (1) does not match with the total size "
                        "(3) specified in attribute 'resultSegmentSizes'"));
  EXPECT_EQ(clover_sum, upstream_sum);
}

TEST_F(E2eOpsCcTest, SegmentedOpRejectsMalformedSegmentSizeAttributes) {
  // Test upstream and Clover's "requires dense i32 array attribute '<name>'"
  // check when an attribute has the wrong type or length.
  // In an unregistered context, getInherentAttr reads from the properties
  // DictionaryAttr, allowing us to pass non-DenseI32ArrayAttr or wrong-length
  // attributes.
  mlir::MLIRContext unreg_ctx(mlir::MLIRContext::Threading::DISABLED);
  unreg_ctx.allowUnregisteredDialects();
  mlir::OpBuilder builder(&unreg_ctx);
  mlir::Block block;
  mlir::Value val = block.addArgument(
      mlir::RankedTensorType::get({4}, mlir::Float32Type::get(&unreg_ctx)),
      mlir::UnknownLoc::get(&unreg_ctx));

  auto make_unreg_segmented_op =
      [&](mlir::NamedAttrList prop_attrs) -> mlir::Operation* {
    mlir::OperationState state(mlir::UnknownLoc::get(&unreg_ctx),
                               "test.segmented");
    state.addOperands({val});
    state.addTypes({val.getType()});
    mlir::Attribute dict_attr = builder.getDictionaryAttr(prop_attrs);
    state.useProperties(dict_attr);
    return mlir::Operation::create(state);
  };

  // 1. operandSegmentSizes wrong type (string instead of dense i32 array).
  {
    mlir::NamedAttrList attrs;
    attrs.set("operandSegmentSizes", builder.getStringAttr("not_i32_array"));
    mlir::Operation* raw_op = make_unreg_segmented_op(attrs);
    SegmentedOp op(raw_op);

    std::string clover_diag;
    mlir::ScopedDiagnosticHandler h1(&unreg_ctx, [&](mlir::Diagnostic& d) {
      clover_diag += d.str();
      return mlir::success();
    });
    (void)verify_test_SegmentedOp(op);

    std::string upstream_diag;
    mlir::ScopedDiagnosticHandler h2(&unreg_ctx, [&](mlir::Diagnostic& d) {
      upstream_diag += d.str();
      return mlir::success();
    });
    (void)mlir::OpTrait::AttrSizedOperandSegments<SegmentedOp>::verifyTrait(
        raw_op);

    EXPECT_THAT(
        clover_diag,
        HasSubstr("requires dense i32 array attribute 'operandSegmentSizes'"));
    EXPECT_EQ(clover_diag, upstream_diag);
    raw_op->destroy();
  }

  // 2. operandSegmentSizes wrong length (length 2 instead of 3).
  {
    mlir::NamedAttrList attrs;
    attrs.set("operandSegmentSizes", builder.getDenseI32ArrayAttr({1, 0}));
    mlir::Operation* raw_op = make_unreg_segmented_op(attrs);
    SegmentedOp op(raw_op);

    std::string clover_diag;
    mlir::ScopedDiagnosticHandler h1(&unreg_ctx, [&](mlir::Diagnostic& d) {
      clover_diag += d.str();
      return mlir::success();
    });
    (void)verify_test_SegmentedOp(op);

    EXPECT_THAT(
        clover_diag,
        HasSubstr("requires dense i32 array attribute 'operandSegmentSizes'"));
    raw_op->destroy();
  }

  // 3. resultSegmentSizes wrong type (string instead of dense i32 array).
  {
    mlir::NamedAttrList attrs;
    attrs.set("operandSegmentSizes", builder.getDenseI32ArrayAttr({0, 0, 1}));
    attrs.set("resultSegmentSizes", builder.getStringAttr("not_i32_array"));
    mlir::Operation* raw_op = make_unreg_segmented_op(attrs);
    SegmentedOp op(raw_op);

    std::string clover_diag;
    mlir::ScopedDiagnosticHandler h1(&unreg_ctx, [&](mlir::Diagnostic& d) {
      clover_diag += d.str();
      return mlir::success();
    });
    (void)verify_test_SegmentedOp(op);

    std::string upstream_diag;
    mlir::ScopedDiagnosticHandler h2(&unreg_ctx, [&](mlir::Diagnostic& d) {
      upstream_diag += d.str();
      return mlir::success();
    });
    (void)mlir::OpTrait::AttrSizedResultSegments<SegmentedOp>::verifyTrait(
        raw_op);

    EXPECT_THAT(
        clover_diag,
        HasSubstr("requires dense i32 array attribute 'resultSegmentSizes'"));
    EXPECT_EQ(clover_diag, upstream_diag);
    raw_op->destroy();
  }

  // 4. resultSegmentSizes wrong length (length 2 instead of 3).
  {
    mlir::NamedAttrList attrs;
    attrs.set("operandSegmentSizes", builder.getDenseI32ArrayAttr({0, 0, 1}));
    attrs.set("resultSegmentSizes", builder.getDenseI32ArrayAttr({1, 0}));
    mlir::Operation* raw_op = make_unreg_segmented_op(attrs);
    SegmentedOp op(raw_op);

    std::string clover_diag;
    mlir::ScopedDiagnosticHandler h1(&unreg_ctx, [&](mlir::Diagnostic& d) {
      clover_diag += d.str();
      return mlir::success();
    });
    (void)verify_test_SegmentedOp(op);

    EXPECT_THAT(
        clover_diag,
        HasSubstr("requires dense i32 array attribute 'resultSegmentSizes'"));
    raw_op->destroy();
  }
}

TEST_F(E2eOpsCcTest, SegmentedOpReportsFlatIndexForOptionalGroups) {
  // Item 1: group 0 is variadic (size 2), group 1 is optional (size 2 > 1).
  // The flat index of group 1 is #2 (running sum of preceding group sizes),
  // not its ODS index #1.
  auto op_operand = MakeRawSegmentedOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({4})),
                    MakeValue(TensorType({4})), MakeValue(TensorType({4})),
                    MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({2, 2, 1}),
      /*result_segment_sizes=*/llvm::ArrayRef<int32_t>({0, 0, 1}));
  std::string upstream_op_diag = UpstreamVerify(op_operand);
  std::string clover_op_diag = CloverVerify(op_operand);
  EXPECT_THAT(clover_op_diag,
              HasSubstr("operand group starting at #2 requires 0 or 1 element, "
                        "but found 2"));
  EXPECT_EQ(clover_op_diag, upstream_op_diag);

  // Same check for results: variadic result group #0 has 2 values,
  // optional result group #1 has 2 values (> 1). Flat index is #2.
  auto op_result = MakeRawSegmentedOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/
      {TensorType({4}), TensorType({4}), TensorType({4}), TensorType({4}),
       TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({0, 0, 1}),
      /*result_segment_sizes=*/llvm::ArrayRef<int32_t>({2, 2, 1}));
  std::string upstream_res_diag = UpstreamVerify(op_result);
  std::string clover_res_diag = CloverVerify(op_result);
  EXPECT_THAT(clover_res_diag,
              HasSubstr("result group starting at #2 requires 0 or 1 element, "
                        "but found 2"));
  EXPECT_EQ(clover_res_diag, upstream_res_diag);
}

TEST_F(E2eOpsCcTest, SegmentedOpEnforcesRequiredSingleGroupGuard) {
  // Item 2: Required single-group segment guard.
  // Upstream MLIR does NOT check required groups on segmented ops (only checks
  // optional groups with size > 1). Clover deliberately emits a guard to
  // protect against dereferencing empty ranges (*getODSOperands(i).begin()).

  // Required operand group (group #2) with 0 elements. Preceding: var (1), opt
  // (0). Flat index is #1.
  auto op_zero = MakeRawSegmentedOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 0, 0}),
      /*result_segment_sizes=*/llvm::ArrayRef<int32_t>({0, 0, 1}));
  std::string upstream_zero = UpstreamVerify(op_zero);
  std::string clover_zero = CloverVerify(op_zero);
  EXPECT_THAT(clover_zero,
              HasSubstr("operand group starting at #1 requires 1 element, "
                        "but found 0"));
  // Upstream returns success because it lacks this check.
  EXPECT_EQ(upstream_zero, "");

  // Required operand group (group #2) with 2 elements. Preceding: var (1), opt
  // (0). Flat index is #1.
  auto op_two = MakeRawSegmentedOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({4})),
                    MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 0, 2}),
      /*result_segment_sizes=*/llvm::ArrayRef<int32_t>({0, 0, 1}));
  std::string upstream_two = UpstreamVerify(op_two);
  std::string clover_two = CloverVerify(op_two);
  EXPECT_THAT(clover_two,
              HasSubstr("operand group starting at #1 requires 1 element, "
                        "but found 2"));
  // Upstream returns success because it lacks this check.
  EXPECT_EQ(upstream_two, "");

  // Required result group (group #2) with 0 elements. Flat index is #1.
  auto op_res_zero = MakeRawSegmentedOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({0, 0, 1}),
      /*result_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 0, 0}));
  std::string upstream_res_zero = UpstreamVerify(op_res_zero);
  std::string clover_res_zero = CloverVerify(op_res_zero);
  EXPECT_THAT(clover_res_zero,
              HasSubstr("result group starting at #1 requires 1 element, "
                        "but found 0"));
  EXPECT_EQ(upstream_res_zero, "");

  // Required result group (group #2) with 2 elements. Flat index is #1.
  auto op_res_two = MakeRawSegmentedOp(
      /*operands=*/{MakeValue(TensorType({4}))},
      /*result_types=*/{TensorType({4}), TensorType({4}), TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({0, 0, 1}),
      /*result_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 0, 2}));
  std::string upstream_res_two = UpstreamVerify(op_res_two);
  std::string clover_res_two = CloverVerify(op_res_two);
  EXPECT_THAT(clover_res_two,
              HasSubstr("result group starting at #1 requires 1 element, "
                        "but found 2"));
  EXPECT_EQ(upstream_res_two, "");
}

// Verifies that the verifier prologue checks attribute presence and
// storage/value-type constraints via `op->getInherentAttr("<name>")` before
// any TableGen-generated attribute getter (`op.getAxis()`, which calls
// `llvm::cast<T>` in `getAxisAttr()`) is invoked.

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsMissingAttribute) {
  auto op = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(TensorType({4})),
      /*tensor=*/MakeValue(TensorType({2, 3})),
      /*opt_ranked=*/std::nullopt,
      /*variadic_tensors=*/{},
      /*output_type=*/TensorType({4}));
  op->removeAttr("axis");
  std::string upstream = UpstreamVerify(op);
  std::string clover = CloverVerify(op);
  EXPECT_EQ(clover, upstream);
  EXPECT_THAT(clover, HasSubstr("requires attribute 'axis'"));
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsWrongIntegerTypeAttribute) {
  auto op = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(TensorType({4})),
      /*tensor=*/MakeValue(TensorType({2, 3})),
      /*opt_ranked=*/std::nullopt,
      /*variadic_tensors=*/{},
      /*output_type=*/TensorType({4}));
  mlir::OpBuilder builder(&context_);
  op->setAttr("axis", builder.getI64IntegerAttr(0));
  std::string upstream = UpstreamVerify(op);
  std::string clover = CloverVerify(op);
  EXPECT_EQ(clover, upstream);
  EXPECT_THAT(
      clover,
      HasSubstr("attribute 'axis' failed to satisfy constraint: 32-bit signless"
                " integer attribute"));
}

TEST_F(E2eOpsCcTest, TypedGettersOpRejectsWrongKindAttribute) {
  auto op = MakeTypedGettersOp(
      /*axis=*/0,
      /*ranked=*/MakeValue(TensorType({4})),
      /*tensor=*/MakeValue(TensorType({2, 3})),
      /*opt_ranked=*/std::nullopt,
      /*variadic_tensors=*/{},
      /*output_type=*/TensorType({4}));
  mlir::OpBuilder builder(&context_);
  op->setAttr("axis", builder.getStringAttr("not_an_int"));
  std::string upstream = UpstreamVerify(op);
  std::string clover = CloverVerify(op);
  EXPECT_EQ(clover, upstream);
  EXPECT_THAT(clover, HasSubstr("requires attribute 'axis'"));
}

TEST_F(E2eOpsCcTest, TypedGettersOpChecksSegmentSizesBeforeAttributePresence) {
  // Upstream `Op::verifyInvariants` verifies
  // `OpTrait::AttrSizedOperandSegments` before `OpTrait::OpInvariants`
  // (`verifyInvariantsImpl`), so when both `operandSegmentSizes` is invalid and
  // required attribute `axis` is missing, both upstream and Clover report the
  // segment-size diagnostic first.
  auto op = MakeRawTypedGettersOp(
      /*operands=*/{MakeValue(TensorType({4})), MakeValue(TensorType({2, 3}))},
      /*result_types=*/{TensorType({4})},
      /*operand_segment_sizes=*/llvm::ArrayRef<int32_t>({1, 2, -1, 0}));
  op->removeAttr("axis");
  std::string upstream = UpstreamVerify(op);
  std::string clover = CloverVerify(op);
  EXPECT_EQ(clover, upstream);
  EXPECT_THAT(clover,
              HasSubstr("'operandSegmentSizes' attribute cannot have negative "
                        "elements"));
}

}  // namespace
}  // namespace mlir::test
