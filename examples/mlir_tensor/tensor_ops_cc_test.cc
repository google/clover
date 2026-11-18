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

#include <string>

#include "gtest/gtest.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LogicalResult.h"
#include "examples/mlir_tensor/tensor_verifiers.h"

namespace mlir::tensor {
namespace {

struct ParityOutcome {
  bool clover_ok = false;
  std::string clover_diag;
  bool upstream_ok = false;
  std::string upstream_diag;
};

class TensorOpsCcTest : public ::testing::Test {
 protected:
  TensorOpsCcTest() : ctx_(mlir::MLIRContext::Threading::DISABLED) {
    ctx_.loadDialect<mlir::func::FuncDialect>();
    ctx_.loadDialect<mlir::quant::QuantDialect>();
    ctx_.loadDialect<mlir::tensor::TensorDialect>();
  }

  template <typename OpTy, mlir::LogicalResult (*VerifyFn)(OpTy)>
  ParityOutcome CheckSnippet(const std::string& mlir_text,
                             bool run_upstream = true) {
    mlir::ParserConfig config(&ctx_, /*verifyAfterParse=*/false);
    mlir::OwningOpRef<mlir::ModuleOp> module =
        mlir::parseSourceString<mlir::ModuleOp>(mlir_text, config);
    EXPECT_TRUE(static_cast<bool>(module)) << "Failed to parse:\n" << mlir_text;
    if (!module) {
      return {};
    }

    OpTy target_op;
    module->walk([&](OpTy op) {
      target_op = op;
      return mlir::WalkResult::interrupt();
    });
    EXPECT_TRUE(static_cast<bool>(target_op)) << "Target op not found in:\n"
                                              << mlir_text;
    if (!target_op) {
      return {};
    }

    ParityOutcome out;
    {
      mlir::ScopedDiagnosticHandler handler(&ctx_, [&](mlir::Diagnostic& d) {
        if (!out.clover_diag.empty()) out.clover_diag += "; ";
        out.clover_diag += d.str();
        return mlir::success();
      });
      out.clover_ok = mlir::succeeded(VerifyFn(target_op));
    }

    if (run_upstream) {
      mlir::ScopedDiagnosticHandler handler(&ctx_, [&](mlir::Diagnostic& d) {
        if (!out.upstream_diag.empty()) out.upstream_diag += "; ";
        out.upstream_diag += d.str();
        return mlir::success();
      });
      out.upstream_ok = mlir::succeeded(mlir::verify(target_op.getOperation()));
    }
    return out;
  }

  template <typename OpTy, mlir::LogicalResult (*VerifyFn)(OpTy)>
  void ExpectBothAccept(const std::string& mlir_text) {
    ParityOutcome out = CheckSnippet<OpTy, VerifyFn>(mlir_text);
    EXPECT_EQ(out.clover_ok, out.upstream_ok) << mlir_text;
    EXPECT_TRUE(out.clover_ok)
        << "Clover rejected valid op (" << out.clover_diag << "):\n"
        << mlir_text;
    EXPECT_TRUE(out.upstream_ok)
        << "Upstream rejected valid op (" << out.upstream_diag << "):\n"
        << mlir_text;
  }

  template <typename OpTy, mlir::LogicalResult (*VerifyFn)(OpTy)>
  void ExpectBothReject(const std::string& mlir_text) {
    ParityOutcome out = CheckSnippet<OpTy, VerifyFn>(mlir_text);
    EXPECT_EQ(out.clover_ok, out.upstream_ok) << mlir_text;
    EXPECT_FALSE(out.clover_ok) << "Clover accepted invalid op:\n" << mlir_text;
    EXPECT_FALSE(out.upstream_ok) << "Upstream accepted invalid op:\n"
                                  << mlir_text;
  }

  mlir::MLIRContext ctx_;
};

TEST_F(TensorOpsCcTest, BitcastValidSnippets) {
  ExpectBothAccept<BitcastOp, verify_tensor_BitcastOp>(R"mlir(
    func.func @bitcast_f32_to_i32(%arg0: tensor<2x4xf32>) -> tensor<2x4xi32> {
      %0 = tensor.bitcast %arg0 : tensor<2x4xf32> to tensor<2x4xi32>
      return %0 : tensor<2x4xi32>
    }
  )mlir");

  ExpectBothAccept<BitcastOp, verify_tensor_BitcastOp>(R"mlir(
    func.func @bitcast_dynamic_dim(%arg0: tensor<?x8xf16>) -> tensor<4x?xui16> {
      %0 = tensor.bitcast %arg0 : tensor<?x8xf16> to tensor<4x?xui16>
      return %0 : tensor<4x?xui16>
    }
  )mlir");

  ExpectBothAccept<BitcastOp, verify_tensor_BitcastOp>(R"mlir(
    func.func @bitcast_unranked(%arg0: tensor<*xf64>) -> tensor<3x2xi64> {
      %0 = tensor.bitcast %arg0 : tensor<*xf64> to tensor<3x2xi64>
      return %0 : tensor<3x2xi64>
    }
  )mlir");

  // `i1` is a signless integer element type.
  ExpectBothAccept<BitcastOp, verify_tensor_BitcastOp>(R"mlir(
    func.func @bitcast_same_i1(%arg0: tensor<2xi1>) -> tensor<2xi1> {
      %0 = tensor.bitcast %arg0 : tensor<2xi1> to tensor<2xi1>
      return %0 : tensor<2xi1>
    }
  )mlir");

  // Identical non-standard-width element types are always compatible.
  ExpectBothAccept<BitcastOp, verify_tensor_BitcastOp>(R"mlir(
    func.func @bitcast_same_i128(%arg0: tensor<2xi128>) -> tensor<2xi128> {
      %0 = tensor.bitcast %arg0 : tensor<2xi128> to tensor<2xi128>
      return %0 : tensor<2xi128>
    }
  )mlir");
}

TEST_F(TensorOpsCcTest, BitcastInvalidSnippets) {
  // Bitwidth mismatch: f32 (32 bits) -> i16 (16 bits).
  ExpectBothReject<BitcastOp, verify_tensor_BitcastOp>(R"mlir(
    func.func @bitcast_width_mismatch(%arg0: tensor<2x4xf32>) -> tensor<2x4xi16> {
      %0 = "tensor.bitcast"(%arg0) : (tensor<2x4xf32>) -> tensor<2x4xi16>
      return %0 : tensor<2x4xi16>
    }
  )mlir");

  // Incompatible static shapes.
  ExpectBothReject<BitcastOp, verify_tensor_BitcastOp>(R"mlir(
    func.func @bitcast_shape_mismatch(%arg0: tensor<2x4xf32>) -> tensor<2x5xi32> {
      %0 = "tensor.bitcast"(%arg0) : (tensor<2x4xf32>) -> tensor<2x5xi32>
      return %0 : tensor<2x5xi32>
    }
  )mlir");

  // Disallowed complex element type.
  ExpectBothReject<BitcastOp, verify_tensor_BitcastOp>(R"mlir(
    func.func @bitcast_complex(%arg0: tensor<2xcomplex<f32>>) -> tensor<2xi64> {
      %0 = "tensor.bitcast"(%arg0) : (tensor<2xcomplex<f32>>) -> tensor<2xi64>
      return %0 : tensor<2xi64>
    }
  )mlir");

  // Disallowed `index` element type, even when both widths are equal.
  ExpectBothReject<BitcastOp, verify_tensor_BitcastOp>(R"mlir(
    func.func @bitcast_index(%arg0: tensor<2xindex>) -> tensor<2xindex> {
      %0 = "tensor.bitcast"(%arg0) : (tensor<2xindex>) -> tensor<2xindex>
      return %0 : tensor<2xindex>
    }
  )mlir");
}

TEST_F(TensorOpsCcTest, CastValidSnippets) {
  ExpectBothAccept<CastOp, verify_tensor_CastOp>(R"mlir(
    func.func @cast_static_to_dynamic(%arg0: tensor<4x8xf32>) -> tensor<?x8xf32> {
      %0 = tensor.cast %arg0 : tensor<4x8xf32> to tensor<?x8xf32>
      return %0 : tensor<?x8xf32>
    }
  )mlir");

  ExpectBothAccept<CastOp, verify_tensor_CastOp>(R"mlir(
    func.func @cast_ranked_to_unranked(%arg0: tensor<2x3xi32>) -> tensor<*xi32> {
      %0 = tensor.cast %arg0 : tensor<2x3xi32> to tensor<*xi32>
      return %0 : tensor<*xi32>
    }
  )mlir");
}

TEST_F(TensorOpsCcTest, CastInvalidSnippets) {
  // Element type mismatch.
  ExpectBothReject<CastOp, verify_tensor_CastOp>(R"mlir(
    func.func @cast_dtype_mismatch(%arg0: tensor<4xf32>) -> tensor<4xi32> {
      %0 = "tensor.cast"(%arg0) : (tensor<4xf32>) -> tensor<4xi32>
      return %0 : tensor<4xi32>
    }
  )mlir");

  // Rank mismatch between two ranked tensors.
  ExpectBothReject<CastOp, verify_tensor_CastOp>(R"mlir(
    func.func @cast_rank_mismatch(%arg0: tensor<4x1xf32>) -> tensor<4xf32> {
      %0 = "tensor.cast"(%arg0) : (tensor<4x1xf32>) -> tensor<4xf32>
      return %0 : tensor<4xf32>
    }
  )mlir");

  // Conflicting static dimensions.
  ExpectBothReject<CastOp, verify_tensor_CastOp>(R"mlir(
    func.func @cast_dim_mismatch(%arg0: tensor<4x8xf32>) -> tensor<4x9xf32> {
      %0 = "tensor.cast"(%arg0) : (tensor<4x8xf32>) -> tensor<4x9xf32>
      return %0 : tensor<4x9xf32>
    }
  )mlir");
}

TEST_F(TensorOpsCcTest, ConcatValidSnippets) {
  ExpectBothAccept<ConcatOp, verify_tensor_ConcatOp>(R"mlir(
    func.func @concat_static(%a: tensor<2x3xf32>, %b: tensor<5x3xf32>) -> tensor<7x3xf32> {
      %0 = tensor.concat dim(0) %a, %b : (tensor<2x3xf32>, tensor<5x3xf32>) -> tensor<7x3xf32>
      return %0 : tensor<7x3xf32>
    }
  )mlir");

  ExpectBothAccept<ConcatOp, verify_tensor_ConcatOp>(R"mlir(
    func.func @concat_dynamic(%a: tensor<2x?xi64>, %b: tensor<?x4xi64>) -> tensor<6x4xi64> {
      %0 = tensor.concat dim(0) %a, %b : (tensor<2x?xi64>, tensor<?x4xi64>) -> tensor<6x4xi64>
      return %0 : tensor<6x4xi64>
    }
  )mlir");
}

TEST_F(TensorOpsCcTest, ConcatInvalidSnippets) {
  // Empty variadic inputs.
  ExpectBothReject<ConcatOp, verify_tensor_ConcatOp>(R"mlir(
    func.func @concat_empty() -> tensor<2xf32> {
      %0 = "tensor.concat"() <{dim = 0 : i64}> : () -> tensor<2xf32>
      return %0 : tensor<2xf32>
    }
  )mlir");

  // Input rank mismatch.
  ExpectBothReject<ConcatOp, verify_tensor_ConcatOp>(R"mlir(
    func.func @concat_rank_mismatch(%a: tensor<2xf32>, %b: tensor<2x1xf32>) -> tensor<4x1xf32> {
      %0 = "tensor.concat"(%a, %b) <{dim = 0 : i64}> : (tensor<2xf32>, tensor<2x1xf32>) -> tensor<4x1xf32>
      return %0 : tensor<4x1xf32>
    }
  )mlir");

  // Out-of-range positive concatenation dimension.
  ExpectBothReject<ConcatOp, verify_tensor_ConcatOp>(R"mlir(
    func.func @concat_dim_oob(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> tensor<2x6xf32> {
      %0 = "tensor.concat"(%a, %b) <{dim = 2 : i64}> : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x6xf32>
      return %0 : tensor<2x6xf32>
    }
  )mlir");

  // Non-concatenated dimension mismatch between inputs.
  ExpectBothReject<ConcatOp, verify_tensor_ConcatOp>(R"mlir(
    func.func @concat_non_concat_mismatch(%a: tensor<2x3xf32>, %b: tensor<4x5xf32>) -> tensor<6x3xf32> {
      %0 = "tensor.concat"(%a, %b) <{dim = 0 : i64}> : (tensor<2x3xf32>, tensor<4x5xf32>) -> tensor<6x3xf32>
      return %0 : tensor<6x3xf32>
    }
  )mlir");

  // Concatenated dimension sum mismatch (2 + 4 != 7).
  ExpectBothReject<ConcatOp, verify_tensor_ConcatOp>(R"mlir(
    func.func @concat_sum_mismatch(%a: tensor<2x3xf32>, %b: tensor<4x3xf32>) -> tensor<7x3xf32> {
      %0 = "tensor.concat"(%a, %b) <{dim = 0 : i64}> : (tensor<2x3xf32>, tensor<4x3xf32>) -> tensor<7x3xf32>
      return %0 : tensor<7x3xf32>
    }
  )mlir");

  // Negative `dim`: upstream MLIR's `ConcatOp::verify()` omits `dim < 0` and
  // indexes `tensorType.getDimSize(dim)` out-of-bounds, so verify Clover's
  // clean rejection without invoking `mlir::verify`.
  ParityOutcome neg_dim = CheckSnippet<ConcatOp, verify_tensor_ConcatOp>(
      R"mlir(
    func.func @concat_negative_dim(%a: tensor<2x3xf32>, %b: tensor<4x3xf32>) -> tensor<6x3xf32> {
      %0 = "tensor.concat"(%a, %b) <{dim = -1 : i64}> : (tensor<2x3xf32>, tensor<4x3xf32>) -> tensor<6x3xf32>
      return %0 : tensor<6x3xf32>
    }
  )mlir",
      /*run_upstream=*/false);
  EXPECT_FALSE(neg_dim.clover_ok);
}

TEST_F(TensorOpsCcTest, ReshapeValidSnippets) {
  ExpectBothAccept<ReshapeOp, verify_tensor_ReshapeOp>(R"mlir(
    func.func @reshape_static(%src: tensor<2x6xf32>, %shape: tensor<3xindex>) -> tensor<3x2x2xf32> {
      %0 = tensor.reshape %src(%shape) : (tensor<2x6xf32>, tensor<3xindex>) -> tensor<3x2x2xf32>
      return %0 : tensor<3x2x2xf32>
    }
  )mlir");

  ExpectBothAccept<ReshapeOp, verify_tensor_ReshapeOp>(R"mlir(
    func.func @reshape_to_unranked(%src: tensor<4xf32>, %shape: tensor<?xi64>) -> tensor<*xf32> {
      %0 = tensor.reshape %src(%shape) : (tensor<4xf32>, tensor<?xi64>) -> tensor<*xf32>
      return %0 : tensor<*xf32>
    }
  )mlir");
}

TEST_F(TensorOpsCcTest, ReshapeInvalidSnippets) {
  // Element type mismatch between source and result.
  ExpectBothReject<ReshapeOp, verify_tensor_ReshapeOp>(R"mlir(
    func.func @reshape_dtype_mismatch(%src: tensor<4xf32>, %shape: tensor<2xi64>) -> tensor<2x2xi32> {
      %0 = "tensor.reshape"(%src, %shape) : (tensor<4xf32>, tensor<2xi64>) -> tensor<2x2xi32>
      return %0 : tensor<2x2xi32>
    }
  )mlir");

  // Non-1D shape operand.
  ExpectBothReject<ReshapeOp, verify_tensor_ReshapeOp>(R"mlir(
    func.func @reshape_2d_shape(%src: tensor<4xf32>, %shape: tensor<2x1xi64>) -> tensor<2x2xf32> {
      %0 = "tensor.reshape"(%src, %shape) : (tensor<4xf32>, tensor<2x1xi64>) -> tensor<2x2xf32>
      return %0 : tensor<2x2xf32>
    }
  )mlir");

  // Static element count mismatch (2 * 3 != 2 * 4).
  ExpectBothReject<ReshapeOp, verify_tensor_ReshapeOp>(R"mlir(
    func.func @reshape_element_count_mismatch(%src: tensor<2x3xf32>, %shape: tensor<2xi32>) -> tensor<2x4xf32> {
      %0 = "tensor.reshape"(%src, %shape) : (tensor<2x3xf32>, tensor<2xi32>) -> tensor<2x4xf32>
      return %0 : tensor<2x4xf32>
    }
  )mlir");

  // Dynamic shape operand length with ranked result.
  ExpectBothReject<ReshapeOp, verify_tensor_ReshapeOp>(R"mlir(
    func.func @reshape_dynamic_shape_len(%src: tensor<4xf32>, %shape: tensor<?xi32>) -> tensor<2x2xf32> {
      %0 = "tensor.reshape"(%src, %shape) : (tensor<4xf32>, tensor<?xi32>) -> tensor<2x2xf32>
      return %0 : tensor<2x2xf32>
    }
  )mlir");

  // Shape operand length != result rank.
  ExpectBothReject<ReshapeOp, verify_tensor_ReshapeOp>(R"mlir(
    func.func @reshape_shape_len_vs_rank(%src: tensor<4xf32>, %shape: tensor<3xi32>) -> tensor<2x2xf32> {
      %0 = "tensor.reshape"(%src, %shape) : (tensor<4xf32>, tensor<3xi32>) -> tensor<2x2xf32>
      return %0 : tensor<2x2xf32>
    }
  )mlir");
}

}  // namespace
}  // namespace mlir::tensor
