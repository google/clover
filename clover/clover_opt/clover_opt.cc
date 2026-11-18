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

// Driver for the Clover optimizer.

#include <memory>
#include <utility>

#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCFDialect.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "clover/ir/dialect.h"

namespace mlir::clover {
namespace {

// Like `canonicalize`, but without `arith.select`'s canonicalization patterns.
//
// Those patterns assume signless integers: e.g. `select(%c, 1, 0)` becomes
// `arith.extui %c`, which is invalid IR for Clover's signed (`si64`) integers.
// (`scf.if` ops that only yield values, such as `x if c else y`, canonicalize
// into `arith.select`s, which the Clover backends lower directly.) Folding,
// including `arith.select`'s folder, still applies.
class CloverCanonicalizePass
    : public PassWrapper<CloverCanonicalizePass, OperationPass<>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CloverCanonicalizePass)

  llvm::StringRef getArgument() const override { return "clover-canonicalize"; }

  llvm::StringRef getDescription() const override {
    return "Canonicalize, excluding arith.select patterns (which assume "
           "signless integers)";
  }

  LogicalResult initialize(MLIRContext* context) override {
    RewritePatternSet patterns(context);
    for (Dialect* dialect : context->getLoadedDialects()) {
      dialect->getCanonicalizationPatterns(patterns);
    }
    for (RegisteredOperationName op : context->getRegisteredOperations()) {
      if (op.getStringRef() != arith::SelectOp::getOperationName()) {
        op.getCanonicalizationPatterns(patterns, context);
      }
    }
    patterns_ = std::make_shared<FrozenRewritePatternSet>(std::move(patterns));
    return success();
  }

  void runOnOperation() override {
    // As in `canonicalize`, non-convergence is not an error.
    (void)applyPatternsGreedily(getOperation(), *patterns_);
  }

 private:
  std::shared_ptr<const FrozenRewritePatternSet> patterns_;
};

void buildCloverCleanupPipeline(OpPassManager& pm) {
  OpPassManager& func_pm = pm.nest<func::FuncOp>();
  func_pm.addPass(createCSEPass());
  func_pm.addPass(std::make_unique<CloverCanonicalizePass>());
  pm.addPass(createSymbolDCEPass());
}

void registerCloverCleanupPipeline() {
  PassPipelineRegistration<>(
      "clover-cleanup",
      "Run CSE, Clover canonicalization, and symbol DCE cleanup passes",
      buildCloverCleanupPipeline);
}

}  // namespace
}  // namespace mlir::clover

int main(int argc, char** argv) {
  mlir::registerTransformsPasses();
  mlir::PassRegistration<mlir::clover::CloverCanonicalizePass>();
  mlir::clover::registerCloverCleanupPipeline();

  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::clover::CloverDialect,
                  mlir::func::FuncDialect, mlir::scf::SCFDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Clover optimizer driver\n", registry));
}
