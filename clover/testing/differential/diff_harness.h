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

#ifndef CLOVER_TESTING_DIFFERENTIAL_DIFF_HARNESS_H_
#define CLOVER_TESTING_DIFFERENTIAL_DIFF_HARNESS_H_

#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "llvm/Support/Casting.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LogicalResult.h"

namespace clover::testing {

// Outcome of running Clover, Upstream, and Runtime verifiers on an operation.
struct RunResult {
  bool clover_ok = false;
  std::string clover_diag;
  bool upstream_ok = true;
  std::string upstream_diag;
  bool has_runtime_constraints = false;
  bool runtime_ok = true;
  std::string runtime_diag;
};

// Abstract runner interface for a registered operation.
class OpRunner {
 public:
  virtual ~OpRunner() = default;
  virtual void RegisterDialect(mlir::MLIRContext& ctx) = 0;
  virtual RunResult Run(mlir::Operation* raw_op, mlir::MLIRContext& ctx,
                        const std::string& divergence_kind) = 0;
};

using OpDispatcherMap =
    std::unordered_map<std::string, std::unique_ptr<OpRunner>>;

// Customization point for dialects with an optional secondary runtime
// constraint verifier (checked alongside `mlir::verify` for
// `runtime-constraint` assertions). Dialects can specialize this template in a
// header included before the generated dispatch table.
template <typename OpClass, typename Enable = void>
struct RuntimeConstraintVerifier {
  static constexpr bool kSupported = false;
  static mlir::LogicalResult Verify(mlir::Operation*) {
    return mlir::success();
  }
};

template <typename OpClass, auto VerifyFn, typename DialectClass = void>
class OpRunnerImpl : public OpRunner {
 public:
  void RegisterDialect(mlir::MLIRContext& ctx) override {
    if constexpr (!std::is_void_v<DialectClass>) {
      ctx.loadDialect<DialectClass>();
    }
  }

  RunResult Run(mlir::Operation* raw_op, mlir::MLIRContext& ctx,
                const std::string& divergence_kind) override {
    RunResult result;
    auto typed_op = llvm::dyn_cast<OpClass>(raw_op);
    if (!typed_op) {
      result.clover_ok = false;
      result.clover_diag = "Failed to cast operation to expected OpClass";
      result.upstream_ok = false;
      result.upstream_diag = "Failed to cast operation to expected OpClass";
      return result;
    }

    // 1. Run Clover verifier
    {
      mlir::ScopedDiagnosticHandler handler(&ctx, [&](mlir::Diagnostic& d) {
        if (!result.clover_diag.empty()) result.clover_diag += "; ";
        result.clover_diag += d.str();
        return mlir::success();
      });
      mlir::LogicalResult clover_res = VerifyFn(typed_op);
      result.clover_ok = mlir::succeeded(clover_res);
    }

    // 2. Run upstream verifier (unless upstream-crash)
    if (divergence_kind != "upstream-crash") {
      mlir::ScopedDiagnosticHandler handler(&ctx, [&](mlir::Diagnostic& d) {
        if (!result.upstream_diag.empty()) result.upstream_diag += "; ";
        result.upstream_diag += d.str();
        return mlir::success();
      });
      mlir::LogicalResult upstream_res = mlir::verify(raw_op);
      result.upstream_ok = mlir::succeeded(upstream_res);
    } else {
      result.upstream_ok = true;
    }

    // 3. Run runtime constraints if present (unless upstream-crash)
    if constexpr (RuntimeConstraintVerifier<OpClass>::kSupported) {
      result.has_runtime_constraints = true;
      if (divergence_kind != "upstream-crash") {
        mlir::ScopedDiagnosticHandler handler(&ctx, [&](mlir::Diagnostic& d) {
          if (!result.runtime_diag.empty()) result.runtime_diag += "; ";
          result.runtime_diag += d.str();
          return mlir::success();
        });
        mlir::LogicalResult runtime_res =
            RuntimeConstraintVerifier<OpClass>::Verify(raw_op);
        result.runtime_ok = mlir::succeeded(runtime_res);
      } else {
        result.runtime_ok = true;
      }
    } else {
      result.has_runtime_constraints = false;
      result.runtime_ok = true;
    }

    return result;
  }
};

template <typename OpClass, auto VerifyFn, typename DialectClass = void>
std::unique_ptr<OpRunner> MakeOpRunner() {
  return std::make_unique<OpRunnerImpl<OpClass, VerifyFn, DialectClass>>();
}

// Parses and runs the differential test harness across corpus entries.
int RunDiffHarness(int argc, char** argv, const OpDispatcherMap& dispatchers);

}  // namespace clover::testing

#endif  // CLOVER_TESTING_DIFFERENTIAL_DIFF_HARNESS_H_
