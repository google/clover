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

// Lightweight MLIR optimizer driver and differential verifier runner for the
// upstream `tensor` dialect Clover example.

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Mutex.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "examples/mlir_tensor/tensor_verifiers.h"
#include "examples/mlir_tensor/verifier_report_utils.h"

namespace mlir::tensor {
namespace {

// Selects which verifier(s) `--clover-verify-tensor` executes on the four
// Clover-verified `tensor` ops (`bitcast`, `cast`, `concat`, `reshape`).
enum class VerifierMode {
  // Run only upstream `mlir::verify` (default).
  kExisting,
  // Run Clover-generated verifiers on covered ops and `mlir::verify` on others.
  kClover,
  // Run both and fail the pass immediately with diagnostics on any mismatch.
  kCompare,
  // Run both, return upstream's result, and log unique mismatches to JSONL.
  kReport,
};

// Numeric values match `clover.testing.graph_fuzzer.runner.MismatchKind`.
constexpr int kMismatchHandwrittenOkCloverErr = 1;
constexpr int kMismatchHandwrittenErrCloverOk = 2;

llvm::cl::opt<std::string>& CloverVerifierModeFlag() {
  static llvm::cl::opt<std::string> flag(
      "clover-verifier-mode",
      llvm::cl::desc(
          "Clover verifier mode: existing, clover, compare, or report"),
      llvm::cl::init(""));
  return flag;
}

struct ReportState {
  llvm::sys::Mutex mutex;
  // Keyed by (op_name, kind, normalized_diag, clover_spec_loc).
  std::set<std::tuple<std::string, int, std::string, std::string>>
      seen_mismatches;
};

// Meyers-style function-local singleton intentionally heap-allocated and never
// destroyed so static destruction order cannot race at process exit.
ReportState& GetReportState() {
  static auto* state = new ReportState();
  return *state;
}

std::optional<VerifierMode> ResolveVerifierMode(std::string& error_out) {
  std::string raw_mode = CloverVerifierModeFlag().getValue();
  if (raw_mode.empty()) {
    if (const char* env_mode = std::getenv("TENSOR_CLOVER_VERIFIER_MODE");
        env_mode != nullptr && env_mode[0] != '\0') {
      raw_mode = env_mode;
    }
  }
  if (raw_mode.empty() || raw_mode == "existing") {
    return VerifierMode::kExisting;
  }
  if (raw_mode == "clover") {
    return VerifierMode::kClover;
  }
  if (raw_mode == "compare") {
    return VerifierMode::kCompare;
  }
  if (raw_mode == "report") {
    return VerifierMode::kReport;
  }
  error_out = "Invalid clover verifier mode: '" + raw_mode +
              "'. Expected 'existing', 'clover', 'compare', or 'report'.";
  return std::nullopt;
}

std::string ResolveReportDir() {
  if (const char* dir = std::getenv("CLOVER_VERIFIER_REPORT_DIR");
      dir != nullptr && dir[0] != '\0') {
    return dir;
  }
  if (const char* dir = std::getenv("TEST_UNDECLARED_OUTPUTS_DIR");
      dir != nullptr && dir[0] != '\0') {
    return dir;
  }
  return "";
}

bool WriteAll(const int fd, llvm::StringRef data) {
  size_t offset = 0;
  while (offset < data.size()) {
    const ssize_t written =
        ::write(fd, data.data() + offset, data.size() - offset);
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (written == 0) {
      return false;
    }
    offset += static_cast<size_t>(written);
  }
  return true;
}

struct CloverDiagInfo {
  std::string message;
  std::string spec_loc;
};

template <typename Fn>
LogicalResult RunCloverCapturingDiagnostics(Operation* op, Fn&& clover_fn,
                                            CloverDiagInfo& out) {
  const uint64_t caller_tid = llvm::get_threadid();
  ScopedDiagnosticHandler handler(
      op->getContext(), [&](Diagnostic& diag) -> LogicalResult {
        if (llvm::get_threadid() != caller_tid) {
          return failure();
        }
        if (!out.message.empty()) {
          out.message += "; ";
        }
        out.message += diag.str();
        if (out.spec_loc.empty()) {
          for (const Diagnostic& note : diag.getNotes()) {
            if (auto file_loc =
                    llvm::dyn_cast<FileLineColLoc>(note.getLocation())) {
              llvm::StringRef filename = file_loc.getFilename().getValue();
              if (filename.ends_with(".clover")) {
                llvm::StringRef basename = llvm::sys::path::filename(filename);
                out.spec_loc =
                    (basename + ":" + llvm::Twine(file_loc.getLine()) + ":" +
                     llvm::Twine(file_loc.getColumn()))
                        .str();
                break;
              }
            }
          }
        }
        return success();
      });
  return clover_fn();
}

void RecordJsonlMismatch(llvm::StringRef op_name, int kind,
                         const CloverDiagInfo& clover,
                         llvm::StringRef handwritten_diag) {
  const std::string primary_diag = kind == kMismatchHandwrittenOkCloverErr
                                       ? clover.message
                                       : handwritten_diag.str();
  const std::string normalized_diag = NormalizeDiagnostic(primary_diag);
  const std::string op_name_str = op_name.str();

  ReportState& state = GetReportState();
  llvm::sys::ScopedLock lock(state.mutex);
  const auto [it, inserted] = state.seen_mismatches.emplace(
      op_name_str, kind, normalized_diag, clover.spec_loc);
  if (!inserted) {
    return;
  }

  // The report directory comes from the process environment, which cannot
  // change mid-run, so a missing directory keeps the key recorded to warn once
  // per unique mismatch. Open/write failures below may be transient, so they
  // erase the key to let a later occurrence retry.
  const std::string report_dir = ResolveReportDir();
  if (report_dir.empty()) {
    llvm::errs() << "[CloverVerify] Mismatch detected for " << op_name_str
                 << " in report mode, but neither CLOVER_VERIFIER_REPORT_DIR "
                    "nor TEST_UNDECLARED_OUTPUTS_DIR is set: "
                 << normalized_diag << "\n";
    return;
  }

  llvm::json::Object row;
  row["clover_spec_loc"] = clover.spec_loc;
  row["dialect"] = "tensor";
  row["kind"] = kind;
  row["normalized_diag"] = normalized_diag;
  row["op_name"] = op_name_str;
  std::string line =
      llvm::formatv("{0}\n", llvm::json::Value(std::move(row))).str();

  llvm::StringRef clean_dir = report_dir;
  while (clean_dir.size() > 1 && clean_dir.ends_with("/")) {
    clean_dir = clean_dir.drop_back();
  }
  std::string report_path = (clean_dir + "/clover_verifier_report." +
                             llvm::Twine(::getpid()) + ".jsonl")
                                .str();
  const int fd =
      ::open(report_path.c_str(),
             O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (fd < 0) {
    llvm::errs() << "[CloverVerify] Failed to open report file '" << report_path
                 << "': errno=" << errno << "\n";
    state.seen_mismatches.erase(it);
    return;
  }
  const bool write_ok = WriteAll(fd, line);
  const int write_errno = errno;
  const bool close_ok = (::close(fd) == 0);
  if (!write_ok || !close_ok) {
    llvm::errs() << "[CloverVerify] Failed to write report file '"
                 << report_path
                 << "': errno=" << (!write_ok ? write_errno : errno) << "\n";
    state.seen_mismatches.erase(it);
  }
}

template <typename Fn>
LogicalResult VerifyCloverOpWithMode(Operation* op, VerifierMode mode,
                                     Fn&& clover_fn) {
  switch (mode) {
    case VerifierMode::kExisting:
      return verify(op, /*verifyRecursively=*/false);
    case VerifierMode::kClover:
      return clover_fn();
    case VerifierMode::kCompare:
    case VerifierMode::kReport: {
      CloverDiagInfo clover;
      LogicalResult clover_res = RunCloverCapturingDiagnostics(
          op, std::forward<Fn>(clover_fn), clover);

      const uint64_t caller_tid = llvm::get_threadid();
      std::string handwritten_diag;
      LogicalResult upstream_res = failure();
      {
        ScopedDiagnosticHandler handler(
            op->getContext(), [&](Diagnostic& diag) -> LogicalResult {
              if (llvm::get_threadid() == caller_tid &&
                  diag.getSeverity() == DiagnosticSeverity::Error) {
                if (!handwritten_diag.empty()) {
                  handwritten_diag += "; ";
                }
                handwritten_diag += diag.str();
              }
              return failure();
            });
        upstream_res = verify(op, /*verifyRecursively=*/false);
      }

      if (succeeded(upstream_res) != succeeded(clover_res)) {
        const int kind = succeeded(upstream_res)
                             ? kMismatchHandwrittenOkCloverErr
                             : kMismatchHandwrittenErrCloverOk;
        if (mode == VerifierMode::kCompare) {
          InFlightDiagnostic err =
              op->emitOpError()
              << "[CloverVerify] Verifier mismatch: upstream verifier returned "
              << (succeeded(upstream_res) ? "success" : "failure")
              << ", clover verifier returned "
              << (succeeded(clover_res) ? "success" : "failure");
          if (!clover.message.empty()) {
            err << " (clover diagnostics: " << clover.message << ")";
          }
          return failure();
        }
        RecordJsonlMismatch(op->getName().getStringRef(), kind, clover,
                            handwritten_diag);
      }
      return upstream_res;
    }
  }
  return op->emitOpError("Unhandled Clover verifier mode");
}

class CloverVerifyTensorPass
    : public PassWrapper<CloverVerifyTensorPass, OperationPass<ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CloverVerifyTensorPass)

  llvm::StringRef getArgument() const override {
    return "clover-verify-tensor";
  }

  llvm::StringRef getDescription() const override {
    return "Verify tensor ops using Clover-generated and upstream verifiers";
  }

  void runOnOperation() override {
    std::string mode_error;
    std::optional<VerifierMode> mode = ResolveVerifierMode(mode_error);
    if (!mode.has_value()) {
      getOperation()->emitError() << mode_error;
      signalPassFailure();
      return;
    }

    bool any_failed = false;
    getOperation()->walk([&](Operation* op) {
      bool is_clover_op = true;
      LogicalResult res = llvm::TypeSwitch<Operation*, LogicalResult>(op)
                              .Case([&](BitcastOp bitcast_op) {
                                return VerifyCloverOpWithMode(op, *mode, [&]() {
                                  return verify_tensor_BitcastOp(bitcast_op);
                                });
                              })
                              .Case([&](CastOp cast_op) {
                                return VerifyCloverOpWithMode(op, *mode, [&]() {
                                  return verify_tensor_CastOp(cast_op);
                                });
                              })
                              .Case([&](ConcatOp concat_op) {
                                return VerifyCloverOpWithMode(op, *mode, [&]() {
                                  return verify_tensor_ConcatOp(concat_op);
                                });
                              })
                              .Case([&](ReshapeOp reshape_op) {
                                return VerifyCloverOpWithMode(op, *mode, [&]() {
                                  return verify_tensor_ReshapeOp(reshape_op);
                                });
                              })
                              .Default([&](Operation*) {
                                is_clover_op = false;
                                return success();
                              });

      if (is_clover_op) {
        if (failed(res)) {
          any_failed = true;
        }
      } else if (*mode == VerifierMode::kClover) {
        if (failed(verify(op, /*verifyRecursively=*/false))) {
          any_failed = true;
        }
      }
    });

    if (!any_failed && *mode != VerifierMode::kClover) {
      if (failed(verify(getOperation()))) {
        any_failed = true;
      }
    }

    if (any_failed) {
      signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace mlir::tensor

int main(int argc, char** argv) {
  mlir::registerTransformsPasses();
  mlir::PassRegistration<mlir::tensor::CloverVerifyTensorPass>();
  // Force registration of --clover-verifier-mode before MlirOptMain parses
  // CLI flags.
  (void)mlir::tensor::CloverVerifierModeFlag();

  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  mlir::quant::QuantDialect, mlir::tensor::TensorDialect>();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "MLIR tensor dialect Clover verifier driver\n", registry));
}
