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

#include "clover/testing/differential/diff_harness.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/base/no_destructor.h"
#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LogicalResult.h"

ABSL_FLAG(std::string, corpus_file, "",
          "Path to JSONL differential test corpus.");
ABSL_FLAG(std::string, result_json, "",
          "Optional path to write per-record JSON outcomes.");

namespace clover::testing {
namespace {

struct DummyOpWithoutRuntimeConstraints {
  mlir::Operation* getOperation() { return nullptr; }
};

struct DummyOpWithRuntimeConstraints {
  mlir::Operation* getOperation() { return nullptr; }
};

}  // namespace

template <>
struct RuntimeConstraintVerifier<DummyOpWithRuntimeConstraints> {
  static constexpr bool kSupported = true;
  static mlir::LogicalResult Verify(mlir::Operation*) {
    return mlir::success();
  }
};

namespace {

static_assert(
    !RuntimeConstraintVerifier<DummyOpWithoutRuntimeConstraints>::kSupported);
static_assert(
    RuntimeConstraintVerifier<DummyOpWithRuntimeConstraints>::kSupported);

struct TestCase {
  std::string case_id;
  std::string clover_op_name;
  std::string divergence_kind;
  std::string expected_substr;
  std::string upstream_expected_substr;
  std::string mlir_module;
  std::string mlir_op_name;
  std::string mode;
  int64_t assert_index = -1;
  bool is_seed = false;
};

struct RecordOutcome {
  std::string case_id;
  std::string clover_op_name;
  std::string mode;
  std::string divergence_kind;
  int64_t assert_index = -1;
  bool is_seed = false;
  bool clover_ok = false;
  bool upstream_ok = false;
  bool runtime_ok = false;
  std::string clover_diag;
  std::string upstream_diag;
  std::string runtime_diag;
  std::string failed_check;
};

// Global reference to active dispatchers during test execution.
const OpDispatcherMap* g_dispatchers = nullptr;
std::vector<TestCase> g_test_cases;
absl::NoDestructor<std::string> g_result_json_path;

TEST(GenericDiffHarness, RunCorpus) {
  if (g_dispatchers == nullptr) {
    std::cerr << "Error: No dispatchers registered.\n";
    std::exit(2);
  }
  if (g_test_cases.empty()) {
    std::cerr << "Error: Corpus is empty!\n";
    std::exit(2);
  }

  mlir::MLIRContext ctx(mlir::MLIRContext::Threading::DISABLED);
  ctx.loadDialect<mlir::func::FuncDialect, mlir::arith::ArithDialect,
                  mlir::quant::QuantDialect>();
  for (const auto& [name, runner] : *g_dispatchers) {
    runner->RegisterDialect(ctx);
  }
  ctx.allowUnregisteredDialects();

  int total_valid = 0;
  int total_single_fault = 0;
  int total_dual_fault = 0;
  std::vector<RecordOutcome> outcomes;
  outcomes.reserve(g_test_cases.size());

  for (const auto& entry : g_test_cases) {
    SCOPED_TRACE(absl::StrCat("Case: ", entry.case_id, " (",
                              entry.clover_op_name, ", mode: ", entry.mode,
                              ")"));

    auto runner_it = g_dispatchers->find(entry.clover_op_name);
    if (runner_it == g_dispatchers->end()) {
      std::cerr << "Error: No runner registered for op: "
                << entry.clover_op_name << "\n";
      std::exit(2);
    }

    mlir::ParserConfig config(&ctx, /*verifyAfterParse=*/false);
    auto module =
        mlir::parseSourceString<mlir::ModuleOp>(entry.mlir_module, config);
    if (!module) {
      std::cerr << "Error: Failed to parse MLIR module for case "
                << entry.case_id << ":\n"
                << entry.mlir_module << "\n";
      std::exit(2);
    }

    mlir::Operation* target_op = nullptr;
    module->walk([&](mlir::Operation* op) {
      if (op->getName().getStringRef() == entry.mlir_op_name) {
        target_op = op;
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    });
    if (target_op == nullptr) {
      std::cerr << "Error: Op " << entry.mlir_op_name
                << " not found in module for case " << entry.case_id << "\n";
      std::exit(2);
    }

    RunResult res =
        runner_it->second->Run(target_op, ctx, entry.divergence_kind);

    RecordOutcome outcome;
    outcome.case_id = entry.case_id;
    outcome.clover_op_name = entry.clover_op_name;
    outcome.mode = entry.mode;
    outcome.divergence_kind = entry.divergence_kind;
    outcome.assert_index = entry.assert_index;
    outcome.is_seed = entry.is_seed;
    outcome.clover_ok = res.clover_ok;
    outcome.upstream_ok = res.upstream_ok;
    outcome.runtime_ok = res.runtime_ok;
    outcome.clover_diag = res.clover_diag;
    outcome.upstream_diag = res.upstream_diag;
    outcome.runtime_diag = res.runtime_diag;

    if (entry.mode == "valid") {
      ++total_valid;
      if (!res.clover_ok) {
        outcome.failed_check = "clover_rejected_valid";
      } else if (entry.divergence_kind != "upstream-quirk" &&
                 entry.divergence_kind != "upstream-crash" &&
                 !(res.upstream_ok && res.runtime_ok)) {
        outcome.failed_check = "upstream_disagreement_on_valid";
      }

      EXPECT_TRUE(res.clover_ok)
          << "Clover rejected valid configuration. Diagnostic: "
          << res.clover_diag;
      if (entry.divergence_kind != "upstream-quirk" &&
          entry.divergence_kind != "upstream-crash") {
        EXPECT_TRUE(res.upstream_ok)
            << "Upstream rejected valid configuration. Diagnostic: "
            << res.upstream_diag;
        EXPECT_TRUE(res.runtime_ok)
            << "Runtime constraints rejected valid configuration. Diagnostic: "
            << res.runtime_diag;
      }
    } else if (entry.mode == "single_fault" || entry.mode == "dual_fault") {
      if (entry.mode == "single_fault") {
        ++total_single_fault;
      } else {
        ++total_dual_fault;
      }

      bool upstream_rejected = !(res.upstream_ok && res.runtime_ok);
      if (res.clover_ok && upstream_rejected) {
        outcome.failed_check = "clover_accepted_upstream_rejected_fault";
      } else if (res.clover_ok && !upstream_rejected) {
        outcome.failed_check = "clover_accepted_clover_only_fault";
      } else if (entry.divergence_kind == "stricter-than-upstream" &&
                 entry.mode == "single_fault" && upstream_rejected) {
        outcome.failed_check = "contradictory_stricter_than_upstream_marker";
      } else if ((entry.divergence_kind.empty() ||
                  entry.divergence_kind == "truncated-diagnostic" ||
                  entry.divergence_kind == "runtime-constraint") &&
                 !upstream_rejected) {
        outcome.failed_check = "upstream_accepted_expected_fault";
      } else if (!entry.expected_substr.empty() &&
                 res.clover_diag.find(entry.expected_substr) ==
                     std::string::npos) {
        outcome.failed_check = "clover_diagnostic_substring_mismatch";
      } else if (!entry.upstream_expected_substr.empty() &&
                 (entry.divergence_kind.empty() ||
                  entry.divergence_kind == "truncated-diagnostic") &&
                 res.upstream_diag.find(entry.upstream_expected_substr) ==
                     std::string::npos) {
        outcome.failed_check = "upstream_diagnostic_substring_mismatch";
      } else if (!entry.upstream_expected_substr.empty() &&
                 entry.divergence_kind == "runtime-constraint") {
        std::string combined_diag = res.upstream_diag + "; " + res.runtime_diag;
        if (combined_diag.find(entry.upstream_expected_substr) ==
            std::string::npos) {
          outcome.failed_check = "upstream_diagnostic_substring_mismatch";
        }
      }

      EXPECT_FALSE(res.clover_ok)
          << "Clover unexpectedly accepted invalid configuration!";
      if (!entry.expected_substr.empty()) {
        EXPECT_THAT(res.clover_diag,
                    ::testing::HasSubstr(entry.expected_substr));
      }

      if (entry.divergence_kind.empty() ||
          entry.divergence_kind == "truncated-diagnostic") {
        EXPECT_FALSE(res.upstream_ok)
            << "Upstream unexpectedly accepted single-fault configuration!";
        if (!entry.upstream_expected_substr.empty()) {
          EXPECT_THAT(res.upstream_diag,
                      ::testing::HasSubstr(entry.upstream_expected_substr));
        }
      } else if (entry.divergence_kind == "runtime-constraint") {
        EXPECT_FALSE(res.upstream_ok && res.runtime_ok)
            << "Neither upstream verify nor runtime constraints "
               "rejected invalid configuration!";
        std::string combined_diag = res.upstream_diag + "; " + res.runtime_diag;
        if (!entry.upstream_expected_substr.empty()) {
          EXPECT_THAT(combined_diag,
                      ::testing::HasSubstr(entry.upstream_expected_substr));
        }
      } else if (entry.divergence_kind == "stricter-than-upstream") {
        if (entry.mode == "single_fault") {
          EXPECT_TRUE(res.upstream_ok && res.runtime_ok)
              << "Assertion marked 'stricter-than-upstream' was rejected by "
                 "upstream "
                 "in its own single-fault record! Upstream diag: "
              << res.upstream_diag << " Runtime diag: " << res.runtime_diag;
        }
      } else if (entry.divergence_kind == "kernel-derived") {
        // Clover rejects with expected_substr; upstream outcome is allowed to
        // pass or fail.
      } else if (entry.divergence_kind == "upstream-quirk" ||
                 entry.divergence_kind == "upstream-crash") {
        // Upstream quirks / crashes: Clover verifier rejection verified above.
      }
    } else {
      std::cerr << "Error: Unknown test mode: " << entry.mode << " for case "
                << entry.case_id << "\n";
      std::exit(2);
    }

    outcomes.push_back(std::move(outcome));
  }

  if (!g_result_json_path->empty()) {
    std::ofstream out(*g_result_json_path);
    if (!out.is_open()) {
      std::cerr << "Error: Cannot open result_json file for writing: "
                << *g_result_json_path << "\n";
      std::exit(2);
    }
    llvm::json::Array arr;
    for (const auto& r : outcomes) {
      llvm::json::Object obj;
      obj["case_id"] = r.case_id;
      obj["clover_op_name"] = r.clover_op_name;
      obj["mode"] = r.mode;
      obj["divergence_kind"] = r.divergence_kind;
      if (r.assert_index >= 0) {
        obj["assert_index"] = r.assert_index;
      } else {
        obj["assert_index"] = nullptr;
      }
      obj["is_seed"] = r.is_seed;
      obj["clover_ok"] = r.clover_ok;
      obj["upstream_ok"] = r.upstream_ok;
      obj["runtime_ok"] = r.runtime_ok;
      obj["clover_diag"] = r.clover_diag;
      obj["upstream_diag"] = r.upstream_diag;
      obj["runtime_diag"] = r.runtime_diag;
      obj["failed_check"] = r.failed_check;
      arr.push_back(std::move(obj));
    }
    out << llvm::formatv("{0:2}\n", llvm::json::Value(std::move(arr))).str();
  }

  std::cout << "[----------] Generic Diff Harness: " << total_valid
            << " valid, " << total_single_fault << " single-fault, "
            << total_dual_fault << " dual-fault cases verified across "
            << g_dispatchers->size() << " operations.\n";
}

}  // namespace

int RunDiffHarness(int argc, char** argv, const OpDispatcherMap& dispatchers) {
  absl::ParseCommandLine(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);

  std::string corpus_path = absl::GetFlag(FLAGS_corpus_file);
  if (corpus_path.empty()) {
    for (int i = 1; i < argc; ++i) {
      absl::string_view arg(argv[i]);
      if (absl::StartsWith(arg, "--corpus_file=")) {
        corpus_path = std::string(arg.substr(14));
        break;
      }
    }
  }

  if (corpus_path.empty()) {
    std::cerr << "Error: --corpus_file must be specified.\n";
    std::exit(2);
  }

  std::string result_json_path = absl::GetFlag(FLAGS_result_json);
  if (result_json_path.empty()) {
    for (int i = 1; i < argc; ++i) {
      absl::string_view arg(argv[i]);
      if (absl::StartsWith(arg, "--result_json=")) {
        result_json_path = std::string(arg.substr(14));
        break;
      }
    }
  }
  *g_result_json_path = result_json_path;

  std::ifstream file(corpus_path);
  if (!file.is_open()) {
    std::cerr << "Error: Cannot open corpus file: " << corpus_path << "\n";
    std::exit(2);
  }

  g_test_cases.clear();
  std::string line;
  int line_no = 0;
  while (std::getline(file, line)) {
    ++line_no;
    if (line.empty()) continue;
    auto parsed = llvm::json::parse(line);
    if (!parsed) {
      std::cerr << "Error parsing JSON line " << line_no << " in "
                << corpus_path << "\n";
      std::exit(2);
    }
    auto* obj = parsed->getAsObject();
    if (!obj) continue;

    TestCase tc;
    tc.case_id = obj->getString("case_id").value_or("").str();
    tc.clover_op_name = obj->getString("clover_op_name").value_or("").str();
    tc.divergence_kind = obj->getString("divergence_kind").value_or("").str();
    tc.expected_substr = obj->getString("expected_substr").value_or("").str();
    tc.upstream_expected_substr =
        obj->getString("upstream_expected_substr").value_or("").str();
    if (tc.upstream_expected_substr.empty()) {
      tc.upstream_expected_substr = tc.expected_substr;
    }
    tc.mlir_module = obj->getString("mlir_module").value_or("").str();
    tc.mlir_op_name = obj->getString("mlir_op_name").value_or("").str();
    tc.mode = obj->getString("mode").value_or("").str();
    tc.assert_index = obj->getInteger("assert_index").value_or(-1);
    tc.is_seed = obj->getBoolean("is_seed").value_or(false);
    g_test_cases.push_back(std::move(tc));
  }

  if (g_test_cases.empty()) {
    std::cerr << "Error: Corpus is empty: " << corpus_path << "\n";
    std::exit(2);
  }

  g_dispatchers = &dispatchers;
  return RUN_ALL_TESTS();
}

}  // namespace clover::testing
