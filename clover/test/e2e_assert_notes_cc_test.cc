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
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/Support/Casting.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LogicalResult.h"
#include "clover/test/e2e_mlir_ops.h"
#include "clover/test/e2e_mlir_ops_verifiers_assert_notes.h"

namespace mlir::test {
namespace {

using ::testing::HasSubstr;

struct CapturedNote {
  std::string filename;
  unsigned line = 0;
  unsigned col = 0;
  std::string message;
};

struct CapturedError {
  bool succeeded = false;
  std::string message;
  std::vector<CapturedNote> notes;
};

class E2eAssertNotesTest : public ::testing::Test {
 protected:
  void SetUp() override { context_.getOrLoadDialect<TestDialect>(); }

  CapturedError RunMessagesVerifier(bool flag, uint32_t mode) {
    mlir::OpBuilder builder(&context_);
    mlir::OwningOpRef<MessagesOp> op =
        MessagesOp::create(builder, builder.getUnknownLoc(), flag, mode);

    CapturedError captured;
    mlir::ScopedDiagnosticHandler handler(&context_, [&](mlir::Diagnostic& d) {
      captured.message = d.str();
      for (const mlir::Diagnostic& note : d.getNotes()) {
        if (auto loc =
                llvm::dyn_cast<mlir::FileLineColLoc>(note.getLocation())) {
          CapturedNote cn;
          cn.filename = loc.getFilename().str();
          cn.line = loc.getLine();
          cn.col = loc.getColumn();
          cn.message = note.str();
          captured.notes.push_back(cn);
        }
      }
      return mlir::success();
    });

    captured.succeeded = mlir::succeeded(verify_test_MessagesOp(op.get()));
    return captured;
  }

  mlir::MLIRContext context_;
};

TEST_F(E2eAssertNotesTest, PassingVerifierEmitsNoDiagnostics) {
  CapturedError err = RunMessagesVerifier(/*flag=*/false, /*mode=*/0);
  EXPECT_TRUE(err.succeeded);
  EXPECT_TRUE(err.message.empty());
  EXPECT_TRUE(err.notes.empty());
}

TEST_F(E2eAssertNotesTest, AttachesFileLineColAndSnippetAcrossMessageForms) {
  // Mode 1: plain string literal containing literal braces (`{braces} }{`).
  CapturedError err1 = RunMessagesVerifier(/*flag=*/false, /*mode=*/1);
  EXPECT_FALSE(err1.succeeded);
  EXPECT_THAT(err1.message, HasSubstr("literal {braces} }{"));
  ASSERT_EQ(err1.notes.size(), 1);
  EXPECT_EQ(err1.notes[0].filename, "e2e_ops.clover");
  EXPECT_GT(err1.notes[0].line, 0u);
  EXPECT_EQ(err1.notes[0].col, 4u);
  EXPECT_EQ(err1.notes[0].message,
            "assert self.mode != 1, 'literal {braces} }{'");

  // Mode 2: compile-time f-string with quotes and escaped braces.
  CapturedError err2 = RunMessagesVerifier(/*flag=*/false, /*mode=*/2);
  EXPECT_FALSE(err2.succeeded);
  EXPECT_THAT(err2.message, HasSubstr("comptime {escaped}"));
  ASSERT_EQ(err2.notes.size(), 1);
  EXPECT_EQ(err2.notes[0].filename, "e2e_ops.clover");
  EXPECT_GT(err2.notes[0].line, err1.notes[0].line);
  EXPECT_EQ(err2.notes[0].col, 4u);
  EXPECT_THAT(err2.notes[0].message, HasSubstr("assert self.mode != 2,"));

  // Mode 3: runtime clover.format streaming into emitOpError().
  CapturedError err3 = RunMessagesVerifier(/*flag=*/true, /*mode=*/3);
  EXPECT_FALSE(err3.succeeded);
  EXPECT_THAT(err3.message, HasSubstr("runtime {escaped} 3 True 3 }"));
  ASSERT_EQ(err3.notes.size(), 1);
  EXPECT_EQ(err3.notes[0].filename, "e2e_ops.clover");
  EXPECT_GT(err3.notes[0].line, err2.notes[0].line);
  EXPECT_EQ(err3.notes[0].col, 4u);
  EXPECT_THAT(err3.notes[0].message, HasSubstr("assert (self.mode != 3),"));

  // Mode 4: runtime std::string variable passed to emitOpError(msg).
  CapturedError err4 = RunMessagesVerifier(/*flag=*/false, /*mode=*/4);
  EXPECT_FALSE(err4.succeeded);
  EXPECT_THAT(err4.message, HasSubstr("nested 4"));
  ASSERT_EQ(err4.notes.size(), 1);
  EXPECT_EQ(err4.notes[0].filename, "e2e_ops.clover");
  EXPECT_GT(err4.notes[0].line, err3.notes[0].line);
  EXPECT_EQ(err4.notes[0].col, 6u);
  EXPECT_EQ(err4.notes[0].message, "assert msg != 'nested 4', msg");
}

TEST_F(E2eAssertNotesTest, AttachesNoteFromFailureOrHelper) {
  // Mode 5: assert inside a FailureOr<int64_t> helper (`return failure();`).
  CapturedError err = RunMessagesVerifier(/*flag=*/false, /*mode=*/5);
  EXPECT_FALSE(err.succeeded);
  EXPECT_THAT(err.message, HasSubstr("helper rejected mode 5"));
  ASSERT_EQ(err.notes.size(), 1);
  EXPECT_EQ(err.notes[0].filename, "e2e_ops.clover");
  EXPECT_GT(err.notes[0].line, 0u);
  EXPECT_EQ(err.notes[0].col, 2u);
  EXPECT_EQ(err.notes[0].message,
            "assert mode != 5, f'helper rejected mode {mode}'");
}

}  // namespace
}  // namespace mlir::test
