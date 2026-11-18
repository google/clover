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

// Unit tests for `mutation_hook.h`, covering `CLOVER_SKIP_ASSERT` environment
// parsing, single `.` / `_` dialect-prefix matching, and malformed entries for
// C++ differential mutation testing.

#include "clover/testing/differential/mutation_hook.h"

#include <cstdlib>
#include <optional>
#include <string>

#include "gtest/gtest.h"

namespace clover::testing {
namespace {

class ScopedSkipAssertEnv {
 public:
  explicit ScopedSkipAssertEnv(std::optional<std::string> value) {
    if (const char* prev = std::getenv("CLOVER_SKIP_ASSERT")) {
      prev_ = prev;
    }
    if (value.has_value()) {
      setenv("CLOVER_SKIP_ASSERT", value->c_str(), /*overwrite=*/1);
    } else {
      unsetenv("CLOVER_SKIP_ASSERT");
    }
  }

  ~ScopedSkipAssertEnv() {
    if (prev_.has_value()) {
      setenv("CLOVER_SKIP_ASSERT", prev_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv("CLOVER_SKIP_ASSERT");
    }
  }

 private:
  std::optional<std::string> prev_;
};

TEST(MutationHookTest, UnsetAndEmptyEnvReturnFalse) {
  {
    ScopedSkipAssertEnv env(std::nullopt);
    EXPECT_FALSE(ShouldSkipAssert("tfl.PadOp", 0));
  }
  {
    ScopedSkipAssertEnv env("");
    EXPECT_FALSE(ShouldSkipAssert("tfl.PadOp", 0));
  }
  {
    ScopedSkipAssertEnv env("   ");
    EXPECT_FALSE(ShouldSkipAssert("tfl.PadOp", 0));
  }
}

TEST(MutationHookTest, ExactOpAndSiteMatch) {
  ScopedSkipAssertEnv env("tfl.PadOp:2");
  EXPECT_TRUE(ShouldSkipAssert("tfl.PadOp", 2));
  EXPECT_FALSE(ShouldSkipAssert("tfl.PadOp", 0));
  EXPECT_FALSE(ShouldSkipAssert("tfl.PadOp", 20));
  EXPECT_FALSE(ShouldSkipAssert("tfl.ReshapeOp", 2));
}

TEST(MutationHookTest, StripsSingleDialectOrUnderscorePrefix) {
  {
    ScopedSkipAssertEnv env("PadOp:1");
    EXPECT_TRUE(ShouldSkipAssert("tfl.PadOp", 1));
    EXPECT_TRUE(ShouldSkipAssert("tfl_PadOp", 1));
    EXPECT_TRUE(ShouldSkipAssert("test.PadOp", 1));
  }
  {
    ScopedSkipAssertEnv env("tfl.PadOp:1");
    EXPECT_TRUE(ShouldSkipAssert("PadOp", 1));
    EXPECT_FALSE(ShouldSkipAssert("test.PadOp", 1));
    EXPECT_FALSE(ShouldSkipAssert("tfl_PadOp", 1));
  }
  {
    ScopedSkipAssertEnv env("tfl_PadOp:1");
    EXPECT_TRUE(ShouldSkipAssert("PadOp", 1));
    EXPECT_FALSE(ShouldSkipAssert("test_PadOp", 1));
  }
}

TEST(MutationHookTest, HandlesMultipleEntriesWhitespaceAndMalformedItems) {
  ScopedSkipAssertEnv env(
      ", missing_colon , :0 , bad:abc , tfl.PadOp : 0 , test.AlignOp:3 ,");
  EXPECT_TRUE(ShouldSkipAssert("tfl.PadOp", 0));
  EXPECT_TRUE(ShouldSkipAssert("test.AlignOp", 3));
  EXPECT_FALSE(ShouldSkipAssert("tfl.PadOp", 1));
  EXPECT_FALSE(ShouldSkipAssert("missing_colon", 0));
  EXPECT_FALSE(ShouldSkipAssert("tfl.", 0));
}

TEST(MutationHookTest, RejectsEmptyOpAndNegativeSite) {
  ScopedSkipAssertEnv env("tfl.PadOp:-1,PadOp:0,:0");
  EXPECT_FALSE(ShouldSkipAssert("", 0));
  EXPECT_FALSE(ShouldSkipAssert("tfl.PadOp", -1));
  EXPECT_TRUE(ShouldSkipAssert("tfl.PadOp", 0));
}

}  // namespace
}  // namespace clover::testing
