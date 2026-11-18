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

#ifndef CLOVER_TESTING_DIFFERENTIAL_MUTATION_HOOK_H_
#define CLOVER_TESTING_DIFFERENTIAL_MUTATION_HOOK_H_

// Runtime assertion-skipping hook for C++ differential mutation testing.
//
// Mutable C++ verifiers (`emit_mutation_hooks = True`) include this test-only
// header so each generated assertion guard can call `ShouldSkipAssert` in one
// line instead of inlining `CLOVER_SKIP_ASSERT` parsing into every `.cc` file,
// while shipped verifiers (`emit_mutation_hooks = False`) omit it entirely.

#include <cstdlib>

#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"

namespace clover::testing {

// Returns true when `CLOVER_SKIP_ASSERT` enables skipping `op:site`.
//
// `CLOVER_SKIP_ASSERT` holds comma-separated `<op>:<site>` entries. `<op>`
// matches `op` verbatim, or with the first `.` or `_` dialect/verifier prefix
// stripped from either side.
inline bool ShouldSkipAssert(absl::string_view op, int site) {
  if (op.empty() || site < 0) {
    return false;
  }
  const char* skip_env = std::getenv("CLOVER_SKIP_ASSERT");
  if (skip_env == nullptr || *skip_env == '\0') {
    return false;
  }

  for (absl::string_view raw_item :
       absl::StrSplit(skip_env, ',', absl::SkipEmpty())) {
    absl::string_view item = absl::StripAsciiWhitespace(raw_item);
    auto colon = item.rfind(':');
    if (colon == absl::string_view::npos) {
      continue;
    }

    absl::string_view item_op =
        absl::StripAsciiWhitespace(item.substr(0, colon));
    absl::string_view item_idx =
        absl::StripAsciiWhitespace(item.substr(colon + 1));
    int parsed_site = -1;
    if (item_op.empty() || !absl::SimpleAtoi(item_idx, &parsed_site) ||
        parsed_site != site) {
      continue;
    }

    if (item_op == op) {
      return true;
    }
    auto op_dot = op.find('.');
    if (op_dot != absl::string_view::npos && op.substr(op_dot + 1) == item_op) {
      return true;
    }
    auto op_us = op.find('_');
    if (op_us != absl::string_view::npos && op.substr(op_us + 1) == item_op) {
      return true;
    }
    auto item_dot = item_op.find('.');
    if (item_dot != absl::string_view::npos &&
        item_op.substr(item_dot + 1) == op) {
      return true;
    }
    auto item_us = item_op.find('_');
    if (item_us != absl::string_view::npos &&
        item_op.substr(item_us + 1) == op) {
      return true;
    }
  }
  return false;
}

}  // namespace clover::testing

#endif  // CLOVER_TESTING_DIFFERENTIAL_MUTATION_HOOK_H_
