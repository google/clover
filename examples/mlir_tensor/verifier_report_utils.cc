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

#include "examples/mlir_tensor/verifier_report_utils.h"

#include <string>

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::tensor {

std::string NormalizeDiagnostic(llvm::StringRef diag) {
  std::string out;
  out.reserve(diag.size());
  bool pending_space = false;
  bool in_digits = false;
  for (const char c : diag) {
    if (llvm::isSpace(c)) {
      pending_space = !out.empty();
      in_digits = false;
      continue;
    }
    if (pending_space) {
      out += ' ';
      pending_space = false;
    }
    const bool is_digit = llvm::isDigit(c);
    if (!is_digit) {
      out += c;
    } else if (!in_digits) {
      out += '#';
    }
    in_digits = is_digit;
  }
  return out;
}

}  // namespace mlir::tensor
