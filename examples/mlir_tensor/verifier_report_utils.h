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

// Helpers for `tensor-clover-opt`'s JSONL verifier mismatch reports.

#ifndef CLOVER_EXAMPLES_MLIR_TENSOR_VERIFIER_REPORT_UTILS_H_
#define CLOVER_EXAMPLES_MLIR_TENSOR_VERIFIER_REPORT_UTILS_H_

#include <string>

#include "llvm/ADT/StringRef.h"

namespace mlir::tensor {

// Returns `diag` with whitespace/newline runs collapsed to single spaces and
// every run of decimal digits masked as `#`, matching the `normalized_diag`
// contract documented on `clover.testing.graph_fuzzer.runner.MismatchKey`.
// Masking keeps diagnostics that differ only in shapes, bitwidths, or SSA
// numbering from producing distinct dedup keys.
std::string NormalizeDiagnostic(llvm::StringRef diag);

}  // namespace mlir::tensor

#endif  // CLOVER_EXAMPLES_MLIR_TENSOR_VERIFIER_REPORT_UTILS_H_
