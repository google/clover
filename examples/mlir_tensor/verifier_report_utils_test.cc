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

#include "gtest/gtest.h"

namespace mlir::tensor {
namespace {

TEST(NormalizeDiagnosticTest, EmptyStaysEmpty) {
  EXPECT_EQ(NormalizeDiagnostic(""), "");
  EXPECT_EQ(NormalizeDiagnostic(" \n\t "), "");
}

TEST(NormalizeDiagnosticTest, CollapsesAndTrimsWhitespace) {
  EXPECT_EQ(NormalizeDiagnostic("  'tensor.cast'\n  op   is\tbad \n"),
            "'tensor.cast' op is bad");
}

TEST(NormalizeDiagnosticTest, MasksEachDigitRunOnce) {
  EXPECT_EQ(NormalizeDiagnostic("'tensor<2x3xi128>' and 'tensor<12xf128>'"),
            "'tensor<#x#xi#>' and 'tensor<#xf#>'");
  EXPECT_EQ(NormalizeDiagnostic("%0 = dim(-1) at 007"), "%# = dim(-#) at #");
}

TEST(NormalizeDiagnosticTest, DigitRunsSplitByWhitespaceMaskSeparately) {
  EXPECT_EQ(NormalizeDiagnostic("1 2\n3"), "# # #");
}

TEST(NormalizeDiagnosticTest, ShapeOnlyDifferencesNormalizeEqually) {
  EXPECT_EQ(
      NormalizeDiagnostic("'tensor<2xi128>' and 'tensor<2xf128>' mismatch"),
      NormalizeDiagnostic("'tensor<3xi64>' and 'tensor<3xf64>'  mismatch"));
}

}  // namespace
}  // namespace mlir::tensor
