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

#ifdef CLOVER_DISPATCH_INC
#include CLOVER_DISPATCH_INC
#endif

int main(int argc, char** argv) {
  ::clover::testing::OpDispatcherMap dispatchers;
#ifdef CLOVER_DISPATCH_INC
  ::clover::testing::RegisterDialectOps(dispatchers);
#endif
  return ::clover::testing::RunDiffHarness(argc, argv, dispatchers);
}
