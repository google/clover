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

// TableGen driver that dumps every record in a .td file as JSON.
//
// This is equivalent to `llvm-tblgen -dump-json`, but emits JSON
// unconditionally and links only the TableGen library, so Clover doesn't need
// visibility into `llvm-tblgen` itself. The standard TableGen options (input
// file, `-I` include directories, `-o` output file, etc.) are provided by
// `llvm::TableGenMain`.

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/Main.h"
#include "llvm/TableGen/Record.h"

namespace {

// Writes all of `records` to `os` as JSON. Returns false (i.e., no error).
bool CloverTableGenMain(llvm::raw_ostream& os,
                        const llvm::RecordKeeper& records) {
  llvm::EmitJSON(records, os);
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  llvm::InitLLVM init_llvm(argc, argv);
  llvm::cl::ParseCommandLineOptions(argc, argv);
  return llvm::TableGenMain(argv[0], &CloverTableGenMain);
}
