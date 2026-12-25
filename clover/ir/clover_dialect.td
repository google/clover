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

// IDFK

#ifndef CLOVER_DIALECT_TD
#define CLOVER_DIALECT_TD

include "mlir/IR/OpBase.td"

def Clover_Dialect : Dialect {
  let name = "clover";

  let summary = "Clover dialect";

  let description = [{
    Clover dialect is a dialect for representing MLIR operations bleh.
  }];

  let cppNamespace = "::mlir::clover";
  let hasConstantMaterializer = 1;
  let useDefaultTypePrinterParser = 1;
  let extraClassDeclaration = [{
    void registerTypes();
  }];
}

#endif // CLOVER_DIALECT_TD
