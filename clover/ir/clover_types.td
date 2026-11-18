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

#ifndef CLOVER_TYPES_TD
#define CLOVER_TYPES_TD

include "mlir/IR/OpBase.td"
include "clover/ir/clover_attrs.td"
include "clover/ir/clover_dialect.td"

class Clover_BaseType<string name, string typeMnemonic, list<Trait> traits = []> :
    TypeDef<Clover_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def Clover_ImportedMlirType : Clover_BaseType<"ImportedMlirType", "imported_mlir_type"> {
  let summary = "Imported MLIR type";
  let description = [{
    Represents a type imported from the MLIR.
  }];
  let mnemonic = "imported_mlir_type";
}

def Clover_StringType : Clover_BaseType<"String", "string"> {
  let summary = "Clover runtime string type";
  let description = [{
    Represents a dynamic string of characters in the Clover IR.
  }];
  let mnemonic = "string";
}

def Clover_Type : Clover_BaseType<"Type", "clover_type"> {
  let summary = "Clover runtime type";
  let parameters = (ins
    EnumParameter<Clover_RuntimeTypeKindEnum>:$kind,
    OptionalParameter<"ArrayAttr">:$sub_types
  );
  let mnemonic = "clover_type";
  let assemblyFormat = "`<` $kind (`,` $sub_types^)? `>`";
}

#endif // CLOVER_TYPES_TD
