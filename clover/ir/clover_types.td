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

def Clover_AttributeType : Clover_BaseType<"Attribute", "attribute"> {
  let summary = "Clover opaque MLIR attribute type";
  let description = [{
    Represents an MLIR attribute with C++ storage type `$storage_type` (for
    example, `!clover.attribute<::mlir::ElementsAttr>`).
  }];
  let parameters = (ins StringRefParameter<>:$storage_type);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def Clover_ImportedMlirType : Clover_BaseType<"ImportedMlir", "imported_mlir_type"> {
  let summary = "Imported MLIR type";
  let description = [{
    Represents a type imported from MLIR.
  }];
}

def Clover_ListType : Clover_BaseType<"List", "list"> {
  let summary = "Clover list type";
  let description = [{
    Represents a homogeneous list of elements of type `$element_type` (for
    example, `!clover.list<si64>` or `!clover.list<!clover.typeref<tensor>>`).
  }];
  let parameters = (ins "::mlir::Type":$element_type);
  let assemblyFormat = "`<` qualified($element_type) `>`";
}

// Named `CloverNoneType` in C++ so it does not shadow `::mlir::NoneType`
// inside `namespace mlir::clover`.
def Clover_NoneType : Clover_BaseType<"CloverNone", "none"> {
  let summary = "Clover none type";
  let description = [{
    Represents the absence of a value (`None`) in Clover IR.
  }];
}

def Clover_OptionalType : Clover_BaseType<"Optional", "optional"> {
  let summary = "Clover optional type";
  let description = [{
    Represents an optional value of type `$inner_type` (for example,
    `!clover.optional<!clover.list<si64>>`).
  }];
  let parameters = (ins "::mlir::Type":$inner_type);
  let assemblyFormat = "`<` qualified($inner_type) `>`";
}

def Clover_RuntimeType : Clover_BaseType<"Runtime", "runtime_type"> {
  let summary = "Clover opaque runtime value type";
  let description = [{
    Represents a dynamically typed runtime value whose concrete type is
    checked via `isinstance` in Clover IR.
  }];
}

def Clover_StringType : Clover_BaseType<"String", "string"> {
  let summary = "Clover runtime string type";
  let description = [{
    Represents a dynamic string of characters in the Clover IR.
  }];
}

def Clover_Type : Clover_BaseType<"Type", "clover_type"> {
  let summary = "Clover runtime type";
  let parameters = (ins EnumParameter<Clover_RuntimeTypeKindEnum>:$kind);
  let assemblyFormat = "`<` $kind `>`";
}

def Clover_TypeRefType : Clover_BaseType<"TypeRef", "typeref"> {
  let summary = "Clover nominal type reference";
  let description = [{
    References a declared Clover struct or enum by symbol name (for example,
    `!clover.typeref<tensor>` or `!clover.typeref<tfl.AddOp>`).
  }];
  let parameters = (ins StringRefParameter<>:$name);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def Clover_ValueType : Clover_BaseType<"Value", "value"> {
  let summary = "Clover MLIR SSA value type";
  let description = [{
    Represents an MLIR SSA value (`mlir::Value`) whose type constraint is
    `$inner_type` (for example, `!clover.value<i1>` or
    `!clover.value<!clover.string>`), distinguishing runtime SSA operands and
    results from compile-time attributes.

    The verifier allowlists non-zero-width MLIR integers, MLIR floats, MLIR
    `complex` types with those element types, `!clover.imported_mlir_type`,
    `!clover.runtime_type`, `!clover.string`, `!clover.typeref<Name>`, and
    `!clover.clover_type<ANY>`.
  }];
  let parameters = (ins "::mlir::Type":$inner_type);
  let assemblyFormat = "`<` qualified($inner_type) `>`";
  let genVerifyDecl = 1;
}

#endif // CLOVER_TYPES_TD
