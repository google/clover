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

#ifndef CLOVER_ATTRS_TD
#define CLOVER_ATTRS_TD

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "clover/ir/clover_dialect.td"

def Clover_BinOpKindAttr : I32EnumAttr<
    "BinOpKind", "Clover binary operation kind",
    [
      I32EnumAttrCase<"ADD", 0, "add">,
      I32EnumAttrCase<"SUB", 1, "sub">,
      I32EnumAttrCase<"MUL", 2, "mul">,
      I32EnumAttrCase<"DIV", 3, "div">,
      I32EnumAttrCase<"FLOORDIV", 4, "floordiv">,
      I32EnumAttrCase<"MOD", 5, "mod">,
      I32EnumAttrCase<"LSHIFT", 6, "lshift">,
      I32EnumAttrCase<"RSHIFT", 7, "rshift">,
      I32EnumAttrCase<"BITOR", 8, "bitor">,
      I32EnumAttrCase<"BITXOR", 9, "bitxor">,
      I32EnumAttrCase<"BITAND", 10, "bitand">,

      I32EnumAttrCase<"LOGICAL_AND", 11, "logical_and">,
      I32EnumAttrCase<"LOGICAL_OR", 12, "logical_or">,
    ]> {
  let cppNamespace = "::mlir::clover";
}

def Clover_ComparePredAttr : I32EnumAttr<
    "ComparePred", "Clover comparison predicate",
    [
      I32EnumAttrCase<"EQ", 0, "eq">,
      I32EnumAttrCase<"NE", 1, "ne">,
      I32EnumAttrCase<"LT", 2, "lt">,
      I32EnumAttrCase<"LE", 3, "le">,
      I32EnumAttrCase<"GT", 4, "gt">,
      I32EnumAttrCase<"GE", 5, "ge">,
    ]> {
  let cppNamespace = "::mlir::clover";
}

def Clover_RuntimeTypeKindEnum : I32EnumAttr<
    "RuntimeTypeKind", "Clover runtime type kind",
    [
      I32EnumAttrCase<"INT", 0>,
      I32EnumAttrCase<"FLOAT", 1>,
      I32EnumAttrCase<"BOOL", 2>,
      I32EnumAttrCase<"STRING", 3>,
      I32EnumAttrCase<"TUPLE", 4>,
      I32EnumAttrCase<"STRUCT", 5>,
      I32EnumAttrCase<"ANY", 6>,
      I32EnumAttrCase<"NONE", 7>,
      I32EnumAttrCase<"TYPE_META", 8>,
      I32EnumAttrCase<"APINT_ATTR", 9>,
      I32EnumAttrCase<"AFFINE_MAP_ATTR", 10>,
      I32EnumAttrCase<"ANY_ATTR", 11>,
      I32EnumAttrCase<"STR_ATTR", 12>,
      I32EnumAttrCase<"TENSOR", 13>,
      I32EnumAttrCase<"IMPORTED_MLIR_TYPE", 14>,
    ]> {
  let cppNamespace = "::mlir::clover";
}

def Clover_RuntimeTypeKindAttr
    : EnumAttr<Clover_Dialect, Clover_RuntimeTypeKindEnum, "runtime_type_kind">;

def Clover_UnaryOpKindAttr : I32EnumAttr<
    "UnaryOpKind", "Clover unary operation kind",
    [
      I32EnumAttrCase<"NOT", 0, "not">,
      I32EnumAttrCase<"NEG", 1, "neg">,
    ]> {
  let cppNamespace = "::mlir::clover";
}

#endif // CLOVER_ATTRS_TD
