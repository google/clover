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

#include <optional>
#include <string>

#include "gtest/gtest.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "clover/ir/attrs.h"
#include "clover/ir/dialect.h"
#include "clover/ir/ops.h"
#include "clover/ir/types.h"

namespace mlir::clover {
namespace {

TEST(CloverIrTest, RegisterAndLoadDialect) {
  MLIRContext context;
  DialectRegistry registry;
  RegisterCloverDialect(registry);
  context.appendDialectRegistry(registry);

  context.loadDialect<CloverDialect>();
  auto* loaded_dialect = context.getLoadedDialect<CloverDialect>();
  ASSERT_NE(loaded_dialect, nullptr);
  EXPECT_EQ(loaded_dialect->getNamespace(), "clover");
}

TEST(CloverIrTest, TypesRegistrationAndCreation) {
  MLIRContext context;
  context.loadDialect<CloverDialect>();

  auto string_type = StringType::get(&context);
  EXPECT_NE(string_type, nullptr);

  auto type_type = TypeType::get(&context, RuntimeTypeKind::INT,
                                 ArrayAttr::get(&context, {}));
  EXPECT_NE(type_type, nullptr);
  EXPECT_EQ(type_type.getKind(), RuntimeTypeKind::INT);

  auto opaque_type =
      mlir::OpaqueType::get(StringAttr::get(&context, "clover"), "custom_type");
  std::string s;
  llvm::raw_string_ostream os(s);
  opaque_type.print(os);
  EXPECT_EQ(s, "!clover.custom_type");
}

TEST(CloverIrTest, EnumsAndAttributes) {
  MLIRContext context;
  context.loadDialect<CloverDialect>();

  auto binop_attr = BinOpKindAttr::get(&context, BinOpKind::ADD);
  EXPECT_EQ(binop_attr.getValue(), BinOpKind::ADD);

  auto compare_attr = ComparePredAttr::get(&context, ComparePred::EQ);
  EXPECT_EQ(compare_attr.getValue(), ComparePred::EQ);
}

TEST(CloverIrTest, OpTraitsPureAndImpure) {
  // Pure ops have AlwaysSpeculatableImplTrait and MemoryEffectOpInterface
  EXPECT_TRUE(BinOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>());
  EXPECT_TRUE(CompareOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>());
  EXPECT_TRUE(
      GetInstanceMemberOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>());
  EXPECT_TRUE(
      GetScopedMemberOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>());
  EXPECT_TRUE(ListOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>());
  EXPECT_TRUE(UnaryOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>());
  EXPECT_TRUE(LiteralOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>());

  EXPECT_TRUE(BinOp::hasTrait<MemoryEffectOpInterface::Trait>());
  EXPECT_TRUE(CompareOp::hasTrait<MemoryEffectOpInterface::Trait>());
  EXPECT_TRUE(GetInstanceMemberOp::hasTrait<MemoryEffectOpInterface::Trait>());
  EXPECT_TRUE(GetScopedMemberOp::hasTrait<MemoryEffectOpInterface::Trait>());
  EXPECT_TRUE(ListOp::hasTrait<MemoryEffectOpInterface::Trait>());
  EXPECT_TRUE(UnaryOp::hasTrait<MemoryEffectOpInterface::Trait>());
  EXPECT_TRUE(LiteralOp::hasTrait<MemoryEffectOpInterface::Trait>());

  // Impure ops do NOT have AlwaysSpeculatableImplTrait or
  // MemoryEffectOpInterface
  EXPECT_FALSE(AssertOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>());
  EXPECT_FALSE(CallOp::hasTrait<OpTrait::AlwaysSpeculatableImplTrait>());
  EXPECT_FALSE(AssertOp::hasTrait<MemoryEffectOpInterface::Trait>());
  EXPECT_FALSE(CallOp::hasTrait<MemoryEffectOpInterface::Trait>());

  // BinOp should not be Commutative
  EXPECT_FALSE(BinOp::hasTrait<OpTrait::IsCommutative>());
}

TEST(CloverIrTest, SymbolOps) {
  EXPECT_TRUE(DeclareBuiltinTypeOp::hasTrait<OpTrait::SymbolName>());
  EXPECT_TRUE(DeclareEnumOp::hasTrait<OpTrait::SymbolName>());
  EXPECT_TRUE(DeclareFnOp::hasTrait<OpTrait::SymbolName>());
  EXPECT_TRUE(DeclareStructOp::hasTrait<OpTrait::SymbolName>());

  EXPECT_TRUE(DeclareBuiltinTypeOp::hasTrait<SymbolOpInterface::Trait>());
  EXPECT_TRUE(DeclareEnumOp::hasTrait<SymbolOpInterface::Trait>());
  EXPECT_TRUE(DeclareFnOp::hasTrait<SymbolOpInterface::Trait>());
  EXPECT_TRUE(DeclareStructOp::hasTrait<SymbolOpInterface::Trait>());
}

TEST(CloverIrTest, DeclareStructParentAttr) {
  MLIRContext context;
  context.loadDialect<CloverDialect>();

  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  auto empty_members = builder.getArrayAttr({});

  auto shaped_op = DeclareStructOp::create(
      builder, loc, builder.getStringAttr("shaped"), empty_members,
      /*mlir_op_name=*/nullptr, /*parent=*/nullptr);
  EXPECT_EQ(shaped_op.getParent(), std::nullopt);
  shaped_op->erase();

  auto tensor_op = DeclareStructOp::create(
      builder, loc, builder.getStringAttr("tensor"), empty_members,
      /*mlir_op_name=*/nullptr, builder.getStringAttr("shaped"));
  EXPECT_EQ(tensor_op.getParent(), "shaped");
  tensor_op->erase();
}

}  // namespace
}  // namespace mlir::clover
