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

#include <array>
#include <cstddef>
#include <optional>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "clover/ir/attrs.h"
#include "clover/ir/dialect.h"
#include "clover/ir/ops.h"
#include "clover/ir/types.h"

namespace mlir::clover {
namespace {

using ::testing::HasSubstr;

std::string PrintType(Type type) {
  std::string out;
  llvm::raw_string_ostream os(out);
  type.print(os);
  return out;
}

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

  auto attr_type = AttributeType::get(&context, "::mlir::ElementsAttr");
  ASSERT_NE(attr_type, nullptr);
  EXPECT_EQ(attr_type.getStorageType(), "::mlir::ElementsAttr");
  EXPECT_EQ(PrintType(attr_type), "!clover.attribute<::mlir::ElementsAttr>");

  auto imported_type = ImportedMlirType::get(&context);
  ASSERT_NE(imported_type, nullptr);
  EXPECT_EQ(PrintType(imported_type), "!clover.imported_mlir_type");

  auto si64_type = IntegerType::get(&context, 64, IntegerType::Signed);
  auto list_type = ListType::get(&context, si64_type);
  ASSERT_NE(list_type, nullptr);
  EXPECT_EQ(list_type.getElementType(), si64_type);
  EXPECT_EQ(PrintType(list_type), "!clover.list<si64>");

  auto nested_list_type = ListType::get(&context, list_type);
  EXPECT_EQ(nested_list_type.getElementType(), list_type);
  EXPECT_EQ(PrintType(nested_list_type), "!clover.list<!clover.list<si64>>");

  auto none_type = CloverNoneType::get(&context);
  ASSERT_NE(none_type, nullptr);
  EXPECT_EQ(PrintType(none_type), "!clover.none");

  auto optional_list_type = OptionalType::get(&context, list_type);
  ASSERT_NE(optional_list_type, nullptr);
  EXPECT_EQ(optional_list_type.getInnerType(), list_type);
  EXPECT_EQ(PrintType(optional_list_type),
            "!clover.optional<!clover.list<si64>>");

  auto runtime_type = RuntimeType::get(&context);
  ASSERT_NE(runtime_type, nullptr);
  EXPECT_EQ(PrintType(runtime_type), "!clover.runtime_type");

  auto string_type = StringType::get(&context);
  ASSERT_NE(string_type, nullptr);
  EXPECT_EQ(PrintType(string_type), "!clover.string");

  auto any_type = TypeType::get(&context, RuntimeTypeKind::ANY);
  ASSERT_NE(any_type, nullptr);
  EXPECT_EQ(any_type.getKind(), RuntimeTypeKind::ANY);
  EXPECT_EQ(PrintType(any_type), "!clover.clover_type<ANY>");

  auto meta_type = TypeType::get(&context, RuntimeTypeKind::TYPE_META);
  ASSERT_NE(meta_type, nullptr);
  EXPECT_EQ(meta_type.getKind(), RuntimeTypeKind::TYPE_META);
  EXPECT_EQ(PrintType(meta_type), "!clover.clover_type<TYPE_META>");

  auto simple_ref = TypeRefType::get(&context, "tensor");
  ASSERT_NE(simple_ref, nullptr);
  EXPECT_EQ(simple_ref.getName(), "tensor");
  EXPECT_EQ(PrintType(simple_ref), "!clover.typeref<tensor>");

  auto dotted_ref = TypeRefType::get(&context, "tfl.AddOp");
  ASSERT_NE(dotted_ref, nullptr);
  EXPECT_EQ(dotted_ref.getName(), "tfl.AddOp");
  EXPECT_EQ(PrintType(dotted_ref), "!clover.typeref<tfl.AddOp>");

  auto i1_type = IntegerType::get(&context, 1);
  auto value_i1_type = ValueType::get(&context, i1_type);
  ASSERT_NE(value_i1_type, nullptr);
  EXPECT_EQ(value_i1_type.getInnerType(), i1_type);
  EXPECT_EQ(PrintType(value_i1_type), "!clover.value<i1>");

  auto opt_value_str_type =
      OptionalType::get(&context, ValueType::get(&context, string_type));
  ASSERT_NE(opt_value_str_type, nullptr);
  EXPECT_EQ(PrintType(opt_value_str_type),
            "!clover.optional<!clover.value<!clover.string>>");
}

TEST(CloverIrTest, ParseAndPrintTypesRoundTrip) {
  MLIRContext context;
  context.loadDialect<CloverDialect>();

  constexpr llvm::StringRef kValidTypes[] = {
      "!clover.attribute<::mlir::ElementsAttr>",
      "!clover.attribute<Attribute>",
      "!clover.attribute<mlir::TypedAttrInterface>",
      "!clover.clover_type<ANY>",
      "!clover.clover_type<TYPE_META>",
      "!clover.imported_mlir_type",
      "!clover.list<!clover.list<i32>>",
      "!clover.list<!clover.string>",
      "!clover.list<!clover.typeref<tensor>>",
      "!clover.list<!clover.value<si64>>",
      "!clover.list<si64>",
      "!clover.none",
      "!clover.optional<!clover.attribute<::mlir::TypedAttr>>",
      "!clover.optional<!clover.list<si64>>",
      "!clover.optional<!clover.typeref<tensor>>",
      "!clover.optional<!clover.value<i1>>",
      "!clover.optional<si64>",
      "!clover.runtime_type",
      "!clover.string",
      "!clover.typeref<a.b.c>",
      "!clover.typeref<tensor>",
      "!clover.typeref<tfl.AddOp>",
      "!clover.value<!clover.clover_type<ANY>>",
      "!clover.value<!clover.imported_mlir_type>",
      "!clover.value<!clover.runtime_type>",
      "!clover.value<!clover.string>",
      "!clover.value<!clover.typeref<tensor>>",
      "!clover.value<complex<f32>>",
      "!clover.value<complex<i32>>",
      "!clover.value<f32>",
      "!clover.value<i1>",
      "!clover.value<si64>",
      "!clover.value<ui8>",
  };

  for (llvm::StringRef type_str : kValidTypes) {
    SCOPED_TRACE(type_str.str());
    Type parsed = mlir::parseType(type_str, &context);
    ASSERT_NE(parsed, nullptr);
    EXPECT_FALSE(llvm::isa<OpaqueType>(parsed));
    EXPECT_EQ(PrintType(parsed), type_str);
  }

  auto parsed_attr = llvm::dyn_cast<AttributeType>(
      mlir::parseType("!clover.attribute<::mlir::ElementsAttr>", &context));
  ASSERT_NE(parsed_attr, nullptr);
  EXPECT_EQ(parsed_attr.getStorageType(), "::mlir::ElementsAttr");

  auto parsed_opt = llvm::dyn_cast<OptionalType>(
      mlir::parseType("!clover.optional<!clover.list<si64>>", &context));
  ASSERT_NE(parsed_opt, nullptr);
  auto inner_list = llvm::dyn_cast<ListType>(parsed_opt.getInnerType());
  ASSERT_NE(inner_list, nullptr);
  EXPECT_EQ(PrintType(inner_list.getElementType()), "si64");

  auto parsed_ref = llvm::dyn_cast<TypeRefType>(
      mlir::parseType("!clover.typeref<tfl.AddOp>", &context));
  ASSERT_NE(parsed_ref, nullptr);
  EXPECT_EQ(parsed_ref.getName(), "tfl.AddOp");

  auto parsed_val =
      llvm::dyn_cast<ValueType>(mlir::parseType("!clover.value<i1>", &context));
  ASSERT_NE(parsed_val, nullptr);
  EXPECT_EQ(PrintType(parsed_val.getInnerType()), "i1");
}

TEST(CloverIrTest, RejectInvalidAndUnknownTypes) {
  MLIRContext context;
  context.loadDialect<CloverDialect>();

  struct Case {
    llvm::StringRef type_str;
    llvm::StringRef expected_diag;
  };
  constexpr Case kInvalidCases[] = {
      {"!clover.attribute", "expected '<'"},
      {"!clover.attribute<>", "expected valid keyword"},
      {"!clover.attribute<::>", "expected valid keyword"},
      {"!clover.attribute<::mlir::Foo.Bar>",
       "invalid clover attribute storage type"},
      {"!clover.attribute<\"::mlir::Attr\">", "expected valid keyword"},
      {"!clover.attribute<mlir::>", "expected valid keyword"},
      {"!clover.bogus.MyEnum",
       "unknown  type `bogus.MyEnum` in dialect `clover`"},
      {"!clover.clover_type<INT>",
       "expected ::mlir::clover::RuntimeTypeKind to be one of: ANY, TYPE_META"},
      {"!clover.clover_type<STRUCT>",
       "expected ::mlir::clover::RuntimeTypeKind to be one of: ANY, TYPE_META"},
      {"!clover.clover_type<TUPLE>",
       "expected ::mlir::clover::RuntimeTypeKind to be one of: ANY, TYPE_META"},
      {"!clover.custom_type",
       "unknown  type `custom_type` in dialect `clover`"},
      {"!clover.list", "expected '<'"},
      {"!clover.list<>", "expected non-function type"},
      {"!clover.optional", "expected '<'"},
      {"!clover.optional<>", "expected non-function type"},
      {"!clover.typeref", "expected '<'"},
      {"!clover.typeref<>", "expected valid keyword"},
      {"!clover.typeref<foo$bar>", "invalid clover typeref name"},
      {"!clover.typeref<foo..bar>", "invalid clover typeref name"},
      {"!clover.typeref<foo.>", "invalid clover typeref name"},
      {"!clover.value", "expected '<'"},
      {"!clover.value<>", "expected non-function type"},
      {"!clover.value<!clover.attribute<::mlir::ElementsAttr>>",
       "invalid inner type for clover value type"},
      {"!clover.value<!clover.clover_type<TYPE_META>>",
       "invalid inner type for clover value type"},
      {"!clover.value<!clover.list<i32>>",
       "invalid inner type for clover value type"},
      {"!clover.value<!clover.none>",
       "invalid inner type for clover value type"},
      {"!clover.value<!clover.optional<i1>>",
       "invalid inner type for clover value type"},
      {"!clover.value<!clover.value<i1>>",
       "invalid inner type for clover value type"},
      {"!clover.value<(i32) -> i32>",
       "invalid inner type for clover value type"},
      {"!clover.value<complex<i0>>",
       "invalid inner type for clover value type"},
      {"!clover.value<i0>", "invalid inner type for clover value type"},
      {"!clover.value<index>", "invalid inner type for clover value type"},
      {"!clover.value<memref<4xf32>>",
       "invalid inner type for clover value type"},
      {"!clover.value<none>", "invalid inner type for clover value type"},
      {"!clover.value<si0>", "invalid inner type for clover value type"},
      {"!clover.value<tensor<4xf32>>",
       "invalid inner type for clover value type"},
      {"!clover.value<tuple<i32>>", "invalid inner type for clover value type"},
      {"!clover.value<ui0>", "invalid inner type for clover value type"},
      {"!clover.value<vector<4xf32>>",
       "invalid inner type for clover value type"},
  };

  for (const Case& test_case : kInvalidCases) {
    SCOPED_TRACE(test_case.type_str.str());
    std::string diag_msg;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diag) {
      diag_msg += diag.str();
      diag_msg += '\n';
    });
    Type parsed = mlir::parseType(test_case.type_str, &context);
    EXPECT_EQ(parsed, nullptr);
    EXPECT_THAT(diag_msg, HasSubstr(test_case.expected_diag.str()));
  }
}

TEST(CloverIrTest, TypeVerifiersRejectInvalidProgrammaticInputs) {
  MLIRContext context;
  context.loadDialect<CloverDialect>();

  auto check_rejected = [&](auto getter, const auto& bad_value,
                            llvm::StringRef trace_label,
                            llvm::StringRef expected_diag) {
    SCOPED_TRACE(trace_label.str());
    std::string diag_msg;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diag) {
      diag_msg += diag.str();
      diag_msg += '\n';
    });
    auto emit_error = [&]() {
      return mlir::emitError(UnknownLoc::get(&context));
    };
    Type result = getter(emit_error, &context, bad_value);
    EXPECT_EQ(result, nullptr);
    EXPECT_THAT(diag_msg, HasSubstr(expected_diag.str()));
  };

  constexpr llvm::StringRef kBadAttrStorage[] = {
      "", "::", "::mlir::Foo::", "123", "mlir::", "mlir::Foo.Bar", "mlir:Attr",
  };
  for (llvm::StringRef bad : kBadAttrStorage) {
    check_rejected(
        [](auto emit_error, MLIRContext* ctx, llvm::StringRef val) {
          return AttributeType::getChecked(emit_error, ctx, val);
        },
        bad, bad, "invalid clover attribute storage type");
  }

  constexpr llvm::StringRef kBadTypeRefs[] = {
      "", ".foo", "1abc", "a::b", "foo$bar", "foo..bar", "foo.",
  };
  for (llvm::StringRef bad : kBadTypeRefs) {
    check_rejected(
        [](auto emit_error, MLIRContext* ctx, llvm::StringRef val) {
          return TypeRefType::getChecked(emit_error, ctx, val);
        },
        bad, bad, "invalid clover typeref name");
  }

  auto f32_type = Float32Type::get(&context);
  auto i0_type = IntegerType::get(&context, 0);
  auto i1_type = IntegerType::get(&context, 1);
  auto i32_type = IntegerType::get(&context, 32);
  const Type kBadValueInners[] = {
      Type(),
      AttributeType::get(&context, "::mlir::ElementsAttr"),
      CloverNoneType::get(&context),
      ComplexType::get(i0_type),
      FunctionType::get(&context, {i32_type}, {i32_type}),
      IndexType::get(&context),
      i0_type,
      ListType::get(&context, i32_type),
      MemRefType::get({4}, f32_type),
      NoneType::get(&context),
      OptionalType::get(&context, i1_type),
      RankedTensorType::get({4}, f32_type),
      TupleType::get(&context, {i32_type}),
      TypeType::get(&context, RuntimeTypeKind::TYPE_META),
      ValueType::get(&context, i1_type),
      VectorType::get({4}, f32_type),
  };
  for (Type bad_inner : kBadValueInners) {
    std::string label = bad_inner ? PrintType(bad_inner) : "<null>";
    check_rejected(
        [](auto emit_error, MLIRContext* ctx, Type val) {
          return ValueType::getChecked(emit_error, ctx, val);
        },
        bad_inner, label,
        bad_inner ? "invalid inner type for clover value"
                  : "requires a non-null inner type");
  }
}

TEST(CloverIrTest, RejectDialectAttributes) {
  MLIRContext context;
  context.loadDialect<CloverDialect>();

  // The Clover dialect defines no `#clover.*` attributes; its enums are stored
  // as builtin integer attributes.
  constexpr llvm::StringRef kAttrs[] = {
      "#clover.runtime_type_kind<ANY>",
      "#clover.runtime_type_kind<TYPE_META>",
      "#clover.unknown_attr",
  };

  for (llvm::StringRef attr_str : kAttrs) {
    SCOPED_TRACE(attr_str.str());
    std::string diag_msg;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diag) {
      diag_msg += diag.str();
      diag_msg += '\n';
    });
    Attribute parsed = mlir::parseAttribute(attr_str, &context);
    EXPECT_EQ(parsed, nullptr);
    EXPECT_THAT(diag_msg, HasSubstr("provides no attribute parsing hook"));
  }

  auto kind_attr =
      RuntimeTypeKindAttr::get(&context, RuntimeTypeKind::TYPE_META);
  EXPECT_EQ(kind_attr.getValue(), RuntimeTypeKind::TYPE_META);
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

TEST(CloverIrTest, MaterializeConstantCreatesLiteral) {
  MLIRContext context;
  context.loadDialect<CloverDialect>();
  auto* dialect = context.getLoadedDialect<CloverDialect>();
  ASSERT_NE(dialect, nullptr);

  OpBuilder builder(&context);
  Location loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());

  auto materialize_literal = [&](Attribute attr, Type type) -> LiteralOp {
    Operation* op = dialect->materializeConstant(builder, attr, type, loc);
    return dyn_cast_if_present<LiteralOp>(op);
  };

  LiteralOp bool_lit =
      materialize_literal(builder.getBoolAttr(true), builder.getI1Type());
  ASSERT_TRUE(bool_lit);
  EXPECT_EQ(bool_lit.getValue(), builder.getBoolAttr(true));
  EXPECT_EQ(bool_lit.getType(), builder.getI1Type());

  Type si64 = IntegerType::get(&context, 64, IntegerType::Signed);
  Attribute int_attr = IntegerAttr::get(si64, -42);
  LiteralOp int_lit = materialize_literal(int_attr, si64);
  ASSERT_TRUE(int_lit);
  EXPECT_EQ(int_lit.getValue(), int_attr);
  EXPECT_EQ(int_lit.getType(), si64);

  Attribute float_attr = builder.getF32FloatAttr(1.5f);
  LiteralOp float_lit = materialize_literal(float_attr, builder.getF32Type());
  ASSERT_TRUE(float_lit);
  EXPECT_EQ(float_lit.getValue(), float_attr);
  EXPECT_EQ(float_lit.getType(), builder.getF32Type());

  Type str_type = StringType::get(&context);
  Attribute str_attr = builder.getStringAttr("hello");
  LiteralOp str_lit = materialize_literal(str_attr, str_type);
  ASSERT_TRUE(str_lit);
  EXPECT_EQ(str_lit.getValue(), str_attr);
  EXPECT_EQ(str_lit.getType(), str_type);

  // Mismatched attribute and result types must be rejected.
  EXPECT_EQ(dialect->materializeConstant(builder, int_attr,
                                         builder.getF32Type(), loc),
            nullptr);
  EXPECT_EQ(dialect->materializeConstant(builder, int_attr,
                                         builder.getI32Type(), loc),
            nullptr);
  EXPECT_EQ(dialect->materializeConstant(builder, builder.getBoolAttr(true),
                                         si64, loc),
            nullptr);
  EXPECT_EQ(dialect->materializeConstant(builder, float_attr,
                                         builder.getF64Type(), loc),
            nullptr);
  EXPECT_EQ(dialect->materializeConstant(builder, float_attr, si64, loc),
            nullptr);
  EXPECT_EQ(
      dialect->materializeConstant(builder, str_attr, builder.getI1Type(), loc),
      nullptr);

  Operation* unknown_op = dialect->materializeConstant(
      builder, builder.getUnitAttr(), builder.getI1Type(), loc);
  EXPECT_EQ(unknown_op, nullptr);
}

TEST(CloverIrTest, CompareOpFoldConstantsAndReflexive) {
  MLIRContext context;
  context.loadDialect<CloverDialect>();
  OpBuilder builder(&context);
  Location loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());

  auto fold_compare = [&](ComparePred pred, Value lhs, Value rhs,
                          Attribute lhs_attr,
                          Attribute rhs_attr) -> std::optional<bool> {
    CompareOp cmp =
        CompareOp::create(builder, loc, builder.getI1Type(), pred, lhs, rhs);
    llvm::SmallVector<OpFoldResult> results;
    if (failed(cmp->fold({lhs_attr, rhs_attr}, results)) || results.empty()) {
      return std::nullopt;
    }
    auto bool_attr =
        dyn_cast_if_present<BoolAttr>(dyn_cast<Attribute>(results[0]));
    if (!bool_attr) {
      return std::nullopt;
    }
    return bool_attr.getValue();
  };

  // Evaluates all 6 ComparePred values in order {EQ, NE, LT, LE, GT, GE}.
  using PredResults = std::array<std::optional<bool>, 6>;
  static constexpr std::array<ComparePred, 6> kAllPreds = {
      ComparePred::EQ, ComparePred::NE, ComparePred::LT,
      ComparePred::LE, ComparePred::GT, ComparePred::GE};
  static constexpr PredResults kLess = {false, true, true, true, false, false};
  static constexpr PredResults kEqual = {true, false, false, true, false, true};
  static constexpr PredResults kGreater = {false, true, false,
                                           false, true, true};
  static constexpr PredResults kUnordered = {false, true,  false,
                                             false, false, false};
  static constexpr PredResults kNoFold = {std::nullopt, std::nullopt,
                                          std::nullopt, std::nullopt,
                                          std::nullopt, std::nullopt};

  auto fold_all = [&](Value lhs, Value rhs, Attribute lhs_attr,
                      Attribute rhs_attr) -> PredResults {
    PredResults out;
    for (std::size_t i = 0; i < kAllPreds.size(); ++i) {
      out[i] = fold_compare(kAllPreds[i], lhs, rhs, lhs_attr, rhs_attr);
    }
    return out;
  };

  // Signed integers: -1 < 1.
  Type si64 = IntegerType::get(&context, 64, IntegerType::Signed);
  Attribute neg_one = IntegerAttr::get(si64, -1);
  Attribute pos_one = IntegerAttr::get(si64, 1);
  Value v_neg = LiteralOp::create(builder, loc, si64, neg_one);
  Value v_pos = LiteralOp::create(builder, loc, si64, pos_one);
  EXPECT_EQ(fold_all(v_neg, v_pos, neg_one, pos_one), kLess);
  EXPECT_EQ(fold_all(v_pos, v_pos, pos_one, pos_one), kEqual);
  EXPECT_EQ(fold_all(v_pos, v_neg, pos_one, neg_one), kGreater);

  // Signless multi-bit integers (`i32`): treated as signed (-1 < 1).
  Type i32 = builder.getI32Type();
  Attribute i32_neg = builder.getI32IntegerAttr(-1);
  Attribute i32_one = builder.getI32IntegerAttr(1);
  Value v_i32_neg = LiteralOp::create(builder, loc, i32, i32_neg);
  Value v_i32_one = LiteralOp::create(builder, loc, i32, i32_one);
  EXPECT_EQ(fold_all(v_i32_neg, v_i32_one, i32_neg, i32_one), kLess);

  // Unsigned integers: 255 > 1 (not -1 < 1).
  Type ui8 = IntegerType::get(&context, 8, IntegerType::Unsigned);
  Attribute u255 = IntegerAttr::get(ui8, 255);
  Attribute u1 = IntegerAttr::get(ui8, 1);
  Value v_u255 = LiteralOp::create(builder, loc, ui8, u255);
  Value v_u1 = LiteralOp::create(builder, loc, ui8, u1);
  EXPECT_EQ(fold_all(v_u255, v_u1, u255, u1), kGreater);
  EXPECT_EQ(fold_all(v_u1, v_u255, u1, u255), kLess);
  EXPECT_EQ(fold_all(v_u255, v_u255, u255, u255), kEqual);

  // Booleans (`i1`): false < true.
  Attribute b_false = builder.getBoolAttr(false);
  Attribute b_true = builder.getBoolAttr(true);
  Value v_false = LiteralOp::create(builder, loc, builder.getI1Type(), b_false);
  Value v_true = LiteralOp::create(builder, loc, builder.getI1Type(), b_true);
  EXPECT_EQ(fold_all(v_false, v_true, b_false, b_true), kLess);
  EXPECT_EQ(fold_all(v_true, v_false, b_true, b_false), kGreater);
  EXPECT_EQ(fold_all(v_true, v_true, b_true, b_true), kEqual);

  // Floats: ordered values, signed zeros (-0.0 == +0.0), and IEEE 754 NaN.
  Type f32 = builder.getF32Type();
  Attribute f_one = builder.getF32FloatAttr(1.0f);
  Attribute f_two = builder.getF32FloatAttr(2.0f);
  Attribute f_neg_zero = builder.getF32FloatAttr(-0.0f);
  Attribute f_pos_zero = builder.getF32FloatAttr(0.0f);
  Attribute nan_attr =
      FloatAttr::get(f32, llvm::APFloat::getNaN(llvm::APFloat::IEEEsingle()));
  Value v_f_one = LiteralOp::create(builder, loc, f32, f_one);
  Value v_f_two = LiteralOp::create(builder, loc, f32, f_two);
  Value v_f_neg_zero = LiteralOp::create(builder, loc, f32, f_neg_zero);
  Value v_f_pos_zero = LiteralOp::create(builder, loc, f32, f_pos_zero);
  Value v_nan = LiteralOp::create(builder, loc, f32, nan_attr);
  EXPECT_EQ(fold_all(v_f_one, v_f_two, f_one, f_two), kLess);
  EXPECT_EQ(fold_all(v_f_two, v_f_one, f_two, f_one), kGreater);
  EXPECT_EQ(fold_all(v_f_neg_zero, v_f_pos_zero, f_neg_zero, f_pos_zero),
            kEqual);
  EXPECT_EQ(fold_all(v_nan, v_nan, nan_attr, nan_attr), kUnordered);
  EXPECT_EQ(fold_all(v_nan, v_f_one, nan_attr, f_one), kUnordered);
  // Non-constant float reflexive comparison must NOT fold (NaN != NaN).
  EXPECT_EQ(fold_all(v_nan, v_nan, {}, {}), kNoFold);

  // Non-constant integer reflexive comparison folds cleanly; non-reflexive
  // non-constant integer comparison must not fold.
  EXPECT_EQ(fold_all(v_pos, v_pos, {}, {}), kEqual);
  EXPECT_EQ(fold_all(v_neg, v_pos, {}, {}), kNoFold);

  // Strings: constant and reflexive comparisons fold.
  Type str_t = StringType::get(&context);
  Attribute sa = builder.getStringAttr("a");
  Attribute sb = builder.getStringAttr("b");
  Value v_sa = LiteralOp::create(builder, loc, str_t, sa);
  Value v_sb = LiteralOp::create(builder, loc, str_t, sb);
  EXPECT_EQ(fold_all(v_sa, v_sb, sa, sb), kLess);
  EXPECT_EQ(fold_all(v_sb, v_sa, sb, sa), kGreater);
  EXPECT_EQ(fold_all(v_sa, v_sa, sa, sa), kEqual);
  EXPECT_EQ(fold_all(v_sa, v_sa, {}, {}), kEqual);

  // Reflexive comparison on non-totally-ordered/opaque types must not fold.
  Type opaque_t =
      OpaqueType::get(StringAttr::get(&context, "clover"), "custom_type");
  Value v_opaque =
      LiteralOp::create(builder, loc, opaque_t, builder.getUnitAttr());
  EXPECT_EQ(fold_all(v_opaque, v_opaque, {}, {}), kNoFold);

  // Mismatched literal attribute bitwidths or float semantics must not crash
  // or fold.
  Value v_i32_as_si64 = LiteralOp::create(builder, loc, si64, i32_one);
  EXPECT_EQ(fold_all(v_i32_as_si64, v_pos, i32_one, pos_one), kNoFold);

  Type f64 = builder.getF64Type();
  Attribute f64_two = builder.getF64FloatAttr(2.0);
  Value v_f32_as_f64 = LiteralOp::create(builder, loc, f64, f_one);
  Value v_f64_two = LiteralOp::create(builder, loc, f64, f64_two);
  EXPECT_EQ(fold_all(v_f32_as_f64, v_f64_two, f_one, f64_two), kNoFold);
}

TEST(CloverIrTest, OpVerifiersAcceptValidOps) {
  MLIRContext context;
  context.loadDialect<CloverDialect, func::FuncDialect>();

  constexpr llvm::StringRef kValidModule = R"mlir(
    module {
      clover.declare_enum @Pad(["SAME", "VALID"])
      clover.declare_fn @Fn : (si64) -> i1

      func.func @valid(
          %b: i1,
          %i: si64,
          %i32: i32,
          %idx: index,
          %f: f32,
          %s: !clover.string,
          %xs: !clover.list<si64>,
          %bs: !clover.list<i1>,
          %ss: !clover.list<!clover.string>) {
        %0 = clover.binop %i add %i : si64
        %1 = clover.binop %f floordiv %f : f32
        %2 = clover.binop %xs add %xs : !clover.list<si64>
        %3 = clover.binop %s add %s : !clover.string
        %4 = clover.binop %b bitand %b : i1
        %5 = clover.binop %b logical_and %b : i1
        %6 = clover.binop %b logical_or %b : i1
        %7 = clover.contains %xs, %i : (!clover.list<si64>, si64) -> i1
        %8 = clover.contains %xs, %i32 : (!clover.list<si64>, i32) -> i1
        %9 = clover.format ["plain"] : !clover.string
        %10 = clover.format ["val=", ""] (%i : si64) : !clover.string
        %11 = clover.get_element %xs[%i] : (!clover.list<si64>, si64) -> si64
        %12 = clover.get_element %xs[%idx] : (!clover.list<si64>, index) -> si64
        %13 = clover.list : !clover.list<si64>
        %14 = clover.list %i, %i : si64, si64 : !clover.list<si64>
        %15 = clover.slice %xs[%i, %idx] : (!clover.list<si64>, si64, index) -> !clover.list<si64>
        %16 = clover.unaryop not %b : i1
        %17 = clover.unaryop neg %i : si64
        %18 = clover.unaryop neg %f : f32
        %19 = clover.contains %bs, %b : (!clover.list<i1>, i1) -> i1
        %20 = clover.contains %ss, %s : (!clover.list<!clover.string>, !clover.string) -> i1
        %21 = clover.get_element %xs[%i32] : (!clover.list<si64>, i32) -> si64
        %22 = clover.binop %i lshift %i : si64
        %23 = clover.binop %b bitxor %b : i1
        return
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> module =
      mlir::parseSourceString<ModuleOp>(kValidModule, &context);
  EXPECT_NE(module.get(), nullptr);
}

TEST(CloverIrTest, OpVerifiersRejectInvalidOps) {
  MLIRContext context;
  context.loadDialect<CloverDialect, func::FuncDialect>();

  struct Case {
    llvm::StringRef name;
    llvm::StringRef ir;
    llvm::StringRef expected_diag;
  };
  constexpr Case kInvalidCases[] = {
      {"binop_add_on_i1",
       R"mlir(
         func.func @f(%b: i1) {
           %0 = clover.binop %b add %b : i1
           return
         }
       )mlir",
       "'add' does not support i1 operands"},
      {"binop_floordiv_on_i1",
       R"mlir(
         func.func @f(%b: i1) {
           %0 = clover.binop %b floordiv %b : i1
           return
         }
       )mlir",
       "'floordiv' requires non-i1 integer or float operands"},
      {"binop_lshift_on_i1",
       R"mlir(
         func.func @f(%b: i1) {
           %0 = clover.binop %b lshift %b : i1
           return
         }
       )mlir",
       "'lshift' requires non-i1 integer operands"},
      {"binop_rshift_on_float",
       R"mlir(
         func.func @f(%f: f32) {
           %0 = clover.binop %f rshift %f : f32
           return
         }
       )mlir",
       "'rshift' requires non-i1 integer operands"},
      {"contains_i1_in_int_list",
       R"mlir(
         func.func @f(%xs: !clover.list<si64>, %b: i1) {
           %0 = clover.contains %xs, %b : (!clover.list<si64>, i1) -> i1
           return
         }
       )mlir",
       "element type 'i1' is not comparable with sequence element type 'si64'"},
      {"contains_string_in_int_list",
       R"mlir(
         func.func @f(%xs: !clover.list<si64>, %s: !clover.string) {
           %0 = clover.contains %xs, %s : (!clover.list<si64>, !clover.string) -> i1
           return
         }
       )mlir",
       "is not comparable with sequence element type"},
      {"contains_int_in_bool_list",
       R"mlir(
         func.func @f(%bs: !clover.list<i1>, %i: si64) {
           %0 = clover.contains %bs, %i : (!clover.list<i1>, si64) -> i1
           return
         }
       )mlir",
       "is not comparable with sequence element type"},
      {"get_element_i1_index",
       R"mlir(
         func.func @f(%xs: !clover.list<si64>, %b: i1) {
           %0 = clover.get_element %xs[%b] : (!clover.list<si64>, i1) -> si64
           return
         }
       )mlir",
       "signed or signless integer wider than i1, or index"},
      {"get_element_unsigned_index",
       R"mlir(
         func.func @f(%xs: !clover.list<si64>, %u: ui64) {
           %0 = clover.get_element %xs[%u] : (!clover.list<si64>, ui64) -> si64
           return
         }
       )mlir",
       "signed or signless integer wider than i1, or index"},
      {"slice_unsigned_bound",
       R"mlir(
         func.func @f(%xs: !clover.list<si64>, %i: si64, %u: ui64) {
           %0 = clover.slice %xs[%i, %u] : (!clover.list<si64>, si64, ui64) -> !clover.list<si64>
           return
         }
       )mlir",
       "signed or signless integer wider than i1, or index"},
      {"unaryop_neg_on_unsigned",
       R"mlir(
         func.func @f(%u: ui8) {
           %0 = clover.unaryop neg %u : ui8
           return
         }
       )mlir",
       "'neg' does not support unsigned operands"},
      {"binop_unsupported_type",
       R"mlir(
         func.func @f(%t: !clover.typeref<tensor>) {
           %0 = clover.binop %t add %t : !clover.typeref<tensor>
           return
         }
       )mlir",
       "integer, float, Clover list, or Clover string"},
      {"binop_sub_on_list",
       R"mlir(
         func.func @f(%xs: !clover.list<si64>) {
           %0 = clover.binop %xs sub %xs : !clover.list<si64>
           return
         }
       )mlir",
       "'sub' requires non-i1 integer or float operands"},
      {"binop_mul_on_string",
       R"mlir(
         func.func @f(%s: !clover.string) {
           %0 = clover.binop %s mul %s : !clover.string
           return
         }
       )mlir",
       "'mul' requires non-i1 integer or float operands"},
      {"binop_bitwise_on_float",
       R"mlir(
         func.func @f(%f: f32) {
           %0 = clover.binop %f bitand %f : f32
           return
         }
       )mlir",
       "'bitand' requires integer operands"},
      {"binop_logical_on_si64",
       R"mlir(
         func.func @f(%i: si64) {
           %0 = clover.binop %i logical_and %i : si64
           return
         }
       )mlir",
       "'logical_and' requires i1 operands"},
      {"contains_non_list",
       R"mlir(
         func.func @f(%s: !clover.string, %i: si64) {
           %0 = clover.contains %s, %i : (!clover.string, si64) -> i1
           return
         }
       )mlir",
       "Clover list type"},
      {"declare_enum_non_string_values",
       R"mlir(
         clover.declare_enum @Bad([1 : i32])
       )mlir",
       "string array attribute"},
      {"declare_fn_non_function_type",
       R"mlir(
         clover.declare_fn @Bad : i32
       )mlir",
       "function type"},
      {"format_too_few_pieces",
       R"mlir(
         func.func @f(%i: si64) {
           %0 = clover.format ["only_one"] (%i : si64) : !clover.string
           return
         }
       )mlir",
       "expected fmt_pieces length (1) to equal args count + 1 (2)"},
      {"format_too_many_pieces",
       R"mlir(
         func.func @f(%i: si64) {
           %0 = clover.format ["a", "b", "c"] (%i : si64) : !clover.string
           return
         }
       )mlir",
       "expected fmt_pieces length (3) to equal args count + 1 (2)"},
      {"get_element_non_list",
       R"mlir(
         func.func @f(%s: !clover.string, %i: si64) {
           %0 = clover.get_element %s[%i] : (!clover.string, si64) -> si64
           return
         }
       )mlir",
       "Clover list type"},
      {"get_element_non_int_index",
       R"mlir(
         func.func @f(%xs: !clover.list<si64>, %f: f32) {
           %0 = clover.get_element %xs[%f] : (!clover.list<si64>, f32) -> si64
           return
         }
       )mlir",
       "signed or signless integer wider than i1, or index"},
      {"get_element_result_mismatch",
       R"mlir(
         func.func @f(%xs: !clover.list<si64>, %i: si64) {
           %0 = clover.get_element %xs[%i] : (!clover.list<si64>, si64) -> i32
           return
         }
       )mlir",
       "does not match sequence element type"},
      {"list_non_list_result",
       R"mlir(
         func.func @f(%i: si64) {
           %0 = clover.list %i : si64 : si64
           return
         }
       )mlir",
       "Clover list type"},
      {"list_element_mismatch",
       R"mlir(
         func.func @f(%a: si64, %b: i32) {
           %0 = clover.list %a, %b : si64, i32 : !clover.list<si64>
           return
         }
       )mlir",
       "does not match list element type"},
      {"slice_non_list",
       R"mlir(
         func.func @f(%s: !clover.string, %i: si64) {
           %0 = clover.slice %s[%i, %i] : (!clover.string, si64, si64) -> !clover.string
           return
         }
       )mlir",
       "Clover list type"},
      {"slice_non_int_bound",
       R"mlir(
         func.func @f(%xs: !clover.list<si64>, %f: f32, %i: si64) {
           %0 = clover.slice %xs[%f, %i] : (!clover.list<si64>, f32, si64) -> !clover.list<si64>
           return
         }
       )mlir",
       "signed or signless integer wider than i1, or index"},
      {"unaryop_not_on_int",
       R"mlir(
         func.func @f(%i: si64) {
           %0 = clover.unaryop not %i : si64
           return
         }
       )mlir",
       "'not' requires an i1 operand"},
      {"unaryop_neg_on_i1",
       R"mlir(
         func.func @f(%b: i1) {
           %0 = clover.unaryop neg %b : i1
           return
         }
       )mlir",
       "'neg' does not support i1 operands"},
      {"unaryop_on_string",
       R"mlir(
         func.func @f(%s: !clover.string) {
           %0 = clover.unaryop neg %s : !clover.string
           return
         }
       )mlir",
       "integer or float"},
  };

  for (const Case& test_case : kInvalidCases) {
    SCOPED_TRACE(test_case.name.str());
    std::string diag_msg;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic& diag) {
      diag_msg += diag.str();
      diag_msg += '\n';
    });
    OwningOpRef<ModuleOp> module =
        mlir::parseSourceString<ModuleOp>(test_case.ir, &context);
    EXPECT_EQ(module.get(), nullptr);
    EXPECT_THAT(diag_msg, HasSubstr(test_case.expected_diag.str()));
  }
}

}  // namespace
}  // namespace mlir::clover
