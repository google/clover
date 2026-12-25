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

// TableGen definitions of dialect-neutral test ops exercising Clover's op
// schema ingestion (`cloverc/json_extractor.py`) end to end: `e2e_ops.clover`
// verifiers are compiled against the JSON dump of this file and the emitted
// C++ runs against hand-written stubs and TableGen-generated op classes in
// `e2e_ops_stub.h` (`e2e_ops_cc_test.cc`).

#ifndef CLOVER_TEST_E2E_OPS_TD_
#define CLOVER_TEST_E2E_OPS_TD_

include "mlir/IR/OpBase.td"

def Test_Dialect : Dialect {
  let name = "test";
  let cppNamespace = "::mlir::test";
}

class Test_Op<string mnemonic, list<Trait> traits = []> :
    Op<Test_Dialect, mnemonic, traits>;

// Integer `ArrayAttr` and built-in `Dense*ArrayAttr` attributes (including
// `OptionalAttr<...>` forms).
def Test_ArrayAttrsOp : Test_Op<"array_attrs"> {
  let arguments = (ins
    DenseBoolArrayAttr:$flags,
    OptionalAttr<DenseI32ArrayAttr>:$opt_dilation,
    OptionalAttr<I32ArrayAttr>:$opt_perm,
    I64ArrayAttr:$perm,
    DenseF32ArrayAttr:$scales,
    DenseI64ArrayAttr:$strides
  );
}

// Binary op with a single result for arity diagnostic tests.
def Test_BinaryOneResultOp : Test_Op<"binary_one_result"> {
  let arguments = (ins
    AnyTensor:$lhs,
    AnyTensor:$rhs
  );
  let results = (outs AnyTensor:$output);
}

// Broadcast shape helpers (`lib/broadcast.clover`).
def Test_BroadcastOp : Test_Op<"broadcast"> {
  let arguments = (ins
    AnyTensor:$lhs,
    I32Attr:$mode,
    AnyTensor:$rhs
  );
  let results = (outs AnyTensor:$output);
}

// `ConfinedAttr` integer attribute constraints (`IntNonNegative`, `IntPositive`,
// `OptionalAttr<ConfinedAttr<...>>`, and `DefaultValuedAttr`).
def Test_ConfinedOp : Test_Op<"confined"> {
  let arguments = (ins
    DefaultValuedAttr<I32Attr, "0">:$def_val,
    ConfinedAttr<I32Attr, [IntNonNegative]>:$non_neg,
    OptionalAttr<ConfinedAttr<I32Attr, [IntNonNegative]>>:$opt_non_neg,
    ConfinedAttr<SI64Attr, [IntPositive]>:$pos
  );
}
// `clover.constant_ints` on a tensor operand.
def Test_ConstantOp : Test_Op<"constant"> {
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$strides
  );
}

// `clover.constant_int` on a scalar/splat tensor operand.
def Test_ConstantIntOp : Test_Op<"constant_int"> {
  let arguments = (ins
    AnyTensor:$value
  );
}

// Integer elements attributes: untyped `ElementsAttr` (`list[i64]`), typed
// `I32ElementsAttr` (`list[i32]`), and an optional untyped one.
def Test_ElementsOp : Test_Op<"elements"> {
  let arguments = (ins
    OptionalAttr<ElementsAttr>:$opt_sizes,
    ElementsAttr:$sizes,
    I32ElementsAttr:$typed
  );
}

// Diagnostic messages: braces, compile-time and runtime f-strings, `bool`
// interpolation, and a standalone (non-assert) f-string nested in an `if`.
def Test_MessagesOp : Test_Op<"messages"> {
  let arguments = (ins
    BoolAttr:$flag,
    I32Attr:$mode
  );
}

// Op with zero operands and zero results for arity diagnostic tests.
def Test_NullaryOp : Test_Op<"nullary"> {
  let arguments = (ins);
  let results = (outs);
}

// `Optional<...>` operands and results (`optional[tensor]`).
def Test_OptionalOp : Test_Op<"optional"> {
  let arguments = (ins
    AnyTensor:$input,
    Optional<AnyTensor>:$mask
  );
  let results = (outs
    AnyTensor:$output,
    Optional<AnyTensor>:$aux
  );
}

// Multidimensional `clover.constant_ints` (`[N, 2]` pad-like `paddings`
// operand).
def Test_PadOp : Test_Op<"pad"> {
  let arguments = (ins
    AnyTensor:$input,
    AnyTensor:$paddings
  );
  let results = (outs AnyTensor:$output);
}

// Segmented op exercising `AttrSizedOperandSegments` and
// `AttrSizedResultSegments` guards and flat group index calculations.
def Test_SegmentedOp : Test_Op<"segmented", [AttrSizedOperandSegments, AttrSizedResultSegments]> {
  let arguments = (ins
    Variadic<AnyTensor>:$var_inputs,
    Optional<AnyTensor>:$opt_input,
    AnyTensor:$req_input
  );
  let results = (outs
    Variadic<AnyTensor>:$var_outputs,
    Optional<AnyTensor>:$opt_output,
    AnyTensor:$req_output
  );
}

// Integer ternaries and loop-carried conditional assignments, which MLIR
// canonicalization turns into `arith.select` (and `select(c, 1, 0)` into
// `arith.extui`).
def Test_SelectOp : Test_Op<"select"> {
  let arguments = (ins
    AnyTensor:$input,
    I32Attr:$mode
  );
}

// Runtime list concatenation (`DynamicSliceOp`-style inferred shapes).
def Test_SliceShapeOp : Test_Op<"slice_shape"> {
  let arguments = (ins
    I32Attr:$axis,
    AnyTensor:$input,
    I32Attr:$size
  );
  let results = (outs AnyTensor:$output);
}

// f-string interpolation of `t.type` and `list[int]` (`InferAndVerifyResultShapes`
// style diagnostics).
def Test_ShapeOp : Test_Op<"shape"> {
  let arguments = (ins AnyTensor:$input);
  let results = (outs AnyTensor:$output);
}

// Non-tensor `mlir::ShapedType` (`shaped`) and `tensor` <: `shaped` hierarchy
// E2E tests (`e2e_shaped_ops.clover`, `e2e_shaped_cc_test.cc`).
def Test_ShapedPairOp : Test_Op<"shaped_pair"> {
  let arguments = (ins
    AnyType:$input,
    Optional<AnyType>:$opt_extra
  );
  let results = (outs AnyType:$output);
}

def Test_ShapedVariadicOp : Test_Op<"shaped_variadic"> {
  let arguments = (ins Variadic<AnyType>:$inputs);
  let results = (outs AnyTensor:$output);
}

// String attributes (getters return `llvm::StringRef`).
def Test_StringOp : Test_Op<"string"> {
  let arguments = (ins
    StrAttr:$activation,
    DefaultValuedStrAttr<StrAttr, "NONE">:$fused,
    OptionalAttr<StrAttr>:$label,
    DefaultValuedOptionalAttr<StrAttr, "\"NONE\"">:$padding
  );
}

// `Test_TypedGettersOp`: exercises TableGen-generated
// typed getters on real ODS op classes.
def Test_TypedGettersOp : Test_Op<"typed_getters", [AttrSizedOperandSegments]> {
  let arguments = (ins
    I32Attr:$axis,
    1DTensorOf<[AnyType]>:$ranked,
    AnyTensor:$tensor,
    Optional<1DTensorOf<[AnyType]>>:$opt_ranked,
    Variadic<AnyTensor>:$variadic_tensors
  );
  let results = (outs
    1DTensorOf<[AnyType]>:$output
  );
}

// Unary op with two results for arity diagnostic tests.
def Test_UnaryTwoResultsOp : Test_Op<"unary_two_results"> {
  let arguments = (ins AnyTensor:$input);
  let results = (outs
    AnyTensor:$first,
    AnyTensor:$second
  );
}

// `Variadic<...>` operands and results (`list[tensor]`).
def Test_VariadicOp : Test_Op<"variadic"> {
  let arguments = (ins
    I32Attr:$axis,
    Variadic<AnyTensor>:$values
  );
  let results = (outs
    AnyTensor:$output,
    Variadic<AnyTensor>:$extras
  );
}

// Op with at least one result for arity diagnostic tests.
def Test_VariadicResultOp : Test_Op<"variadic_result"> {
  let arguments = (ins AnyTensor:$input);
  let results = (outs
    AnyTensor:$output,
    Variadic<AnyTensor>:$extras
  );
}

#endif  // CLOVER_TEST_E2E_OPS_TD_
