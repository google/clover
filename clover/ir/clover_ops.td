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

#ifndef CLOVER_OPS_TD
#define CLOVER_OPS_TD

include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "clover/ir/clover_attrs.td"
include "clover/ir/clover_dialect.td"
include "clover/ir/clover_types.td"

// TODO: Eliminate uses of `AllTypesMatch` and other traits that
// can [better] be expressed in Clover.

class CloverOp<string mnemonic, list<Trait> traits = []>
    : Op<Clover_Dialect, mnemonic, traits>;

def Clover_BinOpType
    : AnyTypeOf<[AnyInteger, AnyFloat, Clover_ListType, Clover_StringType],
                "integer, float, Clover list, or Clover string">;

// Index-like operands for list element access and slicing. `i1` (Clover's
// `bool`) and unsigned integers are excluded: backends treat indices as signed
// 64-bit values, so an unsigned value above `INT64_MAX` would silently become a
// negative (end-relative) index.
def Clover_IndexLikeType : Type<
    Or<[Index.predicate,
        And<[CPred<"::llvm::isa<::mlir::IntegerType>($_self)">,
             CPred<"!::llvm::cast<::mlir::IntegerType>($_self).isUnsigned()">,
             CPred<"::llvm::cast<::mlir::IntegerType>($_self).getWidth() > 1">]>]>,
    "signed or signless integer wider than i1, or index">;

def Clover_NumericType
    : AnyTypeOf<[AnyInteger, AnyFloat], "integer or float">;

// Since we need 'self' in the C++, should assert capture that var/value?
def Clover_AssertOp : CloverOp<"assert_"> {
  let summary = "Assert operation";
  let description = [{
    Assert operation.

    `clover_divergence` (optional string): When present, stores the divergence
    directive parsed from a `# clover: <kind>(<DOC> #<N>)` source comment, e.g.
    `kernel-derived(FINDINGS_TFL #21)`. See
    clover/docs/LANGUAGE.md#directives-and-divergence-annotations.

    `clover_implicit_ods` (optional unit): When present, marks assertions that
    were synthesized from implicit ODS attribute constraints rather than
    specified in Clover source.
  }];
  let arguments = (ins
    I1:$condition,
    Clover_StringType:$message,
    OptionalAttr<StrAttr>:$clover_divergence,
    OptionalAttr<UnitAttr>:$clover_implicit_ods
  );
  let results = (outs);
  let assemblyFormat = [{
    $condition `:` type($condition) `,` $message
    (`clover_divergence` $clover_divergence^)?
    (`clover_implicit_ods` $clover_implicit_ods^)?
    attr-dict
  }];
}

// Design note on `Pure` and potential runtime traps (division/modulo):
// `Clover_BinOp` includes the `Pure` trait (alias for `NoMemoryEffect`). This
// is completely sound for Clover's current optimization pipeline (CSE and DCE):
// CSE and DCE only require memory-effect freedom (`NoMemoryEffect`). Because
// CSE operates strictly within dominating
// execution scopes, an earlier division that executes without trapping
// guarantees that a dominated, duplicate division with identical operands
// will not trap either. Eliminating the duplicate therefore cannot introduce
// or alter program side effects.
//
// This modeling would need revision if aggressive speculative execution,
// loop-invariant code motion (LICM), or branch hoisting is introduced that
// could hoist an unverified division across a conditional guard (e.g.,
// hoisting a division out of an `if (denom != 0)` check).
def Clover_BinOp : CloverOp<"binop", [AllTypesMatch<["lhs", "rhs", "result"]>, Pure]> {
  let summary = "Binary operation";
  let description = [{
    Applies `$kind` to two operands of the same type.

    - `add` accepts non-`i1` integers, floats, Clover lists (concatenation),
      and Clover strings (concatenation).
    - `sub`, `mul`, `div`, `floordiv`, and `mod` accept non-`i1` integers and
      floats.
    - `lshift` and `rshift` accept non-`i1` integers.
    - `bitand`, `bitor`, and `bitxor` accept integers, including `i1`.
    - `logical_and` and `logical_or` accept only `i1`.
  }];
  let arguments = (ins
    Clover_BinOpKindAttr:$kind,
    Clover_BinOpType:$lhs,
    Clover_BinOpType:$rhs
  );
  let results = (outs Clover_BinOpType:$result);
  let assemblyFormat = "$lhs $kind $rhs attr-dict `:` type($lhs)";
  let hasVerifier = 1;
}

// Design note on `CallOpInterface`:
// `CallOpInterface` is intentionally omitted from `Clover_CallOp` for now.
// Unlike `Pure`, `CallOpInterface` is not a passive marker trait; declaring it
// requires implementing four out-of-line C++ interface methods in `ops.cc`:
// `getCallableForCallee()`, `setCalleeFromCallable()`, `getArgOperands()`, and
// `getArgOperandsMutable()`, which have no use to us at the moment.
// TODO: an earlier proposal suggested avoiding the need for this
// op (and fewer is better) by manually populating the symbol table in cloverc.
def Clover_CallOp : CloverOp<"call"> {
  let summary = "Call operation";
  let description = [{
    Call operation.
  }];
  let arguments = (ins SymbolRefAttr:$callee, Variadic<AnyType>:$args);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$callee `(` $args `)` attr-dict `:` functional-type($args, $result)";
}

def Clover_CastOp : CloverOp<"cast", [Pure]> {
  let summary = "Type cast operation";
  let description = [{
    Casts a value from one Clover type to another.
  }];
  let arguments = (ins AnyType:$input);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($result)";
}

def Clover_CompareOp : CloverOp<"compare", [AllTypesMatch<["lhs", "rhs"]>, Pure]> {
  let summary = "Compare operation";
  let description = [{
    Compare operation.
  }];
  let arguments = (ins Clover_ComparePredAttr:$pred, AnyType:$lhs, AnyType:$rhs);
  let results = (outs I1:$result);
  let assemblyFormat = "$lhs $pred $rhs attr-dict `:` type($lhs)";
  let hasFolder = 1;
}

def Clover_ContainsOp : CloverOp<"contains", [Pure]> {
  let summary = "Sequence membership test operation";
  let description = [{
    Returns true (`i1`) if `element` is present in `sequence`.

    Compile-time sequences (such as list literals) may be unrolled by the
    frontend into equality disjunctions, whereas runtime-valued sequences
    (such as tensor shapes or `list` parameters) lower to `clover.contains` so
    backends can evaluate whole-sequence membership directly.

    `element` must have the sequence's element type, except that any two
    non-`i1` integer types (of any width or signedness) may be mixed.
  }];
  let arguments = (ins Clover_ListType:$sequence, AnyType:$element);
  let results = (outs I1:$result);
  let assemblyFormat = "$sequence `,` $element attr-dict `:` functional-type(operands, $result)";
  let hasVerifier = 1;
}

def Clover_LiteralOp :
    CloverOp<"literal", [Pure, ConstantLike]> {
  let summary = "Literal operation";
  let description = [{
    Literal operation; declares scalar boolean, integral, floating point, and
    string values.
  }];
  let arguments = (ins AnyAttr:$value);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$value attr-dict `->` type($result)";
  let hasFolder = 1;
}

class CloverSymbolOp<string mnemonic, list<Trait> traits = []>
    : CloverOp<mnemonic, !listconcat([SymbolName, Symbol], traits)> {
  let summary = "Base class for Clover symbol-defining operations";
  let description = [{
    An ODS base class for module-scope operations that define named symbols
    (such as `declare_builtin_type`, `declare_enum`, `declare_fn`, and
    `declare_struct`). Equips operations with MLIR's `Symbol` trait, the
    `sym_name` string identifier attribute, and default public symbol
    visibility so they integrate into MLIR's `SymbolTable` and can be resolved
    by symbol-referencing operations. Clover symbols currently only support
    public visibility and cannot be mutated to private or nested.
  }];
  let extraClassDeclaration = [{
    ::mlir::SymbolTable::Visibility getVisibility() {
      return ::mlir::SymbolTable::Visibility::Public;
    }
    void setVisibility(::mlir::SymbolTable::Visibility vis) {
      assert(vis == ::mlir::SymbolTable::Visibility::Public &&
             "Clover symbols currently only support public visibility");
    }
  }];
}

// We need this, even in phase 1 of the type model, because we need
// all arguments to, e.g., CallOp, to have / be Values.
def Clover_DeclareBuiltinTypeOp : CloverSymbolOp<"declare_builtin_type"> {
  let summary = "Declare builtin type operation";
  let arguments = (ins SymbolNameAttr:$sym_name);
  let results = (outs);
  let assemblyFormat = "$sym_name attr-dict";
}

def Clover_DeclareEnumOp : CloverSymbolOp<"declare_enum"> {
  let summary = "Declare enum operation";
  let arguments = (ins SymbolNameAttr:$sym_name, StrArrayAttr:$values);
  let results = (outs);
  let assemblyFormat = "$sym_name `(` $values `)` attr-dict";
}

def Clover_DeclareFnOp : CloverSymbolOp<"declare_fn"> {
  let summary = "Declare function operation";
  let arguments = (ins SymbolNameAttr:$sym_name,
                   TypeAttrOf<FunctionType>:$function_type);
  let results = (outs);
  let assemblyFormat = "$sym_name `:` $function_type attr-dict";
}

def Clover_DeclareStructOp : CloverSymbolOp<"declare_struct"> {
  let summary = "Declare type operation";
  let description = [{
    Declares a struct or MLIR operation type with a symbol name and an array of
    member dictionaries (`$members`).

    Each entry in `$members` is a `DictAttr` with:
    - `allowed_values` (`ArrayAttr` of `StringAttr`, optional): Allowed string
      literal values for string-based enum attributes (e.g. `["NONE", "RELU",
      "RELU_N1_TO_1", "RELU6", "TANH", "SIGN_BIT"]`). Populated by
      `json_extractor` and consumed by `cpp_emitter` for verifier prologue
      diagnostics and `z3_emitter` for domain constraints.
    - `attr_summary` (`StringAttr`, optional): The TableGen human-readable
      constraint summary for an ODS attribute member (e.g.
      `"32-bit signless integer attribute"`), consumed by `cpp_emitter` to emit
      upstream-compatible attribute constraint diagnostics in the verifier
      prologue.
    - `cpp_type` (`StringAttr`, optional): The underlying ODS C++ getter
      return/storage type (e.g. `"::mlir::DenseIntElementsAttr"` or
      `"::mlir::ElementsAttr"`) for list-typed or `APInt`/`APFloat` op members.
      Populated by `json_extractor` from TableGen JSON definitions and consumed
      by `cpp_emitter` to dispatch member extraction and attribute checks.
    - `is_attr` (`BoolAttr`, optional): Whether this member is an MLIR TableGen
      ODS attribute, consumed by `cpp_emitter` to emit attribute presence and
      type-constraint guards in the verifier prologue.
    - `is_optional` (`BoolAttr`, optional): Whether this operand, result, or
      attribute member is optional/non-required in MLIR TableGen ODS
      (`Optional<...>` for values; optional, default-valued, or derived for
      attributes).
    - `is_variadic` (`BoolAttr`, optional): Whether this operand or result
      member is variadic (`Variadic<...>`) in MLIR TableGen ODS.
    - `name` (`StringAttr`): The member's identifier.
    - `ods_operand_index` (`IntegerAttr`, optional): 0-based index of this
      operand in MLIR TableGen ODS operand definitions (excluding attributes),
      consumed by `cpp_emitter` to emit `getODSOperands(i)`.
    - `ods_result_index` (`IntegerAttr`, optional): 0-based index of this
      result in MLIR TableGen ODS result definitions, consumed by
      `cpp_emitter` to emit `getODSResults(i)`.
    - `type` (`TypeAttr`): The Clover IR type of the member.

    `mlir_op_name` (`StringAttr`, optional): The fully-qualified upstream MLIR
    operation name (e.g. `"tfl.reshape"`), taken by cloverc from the op's
    TableGen JSON schema. A struct declared for an upstream op models that op's
    operands, results and attributes, so it is the only Clover IR entity with an
    upstream counterpart; asserts and other ops are Clover-internal. The
    differential test harness (the MLIR bridge used by corpus generation)
    consumes it to build upstream IR for the modeled op. It is absent on helper
    structs that do not model an op (e.g. `tensor`).

    `parent` (`StringAttr`, optional): Symbol name of the parent struct in a
    built-in single-inheritance hierarchy (e.g. `"shaped"` on `tensor`). Stored
    as a plain `StringAttr` rather than a symbol reference so `symbol-dce` can
    still eliminate unused parent struct declarations (such as `@shaped` in
    specs that only use `tensor`) while downstream emitters reconstruct the
    hierarchy whenever both structs are present.
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    ArrayAttr:$members,
    OptionalAttr<StrAttr>:$mlir_op_name,
    OptionalAttr<StrAttr>:$parent
  );
  let results = (outs);
  let assemblyFormat = [{
    $sym_name `(` $members `)` (`mlir_op_name` $mlir_op_name^)?
    (`parent` $parent^)? attr-dict
  }];
}

def Clover_FormatOp : CloverOp<"format", [Pure]> {
  let summary = "Formats a string by interleaving literal pieces and runtime arguments.";
  let description = [{
    Represents a runtime-interpolated f-string. `fmt_pieces` holds N + 1
    string attributes interleaved with the N `args` operands:
    `fmt_pieces[0] + str(args[0]) + fmt_pieces[1] + ... + fmt_pieces[N]`.
  }];
  let arguments = (ins
    StrArrayAttr:$fmt_pieces,
    Variadic<AnyType>:$args
  );
  let results = (outs Clover_StringType:$result);
  let assemblyFormat = "$fmt_pieces (`(` $args^ `:` type($args) `)`)? attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def Clover_GetElementOp : CloverOp<"get_element", [Pure]> {
  let summary = "List element access operation";
  let description = [{
    Retrieves a single element of a list by integer index.

    When the index is a compile-time constant, cloverc normalizes Python's
    negative indices away (folding to a literal when the sequence length is
    statically known, or lowering to `len(sequence) + index` otherwise) and
    rejects any index it can prove is out of bounds. Runtime integer indices are
    passed directly, and target backends are expected to enforce bounds
    (`0 <= index < len(sequence)`).
  }];
  let arguments = (ins Clover_ListType:$sequence, Clover_IndexLikeType:$index);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$sequence `[` $index `]` attr-dict `:` functional-type(operands, $result)";
  let hasVerifier = 1;
}

def Clover_GetGlobalSymbolOp : CloverOp<"get_global_symbol", [Pure]> {
  let summary = "Get global symbol operation";
  let description = [{
    Retrieves a reference to a global type or enum as an SSA value.
    This is necessary because `func.func` is declared as `IsolatedFromAbove`,
    so we have to reference globals as MLIR Symbols. Symbols aren't SSA
    values, though, so we use this op to bridge the gap.
  }];
  let arguments = (ins FlatSymbolRefAttr:$name);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$name attr-dict `:` type($result)";
}

def Clover_GetInstanceMemberOp : CloverOp<"get_instance_member", [Pure]> {
  let summary = "Get instance member operation";
  let description = [{
    Get instance member operation.
  }];
  let arguments = (ins AnyType:$value, StrAttr:$member_name);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$value `[` $member_name `]` attr-dict `:` functional-type($value, $result)";
}

def Clover_GetScopedMemberOp : CloverOp<"get_scoped_member", [Pure]> {
  let summary = "Scoped member access operation";
  let description = [{
    Scoped member access operation, e.g., enum fields.
  }];
  let arguments = (ins AnyType:$value, StrAttr:$member_name);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$value `[` $member_name `]` attr-dict `:` functional-type($value, $result)";
}

def Clover_ListOp : CloverOp<"list", [Pure]> {
  let summary = "Declare list operation";
  let description = [{
    Declares a list value.
  }];
  let arguments = (ins Variadic<AnyType>:$elements);
  let results = (outs Clover_ListType:$result);
  let assemblyFormat = "($elements^ `:` type($elements))? attr-dict `:` qualified(type($result))";
  let hasVerifier = 1;
}

def Clover_SliceOp : CloverOp<"slice", [AllTypesMatch<["sequence", "result"]>, Pure]> {
  let summary = "List slice operation";
  let description = [{
    Extracts a contiguous subrange `[start, stop)` from `$sequence`, returning a
    `$result` of the same list type. Unlike `clover.get_element`, `$start` and
    `$stop` may be un-normalized (including negative constants or out-of-range
    values); target backends apply Python slice semantics by offsetting negative
    indices from `len($sequence)` and clamping endpoints to
    `[0, len($sequence)]` with `stop >= start`.
  }];
  let arguments = (ins
    Clover_ListType:$sequence,
    Clover_IndexLikeType:$start,
    Clover_IndexLikeType:$stop
  );
  let results = (outs Clover_ListType:$result);
  let assemblyFormat = "$sequence `[` $start `,` $stop `]` attr-dict `:` functional-type(operands, $result)";
}

def Clover_UnaryOp : CloverOp<"unaryop", [AllTypesMatch<["operand", "result"]>, Pure]> {
  let summary = "Unary operation";
  let description = [{
    Applies `$kind` to `$operand`.

    - `not` accepts only `i1`.
    - `neg` accepts floats and signed or signless integers wider than `i1`;
      unsigned integers are rejected because backends disagree on their
      negation (C++ wraps modulo 2^N, whereas Z3 integers are unbounded).
  }];
  let arguments = (ins
    Clover_UnaryOpKindAttr:$kind,
    Clover_NumericType:$operand
  );
  let results = (outs Clover_NumericType:$result);
  let assemblyFormat = "$kind $operand attr-dict `:` type($operand)";
  let hasVerifier = 1;
}

#endif // CLOVER_OPS_TD
