# Clover IR Dialect Reference

The `clover` MLIR dialect (`ir/`) is Clover's intermediate representation
between the Python-subset frontend (`cloverc/`), the IR cleanup driver
(`clover_opt/`), and both backends (`cpp_emitter/` and `z3_emitter/`). It
coexists with MLIR's `builtin`, `func`, `scf`, and `arith` dialects.

## Dialect Overview

*   **Dialect namespace:** `clover` (C++ class `mlir::clover::CloverDialect` in
    [ir/dialect.h](../ir/dialect.h))
*   **TableGen sources:** [ir/clover_dialect.td](../ir/clover_dialect.td),
    [ir/clover_types.td](../ir/clover_types.td),
    [ir/clover_attrs.td](../ir/clover_attrs.td), and
    [ir/clover_ops.td](../ir/clover_ops.td)

## Type System

Clover IR mixes built-in MLIR scalar/complex/function types with TableGen
`TypeDef`s (`ir/clover_types.td`) serialized by [types.py](../types.py):

### TableGen-Defined Types (`ir/clover_types.td`)

| Spelling | TableGen Def | Meaning |
| :--- | :--- | :--- |
| `!clover.attribute<StorageType>` | `Clover_AttributeType` | Opaque ODS attribute carrying its C++ storage type string (for example, `::mlir::ElementsAttr`). |
| `!clover.clover_type<KIND>` | `Clover_Type` | Meta/kinded Clover type parameterized by `RuntimeTypeKind` (such as `!clover.clover_type<ANY>` or `!clover.clover_type<TYPE_META>`). |
| `!clover.imported_mlir_type` | `Clover_ImportedMlirType` | Opaque handle for imported MLIR types without a native Clover IR representation (used for `QuantizedType`). |
| `!clover.list<T>` | `Clover_ListType` | Homogeneous sequence of element type `T` (used for shapes, variadic operands/results, and sequence attributes). |
| `!clover.none` | `Clover_NoneType` | Unit/void type for `None` and `OptionalType` branches. |
| `!clover.optional<T>` | `Clover_OptionalType` | Nullable value of inner type `T`. |
| `!clover.runtime_type` | `Clover_RuntimeType` | Polymorphic runtime-tagged value (such as `Any`, or union-constrained SSA operands/results wrapped as `!clover.value<!clover.runtime_type>`). |
| `!clover.string` | `Clover_StringType` | Dynamic character string value. |
| `!clover.typeref<Name>` | `Clover_TypeRefType` | Reference to a declared struct (`tensor`, `shaped`, `<dialect>.<Op>`) or enum symbol. |
| `!clover.value<T>` | `Clover_ValueType` | MLIR SSA value (`mlir::Value`) whose type constraint is `T`, distinguishing runtime SSA operands and results from compile-time attributes. Verifier allowlists non-zero-width MLIR integers, MLIR floats, MLIR `complex` of those element types, `Clover_ImportedMlirType`, `Clover_RuntimeType`, `Clover_StringType`, `Clover_TypeRefType`, and `Clover_Type` with `ANY` (rejecting null, `Clover_AttributeType`, `Clover_ListType`, `Clover_NoneType`, `Clover_OptionalType`, `Clover_ValueType`, non-`ANY` `Clover_Type`, `mlir::FunctionType`, `mlir::NoneType`, and other MLIR builtin/foreign types). Python's `ValueType` enforces the matching allowlist (also rejecting `EnumType`, `CloverType`, `TypeMetaType`, `ImportType`, and `UnresolvedListType`), preserves wildcard scalar/complex/quantized constraints on `concretize()`, and erases wildcard scalar/complex inner types to `!clover.value<!clover.clover_type<ANY>>` in `to_mlir_type()`. Note: C++ allows any `mlir::FloatType` (matching the rest of Clover IR rather than duplicating the 15 `FloatFormat` variants) and cannot distinguish enum vs. struct `Clover_TypeRefType`s without a symbol table. |

### Built-In MLIR Types Used Directly

| Clover Type (`types.py`) | MLIR Type in Clover IR | Notes |
| :--- | :--- | :--- |
| `BoolType` | `i1` | 1-bit signless integer. |
| `IntegerType` | `iN`, `siN`, `uiN` | Default DSL `int` lowers to `si64`; `scf.for` bounds use signless `i64`. |
| `FloatType` | `bf16`, `f16`, `f32`, `f64`, `f8E4M3FN`, etc. | Supports all 15 `FloatFormat` values from `floating_point.py`. |
| `ComplexType` | `complex<T>` | Built-in MLIR `ComplexType` wrapping a concretized element type. |
| `FunctionType` | `(args...) -> (results...)` | Standard `mlir::FunctionType` on `func.func`. |

## Attributes and Enumerations (`ir/clover_attrs.td`)

| Attribute | Values (Numeric Code -> Mnemonic) |
| :--- | :--- |
| `Clover_BinOpKindAttr` | `0=add`, `1=sub`, `2=mul`, `3=div`, `4=floordiv`, `5=mod`, `6=lshift`, `7=rshift`, `8=bitor`, `9=bitxor`, `10=bitand`, `11=logical_and`, `12=logical_or` |
| `Clover_ComparePredAttr` | `0=eq`, `1=ne`, `2=lt`, `3=le`, `4=gt`, `5=ge` |
| `Clover_RuntimeTypeKindEnum` | `0=ANY`, `1=TYPE_META` |
| `Clover_UnaryOpKindAttr` | `0=not`, `1=neg` |

## Operations (`ir/clover_ops.td`)

| Op | Traits | Summary & Notes |
| :--- | :--- | :--- |
| `clover.assert_` | — | Asserts `i1:$condition` with `!clover.string:$message`. Optional attributes: `clover_divergence` (parsed from `# clover: <kind>(<DOC> #<N>)`) and `clover_implicit_ods` (marks assertions synthesized from ODS constraints). |
| `clover.binop` | `AllTypesMatch`, `Pure` | Evaluates `BinOpKind` on `$lhs`, `$rhs`. Marked `Pure` (`NoMemoryEffect`), which is sound under CSE/DCE because CSE only deduplicates dominated expressions. |
| `clover.call` | — | Calls `$callee` (`SymbolRefAttr`) with variadic `$args`. Intentionally omits `CallOpInterface` since no current pass requires its interface methods. |
| `clover.cast` | `Pure` | Casts between Clover types (for example, `si64` <-> `i64` loop bounds, `!clover.value<!clover.typeref<tensor>>` <-> `!clover.value<!clover.typeref<shaped>>`, `tensor` <-> `shaped`, or narrowing `!clover.value<!clover.runtime_type>` / `!clover.runtime_type`). |
| `clover.compare` | `AllTypesMatch`, `Pure` | Evaluates `ComparePred` on `$lhs`, `$rhs` -> `i1`. |
| `clover.contains` | `Pure` | Runtime sequence membership test (`$element in $sequence` -> `i1`). Compile-time lists unroll in `cloverc`; runtime sequences use `clover.contains`. |
| `clover.declare_builtin_type` | `SymbolName`, `Symbol` | Module-scope declaration of a built-in Clover type symbol (`CloverSymbolOp`, always public visibility). |
| `clover.declare_enum` | `SymbolName`, `Symbol` | Module-scope enum declaration with `ArrayAttr:$values`. |
| `clover.declare_fn` | `SymbolName`, `Symbol` | Module-scope external/builtin function signature (`TypeAttr:$function_type`). |
| `clover.declare_struct` | `SymbolName`, `Symbol` | Module-scope struct or MLIR op schema declaration (`ArrayAttr:$members`, optional `mlir_op_name`, optional `parent`; see below). |
| `clover.format` | `Pure` | Runtime f-string interpolation interleaving `StrArrayAttr:$fmt_pieces` (`N + 1` strings) with `N` variadic `$args` -> `!clover.string`. |
| `clover.get_element` | `Pure` | Runtime list element access `$sequence[$index]`; backends enforce `0 <= index < len(sequence)`. |
| `clover.get_global_symbol` | `Pure` | Materializes a global type or enum `FlatSymbolRefAttr:$name` as an SSA value inside `IsolatedFromAbove` `func.func` bodies. |
| `clover.get_instance_member` | `Pure` | Reads field `$member_name` from a struct/op SSA value (`self.input`), reads `.type` from `!clover.value<T>` or `!clover.attribute<...>` as `!clover.clover_type<TYPE_META>`, reads `.shape`/`.element_type` from shaped `!clover.clover_type<TYPE_META>`, or unwraps `!clover.optional<T>` via `"value"`. |
| `clover.get_scoped_member` | `Pure` | Reads a scoped member such as an enum constant (`$value["NAME"]`). |
| `clover.list` | `Pure` | Constructs a list value from variadic `$elements`. |
| `clover.literal` | `Pure`, `ConstantLike` | Declares scalar boolean, integer, float, or string constants (`hasFolder = 1`). |
| `clover.slice` | `AllTypesMatch`, `Pure` | Extracts `$sequence[$start:$stop]` with Python negative-index offset and clamping semantics. |
| `clover.unaryop` | `AllTypesMatch`, `Pure` | Evaluates `UnaryOpKind` (`not`, `neg`) on `$operand`. |

### `clover.declare_struct` Metadata Contract

`cloverc` emits a `clover.declare_struct` op for every value struct (`shaped`,
`tensor`) and verified MLIR op (`<dialect>.<Op>`). `cpp_emitter`, `z3_emitter`,
and `testing/mlir_bridge.py` all rely on its metadata:

*   **Op-level attributes:**
    *   `cpp_namespace` (`StrAttr`, optional): Normalized C++ namespace for the
        op's dialect (also attached to `clover.declare_enum`), consumed by
        `cpp_emitter/namespaces.py` alongside the module-level
        `clover.cpp_namespace` attribute.
    *   `mlir_op_name` (`StrAttr`, optional): Full MLIR mnemonic (for example,
        `"tensor.concat"`). Absent on non-op structs (`tensor`, `shaped`).
    *   `parent` (`StrAttr`, optional): Supertype struct name (for example,
        `"shaped"` on `tensor`). Stored as a plain string rather than a symbol
        ref so `symbol-dce` can still remove unused parent declarations.
    *   Additional ODS count/segment attributes consumed by `cpp_emitter` and
        `mlir_bridge`: `num_operands`, `num_results`, `min_operands`,
        `min_results`, `has_operand_segments`, and `has_result_segments`.
*   **Per-member `DictAttr` entries in `$members`:**
    *   `name` (`StringAttr`), `type` (`TypeAttr`): Field identifier and Clover
        IR type.
    *   `ods_operand_index` / `ods_result_index` (`IntegerAttr`, optional):
        0-based ODS operand/result group index so `cpp_emitter` emits untyped
        `getODSOperands(i)` / `getODSResults(i)` calls instead of unchecked typed
        getters.
    *   `is_attr`, `is_optional`, `is_variadic` (`BoolAttr`, optional): ODS role
        and arity flags.
    *   `cpp_type` (`StringAttr`, optional): Underlying ODS C++ getter/storage
        type (for example, `"::mlir::DenseIntElementsAttr"`).
    *   `attr_summary` (`StringAttr`, optional): TableGen constraint summary for
        upstream-matching ODS error diagnostics.
    *   `allowed_values` (`ArrayAttr` of `StringAttr`, optional): Allowed string
        literals for string-based enum attributes.
