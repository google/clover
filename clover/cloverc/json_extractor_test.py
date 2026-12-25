# Copyright 2026 The Clover authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for the JSON extractor module of the CloverC compiler."""

import json
from typing import Any

from absl.testing import absltest
from clover import types as cloverc_types
from clover import utils
from clover.cloverc import builtins
from clover.cloverc import json_extractor
from clover.cloverc import scope as cloverc_scope
from mlir import ir


class JsonExtractorTest(absltest.TestCase):
  """Unit tests for json_extractor.py."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.allow_unregistered_dialects = True
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())
    self.module = ir.Module.create()
    self.enter_context(ir.InsertionPoint(self.module.body))

  def test_get_all_records_empty(self):
    """Verifies _get_all_records returns empty list for empty schema."""
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor({}, scope, dialect_prefix="test")
    records = extractor._get_all_records()
    self.assertEqual(records, [])

  def test_get_all_records_full(self):
    """Verifies _get_all_records extracts all fields correctly."""
    schema = {
        "MyOp": {
            "!superclasses": ["Op"],
            "opName": "my_op",
            "arguments": {
                "args": [
                    [{"def": "I64"}, "arg1"],
                ]
            },
            "results": {"args": [[{"def": "I32"}, "result1"]]},
        },
        "MyEnum": {
            "!superclasses": ["EnumAttrInfo"],
            "className": "MyEnum",
            "enumerants": [{"def": "MyEnumCase"}],
        },
        "MyEnumCase": {
            "str": "case1",
            "value": 1,
        },
        "MyAttr": {
            "!superclasses": ["EnumAttr"],
            "cppClassName": "MyAttr",
            "enum": {"def": "MyEnum"},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    records = extractor._get_all_records()
    self.assertLen(records, 3)

    op_record = next(
        r for r in records if isinstance(r, json_extractor.OpRecord)
    )
    self.assertEqual(op_record.json_name, "MyOp")
    self.assertEqual(op_record.cpp_name, "test.MyOp")
    self.assertEqual(op_record.op_name, "my_op")
    self.assertLen(op_record.args, 1)
    self.assertEqual(op_record.args[0].name, "arg1")
    self.assertEqual(op_record.args[0].type, "I64")
    self.assertLen(op_record.results, 1)
    self.assertEqual(op_record.results[0].name, "result1")
    self.assertEqual(op_record.results[0].type, "I32")

    enum_record = next(
        r for r in records if isinstance(r, json_extractor.EnumRecord)
    )
    self.assertEqual(enum_record.json_name, "MyEnum")
    self.assertEqual(enum_record.cpp_name, "MyEnum")
    self.assertLen(enum_record.values, 1)
    self.assertEqual(enum_record.values[0].name, "case1")
    self.assertEqual(enum_record.values[0].value, 1)

    attr_record = next(
        r for r in records if isinstance(r, json_extractor.AttrRecord)
    )
    self.assertEqual(attr_record.json_name, "MyAttr")
    self.assertEqual(attr_record.cpp_name, "test.MyAttr")
    self.assertEqual(attr_record.value_type, "MyEnum")

  def test_analyze_op(self):
    """Verifies _analyze_op produces typed OdsOpSpec and OdsMemberSpec models."""
    schema = {
        "MyOp": {
            "!superclasses": ["Op"],
            "arguments": {
                "args": [
                    [{"def": "Tensor"}, "input_t"],
                    [{"def": "MyAttr"}, "attr1"],
                ]
            },
            "results": {
                "args": [
                    [{"def": "Tensor"}, "output_t"],
                ]
            },
        },
        "MyAttr": {
            "!superclasses": ["Attr"],
            "summary": "custom test attribute",
        },
        "Tensor": {
            "!superclasses": ["TypeConstraint", "Type", "TensorOf"],
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    records = extractor._get_all_records()
    op_record = next(
        r for r in records if isinstance(r, json_extractor.OpRecord)
    )
    op_spec = extractor._analyze_op(op_record)

    self.assertIsInstance(op_spec, json_extractor.OdsOpSpec)
    self.assertEqual(op_spec.cpp_name, "test.MyOp")
    self.assertEqual(op_spec.json_name, "MyOp")
    self.assertEqual(op_spec.num_operands, 1)
    self.assertEqual(op_spec.min_operands, 1)
    self.assertEqual(op_spec.num_results, 1)
    self.assertEqual(op_spec.min_results, 1)
    self.assertFalse(op_spec.has_operand_segments)
    self.assertFalse(op_spec.has_result_segments)

    self.assertIn("input_t", op_spec.members)
    in_mem = op_spec.members["input_t"]
    self.assertIsInstance(in_mem, json_extractor.OdsMemberSpec)
    self.assertEqual(in_mem.name, "input_t")
    self.assertEqual(in_mem.ods_operand_index, 0)
    self.assertFalse(in_mem.is_attr)
    self.assertFalse(in_mem.is_optional)
    self.assertFalse(in_mem.is_variadic)

    self.assertIn("attr1", op_spec.members)
    attr_mem = op_spec.members["attr1"]
    self.assertEqual(attr_mem.name, "attr1")
    self.assertTrue(attr_mem.is_attr)
    self.assertEqual(attr_mem.attr_summary, "custom test attribute")

    self.assertIn("output_t", op_spec.members)
    out_mem = op_spec.members["output_t"]
    self.assertEqual(out_mem.name, "output_t")
    self.assertEqual(out_mem.ods_result_index, 0)
    self.assertFalse(out_mem.is_attr)

  def test_get_all_records_ignores_non_dict_and_bang(self):
    """Verifies _get_all_records ignores non-dict values and bang keys."""
    schema = {
        "valid_op": {
            "!superclasses": ["Op"],
            "arguments": {"args": []},
            "results": {"args": []},
        },
        "ignored_string": "value",
        "!ignored_bang": {"foo": "bar"},
    }
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    records = extractor._get_all_records()
    self.assertLen(records, 1)
    self.assertEqual(records[0].json_name, "valid_op")

  def test_attr_record_get_dependencies(self):
    """Verifies AttrRecord.get_dependencies extracts dependencies correctly."""
    record = json_extractor.AttrRecord(
        json_name="MyAttr",
        cpp_name="test.MyAttrClass",
        value_type="SomeType",
    )
    self.assertEqual(record.get_dependencies(), {"SomeType"})

  def test_enum_record_get_dependencies(self):
    """Verifies EnumRecord.get_dependencies returns empty set."""
    record = json_extractor.EnumRecord("MyEnum", "MyEnum", [])
    self.assertEqual(record.get_dependencies(), set())

  def test_op_record_get_dependencies(self):
    """Verifies OpRecord.get_dependencies extracts dependencies correctly."""
    record = json_extractor.OpRecord(
        json_name="MyOp",
        cpp_name="test.MyOp",
        args=[json_extractor.OpArg(name="arg1", type="int")],
        results=[json_extractor.OpArg(name="result1", type="float")],
    )
    self.assertEqual(record.get_dependencies(), {"int", "float"})

  def test_process_op_mlir_op_name(self):
    """Verifies process_op sets mlir_op_name attribute when op_name is present."""
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    schema = {
        "I64": {
            "!superclasses": ["Type"],
            "summary": "64-bit integer",
        },
        "I32": {
            "!superclasses": ["Type"],
            "summary": "32-bit integer",
        },
    }
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="tfl"
    )
    record = json_extractor.OpRecord(
        json_name="TFL_ReshapeOp",
        cpp_name="tfl.reshape",
        args=[json_extractor.OpArg(name="input", type="I64")],
        results=[json_extractor.OpArg(name="output", type="I32")],
        op_name="reshape",
    )
    extractor.process_op(record)
    struct_ops = [
        op
        for op in self.module.body.operations
        if op.name == "clover.declare_struct"
    ]
    self.assertNotEmpty(struct_ops)
    struct_op = struct_ops[-1]
    self.assertIn("mlir_op_name", struct_op.attributes)
    self.assertEqual(
        ir.StringAttr(struct_op.attributes["mlir_op_name"]).value,
        "tfl.reshape",
    )

  def test_load_types_from_json_cycle(self):
    """Verifies load_types_from_json raises ValueError on dependency cycles."""
    scope = cloverc_scope.Scope(parent=None)
    schema = {
        "A": {
            "!superclasses": ["Op"],
            "arguments": {"args": [[{"def": "B"}, "b"]]},
            "results": {"args": []},
        },
        "B": {
            "!superclasses": ["Op"],
            "arguments": {"args": [[{"def": "A"}, "a"]]},
            "results": {"args": []},
        },
    }
    with self.assertRaisesRegex(ValueError, "Cycle detected"):
      json_extractor.load_types_from_json(schema, scope, dialect_prefix="test")

  def test_load_types_from_json_toposort(self):
    """Verifies load_types_from_json processes records in topological order."""
    schema = {
        "TypeB": {
            "!superclasses": ["Op"],
            "arguments": {"args": [[{"def": "TypeA"}, "arg1"]]},
            "results": {"args": []},
        },
        "TypeA": {
            "!superclasses": ["EnumAttrInfo"],
            "className": "TypeA",
            "enumerants": [],
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    json_extractor.load_types_from_json(schema, scope, dialect_prefix="test")
    self.assertTrue(scope.has_type("TypeA"))
    self.assertTrue(scope.has_type("test.TypeB"))

  def test_process_enum(self):
    """Verifies process_enum registers enum type and symbol correctly."""
    scope = cloverc_scope.Scope(parent=None)
    record = json_extractor.EnumRecord(
        "MyEnum", "test.MyEnum", [json_extractor.EnumValue("case1", 1)]
    )
    extractor = json_extractor.JsonExtractor({}, scope, dialect_prefix="test")
    extractor.process_enum(record)

    self.assertTrue(scope.has_type("test.MyEnum"))
    enum_type = scope.get_type("test.MyEnum")
    self.assertIsInstance(enum_type, cloverc_types.EnumType)
    self.assertEqual(enum_type.values, ["case1"])
    self.assertTrue(scope.get_symbol("test.MyEnum"))
    self.assertEqual(extractor.json_to_better_name.get("MyEnum"), "test.MyEnum")

  def test_process_attr_with_value_type(self):
    """Verifies process_attr aliases the attribute type correctly."""
    scope = cloverc_scope.Scope(parent=None)
    enum_type = cloverc_types.EnumType("test.MyEnum", ["VAL1", "VAL2"])
    scope.add_type("test.MyEnum", enum_type)

    extractor = json_extractor.JsonExtractor({}, scope, dialect_prefix="test")
    extractor.json_to_better_name["MyEnumRef"] = "test.MyEnum"

    record = json_extractor.AttrRecord(
        json_name="MyAttr",
        cpp_name="test.MyAttrClass",
        value_type="MyEnumRef",
    )
    extractor.process_attr(record)
    self.assertEqual(extractor.json_to_better_name.get("MyAttr"), "test.MyEnum")

  def test_process_attr_unknown_value_type_raises(self):
    """Verifies process_attr raises ValueError on unknown value type."""
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor({}, scope, dialect_prefix="test")
    record = json_extractor.AttrRecord(
        json_name="MyAttr",
        cpp_name="test.MyAttrClass",
        value_type="UnknownType",
    )
    with self.assertRaisesRegex(
        ValueError,
        "Type 'UnknownType' referenced but missing from schema.*referenced by"
        " 'MyAttr'",
    ):
      extractor.process_attr(record)

  def test_process_op_with_resolved_types(self):
    """Verifies process_op registers Op as StructType with resolved types."""
    scope = cloverc_scope.Scope(parent=None)
    scope.add_type("int", cloverc_types.IntegerType())
    scope.add_type("float", cloverc_types.FloatType())

    extractor = json_extractor.JsonExtractor(
        {
            "SI64": {"!superclasses": ["BuildableType", "SI"], "bitwidth": 64},
            "F32": {"!superclasses": ["BuildableType", "F"]},
        },
        scope,
        dialect_prefix="test",
    )
    extractor.json_to_better_name["int_json"] = "int"
    extractor.json_to_better_name["float_json"] = "float"

    record = json_extractor.OpRecord(
        json_name="MyOp",
        cpp_name="test.MyOp",
        args=[
            json_extractor.OpArg(name="arg1", type="int_json"),
            json_extractor.OpArg(name="op_arg", type="SI64"),
        ],
        results=[
            json_extractor.OpArg(name="result1", type="float_json"),
            json_extractor.OpArg(name="op_result", type="F32"),
        ],
    )
    extractor.process_op(record)

    self.assertTrue(scope.has_type("test.MyOp"))
    op_type = scope.get_type("test.MyOp")
    self.assertIsInstance(op_type, cloverc_types.StructType)
    self.assertEqual(op_type.mnemonic(), "test.MyOp")
    self.assertEqual(op_type.get_member("arg1").mnemonic(), "i*")
    self.assertEqual(op_type.get_member("result1").mnemonic(), "f32")
    self.assertEqual(op_type.get_member("op_arg").mnemonic(), "value<si64>")
    self.assertEqual(op_type.get_member("op_result").mnemonic(), "value<f32>")
    self.assertTrue(scope.get_symbol("test.MyOp"))

    # Verify that the declare_struct op was emitted.
    module_str = str(self.module)
    self.assertIn("clover.declare_struct", module_str)
    self.assertIn('sym_name = "test.MyOp"', module_str)
    self.assertIn(
        '{is_attr = true, is_optional = false, name = "arg1", type = si64}',
        module_str,
    )
    self.assertIn(
        '{is_attr = true, is_optional = false, name = "result1", type = f32}',
        module_str,
    )
    self.assertIn(
        '{is_optional = false, is_variadic = false, name = "op_arg",'
        ' ods_operand_index = 0 : i64, type = !clover.value<si64>}',
        module_str,
    )
    self.assertIn(
        '{is_optional = false, is_variadic = false, name = "op_result",'
        ' ods_result_index = 0 : i64, type = !clover.value<f32>}',
        module_str,
    )

  def test_process_op_operand_result_count_and_segment_metadata(self):
    """Verifies process_op records count, segment, and optionality metadata."""
    scope = cloverc_scope.Scope(parent=None)
    schema = {
        "TestOp": {
            "traits": [
                {"def": "AttrSizedOperandSegments", "kind": "def"},
            ],
        },
        "MyAttr": {"!superclasses": ["Attr", "AttrConstraint"]},
        "RequiredTensor": {
            "!superclasses": ["TensorOf"],
            "cppClassName": "::mlir::TensorType",
        },
        "OptTensor": {
            "!superclasses": ["Optional"],
            "baseType": {"def": "RequiredTensor"},
            "cppClassName": "::mlir::TensorType",
        },
        "VariadicTensor": {
            "!superclasses": ["Variadic"],
            "baseType": {"def": "RequiredTensor"},
            "cppClassName": "::mlir::TensorType",
        },
    }
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test", wrap_ssa_values=True
    )
    extractor.json_to_better_name["MyAttr"] = "i32"
    record = json_extractor.OpRecord(
        json_name="TestOp",
        cpp_name="test.TestOp",
        args=[
            json_extractor.OpArg(name="attr", type="MyAttr"),
            json_extractor.OpArg(name="required_op", type="RequiredTensor"),
            json_extractor.OpArg(name="opt_op", type="OptTensor"),
            json_extractor.OpArg(name="variadic_op", type="VariadicTensor"),
        ],
        results=[
            json_extractor.OpArg(name="required_res", type="RequiredTensor"),
            json_extractor.OpArg(name="opt_res", type="OptTensor"),
        ],
    )
    extractor.process_op(record)

    module_str = str(self.module)
    self.assertIn("has_operand_segments = true", module_str)
    self.assertIn("has_result_segments = false", module_str)
    self.assertIn("min_operands = 1 : i64", module_str)
    self.assertIn("min_results = 1 : i64", module_str)
    self.assertIn("num_operands = 3 : i64", module_str)
    self.assertIn("num_results = 2 : i64", module_str)
    self.assertIn(
        '{is_optional = false, is_variadic = false, name = "required_op",'
        " ods_operand_index = 0 : i64, type ="
        " !clover.value<!clover.runtime_type>}",
        module_str,
    )
    self.assertIn(
        '{cpp_type = "::mlir::Value", is_optional = true, is_variadic = false,'
        ' name = "opt_op", ods_operand_index = 1 : i64, type ='
        " !clover.optional<!clover.value<!clover.runtime_type>>}",
        module_str,
    )
    self.assertIn(
        '{cpp_type = "::mlir::Operation::operand_range", is_optional = false,'
        ' is_variadic = true, name = "variadic_op", ods_operand_index = 2 :'
        " i64, type = !clover.list<!clover.value<!clover.runtime_type>>}",
        module_str,
    )
    self.assertIn(
        '{is_optional = false, is_variadic = false, name = "required_res",'
        " ods_result_index = 0 : i64, type ="
        " !clover.value<!clover.runtime_type>}",
        module_str,
    )
    self.assertIn(
        '{cpp_type = "::mlir::Value", is_optional = true, is_variadic = false,'
        ' name = "opt_res", ods_result_index = 1 : i64, type ='
        " !clover.optional<!clover.value<!clover.runtime_type>>}",
        module_str,
    )

  def test_process_op_fallback_to_runtime_type(self):
    """Verifies process_op falls back to RuntimeType for unresolved types."""
    scope = cloverc_scope.Scope(parent=None)
    record = json_extractor.OpRecord(
        "MyOp",
        "test.MyOp",
        [json_extractor.OpArg("arg1", "I64")],
        [json_extractor.OpArg("result1", "I32")],
    )
    schema = {
        "I64": {"!superclasses": []},
        "I32": {"!superclasses": []},
    }
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test", wrap_ssa_values=True
    )
    extractor.process_op(record)

    self.assertTrue(scope.has_type("test.MyOp"))
    op_type = scope.get_type("test.MyOp")
    self.assertIsInstance(op_type, cloverc_types.StructType)
    self.assertEqual(op_type.mnemonic(), "test.MyOp")
    self.assertEqual(
        op_type.get_member("arg1"),
        cloverc_types.ValueType(cloverc_types.RuntimeType()),
    )
    self.assertEqual(
        op_type.get_member("result1"),
        cloverc_types.ValueType(cloverc_types.RuntimeType()),
    )

  def test_process_op_unknown_arg_raises(self):
    """Verifies process_op raises ValueError on unknown argument types."""
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor({}, scope, dialect_prefix="test")
    record = json_extractor.OpRecord(
        json_name="MyOp",
        cpp_name="test.MyOp",
        args=[json_extractor.OpArg(name="arg1", type="UnknownType")],
        results=[],
    )
    with self.assertRaisesRegex(
        ValueError,
        "Type 'UnknownType' referenced but missing from schema.*referenced by"
        " 'MyOp \\(arg: arg1\\)'",
    ):
      extractor.process_op(record)

  def test_detect_dialect_prefix(self):
    """Verifies dialect prefix detection from schema."""
    schema = {
        "MyDialect": {
            "!superclasses": ["Dialect"],
            "cppNamespace": "::mlir::foo",
            "name": "foo",
        }
    }
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor(schema, scope)
    self.assertEqual(extractor.dialect_prefix, "foo")
    self.assertEqual(extractor.cpp_namespace, "mlir::foo")

  def test_detect_dialect_prefix_multi_dialect_prefers_op_dialect(self):
    """Verifies dialect prefix prefers Op.opDialect with multiple Dialects."""
    schema = {
        "Quant_Dialect": {
            "!superclasses": ["Dialect"],
            "cppNamespace": "::mlir::quant",
            "name": "quant",
        },
        "TFL_Dialect": {
            "!superclasses": ["Dialect"],
            "cppNamespace": "::mlir::TFL",
            "name": "tfl",
        },
        "TFL_OneHotOp": {
            "!superclasses": ["Op"],
            "opDialect": {"def": "TFL_Dialect"},
            "arguments": {"args": []},
            "results": {"args": []},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.load_types_from_json(schema, scope)
    self.assertEqual(extractor.dialect_prefix, "tfl")
    self.assertEqual(extractor.cpp_namespace, "mlir::TFL")
    module_str = str(self.module)
    self.assertIn('cpp_namespace = "mlir::TFL"', module_str)

  def test_detect_dialect_prefix_multi_op_dialect_raises(self):
    """Verifies ValueError when Ops belong to multiple dialects."""
    schema = {
        "Foo_Dialect": {"!superclasses": ["Dialect"], "name": "foo"},
        "TFL_Dialect": {"!superclasses": ["Dialect"], "name": "tfl"},
        "Foo_Op": {
            "!superclasses": ["Op"],
            "opDialect": {"def": "Foo_Dialect"},
            "arguments": {"args": []},
            "results": {"args": []},
        },
        "TFL_Op": {
            "!superclasses": ["Op"],
            "opDialect": {"def": "TFL_Dialect"},
            "arguments": {"args": []},
            "results": {"args": []},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    with self.assertRaisesRegex(
        ValueError,
        r"Multiple Op dialects found in schema \(foo, tfl\); pass an explicit"
        r" --dialect_prefix\.",
    ):
      json_extractor.JsonExtractor(schema, scope)

  def test_detect_dialect_prefix_multi_dialect_no_ops_raises(self):
    """Verifies ValueError with multiple Dialects and no Ops."""
    schema = {
        "Quant_Dialect": {"!superclasses": ["Dialect"], "name": "quant"},
        "TFL_Dialect": {"!superclasses": ["Dialect"], "name": "tfl"},
    }
    scope = cloverc_scope.Scope(parent=None)
    with self.assertRaisesRegex(
        ValueError,
        r"Multiple Dialects found in schema \(quant, tfl\) and no Ops specify"
        r" opDialect; pass an explicit --dialect_prefix\.",
    ):
      json_extractor.JsonExtractor(schema, scope)

  def test_detect_dialect_prefix_no_dialect_raises(self):
    """Verifies ValueError when no Dialect is found in schema."""
    scope = cloverc_scope.Scope(parent=None)
    with self.assertRaisesRegex(
        ValueError,
        r"No Dialect found in schema; pass an explicit --dialect_prefix\.",
    ):
      json_extractor.JsonExtractor({}, scope)

  def test_detect_dialect_prefix_explicit_override_wins(self):
    """Verifies explicit dialect_prefix overrides multi-dialect ambiguity."""
    schema = {
        "Foo_Dialect": {
            "!superclasses": ["Dialect"],
            "cppNamespace": "::mlir::foo",
            "name": "foo",
        },
        "TFL_Dialect": {
            "!superclasses": ["Dialect"],
            "cppNamespace": "::mlir::TFL",
            "name": "tfl",
        },
        "Foo_Op": {
            "!superclasses": ["Op"],
            "opDialect": {"def": "Foo_Dialect"},
            "arguments": {"args": []},
            "results": {"args": []},
        },
        "TFL_Op": {
            "!superclasses": ["Op"],
            "opDialect": {"def": "TFL_Dialect"},
            "arguments": {"args": []},
            "results": {"args": []},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="tfl"
    )
    self.assertEqual(extractor.dialect_prefix, "tfl")
    self.assertEqual(extractor.cpp_namespace, "mlir::TFL")

  def test_record_cpp_namespace_prefers_record_attribute_and_normalizes(self):
    """Verifies process_enum and process_op prefer per-record cppNamespace."""
    schema = {
        "TFL_Dialect": {
            "!superclasses": ["Dialect"],
            "cppNamespace": "::mlir::TFL",
            "name": "tfl",
        },
        "CustomEnum": {
            "!superclasses": ["EnumAttrInfo"],
            "className": "CustomEnum",
            "cppNamespace": "::mlir::custom::enums",
            "enumerants": [{"def": "CustomEnumCase"}],
        },
        "FallbackEnum": {
            "!superclasses": ["EnumAttrInfo"],
            "className": "FallbackEnum",
            "enumerants": [{"def": "CustomEnumCase"}],
        },
        "CustomEnumCase": {
            "str": "CASE_A",
            "value": 0,
        },
        "CustomOp": {
            "!superclasses": ["Op"],
            "cppNamespace": " ::mlir::custom::ops ",
            "opDialect": {"def": "TFL_Dialect"},
            "arguments": {"args": []},
            "results": {"args": []},
        },
        "FallbackOp": {
            "!superclasses": ["Op"],
            "opDialect": {"def": "TFL_Dialect"},
            "arguments": {"args": []},
            "results": {"args": []},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    json_extractor.load_types_from_json(schema, scope)
    ops_by_sym = {
        ir.StringAttr(op.operation.attributes["sym_name"]).value: op.operation
        for op in self.module.body.operations
        if "sym_name" in op.operation.attributes
    }
    self.assertEqual(
        ir.StringAttr(
            ops_by_sym["CustomEnum"].attributes["cpp_namespace"]
        ).value,
        "mlir::custom::enums",
    )
    self.assertEqual(
        ir.StringAttr(
            ops_by_sym["FallbackEnum"].attributes["cpp_namespace"]
        ).value,
        "mlir::TFL",
    )
    self.assertEqual(
        ir.StringAttr(
            ops_by_sym["tfl.CustomOp"].attributes["cpp_namespace"]
        ).value,
        "mlir::custom::ops",
    )
    self.assertEqual(
        ir.StringAttr(
            ops_by_sym["tfl.FallbackOp"].attributes["cpp_namespace"]
        ).value,
        "mlir::TFL",
    )

  def test_resolve_type_default_valued_optional(self):
    """Verifies resolve_type handles DefaultValuedOptionalAttr correctly."""
    schema = {
        "MyDefaultOptAttr": {
            "!superclasses": ["DefaultValuedOptionalAttr"],
            "baseAttr": {"def": "MyAttr"},
        },
        "MyAttr": {
            "!superclasses": ["EnumAttr"],
            "enum": {"def": "MyEnum"},
            "cppClassName": "MyAttrClass",
        },
        "MyEnum": {
            "!superclasses": ["EnumAttrInfo"],
            "className": "MyEnum",
            "enumerants": [{"def": "MyEnumCase"}],
        },
        "MyEnumCase": {
            "str": "case1",
            "value": 1,
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    extractor.json_to_better_name["MyEnum"] = "test.MyEnum"
    enum_type = cloverc_types.EnumType("test.MyEnum", ["case1"])
    scope.add_type("test.MyEnum", enum_type)

    # The ODS getter returns the default when absent: never `None`.
    self.assertEqual(extractor.resolve_type("MyDefaultOptAttr"), enum_type)

  def test_resolve_type_default_valued(self):
    """Verifies resolve_type handles DefaultValuedAttr by returning base type."""
    schema = {
        "MyDefaultAttr": {
            "!superclasses": ["DefaultValuedAttr"],
            "baseAttr": {"def": "MyAttr"},
        },
        "MyAttr": {
            "!superclasses": ["EnumAttr"],
            "enum": {"def": "MyEnum"},
            "cppClassName": "MyAttrClass",
        },
        "MyEnum": {
            "!superclasses": ["EnumAttrInfo"],
            "className": "MyEnum",
            "enumerants": [{"def": "MyEnumCase"}],
        },
        "MyEnumCase": {
            "str": "case1",
            "value": 1,
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    extractor.json_to_better_name["MyEnum"] = "test.MyEnum"
    enum_type = cloverc_types.EnumType("test.MyEnum", ["case1"])
    scope.add_type("test.MyEnum", enum_type)

    resolved = extractor.resolve_type("MyDefaultAttr")
    self.assertEqual(resolved, enum_type)

  def test_resolve_type_confined(self):
    """Verifies resolve_type handles ConfinedAttr by returning base type."""
    schema = {
        "MyConfinedAttr": {
            "!superclasses": ["ConfinedAttr"],
            "baseAttr": {"def": "MyAttr"},
        },
        "MyAttr": {
            "!superclasses": ["EnumAttr"],
            "enum": {"def": "MyEnum"},
            "cppClassName": "MyAttrClass",
        },
        "MyEnum": {
            "!superclasses": ["EnumAttrInfo"],
            "className": "MyEnum",
            "enumerants": [{"def": "MyEnumCase"}],
        },
        "MyEnumCase": {
            "str": "case1",
            "value": 1,
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    extractor.json_to_better_name["MyEnum"] = "test.MyEnum"
    enum_type = cloverc_types.EnumType("test.MyEnum", ["case1"])
    scope.add_type("test.MyEnum", enum_type)

    resolved = extractor.resolve_type("MyConfinedAttr")
    self.assertEqual(resolved, enum_type)

  def test_load_types_with_optional_attr_sorting(self):
    """Verifies load_types_from_json sorts optional attribute dependencies."""
    schema = {
        "MyOp": {
            "!superclasses": ["Op"],
            "arguments": {
                "args": [
                    [{"def": "MyOptAttr"}, "arg1"],
                ]
            },
            "results": {"args": []},
        },
        "MyOptAttr": {
            "!superclasses": ["OptionalAttr"],
            "baseAttr": {"def": "MyAttr"},
        },
        "MyAttr": {
            "!superclasses": ["EnumAttr"],
            "enum": {"def": "MyEnum"},
            "cppClassName": "MyAttr",
        },
        "MyEnum": {
            "!superclasses": ["EnumAttrInfo"],
            "className": "MyEnum",
            "enumerants": [{"def": "MyEnumCase"}],
        },
        "MyEnumCase": {
            "str": "case1",
            "value": 1,
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    json_extractor.load_types_from_json(schema, scope, dialect_prefix="test")
    self.assertTrue(scope.has_type("test.MyOp"))

  def test_unnamed_operand_and_result(self):
    """Verifies unnamed arguments and results get default names."""
    schema = {
        "MyOp": {
            "!superclasses": ["Op"],
            "arguments": {
                "args": [
                    [{"def": "AnyType"}, None],  # Unnamed!
                    [{"def": "TEST_DeviceTypeAttr"}, "device_type"],
                ]
            },
            "results": {
                "args": [
                    [{"def": "AnyType"}, None],  # Unnamed!
                ]
            },
        }
    }
    scope = cloverc_scope.Scope(parent=None)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    records = extractor._get_all_records()
    self.assertLen(records, 1)

    op_records = [r for r in records if isinstance(r, json_extractor.OpRecord)]
    self.assertLen(op_records, 1)
    op_record = op_records[0]
    self.assertLen(op_record.args, 2)
    self.assertEqual(op_record.args[0].name, "operand_0")
    self.assertEqual(op_record.args[0].type, "AnyType")
    self.assertEqual(op_record.args[1].name, "device_type")
    self.assertEqual(op_record.args[1].type, "TEST_DeviceTypeAttr")

    self.assertLen(op_record.results, 1)
    self.assertEqual(op_record.results[0].name, "result_0")
    self.assertEqual(op_record.results[0].type, "AnyType")

  def test_resolve_dynamic_types(self):
    """Verifies that TableGen types are dynamically resolved to Clover types."""
    schema = {
        "I1": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "TypeConstraint",
                "Type",
                "BuildableType",
                "I",
            ],
            "bitwidth": 1,
            "cppType": "::mlir::IntegerType",
            "summary": "1-bit signless integer",
        },
        "I32": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "TypeConstraint",
                "Type",
                "BuildableType",
                "I",
            ],
            "bitwidth": 32,
            "cppType": "::mlir::IntegerType",
            "summary": "32-bit signless integer",
        },
        "UI64": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "TypeConstraint",
                "Type",
                "BuildableType",
                "I",
                "UI",
            ],
            "bitwidth": 64,
            "cppType": "::mlir::IntegerType",
            "summary": "64-bit unsigned integer",
        },
        "F32": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "TypeConstraint",
                "Type",
                "BuildableType",
                "F",
            ],
            "bitwidth": 32,
            "cppType": "::mlir::FloatType",
            "summary": "32-bit float",
        },
        "Clover_StringType": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "TypeConstraint",
                "Type",
                "DialectType",
                "AttrOrTypeDef",
                "TypeDef",
                "Clover_BaseType",
            ],
            "cppClassName": "StringType",
            "cppType": "::mlir::clover::StringType",
            "typeName": "clover.string",
            "mnemonic": "string",
        },
        "BoolAttr": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "AttrConstraint",
                "Attr",
            ],
            "storageType": " ::mlir::BoolAttr ",
            "returnType": " bool ",
            "valueType": {"def": "I1", "kind": "def", "printable": "I1"},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)

    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )

    # Note that currently these will resolve to RuntimeType.
    # 1. "I1" -> BoolType()
    self.assertEqual(extractor.resolve_type("I1"), scope.get_type("bool"))

    # 2. "I32" -> IntegerType(width=32, signed=None)
    self.assertEqual(
        extractor.resolve_type("I32"),
        cloverc_types.IntegerType(width=32, signed=None),
    )

    # 3. "UI64" -> IntegerType(width=64, signed=False)
    self.assertEqual(
        extractor.resolve_type("UI64"),
        cloverc_types.IntegerType(width=64, signed=False),
    )

    # 4. "F32" -> FloatType(FloatFormat.F32)
    self.assertEqual(
        extractor.resolve_type("F32"),
        cloverc_types.FloatType(cloverc_types.FloatFormat.F32),
    )

    # 5. "Clover_StringType" -> StringType()
    self.assertEqual(
        extractor.resolve_type("Clover_StringType"), scope.get_type("str")
    )

    # 6. "BoolAttr" -> BoolType()
    self.assertEqual(extractor.resolve_type("BoolAttr"), scope.get_type("bool"))

  def test_untyped_elements_attr_resolves_to_i64_list(self):
    """The untyped `ElementsAttr` resolves to `list[i64]`."""
    schema = {
        "anonymous_262": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": "(::llvm::isa<::mlir::ElementsAttr>($_self))",
        },
        "ElementsAttr": {
            "!superclasses": ["Attr", "ElementsAttrBase"],
            "predicate": {"def": "anonymous_262"},
            "returnType": " ::mlir::ElementsAttr ",
            "storageType": " ::mlir::ElementsAttr ",
        },
        # A float elements attribute stays opaque.
        "f32_pred": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": (
                "::llvm::cast<::mlir::ElementsAttr>($_self)"
                ".getShapedType().getElementType().isF32()"
            ),
        },
        "F32ElementsAttr": {
            "!superclasses": ["Attr", "ElementsAttrBase", "FloatElementsAttr"],
            "predicate": {"def": "f32_pred"},
            "storageType": " ::mlir::ElementsAttr ",
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    i64_list = cloverc_types.ListType(
        cloverc_types.IntegerType(width=64, signed=None)
    )
    self.assertEqual(extractor.resolve_type("ElementsAttr"), i64_list)
    self.assertEqual(
        extractor.resolve_type("F32ElementsAttr"),
        cloverc_types.AttributeType("::mlir::ElementsAttr"),
    )

    extractor.process_op(
        json_extractor.OpRecord(
            json_name="test_SliceOp",
            cpp_name="test.SliceOp",
            args=[json_extractor.OpArg(name="slice_size", type="ElementsAttr")],
            results=[],
        )
    )
    struct_op = list(self.module.body.operations)[-1].operation
    (member,) = map(ir.DictAttr, ir.ArrayAttr(struct_op.attributes["members"]))
    self.assertEqual(
        ir.StringAttr(member["cpp_type"]).value, "::mlir::ElementsAttr"
    )

  def test_int_array_attrs_resolve_to_int_lists(self):
    """Integer `TypedArrayAttrBase` and `DenseArrayAttrBase` attrs are lists."""

    def int_attr(width: int, signed_cls: str) -> dict[str, Any]:
      return {
          "!superclasses": ["Attr", "TypedAttrBase"],
          "returnType": "uint64_t",
          "storageType": " ::mlir::IntegerAttr ",
          "valueType": {"def": f"{signed_cls}{width}"},
      }

    def int_type(width: int, signed_cls: str) -> dict[str, Any]:
      return {
          "!superclasses": ["BuildableType", signed_cls],
          "bitwidth": width,
      }

    def typed_array(element_def: str, return_type: str) -> dict[str, Any]:
      return {
          "!superclasses": [
              "Attr",
              "ArrayAttrBase",
              "TypedArrayAttrBase",
          ],
          "elementAttr": {"def": element_def},
          "returnType": return_type,
          "storageType": " ::mlir::ArrayAttr ",
          "summary": "integer array attribute",
          "valueType": {"def": "NoneType"},
      }

    def dense_array(name: str, elt: str) -> dict[str, Any]:
      return {
          "!superclasses": ["Attr", "ElementsAttrBase", "DenseArrayAttrBase"],
          "predicate": {"def": f"{name}_pred"},
          "returnType": f"::llvm::ArrayRef<{elt}>",
          "storageType": f"::mlir::{name}",
          "valueType": None,
      }

    def dense_pred(name: str) -> dict[str, Any]:
      return {
          "!superclasses": ["Pred", "CPred"],
          "predExpr": f"::llvm::isa<::mlir::{name}>($_self)",
      }

    schema = {
        "BoolAttr": {
            "!superclasses": ["Attr"],
            "storageType": " ::mlir::BoolAttr ",
        },
        "BoolArrayAttr": typed_array("BoolAttr", " ::mlir::ArrayAttr "),
        "DenseBoolArrayAttr": dense_array("DenseBoolArrayAttr", "bool"),
        "DenseBoolArrayAttr_pred": dense_pred("DenseBoolArrayAttr"),
        "DenseCustomArrayAttr": dense_array("DenseCustomArrayAttr", "uint8_t"),
        "DenseCustomArrayAttr_pred": dense_pred("DenseCustomArrayAttr"),
        "DenseF32ArrayAttr": dense_array("DenseF32ArrayAttr", "float"),
        "DenseF32ArrayAttr_pred": dense_pred("DenseF32ArrayAttr"),
        "DenseF64ArrayAttr": dense_array("DenseF64ArrayAttr", "double"),
        "DenseF64ArrayAttr_pred": dense_pred("DenseF64ArrayAttr"),
        "DenseI32ArrayAttr": dense_array("DenseI32ArrayAttr", "int32_t"),
        "DenseI32ArrayAttr_pred": dense_pred("DenseI32ArrayAttr"),
        "DenseI64ArrayAttr": dense_array("DenseI64ArrayAttr", "int64_t"),
        "DenseI64ArrayAttr_pred": dense_pred("DenseI64ArrayAttr"),
        "DenseI8ArrayAttr": dense_array("DenseI8ArrayAttr", "int8_t"),
        "DenseI8ArrayAttr_pred": dense_pred("DenseI8ArrayAttr"),
        "I32": int_type(32, "I"),
        "I32ArrayAttr": typed_array("I32Attr", " ::mlir::ArrayAttr "),
        "I32Attr": int_attr(32, "I"),
        "I64": int_type(64, "I"),
        "I64ArrayAttr": typed_array("I64Attr", " ::mlir::ArrayAttr "),
        "I64Attr": int_attr(64, "I"),
        "I64SmallVectorArrayAttr": typed_array(
            "I64Attr", " ::llvm::SmallVector<int64_t, 8> "
        ),
        "NoneType": {
            "!superclasses": ["Constraint", "TypeConstraint", "Type"],
        },
        "OptionalI64ArrayAttr": {
            "!superclasses": ["Attr", "OptionalAttr"],
            "baseAttr": {"def": "I64ArrayAttr"},
        },
        "SI32": int_type(32, "SI"),
        "SI32ArrayAttr": typed_array("SI32Attr", " ::mlir::ArrayAttr "),
        "SI32Attr": int_attr(32, "SI"),
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )

    def int_list(width: int, signed: bool | None = None):
      return cloverc_types.ListType(
          cloverc_types.IntegerType(width=width, signed=signed)
      )

    with self.subTest("typed_array_attrs"):
      self.assertEqual(extractor.resolve_type("I32ArrayAttr"), int_list(32))
      self.assertEqual(extractor.resolve_type("I64ArrayAttr"), int_list(64))
      self.assertEqual(
          extractor.resolve_type("SI32ArrayAttr"), int_list(32, signed=True)
      )
      self.assertEqual(
          extractor.resolve_type("OptionalI64ArrayAttr"),
          cloverc_types.OptionalType(int_list(64)),
      )
    with self.subTest("dense_array_attrs"):
      self.assertEqual(
          extractor.resolve_type("DenseBoolArrayAttr"),
          cloverc_types.ListType(cloverc_types.BoolType()),
      )
      self.assertEqual(extractor.resolve_type("DenseI8ArrayAttr"), int_list(8))
      self.assertEqual(
          extractor.resolve_type("DenseI32ArrayAttr"), int_list(32)
      )
      self.assertEqual(
          extractor.resolve_type("DenseI64ArrayAttr"), int_list(64)
      )
      self.assertEqual(
          extractor.resolve_type("DenseF32ArrayAttr"),
          cloverc_types.ListType(cloverc_types.FloatType.parse("f32")),
      )
      self.assertEqual(
          extractor.resolve_type("DenseF64ArrayAttr"),
          cloverc_types.ListType(cloverc_types.FloatType.parse("f64")),
      )
    with self.subTest("unsupported_array_attrs_stay_opaque"):
      self.assertEqual(
          extractor.resolve_type("BoolArrayAttr"),
          cloverc_types.AttributeType("::mlir::ArrayAttr"),
      )
      self.assertEqual(
          extractor.resolve_type("I64SmallVectorArrayAttr"),
          cloverc_types.AttributeType("::mlir::ArrayAttr"),
      )
      self.assertEqual(
          extractor.resolve_type("DenseCustomArrayAttr"),
          cloverc_types.AttributeType("::mlir::DenseCustomArrayAttr"),
      )

    with self.subTest("cpp_types"):
      extractor.process_op(
          json_extractor.OpRecord(
              json_name="test_ArraysOp",
              cpp_name="test.ArraysOp",
              args=[
                  json_extractor.OpArg(name="perm", type="I64ArrayAttr"),
                  json_extractor.OpArg(
                      name="opt_perm", type="OptionalI64ArrayAttr"
                  ),
                  json_extractor.OpArg(
                      name="strides", type="DenseI64ArrayAttr"
                  ),
                  json_extractor.OpArg(
                      name="flags", type="DenseBoolArrayAttr"
                  ),
                  json_extractor.OpArg(
                      name="scales", type="DenseF32ArrayAttr"
                  ),
              ],
              results=[],
          )
      )
      struct_op = list(self.module.body.operations)[-1].operation
      members = {
          ir.StringAttr(m["name"]).value: m
          for m in map(
              ir.DictAttr, ir.ArrayAttr(struct_op.attributes["members"])
          )
      }
      self.assertEqual(
          ir.StringAttr(members["perm"]["cpp_type"]).value,
          "::mlir::ArrayAttr",
      )
      self.assertEqual(
          ir.StringAttr(members["opt_perm"]["cpp_type"]).value,
          "::mlir::ArrayAttr",
      )
      self.assertEqual(
          ir.StringAttr(members["strides"]["cpp_type"]).value,
          "::mlir::DenseI64ArrayAttr",
      )
      self.assertEqual(
          ir.StringAttr(members["flags"]["cpp_type"]).value,
          "::mlir::DenseBoolArrayAttr",
      )
      self.assertEqual(
          ir.StringAttr(members["scales"]["cpp_type"]).value,
          "::mlir::DenseF32ArrayAttr",
      )

  def test_resolve_elements_attr(self):
    """Verifies that integer ElementsAttr records resolve to ListType."""
    schema = {
        "i8_pred": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": (
                "::llvm::cast<::mlir::ElementsAttr>($_self)"
                ".getShapedType().getElementType().isSignlessInteger(8)"
            ),
        },
        "I8ElementsAttr": {
            "!superclasses": [
                "Attr",
                "ElementsAttrBase",
                "IntElementsAttrBase",
                "SignlessIntElementsAttr",
            ],
            "predicate": {"def": "i8_pred"},
            "returnType": " ::mlir::DenseIntElementsAttr ",
            "storageType": " ::mlir::DenseIntElementsAttr ",
            "summary": "8-bit signless integer elements attribute",
        },
        "i32_pred": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": (
                "::llvm::cast<::mlir::ElementsAttr>($_self)"
                ".getShapedType().getElementType().isSignlessInteger(32)"
            ),
        },
        "I32ElementsAttr": {
            "!superclasses": [
                "Attr",
                "ElementsAttrBase",
                "IntElementsAttrBase",
                "SignlessIntElementsAttr",
            ],
            "predicate": {"def": "i32_pred"},
            "returnType": " ::mlir::DenseIntElementsAttr ",
            "storageType": " ::mlir::DenseIntElementsAttr ",
            "summary": "32-bit signless integer elements attribute",
        },
        "i64_pred": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": (
                "::llvm::cast<::mlir::ElementsAttr>($_self)"
                ".getShapedType().getElementType().isSignlessInteger(64)"
            ),
        },
        "I64ElementsAttr": {
            "!superclasses": [
                "Attr",
                "ElementsAttrBase",
                "IntElementsAttrBase",
                "SignlessIntElementsAttr",
            ],
            "predicate": {"def": "i64_pred"},
            "returnType": " ::mlir::DenseIntElementsAttr ",
            "storageType": " ::mlir::DenseIntElementsAttr ",
            "summary": "64-bit signless integer elements attribute",
        },
        "si32_pred": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": (
                "::llvm::cast<::mlir::ElementsAttr>($_self)"
                ".getShapedType().getElementType().isSignedInteger(32)"
            ),
        },
        "SI32ElementsAttr": {
            "!superclasses": [
                "Attr",
                "ElementsAttrBase",
                "IntElementsAttrBase",
            ],
            "predicate": {"def": "si32_pred"},
            "returnType": " ::mlir::DenseIntElementsAttr ",
            "storageType": " ::mlir::DenseIntElementsAttr ",
            "summary": "32-bit signed integer elements attribute",
        },
        "ui64_pred": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": (
                "::llvm::cast<::mlir::ElementsAttr>($_self)"
                ".getShapedType().getElementType().isUnsignedInteger(64)"
            ),
        },
        "UI64ElementsAttr": {
            "!superclasses": [
                "Attr",
                "ElementsAttrBase",
                "IntElementsAttrBase",
            ],
            "predicate": {"def": "ui64_pred"},
            "returnType": " ::mlir::DenseIntElementsAttr ",
            "storageType": " ::mlir::DenseIntElementsAttr ",
            "summary": "64-bit unsigned integer elements attribute",
        },
        "dense_int_leaf_pred": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": "isa<DenseIntElementsAttr>($_self)",
        },
        "shape_leaf_pred": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": (
                "cast<DenseIntElementsAttr>($_self).getType().getShape() =="
                " ArrayRef<int64_t>({2, 2})"
            ),
        },
        "padding_and_pred": {
            "!superclasses": ["Pred", "CombinedPred", "And"],
            "children": [
                {"def": "dense_int_leaf_pred"},
                {"def": "shape_leaf_pred"},
            ],
        },
        "TEST_PaddingAmountAttr": {
            "!superclasses": ["Attr", "ElementsAttrBase"],
            "predicate": {"def": "padding_and_pred"},
            "returnType": " ::mlir::ElementsAttr ",
            "storageType": " ::mlir::ElementsAttr ",
            "summary": "padding amount",
        },
        "OptPaddingAmountAttr": {
            "!superclasses": ["Attr", "OptionalAttr"],
            "baseAttr": {"def": "TEST_PaddingAmountAttr"},
            "returnType": " ::std::optional<::mlir::ElementsAttr> ",
            "storageType": " ::mlir::ElementsAttr ",
        },
        "ConfinedAxesAttr": {
            "!superclasses": ["Attr", "ConfinedAttr"],
            "baseAttr": {"def": "I32ElementsAttr"},
        },
        "DefaultValuedAxesAttr": {
            "!superclasses": ["Attr", "DefaultValuedAttr"],
            "baseAttr": {"def": "ConfinedAxesAttr"},
        },
        "DefaultValuedOptPaddingAttr": {
            "!superclasses": ["Attr", "DefaultValuedOptionalAttr"],
            "baseAttr": {"def": "TEST_PaddingAmountAttr"},
        },
        "bool_elements_pred": {
            "!superclasses": ["Pred", "CPred"],
            "predExpr": (
                "isa<DenseIntElementsAttr>($_self) &&"
                " cast<DenseIntElementsAttr>($_self)"
                ".getElementType().isInteger(1)"
            ),
        },
        "TEST_BoolElementsAttr": {
            "!superclasses": ["Attr", "ElementsAttrBase"],
            "predicate": {"def": "bool_elements_pred"},
            "returnType": " ::mlir::ElementsAttr ",
            "storageType": " ::mlir::ElementsAttr ",
            "summary": "bool elements",
        },
        "DenseI32ArrayAttr": {
            "!superclasses": ["Attr", "ElementsAttrBase"],
            "returnType": " ::llvm::ArrayRef<int32_t> ",
            "storageType": " ::mlir::DenseI32ArrayAttr ",
            "summary": "i32 dense array attribute",
        },
        "ElementsAttr": {
            "!superclasses": ["Attr", "ElementsAttrBase"],
            "returnType": " ::mlir::ElementsAttr ",
            "storageType": " ::mlir::ElementsAttr ",
            "summary": "constant vector/tensor attribute",
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )

    i8_list = cloverc_types.ListType(
        cloverc_types.IntegerType(width=8, signed=None)
    )
    i32_list = cloverc_types.ListType(
        cloverc_types.IntegerType(width=32, signed=None)
    )
    i64_list = cloverc_types.ListType(
        cloverc_types.IntegerType(width=64, signed=None)
    )
    si32_list = cloverc_types.ListType(
        cloverc_types.IntegerType(width=32, signed=True)
    )
    ui64_list = cloverc_types.ListType(
        cloverc_types.IntegerType(width=64, signed=False)
    )
    self.assertEqual(extractor.resolve_type("I8ElementsAttr"), i8_list)
    self.assertEqual(extractor.resolve_type("I32ElementsAttr"), i32_list)
    self.assertEqual(extractor.resolve_type("I64ElementsAttr"), i64_list)
    self.assertEqual(extractor.resolve_type("SI32ElementsAttr"), si32_list)
    self.assertEqual(extractor.resolve_type("UI64ElementsAttr"), ui64_list)
    self.assertEqual(extractor.resolve_type("TEST_PaddingAmountAttr"), i32_list)
    self.assertEqual(
        extractor.resolve_type("OptPaddingAmountAttr"),
        cloverc_types.OptionalType(i32_list),
    )
    self.assertEqual(
        extractor.resolve_type("TEST_BoolElementsAttr"),
        cloverc_types.AttributeType("::mlir::ElementsAttr"),
    )
    self.assertEqual(
        extractor.resolve_type("DenseI32ArrayAttr"),
        cloverc_types.AttributeType("::mlir::DenseI32ArrayAttr"),
    )
    self.assertEqual(
        extractor.resolve_type("ElementsAttr"),
        cloverc_types.AttributeType("::mlir::ElementsAttr"),
    )

    extractor.process_op(
        json_extractor.OpRecord(
            json_name="TEST_TestOp",
            cpp_name="test.TestOp",
            args=[
                json_extractor.OpArg(name="axes", type="I32ElementsAttr"),
                json_extractor.OpArg(
                    name="confined_axes", type="ConfinedAxesAttr"
                ),
                json_extractor.OpArg(
                    name="default_axes", type="DefaultValuedAxesAttr"
                ),
                json_extractor.OpArg(
                    name="default_padding", type="DefaultValuedOptPaddingAttr"
                ),
                json_extractor.OpArg(
                    name="padding_amount", type="OptPaddingAmountAttr"
                ),
            ],
            results=[],
        )
    )
    struct_op = list(self.module.body.operations)[-1].operation
    members = [
        ir.DictAttr(m) for m in ir.ArrayAttr(struct_op.attributes["members"])
    ]
    self.assertEqual(
        ir.StringAttr(members[0]["cpp_type"]).value,
        "::mlir::DenseIntElementsAttr",
    )
    self.assertEqual(
        ir.StringAttr(members[1]["cpp_type"]).value,
        "::mlir::DenseIntElementsAttr",
    )
    self.assertEqual(
        ir.StringAttr(members[2]["cpp_type"]).value,
        "::mlir::DenseIntElementsAttr",
    )
    self.assertEqual(
        ir.StringAttr(members[3]["cpp_type"]).value,
        "::mlir::ElementsAttr",
    )
    self.assertEqual(
        ir.StringAttr(members[4]["cpp_type"]).value,
        "::mlir::ElementsAttr",
    )

  def test_process_op_records_apint_and_apfloat_cpp_type(self):
    """Verifies APInt and APFloat attributes record cpp_type."""
    schema = {
        "F32": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "TypeConstraint",
                "Type",
                "BuildableType",
                "F",
            ],
            "bitwidth": 32,
            "cppType": "::mlir::FloatType",
        },
        "F32Attr": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "AttrConstraint",
                "Attr",
                "TypedAttrBase",
            ],
            "returnType": " ::llvm::APFloat ",
            "storageType": " ::mlir::FloatAttr ",
            "valueType": {"def": "F32"},
        },
        "OptF32Attr": {
            "!superclasses": ["Attr", "OptionalAttr"],
            "baseAttr": {"def": "F32Attr"},
            "returnType": " ::std::optional<::llvm::APFloat> ",
        },
        "I32": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "TypeConstraint",
                "Type",
                "BuildableType",
                "I",
            ],
            "bitwidth": 32,
            "cppType": "::mlir::IntegerType",
        },
        "TEST_AxisAttr": {
            "!superclasses": [
                "Constraint",
                "AttrTypeConstraint",
                "AttrConstraint",
                "Attr",
                "TypedAttrBase",
            ],
            "returnType": " APInt ",
            "storageType": " IntegerAttr ",
            "valueType": {"def": "I32"},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    self.assertEqual(
        extractor.resolve_type("TEST_AxisAttr"),
        cloverc_types.IntegerType(width=32, signed=None),
    )

    extractor.process_op(
        json_extractor.OpRecord(
            json_name="TEST_SliceOp",
            cpp_name="test.SliceOp",
            args=[
                json_extractor.OpArg(name="mode", type="TEST_AxisAttr"),
                json_extractor.OpArg(name="scale", type="F32Attr"),
                json_extractor.OpArg(name="alpha", type="OptF32Attr"),
            ],
            results=[],
        )
    )
    struct_op = list(self.module.body.operations)[-1].operation
    members = [
        ir.DictAttr(m) for m in ir.ArrayAttr(struct_op.attributes["members"])
    ]
    self.assertEqual(ir.StringAttr(members[0]["name"]).value, "mode")
    self.assertEqual(ir.StringAttr(members[0]["cpp_type"]).value, "APInt")
    self.assertEqual(ir.StringAttr(members[1]["name"]).value, "scale")
    self.assertEqual(
        ir.StringAttr(members[1]["cpp_type"]).value, "::llvm::APFloat"
    )
    self.assertEqual(ir.StringAttr(members[2]["name"]).value, "alpha")
    self.assertEqual(
        ir.StringAttr(members[2]["cpp_type"]).value, "::llvm::APFloat"
    )

  def test_resolve_type_tensor_constraints(self):
    """Verifies TensorOf, RankedTensorOf, and TensorType resolve to tensor."""
    schema = {
        "CustomTensor": {
            "!superclasses": [
                "TypeConstraint",
                "Type",
                "ShapedContainerType",
                "TensorOf",
            ],
            "cppClassName": "::mlir::TensorType",
            "cppType": "::mlir::TensorType",
        },
        "RankedF32Tensor": {
            "!superclasses": [
                "TypeConstraint",
                "Type",
                "ShapedContainerType",
                "RankedTensorOf",
            ],
        },
        "UnrankedF32Tensor": {
            "!superclasses": [
                "TypeConstraint",
                "Type",
                "ShapedContainerType",
                "UnrankedTensorOf",
            ],
        },
        "CustomTensorByCppType": {
            "!superclasses": ["TypeConstraint", "Type"],
            "cppType": " ::mlir::RankedTensorType ",
        },
        "TEST_TensorOfOrNone": {
            "!superclasses": ["TypeConstraint", "Type", "AnyTypeOf"],
            "cppClassName": "::mlir::Type",
            "cppType": "::mlir::Type",
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    expected_tensor = scope.get_type("tensor")
    self.assertEqual(extractor.resolve_type("CustomTensor"), expected_tensor)
    self.assertEqual(extractor.resolve_type("RankedF32Tensor"), expected_tensor)
    self.assertEqual(
        extractor.resolve_type("UnrankedF32Tensor"), expected_tensor
    )
    self.assertEqual(
        extractor.resolve_type("CustomTensorByCppType"), expected_tensor
    )
    self.assertEqual(
        extractor.resolve_type("TEST_TensorOfOrNone"),
        cloverc_types.RuntimeType(),
    )

  def test_variadic_operands_and_results_resolve_to_lists(self):
    """`Variadic<T>` resolves to `list[T]` with `*_range` C++ getter types."""
    schema = {
        "AnyTensor": {
            "!superclasses": ["TypeConstraint", "Type", "TensorOf"],
            "cppType": "::mlir::TensorType",
        },
        # `Variadic<AnyTensor>` records carry the base type's `cppType`, which
        # must not make them resolve to a single `tensor`.
        "anonymous_1": {
            "!superclasses": ["TypeConstraint", "Variadic"],
            "baseType": {"def": "AnyTensor"},
            "cppType": "::mlir::TensorType",
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test", wrap_ssa_values=True
    )
    tensor_val = cloverc_types.ValueType(scope.get_type("tensor"))
    tensor_list = cloverc_types.ListType(tensor_val)
    self.assertEqual(
        extractor.resolve_type("anonymous_1"),
        cloverc_types.ListType(scope.get_type("tensor")),
    )

    extractor.process_op(
        json_extractor.OpRecord(
            json_name="test_ConcatOp",
            cpp_name="test.ConcatOp",
            args=[json_extractor.OpArg(name="values", type="anonymous_1")],
            results=[
                json_extractor.OpArg(name="output", type="AnyTensor"),
                json_extractor.OpArg(name="extras", type="anonymous_1"),
            ],
        )
    )
    struct_type = scope.get_type("test.ConcatOp")
    assert isinstance(struct_type, cloverc_types.StructType)
    self.assertEqual(struct_type.get_member("values"), tensor_list)
    self.assertEqual(struct_type.get_member("extras"), tensor_list)
    struct_op = list(self.module.body.operations)[-1].operation
    members = {
        ir.StringAttr(m["name"]).value: m
        for m in map(ir.DictAttr, ir.ArrayAttr(struct_op.attributes["members"]))
    }
    self.assertEqual(
        ir.StringAttr(members["values"]["cpp_type"]).value,
        "::mlir::Operation::operand_range",
    )
    self.assertEqual(
        ir.StringAttr(members["extras"]["cpp_type"]).value,
        "::mlir::Operation::result_range",
    )
    self.assertNotIn("cpp_type", members["output"])

  def test_optional_operands_and_results_resolve_to_optionals(self):
    """`Optional<T>` resolves to `optional[T]` with an `::mlir::Value` getter."""
    schema = {
        # Like `TEST_Relaxed1DTensorOf<[I32]>`: a tensor-only
        # `ShapedContainerType` whose `cppType` is the generic `::mlir::Type`.
        "Relaxed1DTensor": {
            "!superclasses": [
                "TypeConstraint",
                "Type",
                "ShapedContainerType",
                "TEST_Relaxed1DTensorOf",
            ],
            "cppType": "::mlir::Type",
            "summary": "relaxed 1D tensor of 32-bit signless integer values",
        },
        "VectorOfI32": {
            "!superclasses": ["TypeConstraint", "Type", "ShapedContainerType"],
            "cppType": "::mlir::VectorType",
            "summary": "vector of 32-bit signless integer values",
        },
        "anonymous_1": {
            "!superclasses": ["TypeConstraint", "Optional"],
            "baseType": {"def": "Relaxed1DTensor"},
            "cppType": "::mlir::Type",
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test", wrap_ssa_values=True
    )
    tensor = scope.get_type("tensor")
    optional_tensor = cloverc_types.OptionalType(tensor)
    self.assertEqual(extractor.resolve_type("Relaxed1DTensor"), tensor)
    self.assertEqual(
        extractor.resolve_type("VectorOfI32"), cloverc_types.RuntimeType()
    )
    self.assertEqual(extractor.resolve_type("anonymous_1"), optional_tensor)

    extractor.process_op(
        json_extractor.OpRecord(
            json_name="test_SliceOp",
            cpp_name="test.SliceOp",
            args=[
                json_extractor.OpArg(name="dynamic_shape", type="anonymous_1")
            ],
            results=[json_extractor.OpArg(name="aux", type="anonymous_1")],
        )
    )
    struct_type = scope.get_type("test.SliceOp")
    assert isinstance(struct_type, cloverc_types.StructType)
    optional_val_tensor = cloverc_types.OptionalType(
        cloverc_types.ValueType(tensor)
    )
    self.assertEqual(
        struct_type.get_member("dynamic_shape"), optional_val_tensor
    )
    self.assertEqual(struct_type.get_member("aux"), optional_val_tensor)
    struct_op = list(self.module.body.operations)[-1].operation
    for member in map(
        ir.DictAttr, ir.ArrayAttr(struct_op.attributes["members"])
    ):
      self.assertEqual(ir.StringAttr(member["cpp_type"]).value, "::mlir::Value")

  def test_extract_int_confinement(self):
    """Verifies ConfinedAttr IntNonNegative/IntPositive extraction."""
    schema = {
        "I32": {
            "!superclasses": ["BuildableType", "I"],
            "bitwidth": 32,
        },
        "I32Attr": {
            "!superclasses": ["Attr", "TypedAttrBase"],
            "returnType": "int32_t",
            "storageType": "::mlir::IntegerAttr",
            "valueType": {"def": "I32"},
        },
        "IntNonNegative": {
            "!superclasses": ["AttrConstraint"],
        },
        "IntPositive": {
            "!superclasses": ["AttrConstraint"],
        },
        "IntPositivePowerOf2": {
            "!superclasses": ["AttrConstraint"],
        },
        "anonymous_int_min_val": {
            "!superclasses": ["AttrConstraint", "IntMinValue"],
        },
        "NonNegI32Attr": {
            "!superclasses": ["Attr", "ConfinedAttr"],
            "attrConstraints": [{"def": "IntNonNegative"}],
            "baseAttr": {"def": "I32Attr"},
            "summary": (
                "32-bit signless integer attribute whose value is non-negative"
            ),
        },
        "PosI32Attr": {
            "!superclasses": ["Attr", "ConfinedAttr"],
            "attrConstraints": [{"def": "IntPositive"}],
            "baseAttr": {"def": "I32Attr"},
            "summary": (
                "32-bit signless integer attribute whose value is positive"
            ),
        },
        "CombinedI32Attr": {
            "!superclasses": ["Attr", "ConfinedAttr"],
            "attrConstraints": [
                {"def": "IntNonNegative"},
                {"def": "IntPositive"},
            ],
            "baseAttr": {"def": "I32Attr"},
            "summary": (
                "32-bit signless integer attribute whose value is positive"
            ),
        },
        "Pow2I32Attr": {
            "!superclasses": ["Attr", "ConfinedAttr"],
            "attrConstraints": [{"def": "IntPositivePowerOf2"}],
            "baseAttr": {"def": "I32Attr"},
        },
        "OptNonNegI32Attr": {
            "!superclasses": ["Attr", "OptionalAttr"],
            "baseAttr": {"def": "NonNegI32Attr"},
        },
        "DefPosI32Attr": {
            "!superclasses": ["Attr", "DefaultValuedAttr"],
            "baseAttr": {"def": "PosI32Attr"},
            "summary": (
                "32-bit signless integer attribute whose value is positive"
            ),
        },
        "MinValI32Attr": {
            "!superclasses": ["Attr", "ConfinedAttr"],
            "attrConstraints": [{"def": "anonymous_int_min_val"}],
            "baseAttr": {"def": "I32Attr"},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    extractor.process_op(
        json_extractor.OpRecord(
            json_name="TEST_ConfinedOp",
            cpp_name="test.ConfinedOp",
            args=[
                json_extractor.OpArg(name="combined", type="CombinedI32Attr"),
                json_extractor.OpArg(name="def_pos", type="DefPosI32Attr"),
                json_extractor.OpArg(name="min_val", type="MinValI32Attr"),
                json_extractor.OpArg(name="non_neg", type="NonNegI32Attr"),
                json_extractor.OpArg(
                    name="opt_non_neg", type="OptNonNegI32Attr"
                ),
                json_extractor.OpArg(name="pos", type="PosI32Attr"),
                json_extractor.OpArg(name="pow2", type="Pow2I32Attr"),
            ],
            results=[],
        )
    )
    op_type = scope.get_type("test.ConfinedOp")
    self.assertIsInstance(op_type, cloverc_types.StructType)
    assert isinstance(op_type, cloverc_types.StructType)
    self.assertEqual(
        op_type.member_constraints,
        {
            "combined": "IntPositive",
            "def_pos": "IntPositive",
            "non_neg": "IntNonNegative",
            "opt_non_neg": "IntNonNegative",
            "pos": "IntPositive",
        },
    )
    self.assertEqual(
        op_type.member_constraint_summaries,
        {
            "combined": (
                "32-bit signless integer attribute whose value is positive"
            ),
            "def_pos": (
                "32-bit signless integer attribute whose value is positive"
            ),
            "non_neg": (
                "32-bit signless integer attribute whose value is non-negative"
            ),
            "opt_non_neg": (
                "32-bit signless integer attribute whose value is non-negative"
            ),
            "pos": "32-bit signless integer attribute whose value is positive",
        },
    )

  def test_ods_operand_and_result_indices(self):
    """Verifies ods_operand_index and ods_result_index extraction on ops."""
    schema = {
        "I32Attr": {
            "!superclasses": ["Attr"],
            "storageType": "::mlir::IntegerAttr",
        },
        "StrAttr": {
            "!superclasses": ["AttrDef"],
            "storageType": "::mlir::StringAttr",
        },
        "Tensor": {
            "!superclasses": ["TensorOf"],
            "cppClassName": "::mlir::TensorType",
        },
        "OptTensor": {
            "!superclasses": ["Optional"],
            "baseType": {"def": "Tensor"},
        },
        "VariadicTensor": {
            "!superclasses": ["Variadic"],
            "baseType": {"def": "Tensor"},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    extractor.process_op(
        json_extractor.OpRecord(
            json_name="Test_ComplexOp",
            cpp_name="test.ComplexOp",
            args=[
                json_extractor.OpArg(name="attr_a", type="I32Attr"),
                json_extractor.OpArg(name="single_op", type="Tensor"),
                json_extractor.OpArg(name="attr_b", type="StrAttr"),
                json_extractor.OpArg(name="opt_op", type="OptTensor"),
                json_extractor.OpArg(name="var_op", type="VariadicTensor"),
            ],
            results=[
                json_extractor.OpArg(name="res_0", type="Tensor"),
                json_extractor.OpArg(name="res_1", type="Tensor"),
            ],
        )
    )

    # Find the emitted declare_struct op.
    declare_struct_op = next(
        op
        for op in self.module.body.operations
        if op.operation.name == "clover.declare_struct"
        and ir.StringAttr(op.attributes["sym_name"]).value == "test.ComplexOp"
    )
    members_by_name = {}
    for member_attr in ir.ArrayAttr(declare_struct_op.attributes["members"]):
      m_dict = ir.DictAttr(member_attr)
      name = ir.StringAttr(m_dict["name"]).value
      members_by_name[name] = m_dict

    self.assertNotIn("ods_operand_index", members_by_name["attr_a"])
    self.assertNotIn("ods_result_index", members_by_name["attr_a"])

    self.assertIn("ods_operand_index", members_by_name["single_op"])
    self.assertEqual(
        ir.IntegerAttr(members_by_name["single_op"]["ods_operand_index"]).value,
        0,
    )
    self.assertNotIn("ods_result_index", members_by_name["single_op"])

    self.assertNotIn("ods_operand_index", members_by_name["attr_b"])
    self.assertNotIn("ods_result_index", members_by_name["attr_b"])

    self.assertIn("ods_operand_index", members_by_name["opt_op"])
    self.assertEqual(
        ir.IntegerAttr(members_by_name["opt_op"]["ods_operand_index"]).value,
        1,
    )
    self.assertNotIn("ods_result_index", members_by_name["opt_op"])

    self.assertIn("ods_operand_index", members_by_name["var_op"])
    self.assertEqual(
        ir.IntegerAttr(members_by_name["var_op"]["ods_operand_index"]).value,
        2,
    )
    self.assertNotIn("ods_result_index", members_by_name["var_op"])

    self.assertIn("ods_result_index", members_by_name["res_0"])
    self.assertEqual(
        ir.IntegerAttr(members_by_name["res_0"]["ods_result_index"]).value,
        0,
    )
    self.assertNotIn("ods_operand_index", members_by_name["res_0"])

    self.assertIn("ods_result_index", members_by_name["res_1"])
    self.assertEqual(
        ir.IntegerAttr(members_by_name["res_1"]["ods_result_index"]).value,
        1,
    )
    self.assertNotIn("ods_operand_index", members_by_name["res_1"])

  def test_process_op_records_attr_metadata(self):
    """Verifies process_op records is_attr, is_optional, and attr_summary."""
    schema = {
        "ConfinedDefI32Attr": {
            "!superclasses": ["Attr", "ConfinedAttr"],
            "attrConstraints": [{"def": "IntNonNegative"}],
            "baseAttr": {"def": "DefI32Attr"},
            "summary": (
                "32-bit signless integer attribute whose value is non-negative"
            ),
        },
        "ConfinedOptI32Attr": {
            "!superclasses": ["Attr", "ConfinedAttr"],
            "attrConstraints": [{"def": "IntNonNegative"}],
            "baseAttr": {"def": "OptI32Attr"},
            "summary": (
                "32-bit signless integer attribute whose value is non-negative"
            ),
        },
        "DefI32Attr": {
            "!superclasses": ["Attr"],
            "baseAttr": {"def": "I32Attr"},
            "defaultValue": "0",
            "isOptional": 0,
            "returnType": "uint32_t",
            "storageType": "::mlir::IntegerAttr",
            "summary": "32-bit signless integer attribute",
            "valueType": {"def": "I32"},
        },
        "DefOptStrAttr": {
            "!superclasses": ["Attr", "DefaultValuedOptionalAttr"],
            "baseAttr": {"def": "StrAttr"},
            "defaultValue": '"foo"',
            "isOptional": 1,
        },
        "DefStrAttr": {
            "!superclasses": ["Attr", "DefaultValuedAttr"],
            "baseAttr": {"def": "StrAttr"},
            "defaultValue": '"foo"',
            "isOptional": 0,
        },
        "I32": {
            "!superclasses": ["BuildableType", "I"],
            "bitwidth": 32,
        },
        "I32Attr": {
            "!superclasses": ["Attr", "TypedAttrBase"],
            "defaultValue": None,
            "returnType": "uint32_t",
            "storageType": "::mlir::IntegerAttr",
            "summary": "32-bit signless integer attribute",
            "valueType": {"def": "I32"},
        },
        "IntNonNegative": {
            "!superclasses": ["AttrConstraint"],
        },
        "ModeEnum": {
            "!superclasses": ["EnumAttrInfo"],
            "className": "ModeEnum",
            "enumerants": [{"def": "ModeVal"}],
            "summary": "mode enum attribute",
        },
        "ModeEnumAttr": {
            "!superclasses": ["Attr", "EnumAttr"],
            "cppClassName": "ModeEnumAttr",
            "enum": {"def": "ModeEnum"},
        },
        "ModeVal": {
            "str": "FAST",
            "value": 0,
        },
        "OptI32Attr": {
            "!superclasses": ["Attr", "OptionalAttr"],
            "baseAttr": {"def": "I32Attr"},
            "isOptional": 1,
        },
        "StrAttr": {
            "!superclasses": ["Attr"],
            "returnType": "::llvm::StringRef",
            "storageType": "::mlir::StringAttr",
            "summary": "string attribute",
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    extractor.process_enum(
        json_extractor.EnumRecord(
            "ModeEnum", "test.ModeEnum", [json_extractor.EnumValue("FAST", 0)]
        )
    )
    extractor.process_attr(
        json_extractor.AttrRecord(
            "ModeEnumAttr", "test.ModeEnumAttr", "ModeEnum"
        )
    )
    extractor.process_op(
        json_extractor.OpRecord(
            json_name="Test_AttrMetaOp",
            cpp_name="test.AttrMetaOp",
            args=[
                json_extractor.OpArg(name="axis", type="I32Attr"),
                json_extractor.OpArg(
                    name="confined_def", type="ConfinedDefI32Attr"
                ),
                json_extractor.OpArg(
                    name="confined_opt", type="ConfinedOptI32Attr"
                ),
                json_extractor.OpArg(name="def_opt_str", type="DefOptStrAttr"),
                json_extractor.OpArg(name="def_str", type="DefStrAttr"),
                json_extractor.OpArg(name="mode", type="ModeEnumAttr"),
                json_extractor.OpArg(name="opt_axis", type="OptI32Attr"),
            ],
            results=[],
        )
    )

    declare_struct_op = next(
        op
        for op in self.module.body.operations
        if op.operation.name == "clover.declare_struct"
        and ir.StringAttr(op.attributes["sym_name"]).value == "test.AttrMetaOp"
    )
    members = {
        ir.StringAttr(m["name"]).value: m
        for m in map(
            ir.DictAttr, ir.ArrayAttr(declare_struct_op.attributes["members"])
        )
    }

    self.assertTrue(bool(ir.BoolAttr(members["axis"]["is_attr"]).value))
    self.assertFalse(bool(ir.BoolAttr(members["axis"]["is_optional"]).value))
    self.assertEqual(
        ir.StringAttr(members["axis"]["attr_summary"]).value,
        "32-bit signless integer attribute",
    )

    self.assertTrue(bool(ir.BoolAttr(members["confined_def"]["is_attr"]).value))
    self.assertTrue(
        bool(ir.BoolAttr(members["confined_def"]["is_optional"]).value)
    )
    self.assertEqual(
        ir.StringAttr(members["confined_def"]["attr_summary"]).value,
        "32-bit signless integer attribute whose value is non-negative",
    )

    self.assertTrue(bool(ir.BoolAttr(members["confined_opt"]["is_attr"]).value))
    self.assertTrue(
        bool(ir.BoolAttr(members["confined_opt"]["is_optional"]).value)
    )
    self.assertEqual(
        ir.StringAttr(members["confined_opt"]["attr_summary"]).value,
        "32-bit signless integer attribute whose value is non-negative",
    )

    self.assertTrue(bool(ir.BoolAttr(members["def_opt_str"]["is_attr"]).value))
    self.assertTrue(
        bool(ir.BoolAttr(members["def_opt_str"]["is_optional"]).value)
    )
    self.assertEqual(
        ir.StringAttr(members["def_opt_str"]["attr_summary"]).value,
        "string attribute",
    )

    self.assertTrue(bool(ir.BoolAttr(members["def_str"]["is_attr"]).value))
    self.assertTrue(bool(ir.BoolAttr(members["def_str"]["is_optional"]).value))
    self.assertEqual(
        ir.StringAttr(members["def_str"]["attr_summary"]).value,
        "string attribute",
    )

    self.assertTrue(bool(ir.BoolAttr(members["mode"]["is_attr"]).value))
    self.assertFalse(bool(ir.BoolAttr(members["mode"]["is_optional"]).value))
    self.assertEqual(
        ir.StringAttr(members["mode"]["attr_summary"]).value,
        "mode enum attribute",
    )

    self.assertTrue(bool(ir.BoolAttr(members["opt_axis"]["is_attr"]).value))
    self.assertTrue(bool(ir.BoolAttr(members["opt_axis"]["is_optional"]).value))
    self.assertEqual(
        ir.StringAttr(members["opt_axis"]["attr_summary"]).value,
        "32-bit signless integer attribute",
    )

  def test_resolve_elements_attr_with_null_storage_type(self):
    """Verifies ElementsAttr with storageType=None resolves without raising."""
    schema = {
        "NullStorageTypeElementsAttr": {
            "!superclasses": [
                "Attr",
                "ElementsAttrBase",
                "IntElementsAttrBase",
            ],
            "storageType": None,
        },
        "OmittedStorageTypeElementsAttr": {
            "!superclasses": [
                "Attr",
                "ElementsAttrBase",
                "IntElementsAttrBase",
            ],
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )

    resolved_omitted = extractor.resolve_type("OmittedStorageTypeElementsAttr")
    resolved_null = extractor.resolve_type("NullStorageTypeElementsAttr")
    expected_type = cloverc_types.ListType(
        cloverc_types.IntegerType(width=32, signed=None)
    )
    self.assertEqual(resolved_omitted, expected_type)
    self.assertEqual(resolved_null, resolved_omitted)

  def test_resolve_attr_with_null_storage_type(self):
    """Verifies that an Attr with storageType=None resolves without raising."""
    schema = {
        "I32": {
            "!superclasses": ["BuildableType", "I"],
            "bitwidth": 32,
        },
        "NullStorageTypeValuedAttr": {
            "!superclasses": ["Attr"],
            "storageType": None,
            "valueType": {"def": "I32"},
        },
        "OmittedStorageTypeValuedAttr": {
            "!superclasses": ["Attr"],
            "valueType": {"def": "I32"},
        },
        "NullStorageTypeOpaqueAttr": {
            "!superclasses": ["Attr"],
            "storageType": None,
        },
        "OmittedStorageTypeOpaqueAttr": {
            "!superclasses": ["Attr"],
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )

    resolved_valued_omitted = extractor.resolve_type(
        "OmittedStorageTypeValuedAttr"
    )
    resolved_valued_null = extractor.resolve_type("NullStorageTypeValuedAttr")
    self.assertEqual(
        resolved_valued_omitted,
        cloverc_types.IntegerType(width=32, signed=None),
    )
    self.assertEqual(resolved_valued_null, resolved_valued_omitted)

    resolved_opaque_omitted = extractor.resolve_type(
        "OmittedStorageTypeOpaqueAttr"
    )
    resolved_opaque_null = extractor.resolve_type("NullStorageTypeOpaqueAttr")
    self.assertEqual(
        resolved_opaque_omitted,
        cloverc_types.AttributeType("mlir::Attribute"),
    )
    self.assertEqual(resolved_opaque_null, resolved_opaque_omitted)

  def test_resolve_string_enum_attr(self):
    schema = {
        "PlainStrAttr": {
            "!superclasses": ["Attr", "StringBasedAttr"],
            "storageType": "::mlir::StringAttr",
            "predicate": {"def": "PlainPred"},
        },
        "PlainPred": {
            "predExpr": "$_self.isa<::mlir::StringAttr>()",
        },
        "StrEnumAttr": {
            "!superclasses": ["Attr", "StrEnumAttr", "StringBasedAttr"],
            "storageType": "::mlir::StringAttr",
            "predicate": {"def": "EnumPred"},
            "summary": "string attribute whose value is FOO, or BAR",
        },
        "EnumPred": {
            "predExpr": (
                '(llvm::cast<StringAttr>($_self).getValue() == "FOO" || '
                'llvm::cast<StringAttr>($_self).getValue() == "BAR")'
            ),
        },
        "DefaultValuedStrEnumAttr": {
            "!superclasses": ["Attr", "DefaultValuedAttr"],
            "baseAttr": {"def": "StrEnumAttr"},
            "defaultValue": '"FOO"',
        },
        "OptionalStrEnumAttr": {
            "!superclasses": ["Attr", "OptionalAttr"],
            "baseAttr": {"def": "StrEnumAttr"},
        },
        "ConfinedStrAttr": {
            "!superclasses": ["Attr", "ConfinedAttr"],
            "baseAttr": {"def": "StrEnumAttr"},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )

    # PlainStrAttr produces unconstrained StringType()
    t_plain = extractor.resolve_type("PlainStrAttr")
    self.assertIsInstance(t_plain, cloverc_types.StringType)
    self.assertEqual(t_plain, cloverc_types.StringType())
    self.assertEqual(t_plain.values, ())

    # StrEnumAttr produces constrained StringType(('FOO', 'BAR'))
    t_enum = extractor.resolve_type("StrEnumAttr")
    self.assertIsInstance(t_enum, cloverc_types.StringType)
    self.assertEqual(t_enum, cloverc_types.StringType(("FOO", "BAR")))
    self.assertEqual(t_enum.values, ("FOO", "BAR"))

    # DefaultValuedAttr wraps string enum
    t_default = extractor.resolve_type("DefaultValuedStrEnumAttr")
    self.assertEqual(t_default, cloverc_types.StringType(("FOO", "BAR")))

    # OptionalAttr wraps string enum
    t_opt = extractor.resolve_type("OptionalStrEnumAttr")
    self.assertEqual(
        t_opt,
        cloverc_types.OptionalType(cloverc_types.StringType(("FOO", "BAR"))),
    )

    # ConfinedAttr delegates to baseAttr string enum
    t_confined = extractor.resolve_type("ConfinedStrAttr")
    self.assertEqual(t_confined, cloverc_types.StringType(("FOO", "BAR")))

  def test_process_op_with_string_enum_allowed_values(self):
    schema = {
        "StrEnumAttr": {
            "!superclasses": ["Attr", "StrEnumAttr", "StringBasedAttr"],
            "storageType": "::mlir::StringAttr",
            "predicate": {"def": "EnumPred"},
            "summary": "string attribute whose value is NONE, or RELU",
        },
        "EnumPred": {
            "predExpr": (
                '(llvm::cast<StringAttr>($_self).getValue() == "NONE" || '
                'llvm::cast<StringAttr>($_self).getValue() == "RELU")'
            ),
        },
        "PlainStrAttr": {
            "!superclasses": ["Attr", "StringBasedAttr"],
            "storageType": "::mlir::StringAttr",
            "predicate": {"def": "PlainPred"},
        },
        "PlainPred": {
            "predExpr": "$_self.isa<::mlir::StringAttr>()",
        },
        "OptionalStrEnumAttr": {
            "!superclasses": ["Attr", "OptionalAttr"],
            "baseAttr": {"def": "StrEnumAttr"},
        },
        "MyOp": {
            "!superclasses": ["Op"],
            "arguments": {
                "args": [
                    [{"def": "StrEnumAttr"}, "act_fn"],
                    [{"def": "OptionalStrEnumAttr"}, "opt_act"],
                    [{"def": "PlainStrAttr"}, "plain_str"],
                ]
            },
            "results": {"args": []},
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    records = extractor._get_all_records()
    op_record = next(
        r for r in records if isinstance(r, json_extractor.OpRecord)
    )
    extractor.process_op(op_record)

    # Check registered type in scope
    registered_type = scope.get_type("test.MyOp")
    self.assertIsInstance(registered_type, cloverc_types.StructType)
    self.assertEqual(
        registered_type.members["act_fn"],
        cloverc_types.StringType(("NONE", "RELU")),
    )
    self.assertEqual(
        registered_type.members["opt_act"],
        cloverc_types.OptionalType(cloverc_types.StringType(("NONE", "RELU"))),
    )
    self.assertEqual(
        registered_type.members["plain_str"], cloverc_types.StringType()
    )

    # Check MLIR declare_struct operation for test.MyOp
    struct_op = next(
        op
        for op in self.module.body.operations
        if op.name == "clover.declare_struct"
        and ir.StringAttr(op.attributes["sym_name"]).value == "test.MyOp"
    )
    members_attr = ir.ArrayAttr(struct_op.attributes["members"])
    members_dict = {
        ir.StringAttr(ir.DictAttr(m)["name"]).value: ir.DictAttr(m)
        for m in members_attr
    }

    self.assertIn("allowed_values", members_dict["act_fn"])
    act_fn_allowed = [
        ir.StringAttr(v).value
        for v in ir.ArrayAttr(members_dict["act_fn"]["allowed_values"])
    ]
    self.assertEqual(act_fn_allowed, ["NONE", "RELU"])

    self.assertIn("allowed_values", members_dict["opt_act"])
    opt_act_allowed = [
        ir.StringAttr(v).value
        for v in ir.ArrayAttr(members_dict["opt_act"]["allowed_values"])
    ]
    self.assertEqual(opt_act_allowed, ["NONE", "RELU"])

    self.assertNotIn("allowed_values", members_dict["plain_str"])

  def test_resolve_string_enum_attr_negative_predicates(self):
    """Verifies that non-pure equality disjunction predicates stay unconstrained."""
    test_cases = [
        # == "A" || starts_with("B")
        (
            "string attribute whose value is A, or B",
            (
                "$_self.isa<::mlir::StringAttr>() && "
                '(llvm::cast<StringAttr>($_self).getValue() == "A" || '
                'llvm::cast<StringAttr>($_self).getValue().starts_with("B"))'
            ),
        ),
        # != "A"
        (
            "string attribute whose value is A",
            'llvm::cast<StringAttr>($_self).getValue() != "A"',
        ),
        # == "A" && size() > 3
        (
            "string attribute whose value is A",
            (
                'llvm::cast<StringAttr>($_self).getValue() == "A" && '
                "llvm::cast<StringAttr>($_self).getValue().size() > 3"
            ),
        ),
        # == "x" on a different expression
        (
            "string attribute whose value is x",
            '$_self.getName() == "x"',
        ),
        (
            "string attribute whose value is x",
            'other.getValue() == "x"',
        ),
        # Same values in different order between summary and predicate
        (
            "string attribute whose value is A, or B",
            (
                'llvm::cast<StringAttr>($_self).getValue() == "B" || '
                'llvm::cast<StringAttr>($_self).getValue() == "A"'
            ),
        ),
        # Summary-only record with no predicate key
        (
            "string attribute whose value is A, or B",
            None,
        ),
    ]
    for idx, (summary, pred_expr) in enumerate(test_cases):
      test_attr: dict[str, Any] = {
          "!superclasses": ["Attr", "StringBasedAttr"],
          "storageType": "::mlir::StringAttr",
          "summary": summary,
      }
      schema: dict[str, Any] = {"TestAttr": test_attr}
      if pred_expr is not None:
        test_attr["predicate"] = {"def": "TestPred"}
        schema["TestPred"] = {"predExpr": pred_expr}
      scope = cloverc_scope.Scope(parent=None)
      builtins.init_builtins(scope)
      extractor = json_extractor.JsonExtractor(
          schema, scope, dialect_prefix="test"
      )
      resolved = extractor.resolve_type("TestAttr")
      self.assertIsInstance(resolved, cloverc_types.StringType)
      self.assertEqual(
          resolved,
          cloverc_types.StringType(),
          f"Failed for negative test case {idx}: {pred_expr}",
      )
      self.assertEqual(resolved.values, ())

  def test_resolve_string_enum_attr_verbatim_tfl_positive(self):
    """Verifies extraction on verbatim TFL_AFAttr predicate from tfl_ops.td.json."""
    pred_expr = (
        '(llvm::cast<StringAttr>($_self).getValue() == "NONE" || '
        'llvm::cast<StringAttr>($_self).getValue() == "RELU" || '
        'llvm::cast<StringAttr>($_self).getValue() == "RELU_N1_TO_1" || '
        'llvm::cast<StringAttr>($_self).getValue() == "RELU6" || '
        'llvm::cast<StringAttr>($_self).getValue() == "TANH" || '
        'llvm::cast<StringAttr>($_self).getValue() == "SIGN_BIT")'
    )
    summary = (
        "string attribute whose value is NONE, or RELU, or RELU_N1_TO_1, or"
        " RELU6, or TANH, or SIGN_BIT"
    )
    schema = {
        "TFL_AFAttr": {
            "!superclasses": ["Attr", "StringBasedAttr"],
            "storageType": "::mlir::StringAttr",
            "predicate": {"def": "AFPred"},
            "summary": summary,
        },
        "AFPred": {
            "predExpr": pred_expr,
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="tfl"
    )
    resolved = extractor.resolve_type("TFL_AFAttr")
    expected_values = (
        "NONE",
        "RELU",
        "RELU_N1_TO_1",
        "RELU6",
        "TANH",
        "SIGN_BIT",
    )
    self.assertIsInstance(resolved, cloverc_types.StringType)
    self.assertEqual(resolved, cloverc_types.StringType(expected_values))
    self.assertEqual(resolved.values, expected_values)

  def test_resolve_string_enum_attr_summary_mismatch(self):
    """Verifies that predicate and summary disagreement falls back to unconstrained StringType."""
    pred_expr = (
        'llvm::cast<StringAttr>($_self).getValue() == "FOO" || '
        'llvm::cast<StringAttr>($_self).getValue() == "BAR"'
    )
    # Summary claims "FOO, or BAZ" instead of "FOO, or BAR"
    summary = "string attribute whose value is FOO, or BAZ"
    schema = {
        "MismatchAttr": {
            "!superclasses": ["Attr", "StringBasedAttr"],
            "storageType": "::mlir::StringAttr",
            "predicate": {"def": "MismatchPred"},
            "summary": summary,
        },
        "MismatchPred": {
            "predExpr": pred_expr,
        },
    }
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtins(scope)
    extractor = json_extractor.JsonExtractor(
        schema, scope, dialect_prefix="test"
    )
    with self.assertWarns(UserWarning):
      resolved = extractor.resolve_type("MismatchAttr")
    self.assertIsInstance(resolved, cloverc_types.StringType)
    self.assertEqual(resolved, cloverc_types.StringType())
    self.assertEqual(resolved.values, ())

  def test_real_tablegen_corpus_string_attrs(self):
    """Verifies all string attributes across real TFL and E2E TableGen dumps."""
    paths = {
        "e2e": (
            "clover/test/e2e_ops.td.json",
            "e2e",
        ),
    }
    expected_named_constrained = {
        "e2e": set(),
    }
    for corpus_name, (res_path, prefix) in paths.items():
      json_file = utils.get_resource_filename(res_path)
      with open(json_file, "rt", encoding="utf-8") as f:
        schema = json.load(f)
      scope = cloverc_scope.Scope(parent=None)
      builtins.init_builtins(scope)
      extractor = json_extractor.JsonExtractor(
          schema, scope, dialect_prefix=prefix
      )
      constrained_found = set()
      for rec_name, rec in schema.items():
        if not isinstance(rec, dict):
          continue
        superclasses = rec.get("!superclasses", [])
        if "Attr" not in superclasses:
          continue
        storage_type = (rec.get("storageType") or "").strip()
        if not (
            storage_type == "::mlir::StringAttr"
            or "StringBasedAttr" in superclasses
            or "StrEnumAttr" in superclasses
        ):
          continue
        resolved = extractor.resolve_type(rec_name)
        unwrapped, _ = cloverc_types.unwrap_optional(resolved)
        self.assertIsInstance(unwrapped, cloverc_types.StringType)
        summary = extractor._get_attr_summary(rec_name)
        if unwrapped.values:
          if not rec_name.startswith("anonymous_"):
            constrained_found.add(rec_name)
          if summary and json_extractor._SUMMARY_PREFIX in summary:
            suffix = summary.split(json_extractor._SUMMARY_PREFIX, 1)[1].strip()
            summary_values = tuple(
                part.strip().strip('"')
                for part in suffix.split(", or ")
                if part.strip()
            )
            self.assertEqual(unwrapped.values, summary_values)
        else:
          if summary:
            self.assertFalse(
                summary.startswith(json_extractor._SUMMARY_PREFIX),
                f"Unconstrained attr {rec_name} had enum summary: {summary}",
            )
      self.assertEqual(
          constrained_found,
          expected_named_constrained[corpus_name],
          f"Mismatch in constrained records for {corpus_name}",
      )

  def test_process_op_wraps_ssa_values_not_attrs(self):
    """Wraps SSA operands/results per `wrap_ssa_values`, leaving attrs bare."""
    schema = {
        "I1": {"!superclasses": ["BuildableType", "I"], "bitwidth": 1},
        "I32": {"!superclasses": ["BuildableType", "I"], "bitwidth": 32},
        "BoolAttr": {
            "!superclasses": ["Attr"],
            "storageType": "::mlir::BoolAttr",
            "valueType": {"def": "I1"},
        },
        "I32Attr": {
            "!superclasses": ["Attr"],
            "storageType": "::mlir::IntegerAttr",
            "valueType": {"def": "I32"},
        },
        "Clover_StringType": {
            "!superclasses": ["TypeDef"],
            "typeName": "clover.string",
        },
        "OptI1": {
            "!superclasses": ["Optional"],
            "baseType": {"def": "I1"},
        },
        "VarI1": {
            "!superclasses": ["Variadic"],
            "baseType": {"def": "I1"},
        },
        "AnyTensor": {
            "!superclasses": ["TensorOf"],
        },
        "OptTensor": {
            "!superclasses": ["Optional"],
            "baseType": {"def": "AnyTensor"},
        },
        "VarTensor": {
            "!superclasses": ["Variadic"],
            "baseType": {"def": "AnyTensor"},
        },
        "AnyType": {
            "!superclasses": ["TypeConstraint"],
        },
        "OptAny": {
            "!superclasses": ["Optional"],
            "baseType": {"def": "AnyType"},
        },
        "VarAny": {
            "!superclasses": ["Variadic"],
            "baseType": {"def": "AnyType"},
        },
    }
    for wrap_ssa_values in (False, True):
      with self.subTest(wrap_ssa_values=wrap_ssa_values):
        case_scope = cloverc_scope.Scope(parent=None)
        builtins.init_builtins(case_scope, wrap_ssa_values=wrap_ssa_values)
        extractor = json_extractor.JsonExtractor(
            schema,
            case_scope,
            dialect_prefix="test",
            wrap_ssa_values=wrap_ssa_values,
        )
        record = json_extractor.OpRecord(
            json_name="Test_ScalarOp",
            cpp_name="test.ScalarOp",
            args=[
                json_extractor.OpArg("cond", "I1"),
                json_extractor.OpArg("msg", "Clover_StringType"),
                json_extractor.OpArg("opt_cond", "OptI1"),
                json_extractor.OpArg("var_cond", "VarI1"),
                json_extractor.OpArg("flag", "BoolAttr"),
                json_extractor.OpArg("axis", "I32Attr"),
                json_extractor.OpArg("t", "AnyTensor"),
                json_extractor.OpArg("opt_t", "OptTensor"),
                json_extractor.OpArg("var_t", "VarTensor"),
                json_extractor.OpArg("any_v", "AnyType"),
                json_extractor.OpArg("opt_any", "OptAny"),
                json_extractor.OpArg("var_any", "VarAny"),
            ],
            results=[
                json_extractor.OpArg("out", "I1"),
                json_extractor.OpArg("opt_out", "OptI1"),
                json_extractor.OpArg("var_out", "VarI1"),
                json_extractor.OpArg("out_t", "AnyTensor"),
                json_extractor.OpArg("out_any", "AnyType"),
            ],
        )
        extractor.process_op(record)
        op_type = case_scope.get_type("test.ScalarOp")
        self.assertIsInstance(op_type, cloverc_types.StructType)
        self.assertEqual(
            op_type.get_member("cond"),
            cloverc_types.ValueType(cloverc_types.BoolType()),
        )
        self.assertEqual(
            op_type.get_member("msg"),
            cloverc_types.ValueType(cloverc_types.StringType()),
        )
        self.assertEqual(
            op_type.get_member("opt_cond"),
            cloverc_types.OptionalType(
                cloverc_types.ValueType(cloverc_types.BoolType())
            ),
        )
        self.assertEqual(
            op_type.get_member("var_cond"),
            cloverc_types.ListType(
                cloverc_types.ValueType(cloverc_types.BoolType())
            ),
        )
        self.assertEqual(
            op_type.get_member("out"),
            cloverc_types.ValueType(cloverc_types.BoolType()),
        )
        self.assertEqual(
            op_type.get_member("opt_out"),
            cloverc_types.OptionalType(
                cloverc_types.ValueType(cloverc_types.BoolType())
            ),
        )
        self.assertEqual(
            op_type.get_member("var_out"),
            cloverc_types.ListType(
                cloverc_types.ValueType(cloverc_types.BoolType())
            ),
        )
        # Attributes stay unwrapped.
        self.assertEqual(op_type.get_member("flag"), cloverc_types.BoolType())
        self.assertEqual(
            op_type.get_member("axis"),
            cloverc_types.IntegerType(width=32, signed=None),
        )
        tensor_base = case_scope.get_type("tensor")
        runtime_base = cloverc_types.RuntimeType()
        expected_t = (
            cloverc_types.ValueType(tensor_base)
            if wrap_ssa_values
            else tensor_base
        )
        expected_rt = (
            cloverc_types.ValueType(runtime_base)
            if wrap_ssa_values
            else runtime_base
        )
        self.assertEqual(op_type.get_member("t"), expected_t)
        self.assertEqual(
            op_type.get_member("opt_t"), cloverc_types.OptionalType(expected_t)
        )
        self.assertEqual(
            op_type.get_member("var_t"), cloverc_types.ListType(expected_t)
        )
        self.assertEqual(op_type.get_member("any_v"), expected_rt)
        self.assertEqual(
            op_type.get_member("opt_any"),
            cloverc_types.OptionalType(expected_rt),
        )
        self.assertEqual(
            op_type.get_member("var_any"), cloverc_types.ListType(expected_rt)
        )
        self.assertEqual(op_type.get_member("out_t"), expected_t)
        self.assertEqual(op_type.get_member("out_any"), expected_rt)

  def test_wrap_ssa_value_type_nested_optional_and_attr_result_guard(self):
    i32 = cloverc_types.IntegerType(width=32, signed=None)
    wrapped_i32 = cloverc_types.ValueType(i32)

    # Nested Optional<Optional<T>> unwraps unconditionally.
    self.assertEqual(
        json_extractor._wrap_ssa_value_type(
            cloverc_types.OptionalType(cloverc_types.OptionalType(i32)),
        ),
        cloverc_types.OptionalType(cloverc_types.OptionalType(wrapped_i32)),
    )
    # Variadic flag is preserved across Optional unwrapping.
    self.assertEqual(
        json_extractor._wrap_ssa_value_type(
            cloverc_types.OptionalType(cloverc_types.ListType(i32)),
            is_variadic=True,
        ),
        cloverc_types.OptionalType(cloverc_types.ListType(wrapped_i32)),
    )
    # List<Optional<T>> with is_variadic=True unwraps inner Optional<T>.
    self.assertEqual(
        json_extractor._wrap_ssa_value_type(
            cloverc_types.ListType(cloverc_types.OptionalType(i32)),
            is_variadic=True,
        ),
        cloverc_types.ListType(cloverc_types.OptionalType(wrapped_i32)),
    )
    # Optional<T> unwraps instead of raising ValueError.
    self.assertEqual(
        json_extractor._wrap_ssa_value_type(cloverc_types.OptionalType(i32)),
        cloverc_types.OptionalType(wrapped_i32),
    )
    # `tensor` and `RuntimeType` remain unwrapped unless `wrap_all=True`.
    rt = cloverc_types.RuntimeType()
    tensor = cloverc_types.StructType("tensor")
    self.assertEqual(json_extractor._wrap_ssa_value_type(rt), rt)
    self.assertEqual(json_extractor._wrap_ssa_value_type(tensor), tensor)
    self.assertEqual(
        json_extractor._wrap_ssa_value_type(rt, wrap_all=True),
        cloverc_types.ValueType(rt),
    )
    self.assertEqual(
        json_extractor._wrap_ssa_value_type(tensor, wrap_all=True),
        cloverc_types.ValueType(tensor),
    )

    # Non-variadic ListType cannot be wrapped as a single SSA ValueType.
    with self.assertRaises(ValueError):
      json_extractor._wrap_ssa_value_type(
          cloverc_types.ListType(i32), is_variadic=False
      )

    # Op result referencing an AttrRecord does not crash in _analyze_op.
    scope = cloverc_scope.Scope(parent=None)
    builtins.init_builtin_types(scope)
    raw = {
        "I32Attr": {
            "!superclasses": ["Attr"],
            "storageType": "int32_t",
        },
    }
    extractor = json_extractor.JsonExtractor(raw, scope, dialect_prefix="test")
    record = json_extractor.OpRecord(
        json_name="Test_AttrResOp",
        cpp_name="test.AttrResOp",
        args=[],
        results=[json_extractor.OpArg("res_attr", "I32Attr")],
    )
    extractor.process_op(record)
    op_type = scope.get_type("test.AttrResOp")
    self.assertIsInstance(op_type, cloverc_types.StructType)
    self.assertNotIsInstance(
        op_type.get_member("res_attr"), cloverc_types.ValueType
    )
    self.assertIn(
        '{is_attr = true, is_optional = false, name = "res_attr",',
        str(self.module),
    )


if __name__ == "__main__":
  absltest.main()
