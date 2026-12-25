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

"""Unit tests for programmatic APIs in `cpp_emitter_lib`."""

from absl.testing import absltest
from clover import clover_dialect
from clover.cpp_emitter import builtins
from clover.cpp_emitter import cpp_emitter_lib
from clover.cpp_emitter import emitc_utils
from clover.cpp_emitter import namespaces
from mlir import ir
from mlir.dialects import func

_HEADERS = ["clover/test/test_ops.h"]


class CppEmitterLibTest(absltest.TestCase):
  """Tests `cpp_emitter_lib` APIs not exposed via the `cpp_emitter` CLI."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())

  def test_dialect_to_namespace_override_wins_without_mutating_caller_dict(
      self,
  ):
    """Explicit `dialect_to_namespace` wins without mutating caller dict."""
    mod = ir.Module.parse(
        """
        module {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.FooOp"
          } : () -> ()
          "clover.declare_struct"() {
            cpp_namespace = "mlir::TFL",
            members = [],
            sym_name = "tfl.BarOp"
          } : () -> ()
          func.func @verify_test.FooOp(
              %arg0: !clover.typeref<test.FooOp>,
              %arg1: !clover.typeref<tfl.BarOp>) attributes {clover_base_op = "test.FooOp"} {
            return
          }
        }
        """,
        self.ctx,
    )
    caller_map = {"test": "::mlir::override"}
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          mod,
          headers=_HEADERS,
          default_namespace="mlir::override",
          dialect_to_namespace=caller_map,
      )
    emitc_text = str(cpp_module)
    self.assertIn('!emitc.opaque<"FooOp">', emitc_text)
    self.assertIn('!emitc.opaque<"TFL::BarOp">', emitc_text)
    self.assertEqual(caller_map, {"test": "::mlir::override"})

    header_text = namespaces.emit_cpp_header(
        mod,
        headers=_HEADERS,
        header_guard="TEST_GUARD_H_",
        default_namespace="mlir::override",
        dialect_to_namespace=caller_map,
    )
    self.assertIn(
        "LogicalResult verify_test_FooOp(FooOp op, TFL::BarOp arg1);",
        header_text,
    )
    self.assertEqual(caller_map, {"test": "::mlir::override"})

  def test_disagreeing_prefix_excluded_from_fallback_until_overridden(self):
    """Same-prefix declarations with different namespaces omit prefix fallback."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::TFL"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::custom::ops",
            members = [],
            sym_name = "tfl.CustomOp"
          } : () -> ()
          "clover.declare_struct"() {
            cpp_namespace = "mlir::TFL",
            members = [],
            sym_name = "tfl.FallbackOp"
          } : () -> ()
          func.func @verify_tfl.UndeclaredOp(
              %arg0: !clover.typeref<tfl.UndeclaredOp>) {
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with self.assertRaisesRegex(
        ValueError,
        r"Unknown dialect prefix 'tfl'; known prefixes: <none>\.",
    ):
      with ir.InsertionPoint(cpp_module.body):
        cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)

    caller_map = {"tfl": "::mlir::override"}
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          mod,
          headers=_HEADERS,
          dialect_to_namespace=caller_map,
      )
    self.assertIn('!emitc.opaque<"override::UndeclaredOp">', str(cpp_module))
    self.assertEqual(caller_map, {"tfl": "::mlir::override"})

  def test_extract_source_location(self):
    loc_file = ir.Location.file("path/to/my_file.clover", 42, 5, self.ctx)
    for loc in (
        loc_file,
        ir.Location.fused([loc_file], context=self.ctx),
        ir.Location.name("named_loc", childLoc=loc_file, context=self.ctx),
    ):
      self.assertEqual(
          cpp_emitter_lib.extract_source_location(loc),
          ("my_file.clover", 42),
      )
    self.assertIsNone(
        cpp_emitter_lib.extract_source_location(ir.Location.unknown(self.ctx))
    )

  def test_extract_source_snippet(self):
    loc_file = ir.Location.file("path/to/my_file.clover", 42, 5, self.ctx)
    loc_snippet = ir.Location.name(
        "assert x > 0, 'msg'", childLoc=loc_file, context=self.ctx
    )
    for loc in (
        loc_snippet,
        ir.Location.fused(
            [ir.Location.unknown(self.ctx), loc_snippet], context=self.ctx
        ),
        ir.Location.name("outer", childLoc=loc_snippet, context=self.ctx),
        ir.Location.callsite(loc_snippet, [loc_file], context=self.ctx),
    ):
      self.assertEqual(
          cpp_emitter_lib.extract_source_snippet(loc),
          "assert x > 0, 'msg'",
      )
    # Plain file locations (e.g. from builtin modules) and names without a file
    # location (e.g. the module-wide default) carry no snippet.
    for loc in (
        loc_file,
        ir.Location.name("module.clover", context=self.ctx),
        ir.Location.unknown(self.ctx),
    ):
      self.assertIsNone(cpp_emitter_lib.extract_source_snippet(loc))

  def test_format_source_snippet_comment(self):
    self.assertEqual(
        cpp_emitter_lib.format_source_snippet_comment("x = 1", indent=2),
        "// x = 1",
    )
    long_snippet = "assert " + "a" * 100
    comment = cpp_emitter_lib.format_source_snippet_comment(
        long_snippet, indent=6
    )
    self.assertLen(comment, 74)
    self.assertEqual(comment, "// assert " + "a" * 61 + "...")
    # Never leaves a trailing backslash (which would continue the comment).
    comment = cpp_emitter_lib.format_source_snippet_comment(
        "x" * 71 + "\\" + "y" * 20, indent=2
    )
    self.assertEqual(comment, "// " + "x" * 71 + "...")

  def test_emit_cpp_banner_note(self):
    """`banner_note` emits additional `//` lines under the DO NOT EDIT line."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @verify_test_FooOp(%arg0: i32) {
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          mod,
          headers=_HEADERS,
          banner_note="Source: //foo/bar.clover\nRegenerate: bazel build //foo",
      )
    emitc_text = str(cpp_module)
    self.assertIn(
        'emitc.verbatim "// Generated by Clover cpp_emitter; DO NOT EDIT."',
        emitc_text,
    )
    self.assertIn(
        'emitc.verbatim "// Source: //foo/bar.clover"',
        emitc_text,
    )
    self.assertIn(
        'emitc.verbatim "// Regenerate: bazel build //foo"',
        emitc_text,
    )

  def test_emit_cpp_negative_step_loop_and_for_else(self):
    """Verifies negative-step runtime range and for...else in C++ emission."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.LoopOp"
          } : () -> ()
          func.func @verify_test_LoopOp(%arg0: !clover.typeref<test.LoopOp>, %n: si64) attributes {clover_base_op = "test.LoopOp"} {
            %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
            %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
            %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
            %c100 = "clover.literal"() {value = 100 : si64} : () -> si64
            %span1 = "clover.binop"(%n, %c0) {kind = 1 : i32} : (si64, si64) -> si64
            %lb1 = "clover.cast"(%c0) : (si64) -> i64
            %ub1 = "clover.cast"(%span1) : (si64) -> i64
            %step1 = "clover.cast"(%c1) : (si64) -> i64
            %res1 = scf.for %iv1 = %lb1 to %ub1 step %step1 iter_args(%acc1 = %c0) -> (si64) : i64 {
              %iv1_si64 = "clover.cast"(%iv1) : (i64) -> si64
              %val1 = "clover.binop"(%n, %iv1_si64) {kind = 1 : i32} : (si64, si64) -> si64
              %next_acc1 = "clover.binop"(%acc1, %val1) {kind = 0 : i32} : (si64, si64) -> si64
              scf.yield %next_acc1 : si64
            }
            %span2 = "clover.binop"(%n, %c0) {kind = 1 : i32} : (si64, si64) -> si64
            %ub2 = "clover.cast"(%span2) : (si64) -> i64
            %step2 = "clover.cast"(%c2) : (si64) -> i64
            %res2 = scf.for %iv2 = %lb1 to %ub2 step %step2 iter_args(%acc2 = %res1) -> (si64) : i64 {
              %iv2_si64 = "clover.cast"(%iv2) : (i64) -> si64
              %val2 = "clover.binop"(%n, %iv2_si64) {kind = 1 : i32} : (si64, si64) -> si64
              %next_acc2 = "clover.binop"(%acc2, %val2) {kind = 0 : i32} : (si64, si64) -> si64
              scf.yield %next_acc2 : si64
            }
            %final_acc = "clover.binop"(%res2, %c100) {kind = 0 : i32} : (si64, si64) -> si64
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertEqual(emitc_text.count("emitc.for"), 2)
    self.assertIn("emitc.sub", emitc_text)
    self.assertIn("emitc.add", emitc_text)

  def test_emit_cpp_static_collection_membership(self):
    """Verifies static tuple/set literals lowered to equality disjunctions emit to C++."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.MembershipOp"
          } : () -> ()
          func.func @verify_test_MembershipOp(%arg0: !clover.typeref<test.MembershipOp>, %x: si64) attributes {clover_base_op = "test.MembershipOp"} {
            %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
            %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
            %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
            %eq1 = "clover.compare"(%x, %c1) {pred = 0 : i32} : (si64, si64) -> i1
            %eq2 = "clover.compare"(%x, %c2) {pred = 0 : i32} : (si64, si64) -> i1
            %eq3 = "clover.compare"(%x, %c3) {pred = 0 : i32} : (si64, si64) -> i1
            %or1 = "clover.binop"(%eq1, %eq2) {kind = 12 : i32} : (i1, i1) -> i1
            %in_tuple = "clover.binop"(%or1, %eq3) {kind = 12 : i32} : (i1, i1) -> i1
            %not_in_set = "clover.unaryop"(%eq1) {kind = 0 : i32} : (i1) -> i1
            %msg = "clover.literal"() {value = "err"} : () -> !clover.string
            "clover.assert_"(%in_tuple, %msg) : (i1, !clover.string) -> ()
            "clover.assert_"(%not_in_set, %msg) : (i1, !clover.string) -> ()
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn("emitc.cmp eq", emitc_text)
    self.assertIn("emitc.logical_or", emitc_text)
    self.assertIn("emitc.logical_not", emitc_text)

  def test_constant_int_emitted_with_matchers_include(self):
    """Verifies constant_int emits pattern matching in a block and includes Matchers.h."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [
              {name = "val", type = !clover.typeref<tensor>}
            ],
            sym_name = "test.ConstIntOp"
          } : () -> ()
          func.func @verify_test_ConstIntOp(%arg0: !clover.typeref<test.ConstIntOp>) attributes {clover_base_op = "test.ConstIntOp"} {
            %val = "clover.get_instance_member"(%arg0) {member_name = "val"} : (!clover.typeref<test.ConstIntOp>) -> !clover.typeref<tensor>
            %res = "clover.call"(%val) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn("mlir/IR/Matchers.h", emitc_text)
    self.assertIn("matchPattern", emitc_text)
    self.assertIn("m_Constant(&attr)", emitc_text)
    self.assertIn("attr.isSplat()", emitc_text)
    self.assertIn("tryGetNumElements()", emitc_text)
    self.assertIn("*num_elements > 0", emitc_text)
    self.assertNotIn("llvm::none_of", emitc_text)
    self.assertIn(
        "const llvm::APInt splat = attr.getSplatValue<llvm::APInt>();",
        emitc_text,
    )
    self.assertIn("splat.getBitWidth() > 0", emitc_text)
    self.assertIn("splat.getActiveBits() <= 63", emitc_text)
    self.assertIn(
        "splat.getBitWidth() <= 64 || splat.getSignificantBits() <= 64",
        emitc_text,
    )
    self.assertIn("splat.getZExtValue()", emitc_text)
    self.assertIn("splat.getSExtValue()", emitc_text)

  def test_no_constant_int_omits_matchers_include(self):
    """Verifies Matchers.h is omitted when constant_int is not called."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [],
            sym_name = "test.EmptyOp"
          } : () -> ()
          func.func @verify_test_EmptyOp(%arg0: !clover.typeref<test.EmptyOp>) attributes {clover_base_op = "test.EmptyOp"} {
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertNotIn("mlir/IR/Matchers.h", emitc_text)
    self.assertNotIn("mlir/Dialect/Quant/IR/QuantTypes.h", emitc_text)

  def test_quantized_symbol_emits_quant_types_include(self):
    """Verifies QuantTypes.h is included when quantized symbol is referenced."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "quantized"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
          "clover.declare_fn"() {
            function_type = (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1,
            sym_name = "isinstance"
          } : () -> ()
          func.func @is_quant(%arg0: !clover.clover_type<TYPE_META>) -> i1 {
            %q = "clover.get_global_symbol"() {name = @quantized} : () -> !clover.clover_type<TYPE_META>
            %res = "clover.call"(%arg0, %q) <{callee = @isinstance}> : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            return %res : i1
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn("mlir/Dialect/Quant/IR/QuantTypes.h", emitc_text)

  def test_value_type_isinstance_bool_and_str(self):
    """Lowers `bool` to `isSignlessInteger(1)` and `str` to `StringType`."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
          "clover.declare_fn"() {
            function_type = (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1,
            sym_name = "isinstance"
          } : () -> ()
          func.func @check_val_types(%cond: !clover.value<i1>, %msg: !clover.value<!clover.string>) -> i1 {
            %cond_t = "clover.get_instance_member"(%cond) {member_name = "type"}
                : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
            %msg_t = "clover.get_instance_member"(%msg) {member_name = "type"}
                : (!clover.value<!clover.string>) -> !clover.clover_type<TYPE_META>
            %b = "clover.get_global_symbol"() {name = @bool} : () -> !clover.clover_type<TYPE_META>
            %s = "clover.get_global_symbol"() {name = @str} : () -> !clover.clover_type<TYPE_META>
            %is_b = "clover.call"(%cond_t, %b) <{callee = @isinstance}> : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            %is_s = "clover.call"(%msg_t, %s) <{callee = @isinstance}> : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            %both = "clover.binop"(%is_b, %is_s) {kind = 11 : i32} : (i1, i1) -> i1
            return %both : i1
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn("isSignlessInteger(1)", emitc_text)
    self.assertIn("llvm::isa_and_present<clover::StringType>", emitc_text)
    self.assertIn("getType", emitc_text)
    self.assertIn("clover/ir/types.h", emitc_text)
    self.assertNotIn("parseType", emitc_text)

  def test_value_type_members_emit_required_includes(self):
    """Scans `clover.declare_struct` member types for ValueType headers."""
    str_mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [
              {name = "msg", ods_operand_index = 0 : i64, type = !clover.value<!clover.string>}
            ],
            sym_name = "test.StrOp"
          } : () -> ()
          func.func @verify_test_StrOp(%arg0: !clover.typeref<test.StrOp>) attributes {clover_base_op = "test.StrOp"} {
            return
          }
        }
        """,
        self.ctx,
    )
    str_cpp = ir.Module.create()
    with ir.InsertionPoint(str_cpp.body):
      cpp_emitter_lib.emit_cpp(str_mod, headers=_HEADERS)
    self.assertTrue(str_cpp.operation.verify())
    str_text = str(str_cpp)
    self.assertIn("clover/ir/types.h", str_text)
    self.assertNotIn("mlir/Dialect/Quant/IR/QuantTypes.h", str_text)

    quant_mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [
              {name = "q_in", ods_operand_index = 0 : i64, type = !clover.value<!clover.imported_mlir_type>}
            ],
            sym_name = "test.QuantOp"
          } : () -> ()
          func.func @verify_test_QuantOp(%arg0: !clover.typeref<test.QuantOp>) attributes {clover_base_op = "test.QuantOp"} {
            return
          }
        }
        """,
        self.ctx,
    )
    quant_cpp = ir.Module.create()
    with ir.InsertionPoint(quant_cpp.body):
      cpp_emitter_lib.emit_cpp(quant_mod, headers=_HEADERS)
    self.assertTrue(quant_cpp.operation.verify())
    quant_text = str(quant_cpp)
    self.assertIn("mlir/Dialect/Quant/IR/QuantTypes.h", quant_text)
    self.assertNotIn("clover/ir/types.h", quant_text)

    # Optional/variadic `ValueType` members of string and quantized also emit
    # their required headers.
    wrapped_mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [
              {name = "opt_msg", ods_operand_index = 0 : i64, is_optional = true, type = !clover.optional<!clover.value<!clover.string>>},
              {name = "var_q", ods_operand_index = 1 : i64, is_variadic = true, type = !clover.list<!clover.value<!clover.imported_mlir_type>>}
            ],
            sym_name = "test.WrappedOp"
          } : () -> ()
          func.func @verify_test_WrappedOp(%arg0: !clover.typeref<test.WrappedOp>) attributes {clover_base_op = "test.WrappedOp"} {
            return
          }
        }
        """,
        self.ctx,
    )
    wrapped_cpp = ir.Module.create()
    with ir.InsertionPoint(wrapped_cpp.body):
      cpp_emitter_lib.emit_cpp(wrapped_mod, headers=_HEADERS)
    self.assertTrue(wrapped_cpp.operation.verify())
    wrapped_text = str(wrapped_cpp)
    self.assertIn("clover/ir/types.h", wrapped_text)
    self.assertIn("mlir/Dialect/Quant/IR/QuantTypes.h", wrapped_text)

    # An attribute named `quantized_*` alongside an unrelated `!clover.value`
    # operand must not spuriously pull in QuantTypes.h or clover/ir/types.h.
    unrelated_mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [
              {name = "cond", ods_operand_index = 0 : i64, type = !clover.value<i1>},
              {attr_summary = "quantized scale", is_attr = true, name = "quantized_scale", type = f32}
            ],
            sym_name = "test.UnrelatedOp"
          } : () -> ()
          func.func @verify_test_UnrelatedOp(%arg0: !clover.typeref<test.UnrelatedOp>) attributes {clover_base_op = "test.UnrelatedOp"} {
            return
          }
        }
        """,
        self.ctx,
    )
    unrelated_cpp = ir.Module.create()
    with ir.InsertionPoint(unrelated_cpp.body):
      cpp_emitter_lib.emit_cpp(unrelated_mod, headers=_HEADERS)
    self.assertTrue(unrelated_cpp.operation.verify())
    unrelated_text = str(unrelated_cpp)
    self.assertNotIn("mlir/Dialect/Quant/IR/QuantTypes.h", unrelated_text)
    self.assertNotIn("clover/ir/types.h", unrelated_text)

    # An unverified `clover.declare_struct` (e.g. another op in the same
    # dialect) must NOT emit `types.h` or `QuantTypes.h` for an unrelated op.
    unverified_struct_mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [
              {name = "msg", ods_operand_index = 0 : i64, type = !clover.value<!clover.string>},
              {name = "q_in", ods_operand_index = 1 : i64, type = !clover.value<!clover.imported_mlir_type>}
            ],
            sym_name = "test.UnusedOtherOp"
          } : () -> ()
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [
              {name = "cond", ods_operand_index = 0 : i64, type = !clover.value<i1>}
            ],
            sym_name = "test.VerifiedBoolOp"
          } : () -> ()
          func.func @verify_test_VerifiedBoolOp(%arg0: !clover.typeref<test.VerifiedBoolOp>) attributes {clover_base_op = "test.VerifiedBoolOp"} {
            return
          }
        }
        """,
        self.ctx,
    )
    unverified_cpp = ir.Module.create()
    with ir.InsertionPoint(unverified_cpp.body):
      cpp_emitter_lib.emit_cpp(unverified_struct_mod, headers=_HEADERS)
    self.assertTrue(unverified_cpp.operation.verify())
    unverified_text = str(unverified_cpp)
    self.assertNotIn("mlir/Dialect/Quant/IR/QuantTypes.h", unverified_text)
    self.assertNotIn("clover/ir/types.h", unverified_text)

  def test_fallible_helper_with_op_receiver_compares_str_and_bool_types(self):
    """Fallible helpers with implicit CloverOpT resolve `v.type == bool/str`."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            sym_name = "test.HelperStrOp",
            members = [
              {name = "vals", ods_operand_index = 0 : i64, is_variadic = true, cpp_type = "::mlir::Operation::operand_range", type = !clover.list<!clover.value<!clover.runtime_type>>},
              {name = "cplx", ods_operand_index = 1 : i64, type = !clover.value<complex<f32>>}
            ]
          } : () -> ()
          func.func private @check_list(%xs: !clover.list<!clover.value<!clover.runtime_type>>) {
            %zero = "clover.literal"() {value = 0 : i64} : () -> si64
            %v = "clover.get_element"(%xs, %zero) : (!clover.list<!clover.value<!clover.runtime_type>>, si64) -> !clover.value<!clover.runtime_type>
            %vt = "clover.get_instance_member"(%v) {member_name = "type"} : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
            %b = "clover.get_global_symbol"() {name = @bool} : () -> !clover.clover_type<TYPE_META>
            %s = "clover.get_global_symbol"() {name = @str} : () -> !clover.clover_type<TYPE_META>
            %is_b = "clover.compare"(%vt, %b) {pred = 0 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            %is_s = "clover.compare"(%vt, %s) {pred = 1 : i32} : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            %ok = "clover.binop"(%is_b, %is_s) {kind = 11 : i32} : (i1, i1) -> i1
            %msg = "clover.literal"() {value = "bad"} : () -> !clover.string
            "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
            return
          }
          func.func @verify_test_HelperStrOp(%arg0: !clover.typeref<test.HelperStrOp>) attributes {clover_base_op = "test.HelperStrOp"} {
            %xs = "clover.get_instance_member"(%arg0) {member_name = "vals"} : (!clover.typeref<test.HelperStrOp>) -> !clover.list<!clover.value<!clover.runtime_type>>
            %u = "clover.call"(%xs) {callee = @check_list} : (!clover.list<!clover.value<!clover.runtime_type>>) -> !clover.none
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn("parseType", emitc_text)
    self.assertIn("llvm::isa_and_present<clover::StringType>", emitc_text)
    self.assertNotIn("getLoadedDialect", emitc_text)
    self.assertIn("llvm::dyn_cast<ComplexType>", emitc_text)

  def test_fallible_helpers_with_value_type_first_arg_get_implicit_op_arg(self):
    """Fallible helpers taking `ValueType` or containers get `CloverOpT`."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            sym_name = "shaped",
            members = [{name = "shape", type = !clover.optional<!clover.list<si64>>}]
          } : () -> ()
          "clover.declare_struct"() {
            sym_name = "tensor",
            parent = "shaped",
            members = [{name = "shape", type = !clover.optional<!clover.list<si64>>}]
          } : () -> ()
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            sym_name = "test.RealOp",
            members = [
              {name = "s", ods_operand_index = 0 : i64, type = !clover.value<!clover.typeref<shaped>>},
              {name = "opt_t", ods_operand_index = 1 : i64, is_optional = true, type = !clover.optional<!clover.value<!clover.typeref<tensor>>>},
              {name = "list_t", ods_operand_index = 2 : i64, is_variadic = true, cpp_type = "::mlir::Operation::operand_range", type = !clover.list<!clover.value<!clover.typeref<tensor>>>}
            ]
          } : () -> ()
          func.func private @val_fn(%a: !clover.value<!clover.typeref<shaped>>) {
            %c = "clover.literal"() {value = true} : () -> i1
            %msg = "clover.literal"() {value = "bad val"} : () -> !clover.string
            "clover.assert_"(%c, %msg) : (i1, !clover.string) -> ()
            return
          }
          func.func private @opt_val_fn(%a: !clover.optional<!clover.value<!clover.typeref<tensor>>>) {
            %c = "clover.literal"() {value = true} : () -> i1
            %msg = "clover.literal"() {value = "bad opt"} : () -> !clover.string
            "clover.assert_"(%c, %msg) : (i1, !clover.string) -> ()
            return
          }
          func.func private @list_val_fn(%a: !clover.list<!clover.value<!clover.typeref<tensor>>>) {
            %c = "clover.literal"() {value = true} : () -> i1
            %msg = "clover.literal"() {value = "bad list"} : () -> !clover.string
            "clover.assert_"(%c, %msg) : (i1, !clover.string) -> ()
            return
          }
          func.func private @op_fn(%a: !clover.typeref<test.RealOp>) {
            %c = "clover.literal"() {value = true} : () -> i1
            %msg = "clover.literal"() {value = "bad op"} : () -> !clover.string
            "clover.assert_"(%c, %msg) : (i1, !clover.string) -> ()
            return
          }
          func.func @verify_test_RealOp(%arg0: !clover.typeref<test.RealOp>) attributes {clover_base_op = "test.RealOp"} {
            %s = "clover.get_instance_member"(%arg0) {member_name = "s"} : (!clover.typeref<test.RealOp>) -> !clover.value<!clover.typeref<shaped>>
            %opt_t = "clover.get_instance_member"(%arg0) {member_name = "opt_t"} : (!clover.typeref<test.RealOp>) -> !clover.optional<!clover.value<!clover.typeref<tensor>>>
            %list_t = "clover.get_instance_member"(%arg0) {member_name = "list_t"} : (!clover.typeref<test.RealOp>) -> !clover.list<!clover.value<!clover.typeref<tensor>>>
            %u1 = "clover.call"(%s) {callee = @val_fn} : (!clover.value<!clover.typeref<shaped>>) -> !clover.none
            %u2 = "clover.call"(%opt_t) {callee = @opt_val_fn} : (!clover.optional<!clover.value<!clover.typeref<tensor>>>) -> !clover.none
            %u3 = "clover.call"(%list_t) {callee = @list_val_fn} : (!clover.list<!clover.value<!clover.typeref<tensor>>>) -> !clover.none
            %u4 = "clover.call"(%arg0) {callee = @op_fn} : (!clover.typeref<test.RealOp>) -> !clover.none
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn(
        'func.func @val_fn(%arg0: !emitc.opaque<"CloverOpT">,'
        ' %arg1: !emitc.opaque<"Value">) -> !emitc.opaque<"LogicalResult">',
        emitc_text,
    )
    self.assertIn(
        'func.func @opt_val_fn(%arg0: !emitc.opaque<"CloverOpT">,'
        ' %arg1: !emitc.opaque<"std::optional<Value>">) ->'
        ' !emitc.opaque<"LogicalResult">',
        emitc_text,
    )
    self.assertIn(
        'func.func @list_val_fn(%arg0: !emitc.opaque<"CloverOpT">,'
        ' %arg1: !emitc.opaque<"std::vector<Value>">) ->'
        ' !emitc.opaque<"LogicalResult">',
        emitc_text,
    )
    self.assertIn(
        'func.func @op_fn(%arg0: !emitc.opaque<"RealOp">) ->'
        ' !emitc.opaque<"LogicalResult">',
        emitc_text,
    )

  def test_non_mlir_isinstance_bool_and_str_use_fallback(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
          "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
          "clover.declare_fn"() {
            function_type = (!clover.clover_type<ANY>, !clover.clover_type<TYPE_META>) -> i1,
            sym_name = "isinstance"
          } : () -> ()
          func.func @check_non_mlir(%flag: i1, %text: !clover.string) -> i1 {
            %b = "clover.get_global_symbol"() {name = @bool} : () -> !clover.clover_type<TYPE_META>
            %s = "clover.get_global_symbol"() {name = @str} : () -> !clover.clover_type<TYPE_META>
            %is_b = "clover.call"(%flag, %b) <{callee = @isinstance}> : (i1, !clover.clover_type<TYPE_META>) -> i1
            %is_s = "clover.call"(%text, %s) <{callee = @isinstance}> : (!clover.string, !clover.clover_type<TYPE_META>) -> i1
            %both = "clover.binop"(%is_b, %is_s) {kind = 11 : i32} : (i1, i1) -> i1
            return %both : i1
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertNotIn("isSignlessInteger(1)", emitc_text)
    self.assertNotIn("llvm::isa<clover::StringType>", emitc_text)
    self.assertNotIn("isa_and_present", emitc_text)
    self.assertNotIn("clover/ir/types.h", emitc_text)
    self.assertNotIn("emitc.cmp", emitc_text)
    self.assertIn("isinstance", emitc_text)

  def test_isinstance_str_includes_types_h_for_all_mlir_subject_types(self):
    """Emits `types.h` for `isinstance(x, str)` on any MLIR-lowered subject."""
    for label, subject_type in (
        ("runtime", "!clover.runtime_type"),
        ("any", "!clover.clover_type<ANY>"),
        ("type_meta", "!clover.clover_type<TYPE_META>"),
        ("tensor", "!clover.typeref<tensor>"),
        ("custom_shaped", "!clover.typeref<custom_shaped>"),
        ("opaque_val", '!emitc.opaque<"mlir::Value">'),
        ("opaque_type", '!emitc.opaque<"Type">'),
    ):
      with self.subTest(subject=label):
        mod = ir.Module.parse(
            f"""
            module attributes {{clover.cpp_namespace = "mlir::test"}} {{
              "clover.declare_builtin_type"() {{sym_name = "str"}} : () -> ()
              "clover.declare_struct"() {{
                sym_name = "shaped",
                members = []
              }} : () -> ()
              "clover.declare_struct"() {{
                sym_name = "custom_shaped",
                parent = "shaped",
                members = []
              }} : () -> ()
              func.func @check(%x: {subject_type}) -> i1 {{
                %s = "clover.get_global_symbol"() {{name = @str}}
                    : () -> !clover.clover_type<TYPE_META>
                %r = "clover.call"(%x, %s) <{{callee = @isinstance}}>
                    : ({subject_type}, !clover.clover_type<TYPE_META>) -> i1
                return %r : i1
              }}
            }}
            """,
            self.ctx,
        )
        cpp_module = ir.Module.create()
        with ir.InsertionPoint(cpp_module.body):
          cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
        self.assertTrue(cpp_module.operation.verify())
        emitc_text = str(cpp_module)
        self.assertIn("clover/ir/types.h", emitc_text)
        self.assertIn("clover::StringType>", emitc_text)

  def test_isinstance_bool_on_direct_value_type(self):
    """Lowers `isinstance(v, bool)` on `mlir::Value` without null ternary."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
          func.func @check(%v: !clover.value<i1>) -> i1 {
            %b = "clover.get_global_symbol"() {name = @bool}
                : () -> !clover.clover_type<TYPE_META>
            %r = "clover.call"(%v, %b) <{callee = @isinstance}>
                : (!clover.value<i1>, !clover.clover_type<TYPE_META>) -> i1
            return %r : i1
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn("getType", emitc_text)
    self.assertIn("isSignlessInteger(1)", emitc_text)
    self.assertNotIn("clover/ir/types.h", emitc_text)

  def test_compare_str_symbol_with_str_folds_to_constant(self):
    """Folds `str == str` to `true` and `str != str` to `false`."""
    for pred, expected_literal in ((0, "true"), (1, "false")):
      with self.subTest(pred=pred):
        mod = ir.Module.parse(
            f"""
            module attributes {{clover.cpp_namespace = "mlir::test"}} {{
              func.func @check() -> i1 {{
                %s1 = "clover.get_global_symbol"() {{name = @str}}
                    : () -> !clover.clover_type<TYPE_META>
                %s2 = "clover.get_global_symbol"() {{name = @str}}
                    : () -> !clover.clover_type<TYPE_META>
                %r = "clover.compare"(%s1, %s2) {{pred = {pred} : i32}}
                    : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
                return %r : i1
              }}
            }}
            """,
            self.ctx,
        )
        cpp_module = ir.Module.create()
        with ir.InsertionPoint(cpp_module.body):
          cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
        self.assertTrue(cpp_module.operation.verify())
        emitc_text = str(cpp_module)
        self.assertIn(
            f'"emitc.constant"() <{{value = {expected_literal}}}> : () -> i1',
            emitc_text,
        )
        self.assertNotIn("isa_and_present", emitc_text)
        self.assertNotIn("clover/ir/types.h", emitc_text)

  def test_compare_str_symbol_on_lhs_uses_isa_and_present(self):
    """Lowers `str == v.type` (with `@str` as LHS) to `isa_and_present`."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @check(%t: !clover.clover_type<TYPE_META>) -> i1 {
            %s = "clover.get_global_symbol"() {name = @str}
                : () -> !clover.clover_type<TYPE_META>
            %r = "clover.compare"(%s, %t) {pred = 0 : i32}
                : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
            return %r : i1
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn("llvm::isa_and_present<clover::StringType>", emitc_text)
    self.assertIn("clover/ir/types.h", emitc_text)

  def test_verifier_prologue_fixed_arity_guards(self):
    """Verifies fixed-arity count checks emitted in verifier prologue."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            has_operand_segments = false,
            has_result_segments = false,
            members = [
              {name = "in1", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
              {name = "in2", ods_operand_index = 1 : i64, type = !clover.typeref<tensor>},
              {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
            ],
            min_operands = 2 : i64,
            min_results = 1 : i64,
            num_operands = 2 : i64,
            num_results = 1 : i64,
            sym_name = "test.BinaryOp"
          } : () -> ()
          func.func @verify_test_BinaryOp(%arg0: !clover.typeref<test.BinaryOp>) attributes {clover_base_op = "test.BinaryOp"} {
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn("requires one result", emitc_text)
    self.assertIn("expected 2 operands, but found", emitc_text)

  def test_verifier_prologue_segment_and_optional_guards(self):
    """Verifies segment and optional group checks emitted in verifier prologue."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            has_operand_segments = true,
            has_result_segments = false,
            members = [
              {is_optional = false, is_variadic = true, name = "var0", ods_operand_index = 0 : i64, type = !clover.list<!clover.typeref<tensor>>},
              {is_optional = true, is_variadic = false, name = "opt1", ods_operand_index = 1 : i64, type = !clover.optional<!clover.typeref<tensor>>},
              {is_optional = false, is_variadic = false, name = "req2", ods_operand_index = 2 : i64, type = !clover.typeref<tensor>},
              {is_optional = false, is_variadic = false, name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
            ],
            min_operands = 1 : i64,
            min_results = 1 : i64,
            num_operands = 3 : i64,
            num_results = 1 : i64,
            sym_name = "test.SegmentOp"
          } : () -> ()
          func.func @verify_test_SegmentOp(%arg0: !clover.typeref<test.SegmentOp>) attributes {clover_base_op = "test.SegmentOp"} {
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn("operandSegmentSizes", emitc_text)
    self.assertIn("requires dense i32 array attribute", emitc_text)
    self.assertIn("cannot have negative elements", emitc_text)
    self.assertIn("does not match with the total size", emitc_text)
    self.assertIn("unsigned flat_operand_idx = 0;", emitc_text)
    self.assertNotIn("ods_operand_idx", emitc_text)
    self.assertIn("operand group starting at #", emitc_text)
    self.assertIn("requires 0 or 1 element, but found", emitc_text)
    self.assertIn("requires 1 element, but found", emitc_text)
    self.assertIn(
        "flat_operand_idx += {}.getODSOperands(0).size();", emitc_text
    )
    self.assertIn(
        "flat_operand_idx += {}.getODSOperands(1).size();", emitc_text
    )
    self.assertNotIn(
        "flat_operand_idx += {}.getODSOperands(2).size();", emitc_text
    )

  def test_fallible_helper_with_shaped_first_arg_gets_implicit_op_arg(self):
    """A fallible helper starting with `shaped`/`tensor` must not use arg0 as op."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_struct"() {members = [], sym_name = "shaped"} : () -> ()
          "clover.declare_struct"() {members = [], parent = "shaped", sym_name = "tensor"} : () -> ()
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            members = [{name = "input", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}],
            sym_name = "test.CheckOp"
          } : () -> ()
          func.func private @assert_shaped(%s: !clover.typeref<shaped>) {
            %c = "clover.literal"() {value = true} : () -> i1
            %msg = "clover.literal"() {value = "bad shaped"} : () -> !clover.string
            "clover.assert_"(%c, %msg) : (i1, !clover.string) -> ()
            return
          }
          func.func @verify_test_CheckOp(%arg0: !clover.typeref<test.CheckOp>) attributes {clover_base_op = "test.CheckOp"} {
            %in = "clover.get_instance_member"(%arg0) {member_name = "input"} : (!clover.typeref<test.CheckOp>) -> !clover.typeref<tensor>
            %s = "clover.cast"(%in) : (!clover.typeref<tensor>) -> !clover.typeref<shaped>
            %unused = "clover.call"(%s) {callee = @assert_shaped} : (!clover.typeref<shaped>) -> !clover.none
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_text = str(cpp_module)
    self.assertIn(
        'emitc.verbatim "template <typename CloverOpT>"',
        emitc_text,
    )
    self.assertIn(
        'func.func @assert_shaped(%arg0: !emitc.opaque<"CloverOpT">,'
        ' %arg1: !emitc.opaque<"Value">) -> !emitc.opaque<"LogicalResult">',
        emitc_text,
    )
    self.assertIn(
        'emitc.call_opaque "::mlir::test::assert_shaped"(%arg0, %0) :'
        ' (!emitc.opaque<"CheckOp">, !emitc.opaque<"Value">) ->'
        ' !emitc.opaque<"LogicalResult">',
        emitc_text,
    )

  def test_emit_cpp_self_header_included_first(self):
    """`self_header` is emitted as the first `#include` before STL headers."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @verify_test_FooOp(%arg0: i32) {
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          mod,
          headers=_HEADERS,
          self_header="clover/test/foo_verifiers.h",
      )
    emitc_text = str(cpp_module)
    self_inc = 'emitc.include "clover/test/foo_verifiers.h"'
    algo_inc = 'emitc.include <"algorithm">'
    self.assertIn(self_inc, emitc_text)
    self.assertLess(emitc_text.index(self_inc), emitc_text.index(algo_inc))

  def test_emit_cpp_rejects_invalid_headers(self):
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          func.func @verify_test_FooOp(%arg0: i32) {
            return
          }
        }
        """,
        self.ctx,
    )
    bad = 'foo.h"\n#include "evil.h'
    cpp_module = ir.Module.create()
    with self.assertRaisesRegex(ValueError, "--self_header"):
      with ir.InsertionPoint(cpp_module.body):
        cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS, self_header=bad)
    cpp_module = ir.Module.create()
    with self.assertRaisesRegex(ValueError, "header"):
      with ir.InsertionPoint(cpp_module.body):
        cpp_emitter_lib.emit_cpp(mod, headers=[bad])

  def test_dispatch_wraps_value_error_with_source_location(self):
    prev = self.ctx.allow_unregistered_dialects
    self.ctx.allow_unregistered_dialects = True
    try:
      mod = ir.Module.parse(
          """
          module attributes {clover.cpp_namespace = "mlir::test"} {
            func.func @verify_test_FooOp(%arg0: i32) {
              "test.nonexistent_op"() : () -> () loc("path/to/spec.clover":7:2)
              return
            }
          }
          """,
          self.ctx,
      )
    finally:
      self.ctx.allow_unregistered_dialects = prev
    cpp_module = ir.Module.create()
    with self.assertRaisesRegex(
        RuntimeError,
        r"ValueError: Unhandled op: test\.nonexistent_op"
        r" \(at spec\.clover:7\)",
    ):
      with ir.InsertionPoint(cpp_module.body):
        cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)

  def test_fallible_helper_with_enum_first_arg_receives_op(self):
    """Enum-typed first args on fallible helpers get an explicit op arg."""
    mod = ir.Module.parse(
        """
        module attributes {clover.cpp_namespace = "mlir::test"} {
          "clover.declare_enum"() {
            cpp_namespace = "mlir::test",
            sym_name = "test.Mode",
            values = ["A", "B"]
          } : () -> ()
          "clover.declare_struct"() {
            cpp_namespace = "mlir::test",
            sym_name = "test.EnumHelperOp",
            mlir_op_name = "test.enum_helper",
            members = []
          } : () -> ()
          func.func private @check_mode(%m: !clover.typeref<test.Mode>, %x: si64) -> i1 {
            %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
            %ok = "clover.compare"(%x, %c0) {pred = 4 : i32} : (si64, si64) -> i1
            %msg = "clover.literal"() {value = "x must be positive"} : () -> !clover.string
            "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
            return %ok : i1
          }
          func.func @verify_test_EnumHelperOp(%op: !clover.typeref<test.EnumHelperOp>, %m: !clover.typeref<test.Mode>, %x: si64) attributes {clover_base_op = "test.EnumHelperOp"} {
            %res = "clover.call"(%m, %x) {callee = @check_mode} : (!clover.typeref<test.Mode>, si64) -> i1
            return
          }
        }
        """,
        self.ctx,
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(mod, headers=_HEADERS)
    self.assertTrue(cpp_module.operation.verify())
    emitc_str = str(cpp_module)
    self.assertIn("CloverOpT", emitc_str)
    self.assertNotIn("v1.emitOpError", emitc_str)


class CppEmitterSnippetsTest(absltest.TestCase):
  """Tests for private snippet helpers in cpp_emitter_lib.py and builtins.py."""

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    self.ctx.load_all_available_dialects()
    self.enter_context(self.ctx)
    self.enter_context(ir.Location.unknown())
    self.module = ir.Module.create()
    with ir.InsertionPoint(self.module.body):
      func_type = ir.FunctionType.get([], [])
      self.func_op = func.FuncOp("test_fn", func_type)
      self.block = self.func_op.add_entry_block()

  def _make_val(self, type_str: str = "i32") -> ir.Value:
    with ir.InsertionPoint.at_block_begin(self.block):
      return emitc_utils.declare_emitc_var(ir.Type.parse(type_str))

  def _verify_module(self):
    with ir.InsertionPoint(self.block):
      func.ReturnOp([])
    self.assertTrue(self.module.operation.verify())

  def test_emit_constant_int_match(self):
    dst = self._make_val()
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      builtins._emit_constant_int_match(
          dst,
          op,
          dense_attr_type="mlir::DenseIntElementsAttr",
          match_pattern_fn="mlir::matchPattern",
          m_constant_fn="mlir::m_Constant",
          ap_int_type="llvm::APInt",
      )
    self._verify_module()
    emitted = str(self.module)
    self.assertIn("attr.isSplat()", emitted)
    self.assertIn("tryGetNumElements()", emitted)
    self.assertIn("*num_elements > 0", emitted)
    self.assertNotIn("llvm::none_of", emitted)
    self.assertIn("splat.getBitWidth() > 0", emitted)
    self.assertIn("splat.getActiveBits() <= 63", emitted)
    self.assertIn(
        "splat.getBitWidth() <= 64 || splat.getSignificantBits() <= 64",
        emitted,
    )
    self.assertIn("splat.getZExtValue()", emitted)
    self.assertIn("splat.getSExtValue()", emitted)

  def test_emit_constant_ints_match(self):
    dst = self._make_val()
    op = self._make_val()
    with ir.InsertionPoint(self.block):
      builtins._emit_constant_ints_match(
          dst,
          op,
          dense_attr_type="mlir::DenseIntElementsAttr",
          match_pattern_fn="mlir::matchPattern",
          m_constant_fn="mlir::m_Constant",
          ap_int_type="llvm::APInt",
      )
    self._verify_module()
    emitted = str(self.module)
    self.assertNotIn("getRank()", emitted)
    self.assertNotIn("attr.getNumElements()", emitted)
    self.assertIn("isUnsignedInteger()", emitted)
    self.assertIn("tryGetNumElements()", emitted)
    self.assertIn("value.getBitWidth() == 0", emitted)
    self.assertIn("value.getActiveBits() > 63", emitted)
    self.assertIn(
        "value.getBitWidth() > 64 && value.getSignificantBits() > 64",
        emitted,
    )
    self.assertIn("value.getZExtValue()", emitted)


if __name__ == "__main__":
  absltest.main()
