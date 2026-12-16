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

"""Unit tests for `testing/differential/divergence.py`."""

from absl.testing import absltest
from absl.testing import parameterized
from clover import clover_dialect
from clover.testing.differential import divergence
from mlir import ir


class DivergenceTest(parameterized.TestCase):

  @parameterized.parameters(
      (
          'kernel-derived(FINDINGS_TFL #21)',
          'kernel-derived',
          'FINDINGS_TFL',
          21,
          '',
      ),
      (
          'runtime-constraint(FINDINGS_TFL #2)',
          'runtime-constraint',
          'FINDINGS_TFL',
          2,
          '',
      ),
      (
          'sampler-unviolable(FINDINGS_TFL #21)',
          'sampler-unviolable',
          'FINDINGS_TFL',
          21,
          '',
      ),
      (
          'stricter-than-upstream(FINDINGS_TEST #1)',
          'stricter-than-upstream',
          'FINDINGS_TEST',
          1,
          '',
      ),
      (
          (
              'truncated-diagnostic(FINDINGS_TFL #20, pending runtime type'
              ' formatting)'
          ),
          'truncated-diagnostic',
          'FINDINGS_TFL',
          20,
          'pending runtime type formatting',
      ),
      (
          'upstream-crash(FINDINGS_TFL #24)',
          'upstream-crash',
          'FINDINGS_TFL',
          24,
          '',
      ),
      (
          'upstream-quirk(FINDINGS_TFL #15)',
          'upstream-quirk',
          'FINDINGS_TFL',
          15,
          '',
      ),
  )
  def test_parse_divergence_valid(
      self, raw, expected_kind, expected_doc, expected_sec, expected_extra
  ):
    spec = divergence.parse_divergence(raw)
    self.assertEqual(spec.kind, expected_kind)
    self.assertEqual(spec.doc_name, expected_doc)
    self.assertEqual(spec.section_number, expected_sec)
    self.assertEqual(spec.extra, expected_extra)
    self.assertEqual(spec.raw_str, raw)

  @parameterized.parameters(
      'unknown-kind(FINDINGS_TFL #1)',
      'kernel-derived',
      'kernel-derived()',
      'kernel-derived(FINDINGS_TFL)',
      'kernel-derived(FINDINGS_TFL #0)',
      'kernel-derived(FINDINGS_TFL #-5)',
  )
  def test_parse_divergence_invalid(self, raw):
    with self.assertRaises(ValueError):
      divergence.parse_divergence(raw)

  @parameterized.parameters(
      'runtime-constraint(FINDINGS_TFL §2)',
      'stricter-than-upstream(FINDINGS_TEST |s|1)',
  )
  def test_parse_divergence_rejects_non_hash_separators(self, raw):
    with self.assertRaisesRegex(
        ValueError, 'the section separator must be `#`'
    ):
      divergence.parse_divergence(raw)

  def test_validate_divergence_against_doc_success(self):
    doc_text = """
    # Clover Findings: TFL

    ## Constraints upstream doesn't encode

    ### 21. `paddings` second dimension must be 2
    Details here...
    """
    spec = divergence.parse_divergence('kernel-derived(FINDINGS_TFL #21)')
    divergence.validate_divergence_against_doc(
        spec, 'path/to/FINDINGS_TFL.md', doc_text
    )

  def test_validate_divergence_against_doc_mismatched_filename(self):
    doc_text = '### 21. Section\n'
    spec = divergence.parse_divergence('kernel-derived(FINDINGS_TFL #21)')
    with self.assertRaisesRegex(ValueError, 'Divergence references document'):
      divergence.validate_divergence_against_doc(
          spec, 'path/to/FINDINGS_TEST.md', doc_text
      )

  def test_validate_divergence_against_doc_missing_section(self):
    doc_text = """
    # Header
    ### 1. Section One
    ### 2. Section Two
    """
    spec = divergence.parse_divergence('kernel-derived(FINDINGS_TFL #21)')
    with self.assertRaisesRegex(ValueError, 'Section #21 not found'):
      divergence.validate_divergence_against_doc(
          spec, 'path/to/FINDINGS_TFL.md', doc_text
      )

  def test_verify_cpp_z3_site_alignment_success(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "tensor",
          members = [
            {name = "element_type", type = !clover.clover_type<TYPE_META>},
            {name = "shape", type = !clover.list<si64>}
          ]
        } : () -> ()
        "clover.declare_struct"() {
          sym_name = "test.AlignOp",
          cpp_namespace = "mlir::test",
          members = [
            {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
          ]
        } : () -> ()
        func.func @verify_test.AlignOp(%arg0: !clover.typeref<test.AlignOp>) attributes {clover_base_op = "test.AlignOp"} {
          %t = "clover.literal"() {value = true} : () -> i1
          %m1 = "clover.literal"() {value = "msg1"} : () -> !clover.string
          %m2 = "clover.literal"() {value = "msg2"} : () -> !clover.string
          "clover.assert_"(%t, %m1) : (i1, !clover.string) -> ()
          "clover.assert_"(%t, %m2) : (i1, !clover.string) -> ()
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      cpp_text = """
      inline constexpr int kCloverAssertCount_verify_test_AlignOp = 2;
      """
      divergence.verify_cpp_z3_site_alignment(
          mod, cpp_text, ops=['test.AlignOp']
      )

  def test_verify_cpp_z3_site_alignment_mismatch(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "tensor",
          members = [
            {name = "element_type", type = !clover.clover_type<TYPE_META>},
            {name = "shape", type = !clover.list<si64>}
          ]
        } : () -> ()
        "clover.declare_struct"() {
          sym_name = "test.AlignOp",
          cpp_namespace = "mlir::test",
          members = [
            {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
          ]
        } : () -> ()
        func.func @verify_test.AlignOp(%arg0: !clover.typeref<test.AlignOp>) attributes {clover_base_op = "test.AlignOp"} {
          %t = "clover.literal"() {value = true} : () -> i1
          %m1 = "clover.literal"() {value = "msg1"} : () -> !clover.string
          "clover.assert_"(%t, %m1) : (i1, !clover.string) -> ()
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      cpp_text = """
      inline constexpr int kCloverAssertCount_verify_test_AlignOp = 3;
      """
      with self.assertRaisesRegex(ValueError, 'site mismatch'):
        divergence.verify_cpp_z3_site_alignment(
            mod, cpp_text, ops=['test.AlignOp']
        )

  def test_verify_cpp_z3_site_alignment_gap(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "tensor",
          members = [
            {name = "element_type", type = !clover.clover_type<TYPE_META>},
            {name = "shape", type = !clover.list<si64>}
          ]
        } : () -> ()
        "clover.declare_struct"() {
          sym_name = "test.AlignOp",
          cpp_namespace = "mlir::test",
          members = [
            {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
          ]
        } : () -> ()
        func.func @verify_test.AlignOp(%arg0: !clover.typeref<test.AlignOp>) attributes {clover_base_op = "test.AlignOp"} {
          %t = "clover.literal"() {value = true} : () -> i1
          %m1 = "clover.literal"() {value = "msg1"} : () -> !clover.string
          %m2 = "clover.literal"() {value = "msg2"} : () -> !clover.string
          "clover.assert_"(%t, %m1) : (i1, !clover.string) -> ()
          "clover.assert_"(%t, %m2) : (i1, !clover.string) -> ()
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      # C++ source has indices {0, 2} - a gap at 1
      cpp_text = """
      mlir::LogicalResult verify_test_AlignOp() {
        if (::clover::testing::ShouldSkipAssert("test.AlignOp", 0)) return ::mlir::success();
        if (::clover::testing::ShouldSkipAssert("test.AlignOp", 2)) return ::mlir::success();
        return mlir::success();
      }
      """
      with self.assertRaisesRegex(ValueError, r'Missing: \[1\].*Extra: \[2\]'):
        divergence.verify_cpp_z3_site_alignment(
            mod, cpp_text, ops=['test.AlignOp']
        )

  def test_verify_cpp_z3_site_alignment_zero_assert_op(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "test.ZeroOp",
          cpp_namespace = "mlir::test",
          members = []
        } : () -> ()
        func.func @verify_test.ZeroOp(%arg0: !clover.typeref<test.ZeroOp>) attributes {clover_base_op = "test.ZeroOp"} {
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      cpp_text = """
      mlir::LogicalResult verify_test_ZeroOp(mlir::test::ZeroOp op) {
        return mlir::success();
      }
      """
      divergence.verify_cpp_z3_site_alignment(
          mod, cpp_text, ops=['test.ZeroOp']
      )

  def test_extract_cpp_assert_indices(self):
    cpp_text = """
    mlir::LogicalResult verify_test_ZeroOp(mlir::test::ZeroOp op) {
      return mlir::success();
    }
    mlir::LogicalResult verify_test_TwoOp(mlir::test::TwoOp op) {
      if (::clover::testing::ShouldSkipAssert("test.TwoOp", 0)) return ::mlir::success();
      if (::clover::testing::ShouldSkipAssert("test.TwoOp", 1)) return ::mlir::success();
      return mlir::success();
    }
    inline constexpr int kCloverAssertCount_verify_test_HeaderOp = 3;
    """
    indices = divergence.extract_cpp_assert_indices(cpp_text)
    self.assertEqual(indices['test.ZeroOp'], set())
    self.assertEqual(indices['test.TwoOp'], {0, 1})
    self.assertEqual(indices['test.HeaderOp'], {0, 1, 2})

  def test_find_all_op_names_excludes_unverified_and_shadowed_structs(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "tensor",
          members = []
        } : () -> ()
        "clover.declare_struct"() {
          sym_name = "test.VerifiedOp",
          cpp_namespace = "mlir::test",
          members = []
        } : () -> ()
        "clover.declare_struct"() {
          sym_name = "test.UnverifiedTableGenOp",
          cpp_namespace = "mlir::test",
          mlir_op_name = "test.unverified",
          members = [
            {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>}
          ]
        } : () -> ()
        "clover.declare_struct"() {
          sym_name = "test.ImportedOp",
          cpp_namespace = "mlir::test",
          members = []
        } : () -> ()
        "clover.declare_struct"() {
          sym_name = "test.ShadowedOp",
          cpp_namespace = "mlir::test",
          members = []
        } : () -> ()
        func.func @verify_test.VerifiedOp(%arg0: !clover.typeref<test.VerifiedOp>) attributes {clover_base_op = "test.VerifiedOp"} {
          func.return
        }
        func.func @verify_test.ImportedOp(%arg0: !clover.typeref<test.ImportedOp>) attributes {clover.module = "pkg", clover_base_op = "test.ImportedOp"} {
          func.return
        }
        func.func @verify_test.ShadowedOp.__shadowed_0(%arg0: !clover.typeref<test.ShadowedOp>) attributes {clover_base_op = "test.ShadowedOp"} {
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      self.assertEqual(divergence.find_all_op_names(mod), ['test.VerifiedOp'])
      # With ops=None, alignment checks only verified ops and ignores unverified
      # TableGen structs imported from .td.json.
      divergence.verify_cpp_z3_site_alignment(
          mod,
          'mlir::LogicalResult verify_test_VerifiedOp() { return'
          ' mlir::success(); }\n',
      )

  def test_validate_module_divergences_walks_helpers(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "test.CallerOp",
          members = []
        } : () -> ()
        func.func @check_helper() -> i1 {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "helper check"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {clover_divergence = "kernel-derived(FINDINGS_TFL #21)"} : (i1, !clover.string) -> ()
          func.return %t : i1
        }
        func.func @verify_test.CallerOp(%arg0: !clover.typeref<test.CallerOp>) attributes {clover_base_op = "test.CallerOp"} {
          %ok = "clover.call"() {callee = @check_helper} : () -> i1
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      with self.assertRaisesRegex(
          ValueError, '--findings_doc was not provided'
      ):
        divergence.validate_module_divergences(
            mod,
            ['test.CallerOp'],
            findings_doc_path=None,
            doc_text=None,
        )
      with self.assertRaisesRegex(ValueError, 'Section #21 not found'):
        divergence.validate_module_divergences(
            mod,
            ['test.CallerOp'],
            findings_doc_path='path/to/FINDINGS_TFL.md',
            doc_text='# Findings\n### 1. Other\n',
        )
      divergence.validate_module_divergences(
          mod,
          ['test.CallerOp'],
          findings_doc_path='path/to/FINDINGS_TFL.md',
          doc_text='# Findings\n### 21. Helper check\n',
      )

  def test_iter_op_divergences_custom_calls_and_array_attr(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "test.CustomCallsOp",
          members = []
        } : () -> ()
        func.func @helper_callee() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "c"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #1)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        func.func @helper_fn() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "f"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #2)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        func.func @helper_arr() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "a"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #3)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        func.func @verify_test.CustomCallsOp(
            %arg0: !clover.typeref<test.CustomCallsOp>
        ) attributes {clover_base_op = "test.CustomCallsOp"} {
          "custom.call"() {callee = @helper_callee} : () -> ()
          "custom.invoke"() {fn = @helper_fn} : () -> ()
          "custom.dispatch"() {targets = [@helper_arr]} : () -> ()
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      divs = [
          raw
          for raw, _ in divergence.iter_op_divergences(
              mod, 'test.CustomCallsOp'
          )
      ]
      self.assertEqual(
          divs,
          [
              'kernel-derived(FINDINGS_TEST #1)',
              'kernel-derived(FINDINGS_TEST #2)',
              'kernel-derived(FINDINGS_TEST #3)',
          ],
      )
      with self.assertRaisesRegex(ValueError, 'Section #3 not found'):
        divergence.validate_module_divergences(
            mod,
            ['test.CustomCallsOp'],
            findings_doc_path='path/to/FINDINGS_TEST.md',
            doc_text='# Findings\n### 1. First\n### 2. Second\n',
        )

  def test_iter_op_divergences_nested_symbol_refs(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "test.NestedCallOp",
          members = []
        } : () -> ()
        module @submod {
          func.func @h1() {
            %t = "clover.literal"() {value = true} : () -> i1
            %msg = "clover.literal"() {value = "n1"} : () -> !clover.string
            "clover.assert_"(%t, %msg) {
              clover_divergence = "kernel-derived(FINDINGS_TEST #10)"
            } : (i1, !clover.string) -> ()
            func.call @h2() : () -> ()
            func.return
          }
          func.func @h2() {
            %t = "clover.literal"() {value = true} : () -> i1
            %msg = "clover.literal"() {value = "n2"} : () -> !clover.string
            "clover.assert_"(%t, %msg) {
              clover_divergence = "kernel-derived(FINDINGS_TEST #14)"
            } : (i1, !clover.string) -> ()
            "custom.call"() {callee = @outer_fallback} : () -> ()
            func.return
          }
        }
        // Unrelated top-level @h2 shadowed by @submod::@h2 inside @submod.
        func.func @h2() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "wrong_h2"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #99)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        func.func @outer_fallback() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "outer"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #15)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        func.func @"qualmod::inline_helper"() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "q"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #11)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        func.func @dotmod.leaf_helper() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "d"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #12)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        // Top-level @top_helper must NOT match @other::@top_helper.
        func.func @top_helper() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "l"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #13)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        func.func @verify_test.NestedCallOp(
            %arg0: !clover.typeref<test.NestedCallOp>
        ) attributes {clover_base_op = "test.NestedCallOp"} {
          "custom.call"() {callee = @submod::@h1} : () -> ()
          "custom.call"() {callee = @qualmod::@inline_helper} : () -> ()
          "custom.call"() {callee = @dotmod::@leaf_helper} : () -> ()
          "custom.call"() {callee = @other::@top_helper} : () -> ()
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      divs = [
          raw
          for raw, _ in divergence.iter_op_divergences(mod, 'test.NestedCallOp')
      ]
      self.assertEqual(
          divs,
          [
              'kernel-derived(FINDINGS_TEST #10)',
              'kernel-derived(FINDINGS_TEST #14)',
              'kernel-derived(FINDINGS_TEST #15)',
              'kernel-derived(FINDINGS_TEST #11)',
              'kernel-derived(FINDINGS_TEST #12)',
          ],
      )

  def test_iter_op_divergences_dict_attr_and_non_root_verifier_exclusion(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "test.DictCallOp",
          members = []
        } : () -> ()
        "clover.declare_struct"() {
          sym_name = "test.OtherOp",
          members = []
        } : () -> ()
        func.func @helper_dict() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "dict"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #20)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        func.func @verify_test.OtherOp(
            %arg0: !clover.typeref<test.OtherOp>
        ) attributes {clover_base_op = "test.OtherOp"} {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "other"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #88)"
          } : (i1, !clover.string) -> ()
          func.return
        }
        func.func @verify_test.DictCallOp(
            %arg0: !clover.typeref<test.DictCallOp>
        ) attributes {clover_base_op = "test.DictCallOp"} {
          "custom.op"() {meta = {callee = @helper_dict}} : () -> ()
          "custom.op"() {peer = @verify_test.OtherOp} : () -> ()
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      self.assertEqual(
          [
              raw
              for raw, _ in divergence.iter_op_divergences(
                  mod, 'test.DictCallOp'
              )
          ],
          ['kernel-derived(FINDINGS_TEST #20)'],
      )
      self.assertEqual(
          [
              raw
              for raw, _ in divergence.iter_op_divergences(mod, 'test.OtherOp')
          ],
          ['kernel-derived(FINDINGS_TEST #88)'],
      )

  def test_iter_op_divergences_func_constant_indirect_call(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "test.IndirectOp",
          members = []
        } : () -> ()
        func.func @indirect_helper() -> i1 {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "ind"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "runtime-constraint(FINDINGS_TEST #7)"
          } : (i1, !clover.string) -> ()
          func.return %t : i1
        }
        func.func @verify_test.IndirectOp(
            %arg0: !clover.typeref<test.IndirectOp>
        ) attributes {clover_base_op = "test.IndirectOp"} {
          %fn = func.constant @indirect_helper : () -> i1
          %ok = func.call_indirect %fn() : () -> i1
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      divs = [
          raw
          for raw, _ in divergence.iter_op_divergences(mod, 'test.IndirectOp')
      ]
      self.assertEqual(divs, ['runtime-constraint(FINDINGS_TEST #7)'])
      divergence.validate_module_divergences(
          mod,
          ['test.IndirectOp'],
          findings_doc_path='path/to/FINDINGS_TEST.md',
          doc_text='# Findings\n### 7. Indirect\n',
      )

  def test_iter_op_divergences_cycle_safety_and_dedup(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {
          sym_name = "test.CycleOp",
          members = []
        } : () -> ()
        func.func @helper_a() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "a"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #4)"
          } : (i1, !clover.string) -> ()
          "custom.call"() {fn = @helper_b} : () -> ()
          func.return
        }
        func.func @helper_b() {
          %t = "clover.literal"() {value = true} : () -> i1
          %msg = "clover.literal"() {value = "b"} : () -> !clover.string
          "clover.assert_"(%t, %msg) {
            clover_divergence = "kernel-derived(FINDINGS_TEST #5)"
          } : (i1, !clover.string) -> ()
          "custom.call"() {target = @helper_a} : () -> ()
          func.return
        }
        func.func @verify_test.CycleOp(
            %arg0: !clover.typeref<test.CycleOp>
        ) attributes {clover_base_op = "test.CycleOp"} {
          "custom.call"() {fn = @helper_a} : () -> ()
          "custom.call"() {fn = @helper_a} : () -> ()
          "custom.call"() {fn = @verify_test.CycleOp} : () -> ()
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      divs = [
          raw for raw, _ in divergence.iter_op_divergences(mod, 'test.CycleOp')
      ]
      self.assertEqual(
          divs,
          [
              'kernel-derived(FINDINGS_TEST #4)',
              'kernel-derived(FINDINGS_TEST #5)',
          ],
      )

  def test_find_all_op_names_skips_shaped_and_subtypes(self):
    ctx = ir.Context()
    clover_dialect.register_dialect(ctx)
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown(ctx):
      ir_text = """
      module {
        "clover.declare_struct"() {sym_name = "shaped", members = []} : () -> ()
        "clover.declare_struct"() {
          sym_name = "tensor", parent = "shaped", members = []
        } : () -> ()
        "clover.declare_struct"() {
          sym_name = "custom.QuantShaped", parent = "shaped", members = []
        } : () -> ()
        "clover.declare_struct"() {sym_name = "test.FooOp", members = []} : () -> ()
        func.func @verify_shaped() { func.return }
        func.func @verify_tensor() { func.return }
        func.func @verify_custom_QuantShaped() { func.return }
        func.func @verify_test_FooOp(
            %arg0: !clover.typeref<test.FooOp>
        ) attributes {clover_base_op = "test.FooOp"} {
          func.return
        }
      }
      """
      mod = ir.Module.parse(ir_text, ctx)
      self.assertEqual(divergence.find_all_op_names(mod), ['test.FooOp'])


if __name__ == '__main__':
  absltest.main()
