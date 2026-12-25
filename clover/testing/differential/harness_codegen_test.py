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

"""Unit tests for `testing/differential/harness_codegen.py`."""

from absl.testing import absltest
from clover import clover_dialect
from clover.testing.differential import harness_codegen
from mlir import ir


class HarnessCodegenTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.ctx = ir.Context()
    clover_dialect.register_dialect(self.ctx)
    self.ctx.load_all_available_dialects()
    self.ctx.allow_unregistered_dialects = True
    self.enter_context(self.ctx)
    self.loc = self.enter_context(ir.Location.unknown(self.ctx))

  def test_generate_dispatch_inc(self):
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.MockOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "x", ods_operand_index = 0 : i64, type = !clover.typeref<tensor>},
          {name = "out", ods_result_index = 0 : i64, type = !clover.typeref<tensor>}
        ]
      } : () -> ()
    }
    """
    mod = ir.Module.parse(ir_text, self.ctx)
    inc_text = harness_codegen.generate_dispatch_inc(
        mod, ['test.MockOp'], dialect_class='::mlir::test::TestDialect'
    )
    self.assertIn(
        '#include "clover/testing/differential/diff_harness.h"', inc_text
    )
    self.assertIn('namespace clover::testing {', inc_text)
    self.assertIn('"test.MockOp"', inc_text)
    self.assertIn('MakeOpRunner<mlir::test::MockOp', inc_text)
    self.assertIn('mlir::test::verify_test_MockOp', inc_text)
    self.assertIn('::mlir::test::TestDialect', inc_text)

    custom_inc = harness_codegen.generate_dispatch_inc(
        mod,
        ['test.MockOp'],
        dialect_class='::mlir::test::TestDialect',
        harness_header='custom/pkg/diff_harness.h',
    )
    self.assertIn('#include "custom/pkg/diff_harness.h"', custom_inc)
    self.assertNotIn('clover/testing/differential/diff_harness.h', custom_inc)

  def test_generate_dispatch_inc_raises_on_unknown_dialect_prefix(self):
    mod = ir.Module.parse(
        """
        module {
          "clover.declare_struct"() {
            sym_name = "test.KnownOp", cpp_namespace = "mlir::test", members = []
          } : () -> ()
          "clover.declare_struct"() {sym_name = "other.MockOp", members = []} : () -> ()
        }
        """,
        self.ctx,
    )
    with self.assertRaisesRegex(
        ValueError, "C\\+\\+ op class for 'other.MockOp'"
    ):
      harness_codegen.generate_dispatch_inc(
          mod, ['other.MockOp'], dialect_class='::mlir::test::TestDialect'
      )

  def test_generate_dispatch_inc_raises_on_unresolvable_namespace(self):
    no_namespace_mod = ir.Module.parse(
        """
        module {
          "clover.declare_struct"() {sym_name = "test.MockOp", members = []} : () -> ()
        }
        """,
        self.ctx,
    )
    conflicting_mod = ir.Module.parse(
        """
        module {
          "clover.declare_struct"() {
            sym_name = "a.MockOp", cpp_namespace = "mlir::a", members = []
          } : () -> ()
          "clover.declare_struct"() {
            sym_name = "b.MockOp", cpp_namespace = "mlir::b", members = []
          } : () -> ()
        }
        """,
        self.ctx,
    )
    for mod, op_name in (
        (no_namespace_mod, 'test.MockOp'),
        (conflicting_mod, 'a.MockOp'),
    ):
      with self.subTest(op_name=op_name):
        with self.assertRaisesRegex(
            ValueError, 'Cannot resolve C\\+\\+ namespaces'
        ):
          harness_codegen.generate_dispatch_inc(
              mod, [op_name], dialect_class='::mlir::test::TestDialect'
          )

  def test_generate_dispatch_inc_requires_dialect_class(self):
    mod = ir.Module.parse('module {}', self.ctx)
    with self.assertRaisesRegex(ValueError, '--dialect_class'):
      harness_codegen.generate_dispatch_inc(mod, [], dialect_class='')

  def test_generate_dispatch_inc_requires_harness_header(self):
    mod = ir.Module.parse('module {}', self.ctx)
    with self.assertRaisesRegex(ValueError, '--harness_header'):
      harness_codegen.generate_dispatch_inc(
          mod,
          [],
          dialect_class='::mlir::test::TestDialect',
          harness_header='',
      )
    with self.assertRaisesRegex(ValueError, '--harness_header'):
      harness_codegen.generate_dispatch_inc(
          mod,
          [],
          dialect_class='::mlir::test::TestDialect',
          harness_header='foo.h"\n#include "evil.h',
      )

  def test_generate_main_cc(self):
    default_cc = harness_codegen.generate_main_cc(
        'pkg/ops.h', 'pkg/verifiers.h', 'out/dir/test_dispatch.inc'
    )
    self.assertIn('#include "pkg/ops.h"', default_cc)
    self.assertIn('#include "pkg/verifiers.h"', default_cc)
    self.assertIn(
        '#include "clover/testing/differential/diff_harness.h"', default_cc
    )
    self.assertIn('#include "test_dispatch.inc"', default_cc)

    custom_cc = harness_codegen.generate_main_cc(
        None,
        None,
        'out/dir/test_dispatch.inc',
        harness_header='custom/pkg/diff_harness.h',
        runtime_constraints_header='custom/pkg/runtime_constraints.h',
    )
    self.assertIn('#include "custom/pkg/diff_harness.h"', custom_cc)
    self.assertIn('#include "custom/pkg/runtime_constraints.h"', custom_cc)
    self.assertLess(
        custom_cc.index('#include "custom/pkg/diff_harness.h"'),
        custom_cc.index('#include "custom/pkg/runtime_constraints.h"'),
    )
    self.assertLess(
        custom_cc.index('#include "custom/pkg/runtime_constraints.h"'),
        custom_cc.index('#include "test_dispatch.inc"'),
    )
    self.assertNotIn('clover/testing/differential/diff_harness.h', custom_cc)

    with self.assertRaisesRegex(ValueError, '--harness_header'):
      harness_codegen.generate_main_cc(None, None, None, harness_header='')

  def test_generate_dispatch_inc_skips_resolution_without_dispatched_ops(self):
    # Namespaces are resolved only when some selected op is dispatched.
    mod = ir.Module.parse(
        """
        module {
          "clover.declare_struct"() {sym_name = "test.MockOp", members = []} : () -> ()
        }
        """,
        self.ctx,
    )
    inc_text = harness_codegen.generate_dispatch_inc(
        mod, [], dialect_class='::mlir::test::TestDialect'
    )
    self.assertNotIn('MakeOpRunner', inc_text)

  def test_generate_dispatch_inc_undotted_and_module_namespace(self):
    undotted_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "MockOp",
        cpp_namespace = "mlir::custom",
        members = []
      } : () -> ()
    }
    """
    undotted_mod = ir.Module.parse(undotted_ir, self.ctx)
    undotted_inc = harness_codegen.generate_dispatch_inc(
        undotted_mod, ['MockOp'], dialect_class='::mlir::custom::CustomDialect'
    )
    self.assertIn('MakeOpRunner<mlir::custom::MockOp', undotted_inc)
    self.assertIn('mlir::custom::verify_MockOp', undotted_inc)
    self.assertNotIn('verify_clover_MockOp', undotted_inc)

    override_ir = """
    module attributes {clover.cpp_namespace = "::custom::verifiers"} {
      "clover.declare_struct"() {
        sym_name = "test.MockOp",
        cpp_namespace = "mlir::test",
        members = []
      } : () -> ()
    }
    """
    override_mod = ir.Module.parse(override_ir, self.ctx)
    override_inc = harness_codegen.generate_dispatch_inc(
        override_mod,
        ['test.MockOp'],
        dialect_class='::mlir::test::TestDialect',
    )
    self.assertIn('MakeOpRunner<mlir::test::MockOp', override_inc)
    self.assertIn('custom::verifiers::verify_test_MockOp', override_inc)

  def test_generate_main_cc_rejects_invalid_headers(self):
    bad = 'foo.h"\n#include "evil.h'
    with self.assertRaisesRegex(ValueError, '--op_header'):
      harness_codegen.generate_main_cc(bad, None, None)
    with self.assertRaisesRegex(ValueError, '--verifier_header'):
      harness_codegen.generate_main_cc(None, bad, None)
    with self.assertRaisesRegex(ValueError, '--harness_header'):
      harness_codegen.generate_main_cc(None, None, None, harness_header=bad)
    with self.assertRaisesRegex(ValueError, '--runtime_constraints_header'):
      harness_codegen.generate_main_cc(
          None, None, None, runtime_constraints_header=bad
      )


if __name__ == '__main__':
  absltest.main()
