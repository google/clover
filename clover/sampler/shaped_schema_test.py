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

"""Unit tests for `shaped` / `tensor` hierarchy handling in `sampler/schema.py`."""

from absl.testing import absltest
from clover.sampler import sampler
from clover.sampler import schema as schema_lib
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3


def _wrap_shaped_module(
    body: str, extra_builtins: tuple[str, ...] = ('f32',)
) -> str:
  """Wraps `body` in a Clover module declaring `shaped`, `tensor`, and builtins."""
  builtin_lines = '\n'.join(
      f'      "clover.declare_builtin_type"() {{sym_name = "{name}"}} : ()'
      ' -> ()'
      for name in (*extra_builtins, 'type_meta')
  )
  return f"""
    module {{
{builtin_lines}
      "clover.declare_struct"() {{sym_name = "shaped", members = [
        {{name = "shape", type = !clover.optional<!clover.list<i64>>}},
        {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
      ]}} : () -> ()
      "clover.declare_struct"() {{sym_name = "tensor", parent = "shaped", members = [
        {{name = "shape", type = !clover.optional<!clover.list<i64>>}},
        {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
      ]}} : () -> ()
{body}
    }}
    """


class ShapedSchemaTest(z3_emitter_test_lib.Z3EmitterTestBase):
  """Tests `shaped` supertype schema flattening, axioms, and sampling."""

  def test_helper_only_shaped_preserves_single_tag_runtime_schema(self):
    """Widening helpers to `shaped` must not split `RuntimeType` schemas."""
    ir_text = _wrap_shaped_module("""
      "clover.declare_struct"() {sym_name = "test.TensorOnlyOp", members = [
        {name = "x", type = !clover.runtime_type}
      ]} : () -> ()
      func.func private @is_ranked(%s: !clover.typeref<shaped>) -> i1 {
        %sh = "clover.get_instance_member"(%s) {member_name = "shape"}
            : (!clover.typeref<shaped>) -> !clover.optional<!clover.list<i64>>
        %none = "clover.literal"() {value} : () -> !clover.optional<!clover.list<i64>>
        %ok = "clover.compare"(%sh, %none) {pred = 1 : i32}
            : (!clover.optional<!clover.list<i64>>, !clover.optional<!clover.list<i64>>) -> i1
        func.return %ok : i1
      }
      func.func @verify_tensor_only(
          %op: !clover.typeref<test.TensorOnlyOp>
      ) attributes {clover_base_op = "test.TensorOnlyOp"} {
        %t = "clover.get_instance_member"(%op) {member_name = "x"}
            : (!clover.typeref<test.TensorOnlyOp>) -> !clover.typeref<tensor>
        %s = "clover.cast"(%t) : (!clover.typeref<tensor>) -> !clover.typeref<shaped>
        %r = "clover.call"(%s) {callee = @is_ranked} : (!clover.typeref<shaped>) -> i1
        %msg = "clover.literal"() {value = "ranked"} : () -> !clover.string
        "clover.assert_"(%r, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """)
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.TensorOnlyOp'
    )
    sc = schema_lib.build_schema(gen, max_rank=2)
    self.assertNotIn('x.is_shaped', sc.by_path)
    self.assertNotIn('x.is_tensor', sc.by_path)
    self.assertIn('x.is_ranked', sc.by_path)
    self.assertIn('x.element_type', sc.by_path)
    self.assertEqual(sc.by_path['x.element_type'].gate_conditions, ())

  def test_runtime_type_with_active_shaped_samples_both_variants(self):
    """Active `shaped` emits mutually exclusive `is_shaped` and `is_tensor` gates."""
    ir_text = _wrap_shaped_module(
        """
      "clover.declare_struct"() {sym_name = "test.ActiveShapedOp", members = [
        {name = "x", type = !clover.runtime_type}
      ]} : () -> ()
      func.func @verify_active(
          %op: !clover.typeref<test.ActiveShapedOp>
      ) attributes {clover_base_op = "test.ActiveShapedOp"} {
        %x = "clover.get_instance_member"(%op) {member_name = "x"}
            : (!clover.typeref<test.ActiveShapedOp>) -> !clover.runtime_type
        %tm = "clover.get_global_symbol"() {name = @shaped}
            : () -> !clover.clover_type<TYPE_META>
        %ok = "clover.call"(%x, %tm) {callee = @isinstance}
            : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "shaped"} : () -> !clover.string
        "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('f32', 'i32'),
    )
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx),
        'test.ActiveShapedOp',
        bounds={'len(x.shape)': 2, 'max(x.shape)': 8},
    )
    sc = schema_lib.build_schema(gen, max_rank=4)
    self.assertIn('x.is_shaped', sc.by_path)
    self.assertIn('x.is_tensor', sc.by_path)
    self.assertEqual(sc.by_path['len(x.shaped.shape)'].int_bounds, (0, 2))
    self.assertEqual(sc.by_path['len(x.tensor.shape)'].int_bounds, (0, 2))
    self.assertEqual(sc.by_path['x.shaped.shape[0]'].int_bounds, (0, 8))
    self.assertEqual(sc.by_path['x.tensor.shape[0]'].int_bounds, (0, 8))

    suite = sampler.DiverseSampler(
        gen,
        config=sampler.SamplerConfig(max_rank=2, max_dim=8, seed=7),
    ).sample_suite(6)
    self.assertLen(suite.results, 6)
    kinds = {
        next(iter(r.sample['x']))
        for r in suite.results
        if isinstance(r.sample['x'], dict)
    }
    self.assertEqual(kinds, {'shaped', 'tensor'})

  def test_direct_shaped_member_emits_is_tensor_and_deconstructs_both(self):
    """A direct `shaped` member exposes `is_tensor` and renders both kinds."""
    ir_text = _wrap_shaped_module("""
      "clover.declare_struct"() {sym_name = "test.DirectShapedOp", members = [
        {name = "x", type = !clover.typeref<shaped>}
      ]} : () -> ()
      func.func @verify_direct(
          %op: !clover.typeref<test.DirectShapedOp>
      ) attributes {clover_base_op = "test.DirectShapedOp"} {
        func.return
      }
    """)
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx),
        'test.DirectShapedOp',
        bounds={'len(x.shape)': 2},
    )
    sc = schema_lib.build_schema(gen, max_rank=2)
    self.assertIn('x.is_tensor', sc.by_path)
    self.assertIn('x.is_ranked', sc.by_path)
    self.assertIn('x.element_type', sc.by_path)
    schema_lib.add_domain_axioms(gen, sc)

    for is_tensor_val, expected_key in ((True, 'tensor'), (False, 'shaped')):
      with self.subTest(is_tensor=is_tensor_val):
        gen.solver.push()
        gen.solver.add(
            sc.by_path['x.is_tensor'].z3_expr == z3.BoolVal(is_tensor_val)
        )
        self.assertEqual(self._check(gen.solver), z3.sat)
        sample = schema_lib.sample_to_dict(gen, gen.solver.model())
        self.assertIn(expected_key, sample['x'])
        gen.solver.pop()

  def test_constant_int_on_runtime_type_with_active_shaped_pins_tensor(self):
    """`constant_int` pins `is_tensor == True` when `shaped` is also active."""
    ir_text = _wrap_shaped_module(
        """
      "clover.declare_struct"() {sym_name = "test.ShapedConstOp", members = [
        {name = "x", type = !clover.runtime_type},
        {name = "axis", type = !clover.runtime_type}
      ]} : () -> ()
      func.func @verify_shaped_const(
          %op: !clover.typeref<test.ShapedConstOp>
      ) attributes {clover_base_op = "test.ShapedConstOp"} {
        %x = "clover.get_instance_member"(%op) {member_name = "x"}
            : (!clover.typeref<test.ShapedConstOp>) -> !clover.runtime_type
        %tm = "clover.get_global_symbol"() {name = @shaped}
            : () -> !clover.clover_type<TYPE_META>
        %ok = "clover.call"(%x, %tm) {callee = @isinstance}
            : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "shaped"} : () -> !clover.string
        "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
        %ax = "clover.get_instance_member"(%op) {member_name = "axis"}
            : (!clover.typeref<test.ShapedConstOp>) -> !clover.typeref<tensor>
        %c = "clover.call"(%ax) {callee = @constant_int}
            : (!clover.typeref<tensor>) -> !clover.optional<i64>
        func.return
      }
    """,
        extra_builtins=('f32', 'i32'),
    )
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx),
        'test.ShapedConstOp',
        bounds={'len(x.shape)': 2, 'len(axis.shape)': 1},
    )
    sc = schema_lib.build_schema(gen, max_rank=2)
    schema_lib.add_domain_axioms(gen, sc)
    # When constant_int_0 is present, `axis` must be a plain `tensor` (never
    # non-tensor `shaped`), because `constant_int` is `tensor`-only.
    self.assertEqual(
        self._check(
            gen.solver,
            sc.by_path['constant_int_0.is_some'].z3_expr,
            z3.Not(sc.by_path['axis.is_tensor'].z3_expr),
        ),
        z3.unsat,
    )
    # Constant shape axioms must also apply to the nested `axis.tensor.*`
    # schema variables rather than being silently skipped via `axis.*`.
    self.assertEqual(
        self._check(
            gen.solver,
            sc.by_path['constant_int_0.is_some'].z3_expr,
            z3.Not(sc.by_path['axis.tensor.is_ranked'].z3_expr),
        ),
        z3.unsat,
    )

  def test_non_tensor_shaped_excludes_quantized_element_types(self):
    """Non-tensor `shaped` rejects `Quantized` under declared and unrestricted modes."""
    tm = z3_types.TypeMetaSort
    ir_text = _wrap_shaped_module(
        """
      "clover.declare_struct"() {sym_name = "test.QuantShapedOp", members = [
        {name = "rt", type = !clover.runtime_type},
        {name = "direct", type = !clover.typeref<shaped>}
      ]} : () -> ()
      func.func @verify_quant(
          %op: !clover.typeref<test.QuantShapedOp>
      ) attributes {clover_base_op = "test.QuantShapedOp"} {
        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.QuantShapedOp>) -> !clover.runtime_type
        %tm = "clover.get_global_symbol"() {name = @shaped}
            : () -> !clover.clover_type<TYPE_META>
        %ok = "clover.call"(%rt, %tm) {callee = @isinstance}
            : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "shaped"} : () -> !clover.string
        "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('f32', 'quantized<i8, f32>'),
    )
    for restrict in (True, False):
      with self.subTest(restrict_elem_types_to_declared=restrict):
        gen = z3_emitter_lib.Z3InputGenerator(
            ir.Module.parse(ir_text, context=self.ctx),
            'test.QuantShapedOp',
            bounds={'len(rt.shape)': 2, 'len(direct.shape)': 2},
        )
        sc = schema_lib.build_schema(gen, max_rank=2)
        self.assertEqual(
            sc.by_path['rt.shaped.element_type'].enum_values, ('f32',)
        )
        self.assertEqual(
            sc.by_path['rt.tensor.element_type'].enum_values,
            ('f32', 'quantized<i8, f32>'),
        )
        schema_lib.add_domain_axioms(
            gen, sc, restrict_elem_types_to_declared=restrict
        )
        # Runtime-variant non-tensor `shaped` forbids `Quantized`.
        self.assertEqual(
            self._check(
                gen.solver,
                sc.by_path['rt.is_shaped'].z3_expr,
                tm.is_Quantized(sc.by_path['rt.shaped.element_type'].z3_expr),
            ),
            z3.unsat,
        )
        # Runtime-variant `tensor` still allows `Quantized`.
        self.assertEqual(
            self._check(
                gen.solver,
                sc.by_path['rt.is_tensor'].z3_expr,
                tm.is_Quantized(sc.by_path['rt.tensor.element_type'].z3_expr),
            ),
            z3.sat,
        )
        # Direct `shaped` forbids `Quantized` when non-tensor, allows when
        # tensor.
        self.assertEqual(
            self._check(
                gen.solver,
                z3.Not(sc.by_path['direct.is_tensor'].z3_expr),
                tm.is_Quantized(sc.by_path['direct.element_type'].z3_expr),
            ),
            z3.unsat,
        )
        self.assertEqual(
            self._check(
                gen.solver,
                sc.by_path['direct.is_tensor'].z3_expr,
                tm.is_Quantized(sc.by_path['direct.element_type'].z3_expr),
            ),
            z3.sat,
        )

  def test_standalone_shaped_without_subtypes_excludes_quantized_dtypes(self):
    """`shaped` declared without children still excludes quantized dtypes."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "quantized"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "shaped",
        members = [
          {name = "shape", type = !clover.optional<!clover.list<i64>>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.ShapedOnlyOp",
        members = [{name = "x", type = !clover.typeref<shaped>}]
      } : () -> ()
      func.func @verify_test.ShapedOnlyOp(
          %op: !clover.typeref<test.ShapedOnlyOp>
      ) attributes {clover_base_op = "test.ShapedOnlyOp"} {
        func.return
      }
    }
    """
    mod = ir.Module.parse(mlir_text, context=self.ctx)
    tm = z3_types.TypeMetaSort
    for restrict in (True, False):
      with self.subTest(restrict_elem_types_to_declared=restrict):
        gen = z3_emitter_lib.Z3InputGenerator(
            mod, 'test.ShapedOnlyOp', bounds={'len(x.shape)': 2}
        )
        shaped_sort = gen.clover_to_z3_sort[gen.name_to_clover_type['shaped']]
        self.assertFalse(getattr(shaped_sort, 'is_supertype', False))

        sc = schema_lib.build_schema(gen, max_rank=2)
        self.assertNotIn('x.is_tensor', sc.by_path)
        self.assertEqual(sc.by_path['x.element_type'].enum_values, ('f32',))
        self.assertNotEmpty(sc.shaped_axioms)

        schema_lib.add_domain_axioms(
            gen, sc, restrict_elem_types_to_declared=restrict
        )
        self.assertEqual(
            self._check(
                gen.solver,
                tm.is_Quantized(sc.by_path['x.element_type'].z3_expr),
            ),
            z3.unsat,
        )
        self.assertEqual(
            self._check(
                gen.solver,
                tm.is_Float(sc.by_path['x.element_type'].z3_expr),
            ),
            z3.sat,
        )


if __name__ == '__main__':
  absltest.main()
