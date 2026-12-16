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

"""Unit tests for Z3 domain sort registration and constraints."""

from typing import Any, cast

from absl.testing import absltest
from clover import types as types_mod
from clover import utils as clover_utils
from clover.z3_emitter import domain
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3


class DomainTest(z3_emitter_test_lib.Z3EmitterTestBase):
  """Tests domain sort construction and constraint generation."""

  def test_create_enum_sort_creates_constructors(self):
    sort, members = domain.create_enum_sort('MyEnum', ['FOO', 'BAR'])
    self.assertIn('FOO', members)
    self.assertIn('BAR', members)
    self.assertEqual(str(sort.name()), 'MyEnum')

  def test_create_enum_sort_is_reentrant(self):
    sort1, _ = domain.create_enum_sort('RepeatedEnum', ['A', 'B'])
    sort2, _ = domain.create_enum_sort('RepeatedEnum', ['A', 'B'])
    self.assertEqual(str(sort1.name()), str(sort2.name()))

  def test_domain_constraints_bounded_integer(self):
    expr = z3.Int('i8_val')
    constraints = domain.domain_constraints(
        self.generator, expr, types_mod.IntegerType(8, signed=True)
    )
    self.assertLen(constraints, 1)
    s = z3.Solver()
    s.add(constraints)
    s.add(expr < -128)
    self.assertEqual(self._check(s), z3.unsat)

  def test_domain_constraints_optional_integer(self):
    opt_type = types_mod.OptionalType(types_mod.IntegerType(8, signed=False))
    opt_sort = domain.get_or_create_sort_for_type(self.generator, opt_type)
    expr = z3.Const('opt_ui8', opt_sort)
    constraints = domain.domain_constraints(self.generator, expr, opt_type)
    self.assertNotEmpty(constraints)

  def test_domain_constraints_struct(self):
    struct_type = types_mod.StructType(
        'MyStruct', {'f': types_mod.IntegerType(8, signed=True)}
    )
    f_sort = domain.get_or_create_sort_for_type(
        self.generator, struct_type.members['f']
    )
    dt = z3.Datatype('MyStruct')
    dt.declare('MyStruct_mk', ('member_f', f_sort))
    struct_sort = dt.create()
    domain.register_sort(
        self.generator, struct_type, struct_sort, {'f': struct_sort.member_f}
    )
    expr = z3.Const('s', struct_sort)
    constraints = domain.domain_constraints(self.generator, expr, struct_type)
    self.assertNotEmpty(constraints)

  def test_integer_bounds(self):
    self.assertEqual(
        domain.integer_bounds(types_mod.IntegerType(8, signed=True)),
        (-128, 127),
    )
    self.assertEqual(
        domain.integer_bounds(types_mod.IntegerType(8, signed=False)), (0, 255)
    )
    self.assertEqual(
        domain.integer_bounds(types_mod.IntegerType(16, signed=None)),
        (-32768, 32767),
    )
    self.assertIsNone(domain.integer_bounds(types_mod.IntegerType(None)))

  def test_is_value_struct(self):
    struct_type = types_mod.StructType(
        'tensor', {'shape': types_mod.ListType(types_mod.IntegerType(64))}
    )
    self.assertTrue(domain.is_value_struct(struct_type))
    op_struct = types_mod.StructType(
        'math.add', {'lhs': types_mod.IntegerType(32)}
    )
    self.assertFalse(domain.is_value_struct(op_struct))

  def test_register_sort(self):
    dummy_type = types_mod.RuntimeType()
    dummy_sort = z3.DeclareSort('CustomSort')
    domain.register_sort(self.generator, dummy_type, dummy_sort)
    self.assertIn(dummy_type, self.generator.clover_to_z3_sort)
    self.assertTrue(hasattr(dummy_sort, 'unwrap_fn'))

  def test_domain_constraints_string_enum(self):
    expr = z3.String('act_fn')
    t = types_mod.StringType(('NONE', 'RELU'))
    constraints = domain.domain_constraints(self.generator, expr, t)
    self.assertLen(constraints, 1)

    s_invalid = z3.Solver()
    s_invalid.add(constraints)
    s_invalid.add(expr == z3.StringVal('INVALID'))
    self.assertEqual(self._check(s_invalid), z3.unsat)

    s_valid = z3.Solver()
    s_valid.add(constraints)
    s_valid.add(expr == z3.StringVal('NONE'))
    self.assertEqual(self._check(s_valid), z3.sat)

  def test_domain_constraints_optional_string_enum(self):
    opt_t = types_mod.OptionalType(types_mod.StringType(('NONE', 'RELU')))
    opt_sort = domain.get_or_create_sort_for_type(self.generator, opt_t)
    expr = z3.Const('opt_act', opt_sort)
    constraints = domain.domain_constraints(self.generator, expr, opt_t)
    self.assertNotEmpty(constraints)

    s_invalid = z3.Solver()
    s_invalid.add(constraints)
    s_invalid.add(opt_sort.is_some(expr))
    s_invalid.add(opt_sort.val(expr) == z3.StringVal('INVALID'))
    self.assertEqual(self._check(s_invalid), z3.unsat)

    s_none = z3.Solver()
    s_none.add(constraints)
    s_none.add(opt_sort.is_none(expr))
    self.assertEqual(self._check(s_none), z3.sat)

  def test_value_differs_from_model_attribute_and_recursive_struct(self):
    """`AttributeType` emits no clauses and recursive structs terminate."""
    attr_expr = z3.Const('attr_val', self.generator.opaque_runtime_sort)
    rec_struct = types_mod.StructType(
        'Node',
        {
            'head': types_mod.IntegerType(32, signed=True),
            'next': types_mod.TypeRef('Node'),
        },
    )
    self.generator.name_to_clover_type['Node'] = rec_struct
    node_sort = z3.DeclareSort('NodeSort')
    head_fn = z3.Function('member_head', node_sort, z3.IntSort())
    next_fn = z3.Function('member_next', node_sort, node_sort)
    domain.register_sort(
        self.generator,
        rec_struct,
        node_sort,
        {'head': head_fn, 'next': next_fn},
    )
    node_expr = z3.Const('node', node_sort)
    solver = z3.Solver()
    solver.add(z3.Or(head_fn(node_expr) == 5, head_fn(node_expr) == 6))
    self.assertEqual(self._check(solver), z3.sat)
    model = solver.model()
    first_head = model.eval(head_fn(node_expr)).as_long()

    self.assertEmpty(
        domain.value_differs_from_model(
            self.generator, attr_expr, types_mod.AttributeType(), model
        )
    )
    diff = domain.value_differs_from_model(
        self.generator, node_expr, rec_struct, model
    )
    self.assertNotEmpty(diff)
    solver.add(z3.Or(*diff))
    self.assertEqual(self._check(solver), z3.sat)
    second_model = solver.model()
    self.assertNotEqual(
        second_model.eval(head_fn(node_expr)).as_long(), first_head
    )
    diff2 = domain.value_differs_from_model(
        self.generator, node_expr, rec_struct, second_model
    )
    solver.add(z3.Or(*diff2))
    self.assertEqual(self._check(solver), z3.unsat)

  def test_value_differs_from_model_optional_list_and_runtime_value(self):
    """Blocking clauses distinguish optionals, lists, and runtime values."""
    opt_t = types_mod.OptionalType(types_mod.IntegerType(32, signed=True))
    opt_sort = domain.get_or_create_sort_for_type(self.generator, opt_t)
    opt_expr = z3.Const('opt_x', opt_sort)

    list_t = types_mod.ListType(types_mod.IntegerType(32, signed=True))
    list_sort = domain.get_or_create_sort_for_type(self.generator, list_t)
    list_expr = z3.Const('list_x', list_sort)

    tensor_t = types_mod.StructType(
        'tensor', {'rank': types_mod.IntegerType(32, signed=True)}
    )
    self.generator.name_to_clover_type['tensor'] = tensor_t
    dt = z3.Datatype('TensorVal')
    dt.declare('mk_tensor', ('member_rank', z3.IntSort()))
    tensor_sort = dt.create()
    domain.register_sort(
        self.generator,
        tensor_t,
        tensor_sort,
        {'rank': tensor_sort.member_rank},
    )
    rt_expr = z3.Const('rt_x', self.generator.opaque_runtime_sort)

    solver = z3.Solver()
    solver.add(
        opt_sort.is_some(opt_expr),
        opt_sort.val(opt_expr) == 7,
        list_expr == z3.Unit(z3.IntVal(3)),
        tensor_sort.is_fn(rt_expr),
        tensor_sort.unwrap_fn(rt_expr).members.rank == 2,
    )
    self.assertEqual(self._check(solver), z3.sat)
    model = solver.model()

    opt_diff = domain.value_differs_from_model(
        self.generator, opt_expr, opt_t, model
    )
    list_diff = domain.value_differs_from_model(
        self.generator, list_expr, list_t, model
    )
    rt_diff = domain.value_differs_from_model(
        self.generator, rt_expr, types_mod.RuntimeType(), model
    )
    self.assertLen(opt_diff, 2)
    self.assertLen(list_diff, 2)
    self.assertLen(rt_diff, 2)

  def _wrap_shaped_module(
      self, body: str, extra_builtins: tuple[str, ...] = ()
  ) -> str:
    """Wraps `body` in a module declaring `shaped`, `tensor`, and builtins."""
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

  def test_analyze_struct_hierarchy_active_vs_helper_only(self):
    """Distinguishes active runtime `shaped` targets from helper-only upcasts."""
    helper_only_ir = self._wrap_shaped_module("""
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
    helper_mod = ir.Module.parse(helper_only_ir, context=self.ctx)
    analysis = domain.analyze_struct_hierarchy(helper_mod, 'test.TensorOnlyOp')
    self.assertEqual(analysis.children_by_parent, {'shaped': ('tensor',)})
    self.assertEmpty(analysis.runtime_supertype_targets)
    # `target_op_name=None` must also ignore private helper params.
    analysis_all = domain.analyze_struct_hierarchy(helper_mod, None)
    self.assertEmpty(analysis_all.runtime_supertype_targets)

    active_ir = self._wrap_shaped_module("""
      "clover.declare_struct"() {sym_name = "test.ShapedOp", members = [
        {name = "x", type = !clover.runtime_type}
      ]} : () -> ()
      func.func @verify_shaped(
          %op: !clover.typeref<test.ShapedOp>
      ) attributes {clover_base_op = "test.ShapedOp"} {
        %x = "clover.get_instance_member"(%op) {member_name = "x"}
            : (!clover.typeref<test.ShapedOp>) -> !clover.runtime_type
        %tm = "clover.get_global_symbol"() {name = @shaped}
            : () -> !clover.clover_type<TYPE_META>
        %ok = "clover.call"(%x, %tm) {callee = @isinstance}
            : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "shaped"} : () -> !clover.string
        "clover.assert_"(%ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """)
    active_mod = ir.Module.parse(active_ir, context=self.ctx)
    active_analysis = domain.analyze_struct_hierarchy(
        active_mod, 'test.ShapedOp'
    )
    self.assertEqual(
        active_analysis.runtime_supertype_targets, frozenset({'shaped'})
    )
    # `target_op_name=None` must still scan `func.func` bodies for targets.
    active_analysis_all = domain.analyze_struct_hierarchy(active_mod, None)
    self.assertEqual(
        active_analysis_all.runtime_supertype_targets, frozenset({'shaped'})
    )

    # `enable_runtime_supertypes=False` suppresses the direct non-tensor
    # `shaped` runtime variant while `isinstance(..., shaped)` still matches
    # `tensor` values.
    tensor_only_gen = z3_emitter_lib.Z3InputGenerator(
        active_mod,
        'test.ShapedOp',
        bounds={'len(x.shape)': 2},
        enable_runtime_supertypes=False,
    )
    self.assertEmpty(tensor_only_gen.runtime_supertype_targets)
    variants = domain.runtime_value_variants(tensor_only_gen)
    self.assertEqual([v.struct_type.mnemonic() for v in variants], ['tensor'])
    self.assertEqual(self._check(tensor_only_gen.solver), z3.sat)

    with self.assertRaisesRegex(ValueError, 'enable_runtime_supertypes'):
      z3_emitter_lib.Z3InputGenerator(
          active_mod,
          'test.ShapedOp',
          enable_runtime_supertypes=cast(Any, 'no'),
      )

  def test_shaped_supertype_hierarchy_cast_isinstance_and_deconstruct(self):
    """Tests `shaped`/`tensor` Z3 inheritance, casts, `.type`, and deconstruction."""
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {sym_name = "test.HierarchyOp", members = [
        {name = "rt", type = !clover.runtime_type},
        {name = "s", type = !clover.typeref<shaped>},
        {name = "t", type = !clover.typeref<tensor>}
      ]} : () -> ()
      func.func @verify_hierarchy(
          %op: !clover.typeref<test.HierarchyOp>
      ) attributes {clover_base_op = "test.HierarchyOp"} {
        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.HierarchyOp>) -> !clover.runtime_type
        %shaped_tm = "clover.get_global_symbol"() {name = @shaped}
            : () -> !clover.clover_type<TYPE_META>
        %tensor_tm = "clover.get_global_symbol"() {name = @tensor}
            : () -> !clover.clover_type<TYPE_META>
        %rt_is_shaped = "clover.call"(%rt, %shaped_tm) {callee = @isinstance}
            : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        "clover.assert_"(%rt_is_shaped, %msg) : (i1, !clover.string) -> ()

        // Narrowed local RuntimeType member access works directly.
        %rt_elem = "clover.get_instance_member"(%rt) {member_name = "element_type"}
            : (!clover.runtime_type) -> !clover.clover_type<TYPE_META>
        %f32_tm = "clover.get_global_symbol"() {name = @f32}
            : () -> !clover.clover_type<TYPE_META>
        %elem_ok = "clover.compare"(%rt_elem, %f32_tm) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%elem_ok, %msg) : (i1, !clover.string) -> ()

        // Upcast `tensor -> shaped` preserves `.type` and satisfies `isinstance(..., tensor)`.
        %t = "clover.get_instance_member"(%op) {member_name = "t"}
            : (!clover.typeref<test.HierarchyOp>) -> !clover.typeref<tensor>
        %t_as_s = "clover.cast"(%t)
            : (!clover.typeref<tensor>) -> !clover.typeref<shaped>
        %t_type = "clover.get_instance_member"(%t) {member_name = "type"}
            : (!clover.typeref<tensor>) -> !clover.clover_type<TYPE_META>
        %s_type = "clover.get_instance_member"(%t_as_s) {member_name = "type"}
            : (!clover.typeref<shaped>) -> !clover.clover_type<TYPE_META>
        %type_eq = "clover.compare"(%t_type, %s_type) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%type_eq, %msg) : (i1, !clover.string) -> ()
        %up_is_tensor = "clover.call"(%t_as_s, %tensor_tm) {callee = @isinstance}
            : (!clover.typeref<shaped>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%up_is_tensor, %msg) : (i1, !clover.string) -> ()

        // Round-trip downcast `shaped -> tensor` preserves shape.
        %t_back = "clover.cast"(%t_as_s)
            : (!clover.typeref<shaped>) -> !clover.typeref<tensor>
        %t_sh = "clover.get_instance_member"(%t) {member_name = "shape"}
            : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<i64>>
        %tb_sh = "clover.get_instance_member"(%t_back) {member_name = "shape"}
            : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<i64>>
        %sh_eq = "clover.compare"(%t_sh, %tb_sh) {pred = 0 : i32}
            : (!clover.optional<!clover.list<i64>>, !clover.optional<!clover.list<i64>>) -> i1
        "clover.assert_"(%sh_eq, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('f32',),
    )
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod,
        'test.HierarchyOp',
        bounds={'len(rt.shape)': 2, 'len(s.shape)': 2, 'len(t.shape)': 2},
    )
    shaped_type = gen.name_to_clover_type['shaped']
    tensor_type = gen.name_to_clover_type['tensor']
    shaped_sort = gen.clover_to_z3_sort[shaped_type]
    tensor_sort = gen.clover_to_z3_sort[tensor_type]
    rt_expr = gen.inputs[0].expr.members.rt
    s_expr = gen.inputs[0].expr.members.s

    # Shared unwrapping + beta-reduction: `shaped` and `tensor` views of `rt`
    # produce the exact same Z3 AST node for `.shape`.
    self.assertEqual(
        shaped_sort.unwrap_fn(rt_expr).members.shape.get_id(),
        tensor_sort.unwrap_fn(rt_expr).members.shape.get_id(),
    )

    # Canonical `.type` lookup: both `t.type` and `as_shaped(t).type` route to
    # a single `shaped`-sorted uninterpreted function, so `t.type != s.type` is
    # unconditionally unsat even without the verifier's own equality assertion.
    self.assertLen(gen.tensor_type_fns, 1)
    type_member_exprs = []
    for func_op in mod.body.operations:
      if func_op.operation.name != 'func.func':
        continue
      for block in func_op.regions[0].blocks:
        for op in block.operations:
          if (
              op.operation.name == 'clover.get_instance_member'
              and ir.StringAttr(op.attributes['member_name']).value == 'type'
          ):
            type_member_exprs.append(gen.value_map[op.result])
    self.assertLen(type_member_exprs, 2)
    check_type = z3.Solver()
    check_type.add(type_member_exprs[0] != type_member_exprs[1])
    self.assertEqual(self._check(check_type), z3.unsat)

    # `tensor.is_fn(rt) => shaped.is_fn(rt)` is a tautology.
    check_s = z3.Solver()
    check_s.add(tensor_sort.is_fn(rt_expr), z3.Not(shaped_sort.is_fn(rt_expr)))
    self.assertEqual(self._check(check_s), z3.unsat)

    registered_sorts = list(gen.clover_to_z3_sort.values())

    # Model 1: `rt` is a plain `tensor`, `s` is a non-tensor `shaped`.
    gen.solver.push()
    gen.solver.add(
        tensor_sort.is_fn(rt_expr),
        z3_utils.get_subtag(shaped_sort, s_expr) == shaped_sort.direct_type_id,
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    m1 = gen.solver.model()
    rt_dec = z3_utils.deconstruct_val(
        rt_expr, m1, gen.opaque_runtime_sort, registered_sorts
    )
    s_dec = z3_utils.deconstruct_val(
        s_expr, m1, gen.opaque_runtime_sort, registered_sorts
    )
    self.assertIn('tensor', rt_dec)
    self.assertNotIn(z3_utils.SUBTAG_Z3_FIELD, rt_dec['tensor'])
    self.assertIn('shaped', s_dec)
    self.assertNotIn(z3_utils.SUBTAG_Z3_FIELD, s_dec['shaped'])
    gen.solver.pop()

    # Model 2: `rt` is a non-tensor `shaped`, `s` is a `tensor`.
    gen.solver.push()
    gen.solver.add(
        shaped_sort.direct_is_fn(rt_expr),
        z3_utils.get_subtag(shaped_sort, s_expr) == tensor_sort.type_id,
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    m2 = gen.solver.model()
    rt_dec2 = z3_utils.deconstruct_val(
        rt_expr, m2, gen.opaque_runtime_sort, registered_sorts
    )
    s_dec2 = z3_utils.deconstruct_val(
        s_expr, m2, gen.opaque_runtime_sort, registered_sorts
    )
    self.assertIn('shaped', rt_dec2)
    self.assertIn('tensor', s_dec2)
    gen.solver.pop()

    # `value_differs_from_model` distinguishes `s` by subtag even with identical
    # shape and element_type.
    gen.solver.push()
    gen.solver.add(
        s_expr.members.shape == m1.eval(
            s_expr.members.shape, model_completion=True
        ),
        s_expr.members.element_type == m1.eval(
            s_expr.members.element_type, model_completion=True
        ),
    )
    diff_s = domain.value_differs_from_model(gen, s_expr, shaped_type, m1)
    gen.solver.add(z3.Or(*diff_s))
    self.assertEqual(self._check(gen.solver), z3.sat)
    m3 = gen.solver.model()
    self.assertEqual(
        m3.eval(z3_utils.get_subtag(shaped_sort, s_expr)).as_long(),
        tensor_sort.type_id,
    )
    gen.solver.pop()

    # `format_value` renders `DYNAMIC_DIM` as `?` for `shaped` like `tensor`.
    self.assertEqual(
        z3_utils.format_value({
            'shaped': {
                'shape': [clover_utils.DYNAMIC_DIM, 4],
                'element_type': 'f32',
            }
        }),
        'shaped(shape=[?, 4], element_type="f32")',
    )

  def test_get_instance_member_narrows_optional_and_struct_members(self):
    """Casts narrowed `Optional` unwraps and `shaped -> tensor` struct reads."""
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {sym_name = "test.NarrowMemberOp", members = [
        {name = "s", type = !clover.typeref<shaped>},
        {name = "opt_s", type = !clover.optional<!clover.typeref<shaped>>},
        {name = "opt_rt", type = !clover.optional<!clover.runtime_type>}
      ]} : () -> ()
      func.func private @is_f32_tensor(%t: !clover.typeref<tensor>) -> i1 {
        %e = "clover.get_instance_member"(%t) {member_name = "element_type"}
            : (!clover.typeref<tensor>) -> !clover.clover_type<TYPE_META>
        %f32 = "clover.get_global_symbol"() {name = @f32}
            : () -> !clover.clover_type<TYPE_META>
        %eq = "clover.compare"(%e, %f32) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        func.return %eq : i1
      }
      func.func @verify_narrow_members(
          %op: !clover.typeref<test.NarrowMemberOp>
      ) attributes {clover_base_op = "test.NarrowMemberOp"} {
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        // Struct member `shaped` narrowed directly to `tensor`.
        %s_as_t = "clover.get_instance_member"(%op) {member_name = "s"}
            : (!clover.typeref<test.NarrowMemberOp>) -> !clover.typeref<tensor>
        %ok1 = "clover.call"(%s_as_t) {callee = @is_f32_tensor}
            : (!clover.typeref<tensor>) -> i1
        "clover.assert_"(%ok1, %msg) : (i1, !clover.string) -> ()

        // `Optional[shaped]` unwrapped directly to `tensor`.
        %opt_s = "clover.get_instance_member"(%op) {member_name = "opt_s"}
            : (!clover.typeref<test.NarrowMemberOp>) -> !clover.optional<!clover.typeref<shaped>>
        %unwrapped_t = "clover.get_instance_member"(%opt_s) {member_name = "value"}
            : (!clover.optional<!clover.typeref<shaped>>) -> !clover.typeref<tensor>
        %ok2 = "clover.call"(%unwrapped_t) {callee = @is_f32_tensor}
            : (!clover.typeref<tensor>) -> i1
        "clover.assert_"(%ok2, %msg) : (i1, !clover.string) -> ()

        // `Optional[runtime_type]` unwrapped directly to `shaped`.
        %opt_rt = "clover.get_instance_member"(%op) {member_name = "opt_rt"}
            : (!clover.typeref<test.NarrowMemberOp>) -> !clover.optional<!clover.runtime_type>
        %unwrapped_s = "clover.get_instance_member"(%opt_rt) {member_name = "value"}
            : (!clover.optional<!clover.runtime_type>) -> !clover.typeref<shaped>
        %e = "clover.get_instance_member"(%unwrapped_s) {member_name = "element_type"}
            : (!clover.typeref<shaped>) -> !clover.clover_type<TYPE_META>
        %f32 = "clover.get_global_symbol"() {name = @f32}
            : () -> !clover.clover_type<TYPE_META>
        %ok3 = "clover.compare"(%e, %f32) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%ok3, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('f32',),
    )
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod,
        'test.NarrowMemberOp',
        bounds={
            'len(s.shape)': 2,
            'len(opt_s.shape)': 2,
            'len(opt_rt.shape)': 2,
        },
    )
    self.assertEqual(self._check(gen.solver), z3.sat)

  def test_child_struct_declared_before_parent_preserves_hierarchy(self):
    """Out-of-order `declare_struct` still links parent/child sorts cleanly."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        parent = "shaped",
        members = [
          {name = "shape", type = !clover.optional<!clover.list<i64>>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "shaped",
        members = [
          {name = "shape", type = !clover.optional<!clover.list<i64>>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.OutOfOrderOp",
        members = [
          {name = "rt", type = !clover.runtime_type},
          {name = "t", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_out_of_order(
          %op: !clover.typeref<test.OutOfOrderOp>
      ) attributes {clover_base_op = "test.OutOfOrderOp"} {
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        %shaped_tm = "clover.get_global_symbol"() {name = @shaped}
            : () -> !clover.clover_type<TYPE_META>
        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.OutOfOrderOp>) -> !clover.runtime_type
        %rt_is_s = "clover.call"(%rt, %shaped_tm) {callee = @isinstance}
            : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%rt_is_s, %msg) : (i1, !clover.string) -> ()
        %t = "clover.get_instance_member"(%op) {member_name = "t"}
            : (!clover.typeref<test.OutOfOrderOp>) -> !clover.typeref<tensor>
        %t_is_s = "clover.call"(%t, %shaped_tm) {callee = @isinstance}
            : (!clover.typeref<tensor>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%t_is_s, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod,
        'test.OutOfOrderOp',
        bounds={'len(rt.shape)': 2, 'len(t.shape)': 2},
    )
    shaped_type = gen.name_to_clover_type['shaped']
    tensor_type = gen.name_to_clover_type['tensor']
    self.assertIsInstance(tensor_type, types_mod.StructType)
    assert isinstance(tensor_type, types_mod.StructType)
    self.assertEqual(tensor_type.parent, shaped_type)
    shaped_sort = gen.clover_to_z3_sort[shaped_type]
    tensor_sort = gen.clover_to_z3_sort[tensor_type]
    self.assertTrue(getattr(shaped_sort, 'is_supertype', False))
    self.assertIn(tensor_sort, shaped_sort.child_sorts)
    rt_expr = gen.inputs[0].expr.members.rt
    self.assertEqual(
        shaped_sort.unwrap_fn(rt_expr).members.shape.get_id(),
        tensor_sort.unwrap_fn(rt_expr).members.shape.get_id(),
    )
    self.assertEqual(self._check(gen.solver), z3.sat)

    cyclic_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "a",
        parent = "b",
        members = [{name = "x", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "b",
        parent = "a",
        members = [{name = "x", type = si64}]
      } : () -> ()
    }
    """
    with self.assertRaisesRegex(
        (ValueError, RuntimeError), 'Cyclic struct inheritance'
    ):
      z3_emitter_lib.Z3InputGenerator(
          ir.Module.parse(cyclic_ir, context=self.ctx), None
      )


if __name__ == '__main__':
  absltest.main()
