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
from clover.z3_emitter import types as z3_types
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

  def test_value_type_sort_domain_constraints_and_dot_type(self):
    """Models `!clover.value<T>` with `ValueSort` and handles `.type`."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.ValueOp",
        members = [
          {name = "cond", type = !clover.value<i1>},
          {name = "msg", type = !clover.value<!clover.string>},
          {name = "any_val", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify_value_op(
          %op: !clover.typeref<test.ValueOp>
      ) attributes {clover_base_op = "test.ValueOp"} {
        %cond = "clover.get_instance_member"(%op) {member_name = "cond"}
            : (!clover.typeref<test.ValueOp>) -> !clover.value<i1>
        %cond_t = "clover.get_instance_member"(%cond) {member_name = "type"}
            : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
        %bool_tm = "clover.get_global_symbol"() {name = @bool}
            : () -> !clover.clover_type<TYPE_META>
        %is_bool = "clover.call"(%cond_t, %bool_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %ok_msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        "clover.assert_"(%is_bool, %ok_msg) : (i1, !clover.string) -> ()
        %msg = "clover.get_instance_member"(%op) {member_name = "msg"}
            : (!clover.typeref<test.ValueOp>) -> !clover.value<!clover.string>
        %msg_t = "clover.get_instance_member"(%msg) {member_name = "type"}
            : (!clover.value<!clover.string>) -> !clover.clover_type<TYPE_META>
        %str_tm = "clover.get_global_symbol"() {name = @str}
            : () -> !clover.clover_type<TYPE_META>
        %is_str = "clover.call"(%msg_t, %str_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%is_str, %ok_msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(mod, 'test.ValueOp')
    op_expr = gen.inputs[0].expr
    tm = gen.type_meta_sort
    val_sort = domain.get_or_create_sort_for_type(
        gen, types_mod.ValueType(types_mod.BoolType())
    )
    self.assertNotEqual(val_sort, tm)
    self.assertEqual(str(val_sort), '__clover_value')
    self.assertEqual(op_expr.members.cond.sort(), val_sort)
    self.assertEqual(op_expr.members.msg.sort(), val_sort)
    self.assertEqual(op_expr.members.any_val.sort(), val_sort)
    self.assertEqual(self._check(gen.solver), z3.sat)

    # `cond` is pinned to Bool and `msg` is pinned to String; `any_val` is open.
    gen.solver.push()
    gen.solver.add(val_sort.type(op_expr.members.cond) != tm.Bool)
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()

    gen.solver.push()
    gen.solver.add(val_sort.type(op_expr.members.any_val) == tm.String)
    self.assertEqual(self._check(gen.solver), z3.sat)
    gen.solver.pop()

    # `value_differs_from_model` distinguishes different ValueSort values.
    self.assertEqual(self._check(gen.solver), z3.sat)
    model = gen.solver.model()
    diff_expr = domain.value_differs_from_model(
        gen,
        op_expr.members.any_val,
        types_mod.ValueType(types_mod.RuntimeType()),
        model,
    )
    gen.solver.push()
    gen.solver.add(diff_expr)
    self.assertEqual(self._check(gen.solver), z3.sat)
    self.assertFalse(
        z3.eq(
            model.eval(val_sort.type(op_expr.members.any_val), True),
            gen.solver.model().eval(
                val_sort.type(op_expr.members.any_val), True
            ),
        )
    )
    gen.solver.pop()

  def test_value_type_domain_constraints_concrete_types(self):
    """Constrains `ValueSort.type` for concrete scalar, complex, quant, refs."""
    ir_text = """
    module {
      "clover.declare_enum"() {sym_name = "MyEnum", values = ["A", "B"]} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.NumericValOp",
        members = [
          {name = "si32_v", type = !clover.value<si32>},
          {name = "cplx_v", type = !clover.value<complex<f32>>},
          {name = "quant_v", type = !clover.value<!clover.imported_mlir_type>},
          {name = "enum_v", type = !clover.value<!clover.typeref<MyEnum>>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.NumericValOp>)
          attributes {clover_base_op = "test.NumericValOp"} {
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(mod, 'test.NumericValOp')
    op_expr = gen.inputs[0].expr
    tm = gen.type_meta_sort
    val_sort = domain.get_or_create_sort_for_type(
        gen, types_mod.ValueType(types_mod.BoolType())
    )
    self.assertEqual(self._check(gen.solver), z3.sat)

    # Fixed si32, complex<f32>, quantized, and TypeRef(MyEnum).
    model = gen.solver.model()
    si32_tm = model.eval(val_sort.type(op_expr.members.si32_v), True)
    self.assertTrue(z3.is_true(model.eval(tm.is_Integer(si32_tm), True)))
    self.assertEqual(model.eval(tm.width(si32_tm), True).as_long(), 32)
    cplx_tm = model.eval(val_sort.type(op_expr.members.cplx_v), True)
    self.assertTrue(z3.is_true(model.eval(tm.is_Complex(cplx_tm), True)))
    self.assertTrue(
        z3.is_true(
            model.eval(tm.is_Float(tm.complex_element_type(cplx_tm)), True)
        )
    )
    quant_tm = model.eval(val_sort.type(op_expr.members.quant_v), True)
    self.assertTrue(z3.is_true(model.eval(tm.is_Quantized(quant_tm), True)))
    enum_tm = model.eval(val_sort.type(op_expr.members.enum_v), True)
    self.assertTrue(z3.is_true(model.eval(tm.is_Nominal(enum_tm), True)))

  def test_value_type_domain_constraints_wildcards_and_quantized(self):
    """Constrains wildcard int/float/complex and caps quant storage width."""
    gen = self.generator
    tm = gen.type_meta_sort
    val_sort = domain.get_or_create_sort_for_type(
        gen, types_mod.ValueType(types_mod.BoolType())
    )
    for c_type, expected_pred, forbidden_pred in (
        (
            types_mod.ValueType(types_mod.IntegerType(width=None, signed=None)),
            tm.is_Integer,
            tm.is_Float,
        ),
        (
            types_mod.ValueType(types_mod.IntegerType(width=None, signed=True)),
            lambda e: z3.And(
                tm.is_Integer(e),
                tm.signed(e) == z3_types.signedness_map['Signed'],
            ),
            lambda e: tm.signed(e) == z3_types.signedness_map['Unsigned'],
        ),
        (
            types_mod.ValueType(
                types_mod.IntegerType(width=None, signed=False)
            ),
            lambda e: z3.And(
                tm.is_Integer(e),
                tm.signed(e) == z3_types.signedness_map['Unsigned'],
            ),
            lambda e: tm.signed(e) == z3_types.signedness_map['Signed'],
        ),
        (
            types_mod.ValueType(types_mod.FloatType(fmt=None)),
            tm.is_Float,
            tm.is_Integer,
        ),
    ):
      sym = z3.Const('wild_val', val_sort)
      s = z3.Solver()
      s.add(*domain.domain_constraints(gen, sym, c_type))
      s.push()
      s.add(z3.Not(expected_pred(val_sort.type(sym))))
      self.assertEqual(self._check(s), z3.unsat)
      s.pop()
      s.push()
      s.add(forbidden_pred(val_sort.type(sym)))
      self.assertEqual(self._check(s), z3.unsat)
      s.pop()

    # Top-level i* excludes canonical Integer(1, Signless).
    sym_i = z3.Const('wild_i_any', val_sort)
    s_i = z3.Solver()
    s_i.add(*domain.domain_constraints(
        gen, sym_i, types_mod.ValueType(types_mod.IntegerType(None, None))
    ))
    s_i.add(
        val_sort.type(sym_i)
        == tm.Integer(1, z3_types.signedness_map['Signless'])
    )
    self.assertEqual(self._check(s_i), z3.unsat)

    # Wildcard ComplexType() excludes Any and String.
    sym_c = z3.Const('wild_cplx', val_sort)
    s_c = z3.Solver()
    s_c.add(*domain.domain_constraints(
        gen, sym_c, types_mod.ValueType(types_mod.ComplexType(None))
    ))
    for bad_elem in (tm.Any, tm.String):
      s_c.push()
      s_c.add(tm.complex_element_type(val_sort.type(sym_c)) == bad_elem)
      self.assertEqual(self._check(s_c), z3.unsat)
      s_c.pop()

    # Partial QuantizedType constrains the missing side.
    sym_q = z3.Const('partial_q', val_sort)
    s_q = z3.Solver()
    s_q.add(*domain.domain_constraints(
        gen,
        sym_q,
        types_mod.ValueType(
            types_mod.QuantizedType(
                storage_type=types_mod.IntegerType(8, signed=True),
                expressed_type=None,
            )
        ),
    ))
    s_q.push()
    s_q.add(tm.expressed_type(val_sort.type(sym_q)) == tm.Any)
    self.assertEqual(self._check(s_q), z3.unsat)
    s_q.pop()

    # Wildcard-width QuantizedType.storage_type must enforce <= 32 bits.
    for is_signed in (True, False, None):
      sym_qw = z3.Const(f'wild_q_{is_signed}', val_sort)
      s_qw = z3.Solver()
      s_qw.add(*domain.domain_constraints(
          gen,
          sym_qw,
          types_mod.ValueType(
              types_mod.QuantizedType(
                  storage_type=types_mod.IntegerType(None, signed=is_signed),
                  expressed_type=types_mod.FloatType(),
              )
          ),
      ))
      self.assertEqual(self._check(s_qw), z3.sat)
      s_qw.push()
      s_qw.add(tm.width(tm.storage_type(val_sort.type(sym_qw))) == 64)
      self.assertEqual(self._check(s_qw), z3.unsat)
      s_qw.pop()

  def test_value_type_containers_and_undeclared_typeref(self):
    """Covers optional/list ValueType .type access and undeclared TypeRefs."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "si32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.ContainerValOp",
        members = [
          {name = "opt_v", type = !clover.optional<!clover.value<i1>>},
          {name = "list_v", type = !clover.list<!clover.value<si32>>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.ContainerValOp>)
          attributes {clover_base_op = "test.ContainerValOp"} {
        %opt_v = "clover.get_instance_member"(%op) {member_name = "opt_v"}
            : (!clover.typeref<test.ContainerValOp>) -> !clover.optional<!clover.value<i1>>
        %none = "clover.literal"() {value} : () -> !clover.optional<!clover.value<i1>>
        %is_some = "clover.compare"(%opt_v, %none) {pred = 1 : i32}
            : (!clover.optional<!clover.value<i1>>, !clover.optional<!clover.value<i1>>) -> i1
        %ok = "clover.literal"() {value = "ok"} : () -> !clover.string
        "clover.assert_"(%is_some, %ok) : (i1, !clover.string) -> ()
        %opt_val = "clover.get_instance_member"(%opt_v) {member_name = "value"}
            : (!clover.optional<!clover.value<i1>>) -> !clover.value<i1>
        %opt_t = "clover.get_instance_member"(%opt_val) {member_name = "type"}
            : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
        %bool_tm = "clover.get_global_symbol"() {name = @bool}
            : () -> !clover.clover_type<TYPE_META>
        %is_bool = "clover.call"(%opt_t, %bool_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%is_bool, %ok) : (i1, !clover.string) -> ()
        %list_v = "clover.get_instance_member"(%op) {member_name = "list_v"}
            : (!clover.typeref<test.ContainerValOp>) -> !clover.list<!clover.value<si32>>
        %idx0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %elem0 = "clover.get_element"(%list_v, %idx0)
            : (!clover.list<!clover.value<si32>>, i64) -> !clover.value<si32>
        %elem0_t = "clover.get_instance_member"(%elem0) {member_name = "type"}
            : (!clover.value<si32>) -> !clover.clover_type<TYPE_META>
        %si32_tm = "clover.get_global_symbol"() {name = @si32}
            : () -> !clover.clover_type<TYPE_META>
        %is_si32 = "clover.call"(%elem0_t, %si32_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%is_si32, %ok) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        mod, 'test.ContainerValOp', bounds={'len(list_v)': 1}
    )
    gen.solver.add(z3.Length(gen.inputs[0].expr.members.list_v) == 1)
    self.assertEqual(self._check(gen.solver), z3.sat)

    val_sort = domain.get_or_create_sort_for_type(
        gen, types_mod.ValueType(types_mod.BoolType())
    )
    with self.assertRaisesRegex(ValueError, 'not found'):
      domain.domain_constraints(
          gen,
          z3.Const('undecl_v', val_sort),
          types_mod.ValueType(types_mod.TypeRef('Undeclared')),
      )

  def test_value_sort_does_not_collide_with_user_enum_named_value(self):
    tm = self.generator.type_meta_sort
    user_enum, _ = z3.EnumSort('Value', ('A', 'B'), ctx=tm.ctx)
    val_sort = z3_types.get_value_sort()
    self.assertEqual(str(val_sort), '__clover_value')
    self.assertNotEqual(val_sort, user_enum)

  def test_value_type_wraps_shaped_tensor_and_runtime_sorts(self):
    """Wraps `tensor`, `shaped`, and `runtime_type` in `Value_*` datatypes."""
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {
        sym_name = "test.WrappedValOp",
        members = [
          {name = "t", type = !clover.value<!clover.typeref<tensor>>},
          {name = "s", type = !clover.value<!clover.typeref<shaped>>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify_wrapped(
          %op: !clover.typeref<test.WrappedValOp>
      ) attributes {clover_base_op = "test.WrappedValOp"} {
        %t = "clover.get_instance_member"(%op) {member_name = "t"}
            : (!clover.typeref<test.WrappedValOp>) -> !clover.value<!clover.typeref<tensor>>
        %t_as_s = "clover.cast"(%t)
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.value<!clover.typeref<shaped>>
        %t_ty = "clover.get_instance_member"(%t) {member_name = "type"}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %s_ty = "clover.get_instance_member"(%t_as_s) {member_name = "type"}
            : (!clover.value<!clover.typeref<shaped>>) -> !clover.clover_type<TYPE_META>
        %eq = "clover.compare"(%t_ty, %s_ty) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        "clover.assert_"(%eq, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('f32',),
    )
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(mod, 'test.WrappedValOp')
    op_expr = gen.inputs[0].expr
    self.assertEqual(str(op_expr.members.t.sort()), '__clover_value_tensor')
    self.assertEqual(str(op_expr.members.s.sort()), '__clover_value_shaped')
    self.assertEqual(
        str(op_expr.members.rt.sort()), '__clover_value_runtime_type'
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    dec = z3_utils.deconstruct_val(
        op_expr.members.t,
        gen.solver.model(),
        gen.opaque_runtime_sort,
        list(gen.clover_to_z3_sort.values()),
    )
    self.assertIn('tensor', dec)

  def test_value_type_declaration_order_independent_of_value_structs(self):
    """Op structs declared before `tensor`/`shaped` or custom value structs."""
    # Case 1: op struct precedes `shaped` and `tensor`.
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.EarlyOp",
        members = [
          {name = "t", type = !clover.value<!clover.typeref<tensor>>},
          {name = "s", type = !clover.value<!clover.typeref<shaped>>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "shaped",
        members = [
          {name = "shape", type = !clover.optional<!clover.list<si64>>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        parent = "shaped",
        members = []
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.EarlyOp>)
          attributes {clover_base_op = "test.EarlyOp"} {
        func.return
      }
    }
    """
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.EarlyOp'
    )
    op_expr = gen.inputs[0].expr
    self.assertEqual(str(op_expr.members.t.sort()), '__clover_value_tensor')
    self.assertEqual(str(op_expr.members.s.sort()), '__clover_value_shaped')
    self.assertEqual(
        str(op_expr.members.rt.sort()), '__clover_value_runtime_type'
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    self.assertNotEmpty(
        domain.value_differs_from_model(
            gen,
            op_expr.members.t,
            types_mod.ValueType(types_mod.TypeRef('tensor')),
            gen.solver.model(),
        )
    )

    # Case 2: op struct with `!clover.value<!clover.runtime_type>` precedes a
    # non-shaped custom value struct (no `shaped`/`tensor` in module).
    custom_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.EarlyCustomOp",
        members = [
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "custom_val",
        members = [
          {name = "k", type = si64}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.EarlyCustomOp>)
          attributes {clover_base_op = "test.EarlyCustomOp"} {
        func.return
      }
    }
    """
    custom_gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(custom_ir, context=self.ctx), 'test.EarlyCustomOp'
    )
    self.assertEqual(
        str(custom_gen.inputs[0].expr.members.rt.sort()),
        '__clover_value_runtime_type',
    )
    self.assertEqual(self._check(custom_gen.solver), z3.sat)

  def test_coerce_wrapped_value_to_scalar_and_any_value_sort(self):
    """Bridges `Value<runtime_type|tensor>` to scalar `Value<i1|Any>`."""
    ir_text = self._wrap_shaped_module(
        """
      func.func private @check_any(%v: !clover.value<!clover.clover_type<ANY>>)
          -> !clover.clover_type<TYPE_META> {
        %ty = "clover.get_instance_member"(%v) {member_name = "type"}
            : (!clover.value<!clover.clover_type<ANY>>) -> !clover.clover_type<TYPE_META>
        return %ty : !clover.clover_type<TYPE_META>
      }
      "clover.declare_struct"() {
        sym_name = "test.CoerceValOp",
        members = [
          {name = "t", type = !clover.value<!clover.typeref<tensor>>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify_coerce(%op: !clover.typeref<test.CoerceValOp>)
          attributes {clover_base_op = "test.CoerceValOp"} {
        %t = "clover.get_instance_member"(%op) {member_name = "t"}
            : (!clover.typeref<test.CoerceValOp>) -> !clover.value<!clover.typeref<tensor>>
        %t_ty = "clover.get_instance_member"(%t) {member_name = "type"}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %any_ty = "clover.call"(%t) {callee = @check_any}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %eq_any = "clover.compare"(%t_ty, %any_ty) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "types match"} : () -> !clover.string
        "clover.assert_"(%eq_any, %msg) : (i1, !clover.string) -> ()

        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.CoerceValOp>) -> !clover.value<!clover.runtime_type>
        %rt_as_i1 = "clover.cast"(%rt)
            : (!clover.value<!clover.runtime_type>) -> !clover.value<i1>
        %rt_narrowed = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.CoerceValOp>) -> !clover.value<i1>
        %ty1 = "clover.get_instance_member"(%rt_as_i1) {member_name = "type"}
            : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
        %ty2 = "clover.get_instance_member"(%rt_narrowed) {member_name = "type"}
            : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
        %eq_rt = "clover.compare"(%ty1, %ty2) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%eq_rt, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('bool', 'f32'),
    )
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.CoerceValOp'
    )
    self.assertEqual(self._check(gen.solver), z3.sat)

  def test_optional_value_runtime_type_uses_distinct_z3_sort_names(self):
    """Avoids Z3 sort collision between scalar and wrapped optionals."""
    scalar_ir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.ScalarOptRtOp",
        members = [
          {name = "x", type = !clover.optional<!clover.value<!clover.runtime_type>>}
        ]
      } : () -> ()
      func.func @verify_scalar(%op: !clover.typeref<test.ScalarOptRtOp>)
          attributes {clover_base_op = "test.ScalarOptRtOp"} {
        func.return
      }
    }
    """
    shaped_ir = self._wrap_shaped_module("""
      "clover.declare_struct"() {
        sym_name = "test.ShapedOptRtOp",
        members = [
          {name = "x", type = !clover.optional<!clover.value<!clover.runtime_type>>}
        ]
      } : () -> ()
      func.func @verify_shaped(%op: !clover.typeref<test.ShapedOptRtOp>)
          attributes {clover_base_op = "test.ShapedOptRtOp"} {
        %x = "clover.get_instance_member"(%op) {member_name = "x"}
            : (!clover.typeref<test.ShapedOptRtOp>) -> !clover.value<!clover.runtime_type>
        %s = "clover.cast"(%x)
            : (!clover.value<!clover.runtime_type>) -> !clover.value<!clover.typeref<shaped>>
        func.return
      }
    """)
    gen_scalar = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(scalar_ir, context=self.ctx), 'test.ScalarOptRtOp'
    )
    gen_shaped = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(shaped_ir, context=self.ctx), 'test.ShapedOptRtOp'
    )
    opt_rt = types_mod.OptionalType(
        types_mod.ValueType(types_mod.RuntimeType())
    )
    sort_scalar = domain.get_or_create_sort_for_type(gen_scalar, opt_rt)
    sort_shaped = domain.get_or_create_sort_for_type(gen_shaped, opt_rt)
    self.assertEqual(str(sort_scalar), 'optional<__clover_value>')
    self.assertEqual(str(sort_shaped), 'optional<__clover_value_runtime_type>')
    self.assertIn('shaped', gen_shaped.runtime_supertype_targets)
    self.assertEqual(self._check(gen_scalar.solver), z3.sat)
    self.assertEqual(self._check(gen_shaped.solver), z3.sat)

    # Nested containers wrapping ValueType(RuntimeType()) also disambiguate.
    nested_types = (
        types_mod.OptionalType(
            types_mod.ListType(types_mod.ValueType(types_mod.RuntimeType()))
        ),
        types_mod.OptionalType(
            types_mod.OptionalType(
                types_mod.ValueType(types_mod.RuntimeType())
            )
        ),
    )
    for nested_t in nested_types:
      s_scalar = domain.get_or_create_sort_for_type(gen_scalar, nested_t)
      s_shaped = domain.get_or_create_sort_for_type(gen_shaped, nested_t)
      self.assertNotEqual(str(s_scalar), str(s_shaped))
      self.assertNotEqual(s_scalar, s_shaped)

  def test_dotted_and_underscored_shaped_value_sorts_distinct(self):
    ir_text = self._wrap_shaped_module("""
      "clover.declare_struct"() {
        sym_name = "a.b",
        parent = "shaped",
        members = []
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "a_b",
        parent = "shaped",
        members = []
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.DottedVsUnderscoredOp",
        members = [
          {name = "x", type = !clover.value<!clover.typeref<a.b>>},
          {name = "y", type = !clover.value<!clover.typeref<a_b>>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.DottedVsUnderscoredOp>)
          attributes {clover_base_op = "test.DottedVsUnderscoredOp"} {
        func.return
      }
    """)
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx),
        'test.DottedVsUnderscoredOp',
    )
    op_expr = gen.inputs[0].expr
    self.assertEqual(str(op_expr.members.x.sort()), '__clover_value_a$b')
    self.assertEqual(str(op_expr.members.y.sort()), '__clover_value_a_b')

  def test_runtime_type_dot_type_non_shaped_custom_struct_and_shaped_tensor(
      self,
  ):
    # (a) Only a non-shaped value struct alongside Value<runtime_type>.type.
    custom_only_ir = """
    module {
      "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "custom_val",
        members = [{name = "flag", type = i1}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.CustomOnlyRtTypeOp",
        members = [
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.CustomOnlyRtTypeOp>)
          attributes {clover_base_op = "test.CustomOnlyRtTypeOp"} {
        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.CustomOnlyRtTypeOp>) -> !clover.value<!clover.runtime_type>
        %cv = "clover.cast"(%rt)
            : (!clover.value<!clover.runtime_type>) -> !clover.value<!clover.typeref<custom_val>>
        %ty = "clover.get_instance_member"(%rt) {member_name = "type"}
            : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
        func.return
      }
    }
    """
    gen_custom = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(custom_only_ir, context=self.ctx),
        'test.CustomOnlyRtTypeOp',
    )
    self.assertEqual(
        str(gen_custom.inputs[0].expr.members.rt.sort()),
        '__clover_value_runtime_type',
    )
    self.assertEqual(self._check(gen_custom.solver), z3.sat)
    custom_rt_inner = z3_utils.unwrap_value_expr(
        gen_custom.inputs[0].expr.members.rt
    )
    custom_rt_ty = gen_custom._type_meta_for_wrapped_value(
        custom_rt_inner, types_mod.RuntimeType()
    )
    custom_sort = domain.get_or_create_sort_for_type(
        gen_custom, gen_custom.name_to_clover_type['custom_val']
    )
    self.assertEqual(
        gen_custom.solver.check(
            custom_sort.is_fn(custom_rt_inner),
            custom_rt_ty == gen_custom.type_meta_sort.Bool,
        ),
        z3.unsat,
    )
    self.assertEqual(
        gen_custom.solver.check(
            custom_rt_ty == gen_custom.type_meta_sort.Bool
        ),
        z3.sat,
    )

    # (b) Both shaped and tensor active alongside Value<runtime_type>.type,
    # and Value<tensor>.type constrained to Nominal.
    both_ir = self._wrap_shaped_module("""
      "clover.declare_struct"() {
        sym_name = "test.BothShapedTensorTypeOp",
        members = [
          {name = "t", type = !clover.value<!clover.typeref<tensor>>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.BothShapedTensorTypeOp>)
          attributes {clover_base_op = "test.BothShapedTensorTypeOp"} {
        %t = "clover.get_instance_member"(%op) {member_name = "t"}
            : (!clover.typeref<test.BothShapedTensorTypeOp>) -> !clover.value<!clover.typeref<tensor>>
        %t_ty = "clover.get_instance_member"(%t) {member_name = "type"}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.BothShapedTensorTypeOp>) -> !clover.value<!clover.runtime_type>
        %rt_as_s = "clover.cast"(%rt)
            : (!clover.value<!clover.runtime_type>) -> !clover.value<!clover.typeref<shaped>>
        %rt_as_t = "clover.cast"(%rt)
            : (!clover.value<!clover.runtime_type>) -> !clover.value<!clover.typeref<tensor>>
        %rt_ty = "clover.get_instance_member"(%rt) {member_name = "type"}
            : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
        func.return
      }
    """)
    gen_both = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(both_ir, context=self.ctx),
        'test.BothShapedTensorTypeOp',
    )
    self.assertEqual(self._check(gen_both.solver), z3.sat)
    tm = gen_both.type_meta_sort
    t_expr = gen_both.inputs[0].expr.members.t
    tensor_struct = gen_both.name_to_clover_type['tensor']
    self.assertIsInstance(tensor_struct, types_mod.StructType)
    t_ty_expr = gen_both._type_meta_for_wrapped_value(
        z3_utils.unwrap_value_expr(t_expr), tensor_struct
    )
    self.assertEqual(gen_both.solver.check(t_ty_expr == tm.Bool), z3.unsat)

  def test_guarded_nominal_and_helper_with_runtime_value_type(self):
    guarded_ir = self._wrap_shaped_module("""
      "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.GuardedRtOp",
        members = [
          {name = "flag", type = i1},
          {name = "rt", type = !clover.value<!clover.runtime_type>},
          {name = "t", type = !clover.value<!clover.typeref<tensor>>},
          {name = "b", type = !clover.value<i1>}
        ]
      } : () -> ()
      func.func private @get_val_type(%v: !clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META> {
        %ty = "clover.get_instance_member"(%v) {member_name = "type"}
            : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
        func.return %ty : !clover.clover_type<TYPE_META>
      }
      func.func @verify(%op: !clover.typeref<test.GuardedRtOp>)
          attributes {clover_base_op = "test.GuardedRtOp"} {
        %flag = "clover.get_instance_member"(%op) {member_name = "flag"}
            : (!clover.typeref<test.GuardedRtOp>) -> i1
        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.GuardedRtOp>) -> !clover.value<!clover.runtime_type>
        "scf.if"(%flag) ({
          %s = "clover.cast"(%rt)
              : (!clover.value<!clover.runtime_type>) -> !clover.value<!clover.typeref<shaped>>
          %s_ty = "clover.get_instance_member"(%s) {member_name = "type"}
              : (!clover.value<!clover.typeref<shaped>>) -> !clover.clover_type<TYPE_META>
          "scf.yield"() : () -> ()
        }, {
          %rt_ty = "clover.get_instance_member"(%rt) {member_name = "type"}
              : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
          %bool_tm = "clover.get_global_symbol"() {name = @bool}
              : () -> !clover.clover_type<TYPE_META>
          %is_b = "clover.compare"(%rt_ty, %bool_tm) {pred = 0 : i32}
              : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
          %msg = "clover.literal"() {value = "expected bool"}
              : () -> !clover.string
          "clover.assert_"(%is_b, %msg) : (i1, !clover.string) -> ()
          "scf.yield"() : () -> ()
        }) : (i1) -> ()
        %t = "clover.get_instance_member"(%op) {member_name = "t"}
            : (!clover.typeref<test.GuardedRtOp>) -> !clover.value<!clover.typeref<tensor>>
        %t_ty = "clover.call"(%t) {callee = @get_val_type}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %b = "clover.get_instance_member"(%op) {member_name = "b"}
            : (!clover.typeref<test.GuardedRtOp>) -> !clover.value<i1>
        %b_ty = "clover.call"(%b) {callee = @get_val_type}
            : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
        %bool_tm2 = "clover.get_global_symbol"() {name = @bool}
            : () -> !clover.clover_type<TYPE_META>
        %b_is_b = "clover.compare"(%b_ty, %bool_tm2) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %t_not_b = "clover.compare"(%t_ty, %bool_tm2) {pred = 1 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %msg2 = "clover.literal"() {value = "helper b failed"}
            : () -> !clover.string
        "clover.assert_"(%b_is_b, %msg2) : (i1, !clover.string) -> ()
        %msg3 = "clover.literal"() {value = "helper t failed"}
            : () -> !clover.string
        "clover.assert_"(%t_not_b, %msg3) : (i1, !clover.string) -> ()
        func.return
      }
    """)
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(guarded_ir, context=self.ctx),
        'test.GuardedRtOp',
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    flag_expr = gen.inputs[0].expr.members.flag
    rt_inner = z3_utils.unwrap_value_expr(gen.inputs[0].expr.members.rt)
    shaped_sort = domain.get_or_create_sort_for_type(
        gen, gen.name_to_clover_type['shaped']
    )
    tensor_sort = domain.get_or_create_sort_for_type(
        gen, gen.name_to_clover_type['tensor']
    )
    rt_ty = gen._type_meta_for_wrapped_value(rt_inner, types_mod.RuntimeType())
    tm = gen.type_meta_sort
    # Else branch (`flag == False`) requires scalar `rt` (`sort_tag == 0`).
    self.assertEqual(
        gen.solver.check(
            z3.Not(flag_expr),
            z3.Or(shaped_sort.is_fn(rt_inner), tensor_sort.is_fn(rt_inner)),
        ),
        z3.unsat,
    )
    # `is_Nominal` still applies when `rt` is a tensor, even if guarded earlier.
    self.assertEqual(
        gen.solver.check(tensor_sort.is_fn(rt_inner), rt_ty == tm.Bool),
        z3.unsat,
    )
    # Biconditional: scalar `rt` (`sort_tag == 0`) cannot equal a tensor's type.
    tensor_struct = gen.name_to_clover_type['tensor']
    self.assertIsInstance(tensor_struct, types_mod.StructType)
    assert isinstance(tensor_struct, types_mod.StructType)
    t_inner = z3_utils.unwrap_value_expr(gen.inputs[0].expr.members.t)
    t_ty = gen._type_meta_for_wrapped_value(t_inner, tensor_struct)
    self.assertEqual(
        gen.solver.check(gen.sort_tag_fn(rt_inner) == 0, rt_ty == t_ty),
        z3.unsat,
    )

  def test_value_runtime_and_any_helper_casts_and_scf_if_joins(self):
    """Boxes Value<i1>/Value<tensor> for helpers and avoids cast/if crashes."""
    ir_text = self._wrap_shaped_module("""
      "clover.declare_builtin_type"() {sym_name = "bool"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.HelperBoxOp",
        members = [
          {name = "flag", type = i1},
          {name = "b", type = !clover.value<i1>},
          {name = "t", type = !clover.value<!clover.typeref<tensor>>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func private @cast_and_join_rt(
          %flag: i1,
          %v: !clover.value<!clover.runtime_type>,
          %rt: !clover.value<!clover.runtime_type>
      ) -> !clover.value<!clover.runtime_type> {
        %casted = "scf.if"(%flag) ({
          %as_t = "clover.cast"(%v)
              : (!clover.value<!clover.runtime_type>) -> !clover.value<!clover.typeref<tensor>>
          %back = "clover.cast"(%as_t)
              : (!clover.value<!clover.typeref<tensor>>) -> !clover.value<!clover.runtime_type>
          "scf.yield"(%back) : (!clover.value<!clover.runtime_type>) -> ()
        }, {
          "scf.yield"(%rt) : (!clover.value<!clover.runtime_type>) -> ()
        }) : (i1) -> !clover.value<!clover.runtime_type>
        func.return %casted : !clover.value<!clover.runtime_type>
      }
      func.func private @cast_any_to_tensor(
          %v: !clover.value<!clover.clover_type<ANY>>
      ) -> !clover.value<!clover.typeref<tensor>> {
        %as_t = "clover.cast"(%v)
            : (!clover.value<!clover.clover_type<ANY>>) -> !clover.value<!clover.typeref<tensor>>
        func.return %as_t : !clover.value<!clover.typeref<tensor>>
      }
      func.func @verify(%op: !clover.typeref<test.HelperBoxOp>)
          attributes {clover_base_op = "test.HelperBoxOp"} {
        %flag = "clover.get_instance_member"(%op) {member_name = "flag"}
            : (!clover.typeref<test.HelperBoxOp>) -> i1
        %b = "clover.get_instance_member"(%op) {member_name = "b"}
            : (!clover.typeref<test.HelperBoxOp>) -> !clover.value<i1>
        %t = "clover.get_instance_member"(%op) {member_name = "t"}
            : (!clover.typeref<test.HelperBoxOp>) -> !clover.value<!clover.typeref<tensor>>
        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.HelperBoxOp>) -> !clover.value<!clover.runtime_type>
        %r1 = "clover.call"(%flag, %b, %rt) {callee = @cast_and_join_rt}
            : (i1, !clover.value<i1>, !clover.value<!clover.runtime_type>) -> !clover.value<!clover.runtime_type>
        %r2 = "clover.call"(%flag, %t, %rt) {callee = @cast_and_join_rt}
            : (i1, !clover.value<!clover.typeref<tensor>>, !clover.value<!clover.runtime_type>) -> !clover.value<!clover.runtime_type>
        %r3 = "clover.call"(%b) {callee = @cast_any_to_tensor}
            : (!clover.value<i1>) -> !clover.value<!clover.typeref<tensor>>
        func.return
      }
    """)
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.HelperBoxOp'
    )
    self.assertEqual(self._check(gen.solver), z3.sat)

  def test_ambiguous_runtime_type_dot_type_raises_and_enum_no_collision(self):
    """Raises on ambiguous `.type` and keeps `Value_tensor` enum distinct."""
    ambig_ir = self._wrap_shaped_module("""
      "clover.declare_enum"() {sym_name = "Value_tensor", values = ["A", "B"]} : () -> ()
      "clover.declare_struct"() {
        sym_name = "custom_with_type",
        members = [{name = "type", type = i32}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.AmbigOp",
        members = [
          {name = "rt", type = !clover.value<!clover.runtime_type>},
          {name = "t", type = !clover.value<!clover.typeref<tensor>>},
          {name = "e", type = !clover.typeref<Value_tensor>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.AmbigOp>)
          attributes {clover_base_op = "test.AmbigOp"} {
        func.return
      }
    """)
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ambig_ir, context=self.ctx), 'test.AmbigOp'
    )
    self.assertNotEqual(
        gen.inputs[0].expr.members.e.sort(),
        gen.inputs[0].expr.members.t.sort(),
    )
    rt_inner = z3_utils.unwrap_value_expr(gen.inputs[0].expr.members.rt)
    self.assertIsNone(
        gen.wrapped_runtime_type_meta(
            rt_inner, create_if_missing=False, emit_axiom=False
        )
    )
    gen.solver.push()
    gen.solver.add(gen.sort_tag_fn(rt_inner) == 0)
    self.assertIsInstance(gen.next(), str)
    gen.solver.pop()
    with self.assertRaisesRegex(ValueError, 'Ambiguous runtime_type member'):
      gen.wrapped_runtime_type_meta(rt_inner)

  def test_value_type_dot_type_shape_elem_and_isinstance(self):
    """Supports `t.type.shape`, `t.type.element_type`, and `isinstance`."""
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {
        sym_name = "test.TypeMetaShapedOp",
        members = [
          {name = "s", type = !clover.value<!clover.typeref<shaped>>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify_tm_shaped(
          %op: !clover.typeref<test.TypeMetaShapedOp>
      ) attributes {clover_base_op = "test.TypeMetaShapedOp"} {
        %s = "clover.get_instance_member"(%op) {member_name = "s"}
            : (!clover.typeref<test.TypeMetaShapedOp>) -> !clover.value<!clover.typeref<shaped>>
        %s_ty = "clover.get_instance_member"(%s) {member_name = "type"}
            : (!clover.value<!clover.typeref<shaped>>) -> !clover.clover_type<TYPE_META>
        %tensor_tm = "clover.get_global_symbol"() {name = @tensor}
            : () -> !clover.clover_type<TYPE_META>
        %is_t = "clover.call"(%s_ty, %tensor_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        "clover.assert_"(%is_t, %msg) : (i1, !clover.string) -> ()
        %bool_tm = "clover.get_global_symbol"() {name = @bool}
            : () -> !clover.clover_type<TYPE_META>
        %s_is_bool = "clover.call"(%s_ty, %bool_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %not_s_bool = "clover.unaryop"(%s_is_bool) {kind = 0 : i32} : (i1) -> i1
        "clover.assert_"(%not_s_bool, %msg) : (i1, !clover.string) -> ()
        %et = "clover.get_instance_member"(%s_ty) {member_name = "element_type"}
            : (!clover.clover_type<TYPE_META>) -> !clover.clover_type<TYPE_META>
        %f32_tm = "clover.get_global_symbol"() {name = @f32}
            : () -> !clover.clover_type<TYPE_META>
        %et_eq = "clover.compare"(%et, %f32_tm) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%et_eq, %msg) : (i1, !clover.string) -> ()
        %sh = "clover.get_instance_member"(%s_ty) {member_name = "shape"}
            : (!clover.clover_type<TYPE_META>) -> !clover.optional<!clover.list<i64>>
        %none = "clover.literal"() {value = unit} : () -> !clover.optional<!clover.list<i64>>
        %is_ranked = "clover.compare"(%sh, %none) {pred = 1 : i32}
            : (!clover.optional<!clover.list<i64>>, !clover.optional<!clover.list<i64>>) -> i1
        "clover.assert_"(%is_ranked, %msg) : (i1, !clover.string) -> ()
        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.TypeMetaShapedOp>) -> !clover.value<!clover.runtime_type>
        %rt_ty = "clover.get_instance_member"(%rt) {member_name = "type"}
            : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
        %rt_is_bool = "clover.call"(%rt_ty, %bool_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%rt_is_bool, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('bool', 'f32'),
    )
    mod = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(mod, 'test.TypeMetaShapedOp')
    self.assertEqual(self._check(gen.solver), z3.sat)
    dec = z3_utils.deconstruct_val(
        gen.inputs[0].expr.members.s,
        gen.solver.model(),
        gen.opaque_runtime_sort,
        list(gen.clover_to_z3_sort.values()),
    )
    self.assertIn('tensor', dec)
    self.assertEqual(dec['tensor']['element_type'], 'f32')
    self.assertIsNotNone(dec['tensor']['shape'])

    # Verify negative constraints are enforced (unsat when violated).
    shaped_sort = gen.clover_to_z3_sort[gen.name_to_clover_type['shaped']]
    inner_s = z3_utils.unwrap_value_expr(gen.inputs[0].expr.members.s)
    inner_rt = z3_utils.unwrap_value_expr(gen.inputs[0].expr.members.rt)
    f32_tm = gen.type_meta_sort.Float(z3_types.float_format_map['F32'])
    shape_opt_sort = domain.get_or_create_sort(
        gen, '!clover.optional<!clover.list<si64>>'
    )
    gen.solver.push()
    gen.solver.add(
        shaped_sort.subtag_accessor(inner_s) == shaped_sort.direct_type_id
    )
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()

    # RuntimeType `isinstance(rt.type, bool)` enforces `sort_tag == 0`
    # (mutually exclusive with shaped/tensor runtime tags).
    gen.solver.push()
    gen.solver.add(gen.sort_tag_fn(inner_rt) != 0)
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()

    gen.solver.push()
    gen.solver.add(inner_s.members.element_type != f32_tm)
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()

    gen.solver.push()
    gen.solver.add(shape_opt_sort.is_none(inner_s.members.shape))
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()

  def test_merged_type_meta_across_scf_if_and_select(self):
    """Distributes `.element_type`, `.shape`, and `isinstance` over `If`."""
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {
        sym_name = "test.MergedTmOp",
        members = [
          {name = "flag", type = i1},
          {name = "t", type = !clover.value<!clover.typeref<tensor>>},
          {name = "s", type = !clover.value<!clover.typeref<shaped>>},
          {name = "b", type = !clover.value<i1>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify_merged(%op: !clover.typeref<test.MergedTmOp>)
          attributes {clover_base_op = "test.MergedTmOp"} {
        %flag = "clover.get_instance_member"(%op) {member_name = "flag"}
            : (!clover.typeref<test.MergedTmOp>) -> i1
        %t = "clover.get_instance_member"(%op) {member_name = "t"}
            : (!clover.typeref<test.MergedTmOp>) -> !clover.value<!clover.typeref<tensor>>
        %s = "clover.get_instance_member"(%op) {member_name = "s"}
            : (!clover.typeref<test.MergedTmOp>) -> !clover.value<!clover.typeref<shaped>>
        %b = "clover.get_instance_member"(%op) {member_name = "b"}
            : (!clover.typeref<test.MergedTmOp>) -> !clover.value<i1>
        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.MergedTmOp>) -> !clover.value<!clover.runtime_type>
        %t_ty = "clover.get_instance_member"(%t) {member_name = "type"}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %s_ty = "clover.get_instance_member"(%s) {member_name = "type"}
            : (!clover.value<!clover.typeref<shaped>>) -> !clover.clover_type<TYPE_META>
        %b_ty = "clover.get_instance_member"(%b) {member_name = "type"}
            : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
        %rt_ty = "clover.get_instance_member"(%rt) {member_name = "type"}
            : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        %f32_tm = "clover.get_global_symbol"() {name = @f32}
            : () -> !clover.clover_type<TYPE_META>
        %tensor_tm = "clover.get_global_symbol"() {name = @tensor}
            : () -> !clover.clover_type<TYPE_META>
        %bool_tm = "clover.get_global_symbol"() {name = @bool}
            : () -> !clover.clover_type<TYPE_META>

        // 1. `arith.select` merging `tensor` and `shaped` TypeMeta.
        %sel_ts = arith.select %flag, %t_ty, %s_ty : !clover.clover_type<TYPE_META>
        %sel_et = "clover.get_instance_member"(%sel_ts) {member_name = "element_type"}
            : (!clover.clover_type<TYPE_META>) -> !clover.clover_type<TYPE_META>
        %sel_et_ok = "clover.compare"(%sel_et, %f32_tm) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%sel_et_ok, %msg) : (i1, !clover.string) -> ()
        %sel_is_t = "clover.call"(%sel_ts, %tensor_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%sel_is_t, %msg) : (i1, !clover.string) -> ()

        // 2. `scf.if` merging shaped `t.type` and scalar `b.type`.
        %if_tb = scf.if %flag -> (!clover.clover_type<TYPE_META>) {
          scf.yield %t_ty : !clover.clover_type<TYPE_META>
        } else {
          scf.yield %b_ty : !clover.clover_type<TYPE_META>
        }
        %tb_is_bool = "clover.call"(%if_tb, %bool_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %tb_is_t = "clover.call"(%if_tb, %tensor_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %tb_either = "clover.binop"(%tb_is_bool, %tb_is_t) {kind = 12 : i32}
            : (i1, i1) -> i1
        "clover.assert_"(%tb_either, %msg) : (i1, !clover.string) -> ()

        // 3. `scf.if` merging `shaped` and `RuntimeType`.
        %if_srt = scf.if %flag -> (!clover.clover_type<TYPE_META>) {
          scf.yield %s_ty : !clover.clover_type<TYPE_META>
        } else {
          scf.yield %rt_ty : !clover.clover_type<TYPE_META>
        }
        %srt_is_t = "clover.call"(%if_srt, %tensor_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%srt_is_t, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('bool', 'f32'),
    )
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.MergedTmOp'
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    op_expr = gen.inputs[0].expr
    shaped_sort = gen.clover_to_z3_sort[gen.name_to_clover_type['shaped']]
    inner_s = z3_utils.unwrap_value_expr(op_expr.members.s)
    inner_rt = z3_utils.unwrap_value_expr(op_expr.members.rt)
    # When flag == False, `sel_ts` selects `s_ty`, so `s` must be tensor!
    gen.solver.push()
    gen.solver.add(op_expr.members.flag == z3.BoolVal(False))
    gen.solver.add(
        shaped_sort.subtag_accessor(inner_s) == shaped_sort.direct_type_id
    )
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()
    # When flag == False, `if_srt` selects `rt_ty`, so scalar `rt` is unsat!
    gen.solver.push()
    gen.solver.add(op_expr.members.flag == z3.BoolVal(False))
    gen.solver.add(gen.sort_tag_fn(inner_rt) == 0)
    self.assertEqual(self._check(gen.solver), z3.unsat)
    gen.solver.pop()

  def test_eval_shaped_member_if_guard_and_value_sort_type_memo_and_if_coercion(
      self,
  ):
    # 1. `_eval_shaped_member_on_type_meta` rejects untracked symbolic `If`
    # branch while allowing provably non-shaped scalar branch.
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {
        sym_name = "test.IfBranchOp",
        members = [
          {name = "flag", type = !clover.value<i1>},
          {name = "s", type = !clover.value<!clover.typeref<shaped>>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.IfBranchOp>)
          attributes {clover_base_op = "test.IfBranchOp"} {
        func.return
      }
    """,
        extra_builtins=('f32', 'bool'),
    )
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.IfBranchOp'
    )
    op_expr = gen.inputs[0].expr
    s_inner = z3_utils.unwrap_value_expr(op_expr.members.s)
    shaped_struct = gen.name_to_clover_type['shaped']
    self.assertIsInstance(shaped_struct, types_mod.StructType)
    s_ty = gen._type_meta_for_wrapped_value(s_inner, shaped_struct)
    cond = z3.Bool('flag_cond')
    tm = gen.type_meta_sort
    untracked_sym = z3.Const('untracked_tm', tm)
    f32_tm = z3_types.type_meta_str_to_z3(tm, 'f32')

    self.assertIsNone(
        gen._eval_shaped_member_on_type_meta(
            z3.If(cond, s_ty, untracked_sym),
            'element_type',
            types_mod.TypeMetaType(),
            {},
        )
    )
    self.assertIsNotNone(
        gen._eval_shaped_member_on_type_meta(
            z3.If(cond, s_ty, f32_tm),
            'element_type',
            types_mod.TypeMetaType(),
            {},
        )
    )

    # Real `flag` scalar ValueSort (`!clover.value<i1>`) marks its `.type` as
    # provably non-shaped when extracted and when widened to `value<Any>`.
    val_sort = z3_types.get_value_sort()
    flag_val = op_expr.members.flag
    flag_tm = gen._mark_scalar_value_type_meta(
        types_mod.ValueType(types_mod.BoolType()),
        gen._value_sort_type(flag_val),
    )
    self.assertTrue(gen._is_provably_non_shaped_type_meta(flag_tm))
    widened_flag = gen._coerce_value_to_type(
        flag_val,
        types_mod.ValueType(types_mod.BoolType()),
        types_mod.ValueType(types_mod.AnyType()),
    )
    self.assertEqual(widened_flag.sort(), val_sort)
    self.assertTrue(
        gen._is_provably_non_shaped_type_meta(
            gen._value_sort_type(widened_flag)
        )
    )
    self.assertIsNotNone(
        gen._eval_shaped_member_on_type_meta(
            z3.If(cond, s_ty, flag_tm),
            'element_type',
            types_mod.TypeMetaType(),
            {},
        )
    )

    # 2. `_coerce_value_to_type` handles If-merged `ValueSort` (`value<Any>`).
    v1 = val_sort.mk_value(s_ty)
    v2 = val_sort.mk_value(f32_tm)
    merged_val = z3.If(cond, v1, v2)
    coerced = gen._coerce_value_to_type(
        merged_val,
        types_mod.ValueType(types_mod.AnyType()),
        types_mod.ValueType(types_mod.TypeRef('tensor')),
    )
    self.assertEqual(str(coerced.sort()), '__clover_value_tensor')
    with self.assertRaises(ValueError):
      gen._coerce_value_to_type(
          z3.If(cond, v1, val_sort.mk_value(untracked_sym)),
          types_mod.ValueType(types_mod.AnyType()),
          types_mod.ValueType(types_mod.TypeRef('tensor')),
      )

    # 3. `_value_sort_type` memoizes deep shared `If`-DAGs linearly.
    dag = z3.Const('leaf_v', val_sort)
    for _ in range(30):
      dag = z3.If(cond, dag, dag)
    self.assertIsNotNone(gen._value_sort_type(dag))

  def test_type_meta_equality_and_runtime_isinstance_else_bool(self):
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {
        sym_name = "test.EqAndElseBoolOp",
        members = [
          {name = "flag", type = !clover.value<i1>},
          {name = "t1", type = !clover.value<!clover.typeref<tensor>>},
          {name = "t2", type = !clover.value<!clover.typeref<tensor>>},
          {name = "rt", type = !clover.value<!clover.runtime_type>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.EqAndElseBoolOp>)
          attributes {clover_base_op = "test.EqAndElseBoolOp"} {
        %flag = "clover.get_instance_member"(%op) {member_name = "flag"}
            : (!clover.typeref<test.EqAndElseBoolOp>) -> !clover.value<i1>
        %flag_ty = "clover.get_instance_member"(%flag) {member_name = "type"}
            : (!clover.value<i1>) -> !clover.clover_type<TYPE_META>
        %t1 = "clover.get_instance_member"(%op) {member_name = "t1"}
            : (!clover.typeref<test.EqAndElseBoolOp>) -> !clover.value<!clover.typeref<tensor>>
        %t2 = "clover.get_instance_member"(%op) {member_name = "t2"}
            : (!clover.typeref<test.EqAndElseBoolOp>) -> !clover.value<!clover.typeref<tensor>>
        %t1_ty = "clover.get_instance_member"(%t1) {member_name = "type"}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %t2_ty = "clover.get_instance_member"(%t2) {member_name = "type"}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %ty_eq = "clover.compare"(%t1_ty, %t2_ty) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "t1.type == t2.type"} : () -> !clover.string
        "clover.assert_"(%ty_eq, %msg) : (i1, !clover.string) -> ()

        %rt = "clover.get_instance_member"(%op) {member_name = "rt"}
            : (!clover.typeref<test.EqAndElseBoolOp>) -> !clover.value<!clover.runtime_type>
        %rt_ty = "clover.get_instance_member"(%rt) {member_name = "type"}
            : (!clover.value<!clover.runtime_type>) -> !clover.clover_type<TYPE_META>
        %shaped_tm = "clover.get_global_symbol"() {name = @shaped}
            : () -> !clover.clover_type<TYPE_META>
        %bool_tm = "clover.get_global_symbol"() {name = @bool}
            : () -> !clover.clover_type<TYPE_META>
        %rt_is_s = "clover.call"(%rt_ty, %shaped_tm) {callee = @isinstance}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "scf.if"(%rt_is_s) ({
          %s_ty_eq_flag = "clover.compare"(%rt_ty, %flag_ty) {pred = 1 : i32}
              : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
          "clover.assert_"(%s_ty_eq_flag, %msg) : (i1, !clover.string) -> ()
          "scf.yield"() : () -> ()
        }, {
          %rt_is_b = "clover.compare"(%rt_ty, %bool_tm) {pred = 0 : i32}
              : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
          "clover.assert_"(%rt_is_b, %msg) : (i1, !clover.string) -> ()
          "scf.yield"() : () -> ()
        }) : (i1) -> ()
        func.return
      }
    """,
        extra_builtins=('bool',),
    )
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.EqAndElseBoolOp'
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    op_expr = gen.inputs[0].expr
    t1_inner = z3_utils.unwrap_value_expr(op_expr.members.t1)
    t2_inner = z3_utils.unwrap_value_expr(op_expr.members.t2)
    self.assertEqual(
        gen.solver.check(t1_inner.members.shape != t2_inner.members.shape),
        z3.unsat,
    )
    self.assertEqual(
        gen.solver.check(
            t1_inner.members.element_type != t2_inner.members.element_type
        ),
        z3.unsat,
    )
    rt_inner = z3_utils.unwrap_value_expr(op_expr.members.rt)
    tensor_sort = gen.clover_to_z3_sort[gen.name_to_clover_type['tensor']]
    rt_ty = gen._type_meta_for_wrapped_value(rt_inner, types_mod.RuntimeType())
    flag_ty = gen._value_sort_type(op_expr.members.flag)
    self.assertEqual(
        gen.solver.check(tensor_sort.is_fn(rt_inner), rt_ty == flag_ty),
        z3.unsat,
    )

  def test_merged_scalar_if_marked_non_shaped_and_widened_cast(self):
    """Outer `If` on merged scalar `ValueType` stays provably non-shaped."""
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {
        sym_name = "test.MergedScalarOp",
        members = [
          {name = "b1", type = !clover.value<i1>},
          {name = "b2", type = !clover.value<i1>},
          {name = "t", type = !clover.value<!clover.typeref<tensor>>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.MergedScalarOp>)
          attributes {clover_base_op = "test.MergedScalarOp"} {
        func.return
      }
    """,
        extra_builtins=('bool',),
    )
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.MergedScalarOp'
    )
    op_expr = gen.inputs[0].expr
    t_inner = z3_utils.unwrap_value_expr(op_expr.members.t)
    tensor_struct = gen.name_to_clover_type['tensor']
    assert isinstance(tensor_struct, types_mod.StructType)
    t_ty = gen._type_meta_for_wrapped_value(t_inner, tensor_struct)
    cond1 = z3.Bool('c1')
    cond2 = z3.Bool('c2')
    val_sort = z3_types.get_value_sort()

    # Merge two unmarked scalar ValueTypes into an `If` before marking.
    merged_b = z3.If(cond1, op_expr.members.b1, op_expr.members.b2)
    merged_b_tm = gen._mark_scalar_value_type_meta(
        types_mod.ValueType(types_mod.BoolType()),
        gen._value_sort_type(merged_b),
    )
    self.assertTrue(gen._is_provably_non_shaped_type_meta(merged_b_tm))
    self.assertIsNotNone(
        gen._eval_shaped_member_on_type_meta(
            z3.If(cond2, t_ty, merged_b_tm),
            'element_type',
            types_mod.TypeMetaType(),
            {},
        )
    )
    coerced_merged = gen._coerce_value_to_type(
        z3.If(cond2, val_sort.mk_value(t_ty), val_sort.mk_value(merged_b_tm)),
        types_mod.ValueType(types_mod.AnyType()),
        types_mod.ValueType(types_mod.TypeRef('tensor')),
    )
    self.assertEqual(str(coerced_merged.sort()), '__clover_value_tensor')

    # Bare widened scalar `value[i1]` -> `value[Any]` -> `value[tensor]`.
    widened_b = gen._coerce_value_to_type(
        op_expr.members.b1,
        types_mod.ValueType(types_mod.BoolType()),
        types_mod.ValueType(types_mod.AnyType()),
    )
    coerced_bare = gen._coerce_value_to_type(
        widened_b,
        types_mod.ValueType(types_mod.AnyType()),
        types_mod.ValueType(types_mod.TypeRef('tensor')),
    )
    self.assertEqual(str(coerced_bare.sort()), '__clover_value_tensor')

  def test_type_meta_list_indexing_loop_and_slice_preserve_tracking(self):
    """Finite `TypeMeta` lists keep `.shape`, `.element_type`, `isinstance`."""
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {
        sym_name = "test.TypeMetaListOp",
        members = [
          {name = "flag", type = i1},
          {name = "idx", type = si64},
          {name = "s", type = !clover.value<!clover.typeref<shaped>>},
          {name = "t1", type = !clover.value<!clover.typeref<tensor>>},
          {name = "t2", type = !clover.value<!clover.typeref<tensor>>}
        ]
      } : () -> ()
      func.func @verify(%op: !clover.typeref<test.TypeMetaListOp>)
          attributes {clover_base_op = "test.TypeMetaListOp"} {
        %s = "clover.get_instance_member"(%op) {member_name = "s"}
            : (!clover.typeref<test.TypeMetaListOp>) -> !clover.value<!clover.typeref<shaped>>
        %t1 = "clover.get_instance_member"(%op) {member_name = "t1"}
            : (!clover.typeref<test.TypeMetaListOp>) -> !clover.value<!clover.typeref<tensor>>
        %t2 = "clover.get_instance_member"(%op) {member_name = "t2"}
            : (!clover.typeref<test.TypeMetaListOp>) -> !clover.value<!clover.typeref<tensor>>
        %idx = "clover.get_instance_member"(%op) {member_name = "idx"}
            : (!clover.typeref<test.TypeMetaListOp>) -> si64
        %s_ty = "clover.get_instance_member"(%s) {member_name = "type"}
            : (!clover.value<!clover.typeref<shaped>>) -> !clover.clover_type<TYPE_META>
        %t1_ty = "clover.get_instance_member"(%t1) {member_name = "type"}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %t2_ty = "clover.get_instance_member"(%t2) {member_name = "type"}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %tys = "clover.list"(%s_ty, %t1_ty, %t2_ty)
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> !clover.list<!clover.clover_type<TYPE_META>>
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %len = "clover.call"(%tys) {callee = @len}
            : (!clover.list<!clover.clover_type<TYPE_META>>) -> si64
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        %f32_tm = "clover.get_global_symbol"() {name = @f32}
            : () -> !clover.clover_type<TYPE_META>
        %tensor_tm = "clover.get_global_symbol"() {name = @tensor}
            : () -> !clover.clover_type<TYPE_META>
        %none = "clover.literal"() {value = unit}
            : () -> !clover.optional<!clover.list<si64>>

        // Loop over `tys` checking every entry is a ranked tensor.
        %lb = "clover.cast"(%c0) : (si64) -> i64
        %ub = "clover.cast"(%len) : (si64) -> i64
        %step = "clover.cast"(%c1) : (si64) -> i64
        scf.for %iv = %lb to %ub step %step : i64 {
          %iv_s = "clover.cast"(%iv) : (i64) -> si64
          %ty = "clover.get_element"(%tys, %iv_s)
              : (!clover.list<!clover.clover_type<TYPE_META>>, si64) -> !clover.clover_type<TYPE_META>
          %is_t = "clover.call"(%ty, %tensor_tm) {callee = @isinstance}
              : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
          "clover.assert_"(%is_t, %msg) : (i1, !clover.string) -> ()
          %sh = "clover.get_instance_member"(%ty) {member_name = "shape"}
              : (!clover.clover_type<TYPE_META>) -> !clover.optional<!clover.list<si64>>
          %ranked = "clover.compare"(%sh, %none) {pred = 1 : i32}
              : (!clover.optional<!clover.list<si64>>, !clover.optional<!clover.list<si64>>) -> i1
          "clover.assert_"(%ranked, %msg) : (i1, !clover.string) -> ()
        }

        // Slice `tys[1:]` and symbolic index `tys[idx]` preserve `.element_type`.
        %sub = "clover.slice"(%tys, %c1, %len)
            : (!clover.list<!clover.clover_type<TYPE_META>>, si64, si64) -> !clover.list<!clover.clover_type<TYPE_META>>
        %sub0 = "clover.get_element"(%sub, %c0)
            : (!clover.list<!clover.clover_type<TYPE_META>>, si64) -> !clover.clover_type<TYPE_META>
        %sub0_et = "clover.get_instance_member"(%sub0) {member_name = "element_type"}
            : (!clover.clover_type<TYPE_META>) -> !clover.clover_type<TYPE_META>
        %sub0_ok = "clover.compare"(%sub0_et, %f32_tm) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%sub0_ok, %msg) : (i1, !clover.string) -> ()

        %sym_ty = "clover.get_element"(%tys, %idx)
            : (!clover.list<!clover.clover_type<TYPE_META>>, si64) -> !clover.clover_type<TYPE_META>
        %sym_et = "clover.get_instance_member"(%sym_ty) {member_name = "element_type"}
            : (!clover.clover_type<TYPE_META>) -> !clover.clover_type<TYPE_META>
        %sym_ok = "clover.compare"(%sym_et, %f32_tm) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%sym_ok, %msg) : (i1, !clover.string) -> ()

        // Loop-carried `TypeMeta` across `scf.for` preserves tracking.
        %flag = "clover.get_instance_member"(%op) {member_name = "flag"}
            : (!clover.typeref<test.TypeMetaListOp>) -> i1
        %carried = scf.for %iv = %lb to %step step %step iter_args(%acc = %t1_ty) -> (!clover.clover_type<TYPE_META>) : i64 {
          %next = arith.select %flag, %t2_ty, %acc : !clover.clover_type<TYPE_META>
          scf.yield %next : !clover.clover_type<TYPE_META>
        }
        %c_et = "clover.get_instance_member"(%carried) {member_name = "element_type"}
            : (!clover.clover_type<TYPE_META>) -> !clover.clover_type<TYPE_META>
        %c_ok = "clover.compare"(%c_et, %f32_tm) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        "clover.assert_"(%c_ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('f32',),
    )
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx),
        'test.TypeMetaListOp',
        default_bound=4,
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    op_expr = gen.inputs[0].expr
    shaped_sort = gen.clover_to_z3_sort[gen.name_to_clover_type['shaped']]
    inner_s = z3_utils.unwrap_value_expr(op_expr.members.s)
    inner_t1 = z3_utils.unwrap_value_expr(op_expr.members.t1)
    inner_t2 = z3_utils.unwrap_value_expr(op_expr.members.t2)
    f32_tm = gen.type_meta_sort.Float(z3_types.float_format_map['F32'])
    # `s` in `tys[0]` must be a tensor (not bare shaped).
    self.assertEqual(
        gen.solver.check(
            shaped_sort.subtag_accessor(inner_s) == shaped_sort.direct_type_id
        ),
        z3.unsat,
    )
    # `t1` from `tys[1:][0]` must have `f32` element type.
    self.assertEqual(
        gen.solver.check(inner_t1.members.element_type != f32_tm), z3.unsat
    )
    # When `flag` is True, loop-carried `carried` selects `t2`, forcing `f32`.
    self.assertEqual(
        gen.solver.check(
            op_expr.members.flag == z3.BoolVal(True),
            inner_t2.members.element_type != f32_tm,
        ),
        z3.unsat,
    )

  def test_visit_cast_downcasts_value_shaped_to_tensor_and_tracks_member(self):
    """Downcasting `Value<shaped> -> Value<tensor>` keeps operand provenance."""
    ir_text = self._wrap_shaped_module(
        """
      "clover.declare_struct"() {
        sym_name = "test.DowncastValOp",
        members = [
          {name = "s", type = !clover.value<!clover.typeref<shaped>>}
        ]
      } : () -> ()
      func.func @verify_downcast(%op: !clover.typeref<test.DowncastValOp>)
          attributes {clover_base_op = "test.DowncastValOp"} {
        %s = "clover.get_instance_member"(%op) {member_name = "s"}
            : (!clover.typeref<test.DowncastValOp>) -> !clover.value<!clover.typeref<shaped>>
        %t = "clover.cast"(%s)
            : (!clover.value<!clover.typeref<shaped>>) -> !clover.value<!clover.typeref<tensor>>
        %t_ty = "clover.get_instance_member"(%t) {member_name = "type"}
            : (!clover.value<!clover.typeref<tensor>>) -> !clover.clover_type<TYPE_META>
        %et = "clover.get_instance_member"(%t_ty) {member_name = "element_type"}
            : (!clover.clover_type<TYPE_META>) -> !clover.clover_type<TYPE_META>
        %f32_tm = "clover.get_global_symbol"() {name = @f32}
            : () -> !clover.clover_type<TYPE_META>
        %eq = "clover.compare"(%et, %f32_tm) {pred = 0 : i32}
            : (!clover.clover_type<TYPE_META>, !clover.clover_type<TYPE_META>) -> i1
        %msg = "clover.literal"() {value = "ok"} : () -> !clover.string
        "clover.assert_"(%eq, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    """,
        extra_builtins=('f32',),
    )
    gen = z3_emitter_lib.Z3InputGenerator(
        ir.Module.parse(ir_text, context=self.ctx), 'test.DowncastValOp'
    )
    self.assertEqual(self._check(gen.solver), z3.sat)
    # Verify `_operand_member_by_expr_id` propagated from `%s` to `%t`.
    self.assertGreaterEqual(
        list(gen._operand_member_by_expr_id.values()).count('s'), 2
    )


if __name__ == '__main__':
  absltest.main()
