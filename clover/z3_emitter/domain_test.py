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

from absl.testing import absltest
from clover import types as types_mod
from clover.z3_emitter import domain
from clover.z3_emitter import z3_emitter_test_lib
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


if __name__ == '__main__':
  absltest.main()
