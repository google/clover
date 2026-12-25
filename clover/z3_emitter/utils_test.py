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

"""Tests for `z3_emitter/utils.py`."""

from unittest import mock

from absl.testing import absltest
from clover import types as clover_types
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils
import z3


def _nra_calls_after_check(configure) -> int:
  """Returns Z3's nlsat call count after one check of a nonlinear problem."""
  x, y, z, w = z3.Ints('x y z w')
  solver = z3.Solver()
  configure(solver)
  solver.add(
      x > 1,
      y > 1,
      z > 1,
      w > 1,
      x * y * z == w * w * w + 7,
      x * x < y * z * 3,
      y * y == 2 * z * z + 1,
  )
  solver.check()
  stats = solver.statistics()
  return sum(
      stats.get_key_value(k)
      for k in stats.keys()
      if 'nra' in k and 'calls' in k
  )


class DeconstructValAndTypeMetaTest(absltest.TestCase):
  """Tests `deconstruct_val` on `RealSort` and `type_meta_str_to_z3`."""

  def setUp(self):
    super().setUp()
    self._opaque_sort = z3.DeclareSort('opaque_runtime_type_test')

  def test_deconstruct_val_algebraic_real(self):
    """Irrational algebraic `RealSort` values decode to finite Python floats."""
    x = z3.Real('x')
    solver = z3.Solver()
    solver.add(x > 0, x * x == 2)
    self.assertEqual(solver.check(), z3.sat)
    val = utils.deconstruct_val(x, solver.model(), self._opaque_sort, [])
    self.assertIsInstance(val, float)
    self.assertAlmostEqual(val, 2.0**0.5, places=10)

  def test_deconstruct_val_rational_and_real_seq(self):
    """Exact rational `RealSort` scalars and sequences decode to floats."""
    dyadic, non_dyadic = z3.Reals('dyadic non_dyadic')
    seq = z3.Const('real_seq', z3.SeqSort(z3.RealSort()))
    solver = z3.Solver()
    solver.add(
        dyadic == z3.Q(3, 2),
        3 * non_dyadic == 1,
        seq == z3.Concat(z3.Unit(z3.Q(1, 4)), z3.Unit(z3.Q(-5, 2))),
    )
    self.assertEqual(solver.check(), z3.sat)
    model = solver.model()
    self.assertEqual(
        utils.deconstruct_val(dyadic, model, self._opaque_sort, []), 1.5
    )
    self.assertAlmostEqual(
        utils.deconstruct_val(non_dyadic, model, self._opaque_sort, []),
        1.0 / 3.0,
        places=15,
    )
    self.assertEqual(
        utils.deconstruct_val(seq, model, self._opaque_sort, []),
        [0.25, -2.5],
    )

  def test_type_meta_str_to_z3_round_trips_with_deconstruct_val(self):
    """`type_meta_str_to_z3` inverts `deconstruct_val` across `TypeMetaSort`."""
    nominal_struct = clover_types.StructType('CustomAttr', {})
    nominal_sort = z3.DeclareSort('CustomAttr')
    setattr(nominal_sort, 'type_id', 42)
    name_to_type: dict[str, clover_types.Type] = {'CustomAttr': nominal_struct}
    type_to_sort: dict[clover_types.Type, z3.SortRef] = {
        nominal_struct: nominal_sort
    }

    solver = z3.Solver()
    self.assertEqual(solver.check(), z3.sat)
    model = solver.model()

    canonical_strings = (
        'any',
        'bf16',
        'bool',
        'complex<f32>',
        'CustomAttr',
        'f*',
        'f32',
        'f64',
        'i*',
        'i32',
        'list<si16>',
        'NoneType',
        'quantized',
        'quantized<i8, f32>',
        'quantized<quantized<i8, f16>, f32>',
        'si*',
        'si8',
        'str',
        'ui*',
        'ui16',
        'unknown_nominal_7',
    )
    for type_str in canonical_strings:
      term = z3_types.type_meta_str_to_z3(
          z3_types.TypeMetaSort,
          type_str,
          name_to_clover_type=name_to_type,
          clover_to_z3_sort=type_to_sort,
      )
      decoded = utils.deconstruct_val(
          term, model, self._opaque_sort, [nominal_sort]
      )
      self.assertEqual(decoded, type_str)


class SetRandomSeedTest(absltest.TestCase):
  """Tests `utils.to_z3_uint32_seed` and `utils.set_random_seed`."""

  def test_preserves_uint32_seeds_verbatim(self):
    for seed in (0, 1, 42, (1 << 31) - 1, 1 << 31, (1 << 32) - 1):
      self.assertEqual(utils.to_z3_uint32_seed(seed), seed)

  def test_folds_64bit_and_negative_seeds_into_uint32(self):
    wide_a = (1 << 40) + 7
    wide_b = (2 << 40) + 7
    folded_a = utils.to_z3_uint32_seed(wide_a)
    folded_b = utils.to_z3_uint32_seed(wide_b)
    self.assertBetween(folded_a, 0, (1 << 32) - 1)
    self.assertBetween(folded_b, 0, (1 << 32) - 1)
    self.assertNotEqual(folded_a, folded_b)
    neg_one = utils.to_z3_uint32_seed(-1)
    neg_two = utils.to_z3_uint32_seed(-2)
    self.assertNotEqual(neg_one, 0)
    self.assertNotEqual(neg_one, neg_two)
    # Pin a negative seed wider than 64 bits (96-bit two's complement chunks
    # 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFD) to catch bit-width rounding errors.
    self.assertEqual(utils.to_z3_uint32_seed(-(1 << 65) - 1), 0x9E50AD4D)

  def test_set_random_seed_accepts_64bit_and_negative_seeds(self):
    for seed in (
        0,
        42,
        (1 << 32) - 1,
        (1 << 62) + 42,
        (1 << 63) - 1,
        -7,
    ):
      solver = z3.Solver()
      with mock.patch.object(solver, 'set', wraps=solver.set) as mock_set:
        utils.set_random_seed(solver, seed)
      mock_set.assert_called_once_with(
          'random_seed', utils.to_z3_uint32_seed(seed)
      )
      self.assertEqual(solver.check(), z3.sat)


class SetRlimitTest(absltest.TestCase):
  """Tests `utils.set_rlimit` solver configuration."""

  def test_plain_rlimit_check_reaches_nlsat(self):
    # Guards the test below: this problem does reach nlsat by default.
    self.assertGreater(
        _nra_calls_after_check(lambda s: s.set('rlimit', 3_000_000)), 0
    )

  def test_set_rlimit_keeps_check_out_of_nlsat(self):
    # Regression test: rlimit-bounded checks must not reach
    # nlsat, whose child resource limit Z3 4.16 starves and which then raises
    # `Z3Exception('canceled')` from `Solver.check()`.
    self.assertEqual(
        _nra_calls_after_check(lambda s: utils.set_rlimit(s, 3_000_000)), 0
    )


class SubtagHelpersTest(absltest.TestCase):
  """Tests `utils.get_subtag` and `utils.subtag_matches_sort`."""

  def test_subtag_matches_sort_symbolic_and_folded(self):
    super_dt = z3.Datatype('SubtagSuperTest')
    super_dt.declare(
        'mk_super',
        ('member_x', z3.IntSort()),
        (utils.SUBTAG_Z3_FIELD, z3.IntSort()),
    )
    super_sort = super_dt.create()
    super_sort.type_id = 10
    super_sort.subtag_accessor = getattr(super_sort, utils.SUBTAG_Z3_FIELD)

    child_sort = z3.DeclareSort('SubtagChildTest')
    setattr(child_sort, 'type_id', 11)
    super_sort.child_sorts = [child_sort]

    empty_sort = z3.DeclareSort('SubtagEmptyTest')

    sym = z3.Const('sym_super', super_sort)
    self.assertEqual(
        utils.subtag_matches_sort(super_sort, sym, child_sort),
        super_sort.subtag_accessor(sym) == 11,
    )
    self.assertEqual(
        utils.subtag_matches_sort(super_sort, sym, super_sort),
        z3.Or(
            super_sort.subtag_accessor(sym) == 10,
            super_sort.subtag_accessor(sym) == 11,
        ),
    )
    self.assertEqual(
        utils.subtag_matches_sort(super_sort, sym, empty_sort),
        z3.BoolVal(False),
    )

    # Constructor applications beta-reduce and constant-fold to `BoolVal`.
    ctor_val = super_sort.constructor(0)(z3.IntVal(7), z3.IntVal(11))
    self.assertEqual(utils.get_subtag(super_sort, ctor_val), z3.IntVal(11))
    self.assertEqual(
        utils.subtag_matches_sort(super_sort, ctor_val, child_sort),
        z3.BoolVal(True),
    )
    other_child = z3.DeclareSort('SubtagOtherChildTest')
    setattr(other_child, 'type_id', 12)
    self.assertEqual(
        utils.subtag_matches_sort(super_sort, ctor_val, other_child),
        z3.BoolVal(False),
    )


class ValueSortUtilsTest(absltest.TestCase):
  """Tests `utils.deconstruct_val` and `utils.unwrap_value_expr`."""

  def test_deconstruct_val_on_value_sort(self):
    val_expr = z3_types.get_value_sort().mk_value(z3_types.TypeMetaSort.Bool)
    solver = z3.Solver()
    self.assertEqual(solver.check(), z3.sat)
    self.assertEqual(
        utils.deconstruct_val(val_expr, solver.model(), None, []),
        {'type': 'bool'},
    )

  def test_unwrap_value_expr_beta_reduces_and_passes_through(self):
    wrapper_dt = z3.Datatype(f'{z3_types.VALUE_WRAPPER_PREFIX}test_inner')
    wrapper_dt.declare(
        f'{z3_types.VALUE_WRAPPER_CTOR_PREFIX}test_inner',
        ('inner', z3.IntSort()),
    )
    wrapper_sort = wrapper_dt.create()

    inner_const = z3.Int('x_inner')
    ctor_expr = wrapper_sort.constructor(0)(inner_const)
    # Constructor application beta-reduces to the exact inner AST node.
    self.assertTrue(utils.is_wrapped_value_sort(wrapper_sort))
    self.assertTrue(z3.eq(utils.unwrap_value_expr(ctor_expr), inner_const))

    # Symbolic `__clover_value_*` applies the single-field accessor.
    sym_wrapped = z3.Const('sym_wrapped', wrapper_sort)
    self.assertTrue(
        z3.eq(
            utils.unwrap_value_expr(sym_wrapped),
            wrapper_sort.accessor(0, 0)(sym_wrapped),
        )
    )

    # Scalar `__clover_value`, user `Value_*` datatypes, and non-ExprRefs stay
    # untouched.
    scalar_val = z3_types.get_value_sort().mk_value(z3_types.TypeMetaSort.Bool)
    self.assertFalse(utils.is_wrapped_value_sort(z3_types.get_value_sort()))
    self.assertTrue(z3.eq(utils.unwrap_value_expr(scalar_val), scalar_val))
    user_dt = z3.Datatype('Value_user_collision')
    user_dt.declare('mk_value_user_collision', ('v', z3.IntSort()))
    user_sort = user_dt.create()
    self.assertFalse(utils.is_wrapped_value_sort(user_sort))
    user_val = user_sort.constructor(0)(z3.IntVal(5))
    self.assertTrue(z3.eq(utils.unwrap_value_expr(user_val), user_val))
    self.assertEqual(utils.unwrap_value_expr('not_an_expr'), 'not_an_expr')

    # `deconstruct_val` unwraps `__clover_value_*` datatypes.
    solver = z3.Solver()
    solver.add(sym_wrapped == wrapper_sort.constructor(0)(z3.IntVal(42)))
    self.assertEqual(solver.check(), z3.sat)
    self.assertEqual(
        utils.deconstruct_val(sym_wrapped, solver.model(), None, []), 42
    )


if __name__ == '__main__':
  absltest.main()
