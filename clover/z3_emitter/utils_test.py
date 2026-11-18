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


if __name__ == '__main__':
  absltest.main()
