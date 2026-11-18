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

"""Unit tests for semantic bucket discretization and Z3 range constraints."""

import fractions
import itertools
import random

from absl.testing import absltest
from clover import utils as clover_utils
from clover.sampler import buckets
from clover.sampler import schema as schema_lib
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3

_TEST_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_enum"() {sym_name = "Mode", values = ["FAST", "SAFE"]} : () -> ()
  "clover.declare_struct"() {sym_name = "tensor", members = [
    {name = "shape", type = !clover.optional<!clover.list<si64>>},
    {name = "element_type", type = !clover.clover_type<TYPE_META>}
  ]} : () -> ()
  "clover.declare_struct"() {sym_name = "test.BucketOp", members = [
    {name = "x", type = !clover.typeref<tensor>},
    {name = "bias", type = !clover.optional<!clover.typeref<tensor>>},
    {name = "axes", type = !clover.list<si32>},
    {name = "dtypes", type = !clover.list<!clover.clover_type<TYPE_META>>},
    {name = "scales", type = !clover.list<f32>},
    {name = "flags", type = !clover.list<i1>},
    {name = "modes", type = !clover.list<!clover.typeref<Mode>>},
    {name = "names", type = !clover.list<!clover.string>},
    {name = "keep_dims", type = i1},
    {name = "mode", type = !clover.typeref<Mode>},
    {name = "axis", type = si32},
    {name = "alpha", type = f32},
    {name = "tag", type = !clover.string}
  ]} : () -> ()
  func.func @verify_test.BucketOp(%arg0: !clover.typeref<test.BucketOp>)
      attributes {clover_base_op = "test.BucketOp"} { func.return }
}
"""


class BucketsTest(z3_emitter_test_lib.Z3EmitterTestBase):
  """Tests discretization, feasible buckets, and Z3 round-trips."""

  def _make_gen_and_schema(
      self,
  ) -> tuple[z3_emitter_lib.Z3InputGenerator, schema_lib.OpSchema]:
    """Builds a generator and causal schema for `test.BucketOp`."""
    seqs = ('axes', 'dtypes', 'flags', 'modes', 'names', 'scales', 'x.shape')
    b = {f'len({k})': 2 for k in seqs}
    module = ir.Module.parse(_TEST_IR, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.BucketOp', bounds=b)
    return gen, schema_lib.build_schema(gen, max_rank=2, max_seq_len=2)

  def test_bucket_float_and_int_classification(self):
    """Verifies boundary classification and validation for int/float buckets."""
    # Scalar `-(1 << 63)` (`INT64_MIN == DYNAMIC_DIM`) must classify as
    # `NEG_LARGE` rather than colliding with `IntBucket.DYNAMIC`; only the `'?'`
    # marker (or `TENSOR_DIM` in `bucket_variable_value`) maps to `DYNAMIC`.
    min_si64 = clover_utils.INT64_MIN
    max_si64 = clover_utils.INT64_MAX
    self.assertEqual(min_si64, clover_utils.DYNAMIC_DIM)
    self.assertEqual(
        buckets.IntBucket.classify(min_si64), buckets.IntBucket.NEG_LARGE
    )
    self.assertEqual(
        buckets.IntBucket.classify(clover_utils.DYNAMIC_DIM_MARKER),
        buckets.IntBucket.DYNAMIC,
    )
    with self.assertRaisesRegex(ValueError, 'Expected integer'):
      buckets.IntBucket.classify('not_an_int')

    int_var = schema_lib.Variable(
        path='axis64',
        kind=schema_lib.VariableKind.INTEGER,
        z3_expr=z3.Int('axis64'),
        int_bounds=(min_si64, max_si64),
    )
    _, sc = self._make_gen_and_schema()
    seq_int_var = sc.by_path['axes[0]']
    self.assertEqual(seq_int_var.kind, schema_lib.VariableKind.INTEGER)
    dim_var = schema_lib.Variable(
        path='x.shape[0]',
        kind=schema_lib.VariableKind.TENSOR_DIM,
        z3_expr=z3.Int('x_d0'),
        int_bounds=(0, max_si64),
    )
    self.assertEqual(
        buckets.bucket_variable_value(int_var, min_si64),
        buckets.Bucket(
            schema_lib.VariableKind.INTEGER, buckets.IntBucket.NEG_LARGE
        ),
    )
    self.assertEqual(
        buckets.bucket_variable_value(seq_int_var, min_si64),
        buckets.Bucket(
            schema_lib.VariableKind.INTEGER, buckets.IntBucket.NEG_LARGE
        ),
    )
    for dyn_repr in (clover_utils.DYNAMIC_DIM, clover_utils.DYNAMIC_DIM_MARKER):
      self.assertEqual(
          buckets.bucket_variable_value(dim_var, dyn_repr),
          buckets.Bucket(
              schema_lib.VariableKind.TENSOR_DIM, buckets.IntBucket.DYNAMIC
          ),
      )

    int_vals = (
        min_si64,
        -100,
        -17,
        -16,
        -2,
        -1,
        0,
        1,
        2,
        16,
        3,
        17,
        6,
        14,
        18,
        100,
        max_si64 - 1,
        max_si64,
    )
    int_names = (
        'NEG_LARGE NEG_LARGE NEG_LARGE NEG_SMALL NEG_SMALL MINUS_ONE ZERO ONE '
        'POW2 POW2 POW2_NEIGHBOR POW2_NEIGHBOR SMALL SMALL LARGE LARGE LARGE '
        'POW2_NEIGHBOR'
    ).split()
    self.assertEqual(
        [buckets.IntBucket.classify(v) for v in int_vals],
        [buckets.IntBucket[s] for s in int_names],
    )

    f_vals = (
        -0.0,
        0.0,
        1.0,
        -1.0,
        0.5,
        fractions.Fraction(10**25 - 1, 10**25),
        2.5,
        -0.25,
    )
    f_names = (
        'ZERO ZERO ONE MINUS_ONE UNIT_FRAC UNIT_FRAC LARGE_POS NEGATIVE'.split()
    )
    self.assertEqual(
        [buckets.bucket_float(v) for v in f_vals],
        [buckets.FloatBucket[s] for s in f_names],
    )

    float_var = schema_lib.Variable(
        path='alpha',
        kind=schema_lib.VariableKind.FLOAT,
        z3_expr=z3.Real('alpha'),
    )
    for bad_float in (float('nan'), float('inf'), float('-inf')):
      with self.subTest(bad_float=bad_float):
        with self.assertRaisesRegex(ValueError, 'Expected finite float'):
          buckets.bucket_float(bad_float)
        with self.assertRaisesRegex(ValueError, 'Expected finite float'):
          buckets.bucket_variable_value(float_var, bad_float)

  def test_core_and_wide_mixture_shape(self):
    """Verifies Tier 2 core + wide mixture and exact 64-bit boundary hits."""
    rng = random.Random(42)
    x = z3.Int('x')
    min_si64 = -(1 << 63)
    max_si64 = (1 << 63) - 1
    si64_var = schema_lib.Variable(
        path='x',
        kind=schema_lib.VariableKind.INTEGER,
        z3_expr=x,
        int_bounds=(min_si64, max_si64),
    )
    large_b = buckets.Bucket(
        schema_lib.VariableKind.INTEGER, buckets.IntBucket.LARGE
    )
    neg_large_b = buckets.Bucket(
        schema_lib.VariableKind.INTEGER, buckets.IntBucket.NEG_LARGE
    )

    # 2000 draws for si64 LARGE (`max_si64 = 2^63 - 1` is `POW2_NEIGHBOR`, so
    # `max_si64 - 1 = 2^63 - 2` is the exact maximum `LARGE` integer in `si64`).
    large_draws = [
        buckets.sample_concrete_value_from_bucket(si64_var, large_b, rng)
        for _ in range(2000)
    ]
    self.assertTrue(
        all(
            buckets.IntBucket.classify(v) == buckets.IntBucket.LARGE
            for v in large_draws
        )
    )
    wide_frac = sum(1 for v in large_draws if v > (1 << 16)) / len(large_draws)
    self.assertBetween(wide_frac, 0.08, 0.25)
    self.assertIn(max_si64 - 1, large_draws)
    core_octaves = {v.bit_length() for v in large_draws if v <= (1 << 16)}
    self.assertGreaterEqual(len(core_octaves), 6)

    # When the upper bound itself belongs to `LARGE`, exact `high` is hit.
    capped_large_draws = [
        buckets.IntBucket.LARGE.sample(0, 100_000, rng) for _ in range(500)
    ]
    self.assertIn(100_000, capped_large_draws)

    # 2000 draws for si64 NEG_LARGE: exact `min_si64 == -(1 << 63)` must be hit.
    neg_draws = [
        buckets.sample_concrete_value_from_bucket(si64_var, neg_large_b, rng)
        for _ in range(2000)
    ]
    self.assertTrue(
        all(
            buckets.IntBucket.classify(v) == buckets.IntBucket.NEG_LARGE
            for v in neg_draws
        )
    )
    neg_wide_frac = sum(1 for v in neg_draws if v < -(1 << 16)) / len(neg_draws)
    self.assertBetween(neg_wide_frac, 0.08, 0.25)
    self.assertIn(min_si64, neg_draws)
    neg_core_octaves = {(-v).bit_length() for v in neg_draws if v >= -(1 << 16)}
    self.assertGreaterEqual(len(neg_core_octaves), 6)

    # 500 draws for si16 LARGE
    si16_var = schema_lib.Variable(
        path='x16',
        kind=schema_lib.VariableKind.INTEGER,
        z3_expr=x,
        int_bounds=(-32768, 32767),
    )
    si16_draws = [
        buckets.sample_concrete_value_from_bucket(si16_var, large_b, rng)
        for _ in range(500)
    ]
    self.assertTrue(all(v <= 32767 for v in si16_draws))
    self.assertTrue(
        all(
            buckets.IntBucket.classify(v) == buckets.IntBucket.LARGE
            for v in si16_draws
        )
    )
    si16_octaves = {v.bit_length() for v in si16_draws}
    self.assertEqual(si16_octaves, set(range(5, 16)))

    pow2_b = buckets.Bucket(
        schema_lib.VariableKind.INTEGER, buckets.IntBucket.POW2
    )
    pow2_neighbor_b = buckets.Bucket(
        schema_lib.VariableKind.INTEGER, buckets.IntBucket.POW2_NEIGHBOR
    )

    # 2000 draws for si64 POW2
    pow2_draws = [
        buckets.sample_concrete_value_from_bucket(si64_var, pow2_b, rng)
        for _ in range(2000)
    ]
    self.assertTrue(
        all(
            buckets.IntBucket.classify(v) == buckets.IntBucket.POW2
            for v in pow2_draws
        )
    )
    pow2_wide_frac = sum(1 for v in pow2_draws if abs(v) > (1 << 16)) / len(
        pow2_draws
    )
    self.assertBetween(pow2_wide_frac, 0.08, 0.25)
    pow2_core = {v for v in pow2_draws if abs(v) <= (1 << 16)}
    self.assertGreaterEqual(len(pow2_core), 10)
    self.assertTrue(any(abs(v) > (1 << 16) for v in pow2_draws))

    # 3000 draws for si64 POW2_NEIGHBOR: exact `max_si64 == (1 << 63) - 1` hit.
    neighbor_draws = [
        buckets.sample_concrete_value_from_bucket(
            si64_var, pow2_neighbor_b, rng
        )
        for _ in range(3000)
    ]
    self.assertTrue(
        all(
            buckets.IntBucket.classify(v) == buckets.IntBucket.POW2_NEIGHBOR
            for v in neighbor_draws
        )
    )
    neighbor_wide_frac = sum(
        1 for v in neighbor_draws if abs(v) > (1 << 16)
    ) / len(neighbor_draws)
    self.assertBetween(neighbor_wide_frac, 0.08, 0.25)
    neighbor_core = {v for v in neighbor_draws if abs(v) <= (1 << 16)}
    self.assertGreaterEqual(len(neighbor_core), 10)
    self.assertIn(max_si64, neighbor_draws)

    # 500 draws for si16 POW2
    si16_pow2_draws = [
        buckets.sample_concrete_value_from_bucket(si16_var, pow2_b, rng)
        for _ in range(500)
    ]
    self.assertTrue(all(v <= 32767 for v in si16_pow2_draws))
    self.assertTrue(
        all(
            buckets.IntBucket.classify(v) == buckets.IntBucket.POW2
            for v in si16_pow2_draws
        )
    )
    self.assertEqual(set(si16_pow2_draws), {1 << k for k in range(1, 15)})

  def test_empty_and_narrow_pow2_window_sampling(self):
    """Verifies narrow POW2-dense windows and empty-range ValueError guards."""
    rng = random.Random(42)
    # `[31, 33]` = `[2^5 - 1, 2^5, 2^5 + 1]` contains zero `LARGE` integers.
    self.assertEqual(buckets.IntBucket.POW2.values(31, 33), (32,))
    self.assertEqual(buckets.IntBucket.POW2_NEIGHBOR.values(31, 33), (31, 33))
    self.assertFalse(buckets.IntBucket.LARGE.is_nonempty(31, 33))
    with self.assertRaisesRegex(ValueError, r'empty on \[31, 33\]'):
      buckets.IntBucket.LARGE.sample(31, 33, rng)

    # Widening by 1 in either direction exposes a single `LARGE` integer (4
    # consecutive integers >= 17 always contain at least one `LARGE` value).
    self.assertTrue(buckets.IntBucket.LARGE.is_nonempty(30, 33))
    self.assertEqual(buckets.IntBucket.LARGE.sample(30, 33, rng), 30)
    self.assertTrue(buckets.IntBucket.LARGE.is_nonempty(31, 34))
    self.assertEqual(buckets.IntBucket.LARGE.sample(31, 34, rng), 34)

    empty_cases = (
        (buckets.IntBucket.LARGE, 10, 5),
        (buckets.IntBucket.LARGE, 0, 16),
        (buckets.IntBucket.MINUS_ONE, 0, 255),
        (buckets.IntBucket.NEG_LARGE, -16, 255),
        (buckets.IntBucket.NEG_SMALL, 0, 255),
        (buckets.IntBucket.ONE, 2, 10),
        (buckets.IntBucket.POW2, 5, 7),
        (buckets.IntBucket.POW2_NEIGHBOR, 10, 14),
        (buckets.IntBucket.SMALL, 2, 5),
        (buckets.IntBucket.ZERO, 1, 10),
    )
    for bucket, low, high in empty_cases:
      with self.subTest(bucket=bucket, low=low, high=high):
        self.assertFalse(bucket.is_nonempty(low, high))
        with self.assertRaisesRegex(ValueError, 'is empty on'):
          bucket.sample(low, high, rng)

  def test_feasible_buckets_string_with_enum_values_and_default(self):
    """Verifies STRING variables use enum_values or fall back to defaults."""
    var_custom = schema_lib.Variable(
        path='custom_str',
        kind=schema_lib.VariableKind.STRING,
        z3_expr=z3.String('custom_str'),
        guards=(),
        enum_values=('x', 'y'),
    )
    self.assertEqual(
        buckets.feasible_buckets_for_var(var_custom),
        (
            buckets.Bucket(schema_lib.VariableKind.STRING, 'x'),
            buckets.Bucket(schema_lib.VariableKind.STRING, 'y'),
        ),
    )
    var_default = schema_lib.Variable(
        path='default_str',
        kind=schema_lib.VariableKind.STRING,
        z3_expr=z3.String('default_str'),
        guards=(),
        enum_values=None,
    )
    self.assertEqual(
        buckets.feasible_buckets_for_var(var_default),
        tuple(
            buckets.Bucket(schema_lib.VariableKind.STRING, s)
            for s in buckets._DEFAULT_STRINGS
        ),
    )

  def test_feasible_sampling_and_z3_roundtrip(self):
    """Tests feasible buckets, concrete sampling, and Z3 constraint solving."""
    gen, sc = self._make_gen_and_schema()
    kw = dict(min_dim=1, max_dim=64)
    schema_lib.add_domain_axioms(gen, sc, **kw)
    vp, rng = sc.by_path, random.Random(42)
    r_var, d0 = vp['x.is_ranked'], vp['x.shape[0]']
    self.assertEqual(
        buckets.feasible_buckets_for_var(r_var),
        (
            buckets.Bucket(schema_lib.VariableKind.TENSOR_IS_RANKED, False),
            buckets.Bucket(schema_lib.VariableKind.TENSOR_IS_RANKED, True),
        ),
    )
    self.assertEqual(
        buckets.feasible_buckets_for_var(r_var, static_shapes_only=True),
        (buckets.Bucket(schema_lib.VariableKind.TENSOR_IS_RANKED, True),),
    )
    self.assertIn(
        buckets.Bucket(
            schema_lib.VariableKind.TENSOR_DIM, buckets.IntBucket.DYNAMIC
        ),
        buckets.feasible_buckets_for_var(d0),
    )
    static_d0 = buckets.feasible_buckets_for_var(
        d0, static_shapes_only=True, min_dim=2, max_dim=17
    )
    self.assertEqual(
        static_d0,
        (
            buckets.Bucket(
                schema_lib.VariableKind.TENSOR_DIM, buckets.IntBucket.POW2
            ),
            buckets.Bucket(
                schema_lib.VariableKind.TENSOR_DIM,
                buckets.IntBucket.POW2_NEIGHBOR,
            ),
            buckets.Bucket(
                schema_lib.VariableKind.TENSOR_DIM, buckets.IntBucket.SMALL
            ),
        ),
    )
    self.assertEqual(
        buckets.bucket_variable_value(d0, clover_utils.DYNAMIC_DIM_MARKER),
        buckets.Bucket(
            schema_lib.VariableKind.TENSOR_DIM, buckets.IntBucket.DYNAMIC
        ),
    )
    self.assertEqual(
        buckets.feasible_buckets_for_var(vp['dtypes[0]']),
        (
            buckets.Bucket(schema_lib.VariableKind.TENSOR_ELEM_TYPE, 'f32'),
            buckets.Bucket(schema_lib.VariableKind.TENSOR_ELEM_TYPE, 'i32'),
        ),
    )

    seqs = ('axes', 'dtypes', 'scales', 'flags', 'modes', 'x.shape')
    gates = [
        r_var.z3_expr == z3.BoolVal(True),
        vp['bias.is_some'].z3_expr == z3.BoolVal(True),
        *[vp[f'len({s})'].z3_expr == 2 for s in seqs],
    ]
    names = set(
        'keep_dims mode x.element_type axis alpha tag x.shape[0]'.split()
    )
    names.update('axes[0] dtypes[0] scales[0] flags[0] modes[0]'.split())
    for var in sc.variables:
      for bucket in buckets.feasible_buckets_for_var(var, **kw):
        val = buckets.sample_concrete_value_from_bucket(var, bucket, rng, **kw)
        self.assertEqual(buckets.bucket_variable_value(var, val), bucket)
        c = buckets.bucket_to_z3_constraint(gen, var, bucket, **kw)
        self.assertTrue(z3.is_bool(c))
        if var.path in names:
          self.assertEqual(gen.solver.check(*gates, c), z3.sat)
          flat = schema_lib.extract_flat_assignment(gen, sc, gen.solver.model())
          self.assertEqual(
              buckets.bucket_variable_value(var, flat[var.path]), bucket
          )

  def test_float_bucket_partition_property(self):
    """Verifies FloatBucket Z3 predicates partition reals without overlap."""
    gen, _ = self._make_gen_and_schema()
    r = z3.Real('r_probe')
    float_var = schema_lib.Variable(
        path='r',
        kind=schema_lib.VariableKind.FLOAT,
        z3_expr=r,
    )
    feasible = buckets.feasible_buckets_for_var(float_var)
    c_map = {
        b: buckets.bucket_to_z3_constraint(gen, float_var, b) for b in feasible
    }
    s = z3.Solver()

    # Universal completeness over (-inf, +inf): no real value falls outside.
    self.assertEqual(s.check(z3.Not(z3.Or(*c_map.values()))), z3.unsat)

    # Universal mutual exclusivity: no real value satisfies two buckets.
    for (b1, c1), (b2, c2) in itertools.combinations(c_map.items(), 2):
      self.assertEqual(
          s.check(c1, c2),
          z3.unsat,
          msg=f'FloatBucket overlap between {b1.value} and {b2.value}',
      )

    rng = random.Random(42)
    probes = [
        -1e9,
        -64.0,
        -1.0001,
        -1.0,
        -0.9999,
        -1e-6,
        -0.0,
        0.0,
        1e-6,
        0.5,
        0.9999,
        1.0,
        1.0001,
        64.0,
        1e9,
    ]
    for b in feasible:
      for _ in range(10):
        probes.append(
            buckets.sample_concrete_value_from_bucket(float_var, b, rng)
        )

    for val in probes:
      sat_buckets = [
          b
          for b, c in c_map.items()
          if s.check(c, r == z3.RealVal(val)) == z3.sat
      ]
      self.assertLen(sat_buckets, 1)
      self.assertEqual(sat_buckets[0].value, buckets.bucket_float(val))

  def test_int_bucket_equivalence_against_brute_force(self):
    """Verifies is_nonempty and values against brute-force classification."""
    small_ranges = (
        (10, 5),
        (0, 0),
        (-1, 1),
        (2, 16),
        (-16, -2),
        (17, 17),
        (-300, 300),
        (0, 300),
        (-300, 0),
    )

    for low, high in small_ranges:
      for bucket in buckets.IntBucket:
        if bucket == buckets.IntBucket.DYNAMIC:
          self.assertEqual(bucket.singleton_value, clover_utils.DYNAMIC_DIM)
          self.assertTrue(bucket.contains(clover_utils.DYNAMIC_DIM_MARKER))
          self.assertFalse(bucket.contains(clover_utils.DYNAMIC_DIM))
          self.assertTrue(bucket.is_nonempty(low, high))
          self.assertEqual(
              bucket.values(low, high), (clover_utils.DYNAMIC_DIM,)
          )
          continue

        if bucket.singleton_value is not None:
          s_val = bucket.singleton_value
          self.assertTrue(bucket.contains(s_val))
          self.assertEqual(bucket.is_nonempty(low, high), low <= s_val <= high)
          expected_vals = (s_val,) if low <= s_val <= high else ()
          self.assertEqual(bucket.values(low, high), expected_vals)
          continue

        brute = tuple(
            v
            for v in range(low, high + 1)
            if buckets.IntBucket.classify(v) == bucket
        )
        for v in brute:
          self.assertTrue(bucket.contains(v))

        self.assertEqual(
            bucket.is_nonempty(low, high),
            bool(brute),
            msg=f'{bucket.name} in [{low}, {high}] non-emptiness mismatch.',
        )

        if bucket not in (
            buckets.IntBucket.LARGE,
            buckets.IntBucket.NEG_LARGE,
        ):
          self.assertEqual(
              bucket.values(low, high),
              brute,
              msg=f'{bucket.name} in [{low}, {high}] values mismatch.',
          )
        elif low <= high:
          with self.assertRaises(ValueError):
            bucket.values(low, high)
        else:
          self.assertEqual(bucket.values(low, high), ())

    # Large ranges for POW2 and POW2_NEIGHBOR against 2^k and 2^k +- 1 probes.
    large_ranges = (
        (-128, 127),
        (-32768, 32767),
        (-(1 << 63), (1 << 63) - 1),
        (0, (1 << 64) - 1),
    )
    for low, high in large_ranges:
      pow2_cands = tuple(
          sorted(1 << k for k in range(1, 65) if low <= (1 << k) <= high)
      )
      self.assertEqual(buckets.IntBucket.POW2.values(low, high), pow2_cands)

      pow2_neighbor_cands: set[int] = set()
      for k in range(1, 65):
        for cand in ((1 << k) - 1, (1 << k) + 1):
          if (
              low <= cand <= high
              and buckets.IntBucket.classify(cand)
              == buckets.IntBucket.POW2_NEIGHBOR
          ):
            pow2_neighbor_cands.add(cand)
      self.assertEqual(
          buckets.IntBucket.POW2_NEIGHBOR.values(low, high),
          tuple(sorted(pow2_neighbor_cands)),
      )

  def test_max_dim_does_not_leak_to_scalar_integer(self):
    """Verifies max_dim restricts only TENSOR_DIM, not scalar INTEGER."""
    gen, _ = self._make_gen_and_schema()
    x = z3.Int('scalar_int')
    int_var = schema_lib.Variable(
        path='scalar_int',
        kind=schema_lib.VariableKind.INTEGER,
        z3_expr=x,
        int_bounds=(-(1 << 63), (1 << 63) - 1),
    )
    dim_x = z3.Int('dim_var')
    dim_var = schema_lib.Variable(
        path='dim_var',
        kind=schema_lib.VariableKind.TENSOR_DIM,
        z3_expr=dim_x,
        int_bounds=(0, (1 << 63) - 1),
    )
    large_b = buckets.Bucket(
        schema_lib.VariableKind.INTEGER, buckets.IntBucket.LARGE
    )
    c_large = buckets.bucket_to_z3_constraint(gen, int_var, large_b, max_dim=16)
    s = z3.Solver()
    self.assertEqual(s.check(c_large, x == 100000), z3.sat)

    rng = random.Random(42)
    draws = [
        buckets.sample_concrete_value_from_bucket(
            int_var, large_b, rng, max_dim=16
        )
        for _ in range(400)
    ]
    self.assertTrue(
        all(
            buckets.IntBucket.classify(v) == buckets.IntBucket.LARGE
            for v in draws
        )
    )
    self.assertTrue(any(v > (1 << 16) for v in draws))

    dim_feasible = buckets.feasible_buckets_for_var(
        dim_var, static_shapes_only=True, max_dim=16
    )
    dim_large_b = buckets.Bucket(
        schema_lib.VariableKind.TENSOR_DIM, buckets.IntBucket.LARGE
    )
    self.assertNotIn(dim_large_b, dim_feasible)

  def test_no_magic_caps_on_si64_integer(self):
    """Verifies si64 integers have no artificial 1024 or 4097 caps."""
    gen, _ = self._make_gen_and_schema()
    x = z3.Int('axis_var')
    var = schema_lib.Variable(
        path='axis',
        kind=schema_lib.VariableKind.INTEGER,
        z3_expr=x,
        int_bounds=(-(1 << 63), (1 << 63) - 1),
    )
    pow2_b = buckets.Bucket(
        schema_lib.VariableKind.INTEGER, buckets.IntBucket.POW2
    )
    large_b = buckets.Bucket(
        schema_lib.VariableKind.INTEGER, buckets.IntBucket.LARGE
    )
    c_pow2 = buckets.bucket_to_z3_constraint(gen, var, pow2_b)
    c_large = buckets.bucket_to_z3_constraint(gen, var, large_b)

    s = z3.Solver()
    self.assertEqual(s.check(c_pow2, x == 8192), z3.sat)
    self.assertEqual(s.check(c_pow2, x == 2**40), z3.sat)
    self.assertEqual(s.check(c_large, x >= 2**40, x == 2**40 + 2), z3.sat)
    self.assertEqual(s.check(c_large, x == 2**40), z3.unsat)

  def test_same_seed_reproducibility(self):
    """Verifies deterministic PRNG draw sequences across identical seeds."""
    si64 = (-(1 << 63), (1 << 63) - 1)
    for bucket in buckets.IntBucket:
      draws_a = tuple(
          bucket.sample(si64[0], si64[1], random.Random(42)) for _ in range(32)
      )
      draws_b = tuple(
          bucket.sample(si64[0], si64[1], random.Random(42)) for _ in range(32)
      )
      self.assertEqual(draws_a, draws_b)
      if bucket in buckets.MULTI_VALUE_BUCKETS:
        draws_c = tuple(
            bucket.sample(si64[0], si64[1], random.Random(43))
            for _ in range(32)
        )
        self.assertNotEqual(draws_a, draws_c)

    float_var = schema_lib.Variable(
        path='alpha',
        kind=schema_lib.VariableKind.FLOAT,
        z3_expr=z3.Real('alpha'),
    )
    for fb in buckets.FloatBucket:
      b = buckets.Bucket(schema_lib.VariableKind.FLOAT, fb)
      draws_a = tuple(
          buckets.sample_concrete_value_from_bucket(
              float_var, b, random.Random(42)
          )
          for _ in range(16)
      )
      draws_b = tuple(
          buckets.sample_concrete_value_from_bucket(
              float_var, b, random.Random(42)
          )
          for _ in range(16)
      )
      self.assertEqual(draws_a, draws_b)
      if fb in buckets.MULTI_VALUE_BUCKETS:
        draws_c = tuple(
            buckets.sample_concrete_value_from_bucket(
                float_var, b, random.Random(43)
            )
            for _ in range(16)
        )
        self.assertNotEqual(draws_a, draws_c)

  def test_small_bucket_members_derived_from_definition(self):
    """Verifies SMALL bucket integers are derived from first principles."""
    expected = []
    for v in range(2, 17):
      is_pow2 = (v & (v - 1)) == 0
      is_pow2_neighbor = ((v - 1) & (v - 2) == 0) or ((v + 1) & v == 0)
      if not is_pow2 and not is_pow2_neighbor:
        expected.append(v)
    self.assertEqual(expected, [6, 10, 11, 12, 13, 14])
    self.assertEqual(
        buckets.IntBucket.SMALL.values(-1000, 1000),
        (6, 10, 11, 12, 13, 14),
    )

  def test_tier1_partition_property(self):
    """Verifies Tier 1 constraints partition ranges: no gaps, no overlaps."""
    gen, _ = self._make_gen_and_schema()
    x = z3.Int('x_probe')

    int_configs = (
        (-128, 127),
        (-(1 << 31), (1 << 31) - 1),
        (-(1 << 63), (1 << 63) - 1),
        (0, 1),
        (0, 255),
        (0, (1 << 64) - 1),
    )
    dim_configs = (
        (0, (1 << 63) - 1, 1, 16),
        (0, (1 << 63) - 1, 1, None),
    )

    base_probes: set[int] = {0, 1, -1}
    for i in range(2, 18):
      base_probes.add(i)
      base_probes.add(-i)
    for k in range(1, 65):
      b = 1 << k
      for offset in (0, -1, 1, 2):
        base_probes.add(b + offset)
        base_probes.add(-(b + offset))

    s = z3.Solver()
    for low, high in int_configs:
      var = schema_lib.Variable(
          path='x',
          kind=schema_lib.VariableKind.INTEGER,
          z3_expr=x,
          int_bounds=(low, high),
      )
      probes = sorted(
          p
          for p in base_probes | {low, low + 1, high - 1, high}
          if low <= p <= high
      )
      feasible = buckets.feasible_buckets_for_var(var)
      c_map = {
          b: buckets.bucket_to_z3_constraint(gen, var, b) for b in feasible
      }
      for v in probes:
        sat_buckets = [
            b for b, c in c_map.items() if s.check(c, x == v) == z3.sat
        ]
        self.assertLen(
            sat_buckets,
            1,
            f'INTEGER {v} in [{low}, {high}] matched '
            f'{len(sat_buckets)} buckets: {[b.value for b in sat_buckets]}',
        )
        self.assertEqual(sat_buckets[0].value, buckets.IntBucket.classify(v))
        self.assertEqual(sat_buckets[0], buckets.bucket_variable_value(var, v))

    for low, high, min_dim, max_dim in dim_configs:
      var = schema_lib.Variable(
          path='x.shape[0]',
          kind=schema_lib.VariableKind.TENSOR_DIM,
          z3_expr=x,
          int_bounds=(low, high),
      )
      eff_low, eff_high = buckets._effective_int_bounds(var, min_dim, max_dim)
      static_probes = sorted(
          p
          for p in base_probes | {eff_low, eff_low + 1, eff_high - 1, eff_high}
          if eff_low <= p <= eff_high
      )
      for static_shapes_only in (True, False):
        feasible = buckets.feasible_buckets_for_var(
            var,
            static_shapes_only=static_shapes_only,
            min_dim=min_dim,
            max_dim=max_dim,
        )
        c_map = {
            b: buckets.bucket_to_z3_constraint(
                gen, var, b, min_dim=min_dim, max_dim=max_dim
            )
            for b in feasible
        }
        probes = (
            static_probes
            if static_shapes_only
            else [clover_utils.DYNAMIC_DIM, *static_probes]
        )
        if static_shapes_only:
          self.assertEqual(
              s.check(
                  z3.Or(*c_map.values()),
                  x == z3.IntVal(clover_utils.DYNAMIC_DIM),
              ),
              z3.unsat,
          )
        for v in probes:
          sat_buckets = [
              b for b, c in c_map.items() if s.check(c, x == v) == z3.sat
          ]
          self.assertLen(
              sat_buckets,
              1,
              f'TENSOR_DIM {v} in [{eff_low}, {eff_high}] '
              f'(static_shapes_only={static_shapes_only}) matched '
              f'{len(sat_buckets)} buckets: {[b.value for b in sat_buckets]}',
          )
          self.assertEqual(
              sat_buckets[0], buckets.bucket_variable_value(var, v)
          )

  def test_unsigned_bounds_partition_and_sampling(self):
    """Verifies ui1, ui8, and ui64 feasible buckets and sampling bounds."""
    rng = random.Random(42)
    x = z3.Int('u_var')

    ui1_var = schema_lib.Variable(
        path='u1',
        kind=schema_lib.VariableKind.INTEGER,
        z3_expr=x,
        int_bounds=(0, 1),
    )
    self.assertEqual(
        buckets.feasible_buckets_for_var(ui1_var),
        (
            buckets.Bucket(
                schema_lib.VariableKind.INTEGER, buckets.IntBucket.ONE
            ),
            buckets.Bucket(
                schema_lib.VariableKind.INTEGER, buckets.IntBucket.ZERO
            ),
        ),
    )
    for b in buckets.feasible_buckets_for_var(ui1_var):
      for _ in range(20):
        val = buckets.sample_concrete_value_from_bucket(ui1_var, b, rng)
        self.assertBetween(val, 0, 1)
        self.assertEqual(buckets.bucket_variable_value(ui1_var, val), b)

    ui8_var = schema_lib.Variable(
        path='u8',
        kind=schema_lib.VariableKind.INTEGER,
        z3_expr=x,
        int_bounds=(0, 255),
    )
    ui8_expected = (
        buckets.IntBucket.LARGE,
        buckets.IntBucket.ONE,
        buckets.IntBucket.POW2,
        buckets.IntBucket.POW2_NEIGHBOR,
        buckets.IntBucket.SMALL,
        buckets.IntBucket.ZERO,
    )
    self.assertEqual(
        tuple(b.value for b in buckets.feasible_buckets_for_var(ui8_var)),
        ui8_expected,
    )
    for b in buckets.feasible_buckets_for_var(ui8_var):
      for _ in range(100):
        val = buckets.sample_concrete_value_from_bucket(ui8_var, b, rng)
        self.assertBetween(val, 0, 255)
        self.assertEqual(buckets.bucket_variable_value(ui8_var, val), b)

    max_ui64 = (1 << 64) - 1
    ui64_var = schema_lib.Variable(
        path='u64',
        kind=schema_lib.VariableKind.INTEGER,
        z3_expr=x,
        int_bounds=(0, max_ui64),
    )
    self.assertEqual(
        tuple(b.value for b in buckets.feasible_buckets_for_var(ui64_var)),
        ui8_expected,
    )
    ui64_large_b = buckets.Bucket(
        schema_lib.VariableKind.INTEGER, buckets.IntBucket.LARGE
    )
    ui64_large_draws = [
        buckets.sample_concrete_value_from_bucket(ui64_var, ui64_large_b, rng)
        for _ in range(2000)
    ]
    for val in ui64_large_draws:
      self.assertBetween(val, 17, max_ui64)
      self.assertEqual(
          buckets.bucket_variable_value(ui64_var, val), ui64_large_b
      )
    self.assertIn(max_ui64 - 1, ui64_large_draws)

    ui64_pow2_b = buckets.Bucket(
        schema_lib.VariableKind.INTEGER, buckets.IntBucket.POW2
    )
    self.assertIn(1 << 63, buckets.IntBucket.POW2.values(0, max_ui64))
    for _ in range(200):
      val = buckets.sample_concrete_value_from_bucket(
          ui64_var, ui64_pow2_b, rng
      )
      self.assertBetween(val, 2, max_ui64)
      self.assertEqual(
          buckets.bucket_variable_value(ui64_var, val), ui64_pow2_b
      )


if __name__ == '__main__':
  absltest.main()
