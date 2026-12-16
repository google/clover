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

"""Semantic bucket discretization and Z3 symbolic range constraints.

This module partitions continuous and large discrete variable domains into
compiler-meaningful equivalence classes (`IntBucket` and `FloatBucket`) wrapped
in a strongly-typed `Bucket(kind, value)` dataclass, and provides four core
operations used by `DiverseSampler`:

1. `feasible_buckets_for_var`: Lists statically feasible `Bucket`s for a schema
   `Variable`.
2. `sample_concrete_value_from_bucket`: Samples a concrete Python value inside a
   target `Bucket`.
3. `bucket_to_z3_constraint`: Translates a `Bucket` into a quantifier-free Z3
   constraint.
4. `bucket_variable_value`: Classifies a realized Python value back into its
   `Bucket`.
"""

import dataclasses
import enum
import fractions
import functools
import math
import random
from typing import Any

from clover import utils as clover_utils
from clover.sampler import schema as schema_lib
from clover.z3_emitter import z3_emitter_lib
import z3

# Integer bucket thresholds (`clover_utils.INT64_MIN` / `INT64_MAX` provide the
# shared 64-bit signed bounds).
# Number-theoretic window invariant (`_LARGE_PROBE_WINDOW = 4`): for positive
# integers >= 17 (`_LARGE_INT_MIN`), consecutive powers of two `2^k` (`k >= 4`)
# are spaced by at least 16, so `POW2 | POW2_NEIGHBOR` runs `[2^k - 1, 2^k,
# 2^k + 1]` have maximum consecutive length 3. Any 4 consecutive integers >= 17
# (and a fortiori `[lo, lo + 4]`) therefore contain at least one `LARGE` value.
# Lowering `_SMALL_INT_MAX` below 8 would break this invariant (`[1..5]` has 5).
_LARGE_INT_MIN = 17
_LARGE_PROBE_WINDOW = 4
_NEG_LARGE_INT_MAX = -17
_NEG_SMALL_INT_MAX = -2
_NEG_SMALL_INT_MIN = -16
_SMALL_INT_MAX = 16
_SMALL_INT_MIN = 2

# Tier 2 hint sampling bounds for multi-value `FloatBucket`s.
# Tier 1 `FloatBucket` Z3 predicates remain unbounded over (-inf, +inf), while
# Tier 2 hints sample rounded values in `[-64.0, 64.0]` so float attributes
# stay well-conditioned without extreme magnitudes dominating solver arithmetic.
_FLOAT_EPSILON = 1e-3
_FLOAT_ROUND_DIGITS = 4
_LARGE_FLOAT_CAP = 64.0
_NEG_FLOAT_FLOOR = -64.0

# Fallback candidate pool for unconstrained `STRING` variables without declared
# `enum_values`: covers the empty string, short identifiers, and common MLIR
# mode/padding literals while remaining dialect-neutral.
_DEFAULT_STRINGS = ('', 'a', 'b', 'same', 'test', 'valid')

# Tier 2 log-uniform mixture parameters for `LARGE`, `NEG_LARGE`, `POW2`, and
# `POW2_NEIGHBOR`. Realistic verifiers typically reject concrete hints above
# 2^16, causing Tier 2 relaxation to fall back to the bucket's lower edge and
# lose diversity. We therefore draw 85% of hints log-uniformly across the core
# octaves up to 2^16 (`_CORE_MAGNITUDE_BITS`), and 15% (`_WIDE_MAGNITUDE_PROB`)
# across higher octaves or exact type-edge values when the variable's range
# extends above 2^16.
_CORE_MAGNITUDE_BITS = 16
_MAX_BUCKET_REJECTION_TRIES = 32
_WIDE_MAGNITUDE_PROB = 0.15


class FloatBucket(enum.Enum):
  """Semantic equivalence class buckets for floating-point variables."""

  LARGE_POS = 'LARGE_POS'
  MINUS_ONE = 'MINUS_ONE'
  NEGATIVE = 'NEGATIVE'
  ONE = 'ONE'
  UNIT_FRAC = 'UNIT_FRAC'
  ZERO = 'ZERO'


class IntBucket(enum.Enum):
  """Semantic equivalence class buckets for integer and dimension variables."""

  DYNAMIC = 'DYNAMIC'
  LARGE = 'LARGE'
  MINUS_ONE = 'MINUS_ONE'
  NEG_LARGE = 'NEG_LARGE'
  NEG_SMALL = 'NEG_SMALL'
  ONE = 'ONE'
  POW2 = 'POW2'
  POW2_NEIGHBOR = 'POW2_NEIGHBOR'
  SMALL = 'SMALL'
  ZERO = 'ZERO'

  @classmethod
  def classify(cls, val: int | str) -> 'IntBucket':
    """Discretizes a scalar `int` (or `'?'` dynamic marker) into `IntBucket`."""
    if val == clover_utils.DYNAMIC_DIM_MARKER:
      return cls.DYNAMIC
    if isinstance(val, str):
      raise ValueError(
          f'Expected integer or {clover_utils.DYNAMIC_DIM_MARKER!r}, got'
          f' {val!r}'
      )
    int_val = int(val)
    if int_val in _INT_TO_SINGLETON_BUCKET:
      return _INT_TO_SINGLETON_BUCKET[int_val]
    if int_val < _NEG_SMALL_INT_MIN:
      return cls.NEG_LARGE
    if int_val <= _NEG_SMALL_INT_MAX:
      return cls.NEG_SMALL
    if (int_val & (int_val - 1)) == 0:
      return cls.POW2
    if ((int_val - 1) & (int_val - 2)) == 0 or ((int_val + 1) & int_val) == 0:
      return cls.POW2_NEIGHBOR
    return cls.SMALL if int_val <= _SMALL_INT_MAX else cls.LARGE

  def contains(self, val: int | str) -> bool:
    """Returns True if `val` belongs to this bucket."""
    return IntBucket.classify(val) == self

  def is_nonempty(self, low: int, high: int) -> bool:
    """Returns True if `self` contains at least one integer in `[low, high]`."""
    if (val := self.singleton_value) is not None:
      return self == IntBucket.DYNAMIC or low <= val <= high
    if low > high:
      return False
    match self:
      case IntBucket.LARGE:
        clamped_low = max(_LARGE_INT_MIN, low)
        probe_high = min(high, clamped_low + _LARGE_PROBE_WINDOW)
        return any(
            IntBucket.classify(val) == IntBucket.LARGE
            for val in range(clamped_low, probe_high + 1)
        )
      case IntBucket.NEG_LARGE:
        return low <= min(_NEG_LARGE_INT_MAX, high)
      case IntBucket.NEG_SMALL:
        return max(_NEG_SMALL_INT_MIN, low) <= min(_NEG_SMALL_INT_MAX, high)
      case IntBucket.POW2 | IntBucket.POW2_NEIGHBOR | IntBucket.SMALL:
        return bool(self.values(low, high))
      case _:
        raise ValueError(f'Unhandled IntBucket: {self}')

  def sample(self, low: int, high: int, rng: random.Random) -> int:
    """Samples a concrete integer inside `self` within `[low, high]`."""
    if not self.is_nonempty(low, high):
      raise ValueError(f'Bucket {self} is empty on [{low}, {high}]')
    if (val := self.singleton_value) is not None:
      return val
    match self:
      case IntBucket.LARGE:
        lo = max(_LARGE_INT_MIN, low)
        mag_max = high
        for _ in range(_MAX_BUCKET_REJECTION_TRIES):
          cand = _sample_magnitude_mixture(lo, mag_max, rng)
          if IntBucket.classify(cand) == IntBucket.LARGE:
            return cand
        for val in range(lo, min(mag_max, lo + _LARGE_PROBE_WINDOW) + 1):
          if IntBucket.classify(val) == IntBucket.LARGE:
            return val
        raise ValueError(f'No LARGE integer in [{low}, {high}]')
      case IntBucket.NEG_LARGE:
        # Every negative integer <= `_NEG_LARGE_INT_MAX` (-17), including
        # `clover_utils.INT64_MIN` (-(1 << 63)), belongs to `NEG_LARGE` (`POW2`
        # and `POW2_NEIGHBOR` apply only to positive magnitudes).
        hi = min(_NEG_LARGE_INT_MAX, high)
        lo = max(_LARGE_INT_MIN, -hi)
        return -_sample_magnitude_mixture(lo, -low, rng)
      case IntBucket.POW2 | IntBucket.POW2_NEIGHBOR:
        candidates = self.values(low, high)
        core_cap = 1 << _CORE_MAGNITUDE_BITS
        core = [v for v in candidates if abs(v) <= core_cap]
        wide = [v for v in candidates if abs(v) > core_cap]
        pool = (
            wide if _use_wide_magnitude(bool(core), bool(wide), rng) else core
        )
        return rng.choice(pool)
      case IntBucket.NEG_SMALL | IntBucket.SMALL:
        candidates = self.values(low, high)
        return rng.choice(candidates)
      case _:
        raise ValueError(f'Unhandled IntBucket: {self}')

  @property
  def singleton_value(self) -> int | None:
    """Returns the singleton integer value if this is a singleton bucket."""
    return _SINGLETON_INT_BUCKETS.get(self)

  def to_z3(self, expr: Any, low: int, high: int) -> z3.BoolRef:
    """Translates `self` into a bounded symbolic Z3 integer constraint."""
    if (val := self.singleton_value) is not None:
      return expr == z3.IntVal(val)
    match self:
      case IntBucket.LARGE:
        clamped_low = max(_LARGE_INT_MIN, low)
        excluded = [
            expr != val
            for val in (
                *_pow2_values(clamped_low, high),
                *_pow2_neighbor_values(clamped_low, high),
            )
        ]
        return z3.And(expr >= clamped_low, expr <= high, *excluded)
      case IntBucket.NEG_LARGE:
        return z3.And(expr >= low, expr <= min(_NEG_LARGE_INT_MAX, high))
      case IntBucket.NEG_SMALL:
        return z3.And(
            expr >= max(_NEG_SMALL_INT_MIN, low),
            expr <= min(_NEG_SMALL_INT_MAX, high),
        )
      case IntBucket.POW2 | IntBucket.POW2_NEIGHBOR | IntBucket.SMALL:
        return z3.Or(*[expr == val for val in self.values(low, high)])
      case _:
        raise ValueError(f'Unhandled IntBucket: {self}')

  def values(self, low: int, high: int) -> tuple[int, ...]:
    """Enumerates members in `[low, high]` for finite `IntBucket`s.

    Args:
      low: Inclusive lower bound of the integer range.
      high: Inclusive upper bound of the integer range.

    Returns:
      The ordered tuple of integers in `[low, high]` belonging to `self`.

    Raises:
      ValueError: If `self` is an unbounded bucket (`LARGE` or `NEG_LARGE`).
    """
    if (val := self.singleton_value) is not None:
      if self == IntBucket.DYNAMIC or low <= val <= high:
        return (val,)
      return ()
    if low > high:
      return ()
    match self:
      case IntBucket.NEG_SMALL:
        return tuple(
            range(
                max(_NEG_SMALL_INT_MIN, low), min(_NEG_SMALL_INT_MAX, high) + 1
            )
        )
      case IntBucket.POW2:
        return _pow2_values(low, high)
      case IntBucket.POW2_NEIGHBOR:
        return _pow2_neighbor_values(low, high)
      case IntBucket.SMALL:
        return tuple(
            val
            for val in range(
                max(_SMALL_INT_MIN, low), min(_SMALL_INT_MAX, high) + 1
            )
            if IntBucket.classify(val) == IntBucket.SMALL
        )
      case IntBucket.LARGE | IntBucket.NEG_LARGE:
        raise ValueError(f'Cannot enumerate unbounded IntBucket: {self}')
      case _:
        raise ValueError(f'Unhandled IntBucket: {self}')


# Inclusive `(low, high)` Tier 2 sampling ranges for multi-value `FloatBucket`s.
_FLOAT_BUCKET_RANGES: dict[FloatBucket, tuple[float, float]] = {
    FloatBucket.LARGE_POS: (1.0 + _FLOAT_EPSILON, _LARGE_FLOAT_CAP),
    FloatBucket.NEGATIVE: (_NEG_FLOAT_FLOOR, -_FLOAT_EPSILON),
    FloatBucket.UNIT_FRAC: (_FLOAT_EPSILON, 1.0 - _FLOAT_EPSILON),
}

# Exact 1-to-1 floating-point buckets and their inverse value lookup.
_SINGLETON_FLOAT_BUCKETS: dict[FloatBucket, float] = {
    FloatBucket.MINUS_ONE: -1.0,
    FloatBucket.ONE: 1.0,
    FloatBucket.ZERO: 0.0,
}
_FLOAT_TO_SINGLETON_BUCKET: dict[float, FloatBucket] = {
    val: bucket for bucket, val in _SINGLETON_FLOAT_BUCKETS.items()
}

# Exact 1-to-1 integer buckets. `_INT_TO_SINGLETON_BUCKET` intentionally
# excludes `IntBucket.DYNAMIC` because `DYNAMIC_DIM == -(1 << 63)` collides with
# signed 64-bit `clover_utils.INT64_MIN` (`IntBucket.NEG_LARGE`); dynamic
# extents are disambiguated by `VariableKind.TENSOR_DIM` in
# `bucket_variable_value` (or via `DYNAMIC_DIM_MARKER` `'?'`).
_SINGLETON_INT_BUCKETS: dict[IntBucket, int] = {
    IntBucket.DYNAMIC: clover_utils.DYNAMIC_DIM,
    IntBucket.MINUS_ONE: -1,
    IntBucket.ONE: 1,
    IntBucket.ZERO: 0,
}
_INT_TO_SINGLETON_BUCKET: dict[int, IntBucket] = {
    val: bucket
    for bucket, val in _SINGLETON_INT_BUCKETS.items()
    if bucket != IntBucket.DYNAMIC
}

_MULTI_VALUE_INT_BUCKETS: frozenset[IntBucket] = frozenset(
    ib for ib in IntBucket if ib not in _SINGLETON_INT_BUCKETS
)

MULTI_VALUE_BUCKETS: frozenset[FloatBucket | IntBucket] = (
    _MULTI_VALUE_INT_BUCKETS | frozenset(_FLOAT_BUCKET_RANGES)
)


@dataclasses.dataclass(frozen=True)
class Bucket:
  """Strongly-typed semantic equivalence class bucket for a schema `Variable`.

  Attributes:
    kind: The scalar `schema_lib.VariableKind` of the bucketed variable.
    value: The typed bucket identifier within `kind`: - `bool` for `BOOL`,
      `OPTIONAL_IS_SOME`, and `TENSOR_IS_RANKED`. - `FloatBucket` for `FLOAT`. -
      `IntBucket` for `INTEGER` and `TENSOR_DIM`. - `int` for `SEQUENCE_LEN` and
      `TENSOR_RANK`. - `str` for `ENUM`, `STRING`, and `TENSOR_ELEM_TYPE`.
  """

  kind: schema_lib.VariableKind
  value: bool | FloatBucket | IntBucket | int | str

  @property
  def is_multi_value(self) -> bool:
    """Returns True if this bucket spans multiple concrete numerical values."""
    return self.value in MULTI_VALUE_BUCKETS

  @property
  def is_true_gate(self) -> bool:
    """Returns True if this bucket is an active (`True`) boolean gate."""
    return isinstance(self.value, bool) and self.value


def _effective_int_bounds(
    var: schema_lib.Variable,
    min_dim: int | None,
    max_dim: int | None,
) -> tuple[int, int]:
  """Returns `(low, high)` bounds for `var`, applying `min_dim`/`max_dim`."""
  low, high = var.int_bounds or (clover_utils.INT64_MIN, clover_utils.INT64_MAX)
  if var.kind == schema_lib.VariableKind.TENSOR_DIM:
    low = max(low, min_dim) if min_dim is not None else low
    high = min(high, max_dim) if max_dim is not None else high
  return (low, high)


def _float_bucket_to_z3(expr: Any, bucket: FloatBucket) -> z3.BoolRef:
  """Translates a `FloatBucket` into a symbolic Z3 `Real` constraint."""
  if bucket in _SINGLETON_FLOAT_BUCKETS:
    return expr == z3.RealVal(_SINGLETON_FLOAT_BUCKETS[bucket])
  match bucket:
    case FloatBucket.LARGE_POS:
      return expr > z3.RealVal(1.0)
    case FloatBucket.NEGATIVE:
      return z3.And(expr < z3.RealVal(0.0), expr != z3.RealVal(-1.0))
    case FloatBucket.UNIT_FRAC:
      return z3.And(expr > z3.RealVal(0.0), expr < z3.RealVal(1.0))
    case _:
      raise ValueError(f'Unhandled FloatBucket: {bucket}')


@functools.lru_cache(maxsize=64)
def _pow2_neighbor_values(low: int, high: int) -> tuple[int, ...]:
  """Returns `2^k - 1` and `2^k + 1` (`POW2_NEIGHBOR`) in `[low, high]`."""
  if high < _SMALL_INT_MIN or low > high:
    return ()
  cands: set[int] = set()
  for p in _pow2_values(low - 1, high + 1):
    for cand in (p - 1, p + 1):
      if low <= cand <= high and IntBucket.POW2_NEIGHBOR.contains(cand):
        cands.add(cand)
  return tuple(sorted(cands))


@functools.lru_cache(maxsize=64)
def _pow2_values(low: int, high: int) -> tuple[int, ...]:
  """Returns powers of two `2^k` (`k >= 1`) in `[low, high]`."""
  if high < _SMALL_INT_MIN or low > high:
    return ()
  vals: list[int] = []
  k = 1
  while (val := 1 << k) <= high:
    if val >= low:
      vals.append(val)
    k += 1
  return tuple(vals)


def _sample_float_bucket(bucket: FloatBucket, rng: random.Random) -> float:
  """Samples a concrete float inside `bucket` using `rng`."""
  if bucket in _SINGLETON_FLOAT_BUCKETS:
    return _SINGLETON_FLOAT_BUCKETS[bucket]
  low, high = _FLOAT_BUCKET_RANGES[bucket]
  sampled = round(rng.uniform(low, high), _FLOAT_ROUND_DIGITS)
  if bucket == FloatBucket.NEGATIVE and sampled == -1.0:
    return -1.0 - _FLOAT_EPSILON
  return sampled


def _sample_magnitude_mixture(lo: int, mag_max: int, rng: random.Random) -> int:
  """Samples a positive integer in `[lo, mag_max]` via core/wide mixture."""
  max_bits = mag_max.bit_length()
  core_min_bits = lo.bit_length()
  core_max_bits = min(_CORE_MAGNITUDE_BITS, max_bits)
  has_core = core_min_bits <= core_max_bits
  has_wide = max_bits > _CORE_MAGNITUDE_BITS
  if _use_wide_magnitude(has_core, has_wide, rng):
    if rng.random() < 0.5:
      b = rng.randint(max(core_min_bits, _CORE_MAGNITUDE_BITS + 1), max_bits)
      return rng.randint(max(lo, 1 << (b - 1)), min(mag_max, (1 << b) - 1))
    return rng.choice((max(lo, mag_max - 1), mag_max))
  b = rng.randint(core_min_bits, core_max_bits)
  return rng.randint(max(lo, 1 << (b - 1)), min(mag_max, (1 << b) - 1))


def _use_wide_magnitude(
    has_core: bool, has_wide: bool, rng: random.Random
) -> bool:
  """Returns True if a Tier 2 draw should use the wide (> 2^16) band."""
  if not has_wide:
    return False
  if not has_core:
    return True
  return rng.random() < _WIDE_MAGNITUDE_PROB


def bucket_float(val: float | fractions.Fraction) -> FloatBucket:
  """Discretizes a finite real number into its semantic `FloatBucket`."""
  frac = getattr(
      val, 'fraction', val if isinstance(val, fractions.Fraction) else None
  )
  if isinstance(frac, fractions.Fraction):
    if frac == 0:
      return FloatBucket.ZERO
    if frac == 1:
      return FloatBucket.ONE
    if frac == -1:
      return FloatBucket.MINUS_ONE
    if 0 < frac < 1:
      return FloatBucket.UNIT_FRAC
    return FloatBucket.LARGE_POS if frac > 1 else FloatBucket.NEGATIVE
  float_val = float(val)
  if not math.isfinite(float_val):
    raise ValueError(f'Expected finite float, got {val!r}')
  if float_val in _FLOAT_TO_SINGLETON_BUCKET:
    return _FLOAT_TO_SINGLETON_BUCKET[float_val]
  if 0.0 < float_val < 1.0:
    return FloatBucket.UNIT_FRAC
  return FloatBucket.LARGE_POS if float_val > 1.0 else FloatBucket.NEGATIVE


def bucket_to_z3_constraint(
    gen: z3_emitter_lib.Z3InputGenerator,
    var: schema_lib.Variable,
    bucket: Bucket,
    *,
    min_dim: int | None = None,
    max_dim: int | None = None,
) -> z3.BoolRef:
  """Translates `bucket` for `var` into a guarded Z3 constraint."""
  match var.kind:
    case (
        schema_lib.VariableKind.BOOL
        | schema_lib.VariableKind.OPTIONAL_IS_SOME
        | schema_lib.VariableKind.TENSOR_IS_RANKED
    ):
      if not isinstance(bucket.value, bool):
        raise ValueError(f'Expected bool bucket for {var.path}: {bucket}')
      body = var.z3_expr == z3.BoolVal(bucket.value)
    case (
        schema_lib.VariableKind.ENUM | schema_lib.VariableKind.TENSOR_ELEM_TYPE
    ):
      return schema_lib.variable_value_to_z3(gen, var, str(bucket.value))
    case schema_lib.VariableKind.FLOAT:
      if not isinstance(bucket.value, FloatBucket):
        raise ValueError(f'Expected FloatBucket for {var.path}: {bucket}')
      body = _float_bucket_to_z3(var.z3_expr, bucket.value)
    case schema_lib.VariableKind.INTEGER | schema_lib.VariableKind.TENSOR_DIM:
      if not isinstance(bucket.value, IntBucket):
        raise ValueError(f'Expected IntBucket for {var.path}: {bucket}')
      low, high = _effective_int_bounds(var, min_dim, max_dim)
      body = bucket.value.to_z3(var.z3_expr, low, high)
    case (
        schema_lib.VariableKind.SEQUENCE_LEN
        | schema_lib.VariableKind.TENSOR_RANK
    ):
      if not isinstance(bucket.value, int) or isinstance(bucket.value, bool):
        raise ValueError(f'Expected int rank/length bucket: {bucket}')
      body = var.z3_expr == z3.IntVal(bucket.value)
    case schema_lib.VariableKind.STRING:
      body = var.z3_expr == z3.StringVal(str(bucket.value))
    case _:
      raise ValueError(f'Unhandled VariableKind: {var.kind}')
  return z3.Implies(z3.And(*var.guards), body) if var.guards else body


def bucket_variable_value(var: schema_lib.Variable, val: Any) -> Bucket:
  """Maps an active variable's concrete value into its `Bucket`."""
  match var.kind:
    case (
        schema_lib.VariableKind.BOOL
        | schema_lib.VariableKind.OPTIONAL_IS_SOME
        | schema_lib.VariableKind.TENSOR_IS_RANKED
    ):
      return Bucket(var.kind, bool(val))
    case schema_lib.VariableKind.ENUM | schema_lib.VariableKind.STRING:
      return Bucket(var.kind, str(val))
    case schema_lib.VariableKind.TENSOR_ELEM_TYPE:
      return Bucket(
          var.kind, schema_lib.canonicalize_element_type_str(str(val))
      )
    case schema_lib.VariableKind.FLOAT:
      return Bucket(var.kind, bucket_float(val))
    case schema_lib.VariableKind.INTEGER:
      return Bucket(var.kind, IntBucket.classify(int(val)))
    case (
        schema_lib.VariableKind.SEQUENCE_LEN
        | schema_lib.VariableKind.TENSOR_RANK
    ):
      return Bucket(var.kind, int(val))
    case schema_lib.VariableKind.TENSOR_DIM:
      if val in (clover_utils.DYNAMIC_DIM, clover_utils.DYNAMIC_DIM_MARKER):
        return Bucket(var.kind, IntBucket.DYNAMIC)
      return Bucket(var.kind, IntBucket.classify(int(val)))
    case _:
      raise ValueError(f'Unhandled VariableKind: {var.kind}')


def feasible_buckets_for_var(
    var: schema_lib.Variable,
    *,
    static_shapes_only: bool = False,
    min_dim: int | None = None,
    max_dim: int | None = None,
) -> tuple[Bucket, ...]:
  """Returns the ordered tuple of statically feasible `Bucket`s for `var`."""
  match var.kind:
    case (
        schema_lib.VariableKind.BOOL | schema_lib.VariableKind.OPTIONAL_IS_SOME
    ):
      return (Bucket(var.kind, False), Bucket(var.kind, True))
    case (
        schema_lib.VariableKind.ENUM | schema_lib.VariableKind.TENSOR_ELEM_TYPE
    ):
      return tuple(Bucket(var.kind, val) for val in var.enum_values or ())
    case schema_lib.VariableKind.FLOAT:
      return tuple(Bucket(var.kind, fb) for fb in FloatBucket)
    case schema_lib.VariableKind.INTEGER | schema_lib.VariableKind.TENSOR_DIM:
      low, high = _effective_int_bounds(var, min_dim, max_dim)
      candidates = [
          Bucket(var.kind, ib)
          for ib in IntBucket
          if ib != IntBucket.DYNAMIC and ib.is_nonempty(low, high)
      ]
      if (
          var.kind == schema_lib.VariableKind.TENSOR_DIM
          and not static_shapes_only
      ):
        return (Bucket(var.kind, IntBucket.DYNAMIC), *candidates)
      return tuple(candidates)
    case (
        schema_lib.VariableKind.SEQUENCE_LEN
        | schema_lib.VariableKind.TENSOR_RANK
    ):
      default_high = (
          schema_lib.DEFAULT_MAX_SEQ_LEN
          if var.kind == schema_lib.VariableKind.SEQUENCE_LEN
          else schema_lib.DEFAULT_MAX_RANK
      )
      low, high = var.int_bounds or (0, default_high)
      return tuple(Bucket(var.kind, k) for k in range(max(0, low), high + 1))
    case schema_lib.VariableKind.STRING:
      return tuple(
          Bucket(var.kind, s) for s in var.enum_values or _DEFAULT_STRINGS
      )
    case schema_lib.VariableKind.TENSOR_IS_RANKED:
      if static_shapes_only:
        return (Bucket(var.kind, True),)
      return (Bucket(var.kind, False), Bucket(var.kind, True))
    case _:
      raise ValueError(f'Unhandled VariableKind: {var.kind}')


def sample_concrete_value_from_bucket(
    var: schema_lib.Variable,
    bucket: Bucket,
    rng: random.Random,
    *,
    min_dim: int | None = None,
    max_dim: int | None = None,
) -> Any:
  """Samples a concrete Python value inside `bucket` for `var` using `rng`."""
  match var.kind:
    case (
        schema_lib.VariableKind.BOOL
        | schema_lib.VariableKind.OPTIONAL_IS_SOME
        | schema_lib.VariableKind.TENSOR_IS_RANKED
    ):
      if not isinstance(bucket.value, bool):
        raise ValueError(f'Expected bool bucket for {var.path}: {bucket}')
      return bucket.value
    case (
        schema_lib.VariableKind.ENUM
        | schema_lib.VariableKind.STRING
        | schema_lib.VariableKind.TENSOR_ELEM_TYPE
    ):
      return str(bucket.value)
    case schema_lib.VariableKind.FLOAT:
      if not isinstance(bucket.value, FloatBucket):
        raise ValueError(f'Expected FloatBucket for {var.path}: {bucket}')
      return _sample_float_bucket(bucket.value, rng)
    case schema_lib.VariableKind.INTEGER | schema_lib.VariableKind.TENSOR_DIM:
      if not isinstance(bucket.value, IntBucket):
        raise ValueError(f'Expected IntBucket for {var.path}: {bucket}')
      low, high = _effective_int_bounds(var, min_dim, max_dim)
      return bucket.value.sample(low, high, rng)
    case (
        schema_lib.VariableKind.SEQUENCE_LEN
        | schema_lib.VariableKind.TENSOR_RANK
    ):
      if not isinstance(bucket.value, int) or isinstance(bucket.value, bool):
        raise ValueError(f'Expected int rank/length bucket: {bucket}')
      return bucket.value
    case _:
      raise ValueError(f'Unhandled VariableKind: {var.kind}')
