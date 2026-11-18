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

"""Diversity metrics for evaluating Clover input sample suites."""

import collections
from collections.abc import Mapping, Sequence
import dataclasses
import itertools
import math
from typing import Any

from clover.sampler import buckets
from clover.sampler import schema as schema_lib


@dataclasses.dataclass(frozen=True)
class DiversityReport:
  """Summary of structural, cell, pairwise, and entropy diversity metrics.

  Note on gating and scaling:
    - `mean_entropy_bits` averages unweighted Shannon entropy over variables
      active in at least 2 samples. Activating constrained optional or ranked
      subtrees whose child variables are fixed by verifier equations adds
      zero-entropy children to the denominator and can therefore lower the
      unweighted mean despite strictly broader structural coverage.
    - `pairwise_coverage` counts distinct active `((var_i, bucket_i), (var_j,
      bucket_j))` pairs, which scales quadratically (`O(k^2)`) with the number
      of simultaneously active variables (such as tensor rank or list length).
    Compare both metrics across runs sharing the same schema and rank/sequence
    bounds rather than across configurations with different `max_rank`,
    `max_seq_len`, or `static_shapes_only` settings.

  Attributes:
    op_name: Name of the verified Clover operation.
    num_samples: Total number of assignments evaluated in the suite.
    distinct_cells: Number of unique full active `cell_signature`s.
    distinct_structs: Number of unique coarse `structural_signature`s.
    pairwise_coverage: Total distinct active `t=2` variable-bucket pairs seen.
    mean_entropy_bits: Unweighted mean Shannon entropy (in bits) across
      variables active in `>= 2` samples (`0.0` when none qualify).
  """

  op_name: str
  num_samples: int
  distinct_cells: int
  distinct_structs: int
  pairwise_coverage: int
  mean_entropy_bits: float


def cell_signature(
    schema: schema_lib.OpSchema, assignment: Mapping[str, Any]
) -> tuple[tuple[str, buckets.Bucket], ...]:
  """Returns ordered `(path, Bucket)` pairs for active variables."""
  return tuple(
      (var.path, buckets.bucket_variable_value(var, val))
      for var in schema.variables
      if (val := assignment.get(var.path)) is not None
      and not schema_lib.is_structural_gate_inactive(var, assignment)
  )


def compute_diversity_report(
    schema: schema_lib.OpSchema,
    assignments: Sequence[Mapping[str, Any]],
) -> DiversityReport:
  """Computes all diversity metrics for `assignments` under `schema`."""
  return DiversityReport(
      op_name=schema.op_name,
      num_samples=len(assignments),
      distinct_cells=distinct_cell_count(schema, assignments),
      distinct_structs=distinct_struct_count(schema, assignments),
      pairwise_coverage=pairwise_coverage_count(schema, assignments),
      mean_entropy_bits=mean_variable_entropy_bits(schema, assignments),
  )


def distinct_cell_count(
    schema: schema_lib.OpSchema,
    assignments: Sequence[Mapping[str, Any]],
) -> int:
  """Returns the number of unique `cell_signature`s across `assignments`."""
  return len({cell_signature(schema, a) for a in assignments})


def distinct_struct_count(
    schema: schema_lib.OpSchema,
    assignments: Sequence[Mapping[str, Any]],
) -> int:
  """Returns the number of unique `structural_signature`s in `assignments`."""
  return len({structural_signature(schema, a) for a in assignments})


def mean_variable_entropy_bits(
    schema: schema_lib.OpSchema,
    assignments: Sequence[Mapping[str, Any]],
) -> float:
  """Returns mean Shannon entropy (bits) across variables with >=2 samples."""
  entropies = variable_entropy_bits(schema, assignments)
  return sum(entropies.values()) / len(entropies) if entropies else 0.0


def pairwise_coverage_count(
    schema: schema_lib.OpSchema,
    assignments: Sequence[Mapping[str, Any]],
) -> int:
  """Returns total distinct `t=2` variable-bucket pairs across `assignments`."""
  covered: set[
      tuple[tuple[str, buckets.Bucket], tuple[str, buckets.Bucket]]
  ] = set()
  for assignment in assignments:
    covered.update(sample_pairwise_buckets(cell_signature(schema, assignment)))
  return len(covered)


def sample_pairwise_buckets(
    cell_sig: Sequence[tuple[str, buckets.Bucket]],
) -> list[tuple[tuple[str, buckets.Bucket], tuple[str, buckets.Bucket]]]:
  """Returns all `(cell_sig[i], cell_sig[j])` pairs for `0 <= i < j < k`."""
  return list(itertools.combinations(cell_sig, 2))


def structural_signature(
    schema: schema_lib.OpSchema, assignment: Mapping[str, Any]
) -> tuple[tuple[str, buckets.Bucket | str], ...]:
  """Projects `assignment` onto its coarse structural topology signature."""
  sig: list[tuple[str, buckets.Bucket | str]] = []
  for var in schema.variables:
    val = assignment.get(var.path)
    if val is None or schema_lib.is_structural_gate_inactive(var, assignment):
      continue
    bucket = buckets.bucket_variable_value(var, val)
    match var.kind:
      case (
          schema_lib.VariableKind.BOOL
          | schema_lib.VariableKind.ENUM
          | schema_lib.VariableKind.OPTIONAL_IS_SOME
          | schema_lib.VariableKind.SEQUENCE_LEN
          | schema_lib.VariableKind.STRING
          | schema_lib.VariableKind.TENSOR_ELEM_TYPE
          | schema_lib.VariableKind.TENSOR_IS_RANKED
          | schema_lib.VariableKind.TENSOR_RANK
      ):
        sig.append((var.path, bucket))
      case schema_lib.VariableKind.TENSOR_DIM:
        dim_mode = (
            'DYNAMIC' if bucket.value == buckets.IntBucket.DYNAMIC else 'STATIC'
        )
        sig.append((var.path, dim_mode))
      case schema_lib.VariableKind.FLOAT | schema_lib.VariableKind.INTEGER:
        continue
      case _:
        raise ValueError(f'Unhandled VariableKind: {var.kind}')
  return tuple(sig)


def variable_entropy_bits(
    schema: schema_lib.OpSchema,
    assignments: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
  """Computes per-variable Shannon entropy in bits for variables active >=2x."""
  by_var: dict[str, list[buckets.Bucket]] = {
      var.path: [] for var in schema.variables
  }
  for assignment in assignments:
    for path, bucket in cell_signature(schema, assignment):
      by_var[path].append(bucket)
  entropies: dict[str, float] = {}
  for path, var_buckets in by_var.items():
    if (n := len(var_buckets)) >= 2:
      counts = collections.Counter(var_buckets).values()
      h = -sum((c / n) * math.log2(c / n) for c in counts)
      entropies[path] = 0.0 if len(counts) <= 1 else h
  return entropies
