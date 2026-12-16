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

"""Unit tests for the coverage-guided two-tier unsat-core valid sampler."""

import collections
import json
from typing import Any, cast
import unittest.mock

from absl.testing import absltest
from clover import types as clover_types
from clover import utils as clover_utils
from clover.sampler import buckets
from clover.sampler import metrics
from clover.sampler import sampler
from clover.sampler import sampler_engine
from clover.sampler import sampler_test_lib
from clover.sampler import schema as schema_lib
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3

_NO_ARGS_IR = """
module {
  "clover.declare_struct"() {
    sym_name = "test.NoArgsOp", members = []
  } : () -> ()
  func.func @verify_test.NoArgsOp(%arg0: !clover.typeref<test.NoArgsOp>)
      attributes {clover_base_op = "test.NoArgsOp"} {
    func.return
  }
}
"""

_SINGLE_BOOL_IR = """
module {
  "clover.declare_struct"() {sym_name = "test.SingleBoolOp", members = [
    {name = "flag", type = i1}
  ]} : () -> ()
  func.func @verify_test.SingleBoolOp(%arg0: !clover.typeref<test.SingleBoolOp>)
      attributes {clover_base_op = "test.SingleBoolOp"} {
    func.return
  }
}
"""

_UNSAT_OP_IR = """
module {
  "clover.declare_struct"() {sym_name = "test.UnsatOp", members = [
    {name = "x", type = si64}
  ]} : () -> ()
  func.func @verify_test.UnsatOp(%arg0: !clover.typeref<test.UnsatOp>)
      attributes {clover_base_op = "test.UnsatOp"} {
    %msg = "clover.literal"() {value = "err"} : () -> !clover.string
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c5 = "clover.literal"() {value = 5 : si64} : () -> si64
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"}
        : (!clover.typeref<test.UnsatOp>) -> si64
    %gt5 = "clover.compare"(%x, %c5) {pred = 4 : i32} : (si64, si64) -> i1
    %lt0 = "clover.compare"(%x, %c0) {pred = 2 : i32} : (si64, si64) -> i1
    "clover.assert_"(%gt5, %msg) : (i1, !clover.string) -> ()
    "clover.assert_"(%lt0, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""


class SamplerTest(z3_emitter_test_lib.Z3EmitterTestBase):
  """Tests validity, two-tier unsat-core repair, diversity, and JSONL output."""

  def _make_gen(self) -> z3_emitter_lib.Z3InputGenerator:
    """Creates a fresh `Z3InputGenerator` for `test.CoupledPoolOp`."""
    module = ir.Module.parse(sampler_test_lib.COUPLED_POOL_IR, context=self.ctx)
    return z3_emitter_lib.Z3InputGenerator(module, 'test.CoupledPoolOp')

  def _naive_model_blocking_report(
      self, num_samples: int, config: sampler.SamplerConfig
  ) -> metrics.DiversityReport:
    """Runs baseline Z3 model blocking without coverage-guided prefixes."""
    gen = self._make_gen()
    sc = schema_lib.build_schema(
        gen, max_rank=config.max_rank, max_seq_len=config.max_seq_len
    )
    schema_lib.add_domain_axioms(
        gen,
        sc,
        static_shapes_only=config.static_shapes_only,
        min_dim=config.min_dim,
        max_dim=config.max_dim,
    )
    assignments = []
    for _ in range(num_samples):
      self.assertEqual(gen.solver.check(), z3.sat)
      flat = schema_lib.extract_flat_assignment(gen, sc, gen.solver.model())
      assignments.append(flat)
      clauses = schema_lib.assignment_to_z3_constraints(gen, sc, flat)
      gen.solver.add(z3.Or(*[z3.Not(c) for c in clauses]))
    return metrics.compute_diversity_report(sc, assignments)

  def test_batch_drop_tier2_hints_after_repeated_repairs(self):
    """Verifies batch-dropping coupled Tier 2 hints reduces solver checks."""
    bounds = {'len(x.shape)': 5, 'max(x.shape)': 64}

    def count_solver_checks(batch_threshold: int) -> int:
      module = ir.Module.parse(
          sampler_test_lib.COUPLED_DIMS_IR, context=self.ctx
      )
      gen = z3_emitter_lib.Z3InputGenerator(
          module, 'test.CoupledDimsOp', bounds=bounds
      )
      cfg = sampler.SamplerConfig(
          max_dim=64,
          max_rank=5,
          min_dim=17,
          seed=42,
          static_shapes_only=True,
      )
      ds = sampler.DiverseSampler(gen, config=cfg)
      check_calls = 0
      orig_check = gen.solver.check

      def spy_check(*args, **kwargs):
        nonlocal check_calls
        check_calls += 1
        return orig_check(*args, **kwargs)

      gen.solver.check = spy_check
      decisions = [
          (
              ds.schema.by_path['x.is_ranked'],
              buckets.Bucket(schema_lib.VariableKind.TENSOR_IS_RANKED, True),
              True,
          ),
          (
              ds.schema.by_path['len(x.shape)'],
              buckets.Bucket(schema_lib.VariableKind.TENSOR_RANK, 5),
              5,
          ),
          (
              ds.schema.by_path['x.element_type'],
              buckets.Bucket(schema_lib.VariableKind.TENSOR_ELEM_TYPE, 'f32'),
              'f32',
          ),
      ]
      for i in range(5):
        decisions.append((
            ds.schema.by_path[f'x.shape[{i}]'],
            buckets.Bucket(
                schema_lib.VariableKind.TENSOR_DIM, buckets.IntBucket.LARGE
            ),
            20,
        ))
      with unittest.mock.patch.object(
          sampler_engine, '_BATCH_T2_DROP_AFTER_REPAIRS', batch_threshold
      ):
        outcome = ds._engine.complete_prefix(decisions)
      self.assertIsNotNone(outcome.model)
      self.assertEqual(outcome.base_status, z3.sat)
      return check_calls

    default_checks = count_solver_checks(
        sampler_engine._BATCH_T2_DROP_AFTER_REPAIRS
    )
    self.assertLessEqual(
        default_checks, sampler_engine._BATCH_T2_DROP_AFTER_REPAIRS + 2
    )
    large_thresh_checks = count_solver_checks(100)
    self.assertGreater(large_thresh_checks, default_checks)

  def test_config_and_num_samples_validation(self):
    """Verifies SamplerConfig and num_samples reject invalid parameters."""
    invalid_cases = (
        (
            'allowed_elem_types=()',
            lambda: sampler.SamplerConfig(allowed_elem_types=()),
        ),
        (
            'allowed_elem_types=wildcard_int',
            lambda: sampler.SamplerConfig(
                allowed_elem_types=(clover_types.IntegerType(),)
            ),
        ),
        (
            'allowed_elem_types=wildcard_float',
            lambda: sampler.SamplerConfig(
                allowed_elem_types=(clover_types.FloatType(None),)
            ),
        ),
        (
            'allowed_elem_types=non_element_type',
            lambda: sampler.SamplerConfig(
                allowed_elem_types=(cast(Any, clover_types.StringType()),)
            ),
        ),
        (
            'allowed_elem_types=raw_str',
            lambda: sampler.SamplerConfig(
                allowed_elem_types=(cast(Any, 'f32'),)
            ),
        ),
        (
            'guard_check_rlimit<0',
            lambda: sampler.SamplerConfig(guard_check_rlimit=-1),
        ),
        (
            'guard_check_timeout_ms<0',
            lambda: sampler.SamplerConfig(guard_check_timeout_ms=-10),
        ),
        (
            'max_attempts_multiplier=0',
            lambda: sampler.SamplerConfig(max_attempts_multiplier=0),
        ),
        (
            'max_attempts_multiplier<0',
            lambda: sampler.SamplerConfig(max_attempts_multiplier=-2),
        ),
        ('max_dim<0', lambda: sampler.SamplerConfig(max_dim=-1)),
        ('max_rank<0', lambda: sampler.SamplerConfig(max_rank=-1)),
        (
            'max_relax_steps<0',
            lambda: sampler.SamplerConfig(max_relax_steps=-1),
        ),
        ('max_seq_len<0', lambda: sampler.SamplerConfig(max_seq_len=-1)),
        ('max_tensor_size=0', lambda: sampler.SamplerConfig(max_tensor_size=0)),
        (
            'max_tensor_size<0',
            lambda: sampler.SamplerConfig(max_tensor_size=-8),
        ),
        ('min_dim<0', lambda: sampler.SamplerConfig(min_dim=-1)),
        (
            'min_dim>max_dim',
            lambda: sampler.SamplerConfig(min_dim=32, max_dim=16),
        ),
        ('solver_rlimit<0', lambda: sampler.SamplerConfig(solver_rlimit=-1)),
        (
            'solver_timeout_ms<0',
            lambda: sampler.SamplerConfig(solver_timeout_ms=-5),
        ),
    )
    for case_name, make_cfg in invalid_cases:
      with self.subTest(case=case_name):
        with self.assertRaises(ValueError):
          make_cfg()

    # Valid boundary configurations construct cleanly (0 disables Z3 rlimit /
    # wall-clock timeout).
    valid_cfg = sampler.SamplerConfig(
        guard_check_rlimit=0,
        guard_check_timeout_ms=0,
        max_attempts_multiplier=1,
        max_dim=0,
        max_rank=0,
        max_relax_steps=0,
        max_seq_len=0,
        max_tensor_size=1,
        min_dim=0,
        solver_rlimit=0,
        solver_timeout_ms=0,
    )
    self.assertEqual(valid_cfg.solver_rlimit, 0)

    # Negative num_samples or min_attempts raises ValueError; 0 returns empty.
    with self.assertRaises(ValueError):
      sampler_engine.compute_attempt_budget(-1, sampler.SamplerConfig())
    with self.assertRaises(ValueError):
      sampler_engine.compute_attempt_budget(
          1, sampler.SamplerConfig(), min_attempts=-1
      )
    ds = sampler.DiverseSampler(self._make_gen())
    with self.assertRaises(ValueError):
      ds.sample_suite(-1)
    empty_suite = ds.sample_suite(0)
    self.assertEmpty(empty_suite.results)
    self.assertEqual(empty_suite.num_attempted, 0)

  def test_default_max_dim_and_flag_resolution(self):
    """Verifies default max_dim behavior and CLI flag resolution."""
    # 1. SamplerConfig().max_dim defaults to DEFAULT_MAX_DIM (1024).
    cfg = sampler.SamplerConfig()
    self.assertEqual(cfg.max_dim, schema_lib.DEFAULT_MAX_DIM)
    self.assertEqual(cfg.max_dim, 1024)

    # 2. Sampling with default max_dim produces no static TENSOR_DIM > 1024.
    gen = self._make_gen()
    sc = schema_lib.build_schema(gen)
    dim_var = sc.by_path['lhs.shape[0]']
    large_b = buckets.Bucket(
        schema_lib.VariableKind.TENSOR_DIM, buckets.IntBucket.LARGE
    )
    c_default = buckets.bucket_to_z3_constraint(
        gen, dim_var, large_b, max_dim=cfg.max_dim
    )
    self.assertEqual(
        gen.solver.check(c_default, *dim_var.guards, dim_var.z3_expr == 5000),
        z3.unsat,
    )

    suite = sampler.load_and_sample_op(
        sampler_test_lib.COUPLED_POOL_IR,
        'test.CoupledPoolOp',
        10,
        config=sampler.SamplerConfig(seed=42, static_shapes_only=True),
    )
    self.assertNotEmpty(suite.results)
    for res in suite.results:
      for path, val in res.flat_assignment.items():
        if '.shape[' in path and isinstance(val, int):
          self.assertLessEqual(val, 1024)

    # 3. With max_dim=None, LARGE TENSOR_DIM variable is SAT with x == 5000.
    c = buckets.bucket_to_z3_constraint(gen, dim_var, large_b, max_dim=None)
    self.assertEqual(
        gen.solver.check(c, *dim_var.guards, dim_var.z3_expr == 5000), z3.sat
    )

    # 4. resolve_max_dim maps <= 0 and None to None, and positive to self.
    self.assertIsNone(sampler.resolve_max_dim(None))
    self.assertIsNone(sampler.resolve_max_dim(0))
    self.assertIsNone(sampler.resolve_max_dim(-1))
    self.assertIsNone(sampler.resolve_max_dim(-100))
    self.assertEqual(sampler.resolve_max_dim(512), 512)
    self.assertEqual(sampler.resolve_max_dim(2048), 2048)

  def test_diverse_pool_op_covers_ranked_unranked_dynamic_and_enums(self):
    """`DiverseSampler` covers ranked/unranked, `?`, and all `pad` enums."""
    opt_shape = '!clover.optional<!clover.list<si64>>'
    opt_pad = '!clover.optional<!clover.list<i32>>'
    ir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "f32"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "i8"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_enum"() {{
        sym_name = "Padding",
        values = ["SAME", "VALID", "CUSTOM"]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = {opt_shape}}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.DiversePoolOp",
        members = [
          {{name = "input", type = !clover.typeref<tensor>}},
          {{name = "kernel_x", type = i32}},
          {{name = "pad", type = !clover.typeref<Padding>}},
          {{name = "padding_amount", type = {opt_pad}}},
          {{name = "stride_x", type = i32}}
        ]
      }} : () -> ()
      func.func @verify_test.DiversePoolOp(
          %arg0: !clover.typeref<test.DiversePoolOp>
      ) attributes {{clover_base_op = "test.DiversePoolOp"}} {{
        %msg = "clover.literal"() {{value = "err"}} : () -> !clover.string
        %c1_i32 = "clover.literal"() {{value = 1 : i32}} : () -> i32
        %kx = "clover.get_instance_member"(%arg0) {{member_name = "kernel_x"}}
            : (!clover.typeref<test.DiversePoolOp>) -> i32
        %sx = "clover.get_instance_member"(%arg0) {{member_name = "stride_x"}}
            : (!clover.typeref<test.DiversePoolOp>) -> i32
        %kx_pos = "clover.compare"(%kx, %c1_i32) {{pred = 5 : i32}}
            : (i32, i32) -> i1
        %sx_pos = "clover.compare"(%sx, %c1_i32) {{pred = 5 : i32}}
            : (i32, i32) -> i1
        "clover.assert_"(%kx_pos, %msg) : (i1, !clover.string) -> ()
        "clover.assert_"(%sx_pos, %msg) : (i1, !clover.string) -> ()

        %pad = "clover.get_instance_member"(%arg0) {{member_name = "pad"}}
            : (!clover.typeref<test.DiversePoolOp>) -> !clover.typeref<Padding>
        %pad_meta = "clover.get_global_symbol"() {{name = @Padding}}
            : () -> !clover.clover_type<TYPE_META>
        %custom_val = "clover.get_scoped_member"(%pad_meta)
            {{member_name = "CUSTOM"}}
            : (!clover.clover_type<TYPE_META>) -> !clover.typeref<Padding>
        %is_custom = "clover.compare"(%pad, %custom_val) {{pred = 0 : i32}}
            : (!clover.typeref<Padding>, !clover.typeref<Padding>) -> i1

        %pad_amt_opt = "clover.get_instance_member"(%arg0)
            {{member_name = "padding_amount"}}
            : (!clover.typeref<test.DiversePoolOp>) -> {opt_pad}
        %none_pad = "clover.literal"() {{value = unit}} : () -> {opt_pad}
        %has_pad_amt = "clover.compare"(%pad_amt_opt, %none_pad)
            {{pred = 1 : i32}} : ({opt_pad}, {opt_pad}) -> i1
        %pad_match = "clover.compare"(%is_custom, %has_pad_amt)
            {{pred = 0 : i32}} : (i1, i1) -> i1
        "clover.assert_"(%pad_match, %msg) : (i1, !clover.string) -> ()

        "scf.if"(%has_pad_amt) ({{
          %pad_amt = "clover.get_instance_member"(%arg0)
              {{member_name = "padding_amount"}}
              : (!clover.typeref<test.DiversePoolOp>) -> !clover.list<i32>
          %len_pad = "clover.call"(%pad_amt) {{callee = @len}}
              : (!clover.list<i32>) -> si64
          %c2_si64 = "clover.literal"() {{value = 2 : si64}} : () -> si64
          %len_ok = "clover.compare"(%len_pad, %c2_si64) {{pred = 0 : i32}}
              : (si64, si64) -> i1
          "clover.assert_"(%len_ok, %msg) : (i1, !clover.string) -> ()
          "scf.yield"() : () -> ()
        }}, {{
          "scf.yield"() : () -> ()
        }}) : (i1) -> ()
        func.return
      }}
    }}
    """
    bounds = {
        'kernel_x': 8,
        'len(input.shape)': 4,
        'max(input.shape)': 16,
        'max(padding_amount)': 4,
        'stride_x': 8,
    }
    cfg = sampler.SamplerConfig(max_dim=16, max_rank=4, max_seq_len=2, seed=42)
    suite = sampler.load_and_sample_op(
        ir_text, 'test.DiversePoolOp', 10, config=cfg, bounds=bounds
    )
    self.assertLen(suite.results, 10)
    flats = [r.flat_assignment for r in suite.results]
    self.assertEqual({f['input.is_ranked'] for f in flats}, {False, True})
    has_dyn = False
    for f in flats:
      if any(
          f.get(f'input.shape[{i}]') == clover_utils.DYNAMIC_DIM
          for i in range(4)
      ):
        has_dyn = True
        break
    self.assertTrue(has_dyn)
    self.assertEqual({f['pad'] for f in flats}, {'SAME', 'VALID', 'CUSTOM'})
    self.assertGreaterEqual(len({f['kernel_x'] for f in flats}), 2)
    self.assertGreaterEqual(len({f['stride_x'] for f in flats}), 2)
    for f in flats:
      if f['pad'] == 'CUSTOM':
        self.assertEqual(f['padding_amount.is_some'], True)
        self.assertEqual(f['len(padding_amount)'], 2)
      else:
        self.assertEqual(f['padding_amount.is_some'], False)

  def test_diverse_sampler_beats_naive_z3_model_blocking(self):
    """Verifies strictly higher pairwise coverage and entropy than naive Z3."""
    cfg = sampler.SamplerConfig(
        max_dim=64, max_rank=3, max_seq_len=2, min_dim=2, seed=42
    )
    suite = sampler.sample_op(self._make_gen(), 12, config=cfg)
    naive = self._naive_model_blocking_report(12, cfg)
    div = suite.diversity_report
    self.assertEqual(div.num_samples, 12)
    self.assertGreaterEqual(div.distinct_cells, naive.distinct_cells)
    self.assertGreater(div.pairwise_coverage, naive.pairwise_coverage)
    self.assertGreater(div.mean_entropy_bits, naive.mean_entropy_bits)

  def test_early_termination_on_unsat_and_exhausted_domains(self):
    """Verifies sample_suite breaks immediately when base solver hits unsat."""
    cfg = sampler.SamplerConfig(max_attempts_multiplier=4, seed=42)

    # 1. Unsatisfiable op stops on attempt 1 rather than burning all 40 tries.
    unsat_suite = sampler.load_and_sample_op(
        _UNSAT_OP_IR, 'test.UnsatOp', num_samples=10, config=cfg
    )
    self.assertEmpty(unsat_suite.results)
    self.assertEqual(unsat_suite.num_attempted, 1)

    # 2. 2-valued bool op requested for 10 samples yields {False, True} and
    # terminates on the 3rd attempt once both assignments are blocked.
    bool_suite = sampler.load_and_sample_op(
        _SINGLE_BOOL_IR, 'test.SingleBoolOp', num_samples=10, config=cfg
    )
    self.assertLen(bool_suite.results, 2)
    self.assertEqual(
        {r.flat_assignment['flag'] for r in bool_suite.results},
        {False, True},
    )
    self.assertEqual(bool_suite.num_attempted, 3)

  def test_guard_check_memoization_and_timeout_restore(self):
    """Verifies guard check memoization and solver timeout restoration."""
    cfg = sampler.SamplerConfig(
        guard_check_timeout_ms=150,
        max_dim=64,
        max_rank=2,
        max_seq_len=2,
        min_dim=2,
        seed=11,
        solver_timeout_ms=1500,
    )
    gen = self._make_gen()
    ds = sampler.DiverseSampler(gen, config=cfg)

    # 1. Spy on solver.set to track timeouts set during sampling.
    orig_set = gen.solver.set
    current_timeout = cfg.solver_timeout_ms
    set_calls: list[int] = []

    def spy_set(*args, **kwargs):
      nonlocal current_timeout
      if len(args) == 2 and args[0] == 'timeout':
        current_timeout = args[1]
        set_calls.append(args[1])
      elif 'timeout' in kwargs:
        current_timeout = kwargs['timeout']
        set_calls.append(kwargs['timeout'])
      return orig_set(*args, **kwargs)

    gen.solver.set = spy_set

    # 2. Spy on SamplingEngine._is_bucket_guard_unsat and solver.check.
    orig_check = gen.solver.check
    active_guard_check: tuple[str, buckets.Bucket] | None = None
    executed_guard_checks: collections.Counter[tuple[str, buckets.Bucket]] = (
        collections.Counter()
    )
    attempted_guard_checks: collections.Counter[tuple[str, buckets.Bucket]] = (
        collections.Counter()
    )

    orig_is_guard_unsat = ds._engine._is_bucket_guard_unsat

    def spy_is_bucket_guard_unsat(var, bucket, last_t1):
      nonlocal active_guard_check
      key = (var.path, bucket)
      attempted_guard_checks[key] += 1
      active_guard_check = key
      try:
        return orig_is_guard_unsat(var, bucket, last_t1)
      finally:
        active_guard_check = None

    ds._engine._is_bucket_guard_unsat = spy_is_bucket_guard_unsat

    def spy_check(*args, **kwargs):
      if current_timeout == cfg.guard_check_timeout_ms:
        self.assertIsNotNone(active_guard_check)
        executed_guard_checks[active_guard_check] += 1
      return orig_check(*args, **kwargs)

    gen.solver.check = spy_check

    # 3. Sample 10 inputs on CoupledPoolOp.
    suite = ds.sample_suite(10)
    self.assertLen(suite.results, 10)

    # a. Memoization: Guard checks executed at least once overall and at most
    # once per (var.path, bucket).
    self.assertNotEmpty(executed_guard_checks)
    self.assertTrue(
        any(count > 1 for count in attempted_guard_checks.values()),
        msg='Expected at least one (var, bucket) to be attempted > 1 times.',
    )
    self.assertTrue(
        all(count <= 1 for count in executed_guard_checks.values()),
        msg=(
            'Expected <= 1 execution per (var, bucket): '
            f'{executed_guard_checks}'
        ),
    )

    # b. Timeout restore: solver_timeout_ms was restored after each guard check
    # and remains in effect after sampling.
    self.assertEqual(current_timeout, cfg.solver_timeout_ms)
    self.assertIn(cfg.guard_check_timeout_ms, set_calls)

    # Verify timeout restoration and memoization when check returns unknown.
    dummy_var = ds.schema.by_path['lhs.element_type']
    dummy_bucket = buckets.Bucket(schema_lib.VariableKind.ENUM, 'UNKNOWN_PROBE')
    dummy_t1 = z3.Bool('dummy_t1_probe')

    def mock_check_unknown(*args, **kwargs):
      return z3.unknown

    gen.solver.check = mock_check_unknown
    is_unsat = ds._engine._is_bucket_guard_unsat(
        dummy_var, dummy_bucket, dummy_t1
    )
    self.assertFalse(is_unsat)
    self.assertEqual(current_timeout, cfg.solver_timeout_ms)
    self.assertIn(
        (dummy_var.path, dummy_bucket), ds._engine._non_unsat_guard_checks
    )

    # Verify timeout restoration when solver.check raises an exception.
    def mock_check_raises(*args, **kwargs):
      raise RuntimeError('Simulated solver failure')

    gen.solver.check = mock_check_raises
    exc_bucket = buckets.Bucket(schema_lib.VariableKind.ENUM, 'EXC_PROBE')
    with self.assertRaises(RuntimeError):
      ds._engine._is_bucket_guard_unsat(dummy_var, exc_bucket, dummy_t1)
    self.assertEqual(current_timeout, cfg.solver_timeout_ms)

  def test_large_bucket_reaches_high_verifier_thresholds(self):
    """Verifies log-uniform `LARGE` and Tier-2 relaxation hit high bounds."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "f32"} : () -> ()
      "clover.declare_struct"() {sym_name = "test.ThresholdOp", members = [
        {name = "tile_bytes", type = si64},
        {name = "relu_cap", type = f32}
      ]} : () -> ()
      func.func @verify_test.ThresholdOp(
          %arg0: !clover.typeref<test.ThresholdOp>)
          attributes {clover_base_op = "test.ThresholdOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %tb = "clover.get_instance_member"(%arg0) {member_name = "tile_bytes"}
            : (!clover.typeref<test.ThresholdOp>) -> si64
        %rc = "clover.get_instance_member"(%arg0) {member_name = "relu_cap"}
            : (!clover.typeref<test.ThresholdOp>) -> f32
        %c_sram = "clover.literal"() {value = 1000000 : si64} : () -> si64
        %c_relu6 = "clover.literal"() {value = 6.0 : f32} : () -> f32
        %tb_ok = "clover.compare"(%tb, %c_sram) {pred = 5 : i32}
            : (si64, si64) -> i1
        %rc_ok = "clover.compare"(%rc, %c_relu6) {pred = 5 : i32}
            : (f32, f32) -> i1
        "clover.assert_"(%tb_ok, %msg) : (i1, !clover.string) -> ()
        "clover.assert_"(%rc_ok, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    for cfg in (
        sampler.SamplerConfig(seed=42),
        sampler.SamplerConfig(max_dim=16, seed=42),
    ):
      suite = sampler.load_and_sample_op(
          ir_text, 'test.ThresholdOp', 10, config=cfg
      )
      self.assertLen(suite.results, 10)
      tiles = {r.flat_assignment['tile_bytes'] for r in suite.results}
      self.assertTrue(all(t >= 1000000 for t in tiles))
      self.assertTrue(
          all(r.flat_assignment['relu_cap'] >= 6.0 for r in suite.results)
      )
      self.assertGreaterEqual(len(tiles), 3)

  def test_load_and_sample_op_and_jsonl_roundtrip(self):
    """Verifies `load_and_sample_op` and `results_to_jsonl` serialization."""
    cfg = sampler.SamplerConfig(
        max_dim=32,
        max_rank=2,
        max_seq_len=2,
        min_dim=2,
        seed=7,
        static_shapes_only=True,
    )
    suite = sampler.load_and_sample_op(
        sampler_test_lib.COUPLED_POOL_IR, 'test.CoupledPoolOp', 6, config=cfg
    )
    self.assertEqual(suite.op_name, 'test.CoupledPoolOp')
    self.assertLen(suite.results, 6)
    lines = sampler.results_to_jsonl(suite).splitlines()
    self.assertLen(lines, 6)
    for line, res in zip(lines, suite.results, strict=True):
      parsed = json.loads(line)
      self.assertEqual(parsed['op_name'], 'test.CoupledPoolOp')
      self.assertEqual(parsed['num_repairs'], res.num_repairs)
      self.assertEqual(parsed['flat_assignment']['lhs.is_ranked'], True)
      self.assertIn('lhs', parsed['sample'])

  def test_non_cancel_z3_exception_propagates(self):
    """Verifies non-cancel/rlimit Z3Exceptions propagate from solver checks."""
    gen = self._make_gen()
    gen.solver.check = unittest.mock.MagicMock(
        side_effect=z3.Z3Exception('sort mismatch')
    )
    ds = sampler.DiverseSampler(gen)

    # 1. Propagates from complete_prefix via sample_suite.
    with self.assertRaisesRegex(z3.Z3Exception, 'sort mismatch'):
      ds.sample_suite(1)

    # 2. Propagates from _is_bucket_guard_unsat.
    dummy_var = ds.schema.by_path['lhs.element_type']
    dummy_bucket = buckets.Bucket(schema_lib.VariableKind.ENUM, 'SORT_MISMATCH')
    dummy_t1 = z3.Bool('dummy_t1_mismatch')
    with self.assertRaisesRegex(z3.Z3Exception, 'sort mismatch'):
      ds._engine._is_bucket_guard_unsat(dummy_var, dummy_bucket, dummy_t1)

  def test_optional_tensor_mask_op_covers_present_and_absent(self):
    """`DiverseSampler` covers `mask=None` and 2D `mask` on `test.MaskOp`."""
    opt_shape = '!clover.optional<!clover.list<si64>>'
    opt_tensor = '!clover.optional<!clover.typeref<tensor>>'
    ir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "f32"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = {opt_shape}}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.MaskOp",
        members = [
          {{name = "input", type = !clover.typeref<tensor>}},
          {{name = "mask", type = {opt_tensor}}}
        ]
      }} : () -> ()
      func.func @verify_test.MaskOp(%arg0: !clover.typeref<test.MaskOp>)
          attributes {{clover_base_op = "test.MaskOp"}} {{
        %msg = "clover.literal"() {{value = "err"}} : () -> !clover.string
        %c1 = "clover.literal"() {{value = 1 : si64}} : () -> si64
        %c2 = "clover.literal"() {{value = 2 : si64}} : () -> si64
        %inp = "clover.get_instance_member"(%arg0) {{member_name = "input"}}
            : (!clover.typeref<test.MaskOp>) -> !clover.typeref<tensor>
        %inp_sh = "clover.get_instance_member"(%inp) {{member_name = "shape"}}
            : (!clover.typeref<tensor>) -> {opt_shape}
        %none_sh = "clover.literal"() {{value = unit}} : () -> {opt_shape}
        %inp_rk = "clover.compare"(%inp_sh, %none_sh) {{pred = 1 : i32}}
            : ({opt_shape}, {opt_shape}) -> i1
        "clover.assert_"(%inp_rk, %msg) : (i1, !clover.string) -> ()
        %inp_list = "clover.get_instance_member"(%inp) {{member_name = "shape"}}
            : (!clover.typeref<tensor>) -> !clover.list<si64>
        %inp_len = "clover.call"(%inp_list) {{callee = @len}}
            : (!clover.list<si64>) -> si64
        %inp_1d = "clover.compare"(%inp_len, %c1) {{pred = 0 : i32}}
            : (si64, si64) -> i1
        "clover.assert_"(%inp_1d, %msg) : (i1, !clover.string) -> ()

        %mask_opt = "clover.get_instance_member"(%arg0) {{member_name = "mask"}}
            : (!clover.typeref<test.MaskOp>) -> {opt_tensor}
        %none_t = "clover.literal"() {{value = unit}} : () -> {opt_tensor}
        %has_mask = "clover.compare"(%mask_opt, %none_t) {{pred = 1 : i32}}
            : ({opt_tensor}, {opt_tensor}) -> i1
        "scf.if"(%has_mask) ({{
          %mask = "clover.get_instance_member"(%arg0) {{member_name = "mask"}}
              : (!clover.typeref<test.MaskOp>) -> !clover.typeref<tensor>
          %m_sh = "clover.get_instance_member"(%mask) {{member_name = "shape"}}
              : (!clover.typeref<tensor>) -> {opt_shape}
          %m_rk = "clover.compare"(%m_sh, %none_sh) {{pred = 1 : i32}}
              : ({opt_shape}, {opt_shape}) -> i1
          "clover.assert_"(%m_rk, %msg) : (i1, !clover.string) -> ()
          %m_list = "clover.get_instance_member"(%mask)
              {{member_name = "shape"}}
              : (!clover.typeref<tensor>) -> !clover.list<si64>
          %m_len = "clover.call"(%m_list) {{callee = @len}}
              : (!clover.list<si64>) -> si64
          %m_2d = "clover.compare"(%m_len, %c2) {{pred = 0 : i32}}
              : (si64, si64) -> i1
          "clover.assert_"(%m_2d, %msg) : (i1, !clover.string) -> ()
          "scf.yield"() : () -> ()
        }}, {{
          "scf.yield"() : () -> ()
        }}) : (i1) -> ()
        func.return
      }}
    }}
    """
    cfg = sampler.SamplerConfig(max_dim=16, max_rank=3, seed=42)
    suite = sampler.load_and_sample_op(ir_text, 'test.MaskOp', 6, config=cfg)
    self.assertLen(suite.results, 6)
    flats = [r.flat_assignment for r in suite.results]
    self.assertEqual({f['mask.is_some'] for f in flats}, {False, True})
    for res in suite.results:
      self.assertEqual(res.flat_assignment['len(input.shape)'], 1)
      if res.flat_assignment['mask.is_some']:
        self.assertEqual(res.flat_assignment['mask.is_ranked'], True)
        self.assertEqual(res.flat_assignment['len(mask.shape)'], 2)
        self.assertLen(res.sample['mask']['tensor']['shape'], 2)
      else:
        self.assertIsNone(res.sample['mask'])

  def test_realized_counts_separated_from_relaxed_penalties(self):
    """Verifies relaxed Tier 1 penalties do not trigger ranked bias early."""
    gen = self._make_gen()
    ds = sampler.DiverseSampler(gen, config=sampler.SamplerConfig(seed=3))
    eng = ds._engine
    lhs_rk = ds.schema.by_path['lhs.is_ranked']
    out_rk = ds.schema.by_path['output.is_ranked']
    rk_false = buckets.Bucket(schema_lib.VariableKind.TENSOR_IS_RANKED, False)
    rk_true = buckets.Bucket(schema_lib.VariableKind.TENSOR_IS_RANKED, True)

    # Conflict: output.is_ranked=True followed by lhs.is_ranked=False violates
    # `lhs.is_ranked == output.is_ranked`, dropping `lhs.is_ranked=False`.
    outcome = eng.complete_prefix([
        (out_rk, rk_true, True),
        (lhs_rk, rk_false, False),
    ])
    self.assertIsNotNone(outcome.model)
    self.assertEqual(eng._relaxed_penalties[('lhs.is_ranked', rk_false)], 1)
    self.assertEqual(eng._realized_counts[('lhs.is_ranked', rk_false)], 0)

    # With _realized_counts == 0, _choose_bucket must NOT short-circuit to
    # rk_true via _RANKED_BIAS_PROB even if RNG draws 0.0; instead `chosen`
    # unseen-pair scoring decides cleanly, and `rk_false` penalized by 1 gets
    # lower inverse-frequency weight than unpenalized `rk_true`.
    eng._relaxed_penalties[('lhs.is_ranked', rk_true)] = 5
    with unittest.mock.patch.object(eng._rng, 'random', return_value=0.0):
      chosen_b = eng._choose_bucket(lhs_rk, [rk_false, rk_true], chosen=[])
    self.assertEqual(chosen_b, rk_false)

    # Verify record_model(block_in_solver=False) is observation-pure on solver
    # while incrementing _realized_counts.
    assertions_before = len(gen.solver.assertions())
    rec = eng.record_model(
        outcome.model, outcome.num_repairs, block_in_solver=False
    )
    self.assertIsNotNone(rec)
    self.assertLen(gen.solver.assertions(), assertions_before)
    self.assertGreaterEqual(eng._realized_counts[('lhs.is_ranked', rk_true)], 1)

  def test_same_seed_determinism_on_repair_heavy_op(self):
    """Verifies DiverseSampler is deterministic given the same seed."""
    bounds = {'len(x.shape)': 5, 'max(x.shape)': 64}
    cfg = sampler.SamplerConfig(
        max_dim=64,
        max_rank=5,
        min_dim=17,
        seed=42,
        static_shapes_only=True,
    )

    def _sample_once():
      module = ir.Module.parse(
          sampler_test_lib.COUPLED_DIMS_IR, context=self.ctx
      )
      gen = z3_emitter_lib.Z3InputGenerator(
          module, 'test.CoupledDimsOp', bounds=bounds
      )
      ds = sampler.DiverseSampler(gen, config=cfg)
      return ds.sample_suite(3)

    suite1 = _sample_once()
    suite2 = _sample_once()

    self.assertNotEmpty(suite1.results)
    self.assertTrue(any(r.num_repairs > 0 for r in suite1.results))
    self.assertEqual(suite1.num_attempted, suite2.num_attempted)
    self.assertEqual(
        [r.num_repairs for r in suite1.results],
        [r.num_repairs for r in suite2.results],
    )
    self.assertEqual(
        [r.flat_assignment for r in suite1.results],
        [r.flat_assignment for r in suite2.results],
    )
    self.assertEqual(
        [r.sample for r in suite1.results],
        [r.sample for r in suite2.results],
    )

  def test_64bit_seed_is_accepted_and_preserves_high_bits(self):
    """Verifies DiverseSampler accepts 64-bit seeds and keeps upper entropy."""
    bounds = {'len(x.shape)': 5, 'max(x.shape)': 64}
    wide_seed_a = (1 << 62) + 12345
    wide_seed_b = (2 << 62) + 12345

    def _make_sampler(seed: int) -> sampler.DiverseSampler:
      module = ir.Module.parse(
          sampler_test_lib.COUPLED_DIMS_IR, context=self.ctx
      )
      gen = z3_emitter_lib.Z3InputGenerator(
          module, 'test.CoupledDimsOp', bounds=bounds
      )
      cfg = sampler.SamplerConfig(
          max_dim=64,
          max_rank=5,
          min_dim=17,
          seed=seed,
          static_shapes_only=True,
      )
      return sampler.DiverseSampler(gen, config=cfg)

    with unittest.mock.patch.object(
        z3_utils, 'set_random_seed', wraps=z3_utils.set_random_seed
    ) as spy_set_random_seed:
      ds_a1 = _make_sampler(wide_seed_a)
      ds_a2 = _make_sampler(wide_seed_a)
      ds_b = _make_sampler(wide_seed_b)

    self.assertEqual(
        [call.args[1] for call in spy_set_random_seed.call_args_list],
        [wide_seed_a, wide_seed_a, wide_seed_b],
    )

    # Full 64-bit seed drives the sampler PRNG without 32-bit truncation.
    draws_a1 = [ds_a1._engine._rng.random() for _ in range(4)]
    draws_a2 = [ds_a2._engine._rng.random() for _ in range(4)]
    draws_b = [ds_b._engine._rng.random() for _ in range(4)]
    self.assertEqual(draws_a1, draws_a2)
    self.assertNotEqual(draws_a1, draws_b)
    suite = ds_a1.sample_suite(2)
    self.assertLen(suite.results, 2)

  def test_set_rlimit_disables_nra_under_production_defaults(self):
    """Verifies all SamplingEngine rlimit updates use z3_utils.set_rlimit."""
    # Restore production default (Z3EmitterTestBase sets global nra=False).
    z3.set_param('smt.arith.nl.nra', True)
    self.addCleanup(z3.set_param, 'smt.arith.nl.nra', False)

    def _install_set_spy(solver):
      pairs: list[tuple[str, int | bool]] = []
      orig_set = solver.set

      def record_set(*args, **kwargs):
        if len(args) == 2:
          pairs.append((args[0], args[1]))
        return orig_set(*args, **kwargs)

      solver.set = record_set
      return pairs

    for rlimit_val in (sampler.DEFAULT_SOLVER_RLIMIT, 0):
      with self.subTest(solver_rlimit=rlimit_val):
        gen = self._make_gen()
        set_pairs = _install_set_spy(gen.solver)
        cfg = sampler.SamplerConfig(
            guard_check_rlimit=0 if rlimit_val == 0 else 500_000,
            max_dim=32,
            max_rank=3,
            max_seq_len=2,
            max_tensor_size=64,
            min_dim=1,
            seed=11,
            solver_rlimit=rlimit_val,
        )
        with unittest.mock.patch.object(
            z3_utils, 'set_rlimit', wraps=z3_utils.set_rlimit
        ) as spy_set_rlimit:
          suite = sampler.DiverseSampler(gen, config=cfg).sample_suite(4)
        self.assertLen(suite.results, 4)
        self.assertGreaterEqual(spy_set_rlimit.call_count, 5)
        rlimit_indices = [
            i for i, (k, _) in enumerate(set_pairs) if k == 'rlimit'
        ]
        self.assertLen(rlimit_indices, spy_set_rlimit.call_count)
        for idx in rlimit_indices:
          self.assertEqual(set_pairs[idx + 1], ('smt.arith.nl.nra', False))

  def test_solver_rlimits_go_through_set_rlimit(self):
    """Every sampler rlimit keeps the solver out of nlsat."""
    gen = self._make_gen()
    cfg = sampler.SamplerConfig(
        guard_check_rlimit=123_456,
        max_rank=2,
        max_seq_len=2,
        solver_rlimit=654_321,
    )
    with unittest.mock.patch.object(
        sampler_engine.z3_utils,
        'set_rlimit',
        wraps=sampler_engine.z3_utils.set_rlimit,
    ) as mock_set_rlimit:
      ds = sampler.DiverseSampler(gen, config=cfg)
      ds.sample_suite(2)
    self.assertNotEmpty(mock_set_rlimit.call_args_list)
    for call in mock_set_rlimit.call_args_list:
      self.assertIs(call.args[0], gen.solver)
      self.assertIn(call.args[1], (123_456, 654_321))
    self.assertIn(
        unittest.mock.call(gen.solver, 654_321), mock_set_rlimit.call_args_list
    )

  def test_tiny_solver_rlimit_triggers_resource_limit_exceeded(self):
    """Verifies tiny solver_rlimit triggers Z3 resource limit exhaustion."""
    gen = self._make_gen()
    cfg = sampler.SamplerConfig(
        guard_check_timeout_ms=600_000,
        max_dim=64,
        max_rank=2,
        max_seq_len=2,
        min_dim=2,
        solver_rlimit=1,
        solver_timeout_ms=600_000,
    )
    ds = sampler.DiverseSampler(gen, config=cfg)
    suite = ds.sample_suite(2)
    self.assertEmpty(suite.results)
    # Z3 returns 'canceled' when check(*assumptions) encounters rlimit
    # exhaustion in this environment. The large wall-clock timeouts (600_000 ms)
    # ensure this status unambiguously stems from rlimit exhaustion rather than
    # a wall-clock timeout.
    self.assertEqual(gen.solver.reason_unknown(), 'canceled')

    # Direct check on solver without assumptions with rlimit=1 reports
    # 'max. resource limit exceeded'.
    direct_gen = self._make_gen()
    direct_gen.solver.set('timeout', 600_000)
    z3_utils.set_rlimit(direct_gen.solver, 1)
    self.assertEqual(direct_gen.solver.check(), z3.unknown)
    self.assertEqual(
        direct_gen.solver.reason_unknown(), 'max. resource limit exceeded'
    )

    # Verify monkeypatched Z3Exception cancellation, rlimit, and sequence
    # unfolding variants are treated as unknown.
    for cancel_exc in (
        z3.Z3Exception(b'canceled'),
        z3.Z3Exception('max. resource limit exceeded'),
        z3.Z3Exception(b'reached max unfolding'),
    ):
      mock_gen = self._make_gen()
      mock_gen.solver.check = unittest.mock.MagicMock(side_effect=cancel_exc)
      mock_ds = sampler.DiverseSampler(mock_gen)
      self.assertEmpty(mock_ds.sample_suite(1).results)
      dummy_var = mock_ds.schema.by_path['lhs.element_type']
      dummy_bucket = buckets.Bucket(schema_lib.VariableKind.ENUM, 'MOCK_CANCEL')
      dummy_t1 = z3.Bool('dummy_t1_cancel')
      self.assertFalse(
          mock_ds._engine._is_bucket_guard_unsat(
              dummy_var, dummy_bucket, dummy_t1
          )
      )

  def test_validity_two_tier_relaxation_and_singleton_cache(self):
    """Verifies verifier validity, coupled repairs, and singleton pruning."""
    cfg = sampler.SamplerConfig(
        max_dim=64, max_rank=2, max_seq_len=2, min_dim=2, seed=11
    )
    ds = sampler.DiverseSampler(self._make_gen(), config=cfg)
    suite = ds.sample_suite(10)
    self.assertLen(suite.results, 10)
    self.assertGreaterEqual(suite.num_attempted, 10)
    self.assertTrue(any(r.num_repairs > 0 for r in suite.results))
    self.assertNotIn(
        buckets.Bucket(schema_lib.VariableKind.ENUM, 'INVALID_MODE'),
        ds._engine._feasible_buckets['pad'],
    )
    self.assertNotIn(
        buckets.Bucket(schema_lib.VariableKind.TENSOR_RANK, 0),
        ds._engine._feasible_buckets['len(lhs.shape)'],
    )
    ranked_buckets = [
        buckets.Bucket(schema_lib.VariableKind.TENSOR_IS_RANKED, False),
        buckets.Bucket(schema_lib.VariableKind.TENSOR_IS_RANKED, True),
    ]
    self.assertEqual(
        ds._engine._feasible_buckets['rhs.is_ranked'], ranked_buckets
    )
    self.assertEqual(
        ds._engine._feasible_buckets['output.is_ranked'], ranked_buckets
    )

    verify_gen = self._make_gen()
    verify_sc = schema_lib.build_schema(verify_gen, max_rank=2, max_seq_len=2)
    for res in suite.results:
      flat = res.flat_assignment
      self.assertNotEqual(flat['pad'], 'INVALID_MODE')
      self.assertEqual(flat['lhs.element_type'], flat['rhs.element_type'])
      self.assertEqual(flat['lhs.element_type'], flat['output.element_type'])
      if flat['lhs.is_ranked']:
        self.assertEqual(
            flat['output.shape[0]'], flat['lhs.shape[0]'] // flat['stride']
        )
      clauses = schema_lib.assignment_to_z3_constraints(
          verify_gen, verify_sc, flat
      )
      self.assertEqual(verify_gen.solver.check(*clauses), z3.sat)

  def test_within_tier_variable_shuffling_avoids_declaration_order_bias(self):
    """Verifies within-tier shuffling while preserving causal tier ordering."""
    cfg = sampler.SamplerConfig(
        max_dim=64,
        max_rank=2,
        max_seq_len=2,
        min_dim=2,
        seed=19,
        static_shapes_only=True,
    )
    ds = sampler.DiverseSampler(self._make_gen(), config=cfg)
    first_elem_vars: set[str] = set()
    first_leaf_vars: set[str] = set()
    for _ in range(24):
      prefix = ds._engine.propose_prefix()
      paths = [var.path for var, _, _ in prefix]
      tiers = [sampler_engine.causal_tier(var.kind) for var, _, _ in prefix]
      self.assertEqual(tiers, sorted(tiers))
      elem_order = [
          p
          for p in paths
          if p in (
              'lhs.element_type',
              'rhs.element_type',
              'output.element_type',
          )
      ]
      first_elem_vars.add(elem_order[0])
      if 'axis' in paths and 'stride' in paths:
        leaf_order = [p for p in paths if p in ('axis', 'stride')]
        first_leaf_vars.add(leaf_order[0])
    self.assertGreaterEqual(len(first_elem_vars), 2)
    self.assertEqual(first_leaf_vars, {'axis', 'stride'})

  def test_zero_variable_op_blocks_empty_assignment_and_stops(self):
    """Verifies 0-variable ops emit 1 sample, block False, and stop cleanly."""
    cfg = sampler.SamplerConfig(max_attempts_multiplier=4, seed=42)
    suite = sampler.load_and_sample_op(
        _NO_ARGS_IR, 'test.NoArgsOp', num_samples=10, config=cfg
    )
    self.assertLen(suite.results, 1)
    self.assertEqual(suite.results[0].op_name, 'test.NoArgsOp')
    self.assertEqual(suite.results[0].flat_assignment, {})
    self.assertEqual(suite.results[0].sample, {})
    self.assertEqual(suite.num_attempted, 2)

  def test_sample_one_pinned_matches_and_preserves_unpinned_diversity(self):
    """Verifies pinned sampling enforces pins, including undeclared dtypes."""
    cfg = sampler.SamplerConfig(
        allowed_elem_types=(
            clover_types.FloatType(clover_types.FloatFormat.BF16),
            clover_types.FloatType(clover_types.FloatFormat.F16),
            clover_types.FloatType(clover_types.FloatFormat.F32),
            clover_types.IntegerType(32),
            clover_types.IntegerType(8, signed=False),
        ),
        max_dim=64,
        max_rank=3,
        max_seq_len=3,
        min_dim=2,
        seed=7,
        static_shapes_only=True,
    )
    ds = sampler.DiverseSampler(self._make_gen(), config=cfg)
    pins = {
        'lhs.is_ranked': True,
        'len(lhs.shape)': 2,
        'lhs.shape[0]': 12,
        'lhs.shape[1]': 8,
        'lhs.element_type': 'bf16',
    }
    results = []
    for _ in range(12):
      res = ds.sample_one(
          pinned=pins, block_in_solver=False, allow_duplicate=True
      )
      self.assertIsNotNone(res)
      results.append(res)

    for res in results:
      flat = res.flat_assignment
      self.assertTrue(flat['lhs.is_ranked'])
      self.assertEqual(flat['len(lhs.shape)'], 2)
      self.assertEqual(flat['lhs.shape[0]'], 12)
      self.assertEqual(flat['lhs.shape[1]'], 8)
      self.assertEqual(flat['lhs.element_type'], 'bf16')
      self.assertEqual(flat['rhs.element_type'], 'bf16')
      self.assertEqual(flat['output.element_type'], 'bf16')
      self.assertEqual(flat['output.shape[0]'], 12 // flat['stride'])
      self.assertNotEqual(flat['pad'], 'INVALID_MODE')

    self.assertGreater(
        len({
            (r.flat_assignment['pad'], r.flat_assignment['stride'])
            for r in results
        }),
        1,
    )

  def test_sample_one_unsat_and_out_of_bounds_pins_preserve_state(self):
    """Unsat or out-of-bounds pins return None without pruning buckets."""
    cfg = sampler.SamplerConfig(
        allowed_elem_types=(
            clover_types.BoolType(),
            clover_types.FloatType(clover_types.FloatFormat.BF16),
            clover_types.FloatType(clover_types.FloatFormat.F32),
        ),
        max_dim=16,
        max_rank=2,
        max_seq_len=2,
        min_dim=2,
        seed=5,
        static_shapes_only=True,
    )
    ds = sampler.DiverseSampler(self._make_gen(), config=cfg)
    buckets_before = {
        k: list(v) for k, v in ds._engine._feasible_buckets.items()
    }

    # Verifier-unsatisfiable pins leave solver and buckets intact.
    self.assertIsNone(ds.sample_one(pinned={'pad': 'INVALID_MODE'}))
    self.assertIsNone(
        ds.sample_one(
            pinned={
                'lhs.is_ranked': True,
                'len(lhs.shape)': 2,
                'lhs.shape[0]': 10,
                'stride': 2,
                'output.shape[0]': 3,
            }
        )
    )
    self.assertEqual(ds._engine._feasible_buckets, buckets_before)

    # Out-of-schema-bounds pins fail cleanly with None.
    oob_pins = (
        ('unknown_path', {'does_not_exist': 1}),
        ('rank_exceeds_max', {'lhs.is_ranked': True, 'len(lhs.shape)': 3}),
        (
            'dim_exceeds_max',
            {'lhs.is_ranked': True, 'len(lhs.shape)': 1, 'lhs.shape[0]': 17},
        ),
        (
            'dim_below_min',
            {'lhs.is_ranked': True, 'len(lhs.shape)': 1, 'lhs.shape[0]': 1},
        ),
        (
            'dynamic_when_static',
            {
                'lhs.is_ranked': True,
                'len(lhs.shape)': 1,
                'lhs.shape[0]': clover_utils.DYNAMIC_DIM_MARKER,
            },
        ),
        ('disallowed_dtype', {'lhs.element_type': 'f64'}),
    )
    for case_name, bad_pin in oob_pins:
      with self.subTest(case=case_name):
        self.assertIsNone(ds.sample_one(pinned=bad_pin))
    self.assertEqual(ds._engine._feasible_buckets, buckets_before)

    # `bool`/`i1` alias resolves cleanly and subsequent unpinned sampling works.
    bool_res = ds.sample_one(
        pinned={'lhs.element_type': 'bool'}, block_in_solver=False
    )
    self.assertIsNotNone(bool_res)
    self.assertEqual(bool_res.flat_assignment['lhs.element_type'], 'bool')
    self.assertIsNotNone(ds.sample_one())
    self.assertLen(ds.sample_suite(3).results, 3)

  def test_sample_one_dedup_and_blocking_semantics(self):
    """Checks `allow_duplicate` and persistent `block_in_solver`."""
    module_a = ir.Module.parse(_SINGLE_BOOL_IR, context=self.ctx)
    ds_unblocked = sampler.DiverseSampler(
        z3_emitter_lib.Z3InputGenerator(module_a, 'test.SingleBoolOp')
    )
    first = ds_unblocked.sample_one(
        pinned={'flag': True}, block_in_solver=False, allow_duplicate=False
    )
    self.assertIsNotNone(first)
    self.assertTrue(first.flat_assignment['flag'])
    self.assertIsNone(
        ds_unblocked.sample_one(
            pinned={'flag': True}, block_in_solver=False, allow_duplicate=False
        )
    )
    dup = ds_unblocked.sample_one(
        pinned={'flag': True}, block_in_solver=False, allow_duplicate=True
    )
    self.assertIsNotNone(dup)
    self.assertTrue(dup.flat_assignment['flag'])

    module_b = ir.Module.parse(_SINGLE_BOOL_IR, context=self.ctx)
    ds_blocked = sampler.DiverseSampler(
        z3_emitter_lib.Z3InputGenerator(module_b, 'test.SingleBoolOp')
    )
    b1 = ds_blocked.sample_one(
        pinned={'flag': True}, block_in_solver=True, allow_duplicate=False
    )
    self.assertIsNotNone(b1)
    # Persistent block prevents repeats even with `allow_duplicate=True`,
    # while other values remain satisfiable.
    self.assertIsNone(
        ds_blocked.sample_one(
            pinned={'flag': True}, block_in_solver=True, allow_duplicate=True
        )
    )
    b2 = ds_blocked.sample_one(
        pinned={'flag': False}, block_in_solver=True, allow_duplicate=False
    )
    self.assertIsNotNone(b2)
    self.assertFalse(b2.flat_assignment['flag'])

    # Blocking persists across repeated pinned calls beyond attempt multiplier.
    cfg = sampler.SamplerConfig(max_attempts_multiplier=2, seed=13)
    ds_multi = sampler.DiverseSampler(self._make_gen(), config=cfg)
    pin_multi = {
        'lhs.is_ranked': True,
        'len(lhs.shape)': 2,
        'lhs.shape[0]': 4,
        'lhs.shape[1]': 4,
        'lhs.element_type': 'f32',
    }
    seen_keys = set()
    for _ in range(5):
      rec = ds_multi.sample_one(
          pinned=pin_multi, block_in_solver=True, allow_duplicate=False
      )
      self.assertIsNotNone(rec)
      assert rec is not None
      key = tuple(
          sorted(
              (k, v) for k, v in rec.flat_assignment.items() if v is not None
          )
      )
      self.assertNotIn(key, seen_keys)
      seen_keys.add(key)

  def test_sample_one_rejects_out_of_domain_constrained_string_pin(self):
    """Constrained string pins outside `allowed_values` fail upfront."""
    ir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
      "clover.declare_struct"() {sym_name = "test.ModeOp", members = [
        {allowed_values = ["FAST", "ACCURATE"], name = "mode", type = !clover.string}
      ]} : () -> ()
      func.func @verify_test.ModeOp(%arg0: !clover.typeref<test.ModeOp>)
          attributes {clover_base_op = "test.ModeOp"} {
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    ds = sampler.DiverseSampler(
        z3_emitter_lib.Z3InputGenerator(module, 'test.ModeOp')
    )
    self.assertIsNone(ds.sample_one(pinned={'mode': 'SLOW'}))
    ok = ds.sample_one(pinned={'mode': 'FAST'}, block_in_solver=False)
    self.assertIsNotNone(ok)
    assert ok is not None
    self.assertEqual(ok.flat_assignment['mode'], 'FAST')

  def test_sample_one_gated_child_pin_enforces_omitted_parent_gates(self):
    """Pinning a gated child without parent gates forces those gates active."""
    # (a) Optional-gated tensor child pinned without `mask.is_some`.
    opt_shape = '!clover.optional<!clover.list<si64>>'
    opt_tensor = '!clover.optional<!clover.typeref<tensor>>'
    mask_ir = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "bool"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "f32"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = {opt_shape}}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.OptMaskOp",
        members = [
          {{name = "input", type = !clover.typeref<tensor>}},
          {{name = "mask", type = {opt_tensor}}}
        ]
      }} : () -> ()
      func.func @verify_test.OptMaskOp(%arg0: !clover.typeref<test.OptMaskOp>)
          attributes {{clover_base_op = "test.OptMaskOp"}} {{
        func.return
      }}
    }}
    """
    mask_mod = ir.Module.parse(mask_ir, context=self.ctx)
    mask_ds = sampler.DiverseSampler(
        z3_emitter_lib.Z3InputGenerator(mask_mod, 'test.OptMaskOp'),
        config=sampler.SamplerConfig(
            allowed_elem_types=(
                clover_types.BoolType(),
                clover_types.FloatType(clover_types.FloatFormat.F32),
            ),
            max_dim=8,
            max_rank=2,
            seed=17,
        ),
    )
    for _ in range(8):
      prefix = mask_ds._engine.propose_prefix(
          pinned={'mask.element_type': 'i1'}
      )
      # Omitted `mask.is_some` is implied True, so it must never be proposed.
      self.assertNotIn('mask.is_some', [v.path for v, _, _ in prefix])
      res = mask_ds.sample_one(
          pinned={'mask.element_type': 'i1'},
          block_in_solver=False,
          allow_duplicate=True,
      )
      self.assertIsNotNone(res)
      assert res is not None
      self.assertTrue(res.flat_assignment['mask.is_some'])
      self.assertEqual(res.flat_assignment['mask.element_type'], 'bool')

    # Explicitly pinning the enclosing gate False still deactivates the child.
    off = mask_ds.sample_one(
        pinned={'mask.is_some': False, 'mask.element_type': 'f32'},
        block_in_solver=False,
        allow_duplicate=True,
    )
    self.assertIsNotNone(off)
    assert off is not None
    self.assertFalse(off.flat_assignment['mask.is_some'])
    self.assertIsNone(off.flat_assignment['mask.element_type'])

    # (b) Rank/ranked-gated shape dim pinned without `is_ranked` or `len(...)`.
    dim_ds = sampler.DiverseSampler(
        self._make_gen(),
        config=sampler.SamplerConfig(
            max_dim=16,
            max_rank=2,
            max_seq_len=2,
            min_dim=2,
            seed=23,
            static_shapes_only=False,
        ),
    )
    for _ in range(8):
      prefix = dim_ds._engine.propose_prefix(pinned={'lhs.shape[1]': 8})
      proposed_by_path = {v.path: val for v, _, val in prefix}
      self.assertNotIn('lhs.is_ranked', proposed_by_path)
      if 'len(lhs.shape)' in proposed_by_path:
        self.assertGreater(proposed_by_path['len(lhs.shape)'], 1)
      res = dim_ds.sample_one(
          pinned={'lhs.shape[1]': 8},
          block_in_solver=False,
          allow_duplicate=True,
      )
      self.assertIsNotNone(res)
      assert res is not None
      self.assertTrue(res.flat_assignment['lhs.is_ranked'])
      self.assertGreaterEqual(res.flat_assignment['len(lhs.shape)'], 2)
      self.assertEqual(res.flat_assignment['lhs.shape[1]'], 8)

    # Pinning a dim index exceeding `max_rank - 1` fails upfront (`None`).
    self.assertIsNone(dim_ds._engine.build_pin_constraints({'lhs.shape[2]': 8}))
    # Explicitly pinning `is_ranked=False` still deactivates `lhs.shape[1]`.
    unranked = dim_ds.sample_one(
        pinned={'lhs.is_ranked': False, 'lhs.shape[1]': 8},
        block_in_solver=False,
        allow_duplicate=True,
    )
    self.assertIsNotNone(unranked)
    assert unranked is not None
    self.assertFalse(unranked.flat_assignment['lhs.is_ranked'])
    self.assertIsNone(unranked.flat_assignment['lhs.shape[1]'])

  def test_bucket_variable_value_canonicalizes_i1_to_bool(self):
    """Pinning `'i1'` buckets as `'bool'` so coverage tracking stays aligned."""
    ds = sampler.DiverseSampler(
        self._make_gen(),
        config=sampler.SamplerConfig(
            allowed_elem_types=(
                clover_types.IntegerType(1),
                clover_types.FloatType(clover_types.FloatFormat.F32),
            ),
            max_dim=8,
            max_rank=2,
            seed=31,
            static_shapes_only=True,
        ),
    )
    elem_var = ds.schema.by_path['lhs.element_type']
    self.assertEqual(elem_var.enum_values, ('bool', 'f32'))
    self.assertEqual(
        buckets.bucket_variable_value(elem_var, 'i1'),
        buckets.Bucket(schema_lib.VariableKind.TENSOR_ELEM_TYPE, 'bool'),
    )
    res = ds.sample_one(
        pinned={'lhs.element_type': 'i1'},
        block_in_solver=False,
        allow_duplicate=True,
    )
    self.assertIsNotNone(res)
    assert res is not None
    self.assertEqual(res.flat_assignment['lhs.element_type'], 'bool')
    self.assertGreaterEqual(
        ds._engine._realized_counts[(
            'lhs.element_type',
            buckets.Bucket(schema_lib.VariableKind.TENSOR_ELEM_TYPE, 'bool'),
        )],
        1,
    )


if __name__ == '__main__':
  absltest.main()
