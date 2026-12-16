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

"""Unit tests for strict-prefix coverage-guided negative sampling."""

import collections
import json
import unittest.mock

from absl.testing import absltest
from clover import utils as clover_utils
from clover.sampler import negative_sampler
from clover.sampler import sampler
from clover.sampler import sampler_engine
from clover.sampler import sampler_test_lib
from clover.sampler import schema as schema_lib
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3

_FINITE_VIOLATION_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_struct"() {sym_name = "test.FiniteViolationOp", members = [
    {name = "flag", type = i1},
    {name = "keep", type = i1}
  ]} : () -> ()
  func.func @verify_test.FiniteViolationOp(
      %arg0: !clover.typeref<test.FiniteViolationOp>
  ) attributes {clover_base_op = "test.FiniteViolationOp"} {
    %msg = "clover.literal"() {value = "err"} : () -> !clover.string
    %flag = "clover.get_instance_member"(%arg0) {member_name = "flag"}
        : (!clover.typeref<test.FiniteViolationOp>) -> i1
    %keep = "clover.get_instance_member"(%arg0) {member_name = "keep"}
        : (!clover.typeref<test.FiniteViolationOp>) -> i1
    // A_0: flag is true (2 violating models: flag=False, keep in {False, True})
    "clover.assert_"(%flag, %msg) : (i1, !clover.string) -> ()
    // A_1: flag is true (implied once A_0 holds -> infeasible)
    "clover.assert_"(%flag, %msg) : (i1, !clover.string) -> ()
    // A_2: keep is true (1 violating model once A_0 holds: flag=True, keep=F)
    "clover.assert_"(%keep, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""

_IMPLIED_ASSERTION_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_struct"() {sym_name = "test.ImpliedOp", members = [
    {name = "x", type = si64},
    {name = "y", type = si64}
  ]} : () -> ()
  func.func @verify_test.ImpliedOp(%arg0: !clover.typeref<test.ImpliedOp>)
      attributes {clover_base_op = "test.ImpliedOp"} {
    %msg = "clover.literal"() {value = "err"} : () -> !clover.string
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %c5 = "clover.literal"() {value = 5 : si64} : () -> si64
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"}
        : (!clover.typeref<test.ImpliedOp>) -> si64
    %y = "clover.get_instance_member"(%arg0) {member_name = "y"}
        : (!clover.typeref<test.ImpliedOp>) -> si64
    // A_0: x > 5 (pred = 4: gt)
    %a0 = "clover.compare"(%x, %c5) {pred = 4 : i32} : (si64, si64) -> i1
    "clover.assert_"(%a0, %msg) : (i1, !clover.string) -> ()
    // A_1: x > 0 (pred = 4: gt; implied by x > 5)
    %a1 = "clover.compare"(%x, %c0) {pred = 4 : i32} : (si64, si64) -> i1
    "clover.assert_"(%a1, %msg) : (i1, !clover.string) -> ()
    // A_2: y == 1 (pred = 0: eq)
    %a2 = "clover.compare"(%y, %c1) {pred = 0 : i32} : (si64, si64) -> i1
    "clover.assert_"(%a2, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""

_NEEDLE_VIOLATION_IR = """
module {
  "clover.declare_struct"() {sym_name = "test.NeedleOp", members = [
    {name = "x", type = si64}
  ]} : () -> ()
  func.func @verify_test.NeedleOp(%arg0: !clover.typeref<test.NeedleOp>)
      attributes {clover_base_op = "test.NeedleOp"} {
    %msg = "clover.literal"() {value = "err"} : () -> !clover.string
    %c42 = "clover.literal"() {value = 42 : si64} : () -> si64
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"}
        : (!clover.typeref<test.NeedleOp>) -> si64
    // A_0: x != 42 (pred = 1: ne) -> violated iff x == 42
    %ne42 = "clover.compare"(%x, %c42) {pred = 1 : i32} : (si64, si64) -> i1
    "clover.assert_"(%ne42, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""

_NO_ARGS_INVALID_IR = """
module {
  "clover.declare_struct"() {
    sym_name = "test.NoArgsInvalidOp", members = []
  } : () -> ()
  func.func @verify_test.NoArgsInvalidOp(
      %arg0: !clover.typeref<test.NoArgsInvalidOp>)
      attributes {clover_base_op = "test.NoArgsInvalidOp"} {
    %msg = "clover.literal"() {value = "err"} : () -> !clover.string
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
    %f = "clover.compare"(%c0, %c1) {pred = 0 : i32} : (si64, si64) -> i1
    "clover.assert_"(%f, %msg) : (i1, !clover.string) -> ()
    "clover.assert_"(%f, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""

_NO_ASSERTIONS_IR = """
module {
  "clover.declare_struct"() {sym_name = "test.NoAssertOp", members = [
    {name = "x", type = si64}
  ]} : () -> ()
  func.func @verify_test.NoAssertOp(%arg0: !clover.typeref<test.NoAssertOp>)
      attributes {clover_base_op = "test.NoAssertOp"} {
    func.return
  }
}
"""

_PRECONDITION_OP_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_struct"() {sym_name = "test.PreconditionOp", members = [
    {name = "seq", type = !clover.list<si64>},
    {name = "idx", type = si64}
  ]} : () -> ()
  func.func @verify_test.PreconditionOp(
      %arg0: !clover.typeref<test.PreconditionOp>
  ) attributes {clover_base_op = "test.PreconditionOp"} {
    %msg = "clover.literal"() {value = "err"} : () -> !clover.string
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %c10 = "clover.literal"() {value = 10 : si64} : () -> si64
    %seq = "clover.get_instance_member"(%arg0) {member_name = "seq"}
        : (!clover.typeref<test.PreconditionOp>) -> !clover.list<si64>
    %idx = "clover.get_instance_member"(%arg0) {member_name = "idx"}
        : (!clover.typeref<test.PreconditionOp>) -> si64
    %elem = "clover.get_element"(%seq, %idx)
        : (!clover.list<si64>, si64) -> si64
    // A_0: elem >= 0 (pred = 5: ge)
    %a0 = "clover.compare"(%elem, %c0) {pred = 5 : i32} : (si64, si64) -> i1
    "clover.assert_"(%a0, %msg) : (i1, !clover.string) -> ()
    // A_1: idx >= 0 (pred = 5: ge; implied by 0 <= idx < len(seq) in pre_0)
    %a1 = "clover.compare"(%idx, %c0) {pred = 5 : i32} : (si64, si64) -> i1
    "clover.assert_"(%a1, %msg) : (i1, !clover.string) -> ()
    // A_2: elem <= 10 (pred = 3: le)
    %a2 = "clover.compare"(%elem, %c10) {pred = 3 : i32} : (si64, si64) -> i1
    "clover.assert_"(%a2, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""

_TWO_ASSERTION_IR = """
module {
  "clover.declare_builtin_type"() {sym_name = "i32"} : () -> ()
  "clover.declare_struct"() {sym_name = "test.TwoOp", members = [
    {name = "x", type = si64},
    {name = "y", type = si64}
  ]} : () -> ()
  func.func @verify_test.TwoOp(%arg0: !clover.typeref<test.TwoOp>)
      attributes {clover_base_op = "test.TwoOp"} {
    %msg = "clover.literal"() {value = "err"} : () -> !clover.string
    %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
    %x = "clover.get_instance_member"(%arg0) {member_name = "x"}
        : (!clover.typeref<test.TwoOp>) -> si64
    %y = "clover.get_instance_member"(%arg0) {member_name = "y"}
        : (!clover.typeref<test.TwoOp>) -> si64
    // A_0: x >= 0
    %a0 = "clover.compare"(%x, %c0) {pred = 5 : i32} : (si64, si64) -> i1
    "clover.assert_"(%a0, %msg) : (i1, !clover.string) -> ()
    // A_1: y >= 0
    %a1 = "clover.compare"(%y, %c0) {pred = 5 : i32} : (si64, si64) -> i1
    "clover.assert_"(%a1, %msg) : (i1, !clover.string) -> ()
    func.return
  }
}
"""


class NegativeSamplerTest(z3_emitter_test_lib.Z3EmitterTestBase):
  """Tests strict-prefix negative sampling, feasibility caching, and JSONL."""

  def _make_gen(self) -> z3_emitter_lib.Z3InputGenerator:
    """Creates a fresh positive `Z3InputGenerator` for `test.CoupledPoolOp`."""
    module = ir.Module.parse(sampler_test_lib.COUPLED_POOL_IR, context=self.ctx)
    return z3_emitter_lib.Z3InputGenerator(module, 'test.CoupledPoolOp')

  def _make_neg_gen(self) -> z3_emitter_lib.Z3InputGenerator:
    """Creates a fresh negative `Z3InputGenerator` for `test.CoupledPoolOp`."""
    module = ir.Module.parse(sampler_test_lib.COUPLED_POOL_IR, context=self.ctx)
    return z3_emitter_lib.Z3InputGenerator(
        module, 'test.CoupledPoolOp', assert_verifier=False
    )

  def test_negative_api_guard_raises_on_assert_verifier_true(self):
    """Verifies constructor assert_verifier guards and index bounds."""
    pos_gen = self._make_gen()
    with self.assertRaisesRegex(ValueError, 'assert_verifier=False'):
      negative_sampler.sample_invalid_suite(pos_gen, 5)
    with self.assertRaisesRegex(ValueError, 'assert_verifier=False'):
      negative_sampler.NegativeSampler(pos_gen)

    neg_gen = self._make_neg_gen()
    with self.assertRaisesRegex(ValueError, 'assert_verifier=True'):
      sampler.DiverseSampler(neg_gen)

    ds = negative_sampler.NegativeSampler(neg_gen)
    with self.assertRaises(IndexError):
      ds.sample_invalid_for_assertion(-1)
    with self.assertRaises(IndexError):
      ds.sample_invalid_for_assertion(len(neg_gen.verifier_assertions))

  def test_negative_coupled_rank_preserves_shaped_type_domain_axioms(self):
    """Negative samples violating coupled rank stay `>= 0` or `?`."""
    opt_shape = '!clover.optional<!clover.list<si64>>'
    ir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "f32"}} : () -> ()
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{sym_name = "tensor", members = [
        {{name = "shape", type = {opt_shape}}},
        {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
      ]}} : () -> ()
      "clover.declare_struct"() {{sym_name = "test.CoupledRankOp", members = [
        {{name = "lhs", type = !clover.typeref<tensor>}},
        {{name = "output", type = !clover.typeref<tensor>}}
      ]}} : () -> ()
      func.func @verify_test.CoupledRankOp(
          %arg0: !clover.typeref<test.CoupledRankOp>
      ) attributes {{clover_base_op = "test.CoupledRankOp"}} {{
        %msg = "clover.literal"() {{value = "err"}} : () -> !clover.string
        %lhs = "clover.get_instance_member"(%arg0) {{member_name = "lhs"}}
            : (!clover.typeref<test.CoupledRankOp>) -> !clover.typeref<tensor>
        %out = "clover.get_instance_member"(%arg0) {{member_name = "output"}}
            : (!clover.typeref<test.CoupledRankOp>) -> !clover.typeref<tensor>
        %none_sh = "clover.literal"() {{value = unit}} : () -> {opt_shape}
        %lhs_opt = "clover.get_instance_member"(%lhs) {{member_name = "shape"}}
            : (!clover.typeref<tensor>) -> {opt_shape}
        %out_opt = "clover.get_instance_member"(%out) {{member_name = "shape"}}
            : (!clover.typeref<tensor>) -> {opt_shape}
        %lhs_rk = "clover.compare"(%lhs_opt, %none_sh) {{pred = 1 : i32}}
            : ({opt_shape}, {opt_shape}) -> i1
        %out_rk = "clover.compare"(%out_opt, %none_sh) {{pred = 1 : i32}}
            : ({opt_shape}, {opt_shape}) -> i1
        "clover.assert_"(%lhs_rk, %msg) : (i1, !clover.string) -> ()
        "clover.assert_"(%out_rk, %msg) : (i1, !clover.string) -> ()
        %lhs_sh = "clover.get_instance_member"(%lhs) {{member_name = "shape"}}
            : (!clover.typeref<tensor>) -> !clover.list<si64>
        %out_sh = "clover.get_instance_member"(%out) {{member_name = "shape"}}
            : (!clover.typeref<tensor>) -> !clover.list<si64>
        %lhs_len = "clover.call"(%lhs_sh) {{callee = @len}}
            : (!clover.list<si64>) -> si64
        %out_len = "clover.call"(%out_sh) {{callee = @len}}
            : (!clover.list<si64>) -> si64
        %eq_len = "clover.compare"(%out_len, %lhs_len) {{pred = 0 : i32}}
            : (si64, si64) -> i1
        "clover.assert_"(%eq_len, %msg) : (i1, !clover.string) -> ()
        func.return
      }}
    }}
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.CoupledRankOp',
        bounds={'len(lhs.shape)': 2},
        assert_verifier=False,
    )
    # Without `assert_verifier=True`, `output.shape` must NOT inherit
    # `len(lhs.shape) == 2` as a ground-instantiation sequence cap.
    sc = schema_lib.build_schema(neg_gen, max_rank=4)
    out_shape_seq = sc.by_path['len(output.shape)'].z3_expr.arg(0)
    self.assertIsNone(neg_gen.get_seq_bound(out_shape_seq))

    cfg = sampler.SamplerConfig(max_rank=4, min_dim=None, seed=42)
    ds = negative_sampler.NegativeSampler(neg_gen, config=cfg)
    saw_higher_rank = False
    for _ in range(12):
      res = ds.sample_invalid_for_assertion(2)
      self.assertIsNotNone(res)
      flat = res.flat_assignment
      lhs_rank = flat['len(lhs.shape)']
      out_rank = flat['len(output.shape)']
      self.assertNotEqual(out_rank, lhs_rank)
      if out_rank > 2:
        saw_higher_rank = True
      out_dims = res.sample['output']['tensor']['shape']
      self.assertLen(out_dims, out_rank)
      for idx, dim in enumerate(out_dims):
        flat_dim = flat[f'output.shape[{idx}]']
        self.assertTrue(
            flat_dim == clover_utils.DYNAMIC_DIM or flat_dim >= 0,
            msg=f'Invalid negative extent at output.shape[{idx}]: {flat_dim}',
        )
        self.assertIsInstance(dim, int)
        self.assertTrue(
            dim == clover_utils.DYNAMIC_DIM or dim >= 0,
            msg=f'Invalid deconstructed extent at output.shape[{idx}]: {dim}',
        )
    self.assertTrue(saw_higher_rank)

  def test_negative_determinism_same_seed(self):
    """Verifies identical seeds produce identical negative sample suites."""
    cfg = sampler.SamplerConfig(seed=42)

    def _sample_once():
      module = ir.Module.parse(_TWO_ASSERTION_IR, context=self.ctx)
      gen = z3_emitter_lib.Z3InputGenerator(
          module, 'test.TwoOp', assert_verifier=False
      )
      ds = negative_sampler.NegativeSampler(gen, config=cfg)
      return ds.sample_invalid_suite(2)

    suite1 = _sample_once()
    suite2 = _sample_once()
    self.assertLen(suite1.results, 2)
    self.assertEqual(suite1.num_attempted, suite2.num_attempted)
    self.assertEqual(suite1.num_assertions_covered, 2)
    self.assertEqual(
        suite1.num_assertions_covered, suite2.num_assertions_covered
    )
    self.assertEqual(suite1.infeasible_assertions, suite2.infeasible_assertions)
    self.assertEqual(suite1.unknown_assertions, suite2.unknown_assertions)
    self.assertEqual(
        [r.target_assertion_index for r in suite1.results],
        [r.target_assertion_index for r in suite2.results],
    )
    self.assertEqual(
        [r.flat_assignment for r in suite1.results],
        [r.flat_assignment for r in suite2.results],
    )
    self.assertEqual(
        [r.sample for r in suite1.results],
        [r.sample for r in suite2.results],
    )

  def test_negative_exhausted_assertions_stops_suite_early(self):
    """Verifies covered assertions hitting unsat become exhausted and stop."""
    module = ir.Module.parse(_FINITE_VIOLATION_IR, context=self.ctx)
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.FiniteViolationOp', assert_verifier=False
    )
    ds = negative_sampler.NegativeSampler(
        neg_gen, config=sampler.SamplerConfig(seed=7)
    )
    # Requests 20 samples (max_att=80), though only 3 invalid models exist:
    # 2 for A_0 (flag=False, keep in {F, T}), 0 for A_1, and 1 for A_2.
    suite = ds.sample_invalid_suite(20)
    self.assertLen(suite.results, 3)
    observed = {
        (
            r.target_assertion_index,
            r.flat_assignment['flag'],
            r.flat_assignment['keep'],
        )
        for r in suite.results
    }
    self.assertEqual(
        observed,
        {
            (0, False, False),
            (0, False, True),
            (2, True, False),
        },
    )
    self.assertEqual(suite.num_assertions_covered, 2)
    self.assertEqual(suite.infeasible_assertions, (1,))
    self.assertEmpty(suite.unknown_assertions)
    self.assertEqual(ds._exhausted_assertions, {0, 2})
    self.assertLess(suite.num_attempted, 10)

  def test_negative_feasibility_cache_and_unknown_probe_cap(self):
    """Verifies feasibility probes cache sat and cap unknown retries."""
    # 1. Feasibility probe runs <= 1 time per feasible assertion across a
    # multi-sample run on CoupledPoolOp.
    cfg = sampler.SamplerConfig(
        max_dim=32,
        max_rank=2,
        max_seq_len=2,
        min_dim=2,
        seed=13,
        static_shapes_only=True,
    )
    pool_mod = ir.Module.parse(
        sampler_test_lib.COUPLED_POOL_IR, context=self.ctx
    )
    bounds = sampler_engine.merge_required_bounds(
        pool_mod, 'test.CoupledPoolOp', config=cfg
    )
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        pool_mod, 'test.CoupledPoolOp', bounds=bounds, assert_verifier=False
    )
    ds = negative_sampler.NegativeSampler(neg_gen, config=cfg)
    num_assertions = len(neg_gen.verifier_assertions)
    base_by_k = {ds._negative_assumptions(k): k for k in range(num_assertions)}
    probe_counts: collections.Counter[int] = collections.Counter()
    real_check = ds.gen.solver.check

    def spy_check(*args, **kwargs):
      key = tuple(args)
      if key in base_by_k:
        probe_counts[base_by_k[key]] += 1
      return real_check(*args, **kwargs)

    with unittest.mock.patch.object(
        ds.gen.solver, 'check', side_effect=spy_check
    ):
      suite = ds.sample_invalid_suite(16)

    self.assertLen(suite.results, 16)
    samples_per_k = collections.Counter(
        r.target_assertion_index for r in suite.results
    )
    multi_sampled = [k for k, n in samples_per_k.items() if n >= 2]
    self.assertNotEmpty(multi_sampled)
    for k in ds._feasible_assertions:
      self.assertEqual(probe_counts[k], 1)

    # 2. Always-unknown assertion is probed at most _MAX_UNKNOWN_PROBES times
    # and treated as done by sample_invalid_suite.
    fin_mod = ir.Module.parse(_FINITE_VIOLATION_IR, context=self.ctx)
    fin_gen = z3_emitter_lib.Z3InputGenerator(
        fin_mod, 'test.FiniteViolationOp', assert_verifier=False
    )
    fin_ds = negative_sampler.NegativeSampler(
        fin_gen, config=sampler.SamplerConfig(seed=5)
    )
    fin_real_check = fin_ds.gen.solver.check
    k0_probes = 0

    def unknown_k0_check(*args, **kwargs):
      nonlocal k0_probes
      if fin_ds._neg_lits[0] in args:
        k0_probes += 1
        return z3.unknown
      return fin_real_check(*args, **kwargs)

    with unittest.mock.patch.object(
        fin_ds.gen.solver, 'check', side_effect=unknown_k0_check
    ):
      fin_suite = fin_ds.sample_invalid_suite(10)

    self.assertEqual(k0_probes, negative_sampler._MAX_UNKNOWN_PROBES)
    self.assertEqual(fin_suite.unknown_assertions, (0,))
    self.assertEqual(fin_suite.infeasible_assertions, (1,))
    self.assertLen(fin_suite.results, 1)
    self.assertEqual(fin_suite.results[0].target_assertion_index, 2)
    self.assertLess(fin_suite.num_attempted, 10)

  def test_negative_incremental_preconditions(self):
    """Verifies incremental preconditions (pre_0..k) are all enforced."""
    suite = negative_sampler.load_and_sample_invalid_op(
        _PRECONDITION_OP_IR,
        'test.PreconditionOp',
        num_samples=6,
        bounds={'len(seq)': 4},
    )
    # A_1 is idx >= 0, which is implied by 0 <= idx < len(seq) in pre_0.
    # Therefore, A_1 can never be violated when pre_0 is enforced.
    self.assertIn(1, suite.infeasible_assertions)
    # Every sample generated for k=2 must satisfy 0 <= idx < len(seq).
    k2_samples = [r for r in suite.results if r.target_assertion_index == 2]
    self.assertNotEmpty(k2_samples)
    for r in k2_samples:
      seq = r.sample['seq']
      idx = r.sample['idx']
      self.assertGreaterEqual(idx, 0)
      self.assertLess(idx, len(seq))

  def test_negative_infeasibility_and_unknown_assertions(self):
    """Verifies infeasible and never-covered unknown assertions are disjoint."""
    suite = negative_sampler.load_and_sample_invalid_op(
        _IMPLIED_ASSERTION_IR, 'test.ImpliedOp', num_samples=6
    )
    self.assertEqual(suite.infeasible_assertions, (1,))
    self.assertEmpty(suite.unknown_assertions)
    self.assertNotEmpty(suite.results)
    covered = {r.target_assertion_index for r in suite.results}
    self.assertIn(0, covered)
    self.assertIn(2, covered)
    self.assertNotIn(1, covered)

    # 1. Never-covered assertion returning z3.unknown is recorded in
    # unknown_assertions, then cleared if later covered.
    module = ir.Module.parse(_IMPLIED_ASSERTION_IR, context=self.ctx)
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.ImpliedOp', assert_verifier=False
    )
    ds = negative_sampler.NegativeSampler(neg_gen)
    real_check = ds.gen.solver.check

    def mock_check(*args, **kwargs):
      base_0 = ds._negative_assumptions(0)
      if tuple(args) == base_0:
        return z3.unknown
      return real_check(*args, **kwargs)

    with unittest.mock.patch.object(
        ds.gen.solver, 'check', side_effect=mock_check
    ):
      res = ds.sample_invalid_for_assertion(0)
      self.assertIsNone(res)
      self.assertIn(0, ds._unknown_assertions)
      self.assertNotIn(0, ds._infeasible_assertions)

    # Next attempt without mock covers k=0 and clears it from unknown.
    res_ok = ds.sample_invalid_for_assertion(0)
    self.assertIsNotNone(res_ok)
    self.assertIn(0, ds._covered_assertions)
    self.assertNotIn(0, ds._unknown_assertions)

    # 2. An already-covered assertion whose subsequent guided checks (with real,
    # non-empty active prefixes) return z3.unknown is capped at
    # _MAX_UNKNOWN_PROBES and NOT added to unknown_assertions.
    cov_mod = ir.Module.parse(_FINITE_VIOLATION_IR, context=self.ctx)
    cov_gen = z3_emitter_lib.Z3InputGenerator(
        cov_mod, 'test.FiniteViolationOp', assert_verifier=False
    )
    cov_ds = negative_sampler.NegativeSampler(cov_gen)
    first = cov_ds.sample_invalid_for_assertion(0)
    self.assertIsNotNone(first)
    self.assertIn(0, cov_ds._covered_assertions)
    cov_real_check = cov_ds.gen.solver.check
    nonempty_k0_checks = 0

    def unknown_after_covered(*args, **kwargs):
      nonlocal nonempty_k0_checks
      if cov_ds._neg_lits[0] in args:
        self.assertGreater(len(args), len(cov_ds._negative_assumptions(0)))
        nonempty_k0_checks += 1
        return z3.unknown
      return cov_real_check(*args, **kwargs)

    with unittest.mock.patch.object(
        cov_ds.gen.solver, 'check', side_effect=unknown_after_covered
    ):
      later_suite = cov_ds.sample_invalid_suite(10)

    self.assertEqual(nonempty_k0_checks, negative_sampler._MAX_UNKNOWN_PROBES)
    self.assertEqual(
        cov_ds._unknown_probe_counts[0], negative_sampler._MAX_UNKNOWN_PROBES
    )
    self.assertNotIn(0, later_suite.unknown_assertions)
    self.assertLess(later_suite.num_attempted, 10)

  def test_negative_isolation_and_k_scoped_blocking(self):
    """Verifies k-scoped blocking clauses and positive/negative isolation."""
    # 1. Shared parsed module: negative literals and scoped blocking stay on
    # neg_gen.solver without constraining unguarded checks or pos_gen.solver.
    cfg = sampler.SamplerConfig(
        max_dim=32, max_rank=2, max_seq_len=2, min_dim=2, seed=19
    )
    pool_mod = ir.Module.parse(
        sampler_test_lib.COUPLED_POOL_IR, context=self.ctx
    )
    bounds = sampler_engine.merge_required_bounds(
        pool_mod, 'test.CoupledPoolOp', config=cfg
    )
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        pool_mod, 'test.CoupledPoolOp', bounds=bounds, assert_verifier=False
    )
    neg_ds = negative_sampler.NegativeSampler(neg_gen, config=cfg)
    neg_suite = neg_ds.sample_invalid_suite(4)
    self.assertNotEmpty(neg_suite.results)
    self.assertIn('__neg_', neg_gen.solver.sexpr())
    # Even on neg_gen.solver, recorded negative assignments remain satisfiable
    # when __neg_* literals are not assumed.
    for neg_res in neg_suite.results:
      neg_clauses = schema_lib.assignment_to_z3_constraints(
          neg_gen, neg_ds.schema, neg_res.flat_assignment
      )
      self.assertEqual(neg_gen.solver.check(*neg_clauses), z3.sat)

    pos_gen = z3_emitter_lib.Z3InputGenerator(
        pool_mod, 'test.CoupledPoolOp', bounds=bounds, assert_verifier=True
    )
    self.assertNotIn('__neg_', pos_gen.solver.sexpr())
    pos_suite = sampler.sample_op(pos_gen, num_samples=4, config=cfg)
    self.assertLen(pos_suite.results, 4)
    for pos_res in pos_suite.results:
      oracle_gen = z3_emitter_lib.Z3InputGenerator(
          pool_mod, 'test.CoupledPoolOp', bounds=bounds, assert_verifier=True
      )
      oracle_sc = schema_lib.build_schema(
          oracle_gen, max_rank=cfg.max_rank, max_seq_len=cfg.max_seq_len
      )
      pos_clauses = schema_lib.assignment_to_z3_constraints(
          oracle_gen, oracle_sc, pos_res.flat_assignment
      )
      self.assertEqual(oracle_gen.solver.check(*pos_clauses), z3.sat)

    # 2. Direct test of k-scoped blocking clauses.
    two_mod = ir.Module.parse(_TWO_ASSERTION_IR, context=self.ctx)
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        two_mod, 'test.TwoOp', assert_verifier=False
    )
    ds = negative_sampler.NegativeSampler(neg_gen)
    sc = schema_lib.build_schema(neg_gen)
    # Both x=-1 and y=-1 violate A_0 (x>=0) and A_1 (y>=0).
    bad_assignment = {'x': -1, 'y': -1}
    clauses = schema_lib.assignment_to_z3_constraints(
        neg_gen, sc, bad_assignment
    )
    self.assertEqual(ds.gen.solver.check(*clauses), z3.sat)
    self.assertEqual(ds.gen.solver.check(ds._neg_lits[0], *clauses), z3.sat)
    self.assertEqual(ds.gen.solver.check(ds._neg_lits[1], *clauses), z3.sat)

    # Record model for k=0 with block_guard=ds._neg_lits[0].
    model = ds.gen.solver.model()
    rec = ds._engine.record_model(
        model,
        num_repairs=0,
        block_guard=ds._neg_lits[0],
        dedup_scope=0,
    )
    self.assertIsNotNone(rec)

    # Scoped blocking must block for k=0, but NOT for k=1 or globally.
    self.assertEqual(ds.gen.solver.check(ds._neg_lits[0], *clauses), z3.unsat)
    self.assertEqual(ds.gen.solver.check(ds._neg_lits[1], *clauses), z3.sat)
    self.assertEqual(ds.gen.solver.check(*clauses), z3.sat)

  def test_negative_jsonl_roundtrip_includes_target_assertion_index(self):
    """Verifies results_to_jsonl serializes target_assertion_index."""
    suite = negative_sampler.load_and_sample_invalid_op(
        sampler_test_lib.COUPLED_POOL_IR,
        'test.CoupledPoolOp',
        num_samples=5,
    )
    jsonl_text = sampler.results_to_jsonl(suite)
    lines = jsonl_text.splitlines()
    self.assertLen(lines, len(suite.results))
    for line, res in zip(lines, suite.results, strict=True):
      parsed = json.loads(line)
      self.assertEqual(parsed['op_name'], 'test.CoupledPoolOp')
      self.assertIn('target_assertion_index', parsed)
      self.assertEqual(
          parsed['target_assertion_index'], res.target_assertion_index
      )
      self.assertEqual(parsed['num_repairs'], res.num_repairs)

  def test_negative_no_pruning_and_empty_guard_checks(self):
    """Verifies bucket pruning and guard memo are disabled in negative mode."""
    neg_gen = self._make_neg_gen()
    ds = negative_sampler.NegativeSampler(neg_gen)
    buckets_before = {
        k: list(v) for k, v in ds._engine._feasible_buckets.items()
    }
    suite = ds.sample_invalid_suite(6)
    self.assertNotEmpty(suite.results)
    self.assertEqual(ds._engine._feasible_buckets, buckets_before)
    self.assertEmpty(ds._engine._non_unsat_guard_checks)

  def test_negative_num_samples_validation_and_zero_assertion_op(self):
    """Verifies negative num_samples raises ValueError and 0-assertion stops."""
    neg_gen = self._make_neg_gen()
    ds = negative_sampler.NegativeSampler(neg_gen)
    with self.assertRaises(ValueError):
      ds.sample_invalid_suite(-1)
    zero_samples = ds.sample_invalid_suite(0)
    self.assertEmpty(zero_samples.results)
    self.assertEqual(zero_samples.num_attempted, 0)

    no_assert_suite = negative_sampler.load_and_sample_invalid_op(
        _NO_ASSERTIONS_IR, 'test.NoAssertOp', num_samples=5
    )
    self.assertEmpty(no_assert_suite.results)
    self.assertEqual(no_assert_suite.num_attempted, 0)
    self.assertEqual(no_assert_suite.num_assertions_total, 0)
    self.assertEqual(no_assert_suite.num_assertions_covered, 0)

  def test_negative_oracle_and_coverage_on_coupled_pool_op(self):
    """Verifies oracle validity and assertion coverage on CoupledPoolOp."""
    cfg = sampler.SamplerConfig(
        max_dim=32,
        max_rank=2,
        max_seq_len=2,
        min_dim=2,
        seed=13,
        static_shapes_only=True,
    )
    module = ir.Module.parse(sampler_test_lib.COUPLED_POOL_IR, context=self.ctx)
    bounds = sampler_engine.merge_required_bounds(
        module, 'test.CoupledPoolOp', config=cfg
    )
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.CoupledPoolOp', bounds=bounds, assert_verifier=False
    )
    suite = negative_sampler.sample_invalid_suite(
        neg_gen, num_samples=12, config=cfg
    )
    self.assertEqual(suite.op_name, 'test.CoupledPoolOp')
    self.assertLen(suite.results, 12)
    self.assertEqual(suite.num_assertions_total, 9)
    self.assertGreaterEqual(suite.num_assertions_covered, 4)
    covered = {r.target_assertion_index for r in suite.results}
    self.assertEqual(suite.num_assertions_covered, len(covered))
    self.assertGreaterEqual(len(covered), 4)

    # Oracle check for every synthesized invalid sample:
    for res in suite.results:
      k = res.target_assertion_index
      self.assertGreaterEqual(k, 0)
      self.assertLess(k, suite.num_assertions_total)
      # (a) Fresh positive generator constrained to flat_assignment is unsat:
      pos_gen = z3_emitter_lib.Z3InputGenerator(
          module, 'test.CoupledPoolOp', bounds=bounds, assert_verifier=True
      )
      pos_sc = schema_lib.build_schema(
          pos_gen, max_rank=cfg.max_rank, max_seq_len=cfg.max_seq_len
      )
      pos_clauses = schema_lib.assignment_to_z3_constraints(
          pos_gen, pos_sc, res.flat_assignment
      )
      self.assertEqual(pos_gen.solver.check(*pos_clauses), z3.unsat)

      # (b) Fresh negative generator: pre_0..k ∧ A_0..A_{k-1} ∧ Not(A_k) is sat:
      check_gen = z3_emitter_lib.Z3InputGenerator(
          module, 'test.CoupledPoolOp', bounds=bounds, assert_verifier=False
      )
      check_sc = schema_lib.build_schema(
          check_gen, max_rank=cfg.max_rank, max_seq_len=cfg.max_seq_len
      )
      check_clauses = schema_lib.assignment_to_z3_constraints(
          check_gen, check_sc, res.flat_assignment
      )
      pre_all = []
      for j in range(k + 1):
        pre_all.extend(check_gen.assertion_preconditions[j])
      earlier_a = list(check_gen.verifier_assertions[:k])
      viol_k = [z3.Not(check_gen.verifier_assertions[k])]
      self.assertEqual(
          check_gen.solver.check(*check_clauses, *pre_all, *earlier_a, *viol_k),
          z3.sat,
      )

  def test_negative_set_rlimit_disables_nra_under_production_defaults(self):
    """Verifies NegativeSampler upfront probes use z3_utils.set_rlimit."""
    z3.set_param('smt.arith.nl.nra', True)
    self.addCleanup(z3.set_param, 'smt.arith.nl.nra', False)

    neg_gen = self._make_neg_gen()
    set_pairs: list[tuple[str, int | bool]] = []
    orig_set = neg_gen.solver.set

    def record_set(*args, **kwargs):
      if len(args) == 2:
        set_pairs.append((args[0], args[1]))
      return orig_set(*args, **kwargs)

    neg_gen.solver.set = record_set
    cfg = sampler.SamplerConfig(
        max_dim=16, max_rank=3, max_seq_len=2, max_tensor_size=64, seed=9
    )
    with unittest.mock.patch.object(
        z3_utils, 'set_rlimit', wraps=z3_utils.set_rlimit
    ) as spy_set_rlimit:
      suite = negative_sampler.NegativeSampler(
          neg_gen, config=cfg
      ).sample_invalid_suite(4)
    self.assertNotEmpty(suite.results)
    rlimit_indices = [i for i, (k, _) in enumerate(set_pairs) if k == 'rlimit']
    self.assertNotEmpty(rlimit_indices)
    self.assertLen(rlimit_indices, spy_set_rlimit.call_count)
    for idx in rlimit_indices:
      self.assertEqual(set_pairs[idx + 1], ('smt.arith.nl.nra', False))

  def test_negative_unknown_tracking_with_nonempty_prefix(self):
    """Verifies z3.unknown on non-empty active prefixes caps retries."""
    module = ir.Module.parse(_FINITE_VIOLATION_IR, context=self.ctx)
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.FiniteViolationOp', assert_verifier=False
    )
    ds = negative_sampler.NegativeSampler(
        neg_gen, config=sampler.SamplerConfig(seed=11)
    )
    real_check = ds.gen.solver.check
    base_0 = ds._negative_assumptions(0)
    guided_k0_unknowns = 0

    def prefix_unknown_for_k0(*args, **kwargs):
      nonlocal guided_k0_unknowns
      if ds._neg_lits[0] in args and tuple(args) != base_0:
        # Active Tier 3 bool prefix switches are present without mocking
        # propose_prefix.
        guided_k0_unknowns += 1
        return z3.unknown
      return real_check(*args, **kwargs)

    with unittest.mock.patch.object(
        ds.gen.solver, 'check', side_effect=prefix_unknown_for_k0
    ):
      suite = ds.sample_invalid_suite(10)

    # Attempt 1 on k=0 succeeds on upfront check (base_0), hits z3.unknown on
    # guided complete_prefix, falls back to upfront_model (covering k=0!), and
    # counts unknown #1; Attempt 2 on k=0 hits unknown #2 and caps k=0!
    self.assertEqual(guided_k0_unknowns, negative_sampler._MAX_UNKNOWN_PROBES)
    k0_samples = [r for r in suite.results if r.target_assertion_index == 0]
    self.assertLen(k0_samples, 1)
    self.assertEqual(k0_samples[0].num_repairs, 0)
    self.assertIn(0, ds._covered_assertions)
    self.assertEmpty(suite.unknown_assertions)
    self.assertLess(suite.num_attempted, 10)

  def test_negative_upfront_witness_fallback_when_prefix_fails(self):
    """Verifies upfront sat model covers assertion when repair budget is 0."""
    # A_0 is `x != 42`, so violating A_0 requires `x == 42`. With
    # max_relax_steps=0, any proposed prefix with `x != 42` fails
    # complete_prefix with 0 allowed repairs, yet the upfront check solved it.
    cfg = sampler.SamplerConfig(max_relax_steps=0, seed=42)
    suite = negative_sampler.load_and_sample_invalid_op(
        _NEEDLE_VIOLATION_IR, 'test.NeedleOp', num_samples=3, config=cfg
    )
    self.assertLen(suite.results, 1)
    self.assertEqual(suite.num_assertions_covered, 1)
    self.assertEqual(suite.results[0].target_assertion_index, 0)
    self.assertEqual(suite.results[0].flat_assignment, {'x': 42})
    self.assertEqual(suite.results[0].num_repairs, 0)
    self.assertEmpty(suite.infeasible_assertions)
    self.assertEmpty(suite.unknown_assertions)

  def test_negative_zero_variable_op_scoped_blocking(self):
    """Verifies 0-variable negative blocking uses scoped guard implication."""
    cfg = sampler.SamplerConfig(max_attempts_multiplier=4, seed=42)
    module = ir.Module.parse(_NO_ARGS_INVALID_IR, context=self.ctx)
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.NoArgsInvalidOp', assert_verifier=False
    )
    ds = negative_sampler.NegativeSampler(neg_gen, config=cfg)
    suite = ds.sample_invalid_suite(10)
    self.assertLen(suite.results, 1)
    self.assertEqual(suite.results[0].target_assertion_index, 0)
    self.assertEqual(suite.results[0].flat_assignment, {})
    self.assertEqual(suite.infeasible_assertions, (1,))
    self.assertEqual(ds._exhausted_assertions, {0})
    self.assertEqual(suite.num_attempted, 3)
    # Unguarded solver remains satisfiable because False is scoped to k=0.
    self.assertEqual(neg_gen.solver.check(), z3.sat)

  def test_verifier_assertion_hints_propagated_to_invalid_samples(self):
    """Verifies literal and formatted assertion hints align and propagate."""
    ir_text = """
    module {
      "clover.declare_struct"() {sym_name = "test.HintOp", members = [
        {name = "x", type = si64},
        {name = "y", type = si64}
      ]} : () -> ()
      func.func @verify_test.HintOp(%arg0: !clover.typeref<test.HintOp>)
          attributes {clover_base_op = "test.HintOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"}
            : (!clover.typeref<test.HintOp>) -> si64
        %y = "clover.get_instance_member"(%arg0) {member_name = "y"}
            : (!clover.typeref<test.HintOp>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %t = "clover.literal"() {value = true} : () -> i1
        %m_triv = "clover.literal"() {value = "trivial"} : () -> !clover.string
        "clover.assert_"(%t, %m_triv) : (i1, !clover.string) -> ()
        %gt0 = "clover.compare"(%x, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        %m0 = "clover.literal"() {value = "x must be positive"} : () -> !clover.string
        "clover.assert_"(%gt0, %m0) : (i1, !clover.string) -> ()
        %eq = "clover.compare"(%y, %x) {pred = 0 : i32} : (si64, si64) -> i1
        %m1 = "clover.format"(%y) {fmt_pieces = ["expected y matching x, got ", ""]}
            : (si64) -> !clover.string
        "clover.assert_"(%eq, %m1) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    pos_gen = z3_emitter_lib.Z3InputGenerator(module, 'test.HintOp')
    self.assertEqual(pos_gen.verifier_assertion_hints, ())

    neg_gen = z3_emitter_lib.Z3InputGenerator(
        module, 'test.HintOp', assert_verifier=False
    )
    self.assertEqual(
        neg_gen.verifier_assertion_hints,
        ('x must be positive', 'expected y matching x, got'),
    )
    suite = negative_sampler.sample_invalid_suite(neg_gen, num_samples=4)
    by_idx = {
        r.target_assertion_index: r.target_assertion_hint for r in suite.results
    }
    self.assertEqual(
        by_idx,
        {0: 'x must be positive', 1: 'expected y matching x, got'},
    )

  def test_num_assertions_and_unblocked_duplicate_sampling(self):
    """Tests `num_assertions`, `block_in_solver=False`, `allow_duplicate`."""
    no_assert_mod = ir.Module.parse(_NO_ASSERTIONS_IR, context=self.ctx)
    no_assert_gen = z3_emitter_lib.Z3InputGenerator(
        no_assert_mod, 'test.NoAssertOp', assert_verifier=False
    )
    self.assertEqual(
        negative_sampler.NegativeSampler(no_assert_gen).num_assertions, 0
    )

    needle_mod = ir.Module.parse(_NEEDLE_VIOLATION_IR, context=self.ctx)
    needle_gen = z3_emitter_lib.Z3InputGenerator(
        needle_mod, 'test.NeedleOp', assert_verifier=False
    )
    ns = negative_sampler.NegativeSampler(needle_gen)
    self.assertEqual(ns.num_assertions, 1)

    first = ns.sample_invalid_for_assertion(
        0, block_in_solver=False, allow_duplicate=False
    )
    self.assertIsNotNone(first)
    self.assertEqual(first.flat_assignment, {'x': 42})

    # Duplicate rejected when `allow_duplicate=False`, without exhausting k=0.
    self.assertIsNone(
        ns.sample_invalid_for_assertion(
            0, block_in_solver=False, allow_duplicate=False
        )
    )
    self.assertNotIn(0, ns._exhausted_assertions)
    self.assertNotIn(0, ns._infeasible_assertions)

    # Repeating with `allow_duplicate=True` continues to succeed.
    second = ns.sample_invalid_for_assertion(
        0, block_in_solver=False, allow_duplicate=True
    )
    self.assertIsNotNone(second)
    self.assertEqual(second.flat_assignment, {'x': 42})

    # Infeasible assertion still records `_infeasible_assertions` cleanly.
    finite_mod = ir.Module.parse(_FINITE_VIOLATION_IR, context=self.ctx)
    finite_gen = z3_emitter_lib.Z3InputGenerator(
        finite_mod, 'test.FiniteViolationOp', assert_verifier=False
    )
    finite_ns = negative_sampler.NegativeSampler(finite_gen)
    self.assertEqual(finite_ns.num_assertions, 3)
    self.assertIsNone(
        finite_ns.sample_invalid_for_assertion(
            1, block_in_solver=False, allow_duplicate=False
        )
    )
    self.assertIn(1, finite_ns._infeasible_assertions)
    self.assertIsNotNone(
        finite_ns.sample_invalid_for_assertion(
            2, block_in_solver=False, allow_duplicate=True
        )
    )


if __name__ == '__main__':
  absltest.main()
