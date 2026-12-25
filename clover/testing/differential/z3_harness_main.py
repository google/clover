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

"""Generic Z3 Verifier Test Harness for Clover.

Checks that verifier assertions are non-vacuous (sat-when-true), prefix-valid
single-fault violable (sat-when-false), that divergence annotations reference
valid sections in findings documentation, and that valid generative samples can
be drawn.
"""

from collections.abc import Sequence

from absl import app
from absl import flags
from absl import logging
from clover import clover_dialect
from clover.sampler import schema as schema_lib
from clover.testing import mlir_bridge
from clover.testing.differential import diff_config
from clover.testing.differential import divergence
from clover.z3_emitter import assertions
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
import z3

DEFAULT_SEED = 42
# Z3 resource limit per solver check. `z3_utils.set_rlimit` disables nlsat
# so child resource limits cannot starve nonlinear checks; 50M gives ample
# headroom for nonlinear shape checks (which exceed 10M on some schedules).
SOLVER_RLIMIT = 50_000_000

_CLOVER_IR = flags.DEFINE_string(
    'clover_ir', None, 'Path to compiled .clover.mlir file.'
)
_CPP_VERIFIER_SRC = flags.DEFINE_string(
    'cpp_verifier_src',
    None,
    'Optional path to generated C++ verifier source or header to verify'
    ' site-index alignment against Z3.',
)
_DIFF_CONFIG = flags.DEFINE_multi_string(
    'diff_config',
    [],
    'Optional per-dialect `*_diff_config.json` files; only `bounds` is used'
    ' here (see `diff_config.py`).',
)
_FINDINGS_DOC = flags.DEFINE_string(
    'findings_doc', None, 'Optional path to FINDINGS_*.md document.'
)
_NUM_SAMPLES = flags.DEFINE_integer(
    'num_samples', 3, 'Number of valid samples to draw per op via gen.next().'
)
_OPS = flags.DEFINE_string(
    'ops', '*', 'Comma-separated op names to check, or * for all ops.'
)


def filter_op_names(all_ops: Sequence[str], requested: str) -> list[str]:
  """Filters `all_ops` using `requested` (comma-separated or '*')."""
  return divergence.filter_op_names(all_ops, requested, strict=True)


def find_all_op_names(module: ir.Module) -> list[str]:
  """Discovers all verified operation struct names declared in `module`."""
  return divergence.find_all_op_names(module)


def verify_op_z3(
    module: ir.Module,
    op_name: str,
    *,
    doc_text: str | None = None,
    doc_path: str | None = None,
    num_samples: int = 3,
    bounds_overrides: dict[str, int] | None = None,
) -> int:
  """Verifies non-vacuity, violability, annotations, and sampling for `op_name`.

  Args:
    module: The Clover IR MLIR module.
    op_name: The operation name (e.g. `'test.BroadcastOp'`).
    doc_text: Optional contents of findings documentation.
    doc_path: Optional path to findings documentation.
    num_samples: Number of valid samples to draw.
    bounds_overrides: Keyword overrides for `mlir_bridge.default_bounds`, from
      the op's diff-config `bounds` entry.

  Returns:
    The number of assertion sites verified.
  """
  overrides = bounds_overrides or {}
  bounds = mlir_bridge.default_bounds(module, op_name, **overrides)
  gen = z3_emitter_lib.Z3InputGenerator(
      module, op_name, bounds=bounds, default_bound=16, track_assertions=True
  )
  gen.solver.set('timeout', 0)
  z3_utils.set_rlimit(gen.solver, SOLVER_RLIMIT)
  gen.solver.set('random_seed', DEFAULT_SEED)
  gen.solver.set('smt.random_seed', DEFAULT_SEED)

  # 1. Validate divergence annotations
  for site in gen.assertion_sites:
    if site.divergence is not None:
      if doc_text is None or doc_path is None:
        raise ValueError(
            f'Operation {op_name} has divergence {site.divergence!r} at'
            f' {site.loc_str}, but findings_doc was not provided.'
        )
      spec = divergence.parse_divergence(site.divergence)
      divergence.validate_divergence_against_doc(spec, doc_path, doc_text)

  # 2. Add domain axioms
  schema = schema_lib.build_schema(
      gen,
      max_rank=overrides.get('max_rank', 6),
      max_seq_len=overrides.get('max_seq_len', 10),
  )
  schema_lib.add_domain_axioms(
      gen,
      schema,
      static_shapes_only=False,
      min_dim=0,
      max_dim=overrides.get('max_int_attr', 16),
      max_tensor_size=4096,
      enforce_constant_element_count=False,
      restrict_elem_types_to_declared=False,
  )

  # 3. Check non-vacuous (sat-when-true) and violable (sat-when-false)
  all_switches = [s.switch for s in gen.assertion_sites]
  for i, site in enumerate(gen.assertion_sites):
    # Sat-when-true: reachable and satisfiable with all assertions active.
    # Otherwise the site is still non-vacuous if its guard is reachable with
    # the earlier asserts held (and the op is satisfiable at all): a guarded
    # assert that fails whenever its guard holds is a branch rejection, e.g.
    # `if mode == 4: assert msg != 'nested 4'` in e2e `test.MessagesOp`, not a
    # vacuous check.
    gen.solver.push()
    gen.solver.add(site.guard_active_expr())
    res_true = gen.solver.check(*all_switches)
    gen.solver.pop()
    check_prefix_switches = assertions.prefix_switches_for_site(
        gen.assertion_sites, i
    )
    if res_true != z3.sat:
      guard_expr = (
          assertions.guard_reachable_first_expr(gen.assertion_sites, i)
          if assertions.is_tracked_site(site)
          else site.guard_active_expr()
      )
      if not (
          gen.solver.check(*all_switches) == z3.sat
          and gen.solver.check(*check_prefix_switches, guard_expr) == z3.sat
      ):
        raise AssertionError(
            f'Assertion #{site.index} in {op_name} ({site.loc_str}) is vacuous'
            f' (sat-when-true failed: {res_true}). Hint: {site.message_hint!r}'
        )

    # Sat-when-false: violable under prefix validity
    div_kind = ''
    if site.divergence:
      div_kind = divergence.parse_divergence(site.divergence).kind

    gen.solver.push()
    gen.solver.add(assertions.violate_first_expr(gen.assertion_sites, i))
    res_false = gen.solver.check(*check_prefix_switches)
    gen.solver.pop()

    if div_kind == 'sampler-unviolable':
      if res_false != z3.unsat:
        raise AssertionError(
            f'Assertion #{site.index} in {op_name} ({site.loc_str}) is marked'
            f' sampler-unviolable but sat-when-false returned {res_false}'
            f' (expected unsat). Hint: {site.message_hint!r}'
        )
    elif res_false != z3.sat:
      raise AssertionError(
          f'Assertion #{site.index} in {op_name} ({site.loc_str}) is not'
          ' violable under prefix validity (sat-when-false failed:'
          f' {res_false}). Hint: {site.message_hint!r}'
      )

  # 4. Generative sampling with all assertions active
  gen.solver.add(*all_switches)
  samples = []
  for _ in range(num_samples):
    try:
      s = gen.next()
      samples.append(s)
    except StopIteration:
      break
  if num_samples > 0 and not samples:
    raise AssertionError(
        f'Failed to generate any valid samples for op: {op_name}'
    )

  logging.info(
      'Verified op %s: %d assertion sites (sat-when-true and sat-when-false),'
      ' %d valid samples produced.',
      op_name,
      len(gen.assertion_sites),
      len(samples),
  )
  return len(gen.assertion_sites)


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many positional arguments.')
  if not _CLOVER_IR.value:
    raise app.UsageError('--clover_ir must be specified.')

  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown(ctx):
    with open(_CLOVER_IR.value, 'r', encoding='utf-8') as f:
      module_text = f.read()
    module = ir.Module.parse(module_text, ctx)

    doc_text = None
    if _FINDINGS_DOC.value:
      with open(_FINDINGS_DOC.value, 'r', encoding='utf-8') as f:
        doc_text = f.read()

    all_ops = find_all_op_names(module)
    selected_ops = filter_op_names(all_ops, _OPS.value)
    if not selected_ops:
      raise ValueError(
          f'No operations found in {_CLOVER_IR.value} matching'
          f' ops={_OPS.value!r}. Available ops: {all_ops}'
      )

    config = diff_config.load_diff_configs(_DIFF_CONFIG.value)
    diff_config.validate_against_ops(config, all_ops)

    total_sites = 0
    for op_name in selected_ops:
      total_sites += verify_op_z3(
          module,
          op_name,
          doc_text=doc_text,
          doc_path=_FINDINGS_DOC.value,
          num_samples=_NUM_SAMPLES.value,
          bounds_overrides=dict(config.for_op(op_name).bounds),
      )

    if _CPP_VERIFIER_SRC.value:
      divergence.verify_cpp_z3_site_alignment(
          module, _CPP_VERIFIER_SRC.value, selected_ops
      )
      logging.info(
          'Verified site alignment with C++ verifier: %s',
          _CPP_VERIFIER_SRC.value,
      )

    print(
        f'All {len(selected_ops)} operations verified successfully'
        f' ({total_sites} assertion sites checked).'
    )


if __name__ == '__main__':
  app.run(main)
