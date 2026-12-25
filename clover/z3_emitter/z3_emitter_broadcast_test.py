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

"""End-to-end Z3 tests for `lib/broadcast.clover` helpers."""

import ast
import json
from typing import Any

from absl.testing import absltest
from clover.cloverc import cloverc_lib
from clover.z3_emitter import domain
from clover.z3_emitter import utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3

_DYN = -9223372036854775808


def _ref_broadcast_two_shapes(s1: list[int], s2: list[int]) -> list[int] | None:
  """Reference implementation of `mlir::OpTrait::util::getBroadcastedShape`."""
  rank = max(len(s1), len(s2))
  padded1 = [1] * (rank - len(s1)) + list(s1)
  padded2 = [1] * (rank - len(s2)) + list(s2)
  out: list[int] = []
  for d1, d2 in zip(padded1, padded2):
    if d1 == 1:
      out.append(d2)
    elif d2 == 1:
      out.append(d1)
    elif d1 == _DYN:
      out.append(d2 if d2 > 1 else _DYN)
    elif d2 == _DYN:
      out.append(d1 if d1 > 1 else _DYN)
    elif d1 == d2:
      out.append(d1)
    else:
      return None
  return out


def _ref_verify_compatible_operand_broadcast(
    lhs: list[int] | None,
    rhs: list[int] | None,
    out: list[int] | None,
) -> bool:
  """Reference implementation of `verifyCompatibleOperandBroadcast` (`Traits.cpp`)."""
  ranked_operands = [s for s in (lhs, rhs) if s is not None]
  if not ranked_operands:
    return True
  bcast_shape: list[int] | None = []
  for s in ranked_operands:
    assert bcast_shape is not None
    bcast_shape = _ref_broadcast_two_shapes(bcast_shape, s)
    if bcast_shape is None:
      return False
  if out is None:
    return True
  assert bcast_shape is not None
  if len(out) < len(bcast_shape):
    return False
  suffix = out[len(out) - len(bcast_shape) :]
  return all(
      d1 == d2 or d1 == _DYN or d2 == _DYN
      for d1, d2 in zip(bcast_shape, suffix)
  )


_BROADCAST_SCHEMA = {
    'test_Dialect': {
        '!superclasses': ['Dialect'],
        'cppNamespace': '::test',
        'name': 'test',
    },
    'Tensor': {
        '!superclasses': ['TypeConstraint', 'Type', 'TensorOf'],
        'cppClassName': '::mlir::TensorType',
    },
    'test_BroadcastOp': {
        '!superclasses': ['Op'],
        'opDialect': {'def': 'test_Dialect'},
        'arguments': {
            'args': [
                [{'def': 'Tensor'}, 'lhs'],
                [{'def': 'Tensor'}, 'rhs'],
            ]
        },
        'results': {'args': [[{'def': 'Tensor'}, 'output']]},
    },
}


class Z3EmitterBroadcastTest(z3_emitter_test_lib.Z3EmitterTestBase):
  """Tests Z3 lowering and bound resolution for `lib/broadcast.clover`."""

  def _compile_broadcast_verifier(self, body: str) -> ir.Module:
    schema_file = self.create_tempfile(content=json.dumps(_BROADCAST_SCHEMA))
    indented = '\n'.join(f'    {line}' for line in body.strip().splitlines())
    source = (
        'import broadcast\n'
        'import clover\n\n'
        'class BroadcastOp(clover.Verifier, test.BroadcastOp):\n'
        '  def verify(self):\n'
        f'{indented}\n'
    )
    tree = ast.parse(source, filename='broadcast_test.clover')
    mlir_str = cloverc_lib.translate_verifier_module(
        tree,
        'broadcast_test.clover',
        schema_file.full_path,
        dialect_prefix='test',
        wrap_ssa_values=True,
    )
    return ir.Module.parse(mlir_str, context=self.ctx)

  def _shape_constraint(
      self,
      generator: z3_emitter_lib.Z3InputGenerator,
      tensor_expr: Any,
      shape: list[int] | None,
  ) -> Any:
    opt_shape_sort: Any = domain.get_or_create_sort(
        generator, '!clover.optional<!clover.list<si64>>'
    )
    shape_opt = utils.unwrap_value_expr(tensor_expr).members.shape
    if shape is None:
      return opt_shape_sort.is_none(shape_opt)
    return z3.And(
        opt_shape_sort.is_some(shape_opt),
        utils.seq_eq(opt_shape_sort.val(shape_opt), shape),
    )

  def _check_tensors(
      self,
      generator: z3_emitter_lib.Z3InputGenerator,
      lhs_shape: list[int] | None,
      rhs_shape: list[int] | None,
      out_shape: list[int] | None = None,
      check_out: bool = True,
  ) -> z3.CheckSatResult:
    members = generator.inputs[0].expr.members
    constraints = [
        self._shape_constraint(generator, members.lhs, lhs_shape),
        self._shape_constraint(generator, members.rhs, rhs_shape),
    ]
    if check_out:
      constraints.append(
          self._shape_constraint(generator, members.output, out_shape)
      )
    generator.solver.push()
    try:
      generator.solver.add(*constraints)
      return self._check(generator.solver)
    finally:
      generator.solver.pop()

  def test_broadcast_helpers_z3_no_location_keys(self):
    """All `broadcast` helpers resolve loop bounds to single inputs without location keys."""
    module = self._compile_broadcast_verifier("""
assert broadcast.tensors_broadcastable(self.lhs, self.rhs, self.output), "tensors"
if self.lhs.type.shape is not None and self.rhs.type.shape is not None:
  assert broadcast.shapes_compatible(self.lhs.type.shape, self.rhs.type.shape), "compat"
  assert broadcast.shapes_statically_compatible(self.lhs.type.shape, self.rhs.type.shape), "static"
  if self.output.type.shape is not None:
    assert broadcast.shapes_output_compatible(
        self.lhs.type.shape, self.rhs.type.shape, self.output.type.shape
    ), "output"
""")
    bounds_list = z3_emitter_lib.list_required_bounds(
        module, 'test.BroadcastOp'
    )
    self.assertNotEmpty(bounds_list)
    for b in bounds_list:
      self.assertNotIn(':', b.key)
    self.assertEqual(
        {b.key for b in bounds_list},
        {'len(lhs.shape)', 'len(output.shape)'},
    )

    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.BroadcastOp',
        bounds={b.key: 3 for b in bounds_list},
    )
    self.assertEqual(self._check(generator.solver), z3.sat)

  def test_broadcast_dim_and_right_aligned_dim_z3(self):
    """Tests `broadcast.dim` and `broadcast.right_aligned_dim` semantics in Z3."""
    module = self._compile_broadcast_verifier("""
assert (
    self.lhs.type.shape is not None
    and self.rhs.type.shape is not None
    and self.output.type.shape is not None
), "ranked"
assert broadcast.shapes_compatible(self.lhs.type.shape, self.rhs.type.shape), "compat"
expected_rank = (
    len(self.lhs.type.shape)
    if len(self.lhs.type.shape) > len(self.rhs.type.shape)
    else len(self.rhs.type.shape)
)
assert len(self.output.type.shape) == expected_rank, "rank"
for i in range(len(self.output.type.shape)):
  assert self.output.type.shape[i] == broadcast.right_aligned_dim(
      self.lhs.type.shape, self.rhs.type.shape, len(self.output.type.shape), i
  ), "dim"
""")
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.BroadcastOp',
        bounds={'len(lhs.shape)': 4, 'len(output.shape)': 4},
    )
    # Static and rank-extended cases.
    self.assertEqual(
        self._check_tensors(generator, [2, 1, 4], [3, 1], [2, 3, 4]),
        z3.sat,
    )
    self.assertEqual(
        self._check_tensors(generator, [2, 1, 4], [3, 1], [2, 5, 4]),
        z3.unsat,
    )
    # Scalar `[]` broadcast with `[2, 3]`.
    self.assertEqual(
        self._check_tensors(generator, [], [2, 3], [2, 3]),
        z3.sat,
    )
    # Dynamic/static mixing: `(?, 4) -> 4`, `(?, 1) -> ?`, `(?, ?) -> ?`.
    self.assertEqual(
        self._check_tensors(
            generator, [_DYN, _DYN, _DYN], [4, 1, _DYN], [4, _DYN, _DYN]
        ),
        z3.sat,
    )
    self.assertEqual(
        self._check_tensors(
            generator, [_DYN, _DYN, _DYN], [4, 1, _DYN], [_DYN, _DYN, _DYN]
        ),
        z3.unsat,
    )
    # Edge case from `Traits.cpp`: `(1, 0) -> 0`, whereas `(?, 0) -> ?`.
    self.assertEqual(
        self._check_tensors(generator, [1, _DYN], [0, 0], [0, _DYN]),
        z3.sat,
    )
    self.assertEqual(
        self._check_tensors(generator, [1, _DYN], [0, 0], [0, 0]),
        z3.unsat,
    )

  def test_shapes_compatible_vs_statically_compatible_z3(self):
    """Compares `shapes_compatible` and `shapes_statically_compatible` in Z3."""
    compat_mod = self._compile_broadcast_verifier("""
assert self.lhs.type.shape is not None and self.rhs.type.shape is not None, "ranked"
assert broadcast.shapes_compatible(self.lhs.type.shape, self.rhs.type.shape), "compat"
""")
    static_mod = self._compile_broadcast_verifier("""
assert self.lhs.type.shape is not None and self.rhs.type.shape is not None, "ranked"
assert broadcast.shapes_statically_compatible(self.lhs.type.shape, self.rhs.type.shape), "static"
""")
    compat_gen = z3_emitter_lib.Z3InputGenerator(
        compat_mod, 'test.BroadcastOp', bounds={'len(lhs.shape)': 4}
    )
    static_gen = z3_emitter_lib.Z3InputGenerator(
        static_mod, 'test.BroadcastOp', bounds={'len(lhs.shape)': 4}
    )

    # Static right-aligned broadcastable shapes pass both.
    for lhs, rhs in [([2, 3, 4], [4]), ([2, 1, 4], [3, 1]), ([], [2, 3])]:
      self.assertEqual(
          self._check_tensors(compat_gen, lhs, rhs, check_out=False), z3.sat
      )
      self.assertEqual(
          self._check_tensors(static_gen, lhs, rhs, check_out=False), z3.sat
      )

    # Static incompatible shapes fail both.
    for lhs, rhs in [([2, 3, 4], [2, 4]), ([3], [4])]:
      self.assertEqual(
          self._check_tensors(compat_gen, lhs, rhs, check_out=False), z3.unsat
      )
      self.assertEqual(
          self._check_tensors(static_gen, lhs, rhs, check_out=False), z3.unsat
      )

    # Dynamic dimension paired with 1 (`[2, ?, 4]` and `[1, 4]`, where `?`
    # pairs with `1`) is guaranteed broadcastable at runtime, so both pass.
    self.assertEqual(
        self._check_tensors(compat_gen, [2, _DYN, 4], [1, 4], check_out=False),
        z3.sat,
    )
    self.assertEqual(
        self._check_tensors(static_gen, [2, _DYN, 4], [1, 4], check_out=False),
        z3.sat,
    )

    # Dynamic dimension paired with non-1 (`[2, ?, 4]` and `[3, 4]`, or
    # `[?]` and `[?]`) passes `shapes_compatible` (`getBroadcastedShape`) but
    # fails `shapes_statically_compatible` (`staticallyKnownBroadcastable`).
    self.assertEqual(
        self._check_tensors(compat_gen, [2, _DYN, 4], [3, 4], check_out=False),
        z3.sat,
    )
    self.assertEqual(
        self._check_tensors(static_gen, [2, _DYN, 4], [3, 4], check_out=False),
        z3.unsat,
    )
    self.assertEqual(
        self._check_tensors(compat_gen, [_DYN], [_DYN], check_out=False),
        z3.sat,
    )
    self.assertEqual(
        self._check_tensors(static_gen, [_DYN], [_DYN], check_out=False),
        z3.unsat,
    )

  def test_shapes_output_compatible_and_tensors_broadcastable_z3(self):
    """Tests `shapes_output_compatible` and `tensors_broadcastable` in Z3."""
    out_mod = self._compile_broadcast_verifier("""
assert (
    self.lhs.type.shape is not None
    and self.rhs.type.shape is not None
    and self.output.type.shape is not None
), "ranked"
assert broadcast.shapes_output_compatible(
    self.lhs.type.shape, self.rhs.type.shape, self.output.type.shape
), "out"
""")
    out_gen = z3_emitter_lib.Z3InputGenerator(
        out_mod, 'test.BroadcastOp', bounds={'len(output.shape)': 4}
    )
    self.assertEqual(
        self._check_tensors(out_gen, [2, 1, 4], [3, 1], [2, 3, 4]), z3.sat
    )
    self.assertEqual(
        self._check_tensors(out_gen, [2, 1, 4], [3, 1], [2, _DYN, 4]), z3.sat
    )
    self.assertEqual(
        self._check_tensors(out_gen, [2, 1, 4], [3, 1], [1, 2, 3, 4]),
        z3.unsat,
    )
    self.assertEqual(
        self._check_tensors(out_gen, [2, 1, 4], [3, 1], [2, 5, 4]), z3.unsat
    )

    trait_mod = self._compile_broadcast_verifier("""
assert broadcast.tensors_broadcastable(self.lhs, self.rhs, self.output), "trait"
""")
    trait_gen = z3_emitter_lib.Z3InputGenerator(
        trait_mod,
        'test.BroadcastOp',
        bounds={'len(lhs.shape)': 4, 'len(output.shape)': 4},
    )
    # Unranked operand/result combinations.
    self.assertEqual(self._check_tensors(trait_gen, None, None, [2, 3]), z3.sat)
    self.assertEqual(
        self._check_tensors(trait_gen, [2, 1, 4], [3, 1], None), z3.sat
    )
    self.assertEqual(
        self._check_tensors(trait_gen, [2, 1, 4], [5], None), z3.unsat
    )
    self.assertEqual(
        self._check_tensors(trait_gen, [2, 1, 4], None, [7, 2, 1, 4]), z3.sat
    )
    self.assertEqual(
        self._check_tensors(trait_gen, [2, 1, 4], None, [7, 2, 3, 4]), z3.unsat
    )
    self.assertEqual(
        self._check_tensors(trait_gen, None, [3, 1], [7, 2, 5, 4]), z3.unsat
    )
    # Higher-rank result with compatible trailing suffix succeeds under
    # `ResultsBroadcastableShape`.
    self.assertEqual(
        self._check_tensors(trait_gen, [2, 1, 4], [3, 1], [9, 2, 3, 4]),
        z3.sat,
    )
    self.assertEqual(
        self._check_tensors(trait_gen, [2, 1, 4], [3, 1], [3, 4]),
        z3.unsat,
    )

  def _eval_tensor_shape(
      self,
      generator: z3_emitter_lib.Z3InputGenerator,
      model: z3.ModelRef,
      tensor_expr: Any,
  ) -> list[int] | None:
    opt_shape_sort: Any = domain.get_or_create_sort(
        generator, '!clover.optional<!clover.list<si64>>'
    )
    shape_opt = utils.unwrap_value_expr(tensor_expr).members.shape
    if not z3.is_true(
        model.eval(opt_shape_sort.is_some(shape_opt), model_completion=True)
    ):
      return None
    seq = opt_shape_sort.val(shape_opt)
    length = model.eval(z3.Length(seq), model_completion=True).as_long()
    return [
        model.eval(utils.seq_nth(seq, i), model_completion=True).as_long()
        for i in range(length)
    ]

  def test_tensors_broadcastable_sampling_z3(self):
    """Samples unconstrained, ranked, and invalid broadcast triples."""
    trait_mod = self._compile_broadcast_verifier("""
assert broadcast.tensors_broadcastable(self.lhs, self.rhs, self.output), "trait"
""")
    # `tensors_broadcastable` iterates over `len(lhs.shape)` (via
    # `shapes_compatible`) and `len(output.shape)`, so `Z3InputGenerator`
    # requires explicit unroll bounds for those two loop trip counts.
    trait_gen = z3_emitter_lib.Z3InputGenerator(
        trait_mod,
        'test.BroadcastOp',
        bounds={'len(lhs.shape)': 4, 'len(output.shape)': 4},
    )
    members = trait_gen.inputs[0].expr.members
    for _ in range(20):
      sample_str = trait_gen.next()
      self.assertIn('test.BroadcastOp(', sample_str)
      model = trait_gen._prior_models[-1]
      lhs_shape = self._eval_tensor_shape(trait_gen, model, members.lhs)
      rhs_shape = self._eval_tensor_shape(trait_gen, model, members.rhs)
      out_shape = self._eval_tensor_shape(trait_gen, model, members.output)
      self.assertTrue(
          _ref_verify_compatible_operand_broadcast(
              lhs_shape, rhs_shape, out_shape
          ),
          msg=(
              f'Invalid positive sample: lhs={lhs_shape}, rhs={rhs_shape},'
              f' out={out_shape}'
          ),
      )

    # Whole-model blocking in `next()` can satisfy all 20 unconstrained draws
    # by varying unconstrained `element_type` (`TypeMeta`) while leaving an
    # operand unranked (`shape=None`). Explicitly constrain all three tensors
    # to be ranked so ranked broadcast sampling is verified deterministically.
    opt_shape_sort: Any = domain.get_or_create_sort(
        trait_gen, '!clover.optional<!clover.list<si64>>'
    )
    trait_gen.solver.push()
    try:
      trait_gen.solver.add(
          opt_shape_sort.is_some(
              utils.unwrap_value_expr(members.lhs).members.shape
          ),
          opt_shape_sort.is_some(
              utils.unwrap_value_expr(members.rhs).members.shape
          ),
          opt_shape_sort.is_some(
              utils.unwrap_value_expr(members.output).members.shape
          ),
      )
      self.assertEqual(self._check(trait_gen.solver), z3.sat)
      for _ in range(5):
        sample_str = trait_gen.next()
        self.assertIn('test.BroadcastOp(', sample_str)
        self.assertNotIn('shape=None', sample_str)
        model = trait_gen._prior_models[-1]
        lhs_shape = self._eval_tensor_shape(trait_gen, model, members.lhs)
        rhs_shape = self._eval_tensor_shape(trait_gen, model, members.rhs)
        out_shape = self._eval_tensor_shape(trait_gen, model, members.output)
        self.assertIsNotNone(lhs_shape)
        self.assertIsNotNone(rhs_shape)
        self.assertIsNotNone(out_shape)
        self.assertTrue(
            _ref_verify_compatible_operand_broadcast(
                lhs_shape, rhs_shape, out_shape
            ),
            msg=(
                f'Invalid ranked positive sample: lhs={lhs_shape},'
                f' rhs={rhs_shape}, out={out_shape}'
            ),
        )
    finally:
      trait_gen.solver.pop()

    neg_mod = self._compile_broadcast_verifier("""
assert not broadcast.tensors_broadcastable(self.lhs, self.rhs, self.output), "not_trait"
""")
    neg_gen = z3_emitter_lib.Z3InputGenerator(
        neg_mod,
        'test.BroadcastOp',
        bounds={'len(lhs.shape)': 4, 'len(output.shape)': 4},
    )
    neg_members = neg_gen.inputs[0].expr.members
    for _ in range(20):
      sample_str = neg_gen.next()
      self.assertIn('test.BroadcastOp(', sample_str)
      model = neg_gen._prior_models[-1]
      lhs_shape = self._eval_tensor_shape(neg_gen, model, neg_members.lhs)
      rhs_shape = self._eval_tensor_shape(neg_gen, model, neg_members.rhs)
      out_shape = self._eval_tensor_shape(neg_gen, model, neg_members.output)
      self.assertFalse(
          _ref_verify_compatible_operand_broadcast(
              lhs_shape, rhs_shape, out_shape
          ),
          msg=(
              f'Unexpected valid negative sample: lhs={lhs_shape},'
              f' rhs={rhs_shape}, out={out_shape}'
          ),
      )


if __name__ == '__main__':
  absltest.main()
