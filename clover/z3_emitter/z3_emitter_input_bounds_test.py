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

"""Unit tests for Z3 emitter input bounds and bound validation."""

import re
from typing import Any, cast
from unittest import mock

from absl.testing import absltest
from clover import utils as clover_utils
from clover.z3_emitter import bounds as z3_bounds
from clover.z3_emitter import domain
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3


class Z3EmitterInputBoundsTest(z3_emitter_test_lib.Z3EmitterTestBase):

  def _bound_test_module(self) -> ir.Module:
    """Returns a `test.BoundOp` module with tensor and sequence attributes."""
    opt_shape = '!clover.optional<!clover.list<si64>>'
    opt_pad = '!clover.optional<!clover.list<i32>>'
    mlir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = {opt_shape}}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.BoundOp",
        members = [
          {{name = "block_size", type = !clover.list<i32>}},
          {{name = "flag", type = i1}},
          {{name = "input", type = !clover.typeref<tensor>}},
          {{name = "mode", type = i32}},
          {{name = "padding", type = {opt_pad}}},
          {{name = "runtime_in", type = !clover.runtime_type}}
        ]
      }} : () -> ()
      func.func @verify_test.BoundOp(%arg0: !clover.typeref<test.BoundOp>) attributes {{clover_base_op = "test.BoundOp"}} {{
        func.return
      }}
    }}
    """
    return ir.Module.parse(mlir_text, context=self.ctx)

  def test_bounds_honored_for_tensor_rank_and_sequence_attributes(self):
    """Configured `bounds` cap tensor ranks, sequence lengths, and int attrs."""
    module = self._bound_test_module()
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.BoundOp',
        bounds={
            'len(block_size)': 2,
            'len( self.input.shape )': 3,
            'self.mode': 5,
            'len(padding)': 4,
            'len(runtime_in.shape)': 1,
        },
    )
    op = generator.inputs[0].expr
    opt_shape_sort = domain.get_or_create_sort(
        generator, '!clover.optional<!clover.list<si64>>'
    )
    opt_pad_sort = domain.get_or_create_sort(
        generator, '!clover.optional<!clover.list<i32>>'
    )
    tensor_sort = generator.clover_to_z3_sort[
        generator.name_to_clover_type['tensor']
    ]

    in_shape_opt = op.members.input.members.shape
    in_shape = opt_shape_sort.val(in_shape_opt)
    self._assert_admits(
        generator,
        z3.And(opt_shape_sort.is_some(in_shape_opt), z3.Length(in_shape) == 3),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(opt_shape_sort.is_some(in_shape_opt), z3.Length(in_shape) == 4),
        z3.unsat,
    )

    block_size = op.members.block_size
    self._assert_admits(generator, z3.Length(block_size) == 2, z3.sat)
    self._assert_admits(generator, z3.Length(block_size) == 3, z3.unsat)

    self._assert_admits(generator, op.members.mode == 5, z3.sat)
    self._assert_admits(generator, op.members.mode == 6, z3.unsat)

    pad_opt = op.members.padding
    pad_seq = opt_pad_sort.val(pad_opt)
    self._assert_admits(
        generator,
        z3.And(opt_pad_sort.is_some(pad_opt), z3.Length(pad_seq) == 4),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(opt_pad_sort.is_some(pad_opt), z3.Length(pad_seq) == 5),
        z3.unsat,
    )

    rt_in = op.members.runtime_in
    rt_shape_opt = tensor_sort.unwrap_fn(rt_in).members.shape
    rt_shape = opt_shape_sort.val(rt_shape_opt)
    self._assert_admits(
        generator,
        z3.And(
            tensor_sort.is_fn(rt_in),
            opt_shape_sort.is_some(rt_shape_opt),
            z3.Length(rt_shape) == 1,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            tensor_sort.is_fn(rt_in),
            opt_shape_sort.is_some(rt_shape_opt),
            z3.Length(rt_shape) == 2,
        ),
        z3.unsat,
    )

    # Also verify that generated samples via `next()` never exceed
    # `len(input.shape)`: requiring rank >= 3 under `len(input.shape)=3` yields
    # a rank-3 sample, while requiring rank >= 4 raises `StopIteration`.
    generator.solver.push()
    generator.solver.add(
        opt_shape_sort.is_some(in_shape_opt),
        z3.Length(in_shape) >= 3,
    )
    sample = generator.next()
    self.assertRegex(
        sample, r'input=tensor\(shape=\[[^,\]]+, [^,\]]+, [^,\]]+\]'
    )
    generator.solver.pop()

    generator.solver.add(
        opt_shape_sort.is_some(in_shape_opt),
        z3.Length(in_shape) >= 4,
    )
    with self.assertRaises(StopIteration):
      generator.next()

  def test_no_bounds_passed_leaves_sequences_unbounded(self):
    """When `bounds` is omitted, existing unbounded behavior is unchanged."""
    module = self._bound_test_module()
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test.BoundOp')
    op = generator.inputs[0].expr
    opt_shape_sort = domain.get_or_create_sort(
        generator, '!clover.optional<!clover.list<si64>>'
    )
    in_shape_opt = op.members.input.members.shape
    in_shape = opt_shape_sort.val(in_shape_opt)

    self._assert_admits(
        generator,
        z3.And(opt_shape_sort.is_some(in_shape_opt), z3.Length(in_shape) == 10),
        z3.sat,
    )
    self._assert_admits(
        generator, z3.Length(op.members.block_size) == 10, z3.sat
    )

  def test_bound_key_canonicalization_and_location_keys(self):
    """Whitespace, `self.` prefixes, and location keys canonicalize cleanly."""
    for raw_key in (
        'len(input.shape)',
        '  len(input.shape)  ',
        'len(self.input.shape)',
        'len( self.input.shape )',
        'len( self . input . shape )',
    ):
      with self.subTest(raw_key=raw_key):
        self.assertEqual(
            z3_bounds.canonicalize_bound_key(raw_key),
            'len(input.shape)',
        )

    for raw_key in (
        'max(input.shape)',
        '  max(input.shape)  ',
        'max(self.input.shape)',
        'max( self.input.shape )',
        'max( self . input . shape )',
    ):
      with self.subTest(raw_key=raw_key):
        self.assertEqual(
            z3_bounds.canonicalize_bound_key(raw_key),
            'max(input.shape)',
        )

    for raw_key in ('axis', '  axis  ', 'self.axis', ' self . axis '):
      with self.subTest(raw_key=raw_key):
        self.assertEqual(
            z3_bounds.canonicalize_bound_key(raw_key),
            'axis',
        )

    for loc_key in ('pooling:42', '  pooling:0#1  ', 'my-op.dsl:10#2'):
      with self.subTest(loc_key=loc_key):
        parsed = z3_bounds.parse_bound_key(loc_key)
        self.assertEqual(parsed.kind, 'location')
        self.assertEqual(parsed.canonical, loc_key.strip())
        self.assertIsNone(parsed.path)

    self.assertEqual(
        z3_bounds.parse_bound_flags([
            'len( self.input.shape )=6',
            'max( self.input.shape )=16',
            'len(block_size)=2',
            'max(block_size)=8',
            'self.mode=3',
            'pooling:0#1=4',
        ]),
        {
            'len(input.shape)': 6,
            'max(input.shape)': 16,
            'len(block_size)': 2,
            'max(block_size)': 8,
            'mode': 3,
            'pooling:0#1': 4,
        },
    )

  def test_rejected_bound_key_syntax(self):
    """Arithmetic, subscripts, other calls, constants, and >256-char keys fail."""
    long_key = 'a' * 257
    rejected_keys = (
        '',
        '   ',
        '42',
        'True',
        '"input"',
        'self',
        'len(self)',
        'max(self)',
        'self.self.axis',
        'len(x.shape) + 1',
        'x.shape[0]',
        'len(x.shape[0])',
        'max(x.shape[0])',
        'abs(axis)',
        "__import__('os')",
        'len()',
        'max()',
        'len(a, b)',
        'max(a, b)',
        'len(a, k=1)',
        'max(a, k=1)',
        'len(*a)',
        '[x for x in s]',
        'lambda x: x',
        'a = 1',
        'axis # comment',
        'pooling:0 #1',
        'len(\ninput.shape)',
        long_key,
    )
    for bad_key in rejected_keys:
      with self.subTest(bad_key=bad_key):
        with self.assertRaisesRegex(
            ValueError,
            r'Invalid bound key .*expected len\(<path>\), max\(<path>\),'
            r' <path>',
        ):
          z3_bounds.parse_bound_key(bad_key)

  def test_unknown_type_mismatched_and_duplicate_bounds_rejected(self):
    """Unknown paths, type mismatches, duplicates, and bad flags raise ValueError."""
    module = self._bound_test_module()
    expected_valid = (
        'valid keys: len(block_size), len(input.shape), len(padding),'
        ' len(runtime_in.shape), max(block_size), max(input.shape),'
        ' max(padding), max(runtime_in.shape), mode'
    )

    # Unknown paths (including legacy `.rank` spelling) list valid keys.
    for bad_key in (
        'len(unknown.shape)',
        'max(unknown.shape)',
        'unknown',
        'input.rank',
        'len(input.rank)',
        'flag',
        'input',
        'len(mode.shape)',
    ):
      with self.subTest(bad_key=bad_key):
        with self.assertRaisesRegex(
            ValueError,
            rf"Unknown bound key\(s\): '{re.escape(bad_key)}';"
            rf' {re.escape(expected_valid)}',
        ):
          z3_emitter_lib.Z3InputGenerator(
              module, 'test.BoundOp', bounds={bad_key: 4}
          )

    # Type mismatches: `len(<int>)`, `max(<int>)`, and bare `<list_path>` list
    # valid keys.
    for mismatch_key in (
        'len(mode)',
        'len(self.mode)',
        'max(mode)',
        'max(self.mode)',
        'input.shape',
        'self.input.shape',
        'block_size',
        'padding',
        'runtime_in.shape',
    ):
      with self.subTest(mismatch_key=mismatch_key):
        with self.assertRaisesRegex(
            ValueError,
            rf'Type mismatch for bound key .*{re.escape(expected_valid)}',
        ):
          z3_emitter_lib.Z3InputGenerator(
              module, 'test.BoundOp', bounds={mismatch_key: 4}
          )

    # Duplicate canonical keys via `bounds=`.
    with self.assertRaisesRegex(
        ValueError,
        r"Duplicate bound key .*canonical: 'len\(input\.shape\)'",
    ):
      z3_emitter_lib.Z3InputGenerator(
          module,
          'test.BoundOp',
          bounds={'len(self.input.shape)': 2, 'len(input.shape)': 4},
      )
    with self.assertRaisesRegex(
        ValueError,
        r"Duplicate bound key .*canonical: 'max\(input\.shape\)'",
    ):
      z3_emitter_lib.Z3InputGenerator(
          module,
          'test.BoundOp',
          bounds={'max(self.input.shape)': 2, 'max(input.shape)': 4},
      )
    with self.assertRaisesRegex(
        ValueError,
        r"Duplicate bound key .*canonical: 'mode'",
    ):
      z3_emitter_lib.Z3InputGenerator(
          module,
          'test.BoundOp',
          bounds={'self.mode': 2, 'mode': 4},
      )

    # Duplicate canonical keys via `--z3_bound`.
    with self.assertRaisesRegex(
        ValueError,
        r"Duplicate --z3_bound key .*canonical: 'len\(input\.shape\)'",
    ):
      z3_bounds.parse_bound_flags([
          'len(self.input.shape)=2',
          'len( input.shape )=4',
      ])

    for bad_val in (-1, True):
      with self.subTest(bad_val=bad_val):
        with self.assertRaisesRegex(
            ValueError,
            r"Bound for 'len\(input\.shape\)' must be a non-negative integer",
        ):
          z3_emitter_lib.Z3InputGenerator(
              module, 'test.BoundOp', bounds={'len(input.shape)': bad_val}
          )

    for bad_entry in (
        'no_equals',
        '=5',
        'len(input.shape)=',
        'len(input.shape)=abc',
        'len(input.shape)=-1',
        'a=b=5',
    ):
      with self.subTest(bad_entry=bad_entry):
        with self.assertRaises(ValueError):
          z3_bounds.parse_bound_flags([bad_entry])

  def test_max_bounds_honored_for_tensor_shape_and_sequence_attributes(self):
    """`max(<path>)` caps static shape dims and integer sequence elements."""
    module = self._bound_test_module()
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.BoundOp',
        bounds={
            'len(input.shape)': 3,
            'max( self.input.shape )': 16,
            'max(block_size)': 8,
            'max(padding)': 4,
            'max(runtime_in.shape)': 10,
        },
    )
    op = generator.inputs[0].expr
    opt_shape_sort = domain.get_or_create_sort(
        generator, '!clover.optional<!clover.list<si64>>'
    )
    opt_pad_sort = domain.get_or_create_sort(
        generator, '!clover.optional<!clover.list<i32>>'
    )
    tensor_sort = generator.clover_to_z3_sort[
        generator.name_to_clover_type['tensor']
    ]

    in_shape_opt = op.members.input.members.shape
    in_shape = opt_shape_sort.val(in_shape_opt)
    # Static extent up to 16 is admitted; 17 is rejected; DYNAMIC_DIM is
    # admitted.
    self._assert_admits(
        generator,
        z3.And(
            opt_shape_sort.is_some(in_shape_opt),
            z3.Length(in_shape) == 2,
            in_shape[0] == 16,
            in_shape[1] == clover_utils.DYNAMIC_DIM,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            opt_shape_sort.is_some(in_shape_opt),
            z3.Length(in_shape) >= 1,
            in_shape[0] == 17,
        ),
        z3.unsat,
    )

    block_size = op.members.block_size
    self._assert_admits(
        generator,
        z3.And(z3.Length(block_size) == 2, block_size[1] == 8),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(z3.Length(block_size) == 2, block_size[1] == 9),
        z3.unsat,
    )

    pad_opt = op.members.padding
    pad_seq = opt_pad_sort.val(pad_opt)
    self._assert_admits(
        generator,
        z3.And(
            opt_pad_sort.is_some(pad_opt),
            z3.Length(pad_seq) == 1,
            pad_seq[0] == 4,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            opt_pad_sort.is_some(pad_opt),
            z3.Length(pad_seq) == 1,
            pad_seq[0] == 5,
        ),
        z3.unsat,
    )

    rt_in = op.members.runtime_in
    rt_shape_opt = tensor_sort.unwrap_fn(rt_in).members.shape
    rt_shape = opt_shape_sort.val(rt_shape_opt)
    self._assert_admits(
        generator,
        z3.And(
            tensor_sort.is_fn(rt_in),
            opt_shape_sort.is_some(rt_shape_opt),
            z3.Length(rt_shape) == 1,
            rt_shape[0] == 10,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            tensor_sort.is_fn(rt_in),
            opt_shape_sort.is_some(rt_shape_opt),
            z3.Length(rt_shape) == 1,
            rt_shape[0] == 11,
        ),
        z3.unsat,
    )

    # Requiring a 2-D static shape with extent > 16 fails under
    # `max(input.shape)=16`, while extent >= 16 produces `[16, 16]`.
    generator.solver.push()
    generator.solver.add(
        opt_shape_sort.is_some(in_shape_opt),
        z3.Length(in_shape) == 2,
        in_shape[0] >= 16,
        in_shape[1] >= 16,
    )
    self.assertIn('input=tensor(shape=[16, 16]', generator.next())
    with self.assertRaises(StopIteration):
      generator.solver.add(in_shape[0] >= 17)
      generator.next()
    generator.solver.pop()

    # Non-integer list rejects `max(<path>)` with a clear type-mismatch message.
    str_list_mlir = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.StrListOp",
        members = [{name = "names", type = !clover.list<!clover.string>}]
      } : () -> ()
      func.func @verify_test.StrListOp(%arg0: !clover.typeref<test.StrListOp>) attributes {clover_base_op = "test.StrListOp"} {
        func.return
      }
    }
    """
    str_module = ir.Module.parse(str_list_mlir, context=self.ctx)
    with self.assertRaisesRegex(
        ValueError,
        r"Type mismatch for bound key 'max\(names\)': max\(<path>\) requires"
        r" a list of integers or tensor shape, but 'names' has type"
        r" list<str>; use 'len\(names\)' instead; valid keys: len\(names\)",
    ):
      z3_emitter_lib.Z3InputGenerator(
          str_module, 'test.StrListOp', bounds={'max(names)': 4}
      )

  def test_default_bound_populates_required_bounds_in_single_pass(self):
    """`default_bound` populates `required_bounds` and `bounds` without a pre-pass."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.list<si64>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.DefaultBoundOp",
        members = [
          {name = "a", type = !clover.typeref<tensor>},
          {name = "b", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.DefaultBoundOp(%arg0: !clover.typeref<test.DefaultBoundOp>) attributes {clover_base_op = "test.DefaultBoundOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.DefaultBoundOp>) -> !clover.typeref<tensor>
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.DefaultBoundOp>) -> !clover.typeref<tensor>
        %a_shape = "clover.get_instance_member"(%a) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %b_shape = "clover.get_instance_member"(%b) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %len_a = "clover.call"(%a_shape) {callee = @len} : (!clover.list<si64>) -> i64
        %len_b = "clover.call"(%b_shape) {callee = @len} : (!clover.list<si64>) -> i64
        %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
        %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %i = %c0 to %len_a step %c1 : i64 {
          %ge0 = "clover.compare"(%i, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
        } loc("default_bound.clover":10:5)
        scf.for %j = %c0 to %len_b step %c1 : i64 {
          %ge0 = "clover.compare"(%j, %c0) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
        } loc("default_bound.clover":15:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.DefaultBoundOp',
        bounds={'len(b.shape)': 2},
        default_bound=3,
    )
    self.assertEqual(
        [b.key for b in generator.required_bounds],
        ['len(a.shape)', 'len(b.shape)'],
    )
    self.assertEqual(
        generator.bounds,
        {'len(a.shape)': 3, 'len(b.shape)': 2},
    )
    members = generator.inputs[0].expr.members
    a_shape = members.a.members.shape
    b_shape = members.b.members.shape
    self._assert_admits(generator, z3.Length(a_shape) == 3, z3.sat)
    self._assert_admits(generator, z3.Length(a_shape) == 4, z3.unsat)
    self._assert_admits(generator, z3.Length(b_shape) == 2, z3.sat)
    self._assert_admits(generator, z3.Length(b_shape) == 3, z3.unsat)

    for bad_default in (-1, True):
      with self.subTest(bad_default=bad_default):
        with self.assertRaisesRegex(
            ValueError, 'default_bound must be a non-negative integer'
        ):
          z3_emitter_lib.Z3InputGenerator(
              module,
              'test.DefaultBoundOp',
              default_bound=bad_default,
          )

  def test_tensor_list_rank_and_max_bounds_emit_ground_clauses(self):
    """`len(values.shape)` and `max(values.shape)` bound `list<tensor>` elements without quantifiers."""
    opt_shape = '!clover.optional<!clover.list<si64>>'
    mlir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = {opt_shape}}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.TensorListOp",
        members = [
          {{name = "values", type = !clover.list<!clover.typeref<tensor>>}}
        ]
      }} : () -> ()
      func.func @verify_test.TensorListOp(%arg0: !clover.typeref<test.TensorListOp>) attributes {{clover_base_op = "test.TensorListOp"}} {{
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.TensorListOp',
        bounds={
            'len(values)': 2,
            'len(values.shape)': 3,
            'max(values.shape)': 8,
        },
    )
    for assertion in generator.solver.assertions():
      self.assertFalse(self._contains_forall(assertion))

    values = generator.inputs[0].expr.members.values
    opt_shape_sort = domain.get_or_create_sort(generator, opt_shape)
    v0_shape_opt = values[0].members.shape
    v0_shape = opt_shape_sort.val(v0_shape_opt)
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(values) == 2,
            opt_shape_sort.is_some(v0_shape_opt),
            z3.Length(v0_shape) == 3,
            v0_shape[0] == 8,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(values) == 2,
            opt_shape_sort.is_some(v0_shape_opt),
            z3.Length(v0_shape) == 4,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(values) == 2,
            opt_shape_sort.is_some(v0_shape_opt),
            z3.Length(v0_shape) >= 1,
            v0_shape[0] == 9,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(values) == 2,
            opt_shape_sort.is_some(v0_shape_opt),
            z3.Length(v0_shape) >= 1,
            v0_shape[0] == -2,
        ),
        z3.unsat,
    )

  def test_runtime_type_list_rank_and_max_bounds_emit_ground_clauses(self):
    """`len(values.shape)` and `max(values.shape)` bound `list<runtime_type>` without quantifiers."""
    opt_shape = '!clover.optional<!clover.list<si64>>'
    mlir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = {opt_shape}}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.RuntimeListOp",
        members = [
          {{name = "values", type = !clover.list<!clover.runtime_type>}}
        ]
      }} : () -> ()
      func.func @verify_test.RuntimeListOp(%arg0: !clover.typeref<test.RuntimeListOp>) attributes {{clover_base_op = "test.RuntimeListOp"}} {{
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.RuntimeListOp',
        bounds={
            'len(values)': 2,
            'len(values.shape)': 3,
            'max(values.shape)': 8,
        },
    )
    for assertion in generator.solver.assertions():
      self.assertFalse(self._contains_forall(assertion))

    values = generator.inputs[0].expr.members.values
    tensor_sort = generator.clover_to_z3_sort[
        generator.name_to_clover_type['tensor']
    ]
    opt_shape_sort = domain.get_or_create_sort(generator, opt_shape)
    v0_rt = values[0]
    v0_shape_opt = tensor_sort.unwrap_fn(v0_rt).members.shape
    v0_shape = opt_shape_sort.val(v0_shape_opt)
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(values) == 2,
            tensor_sort.is_fn(v0_rt),
            opt_shape_sort.is_some(v0_shape_opt),
            z3.Length(v0_shape) == 3,
            v0_shape[0] == 8,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(values) == 2,
            tensor_sort.is_fn(v0_rt),
            opt_shape_sort.is_some(v0_shape_opt),
            z3.Length(v0_shape) == 4,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(values) == 2,
            tensor_sort.is_fn(v0_rt),
            opt_shape_sort.is_some(v0_shape_opt),
            z3.Length(v0_shape) >= 1,
            v0_shape[0] == 9,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            z3.Length(values) == 2,
            z3.Not(tensor_sort.is_fn(v0_rt)),
        ),
        z3.sat,
    )

  def test_analyze_verifier_inputs_single_walk_and_interleaved_constants(self):
    """`analyze_verifier_inputs` returns loop bounds and constant sources in one walk."""
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "type_meta"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [
          {name = "shape", type = !clover.list<si64>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.AnalyzeOp",
        members = [
          {name = "a", type = !clover.typeref<tensor>},
          {name = "b", type = !clover.typeref<tensor>},
          {name = "c", type = !clover.typeref<tensor>}
        ]
      } : () -> ()
      func.func @verify_test.AnalyzeOp(%arg0: !clover.typeref<test.AnalyzeOp>) attributes {clover_base_op = "test.AnalyzeOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %a = "clover.get_instance_member"(%arg0) {member_name = "a"} : (!clover.typeref<test.AnalyzeOp>) -> !clover.typeref<tensor>
        %b = "clover.get_instance_member"(%arg0) {member_name = "b"} : (!clover.typeref<test.AnalyzeOp>) -> !clover.typeref<tensor>
        %c = "clover.get_instance_member"(%arg0) {member_name = "c"} : (!clover.typeref<test.AnalyzeOp>) -> !clover.typeref<tensor>
        %c0_int = "clover.call"(%a) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        %c0_ints = "clover.call"(%b) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        %c1_int = "clover.call"(%c) {callee = @constant_int} : (!clover.typeref<tensor>) -> !clover.optional<si64>
        %c1_ints = "clover.call"(%a) {callee = @constant_ints} : (!clover.typeref<tensor>) -> !clover.optional<!clover.list<si64>>
        %a_shape = "clover.get_instance_member"(%a) {member_name = "shape"} : (!clover.typeref<tensor>) -> !clover.list<si64>
        %len_a = "clover.call"(%a_shape) {callee = @len} : (!clover.list<si64>) -> i64
        %zero = "clover.literal"() {value = 0 : i64} : () -> i64
        %one = "clover.literal"() {value = 1 : i64} : () -> i64
        scf.for %i = %zero to %len_a step %one : i64 {
          %ge0 = "clover.compare"(%i, %zero) {pred = 5 : i32} : (i64, i64) -> i1
          "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
        } loc("analyze_op.clover":12:5)
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    with mock.patch.object(
        z3_emitter_lib.Z3InputGenerator,
        '_for_bounds_query',
        wraps=z3_emitter_lib.Z3InputGenerator._for_bounds_query,
    ) as spy_query:
      req_bounds, const_sources = z3_emitter_lib.analyze_verifier_inputs(
          module, 'test.AnalyzeOp'
      )
      self.assertEqual(spy_query.call_count, 1)

    generator = z3_emitter_lib.Z3InputGenerator(
        module, 'test.AnalyzeOp', bounds={'len(a.shape)': 3}
    )
    self.assertEqual(req_bounds, generator.required_bounds)
    self.assertEqual([b.key for b in req_bounds], ['len(a.shape)'])
    self.assertEqual(
        req_bounds,
        z3_emitter_lib.list_required_bounds(module, 'test.AnalyzeOp'),
    )
    self.assertEqual(
        list(const_sources.items()),
        list(generator.constant_operand_sources.items()),
    )
    self.assertEqual(
        list(const_sources.items()),
        [
            (
                'constant_int_0',
                z3_emitter_lib.ConstantOperandSource(
                    kind=z3_emitter_lib.ConstantOperandKind.INT,
                    member_name='a',
                ),
            ),
            (
                'constant_ints_0',
                z3_emitter_lib.ConstantOperandSource(
                    kind=z3_emitter_lib.ConstantOperandKind.INTS,
                    member_name='b',
                ),
            ),
            (
                'constant_int_1',
                z3_emitter_lib.ConstantOperandSource(
                    kind=z3_emitter_lib.ConstantOperandKind.INT,
                    member_name='c',
                ),
            ),
            (
                'constant_ints_1',
                z3_emitter_lib.ConstantOperandSource(
                    kind=z3_emitter_lib.ConstantOperandKind.INTS,
                    member_name='a',
                ),
            ),
        ],
    )
    with self.assertRaises(TypeError):
      cast(Any, const_sources)['constant_int_0'] = (
          z3_emitter_lib.ConstantOperandSource(
              kind=z3_emitter_lib.ConstantOperandKind.INT,
              member_name='other',
          )
      )

  def test_constant_input_name_and_legacy_arg_bounds_enforced_by_solver(self):
    """Constructor bounds on `constant_int_0` and `constant_ints_0` (plus `arg{i}`) work."""
    opt_int = '!clover.optional<si64>'
    opt_ints = '!clover.optional<!clover.list<si64>>'
    mlir_text = f"""
    module {{
      "clover.declare_builtin_type"() {{sym_name = "type_meta"}} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "tensor",
        members = [
          {{name = "shape", type = {opt_ints}}},
          {{name = "element_type", type = !clover.clover_type<TYPE_META>}}
        ]
      }} : () -> ()
      "clover.declare_struct"() {{
        sym_name = "test.ConstBoundOp",
        members = [
          {{name = "a", type = !clover.typeref<tensor>}},
          {{name = "b", type = !clover.typeref<tensor>}}
        ]
      }} : () -> ()
      func.func @verify_test.ConstBoundOp(%arg0: !clover.typeref<test.ConstBoundOp>) attributes {{clover_base_op = "test.ConstBoundOp"}} {{
        %msg = "clover.literal"() {{value = "err"}} : () -> !clover.string
        %a = "clover.get_instance_member"(%arg0) {{member_name = "a"}} : (!clover.typeref<test.ConstBoundOp>) -> !clover.typeref<tensor>
        %b = "clover.get_instance_member"(%arg0) {{member_name = "b"}} : (!clover.typeref<test.ConstBoundOp>) -> !clover.typeref<tensor>
        %c_int = "clover.call"(%a) {{callee = @constant_int}} : (!clover.typeref<tensor>) -> {opt_int}
        %c_ints = "clover.call"(%b) {{callee = @constant_ints}} : (!clover.typeref<tensor>) -> {opt_ints}
        %none_ints = clover.literal unit -> {opt_ints}
        %has_ints = clover.compare %c_ints ne %none_ints : {opt_ints}
        scf.if %has_ints {{
          %vals = clover.get_instance_member %c_ints["value"] : ({opt_ints}) -> !clover.list<si64>
          %n = "clover.call"(%vals) {{callee = @len}} : (!clover.list<si64>) -> i64
          %zero = "clover.literal"() {{value = 0 : i64}} : () -> i64
          %one = "clover.literal"() {{value = 1 : i64}} : () -> i64
          scf.for %i = %zero to %n step %one : i64 {{
            %ge0 = "clover.compare"(%i, %zero) {{pred = 5 : i32}} : (i64, i64) -> i1
            "clover.assert_"(%ge0, %msg) : (i1, !clover.string) -> ()
          }} loc("const_bound.clover":20:7)
        }}
        func.return
      }}
    }}
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.ConstBoundOp',
        bounds={
            'constant_int_0': 7,
            'len(a.shape)': 2,
            'len(b.shape)': 2,
            'len(constant_ints_0)': 3,
            'max(constant_ints_0)': 12,
        },
    )
    for assertion in generator.solver.assertions():
      self.assertFalse(self._contains_forall(assertion))

    opt_int_sort = domain.get_or_create_sort(generator, opt_int)
    opt_ints_sort = domain.get_or_create_sort(generator, opt_ints)
    c_int = generator.inputs[1].expr
    c_ints = generator.inputs[2].expr
    self.assertEqual(str(c_int), 'constant_int_0')
    self.assertEqual(str(c_ints), 'constant_ints_0')
    c_ints_seq = opt_ints_sort.val(c_ints)

    self._assert_admits(
        generator,
        z3.And(opt_int_sort.is_some(c_int), opt_int_sort.val(c_int) == 7),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(opt_int_sort.is_some(c_int), opt_int_sort.val(c_int) == 8),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(opt_int_sort.is_some(c_int), opt_int_sort.val(c_int) == -5),
        z3.sat,
    )
    self._assert_admits(generator, z3.Not(opt_int_sort.is_some(c_int)), z3.sat)

    self._assert_admits(
        generator,
        z3.And(
            opt_ints_sort.is_some(c_ints),
            z3.Length(c_ints_seq) == 3,
            c_ints_seq[0] == 12,
            c_ints_seq[2] == -3,
        ),
        z3.sat,
    )
    self._assert_admits(
        generator,
        z3.And(opt_ints_sort.is_some(c_ints), z3.Length(c_ints_seq) == 4),
        z3.unsat,
    )
    self._assert_admits(
        generator,
        z3.And(
            opt_ints_sort.is_some(c_ints),
            z3.Length(c_ints_seq) >= 1,
            c_ints_seq[0] == 13,
        ),
        z3.unsat,
    )
    self._assert_admits(
        generator, z3.Not(opt_ints_sort.is_some(c_ints)), z3.sat
    )

    # Legacy `arg{i}` bound keys remain accepted and enforced identically.
    legacy_gen = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.ConstBoundOp',
        bounds={
            'arg1': 5,
            'len(arg2)': 2,
            'max(arg2)': 9,
        },
    )
    leg_int_sort = domain.get_or_create_sort(legacy_gen, opt_int)
    leg_ints_sort = domain.get_or_create_sort(legacy_gen, opt_ints)
    leg_c_int = legacy_gen.inputs[1].expr
    leg_c_ints = legacy_gen.inputs[2].expr
    leg_seq = leg_ints_sort.val(leg_c_ints)
    self._assert_admits(
        legacy_gen,
        z3.And(
            leg_int_sort.is_some(leg_c_int), leg_int_sort.val(leg_c_int) == 5
        ),
        z3.sat,
    )
    self._assert_admits(
        legacy_gen,
        z3.And(
            leg_int_sort.is_some(leg_c_int), leg_int_sort.val(leg_c_int) == 6
        ),
        z3.unsat,
    )
    self._assert_admits(
        legacy_gen,
        z3.And(
            leg_ints_sort.is_some(leg_c_ints),
            z3.Length(leg_seq) == 2,
            leg_seq[0] == 9,
        ),
        z3.sat,
    )
    self._assert_admits(
        legacy_gen,
        z3.And(leg_ints_sort.is_some(leg_c_ints), z3.Length(leg_seq) == 3),
        z3.unsat,
    )
    self._assert_admits(
        legacy_gen,
        z3.And(
            leg_ints_sort.is_some(leg_c_ints),
            z3.Length(leg_seq) >= 1,
            leg_seq[0] == 10,
        ),
        z3.unsat,
    )

    # Unknown and type-mismatched constant bound keys still raise ValueError.
    for unknown_key in (
        'constant_int_1',
        'len(constant_ints_1)',
        'max(constant_ints_1)',
        'unknown_const',
    ):
      with self.subTest(unknown_key=unknown_key):
        with self.assertRaisesRegex(ValueError, r'Unknown bound key\(s\)'):
          z3_emitter_lib.Z3InputGenerator(
              module,
              'test.ConstBoundOp',
              bounds={'len(constant_ints_0)': 2, unknown_key: 4},
          )
    for mismatch_key in (
        'len(constant_int_0)',
        'max(constant_int_0)',
        'constant_ints_0',
    ):
      with self.subTest(mismatch_key=mismatch_key):
        with self.assertRaisesRegex(ValueError, r'Type mismatch for bound key'):
          z3_emitter_lib.Z3InputGenerator(
              module,
              'test.ConstBoundOp',
              bounds={'len(constant_ints_0)': 2, mismatch_key: 4},
          )


if __name__ == '__main__':
  absltest.main()
