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

"""Unit tests for z3_emitter.bounds."""

from typing import cast
from unittest import mock

from absl.testing import absltest
from clover import types as types_mod
from clover.z3_emitter import bounds as z3_bounds
from clover.z3_emitter import proxies
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils as z3_utils
from mlir import ir
from mlir.dialects import func
import z3


class BoundsTest(absltest.TestCase):
  """Unit tests for bound key parsing and required-bounds formatting."""

  def test_canonicalize_and_parse_bound_key(self):
    """Verifies `len(<path>)`, `max(<path>)`, `<path>`, and `<stem>:<line>`."""
    self.assertEqual(
        z3_bounds.parse_bound_key('len( self.input.shape )'),
        z3_bounds.ParsedBoundKey(
            canonical='len(input.shape)',
            kind='len',
            path='input.shape',
        ),
    )
    self.assertEqual(
        z3_bounds.parse_bound_key('max( self.input.shape )'),
        z3_bounds.ParsedBoundKey(
            canonical='max(input.shape)',
            kind='max',
            path='input.shape',
        ),
    )
    self.assertEqual(
        z3_bounds.canonicalize_bound_key(' self . axis '),
        'axis',
    )
    self.assertEqual(
        z3_bounds.parse_bound_key('  pooling:42#1  '),
        z3_bounds.ParsedBoundKey(
            canonical='pooling:42#1',
            kind='location',
            path=None,
        ),
    )

  def test_default_loc_stem(self):
    """Verifies fallback location stems derived from operation names."""
    self.assertEqual(z3_bounds.default_loc_stem('test.PoolingOp'), 'pooling')
    self.assertEqual(z3_bounds.default_loc_stem('test.Op'), 'op')
    self.assertEqual(z3_bounds.default_loc_stem(None), 'loop')

  def test_enclosing_loop_iv_dataclass(self):
    """Verifies EnclosingLoopIv attributes."""
    iv = z3.Int('i')
    lb = z3.IntVal(0)
    ub = z3.IntVal(10)
    enc = z3_bounds.EnclosingLoopIv(iv_sym=iv, lower_bound=lb, upper_bound=ub)
    self.assertEqual(enc.iv_sym, iv)
    self.assertEqual(enc.lower_bound, lb)
    self.assertEqual(enc.upper_bound, ub)

  def test_format_required_bounds_report(self):
    """Verifies empty, query, and missing-bounds report formatting."""
    self.assertEqual(
        z3_bounds.format_required_bounds_report([], op_name='test.PoolingOp'),
        'No required Z3 loop bounds for test.PoolingOp.',
    )
    req = [
        z3_bounds.RequiredBound(
            key='len(input.shape)',
            meaning='rank of `input` (tensor)',
            location='pooling.clover:10',
            example_flag="--z3_bound='len(input.shape)=4'",
        )
    ]
    query_report = z3_bounds.format_required_bounds_report(
        req, op_name='test.PoolingOp'
    )
    self.assertIn('Required Z3 loop bound(s) for test.PoolingOp:', query_report)
    self.assertIn('key: len(input.shape)', query_report)

    missing_report = z3_bounds.format_required_bounds_report(
        req, missing_only=True, op_name='test.PoolingOp'
    )
    self.assertIn(
        'Missing required Z3 loop bound(s) for test.PoolingOp (pass via'
        ' `bounds` or `--z3_bound`):',
        missing_report,
    )

  def test_inline_frame_call_key(self):
    """Verifies InlineFrame.call_key extraction."""
    with ir.Context() as ctx:
      ctx.allow_unregistered_dialects = True
      module = ir.Module.parse("""
        func.func @my_func(%arg0: i64, %arg1: i64) -> i64 {
          return %arg0 : i64
        }
      """)
      func_op = cast(func.FuncOp, module.body.operations[0])
      entry_args = list(func_op.regions[0].blocks[0].arguments)
      frame = z3_bounds.InlineFrame(
          func_op=func_op,
          arg_map={entry_args[0]: entry_args[1], entry_args[1]: entry_args[0]},
      )
      self.assertEqual(
          frame.call_key, ('my_func', (entry_args[1], entry_args[0]))
      )

  def test_loop_bound_resolver_context_managers(self):
    """Verifies LoopBoundResolver enclosing_loop and inline_frame contexts."""
    resolver = z3_bounds.LoopBoundResolver(
        domain_constraints=lambda expr, clover_type: [],
        function_ops={},
        get_or_create_sort_for_type=lambda t: z3.IntSort(),
        inputs=[],
        name_to_clover_type={},
        resolve_clover_type=lambda t: t,
        target_op_name='test.Op',
    )
    self.assertEqual(resolver.required_bounds, [])
    self.assertEqual(resolver.enclosing_loop_ivs, {})
    self.assertEqual(resolver.inline_frames, [])

    iv = z3.Int('i')
    lb = z3.IntVal(0)
    ub = z3.IntVal(5)
    with resolver.enclosing_loop(iv, lb, ub):
      self.assertIn(iv.get_id(), resolver.enclosing_loop_ivs)
      enc = resolver.enclosing_loop_ivs[iv.get_id()]
      self.assertEqual(enc.iv_sym, iv)
      self.assertEqual(enc.lower_bound, lb)
      self.assertEqual(enc.upper_bound, ub)
    self.assertEqual(resolver.enclosing_loop_ivs, {})

    with ir.Context() as ctx:
      ctx.allow_unregistered_dialects = True
      module = ir.Module.parse("""
        func.func @helper(%arg0: i64) -> i64 {
          return %arg0 : i64
        }
      """)
      func_op = cast(func.FuncOp, module.body.operations[0])
      operands = [func_op.regions[0].blocks[0].arguments[0]]
      with resolver.inline_frame(func_op, operands) as frame:
        self.assertEqual(len(resolver.inline_frames), 1)
        self.assertEqual(frame.call_key, ('helper', tuple(operands)))
      self.assertEqual(len(resolver.inline_frames), 0)

  def test_parse_bound_flags(self):
    """Verifies `--z3_bound` flag parsing and duplicate/invalid rejection."""
    self.assertEqual(
        z3_bounds.parse_bound_flags([
            'len(self.input.shape)=6',
            'max(self.input.shape)=16',
            'self.axis=3',
            'prelu:42=4',
        ]),
        {
            'len(input.shape)': 6,
            'max(input.shape)': 16,
            'axis': 3,
            'prelu:42': 4,
        },
    )
    with self.assertRaisesRegex(ValueError, 'Duplicate --z3_bound key'):
      z3_bounds.parse_bound_flags(['axis=1', 'self.axis=2'])
    with self.assertRaisesRegex(ValueError, 'must be a non-negative integer'):
      z3_bounds.parse_bound_flags(['axis=-1'])

  def test_enclosing_module_name_and_loop_location(self):
    """Verifies that clover.module attribute on enclosing func determines stem."""
    with ir.Context() as ctx:
      ctx.allow_unregistered_dialects = True
      module = ir.Module.parse("""
        func.func @helper() attributes {"clover.module" = "pkg_a.helpers"} {
          %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
          %c10 = "clover.literal"() {value = 10 : i64} : () -> i64
          %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
          scf.for %i = %c0 to %c10 step %c1 : i64 {
          } loc("helpers.clover":15:5)
          return
        }
      """)
      func_op = cast(func.FuncOp, module.body.operations[0])
      block = func_op.regions[0].blocks[0]
      for_op = [op for op in block.operations if op.name == 'scf.for'][0]
      resolver = z3_bounds.LoopBoundResolver(
          domain_constraints=lambda *args: [],
          function_ops={},
          get_or_create_sort_for_type=lambda *args: z3.IntSort(),
          inputs=[],
          name_to_clover_type={},
          resolve_clover_type=lambda t: t,
      )
      display_loc, loc_key = resolver.loop_location(for_op)
      self.assertEqual(display_loc, 'helpers.clover:15')
      self.assertEqual(loc_key, 'pkg_a.helpers:15')

  def test_duplicate_location_key_distinct_loops_raises(self):
    """Verifies that duplicate location keys across different sources raise ValueError."""
    with ir.Context() as ctx:
      ctx.allow_unregistered_dialects = True
      module = ir.Module.parse("""
        func.func @test() {
          %c0 = "clover.literal"() {value = 0 : i64} : () -> i64
          %c10 = "clover.literal"() {value = 10 : i64} : () -> i64
          %c1 = "clover.literal"() {value = 1 : i64} : () -> i64
          scf.for %i = %c0 to %c10 step %c1 : i64 {
          } loc("helpers.clover":10:5)
          scf.for %j = %c0 to %c10 step %c1 : i64 {
          } loc("helpers.clover":10:25)
          scf.for %k = %c0 to %c10 step %c1 : i64 {
          } loc("dir2/helpers.clover":10:5)
          return
        }
      """)
      func_op = cast(func.FuncOp, module.body.operations[0])
      block = func_op.regions[0].blocks[0]
      for_ops = [op for op in block.operations if op.name == 'scf.for']
      self.assertLen(for_ops, 3)
      resolver = z3_bounds.LoopBoundResolver(
          domain_constraints=lambda *args: [],
          function_ops={},
          get_or_create_sort_for_type=lambda *args: z3.IntSort(),
          inputs=[],
          name_to_clover_type={},
          resolve_clover_type=lambda t: t,
      )
      res1 = (
          z3_bounds.RequiredBound(
              key='helpers:10',
              meaning='loop 1',
              location='helpers.clover:10',
              example_flag="--z3_bound='helpers:10=4'",
          ),
          False,
      )
      resolver._record_bound(res1, (for_ops[0], ()))
      # Re-recording same op at different call site is allowed
      resolver._record_bound(res1, (for_ops[0], (('call', ()),)))

      # Distinct op on same line of same file shares key without raising
      # and deduplicates in required_bounds.
      res2 = (
          z3_bounds.RequiredBound(
              key='helpers:10',
              meaning='loop 2',
              location='helpers.clover:10',
              example_flag="--z3_bound='helpers:10=4'",
          ),
          False,
      )
      resolver._record_bound(res2, (for_ops[1], ()))
      self.assertLen(resolver.required_bounds, 1)

      # Distinct op from different source file with same key raises ValueError.
      res3 = (
          z3_bounds.RequiredBound(
              key='helpers:10',
              meaning='loop 3',
              location='dir2/helpers.clover:10',
              example_flag="--z3_bound='helpers:10=4'",
          ),
          False,
      )
      with self.assertRaisesRegex(
          ValueError,
          r"Duplicate Z3 loop-bound location key 'helpers:10' for loops from"
          r' different sources at helpers\.clover:10 and'
          r' dir2/helpers\.clover:10',
      ):
        resolver._record_bound(res3, (for_ops[2], ()))

  def test_iter_verifier_input_targets_and_lookup_bound_limit(self):
    """Synthesized input names and legacy `arg{i}` aliases resolve bounds."""
    int_type = types_mod.parse_clover_type('si64')
    list_type = types_mod.parse_clover_type('!clover.list<si64>')
    inputs = [
        z3_types.Input(z3.Int('arg0'), int_type),
        z3_types.Input(z3.Int('constant_int_0'), int_type),
        z3_types.Input(
            z3.Const('constant_ints_0', z3.SeqSort(z3.IntSort())), list_type
        ),
        z3_types.Input(z3.Int('custom_synth'), int_type),
    ]
    resolver = z3_bounds.LoopBoundResolver(
        domain_constraints=lambda *args: [],
        function_ops={},
        get_or_create_sort_for_type=lambda *args: z3.IntSort(),
        inputs=inputs,
        name_to_clover_type={},
        resolve_clover_type=lambda t: t,
    )
    targets = resolver.iter_verifier_input_targets()
    self.assertEqual(
        [t.key for t in targets],
        [
            'arg0',
            'constant_int_0',
            'arg1',
            'len(constant_ints_0)',
            'len(arg2)',
            'custom_synth',
            'arg3',
        ],
    )
    self.assertEqual(
        [t.max_key for t in targets if t.max_key is not None],
        ['max(constant_ints_0)', 'max(arg2)'],
    )
    self.assertEqual(
        resolver.lookup_bound_limit('len(arg2)', {'len(constant_ints_0)': 4}),
        4,
    )
    self.assertEqual(
        resolver.lookup_bound_limit('len(constant_ints_0)', {'len(arg2)': 5}),
        5,
    )
    self.assertEqual(
        resolver.lookup_bound_limit(
            'len(arg2)', {'len(constant_ints_0)': 3, 'len(arg2)': 6}
        ),
        3,
    )
    self.assertEqual(
        resolver.lookup_bound_limit('arg3', {'custom_synth': 9}),
        9,
    )
    self.assertIsNone(resolver.lookup_bound_limit('arg3', {'arg0': 2}))

  def test_input_bound_implies_trip_count_uses_set_rlimit_and_avoids_nlsat(
      self,
  ):
    """`input_bound_implies_trip_count` uses `set_rlimit` and keeps nlsat off."""
    z3.set_param('smt.arith.nl.nra', True)
    self.addCleanup(z3.set_param, 'smt.arith.nl.nra', False)

    x, y, z, w = z3.Ints('x y z w')
    int_type = types_mod.parse_clover_type('si64')
    resolver = z3_bounds.LoopBoundResolver(
        domain_constraints=lambda *args: [],
        function_ops={},
        get_or_create_sort_for_type=lambda t: z3.IntSort(),
        inputs=[],
        name_to_clover_type={},
        resolve_clover_type=lambda t: t,
    )
    linear_source = z3_bounds.BoundTarget(
        name='n',
        expr=x,
        trace_expr=x,
        clover_type=int_type,
        kind='int',
        path='n',
        key='n',
        meaning='value of n',
        bounded_expr=x,
        guards=(x >= 0,),
    )
    nonlinear_guards = (
        x > 1,
        y > 1,
        z > 1,
        w > 1,
        x * y * z == w * w * w + 7,
        x * x < y * z * 3,
        y * y == 2 * z * z + 1,
    )
    nonlinear_source = z3_bounds.BoundTarget(
        name='x',
        expr=x,
        trace_expr=x,
        clover_type=int_type,
        kind='int',
        path='x',
        key='x',
        meaning='value of x',
        bounded_expr=x,
        guards=nonlinear_guards,
    )

    checked_solvers: list[z3.Solver] = []
    orig_set_rlimit = z3_utils.set_rlimit

    def spy_set_rlimit(solver, rlimit):
      checked_solvers.append(solver)
      return orig_set_rlimit(solver, rlimit)

    with mock.patch.object(
        z3_utils, 'set_rlimit', side_effect=spy_set_rlimit
    ) as mock_set_rlimit:
      self.assertTrue(
          resolver.input_bound_implies_trip_count(linear_source, x - 1)
      )
      self.assertFalse(
          resolver.input_bound_implies_trip_count(linear_source, x + 1)
      )
      self.assertFalse(
          resolver.input_bound_implies_trip_count(nonlinear_source, x + 1)
      )

    self.assertLen(checked_solvers, 3)
    for call in mock_set_rlimit.call_args_list:
      self.assertEqual(call.args[1], z3_bounds._BOUND_CHECK_RLIMIT)
    for solver in checked_solvers:
      stats = solver.statistics()
      nra_calls = (
          int(stats.get_key_value('arith-nra-calls'))
          if stats and 'arith-nra-calls' in stats.keys()
          else 0
      )
      self.assertEqual(nra_calls, 0)

    # Exceeding `_BOUND_CHECK_RLIMIT` fails safe by returning False rather than
    # claiming an unproved bound or retrying.
    fake_solver = mock.create_autospec(z3.Solver, instance=True)
    fake_solver.check.return_value = z3.unknown
    with mock.patch.object(z3, 'Solver', autospec=True) as mock_solver_cls:
      mock_solver_cls.return_value = fake_solver
      self.assertFalse(
          resolver.input_bound_implies_trip_count(linear_source, x - 1)
      )
      fake_solver.check.assert_called_once()

  def test_extract_bound_targets_for_shaped_and_list_shaped(self):
    """Extracts rank/max targets for `shaped`, `list[shaped]`, and active `RuntimeType`."""
    shape_type = types_mod.OptionalType(
        types_mod.ListType(types_mod.IntegerType(64, signed=True))
    )
    opt_dt = z3.Datatype('OptShapeTest')
    opt_dt.declare('none')
    opt_dt.declare('some', ('val', z3.SeqSort(z3.IntSort())))
    opt_sort = opt_dt.create()

    shaped_dt = z3.Datatype('ShapedBoundsTest')
    shaped_dt.declare('mk_shaped', ('member_shape', opt_sort))
    shaped_sort = shaped_dt.create()
    proxies.register_sort_members(
        shaped_sort, {'shape': shaped_sort.member_shape}
    )
    shaped_type = types_mod.StructType('shaped', {'shape': shape_type})

    opaque_sort = z3.DeclareSort('OpaqueBoundsTest')
    tag_fn = z3.Function('tag_bounds_test', opaque_sort, z3.IntSort())
    unwrap_fn = z3.Function('unwrap_bounds_test', opaque_sort, shaped_sort)
    shaped_sort.is_fn = lambda v: z3.Or(tag_fn(v) == 1, tag_fn(v) == 2)
    shaped_sort.unwrap_fn = unwrap_fn

    def get_sort(t: types_mod.Type):
      if t == shape_type:
        return opt_sort
      if t == shaped_type:
        return shaped_sort
      if isinstance(t, types_mod.ListType):
        return z3.SeqSort(shaped_sort)
      raise AssertionError(f'Unexpected type: {t}')

    s_expr = z3.Const('s', shaped_sort)
    direct = z3_bounds.extract_bound_target(
        's',
        s_expr,
        types_mod.TypeRef('shaped'),
        get_or_create_sort_for_type=get_sort,
        name_to_clover_type={'shaped': shaped_type},
        resolve_clover_type=lambda t: (
            shaped_type
            if isinstance(t, types_mod.TypeRef) and t.name_val == 'shaped'
            else t
        ),
    )
    self.assertEqual(direct.kind, 'rank')
    self.assertEqual(direct.key, 'len(s.shape)')
    self.assertEqual(direct.max_key, 'max(s.shape)')

    list_expr = z3.Const('vs', z3.SeqSort(shaped_sort))
    list_target = z3_bounds.extract_tensor_list_rank_target(
        'vs',
        list_expr,
        types_mod.ListType(types_mod.TypeRef('shaped')),
        get_or_create_sort_for_type=get_sort,
        name_to_clover_type={'shaped': shaped_type},
        resolve_clover_type=lambda t: (
            shaped_type
            if isinstance(t, types_mod.TypeRef) and t.name_val == 'shaped'
            else t
        ),
    )
    self.assertIsNotNone(list_target)
    assert list_target is not None
    self.assertEqual(list_target.kind, 'tensor_list_rank')
    self.assertEqual(list_target.key, 'len(vs.shape)')

    rt_expr = z3.Const('rt', opaque_sort)
    rt_target = z3_bounds.extract_bound_target(
        'rt',
        rt_expr,
        types_mod.RuntimeType(),
        get_or_create_sort_for_type=get_sort,
        name_to_clover_type={'shaped': shaped_type},
        resolve_clover_type=lambda t: t,
        runtime_supertype_targets=frozenset({'shaped'}),
    )
    self.assertEqual(rt_target.kind, 'rank')
    self.assertEqual(rt_target.key, 'len(rt.shape)')
    self.assertLen(rt_target.guards, 2)

    # With both `shaped` and subtype `tensor` registered, `RuntimeType` selects
    # the active supertype (`shaped`) when targeted, and falls back to the leaf
    # subtype (`tensor`) when `shaped` is inactive.
    tensor_dt = z3.Datatype('TensorBoundsTest')
    tensor_dt.declare('mk_tensor', ('member_shape', opt_sort))
    tensor_sort = tensor_dt.create()
    proxies.register_sort_members(
        tensor_sort, {'shape': tensor_sort.member_shape}
    )
    tensor_sort.is_fn = lambda v: tag_fn(v) == 2
    tensor_sort.unwrap_fn = z3.Function(
        'unwrap_tensor_bounds_test', opaque_sort, tensor_sort
    )
    tensor_type = types_mod.StructType('tensor', {}, parent=shaped_type)
    hierarchy_types = {'shaped': shaped_type, 'tensor': tensor_type}

    def get_hierarchy_sort(t: types_mod.Type):
      if t == tensor_type:
        return tensor_sort
      return get_sort(t)

    inactive_rt = z3_bounds.extract_bound_target(
        'rt',
        rt_expr,
        types_mod.RuntimeType(),
        get_or_create_sort_for_type=get_hierarchy_sort,
        name_to_clover_type=hierarchy_types,
        resolve_clover_type=lambda t: t,
        runtime_supertype_targets=frozenset(),
    )
    self.assertEqual(inactive_rt.guards[0], tag_fn(rt_expr) == 2)

    active_rt = z3_bounds.extract_bound_target(
        'rt',
        rt_expr,
        types_mod.RuntimeType(),
        get_or_create_sort_for_type=get_hierarchy_sort,
        name_to_clover_type=hierarchy_types,
        resolve_clover_type=lambda t: t,
        runtime_supertype_targets=frozenset({'shaped'}),
    )
    self.assertEqual(
        active_rt.guards[0], z3.Or(tag_fn(rt_expr) == 1, tag_fn(rt_expr) == 2)
    )

  def test_extract_tensor_list_rank_target_skips_scalar_value_sort(self):
    opt_int_seq_dt = z3.Datatype('OptIntSeqScalarGuardTest')
    opt_int_seq_dt.declare('none')
    opt_int_seq_dt.declare('some', ('val', z3.SeqSort(z3.IntSort())))
    opt_sort = opt_int_seq_dt.create()

    shaped_dt = z3.Datatype('ShapedScalarGuardTest')
    shaped_dt.declare('mk_shaped', ('member_shape', opt_sort))
    shaped_sort = shaped_dt.create()
    proxies.register_sort_members(
        shaped_sort, {'shape': shaped_sort.member_shape}
    )
    shaped_type = types_mod.StructType(
        'shaped',
        {
            'shape': types_mod.OptionalType(
                types_mod.ListType(types_mod.IntegerType(64))
            )
        },
    )
    scalar_val_sort = z3_types.get_value_sort()
    list_expr = z3.Const('scalar_list', z3.SeqSort(scalar_val_sort))

    def get_scalar_sort(t: types_mod.Type):
      if t == shaped_type:
        return shaped_sort
      if isinstance(t, types_mod.ValueType):
        return scalar_val_sort
      return opt_sort

    target = z3_bounds.extract_tensor_list_rank_target(
        'vs',
        list_expr,
        types_mod.ListType(types_mod.ValueType(types_mod.RuntimeType())),
        get_or_create_sort_for_type=get_scalar_sort,
        name_to_clover_type={'shaped': shaped_type},
        resolve_clover_type=lambda t: t,
    )
    self.assertIsNone(target)

  def test_value_type_bounds_unwrapping_scalar_and_wrapped_shaped(self):
    """Checks scalar ValueType skips bounds and wrapped shaped unwraps."""
    shape_type = types_mod.OptionalType(
        types_mod.ListType(types_mod.DEFAULT_INT_TYPE)
    )
    opt_dt = z3.Datatype('OptShapeValBoundsTest')
    opt_dt.declare('none')
    opt_dt.declare('some', ('val', z3.SeqSort(z3.IntSort())))
    opt_sort = opt_dt.create()

    shaped_dt = z3.Datatype('ShapedValBoundsTest')
    shaped_dt.declare('mk_shaped', ('member_shape', opt_sort))
    shaped_sort = shaped_dt.create()
    proxies.register_sort_members(
        shaped_sort, {'shape': shaped_sort.member_shape}
    )
    shaped_type = types_mod.StructType('shaped', {'shape': shape_type})

    val_shaped_dt = z3.Datatype(
        f'{z3_types.VALUE_WRAPPER_PREFIX}shaped_bounds_test'
    )
    val_shaped_dt.declare(
        f'{z3_types.VALUE_WRAPPER_CTOR_PREFIX}shaped_bounds_test',
        ('inner', shaped_sort),
    )
    val_shaped_sort = val_shaped_dt.create()

    val_shaped_type = types_mod.ValueType(types_mod.TypeRef('shaped'))

    def get_sort(t: types_mod.Type):
      if t == shape_type:
        return opt_sort
      if t == shaped_type:
        return shaped_sort
      if t == val_shaped_type:
        return val_shaped_sort
      if isinstance(t, types_mod.ValueType):
        return z3_types.get_value_sort()
      raise AssertionError(f'Unexpected type: {t}')

    # Scalar `!clover.value<si32>` and `!clover.value<f32>` use `__clover_value`
    # (not a Z3 int/seq), so they must return `kind='other'` with
    # `key=None` and `bounded_expr=None`.
    scalar_val = z3.Const('v_si32', z3_types.get_value_sort())
    scalar_target = z3_bounds.extract_bound_target(
        'v_si32',
        scalar_val,
        types_mod.ValueType(types_mod.IntegerType(32, signed=True)),
        get_or_create_sort_for_type=get_sort,
        name_to_clover_type={'shaped': shaped_type},
        resolve_clover_type=lambda t: t,
    )
    self.assertEqual(scalar_target.kind, 'other')
    self.assertIsNone(scalar_target.key)
    self.assertIsNone(scalar_target.bounded_expr)

    float_inner_target = z3_bounds.extract_bound_target(
        'v_float',
        scalar_val,
        types_mod.ValueType(types_mod.FloatType()),
        get_or_create_sort_for_type=get_sort,
        name_to_clover_type={'shaped': shaped_type},
        resolve_clover_type=lambda t: t,
    )
    self.assertEqual(float_inner_target.kind, 'other')
    self.assertIsNone(float_inner_target.key)
    self.assertIsNone(float_inner_target.bounded_expr)

    # Wrapped `!clover.value<!clover.typeref<shaped>>` unwraps to `v.shape`.
    wrapped_expr = z3.Const('v_s', val_shaped_sort)
    wrapped_target = z3_bounds.extract_bound_target(
        'v_s',
        wrapped_expr,
        types_mod.ValueType(types_mod.TypeRef('shaped')),
        get_or_create_sort_for_type=get_sort,
        name_to_clover_type={'shaped': shaped_type},
        resolve_clover_type=lambda t: (
            shaped_type
            if isinstance(t, types_mod.TypeRef) and t.name_val == 'shaped'
            else t
        ),
    )
    self.assertEqual(wrapped_target.kind, 'rank')
    self.assertEqual(wrapped_target.key, 'len(v_s.shape)')

    # `list[value[shaped]]` and `struct_element_member` unwrap value wrappers.
    list_wrapped = z3.Const('vs_val', z3.SeqSort(val_shaped_sort))
    list_target = z3_bounds.extract_tensor_list_rank_target(
        'vs_val',
        list_wrapped,
        types_mod.ListType(types_mod.ValueType(types_mod.TypeRef('shaped'))),
        get_or_create_sort_for_type=get_sort,
        name_to_clover_type={'shaped': shaped_type},
        resolve_clover_type=lambda t: (
            shaped_type
            if isinstance(t, types_mod.TypeRef) and t.name_val == 'shaped'
            else t
        ),
    )
    self.assertIsNotNone(list_target)
    self.assertEqual(list_target.kind, 'tensor_list_rank')
    self.assertEqual(list_target.key, 'len(vs_val.shape)')

    guards, shape_seq = z3_bounds.struct_element_member(
        wrapped_expr, shaped_type, 'shape', get_sort
    )
    self.assertLen(guards, 1)
    self.assertTrue(z3.is_seq(shape_seq))

if __name__ == '__main__':
  absltest.main()
