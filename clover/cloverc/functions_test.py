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

"""Unit tests for functions.py."""

import ast
from collections.abc import Sequence
import os

from absl.testing import absltest
from clover import symbols
from clover import types as types_mod
from clover.cloverc import builtins
from clover.cloverc import cloverc_lib
from clover.cloverc import context as context_mod
from clover.cloverc import functions
from clover.cloverc import scope as scope_mod
from clover.cpp_emitter import cpp_emitter_lib
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
from mlir import passmanager
from mlir.dialects import func
import z3


class FunctionsTest(absltest.TestCase):
  """Unit tests for function and classdef lowering in cloverc."""

  def setUp(self):
    super().setUp()
    self.mlir_ctx = ir.Context()
    self.mlir_ctx.load_all_available_dialects()
    self.mlir_ctx.allow_unregistered_dialects = True
    self.enter_context(self.mlir_ctx)

    self.loc = ir.Location.file('test.clover', 1, 0)
    self.enter_context(self.loc)

    self.mlir_module = ir.Module.create()
    self.enter_context(ir.InsertionPoint(self.mlir_module.body))

    self.root_scope = scope_mod.Scope(parent=None)
    builtins.init_builtins(self.root_scope, wrap_ssa_values=True)
    self.module_scope = self.root_scope.push_scope()

    global_ctx = scope_mod.get_global_context()
    global_ctx.modules.clear()
    global_ctx.module_files.clear()
    global_ctx.importing.clear()

    self.ctx = context_mod.CompilationContext(
        src_filename='test.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
        module=self.mlir_module,
        wrap_ssa_values=True,
    )
    self.converter = cloverc_lib.CloverConverter(ctx=self.ctx)

    i32_type = self.root_scope.get_type('i32')
    self.mock_op_type = types_mod.StructType(
        'test.MockOp', {'block_size': i32_type}
    )
    self.root_scope.add_type('test.MockOp', self.mock_op_type)
    self.root_scope.add_symbol(
        'test.MockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(self.mock_op_type),
        ),
    )

  def _compile_code(
      self,
      code: str,
      module_map: dict[str, str | Sequence[str]] | None = None,
      search_paths: Sequence[str] | None = None,
      no_implicit_search: bool = False,
      src_path: str | None = None,
  ):
    if module_map is not None:
      self.ctx.module_map = context_mod._normalize_module_map(module_map)
    effective_paths: list[str] = []
    if not no_implicit_search:
      if src_path is not None:
        effective_paths.append(os.path.dirname(src_path) or '.')
      if search_paths is not None:
        effective_paths.extend(p for p in search_paths if p)
    self.ctx.search_paths = tuple(effective_paths)
    self.ctx.no_implicit_search = no_implicit_search
    if src_path is not None:
      self.ctx.src_path = src_path
    tree = ast.parse(code)
    for stmt in tree.body:
      if isinstance(stmt, ast.ClassDef):
        functions.consider_classdef(stmt, self.ctx, cloverc_lib.CloverConverter)
      else:
        self.converter.visit(stmt)

  def test_closure_capture_discovery(self):
    self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    scale = 2
    def scaled_block(x: int) -> int:
      return x * self.block_size * scale

    assert scaled_block(3) >= 4, 'scaled'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('_clover_local_verify_test.MockOp__scaled_block', module_ir)
    self.assertIn(
        '{callee = @_clover_local_verify_test.MockOp__scaled_block}', module_ir
    )

  def test_member_constraint_asserts(self):
    i32_type = types_mod.IntegerType(width=32, signed=None)
    opt_i32_type = types_mod.OptionalType(i32_type)
    struct_type = types_mod.StructType(
        'test.ConfinedMockOp',
        {
            'non_neg': i32_type,
            'opt_non_neg': opt_i32_type,
            'pos': i32_type,
        },
        member_constraints={
            'non_neg': 'IntNonNegative',
            'opt_non_neg': 'IntNonNegative',
            'pos': 'IntPositive',
        },
        member_constraint_summaries={
            'non_neg': (
                '32-bit signless integer attribute whose value is non-negative'
            ),
            'opt_non_neg': (
                '32-bit signless integer attribute whose value is non-negative'
            ),
            'pos': '32-bit signless integer attribute whose value is positive',
        },
    )
    self.root_scope.add_type('test.ConfinedMockOp', struct_type)
    self.root_scope.add_symbol(
        'test.ConfinedMockOp',
        scope_mod.ResolvedNode(
            value=None, type=types_mod.TypeMetaType(struct_type)
        ),
    )
    self._compile_code("""
import clover

class ConfinedMockOp(clover.Verifier, test.ConfinedMockOp):
  def verify(self):
    assert self.non_neg <= 10, 'bounded'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn(
        "attribute 'non_neg' failed to satisfy constraint: 32-bit signless"
        ' integer attribute whose value is non-negative',
        module_ir,
    )
    self.assertIn(
        "attribute 'opt_non_neg' failed to satisfy constraint: 32-bit signless"
        ' integer attribute whose value is non-negative',
        module_ir,
    )
    self.assertIn(
        "attribute 'pos' failed to satisfy constraint: 32-bit signless"
        ' integer attribute whose value is positive',
        module_ir,
    )

  def test_function_def_and_call_isinstance_narrowing(self):
    self._compile_code("""
def check_type(x: type_meta) -> bool:
  return isinstance(x, int)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    fn_sym = self.module_scope.get_symbol('check_type')
    self.assertIsInstance(fn_sym.type, types_mod.FunctionType)

  def test_function_def_and_call_boolean_helper_narrowing(self):
    self._compile_code("""
def is_positive(x: int) -> bool:
  return x > 0
""")
    self.assertTrue(self.mlir_module.operation.verify())
    fn_sym = self.module_scope.get_symbol('is_positive')
    self.assertIsInstance(fn_sym.type, types_mod.FunctionType)

  def test_return_statement_reject_loop_return(self):
    with self.assertRaisesRegex(
        ValueError, '"return" in a loop is not supported'
    ):
      self._compile_code("""
def loop_ret(xs: list[int]) -> int:
  for x in xs:
    return x
  return 0
""")

  def test_return_statement_reject_early_return(self):
    with self.assertRaisesRegex(ValueError, 'Early "return" is not supported'):
      self._compile_code("""
def early_ret(x: int) -> int:
  return x
  y = 1
""")

  def test_consider_classdef_not_clover_verifier(self):
    with self.assertRaisesRegex(
        ValueError, 'does not inherit from clover.Verifier'
    ):
      self._compile_code("""
class Bad1(test.MockOp):
  def verify(self):
    pass
""")

  def test_consider_classdef_wrong_base_count(self):
    with self.assertRaisesRegex(ValueError, 'has 1 base, expected 2'):
      self._compile_code("""
import clover
class Bad2(clover.Verifier):
  def verify(self):
    pass
""")

  def test_consider_classdef_missing_verify(self):
    with self.assertRaisesRegex(
        ValueError, 'does not define exactly one "verify"'
    ):
      self._compile_code("""
import clover
class Bad3(clover.Verifier, test.MockOp):
  def other(self):
    pass
""")

  def test_consider_classdef_invalid_verify_params(self):
    with self.assertRaisesRegex(
        ValueError, 'verify\\(\\) must only accept "self"'
    ):
      self._compile_code("""
import clover
class Bad4(clover.Verifier, test.MockOp):
  def verify(self, extra: int):
    pass
""")

  def test_broadcast_module_helpers_compile(self):
    tensor_type = types_mod.ValueType(self.root_scope.get_type('tensor'))
    bcast_op_type = types_mod.StructType(
        'test.BcastMockOp',
        {
            'lhs': tensor_type,
            'rhs': tensor_type,
            'output': tensor_type,
        },
    )
    self.root_scope.add_type('test.BcastMockOp', bcast_op_type)
    self.root_scope.add_symbol(
        'test.BcastMockOp',
        scope_mod.ResolvedNode(
            value=None,
            type=types_mod.TypeMetaType(bcast_op_type),
        ),
    )
    self._compile_code("""
import broadcast
import clover

class BcastMockOp(clover.Verifier, test.BcastMockOp):
  def verify(self):
    assert broadcast.tensors_broadcastable(self.lhs, self.rhs, self.output), 'tensors'
    if self.lhs.type.shape is not None and self.rhs.type.shape is not None:
      assert broadcast.shapes_compatible(self.lhs.type.shape, self.rhs.type.shape), 'compat'
      assert broadcast.shapes_statically_compatible(self.lhs.type.shape, self.rhs.type.shape), 'static'
      if self.output.type.shape is not None:
        assert broadcast.shapes_output_compatible(
            self.lhs.type.shape, self.rhs.type.shape, self.output.type.shape
        ), 'output'
        for i in range(len(self.output.type.shape)):
          d = broadcast.right_aligned_dim(
              self.lhs.type.shape, self.rhs.type.shape, len(self.output.type.shape), i
          )
          assert broadcast.dims_compatible(self.output.type.shape[i], d), 'dim'
          assert broadcast.dims_statically_compatible(self.output.type.shape[i], d), 'sdim'
          assert broadcast.dim(1, d) == d, 'bdim'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    for fn_name in (
        'broadcast::dim',
        'broadcast::dims_compatible',
        'broadcast::dims_statically_compatible',
        'broadcast::right_aligned_dim',
        'broadcast::shapes_compatible',
        'broadcast::shapes_output_compatible',
        'broadcast::shapes_statically_compatible',
        'broadcast::tensors_broadcastable',
    ):
      self.assertIn(f'@"{fn_name}"', module_ir)

  def test_broadcast_module_coexists_with_root_broadcast_dim_after_import(self):
    self._compile_code("""
import broadcast

def broadcast_dim(d1: int, d2: int) -> int:
  return d1

def call_both(a: int, b: int) -> int:
  return broadcast_dim(a, b) + broadcast.dim(a, b)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@broadcast_dim', module_ir)
    self.assertIn('@"broadcast::dim"', module_ir)

  def test_broadcast_module_coexists_with_root_broadcast_dim_before_import(
      self,
  ):
    self._compile_code("""
def broadcast_dim(d1: int, d2: int) -> int:
  return d1

import broadcast

def call_both(a: int, b: int) -> int:
  return broadcast_dim(a, b) + broadcast.dim(a, b)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@broadcast_dim', module_ir)
    self.assertIn('@"broadcast::dim"', module_ir)

  def test_clover_module_unprefixed_does_not_collide_with_clover_prefix(self):
    self._compile_code("""
import clover

def clover_is_ranked(t: value[tensor]) -> bool:
  return clover.is_ranked(t)
""")
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn('clover_is_ranked', str(self.mlir_module))

  def test_user_module_helper_functions(self):
    helper_file = self.create_tempfile(
        file_path='helpers.clover',
        content="""
def add_one(x: int) -> int:
  return x + 1
""",
    ).full_path
    self._compile_code(
        """
import helpers

def foo(x: int) -> int:
  return helpers.add_one(x)
""",
        module_map={'helpers': helper_file},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@"helpers::add_one"', module_ir)
    self.assertIn('@foo', module_ir)

  def test_user_module_scalar_constants(self):
    const_file = self.create_tempfile(
        file_path='constants.clover',
        content="""
LIMIT: int = 100
FLAG: bool = True
NAME: str = "clover"
""",
    ).full_path
    self._compile_code(
        """
import constants

def get_limit() -> int:
  return constants.LIMIT

def get_flag() -> bool:
  return constants.FLAG

def get_name() -> str:
  return constants.NAME
""",
        module_map={'constants': const_file},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@get_limit', module_ir)
    self.assertIn('@get_flag', module_ir)
    self.assertIn('@get_name', module_ir)

  def test_user_module_static_list_constants(self):
    mod_file = self.create_tempfile(
        file_path='types_mod.clover',
        content="""
TYPES = [f16, f32]
INTS = [1, 2, 3]
""",
    ).full_path
    self._compile_code(
        """
import types_mod

def check_type(t: type_meta) -> bool:
  return t in types_mod.TYPES

def check_int(x: int) -> bool:
  return x in types_mod.INTS

def first_int() -> int:
  return types_mod.INTS[0]
""",
        module_map={'types_mod': mod_file},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@check_type', module_ir)
    self.assertIn('@check_int', module_ir)
    self.assertIn('@first_int', module_ir)

  def test_user_module_nested_import(self):
    b_file = self.create_tempfile(
        file_path='a/b.clover',
        content="""
CONST: int = 42

def helper(x: int) -> int:
  return x + CONST
""",
    ).full_path
    self._compile_code(
        """
import a.b

def use_nested() -> int:
  return a.b.helper(a.b.CONST)
""",
        module_map={'a.b': b_file},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@"a::b::helper"', module_ir)
    self.assertIn('@use_nested', module_ir)

  def test_user_module_diamond_imports(self):
    d_file = self.create_tempfile(
        file_path='d.clover',
        content="""
def base_fn(x: int) -> int:
  return x * 2
""",
    ).full_path
    b_file = self.create_tempfile(
        file_path='b.clover',
        content="""
import d

def b_fn(x: int) -> int:
  return d.base_fn(x) + 1
""",
    ).full_path
    c_file = self.create_tempfile(
        file_path='c.clover',
        content="""
import d

def c_fn(x: int) -> int:
  return d.base_fn(x) + 2
""",
    ).full_path
    self._compile_code(
        """
import b
import c

def top_fn(x: int) -> int:
  return b.b_fn(x) + c.c_fn(x)
""",
        module_map={'b': b_file, 'c': c_file, 'd': d_file},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@"d::base_fn"', module_ir)
    self.assertIn('@"b::b_fn"', module_ir)
    self.assertIn('@"c::c_fn"', module_ir)
    self.assertIn('@top_fn', module_ir)

  def test_user_module_transitive_helper_calls(self):
    leaf_file = self.create_tempfile(
        file_path='leaf.clover',
        content="""
def leaf_add(x: int, y: int) -> int:
  return x + y
""",
    ).full_path
    mid_file = self.create_tempfile(
        file_path='mid.clover',
        content="""
import leaf

def mid_calc(x: int) -> int:
  return leaf.leaf_add(x, 10)
""",
    ).full_path
    self._compile_code(
        """
import mid

def root_calc(x: int) -> int:
  return mid.mid_calc(x)
""",
        module_map={'leaf': leaf_file, 'mid': mid_file},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@"leaf::leaf_add"', module_ir)
    self.assertIn('@"mid::mid_calc"', module_ir)
    self.assertIn('@root_calc', module_ir)

  def test_user_module_unknown_module_raises(self):
    with self.assertRaisesRegex(ValueError, 'Unknown module "non_existent"'):
      self._compile_code('import non_existent')

  def test_user_module_ambiguous_module_raises(self):
    p1 = self.create_tempfile(file_path='p1/dup.clover', content='').full_path
    p2 = self.create_tempfile(file_path='p2/dup.clover', content='').full_path
    with self.assertRaisesRegex(
        ValueError, 'Ambiguous import "dup": matches multiple modules'
    ):
      self._compile_code('import dup', module_map={'dup': [p1, p2]})

  def test_user_module_circular_import_self_raises(self):
    f = self.create_tempfile(
        file_path='cycle_self.clover', content='import cycle_self\n'
    ).full_path
    with self.assertRaisesRegex(
        ValueError, 'Circular import detected: cycle_self -> cycle_self'
    ):
      self._compile_code('import cycle_self', module_map={'cycle_self': f})

  def test_user_module_circular_import_pair_raises(self):
    fa = self.create_tempfile(
        file_path='cycle_a.clover', content='import cycle_b\n'
    ).full_path
    fb = self.create_tempfile(
        file_path='cycle_b.clover', content='import cycle_a\n'
    ).full_path
    with self.assertRaisesRegex(
        ValueError, 'Circular import detected: cycle_a -> cycle_b -> cycle_a'
    ):
      self._compile_code(
          'import cycle_a', module_map={'cycle_a': fa, 'cycle_b': fb}
      )

  def test_user_module_verifier_class_in_imported_module_raises(self):
    f = self.create_tempfile(
        file_path='with_class.clover',
        content="""
import clover
class BadOp(clover.Verifier, test.MockOp):
  def verify(self):
    pass
""",
    ).full_path
    with self.assertRaisesRegex(
        ValueError,
        'Class "BadOp" is not allowed in imported module "with_class"',
    ):
      self._compile_code('import with_class', module_map={'with_class': f})

  def test_coexisting_nested_modules_and_root_symbols(self):
    f_ab = self.create_tempfile(
        file_path='a_b.clover',
        content="""
def c() -> int:
  return 1
""",
    ).full_path
    f_a_b = self.create_tempfile(
        file_path='a__b.clover',
        content="""
def c() -> int:
  return 2
""",
    ).full_path
    f_a = self.create_tempfile(
        file_path='a.clover',
        content="""
def b_c() -> int:
  return 3
""",
    ).full_path
    self._compile_code(
        """
import a.b
import a_b
import a

def a_b_c() -> int:
  return 4

def test_all() -> int:
  return a.b.c() + a_b.c() + a.b_c() + a_b_c()
""",
        module_map={'a.b': f_ab, 'a_b': f_a_b, 'a': f_a},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@"a::b::c"', module_ir)
    self.assertIn('@"a_b::c"', module_ir)
    self.assertIn('@"a::b_c"', module_ir)
    self.assertIn('@a_b_c', module_ir)

  def test_two_imported_modules_same_function_name_and_emitters(self):
    f_mod1 = self.create_tempfile(
        file_path='mod1.clover',
        content="""
def helper(x: int) -> int:
  return x + 10
""",
    ).full_path
    f_mod2 = self.create_tempfile(
        file_path='mod2.clover',
        content="""
def helper(x: int) -> int:
  return x + 20
""",
    ).full_path
    with ir.InsertionPoint.at_block_begin(self.mlir_module.body):
      ir.Operation.create(
          'clover.declare_struct',
          attributes={
              'sym_name': ir.StringAttr.get('test.MockOp'),
              'members': ir.ArrayAttr.get([
                  ir.DictAttr.get({
                      'name': ir.StringAttr.get('block_size'),
                      'type': ir.TypeAttr.get(ir.IntegerType.get_signless(32)),
                  })
              ]),
          },
      )
    self._compile_code(
        """
import mod1
import mod2

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    assert mod1.helper(1) == 11, 'mod1 failed'
    assert mod2.helper(2) == 22, 'mod2 failed'
""",
        module_map={'mod1': f_mod1, 'mod2': f_mod2},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@"mod1::helper"', module_ir)
    self.assertIn('@"mod2::helper"', module_ir)

    # 1. C++ emitter: verify namespace mod1 { ... } and namespace mod2 { ... }
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          self.mlir_module,
          headers=['test/mock_op.h'],
          target_namespace='mlir::test',
          default_namespace='mlir::test',
          dialect_to_namespace={'test': 'mlir::test'},
      )
    self.assertTrue(cpp_module.operation.verify())
    cpp_text = str(cpp_module)
    self.assertIn('namespace mod1 {', cpp_text)
    self.assertIn('namespace mod2 {', cpp_text)

    # 2. Z3 emitter: verify solving succeeds
    generator = z3_emitter_lib.Z3InputGenerator(
        self.mlir_module,
        'test.MockOp',
    )
    self.assertIsNotNone(generator.next())

  def test_last_binding_wins_scalar_then_import(self):
    f_foo = self.create_tempfile(
        file_path='foo.clover',
        content="""
CONST = 100
def bar() -> int:
  return 7
""",
    ).full_path
    self._compile_code(
        """
foo = 42
import foo

def test_call() -> int:
  return foo.bar() + foo.CONST
""",
        module_map={'foo': f_foo},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn('@"foo::bar"', str(self.mlir_module))

  def test_last_binding_wins_func_then_import(self):
    f_foo = self.create_tempfile(
        file_path='foo.clover',
        content="""
def bar() -> int:
  return 7
""",
    ).full_path
    self._compile_code(
        """
def foo() -> int:
  return 1

import foo

def test_call() -> int:
  return foo.bar()
""",
        module_map={'foo': f_foo},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@foo', module_ir)
    self.assertIn('@"foo::bar"', module_ir)

  def test_last_binding_wins_import_then_scalar(self):
    f_foo = self.create_tempfile(
        file_path='foo.clover',
        content="""
CONST = 100
def bar() -> int:
  return 7
""",
    ).full_path
    self._compile_code(
        """
import foo
foo = 42

def test_scalar() -> int:
  return foo
""",
        module_map={'foo': f_foo},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertEqual(self.module_scope.get_symbol('foo').constant_value, 42)

    with self.assertRaisesRegex(
        ValueError, 'Cannot access member bar on non-struct type'
    ):
      self._compile_code(
          """
import foo
foo = 42

def test_err() -> int:
  return foo.bar()
""",
          module_map={'foo': f_foo},
      )

  def test_last_binding_wins_import_then_func(self):
    f_foo = self.create_tempfile(
        file_path='foo.clover',
        content="""
def bar() -> int:
  return 7
""",
    ).full_path
    self._compile_code(
        """
import foo

def foo() -> int:
  return 7

def test_call() -> int:
  return foo()
""",
        module_map={'foo': f_foo},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    self.assertIn('@foo', str(self.mlir_module))

  def test_last_binding_wins_func_redefinition(self):
    self._compile_code("""
def same_func() -> int:
  return 1

def same_func() -> int:
  return 2

def test_redefined() -> int:
  return same_func()
""")
    self.assertTrue(self.mlir_module.operation.verify())
    # Symbol table in MLIR should have exactly one same_func
    funcs = [
        op
        for op in self.mlir_module.body.operations
        if isinstance(op, func.FuncOp)
        and ir.StringAttr(op.attributes['sym_name']).value == 'same_func'
    ]
    self.assertLen(funcs, 1)

  def test_user_module_submodule_symbol_collision_raises(self):
    f_a = self.create_tempfile(
        file_path='a.clover',
        content="""
b: int = 1
""",
    ).full_path
    f_ab = self.create_tempfile(
        file_path='a_b.clover',
        content="""
c: int = 2
""",
    ).full_path
    with self.assertRaisesRegex(
        ValueError,
        'Symbol collision: "b" in module "a" collides with submodule "a.b"',
    ):
      self._compile_code(
          """
import a
import a.b

def foo() -> int:
  return a.b.c
""",
          module_map={'a': f_a, 'a.b': f_ab},
      )

  def test_user_module_shadowing_builtin_in_module_map_raises(self):
    f = self.create_tempfile(content='').full_path
    with self.assertRaisesRegex(
        ValueError, 'Module "clover" cannot shadow built-in module'
    ):
      self._compile_code('import clover', module_map={'clover': f})

  def test_user_module_from_import_rejected(self):
    with self.assertRaisesRegex(
        ValueError,
        '"from ... import ..." is not supported; use "import <module>" and'
        ' qualified access "<module>.<symbol>"',
    ):
      self._compile_code('from x import y')

  def test_user_module_multi_module_import_rejected(self):
    with self.assertRaisesRegex(
        ValueError, 'Multi-module import is not supported'
    ):
      self._compile_code('import a, b')

  def test_user_module_import_as_rejected(self):
    with self.assertRaisesRegex(
        ValueError, 'Import aliasing \\("import ... as ..."\\) is not supported'
    ):
      self._compile_code('import a as b')

  def test_user_module_same_file_two_module_names_raises(self):
    f = self.create_tempfile(
        file_path='shared.clover',
        content="""
def foo() -> int:
  return 1
""",
    ).full_path
    with self.assertRaisesRegex(
        ValueError,
        'File ".*" is already imported as module "mod1", cannot also be'
        ' imported as "mod2"',
    ):
      self._compile_code(
          """
import mod1
import mod2
""",
          module_map={'mod1': f, 'mod2': f},
      )

  def test_user_module_implicit_directory_search(self):
    helper_file = self.create_tempfile(
        file_path='helpers.clover',
        content="""
def get_val() -> int:
  return 42
""",
    ).full_path
    root_dir = os.path.dirname(helper_file)
    root_file = os.path.join(root_dir, 'root.clover')
    self._compile_code(
        """
import helpers

def foo() -> int:
  return helpers.get_val()
""",
        src_path=root_file,
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@"helpers::get_val"', module_ir)
    self.assertIn('@foo', module_ir)

  def test_user_module_transitive_relative_import(self):
    root_dir = self.create_tempdir().full_path
    sub_dir = os.path.join(root_dir, 'sub')
    os.makedirs(sub_dir)
    leaf_file = os.path.join(sub_dir, 'leaf.clover')
    with open(leaf_file, 'w', encoding='utf-8') as f:
      f.write("""
def get_leaf() -> int:
  return 7
""")
    mid_file = os.path.join(sub_dir, 'mid.clover')
    with open(mid_file, 'w', encoding='utf-8') as f:
      f.write("""
import leaf

def get_mid() -> int:
  return leaf.get_leaf()
""")
    root_file = os.path.join(root_dir, 'root.clover')
    code = """
import sub.mid

def foo() -> int:
  return sub.mid.get_mid()
"""
    # Without sub_dir in search_paths, sub.mid is found via root_dir, but mid's
    # "import leaf" fails because sub_dir is not searched implicitly.
    with self.assertRaisesRegex(ValueError, r'Unknown module "leaf"'):
      self._compile_code(code, src_path=root_file)

    # Clean reset of MLIR module, scopes, and module cache before recompilation.
    global_ctx = scope_mod.get_global_context()
    global_ctx.modules.clear()
    global_ctx.module_files.clear()
    global_ctx.importing.clear()
    self.mlir_module = ir.Module.create()
    self.enter_context(ir.InsertionPoint(self.mlir_module.body))
    self.root_scope = scope_mod.Scope(parent=None)
    builtins.init_builtins(self.root_scope, wrap_ssa_values=True)
    self.module_scope = self.root_scope.push_scope()
    self.ctx = context_mod.CompilationContext(
        src_filename='test.clover',
        current_scope=self.module_scope,
        mlir_context=self.mlir_ctx,
        root_scope=self.root_scope,
        module=self.mlir_module,
        wrap_ssa_values=True,
    )
    self.converter = cloverc_lib.CloverConverter(ctx=self.ctx)

    # With sub_dir in search_paths, leaf is found and compilation succeeds.
    self._compile_code(code, search_paths=[sub_dir], src_path=root_file)
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@"sub::mid::get_mid"', module_ir)
    self.assertIn('@"leaf::get_leaf"', module_ir)

  def test_user_module_clover_path_order(self):
    d1 = self.create_tempdir().full_path
    d2 = self.create_tempdir().full_path
    with open(os.path.join(d1, 'mod.clover'), 'w', encoding='utf-8') as f:
      f.write('VAL: int = 10\n')
    with open(os.path.join(d2, 'mod.clover'), 'w', encoding='utf-8') as f:
      f.write('VAL: int = 20\n')
    self._compile_code(
        """
import mod

def foo() -> int:
  return mod.VAL
""",
        search_paths=[d1, d2],
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('10 : si64', module_ir)

  def test_user_module_strict_mode_raises(self):
    d = self.create_tempdir().full_path
    with open(os.path.join(d, 'helper.clover'), 'w', encoding='utf-8') as f:
      f.write('def foo() -> int:\n  return 1\n')
    with self.assertRaisesRegex(
        ValueError,
        r'Unknown module "helper" \(searched: --clover_module only\)',
    ):
      self._compile_code(
          'import helper',
          search_paths=[d],
          no_implicit_search=True,
          src_path=os.path.join(d, 'root.clover'),
      )

  def test_user_module_same_file_via_module_map_and_search_path_raises(self):
    d = self.create_tempdir().full_path
    shared_path = os.path.join(d, 'shared.clover')
    with open(shared_path, 'w', encoding='utf-8') as f:
      f.write('def foo() -> int:\n  return 1\n')
    with self.assertRaisesRegex(
        ValueError,
        r'File ".*shared\.clover" is already imported as module "mod1",'
        r' cannot also be imported as "shared"',
    ):
      self._compile_code(
          """
import mod1
import shared
""",
          module_map={'mod1': shared_path},
          search_paths=[d],
      )

  def test_nested_class_in_root_function_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r'Nested class "Inner" is not supported; classes are only allowed at'
        r' top level of a verifier module',
    ):
      self._compile_code("""
def foo():
  class Inner:
    pass
""")

  def test_user_module_top_level_assert_raises(self):
    f = self.create_tempfile(
        file_path='bad_assert.clover',
        content='assert True\n',
    ).full_path
    with self.assertRaisesRegex(
        ValueError,
        r'Unsupported top-level statement Assert in imported module'
        r' "bad_assert"; only a leading docstring, function definitions,'
        r' constant assignments, and imports are allowed @'
        r' .*bad_assert\.clover":1:0',
    ):
      self._compile_code('import bad_assert', module_map={'bad_assert': f})

  def test_user_module_top_level_if_raises(self):
    f = self.create_tempfile(
        file_path='bad_if.clover',
        content='if True:\n  pass\n',
    ).full_path
    with self.assertRaisesRegex(
        ValueError,
        r'Unsupported top-level statement If in imported module "bad_if"; only'
        r' a leading docstring, function definitions, constant assignments, and'
        r' imports are allowed @ .*bad_if\.clover":1:0',
    ):
      self._compile_code('import bad_if', module_map={'bad_if': f})

  def test_user_module_top_level_for_raises(self):
    f = self.create_tempfile(
        file_path='bad_for.clover',
        content='for i in [1]:\n  pass\n',
    ).full_path
    with self.assertRaisesRegex(
        ValueError,
        r'Unsupported top-level statement For in imported module "bad_for";'
        r' only a leading docstring, function definitions, constant'
        r' assignments, and imports are allowed @ .*bad_for\.clover":1:0',
    ):
      self._compile_code('import bad_for', module_map={'bad_for': f})

  def test_user_module_top_level_bare_call_raises(self):
    f = self.create_tempfile(
        file_path='bad_call.clover',
        content='def f() -> int:\n  return 1\nf()\n',
    ).full_path
    with self.assertRaisesRegex(
        ValueError,
        r'Unsupported top-level statement Expr in imported module "bad_call";'
        r' only a leading docstring, function definitions, constant'
        r' assignments, and imports are allowed @ .*bad_call\.clover":3:0',
    ):
      self._compile_code('import bad_call', module_map={'bad_call': f})

  def test_user_module_top_level_non_constant_assignment_raises(self):
    f = self.create_tempfile(
        file_path='bad_assign.clover',
        content='def f(x: int) -> int:\n  return x\nX = f(1)\n',
    ).full_path
    with self.assertRaisesRegex(
        ValueError,
        r'Top-level assignment to "X" in imported module "bad_assign" must be a'
        r' compile-time constant @ .*bad_assign\.clover":3:0',
    ):
      self._compile_code('import bad_assign', module_map={'bad_assign': f})

  def test_user_module_leading_docstring_allowed(self):
    f = self.create_tempfile(
        file_path='with_doc.clover',
        content=(
            '"""A leading docstring."""\n\ndef helper() -> int:\n  return 10\n'
        ),
    ).full_path
    self._compile_code(
        """
import with_doc
def foo() -> int:
  return with_doc.helper()
""",
        module_map={'with_doc': f},
    )
    self.assertIsNotNone(self.module_scope.get_symbol('foo'))

  def test_nested_import_in_def_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r'Imports are only allowed at module top level',
    ):
      self._compile_code("""
def foo():
  import helpers
""")

  def test_nested_import_in_if_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r'Imports are only allowed at module top level',
    ):
      self._compile_code("""
if True:
  import helpers
""")

  def test_shadowing_parameter_over_imported_module(self):
    f = self.create_tempfile(
        file_path='a.clover',
        content="""
X = 42
ALLOWED = [1, 2, 3]
""",
    ).full_path
    # Shadowing in integer coercion
    with self.assertRaises(ValueError):
      self._compile_code(
          """
import a
def foo(a: int) -> int:
  y: int = a.X
  return y
""",
          module_map={'a': f},
      )
    # Shadowing in list containment
    with self.assertRaises(ValueError):
      self._compile_code(
          """
import a
def foo(a: int, x: int) -> bool:
  return x in a.ALLOWED
""",
          module_map={'a': f},
      )

  def test_submodule_import_does_not_import_parent(self):
    fb = self.create_tempfile(
        file_path='b.clover',
        content="""
def g() -> int:
  return 2
Y = 20
""",
    ).full_path
    # Call a.f()
    with self.assertRaisesRegex(ValueError, r'Module "a" is not imported'):
      self._compile_code(
          """
import a.b
def foo() -> int:
  return a.f()
""",
          module_map={'a.b': fb},
      )
    # Read a.X
    with self.assertRaisesRegex(ValueError, r'Module "a" is not imported'):
      self._compile_code(
          """
import a.b
def foo() -> int:
  return a.X
""",
          module_map={'a.b': fb},
      )

  def test_parent_and_submodule_both_imported(self):
    fa = self.create_tempfile(
        file_path='a.clover',
        content="""
X = 10
def f() -> int:
  return X
""",
    ).full_path
    fb = self.create_tempfile(
        file_path='b.clover',
        content="""
Y = 20
def g() -> int:
  return Y
""",
    ).full_path
    self._compile_code(
        """
import a
import a.b

def test_both() -> int:
  v1 = a.f()
  v2: int = a.X
  v3 = a.b.g()
  v4: int = a.b.Y
  return v1 + v2 + v3 + v4
""",
        module_map={'a': fa, 'a.b': fb},
    )
    func_sym = self.module_scope.get_symbol('test_both')
    self.assertIsNotNone(func_sym)

  def test_user_module_bool_and_str_constants(self):
    f = self.create_tempfile(
        file_path='helpers.clover',
        content="""
FLAG = True
LABEL = "nhwc"
""",
    ).full_path
    self._compile_code(
        """
import helpers

def check_constants() -> bool:
  f_direct = helpers.FLAG
  l_direct = helpers.LABEL
  flags: list[bool] = [helpers.FLAG, False]
  labels: list[str] = [helpers.LABEL, "nchw"]
  msg = f"flag={helpers.FLAG} label={helpers.LABEL}"
  return f_direct
""",
        module_map={'helpers': f},
    )
    func_sym = self.module_scope.get_symbol('check_constants')
    self.assertIsNotNone(func_sym)

  def test_root_function_coexists_with_stdlib_dims_compatible_cpp_and_z3(self):
    f_helpers = self.create_tempfile(
        file_path='helpers.clover',
        content="""
import clover

def call_clover_dims(d1: int, d2: int) -> bool:
  return clover.dims_compatible(d1, d2)
""",
    ).full_path
    with ir.InsertionPoint.at_block_begin(self.mlir_module.body):
      ir.Operation.create(
          'clover.declare_struct',
          attributes={
              'sym_name': ir.StringAttr.get('test.MockOp'),
              'members': ir.ArrayAttr.get([
                  ir.DictAttr.get({
                      'name': ir.StringAttr.get('block_size'),
                      'type': ir.TypeAttr.get(ir.IntegerType.get_signless(32)),
                  })
              ]),
          },
      )
    self._compile_code(
        """
import clover
import helpers

def dims_compatible(d1: int, d2: int) -> bool:
  return d1 == d2

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    assert dims_compatible(self.block_size, self.block_size), 'root failed'
    assert clover.dims_compatible(self.block_size, self.block_size), 'stdlib failed'
    assert helpers.call_clover_dims(self.block_size, self.block_size), 'helpers failed'
""",
        module_map={'helpers': f_helpers},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('@dims_compatible', module_ir)
    self.assertIn('@"clover::dims_compatible"', module_ir)
    self.assertIn('@"helpers::call_clover_dims"', module_ir)

    # 1. C++ emitter: verify distinct namespaces and fully qualified calls
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          self.mlir_module,
          headers=['test/mock_op.h'],
          target_namespace='mlir::test',
          default_namespace='mlir::test',
          dialect_to_namespace={'test': 'mlir::test'},
      )
    self.assertTrue(cpp_module.operation.verify())
    cpp_text = str(cpp_module)
    self.assertIn('namespace clover {', cpp_text)
    self.assertIn('namespace helpers {', cpp_text)
    self.assertIn('"::mlir::test::dims_compatible"', cpp_text)
    self.assertIn('"::mlir::test::clover::dims_compatible"', cpp_text)
    self.assertIn('"::mlir::test::helpers::call_clover_dims"', cpp_text)

    # 2. Z3 emitter: verify solving succeeds
    generator = z3_emitter_lib.Z3InputGenerator(
        self.mlir_module,
        'test.MockOp',
    )
    self.assertIsNotNone(generator.next())

  def test_function_redefinition_shadows_and_dce_drops_shadowed(self):
    with ir.InsertionPoint.at_block_begin(self.mlir_module.body):
      ir.Operation.create(
          'clover.declare_struct',
          attributes={
              'sym_name': ir.StringAttr.get('test.MockOp'),
              'members': ir.ArrayAttr.get([
                  ir.DictAttr.get({
                      'name': ir.StringAttr.get('block_size'),
                      'type': ir.TypeAttr.get(ir.IntegerType.get_signless(32)),
                  })
              ]),
          },
      )
    self._compile_code("""
def helper(x: int) -> int:
  return x + 1

def caller(x: int) -> int:
  return helper(x)

def helper(x: int) -> int:
  return x + 100

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    assert caller(self.block_size) == self.block_size + 100, 'caller must use final helper'
""")
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('helper.__shadowed_0', module_ir)
    self.assertIn('@helper', module_ir)

    funcs = {
        ir.StringAttr(op.attributes['sym_name']).value: op
        for op in self.mlir_module.body.operations
        if isinstance(op, func.FuncOp) and 'sym_name' in op.attributes
    }
    self.assertIn('helper.__shadowed_0', funcs)
    self.assertEqual(
        ir.StringAttr(
            funcs['helper.__shadowed_0'].attributes['sym_visibility']
        ).value,
        'private',
    )

    # C++ emitter before symbol-dce: verify __shadowed_ is filtered out even
    # without running symbol-dce first.
    pre_dce_cpp_module = ir.Module.create()
    with ir.InsertionPoint(pre_dce_cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          self.mlir_module,
          headers=['test/mock_op.h'],
          target_namespace='mlir::test',
          default_namespace='mlir::test',
          dialect_to_namespace={'test': 'mlir::test'},
      )
    self.assertTrue(pre_dce_cpp_module.operation.verify())
    self.assertNotIn('__shadowed_', str(pre_dce_cpp_module))

    # symbol-dce drops the unreferenced private shadowed function
    pm = passmanager.PassManager.parse('builtin.module(symbol-dce)')
    pm.run(self.mlir_module.operation)
    post_dce_ir = str(self.mlir_module)
    self.assertNotIn('helper.__shadowed_0', post_dce_ir)
    self.assertIn('@helper', post_dce_ir)

    # C++ emitter after symbol-dce: verify no __shadowed_ in generated C++
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          self.mlir_module,
          headers=['test/mock_op.h'],
          target_namespace='mlir::test',
          default_namespace='mlir::test',
          dialect_to_namespace={'test': 'mlir::test'},
      )
    self.assertTrue(cpp_module.operation.verify())
    cpp_text = str(cpp_module)
    self.assertNotIn('__shadowed_', cpp_text)

    # Z3 emitter: solving succeeds and verifies caller uses x + 100
    generator = z3_emitter_lib.Z3InputGenerator(
        self.mlir_module,
        'test.MockOp',
    )
    self.assertIsNotNone(generator.next())

  def test_reserved_cpp_namespaces_rejected(self):
    f_dummy = self.create_tempfile(content='X = 1\n').full_path
    for reserved in ('detail', 'llvm', 'mlir', 'std'):
      with self.assertRaisesRegex(
          ValueError,
          f'Module namespace segment "{reserved}" clashes with reserved C\\+\\+'
          f' namespace "{reserved}" \\(module "{reserved}"\\)',
      ):
        self._compile_code(f'import {reserved}', module_map={reserved: f_dummy})

    # Nested module starting with reserved namespace
    with self.assertRaisesRegex(
        ValueError,
        'Module namespace segment "mlir" clashes with reserved C\\+\\+'
        ' namespace "mlir" \\(module "mlir.sub"\\)',
    ):
      self._compile_code('import mlir.sub', module_map={'mlir.sub': f_dummy})

    # Nested module containing reserved namespace in second or subsequent
    # segment.
    for mod_name, reserved in (
        ('custom.std', 'std'),
        ('foo.std', 'std'),
        ('a.llvm', 'llvm'),
        ('pkg.sub.detail', 'detail'),
    ):
      with self.assertRaisesRegex(
          ValueError,
          f'Module namespace segment "{reserved}" clashes with reserved C\\+\\+'
          f' namespace "{reserved}" \\(module "{mod_name}"\\)',
      ):
        self._compile_code(f'import {mod_name}', module_map={mod_name: f_dummy})

  def test_module_matching_target_namespace_first_segment_rejected(self):
    f_helpers = self.create_tempfile(
        file_path='helpers.clover',
        content="""
def fn(x: int) -> int:
  return x
""",
    ).full_path
    self._compile_code(
        """
import my_target.helpers

def test_fn(x: int) -> int:
  return my_target.helpers.fn(x)
""",
        module_map={'my_target.helpers': f_helpers},
    )
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      with self.assertRaisesRegex(
          ValueError,
          'Module namespace segment "my_target" clashes with target C\\+\\+'
          ' namespace "my_target" \\(namespace "my_target::helpers"\\)',
      ):
        cpp_emitter_lib.emit_cpp(
            self.mlir_module,
            headers=['test/mock_op.h'],
            target_namespace='my_target::sub',
            default_namespace='my_target::sub',
            dialect_to_namespace={'test': 'my_target::sub'},
        )

  def test_module_namespace_nested_reserved_cpp_namespace_in_cpp_emitter_rejected(
      self,
  ):
    mlir_mod = ir.Module.create()
    with ir.InsertionPoint(mlir_mod.body):
      func_type = ir.FunctionType.get([], [])
      f = func.FuncOp('foo::std::bar', func_type)
      f.attributes['clover.module'] = ir.StringAttr.get('foo.std')
      with ir.InsertionPoint(f.add_entry_block()):
        func.ReturnOp([])
    with self.assertRaisesRegex(
        ValueError,
        'Module namespace segment "std" clashes with reserved C\\+\\+'
        ' namespace "std" \\(namespace "foo::std"\\)',
    ):
      cpp_emitter_lib.emit_cpp(
          mlir_mod,
          headers=['test/mock_op.h'],
          target_namespace='my_target::sub',
          default_namespace='my_target::sub',
          dialect_to_namespace={'test': 'my_target::sub'},
      )

  def test_nested_module_cross_namespace_emission(self):
    f_b = self.create_tempfile(
        file_path='b.clover',
        content="""
def fn(x: int) -> int:
  return x + 2
""",
    ).full_path
    f_aa = self.create_tempfile(
        file_path='a_a.clover',
        content="""
import b

def a(x: int) -> int:
  return x + 1

def fn(x: int) -> int:
  return a(x) + b.fn(x)
""",
    ).full_path
    f_cb = self.create_tempfile(
        file_path='c_b.clover',
        content="""
import a.a
import b

def c(x: int) -> int:
  return x + 3

def call_outer(x: int) -> int:
  return c(x) + a.a.fn(x) + b.fn(x)
""",
    ).full_path
    self._compile_code(
        """
import a.a
import b
import c.b

def call_both(x: int) -> int:
  return a.a.fn(x) + c.b.c(x) + c.b.call_outer(x) + b.fn(x)
""",
        module_map={'a.a': f_aa, 'b': f_b, 'c.b': f_cb},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          self.mlir_module,
          headers=['test/mock_op.h'],
          target_namespace='mlir::test',
          default_namespace='mlir::test',
          dialect_to_namespace={'test': 'mlir::test'},
      )
    self.assertTrue(cpp_module.operation.verify())
    cpp_text = str(cpp_module)
    self.assertIn('"::mlir::test::a::a::a"', cpp_text)
    self.assertIn('"::mlir::test::a::a::fn"', cpp_text)
    self.assertIn('"::mlir::test::c::b::c"', cpp_text)
    self.assertIn('"::mlir::test::c::b::call_outer"', cpp_text)
    self.assertIn('"::mlir::test::b::fn"', cpp_text)

  def test_user_helper_named_verify_helper_is_regular_helper(self):
    with ir.InsertionPoint.at_block_begin(self.mlir_module.body):
      ir.Operation.create(
          'clover.declare_struct',
          attributes={
              'sym_name': ir.StringAttr.get('test.MockOp'),
              'members': ir.ArrayAttr.get([
                  ir.DictAttr.get({
                      'name': ir.StringAttr.get('block_size'),
                      'type': ir.TypeAttr.get(ir.IntegerType.get_signless(32)),
                  })
              ]),
          },
          loc=self.loc,
      )
    self._compile_code("""
import clover

def verify_helper(x: int) -> bool:
  return x > 0

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    assert verify_helper(self.block_size), "must be positive"
""")
    self.assertTrue(self.mlir_module.operation.verify())

    verify_helper_op = None
    mock_op_verifier = None
    for op in self.mlir_module.body.operations:
      if isinstance(op, func.FuncOp):
        if op.name.value == 'verify_helper':
          verify_helper_op = op
        elif 'MockOp' in op.name.value:
          mock_op_verifier = op

    self.assertIsNotNone(verify_helper_op)
    self.assertIsNotNone(mock_op_verifier)

    # verify_helper must NOT have clover_base_op and must NOT be an op verifier.
    self.assertNotIn('clover_base_op', verify_helper_op.attributes)
    self.assertFalse(symbols.is_verifier_func(verify_helper_op))

    # MockOp verifier must have clover_base_op and be an op verifier.
    self.assertIn('clover_base_op', mock_op_verifier.attributes)
    self.assertTrue(symbols.is_verifier_func(mock_op_verifier))

    # 1. C++ emission verification:
    # verify_helper is emitted as an internal helper function, not an op
    # verifier.
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          self.mlir_module,
          headers=['test/mock_op.h'],
          target_namespace='mlir::test',
          default_namespace='mlir::test',
          dialect_to_namespace={'test': 'mlir::test'},
      )
    self.assertTrue(cpp_module.operation.verify())
    cpp_text = str(cpp_module)
    self.assertIn('verify_helper', cpp_text)
    self.assertIn('@verify_helper(%arg0: si64) -> i1', cpp_text)
    self.assertIn('LogicalResult', cpp_text)

    # 2. Z3 verification:
    # Z3InputGenerator treats verify_helper as an inlined helper and enforces
    # its constraint.
    generator = z3_emitter_lib.Z3InputGenerator(self.mlir_module, 'test.MockOp')
    self.assertEqual(generator.solver.check(), z3.sat)
    block_size = generator.inputs[0].expr.members.block_size

    generator.solver.push()
    generator.solver.add(block_size <= 0)
    self.assertEqual(generator.solver.check(), z3.unsat)
    generator.solver.pop()

    generator.solver.push()
    generator.solver.add(block_size > 0)
    self.assertEqual(generator.solver.check(), z3.sat)
    generator.solver.pop()

  def test_imported_module_verify_helper_is_regular_helper(self):
    with ir.InsertionPoint.at_block_begin(self.mlir_module.body):
      ir.Operation.create(
          'clover.declare_struct',
          attributes={
              'sym_name': ir.StringAttr.get('test.MockOp'),
              'members': ir.ArrayAttr.get([
                  ir.DictAttr.get({
                      'name': ir.StringAttr.get('block_size'),
                      'type': ir.TypeAttr.get(ir.IntegerType.get_signless(32)),
                  })
              ]),
          },
          loc=self.loc,
      )
    f_mod = self.create_tempfile(
        file_path='helpers.clover',
        content="""
def verify_helper(x: int) -> bool:
  return x > 0
""",
    ).full_path
    self._compile_code(
        """
import clover
import helpers

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    assert helpers.verify_helper(self.block_size), "must be positive"
""",
        module_map={'helpers': f_mod},
    )
    self.assertTrue(self.mlir_module.operation.verify())

    mod_helper_op = None
    mock_op_verifier = None
    for op in self.mlir_module.body.operations:
      if isinstance(op, func.FuncOp):
        if 'verify_helper' in op.name.value:
          mod_helper_op = op
        elif 'MockOp' in op.name.value:
          mock_op_verifier = op

    self.assertIsNotNone(mod_helper_op)
    self.assertIsNotNone(mock_op_verifier)
    self.assertNotIn('clover_base_op', mod_helper_op.attributes)
    self.assertFalse(symbols.is_verifier_func(mod_helper_op))
    self.assertTrue(symbols.is_verifier_func(mock_op_verifier))

    # C++ emission
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          self.mlir_module,
          headers=['test/mock_op.h'],
          target_namespace='mlir::test',
          default_namespace='mlir::test',
          dialect_to_namespace={'test': 'mlir::test'},
      )
    self.assertTrue(cpp_module.operation.verify())
    cpp_text = str(cpp_module)
    self.assertIn('helpers::verify_helper', cpp_text)

    # Z3 verification
    generator = z3_emitter_lib.Z3InputGenerator(self.mlir_module, 'test.MockOp')
    self.assertEqual(generator.solver.check(), z3.sat)
    block_size = generator.inputs[0].expr.members.block_size

    generator.solver.push()
    generator.solver.add(block_size <= 0)
    self.assertEqual(generator.solver.check(), z3.unsat)
    generator.solver.pop()

    generator.solver.push()
    generator.solver.add(block_size > 0)
    self.assertEqual(generator.solver.check(), z3.sat)
    generator.solver.pop()

  def test_unroll_list_containment_unified_sources(self):
    """Tests in/all/any unrolling against class, imported, and module list constants."""
    helpers_file = self.create_tempfile(
        file_path='helpers_mod.clover',
        content="""
VALID_INTS = [1, 2, 3]
FLAGS = [True, True]
FLAG: bool = True
TAG: str = "valid"
""",
    ).full_path

    self._compile_code(
        """
import clover
import helpers_mod

MOD_VALID = [4, 5, 6]
MOD_FLAGS = [True, True]
MOD_FLAG: bool = False
MOD_TAG: str = "mod"

class MockOp(clover.Verifier, test.MockOp):
  CLASS_VALID = [10, 20]
  CLASS_FLAGS = [True, True]
  CLASS_FLAG: bool = True
  CLASS_TAG: str = "class"

  def verify(self):
    x = 10
    assert x in self.CLASS_VALID, 'class list containment'

    y = 2
    assert y in helpers_mod.VALID_INTS, 'imported list containment'

    z = 5
    assert z in MOD_VALID, 'module list containment'

    f1: bool = self.CLASS_FLAG
    assert f1, 'class bool'
    f2: bool = helpers_mod.FLAG
    assert f2, 'imported bool'

    assert all(self.CLASS_FLAGS), 'class list all'
    assert all(helpers_mod.FLAGS), 'imported list all'
    assert all(MOD_FLAGS), 'module list all'
    assert any(self.CLASS_FLAGS), 'class list any'

    assert all([x in self.CLASS_VALID, y in helpers_mod.VALID_INTS]), 'all of in'
    assert any([x in self.CLASS_VALID, z in MOD_VALID]), 'any of in'
""",
        module_map={'helpers_mod': helpers_file},
    )
    self.assertTrue(self.mlir_module.operation.verify())
    module_ir = str(self.mlir_module)
    self.assertIn('test.MockOp', module_ir)

  def test_getattr_invalid_argument_count_raises(self):
    with self.assertRaisesRegex(
        ValueError, r'getattr\(\) requires exactly 2 arguments, got 1'
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    x = getattr(self)
""")
    with self.assertRaisesRegex(
        ValueError, r'getattr\(\) requires exactly 2 arguments, got 3'
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    x = getattr(self, 'block_size', 0)
""")

  def test_getattr_non_comptime_attribute_name_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r'getattr\(\) attribute name must be a non-empty compile-time string'
        r' literal',
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    x = getattr(self, self.block_size)
""")

  def test_getattr_empty_or_non_string_attribute_name_raises(self):
    with self.assertRaisesRegex(
        ValueError,
        r'getattr\(\) attribute name must be a non-empty compile-time string'
        r' literal',
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    x = getattr(self, '')
""")
    with self.assertRaisesRegex(
        ValueError,
        r'getattr\(\) attribute name must be a non-empty compile-time string'
        r' literal',
    ):
      self._compile_code("""
import clover

class MockOp(clover.Verifier, test.MockOp):
  def verify(self):
    x = getattr(self, 123)
""")

  def test_isinstance_rejects_dynamic_type_meta_second_arg(self):
    tensor_s = self.root_scope.get_type('tensor')
    assert isinstance(tensor_s, types_mod.StructType)
    val_op = types_mod.StructType(
        'test.ValOp',
        {
            'lhs': types_mod.ValueType(tensor_s),
            'rhs': types_mod.ValueType(tensor_s),
        },
    )
    self.root_scope.add_type('test.ValOp', val_op)
    self.root_scope.add_symbol(
        'test.ValOp',
        scope_mod.ResolvedNode(value=None, type=types_mod.TypeMetaType(val_op)),
    )
    with self.assertRaisesRegex(
        ValueError,
        r'isinstance\(\) second argument must be a valid static type symbol',
    ):
      self._compile_code("""
import clover

class ValOp(clover.Verifier, test.ValOp):
  def verify(self):
    _ = isinstance(self.lhs.type, self.rhs.type)
""")


if __name__ == '__main__':
  absltest.main()
