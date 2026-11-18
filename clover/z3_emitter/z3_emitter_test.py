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

"""Unit tests for Z3 emitter core lowering."""

import fractions
import logging
import math
from unittest import mock

from absl.testing import absltest
from clover import clover_ops
from clover import types as types_mod
from clover.z3_emitter import builtins
from clover.z3_emitter import domain
from clover.z3_emitter import utils
from clover.z3_emitter import z3_emitter_lib
from clover.z3_emitter import z3_emitter_test_lib
from mlir import ir
import z3

_SIGN_QUADRANT_CASES = z3_emitter_test_lib._SIGN_QUADRANT_CASES


class Z3EmitterTest(z3_emitter_test_lib.Z3EmitterTestBase):

  def test_get_or_create_sort_basic_types(self):
    # 1. i1 -> z3.BoolSort()
    sort_i1 = domain.get_or_create_sort(self.generator, 'i1')
    self.assertEqual(sort_i1, z3.BoolSort())

    # 2. si64 -> z3.IntSort()
    sort_si64 = domain.get_or_create_sort(self.generator, 'si64')
    self.assertEqual(sort_si64, z3.IntSort())

    # 3. !clover.string -> z3.StringSort()
    sort_str = domain.get_or_create_sort(self.generator, '!clover.string')
    self.assertEqual(sort_str, z3.StringSort())

  def test_get_or_create_sort_optional_types(self):
    # !clover.optional<si64> -> returns Z3 Datatype
    # This might fail initially due to inner_type lookup and signature
    # mismatch of parse_clover_type.
    sort_opt1 = domain.get_or_create_sort(
        self.generator, '!clover.optional<si64>'
    )
    sort_opt2 = domain.get_or_create_sort(
        self.generator, '!clover.optional<si64>'
    )
    self.assertEqual(sort_opt1, sort_opt2)

    # Verify it is a datatype with constructors none and some
    self.assertTrue(hasattr(sort_opt1, 'none'))
    self.assertTrue(hasattr(sort_opt1, 'some'))

    # Verify accessors
    self.assertTrue(hasattr(sort_opt1, 'val'))
    # val should map optional<Int> -> Int
    self.assertEqual(sort_opt1.val.range(), z3.IntSort())

  def test_cache_stores_z3_sorts(self):
    # Verify that clover_to_z3_sort stores Z3 Sorts, not Clover Types.
    domain.get_or_create_sort(self.generator, 'si64')
    clover_type = types_mod.parse_clover_type('si64')
    cached_sort = self.generator.clover_to_z3_sort.get(clover_type)
    self.assertIsInstance(cached_sort, z3.SortRef)
    self.assertNotIsInstance(cached_sort, str)

    # Verify cache retrieval
    dummy_sort = z3.BoolSort()
    self.generator.clover_to_z3_sort[clover_type] = dummy_sort
    self.assertEqual(
        domain.get_or_create_sort(self.generator, 'si64'), dummy_sort
    )

  def test_visit_literal(self):
    ir_text = """
    module {
      %0 = "clover.literal"() {value = 1 : i1} : () -> i1
      %1 = "clover.literal"() {value = 42 : si64} : () -> si64
      %2 = "clover.literal"() {value = "hello"} : () -> !clover.string
    }
    """
    module = ir.Module.parse(ir_text, self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, None)

    ops = list(module.body.operations)
    self.assertLen(ops, 3)

    op_bool, op_int, op_str = ops[0], ops[1], ops[2]

    val_bool = generator.value_map[op_bool.result]
    val_int = generator.value_map[op_int.result]
    val_str = generator.value_map[op_str.result]

    self.assertTrue(z3.is_bool(val_bool))
    self.assertEqual(val_bool, z3.BoolVal(True))

    self.assertTrue(z3.is_int(val_int))
    self.assertEqual(val_int, z3.IntVal(42))

    self.assertTrue(z3.is_string(val_str))
    self.assertEqual(val_str, z3.StringVal('hello'))

  def test_declare_builtin_type_custom_types(self):
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "ui16"} : () -> ()
      "clover.declare_builtin_type"() {sym_name = "f8E4M3FNUZ"} : () -> ()
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, None)

    # Verify ui16 is registered and mapped to IntSort
    self.assertIn('ui16', generator.name_to_clover_type)
    clover_ui16 = generator.name_to_clover_type['ui16']
    self.assertEqual(clover_ui16, types_mod.IntegerType(width=16, signed=False))
    self.assertEqual(generator.clover_to_z3_sort[clover_ui16], z3.IntSort())

    # Verify f8E4M3FNUZ is registered and mapped to RealSort
    self.assertIn('f8E4M3FNUZ', generator.name_to_clover_type)
    clover_f8 = generator.name_to_clover_type['f8E4M3FNUZ']
    self.assertEqual(
        clover_f8, types_mod.FloatType(types_mod.FloatFormat.F8_E4M3FNUZ)
    )
    self.assertEqual(generator.clover_to_z3_sort[clover_f8], z3.RealSort())

  def test_visit_literal_float(self):
    mlir_text = """
    module {
      %0 = "clover.literal"() {value = 42.0 : f32} : () -> f32
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, None)

    op = list(module.body.operations)[0]
    val = generator.value_map[op.result]
    self.assertTrue(z3.is_real(val))
    self.assertEqual(val, z3.RealVal(42.0))

  def test_nominal_type_resolution(self):
    mlir_text = """
    module {
      "clover.declare_enum"() {sym_name = "MyEnum", values = ["A", "B"]} : () -> ()
      "clover.declare_struct"() {
        sym_name = "MyStruct",
        members = [{name = "val", type = !clover.typeref<MyEnum>}]
      } : () -> ()
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, None)

    struct_sort = domain.get_or_create_sort(
        generator, '!clover.typeref<MyStruct>'
    )
    self.assertIsInstance(struct_sort, z3.DatatypeSortRef)
    struct_sort_members = getattr(struct_sort, 'members')
    self.assertTrue(hasattr(struct_sort_members, 'val'))

    enum_sort = domain.get_or_create_sort(generator, '!clover.typeref<MyEnum>')
    self.assertEqual(struct_sort_members.val.range(), enum_sort)

  def test_range_empty(self):
    goblin = self.generator.to_sort_goblin()
    seq = builtins.handle_range(goblin, None, [z3.IntVal(5), z3.IntVal(2)])
    self.generator.solver.push()
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    model = self.generator.solver.model()
    result = utils.deconstruct_val(
        seq,
        model,
        self.generator.opaque_runtime_sort,
        list(self.generator.clover_to_z3_sort.values()),
    )
    self.generator.solver.pop()
    self.assertEqual(result, [])

  def test_range_len(self):
    goblin = self.generator.to_sort_goblin()
    seq = builtins.handle_range(goblin, None, [z3.IntVal(5)])
    len_expr = builtins.handle_len(goblin, None, [seq])
    self.generator.solver.push()
    self.generator.solver.add(len_expr == 5)
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    self.generator.solver.add(len_expr != 5)
    self.assertEqual(self._check(self.generator.solver), z3.unsat)
    self.generator.solver.pop()

  def test_range_mlir_integration(self):
    mlir_text = """
    module {
      func.func @test_fn() attributes {clover_base_op = "clover.AssertOp"} {
        %0 = "clover.literal"() {value = 5 : si64} : () -> si64
        %1 = "clover.call"(%0) {callee = @range} : (si64) -> !clover.list<si64>
        %2 = "clover.call"(%1) {callee = @len} : (!clover.list<si64>) -> si64
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    block = list(module.body.operations)[0].regions[0].blocks[0]
    v1 = list(block.operations)[1].result
    v2 = list(block.operations)[2].result
    generator.solver.push()
    self.assertEqual(self._check(generator.solver), z3.sat)
    model = generator.solver.model()
    res = utils.deconstruct_val(
        generator.value_map[v1],
        model,
        generator.opaque_runtime_sort,
        list(generator.clover_to_z3_sort.values()),
    )
    self.assertEqual(res, [0, 1, 2, 3, 4])
    self.assertEqual(
        generator.value_map[v2], z3.Length(generator.value_map[v1])
    )
    generator.solver.add(generator.value_map[v2] == 5)
    self.assertEqual(self._check(generator.solver), z3.sat)
    generator.solver.pop()

  def test_range_negative_invalid_arity(self):
    goblin = self.generator.to_sort_goblin()
    with self.assertRaisesRegex(
        ValueError, r'range\(\) takes 1 to 3 arguments'
    ):
      builtins.handle_range(goblin, None, [])
    with self.assertRaisesRegex(
        ValueError, r'range\(\) takes 1 to 3 arguments'
    ):
      builtins.handle_range(
          goblin,
          None,
          [z3.IntVal(1), z3.IntVal(2), z3.IntVal(3), z3.IntVal(4)],
      )

  def test_range_negative_step_zero(self):
    goblin = self.generator.to_sort_goblin()
    with self.assertRaisesRegex(
        ValueError, r'range\(\) arg 3 must not be zero'
    ):
      builtins.handle_range(
          goblin, None, [z3.IntVal(0), z3.IntVal(5), z3.IntVal(0)]
      )

  def test_range_negative_symbolic_arg(self):
    goblin = self.generator.to_sort_goblin()
    sym_var = z3.Int('x')
    with self.assertRaisesRegex(
        ValueError, r"range\(\) argument 'stop' must be a concrete integer"
    ):
      builtins.handle_range(goblin, None, [sym_var])

  def test_range_single_arg(self):
    goblin = self.generator.to_sort_goblin()
    seq = builtins.handle_range(goblin, None, [z3.IntVal(5)])
    self.generator.solver.push()
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    model = self.generator.solver.model()
    result = utils.deconstruct_val(
        seq,
        model,
        self.generator.opaque_runtime_sort,
        list(self.generator.clover_to_z3_sort.values()),
    )
    self.generator.solver.pop()
    self.assertEqual(result, [0, 1, 2, 3, 4])

  def test_range_start_stop(self):
    goblin = self.generator.to_sort_goblin()
    seq = builtins.handle_range(goblin, None, [z3.IntVal(2), z3.IntVal(6)])
    self.generator.solver.push()
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    model = self.generator.solver.model()
    result = utils.deconstruct_val(
        seq,
        model,
        self.generator.opaque_runtime_sort,
        list(self.generator.clover_to_z3_sort.values()),
    )
    self.generator.solver.pop()
    self.assertEqual(result, [2, 3, 4, 5])

  def test_range_start_stop_step(self):
    goblin = self.generator.to_sort_goblin()
    seq = builtins.handle_range(
        goblin, None, [z3.IntVal(1), z3.IntVal(10), z3.IntVal(3)]
    )
    self.generator.solver.push()
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    model = self.generator.solver.model()
    result = utils.deconstruct_val(
        seq,
        model,
        self.generator.opaque_runtime_sort,
        list(self.generator.clover_to_z3_sort.values()),
    )
    self.generator.solver.pop()
    self.assertEqual(result, [1, 4, 7])

  def test_range_step_negative(self):
    goblin = self.generator.to_sort_goblin()
    seq = builtins.handle_range(
        goblin, None, [z3.IntVal(5), z3.IntVal(1), z3.IntVal(-2)]
    )
    self.generator.solver.push()
    self.assertEqual(self._check(self.generator.solver), z3.sat)
    model = self.generator.solver.model()
    result = utils.deconstruct_val(
        seq,
        model,
        self.generator.opaque_runtime_sort,
        list(self.generator.clover_to_z3_sort.values()),
    )
    self.generator.solver.pop()
    self.assertEqual(result, [5, 3])

  def test_runtime_type_isinstance_and_refinement(self):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "Tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "AssertOp",
        members = [{name = "lhs", type = !clover.runtime_type}]
      } : () -> ()
      func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {clover_base_op = "clover.AssertOp"} {
        %0 = "clover.get_instance_member"(%arg0) {member_name = "lhs"} : (!clover.typeref<AssertOp>) -> !clover.runtime_type
        %1 = "clover.get_global_symbol"() {name = @Tensor} : () -> !clover.clover_type<TYPE_META>
        %2 = "clover.call"(%0, %1) {callee = @isinstance} : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        %msg = clover.literal "msg" -> !clover.string
        clover.assert_ %2 : i1, %msg

        %3 = "clover.get_instance_member"(%arg0) {member_name = "lhs"} : (!clover.typeref<AssertOp>) -> !clover.typeref<Tensor>
        %4 = "clover.get_instance_member"(%3) {member_name = "val"} : (!clover.typeref<Tensor>) -> si64
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')

    # Verify translation results
    block = list(module.body.operations)[2].regions[0].blocks[0]
    arg0 = block.arguments[0]
    v0 = list(block.operations)[0].result
    v1 = list(block.operations)[1].result
    v2 = list(block.operations)[2].result
    v3 = list(block.operations)[5].result
    v4 = list(block.operations)[6].result

    self.assertEqual(str(generator.value_map[arg0].sort()), 'AssertOp')
    self.assertEqual(str(generator.value_map[v0].sort()), 'opaque_runtime_type')
    self.assertEqual(str(generator.value_map[v1]), 'Nominal(1)')

    self.assertEqual(str(generator.value_map[v2].sort()), 'Bool')
    self.assertEqual(
        str(generator.value_map[v2]),
        'sort_tag(member_lhs(arg0)) == 1',
    )
    self.assertEqual(str(generator.value_map[v3].sort()), 'Tensor')
    self.assertEqual(
        str(generator.value_map[v3]),
        'unwrap_Tensor(member_lhs(arg0))',
    )
    self.assertEqual(str(generator.value_map[v4].sort()), 'Int')
    self.assertEqual(
        str(generator.value_map[v4]),
        'member_val(unwrap_Tensor(member_lhs(arg0)))',
    )

  def test_static_type_isinstance(self):
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
      "clover.declare_struct"() {
        sym_name = "MyStruct",
        members = [{name = "message", type = !clover.string}]
      } : () -> ()
      func.func @test_fn(%arg0: !clover.typeref<MyStruct>) attributes {clover_base_op = "clover.AssertOp"} {
        %0 = "clover.get_instance_member"(%arg0) {member_name = "message"} : (!clover.typeref<MyStruct>) -> !clover.string
        %1 = "clover.get_global_symbol"() {name = @str} : () -> !clover.clover_type<TYPE_META>
        %2 = "clover.call"(%0, %1) {callee = @isinstance} : (!clover.string, !clover.clover_type<TYPE_META>) -> i1
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')

    block = list(module.body.operations)[2].regions[0].blocks[0]
    v2 = list(block.operations)[2].result
    self.assertEqual(str(generator.value_map[v2]), 'True')

  def test_solve_isinstance(self):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "Tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "AssertOp",
        members = [{name = "lhs", type = !clover.runtime_type}]
      } : () -> ()
      func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {clover_base_op = "clover.AssertOp"} {
        %0 = "clover.get_instance_member"(%arg0) {member_name = "lhs"} : (!clover.typeref<AssertOp>) -> !clover.runtime_type
        %1 = "clover.get_global_symbol"() {name = @Tensor} : () -> !clover.clover_type<TYPE_META>
        %2 = "clover.call"(%0, %1) {callee = @isinstance} : (!clover.runtime_type, !clover.clover_type<TYPE_META>) -> i1
        %msg = clover.literal "msg" -> !clover.string
        clover.assert_ %2 : i1, %msg
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    sample = generator.next()
    self.assertRegex(sample, r'^AssertOp\(lhs=Tensor\(val=\d+\)\)$')

  def test_len_string(self):
    mlir_text = """
    module {
      "clover.declare_builtin_type"() {sym_name = "str"} : () -> ()
      func.func @test_fn() attributes {clover_base_op = "clover.AssertOp"} {
        %0 = "clover.literal"() {value = "hello"} : () -> !clover.string
        %1 = "clover.call"(%0) {callee = @len} : (!clover.string) -> si64
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')

    block = list(module.body.operations)[1].regions[0].blocks[0]
    v1 = list(block.operations)[1].result
    self.assertEqual(str(generator.value_map[v1]), 'Length("hello")')

  def test_len_list(self):
    mlir_text = """
    module {
      func.func @test_fn(%arg0: !clover.list<si64>) attributes {clover_base_op = "clover.AssertOp"} {
        %0 = "clover.call"(%arg0) {callee = @len} : (!clover.list<si64>) -> si64
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')

    block = list(module.body.operations)[0].regions[0].blocks[0]
    v0 = list(block.operations)[0].result
    self.assertEqual(str(generator.value_map[v0]), 'Length(arg0)')

  def test_solve_list(self):
    mlir_text = """
    module {
      func.func @verify_clover.AssertOp(%arg0: !clover.list<si64>) attributes {clover_base_op = "clover.AssertOp"} {
        %0 = "clover.call"(%arg0) {callee = @len} : (!clover.list<si64>) -> si64
        %1 = "clover.literal"() {value = 3 : si64} : () -> si64
        %2 = clover.compare %0 eq %1 : si64
        %msg = clover.literal "msg" -> !clover.string
        clover.assert_ %2 : i1, %msg
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    sample = generator.next()
    # Expecting a list of length 3, e.g., [0, 0, 0] or similar.
    # The output format for a single input is just the formatted value.
    # So we expect something like "[0, 0, 0]".
    self.assertRegex(sample, r'^\[\d+, \d+, \d+\]$')

  def test_solve_list_equality(self):
    mlir_text = """
    module {
      func.func @verify_clover.AssertOp(%arg0: si64, %arg1: si64) attributes {clover_base_op = "clover.AssertOp"} {
        %0 = "clover.list"(%arg0, %arg1) : (si64, si64) -> !clover.list<si64>
        %1 = "clover.literal"() {value = 42 : si64} : () -> si64
        %2 = "clover.literal"() {value = 100 : si64} : () -> si64
        %3 = "clover.list"(%1, %2) : (si64, si64) -> !clover.list<si64>
        %4 = clover.compare %0 eq %3 : !clover.list<si64>
        %msg = clover.literal "msg" -> !clover.string
        clover.assert_ %4 : i1, %msg
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    sample = generator.next()
    self.assertEqual(sample, '42, 100')

  def test_clash_member_name(self):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "MyStruct",
        members = [{name = "name", type = si64}]
      } : () -> ()
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, None)
    struct_sort = domain.get_or_create_sort(
        generator, '!clover.typeref<MyStruct>'
    )
    # This call to str(struct_sort.name()) will fail if struct_sort.name was
    # overwritten by Z3 accessor!
    self.assertEqual(str(struct_sort.name()), 'MyStruct')

  def test_user_defined_function_inlining(self):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "AssertOp",
        members = []
      } : () -> ()
      func.func @identity(%arg0: si64) -> si64 {
        func.return %arg0 : si64
      }
      func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {clover_base_op = "clover.AssertOp"} {
        %0 = "clover.literal"() {value = 42 : si64} : () -> si64
        %1 = "clover.call"(%0) {callee = @identity} : (si64) -> si64
        %2 = "clover.literal"() {value = 42 : si64} : () -> si64
        %3 = clover.compare %1 eq %2 : si64
        %msg = clover.literal "msg" -> !clover.string
        clover.assert_ %3 : i1, %msg
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    sample = generator.next()
    self.assertEqual(sample, 'AssertOp()')

  def test_tensor_struct_declaration(self):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "Tensor",
        members = [
          {name = "shape", type = !clover.list<si64>},
          {name = "element_type", type = !clover.clover_type<TYPE_META>}
        ]
      } : () -> ()
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, None)
    tensor_sort = domain.get_or_create_sort(
        generator, '!clover.typeref<Tensor>'
    )
    self.assertIsInstance(tensor_sort, z3.DatatypeSortRef)
    self.assertTrue(hasattr(tensor_sort, 'member_shape'))
    self.assertTrue(hasattr(tensor_sort, 'member_element_type'))
    self.assertEqual(str(tensor_sort.member_element_type.range()), 'TypeMeta')

  def test_unary_op_not_and_neg(self):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "AssertOp",
        members = []
      } : () -> ()
      func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {clover_base_op = "clover.AssertOp"} {
        %msg = clover.literal "msg" -> !clover.string
        %c_true = "clover.literal"() {value = 1 : i1} : () -> i1
        %not_true = clover.unaryop not %c_true : i1
        %c_false = "clover.literal"() {value = 0 : i1} : () -> i1
        %not_true_eq_false = clover.compare %not_true eq %c_false : i1
        clover.assert_ %not_true_eq_false : i1, %msg

        %c_neg42 = "clover.literal"() {value = -42 : si64} : () -> si64
        %neg_neg42 = clover.unaryop neg %c_neg42 : si64
        %c_42 = "clover.literal"() {value = 42 : si64} : () -> si64
        %neg_neg42_eq_42 = clover.compare %neg_neg42 eq %c_42 : si64
        clover.assert_ %neg_neg42_eq_42 : i1, %msg

        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    sample = generator.next()
    self.assertEqual(sample, 'AssertOp()')

  def test_bin_op_arithmetic_and_logical(self):
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "AssertOp",
        members = []
      } : () -> ()
      func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {clover_base_op = "clover.AssertOp"} {
        %msg = clover.literal "msg" -> !clover.string
        %c_10 = "clover.literal"() {value = 10 : si64} : () -> si64
        %c_2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %add = clover.binop %c_10 add %c_2 : si64
        %c_12 = "clover.literal"() {value = 12 : si64} : () -> si64
        %add_eq = clover.compare %add eq %c_12 : si64
        clover.assert_ %add_eq : i1, %msg

        %floordiv = clover.binop %c_10 floordiv %c_2 : si64
        %c_5 = "clover.literal"() {value = 5 : si64} : () -> si64
        %floordiv_eq = clover.compare %floordiv eq %c_5 : si64
        clover.assert_ %floordiv_eq : i1, %msg

        %c_true = "clover.literal"() {value = 1 : i1} : () -> i1
        %c_false = "clover.literal"() {value = 0 : i1} : () -> i1
        %or = clover.binop %c_true logical_or %c_false : i1
        clover.assert_ %or : i1, %msg

        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    sample = generator.next()
    self.assertEqual(sample, 'AssertOp()')

  def test_chained_comparison_lowers(self):
    """Regression guard: the IR cloverc emits for `a < b < c` must lower.

    cloverc used to reduce comparison chains with BITAND, which this emitter
    has no lowering for, so any chained comparison in a verifier crashed the
    Z3 backend. Chains now reduce with LOGICAL_AND.
    """
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "AssertOp",
        members = []
      } : () -> ()
      func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {clover_base_op = "clover.AssertOp"} {
        %msg = clover.literal "msg" -> !clover.string
        %c_1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %c_2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %c_3 = "clover.literal"() {value = 3 : si64} : () -> si64
        %lt1 = clover.compare %c_1 lt %c_2 : si64
        %lt2 = clover.compare %c_2 lt %c_3 : si64
        %chain = clover.binop %lt1 logical_and %lt2 : i1
        clover.assert_ %chain : i1, %msg
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    sample = generator.next()
    self.assertEqual(sample, 'AssertOp()')

  def test_floor_div_matches_python_semantics(self):
    """`//` must floor, including when exactly one operand is negative.

    SMT-LIB integer division is Euclidean: the remainder is always
    non-negative, so the quotient rounds *up* when the divisor is negative
    (`7 div -2 == -3`). Python floors (`7 // -2 == -4`). Lowering `floordiv`
    straight to Z3's `/` therefore produced wrong verification conditions for
    negative divisors.
    """
    for lhs, rhs in _SIGN_QUADRANT_CASES:
      with self.subTest(lhs=lhs, rhs=rhs):
        self._assert_binop_equals(lhs, 'floordiv', rhs, lhs // rhs)

  def test_mod_matches_python_semantics(self):
    """`%` must take the sign of the divisor.

    SMT-LIB's `mod` is always non-negative (`7 mod -2 == 1`), while Python's
    `%` takes the sign of the divisor (`7 % -2 == -1`). Lowering `mod`
    straight to Z3's `%` therefore produced wrong verification conditions
    whenever the divisor was negative -- which matters directly for
    divisibility constraints like `dim % block_size == 0`.
    """
    for lhs, rhs in _SIGN_QUADRANT_CASES:
      with self.subTest(lhs=lhs, rhs=rhs):
        self._assert_binop_equals(lhs, 'mod', rhs, lhs % rhs)

  def test_floor_div_and_mod_satisfy_the_division_identity(self):
    """Proves `a == (a // b) * b + (a % b)` for *all* integers with `b != 0`.

    Python defines `//` and `%` together, so the two lowerings have to be
    mutually consistent, not merely individually plausible. This is a real
    universal proof rather than a spot check: it asks the solver to refute the
    identity and requires `unsat`.
    """
    a, b = z3.Ints('a b')
    solver = z3.Solver()
    solver.add(b != 0)
    solver.add(z3.Not(a == utils.floor_div(a, b) * b + utils.python_mod(a, b)))
    self.assertEqual(self._check(solver), z3.unsat)

  def test_mod_takes_the_sign_of_the_divisor_for_all_integers(self):
    """Proves `a % b` is zero or shares the sign of `b`, for all `b != 0`.

    This is the property SMT-LIB's `mod` violates, stated universally.
    """
    a, b = z3.Ints('a b')
    remainder = utils.python_mod(a, b)
    solver = z3.Solver()
    solver.add(b != 0)
    solver.add(
        z3.Not(
            z3.Or(
                remainder == 0,
                z3.And(b > 0, remainder > 0, remainder < b),
                z3.And(b < 0, remainder < 0, remainder > b),
            )
        )
    )
    self.assertEqual(self._check(solver), z3.unsat)

  def test_cast_widening_preserves_the_value(self):
    """`clover.cast` integer widening must not perturb the value it is handed.

    Z3 integers are unbounded, so the conversion has nothing to do -- but
    "nothing to do" has to be verified rather than assumed, since a wrong
    lowering here would silently corrupt every shape constraint that pairs an
    extent with an attribute.
    """
    for value in (0, 1, -1, 2**31 - 1, -(2**31), 2**32 - 1, 2**63 - 1):
      with self.subTest(value=value):
        self._assert_widened_binop_equals(value, 'add', 0, value)

  def test_widened_operands_preserve_the_division_identity(self):
    """`//` and `%` must stay mutually consistent across a widening.

    The two operators were made consistent by construction (`a == (a // b) * b
    + (a % b)`), and a conversion inserted between the operand and the
    operator is exactly the kind of change that could quietly break the
    pairing for one of them but not the other. Both are exercised over the
    same widened inputs so they cannot drift apart.
    """
    for lhs, rhs in _SIGN_QUADRANT_CASES:
      with self.subTest(lhs=lhs, rhs=rhs):
        self._assert_widened_binop_equals(lhs, 'floordiv', rhs, lhs // rhs)
        self._assert_widened_binop_equals(lhs, 'mod', rhs, lhs % rhs)
        self.assertEqual(lhs, (lhs // rhs) * rhs + (lhs % rhs))

  def test_widening_an_unsigned_32_bit_maximum_stays_positive(self):
    """The boundary the widening exists to protect, checked rather than argued.

    A `ui32` at its maximum is the value most likely to be mishandled by a
    conversion that got signedness wrong: reinterpreted as signed 32-bit it is
    `-1`, and the resulting `//` and `%` would both change sign. Widening to
    `si64` must keep it positive.
    """
    unsigned_max = 2**32 - 1
    self._assert_widened_binop_equals(unsigned_max, 'floordiv', 2, 2**31 - 1)
    self._assert_widened_binop_equals(unsigned_max, 'mod', 2, 1)

  def test_ceil_div_idiom_matches_the_ceiling(self):
    """`-((-a) // b)`, as `clover.ceil_div` compiles, must be `ceil(a / b)`.

    PoolingOp shape inference (`Padding::OutputDimensionSize`) is built on
    `MathUtil::CeilOfRatio`, which `lib/stdlib.clover` expresses as negated
    floor division. The expected values come from exact rational arithmetic
    rather than the same idiom, so this checks the idiom as well as its
    lowering.
    """
    for lhs, rhs in _SIGN_QUADRANT_CASES:
      with self.subTest(lhs=lhs, rhs=rhs):
        expected = math.ceil(fractions.Fraction(lhs, rhs))
        mlir_text = f"""
        module {{
          "clover.declare_struct"() {{
            sym_name = "AssertOp",
            members = []
          }} : () -> ()
          func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {{clover_base_op = "clover.AssertOp"}} {{
            %msg = clover.literal "msg" -> !clover.string
            %lhs = "clover.literal"() {{value = {lhs} : si64}} : () -> si64
            %rhs = "clover.literal"() {{value = {rhs} : si64}} : () -> si64
            %neg_lhs = clover.unaryop neg %lhs : si64
            %floor = clover.binop %neg_lhs floordiv %rhs : si64
            %got = clover.unaryop neg %floor : si64
            %want = "clover.literal"() {{value = {expected} : si64}} : () -> si64
            %eq = clover.compare %got eq %want : si64
            clover.assert_ %eq : i1, %msg
            func.return
          }}
        }}
        """
        module = ir.Module.parse(mlir_text, context=self.ctx)
        generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
        self.assertEqual(generator.next(), 'AssertOp()')

  def test_ceil_div_idiom_is_the_ceiling_for_all_integers(self):
    """Proves `c = -((-a) // b)` satisfies `c - 1 < a / b <= c`, for `b != 0`.

    That pair of inequalities defines the ceiling. They are stated multiplied
    through by `b`, so the direction flips with the sign of `b`.
    """
    a, b = z3.Ints('a b')
    c = -utils.floor_div(-a, b)
    solver = z3.Solver()
    solver.add(b != 0)
    solver.add(
        z3.Not(
            z3.Or(
                z3.And(b > 0, (c - 1) * b < a, a <= c * b),
                z3.And(b < 0, (c - 1) * b > a, a >= c * b),
            )
        )
    )
    self.assertEqual(self._check(solver), z3.unsat)

  def test_boolean_reduction_chains_lower(self):
    """Backend-parity guard for `all()` / `any()`.

    cloverc unrolls both entirely in the frontend, so what reaches this
    emitter is only a chain of `clover.binop{logical_and|logical_or}` plus,
    for the empty case, a `clover.literal`. Z3 therefore gets a finite
    conjunction rather than a quantifier. The C++ side of the same contract is
    pinned by `cpp_emitter/test/boolean_reductions.mlir`.

    The asserts encode `all([t, t, t])`, `any([f, f, t])`, `all([])` and
    `not any([])`, so a wrong identity for the empty cases makes the solver
    unsatisfiable and `next()` raises `StopIteration`.
    """
    mlir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "AssertOp",
        members = []
      } : () -> ()
      func.func @verify_clover.AssertOp(%arg0: !clover.typeref<AssertOp>) attributes {clover_base_op = "clover.AssertOp"} {
        %msg = clover.literal "msg" -> !clover.string
        %t = "clover.literal"() {value = 1 : i1} : () -> i1
        %f = "clover.literal"() {value = 0 : i1} : () -> i1

        %and1 = clover.binop %t logical_and %t : i1
        %and2 = clover.binop %and1 logical_and %t : i1
        clover.assert_ %and2 : i1, %msg

        %or1 = clover.binop %f logical_or %f : i1
        %or2 = clover.binop %or1 logical_or %t : i1
        clover.assert_ %or2 : i1, %msg

        // all([]) is vacuously true.
        %vac_true = "clover.literal"() {value = 1 : i1} : () -> i1
        clover.assert_ %vac_true : i1, %msg

        // any([]) is vacuously false, so its negation holds.
        %vac_false = "clover.literal"() {value = 0 : i1} : () -> i1
        %not_vac_false = clover.unaryop not %vac_false : i1
        clover.assert_ %not_vac_false : i1, %msg

        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')
    self.assertEqual(generator.next(), 'AssertOp()')

  def test_get_element_lowers_to_nth(self):
    """Backend-parity guard for `clover.get_element`.

    The IR here is what cloverc emits for `shape[-1]` on a list whose length
    is only known at runtime: `len` plus an `add`, feeding the index. The C++
    side of the same contract is pinned by
    `cpp_emitter/test/get_element.mlir`.

    Asserting both the length and the value of the last element makes the
    solver produce a sequence that can only be right if the index arithmetic
    and `Nth` agree.
    """
    mlir_text = """
    module {
      func.func @verify_clover.AssertOp(%arg0: !clover.list<si64>) attributes {clover_base_op = "clover.AssertOp"} {
        %len = "clover.call"(%arg0) {callee = @len} : (!clover.list<si64>) -> si64
        %neg = "clover.literal"() {value = -1 : si64} : () -> si64
        %idx = clover.binop %len add %neg : si64
        %last = clover.get_element %arg0[%idx] : (!clover.list<si64>, si64) -> si64
        %three = "clover.literal"() {value = 3 : si64} : () -> si64
        %seven = "clover.literal"() {value = 7 : si64} : () -> si64
        %rank_ok = clover.compare %len eq %three : si64
        %last_ok = clover.compare %last eq %seven : si64
        %both = clover.binop %rank_ok logical_and %last_ok : i1
        %msg = clover.literal "msg" -> !clover.string
        clover.assert_ %both : i1, %msg
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')

    block = list(module.body.operations)[0].regions[0].blocks[0]
    last = list(block.operations)[3].result
    self.assertEqual(
        str(generator.value_map[last]),
        'Nth(Concat(arg0, Unit(__seq_sentinel_Int)),\n'
        '    If(And(Length(arg0) + -1 >= 0,\n'
        '           Length(arg0) + -1 < Length(arg0)),\n'
        '       Length(arg0) + -1,\n'
        '       Length(arg0)))',
    )
    self.assertRegex(generator.next(), r'^\[-?\d+, -?\d+, 7\]$')

  def test_get_element_constrains_index_in_bounds(self):
    """`clover.get_element` constrains `0 <= index < Length(sequence)` in Z3."""
    mlir_text = """
    module {
      func.func @verify_clover.AssertOp(%arg0: !clover.list<si64>, %arg1: si64) attributes {clover_base_op = "clover.AssertOp"} {
        %elem = clover.get_element %arg0[%arg1] : (!clover.list<si64>, si64) -> si64
        %five = "clover.literal"() {value = 5 : si64} : () -> si64
        %ok = clover.compare %elem eq %five : si64
        %msg = clover.literal "msg" -> !clover.string
        clover.assert_ %ok : i1, %msg
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'clover.AssertOp')

    seq_val = generator.value_map[
        list(module.body.operations)[0].regions[0].blocks[0].arguments[0]
    ]
    idx_val = generator.value_map[
        list(module.body.operations)[0].regions[0].blocks[0].arguments[1]
    ]

    # Negative index is unsatisfiable because `visit_get_element` asserts
    # `idx >= 0`.
    generator.solver.push()
    generator.solver.add(idx_val < 0)
    self.assertEqual(self._check(generator.solver), z3.unsat)
    generator.solver.pop()

    # Index >= Length(seq) is unsatisfiable because `visit_get_element` asserts
    # `idx < Length(seq)`.
    generator.solver.push()
    generator.solver.add(idx_val >= z3.Length(seq_val))
    self.assertEqual(self._check(generator.solver), z3.unsat)
    generator.solver.pop()

  def test_scf_if_guarded_assertions(self):
    mlir_text = """
    module {
      func.func @test(%cond: i1, %val: si64) attributes {clover_base_op = "test_op"} {
        "scf.if"(%cond) ({
          %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
          %eq = clover.compare %val eq %c0 : si64
          %msg = clover.literal "msg" -> !clover.string
          clover.assert_ %eq : i1, %msg
          "scf.yield"() : () -> ()
        }, {
          "scf.yield"() : () -> ()
        }) : (i1) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test_op')

    assertions = generator.solver.assertions()
    found = False
    for assoc in assertions:
      if z3.is_implies(assoc):
        cond_part = assoc.arg(0)
        assert_part = assoc.arg(1)
        if z3.eq(cond_part, generator.inputs[0].expr):
          if z3.is_eq(assert_part):
            lhs = assert_part.arg(0)
            rhs = assert_part.arg(1)
            if (
                z3.eq(lhs, generator.inputs[1].expr)
                and z3.eq(rhs, z3.IntVal(0))
            ) or (
                z3.eq(lhs, z3.IntVal(0))
                and z3.eq(rhs, generator.inputs[1].expr)
            ):
              found = True
              break
    self.assertTrue(
        found, f'Could not find expected guarded assertion in: {assertions}'
    )

  def test_scf_if_yield_values(self):
    mlir_text = """
    module {
      func.func @test(%cond: i1, %v1: si64, %v2: si64) -> si64 attributes {clover_base_op = "test_op"} {
        %res = "scf.if"(%cond) ({
          "scf.yield"(%v1) : (si64) -> ()
        }, {
          "scf.yield"(%v2) : (si64) -> ()
        }) : (i1) -> si64
        func.return %res : si64
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test_op')

    func_op = list(module.body.operations)[0]
    scf_if_op = list(func_op.regions[0].blocks[0].operations)[0]
    res_val = scf_if_op.result

    z3_val = generator.value_map[res_val]
    expected = z3.If(
        generator.inputs[0].expr,
        generator.inputs[1].expr,
        generator.inputs[2].expr,
    )
    self.assertTrue(z3.eq(z3_val, expected))

  def test_nested_scf_if(self):
    mlir_text = """
    module {
      func.func @test(%cond1: i1, %cond2: i1, %val: si64) attributes {clover_base_op = "test_op"} {
        "scf.if"(%cond1) ({
          "scf.if"(%cond2) ({
            %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
            %eq = clover.compare %val eq %c0 : si64
            %msg = clover.literal "msg" -> !clover.string
            clover.assert_ %eq : i1, %msg
            "scf.yield"() : () -> ()
          }, {
            "scf.yield"() : () -> ()
          }) : (i1) -> ()
          "scf.yield"() : () -> ()
        }, {
          "scf.yield"() : () -> ()
        }) : (i1) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(mlir_text, context=self.ctx)
    generator = z3_emitter_lib.Z3InputGenerator(module, 'test_op')

    assertions = generator.solver.assertions()
    found = False
    for assoc in assertions:
      if z3.is_implies(assoc):
        guard = assoc.arg(0)
        assert_part = assoc.arg(1)

        if z3.is_and(guard):
          if z3.eq(guard.arg(0), generator.inputs[0].expr) and z3.eq(
              guard.arg(1), generator.inputs[1].expr
          ):
            if z3.is_eq(assert_part):
              lhs = assert_part.arg(0)
              rhs = assert_part.arg(1)
              if (
                  z3.eq(lhs, generator.inputs[2].expr)
                  and z3.eq(rhs, z3.IntVal(0))
              ) or (
                  z3.eq(lhs, z3.IntVal(0))
                  and z3.eq(rhs, generator.inputs[2].expr)
              ):
                found = True
                break
    self.assertTrue(
        found,
        f'Could not find expected nested guarded assertion in: {assertions}',
    )

  def test_solver_rlimit_fails_reproducibly_when_exceeded(self):
    """`_check`, `_prove`, and `_assert_admits` enforce `SOLVER_RLIMIT`."""
    a, b = z3.Ints('rlimit_a rlimit_b')
    claim = a == utils.floor_div(a, b) * b + utils.python_mod(a, b)
    with (
        mock.patch.object(z3_emitter_test_lib, 'SOLVER_RLIMIT', 1),
        mock.patch.object(z3_emitter_test_lib, 'SOLVER_TIMEOUT_MS', 60_000),
    ):
      # 1. Direct `_check` enforces rlimit.
      solver = z3.Solver()
      solver.add(b != 0)
      solver.add(z3.Not(claim))
      with self.assertRaisesRegex(
          AssertionError,
          r'Solver returned unknown \(max\. resource limit exceeded\)',
      ):
        self._check(solver)

      # 2. `_prove` enforces rlimit.
      with self.assertRaisesRegex(
          AssertionError,
          r'Solver returned unknown \(max\. resource limit exceeded\)',
      ):
        self._prove(claim, b != 0)

      # 3. Incremental `z3.Solver` instances (after `push()`) report `rlimit`
      # exhaustion via `smt::context`'s `reslimit` cancel handler as `canceled`.
      with self.assertRaisesRegex(
          AssertionError,
          r'Solver returned unknown \((max\. resource limit'
          r' exceeded|canceled)\)',
      ):
        self._assert_admits(
            self.generator,
            z3.And(b != 0, z3.Not(claim)),
            z3.unsat,
        )

  def test_solver_rlimit_is_per_check_and_not_cumulative(self):
    """`SOLVER_RLIMIT` is a per-check scoped delta limit, not cumulative."""
    # Each check performs a nonlinear integer arithmetic proof of the division
    # identity with distinct variables on an isolated Z3 context.
    # To avoid hard-coding Z3 internal rlimit costs (which vary across platforms
    # and solver versions), we first calibrate the cost per check under a
    # generous limit, derive `per_check_rlimit = ceil(1.2 * max(costs))`, and
    # then verify on a fresh solver context that all checks succeed individually
    # while the cumulative rlimit consumed exceeds `per_check_rlimit`.
    num_checks = 10

    def _run_checks(
        ctx: z3.Context, solver: z3.Solver, limit: int | None = None
    ) -> list[int]:
      deltas = []
      for i in range(num_checks):
        solver.push()
        a_i = z3.Int(f'per_check_a_{i}', ctx=ctx)
        b_i = z3.Int(f'per_check_b_{i}', ctx=ctx)
        solver.add(b_i != 0)
        claim_i = a_i == utils.floor_div(a_i, b_i) * b_i + utils.python_mod(
            a_i, b_i
        )
        solver.add(z3.Not(claim_i))
        count_before = (
            solver.statistics().get_key_value('rlimit count')
            if solver.statistics()
            else 0
        )
        self.assertEqual(self._check(solver), z3.unsat)
        count_after = solver.statistics().get_key_value('rlimit count')
        delta = count_after - (count_before or 0)
        self.assertGreater(delta, 0)
        if limit is not None:
          self.assertLess(delta, limit)
        solver.pop()
        deltas.append(delta)
      return deltas

    # Pass 1: Calibrate check costs on a fresh context with generous rlimit.
    calibration_ctx = z3.Context()
    calibration_solver = z3.Solver(ctx=calibration_ctx)
    with (
        mock.patch.object(z3_emitter_test_lib, 'SOLVER_RLIMIT', 10_000_000),
        mock.patch.object(z3_emitter_test_lib, 'SOLVER_TIMEOUT_MS', 60_000),
    ):
      costs = _run_checks(calibration_ctx, calibration_solver)

    self.assertGreater(
        sum(costs),
        1.2 * max(costs),
        f'Calibration total ({sum(costs)}) must exceed 1.2x max single-check'
        f' cost ({max(costs)}); costs={costs}',
    )
    per_check_rlimit = math.ceil(1.2 * max(costs))
    logging.info(
        'Calibrated Z3 rlimit costs across %d checks: costs=%s, max=%d,'
        ' sum=%d, per_check_rlimit=%d',
        num_checks,
        costs,
        max(costs),
        sum(costs),
        per_check_rlimit,
    )

    # Pass 2: Verify on a fresh context with calibrated per-check rlimit.
    ctx = z3.Context()
    solver = z3.Solver(ctx=ctx)
    with (
        mock.patch.object(
            z3_emitter_test_lib, 'SOLVER_RLIMIT', per_check_rlimit
        ),
        mock.patch.object(z3_emitter_test_lib, 'SOLVER_TIMEOUT_MS', 60_000),
    ):
      _run_checks(ctx, solver, limit=per_check_rlimit)

    final_rlimit = solver.statistics().get_key_value('rlimit count')
    self.assertGreater(
        final_rlimit,
        per_check_rlimit,
        f'Cumulative rlimit ({final_rlimit}) must exceed'
        f' per-check limit ({per_check_rlimit})',
    )

  def test_track_assertions(self):
    """Verifies assertion tracking populates AssertionSite and switches."""
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
      cond = clover_ops.literal(
          value=ir.BoolAttr.get(True),
          result=ir.IntegerType.get_signless(1),
      )
      msg = clover_ops.literal(
          value=ir.StringAttr.get('error message'),
          result=ir.Type.parse('!clover.string'),
      )
      assert_op = clover_ops.assert_(  # pylint: disable=g-deprecated-assert
          cond, msg
      )
      assert_op.operation.attributes['clover_divergence'] = ir.StringAttr.get(
          '#42'
      )

    gen = z3_emitter_lib.Z3InputGenerator(module, None, track_assertions=True)
    self.assertLen(gen.assertion_sites, 1)
    site = gen.assertion_sites[0]
    self.assertEqual(site.index, 0)
    self.assertEqual(site.divergence, '#42')
    self.assertEqual(site.message_hint, 'error message')
    self.assertLen(site.instances, 1)
    self.assertIsNone(site.instances[0].guard)

  def test_constant_operand_sources_mapping(self):
    """Verifies constant_operand_sources for op members and standalone non-ops."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "tensor",
        members = [{name = "val", type = si64}]
      } : () -> ()
      "clover.declare_struct"() {
        sym_name = "test.ConstOp",
        members = [{name = "axis", type = !clover.typeref<tensor>}]
      } : () -> ()
      func.func @verify_test.ConstOp(%arg0: !clover.typeref<test.ConstOp>)
          attributes {clover_base_op = "test.ConstOp"} {
        %axis = "clover.get_instance_member"(%arg0) {member_name = "axis"}
            : (!clover.typeref<test.ConstOp>) -> !clover.typeref<tensor>
        %c = "clover.call"(%axis) {callee = @constant_int}
            : (!clover.typeref<tensor>) -> !clover.optional<si64>
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, context=self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.ConstOp')
    self.assertEqual(
        dict(gen.constant_operand_sources),
        {
            'constant_int_0': z3_emitter_lib.ConstantOperandSource(
                kind=z3_emitter_lib.ConstantOperandKind.INT,
                member_name='axis',
            )
        },
    )

    sort = z3.DeclareSort('TestSort')
    member_decl = z3.Function('member_axis', sort, z3.IntSort())
    obj = z3.Const('obj', sort)
    gen.get_or_create_constant_int(member_decl(obj))
    self.assertEqual(
        gen.constant_operand_sources['constant_int_1'],
        z3_emitter_lib.ConstantOperandSource(
            kind=z3_emitter_lib.ConstantOperandKind.INT,
            member_name=None,
        ),
    )

  def test_skip_assert_sites_untracked(self):
    """Verifies skip_assert_sites drops assertion in untracked mode."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.MockOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "val", ods_operand_index = 0 : i64, type = si64}
        ]
      } : () -> ()
      func.func @verify_test.MockOp(%arg0: !clover.typeref<test.MockOp>) attributes {clover_base_op = "test.MockOp"} {
        %val = "clover.get_instance_member"(%arg0) {member_name = "val"} : (!clover.typeref<test.MockOp>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %cond0 = "clover.compare"(%val, %c0) {pred = 4 : i32} : (si64, si64) -> i1
        %msg0 = "clover.literal"() {value = "val must be > 0"} : () -> !clover.string
        "clover.assert_"(%cond0, %msg0) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, self.ctx)
    # Without skip: solver has val > 0, so val == -5 is UNSAT
    gen_no_skip = z3_emitter_lib.Z3InputGenerator(
        module, 'test.MockOp', track_assertions=False
    )
    val_var = gen_no_skip.inputs[0].expr.members.val
    gen_no_skip.solver.push()
    gen_no_skip.solver.add(val_var == -5)
    self.assertEqual(gen_no_skip.solver.check(), z3.unsat)
    gen_no_skip.solver.pop()

    # With skip: site 0 is skipped, so val == -5 is SAT
    gen_skip = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.MockOp',
        track_assertions=False,
        skip_assert_sites={('test.MockOp', 0)},
    )
    val_var_skip = gen_skip.inputs[0].expr.members.val
    gen_skip.solver.push()
    gen_skip.solver.add(val_var_skip == -5)
    self.assertEqual(gen_skip.solver.check(), z3.sat)
    gen_skip.solver.pop()

  def test_skip_assert_sites_tracked(self):
    """Verifies skip_assert_sites leaves instances empty in tracked mode."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.MockOp",
        cpp_namespace = "mlir::test",
        members = [
          {name = "val", ods_operand_index = 0 : i64, type = si64}
        ]
      } : () -> ()
      func.func @verify_test.MockOp(%arg0: !clover.typeref<test.MockOp>) attributes {clover_base_op = "test.MockOp"} {
        %val = "clover.get_instance_member"(%arg0) {member_name = "val"} : (!clover.typeref<test.MockOp>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %c10 = "clover.literal"() {value = 10 : si64} : () -> si64
        %cond0 = "clover.compare"(%val, %c0) {pred = 2 : i32} : (si64, si64) -> i1
        %msg0 = "clover.literal"() {value = "val must be > 0"} : () -> !clover.string
        "clover.assert_"(%cond0, %msg0) : (i1, !clover.string) -> ()
        %cond1 = "clover.compare"(%val, %c10) {pred = 4 : i32} : (si64, si64) -> i1
        %msg1 = "clover.literal"() {value = "val must be < 10"} : () -> !clover.string
        "clover.assert_"(%cond1, %msg1) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.MockOp',
        track_assertions=True,
        skip_assert_sites={('test.MockOp', 0)},
    )
    self.assertLen(gen.assertion_sites, 2)
    # Site 0 was skipped: site exists, but instances is empty
    self.assertEqual(gen.assertion_sites[0].index, 0)
    self.assertEmpty(gen.assertion_sites[0].instances)
    # Site 1 was not skipped: has 1 instance
    self.assertEqual(gen.assertion_sites[1].index, 1)
    self.assertLen(gen.assertion_sites[1].instances, 1)

  def test_negative_step_loop_and_for_else_z3(self):
    """Verifies negative-step runtime range and for...else in Z3 emission."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.NegRangeOp",
        members = [
          {name = "expected", type = si64},
          {name = "n", type = si64}
        ]
      } : () -> ()
      func.func @verify_test.NegRangeOp(%arg0: !clover.typeref<test.NegRangeOp>) attributes {clover_base_op = "test.NegRangeOp"} {
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        %n = "clover.get_instance_member"(%arg0) {member_name = "n"} : (!clover.typeref<test.NegRangeOp>) -> si64
        %expected = "clover.get_instance_member"(%arg0) {member_name = "expected"} : (!clover.typeref<test.NegRangeOp>) -> si64
        %c0 = "clover.literal"() {value = 0 : si64} : () -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %c100 = "clover.literal"() {value = 100 : si64} : () -> si64

        // 1. Loop 1: range(n, 0, -1), lowered as 0 to (n - 0) with step 1
        %span1 = "clover.binop"(%n, %c0) {kind = 1 : i32} : (si64, si64) -> si64
        %lb1 = "clover.cast"(%c0) : (si64) -> i64
        %ub1 = "clover.cast"(%span1) : (si64) -> i64
        %step1 = "clover.cast"(%c1) : (si64) -> i64
        %res1 = scf.for %iv1 = %lb1 to %ub1 step %step1 iter_args(%acc1 = %c0) -> (si64) : i64 {
          %iv1_si64 = "clover.cast"(%iv1) : (i64) -> si64
          %i1 = "clover.binop"(%n, %iv1_si64) {kind = 1 : i32} : (si64, si64) -> si64
          %next_acc1 = "clover.binop"(%acc1, %i1) {kind = 0 : i32} : (si64, si64) -> si64
          scf.yield %next_acc1 : si64
        } loc("neg_range.clover":10:5)

        // 2. Loop 2: multi-step range(n, 0, -2)
        %step2 = "clover.cast"(%c2) : (si64) -> i64
        %res2 = scf.for %iv2 = %lb1 to %ub1 step %step2 iter_args(%acc2 = %res1) -> (si64) : i64 {
          %iv2_si64 = "clover.cast"(%iv2) : (i64) -> si64
          %i2 = "clover.binop"(%n, %iv2_si64) {kind = 1 : i32} : (si64, si64) -> si64
          %next_acc2 = "clover.binop"(%acc2, %i2) {kind = 0 : i32} : (si64, si64) -> si64
          scf.yield %next_acc2 : si64
        } loc("neg_range.clover":20:5)

        // 3. for ... else executes unconditionally: acc = acc + 100
        %final_acc = "clover.binop"(%res2, %c100) {kind = 0 : i32} : (si64, si64) -> si64
        %eq = "clover.compare"(%final_acc, %expected) {pred = 0 : i32} : (si64, si64) -> i1
        "clover.assert_"(%eq, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(
        module,
        'test.NegRangeOp',
        default_bound=5,
    )
    n_expr = gen.inputs[0].expr.members.n
    expected_expr = gen.inputs[0].expr.members.expected
    self.assertEqual(
        gen.solver.check(z3.And(n_expr == 3, expected_expr == 110)), z3.sat
    )
    self.assertEqual(
        gen.solver.check(z3.And(n_expr == 3, expected_expr == 100)), z3.unsat
    )
    self.assertEqual(
        gen.solver.check(z3.And(n_expr == 0, expected_expr == 100)), z3.sat
    )
    self.assertEqual(
        gen.solver.check(z3.And(n_expr == 0, expected_expr == 110)), z3.unsat
    )
    self.assertEqual(
        gen.solver.check(z3.And(n_expr == -5, expected_expr == 100)), z3.sat
    )

  def test_static_collection_membership_z3(self):
    """Verifies static tuple/set literals membership unrolling in Z3."""
    ir_text = """
    module {
      "clover.declare_struct"() {
        sym_name = "test.MembershipOp",
        members = [{name = "x", type = si64}]
      } : () -> ()
      func.func @verify_test.MembershipOp(%arg0: !clover.typeref<test.MembershipOp>) attributes {clover_base_op = "test.MembershipOp"} {
        %x = "clover.get_instance_member"(%arg0) {member_name = "x"} : (!clover.typeref<test.MembershipOp>) -> si64
        %c1 = "clover.literal"() {value = 1 : si64} : () -> si64
        %c2 = "clover.literal"() {value = 2 : si64} : () -> si64
        %c3 = "clover.literal"() {value = 3 : si64} : () -> si64
        // x in (1, 2, 3)
        %eq1 = "clover.compare"(%x, %c1) {pred = 0 : i32} : (si64, si64) -> i1
        %eq2 = "clover.compare"(%x, %c2) {pred = 0 : i32} : (si64, si64) -> i1
        %eq3 = "clover.compare"(%x, %c3) {pred = 0 : i32} : (si64, si64) -> i1
        %or1 = "clover.binop"(%eq1, %eq2) {kind = 12 : i32} : (i1, i1) -> i1
        %in_tuple = "clover.binop"(%or1, %eq3) {kind = 12 : i32} : (i1, i1) -> i1
        // x not in {1}
        %not_in_set = "clover.unaryop"(%eq1) {kind = 0 : i32} : (i1) -> i1
        %msg = "clover.literal"() {value = "err"} : () -> !clover.string
        "clover.assert_"(%in_tuple, %msg) : (i1, !clover.string) -> ()
        "clover.assert_"(%not_in_set, %msg) : (i1, !clover.string) -> ()
        func.return
      }
    }
    """
    module = ir.Module.parse(ir_text, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, 'test.MembershipOp')
    x_expr = gen.inputs[0].expr.members.x
    # x == 1 is rejected because of not in {1}
    self.assertEqual(gen.solver.check(x_expr == 1), z3.unsat)
    # x == 2 is admitted (in (1, 2, 3) and not in {1})
    self.assertEqual(gen.solver.check(x_expr == 2), z3.sat)
    # x == 4 is rejected because not in (1, 2, 3)
    self.assertEqual(gen.solver.check(x_expr == 4), z3.unsat)

  def test_solver_disables_nlsat_from_construction(self):
    """`Z3InputGenerator` disables nlsat on `self.solver` at construction."""
    z3.set_param('smt.arith.nl.nra', True)
    self.addCleanup(z3.set_param, 'smt.arith.nl.nra', False)

    ir_text = """
    module {
      %0 = "clover.literal"() {value = 1 : i1} : () -> i1
    }
    """
    module = ir.Module.parse(ir_text, self.ctx)
    gen = z3_emitter_lib.Z3InputGenerator(module, None)

    # Even if a caller configures `rlimit` directly without calling
    # `set_rlimit`, nlsat stays disabled on `gen.solver` from construction.
    x, y, z, w = z3.Ints('nra_x nra_y nra_z nra_w')
    gen.solver.set('rlimit', 3_000_000)
    gen.solver.add(
        x > 1,
        y > 1,
        z > 1,
        w > 1,
        x * y * z == w * w * w + 7,
        x * x < y * z * 3,
        y * y == 2 * z * z + 1,
    )
    gen.solver.check()
    stats = gen.solver.statistics()
    nra_calls = sum(
        stats.get_key_value(k)
        for k in stats.keys()
        if 'nra' in k and 'calls' in k
    )
    self.assertEqual(nra_calls, 0)


if __name__ == '__main__':
  absltest.main()
