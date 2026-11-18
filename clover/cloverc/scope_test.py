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

"""Tests for the Scope module of the CloverC compiler."""

from absl.testing import absltest
from clover import types as cloverc_types
from clover.cloverc import scope as scope_mod


class ScopeTest(absltest.TestCase):
  """Unit tests for scope.py."""

  def setUp(self):
    super().setUp()
    self.root_scope = scope_mod.Scope(parent=None)

  def test_lazy_resolve_integer_types(self):
    """Verifies lazy resolution of sized integer types."""
    # i8
    self.assertTrue(self.root_scope.has_type("i8"))
    t = self.root_scope.get_type("i8")
    self.assertIsInstance(t, cloverc_types.IntegerType)
    self.assertEqual(t.width, 8)
    self.assertIsNone(t.signed)

    # ui16
    self.assertTrue(self.root_scope.has_type("ui16"))
    t = self.root_scope.get_type("ui16")
    self.assertIsInstance(t, cloverc_types.IntegerType)
    self.assertEqual(t.width, 16)
    self.assertFalse(t.signed)

    # si32
    self.assertTrue(self.root_scope.has_type("si32"))
    t = self.root_scope.get_type("si32")
    self.assertIsInstance(t, cloverc_types.IntegerType)
    self.assertEqual(t.width, 32)
    self.assertTrue(t.signed)

    # Verify they are added to dynamic_types
    self.assertEqual(self.root_scope.dynamic_types, {"i8", "ui16", "si32"})

  def test_lazy_resolve_float_types(self):
    """Verifies lazy resolution of float types."""
    # f32
    self.assertTrue(self.root_scope.has_type("f32"))
    t = self.root_scope.get_type("f32")
    self.assertIsInstance(t, cloverc_types.FloatType)
    self.assertEqual(t.fmt, cloverc_types.FloatFormat.F32)

    # bf16
    self.assertTrue(self.root_scope.has_type("bf16"))
    t = self.root_scope.get_type("bf16")
    self.assertIsInstance(t, cloverc_types.FloatType)
    self.assertEqual(t.fmt, cloverc_types.FloatFormat.BF16)

    # f8E4M3FNUZ
    self.assertTrue(self.root_scope.has_type("f8E4M3FNUZ"))
    t = self.root_scope.get_type("f8E4M3FNUZ")
    self.assertIsInstance(t, cloverc_types.FloatType)
    self.assertEqual(t.fmt, cloverc_types.FloatFormat.F8_E4M3FNUZ)

    # Verify they are added to dynamic_types
    self.assertEqual(
        self.root_scope.dynamic_types, {"f32", "bf16", "f8E4M3FNUZ"}
    )

  def test_lazy_resolve_complex_types(self):
    """Verifies lazy resolution of complex types (e.g. ComplexF32)."""
    self.assertTrue(self.root_scope.has_type("ComplexF32"))
    t = self.root_scope.get_type("ComplexF32")
    self.assertIsInstance(t, cloverc_types.ComplexType)
    self.assertEqual(
        t.element_type, cloverc_types.FloatType(cloverc_types.FloatFormat.F32)
    )
    self.assertIn("ComplexF32", self.root_scope.dynamic_types)

  def test_lazy_resolve_from_nested_scope(self):
    """Verifies that nested scopes trigger lazy resolution on the root scope."""
    child_scope = self.root_scope.push_scope()
    self.assertTrue(child_scope.has_type("i8"))
    t = child_scope.get_type("i8")
    self.assertIsInstance(t, cloverc_types.IntegerType)
    self.assertEqual(t.width, 8)

    # The type should be registered on root scope, not child scope
    self.assertIn("i8", self.root_scope.types)
    self.assertNotIn("i8", child_scope.symbol_table)
    self.assertIn("i8", self.root_scope.dynamic_types)

  def test_lazy_resolve_non_matching_fails(self):
    """Verifies that non-matching primitive names are not resolved."""
    self.assertFalse(self.root_scope.has_type("not_a_type"))
    with self.assertRaises(ValueError):
      self.root_scope.get_type("not_a_type")

    with self.assertRaises(ValueError):
      self.root_scope.get_symbol("not_a_type")

  def test_has_type_none(self):
    """Verifies has_type returns False when name is None."""
    self.assertFalse(self.root_scope.has_type(None))

  def test_clear_scope(self):
    """Verifies clear method resets all tracking sets."""
    self.root_scope.add_type("custom", cloverc_types.BoolType())
    self.root_scope.has_type("i8")  # triggers lazy resolve
    self.assertEqual(self.root_scope.dynamic_types, {"i8"})

    self.root_scope.clear()
    self.assertFalse(self.root_scope.has_type("custom"))
    self.assertEmpty(self.root_scope.dynamic_types)

  def test_get_module_scope(self):
    """Verifies get_module_scope returns the module-level ancestor scope."""
    # Root scope returns itself
    self.assertIs(self.root_scope.get_module_scope(), self.root_scope)

    # Module scope (child of root) returns itself
    module_scope = self.root_scope.push_scope()
    self.assertIs(module_scope.get_module_scope(), module_scope)

    # Function scope returns the module scope
    func_scope = module_scope.push_scope()
    self.assertIs(func_scope.get_module_scope(), module_scope)

    # Deeply nested scope returns the module scope
    block_scope = func_scope.push_scope()
    self.assertIs(block_scope.get_module_scope(), module_scope)

    # Custom isolated scope hierarchy
    custom_root = scope_mod.Scope(parent=None)
    custom_mod = custom_root.push_scope()
    custom_nested = custom_mod.push_scope().push_scope()
    self.assertIs(custom_nested.get_module_scope(), custom_mod)
    self.assertIs(custom_root.get_module_scope(), custom_root)

  def test_get_local_symbol(self):
    """Verifies get_local_symbol stops at module and outer function scopes."""
    module_scope = self.root_scope.push_scope()
    outer_func = module_scope.push_scope(is_function_scope=True)
    inner_func = outer_func.push_scope(is_function_scope=True)
    loop_scope = inner_func.push_scope()

    mod_node = scope_mod.ResolvedNode(
        value=None, type=cloverc_types.IntegerType()
    )
    outer_node = scope_mod.ResolvedNode(
        value=None, type=cloverc_types.IntegerType()
    )
    inner_node = scope_mod.ResolvedNode(
        value=None, type=cloverc_types.IntegerType()
    )
    poisoned_node = scope_mod.ResolvedNode(
        value=None,
        type=cloverc_types.NoneType(),
        poison_error="poisoned",
    )
    module_scope.add_symbol("mod_var", mod_node)
    outer_func.add_symbol("outer_var", outer_node)
    inner_func.add_symbol("inner_var", inner_node)
    inner_func.add_symbol("poisoned_var", poisoned_node)

    self.assertIs(loop_scope.get_local_symbol("inner_var"), inner_node)
    self.assertIsNone(loop_scope.get_local_symbol("outer_var"))
    self.assertIsNone(loop_scope.get_local_symbol("mod_var"))
    self.assertIsNone(loop_scope.get_local_symbol("poisoned_var"))

  def test_poison_error_raises_on_get_symbol(self):
    """Verifies get_symbol raises ValueError when reading a poisoned symbol."""
    scope = self.root_scope.push_scope()
    scope.add_symbol(
        "x",
        scope_mod.ResolvedNode(
            value=None,
            type=cloverc_types.NoneType(),
            poison_error="`x` is unavailable after the loop.",
        ),
    )
    with self.assertRaisesRegex(
        ValueError, "`x` is unavailable after the loop."
    ):
      scope.get_symbol("x")

  def test_lookup_class_constant_found_in_class_and_nested_scopes(self):
    """Verifies lookup_class_constant finds constants from class and child scopes."""
    class_scope = self.root_scope.push_scope()
    class_scope.class_struct_mnemonic = "test.my_op"
    const_node = scope_mod.ResolvedNode(
        value=None, type=cloverc_types.IntegerType(), constant_value=42
    )
    class_scope.class_constants["MY_CONST"] = const_node

    struct_type = cloverc_types.StructType("test.my_op")
    self.assertIs(
        class_scope.lookup_class_constant(struct_type, "MY_CONST"), const_node
    )

    # Lookup from nested function and block child scopes.
    child_scope = class_scope.push_scope(is_function_scope=True)
    grandchild_scope = child_scope.push_scope()
    self.assertIs(
        child_scope.lookup_class_constant(struct_type, "MY_CONST"), const_node
    )
    self.assertIs(
        grandchild_scope.lookup_class_constant(struct_type, "MY_CONST"),
        const_node,
    )

  def test_lookup_class_constant_not_found_on_mismatch_or_non_struct(self):
    """Verifies lookup_class_constant returns None for non-matching structs/types."""
    class_scope = self.root_scope.push_scope()
    class_scope.class_struct_mnemonic = "test.my_op"
    const_node = scope_mod.ResolvedNode(
        value=None, type=cloverc_types.IntegerType(), constant_value=42
    )
    class_scope.class_constants["MY_CONST"] = const_node

    struct_type = cloverc_types.StructType("test.my_op")
    # Different constant name.
    self.assertIsNone(
        class_scope.lookup_class_constant(struct_type, "OTHER_CONST")
    )
    # Different struct mnemonic.
    other_struct = cloverc_types.StructType("test.other_op")
    self.assertIsNone(
        class_scope.lookup_class_constant(other_struct, "MY_CONST")
    )
    # Non-struct type.
    self.assertIsNone(
        class_scope.lookup_class_constant(
            cloverc_types.IntegerType(), "MY_CONST"
        )
    )

  def test_lookup_class_constant_clear_resets_state(self):
    """Verifies Scope.clear resets class_constants and class_struct_mnemonic."""
    class_scope = self.root_scope.push_scope()
    class_scope.class_struct_mnemonic = "test.my_op"
    class_scope.class_constants["MY_CONST"] = scope_mod.ResolvedNode(
        value=None, type=cloverc_types.IntegerType(), constant_value=42
    )
    struct_type = cloverc_types.StructType("test.my_op")
    class_scope.clear()
    self.assertIsNone(
        class_scope.lookup_class_constant(struct_type, "MY_CONST")
    )
    self.assertIsNone(class_scope.class_struct_mnemonic)
    self.assertEmpty(class_scope.class_constants)

  def test_imported_modules_cleared(self):
    """Verifies Scope.clear clears imported_modules."""
    scope = scope_mod.Scope(parent=None)
    mod_path = cloverc_types.ModulePath(["a", "b"])
    scope.imported_modules.add(mod_path)
    self.assertIn(mod_path, scope.imported_modules)
    scope.clear()
    self.assertEmpty(scope.imported_modules)

  def test_resolved_node_default_not_constant(self):
    """Verifies ResolvedNode defaults to non-constant."""
    node = scope_mod.ResolvedNode(value=None, type=cloverc_types.NoneType())
    self.assertFalse(node.is_constant)
    self.assertIs(node.constant_value, scope_mod.NOT_CONSTANT)

  def test_resolved_node_with_constant_value(self):
    """Verifies ResolvedNode with a constant value."""
    node = scope_mod.ResolvedNode(
        value=None, type=cloverc_types.NoneType(), constant_value=42
    )
    self.assertTrue(node.is_constant)
    self.assertEqual(node.constant_value, 42)

  def test_resolved_node_with_none_constant_value(self):
    """Verifies ResolvedNode with constant_value=None is considered constant."""
    node = scope_mod.ResolvedNode(
        value=None, type=cloverc_types.NoneType(), constant_value=None
    )
    self.assertTrue(node.is_constant)
    self.assertIsNone(node.constant_value)


if __name__ == "__main__":
  absltest.main()
