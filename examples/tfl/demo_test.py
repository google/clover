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

"""End-to-end tests for the `examples/tfl:fuzz` and `examples/tfl:gen_cpp` demos."""

import pathlib
import re
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
from clover import clover_dialect
from clover import types as clover_types
from clover import utils
from examples.tfl import fuzz
from examples.tfl import gen_cpp
from clover.testing import mlir_bridge
from clover.z3_emitter import domain
from clover.z3_emitter import types as z3_types
from clover.z3_emitter import utils as z3_utils
from clover.z3_emitter import z3_emitter_lib
from mlir import ir
import z3

_IR_PATH = "examples/tfl/tfl_verifiers.clover.mlir"


def _mlir_elem_to_clover(elem_str: str) -> str:
  if elem_str.startswith("!quant.uniform<"):
    header = elem_str.removeprefix("!quant.uniform<").split(",", 1)[0]
    if ":" in header:
      storage, expressed = header.split(":", 1)
      storage = storage.split("<", 1)[0].strip()
      return f"quantized<{storage}, {expressed.strip()}>"
    return "quantized"
  return elem_str


def _parse_generic_mlir_blocks(
    rendered: str,
) -> list[tuple[str, ir.Module, ir.Context]]:
  """Splits `fuzz` output into `(comment_header, generic_parsed_module, ctx)`."""
  chunks = [c.strip() for c in rendered.strip().split("\n\n") if c.strip()]
  parsed: list[tuple[str, ir.Module, ir.Context]] = []
  for chunk in chunks:
    header, _, body = chunk.partition("\n")
    ctx = ir.Context()
    ctx.load_all_available_dialects()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
      mod = ir.Module.parse(body, ctx)
    parsed.append((header, mod, ctx))
  return parsed


def _build_z3_checker(
    verifier_mod: ir.Module, clover_op: str
) -> tuple[z3_emitter_lib.Z3InputGenerator, mlir_bridge.StructMeta]:
  """Builds a reusable `Z3InputGenerator` + `StructMeta` for `clover_op`."""
  meta = mlir_bridge.extract_struct_meta(verifier_mod, clover_op)
  config = fuzz.load_config()
  bounds = mlir_bridge.derive_sampler_bounds(
      verifier_mod,
      clover_op,
      config=config.bridge_config,
      max_rank=config.max_rank_for(clover_op),
  )
  gen = z3_emitter_lib.Z3InputGenerator(
      verifier_mod, clover_op, bounds=bounds, default_bound=6
  )
  z3_utils.set_rlimit(gen.solver, 20_000_000)
  return gen, meta


def _check_parsed_mlir_with_z3(
    gen: z3_emitter_lib.Z3InputGenerator,
    meta: mlir_bridge.StructMeta,
    sample_mod: ir.Module,
) -> z3.CheckSatResult:
  """Evaluates a generic-parsed MLIR sample module against `gen`."""
  func_op = next(
      op.operation
      for op in sample_mod.body.operations
      if op.operation.name == "func.func"
  )
  block = func_op.regions[0].blocks[0]
  tfl_op = next(
      op.operation
      for op in block.operations
      if op.operation.name == meta.mlir_op_name
  )

  op_expr = gen.inputs[0].expr
  tensor_type = gen.name_to_clover_type["tensor"]
  assert isinstance(tensor_type, clover_types.StructType)
  tensor_sort = gen.clover_to_z3_sort[tensor_type]
  shape_opt_sort = domain.get_or_create_sort_for_type(
      gen, tensor_type.members["shape"]
  )

  gen.solver.push()
  try:

    def pin_tensor(z3_val: Any, mlir_type: ir.Type) -> None:
      z3_val = z3_utils.unwrap_value_expr(z3_val)
      unwrapped = (
          tensor_sort.unwrap_fn(z3_val)
          if z3_val.sort() == gen.opaque_runtime_sort
          else z3_val
      )
      shaped = ir.ShapedType(mlir_type)
      elem_name = _mlir_elem_to_clover(str(shaped.element_type))
      elem_z3 = z3_types.type_meta_str_to_z3(
          z3_types.TypeMetaSort,
          elem_name,
          gen.name_to_clover_type,
          gen.clover_to_z3_sort,
      )
      gen.solver.add(unwrapped.members.element_type == elem_z3)
      shape_opt = unwrapped.members.shape
      if isinstance(mlir_type, ir.RankedTensorType):
        dims = [
            utils.DYNAMIC_DIM
            if mlir_type.is_dynamic_dim(i)
            else mlir_type.get_dim_size(i)
            for i in range(mlir_type.rank)
        ]
        gen.solver.add(
            shape_opt_sort.is_some(shape_opt),
            z3_utils.seq_eq(shape_opt_sort.val(shape_opt), dims),
        )
      else:
        gen.solver.add(shape_opt_sort.is_none(shape_opt))

    const_by_member: dict[
        str, list[tuple[str, z3_types.ConstantOperandKind]]
    ] = {}
    for var_name, src in gen.constant_operand_sources.items():
      if src.member_name is not None:
        const_by_member.setdefault(src.member_name, []).append(
            (var_name, src.kind)
        )
    in_by_name = {str(inp.expr): inp for inp in gen.inputs}

    for idx, m in enumerate(meta.operands):
      val = tfl_op.operands[idx]
      pin_tensor(getattr(op_expr.members, m.name), val.type)
      raw_owner = getattr(val.owner, "operation", val.owner)
      def_op = raw_owner if isinstance(raw_owner, ir.Operation) else None
      const_vals: list[int] | None = None
      if def_op is not None and def_op.name == "arith.constant":
        dense = ir.DenseIntElementsAttr(def_op.attributes["value"])
        if dense.is_splat:
          splat_val = int(ir.IntegerAttr(dense.get_splat_value()).value)
          const_vals = [splat_val] * len(dense)
        else:
          const_vals = [int(dense[i]) for i in range(len(dense))]
      for var_name, kind in const_by_member.get(m.name, ()):
        c_inp = in_by_name[var_name]
        c_opt_sort = domain.get_or_create_sort_for_type(gen, c_inp.clover_type)
        if const_vals is None:
          gen.solver.add(c_opt_sort.is_none(c_inp.expr))
        elif kind == z3_types.ConstantOperandKind.INT:
          gen.solver.add(
              c_opt_sort.is_some(c_inp.expr),
              c_opt_sort.val(c_inp.expr) == z3.IntVal(const_vals[0]),
          )
        else:
          gen.solver.add(
              c_opt_sort.is_some(c_inp.expr),
              z3_utils.seq_eq(c_opt_sort.val(c_inp.expr), const_vals),
          )

    for idx, m in enumerate(meta.results):
      pin_tensor(getattr(op_expr.members, m.name), tfl_op.results[idx].type)

    for attr_name in meta.attributes:
      if attr_name not in tfl_op.attributes:
        continue
      raw_attr = tfl_op.attributes[attr_name]
      attr_expr = getattr(op_expr.members, attr_name)
      if isinstance(raw_attr, ir.BoolAttr):
        gen.solver.add(attr_expr == z3.BoolVal(bool(raw_attr.value)))
      elif isinstance(raw_attr, ir.IntegerAttr):
        if str(raw_attr.type) == "i1":
          gen.solver.add(attr_expr == z3.BoolVal(bool(raw_attr.value)))
        else:
          gen.solver.add(attr_expr == z3.IntVal(int(raw_attr.value)))
      elif isinstance(raw_attr, ir.StringAttr):
        gen.solver.add(attr_expr == z3.StringVal(raw_attr.value))

    return gen.solver.check()
  finally:
    gen.solver.pop()


class TflDemoTest(parameterized.TestCase):

  clover_ir_text: str
  verifier_mod: ir.Module
  ir_ctx: ir.Context

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    ir_file = pathlib.Path(utils.get_resource_filename(_IR_PATH))
    cls.clover_ir_text = ir_file.read_text(encoding="utf-8")
    cls.ir_ctx = ir.Context()
    clover_dialect.register_dialect(cls.ir_ctx)
    cls.ir_ctx.load_all_available_dialects()
    cls.ir_ctx.allow_unregistered_dialects = True
    with cls.ir_ctx, ir.Location.unknown():
      cls.verifier_mod = ir.Module.parse(cls.clover_ir_text, cls.ir_ctx)

  # Keep this smoke test fast: one op, a few samples. Exhaustive per-op
  # coverage lives in the `tfl_*_test` Z3 suites and the differential tests.
  @parameterized.parameters(
      ("tfl.pad", "tfl.PadOp"),
  )
  def test_fuzz_demo(self, mlir_op: str, clover_op: str):
    rendered = fuzz.run_cli([
        "fuzz",
        f"--op={mlir_op}",
        "--num_valid=2",
        "--num_invalid=2",
        "--seed=42",
    ])
    blocks = _parse_generic_mlir_blocks(rendered)
    self.assertLen(blocks, 4)

    with self.ir_ctx, ir.Location.unknown():
      gen, meta = _build_z3_checker(self.verifier_mod, clover_op)

    for idx, (header, sample_mod, sample_ctx) in enumerate(blocks):
      with sample_ctx:
        # Generic MLIR printer/parser round-trip without TFL dialect registered.
        roundtrip_text = str(sample_mod)
        reparsed = ir.Module.parse(roundtrip_text, sample_ctx)
        self.assertIn(f'"{mlir_op}"', str(reparsed))
        with self.ir_ctx, ir.Location.unknown():
          sat = _check_parsed_mlir_with_z3(gen, meta, reparsed)
        if idx < 2:
          self.assertStartsWith(header, "// Valid sample ")
          self.assertEqual(sat, z3.sat, msg=f"{header}\n{roundtrip_text}")
        else:
          self.assertRegex(
              header,
              r"^// Invalid sample \d+/\d+ \("
              + re.escape(mlir_op)
              + r"\) -- violates constraint #\d+: .+",
          )
          self.assertEqual(sat, z3.unsat, msg=f"{header}\n{roundtrip_text}")

  @parameterized.parameters(
      ("tfl.pad", "PadOp"),
      ("tfl.reshape", "ReshapeOp"),
  )
  def test_gen_cpp_demo(self, mlir_op: str, cpp_cls: str):
    cpp_out = gen_cpp.run_cli(["gen_cpp", f"--op={mlir_op}"])
    fn_name = f"verify_tfl_{cpp_cls}"
    self.assertIn(
        '#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"', cpp_out
    )
    self.assertIn(f"LogicalResult {fn_name}({cpp_cls} op);", cpp_out)
    self.assertRegex(
        cpp_out,
        rf"LogicalResult {re.escape(fn_name)}\({re.escape(cpp_cls)} \w+\) \{{",
    )
    self.assertEqual(cpp_out.count("{"), cpp_out.count("}"))

  def test_gen_cpp_paths_only_prints_output_relative_paths(self):
    paths_out = gen_cpp.run_cli(["gen_cpp", "--paths_only"])
    hdr_line, cc_line = paths_out.splitlines()
    # Paths are relative to the build output directory, not absolute execroot
    # paths.
    self.assertRegex(hdr_line, r"^// Header: (\w+/)*tfl_verifiers\.h$")
    self.assertRegex(cc_line, r"^// Source: (\w+/)*tfl_verifiers\.cc$")
    self.assertNotIn("execroot", paths_out)


if __name__ == "__main__":
  absltest.main()
