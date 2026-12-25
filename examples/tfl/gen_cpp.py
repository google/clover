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

"""Prints generated C++ verifier declarations and definitions for LiteRT ops."""

from collections.abc import Sequence
import pathlib
import sys

from absl import app
from absl import flags
from clover import utils
from examples.tfl import fuzz
from clover.sampler import fuzz_cli

_DEFAULT_CC_FILE = "examples/tfl/tfl_verifiers.cc"
_DEFAULT_CLOVER_IR = (
    "examples/tfl/tfl_verifiers.clover.mlir"
)
_DEFAULT_HDR_FILE = "examples/tfl/tfl_verifiers.h"


def define_flags(fv: flags.FlagValues = flags.FLAGS):
  """Registers CLI flags on `fv`."""
  cc_file = flags.DEFINE_string(
      "cc_file",
      _DEFAULT_CC_FILE,
      "Runfiles path to the generated C++ verifier source file.",
      flag_values=fv,
  )
  clover_ir = flags.DEFINE_string(
      "clover_ir",
      _DEFAULT_CLOVER_IR,
      "Runfiles path to the compiled TFL Clover MLIR module.",
      flag_values=fv,
  )
  hdr_file = flags.DEFINE_string(
      "hdr_file",
      _DEFAULT_HDR_FILE,
      "Runfiles path to the generated C++ verifier header file.",
      flag_values=fv,
  )
  list_ops = flags.DEFINE_bool(
      "list_ops",
      False,
      "If true, list all verified TFL ops in --clover_ir and exit.",
      flag_values=fv,
  )
  op = flags.DEFINE_string(
      "op",
      "",
      "Optional TFL op (e.g. 'tfl.reshape' or 'tfl.ReshapeOp'). If empty,"
      " prints the generated .h and .cc file paths.",
      flag_values=fv,
  )
  paths_only = flags.DEFINE_bool(
      "paths_only",
      False,
      "If true, print only the generated .h and .cc file paths.",
      flag_values=fv,
  )
  return cc_file, clover_ir, hdr_file, list_ops, op, paths_only


def extract_op_cpp_verifier(hdr_text: str, cc_text: str, clover_op: str) -> str:
  """Extracts the header declaration and C++ verifier body for `clover_op`."""
  fn_name = f"verify_{clover_op.replace('.', '_')}"
  decl_prefix = f"LogicalResult {fn_name}("

  includes = [
      line for line in cc_text.splitlines() if line.startswith("#include ")
  ]
  decl_lines = [
      line
      for line in hdr_text.splitlines()
      if line.strip().startswith(decl_prefix)
  ]
  if not decl_lines:
    raise ValueError(f"Declaration for {fn_name} not found in generated header")

  body_lines: list[str] = []
  in_fn = False
  brace_depth = 0
  for line in cc_text.splitlines():
    if not in_fn and line.startswith(decl_prefix):
      in_fn = True
    if in_fn:
      body_lines.append(line)
      brace_depth += line.count("{") - line.count("}")
      if brace_depth == 0 and "}" in line:
        break
  if not body_lines:
    raise ValueError(f"Definition for {fn_name} not found in generated C++")

  return "\n".join([
      *includes,
      "",
      "namespace mlir::TFL {",
      "",
      f"// Header declaration ({clover_op}):",
      *decl_lines,
      "",
      *body_lines,
      "",
      "}  // namespace mlir::TFL",
  ])


def render_cpp_output(
    *,
    hdr_path: str,
    cc_path: str,
    clover_ir_text: str,
    op_arg: str = "",
    paths_only: bool = False,
    hdr_display: str | None = None,
    cc_display: str | None = None,
) -> str:
  """Renders either generated file paths or one op's extracted C++ verifier.

  Args:
    hdr_path: Filesystem path of the generated header, used for reading.
    cc_path: Filesystem path of the generated source, used for reading.
    clover_ir_text: Compiled Clover MLIR module text, used to resolve `op_arg`.
    op_arg: Optional op to extract; if empty, only the path banner is printed.
    paths_only: If true, only the path banner is printed.
    hdr_display: Header path to print; defaults to `hdr_path`.
    cc_display: Source path to print; defaults to `cc_path`.

  Returns:
    The path banner, optionally followed by the extracted C++ verifier.
  """
  path_banner = (
      f"// Header: {hdr_display or hdr_path}\n"
      f"// Source: {cc_display or cc_path}"
  )
  if paths_only or not op_arg:
    return path_banner
  clover_op = fuzz.resolve_tfl_op(clover_ir_text, op_arg)
  hdr_text = pathlib.Path(hdr_path).read_text(encoding="utf-8")
  cc_text = pathlib.Path(cc_path).read_text(encoding="utf-8")
  snippet = extract_op_cpp_verifier(hdr_text, cc_text, clover_op)
  return f"{path_banner}\n\n{snippet}"


def _execute(
    hdr_file: str, cc_file: str, clover_ir: str, op_arg: str, paths_only: bool
) -> str:
  """Resolves generated C++ runfiles and renders the requested op snippet."""
  # Print paths relative to the build output directory, not absolute,
  # machine-specific execroot paths.
  hdr_path = utils.get_resource_filename(hdr_file)
  cc_path = utils.get_resource_filename(cc_file)
  ir_path = pathlib.Path(utils.get_resource_filename(clover_ir))
  return render_cpp_output(
      hdr_path=hdr_path,
      cc_path=cc_path,
      clover_ir_text=ir_path.read_text(encoding="utf-8"),
      op_arg=op_arg,
      paths_only=paths_only,
      hdr_display=hdr_file,
      cc_display=cc_file,
  )


def run_cli(argv: Sequence[str]) -> str:
  """Parses `argv` on an isolated `FlagValues` and returns rendered C++."""
  fv = flags.FlagValues()
  cc_file, clover_ir, hdr_file, list_ops, op, paths_only = define_flags(fv)
  rest = fv(list(argv))
  if len(rest) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {rest[1:]}")
  if list_ops.value:
    ir_path = pathlib.Path(utils.get_resource_filename(clover_ir.value))
    return fuzz_cli.list_ops_output(ir_path.read_text(encoding="utf-8"))
  return _execute(
      hdr_file.value, cc_file.value, clover_ir.value, op.value, paths_only.value
  )


def _run_main() -> None:
  """Defines global CLI flags and executes `absl.app.run`."""
  holders = define_flags()
  cc_file, clover_ir, hdr_file, list_ops, op, paths_only = holders
  utils.register_main_key_flags([h.name for h in holders], flags.FLAGS)

  def _main(argv: Sequence[str]) -> None:
    if len(argv) > 1:
      raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
    if list_ops.value:
      ir_path = pathlib.Path(utils.get_resource_filename(clover_ir.value))
      print(fuzz_cli.list_ops_output(ir_path.read_text(encoding="utf-8")))
      return
    print(
        _execute(
            hdr_file.value,
            cc_file.value,
            clover_ir.value,
            op.value,
            paths_only.value,
        )
    )

  try:
    app.run(_main)
  except (OSError, ValueError) as e:
    sys.stderr.write(f"error: {e}\n")
    sys.exit(1)


if __name__ == "__main__":
  _run_main()
