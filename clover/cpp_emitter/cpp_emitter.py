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

"""Simple driver for the C++ emitter library."""

from collections.abc import Sequence
import subprocess

from absl import app
from absl import flags
from clover import clover_dialect
from clover import utils
from clover.cpp_emitter import cpp_emitter_lib
from clover.cpp_emitter import namespaces
from mlir import ir

_DEFAULT_NAMESPACE = flags.DEFINE_string(
    "default_namespace",
    None,
    "Default C++ namespace for unqualified symbols and the target namespace."
    " If omitted, auto-detected from the module's clover.cpp_namespace"
    " attribute or cpp_namespace attributes on clover.declare_struct /"
    " clover.declare_enum ops.",
)

_EMIT_ASSERT_NOTES = flags.DEFINE_bool(
    "emit_assert_notes",
    False,
    "Whether to attach a diagnostic note (FileLineColLoc + assert statement"
    " snippet) via InFlightDiagnostic::attachNote to each emitted emitOpError"
    " on clover.assert_ ops.",
)

_EMIT_MUTATION_HOOKS = flags.DEFINE_bool(
    "emit_mutation_hooks",
    False,
    "Whether to emit runtime mutation testing hooks (CLOVER_SKIP_ASSERT)"
    " on each assertion site in verifier functions.",
)

_EMIT_SOURCE_LOCATIONS = flags.DEFINE_bool(
    "emit_source_locations",
    False,
    "Whether to emit source snippet comments (e.g. '// assert x > 0, ...') in"
    " generated C++ code, from the statement snippets cloverc attaches to op"
    " locations (code from builtin modules carries none).",
)

_HEADERS = flags.DEFINE_multi_string(
    "headers",
    None,
    "Header(s) to #include in emitted C++ files. These are the target dialect's"
    " op headers, which declare the op classes, attributes, and enums that the"
    " generated verifiers name (e.g.,"
    " tensorflow/compiler/mlir/lite/ir/tfl_ops.h). Repeatable.",
    required=True,
)

_INPUT_FILE = flags.DEFINE_string(
    "input_file",
    None,
    "The input [Clover IR] file to convert.",
    required=True,
)

_OUTPUT_BANNER_NOTE = flags.DEFINE_string(
    "output_banner_note",
    None,
    "Optional note to include in the generated file header comment banner"
    " (may contain multiple lines).",
)

_OUTPUT_FILE = flags.DEFINE_string(
    "output_file",
    None,
    "The output C++ file to write. If not specified, prints to stdout.",
)

_OUTPUT_HEADER_FILE = flags.DEFINE_string(
    "output_header_file",
    None,
    "Optional output C++ header file to write verifier declarations to.",
)

_OUTPUT_HEADER_GUARD = flags.DEFINE_string(
    "output_header_guard",
    None,
    "Optional header guard macro for --output_header_file. If omitted, derived"
    " from --output_header_file.",
)

_TARGET_NAMESPACE = flags.DEFINE_string(
    "target_namespace",
    None,
    "Target C++ namespace enclosing emitted verifier functions. If omitted,"
    " defaults to the resolved default namespace.",
)

MLIR_TRANSLATE_PATH = "llvm-project/mlir/mlir-translate"


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")

  with open(_INPUT_FILE.value, "r", encoding="utf-8") as f:
    ir_code = f.read()

  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown():
    ir_module = ir.Module.parse(ir_code, ctx)

    # TODO: Should this be created inside the lib (i.e., not here)?
    cpp_module = ir.Module.create()
    with ir.InsertionPoint(cpp_module.body):
      cpp_emitter_lib.emit_cpp(
          ir_module,
          headers=_HEADERS.value,
          banner_note=_OUTPUT_BANNER_NOTE.value,
          default_namespace=_DEFAULT_NAMESPACE.value,
          target_namespace=_TARGET_NAMESPACE.value,
          emit_assert_notes=_EMIT_ASSERT_NOTES.value,
          emit_source_locations=_EMIT_SOURCE_LOCATIONS.value,
          emit_mutation_hooks=_EMIT_MUTATION_HOOKS.value,
      )

    emitc_ir = str(cpp_module.operation.get_asm(enable_debug_info=True))
    mlir_translate_path = utils.get_resource_filename(MLIR_TRANSLATE_PATH)
    try:
      result = subprocess.run(
          [
              mlir_translate_path,
              "--mlir-to-cpp",
              "--allow-unregistered-dialect",
          ],
          input=emitc_ir,
          text=True,
          capture_output=True,
          check=True,
      )
    except subprocess.CalledProcessError as e:
      print(f"Error running mlir-translate: {e}")
      print(f"stdout: {e.stdout}")
      print(f"stderr: {e.stderr}")
      raise

    cpp_code = result.stdout
    if _OUTPUT_FILE.value:
      with open(_OUTPUT_FILE.value, "w", encoding="utf-8") as f:
        f.write(str(cpp_code))
    else:
      print(f"C++ code:\n{cpp_code}")

    if _OUTPUT_HEADER_FILE.value:
      header_guard = (
          _OUTPUT_HEADER_GUARD.value
          or namespaces.derive_header_guard(_OUTPUT_HEADER_FILE.value)
      )
      header_code = namespaces.emit_cpp_header(
          ir_module,
          headers=_HEADERS.value,
          header_guard=header_guard,
          banner_note=_OUTPUT_BANNER_NOTE.value,
          default_namespace=_DEFAULT_NAMESPACE.value,
          target_namespace=_TARGET_NAMESPACE.value,
          emit_mutation_hooks=_EMIT_MUTATION_HOOKS.value,
      )
      with open(_OUTPUT_HEADER_FILE.value, "w", encoding="utf-8") as f:
        f.write(header_code)


if __name__ == "__main__":
  app.run(main)
