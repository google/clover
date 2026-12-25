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

"""Driver to convert Clover DSL to its corresponding MLIR dialect."""

import ast
from collections.abc import Sequence
import os
import sys

from absl import app
from absl import flags
from clover import symbols
from clover import utils
from clover.cloverc import ast_utils
from clover.cloverc import cloverc_lib

# Intended for hermetic Bazel build actions and `bazel run` invocations so
# ambient environment variables cannot affect module resolution.
_CLOVER_IGNORE_ENVIRONMENT = flags.DEFINE_bool(
    'clover_ignore_environment',
    False,
    'If true, ignore the CLOVERPATH environment variable when searching for'
    ' imported .clover modules (intended for hermetic Bazel builds and `bazel'
    ' run` invocations).',
)

_CLOVER_MODULE = flags.DEFINE_multi_string(
    'clover_module',
    [],
    'Mapping of module_name=file_path for imported .clover modules.',
)

# Intended for hermetic Bazel build actions (e.g. `_clover_verifier_gen`) and
# strict `bazel run` invocations so undeclared local files are never resolved
# implicitly.
_CLOVER_NO_IMPLICIT_SEARCH = flags.DEFINE_bool(
    'clover_no_implicit_search',
    False,
    'If true, disable implicit directory search (root file directory,'
    ' --clover_path, and CLOVERPATH) and resolve non-built-in imports strictly'
    ' via --clover_module (intended for hermetic Bazel builds and `bazel run`'
    ' invocations).',
)

_CLOVER_PATH = flags.DEFINE_multi_string(
    'clover_path',
    [],
    'Directory to search for imported .clover modules (repeatable, searched in'
    ' flag order after the root file directory and before CLOVERPATH).',
)

_DIALECT_PREFIX = flags.DEFINE_string(
    'dialect_prefix',
    None,
    'Optional override for the MLIR dialect name (TableGen `Dialect.name`,'
    ' e.g., "tfl"). This is the prefix of Clover symbol names: the TableGen op'
    ' `TFL_OneHotOp` becomes `tfl.OneHotOp`. It also picks the `Dialect` record'
    ' whose `cppNamespace` (e.g., `::mlir::TFL`) is used for C++ names. The'
    ' prefix itself never appears in C++ names. If omitted, it is detected from'
    ' the JSON schema.',
)

_INPUT_FILE = flags.DEFINE_string(
    'input',
    None,
    'Input file to process.',
)

_JSON_SCHEMA = flags.DEFINE_string(
    'json_schema',
    None,
    'The JSON schema file containing the MLIR dialect being targeted.',
)

_OUTPUT_FILE = flags.DEFINE_string(
    'output_file',
    None,
    'The output file to write. If not specified, prints to stdout.',
)

_SPLIT_INPUT_FILE = flags.DEFINE_bool(
    'split_input_file',
    False,
    'Whether to split the input file into multiple units for Lit testing.',
)

_WRAP_SSA_VALUES = flags.DEFINE_bool(
    'wrap_ssa_values',
    False,
    'Temporary migration flag: if true, wrap all SSA operand and result types'
    ' (including tensor/shaped and runtime_type) in ValueType and import the'
    ' migrated built-in modules.',
)


def parse_clover_module_flags(
    entries: Sequence[str],
) -> dict[str, list[str]]:
  """Parses a sequence of `module_name=file_path` flag strings into a module map."""
  module_map: dict[str, list[str]] = {}
  for entry in entries:
    if '=' not in entry:
      raise ValueError(
          f'Invalid --clover_module argument "{entry}": expected format'
          ' module_name=file_path'
      )
    name, path = entry.split('=', 1)
    if not name or not path:
      raise ValueError(
          f'Invalid --clover_module argument "{entry}": name and path must not'
          ' be empty'
      )
    parts = name.split('.')
    # Validate here for early CLI flag errors and in
    # context._normalize_module_map for library callers.
    symbols.validate_module_namespace(parts, context=f'module "{name}"')
    module_map.setdefault(name, []).append(path)
  return module_map


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  if _INPUT_FILE.value is None or _JSON_SCHEMA.value is None:
    raise app.UsageError('Flags --input and --json_schema are required.')

  module_map = {
      name: [utils.resolve_cli_path(p) for p in paths]
      for name, paths in parse_clover_module_flags(_CLOVER_MODULE.value).items()
  }

  working_dir = os.environ.get('BUILD_WORKING_DIRECTORY')
  search_paths = []
  for p in _CLOVER_PATH.value:
    if p and not os.path.isabs(p) and working_dir:
      candidate = os.path.join(working_dir, p)
      if os.path.isdir(candidate):
        search_paths.append(candidate)
        continue
    search_paths.append(p)

  input_path = utils.resolve_cli_path(_INPUT_FILE.value)
  json_schema_path = utils.resolve_cli_path(_JSON_SCHEMA.value)

  if _SPLIT_INPUT_FILE.value:
    with open(input_path, 'r', encoding='utf-8') as f:
      inputs = f.read().split('# -----')
    for case in inputs:
      # Allow cases to fail & continue to support expected test failures.
      loaded_sources: dict[str, str] = {}
      try:
        module = ast.parse(case, filename=input_path)
        mlir_module = cloverc_lib.translate_verifier_module(
            module,
            input_path,
            json_schema_path,
            dialect_prefix=_DIALECT_PREFIX.value,
            ignore_environment=_CLOVER_IGNORE_ENVIRONMENT.value,
            module_map=module_map,
            no_implicit_search=_CLOVER_NO_IMPLICIT_SEARCH.value,
            search_paths=search_paths,
            source_text=case,
            source_files=loaded_sources,
            wrap_ssa_values=_WRAP_SSA_VALUES.value,
        )
        print(mlir_module)
      except (SyntaxError, ValueError) as e:
        print(
            ast_utils.format_compile_error(
                e,
                source_text=case,
                default_filename=input_path,
                source_files=loaded_sources,
            )
        )
      except Exception as e:  # pylint: disable=broad-except
        # This is one of those exceptional cases where we really do want to
        # catch everything and just report it, as mentioned in the style guide.
        print(e)
    return

  with open(input_path, 'r', encoding='utf-8') as f:
    source_text = f.read()
  loaded_sources: dict[str, str] = {}
  try:
    module = ast.parse(source_text, filename=input_path)
    mlir_module = cloverc_lib.translate_verifier_module(
        module,
        input_path,
        json_schema_path,
        dialect_prefix=_DIALECT_PREFIX.value,
        ignore_environment=_CLOVER_IGNORE_ENVIRONMENT.value,
        module_map=module_map,
        no_implicit_search=_CLOVER_NO_IMPLICIT_SEARCH.value,
        search_paths=search_paths,
        source_text=source_text,
        source_files=loaded_sources,
        wrap_ssa_values=_WRAP_SSA_VALUES.value,
    )
    if _OUTPUT_FILE.value:
      out_path = utils.resolve_cli_output_path(_OUTPUT_FILE.value)
      with open(out_path, 'wt', encoding='utf-8') as f:
        f.write(str(mlir_module))
    else:
      print(mlir_module)
  except (SyntaxError, ValueError) as e:
    raise ast_utils.CloverCompileError(
        ast_utils.format_compile_error(
            e,
            source_text=source_text,
            default_filename=input_path,
            source_files=loaded_sources,
        )
    ) from None


if __name__ == '__main__':
  try:
    app.run(main)
  except (OSError, SyntaxError, ValueError) as e:
    sys.stderr.write(f'{e}\n')
    sys.exit(1)
