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

"""Dialect-generic fuzz CLI: valid and invalid MLIR from compiled Clover IR.

Given a compiled `.clover.mlir` verifier module and an optional fuzz config
JSON, samples verifier-satisfying and constraint-labeled verifier-violating
MLIR modules for one op. Example wrappers (`examples/tfl:fuzz`,
`examples/mlir_tensor:fuzz`) bind default paths; `sampler:fuzz`
takes both paths as flags. See `DESIGN.md` §7.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import json
import os
import pathlib
import sys
from typing import Any

from absl import app
from absl import flags
from clover import clover_dialect
from clover import utils
from clover.sampler import negative_sampler
from clover.sampler import sampler
from clover.testing import mlir_bridge
from clover.testing.differential import divergence
from mlir import ir

DEFAULT_MAX_RANK = 6

_TOP_LEVEL_KEYS = frozenset({"default_max_rank", "ops"})
_OP_KEYS = frozenset(
    {"constant_operand_max_ranks", "max_rank", "packed_output_rank_delta"}
)


@dataclasses.dataclass(frozen=True)
class FuzzConfig:
  """Per-dialect sampling knobs loaded from a fuzz config JSON.

  Attributes:
    bridge_config: `mlir_bridge` shape knobs (constant operand rank caps and
      packed-output rank deltas).
    default_max_rank: Sampling rank cap for ops without a `max_rank` override.
    max_ranks: Per-op sampling rank caps, keyed by Clover struct name.
  """

  bridge_config: mlir_bridge.DialectBridgeConfig = dataclasses.field(
      default_factory=mlir_bridge.DialectBridgeConfig
  )
  default_max_rank: int = DEFAULT_MAX_RANK
  max_ranks: Mapping[str, int] = dataclasses.field(default_factory=dict)

  def max_rank_for(self, clover_op: str) -> int:
    """Returns the sampling rank cap for `clover_op`."""
    return self.max_ranks.get(clover_op, self.default_max_rank)


def _check_keys(obj: Any, allowed: frozenset[str], where: str) -> None:
  if not isinstance(obj, dict):
    raise ValueError(f"{where}: expected a JSON object, got {obj!r}")
  if unknown := sorted(set(obj) - allowed):
    raise ValueError(
        f"{where}: unknown keys {unknown}; allowed: {sorted(allowed)}"
    )


def _check_non_negative_int(value: Any, where: str) -> int:
  if isinstance(value, bool) or not isinstance(value, int) or value < 0:
    raise ValueError(f"{where}: expected a non-negative int, got {value!r}")
  return value


def parse_fuzz_config(data: Any, where: str = "<config>") -> FuzzConfig:
  """Parses and validates a decoded fuzz config JSON object.

  The schema is:

      {
        "default_max_rank": 6,
        "ops": {
          "<Clover struct name, e.g. tfl.PadOp>": {
            "constant_operand_max_ranks": {"<operand name>": <int>},
            "max_rank": <int>,
            "packed_output_rank_delta": <int>
          }
        }
      }

  Every key is optional.

  Args:
    data: Decoded JSON value.
    where: Location prefix for error messages.

  Returns:
    The parsed `FuzzConfig`.

  Raises:
    ValueError: On unknown keys or ill-typed values.
  """
  _check_keys(data, _TOP_LEVEL_KEYS, where)
  default_max_rank = _check_non_negative_int(
      data.get("default_max_rank", DEFAULT_MAX_RANK),
      f"{where}.default_max_rank",
  )
  ops = data.get("ops", {})
  if not isinstance(ops, dict):
    raise ValueError(f"{where}.ops: expected a JSON object, got {ops!r}")
  const_ranks: dict[tuple[str, str], int] = {}
  max_ranks: dict[str, int] = {}
  rank_deltas: dict[str, int] = {}
  for op_name in sorted(ops):
    op_where = f"{where}.ops[{op_name!r}]"
    op_obj = ops[op_name]
    _check_keys(op_obj, _OP_KEYS, op_where)
    if "max_rank" in op_obj:
      max_ranks[op_name] = _check_non_negative_int(
          op_obj["max_rank"], f"{op_where}.max_rank"
      )
    if "packed_output_rank_delta" in op_obj:
      rank_deltas[op_name] = _check_non_negative_int(
          op_obj["packed_output_rank_delta"],
          f"{op_where}.packed_output_rank_delta",
      )
    operands = op_obj.get("constant_operand_max_ranks", {})
    if not isinstance(operands, dict):
      raise ValueError(
          f"{op_where}.constant_operand_max_ranks: expected a JSON object"
      )
    for operand in sorted(operands):
      const_ranks[(op_name, operand)] = _check_non_negative_int(
          operands[operand],
          f"{op_where}.constant_operand_max_ranks[{operand!r}]",
      )
  return FuzzConfig(
      bridge_config=mlir_bridge.DialectBridgeConfig(
          constant_operand_max_ranks=const_ranks,
          packed_output_rank_deltas=rank_deltas,
      ),
      default_max_rank=default_max_rank,
      max_ranks=max_ranks,
  )


def resolve_path(path: str) -> str:
  """Returns `path` if it exists on disk (or under `bazel run`), else runfiles."""
  resolved = utils.resolve_cli_path(path)
  if os.path.isfile(resolved):
    return resolved
  return utils.get_resource_filename(path, include_main_repo=True)


def load_fuzz_config(path: str) -> FuzzConfig:
  """Loads a fuzz config JSON from disk or runfiles (`""` for defaults)."""
  if not path:
    return FuzzConfig()
  text = pathlib.Path(resolve_path(path)).read_text(encoding="utf-8")
  return parse_fuzz_config(json.loads(text), where=path)


def define_fuzz_flags(
    *,
    default_clover_ir: str | None,
    default_config: str = "",
    dialect_label: str = "Clover",
    op_example: str = "'dialect.op'",
    fv: flags.FlagValues = flags.FLAGS,
):
  """Registers the fuzz CLI flags on `fv`.

  Args:
    default_clover_ir: Default `--clover_ir`; `None` makes the flag required.
    default_config: Default `--config` (`""` for built-in defaults).
    dialect_label: Dialect name used in help text and error messages.
    op_example: Example `--op` values used in help text.
    fv: Flag registry to define the flags on.

  Returns:
    `(clover_ir, config, list_ops, num_invalid, num_valid, op, seed)` flag
    holders.
  """
  clover_ir = flags.DEFINE_string(
      "clover_ir",
      default_clover_ir,
      f"Path (filesystem or runfiles) to the compiled {dialect_label} Clover"
      " MLIR module (`.clover.mlir`).",
      required=default_clover_ir is None,
      flag_values=fv,
  )
  config = flags.DEFINE_string(
      "config",
      default_config,
      "Optional path (filesystem or runfiles) to a fuzz config JSON with"
      " per-op rank caps and `mlir_bridge` shape knobs.",
      flag_values=fv,
  )
  list_ops = flags.DEFINE_bool(
      "list_ops",
      False,
      f"If true, list all verified {dialect_label} ops in --clover_ir and"
      " exit.",
      flag_values=fv,
  )
  num_invalid = flags.DEFINE_integer(
      "num_invalid",
      5,
      "Number of invalid MLIR samples to emit.",
      lower_bound=0,
      flag_values=fv,
  )
  num_valid = flags.DEFINE_integer(
      "num_valid",
      5,
      "Number of valid MLIR samples to emit.",
      lower_bound=0,
      flag_values=fv,
  )
  op = flags.DEFINE_string(
      "op",
      None,
      f"Target {dialect_label} op (e.g. {op_example}).",
      required=False,
      flag_values=fv,
  )
  seed = flags.DEFINE_integer(
      "seed",
      sampler.DEFAULT_SEED,
      "Random seed for Z3 sampling. Fixes the sampler's choices within one"
      " process; output can still vary between processes (see"
      " `sampler/DESIGN.md` §3.6).",
      flag_values=fv,
  )
  return clover_ir, config, list_ops, num_invalid, num_valid, op, seed


def list_ops_output(clover_ir_text: str) -> str:
  """Returns a sorted newline-separated list of ops in `clover_ir_text`."""
  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown():
    module = ir.Module.parse(clover_ir_text, ctx)
    entries = []
    for cand in sorted(divergence.find_all_op_names(module)):
      meta = mlir_bridge.extract_struct_meta(module, cand)
      entries.append(f"{meta.mlir_op_name} ({cand})")
  return "\n".join(entries)


def resolve_op(
    clover_ir_text: str, op_arg: str, *, dialect_label: str = "Clover"
) -> str:
  """Resolves `<dialect>.<op>`, `<dialect>.<Op>Op`, or `<Op>Op` to a struct."""
  ctx = ir.Context()
  clover_dialect.register_dialect(ctx)
  ctx.load_all_available_dialects()
  ctx.allow_unregistered_dialects = True
  with ctx, ir.Location.unknown():
    module = ir.Module.parse(clover_ir_text, ctx)
    available: list[str] = []
    for cand in divergence.find_all_op_names(module):
      meta = mlir_bridge.extract_struct_meta(module, cand)
      available.append(meta.mlir_op_name)
      if op_arg in (cand, meta.mlir_op_name, cand.split(".", 1)[-1]):
        return cand
  raise ValueError(
      f"Unknown {dialect_label} op {op_arg!r}; available ops:"
      f" {', '.join(sorted(available))}"
  )


def sample_op(
    clover_ir_text: str,
    op_arg: str,
    *,
    config: FuzzConfig | None = None,
    dialect_label: str = "Clover",
    num_valid: int = 5,
    num_invalid: int = 5,
    seed: int = sampler.DEFAULT_SEED,
) -> tuple[
    tuple[mlir_bridge.MlirOpSpec, ...], tuple[mlir_bridge.MlirOpSpec, ...]
]:
  """Synthesizes `(valid_specs, invalid_specs)` for `op_arg`."""
  config = config if config is not None else FuzzConfig()
  clover_op = resolve_op(clover_ir_text, op_arg, dialect_label=dialect_label)
  max_rank = config.max_rank_for(clover_op)
  bridge = config.bridge_config
  bounds = mlir_bridge.derive_sampler_bounds(
      clover_ir_text, clover_op, config=bridge, max_rank=max_rank
  )
  valid_specs: tuple[mlir_bridge.MlirOpSpec, ...] = ()
  if num_valid > 0:
    valid_suite = sampler.load_and_sample_op(
        clover_ir_text,
        clover_op,
        num_valid,
        config=sampler.SamplerConfig(max_rank=max_rank, seed=seed),
        bounds=bounds,
    )
    valid_specs = mlir_bridge.suite_to_mlir_specs(
        clover_ir_text, valid_suite, config=bridge
    )
  invalid_specs: tuple[mlir_bridge.MlirOpSpec, ...] = ()
  if num_invalid > 0:
    neg_cfg = mlir_bridge.DEFAULT_NEGATIVE_SHAPE_BOUNDS.to_sampler_config(
        max_rank=max_rank, seed=seed
    )
    invalid_suite = negative_sampler.load_and_sample_invalid_op(
        clover_ir_text, clover_op, num_invalid, config=neg_cfg, bounds=bounds
    )
    invalid_specs = mlir_bridge.suite_to_mlir_specs(
        clover_ir_text, invalid_suite, config=bridge
    )
  return valid_specs, invalid_specs


def format_samples_output(
    valid_specs: Sequence[mlir_bridge.MlirOpSpec],
    invalid_specs: Sequence[mlir_bridge.MlirOpSpec],
) -> str:
  """Renders valid and labeled invalid `MlirOpSpec`s as MLIR blocks."""
  blocks: list[str] = []
  for idx, spec in enumerate(valid_specs, 1):
    header = f"// Valid sample {idx}/{len(valid_specs)} ({spec.mlir_op_name})"
    blocks.append(f"{header}\n{spec.to_mlir_module()}")
  for idx, spec in enumerate(invalid_specs, 1):
    site = spec.target_assertion_index
    label = f"constraint #{site}" if site is not None else "constraint"
    if spec.target_assertion_hint:
      label = f"{label}: {spec.target_assertion_hint}"
    header = (
        f"// Invalid sample {idx}/{len(invalid_specs)} ({spec.mlir_op_name})"
        f" -- violates {label}"
    )
    blocks.append(f"{header}\n{spec.to_mlir_module()}")
  return "\n\n".join(blocks)


def execute_fuzz(
    clover_ir_path: str,
    config_path: str,
    op_arg: str,
    num_valid: int,
    num_invalid: int,
    seed: int,
    *,
    dialect_label: str = "Clover",
) -> str:
  """Loads the Clover IR and config, then formats sampled MLIR blocks."""
  ir_path = pathlib.Path(resolve_path(clover_ir_path))
  clover_ir_text = ir_path.read_text(encoding="utf-8")
  valid_specs, invalid_specs = sample_op(
      clover_ir_text,
      op_arg,
      config=load_fuzz_config(config_path),
      dialect_label=dialect_label,
      num_valid=num_valid,
      num_invalid=num_invalid,
      seed=seed,
  )
  return format_samples_output(valid_specs, invalid_specs)


def run_fuzz_cli(
    argv: Sequence[str],
    *,
    default_clover_ir: str | None,
    default_config: str = "",
    dialect_label: str = "Clover",
    op_example: str = "'dialect.op'",
) -> str:
  """Parses `argv` on an isolated `FlagValues` and returns rendered MLIR."""
  fv = flags.FlagValues()
  clover_ir, config, list_ops, num_invalid, num_valid, op, seed = (
      define_fuzz_flags(
          default_clover_ir=default_clover_ir,
          default_config=default_config,
          dialect_label=dialect_label,
          op_example=op_example,
          fv=fv,
      )
  )
  rest = fv(list(argv))
  if len(rest) > 1:
    raise app.UsageError(f"Unexpected positional arguments: {rest[1:]}")
  if list_ops.value:
    ir_path = pathlib.Path(resolve_path(clover_ir.value))
    return list_ops_output(ir_path.read_text(encoding="utf-8"))
  op_val = op.value
  if not op_val:
    raise app.UsageError("--op is required unless --list_ops is set.")
  return execute_fuzz(
      clover_ir.value,
      config.value,
      op_val,
      num_valid.value,
      num_invalid.value,
      seed.value,
      dialect_label=dialect_label,
  )


def run_fuzz_main(
    *,
    default_clover_ir: str | None,
    default_config: str = "",
    dialect_label: str = "Clover",
    op_example: str = "'dialect.op'",
) -> None:
  """Registers flags on the global `FLAGS` and runs `app.run`."""
  holders = define_fuzz_flags(
      default_clover_ir=default_clover_ir,
      default_config=default_config,
      dialect_label=dialect_label,
      op_example=op_example,
  )
  clover_ir, config, list_ops, num_invalid, num_valid, op, seed = holders
  utils.register_main_key_flags([h.name for h in holders], flags.FLAGS)

  def _main(argv: Sequence[str]) -> None:
    if len(argv) > 1:
      raise app.UsageError(f"Unexpected positional arguments: {argv[1:]}")
    if list_ops.value:
      ir_path = pathlib.Path(resolve_path(clover_ir.value))
      print(list_ops_output(ir_path.read_text(encoding="utf-8")))
      return
    op_val = op.value
    if not op_val:
      raise app.UsageError("--op is required unless --list_ops is set.")
    output = execute_fuzz(
        clover_ir.value,
        config.value,
        op_val,
        num_valid.value,
        num_invalid.value,
        seed.value,
        dialect_label=dialect_label,
    )
    if output:
      print(output)

  try:
    app.run(_main)
  except (OSError, ValueError, json.JSONDecodeError, ir.MLIRError) as e:
    sys.stderr.write(f"error: {e}\n")
    sys.exit(1)


if __name__ == "__main__":
  run_fuzz_main(default_clover_ir=None)
