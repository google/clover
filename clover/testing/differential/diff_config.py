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

"""Per-dialect differential-harness configuration (`*_diff_config.json`).

The generic corpus generator and mutation runner must not contain op-specific
branches. Op-specific tuning lives in a JSON file next to the dialect's
`.clover` spec, passed in with `--diff_config`.

Schema (every key is optional; unknown keys raise `ValueError`):

```json
{
  "ops": {
    "<dialect>.<Op>": {
      "bounds": {"max_int_attr": 8, "max_rank": 4},
      "upstream_diagnostics": {
        "<exact Clover assert message>": "<upstream diagnostic substring>"
      }
    }
  }
}
```

- `bounds`: keyword overrides for `mlir_bridge.default_bounds` (`max_int_attr`,
  `max_rank`, `max_seq_len`).
- `upstream_diagnostics`: maps a Clover assert message to the substring that
  upstream `mlir::verify` reports for the same violation. A site listed here
  duplicates an upstream (ODS) constraint, so it must not be marked
  `stricter-than-upstream`.
"""

from collections.abc import Mapping, Sequence
import dataclasses
import json
from typing import Any

_TOP_LEVEL_KEYS = frozenset({'ops'})
_OP_KEYS = frozenset({'bounds', 'upstream_diagnostics'})
_BOUND_KEYS = frozenset({'max_int_attr', 'max_rank', 'max_seq_len'})


@dataclasses.dataclass(frozen=True)
class OpDiffConfig:
  """Op-specific differential-harness tuning."""

  bounds: Mapping[str, int] = dataclasses.field(default_factory=dict)
  upstream_diagnostics: Mapping[str, str] = dataclasses.field(
      default_factory=dict
  )


@dataclasses.dataclass(frozen=True)
class DiffConfig:
  """Differential-harness configuration for one or more dialects."""

  ops: Mapping[str, OpDiffConfig] = dataclasses.field(default_factory=dict)

  def for_op(self, op_name: str) -> OpDiffConfig:
    """Returns the config for `op_name`, or an empty config."""
    return self.ops.get(op_name, OpDiffConfig())


EMPTY = DiffConfig()


def _check_keys(obj: Any, allowed: frozenset[str], where: str) -> None:
  if not isinstance(obj, dict):
    raise ValueError(f'{where}: expected a JSON object, got {obj!r}')
  unknown = set(obj) - allowed
  if unknown:
    raise ValueError(
        f'{where}: unknown keys {sorted(unknown)}; allowed: {sorted(allowed)}'
    )


def parse_diff_config(data: Any, where: str = '<config>') -> DiffConfig:
  """Parses and validates a decoded `*_diff_config.json` object.

  Args:
    data: The decoded JSON value.
    where: Name used in error messages (usually the file path).

  Returns:
    The parsed config.

  Raises:
    ValueError: On unknown keys or ill-typed values.
  """
  _check_keys(data, _TOP_LEVEL_KEYS, where)
  ops_obj = data.get('ops', {})
  if not isinstance(ops_obj, dict):
    raise ValueError(f'{where}: "ops" must be a JSON object')
  ops: dict[str, OpDiffConfig] = {}
  for op_name, op_obj in ops_obj.items():
    op_where = f'{where}: ops[{op_name!r}]'
    _check_keys(op_obj, _OP_KEYS, op_where)

    bounds_obj = op_obj.get('bounds', {})
    _check_keys(bounds_obj, _BOUND_KEYS, f'{op_where}.bounds')
    for k, v in bounds_obj.items():
      if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise ValueError(
            f'{op_where}.bounds.{k}: expected a non-negative int, got {v!r}'
        )

    diags_obj = op_obj.get('upstream_diagnostics', {})
    if not isinstance(diags_obj, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v
        for k, v in diags_obj.items()
    ):
      raise ValueError(
          f'{op_where}.upstream_diagnostics: expected an object mapping'
          ' strings to non-empty strings'
      )

    ops[op_name] = OpDiffConfig(
        bounds=dict(bounds_obj),
        upstream_diagnostics=dict(diags_obj),
    )
  return DiffConfig(ops=ops)


def merge_diff_configs(configs: Sequence[DiffConfig]) -> DiffConfig:
  """Merges configs; raises `ValueError` if an op appears more than once."""
  ops: dict[str, OpDiffConfig] = {}
  for c in configs:
    for op_name, op_cfg in c.ops.items():
      if op_name in ops:
        raise ValueError(f'Op {op_name!r} is configured in more than one file')
      ops[op_name] = op_cfg
  return DiffConfig(ops=ops)


def load_diff_configs(paths: Sequence[str]) -> DiffConfig:
  """Loads, validates, and merges the `*_diff_config.json` files at `paths`."""
  configs = []
  for path in paths:
    with open(path, 'r', encoding='utf-8') as f:
      configs.append(parse_diff_config(json.load(f), where=path))
  return merge_diff_configs(configs)


def validate_against_ops(
    config: DiffConfig,
    known_ops: Sequence[str],
    site_hints: Mapping[str, Sequence[str]] | None = None,
) -> None:
  """Checks that `config` only names ops (and assert messages) that exist.

  Args:
    config: The config to check.
    known_ops: Op names declared by the spec(s) the config applies to.
    site_hints: Optional map from op name to its assert-site messages. When
      given, every `upstream_diagnostics` key must equal one of the messages.

  Raises:
    ValueError: If the config names an unknown op or assert message.
  """
  unknown = sorted(set(config.ops) - set(known_ops))
  if unknown:
    raise ValueError(
        f'diff config names ops {unknown} that match no op in the spec;'
        f' known ops: {sorted(known_ops)}'
    )
  if site_hints is None:
    return
  for op_name, op_cfg in config.ops.items():
    hints = set(site_hints.get(op_name, ()))
    bad = sorted(set(op_cfg.upstream_diagnostics) - hints)
    if bad:
      raise ValueError(
          f'diff config upstream_diagnostics for {op_name} name messages'
          f' {bad} that match no assert site; site messages: {sorted(hints)}'
      )
