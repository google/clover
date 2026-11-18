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

"""Floating-point formats and metadata for Clover.

There's a...perhaps not _surprising_ amount of infra needed to describe and
match and print and...etc floating-point types - so much so that it's cleaner
to have a dedicated module.
"""

# TODO: Make this more functional vs. a bunch of global constants.

import dataclasses
import enum
from typing import Callable

from mlir import ir


class FloatFormat(enum.Enum):
  """Supported float formats."""

  F16 = 'f16'
  BF16 = 'bf16'
  F32 = 'f32'
  F64 = 'f64'
  F8_E4M3FNUZ = 'f8E4M3FNUZ'
  F8_E4M3FN = 'f8E4M3FN'
  F8_E5M2 = 'f8E5M2'
  F8_E5M2FNUZ = 'f8E5M2FNUZ'
  F8_E4M3 = 'f8E4M3'
  F8_E3M4 = 'f8E3M4'
  F8_E8M0FNU = 'f8E8M0FNU'
  F6_E2M3FN = 'f6E2M3FN'
  F6_E3M2FN = 'f6E3M2FN'
  F4_E2M1FN = 'f4E2M1FN'
  F8_E4M3B11FNUZ = 'f8E4M3B11FNUZ'


@dataclasses.dataclass(frozen=True)
class FloatProperties:
  mlir_getter: Callable[[], ir.Type] | None
  mnemonic: str


FLOAT_FORMAT_PROPERTIES: dict[FloatFormat, FloatProperties] = {
    FloatFormat.F16: FloatProperties(ir.F16Type.get, 'f16'),
    FloatFormat.BF16: FloatProperties(ir.BF16Type.get, 'bf16'),
    FloatFormat.F32: FloatProperties(ir.F32Type.get, 'f32'),
    FloatFormat.F64: FloatProperties(ir.F64Type.get, 'f64'),
    FloatFormat.F8_E4M3FNUZ: FloatProperties(
        ir.Float8E4M3FNUZType.get, 'f8E4M3FNUZ'
    ),
    FloatFormat.F8_E4M3FN: FloatProperties(ir.Float8E4M3FNType.get, 'f8E4M3FN'),
    FloatFormat.F8_E5M2: FloatProperties(ir.Float8E5M2Type.get, 'f8E5M2'),
    FloatFormat.F8_E5M2FNUZ: FloatProperties(
        ir.Float8E5M2FNUZType.get, 'f8E5M2FNUZ'
    ),
    FloatFormat.F8_E4M3: FloatProperties(ir.Float8E4M3Type.get, 'f8E4M3'),
    FloatFormat.F8_E3M4: FloatProperties(ir.Float8E3M4Type.get, 'f8E3M4'),
    FloatFormat.F8_E8M0FNU: FloatProperties(
        ir.Float8E8M0FNUType.get, 'f8E8M0FNU'
    ),
    FloatFormat.F6_E2M3FN: FloatProperties(ir.Float6E2M3FNType.get, 'f6E2M3FN'),
    FloatFormat.F6_E3M2FN: FloatProperties(ir.Float6E3M2FNType.get, 'f6E3M2FN'),
    FloatFormat.F4_E2M1FN: FloatProperties(ir.Float4E2M1FNType.get, 'f4E2M1FN'),
    FloatFormat.F8_E4M3B11FNUZ: FloatProperties(
        ir.Float8E4M3B11FNUZType.get, 'f8E4M3B11FNUZ'
    ),
}

# Defines the precision rank of each FloatFormat.
# Higher values indicate higher precision/range.
# During type promotion, we prefer the format with higher precision.
# Implicit casting is only allowed from lower precision to higher precision.
# Formats with the same precision rank cannot be implicitly promoted or cast
# to each other.
FLOAT_PRECISION = {
    FloatFormat.F4_E2M1FN: 0,
    FloatFormat.F6_E2M3FN: 1,
    FloatFormat.F6_E3M2FN: 1,
    FloatFormat.F8_E4M3: 2,
    FloatFormat.F8_E3M4: 2,
    FloatFormat.F8_E4M3FN: 2,
    FloatFormat.F8_E5M2: 2,
    FloatFormat.F8_E4M3FNUZ: 2,
    FloatFormat.F8_E4M3B11FNUZ: 2,
    FloatFormat.F8_E5M2FNUZ: 2,
    FloatFormat.F8_E8M0FNU: 2,
    FloatFormat.F16: 3,
    FloatFormat.BF16: 3,
    FloatFormat.F32: 4,
    FloatFormat.F64: 5,
}


_STRING_TO_FLOAT_FORMAT = {f.value.lower(): f for f in FloatFormat}


def string_to_float_format(type_str: str) -> FloatFormat | None:
  """Converts a string to a FloatFormat."""
  return _STRING_TO_FLOAT_FORMAT.get(type_str.lower())
