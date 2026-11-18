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

"""Test entry point for `clover_z3_test`: runs `z3_harness_main` as a py_test.

Lives in its own file so each dialect's generated py_test has a source whose
imports its deps cover (strict deps), instead of a shell launcher.
"""

from absl import app
from clover.testing.differential import z3_harness_main

if __name__ == '__main__':
  app.run(z3_harness_main.main)
