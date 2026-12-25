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

"""Entry point for `clover_mutation_runner`: invokes `mutation_runner.main`.

Lives in its own file so each dialect's generated binary has a source whose
imports its deps cover (strict deps), matching `z3_harness_test_main.py`.
"""

from absl import app
from clover.testing.differential import mutation_runner

if __name__ == '__main__':
  mutation_runner.register_key_flags()
  app.run(mutation_runner.main)
