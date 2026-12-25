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

"""A trampoline to make the generated Python files run.

Generated tablegen dialects expect to be able to find some symbols from
the mlir.dialects package.
"""

# Re-export MLIR ODS helpers for TableGen-generated Python dialect bindings.

# pylint: disable=unused-import, g-multiple-import
from mlir.dialects._ods_common import _cext, segmented_accessor, equally_sized_accessor, get_default_loc_context, get_op_result_or_value, get_op_results_or_values, get_op_result_or_op_results
