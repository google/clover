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

package(
    default_visibility = ["//clover:__subpackages__"],
)

filegroup(
    name = "stdlib",
    srcs = [
        "broadcast.clover",
        "legacy/broadcast.clover",
        "legacy/stdlib.clover",
        "stdlib.clover",
    ],
)

exports_files(
    [
        "broadcast.clover",
        "legacy/broadcast.clover",
        "legacy/stdlib.clover",
        "stdlib.clover",
    ],
    visibility = ["//clover:__subpackages__"],
)

filegroup(
    name = "all_files",
    srcs = ["BUILD"] + glob(
        ["**/*"],
        exclude = ["BUILD"],
    ),
    visibility = ["//clover:__subpackages__"],
)
