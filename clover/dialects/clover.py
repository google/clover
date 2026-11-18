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

"""Python dialect module for the Clover MLIR dialect.

MLIR's Python bindings look up a Python module for a dialect every time they
wrap one of its ops, types, or attributes. For a dialect named `<ns>`, they try
to import `<prefix>.<ns>` for each registered dialect search prefix (see
`clover_dialect.py`). The bindings cache only successful imports, so if no such
module exists they retry the failing import on every wrap. Each failed import
searches `sys.path`, which is slow on networked file systems.

This module gives that lookup something to find, so it succeeds once and is
cached. It does not define any Python op classes, so Clover ops still come back
as generic `OpView`s.
"""
