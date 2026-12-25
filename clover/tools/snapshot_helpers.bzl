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

"""Helpers for Clover verifier snapshot testing, guards, and banner emission."""

load("@bazel_skylib//lib:paths.bzl", "paths")

def snapshot_workspace_path(label):
    """Returns the workspace-relative path for a target or label string.

    Args:
        label: A Label object or target label string (e.g.
            `"//clover/dialects/tfl:tfl_ops_verifiers.h"`).

    Returns:
        The workspace-relative path string (e.g.
        `"clover/dialects/tfl/tfl_ops_verifiers.h"`).
    """
    if type(label) == "string":
        if label.startswith("//"):
            s = label[2:]
            parts = s.split(":")
            if len(parts) == 2:
                pkg, name = parts[0], parts[1]
                return paths.join(pkg, name) if pkg else name
            return s
        return label
    pkg = label.package
    name = label.name
    return paths.join(pkg, name) if pkg else name

def snapshot_header_guard(label):
    """Derives a C++ header guard macro from a snapshot label.

    Upper-cases the snapshot file's workspace path (`<package>/<name>`), replaces
    every non-alphanumeric character with `_`, and appends a trailing `_`.
    Example: `//clover/dialects/tfl:tfl_ops_verifiers.h` ->
             `CLOVER_DIALECTS_TFL_TFL_OPS_VERIFIERS_H_`

    Args:
        label: A Label object or target label string.

    Returns:
        The C++ header guard identifier string.
    """
    path = snapshot_workspace_path(label)
    path_upper = path.upper()
    chars = []
    for c in path_upper.elems():
        if (c >= "A" and c <= "Z") or (c >= "0" and c <= "9"):
            chars.append(c)
        else:
            chars.append("_")
    return "".join(chars).strip("_") + "_"

def snapshot_banner_note(clover_src, update_target, test_target):
    """Generates the banner note for a snapshot verifier library.

    Args:
        clover_src: The source `.clover` file label string.
        update_target: Target label string to run for snapshot regeneration.
        test_target: Target label string for the snapshot drift test.

    Returns:
        The formatted banner note string to emit under the DO NOT EDIT banner.
    """
    lines = [
        "Source: " + str(clover_src),
    ]

    regen_cmd = "bazel run " + str(update_target)
    regen_single = "Regenerate: " + regen_cmd
    if len(regen_single) + 3 <= 80:
        lines.append(regen_single)
    elif len("  " + regen_cmd) + 3 <= 80:
        lines.append("Regenerate:")
        lines.append("  " + regen_cmd)
    else:
        # Too long for one line: split the command with a shell continuation so
        # it can still be copy-pasted as-is.
        lines.append("Regenerate:")
        lines.append("  bazel run \\")
        lines.append("    " + str(update_target))

    drift_single = "Drift check: " + str(test_target)
    if len(drift_single) + 3 <= 80:
        lines.append(drift_single)
    else:
        lines.append("Drift check:")
        lines.append("  " + str(test_target))

    return "\n".join(lines)
