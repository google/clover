#!/bin/bash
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

# Shared snapshot updater for Clover verifier libraries.
#
# Copies generated files over their checked-in snapshot counterparts in
# the workspace.

set -euo pipefail

usage() {
  cat <<EOF
Usage: $0 <generated_file> <workspace_relative_path> [...]

Copies generated snapshot files over their checked-in workspace counterparts.
Must be invoked via 'bazel run' (requires BUILD_WORKSPACE_DIRECTORY).
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "${BUILD_WORKSPACE_DIRECTORY:-}" ]]; then
  echo "Error: BUILD_WORKSPACE_DIRECTORY is unset. This target must be invoked via 'bazel run'." >&2
  exit 1
fi

if [[ $# -eq 0 || $(($# % 2)) -ne 0 ]]; then
  echo "Error: Expected pairs of <generated_file> <workspace_relative_path>" >&2
  exit 1
fi

resolve_runfile() {
  local f="$1"
  if [[ -f "$f" ]]; then
    echo "$f"
    return 0
  fi
  local base ws_dir
  for base in "${RUNFILES_DIR:-}" "${TEST_SRCDIR:-}" "$0.runfiles"; do
    if [[ -n "$base" && -d "$base" ]]; then
      for ws_dir in "$base"/*/; do
        if [[ -f "${ws_dir}$f" ]]; then
          echo "${ws_dir}$f"
          return 0
        fi
      done
    fi
  done
  echo "$f"
}

pairs=("$@")
for ((i = 0; i < ${#pairs[@]}; i += 2)); do
  gen_arg="${pairs[i]}"
  dest_rel="${pairs[i+1]}"

  gen_path="$(resolve_runfile "$gen_arg")"
  if [[ ! -f "$gen_path" ]]; then
    echo "Error: Generated source file not found: $gen_arg ($gen_path)" >&2
    exit 1
  fi

  dest_path="${BUILD_WORKSPACE_DIRECTORY}/${dest_rel}"
  mkdir -p "$(dirname "$dest_path")"

  mode="644"
  if [[ -f "$dest_path" ]]; then
    mode="$(stat -c %a "$dest_path" 2>/dev/null || echo "644")"
  fi

  cp -f "$gen_path" "$dest_path"
  chmod "$mode" "$dest_path"
  echo "Copied $gen_arg -> $dest_rel"
done

echo "Snapshot update complete."
exit 0
