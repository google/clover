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

# Shared snapshot drift test for Clover verifier libraries.
#
# Compares generated files against their checked-in snapshot counterparts.
# On drift, prints a unified diff and instructions on how to regenerate.

set -euo pipefail

usage() {
  cat <<EOF
Usage: $0 [--update_target=<label>] <generated_file> <snapshot_file> [...]

Compares one or more (<generated_file>, <snapshot_file>) pairs and exits non-zero
with a unified diff if any file has drifted.
EOF
}

update_target=""
pairs=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --update_target=*)
      update_target="${1#*=}"
      shift
      ;;
    --update_target)
      if [[ $# -lt 2 ]]; then
        echo "Error: --update_target requires a target label argument" >&2
        exit 1
      fi
      update_target="$2"
      shift 2
      ;;
    *)
      pairs+=("$1")
      shift
      ;;
  esac
done

if [[ ${#pairs[@]} -eq 0 || $((${#pairs[@]} % 2)) -ne 0 ]]; then
  echo "Error: Expected one or more pairs of <generated_file> <snapshot_file>" >&2
  exit 1
fi

resolve_path() {
  local f="$1"
  if [[ -f "$f" ]]; then
    echo "$f"
    return 0
  fi
  if [[ -n "${TEST_SRCDIR:-}" && -n "${TEST_WORKSPACE:-}" && -f "${TEST_SRCDIR}/${TEST_WORKSPACE}/$f" ]]; then
    echo "${TEST_SRCDIR}/${TEST_WORKSPACE}/$f"
    return 0
  fi
  local base ws_dir
  for base in "${TEST_SRCDIR:-}" "${RUNFILES_DIR:-}" "$0.runfiles"; do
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

drift=0
for ((i = 0; i < ${#pairs[@]}; i += 2)); do
  gen_arg="${pairs[i]}"
  snap_arg="${pairs[i+1]}"

  gen_path="$(resolve_path "$gen_arg")"
  snap_path="$(resolve_path "$snap_arg")"

  if [[ ! -f "$gen_path" ]]; then
    echo "Error: Generated file not found: $gen_arg ($gen_path)" >&2
    drift=1
    continue
  fi
  if [[ ! -f "$snap_path" ]]; then
    echo "Error: Snapshot file not found: $snap_arg ($snap_path)" >&2
    drift=1
    continue
  fi

  if ! cmp -s "$gen_path" "$snap_path"; then
    echo "=== DRIFT DETECTED: $gen_arg vs $snap_arg ==="
    diff -u "$snap_path" "$gen_path" || true
    echo "============================================="
    drift=1
  fi
done

if [[ $drift -ne 0 ]]; then
  echo ""
  if [[ -n "$update_target" ]]; then
    echo "To update: bazel run $update_target"
  else
    echo "To update: run the corresponding update_snapshot target"
  fi
  exit 1
fi

echo "Snapshot check passed: all files match."
exit 0
