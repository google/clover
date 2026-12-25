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

# Unit test for snapshot_test.sh and update_snapshot.sh.

set -euo pipefail

RESOLVE() {
  local f="$1"
  if [[ -f "$f" ]]; then
    if [[ "$f" == /* ]]; then
      echo "$f"
    else
      echo "$(pwd)/$f"
    fi
    return 0
  fi
  if [[ -n "${TEST_SRCDIR:-}" && -n "${TEST_WORKSPACE:-}" && -f "${TEST_SRCDIR}/${TEST_WORKSPACE}/$f" ]]; then
    echo "${TEST_SRCDIR}/${TEST_WORKSPACE}/$f"
    return 0
  fi
  local base ws_dir
  for base in "${TEST_SRCDIR:-}" "${RUNFILES_DIR:-}"; do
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

SNAPSHOT_TEST="$(RESOLVE "clover/tools/snapshot_test.sh")"
UPDATE_SNAPSHOT="$(RESOLVE "clover/tools/update_snapshot.sh")"
FIXTURE_GEN="$(RESOLVE "clover/tools/testdata/fixture_gen.txt")"
FIXTURE_MATCH="$(RESOLVE "clover/tools/testdata/fixture_matching_snap.txt")"
FIXTURE_DRIFT="$(RESOLVE "clover/tools/testdata/fixture_drift_snap.txt")"

echo "=== Test 1: snapshot_test.sh succeeds when files match ==="
output="$("$SNAPSHOT_TEST" --update_target="//my/target:update" "$FIXTURE_GEN" "$FIXTURE_MATCH")"
echo "$output" | grep -q "Snapshot check passed" || {
  echo "Expected 'Snapshot check passed' in output: $output" >&2
  exit 1
}

echo "=== Test 2: snapshot_test.sh fails when files drift ==="
set +e
output="$("$SNAPSHOT_TEST" --update_target="//my/target:update" "$FIXTURE_GEN" "$FIXTURE_DRIFT" 2>&1)"
exit_code=$?
set -e

if [[ $exit_code -eq 0 ]]; then
  echo "Expected snapshot_test.sh to fail on drift, but exited 0" >&2
  exit 1
fi
echo "$output" | grep -q "DRIFT DETECTED" || {
  echo "Expected 'DRIFT DETECTED' in output: $output" >&2
  exit 1
}
echo "$output" | grep -q "To update: bazel run //my/target:update" || {
  echo "Expected 'To update: bazel run //my/target:update' in output: $output" >&2
  exit 1
}

echo "=== Test 3: update_snapshot.sh fails when BUILD_WORKSPACE_DIRECTORY is unset ==="
set +e
output="$(BUILD_WORKSPACE_DIRECTORY="" "$UPDATE_SNAPSHOT" "$FIXTURE_GEN" "dummy/path.txt" 2>&1)"
exit_code=$?
set -e

if [[ $exit_code -eq 0 ]]; then
  echo "Expected update_snapshot.sh to fail when BUILD_WORKSPACE_DIRECTORY unset" >&2
  exit 1
fi
echo "$output" | grep -q "BUILD_WORKSPACE_DIRECTORY is unset" || {
  echo "Expected error message about BUILD_WORKSPACE_DIRECTORY in: $output" >&2
  exit 1
}

echo "=== Test 4: update_snapshot.sh copies files when BUILD_WORKSPACE_DIRECTORY is set ==="
TMP_WS="${TEST_TMPDIR:-/tmp}/test_ws"
mkdir -p "$TMP_WS"
output="$(BUILD_WORKSPACE_DIRECTORY="$TMP_WS" "$UPDATE_SNAPSHOT" "$FIXTURE_GEN" "copied/output.txt" 2>&1)"
echo "$output" | grep -q "Copied .* -> copied/output.txt" || {
  echo "Expected 'Copied' in output: $output" >&2
  exit 1
}
diff -u "$FIXTURE_GEN" "$TMP_WS/copied/output.txt"

echo "=== Test 5: snapshot_test.sh and update_snapshot.sh resolve relative runfiles from an empty cwd ==="
EMPTY_CWD="${TEST_TMPDIR:-/tmp}/empty_cwd"
FAKE_RUNFILES="${TEST_TMPDIR:-/tmp}/fake_runfiles"
mkdir -p "$EMPTY_CWD" "$FAKE_RUNFILES/_main/clover/tools/testdata"
cp -f "$FIXTURE_GEN" "$FAKE_RUNFILES/_main/clover/tools/testdata/fixture_gen.txt"
cp -f "$FIXTURE_MATCH" "$FAKE_RUNFILES/_main/clover/tools/testdata/fixture_matching_snap.txt"

output="$(
  cd "$EMPTY_CWD" &&
  TEST_SRCDIR="" TEST_WORKSPACE="" RUNFILES_DIR="$FAKE_RUNFILES" \
    "$SNAPSHOT_TEST" \
    "clover/tools/testdata/fixture_gen.txt" \
    "clover/tools/testdata/fixture_matching_snap.txt"
)"
echo "$output" | grep -q "Snapshot check passed" || {
  echo "Expected 'Snapshot check passed' from empty cwd: $output" >&2
  exit 1
}

output="$(
  cd "$EMPTY_CWD" &&
  TEST_SRCDIR="" TEST_WORKSPACE="" RUNFILES_DIR="$FAKE_RUNFILES" BUILD_WORKSPACE_DIRECTORY="$TMP_WS" \
    "$UPDATE_SNAPSHOT" \
    "clover/tools/testdata/fixture_gen.txt" \
    "copied/from_runfiles.txt" 2>&1
)"
diff -u "$FIXTURE_GEN" "$TMP_WS/copied/from_runfiles.txt"

echo "=== Test 6: snapshot_test.sh rejects 0 args and bare --update_target, and supports --help ==="
set +e
output="$("$SNAPSHOT_TEST" 2>&1)"
exit_code=$?
set -e
if [[ $exit_code -eq 0 ]]; then
  echo "Expected snapshot_test.sh with 0 args to fail, but exited 0" >&2
  exit 1
fi

set +e
output="$("$SNAPSHOT_TEST" --update_target 2>&1)"
exit_code=$?
set -e
if [[ $exit_code -eq 0 ]]; then
  echo "Expected snapshot_test.sh with bare --update_target to fail, but exited 0" >&2
  exit 1
fi
echo "$output" | grep -q "requires a target label argument" || {
  echo "Expected clear --update_target error in: $output" >&2
  exit 1
}

"$SNAPSHOT_TEST" --help | grep -q "Usage:" || {
  echo "Expected usage text from snapshot_test.sh --help" >&2
  exit 1
}
BUILD_WORKSPACE_DIRECTORY="" "$UPDATE_SNAPSHOT" --help | grep -q "Usage:" || {
  echo "Expected usage text from update_snapshot.sh --help" >&2
  exit 1
}

echo "All snapshot tool tests passed!"
exit 0
