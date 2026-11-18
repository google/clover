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

from absl.testing import absltest
from clover.cloverc import utils


class UtilsTest(absltest.TestCase):

  def test_normalize_source_path(self):
    cases = (
        (
            (
                '/build/work/c54314bc00c554cdf61853cd497a3cd63f84/my_ws/'
                'runfiles/my_ws/clover/lib/stdlib.clover'
            ),
            'clover/lib/stdlib.clover',
        ),
        (
            (
                '/build/work/15d3fd933935bb18e3196ace75206d5f55d6/my_ws/'
                'bazel-out/k8-opt-exec/bin/'
                'clover/cloverc/cloverc.runfiles/my_ws/'
                'clover/lib/stdlib.clover'
            ),
            'clover/lib/stdlib.clover',
        ),
        (
            (
                'cloverc.runfiles/_main/'
                'clover/lib/stdlib.clover'
            ),
            'clover/lib/stdlib.clover',
        ),
        (
            (
                'bazel-out/k8-fastbuild/bin/'
                'clover/dialects/tfl/tfl_ops.clover'
            ),
            'clover/dialects/tfl/tfl_ops.clover',
        ),
        (
            (
                'build-out/k8-fastbuild/bin/'
                'clover/dialects/tfl/tfl_ops.clover'
            ),
            'clover/dialects/tfl/tfl_ops.clover',
        ),
        (
            (
                'build-out/k8-fastbuild/genfiles/'
                'clover/dialects/tfl/tfl_ops.clover'
            ),
            'clover/dialects/tfl/tfl_ops.clover',
        ),
        ('__main__/foo/bar.clover', 'foo/bar.clover'),
        ('_main/foo/bar.clover', 'foo/bar.clover'),
        ('foo/myrunfiles/sub/x.clover', 'foo/myrunfiles/sub/x.clover'),
        ('foo_runfiles/sub/x.clover', 'foo_runfiles/sub/x.clover'),
        (
            '_main/clover/test/runfiles/a/b.clover',
            'clover/test/runfiles/a/b.clover',
        ),
        ('foo/bar.clover', 'foo/bar.clover'),
    )
    for raw_path, expected in cases:
      with self.subTest(raw_path=raw_path):
        self.assertEqual(utils.normalize_source_path(raw_path), expected)


if __name__ == '__main__':
  absltest.main()
