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

"""Unit tests for `testing/differential/diff_config.py`."""

import json

from absl.testing import absltest
from clover.testing.differential import diff_config
from clover.testing.differential import mutation_targets

_VALID = {
    'ops': {
        'tfl.ReshapeOp': {
            'bounds': {'max_int_attr': 8, 'max_rank': 4},
        },
        'test.TypedGettersOp': {
            'upstream_diagnostics': {
                'ranked must be ranked': 'must be 1D tensor'
            },
        },
    }
}


class DiffConfigTest(absltest.TestCase):

  def test_parse_valid(self):
    cfg = diff_config.parse_diff_config(_VALID)
    reshape = cfg.for_op('tfl.ReshapeOp')
    self.assertEqual(dict(reshape.bounds), {'max_int_attr': 8, 'max_rank': 4})
    self.assertEqual(
        dict(cfg.for_op('test.TypedGettersOp').upstream_diagnostics),
        {'ranked must be ranked': 'must be 1D tensor'},
    )

  def test_for_op_unconfigured_is_empty(self):
    cfg = diff_config.parse_diff_config(_VALID)
    empty = cfg.for_op('test.OtherOp')
    self.assertEmpty(empty.bounds)
    self.assertEmpty(empty.upstream_diagnostics)

  def test_unknown_top_level_key_raises(self):
    with self.assertRaisesRegex(ValueError, r"unknown keys \['opz'\]"):
      diff_config.parse_diff_config({'opz': {}})

  def test_unknown_op_key_raises(self):
    with self.assertRaisesRegex(ValueError, r"unknown keys \['bound'\]"):
      diff_config.parse_diff_config({'ops': {'a.B': {'bound': {}}}})

  def test_unknown_bound_key_raises(self):
    with self.assertRaisesRegex(ValueError, r"unknown keys \['max_dims'\]"):
      diff_config.parse_diff_config(
          {'ops': {'a.B': {'bounds': {'max_dims': 3}}}}
      )

  def test_bad_bound_value_raises(self):
    with self.assertRaisesRegex(ValueError, 'non-negative int'):
      diff_config.parse_diff_config(
          {'ops': {'a.B': {'bounds': {'max_rank': -1}}}}
      )

  def test_bad_upstream_diagnostics_raise(self):
    with self.assertRaisesRegex(ValueError, 'upstream_diagnostics'):
      diff_config.parse_diff_config(
          {'ops': {'a.B': {'upstream_diagnostics': {'msg': ''}}}}
      )

  def test_merge_duplicate_op_raises(self):
    cfg = diff_config.parse_diff_config(_VALID)
    with self.assertRaisesRegex(ValueError, 'more than one file'):
      diff_config.merge_diff_configs([cfg, cfg])

  def test_validate_unknown_op_raises(self):
    cfg = diff_config.parse_diff_config(_VALID)
    with self.assertRaisesRegex(
        ValueError, r"names ops \['test.TypedGettersOp'\] that match no op"
    ):
      diff_config.validate_against_ops(cfg, ['tfl.ReshapeOp'])

  def test_validate_unknown_message_raises(self):
    cfg = diff_config.parse_diff_config(_VALID)
    with self.assertRaisesRegex(
        ValueError, r"messages \['ranked must be ranked'\] that match no"
    ):
      diff_config.validate_against_ops(
          cfg,
          ['tfl.ReshapeOp', 'test.TypedGettersOp'],
          site_hints={'test.TypedGettersOp': ['opt_ranked must be ranked']},
      )

  def test_validate_ok(self):
    cfg = diff_config.parse_diff_config(_VALID)
    diff_config.validate_against_ops(
        cfg,
        ['tfl.ReshapeOp', 'test.TypedGettersOp'],
        site_hints={'test.TypedGettersOp': ['ranked must be ranked']},
    )

  def test_load_diff_configs_merges_files(self):
    paths = [
        self.create_tempfile(content=json.dumps(data)).full_path
        for data in (
            {'ops': {'a.X': {'bounds': {'max_rank': 2}}}},
            {'ops': {'b.Y': {'bounds': {'max_rank': 3}}}},
        )
    ]
    cfg = diff_config.load_diff_configs(paths)
    self.assertEqual(dict(cfg.for_op('a.X').bounds), {'max_rank': 2})
    self.assertEqual(dict(cfg.for_op('b.Y').bounds), {'max_rank': 3})

  def test_checked_in_configs_parse(self):
    config_path = mutation_targets.resolve_clover_data_file(
        'test/e2e_diff_config.json'
    )
    cfg = diff_config.load_diff_configs([config_path])
    self.assertCountEqual(cfg.ops.keys(), ['test.TypedGettersOp'])
    self.assertLen(cfg.for_op('test.TypedGettersOp').upstream_diagnostics, 6)


if __name__ == '__main__':
  absltest.main()
