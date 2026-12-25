# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import pathlib
import tempfile
import unittest

from tools.mi100.acceptance import compare_summaries, load_profile, summarize_rows


def _dispatch_row(name, count, total_ns, *, session=1, ordinal=0):
  return {
      "type": "statistics_row",
      "row_type": "dispatch_function",
      "session_id": session,
      "physical_device_ordinal": ordinal,
      "function_name": name,
      "sample_count": count,
      "total_duration_ns": total_ns,
      "minimum_duration_ns": total_ns // max(count, 1),
      "maximum_duration_ns": total_ns // max(count, 1),
  }


def _summary_rows(row_count, dropped=0):
  return {
      "type": "statistics_summary",
      "row_count": row_count,
      "dropped_record_count": dropped,
  }


class AcceptanceTest(unittest.TestCase):

  def test_load_profile_aggregates_dispatch_rows_and_steps(self):
    rows = [
        _summary_rows(4),
        _dispatch_row("gemv", 4, 4000),
        _dispatch_row("experts", 2, 9000),
        {
            "type": "statistics_row",
            "row_type": "dispatch_command_buffer",
            "sample_count": 1,
            "total_duration_ns": 13000,
        },
    ]
    with tempfile.TemporaryDirectory() as directory:
      path = pathlib.Path(directory) / "capture.stats.jsonl"
      path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
      summary = load_profile(path)
    self.assertEqual(summary.dispatch_count, 6)
    self.assertEqual(summary.total_dispatch_ns, 13000)
    self.assertEqual(summary.command_buffer_count, 1)
    payload = summary.to_dict(steps=2)
    self.assertEqual(payload["dispatches_per_step"], 3.0)
    self.assertEqual(payload["ms_per_step"], 0.0065)
    self.assertEqual(payload["functions"][0]["function"], "experts")
    self.assertAlmostEqual(payload["functions"][0]["share"], 9000 / 13000)

  def test_rank_and_session_filter_isolation(self):
    rows = [
        _dispatch_row("gemv", 2, 1000, ordinal=0, session=1),
        _dispatch_row("gemv", 5, 9000, ordinal=1, session=2),
    ]
    summary = summarize_rows(rows, rank=0, session_id=1)
    self.assertEqual(summary.dispatch_count, 2)
    self.assertEqual(summary.total_dispatch_ns, 1000)

  def test_compare_accepts_dispatch_drop_and_rejects_dropped_records(self):
    baseline = summarize_rows([
        _summary_rows(2),
        _dispatch_row("scatter", 2, 5000),
        _dispatch_row("combine", 2, 5000),
    ])
    candidate = summarize_rows([
        _summary_rows(1),
        _dispatch_row("fused", 2, 8000),
    ])
    report = compare_summaries(baseline, candidate, steps=1)
    self.assertTrue(report["accepted"])
    self.assertEqual(report["dispatch_delta"], -2)
    self.assertLess(report["time_delta_pct"], 0)

    dropped = summarize_rows([
        _summary_rows(1, dropped=3),
        _dispatch_row("fused", 2, 8000),
    ])
    self.assertFalse(compare_summaries(baseline, dropped)["accepted"])


if __name__ == "__main__":
  unittest.main()
