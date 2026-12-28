# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import csv
import unittest
from pathlib import Path

from tools.mi100 import c1_timings


def table(name):
    path = Path(__file__).parent / "results" / ("2026-12-28-" + name + ".csv")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class C1TimingsTest(unittest.TestCase):
    def setUp(self):
        self.runs = table("c1")
        self.timings = table("c1-timings")

    def test_recompute_all_runs_from_rank_timings(self):
        report = c1_timings.replay(self.runs, self.timings)
        self.assertEqual(len(self.timings), 8 * len(self.runs))
        self.assertFalse(report["calibrated-frozen"]["regression"]["passed"])
        result = report["calibrated-deployment"]
        self.assertTrue(result["regression"]["passed"])
        self.assertAlmostEqual(result["candidate"]["w5_decode_tok_s"], 65.73, places=2)
        self.assertAlmostEqual(
            result["candidate"]["w5_prefill_tok_s"], 1615.96, places=2
        )

    def test_reject_incomplete_or_unbalanced_trials(self):
        with self.assertRaises(ValueError):
            c1_timings.replay(self.runs, self.timings[1:])
        with self.assertRaises(ValueError):
            c1_timings.replay(self.runs, self.timings + self.timings[:1])
        self.runs[0]["arm"] = "B"
        with self.assertRaises(ValueError):
            c1_timings.replay(self.runs, self.timings)

    def test_reject_modified_counters_or_output_digest(self):
        for field, replacement in (
            ("content_sha256", "0" * 64),
            ("prompt_ms_1", "nan"),
            ("predicted_ms_3", "-1"),
            ("cache_n", "100"),
            ("output_tokens", "4096"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = [dict(self.timings[0], **{field: replacement}), *self.timings[1:]]
                c1_timings.replay(self.runs, bad)

    def test_reject_edited_rates_and_disagreeing_timers(self):
        for k in ("w5_prefill_tok_s", "w5_decode_tok_s"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                c1_timings.replay(
                    [dict(self.runs[0], **{k: "9999"}), *self.runs[1:]], self.timings
                )
        for row in self.timings[1:4]:
            for rank in range(4):
                row[f"predicted_ms_{rank}"] = "2400"
        with self.assertRaisesRegex(ValueError, "w5_decode_tok_s"):
            c1_timings.replay(self.runs, self.timings)


if __name__ == "__main__":
    unittest.main()
