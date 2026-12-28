# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100 import counter_gate
from tools.mi100.counter_gate import CounterError


def _rows():
    return [
        {"row": "other", "value": 1},
        {
            "row": "profile_counter",
            "counter": {
                "counter_summary": [
                    {"name": "dram_read_bytes", "value": 100},
                    {"name": "dram_write_bytes", "value": 50},
                    {"name": "l2_cache_hit", "value": 30},
                    {"name": "l2_cache_miss", "value": 10},
                    {"name": "sq_waves", "value": 7},
                ],
                "counter_group": [{"samples": [{"hbm_read_bytes": 25}]}],
            },
        },
    ]


class CounterGateTest(unittest.TestCase):
    def test_sums_traffic_and_cache_events(self):
        summary = counter_gate.summarize_counters(_rows())
        self.assertEqual(summary["row_count"], 2)
        self.assertEqual(summary["counter_row_count"], 1)
        self.assertEqual(
            summary["traffic_bytes"],
            {
                "dram_read_bytes": 100,
                "dram_write_bytes": 50,
                "hbm_read_bytes": 25,
            },
        )
        self.assertEqual(summary["cache_hit_rate"], 0.75)
        self.assertEqual(summary["uncategorized"], [("sq_waves", 7)])

    def test_budget_failures(self):
        summary = counter_gate.summarize_counters(_rows())
        self.assertEqual(
            counter_gate.check_counter_budget(
                summary, max_dram_bytes=175, min_cache_hit_rate=0.75
            ),
            [],
        )
        failures = counter_gate.check_counter_budget(
            summary, max_dram_bytes=174, min_cache_hit_rate=0.76
        )
        self.assertEqual(len(failures), 2)
        self.assertTrue(any("dram-traffic" in item for item in failures))
        self.assertTrue(any("cache-hit-rate" in item for item in failures))

    def test_empty_and_malformed(self):
        summary = counter_gate.summarize_counters([])
        self.assertEqual(summary["cache_hit_rate"], 0.0)
        with self.assertRaises(CounterError):
            counter_gate.summarize_counters([[]])
        with self.assertRaises(CounterError):
            counter_gate.summarize_counters([{"row": "profile_counter", "counter": []}])


if __name__ == "__main__":
    unittest.main()
