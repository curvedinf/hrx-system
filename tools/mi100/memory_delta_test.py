# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100.memory_delta import (
    MemoryDeltaError,
    compare_memory,
    report_memory_estimates,
    summarize_memory_counters,
)


def _report(total_read, total_write, *, fusion=None):
    return {
        "kind": "loom.compile_report",
        "entries": {
            "rows": [
                {
                    "function": "kernel",
                    "economics": {
                        "memory": {
                            "dispatch_issued": {
                                "read_bytes": total_read,
                                "write_bytes": total_write,
                                "total_bytes": total_read + total_write,
                            }
                        }
                    },
                }
            ]
        },
        "fusion": {"rows": fusion or []},
    }


def _counter_rows(read_bytes, write_bytes, hits, misses):
    return [
        {
            "row": "profile_counter",
            "counter": {
                "counter_summary": [
                    {"name": "dram_read_bytes", "value": read_bytes},
                    {"name": "dram_write_bytes", "value": write_bytes},
                    {"name": "l2_cache_hit", "value": hits},
                    {"name": "l2_cache_miss", "value": misses},
                ]
            },
        }
    ]


class MemoryDeltaTest(unittest.TestCase):
    def test_extracts_issued_bytes_and_logical_fusion_savings(self):
        estimates = report_memory_estimates(
            _report(
                300,
                100,
                fusion=[
                    {
                        "fused": True,
                        "potential_load_bytes_saved": 128,
                        "forwarded_bytes": 16,
                        "elided_store_count": 1,
                    },
                    {
                        "fused": False,
                        "potential_load_bytes_saved": 999,
                        "forwarded_bytes": 99,
                        "elided_store_count": 9,
                    },
                ],
            )
        )
        self.assertEqual(
            estimates["dispatch_totals"],
            {
                "complete": True,
                "entry_count": 1,
                "missing_entries": [],
                "read_bytes": 300,
                "write_bytes": 100,
                "total_bytes": 400,
            },
        )
        self.assertEqual(
            estimates["fusion_savings"],
            {
                "fused_row_count": 1,
                "potential_load_bytes_saved": 128,
                "forwarded_bytes": 16,
                "elided_store_count": 1,
            },
        )

    def test_missing_dispatch_economics_stays_unavailable(self):
        report = _report(0, 0)
        del report["entries"]["rows"][0]["economics"]
        estimates = report_memory_estimates(report)
        self.assertFalse(estimates["dispatch_totals"]["complete"])
        self.assertEqual(estimates["dispatch_totals"]["missing_entries"], ["kernel"])
        self.assertIsNone(estimates["dispatch_totals"]["total_bytes"])

    def test_compares_estimates_and_observed_counter_deltas(self):
        baseline = _report(1000, 500)
        candidate = _report(
            700,
            300,
            fusion=[
                {
                    "fused": True,
                    "potential_load_bytes_saved": 64,
                    "forwarded_bytes": 8,
                    "elided_store_count": 1,
                }
            ],
        )
        baseline_counters = summarize_memory_counters(_counter_rows(100, 50, 30, 10))
        candidate_counters = summarize_memory_counters(_counter_rows(60, 30, 40, 5))
        self.assertEqual(baseline_counters["total_traffic_bytes"], 150)
        self.assertEqual(candidate_counters["total_traffic_bytes"], 90)
        result = compare_memory(
            baseline,
            candidate,
            baseline_counters=baseline_counters,
            candidate_counters=candidate_counters,
        )
        self.assertEqual(result["estimated_saved_bytes"], 500)
        observed = result["observed"]
        self.assertEqual(observed["observed_saved_bytes"], 60)
        self.assertEqual(observed["estimate_minus_observed_saved_bytes"], 440)
        self.assertIn("different measurement bases", observed["comparison_caveat"])
        self.assertAlmostEqual(observed["cache_hit_rate_delta"], 40 / 45 - 30 / 40)
        self.assertEqual(
            observed["traffic_by_counter"],
            [
                {
                    "counter": "dram_read_bytes",
                    "baseline_bytes": 100,
                    "candidate_bytes": 60,
                    "delta_bytes": -40,
                },
                {
                    "counter": "dram_write_bytes",
                    "baseline_bytes": 50,
                    "candidate_bytes": 30,
                    "delta_bytes": -20,
                },
            ],
        )

    def test_inconsistent_totals_and_negative_counts_are_rejected(self):
        report = _report(10, 5)
        report["entries"]["rows"][0]["economics"]["memory"]["dispatch_issued"][
            "total_bytes"
        ] = 99
        with self.assertRaisesRegex(MemoryDeltaError, "does not match"):
            report_memory_estimates(report)
        report = _report(-1, 5)
        with self.assertRaisesRegex(MemoryDeltaError, "non-negative"):
            report_memory_estimates(report)
        report = _report(
            10,
            5,
            fusion=[{"fused": True, "potential_load_bytes_saved": -4}],
        )
        with self.assertRaisesRegex(MemoryDeltaError, "non-negative"):
            report_memory_estimates(report)


if __name__ == "__main__":
    unittest.main()
