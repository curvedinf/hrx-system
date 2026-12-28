# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import csv
import tempfile
import unittest
from pathlib import Path

from tools.mi100 import hardware_counters
from tools.mi100.hardware_counters import HardwareCounterError

_HEADER = [
    "Correlation_Id",
    "Dispatch_Id",
    "Agent_Id",
    "Queue_Id",
    "Process_Id",
    "Thread_Id",
    "Grid_Size",
    "Kernel_Id",
    "Kernel_Name",
    "Workgroup_Size",
    "LDS_Block_Size",
    "Scratch_Size",
    "VGPR_Count",
    "Accum_VGPR_Count",
    "SGPR_Count",
    "Counter_Name",
    "Counter_Value",
    "Start_Timestamp",
    "End_Timestamp",
]


def _row(dispatch, kernel, kernel_id, grid, workgroup, counter, value, start):
    return [
        dispatch,
        dispatch,
        "Agent 1",
        1,
        1,
        1,
        grid,
        kernel_id,
        kernel,
        workgroup,
        0,
        0,
        4,
        4,
        16,
        counter,
        value,
        start,
        start + 100,
    ]


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(_HEADER)
        writer.writerows(rows)


def _capture(root):
    _write(
        root / "pass_1" / "direwolf" / "1_counter_collection.csv",
        [
            _row(1, "gemv", 20, 512, 256, "FetchSize", 10, 1000),
            _row(1, "gemv", 20, 512, 256, "WriteSize", 2, 1000),
            _row(2, "tiled", 21, 256, 64, "FetchSize", 5, 2000),
            _row(2, "tiled", 21, 256, 64, "WriteSize", 1, 2000),
        ],
    )
    _write(
        root / "pass_2" / "direwolf" / "2_counter_collection.csv",
        [
            _row(1, "gemv", 20, 512, 256, "TCC_HIT_sum", 30, 3000),
            _row(1, "gemv", 20, 512, 256, "TCC_MISS_sum", 10, 3000),
            _row(1, "gemv", 20, 512, 256, "TCC_EA0_RDREQ_DRAM_sum", 4, 3000),
            _row(1, "gemv", 20, 512, 256, "TCC_EA0_WRREQ_DRAM_sum", 1, 3000),
            _row(1, "gemv", 20, 512, 256, "SQ_WAVES", 2, 3000),
            _row(2, "tiled", 21, 256, 64, "TCC_HIT_sum", 10, 4000),
            _row(2, "tiled", 21, 256, 64, "TCC_MISS_sum", 10, 4000),
            _row(2, "tiled", 21, 256, 64, "TCC_EA0_RDREQ_DRAM_sum", 2, 4000),
            _row(2, "tiled", 21, 256, 64, "TCC_EA0_WRREQ_DRAM_sum", 0, 4000),
            _row(2, "tiled", 21, 256, 64, "SQ_WAVES", 1, 4000),
        ],
    )


class HardwareCountersTest(unittest.TestCase):
    def test_joins_passes_and_aggregates_kernels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _capture(root)
            summary = hardware_counters.summarize([root])
        self.assertEqual(summary["dispatch_count"], 2)
        self.assertEqual(
            [kernel["kernel"] for kernel in summary["kernels"]], ["gemv", "tiled"]
        )
        gemv = summary["kernels"][0]
        self.assertEqual(gemv["grid_size"], 512)
        self.assertEqual(gemv["workgroup_size"], 256)
        self.assertEqual(gemv["kernel_ids"], [20])
        self.assertEqual(gemv["duration_ns"]["mean"], 100.0)
        self.assertEqual(gemv["derived"]["fetch_bytes_mean"], 10 * 1024)
        self.assertEqual(gemv["derived"]["write_bytes_mean"], 2 * 1024)
        self.assertEqual(gemv["derived"]["l2_cache_hit_rate"], 0.75)
        self.assertEqual(gemv["derived"]["dram_read_requests_mean"], 4)
        self.assertEqual(gemv["derived"]["dram_read_bytes_min_mean"], 128)
        self.assertEqual(gemv["derived"]["dram_read_bytes_max_mean"], 256)
        self.assertEqual(gemv["derived"]["waves_mean"], 2)
        self.assertAlmostEqual(summary["total"]["derived"]["l2_cache_hit_rate"], 2 / 3)

    def test_emits_counter_gate_rows_and_checks_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _capture(root)
            summary = hardware_counters.summarize([root])
        rows = hardware_counters.profile_counter_rows(summary)
        self.assertEqual(len(rows), 8)
        counters = hardware_counters.summarize_for_counter_gate(summary)
        self.assertEqual(
            counters["traffic_bytes"],
            {
                "hbm_read_bytes": 15 * 1024,
                "hbm_write_bytes": 3 * 1024,
            },
        )
        self.assertAlmostEqual(counters["cache_hit_rate"], 2 / 3)
        self.assertEqual(
            hardware_counters.check_budget(
                summary, max_hbm_bytes=18 * 1024, min_cache_hit_rate=2 / 3
            ),
            [],
        )
        failures = hardware_counters.check_budget(
            summary, max_hbm_bytes=18 * 1024 - 1, min_cache_hit_rate=0.67
        )
        self.assertEqual(len(failures), 2)

    def test_filters_kernels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _capture(root)
            summary = hardware_counters.summarize([root], kernel_regex="tiled")
        self.assertEqual([kernel["kernel"] for kernel in summary["kernels"]], ["tiled"])
        self.assertEqual(summary["dispatch_count"], 1)

    def test_rejects_metadata_disagreement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _capture(root)
            _write(
                root / "pass_2" / "direwolf" / "2_counter_collection.csv",
                [_row(1, "gemv", 20, 1024, 256, "TCC_HIT_sum", 30, 3000)],
            )
            with self.assertRaises(HardwareCounterError):
                hardware_counters.summarize([root])

    def test_rejects_malformed_values_and_missing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _capture(root)
            _write(
                root / "pass_2" / "direwolf" / "2_counter_collection.csv",
                [_row(1, "gemv", 20, 512, 256, "TCC_HIT_sum", "not-a-number", 3000)],
            )
            with self.assertRaises(HardwareCounterError):
                hardware_counters.summarize([root])
            with self.assertRaises(HardwareCounterError):
                hardware_counters.summarize([root / "missing"])


if __name__ == "__main__":
    unittest.main()
