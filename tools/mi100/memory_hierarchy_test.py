# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2 WITH LLVM-exception

import unittest

from tools.mi100 import cost_model
from tools.mi100.memory_hierarchy import (
    HierarchyObservation,
    MemoryHierarchyError,
    build_cost_tables,
    calibrate_memory_hierarchy,
    evaluate_memory_hierarchy,
    extract_observations,
    predict_memory_hierarchy,
)

_LINE = 64.0


def _kernel(
    name,
    grid,
    *,
    hit_requests,
    read_requests,
    duration_ns,
    write_requests=0,
    miss_requests=None,
    fetch_bytes=None,
):
    """Builds a hardware-summary kernel whose counters agree on 64-byte lines."""
    if fetch_bytes is None:
        fetch_bytes = read_requests * _LINE
    counters = {
        "TCC_HIT_sum": {"mean": float(hit_requests)},
        "TCC_MISS_sum": {
            "mean": float(read_requests if miss_requests is None else miss_requests)
        },
        "TCC_EA0_RDREQ_DRAM_sum": {"mean": float(read_requests)},
    }
    if write_requests:
        counters["TCC_EA0_WRREQ_DRAM_sum"] = {"mean": float(write_requests)}
    return {
        "kernel": name,
        "grid_size": grid,
        "workgroup_size": 256,
        "dispatches": 10,
        "counters": counters,
        "derived": {"fetch_bytes_mean": float(fetch_bytes)},
        "duration_ns": {
            "mean": float(duration_ns),
            "max": float(duration_ns),
            "min": float(duration_ns),
            "sum": 10.0 * duration_ns,
        },
    }


def _summary(kernels):
    return {
        "format": "loom.mi100.hardware_counters.v0",
        "dispatch_count": 10 * len(kernels),
        "kernels": kernels,
        "sources": [],
        "total": {},
    }


def _observation(
    kernel,
    grid,
    *,
    l2_hit_bytes,
    dram_read_bytes,
    dram_write_bytes=0.0,
    duration_ns,
):
    return HierarchyObservation(
        kernel=kernel,
        grid_size=grid,
        workgroup_size=256,
        dispatch_count=10,
        l2_hit_bytes=l2_hit_bytes,
        dram_read_bytes=dram_read_bytes,
        dram_write_bytes=dram_write_bytes,
        duration_ns=duration_ns,
    )


def _separated_observations():
    """Six rows whose durations follow fixed + 0.5 * hit + 2.0 * dram exactly."""
    layout = (
        ("a", 64, 1000.0, 4000.0, 0.0),
        ("a", 128, 3000.0, 2000.0, 100.0),
        ("b", 256, 0.0, 5000.0, 0.0),
        ("b", 512, 5000.0, 500.0, 200.0),
        ("c", 1024, 1500.0, 1500.0, 50.0),
        ("c", 2048, 2500.0, 9000.0, 300.0),
    )
    return [
        _observation(
            kernel,
            grid,
            l2_hit_bytes=hit,
            dram_read_bytes=read,
            dram_write_bytes=write,
            duration_ns=1000.0 + 0.5 * hit + 2.0 * (read + write),
        )
        for kernel, grid, hit, read, write in layout
    ]


class MemoryHierarchyTest(unittest.TestCase):
    def test_extracts_level_bytes_from_counters(self):
        summary = _summary(
            [
                _kernel(
                    "llm.gemv",
                    196608,
                    hit_requests=1000,
                    read_requests=4000,
                    write_requests=50,
                    duration_ns=5000.0,
                ),
                _kernel(
                    "llm.gemv_rows",
                    6144,
                    hit_requests=750,
                    read_requests=250,
                    duration_ns=800.0,
                ),
            ]
        )
        observations = extract_observations(summary)
        self.assertEqual(len(observations), 2)
        first, second = observations
        self.assertEqual(first.kernel, "llm.gemv")
        self.assertEqual(first.grid_size, 196608)
        self.assertEqual(first.workgroup_size, 256)
        self.assertEqual(first.dispatch_count, 10)
        self.assertEqual(first.l2_hit_bytes, 64000.0)
        self.assertEqual(first.dram_read_bytes, 256000.0)
        self.assertEqual(first.dram_write_bytes, 3200.0)
        self.assertAlmostEqual(first.l2_hit_rate, 0.2)
        self.assertEqual(first.duration_ns, 5000.0)
        # A kernel that never writes has no DRAM write counter at all.
        self.assertEqual(second.dram_write_bytes, 0.0)
        self.assertEqual(second.dram_bytes, 16000.0)
        self.assertAlmostEqual(second.l2_hit_rate, 0.75)

    def test_rejects_inconsistent_line_accounting(self):
        with self.assertRaisesRegex(MemoryHierarchyError, "--line-bytes"):
            extract_observations(
                _summary(
                    [
                        _kernel(
                            "k",
                            1,
                            hit_requests=10,
                            read_requests=4000,
                            duration_ns=1.0,
                            fetch_bytes=4000 * 32.0,
                        )
                    ]
                )
            )
        with self.assertRaisesRegex(MemoryHierarchyError, "must reach DRAM"):
            extract_observations(
                _summary(
                    [
                        _kernel(
                            "k",
                            1,
                            hit_requests=10,
                            read_requests=4000,
                            miss_requests=3000,
                            duration_ns=1.0,
                        )
                    ]
                )
            )
        with self.assertRaisesRegex(MemoryHierarchyError, "summary.kernels"):
            extract_observations({"kernels": {}})
        with self.assertRaisesRegex(MemoryHierarchyError, "duration_ns.mean"):
            extract_observations(
                _summary(
                    [_kernel("k", 1, hit_requests=1, read_requests=1, duration_ns=0.0)]
                )
            )

    def test_free_fit_recovers_separated_levels(self):
        observations = _separated_observations()
        model = calibrate_memory_hierarchy(observations)
        self.assertEqual(model["active_constraints"], [])
        self.assertTrue(model["levels_separated"])
        self.assertAlmostEqual(model["fixed_ns"], 1000.0, places=6)
        self.assertAlmostEqual(model["levels"]["l2_hit"]["byte_ns"], 0.5, places=9)
        self.assertAlmostEqual(model["levels"]["dram"]["byte_ns"], 2.0, places=9)
        self.assertAlmostEqual(model["levels"]["dram"]["bytes_per_ns"], 0.5)
        evaluation = evaluate_memory_hierarchy(model, observations)
        self.assertLess(evaluation["mean_absolute_error_ns"], 1e-6)
        self.assertLess(evaluation["max_absolute_error_ns"], 1e-6)
        self.assertAlmostEqual(evaluation["r_squared"], 1.0, places=12)
        self.assertEqual(len(evaluation["rows"]), 6)
        self.assertAlmostEqual(
            predict_memory_hierarchy(model, l2_hit_bytes=100.0, dram_bytes=1000.0),
            1000.0 + 50.0 + 2000.0,
        )
        with self.assertRaises(MemoryHierarchyError):
            predict_memory_hierarchy(model, l2_hit_bytes=-1.0, dram_bytes=1000.0)

    def test_constrained_fit_refuses_a_slower_cache_level(self):
        # The measured pattern prefers a cache level that costs more than DRAM
        # per byte, which no real hierarchy allows.
        layout = (
            ("a", 64, 1000.0, 4000.0),
            ("a", 128, 3000.0, 2000.0),
            ("b", 256, 5000.0, 500.0),
            ("b", 512, 200.0, 9000.0),
            ("c", 1024, 1500.0, 1500.0),
            ("c", 2048, 4000.0, 1000.0),
        )
        observations = [
            _observation(
                kernel,
                grid,
                l2_hit_bytes=hit,
                dram_read_bytes=read,
                duration_ns=1000.0 + 1.2 * hit + 1.0 * read,
            )
            for kernel, grid, hit, read in layout
        ]
        model = calibrate_memory_hierarchy(observations)
        l2_cost = model["levels"]["l2_hit"]["byte_ns"]
        dram_cost = model["levels"]["dram"]["byte_ns"]
        self.assertGreaterEqual(l2_cost, 0.0)
        self.assertGreaterEqual(dram_cost, 0.0)
        self.assertLessEqual(l2_cost, dram_cost)
        self.assertEqual(model["active_constraints"], ["l2_hit_byte_ns = dram_byte_ns"])
        self.assertFalse(model["levels_separated"])
        self.assertAlmostEqual(l2_cost, dram_cost)
        # The constrained fit is still a close description of the data.
        evaluation = evaluate_memory_hierarchy(model, observations)
        self.assertLess(evaluation["max_absolute_error_ns"], 1000.0)

    def test_degenerate_hit_column_falls_back_to_dram_only(self):
        observations = [
            _observation(
                "k",
                2**index,
                l2_hit_bytes=0.0,
                dram_read_bytes=1000.0 * (index + 1),
                duration_ns=500.0 + 0.25 * 1000.0 * (index + 1),
            )
            for index in range(5)
        ]
        model = calibrate_memory_hierarchy(observations)
        self.assertEqual(model["active_constraints"], ["l2_hit_byte_ns = 0"])
        self.assertEqual(model["levels"]["l2_hit"]["byte_ns"], 0.0)
        self.assertIsNone(model["levels"]["l2_hit"]["bytes_per_ns"])
        self.assertAlmostEqual(model["levels"]["dram"]["byte_ns"], 0.25, places=12)
        self.assertAlmostEqual(model["fixed_ns"], 500.0, places=9)
        self.assertFalse(model["levels_separated"])

    def test_rejects_insufficient_or_malformed_observations(self):
        with self.assertRaisesRegex(MemoryHierarchyError, "at least 4"):
            calibrate_memory_hierarchy(_separated_observations()[:3])
        with self.assertRaisesRegex(MemoryHierarchyError, "expected hierarchy"):
            calibrate_memory_hierarchy([{"kernel": "k"}] * 4)

    def test_zero_traffic_collapses_to_a_fixed_cost(self):
        # Nothing reached L2 or DRAM, so only a fixed term can explain time.
        observations = [
            _observation(
                "k",
                2**index,
                l2_hit_bytes=0.0,
                dram_read_bytes=0.0,
                duration_ns=400.0 + 100.0 * index,
            )
            for index in range(5)
        ]
        model = calibrate_memory_hierarchy(observations)
        self.assertEqual(
            model["active_constraints"], ["l2_hit_byte_ns = 0, dram_byte_ns = 0"]
        )
        self.assertAlmostEqual(model["fixed_ns"], 600.0)
        self.assertEqual(model["levels"]["l2_hit"]["byte_ns"], 0.0)
        self.assertEqual(model["levels"]["dram"]["byte_ns"], 0.0)
        self.assertIsNone(model["levels"]["dram"]["bytes_per_ns"])
        self.assertFalse(model["levels_separated"])

    def test_cost_tables_feed_the_execution_cost_model(self):
        layout = (
            ("kernel", 2, 1000.0, 1000.0),
            ("kernel", 4, 0.0, 2000.0),
            ("other", 8, 3000.0, 0.0),
            ("other", 16, 2000.0, 500.0),
        )
        observations = [
            _observation(
                kernel,
                grid,
                l2_hit_bytes=hit,
                dram_read_bytes=read,
                duration_ns=100.0 + 0.1 * hit + 0.5 * read,
            )
            for kernel, grid, hit, read in layout
        ]
        model = calibrate_memory_hierarchy(observations)
        self.assertTrue(model["levels_separated"])
        tables = build_cost_tables(model, observations)
        hierarchy_costs = tables["memory_hierarchy_costs"]
        self.assertEqual(hierarchy_costs["line_bytes"], 64.0)
        self.assertEqual(set(hierarchy_costs["levels"]), {"l2_hit", "dram"})
        self.assertAlmostEqual(hierarchy_costs["levels"]["l2_hit"]["byte_ns"], 0.1)
        self.assertAlmostEqual(hierarchy_costs["levels"]["dram"]["byte_ns"], 0.5)
        reuse = tables["cache_reuse"]
        self.assertEqual(
            [(row["function"], row["grid_size"]) for row in reuse["rows"]],
            [("kernel", 2), ("kernel", 4), ("other", 8), ("other", 16)],
        )
        self.assertAlmostEqual(reuse["rows"][0]["l2_hit_rate"], 0.5)
        self.assertEqual(reuse["rows"][1]["basis"], "measured")
        # 2000 served bytes at 0.5 then 2000 at 0.0.
        self.assertAlmostEqual(reuse["function_defaults"]["kernel"], 0.25)
        # 3000 of 3000 served, then 2000 of 2500 served.
        self.assertAlmostEqual(reuse["function_defaults"]["other"], 10.0 / 11.0)
        # 6000 hit bytes of 9500 served across every row.
        self.assertAlmostEqual(reuse["default_l2_hit_rate"], 12.0 / 19.0)

        report = {
            "workload": {
                "workgroup_size": {"flat": 64},
                "workgroup_count": {"flat": 2},
                "dispatch_workitem_count": 128,
            },
            "entries": {
                "rows": [
                    {
                        "function": "kernel",
                        "workload": {
                            "workgroup_size": {"flat": 64},
                            "workgroup_count": {"flat": 2},
                        },
                        "dynamic_instruction_mix": {
                            "descriptor_count": 10,
                            "execution_barrier_count": 1,
                        },
                        "economics": {
                            "memory": {
                                "dispatch_issued": {
                                    "read_bytes": 512,
                                    "write_bytes": 256,
                                }
                            }
                        },
                    }
                ]
            },
        }
        coefficients = {
            "fixed_ns": 100.0,
            "instruction_ns": 0.5,
            "memory_ns": 0.25,
            "sync_ns": 10.0,
        }
        result = cost_model.estimate_execution_cost(
            report,
            coefficients,
            memory_hierarchy_costs=tables["memory_hierarchy_costs"],
            cache_reuse=tables["cache_reuse"],
        )
        self.assertTrue(result["available"])
        breakdown = result["memory_hierarchy_breakdown"]
        self.assertEqual(breakdown["reuse_basis"], "row")
        self.assertEqual(breakdown["grid_size"], 2)
        self.assertAlmostEqual(breakdown["l2_hit_rate"], 0.5)
        self.assertAlmostEqual(breakdown["levels"]["l2_hit"]["bytes"], 256.0)
        self.assertAlmostEqual(breakdown["levels"]["l2_hit"]["cost_ns"], 25.6)
        self.assertAlmostEqual(breakdown["levels"]["dram"]["bytes"], 512.0)
        self.assertAlmostEqual(breakdown["levels"]["dram"]["cost_ns"], 256.0)
        self.assertAlmostEqual(breakdown["total_ns"], 281.6)
        self.assertTrue(breakdown["levels_separated"])
        # 512 reads split evenly; 256 of reads plus all 256 writes reach DRAM.
        self.assertAlmostEqual(result["breakdown_ns"]["memory"], 281.6)
        self.assertAlmostEqual(
            result["breakdown_ns"]["total"], 100.0 + 640.0 + 281.6 + 1280.0
        )
        self.assertEqual(
            result["basis"]["memory"], "economics.dispatch_issued+memory_hierarchy"
        )


if __name__ == "__main__":
    unittest.main()
