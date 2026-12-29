# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2 WITH LLVM-exception

import unittest

from tools.mi100 import cost_model
from tools.mi100.cost_model import CostModelError
from tools.mi100.execution_frequency import (
    DispatchFrequency,
    ExecutionFrequencyError,
    extract_dispatch_frequencies,
    frequency_weighted_decisions,
    measured_costs,
)


def _summary(kernels):
    return {
        "format": "loom.mi100.hardware_counters.v0",
        "dispatch_count": sum(kernel["dispatches"] for kernel in kernels),
        "kernels": kernels,
    }


def _kernel(function, grid, dispatches, duration_ns):
    return {
        "kernel": function,
        "grid_size": grid,
        "workgroup_size": 256,
        "dispatches": dispatches,
        "duration_ns": {
            "mean": duration_ns,
            "max": duration_ns,
            "min": duration_ns,
            "sum": duration_ns * dispatches,
        },
    }


def _frequency(function, grid, dispatches, duration_ns):
    return DispatchFrequency(function, grid, dispatches, duration_ns)


class ExecutionFrequencyTest(unittest.TestCase):
    def test_extracts_measured_frequencies(self):
        summary = _summary(
            [
                _kernel("llm.tiled", 196608, 13328, 17452.5),
                _kernel("llm.staged", 786432, 6664, 69198.0),
            ]
        )
        frequencies = extract_dispatch_frequencies(summary)
        self.assertEqual(
            frequencies,
            [
                _frequency("llm.tiled", 196608, 13328, 17452.5),
                _frequency("llm.staged", 786432, 6664, 69198.0),
            ],
        )
        self.assertEqual(
            measured_costs(frequencies),
            [
                {
                    "function": "llm.tiled",
                    "grid_size": 196608,
                    "cost_ns": 17452.5,
                    "basis": "measured_duration_mean",
                },
                {
                    "function": "llm.staged",
                    "grid_size": 786432,
                    "cost_ns": 69198.0,
                    "basis": "measured_duration_mean",
                },
            ],
        )

    def test_rejects_malformed_frequencies(self):
        with self.assertRaisesRegex(ExecutionFrequencyError, "duplicate"):
            extract_dispatch_frequencies(
                _summary(
                    [
                        _kernel("k", 64, 10, 5.0),
                        _kernel("k", 64, 10, 5.0),
                    ]
                )
            )
        with self.assertRaisesRegex(ExecutionFrequencyError, "dispatches"):
            extract_dispatch_frequencies(_summary([_kernel("k", 64, 0, 5.0)]))
        with self.assertRaisesRegex(ExecutionFrequencyError, "grid_size"):
            extract_dispatch_frequencies(_summary([_kernel("k", 0, 10, 5.0)]))
        with self.assertRaisesRegex(ExecutionFrequencyError, "duration_ns.mean"):
            extract_dispatch_frequencies(_summary([_kernel("k", 64, 10, -1.0)]))
        with self.assertRaisesRegex(ExecutionFrequencyError, "summary.kernels"):
            extract_dispatch_frequencies({"kernels": {}})
        with self.assertRaisesRegex(ExecutionFrequencyError, "kernel"):
            extract_dispatch_frequencies(_summary([_kernel("", 64, 10, 5.0)]))

    def test_weights_costs_by_dispatch_count_and_reports_rank_changes(self):
        # B is slower per dispatch, but A runs ten times as often and costs
        # twice as much per step.
        frequencies = [
            _frequency("A", 64, 100, 10.0),
            _frequency("B", 64, 10, 50.0),
        ]
        result = frequency_weighted_decisions(measured_costs(frequencies), frequencies)
        self.assertEqual(result["weighted_count"], 2)
        self.assertEqual(result["total_step_ns"], 1500.0)
        self.assertEqual(result["measured_total_step_ns"], 1500.0)
        self.assertEqual(result["weighted_share_of_measured"], 1.0)
        rows = {row["function"]: row for row in result["rows"]}
        self.assertEqual(rows["A"]["step_ns"], 1000.0)
        self.assertAlmostEqual(rows["A"]["share"], 2.0 / 3.0)
        self.assertEqual(rows["A"]["per_dispatch_rank"], 2)
        self.assertEqual(rows["A"]["step_rank"], 1)
        self.assertEqual(rows["B"]["step_ns"], 500.0)
        self.assertAlmostEqual(rows["B"]["share"], 1.0 / 3.0)
        self.assertEqual(rows["B"]["per_dispatch_rank"], 1)
        self.assertEqual(rows["B"]["step_rank"], 2)
        self.assertEqual(
            result["ranking"],
            [{"function": "A", "grid_size": 64}, {"function": "B", "grid_size": 64}],
        )
        self.assertEqual(
            result["per_dispatch_ranking"],
            [{"function": "B", "grid_size": 64}, {"function": "A", "grid_size": 64}],
        )
        self.assertEqual(
            result["rank_changes"],
            [
                {
                    "function": "A",
                    "grid_size": 64,
                    "per_dispatch_rank": 2,
                    "step_rank": 1,
                },
                {
                    "function": "B",
                    "grid_size": 64,
                    "per_dispatch_rank": 1,
                    "step_rank": 2,
                },
            ],
        )
        self.assertEqual(result["unweighted_frequencies"], [])
        self.assertEqual(result["unjoined_costs"], [])

    def test_joins_conservatively_and_lists_every_unjoined_row(self):
        frequencies = [
            _frequency("kernel", 2, 30, 4.0),
            _frequency("kernel", 4, 20, 6.0),
            _frequency("solo", 8, 10, 1.0),
            _frequency("multi", 16, 5, 2.0),
            _frequency("multi", 32, 7, 3.0),
        ]
        costs = [
            # An exact grid joins exactly that frequency.
            {
                "function": "kernel",
                "grid_size": 2,
                "cost_ns": 8.0,
                "basis": "predicted",
            },
            # A cost without a grid joins a function with a single grid.
            {"function": "solo", "cost_ns": 1.0, "basis": "predicted"},
            # A cost without a grid for a function with several grids is ambiguous.
            {"function": "multi", "cost_ns": 2.5, "basis": "predicted"},
            {"function": "kernel", "grid_size": 9, "cost_ns": 1.0},
            {"function": "ghost", "cost_ns": 1.0},
            # A frequency can be weighted only once.
            {"function": "kernel", "grid_size": 2, "cost_ns": 9.0},
        ]
        result = frequency_weighted_decisions(costs, frequencies)
        self.assertEqual(result["weighted_count"], 2)
        self.assertEqual(
            [
                (row["function"], row["grid_size"], row["step_ns"])
                for row in result["rows"]
            ],
            [("kernel", 2, 240.0), ("solo", 8, 10.0)],
        )
        reasons = {
            (row["function"], row.get("grid_size")): row["reason"]
            for row in result["unjoined_costs"]
        }
        self.assertEqual(
            reasons,
            {
                ("multi", None): "ambiguous_frequency_grids",
                ("kernel", 9): "no_frequency_for_grid",
                ("ghost", None): "no_frequency",
                ("kernel", 2): "frequency_already_weighted",
            },
        )
        ambiguous = next(
            row for row in result["unjoined_costs"] if row["function"] == "multi"
        )
        self.assertEqual(ambiguous["grid_sizes"], [16, 32])
        self.assertEqual(
            [
                (row["function"], row["grid_size"])
                for row in result["unweighted_frequencies"]
            ],
            [("kernel", 4), ("multi", 16), ("multi", 32)],
        )
        # Measured step time covers every frequency, so the share of the two
        # weighted rows is honest even though their costs are predictions.
        self.assertEqual(
            result["measured_total_step_ns"],
            30 * 4.0 + 20 * 6.0 + 10 * 1.0 + 5 * 2.0 + 7 * 3.0,
        )
        self.assertEqual(result["measured_step_ns_of_weighted"], 30 * 4.0 + 10 * 1.0)
        self.assertAlmostEqual(result["weighted_share_of_measured"], 130.0 / 281.0)
        self.assertEqual(result["rank_changes"], [])

    def test_cost_model_reports_the_frequency_weighted_cost(self):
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
        flat = cost_model.estimate_execution_cost(report, coefficients)
        self.assertNotIn("execution_count", flat)
        self.assertNotIn("frequency_weighted_ns", flat)
        self.assertNotIn("execution_frequency", flat["basis"])

        weighted = cost_model.estimate_execution_cost(
            report, coefficients, execution_count=32
        )
        self.assertEqual(weighted["execution_count"], 32)
        self.assertEqual(
            weighted["frequency_weighted_ns"], weighted["breakdown_ns"]["total"] * 32
        )
        self.assertEqual(
            weighted["breakdown_ns"]["total"], flat["breakdown_ns"]["total"]
        )
        self.assertEqual(
            weighted["basis"]["execution_frequency"],
            {"count": 32, "source": "supplied_dispatch_count"},
        )
        for invalid in (0, -1, True, 2.5, "32"):
            with self.assertRaisesRegex(CostModelError, "execution_count"):
                cost_model.estimate_execution_cost(
                    report, coefficients, execution_count=invalid
                )

        # The per-dispatch prediction joins a measured frequency through the
        # entry's function and static grid.
        grid_size = cost_model._entry_grid_size(report, report["entries"]["rows"][0])
        result = frequency_weighted_decisions(
            [
                {
                    "function": "kernel",
                    "grid_size": grid_size,
                    "cost_ns": weighted["breakdown_ns"]["total"],
                    "basis": "cost_model_predicted",
                }
            ],
            [_frequency("kernel", 2, 32, 1900.0)],
        )
        self.assertEqual(result["weighted_count"], 1)
        self.assertEqual(
            result["rows"][0]["step_ns"], flat["breakdown_ns"]["total"] * 32
        )
        self.assertEqual(result["rows"][0]["cost_basis"], "cost_model_predicted")

    def test_rejects_malformed_cost_rows(self):
        frequencies = [_frequency("kernel", 2, 10, 1.0)]
        with self.assertRaisesRegex(ExecutionFrequencyError, "costs: expected array"):
            frequency_weighted_decisions({"function": "kernel"}, frequencies)
        with self.assertRaisesRegex(ExecutionFrequencyError, "cost_ns"):
            frequency_weighted_decisions(
                [{"function": "kernel", "cost_ns": -1.0}], frequencies
            )
        with self.assertRaisesRegex(ExecutionFrequencyError, "grid_size"):
            frequency_weighted_decisions(
                [{"function": "kernel", "grid_size": 0, "cost_ns": 1.0}], frequencies
            )
        with self.assertRaisesRegex(ExecutionFrequencyError, "duplicate"):
            frequency_weighted_decisions([], [frequencies[0], frequencies[0]])


if __name__ == "__main__":
    unittest.main()
