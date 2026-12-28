# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100 import compiler_attribution
from tools.mi100.compiler_attribution import AttributionError


def _pass_report():
    return {
        "invocations": [
            {
                "pass": "launch-fusion",
                "duration_ns": 120,
                "arena_used_bytes": 4096,
                "arena_reserved_bytes": 8192,
                "changed": True,
            },
            {
                "pass": "canonicalize",
                "duration_ns": 30,
                "arena_used_bytes": 1024,
                "arena_reserved_bytes": 2048,
                "changed": True,
            },
            {
                "pass": "canonicalize",
                "duration_ns": 50,
                "arena_used_bytes": 2048,
                "arena_reserved_bytes": 4096,
                "changed": False,
            },
        ]
    }


class CompilerAttributionTest(unittest.TestCase):
    def test_sums_pass_time_and_arena_and_ranks(self):
        summary = compiler_attribution.summarize_pass_report(_pass_report())
        self.assertEqual(summary["invocation_count"], 3)
        self.assertTrue(summary["timing_available"])
        self.assertEqual(summary["total_duration_ns"], 200)
        self.assertEqual(summary["total_arena_used_bytes"], 7168)
        self.assertEqual(summary["top_time_pass"], "launch-fusion")
        self.assertEqual(summary["top_memory_pass"], "launch-fusion")
        canonicalize = next(
            row for row in summary["passes"] if row["pass"] == "canonicalize"
        )
        self.assertEqual(canonicalize["invocations"], 2)
        self.assertEqual(canonicalize["changed"], 1)
        self.assertEqual(canonicalize["duration_ns"], 80)

    def test_budget_failures_are_actionable(self):
        summary = compiler_attribution.summarize_pass_report(_pass_report())
        self.assertEqual(
            compiler_attribution.check_budget(
                summary,
                max_total_ns=200,
                max_pass_ns=120,
                max_total_arena_bytes=7168,
                max_pass_arena_bytes=4096,
            ),
            [],
        )
        failures = compiler_attribution.check_budget(
            summary,
            max_total_ns=199,
            max_pass_ns=100,
            max_total_arena_bytes=7167,
            max_pass_arena_bytes=4000,
        )
        self.assertTrue(any("total-duration" in item for item in failures))
        self.assertTrue(any("launch-fusion duration" in item for item in failures))
        self.assertTrue(any("total-arena" in item for item in failures))
        self.assertTrue(any("launch-fusion arena" in item for item in failures))

    def test_instruction_mix_sums_static_and_dynamic(self):
        report = {
            "entries": {
                "rows": [
                    {
                        "static_instruction_mix": {
                            "scalar_alu_count": 2,
                            "vector_alu_count": 3,
                            "unknown_count": 1,
                            "global_load_count": 4,
                            "atomic_count": 1,
                            "memory_read_byte_count": 32,
                        },
                        "dynamic_instruction_mix": {
                            "scalar_alu_count": 10,
                            "vector_alu_count": 20,
                            "unknown_count": 2,
                            "control_count": 6,
                            "memory_read_byte_count": 64,
                        },
                    },
                    {
                        "static_instruction_mix": {
                            "scalar_alu_count": 5,
                            "vector_alu_count": 7,
                            "unknown_count": 0,
                        },
                        "dynamic_instruction_mix": None,
                    },
                ]
            }
        }
        summary = compiler_attribution.summarize_instruction_mix(report)
        self.assertEqual(summary["entry_count"], 2)
        self.assertEqual(summary["static"]["scalar_alu_count"], 7)
        self.assertEqual(summary["static"]["vector_alu_count"], 10)
        self.assertEqual(summary["static_unknown_count"], 1)
        self.assertEqual(summary["dynamic"]["scalar_alu_count"], 10)
        self.assertEqual(summary["static"]["atomic_count"], 1)
        self.assertEqual(summary["static"]["memory_read_byte_count"], 32)
        self.assertEqual(summary["dynamic"]["control_count"], 6)
        self.assertEqual(summary["dynamic"]["memory_read_byte_count"], 64)
        self.assertEqual(summary["static_known_count"], 22)
        self.assertIn(("vector_alu_count", 10), summary["top_static_classes"])
        self.assertNotIn(
            "memory_read_byte_count",
            [name for name, _ in summary["top_static_classes"]],
        )

    def test_rejects_malformed_documents(self):
        with self.assertRaises(AttributionError):
            compiler_attribution.summarize_pass_report([])
        with self.assertRaises(AttributionError):
            compiler_attribution.summarize_pass_report(
                {"invocations": [{"pass": "x", "duration_ns": -1}]}
            )
        with self.assertRaises(AttributionError):
            compiler_attribution.summarize_instruction_mix(
                {"entries": {"rows": [{"static_instruction_mix": []}]}}
            )

    def test_bootstrap_interval_is_deterministic(self):
        first = compiler_attribution.bootstrap_confidence_interval([1.0, 2.0, 3.0, 4.0])
        second = compiler_attribution.bootstrap_confidence_interval(
            [1.0, 2.0, 3.0, 4.0]
        )
        self.assertEqual(first, second)
        mean, lower, upper = first
        self.assertEqual(mean, 2.5)
        self.assertLessEqual(lower, mean)
        self.assertGreaterEqual(upper, mean)
        with self.assertRaises(AttributionError):
            compiler_attribution.bootstrap_confidence_interval([])
        with self.assertRaises(AttributionError):
            compiler_attribution.bootstrap_confidence_interval([float("nan")])


if __name__ == "__main__":
    unittest.main()
