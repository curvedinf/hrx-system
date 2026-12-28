# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100.cost_model import (
    CostModelError,
    estimate_execution_cost,
    validate_cost_coefficients,
)


def _report():
    return {
        "kind": "loom.compile_report",
        "workload": {
            "workgroup_size": {"x": 64, "y": 1, "z": 1, "flat": 64},
            "workgroup_count": {"x": 2, "y": 1, "z": 1, "flat": 2},
            "dispatch_workitem_count": 128,
        },
        "entries": {
            "rows": [
                {
                    "function": "kernel",
                    "dynamic_instruction_mix": {
                        "descriptor_count": 10,
                        "memory_read_byte_count": 4,
                        "memory_write_byte_count": 2,
                        "execution_barrier_count": 1,
                    },
                    "economics": {
                        "memory": {
                            "dispatch_issued": {
                                "read_bytes": 512,
                                "write_bytes": 256,
                                "total_bytes": 768,
                            }
                        }
                    },
                }
            ]
        },
    }


_COEFFICIENTS = {
    "fixed_ns": 100.0,
    "instruction_ns": 0.5,
    "memory_ns": 0.25,
    "sync_ns": 10.0,
}


class CostModelTest(unittest.TestCase):
    def test_linear_cost_breakdown_traces_every_input(self):
        result = estimate_execution_cost(_report(), _COEFFICIENTS)
        self.assertTrue(result["available"])
        self.assertEqual(result["dispatch_workitem_count"], 128)
        self.assertEqual(
            result["inputs"],
            {
                "instruction_effects": 1280,
                "instruction_effects_per_workitem": 10,
                "memory_bytes": 768,
                "synchronization_effects": 128,
                "synchronization_effects_per_workitem": 1,
            },
        )
        self.assertEqual(
            result["breakdown_ns"],
            {
                "fixed": 100.0,
                "instruction": 640.0,
                "memory": 192.0,
                "synchronization": 1280.0,
                "total": 2212.0,
            },
        )
        self.assertEqual(result["basis"]["instruction"], "dynamic")
        self.assertEqual(result["basis"]["memory"], "economics.dispatch_issued")
        self.assertEqual(result["basis"]["measurement"], "predicted_not_measured")

    def test_missing_evidence_is_reported_instead_of_inventing_cost(self):
        report = _report()
        del report["entries"]["rows"][0]["economics"]
        del report["entries"]["rows"][0]["dynamic_instruction_mix"]
        result = estimate_execution_cost(report, _COEFFICIENTS)
        self.assertFalse(result["available"])
        self.assertIn("descriptor_count", result["missing_evidence"])
        self.assertIn("memory_byte_count", result["missing_evidence"])
        del report["workload"]["dispatch_workitem_count"]
        del report["workload"]["workgroup_size"]
        result = estimate_execution_cost(report, _COEFFICIENTS)
        self.assertIn("dispatch_workitem_count", result["missing_evidence"])

    def test_fallback_per_workitem_bytes_are_scaled_to_dispatch(self):
        report = _report()
        del report["entries"]["rows"][0]["economics"]
        result = estimate_execution_cost(report, _COEFFICIENTS)
        self.assertEqual(result["inputs"]["memory_bytes"], 6 * 128)
        self.assertEqual(result["basis"]["memory"], "dynamic_instruction_mix_bytes")

    def test_rejects_invalid_coefficients(self):
        with self.assertRaisesRegex(CostModelError, "missing sync_ns"):
            validate_cost_coefficients(
                {"fixed_ns": 1, "instruction_ns": 1, "memory_ns": 1}
            )
        with self.assertRaisesRegex(CostModelError, "non-negative"):
            validate_cost_coefficients({**_COEFFICIENTS, "memory_ns": -1})
        with self.assertRaisesRegex(CostModelError, "finite"):
            validate_cost_coefficients({**_COEFFICIENTS, "fixed_ns": float("nan")})
        with self.assertRaisesRegex(CostModelError, "out of range"):
            estimate_execution_cost(_report(), _COEFFICIENTS, entry_index=1)


if __name__ == "__main__":
    unittest.main()
