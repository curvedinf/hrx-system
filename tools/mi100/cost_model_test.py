# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100.cost_model import (
    CostModelError,
    estimate_execution_cost,
    instruction_mix_breakdown,
    occupancy_tier_breakdown,
    validate_cost_coefficients,
    validate_instruction_class_costs,
    validate_occupancy_tier_costs,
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
                        "scalar_alu_count": 2,
                        "vector_alu_count": 3,
                        "matrix_count": 1,
                        "global_memory_count": 1,
                        "local_memory_count": 1,
                        "conversion_count": 1,
                        "control_count": 1,
                        "register_move_count": 1,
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
        "residency_constraints": {
            "rows": [
                {
                    "function": "kernel",
                    "name": "amdgpu.vgpr",
                    "independent_tier": 5,
                    "limiting": False,
                },
                {
                    "function": "kernel",
                    "name": "amdgpu.agpr",
                    "independent_tier": 10,
                    "limiting": False,
                },
                {
                    "function": "kernel",
                    "name": "amdgpu.lds",
                    "independent_tier": 1,
                    "limiting": True,
                },
            ]
        },
    }


_COEFFICIENTS = {
    "fixed_ns": 100.0,
    "instruction_ns": 0.5,
    "memory_ns": 0.25,
    "sync_ns": 10.0,
}

_CLASS_COSTS = {
    "scalar_alu": 1.0,
    "vector_alu": 2.0,
    "matrix": 10.0,
    "memory": 5.0,
    "conversion": 1.0,
    "control": 1.0,
    "register_move": 0.5,
    "other": 0.25,
}

_OCCUPANCY_COSTS = {
    "amdgpu.vgpr": [10.0, 8.0, 6.0, 4.0, 2.0],
    "amdgpu.agpr": [0.0] * 10,
    "amdgpu.lds": [100.0, 50.0, 25.0],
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

    def test_instruction_class_costs_weight_the_mix(self):
        entry = _report()["entries"]["rows"][0]
        breakdown = instruction_mix_breakdown(entry, _CLASS_COSTS)
        self.assertEqual(breakdown["basis"], "dynamic_instruction_mix")
        self.assertEqual(
            breakdown["counts"],
            {
                "scalar_alu": 2,
                "vector_alu": 3,
                "matrix": 1,
                "memory": 2,
                "conversion": 1,
                "control": 1,
                "register_move": 1,
                "other": 0,
            },
        )
        self.assertEqual(breakdown["total_ns"], 2 + 6 + 10 + 10 + 1 + 1 + 0.5)
        result = estimate_execution_cost(
            _report(), _COEFFICIENTS, instruction_class_costs=_CLASS_COSTS
        )
        self.assertTrue(result["available"])
        self.assertEqual(
            result["breakdown_ns"]["instruction"],
            breakdown["total_ns"] * result["dispatch_workitem_count"],
        )
        self.assertEqual(
            result["basis"]["instruction"], "dynamic_instruction_mix_class_weighted"
        )
        self.assertEqual(result["instruction_class_breakdown"], breakdown)
        self.assertEqual(result["instruction_class_costs"], _CLASS_COSTS)

    def test_instruction_class_costs_are_optional_and_validated(self):
        result = estimate_execution_cost(_report(), _COEFFICIENTS)
        self.assertNotIn("instruction_class_breakdown", result)
        self.assertIsNone(result["instruction_class_costs"])
        self.assertEqual(result["basis"]["instruction"], "dynamic")
        with self.assertRaisesRegex(CostModelError, "missing matrix"):
            validate_instruction_class_costs(
                {key: value for key, value in _CLASS_COSTS.items() if key != "matrix"}
            )
        with self.assertRaisesRegex(CostModelError, "non-negative"):
            validate_instruction_class_costs({**_CLASS_COSTS, "memory": -1.0})
        with self.assertRaisesRegex(CostModelError, "expected object"):
            instruction_mix_breakdown(_report()["entries"]["rows"][0], None)


if __name__ == "__main__":
    unittest.main()

    def test_occupancy_tier_costs_are_optional_and_traced(self):
        entry = _report()["entries"]["rows"][0]
        breakdown = occupancy_tier_breakdown(_report(), entry, _OCCUPANCY_COSTS)
        self.assertEqual(
            breakdown["constraints"],
            [
                {
                    "resource": "amdgpu.vgpr",
                    "tier": 5,
                    "limiting": False,
                    "cost_ns": 2.0,
                },
                {
                    "resource": "amdgpu.agpr",
                    "tier": 10,
                    "limiting": False,
                    "cost_ns": 0.0,
                },
                {
                    "resource": "amdgpu.lds",
                    "tier": 1,
                    "limiting": True,
                    "cost_ns": 100.0,
                },
            ],
        )
        self.assertEqual(breakdown["total_ns"], 102.0)
        self.assertEqual(breakdown["uncosted_resources"], [])
        result = estimate_execution_cost(
            _report(), _COEFFICIENTS, occupancy_tier_costs=_OCCUPANCY_COSTS
        )
        self.assertTrue(result["available"])
        self.assertEqual(result["breakdown_ns"]["occupancy"], 102.0)
        self.assertEqual(result["occupancy_tier_breakdown"], breakdown)
        flat = estimate_execution_cost(_report(), _COEFFICIENTS)
        self.assertNotIn("occupancy", flat["breakdown_ns"])
        with self.assertRaisesRegex(CostModelError, "non-empty array"):
            validate_occupancy_tier_costs({"amdgpu.vgpr": []})
        with self.assertRaisesRegex(CostModelError, "non-negative"):
            validate_occupancy_tier_costs({"amdgpu.vgpr": [-1.0]})

    def test_missing_residency_constraints_are_reported(self):
        report = _report()
        del report["residency_constraints"]
        result = estimate_execution_cost(
            report, _COEFFICIENTS, occupancy_tier_costs=_OCCUPANCY_COSTS
        )
        self.assertFalse(result["available"])
        self.assertIn("occupancy_tiers", result["missing_evidence"])
