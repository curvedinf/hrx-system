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
    lookup_l2_hit_rate,
    occupancy_tier_breakdown,
    synchronization_breakdown,
    validate_cache_reuse,
    validate_cost_coefficients,
    validate_instruction_class_costs,
    validate_memory_hierarchy_costs,
    validate_occupancy_tier_costs,
    validate_synchronization_kind_costs,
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

# Barriers and wait actions priced apart; LDS waits override the drain default.
_SYNC_KIND_COSTS = {
    "execution_barrier": 10.0,
    "actions": {"full_drain": 2.0, "partial_wait": 0.5},
    "counters": {"lds": {"full_drain": 3.0, "partial_wait": 0.8}},
}


def _sync_report():
    """Adds a wait plan and per-counter wait rows to the base report."""
    report = _report()
    report["entries"]["rows"][0]["wait_plan"] = {
        "action_count": 5,
        "full_drain_count": 2,
        "partial_wait_count": 3,
    }
    report["wait_reason_summary_rows"] = {
        "rows": [
            {
                "function": "kernel",
                "counter": "vmem_load",
                "reason": "amdgpu.ssa_use",
                "summary": {
                    "action_count": 3,
                    "full_drain_count": 0,
                    "partial_wait_count": 3,
                },
            },
            {
                "function": "kernel",
                "counter": "lds",
                "reason": "amdgpu.ssa_use",
                "summary": {
                    "action_count": 2,
                    "full_drain_count": 2,
                    "partial_wait_count": 0,
                },
            },
            {
                "function": "other",
                "counter": "smem",
                "reason": "amdgpu.barrier",
                "summary": {
                    "action_count": 9,
                    "full_drain_count": 9,
                    "partial_wait_count": 0,
                },
            },
        ]
    }
    return report


# A cache level that is cheaper than DRAM per byte.
_HIERARCHY_COSTS = {
    "line_bytes": 64,
    "levels": {"l2_hit": {"byte_ns": 0.1}, "dram": {"byte_ns": 0.5}},
}

# Measured reuse for one grid of "kernel", a family default and a global
# default, in falling order of specificity.
_REUSE = {
    "default_l2_hit_rate": 0.1,
    "function_defaults": {"kernel": 0.25},
    "rows": [{"function": "kernel", "grid_size": 3, "l2_hit_rate": 0.5}],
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

    def test_memory_hierarchy_prefers_the_most_specific_reuse(self):
        report = _report()
        # No row for grid 2, so the kernel family default applies: 128 of the
        # 512 read bytes hit L2 at 0.1 ns/B and 384 + 256 write bytes reach
        # DRAM at 0.5 ns/B.
        result = estimate_execution_cost(
            report,
            _COEFFICIENTS,
            memory_hierarchy_costs=_HIERARCHY_COSTS,
            cache_reuse=_REUSE,
        )
        self.assertTrue(result["available"])
        breakdown = result["memory_hierarchy_breakdown"]
        self.assertEqual(breakdown["reuse_basis"], "function_default")
        self.assertEqual(breakdown["grid_size"], 2)
        self.assertAlmostEqual(breakdown["l2_hit_rate"], 0.25)
        self.assertAlmostEqual(breakdown["levels"]["l2_hit"]["bytes"], 128.0)
        self.assertAlmostEqual(breakdown["levels"]["dram"]["bytes"], 640.0)
        self.assertAlmostEqual(breakdown["levels"]["dram"]["read_bytes"], 384.0)
        self.assertAlmostEqual(result["breakdown_ns"]["memory"], 12.8 + 320.0)
        self.assertEqual(
            result["basis"]["memory"], "economics.dispatch_issued+memory_hierarchy"
        )
        self.assertEqual(
            result["basis"]["memory_hierarchy"],
            {
                "l2_hit_rate": 0.25,
                "reuse_basis": "function_default",
                "levels_separated": True,
            },
        )
        self.assertEqual(result["memory_hierarchy_costs"], _HIERARCHY_COSTS)
        self.assertEqual(result["cache_reuse"]["rows"], _REUSE["rows"])

        # An exact grid row outranks the family default.
        report["workload"]["workgroup_count"]["flat"] = 3
        result = estimate_execution_cost(
            report,
            _COEFFICIENTS,
            memory_hierarchy_costs=_HIERARCHY_COSTS,
            cache_reuse=_REUSE,
        )
        self.assertEqual(result["memory_hierarchy_breakdown"]["reuse_basis"], "row")
        self.assertEqual(result["memory_hierarchy_breakdown"]["grid_size"], 3)
        self.assertAlmostEqual(result["breakdown_ns"]["memory"], 25.6 + 256.0)

        # An entry-level workload outranks the report-level one, as in
        # captured Q8 reports that record the shape only at the top level.
        report = _report()
        report["entries"]["rows"][0]["workload"] = {
            "workgroup_size": {"flat": 64},
            "workgroup_count": {"flat": 3},
        }
        result = estimate_execution_cost(
            report,
            _COEFFICIENTS,
            memory_hierarchy_costs=_HIERARCHY_COSTS,
            cache_reuse=_REUSE,
        )
        self.assertEqual(result["memory_hierarchy_breakdown"]["reuse_basis"], "row")

        # An unmeasured kernel inherits the global default.
        report = _report()
        report["entries"]["rows"][0]["function"] = "stranger"
        result = estimate_execution_cost(
            report,
            _COEFFICIENTS,
            memory_hierarchy_costs=_HIERARCHY_COSTS,
            cache_reuse=_REUSE,
        )
        self.assertEqual(result["memory_hierarchy_breakdown"]["reuse_basis"], "default")
        self.assertAlmostEqual(result["breakdown_ns"]["memory"], 5.12 + 358.4)

        # Without the tables the flat memory coefficient still applies.
        flat = estimate_execution_cost(report, _COEFFICIENTS)
        self.assertEqual(flat["breakdown_ns"]["memory"], 192.0)
        self.assertNotIn("memory_hierarchy_breakdown", flat)
        self.assertIsNone(flat["memory_hierarchy_costs"])
        self.assertIsNone(flat["cache_reuse"])

    def test_memory_hierarchy_needs_a_read_write_split(self):
        hierarchy = {
            "memory_hierarchy_costs": _HIERARCHY_COSTS,
            "cache_reuse": _REUSE,
        }
        report = _report()
        report["entries"]["rows"][0]["economics"]["memory"]["dispatch_issued"] = {
            "total_bytes": 768
        }
        result = estimate_execution_cost(report, _COEFFICIENTS, **hierarchy)
        self.assertFalse(result["available"])
        self.assertIn("memory_read_write_split", result["missing_evidence"])
        self.assertIn("memory_hierarchy_costs", result)
        # Per-workitem mixes carry the split and scale it by the dispatch:
        # (4 read + 2 write) * 128 workitems with the family default rate.
        report = _report()
        del report["entries"]["rows"][0]["economics"]
        result = estimate_execution_cost(report, _COEFFICIENTS, **hierarchy)
        self.assertTrue(result["available"])
        self.assertEqual(
            result["basis"]["memory"],
            "dynamic_instruction_mix_bytes+memory_hierarchy",
        )
        self.assertAlmostEqual(result["breakdown_ns"]["memory"], 12.8 + 320.0)

    def test_memory_hierarchy_tables_are_validated(self):
        with self.assertRaisesRegex(CostModelError, "must not exceed"):
            validate_memory_hierarchy_costs(
                {"levels": {"l2_hit": {"byte_ns": 1.0}, "dram": {"byte_ns": 0.5}}}
            )
        with self.assertRaisesRegex(CostModelError, "non-negative"):
            validate_memory_hierarchy_costs(
                {"levels": {"l2_hit": {"byte_ns": -1.0}, "dram": {"byte_ns": 0.5}}}
            )
        with self.assertRaisesRegex(CostModelError, "positive number"):
            validate_memory_hierarchy_costs(
                {
                    "levels": {"l2_hit": {"byte_ns": 0.1}, "dram": {"byte_ns": 0.5}},
                    "line_bytes": 0,
                }
            )
        with self.assertRaisesRegex(CostModelError, r"\[0, 1\]"):
            validate_cache_reuse(
                {"rows": [{"function": "k", "grid_size": 2, "l2_hit_rate": 1.5}]}
            )
        with self.assertRaisesRegex(CostModelError, "duplicate"):
            validate_cache_reuse(
                {
                    "rows": [
                        {"function": "k", "grid_size": 2, "l2_hit_rate": 0.5},
                        {"function": "k", "grid_size": 2, "l2_hit_rate": 0.5},
                    ]
                }
            )
        with self.assertRaisesRegex(CostModelError, "positive integer"):
            validate_cache_reuse(
                {"rows": [{"function": "k", "grid_size": 0, "l2_hit_rate": 0.5}]}
            )
        self.assertAlmostEqual(lookup_l2_hit_rate(_REUSE, "kernel", 3)[0], 0.5)
        self.assertEqual(
            lookup_l2_hit_rate(_REUSE, "kernel", None), (0.25, "function_default")
        )
        self.assertEqual(lookup_l2_hit_rate(_REUSE, None, 3), (0.1, "default"))
        with self.assertRaisesRegex(CostModelError, "expected object"):
            lookup_l2_hit_rate(None, "kernel", 3)

    def test_synchronization_kinds_price_barriers_and_each_wait_counter(self):
        # One barrier per workitem at 10 ns, three vmem partial waits at 0.5 ns
        # and two LDS drains at the counter override of 3 ns, all over 128
        # workitems. The "other" function's row is not this entry's.
        result = estimate_execution_cost(
            _sync_report(), _COEFFICIENTS, synchronization_kind_costs=_SYNC_KIND_COSTS
        )
        self.assertTrue(result["available"])
        breakdown = result["synchronization_breakdown"]
        self.assertTrue(breakdown["available"])
        self.assertEqual(
            breakdown["execution_barrier"],
            {"count": 1, "cost_ns": 1280.0, "basis": "dynamic"},
        )
        self.assertEqual(
            breakdown["wait_actions"],
            [
                {
                    "counter": "vmem_load",
                    "reason": "amdgpu.ssa_use",
                    "full_drain": 0,
                    "partial_wait": 3,
                    "cost_ns": 192.0,
                    "basis": "wait_reason_summary_rows",
                },
                {
                    "counter": "lds",
                    "reason": "amdgpu.ssa_use",
                    "full_drain": 2,
                    "partial_wait": 0,
                    "cost_ns": 768.0,
                    "basis": "wait_reason_summary_rows",
                },
            ],
        )
        self.assertEqual(breakdown["wait_action_cost_ns"], 960.0)
        self.assertEqual(breakdown["uncosted_actions"], [])
        self.assertEqual(breakdown["total_ns"], 2240.0)
        self.assertEqual(result["breakdown_ns"]["synchronization"], 2240.0)
        self.assertEqual(
            result["basis"]["synchronization"],
            "dynamic+wait_reason_summary_rows_kind_weighted",
        )
        self.assertEqual(
            result["basis"]["synchronization_kinds"],
            {"wait_actions": "wait_reason_summary_rows", "uncosted_action_count": 0},
        )
        self.assertEqual(result["synchronization_kind_costs"], _SYNC_KIND_COSTS)
        # Without the table the flat coefficient still applies.
        flat = estimate_execution_cost(_sync_report(), _COEFFICIENTS)
        self.assertEqual(flat["breakdown_ns"]["synchronization"], 1280.0)
        self.assertNotIn("synchronization_breakdown", flat)
        self.assertIsNone(flat["synchronization_kind_costs"])

    def test_synchronization_kinds_fall_back_and_list_uncosted_actions(self):
        report = _sync_report()
        del report["wait_reason_summary_rows"]
        # No per-counter rows: the wait plan's two drains and three partial
        # waits use the kind defaults.
        result = estimate_execution_cost(
            report, _COEFFICIENTS, synchronization_kind_costs=_SYNC_KIND_COSTS
        )
        breakdown = result["synchronization_breakdown"]
        self.assertEqual(breakdown["basis"]["wait_actions"], "wait_plan")
        self.assertEqual(
            breakdown["wait_actions"],
            [
                {
                    "counter": None,
                    "reason": None,
                    "full_drain": 2,
                    "partial_wait": 3,
                    "cost_ns": 704.0,
                    "basis": "wait_plan",
                }
            ],
        )
        self.assertEqual(result["breakdown_ns"]["synchronization"], 1280.0 + 704.0)
        self.assertEqual(
            result["basis"]["synchronization"], "dynamic+wait_plan_kind_weighted"
        )

        # A table without a drain default leaves every drain explicitly uncosted,
        # and an action that is neither drain nor wait is reported as "other".
        report["entries"]["rows"][0]["wait_plan"]["action_count"] = 6
        result = estimate_execution_cost(
            report,
            _COEFFICIENTS,
            synchronization_kind_costs={
                "execution_barrier": 10.0,
                "actions": {"partial_wait": 0.5},
            },
        )
        breakdown = result["synchronization_breakdown"]
        self.assertEqual(breakdown["wait_action_cost_ns"], 192.0)
        self.assertEqual(
            breakdown["uncosted_actions"],
            [
                {"counter": None, "reason": None, "kind": "full_drain", "count": 2},
                {"counter": None, "reason": None, "kind": "other", "count": 1},
            ],
        )
        self.assertEqual(
            result["basis"]["synchronization_kinds"]["uncosted_action_count"], 2
        )
        # A counter override applies only to the kinds it lists; the LDS drain
        # falls through to the kind default.
        report = _sync_report()
        result = estimate_execution_cost(
            report,
            _COEFFICIENTS,
            synchronization_kind_costs={
                "execution_barrier": 10.0,
                "actions": {"full_drain": 2.0, "partial_wait": 0.5},
                "counters": {"lds": {"partial_wait": 0.8}},
            },
        )
        self.assertEqual(
            result["synchronization_breakdown"]["wait_actions"][1]["cost_ns"], 512.0
        )

    def test_synchronization_kinds_need_barriers_and_a_wait_plan(self):
        report = _sync_report()
        del report["entries"]["rows"][0]["wait_plan"]
        result = estimate_execution_cost(
            report, _COEFFICIENTS, synchronization_kind_costs=_SYNC_KIND_COSTS
        )
        self.assertFalse(result["available"])
        self.assertEqual(result["missing_evidence"], ["wait_plan"])
        self.assertIn("synchronization_kind_costs", result)

        report = _sync_report()
        del report["entries"]["rows"][0]["dynamic_instruction_mix"][
            "execution_barrier_count"
        ]
        result = estimate_execution_cost(
            report, _COEFFICIENTS, synchronization_kind_costs=_SYNC_KIND_COSTS
        )
        self.assertFalse(result["available"])
        self.assertEqual(result["missing_evidence"], ["execution_barrier_count"])

        with self.assertRaisesRegex(CostModelError, "expected object"):
            synchronization_breakdown(
                _sync_report(), _report()["entries"]["rows"][0], None, workitems=128
            )
        malformed = _sync_report()
        del malformed["wait_reason_summary_rows"]["rows"][0]["summary"][
            "partial_wait_count"
        ]
        with self.assertRaisesRegex(CostModelError, "partial_wait_count"):
            estimate_execution_cost(
                malformed, _COEFFICIENTS, synchronization_kind_costs=_SYNC_KIND_COSTS
            )

    def test_synchronization_kind_costs_are_validated(self):
        with self.assertRaisesRegex(CostModelError, "missing execution_barrier"):
            validate_synchronization_kind_costs({"actions": {"full_drain": 1.0}})
        with self.assertRaisesRegex(CostModelError, "unknown action kind"):
            validate_synchronization_kind_costs(
                {"execution_barrier": 1.0, "actions": {"drain": 1.0}}
            )
        with self.assertRaisesRegex(CostModelError, "unknown action kind"):
            validate_synchronization_kind_costs(
                {
                    "execution_barrier": 1.0,
                    "counters": {"lds": {"wait": 1.0}},
                }
            )
        with self.assertRaisesRegex(CostModelError, "non-negative"):
            validate_synchronization_kind_costs({"execution_barrier": -1.0})
        with self.assertRaisesRegex(CostModelError, "expected object"):
            validate_synchronization_kind_costs(
                {"execution_barrier": 1.0, "counters": {"lds": 1.0}}
            )
        with self.assertRaisesRegex(CostModelError, "counter names"):
            validate_synchronization_kind_costs(
                {"execution_barrier": 1.0, "counters": {"": {"full_drain": 1.0}}}
            )
        self.assertIsNone(validate_synchronization_kind_costs(None))
        self.assertEqual(
            validate_synchronization_kind_costs(_SYNC_KIND_COSTS),
            {
                "execution_barrier": 10.0,
                "actions": {"full_drain": 2.0, "partial_wait": 0.5},
                "counters": {"lds": {"full_drain": 3.0, "partial_wait": 0.8}},
            },
        )


if __name__ == "__main__":
    unittest.main()
