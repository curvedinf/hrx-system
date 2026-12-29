# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2 WITH LLVM-exception

import unittest

from tools.mi100 import cost_model
from tools.mi100.calibration import (
    CalibrationError,
    CalibrationObservation,
    calibrate,
    calibrate_base_coefficients,
    fit_nonnegative,
    identifiability,
    join_observations,
)

_SIZE = 256


def _kernel(function, grid, dispatches, duration_ns, *, hit=0, read=0, write=0):
    """A measured kernel with L2 counters consistent with 64-byte lines."""
    return {
        "kernel": function,
        "grid_size": grid,
        "workgroup_size": _SIZE,
        "dispatches": dispatches,
        "duration_ns": {
            "mean": duration_ns,
            "max": duration_ns,
            "min": duration_ns,
            "sum": duration_ns * dispatches,
        },
        "counters": {
            "TCC_HIT_sum": {"mean": float(hit)},
            "TCC_MISS_sum": {"mean": float(read)},
            "TCC_EA0_RDREQ_DRAM_sum": {"mean": float(read)},
            "TCC_EA0_WRREQ_DRAM_sum": {"mean": float(write)},
        },
        "derived": {"fetch_bytes_mean": read * 64.0},
    }


def _summary(kernels):
    return {"format": "loom.mi100.hardware_counters.v0", "kernels": kernels}


def _report(
    function,
    *,
    descriptors,
    read_bytes,
    write_bytes,
    barriers,
    size=_SIZE,
    dynamic=False,
):
    field = "dynamic_instruction_mix" if dynamic else "static_instruction_mix"
    return {
        "entries": {
            "rows": [
                {
                    "function": function,
                    "workload": {"workgroup_size": {"flat": size}},
                    field: {
                        "descriptor_count": descriptors,
                        "memory_read_byte_count": read_bytes,
                        "memory_write_byte_count": write_bytes,
                        "execution_barrier_count": barriers,
                    },
                }
            ]
        }
    }


def _observation(function, grid, features, duration_ns):
    return CalibrationObservation(
        function=function,
        grid_size=grid,
        dispatches=10,
        duration_ns=duration_ns,
        features=features,
        report="<memory>",
        lower_bound=True,
    )


def _independent_observations():
    """Six rows whose features span all four coefficients."""
    layout = (
        ("a", 1, (1.0, 10.0, 100.0, 1.0)),
        ("b", 2, (1.0, 20.0, 50.0, 2.0)),
        ("c", 4, (1.0, 5.0, 500.0, 1.0)),
        ("d", 8, (1.0, 40.0, 10.0, 5.0)),
        ("e", 16, (1.0, 15.0, 200.0, 3.0)),
        ("f", 32, (1.0, 30.0, 80.0, 2.0)),
    )
    keys = ("fixed", "instruction_effects", "memory_bytes", "synchronization_effects")
    return [
        _observation(
            function,
            grid,
            dict(zip(keys, features)),
            100.0 + 0.5 * features[1] + 0.25 * features[2] + 10.0 * features[3],
        )
        for function, grid, features in layout
    ]


class CalibrationTest(unittest.TestCase):
    def test_joins_by_agreeing_features_and_scales_by_the_measured_grid(self):
        summary = _summary(
            [
                _kernel("staged", 100, 10, 12000.0),
                _kernel("staged", 200, 10, 24000.0),
                _kernel("rows1", 50, 10, 8000.0),
                _kernel("tiled", 7, 10, 5000.0),
                _kernel("ghost", 9, 10, 1000.0),
            ]
        )
        reports = [
            _report("staged", descriptors=10, read_bytes=4, write_bytes=2, barriers=1),
            _report("staged", descriptors=10, read_bytes=4, write_bytes=2, barriers=1),
            _report("rows1", descriptors=5, read_bytes=1, write_bytes=1, barriers=0),
            _report("tiled", descriptors=20, read_bytes=8, write_bytes=4, barriers=2),
            _report("tiled", descriptors=30, read_bytes=9, write_bytes=1, barriers=1),
        ]
        joined, unjoined = join_observations(summary, reports)
        self.assertEqual(
            [(o.function, o.grid_size, o.dispatches) for o in joined],
            [("staged", 100, 10), ("staged", 200, 10), ("rows1", 50, 10)],
        )
        first = joined[0]
        self.assertEqual(first.duration_ns, 12000.0)
        self.assertTrue(first.lower_bound)
        # 100 workgroups of 256 workitems scale the per-workitem counts.
        self.assertEqual(
            first.features,
            {
                "fixed": 1.0,
                "instruction_effects": 10.0 * 100 * _SIZE,
                "memory_bytes": 6.0 * 100 * _SIZE,
                "synchronization_effects": 1.0 * 100 * _SIZE,
            },
        )
        self.assertEqual(joined[1].features["instruction_effects"], 10.0 * 200 * _SIZE)
        self.assertEqual(joined[2].features["synchronization_effects"], 0.0)
        self.assertEqual(
            unjoined,
            [
                {
                    "function": "tiled",
                    "grid_size": 7,
                    "reason": "ambiguous_compile_reports",
                    "reports": ["<memory>"],
                },
                {"function": "ghost", "grid_size": 9, "reason": "no_compile_report"},
            ],
        )

    def test_dynamic_mixes_are_not_lower_bounds_and_sizes_must_match(self):
        summary = _summary([_kernel("k", 4, 10, 100.0)])
        joined, unjoined = join_observations(
            summary,
            [
                _report(
                    "k",
                    descriptors=3,
                    read_bytes=1,
                    write_bytes=1,
                    barriers=1,
                    dynamic=True,
                )
            ],
        )
        self.assertEqual(len(joined), 1)
        self.assertFalse(joined[0].lower_bound)
        self.assertEqual(unjoined, [])
        # A report compiled for another workgroup size cannot be scaled.
        joined, unjoined = join_observations(
            summary,
            [
                _report(
                    "k", descriptors=3, read_bytes=1, write_bytes=1, barriers=1, size=64
                )
            ],
        )
        self.assertEqual(joined, [])
        self.assertEqual(unjoined[0]["reason"], "no_compile_report")

    def test_rejects_malformed_evidence(self):
        bare = {
            "entries": {
                "rows": [
                    {"function": "k", "workload": {"workgroup_size": {"flat": _SIZE}}}
                ]
            }
        }
        with self.assertRaisesRegex(CalibrationError, "expected an instruction mix"):
            join_observations(_summary([_kernel("k", 4, 10, 100.0)]), [bare])
        with self.assertRaisesRegex(CalibrationError, "expected positive"):
            join_observations(
                _summary([_kernel("k", 4, 10, 0.0)]),
                [_report("k", descriptors=3, read_bytes=1, write_bytes=1, barriers=1)],
            )
        with self.assertRaisesRegex(CalibrationError, "duplicate"):
            join_observations(
                _summary([_kernel("k", 4, 10, 100.0), _kernel("k", 4, 10, 100.0)]), []
            )
        with self.assertRaisesRegex(CalibrationError, "summary.kernels"):
            join_observations({"kernels": {}}, [])

    def test_identifiability_names_collinear_coefficients(self):
        # Three grids of one kernel share per-workitem counts, so every
        # non-constant column scales with the grid; a fourth kernel breaks
        # the tie only partway.
        collinear = [
            _observation(
                "staged",
                grid,
                {
                    "fixed": 1.0,
                    "instruction_effects": 10.0 * grid * _SIZE,
                    "memory_bytes": 6.0 * grid * _SIZE,
                    "synchronization_effects": grid * _SIZE,
                },
                1000.0 + grid,
            )
            for grid in (100, 200, 400)
        ]
        info = identifiability(collinear)
        self.assertFalse(info["identifiable"])
        self.assertEqual(info["rank"], 2)
        self.assertEqual(info["required_rank"], 4)
        self.assertEqual(info["identifiable_coefficients"], ["fixed_ns"])
        self.assertEqual(
            info["unidentifiable_coefficients"],
            ["instruction_ns", "memory_ns", "sync_ns"],
        )
        result = calibrate_base_coefficients(collinear)
        self.assertEqual(result["status"], "unidentifiable")
        self.assertIsNone(result["coefficients"])
        self.assertEqual(
            identifiability(_independent_observations())["identifiable"], True
        )

    def test_fits_exact_non_negative_coefficients_when_identifiable(self):
        observations = _independent_observations()
        result = calibrate_base_coefficients(observations)
        self.assertEqual(result["status"], "calibrated")
        self.assertAlmostEqual(result["coefficients"]["fixed_ns"], 100.0, places=6)
        self.assertAlmostEqual(result["coefficients"]["instruction_ns"], 0.5, places=9)
        self.assertAlmostEqual(result["coefficients"]["memory_ns"], 0.25, places=9)
        self.assertAlmostEqual(result["coefficients"]["sync_ns"], 10.0, places=6)
        self.assertLess(result["mean_absolute_error_ns"], 1e-6)
        self.assertAlmostEqual(result["r_squared"], 1.0, places=9)
        self.assertTrue(result["lower_bound_features"])
        # A negative true cost is clamped to zero rather than fitted.
        keys = (
            "fixed",
            "instruction_effects",
            "memory_bytes",
            "synchronization_effects",
        )
        negative = [
            _observation(
                o.function,
                o.grid_size,
                o.features,
                100.0
                - 0.5 * o.features[keys[1]]
                + 0.25 * o.features[keys[2]]
                + 10.0 * o.features[keys[3]],
            )
            for o in observations
        ]
        result = calibrate_base_coefficients(negative)
        self.assertEqual(result["status"], "calibrated")
        self.assertEqual(result["coefficients"]["instruction_ns"], 0.0)
        self.assertTrue(all(v >= 0.0 for v in result["coefficients"].values()))

    def test_fit_nonnegative_holds_the_zero_bound_and_skips_empty_columns(self):
        # Exactly determined with every coefficient positive.
        exact = fit_nonnegative(
            [[1.0, 1.0, 1.0], [0.0, 1.0, 2.0], [0.0, 1.0, 4.0]], [6.0, 5.0, 9.0]
        )
        self.assertEqual(exact, [3.0, 1.0, 2.0])
        # Here the unconstrained optimum wants a negative intercept; the exact
        # solution holds it at zero and fits the slope alone, since raising the
        # intercept from zero would only increase the error.
        solution = fit_nonnegative(
            [[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]], [-1.0, 1.0, 4.0]
        )
        assert solution is not None
        self.assertEqual(solution[0], 0.0)
        self.assertAlmostEqual(solution[1], 13.0 / 14.0, places=12)
        # A column of zeros cannot carry any cost.
        empty = fit_nonnegative([[1.0, 0.0], [1.0, 0.0], [2.0, 0.0]], [1.0, 1.0, 2.0])
        self.assertEqual(empty, [1.0, 0.0])
        self.assertIsNone(fit_nonnegative([], []))

    def test_calibrate_emits_a_table_with_uncalibrated_parts_named(self):
        # Five kernel families with independent per-workitem counts make the
        # base coefficients identifiable, and the L2 counters calibrate the
        # memory hierarchy from the same summary.
        def duration(grid, descriptors, memory_bytes, barriers):
            return (
                100.0
                + 0.5 * descriptors * grid * _SIZE
                + 0.25 * memory_bytes * grid * _SIZE
                + 10.0 * barriers * grid * _SIZE
            )

        layout = (
            ("a", 100, 10, 6, 0, 100, 400),
            ("b", 50, 2, 6, 0, 300, 100),
            ("c", 200, 1, 1, 2, 50, 50),
            ("d", 80, 4, 1, 0, 10, 10),
            ("e", 60, 1, 2, 0, 5, 5),
        )
        kernels = [
            _kernel(name, grid, 10, duration(grid, d, m, b), hit=hit, read=read)
            for name, grid, d, m, b, hit, read in layout
        ]
        reports = [
            _report("a", descriptors=10, read_bytes=4, write_bytes=2, barriers=0),
            _report("b", descriptors=2, read_bytes=4, write_bytes=2, barriers=0),
            _report("c", descriptors=1, read_bytes=1, write_bytes=0, barriers=2),
            _report("d", descriptors=4, read_bytes=1, write_bytes=0, barriers=0),
            _report("e", descriptors=1, read_bytes=2, write_bytes=0, barriers=0),
        ]
        result = calibrate(_summary(kernels), reports)
        base = result["base_coefficients"]
        self.assertEqual(base["status"], "calibrated")
        self.assertTrue(base["identifiability"]["identifiable"])
        coefficients = result["tuning_table"]["cost_coefficients"]
        self.assertEqual(
            cost_model.validate_cost_coefficients(coefficients), coefficients
        )
        self.assertAlmostEqual(coefficients["fixed_ns"], 100.0, places=5)
        self.assertEqual(result["memory_hierarchy"]["status"], "calibrated")
        self.assertIn("memory_hierarchy_costs", result["tuning_table"])
        self.assertIn("cache_reuse", result["tuning_table"])
        self.assertEqual(result["uncalibrated"], [])
        self.assertEqual(result["unjoined_kernels"], [])
        self.assertEqual(len(result["dispatch_frequencies"]), 5)

        # A single family leaves the base coefficients unidentifiable and the
        # table names what it could not calibrate.
        one = [
            _kernel("a", grid, 10, 100.0 + grid * 10.0, hit=10, read=grid)
            for grid in (10, 20, 40, 80)
        ]
        result = calibrate(_summary(one), reports[:1])
        self.assertEqual(result["base_coefficients"]["status"], "unidentifiable")
        self.assertIsNone(result["tuning_table"]["cost_coefficients"])
        self.assertEqual(result["uncalibrated"], ["cost_coefficients"])
        self.assertIn("memory_hierarchy_costs", result["tuning_table"])

        # Too few kernels for either model leaves every part named.
        result = calibrate(_summary(one[:2]), reports[:1])
        self.assertEqual(result["base_coefficients"]["status"], "unidentifiable")
        self.assertEqual(
            result["memory_hierarchy"]["status"], "insufficient_observations"
        )
        self.assertEqual(
            result["uncalibrated"],
            ["cost_coefficients", "memory_hierarchy_costs", "cache_reuse"],
        )
        self.assertEqual(
            result["tuning_table"],
            {"kind": "loom.mi100.kernel_tuning.calibrated", "cost_coefficients": None},
        )


if __name__ == "__main__":
    unittest.main()
