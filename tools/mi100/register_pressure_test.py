# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100 import register_pressure
from tools.mi100.register_pressure import (
    RegisterPressureError,
    RegisterReportError,
)


def _observations():
    return [
        {"register_class": "amdgpu.vgpr", "predicted_peak": 10, "final_count": 12},
        {"register_class": "amdgpu.vgpr", "predicted_peak": 20, "final_count": 22},
        {"register_class": "amdgpu.vgpr", "predicted_peak": 30, "final_count": 32},
        {"register_class": "amdgpu.sgpr", "predicted_peak": 8, "final_count": 8},
        {"register_class": "amdgpu.sgpr", "predicted_peak": 16, "final_count": 18},
    ]


def _report():
    return {
        "entries": {
            "rows": [
                {
                    "target_resources": {
                        "scalar": {
                            "register_class": "amdgpu.sgpr",
                            "final": {"register_count": 34},
                            "scheduled_pressure": {"peak_live_units": 39},
                        },
                        "vector": {
                            "register_class": "amdgpu.vgpr",
                            "final": {"register_count": 45},
                            "scheduled_pressure": {"peak_live_units": 45},
                        },
                    }
                }
            ]
        }
    }


class RegisterPressureTest(unittest.TestCase):
    def test_calibrates_and_predicts_linear_models(self):
        model = register_pressure.calibrate_register_pressure(_observations())
        vgpr = model["amdgpu.vgpr"]
        self.assertAlmostEqual(vgpr["slope"], 1.0)
        self.assertAlmostEqual(vgpr["intercept"], 2.0)
        self.assertEqual(vgpr["observation_count"], 3)
        prediction = register_pressure.predict_register_pressure(
            model, "amdgpu.vgpr", 40
        )
        self.assertEqual(prediction["predicted_final"], 42)
        evaluation = register_pressure.evaluate_register_pressure(
            model, _observations()
        )
        self.assertEqual(
            evaluation["classes"]["amdgpu.vgpr"]["mean_absolute_error"], 0.0
        )
        self.assertEqual(
            evaluation["classes"]["amdgpu.sgpr"]["mean_absolute_error"], 0.0
        )

    def test_rejects_constant_peak_and_insufficient_observations(self):
        with self.assertRaisesRegex(RegisterPressureError, "constant predicted peak"):
            register_pressure.calibrate_register_pressure(
                [
                    {"register_class": "x", "predicted_peak": 5, "final_count": 5},
                    {"register_class": "x", "predicted_peak": 5, "final_count": 6},
                ]
            )
        with self.assertRaisesRegex(RegisterPressureError, "at least two observations"):
            register_pressure.calibrate_register_pressure(
                [{"register_class": "x", "predicted_peak": 5, "final_count": 5}]
            )

    def test_extracts_observations_from_report(self):
        observations = register_pressure.extract_observations(_report())
        self.assertEqual(
            observations,
            [
                {
                    "register_class": "amdgpu.sgpr",
                    "predicted_peak": 39,
                    "final_count": 34,
                },
                {
                    "register_class": "amdgpu.vgpr",
                    "predicted_peak": 45,
                    "final_count": 45,
                },
            ],
        )

    def test_rejects_malformed_report_and_unknown_class(self):
        with self.assertRaises(RegisterReportError):
            register_pressure.extract_observations([])
        model = register_pressure.calibrate_register_pressure(_observations())
        with self.assertRaisesRegex(RegisterPressureError, "no model"):
            register_pressure.predict_register_pressure(model, "missing", 10)


if __name__ == "__main__":
    unittest.main()
