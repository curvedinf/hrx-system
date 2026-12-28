# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100 import tune_kernel


class KernelTuningTest(unittest.TestCase):
    def setUp(self):
        self.kernels = {leg: {"test": {"spilled": False}} for leg in "AB"}
        self.samples = {
            case: [
                {
                    "identity": ["input", "device", "fingerprint", 24, 0, 0],
                    "function": "test",
                    "p50_ns": value,
                    "replay_mean_ns": value,
                }
                for value in times
            ]
            for case, times in {
                "short": [10, 4, 6, 10],
                "long": [10, 10, 10, 10],
            }.items()
        }

    def evaluate(self, weights=None):
        if weights is None:
            weights = {"short": 1, "long": 1}
        return tune_kernel.evaluate(self.samples, weights, self.kernels, 0.005)

    def test_weighted_gain_and_stable_ties(self):
        decision = self.evaluate({"short": 1, "long": 3})
        self.assertAlmostEqual(decision["score"], 2**0.25)
        self.assertTrue(decision["eligible"])
        self.assertEqual(tune_kernel.select({"z": decision, "a": decision}), "a")

    def test_one_regression_vetoes_mean_gain(self):
        self.samples["long"][1]["p50_ns"] = 11
        decision = self.evaluate()
        self.assertGreater(decision["score"], 1)
        self.assertEqual(decision["reasons"], ["long regressed"])
        self.assertEqual(tune_kernel.select({"candidate": decision}), "control")

    def test_exact_tie_keeps_control_without_a_margin(self):
        decision = tune_kernel.evaluate(
            {"long": self.samples["long"]}, {"long": 1}, self.kernels, 0
        )
        self.assertFalse(decision["eligible"])

    def test_rejects_spills(self):
        self.kernels["B"]["test"]["spilled"] = True
        self.assertFalse(self.evaluate()["eligible"])

    def test_rejects_mixed_hardware_and_incomplete_crossover(self):
        self.samples["long"][1]["identity"][2] = "other"
        with self.assertRaises(ValueError):
            self.evaluate()
        self.samples["long"].pop(1)
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_rejects_missing_or_invalid_values(self):
        for key in ["p50_ns", "replay_mean_ns"]:
            for value in [False, 0, float("nan"), float("inf")]:
                with self.subTest(key=key, value=value):
                    self.samples["short"][0][key] = value
                    with self.assertRaises(ValueError):
                        self.evaluate()
                    self.samples["short"][0][key] = 10
        with self.assertRaises(ValueError):
            self.evaluate({"short": 1})

    def test_empty_differential_check_does_not_qualify(self):
        with self.assertRaises(ValueError):
            tune_kernel.check_trials(
                {"format": "loom.test.v0", "trials": [], "trial_count": 0}
            )


if __name__ == "__main__":
    unittest.main()
