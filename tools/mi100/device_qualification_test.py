# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.mi100 import device_qualification


def _result(passed=True, trials=2):
    return {
        "format": "loom.test.v0",
        "trial_count": trials,
        "failed_trial_count": 0 if passed else 1,
        "failed_sample_count": 0,
        "skipped_case_count": 0,
        "skipped_scenario_count": 0,
        "planning_issue_count": 0,
        "xfail_count": 0,
        "xpass_count": 0,
        "xfail_mismatch_count": 0,
        "trials": [
            {
                "passed": passed,
                "expectations": {
                    "expectation_count": 1,
                    "passed_count": 1 if passed else 0,
                },
            }
            for _ in range(trials)
        ],
    }


def _completed(result, returncode=0):
    return subprocess.CompletedProcess(
        args=[], returncode=returncode, stdout=json.dumps(result), stderr=""
    )


class DeviceQualificationTest(unittest.TestCase):
    def test_report_counts_passing_fixtures_and_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "first.loom"
            second = root / "second.loom"
            first.write_text("first")
            second.write_text("second")
            tool = root / "loom-test"
            tool.write_text("tool")
            calls = []

            def runner(command, **kwargs):
                calls.append(command)
                return _completed(_result())

            report = device_qualification.build_report(
                tool,
                [first, second],
                device="amdgpu",
                target="amdgpu:gfx908",
                timeout=10,
                runner=runner,
            )
        self.assertTrue(report["passed"])
        self.assertEqual(report["summary"]["fixture_count"], 2)
        self.assertEqual(report["summary"]["passed_fixture_count"], 2)
        self.assertEqual(report["summary"]["trial_count"], 4)
        self.assertEqual(report["summary"]["passed_trial_count"], 4)
        self.assertEqual(len(calls), 2)
        self.assertIn("--device=amdgpu", calls[0])
        self.assertIn("--target=amdgpu:gfx908", calls[0])

    def test_report_rejects_failed_trials_and_bad_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = root / "bad.loom"
            fixture.write_text("bad")
            tool = root / "loom-test"
            tool.write_text("tool")
            results = iter([_completed(_result(passed=False)), _completed({})])
            report = device_qualification.build_report(
                tool,
                [fixture],
                device="amdgpu",
                target="amdgpu:gfx908",
                timeout=10,
                runner=lambda command, **kwargs: next(results),
            )
        self.assertFalse(report["passed"])
        self.assertEqual(report["summary"]["passed_fixture_count"], 0)
        self.assertTrue(report["fixtures"][0]["failures"])

    def test_requires_at_least_one_fixture(self):
        with self.assertRaises(device_qualification.DeviceQualificationError):
            device_qualification.build_report(
                Path("tool"),
                [],
                device="amdgpu",
                target="amdgpu:gfx908",
                timeout=10,
                runner=lambda command, **kwargs: _completed(_result()),
            )


if __name__ == "__main__":
    unittest.main()
