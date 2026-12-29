# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.mi100 import served_gate, track_qualification


def _config(root: Path, tracks):
    return {
        "tracks": [
            {
                "name": name,
                "package": package,
                "profile": str(root / f"{name}-profile.json"),
                "baselines": [str(root / f"{name}-baseline.json")],
            }
            for name, package in tracks
        ]
    }


def _write(path: Path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


class TrackQualificationTest(unittest.TestCase):
    def test_aggregates_passing_and_failing_tracks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("a", "b"):
                _write(root / f"{name}-profile.json", {})
                _write(root / f"{name}-baseline.json", {})
            config = _config(root, [("a", "pkg-a"), ("b", "pkg-b")])
            results = {
                "pkg-a": {
                    "passed": True,
                    "selected": "off",
                    "goal_progress": {"passed": True},
                    "regression": {"passed": True},
                },
                "pkg-b": {
                    "passed": False,
                    "selected": "both",
                    "goal_progress": {"passed": False},
                    "regression": {"passed": False},
                },
            }
            with mock.patch.object(
                served_gate,
                "evaluate",
                side_effect=lambda profile, package, baselines, **kwargs: results[
                    package
                ],
            ):
                report = track_qualification.evaluate_tracks(config)
        self.assertEqual(report["track_count"], 2)
        self.assertEqual(report["passed_track_count"], 1)
        self.assertFalse(report["passed"])
        self.assertFalse(report["target_met"])
        self.assertTrue(report["tracks"][0]["passed"])
        self.assertFalse(report["tracks"][1]["passed"])

    def test_all_tracks_must_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("a", "b"):
                _write(root / f"{name}-profile.json", {})
                _write(root / f"{name}-baseline.json", {})
            config = _config(root, [("a", "pkg-a"), ("b", "pkg-b")])
            result = {
                "passed": True,
                "selected": "off",
                "goal_progress": {"passed": True},
                "regression": {"passed": True},
            }
            with mock.patch.object(served_gate, "evaluate", return_value=result):
                report = track_qualification.evaluate_tracks(config)
        self.assertTrue(report["passed"])
        self.assertTrue(report["target_met"])
        self.assertEqual(report["passed_track_count"], 2)

    def test_records_evaluation_errors_and_rejects_bad_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write(root / "a-profile.json", {})
            _write(root / "a-baseline.json", {})
            config = _config(root, [("a", "pkg-a")])
            with mock.patch.object(
                served_gate, "evaluate", side_effect=ValueError("bad evidence")
            ):
                report = track_qualification.evaluate_tracks(config)
            self.assertFalse(report["passed"])
            self.assertIn("bad evidence", report["tracks"][0]["error"])
            with self.assertRaises(track_qualification.TrackQualificationError):
                track_qualification.evaluate_tracks({"tracks": []})


if __name__ == "__main__":
    unittest.main()
