# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import csv
import tempfile
import unittest
from pathlib import Path

from tools.mi100 import reference_coverage


def _write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


class ReferenceCoverageTest(unittest.TestCase):
    def test_passes_when_every_family_has_reference_and_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for family in reference_coverage.FAMILIES:
                reference = root / family.reference
                reference.parent.mkdir(parents=True, exist_ok=True)
                reference.write_text("reference")
                _write(
                    root / family.results,
                    family.columns,
                    [tuple(range(len(family.columns)))],
                )
            report = reference_coverage.check_coverage(root)
        self.assertTrue(report["passed"])
        self.assertEqual(report["family_count"], len(reference_coverage.FAMILIES))
        self.assertEqual(
            report["passed_family_count"], len(reference_coverage.FAMILIES)
        )

    def test_reports_missing_and_malformed_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            family = reference_coverage.FAMILIES[0]
            _write(
                root / family.results,
                family.columns[:-1],
                [tuple(range(len(family.columns) - 1))],
            )
            report = reference_coverage.check_coverage(root)
        self.assertFalse(report["passed"])
        row = report["families"][0]
        self.assertFalse(row["passed"])
        self.assertTrue(any("missing reference" in f for f in row["failures"]))
        self.assertTrue(any("missing columns" in f for f in row["failures"]))

    def test_rejects_empty_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            family = reference_coverage.FAMILIES[0]
            reference = root / family.reference
            reference.parent.mkdir(parents=True, exist_ok=True)
            reference.write_text("reference")
            _write(root / family.results, family.columns, [])
            report = reference_coverage.check_coverage(root)
        self.assertFalse(report["passed"])
        self.assertIn("no measurement rows", report["families"][0]["failures"])


if __name__ == "__main__":
    unittest.main()
