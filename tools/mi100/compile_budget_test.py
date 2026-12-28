# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Enforce compile-time and memory budgets on real gfx908 compilations."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.mi100 import compiler_attribution

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = (
    "state_execution",
    "shared_projection",
    "masked_rows",
    "masked_prefix",
)
FILES = (
    sys.argv[1:]
    if __name__ == "__main__"
    else [
        ROOT / "bazel-bin/loom/src/loom/tools/loom-compile/loom-compile",
        ROOT / "loom/src/loom/transforms/kernel/test/state_execution.loom",
        ROOT / "loom/src/loom/transforms/scf/test/shared_projection.loom",
        ROOT / "loom/src/loom/transforms/scf/test/masked_rows.loom",
        ROOT / "loom/src/loom/transforms/scf/test/masked_prefix.loom",
    ]
)

# The arena ceilings are deterministic and leave roughly two times the current
# high-water mark for intentional growth. The duration ceilings are deliberately
# loose: they catch runaway passes and hangs without failing on a slow or busy
# machine. Update a ceiling with the change that justifies it.
BUDGETS = {
    fixture: {
        "max_total_ns": 5_000_000_000,
        "max_pass_ns": 2_000_000_000,
        "max_total_arena_bytes": 48 * 1024,
        "max_pass_arena_bytes": 16 * 1024,
    }
    for fixture in FIXTURES
}
COMPILE_TIMEOUT_SECONDS = 60


class CompileBudgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if __name__ != "__main__" and not Path(FILES[0]).is_file():
            raise unittest.SkipTest("build loom-compile or run the Bazel target")
        cls.loom_compile = Path(FILES[0])
        cls.sources = {Path(path).stem: Path(path) for path in FILES[1:]}

    def compile(self, fixture):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "pass-report.json"
            result = subprocess.run(
                [
                    str(self.loom_compile),
                    str(self.sources[fixture]),
                    "--target=amdgpu:gfx908",
                    f"--output={tmp}/kernel.hsaco",
                    "--pass-report=json",
                    f"--pass-report-output={report_path}",
                ],
                capture_output=True,
                text=True,
                timeout=COMPILE_TIMEOUT_SECONDS,
            )
            self.assertEqual(
                result.returncode,
                0,
                f"{fixture} compile failed:\n{result.stderr}",
            )
            return json.loads(report_path.read_text())

    def test_compile_stays_within_time_and_memory_budget(self):
        for fixture in FIXTURES:
            with self.subTest(fixture=fixture):
                document = self.compile(fixture)
                summary = compiler_attribution.summarize_pass_report(document)
                self.assertGreater(summary["invocation_count"], 0)
                failures = compiler_attribution.check_budget(
                    summary, **BUDGETS[fixture]
                )
                self.assertEqual(
                    failures,
                    [],
                    f"{fixture} exceeded its compile budget: "
                    f"duration={summary['total_duration_ns']}ns "
                    f"arena={summary['total_arena_used_bytes']}B",
                )


if __name__ == "__main__":
    if len(sys.argv) != len(FIXTURES) + 2:
        raise SystemExit("expected loom-compile and the four benchmark sources")
    unittest.main(argv=sys.argv[:1])
