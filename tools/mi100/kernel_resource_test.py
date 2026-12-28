# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile the bitwise benchmark kernels for gfx908 without a device."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.mi100.tune_kernel import resources

# Bazel supplies runfile paths. Direct unittest discovery can use the
# same products from a local build without constructing a separate fixture.
ROOT = Path(__file__).resolve().parents[2]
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


class KernelResourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if __name__ != "__main__" and not FILES[0].is_file():
            raise unittest.SkipTest("build loom-compile or run the Bazel target")

    def compile(self, fixture):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            subprocess.run(
                [
                    FILES[0],
                    FILES[fixture],
                    "--target=amdgpu:gfx908",
                    "--compile-report=details",
                    f"--compile-report-output={path}",
                    f"--output={tmp}/kernel.hsaco",
                ],
                check=True,
            )
            report = json.loads(path.read_text())
        for name, r in resources(report).items():
            with self.subTest(name=name):
                self.assertFalse(r["spilled"])
                self.assertEqual(r["occupancy_percent"], 100)
                self.assertEqual(r["lds_bytes"], 0)
        return [row["static_instruction_mix"] for row in report["entries"]["rows"]]

    def test_state_is_not_reloaded_in_the_body(self):
        rows = self.compile(1)
        self.assertEqual(len(rows), 2)
        for mix in rows:
            self.assertEqual(mix["global_load_count"], 1)
            self.assertEqual(mix["global_store_count"], 1)
            self.assertEqual(mix["buffer_load_count"] + mix["buffer_store_count"], 0)

    def test_projection_shares_activation_bytes(self):
        (mix,) = self.compile(2)
        # The separate loops used 52 static load bytes. Both fused bodies
        # share the five activation reads, leaving 32 across global and buffer.
        self.assertLessEqual(
            mix["global_load_byte_count"] + mix["buffer_load_byte_count"], 32
        )
        self.assertEqual(mix["global_store_byte_count"], 8)

    def test_masked_reduction_uses_calibrated_factor(self):
        (mix,) = self.compile(3)
        # One 16-element main loop body and one scalar tail read.
        self.assertEqual(mix["global_load_byte_count"], 68)
        self.assertEqual(mix["global_store_byte_count"], 4)

    def test_clipped_prefix_limits_vector_control(self):
        (mix,) = self.compile(4)
        # A per-iteration compare and select used 28 vector ALU operations.
        self.assertLess(mix["vector_alu_count"], 28)
        self.assertEqual(mix["global_store_byte_count"], 4)


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit("expected loom-compile and the four benchmark sources")
    unittest.main(argv=sys.argv[:1])
