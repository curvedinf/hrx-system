# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Tests for the extracted int8-aiter code objects and their records.

No GPU takes part: the checked-in bytes are read, not compiled, and tied to
their record, their declaration and their stamping.
"""

import hashlib
import json
import re
import unittest
from pathlib import Path

from python.runfiles import runfiles

from tools.mi100 import aiter_code_object

TESTDATA = "tools/mi100/testdata/aiter"
KERNEL_TEST = "loom/src/loom/transforms/kernel/test"


class ExtractedKernelTest(unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.record = json.loads(self._read(f"{TESTDATA}/rms_norm_g128_fp32.json"))
        self.code_object = self._read(f"{TESTDATA}/rms_norm_g128_fp32.hsaco")
        self.facts = aiter_code_object.metadata_arguments(self.code_object)
        self.module = self._read(f"{KERNEL_TEST}/extern_aiter_norm.loom").decode()

    def _read(self, path):
        # The code objects and the scenario lie in other packages.
        located = runfiles.Create().Rlocation(f"_main/{path}")
        self.assertIsNotNone(located, path)
        return Path(located).read_bytes()

    def testBytesMatchTheRecordedDigest(self):
        self.assertEqual(
            hashlib.sha256(self.code_object).hexdigest(), self.record["sha256"]
        )

    def testRecordDescribesTheCodeObject(self):
        self.assertEqual(self.record["recipe"], aiter_code_object.RECIPE)
        self.assertEqual(self.record["kernel"], self.facts["name"])
        self.assertEqual(self.record["target"], self.facts["target"])
        self.assertEqual(
            self.record["max_flat_workgroup_size"],
            self.facts["max_flat_workgroup_size"],
        )
        self.assertEqual(
            self.record["group_segment_fixed_size"],
            self.facts["group_segment_fixed_size"],
        )
        self.assertEqual(
            [(arg["kind"], arg["size"]) for arg in self.record["arguments"]],
            self.facts["args"],
        )

    def testArgumentsFollowTheRecipe(self):
        self.assertEqual(
            self.record["arguments"],
            [
                {"name": name, "kind": kind, "size": size}
                for name, kind, size in aiter_code_object.RMS_NORM_G128_ABI
            ],
        )

    def testWorkgroupSizeIsTheCompiledOne(self):
        # Triton reflects the workgroup only as the maximum it was compiled
        # for; the size is that, in one dimension.
        (x, y, z) = self.record["workgroup_size"]
        self.assertEqual(x, self.facts["max_flat_workgroup_size"])
        self.assertEqual(x, self.record["num_warps"] * self.facts["wavefront_size"])
        self.assertEqual([y, z], [1, 1])

    def testCodeObjectReflectsNeitherLaunchFact(self):
        # The metadata names no required workgroup size, which is why the
        # build stamps one in, and no fixed group segment, which is why the
        # kernel.extern declares the storage its dispatch provides.
        self.assertIsNone(self.facts["reqd_workgroup_size"])
        self.assertEqual(self.facts["group_segment_fixed_size"], 0)
        self.assertGreater(self.record["shared_memory_bytes"], 0)

    def testDeclarationAgreesWithTheRecord(self):
        # The scenario declares the kernel, the symbol and the storage the
        # record names.
        declaration = re.search(
            r"^kernel\.extern (.*) @rms_norm_g128", self.module, re.M
        )
        self.assertIsNotNone(declaration)
        self.assertIn(f'code_symbol("{self.record["kernel"]}")', declaration.group(1))
        self.assertIn(
            f"workgroup_storage_bytes({self.record['shared_memory_bytes']})",
            declaration.group(1),
        )
        (x, _, _) = self.record["workgroup_size"]
        self.assertIn(f"%size = index.constant {x} : index", self.module)
        self.assertIn("workgroup_size(%size, %one, %one)", self.module)

    def testStampingUsesTheRecordedWorkgroupSize(self):
        # The build stamps in the size the kernel was compiled for.
        x, y, z = self.record["workgroup_size"]
        build = self._read(f"{KERNEL_TEST}/BUILD.bazel").decode()
        self.assertIn(
            f"--kernel {self.record['kernel']} --workgroup-size {x},{y},{z}", build
        )

    def testRecordNamesARevisionOfTheFork(self):
        self.assertRegex(self.record["fork_revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(self.record["fork_tracked_changes"], "")
        self.assertRegex(self.record["compiler"], r"^triton \d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
