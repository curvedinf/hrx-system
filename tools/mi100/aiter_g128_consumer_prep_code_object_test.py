# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the gfx908 G128 consumer preparation code objects."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterG128ConsumerPrepCodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.top = top
        self.record = json.loads(
            (top / "testdata/aiter/aiter_g128_consumer_prep_gfx908.json").read_text()
        )
        self.provider = (top / "aiter_g128_projection.loom").read_text()

    def test_record_matches_code_objects_and_abi(self) -> None:
        self.assertEqual(self.record["recipe"], "aiter_g128_consumer_prep_gfx908")
        self.assertRegex(self.record["fork_revision"], r"^[0-9a-f]{40}")
        self.assertEqual(len(self.record["kernels"]), 2)
        for kernel in self.record["kernels"]:
            image = (self.top / "testdata/aiter" / kernel["code_object"]).read_bytes()
            self.assertEqual(hashlib.sha256(image).hexdigest(), kernel["sha256"])
            self.assertIn("gfx908", kernel["target"])
            self.assertEqual(kernel["workgroup_size"], [256, 1, 1])
            self.assertEqual(kernel["wavefront_size"], 64)
            self.assertIn(kernel["kernel"], self.provider)
        scales = self.record["kernels"][0]
        cast = self.record["kernels"][1]
        self.assertEqual(scales["kernel"], "aiter_q8_g128_scales_gfx908")
        self.assertEqual(len(scales["arguments"]), 5)
        self.assertEqual(cast["kernel"], "aiter_g128_scale_cast_gfx908")
        self.assertEqual(len(cast["arguments"]), 3)


if __name__ == "__main__":
    unittest.main()
