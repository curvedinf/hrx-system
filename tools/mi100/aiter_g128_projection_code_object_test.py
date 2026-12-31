# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the checked-in packed Q8->GS128 and consumer prep records."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterG128ConsumerCodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.top = top
        self.packed = json.loads(
            (top / "testdata/aiter/aiter_packed_gemm_gfx908.json").read_text()
        )
        self.provider = (top / "aiter_g128_projection.loom").read_text()
        self.packed_source = (top / "aiter_packed_gemm_gfx908.hip").read_bytes()

    def test_packed_record_matches_sources_and_objects(self) -> None:
        self.assertEqual(self.packed["recipe"], "aiter_packed_gemm_gfx908")
        self.assertEqual(
            self.packed["source_sha256"],
            hashlib.sha256(self.packed_source).hexdigest(),
        )
        self.assertEqual(len(self.packed["kernels"]), 2)
        image = (
            self.top / "testdata/aiter" / self.packed["kernels"][0]["code_object"]
        ).read_bytes()
        for kernel in self.packed["kernels"]:
            self.assertEqual(hashlib.sha256(image).hexdigest(), kernel["sha256"])
            self.assertIn("gfx908", kernel["target"])
            self.assertEqual(kernel["workgroup_size"], [512, 1, 1])
            self.assertEqual(len(kernel["arguments"]), 16)
            self.assertEqual(kernel["arguments"][7]["offset"], 56)
            self.assertEqual(kernel["arguments"][15]["offset"], 96)

    def test_provider_declares_packed_symbols(self) -> None:
        self.assertIn("_Z10packed_allILi1ELi1E", self.provider)
        self.assertIn("_Z10packed_allILi2ELi1E", self.provider)
        self.assertIn("aiter_q8_g128_scales_gfx908.co", self.provider)
        self.assertIn("aiter_g128_scale_cast_gfx908.co", self.provider)
        self.assertIn("aiter_packed_gemm_gfx908.co", self.provider)


if __name__ == "__main__":
    unittest.main()
