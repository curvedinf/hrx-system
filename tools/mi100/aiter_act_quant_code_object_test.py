# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the checked-in gfx908 G128 activation quantization code object."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterActQuantCodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.top = top
        self.record = json.loads(
            (top / "testdata/aiter/aiter_act_quant_gfx908.json").read_text()
        )
        self.provider = (top / "aiter_packed_projection.loom").read_text()

    def test_record_matches_code_object_and_abi(self) -> None:
        self.assertEqual(self.record["recipe"], "aiter_act_quant_gfx908")
        self.assertRegex(self.record["fork_revision"], r"^[0-9a-f]{40}")
        self.assertEqual(len(self.record["kernels"]), 1)
        kernel = self.record["kernels"][0]
        image = (self.top / "testdata/aiter" / kernel["code_object"]).read_bytes()
        self.assertEqual(hashlib.sha256(image).hexdigest(), kernel["sha256"])
        self.assertEqual(kernel["kernel"], "aiter_act_quant_g128_gfx908")
        self.assertIn("gfx908", kernel["target"])
        self.assertEqual(kernel["workgroup_size"], [256, 1, 1])
        self.assertEqual(kernel["wavefront_size"], 64)
        self.assertEqual(len(kernel["arguments"]), 5)
        self.assertEqual(
            [a["kind"] for a in kernel["arguments"]],
            ["global_buffer"] * 4 + ["by_value"],
        )
        self.assertEqual(
            [a["size"] for a in kernel["arguments"]],
            [8] * 4 + [4],
        )
        self.assertIn("aiter_act_quant_g128_gfx908.co", self.provider)
        self.assertIn('code_symbol("aiter_act_quant_g128_gfx908")', self.provider)


if __name__ == "__main__":
    unittest.main()
