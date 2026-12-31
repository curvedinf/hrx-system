# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the checked-in gfx908 Q8_0 K=384 provider code object."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterQ8K384CodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.top = top
        self.record = json.loads(
            (top / "testdata/aiter/aiter_q8_k384_gfx908.json").read_text()
        )
        self.provider = (top / "aiter_q8_k384.loom").read_text()

    def test_record_matches_code_object(self) -> None:
        self.assertEqual(len(self.record["kernels"]), 1)
        kernel = self.record["kernels"][0]
        image = (self.top / "testdata/aiter" / kernel["code_object"]).read_bytes()
        self.assertEqual(hashlib.sha256(image).hexdigest(), kernel["sha256"])

    def test_record_names_source_kernel_and_target(self) -> None:
        self.assertEqual(self.record["recipe"], "aiter_q8_k384_gfx908")
        self.assertEqual(
            self.record["source"], "aiter/ops/flydsl/kernels/gfx908_q8_k384.py"
        )
        self.assertRegex(self.record["fork_revision"], r"^[0-9a-f]{40}")
        kernel = self.record["kernels"][0]
        self.assertEqual(kernel["kernel"], "aiter_q8_k384_gfx908")
        self.assertIn("gfx908", kernel["target"])
        self.assertEqual(kernel["wavefront_size"], 64)
        self.assertEqual(kernel["workgroup_size"], [256, 1, 1])
        self.assertEqual(kernel["group_segment_fixed_size"], 1728)

    def test_abi(self) -> None:
        kernel = self.record["kernels"][0]
        arguments = kernel["arguments"]
        self.assertEqual(len(arguments), 5)
        self.assertEqual([a["index"] for a in arguments], list(range(5)))
        self.assertEqual(
            [a["kind"] for a in arguments],
            ["global_buffer"] * 4 + ["by_value"],
        )
        self.assertEqual([a["size"] for a in arguments], [8] * 4 + [4])
        self.assertEqual(
            [a["offset"] for a in arguments],
            [0, 8, 16, 24, 32],
        )
        self.assertEqual(
            [a["name"] for a in arguments],
            ["count", "input", "weight", "output", "N"],
        )

    def test_provider_declares_code_object_and_predicate(self) -> None:
        self.assertIn('code_object("aiter_q8_k384_gfx908.co")', self.provider)
        self.assertIn('code_symbol("aiter_q8_k384_gfx908")', self.provider)
        self.assertIn(
            "template.def<@llm.projection.matrix> priority(75)", self.provider
        )
        self.assertIn("eq(%tag, 8)", self.provider)
        self.assertIn("eq(%K, 384)", self.provider)
        self.assertIn("range(%N, 1, 262208)", self.provider)


if __name__ == "__main__":
    unittest.main()
