# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the checked-in gfx908 MXFP4 expert provider code object record."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterMxfp4ExpertsCodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.record = json.loads(
            (top / "testdata/aiter/aiter_mxfp4_experts_gfx908.json").read_text()
        )
        self.provider = (top / "aiter_mxfp4_experts.loom").read_text()

    def test_record_matches_code_object(self) -> None:
        image = (
            Path(__file__).resolve().parent
            / "testdata/aiter"
            / self.record["code_object"]
        ).read_bytes()
        self.assertEqual(hashlib.sha256(image).hexdigest(), self.record["sha256"])

    def test_record_names_kernel_and_target(self) -> None:
        self.assertEqual(self.record["recipe"], "aiter_mxfp4_experts_gfx908")
        self.assertEqual(self.record["kernel"], "aiter_mxfp4_experts_gfx908")
        self.assertIn("gfx908", self.record["target"])
        self.assertEqual(self.record["wavefront_size"], 64)
        self.assertEqual(self.record["workgroup_size"], [256, 1, 1])
        self.assertEqual(self.record["workgroup_storage_bytes"], 0)
        self.assertEqual(self.record["group_segment_fixed_size"], 18176)
        self.assertIn("aiter/ops/flydsl/kernels/", self.record["source"])
        self.assertRegex(self.record["fork_revision"], r"^[0-9a-f]{40}")

    def test_record_names_the_grouped_projection_abi(self) -> None:
        arguments = self.record["arguments"]
        self.assertEqual(len(arguments), 17)
        self.assertEqual([a["index"] for a in arguments], list(range(17)))
        self.assertEqual(
            [a["kind"] for a in arguments],
            ["global_buffer"] * 8 + ["by_value"] * 9,
        )
        self.assertEqual([a["size"] for a in arguments], [8] * 8 + [4] * 9)
        self.assertEqual(
            [a["offset"] for a in arguments],
            list(range(0, 64, 8)) + list(range(64, 100, 4)),
        )
        self.assertEqual(
            [a["name"] for a in arguments],
            [
                "count",
                "occupied",
                "tiles",
                "map",
                "input",
                "factors",
                "weight",
                "output",
                "kind",
                "G",
                "M",
                "K",
                "N",
                "X",
                "T",
                "minimum",
                "clip",
            ],
        )

    def test_provider_declares_code_object_and_family(self) -> None:
        self.assertIn('code_object("aiter_mxfp4_experts_gfx908.co")', self.provider)
        self.assertIn('code_symbol("aiter_mxfp4_experts_gfx908")', self.provider)
        self.assertIn(
            "template.def<@llm.ffn.grouped_generic.launch_large> priority(22)",
            self.provider,
        )
        self.assertIn("eq(%tag, 39)", self.provider)
        self.assertIn("eq(%up_tag, 39)", self.provider)
        self.assertIn("workgroups(%selected, %rows, %one)", self.provider)
        self.assertIn("workgroup_size(%threads, %one, %one)", self.provider)


if __name__ == "__main__":
    unittest.main()
