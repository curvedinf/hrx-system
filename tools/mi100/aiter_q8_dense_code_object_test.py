# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the checked-in gfx908 dense Q8_0 provider code objects."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterQ8DenseCodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.top = top
        self.record = json.loads(
            (top / "testdata/aiter/aiter_q8_dense_gfx908.json").read_text()
        )
        self.provider = (top / "aiter_q8_dense.loom").read_text()

    def _kernel(self, name: str) -> dict[str, object]:
        for kernel in self.record["kernels"]:
            if kernel["kernel"] == name:
                return kernel
        self.fail(f"missing kernel record {name}")

    def test_records_match_code_objects(self) -> None:
        for kernel in self.record["kernels"]:
            image = (self.top / "testdata/aiter" / kernel["code_object"]).read_bytes()
            self.assertEqual(hashlib.sha256(image).hexdigest(), kernel["sha256"])

    def test_record_names_source_kernels_and_target(self) -> None:
        self.assertEqual(self.record["recipe"], "aiter_q8_dense_gfx908")
        self.assertIn("aiter/ops/flydsl/kernels/", self.record["source"])
        self.assertRegex(self.record["fork_revision"], r"^[0-9a-f]{40}")
        self.assertEqual(len(self.record["kernels"]), 2)
        gemm = self._kernel("aiter_q8_gemm_gfx908")
        reduce = self._kernel("aiter_q8_reduce_gfx908")
        for kernel in (gemm, reduce):
            self.assertIn("gfx908", kernel["target"])
            self.assertEqual(kernel["wavefront_size"], 64)
            self.assertEqual(kernel["workgroup_storage_bytes"], 0)
        self.assertEqual(gemm["workgroup_size"], [1024, 1, 1])
        self.assertEqual(gemm["group_segment_fixed_size"], 36864)
        self.assertEqual(reduce["workgroup_size"], [256, 1, 1])
        self.assertEqual(reduce["group_segment_fixed_size"], 0)

    def test_gemm_abi(self) -> None:
        gemm = self._kernel("aiter_q8_gemm_gfx908")
        arguments = gemm["arguments"]
        self.assertEqual(len(arguments), 9)
        self.assertEqual([a["index"] for a in arguments], list(range(9)))
        self.assertEqual(
            [a["kind"] for a in arguments],
            ["global_buffer"] * 4 + ["by_value"] * 5,
        )
        self.assertEqual([a["size"] for a in arguments], [8] * 4 + [4] * 5)
        self.assertEqual(
            [a["offset"] for a in arguments],
            list(range(0, 32, 8)) + list(range(32, 52, 4)),
        )
        self.assertEqual(
            [a["name"] for a in arguments],
            ["count", "input", "weight", "dst", "M", "K", "N", "stride", "splits"],
        )

    def test_reduce_abi(self) -> None:
        reduce = self._kernel("aiter_q8_reduce_gfx908")
        arguments = reduce["arguments"]
        self.assertEqual(len(arguments), 6)
        self.assertEqual([a["index"] for a in arguments], list(range(6)))
        self.assertEqual(
            [a["kind"] for a in arguments],
            ["global_buffer"] * 3 + ["by_value"] * 3,
        )
        self.assertEqual([a["size"] for a in arguments], [8] * 3 + [4] * 3)
        self.assertEqual(
            [a["offset"] for a in arguments],
            list(range(0, 24, 8)) + list(range(24, 36, 4)),
        )
        self.assertEqual(
            [a["name"] for a in arguments],
            ["count", "partial", "output", "M", "N", "splits"],
        )

    def test_provider_declares_code_objects_and_family(self) -> None:
        self.assertIn('code_object("aiter_q8_gemm_gfx908.co")', self.provider)
        self.assertIn('code_symbol("aiter_q8_gemm_gfx908")', self.provider)
        self.assertIn('code_object("aiter_q8_reduce_gfx908.co")', self.provider)
        self.assertIn('code_symbol("aiter_q8_reduce_gfx908")', self.provider)
        self.assertIn(
            "template.def<@llm.projection.matrix> priority(42)", self.provider
        )
        self.assertIn("eq(%tag, 8)", self.provider)
        self.assertIn("range(%rows, 256, 512)", self.provider)
        self.assertIn("range(%K, 128, 16384)", self.provider)
        self.assertIn("multiple_of(%K, 32)", self.provider)
        self.assertIn("range(%N, 384, 262208)", self.provider)
        self.assertIn("multiple_of(%N, 4)", self.provider)


if __name__ == "__main__":
    unittest.main()
