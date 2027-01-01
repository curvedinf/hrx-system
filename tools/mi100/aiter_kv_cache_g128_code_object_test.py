# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the checked-in gfx908 int8 G128 KV-cache writer code object."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterKvCacheG128CodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.top = top
        self.record = json.loads(
            (top / "testdata/aiter/aiter_kv_cache_g128_gfx908.json").read_text()
        )
        self.provider = (top / "aiter_kv_cache_g128.loom").read_text()

    def test_record_matches_code_object(self) -> None:
        self.assertEqual(len(self.record["kernels"]), 1)
        kernel = self.record["kernels"][0]
        image = (
            self.top / "testdata/aiter" / kernel["code_object"]
        ).read_bytes()
        self.assertEqual(hashlib.sha256(image).hexdigest(), kernel["sha256"])

    def test_record_names_source_kernel_and_target(self) -> None:
        self.assertEqual(self.record["recipe"], "aiter_kv_cache_g128_gfx908")
        self.assertEqual(
            self.record["source"],
            "aiter/ops/flydsl/kernels/gfx908_kv_cache_g128.py",
        )
        self.assertRegex(self.record["fork_revision"], r"^[0-9a-f]{40}")
        kernel = self.record["kernels"][0]
        self.assertEqual(kernel["kernel"], "write_0")
        self.assertIn("gfx908", kernel["target"])
        self.assertEqual(kernel["wavefront_size"], 64)
        self.assertEqual(kernel["workgroup_size"], [64, 1, 1])
        self.assertEqual(kernel["group_segment_fixed_size"], 0)

    def test_abi(self) -> None:
        kernel = self.record["kernels"][0]
        arguments = kernel["arguments"]
        self.assertEqual(len(arguments), 12)
        self.assertEqual([a["index"] for a in arguments], list(range(12)))
        self.assertEqual(
            [a["kind"] for a in arguments],
            ["global_buffer"] * 5 + ["by_value"] * 7,
        )
        self.assertEqual(
            [a["size"] for a in arguments],
            [8] * 5 + [4] * 3 + [8] * 4,
        )
        self.assertEqual(
            [a["offset"] for a in arguments],
            [0, 8, 16, 24, 32, 40, 44, 48, 56, 64, 72, 80],
        )
        self.assertEqual(
            [a["name"] for a in arguments],
            [
                "cache",
                "cache16",
                "key",
                "value",
                "slots",
                "head_count",
                "block_size",
                "half",
                "stride_key_tok",
                "stride_key_head",
                "stride_val_tok",
                "stride_val_head",
            ],
        )

    def test_provider_declares_code_object_and_predicate(self) -> None:
        self.assertIn(
            'code_object("aiter_kv_cache_g128_gfx908.co")', self.provider
        )
        self.assertIn('code_symbol("write_0")', self.provider)
        self.assertIn(
            "template.decl @llm.attention.kv_cache_write_g128", self.provider
        )
        self.assertIn(
            "template.def<@llm.attention.kv_cache_write_g128> priority(20)",
            self.provider,
        )
        self.assertIn("eq(%head_dim, 256)", self.provider)
        self.assertIn("eq(%half, 272)", self.provider)
        self.assertIn("%cache_origin: offset", self.provider)
        self.assertIn("%cache_bytes: index", self.provider)
        self.assertIn(
            "buffer.view %cache[%cache_origin] : buffer -> view<[%cache_bytes]xi8>",
            self.provider,
        )
        self.assertIn("workgroups(%tokens, %heads, %groups)", self.provider)
        self.assertIn("workgroup_size(%threads, %one, %one)", self.provider)


if __name__ == "__main__":
    unittest.main()
