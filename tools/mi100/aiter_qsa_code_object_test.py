# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the checked-in gfx908 QSA target code objects and provider."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterQsaCodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.top = top
        self.record = json.loads(
            (top / "testdata/aiter/aiter_qsa_gfx908.json").read_text()
        )
        self.provider = (top / "aiter_qsa.loom").read_text()

    def _kernel(self, label: str) -> dict[str, object]:
        for kernel in self.record["kernels"]:
            if kernel["label"] == label:
                return kernel
        self.fail(f"missing kernel record {label}")

    def test_records_match_code_objects(self) -> None:
        for kernel in self.record["kernels"]:
            image = (self.top / "testdata/aiter" / kernel["code_object"]).read_bytes()
            self.assertEqual(hashlib.sha256(image).hexdigest(), kernel["sha256"])

    def test_record_names_sources_kernels_and_target(self) -> None:
        self.assertEqual(self.record["recipe"], "aiter_qsa_gfx908")
        self.assertEqual(self.record["plan_width"], 2048)
        self.assertRegex(self.record["fork_revision"], r"^[0-9a-f]{40}")
        expected = {
            "indexer": (
                "aiter_qsa_indexer_score_gfx908",
                "aiter/ops/flydsl/kernels/gfx908_qsa_indexer_score.py",
                17664,
            ),
            "plan": (
                "aiter_qsa_union_plan_gfx908",
                "aiter/ops/flydsl/kernels/gfx908_qsa_union_plan.py",
                50180,
            ),
            "attn": (
                "aiter_qsa_union_attn_gfx908",
                "aiter/ops/flydsl/kernels/gfx908_qsa_union_attn.py",
                40960,
            ),
        }
        self.assertEqual(len(self.record["kernels"]), 3)
        for label, (name, source, fixed) in expected.items():
            kernel = self._kernel(label)
            self.assertEqual(kernel["kernel"], name)
            self.assertEqual(kernel["source"], source)
            self.assertIn("gfx908", kernel["target"])
            self.assertEqual(kernel["workgroup_size"], [256, 1, 1])
            self.assertEqual(kernel["wavefront_size"], 64)
            self.assertEqual(kernel["group_segment_fixed_size"], fixed)

    def test_indexer_abi(self) -> None:
        arguments = self._kernel("indexer")["arguments"]
        self.assertEqual(len(arguments), 26)
        self.assertEqual(
            [argument["kind"] for argument in arguments],
            ["global_buffer"] * 8 + ["by_value"] * 18,
        )
        self.assertEqual(
            [argument["size"] for argument in arguments],
            [8] * 17 + [4] * 9,
        )
        self.assertEqual(
            [a["name"] for a in arguments[:10]],
            [
                "q",
                "k_cache",
                "page_table",
                "token_to_req",
                "positions",
                "seq_lens",
                "logits",
                "visible_out",
                "stride_q_row",
                "stride_q_head",
            ],
        )
        self.assertEqual(arguments[-9]["offset"], 136)
        self.assertEqual(arguments[-2]["name"], "divisor")
        self.assertEqual(arguments[-1]["name"], "tile_groups")

    def test_plan_abi(self) -> None:
        arguments = self._kernel("plan")["arguments"]
        self.assertEqual(len(arguments), 10)
        self.assertEqual(
            [argument["kind"] for argument in arguments],
            ["global_buffer"] * 6 + ["by_value"] * 4,
        )
        self.assertEqual(
            [a["name"] for a in arguments],
            [
                "indices",
                "pages",
                "masks",
                "counts",
                "token_to_req",
                "block_table",
                "table_width",
                "page_tokens",
                "num_pages",
                "rows",
            ],
        )

    def test_attn_abi(self) -> None:
        arguments = self._kernel("attn")["arguments"]
        self.assertEqual(len(arguments), 17)
        self.assertEqual(
            [argument["kind"] for argument in arguments],
            [
                "global_buffer",
                "by_value",
                "by_value",
                "global_buffer",
                "by_value",
                "by_value",
                "by_value",
                "by_value",
                "global_buffer",
                "global_buffer",
                "global_buffer",
                "by_value",
                "global_buffer",
                "by_value",
                "by_value",
                "by_value",
                "by_value",
            ],
        )
        self.assertEqual(
            [a["name"] for a in arguments],
            [
                "q",
                "q_row_stride",
                "q_head_stride",
                "cache",
                "cache_page_stride",
                "cache_token_stride",
                "page_tokens",
                "half",
                "pages",
                "masks",
                "counts",
                "cap",
                "out",
                "o_row_stride",
                "o_head_stride",
                "num_rows",
                "scale_log2",
            ],
        )
        self.assertEqual(arguments[12]["offset"], 88)

    def test_provider_declares_target_kernels(self) -> None:
        for name in (
            "aiter_qsa_indexer_score_gfx908",
            "aiter_qsa_union_plan_gfx908",
            "aiter_qsa_union_attn_gfx908",
        ):
            self.assertIn(f'code_symbol("{name}")', self.provider)
            self.assertIn(f"@aiter_qsa_", self.provider)
        self.assertIn(
            "template.def<@llm.attention.qsa_indexer_score> priority(20)",
            self.provider,
        )
        self.assertIn(
            "template.def<@llm.attention.qsa_union_plan> priority(20)",
            self.provider,
        )
        self.assertIn(
            "template.def<@llm.attention.qsa_union_attn> priority(20)",
            self.provider,
        )
        self.assertIn("eq(%heads, 4)", self.provider)
        self.assertIn("eq(%dim, 128)", self.provider)
        self.assertIn("eq(%dim, 256)", self.provider)
        self.assertIn("eq(%width, 2048)", self.provider)
        self.assertIn("%cache_token_stride = index.cast %twice_half", self.provider)
        self.assertNotIn("%cache_token_stride_i", self.provider)


if __name__ == "__main__":
    unittest.main()
