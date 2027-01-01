# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the checked-in 768-wide fused AITER arithmetic code object record."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterFusedH768CodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.record = json.loads(
            (
                top
                / "testdata/aiter/aiter_fused_ar_norm_int8_g128_f32_w4_h768.json"
            ).read_text()
        )
        self.source = (top / self.record["source"]).read_bytes()
        self.provider = (top / "aiter_fused_collective.loom").read_text()
        self.adapter = (top / "aiter_mistral5_fused_g128.loom").read_text()

    def test_record_matches_source_and_object(self) -> None:
        self.assertEqual(
            hashlib.sha256(self.source).hexdigest(),
            self.record["source_sha256"],
        )
        self.assertEqual(len(self.record["kernels"]), 1)
        kernel = self.record["kernels"][0]
        self.assertEqual(
            kernel["kernel"], "aiter_fused_ar_norm_int8_g128_f32_w4_h768"
        )
        image = (
            Path(__file__).parent / "testdata/aiter" / kernel["code_object"]
        ).read_bytes()
        self.assertEqual(hashlib.sha256(image).hexdigest(), kernel["sha256"])
        self.assertIn(kernel["code_object"], self.provider)
        self.assertIn(kernel["kernel"], self.provider)
        self.assertIn("workgroup_storage_bytes(128)", self.provider)
        self.assertEqual(kernel["workgroup_size"], [192, 1, 1])
        self.assertEqual(kernel["workgroup_storage_bytes"], 128)
        kinds = [argument["kind"] for argument in kernel["arguments"]]
        self.assertEqual(kinds.count("global_buffer"), 4)
        self.assertEqual(kinds.count("by_value"), 6)
        self.assertEqual(
            [a["size"] for a in kernel["arguments"]],
            [8, 8, 8, 8, 8, 8, 8, 8, 4, 8],
        )

    def test_provider_and_mistral5_latent_adapter(self) -> None:
        self.assertIn(
            "@collective.allreduce_rms_int8_g128", self.provider
        )
        self.assertIn(
            "@collective_allreduce_rms_int8_g128_aiter_h768", self.provider
        )
        self.assertIn(
            "template.decl @mistral5.latent_fused_int8", self.adapter
        )
        self.assertIn(
            "template.def<@mistral5.latent_fused_int8>", self.adapter
        )
        self.assertIn("@collective.allreduce_rms_int8_g128", self.adapter)
        self.assertIn("@llm.projection.matrix_int8_g128", self.adapter)


if __name__ == "__main__":
    unittest.main()
