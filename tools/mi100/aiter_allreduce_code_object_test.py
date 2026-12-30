# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Checks the checked-in int8-aiter all-reduce code object records."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


class AiterAllReduceCodeObjectTest(unittest.TestCase):
    def setUp(self) -> None:
        top = Path(__file__).resolve().parent
        self.record = json.loads(
            (top / "testdata/aiter/aiter_allreduce_f32_w4.json").read_text()
        )
        self.source = (top / self.record["source"]).read_bytes()
        self.provider = (top / "aiter_collective.loom").read_text()

    def test_record_matches_source_and_objects(self) -> None:
        self.assertEqual(
            hashlib.sha256(self.source).hexdigest(),
            self.record["source_sha256"],
        )
        names = {item["kernel"] for item in self.record["kernels"]}
        self.assertEqual(
            names,
            {
                "aiter_allreduce_1stage_f32_w4",
                "aiter_stage_f32_w4",
                "aiter_allreduce_2stage_f32_w4",
            },
        )
        for item in self.record["kernels"]:
            image = (
                Path(__file__).parent / "testdata/aiter" / item["code_object"]
            ).read_bytes()
            self.assertEqual(hashlib.sha256(image).hexdigest(), item["sha256"])
            self.assertIn(item["kernel"], self.provider)
            self.assertIn(item["code_object"], self.provider)
            kinds = [argument["kind"] for argument in item["arguments"]]
            self.assertEqual(
                kinds.count("global_buffer"), 2 if "1stage" in item["kernel"] else 1
            )
            self.assertEqual(
                kinds.count("by_value"), 6 if "1stage" in item["kernel"] else 5
            )

    def test_provider_hosts_only_explicit_arguments(self) -> None:
        # Hidden HIP arguments are not part of the Loom launch declaration.
        self.assertNotIn("hidden_", self.provider)


if __name__ == "__main__":
    unittest.main()
