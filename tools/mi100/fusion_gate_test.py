# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import unittest

from tools.mi100.fusion_gate import compare_bitwise, compare_metrics, extract_metrics


def _results(
    w5_decode,
    w5_prompt_ms,
    w1_decode,
    prefix_decode,
    prefix_prompt_ms=31440.0,
    w5_tokens=3240,
    prefix_tokens=17524,
    digest="a" * 64,
):
    return {
        "shared_content_sha256": digest,
        "warmup_short": {"content_sha256": digest},
        "w5_cold": [
            {
                "prompt_tokens": w5_tokens,
                "median_prompt_ms": w5_prompt_ms,
                "median_decode_tok_s_per_stream": w5_decode,
                "content_sha256": digest,
            }
            for _ in range(3)
        ],
        "w1_warmed": [
            {"median_decode_tok_s_per_stream": w1_decode, "content_sha256": digest}
            for _ in range(3)
        ],
        "w1_warm_prefix": {
            "prompt_tokens": prefix_tokens,
            "median_prompt_ms": prefix_prompt_ms,
            "median_decode_tok_s_per_stream": prefix_decode,
            "content_sha256": digest,
        },
    }


class FusionGateTest(unittest.TestCase):
    def test_extract_metrics_from_probe_result(self):
        metrics = extract_metrics(_results(30.0, 5000.0, 28.0, 27.0))
        self.assertEqual(metrics["w5_decode_tok_s"], 30.0)
        self.assertAlmostEqual(metrics["w5_prefill_tok_s"], 648.0)
        self.assertEqual(metrics["w1_warmed_decode_tok_s"], 28.0)
        self.assertAlmostEqual(
            metrics["shared_prefix_prefill_tok_s"], 17524 / 31.44, places=2
        )

    def test_prefill_uses_each_prompts_own_duration(self):
        data = _results(30.0, 5000.0, 28.0, 27.0)
        for row, tokens, ms in zip(
            data["w5_cold"], [1000, 4000, 12000], [2000, 1000, 6000]
        ):
            row.update(prompt_tokens=tokens, median_prompt_ms=ms)
        for _ in range(3):
            self.assertEqual(extract_metrics(data)["w5_prefill_tok_s"], 2000)
            data["w5_cold"].append(data["w5_cold"].pop(0))

    def test_rejects_regression(self):
        baseline = extract_metrics(_results(30.0, 5000.0, 28.0, 27.0))
        candidate = extract_metrics(_results(29.0, 5100.0, 29.0, 28.0))
        comparison = compare_metrics(candidate, baseline)
        self.assertFalse(comparison["passed"])
        failed_keys = {entry[0] for entry in comparison["failures"]}
        self.assertIn("w5_decode_tok_s", failed_keys)
        self.assertIn("w5_prefill_tok_s", failed_keys)
        self.assertGreater(comparison["ratios"]["w1_warmed_decode_tok_s"], 1.0)

    def test_accepts_improvement(self):
        baseline = extract_metrics(_results(30.0, 5000.0, 28.0, 27.0))
        candidate = extract_metrics(_results(36.0, 4500.0, 34.0, 32.0))
        comparison = compare_metrics(candidate, baseline)
        self.assertTrue(comparison["passed"])
        self.assertTrue(all(ratio >= 1.0 for ratio in comparison["ratios"].values()))

    def test_bitwise_requires_matching_digests(self):
        baseline = _results(30.0, 5000.0, 28.0, 27.0, digest="a" * 64)
        matching = _results(30.0, 5000.0, 28.0, 27.0, digest="a" * 64)
        mismatch = _results(30.0, 5000.0, 28.0, 27.0, digest="b" * 64)
        self.assertTrue(compare_bitwise(matching, baseline)["passed"])
        failed = compare_bitwise(mismatch, baseline)
        self.assertFalse(failed["passed"])
        self.assertIn(
            "shared_content_sha256", {entry[0] for entry in failed["mismatches"]}
        )

    def test_missing_digests_fail_even_when_identical(self):
        for key in (
            "shared_content_sha256",
            "warmup_short",
            "w1_warm_prefix",
            "w5_cold",
            "w1_warmed",
        ):
            probe = _results(30, 5000, 28, 27)
            del probe[key]
            self.assertFalse(compare_bitwise(probe, probe)["passed"], key)
        probe = _results(30, 5000, 28, 27)
        del probe["w5_cold"][2]["content_sha256"]
        self.assertFalse(compare_bitwise(probe, probe)["passed"])
        probe["w5_cold"] = []
        self.assertFalse(compare_bitwise(probe, probe)["passed"])

    def test_rejects_non_finite_metrics(self):
        self.assertFalse(
            compare_metrics({"speed": float("nan")}, {"speed": 1.0})["passed"]
        )


if __name__ == "__main__":
    unittest.main()
