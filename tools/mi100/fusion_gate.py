# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compares NemoChonk served probe metrics before and after fusion changes."""

import json
import math
import re
import statistics
import sys


def _median(values):
    return statistics.median(values)


def extract_metrics(results):
    """Returns served decode/prefill metrics from a probe results document."""
    w5 = results["w5_cold"]
    w1_warm = results["w1_warmed"]
    prefix = results["w1_warm_prefix"]
    for row in (results.get("warmup_short", {}), *w5, prefix, *w1_warm):
        for rank in row.get("ranks", ()):
            if {
                "draft_n",
                "draft_n_accepted",
                "verification_steps",
                "timed_draft_n_accepted",
                "timed_output_n",
            }.intersection(rank["timings"]):
                raise ValueError(
                    "verified outputs require a separate speculative report"
                )
    w5_decode = _median([run["median_decode_tok_s_per_stream"] for run in w5])
    # Each prompt has a different length. Keep its count and duration paired.
    w5_prefill = _median(
        [run["prompt_tokens"] * 1000.0 / run["median_prompt_ms"] for run in w5]
    )
    w1_decode = _median([run["median_decode_tok_s_per_stream"] for run in w1_warm])
    prefix_prefill = prefix["prompt_tokens"] / (prefix["median_prompt_ms"] / 1000.0)
    prefix_decode = prefix["median_decode_tok_s_per_stream"]
    return {
        "w5_decode_tok_s": w5_decode,
        "w5_prefill_tok_s": w5_prefill,
        "w1_warmed_decode_tok_s": w1_decode,
        "shared_prefix_prefill_tok_s": prefix_prefill,
        "shared_prefix_decode_tok_s": prefix_decode,
    }


def compare_metrics(candidate, baseline, min_ratio=1.0):
    """Computes metric ratios and asserts no metric regresses below min_ratio."""
    ratios = {}
    failures = []
    for key, base_value in baseline.items():
        candidate_value = candidate[key]
        ratio = candidate_value / base_value if base_value else 0.0
        ratios[key] = ratio
        if not math.isfinite(ratio) or ratio < min_ratio or base_value <= 0:
            failures.append((key, candidate_value, base_value, ratio))
    return {
        "ratios": ratios,
        "failures": failures,
        "passed": not failures,
    }


def extract_bitwise_digests(results):
    """Returns served output digests that must match bitwise across runs."""
    digests = {
        "shared_content_sha256": results.get("shared_content_sha256"),
    }
    for key in ("warmup_short", "w5_cold", "w1_warm_prefix", "w1_warmed"):
        value = results.get(key)
        if isinstance(value, list):
            digests[key] = [run.get("content_sha256") for run in value]
        elif isinstance(value, dict):
            digests[key] = value.get("content_sha256")
    return digests


def compare_bitwise(candidate_results, baseline_results):
    """Requires identical served output digests for every probed request."""
    candidate = extract_bitwise_digests(candidate_results)
    baseline = extract_bitwise_digests(baseline_results)
    mismatches = []
    for key in (
        "shared_content_sha256",
        "warmup_short",
        "w5_cold",
        "w1_warm_prefix",
        "w1_warmed",
    ):
        base_value = baseline.get(key)
        candidate_value = candidate.get(key)
        if key in ("w5_cold", "w1_warmed"):
            hashes = base_value if isinstance(base_value, list) else []
        else:
            hashes = [base_value]
        if (
            not hashes
            or not all(
                isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                for digest in hashes
            )
            or candidate_value != base_value
        ):
            mismatches.append((key, candidate_value, base_value))
    return {"mismatches": mismatches, "passed": not mismatches}


def load_results(path):
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def main(argv):
    if len(argv) != 3:
        print("usage: fusion_gate.py <candidate.json> <baseline.json>", file=sys.stderr)
        return 2
    candidate_results = load_results(argv[1])
    baseline_results = load_results(argv[2])
    candidate = extract_metrics(candidate_results)
    baseline = extract_metrics(baseline_results)
    comparison = compare_metrics(candidate, baseline)
    bitwise = compare_bitwise(candidate_results, baseline_results)
    print(
        json.dumps(
            {
                "candidate": candidate,
                "baseline": baseline,
                "comparison": comparison,
                "bitwise": bitwise,
            },
            indent=1,
        )
    )
    return 0 if comparison["passed"] and bitwise["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
