# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Verify C1 rank results and physical GPU samples before comparing rates."""

import hashlib
import json
import math
import re
import statistics

if __package__:
    from . import fusion_gate
else:
    import fusion_gate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def workload(result, *, verified=False):
    """Recompute every timing used for selection and return a comparison key."""
    models = result["models"]
    require(
        result["concurrency_logical_streams"] == 1
        and result["concurrency_http_requests"] == 4
        and len(models) == len(set(models)) == 4
        and result["sampling"] == {"temperature": 0, "top_p": 1, "top_k": 1}
        and sha256(result["corpus_sha256"])
        and fusion_gate.compare_bitwise(result, result)["passed"],
        "invalid four-rank greedy workload or missing output digest",
    )
    key = {
        name: result[name]
        for name in (
            "models",
            "corpus_sha256",
            "shared_content_sha256",
            "shared_content_tokens_tokenizer",
            "sampling",
            "output_budget",
        )
    }
    rows = [
        result["warmup_short"],
        *result["w5_cold"],
        result["w1_warm_prefix"],
        *result["w1_warmed"],
    ]
    require(len({r["tag"] for r in rows}) == len(rows), "duplicate request tag")
    requests = []
    for row in rows:
        ranks = row["ranks"]
        require([r["model"] for r in ranks] == models, "missing or reordered ranks")
        tokens, outputs = row["prompt_tokens"], row["output_tokens"]
        require(
            type(tokens) is int and tokens > 0 and type(outputs) is int and outputs > 1,
            "invalid token counts",
        )
        cached = row["cache_n"][0]
        require(
            type(cached) is int
            and 0 <= cached < tokens
            and row["cache_n"] == [cached] * 4,
            "invalid prefix length",
        )
        prompts, rates = [], []
        for rank in ranks:
            usage, times = rank["usage"], rank["timings"]
            require(
                hashlib.sha256(rank["content"].encode()).hexdigest()
                == row["content_sha256"]
                and usage["prompt_tokens"] == tokens
                and usage["completion_tokens"] == times["predicted_n"] == outputs
                and times["cache_n"] == cached
                and times["prompt_n"] + cached == tokens
                and rank["finish_reason"] == ranks[0]["finish_reason"],
                "rank output, cache usage or token count disagrees",
            )
            require(
                positive(times["prompt_ms"]) and positive(times["predicted_ms"]),
                "invalid prompt or decode timing",
            )
            prompts.append(times["prompt_ms"])
            rates.append((outputs - 1) * 1000 / times["predicted_ms"])
        require(
            math.isclose(statistics.median(prompts), row["median_prompt_ms"])
            and (
                verified
                or math.isclose(
                    statistics.median(rates), row["median_decode_tok_s_per_stream"]
                )
            ),
            "published median disagrees with rank timings",
        )
        requests.append(
            [
                row["tag"],
                tokens,
                outputs,
                cached,
                ranks[0]["finish_reason"],
                row["content_sha256"],
            ]
        )
    require(
        all(
            row["cache_n"][0] == 0
            for row in [*result["w5_cold"], result["w1_warm_prefix"]]
        )
        and all(row["cache_n"][0] > 0 for row in result["w1_warmed"]),
        "cold or prefix-reuse conditions changed",
    )
    key["requests"] = requests
    key["cold_count"] = len(result["w5_cold"])
    return key


def telemetry(directory, report, caps):
    """Read the device-ID keyed sidecar. DRM ordinals can include a display GPU."""
    require(
        len(caps) == 4 and all(positive(v) for v in caps.values()),
        "invalid device caps",
    )
    powers = {device: [] for device in caps}
    clocks = {device: [] for device in caps}
    temperatures = {device: [] for device in caps}

    def check(sample):
        require(sample.keys() == caps.keys(), "GPU membership changed")
        for device, fields in sample.items():
            require(fields["cap_uw"] == caps[device], "power cap changed")
            for name in ("core_hz", "power_uw", "temperature_mc"):
                require(positive(fields[name]), "invalid GPU telemetry")

    check(report["gpu_start"])
    check(report["gpu_end"])
    previous = -1
    with (directory / "samples.jsonl").open() as stream:
        for line in stream:
            sample = json.loads(line)
            seconds = sample["seconds"]
            require(
                math.isfinite(seconds) and seconds >= 0 and seconds > previous,
                "invalid sample ordering",
            )
            previous = seconds
            check(sample["gpus"])
            for device, fields in sample["gpus"].items():
                powers[device].append(fields["power_uw"])
                clocks[device].append(fields["core_hz"])
                temperatures[device].append(fields["temperature_mc"])
    require(previous >= 0, "missing GPU telemetry")
    return {
        device: {
            "samples": len(powers[device]),
            "power_w_median": statistics.median(powers[device]) / 1e6,
            "clock_mhz_median": statistics.median(clocks[device]) / 1e6,
            "peak_celsius": max(temperatures[device]) / 1000,
        }
        for device in caps
    }
