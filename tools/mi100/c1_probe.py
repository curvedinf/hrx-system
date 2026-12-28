# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Frozen single-stream C1 greedy diagnostic for served_experiment.

Run from the repository root in a Python environment with tokenizers.
Each logical request spans four cooperating ranks. GPU sampling is owned
by the experiment runner, which resolves device IDs from the deployment.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

# The input corpus contains the scheduler itself. Keep the exact revision
# and prompt boundaries stable across compiler and scheduler changes.
REVISION = "2a5f6344cf85e2530a01c93a36dcc65b32ca3e3e"
CORPUS_SHA256 = "db5bdf64bd99f1a7f9ad190f5555f4a9b3fe4693df2c64460d4d38ab4e012ebb"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run tests.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    },
]
QUESTIONS = [
    "Walk through the main execution path and identify where it records progress.",
    "Explain how this implementation responds to cancellation and partial failure.",
    "Identify the invariants a maintainer must preserve when changing this code.",
]
FILES = [
    "loom/src/loom/serve/service/text/service.c",
    "loom/src/loom/serve/service/text/prefix_cache.c",
    "loom/src/loom/serve/service/text/prefix_cache.h",
    "loom/src/loom/serve/service/text/chat.c",
    "loom/src/loom/serve/server/configuration.c",
]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prompts(tokenizer):
    chunks = []
    for path in FILES:
        text = subprocess.check_output(["git", "show", f"{REVISION}:{path}"], text=True)
        chunks.append(f"\n\n// ===== {path} =====\n\n" + text)
    corpus = "".join(chunks)
    if digest(corpus) != CORPUS_SHA256:
        raise RuntimeError("frozen C1 corpus changed")
    ids = tokenizer.encode(corpus, add_special_tokens=False).ids
    if len(ids) < 31100:
        raise ValueError("corpus too short for three distinct prompts")

    def excerpt(start, length):
        return tokenizer.decode(ids[start : start + length], skip_special_tokens=False)

    shared = excerpt(0, 17500)
    count = len(tokenizer.encode(shared, add_special_tokens=False).ids)
    if count < 16800:
        raise ValueError("shared prefix too short")
    return shared, count, [excerpt(19500 + i * 4200, 3200) for i in range(3)]


def rank_request(base, model, session, payload, timeout):
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps({**payload, "model": model}).encode(),
        headers={"Content-Type": "application/json", "X-Loom-Session": session},
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as stream:
        response = json.load(stream)
    choice = response["choices"][0]
    return {
        "model": model,
        "wall_s": time.monotonic() - start,
        "content": choice["message"]["content"],
        "finish_reason": choice["finish_reason"],
        "usage": response["usage"],
        "timings": response["timings"],
    }


def probe(args, names, tokenizer):
    shared, count, cold = prompts(tokenizer)
    sampling = {"temperature": 0, "top_p": 1, "top_k": 1}

    def send(tag, session, limit, user, system=None, warm=False):
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": user})
        payload = {
            **sampling,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
            "max_tokens": limit,
        }
        start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            ranks = list(
                pool.map(
                    lambda name: rank_request(
                        args.base_url, name, session, payload, args.timeout
                    ),
                    names,
                )
            )
        wall = time.monotonic() - start
        outputs = {
            (
                r["content"],
                r["finish_reason"],
                r["usage"]["prompt_tokens"],
                r["usage"]["completion_tokens"],
            )
            for r in ranks
        }
        if len(outputs) != 1:
            raise ValueError(f"{tag} ranks disagreed")
        content, _, inputs, generated = outputs.pop()
        cached = [r["timings"]["cache_n"] for r in ranks]
        if min(cached) < 16384 if warm else any(cached):
            raise ValueError(f"{tag} unexpected cache lengths {cached}")
        if generated < 2 or any(r["timings"]["predicted_ms"] <= 0 for r in ranks):
            raise ValueError(f"{tag} has no timed decode steps")
        result = {
            "tag": tag,
            "fanout_wall_s": wall,
            "prompt_tokens": inputs,
            "output_tokens": generated,
            "cache_n": cached,
            "content_sha256": digest(content),
            "median_prompt_ms": statistics.median(
                r["timings"]["prompt_ms"] for r in ranks
            ),
            "median_ms_per_step": statistics.median(
                r["timings"]["predicted_ms"] / (generated - 1) for r in ranks
            ),
            "median_decode_tok_s_per_stream": statistics.median(
                (generated - 1) * 1000 / r["timings"]["predicted_ms"] for r in ranks
            ),
        }
        print(json.dumps(result), flush=True)
        return {**result, "ranks": ranks}

    return {
        "label": "single-stream C1 greedy diagnostic",
        "source_revision": REVISION,
        "corpus_sha256": CORPUS_SHA256,
        "corpus_files": FILES,
        "shared_content_tokens_tokenizer": count,
        "shared_content_sha256": digest(shared),
        "models": names,
        "concurrency_logical_streams": 1,
        "concurrency_http_requests": 4,
        "sampling": sampling,
        "output_budget": 256,
        "warmup_short": send(
            "warmup-short-tools", "probe-warm-short", 8, "Reply with one word: ready."
        ),
        "w5_cold": [
            send(
                f"w5-cold-{i}",
                f"probe-w5-cold-{i}",
                256,
                text + "\n\n" + QUESTIONS[i],
                "You are a precise coding agent with tools.",
            )
            for i, text in enumerate(cold)
        ],
        "w1_warm_prefix": send(
            "w1-warm-prefix", "probe-w1-warm", 4, "Acknowledge the excerpts.", shared
        ),
        "w1_warmed": [
            send(f"w1-warmed-{i}", f"probe-w1-meas-{i}", 256, q, shared, warm=True)
            for i, q in enumerate(QUESTIONS)
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()
    names = json.loads(os.environ["LOOM_MI100_MODELS"])
    if len(set(names)) != 4 or len(names) != 4:
        raise ValueError("four distinct model names required")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(os.environ["LOOM_MI100_TOKENIZER"])
    results = probe(args, names, tokenizer)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
