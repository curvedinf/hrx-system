# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Export and recompute C1 rates from four-rank request timings.

This checks the arithmetic in published run tables. Only served_gate with
the original files can verify the server, devices, telemetry and output text.
"""

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from tools.mi100 import fusion_gate, served_experiment
from tools.mi100.fusion_evidence import positive, require, sha256, workload

TAGS = (
    "warmup-short-tools",
    "w5-cold-0",
    "w5-cold-1",
    "w5-cold-2",
    "w1-warm-prefix",
    "w1-warmed-0",
    "w1-warmed-1",
    "w1-warmed-2",
)
COUNTERS = ("prompt_ms", "predicted_ms")


def export(name, directory):
    """Verify the original four content strings, then retain only the digest."""
    manifest = json.loads((directory / "manifest.json").read_text())
    order = manifest["order"]
    require(
        manifest["kind"] == "c1" and order == served_experiment.orders(len(order) // 4),
        "incomplete crossover",
    )
    reference = None
    for i, arm in enumerate(order):
        path = directory / f"{i:03d}-{arm}"
        data = fusion_gate.load_results(path / "results.json")
        identity = workload(data)
        if reference is None:
            reference = identity
        require(identity == reference, f"{name} run {i} changed outputs or inputs")
        rows = [
            data["warmup_short"],
            *data["w5_cold"],
            data["w1_warm_prefix"],
            *data["w1_warmed"],
        ]
        require(tuple(r["tag"] for r in rows) == TAGS, "wrong C1 requests")
        for r in rows:
            yield {
                "experiment": name,
                "run": str(i),
                "tag": r["tag"],
                "prompt_tokens": r["prompt_tokens"],
                "cache_n": r["cache_n"][0],
                "output_tokens": r["output_tokens"],
                "finish_reason": r["ranks"][0]["finish_reason"],
                "content_sha256": r["content_sha256"],
                "fanout_wall_s": r["fanout_wall_s"],
                **{
                    f"{key}_{j}": rank["timings"][key]
                    for key in COUNTERS
                    for j, rank in enumerate(r["ranks"])
                },
            }


def rates(requests):
    """Use the original timing convention. Prefill generates the first token."""
    require(tuple(r["tag"] for r in requests) == TAGS, "missing or reordered requests")
    values = []
    for i, row in enumerate(requests):
        n = int(row["prompt_tokens"])
        cached = int(row["cache_n"])
        generated = int(row["output_tokens"])
        prompt, decode = (
            [float(row[f"{key}_{j}"]) for j in range(4)] for key in COUNTERS
        )
        require(
            n > cached >= 0
            and (cached == 0 if i <= 4 else cached >= 16384)
            and 1 < generated <= (8 if i == 0 else 4 if i == 4 else 256)
            and sha256(row["content_sha256"])
            and row["finish_reason"]
            and all(
                positive(x) for x in (*prompt, *decode, float(row["fanout_wall_s"]))
            ),
            "invalid request data",
        )
        values.append(
            {
                "prompt_tokens": n,
                "median_prompt_ms": statistics.median(prompt),
                "median_decode_tok_s_per_stream": statistics.median(
                    (generated - 1) * 1000 / ms for ms in decode
                ),
            }
        )
    return fusion_gate.extract_metrics(
        {"w5_cold": values[1:4], "w1_warm_prefix": values[4], "w1_warmed": values[5:]}
    )


def replay(runs, timings):
    """Recompute five run rates, then compare arm medians before rounding."""
    requests = defaultdict(list)
    for row in timings:
        requests[row["experiment"], row["run"]].append(row)
    experiments = defaultdict(list)
    for run in runs:
        experiments[run["experiment"]].append(run)
    require(experiments, "missing runs")
    report = {}
    for name, trials in experiments.items():
        order = "".join(t["arm"] for t in trials)
        require(order == served_experiment.orders(len(trials) // 4), "wrong arm order")
        reference = None
        specs = {}
        arms = {"A": [], "B": []}
        for i, trial in enumerate(trials):
            arm = trial["arm"]
            require(trial["run"] == str(i) and arm == order[i], "wrong run order")
            spec = tuple(
                trial[k]
                for k in (
                    "server_sha256",
                    "control_bytes",
                    "slots",
                    "stripe_bytes",
                    "mode",
                )
            )
            require(
                specs.setdefault(arm, spec) == spec, "arm changed within experiment"
            )
            rows = requests.pop((name, str(i)), [])
            result = rates(rows)
            digest = hashlib.sha256(
                "".join(row["content_sha256"] for row in rows).encode()
            ).hexdigest()
            require(trial["outputs_digest"] == digest, "output digest mismatch")
            identity = (
                trial["package"],
                trial["package_digest"],
                trial["corpus_sha256"],
                digest,
                [
                    (
                        r["prompt_tokens"],
                        r["cache_n"],
                        r["output_tokens"],
                        r["finish_reason"],
                    )
                    for r in rows
                ],
            )
            if reference is None:
                reference = identity
            require(identity == reference, "workload changed between runs")
            for key, value in result.items():
                require(
                    round(value, 7) == float(trial[key]),
                    f"{name} run {i} disagrees on {key}",
                )
            arms[arm].append(result)
        a, b = (
            {k: statistics.median(r[k] for r in arm) for k in arm[0]}
            for arm in (arms["A"], arms["B"])
        )
        report[name] = {
            "control": a,
            "candidate": b,
            "regression": fusion_gate.compare_metrics(b, a),
        }
    require(not requests, "timings without a matching run")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("timings", type=Path)
    parser.add_argument("--capture", action="append", metavar="NAME=RAW_DIRECTORY")
    args = parser.parse_args()
    with args.runs.open(newline="") as stream:
        runs = list(csv.DictReader(stream))
    if args.capture:
        rows = []
        for entry in args.capture:
            name, directory = entry.split("=", 1)
            rows.extend(export(name, Path(directory)))
        report = replay(runs, rows)
        with args.timings.open("x", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    else:
        with args.timings.open(newline="") as stream:
            report = replay(runs, csv.DictReader(stream))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
