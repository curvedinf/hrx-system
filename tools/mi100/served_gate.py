# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Gate selected C1 settings against matching historical captures.

Re-read the raw crossover directories at the original paths from the profile.
Only trusted, locally produced profiles should be used. An ordinary pass means
the selected mode matched every digest and every baseline throughput metric.
--require-fusion and --require-targets add independent release criteria.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from tools.mi100 import fusion_gate, tune_fusion
from tools.mi100.fusion_evidence import require, workload


def verify_profile(profile, package):
    key = profile["key"]
    require(key["package"] == package, "wrong model package")
    require(key["version"] == tune_fusion.VERSION, "unsupported tuning profile")
    # Rebuild the selection so a stale or hand-edited eligibility flag cannot
    # turn a regression into a pass. Each directory contributes exactly once.
    directories = dict.fromkeys(
        Path(run["path"]).parent
        for trial in profile["trials"]
        for run in trial["observations"]
    )
    actual = tune_fusion.select(directories, key, profile["min_gain"])
    require(
        json.dumps(actual, sort_keys=True, allow_nan=False)
        == json.dumps(profile, sort_keys=True, allow_nan=False),
        "recorded selection disagrees with crossover evidence",
    )


def summary(runs):
    values = [row["metrics"] for row in runs]
    metrics = tune_fusion.median_metrics(runs)
    return {
        "runs": len(runs),
        "metrics": metrics,
        "ranges": {
            k: [min(row[k] for row in values), max(row[k] for row in values)]
            for k in metrics
        },
        **{
            k: statistics.median(row[k] for row in runs)
            for k in ("boot_s", "first_request_s", "kernels")
        },
        "gpu_samples": sum(
            sum(gpu["samples"] for gpu in row["gpus"].values()) for row in runs
        ),
        "peak_celsius": max(
            gpu["peak_celsius"] for row in runs for gpu in row["gpus"].values()
        ),
    }


def evaluate(
    profile, package, baselines, *, require_fusion=False, require_targets=False
):
    verify_profile(profile, package)
    identity = dict(profile["workload"])
    identity.pop("answer_sha256")
    require(baselines, "at least one historical capture is required")
    reference = []
    for data in baselines:
        require(workload(data) == identity, "historical workload or output mismatch")
        reference.append({"metrics": fusion_gate.extract_metrics(data)})
    historical = tune_fusion.median_metrics(reference)
    mode = profile["selected"]
    selected = [
        r for t in profile["trials"] for r in t["observations"] if r["mode"] == mode
    ]
    result = summary(selected)
    comparison = fusion_gate.compare_metrics(result["metrics"], historical)
    targets = {k: 400 if "decode" in k else 4000 for k in historical}
    progress = fusion_gate.compare_metrics(result["metrics"], targets)
    passed = (
        comparison["passed"]
        and (mode != "off" or not require_fusion)
        and (progress["passed"] or not require_targets)
    )
    key = profile["key"]
    return {
        "label": "single-stream C1 greedy diagnostic",
        "package": package,
        "server_sha256": key["sha256"][key["server"]],
        "caps_w": [cap / 1e6 for cap in key["caps"].values()],
        "corpus_sha256": identity["corpus_sha256"],
        "matched_requests": len(identity["requests"]),
        "historical_runs": len(reference),
        "historical": historical,
        "selected": mode,
        "selected_summary": result,
        "regression": comparison,
        "crossovers": [
            {
                "mode": trial["mode"],
                "score": trial["score"],
                "eligible": trial["eligible"],
                "ratios": trial["ratios"],
                "control": summary(
                    [r for r in trial["observations"] if r["mode"] == "off"]
                ),
                "candidate": summary(
                    [r for r in trial["observations"] if r["mode"] != "off"]
                ),
            }
            for trial in profile["trials"]
        ],
        "targets": targets,
        "goal_progress": progress,
        "require_fusion": require_fusion,
        "require_targets": require_targets,
        "passed": passed,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", required=True)
    ap.add_argument("--profile", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, nargs="+", required=True)
    ap.add_argument("--require-fusion", action="store_true")
    ap.add_argument("--require-targets", action="store_true")
    args = ap.parse_args()
    try:
        require(
            len({p.resolve() for p in args.baseline}) == len(args.baseline),
            "duplicate historical capture",
        )
        report = evaluate(
            json.loads(args.profile.read_text()),
            args.package,
            [fusion_gate.load_results(p) for p in args.baseline],
            require_fusion=args.require_fusion,
            require_targets=args.require_targets,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OSError,
        ArithmeticError,
    ) as error:
        print(json.dumps({"passed": False, "invalid_evidence": str(error)}))
        return 2


if __name__ == "__main__":
    sys.exit(main())
