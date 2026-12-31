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
--select-placement ranks same-binary peer layouts against coherent storage.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from tools.mi100 import fusion_gate, served_experiment, tune_fusion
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
        **{
            key: statistics.median(row[key] for row in runs)
            for key in ("boot_peak_host_kib", "peak_host_kib")
            if all(key in row for row in runs)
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


def _read_arms(directory, key):
    manifest = json.loads((directory / "manifest.json").read_text())
    order, arms = manifest["order"], manifest["arms"]
    # Older probe manifests stored paths as passed on the command line.
    # Require one recorded hash per input even when two names resolve alike.
    hashes = {
        name if Path(name).is_absolute() else str(Path(name).resolve()): value
        for name, value in manifest["sha256"].items()
    }
    balanced = len(order) >= 4 and order == served_experiment.orders(len(order) // 4)
    single_pass = order == "AB"
    require(
        manifest["kind"] == "c1"
        and manifest["package"] == key["package"]
        and set(arms) == {"A", "B"}
        and (balanced or single_pass)
        and len(hashes) == len(manifest["sha256"])
        and hashes == key["sha256"],
        "not a same-workload crossover",
    )
    require(
        all(
            max(stamp[-2:]) <= (directory / "manifest.json").stat().st_mtime_ns
            for stamp in key["weights"].values()
        ),
        "weights changed since the experiment started",
    )
    runs = {"A": [], "B": []}
    reference = None
    for i, arm in enumerate(order):
        spec = arms[arm]
        require(
            spec["mode"] in served_experiment.MODES and spec["mode"] != "legacy",
            "expected explicit launch controls",
        )
        placement = served_experiment.placement_flags(
            spec["control_bytes"],
            spec.get("stripe_bytes", 0),
            spec.get("slots", 0),
            spec.get("phase_select", False),
            spec.get("owner_ordinal", 0),
        )
        identity, row = tune_fusion.read_observation(
            directory / f"{i:03d}-{arm}",
            dict(key, server=spec["server"]),
            placement=placement,
        )
        require(row["mode"] == spec["mode"], "unexpected fusion setting")
        if reference is None:
            reference = identity
        require(reference == identity, "workload or output disagreement")
        runs[arm].append(row)
    return order, arms, reference, runs


def compare_arms(directory, key, *, require_targets=False):
    """Score a crossover without confounding the arm with its fusion setting."""
    order, arms, reference, runs = _read_arms(directory, key)
    a, b = summary(runs["A"]), summary(runs["B"])
    comparison = fusion_gate.compare_metrics(b["metrics"], a["metrics"])
    targets = {k: 400 if "decode" in k else 4000 for k in b["metrics"]}
    goals = fusion_gate.compare_metrics(b["metrics"], targets)
    return {
        "package": key["package"],
        "order": order,
        "arms": arms,
        "server_sha256": {a: key["sha256"][s["server"]] for a, s in arms.items()},
        "caps_w": [cap / 1e6 for cap in key["caps"].values()],
        "corpus_sha256": reference["corpus_sha256"],
        "matched_requests": len(reference["requests"]),
        "control": a,
        "candidate": b,
        "regression": comparison,
        "goal_progress": goals,
        "passed": comparison["passed"] and (goals["passed"] or not require_targets),
    }


def select_placement(directories, key, min_gain=0.005):
    """Compare paired layouts offline. Require each independent block to pass."""
    require(math.isfinite(min_gain) and min_gain >= 0, "invalid minimum gain")
    paths = sorted(d.resolve() for d in directories)
    require(paths and len(paths) == len(set(paths)), "empty or duplicate experiment")
    candidates = {}
    reference = None
    for directory in paths:
        order, arms, identity, runs = _read_arms(directory, key)
        a, b = arms["A"], arms["B"]
        require(
            a["server"] == b["server"] == key["server"]
            and a["mode"] == b["mode"]
            and not a["control_bytes"]
            and b["control_bytes"] > 0,
            "expected coherent and peer placements on the same server and launch mode",
        )
        if reference is None:
            reference = identity, a["mode"]
        require(reference == (identity, a["mode"]), "workload, output or mode changed")
        flags = tuple(
            served_experiment.placement_flags(
                b["control_bytes"],
                b.get("stripe_bytes", 0),
                b.get("slots", 0),
                b.get("phase_select", False),
                b.get("owner_ordinal", 0),
            )
        )
        # Each consecutive ABBA or BAAB block has a local baseline. Pooling
        # absolute rates across blocks can hide a regression during drift.
        for start in range(0, len(order), 4):
            base, candidate = (
                tune_fusion.median_metrics(rows[start // 2 : start // 2 + 2])
                for rows in (runs["A"], runs["B"])
            )
            comparison = fusion_gate.compare_metrics(candidate, base)
            candidates.setdefault(flags, []).append(
                {
                    "directory": str(directory),
                    "block": start // 4,
                    "control": base,
                    "candidate": candidate,
                    "score": tune_fusion.score_comparison(comparison),
                    **comparison,
                }
            )
    trials = []
    for flags, blocks in sorted(candidates.items()):
        score = statistics.geometric_mean(b["score"] for b in blocks)
        trials.append(
            {
                "flags": list(flags),
                "score": score,
                "eligible": all(b["passed"] for b in blocks)
                and score > 1
                and score >= 1 + min_gain,
                "blocks": blocks,
            }
        )
    best = max(
        (t for t in trials if t["eligible"]), key=lambda t: t["score"], default=None
    )
    return {
        "key": key,
        "launch_mode": reference[1],
        "workload": reference[0],
        "min_gain": min_gain,
        "trials": trials,
        "selected_flags": best["flags"] if best else [],
        "passed": best is not None,
    }


def compare_experiment(args):
    manifest = json.loads((args.experiment / "manifest.json").read_text())
    # Recheck all input identities. An old record or a copied profile cannot
    # silently stand in for the binary that was actually loaded.
    args.server = Path(manifest["arms"]["A"]["server"])
    key = tune_fusion.fingerprint(args)
    for arm in ("A", "B"):
        binary = Path(manifest["arms"][arm]["server"])
        key["sha256"][str(binary)] = served_experiment.digest(binary)
    return compare_arms(args.experiment, key, require_targets=args.require_targets)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--profile", type=Path)
    mode.add_argument("--experiment", type=Path)
    mode.add_argument("--select-placement", type=Path, nargs="+")
    ap.add_argument("--server", type=Path)
    ap.add_argument("--devices", type=Path)
    ap.add_argument("--probe", type=Path)
    ap.add_argument("--baseline", type=Path, nargs="+")
    ap.add_argument("--require-fusion", action="store_true")
    ap.add_argument("--require-targets", action="store_true")
    args = ap.parse_args()
    try:
        if args.select_placement:
            require(
                args.devices
                and args.probe
                and args.server
                and not (args.baseline or args.require_fusion or args.require_targets),
                "placement selection requires server, devices and probe only",
            )
            key = tune_fusion.fingerprint(args)
            report = select_placement(args.select_placement, key)
            require(
                tune_fusion.fingerprint(args) == key, "inputs changed during tuning"
            )
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0 if report["passed"] else 1
        require(not args.server, "--server requires --select-placement")
        if args.experiment:
            require(
                args.devices
                and args.probe
                and not args.baseline
                and not args.require_fusion,
                "experiment comparison requires devices and probe only",
            )
            report = compare_experiment(args)
            print(json.dumps(report, indent=2, allow_nan=False))
            return 0 if report["passed"] else 1
        require(args.baseline, "profile comparison requires a historical baseline")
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
