# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Select a launch-fusion mode from paired four-rank C1 experiments.

Measure under a GPU lease. Each candidate gets its own crossover with the
unfused binary. Existing experiment directories can also be scored offline
on the original machine. The flag lookup never runs a benchmark or server.
"""

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

try:
    from tools.mi100 import fusion_gate, served_experiment
    from tools.mi100.fusion_evidence import (
        positive,
        require,
        sha256,
        telemetry,
        workload,
    )
except ModuleNotFoundError as error:
    # The standalone script also runs inside the probe tokenizer's environment.
    if error.name not in ("tools", "tools.mi100"):
        raise
    import fusion_gate
    import served_experiment
    from fusion_evidence import positive, require, sha256, telemetry, workload

CANDIDATES = ("horizontal", "vertical", "both", "overlap", "both-overlap")
# Version 2 computes prefill as the median of per-request rates.
VERSION = 2


def weight_files(path):
    # A split GGUF definition names the first shard. Check all the siblings
    # without streaming tens of GiB through the page cache before each run.
    match = re.fullmatch(r"(.+)-00001-of-([0-9]{5})\.gguf", path.name)
    if not match:
        return [path]
    stem, count = match.groups()
    require(int(count) > 0, "invalid shard count")
    return [
        path.with_name(f"{stem}-{i:05d}-of-{count}.gguf")
        for i in range(1, int(count) + 1)
    ]


def fingerprint(args):
    server, devices = args.server.resolve(), args.devices.resolve()
    models = served_experiment.models_for(devices, args.package)
    monitors = served_experiment.devices(json.loads(devices.read_text()))
    weights = {}
    names = []
    for model in models:
        data = json.loads(model.read_text())
        names.append(data["name"])
        for path in weight_files(model.parent / data["definition"]["weights"]):
            info = path.stat()
            weights[str(path)] = [
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            ]
    return {
        "version": VERSION,
        "package": args.package,
        "server": str(server),
        "devices": str(devices),
        "models": [str(p) for p in models],
        "names": names,
        "weights": weights,
        "sha256": served_experiment.input_hashes(devices, models, [server], args.probe),
        "caps": {
            device: fields["cap_uw"]
            for device, fields in served_experiment.snapshot(monitors).items()
        },
    }


def read_observation(directory, key, *, placement=()):
    report = json.loads((directory / "run.json").read_text())
    results = fusion_gate.load_results(directory / "results.json")
    mode = report["mode"]
    command = report["command"]
    require(
        report["server_sha256"] == key["sha256"][key["server"]]
        and command[:2] == [key["server"], "--devices=" + key["devices"]]
        and command[2].startswith("--listen=127.0.0.1:")
        and command[3:]
        == [
            "--launch_fusion=" + mode,
            *placement,
            *("--model=" + p for p in key["models"]),
        ]
        and results["models"] == key["names"]
        and sha256(report["answer_sha256"]),
        "wrong compiler, rank inputs or launch options",
    )
    compilation = report["compilation"]
    require(
        len(compilation) == 4
        and all(c["errors"] == 0 and positive(c["entries"]) for c in compilation)
        and positive(report["boot_s"])
        and positive(report["first_request_s"]),
        "missing or failed registration",
    )
    identity = workload(results)
    identity["answer_sha256"] = report["answer_sha256"]
    return identity, {
        "path": str(directory),
        "mode": mode,
        "metrics": fusion_gate.extract_metrics(results),
        "boot_s": report["boot_s"],
        "first_request_s": report["first_request_s"],
        "kernels": sum(c["kernels"] for c in compilation),
        "gpus": telemetry(directory, report, key["caps"]),
        **{
            name: report[name]
            for name in ("boot_peak_host_kib", "peak_host_kib")
            if name in report and positive(report[name])
        },
    }


def read_crossover(directory, key):
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    order = manifest["order"]
    require(
        manifest["kind"] == "c1"
        and manifest["package"] == key["package"]
        and {str(Path(p).resolve()): h for p, h in manifest["sha256"].items()}
        == key["sha256"]
        and len(order) >= 4
        and order == served_experiment.orders(len(order) // 4),
        "expected a complete crossover for the same binary and package",
    )
    require(
        all(
            max(stamp[-2:]) <= path.stat().st_mtime_ns
            for stamp in key["weights"].values()
        ),
        "weights changed since the experiment started",
    )
    ids, runs = zip(
        *(
            read_observation(directory / f"{i:03d}-{label}", key)
            for i, label in enumerate(order)
        )
    )
    require(all(value == ids[0] for value in ids), "workload or output changed")
    modes = {
        arm: {r["mode"] for label, r in zip(order, runs) if arm == label}
        for arm in "AB"
    }
    require(
        modes["A"] == {"off"}
        and len(modes["B"]) == 1
        and modes["B"] <= set(CANDIDATES),
        "unexpected crossover arms",
    )
    return ids[0], runs


def median_metrics(runs):
    return {
        key: statistics.median(r["metrics"][key] for r in runs)
        for key in runs[0]["metrics"]
    }


def score_comparison(comparison):
    ratios = comparison["ratios"]
    require(all(positive(v) for v in ratios.values()), "invalid throughput")
    # Give decode and prefill equal weight regardless of the number of prompts
    # in their respective categories. Each individual median must also pass.
    return statistics.geometric_mean(
        statistics.geometric_mean(v for k, v in ratios.items() if metric in k)
        for metric in ("decode", "prefill")
    )


def evaluate(runs, min_gain):
    control = [r for r in runs if r["mode"] == "off"]
    trial = [r for r in runs if r["mode"] != "off"]
    base, candidate = median_metrics(control), median_metrics(trial)
    comparison = fusion_gate.compare_metrics(candidate, base)
    score = score_comparison(comparison)
    return {
        "mode": trial[0]["mode"],
        "control": base,
        "candidate": candidate,
        "ratios": comparison["ratios"],
        "failures": comparison["failures"],
        "score": score,
        "eligible": comparison["passed"] and score > 1 and score >= 1 + min_gain,
        "observations": runs,
    }


def select(directories, key, min_gain):
    require(math.isfinite(min_gain) and min_gain >= 0, "invalid minimum gain")
    reference = None
    candidates = {}
    visited = set()
    for directory in directories:
        require(directory.resolve() not in visited, "duplicate experiment")
        visited.add(directory.resolve())
        identity, runs = read_crossover(directory, key)
        if reference is None:
            reference = identity
        require(reference == identity, "candidate experiments used different requests")
        mode = next(r["mode"] for r in runs if r["mode"] != "off")
        candidates.setdefault(mode, []).extend(runs)
    require(candidates, "no experiments to compare")
    trials = [evaluate(candidates[m], min_gain) for m in CANDIDATES if m in candidates]
    best = max(
        (t for t in trials if t["eligible"]), key=lambda t: t["score"], default=None
    )
    return {
        "key": key,
        "workload": reference,
        "min_gain": min_gain,
        "trials": trials,
        "selected": best["mode"] if best else "off",
    }


def cached_mode(profile, key):
    if profile["key"] != key:
        return "off"
    mode = profile["selected"]
    require(
        mode == "off"
        or (
            mode in CANDIDATES
            and any(t["mode"] == mode and t["eligible"] for t in profile["trials"])
        ),
        "invalid cached selection",
    )
    return mode


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--devices", type=Path, required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--profile", type=Path, required=True)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--measure", type=Path, help="fresh experiment root")
    action.add_argument(
        "--experiment", type=Path, nargs="+", help="score crossover directories"
    )
    action.add_argument(
        "--flag", action="store_true", help="emit a validated loom-serve argument"
    )
    ap.add_argument("--modes", nargs="+", choices=CANDIDATES, default=CANDIDATES)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--min-gain", type=float, default=0.005)
    args = ap.parse_args()
    args.probe = args.probe.resolve()
    key = fingerprint(args)
    if args.flag:
        profile = json.loads(args.profile.read_text())
        print("--launch_fusion=" + cached_mode(profile, key))
        return
    require(not args.profile.exists(), "profile already exists")
    require(math.isfinite(args.min_gain) and args.min_gain >= 0, "invalid minimum gain")
    if args.measure:
        args.measure.mkdir(parents=True, exist_ok=False)
        args.experiment = []
        for mode in dict.fromkeys(args.modes):
            args.output = args.measure / mode
            args.baseline_mode, args.candidate_mode, args.reference = "off", mode, None
            served_experiment.experiment(args)
            args.experiment.append(args.output)
    profile = select(args.experiment, key, args.min_gain)
    require(fingerprint(args) == key, "inputs changed during tuning")
    encoded = json.dumps(profile, indent=2, allow_nan=False)
    with args.profile.open("x") as f:
        f.write(encoded + "\n")
    print("--launch_fusion=" + profile["selected"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, IndexError, TypeError, RuntimeError) as ex:
        sys.exit(f"fusion tuning failed: {ex}")
