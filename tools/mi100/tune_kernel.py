# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compare compiler schedules on bitwise check.scenario microbenchmarks.

Each tool prefix names a build's loom-{compile,test,benchmark} binaries. Keep
the input identical. Measure every candidate against its own interleaved
control to avoid comparing raw times across different thermal conditions.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

from tools.mi100.fusion_evidence import positive, require


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resources(report):
    require(
        report["target_family"] == "amdgpu"
        and report["target_key"] == "gfx908"
        and report["status"]["code"] == 0
        and report["entries"]["count"] == len(report["entries"]["rows"]) > 0,
        "expected a successful gfx908 compilation",
    )
    kernels = {}
    for row in report["entries"]["rows"]:
        name = row["function"]
        res = row["target_resources"]
        require(
            name not in kernels and res["residency"]["launchable"], "invalid kernel"
        )
        require(
            res["scalar"]["final"]["register_count"] in range(1, 103)
            and res["vector"]["final"]["register_count"] in range(1, 257)
            and row["local_memory_bytes"] in range(65537)
            and 0 < res["occupancy_percent"] <= 100
            and positive(row["instruction_count"]),
            "kernel exceeds the hardware resource budget",
        )
        kernels[name] = {
            "instructions": row["instruction_count"],
            "sgpr": res["scalar"]["final"]["register_count"],
            "vgpr": res["vector"]["final"]["register_count"],
            "lds_bytes": row["local_memory_bytes"],
            "occupancy_percent": res["occupancy_percent"],
            "limiting_resource": res["limiting_resource"],
            "spilled": any(
                row[key]
                for key in (
                    "allocation_spill_count",
                    "allocation_spill_plan_count",
                    "allocation_materialized_spill_storage_bytes",
                    "allocation_materialized_spill_store_count",
                    "allocation_materialized_reload_count",
                )
            ),
        }
    return kernels


def check_trials(report):
    trials = report["trials"]
    require(
        report["format"] == "loom.test.v0"
        and report["trial_count"] == len(trials) > 0
        and not any(
            report[key]
            for key in (
                "failed_trial_count",
                "skipped_scenario_count",
                "planning_issue_count",
                "xfail_count",
                "xpass_count",
                "failed_sample_count",
            )
        )
        and all(
            t["passed"]
            and t["action"] == "compare"
            and t["expectations"]["passed_count"]
            == t["expectations"]["expectation_count"]
            > 0
            for t in trials
        ),
        "missing or failed differential trials",
    )
    return sorted(
        (t["scenario"], t["configuration_ordinal"], t["trial_index"]) for t in trials
    )


def observation(report, row):
    device = report["device"]
    spec = device["device_spec"]
    m = row["measurement"]
    score = m["operation_timing_ns"]["p50"]
    require(
        spec["identity"]["display_name"] == "AMD Instinct MI100"
        and spec["identity"]["physical_device_count"] == 1
        and device["state"] == "created"
        and not report["dry_run"]
        and row["state"] == "ok"
        and row["benchmark"]
        and m["timing_interpretation"]["score_meaning"]
        == "host_queue_completion_throughput_normalized_batch_time"
        and m["measured_batch_count"] >= 25
        and m["warmup_batch_count"] >= 5
        and m["physical_dispatches_per_logical_operation"] == 1
        and m["failed_sample_count"] == 0
        and positive(score),
        "invalid dispatch timing or workload",
    )
    (dispatch,) = [
        r
        for r in row["profile_replay"]["summary"]["rows"]
        if r["type"] == "dispatch_function"
    ]
    timing = dispatch["timing"]
    require(
        timing["available"]
        and positive(timing["mean_ns"])
        and not dispatch["invalid_sample_count"],
        "invalid device replay",
    )
    return {
        "identity": [
            report["source"],
            device["device_uri"],
            spec["fingerprint"],
            m["logical_operations_per_batch"],
            row["configuration_ordinal"],
            row["trial_index"],
            row["benchmark"],
        ],
        "function": dispatch["function_name"],
        "p50_ns": score,
        "replay_mean_ns": timing["mean_ns"],
    }


def evaluate(samples, weights, kernels, min_gain):
    require(
        set(weights) == set(samples)
        and weights
        and all(positive(x) for x in weights.values())
        and math.isfinite(min_gain)
        and min_gain >= 0,
        "invalid scenario weights or threshold",
    )
    reasons = []
    rows = {}
    identity = None
    for case, block in sorted(samples.items()):
        require(len(block) == 4, "expected ABBA measurements")
        for leg, r in zip("ABBA", block):
            if identity is None:
                identity = r["identity"][:4]
            require(
                identity == r["identity"][:4]
                and block[0]["identity"] == r["identity"]
                and positive(r["p50_ns"])
                and positive(r["replay_mean_ns"])
                and r["function"] in kernels[leg],
                "different hardware, source, configuration or entry",
            )
            if kernels[leg][r["function"]]["spilled"]:
                reasons.append(f"{case} arm {leg} spills")
        a, b, c, d = (r["p50_ns"] for r in block)
        ratio = statistics.mean((a, d)) / statistics.mean((b, c))
        if ratio < 1:
            reasons.append(f"{case} regressed")
        rows[case] = {"speedup": ratio, "measurements": block}
    gain = math.exp(
        sum(weights[k] * math.log(row["speedup"]) for k, row in rows.items())
        / sum(weights.values())
    )
    if gain <= 1 or gain < 1 + min_gain:
        reasons.append("below minimum weighted gain")
    return {
        "order": "ABBA",
        "score": gain,
        "reasons": sorted(set(reasons)),
        "cases": rows,
        "eligible": not reasons,
    }


def select(candidates):
    eligible = [k for k, t in candidates.items() if t["eligible"]]
    return min(
        eligible, key=lambda name: (-candidates[name]["score"], name), default="control"
    )


def run(args):
    prefixes = {"control": args.control}
    for arm in args.candidate:
        name, prefix = arm.split("=", 1)
        require(
            re.fullmatch(r"[A-Za-z0-9_-]+", name) and name not in prefixes,
            "invalid or duplicate candidate",
        )
        prefixes[name] = prefix
    out = args.output
    if not args.replay:
        out.mkdir(parents=True, exist_ok=False)
    source = args.source.resolve(strict=True)
    key = digest(source)
    target = "--target=amdgpu:gfx908"
    device = "--device=" + args.device
    arms = {}
    proof = None
    for name, prefix in prefixes.items():
        tools = {
            tool: Path(prefix + "loom-" + tool).resolve(strict=True)
            for tool in ("test", "benchmark", "compile")
        }
        signatures = {str(path): digest(path) for path in tools.values()}
        code = out / f"{name}.hsaco"
        report = out / f"{name}.compile.json"
        trials = out / f"{name}.trials.json"
        if not args.replay:
            subprocess.run(
                [
                    tools["compile"],
                    source,
                    target,
                    f"--output={code}",
                    "--compile-report=details",
                    f"--compile-report-output={report}",
                ],
                check=True,
            )
            with trials.open("wb") as f:
                subprocess.run(
                    [tools["test"], source, target, device], stdout=f, check=True
                )
        trial_set = check_trials(json.loads(trials.read_text()))
        if proof is None:
            proof = trial_set
        require(proof == trial_set, "inconsistent differential trial coverage")
        arms[name] = {
            "tools": signatures,
            "hsaco": digest(code),
            "resources": resources(json.loads(report.read_text())),
        }
    weights = {scenario: 1.0 for scenario, _, _ in proof}
    for item in args.weight:
        case, w = item.split("=", 1)
        require(
            case in weights and positive(float(w)),
            "unrecognized scenario or invalid frequency",
        )
        weights[case] = float(w)
    results = {}
    fingerprint = None
    for name in sorted(set(prefixes) - {"control"}):
        samples = {case: [] for case in weights}
        for j, arm in enumerate(("control", name, name, "control")):
            path = out / f"{name}.{j}.json"
            if not args.replay:
                subprocess.run(
                    [
                        str(
                            Path(prefixes[arm] + "loom-benchmark").resolve(strict=True)
                        ),
                        source,
                        target,
                        device,
                        "--measure=dispatch_complete",
                        "--batch-size=24",
                        "--iterations=25",
                        "--warmup-iterations=5",
                        "--profile-final-batch=true",
                        f"--output={path}",
                    ],
                    check=True,
                )
            report = json.loads(path.read_text())
            observed = report["device"]["device_spec"]["fingerprint"]
            if fingerprint is None:
                fingerprint = observed
            require(
                fingerprint
                and observed == fingerprint
                and report["device"]["device_uri"] == args.device
                and report["source"] == str(source),
                "different input, device or target fingerprint",
            )
            require(
                sorted(r["scenario"] for r in report["work_items"]) == sorted(weights),
                "expected one benchmark per checked scenario",
            )
            for row in report["work_items"]:
                require(
                    (row["scenario"], row["configuration_ordinal"], row["trial_index"])
                    in proof,
                    "timing has no corresponding differential trial",
                )
                samples[row["scenario"]].append(observation(report, row))
        results[name] = evaluate(
            samples,
            weights,
            {"A": arms["control"]["resources"], "B": arms[name]["resources"]},
            args.min_gain,
        )
    require(
        key == digest(source)
        and all(
            digest(tool) == value
            for arm in arms.values()
            for tool, value in arm["tools"].items()
        ),
        "source or tools changed while measuring",
    )
    result = {
        "version": 1,
        "source_sha256": key,
        "arms": arms,
        "weights": weights,
        "min_gain": args.min_gain,
        "candidates": results,
        "selected": select(results),
    }
    profile = out / "selection.json"
    encoded = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)
    if args.replay:
        require(
            encoded
            == json.dumps(
                json.loads(profile.read_text()),
                sort_keys=True,
                indent=2,
                allow_nan=False,
            ),
            "recorded selection disagrees with measurements or tool identities",
        )
    else:
        with profile.open("x") as f:
            f.write(encoded + "\n")
    print(result["selected"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="recompute and verify a recorded selection without GPU execution",
    )
    parser.add_argument("--control", required=True, metavar="PREFIX")
    parser.add_argument(
        "--candidate", action="append", required=True, metavar="NAME=PREFIX"
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="amdgpu://0")
    parser.add_argument(
        "--weight", action="append", default=[], metavar="SCENARIO=FREQUENCY"
    )
    parser.add_argument("--min-gain", type=float, default=0.005)
    run(parser.parse_args())
