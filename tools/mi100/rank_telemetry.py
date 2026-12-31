# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Report per-rank clocks, power and temperatures for a served experiment.

The served probe records GPU samples at 0.25 s cadence. Correlating those
samples with the probe's ordered request phases exposes rank skew that the
device dispatch profile only shows as non-collective time. The topology section
names the PCIe path of each rank's device so an owner-device slowdown can be
checked against where that device sits in the machine.
"""

import argparse
import json
import statistics
from pathlib import Path


def phase_windows(results):
    """Return cumulative probe phases in the order the probe sends them."""
    rows = [results["warmup_short"], *results["w5_cold"]]
    rows += [results["w1_warm_prefix"], *results["w1_warmed"]]
    windows = []
    start = 0.0
    for row in rows:
        end = start + row["fanout_wall_s"]
        windows.append((row["tag"], start, end))
        start = end
    return windows


def rank_devices(devices_path, model_paths):
    """Map model rank order to monitor key and group device ordinal."""
    config = json.loads(devices_path.read_text())["devices"]
    by_name = {
        name: entry["uri"].removeprefix("amdgpu://GPU-")
        for name, entry in config.items()
    }
    ordinals = {name: ordinal for ordinal, name in enumerate(config)}
    ranks = []
    for index, path in enumerate(model_paths):
        model = json.loads(path.read_text())
        device = model.get("device")
        if device not in by_name:
            raise ValueError(f"model {path} uses unknown device {device}")
        rank = model.get("definition", {}).get("options", {}).get("loom_rank", index)
        ranks.append(
            {
                "rank": rank,
                "ordinal": ordinals[device],
                "device": device,
                "monitor": by_name[device],
            }
        )
    if len({row["rank"] for row in ranks}) != len(ranks):
        raise ValueError("duplicate rank in model configuration")
    if len({row["ordinal"] for row in ranks}) != len(ranks):
        raise ValueError("duplicate device ordinal in model configuration")
    return sorted(ranks, key=lambda row: row["rank"])


def summarize(samples_path, windows, monitors):
    """Average sampled telemetry over each phase for every rank monitor."""
    samples = [
        json.loads(line) for line in samples_path.read_text().splitlines() if line
    ]
    out = {}
    for tag, start, end in windows:
        selected = [row for row in samples if start <= row["seconds"] <= end]
        if not selected:
            raise ValueError(f"no samples in phase {tag}")
        ranks = {}
        for monitor in monitors:
            values = [row["gpus"][monitor] for row in selected]
            ranks[monitor] = {
                "samples": len(values),
                "core_mhz_mean": statistics.mean(
                    value["core_hz"] / 1e6 for value in values
                ),
                "core_mhz_min": min(value["core_hz"] / 1e6 for value in values),
                "power_w_mean": statistics.mean(
                    value["power_uw"] / 1e6 for value in values
                ),
                "power_w_max": max(value["power_uw"] / 1e6 for value in values),
                "cap_w": values[0]["cap_uw"] / 1e6,
                "temperature_c_mean": statistics.mean(
                    value["temperature_mc"] / 1000 for value in values
                ),
            }
        out[tag] = ranks
    return out


def topology(monitors, drm=Path("/sys/class/drm")):
    """Return PCIe path and root complex for each monitor unique-id."""
    cards = {}
    for path in drm.glob("card[0-9]*/device/unique_id"):
        cards[path.read_text().strip()] = path.parent.resolve()
    out = {}
    for monitor, device in monitors.items():
        path = cards.get(monitor)
        if path is None:
            continue
        out[monitor] = {
            "device": device,
            "pci": path.name,
            "path": str(path.relative_to(Path("/sys/devices"))),
        }
    return out


def balance(phases, ranks, topology_by_monitor):
    """Summarize per-rank clock, power and topology skew for each phase."""
    out = {}
    for tag, monitors in phases.items():
        rows = []
        for rank in ranks:
            values = monitors[rank["monitor"]]
            topo = topology_by_monitor.get(rank["monitor"], {})
            rows.append(
                {
                    **rank,
                    "pci": topo.get("pci"),
                    "path": topo.get("path"),
                    "core_mhz_mean": values["core_mhz_mean"],
                    "core_mhz_min": values["core_mhz_min"],
                    "power_w_mean": values["power_w_mean"],
                    "power_w_max": values["power_w_max"],
                    "cap_w": values["cap_w"],
                    "temperature_c_mean": values["temperature_c_mean"],
                }
            )
        cores = [row["core_mhz_mean"] for row in rows]
        powers = [row["power_w_mean"] for row in rows]
        slowest = min(rows, key=lambda row: row["core_mhz_mean"])
        hottest = max(rows, key=lambda row: row["temperature_c_mean"])
        highest_power = max(rows, key=lambda row: row["power_w_mean"])
        cap = max(row["cap_w"] for row in rows) or 1.0
        out[tag] = {
            "ranks": rows,
            "core_mhz_ratio": min(cores) / max(cores) if max(cores) else 1.0,
            "power_w_spread": max(powers) - min(powers),
            "peak_power_fraction": max(powers) / cap,
            "slowest_rank": slowest["rank"],
            "hottest_rank": hottest["rank"],
            "highest_power_rank": highest_power["rank"],
            "balanced": min(cores) / max(cores) >= 0.95 if max(cores) else True,
        }
    return out


def plan_owner(analysis, min_active_mhz=500.0):
    """Choose the collective payload owner from active-phase rank telemetry.

    The collective waits on the slowest member and the owner device also
    carries peer memory traffic, so prefer the rank with the highest mean core
    clock across compute phases. Ties prefer lower mean power fraction, a PCIe
    root complex shared by fewer ranks, lower temperature and lower rank order.
    The returned ordinal is the group device ordinal used by
    ``--collective_owner_ordinal`` rather than the model rank.
    """
    phases = analysis["balance"]
    ranks = analysis["ranks"]
    if not phases or len(ranks) < 2:
        raise ValueError("owner planning requires at least two ranks and a phase")
    rows = {
        p["rank"]: p for phase in phases.values() for p in phase["ranks"]
    }
    if len(rows) != len(ranks):
        raise ValueError("telemetry phases do not cover every rank")
    active = []
    for tag, phase in phases.items():
        if max(p["core_mhz_mean"] for p in phase["ranks"]) >= min_active_mhz:
            active.append(tag)
    if not active:
        raise ValueError("no active telemetry phase for owner planning")
    topology_by_rank = {r["rank"]: rows[r["rank"]].get("path") or "" for r in ranks}
    # Use the PCIe root complex prefix (domain and first PCIe path segment).
    roots = {
        rank: (path.split("/")[0] if path else f"rank{rank}")
        for rank, path in topology_by_rank.items()
    }
    root_members = {}
    for root in roots.values():
        root_members[root] = root_members.get(root, 0) + 1
    candidates = []
    for rank in ranks:
        values = [phases[tag]["ranks"][rank["rank"]] for tag in active]
        cap = max(value["cap_w"] for value in values) or 1.0
        pressure = statistics.mean(value["power_w_mean"] / cap for value in values)
        clock = statistics.mean(value["core_mhz_mean"] for value in values)
        temperature = statistics.mean(
            value["temperature_c_mean"] for value in values
        )
        root = roots[rank["rank"]]
        path = topology_by_rank[rank["rank"]]
        candidates.append(
            {
                "rank": rank["rank"],
                "ordinal": rank.get("ordinal", rank["rank"]),
                "device": rank["device"],
                "pci": path.rsplit("/", 1)[-1] if path else None,
                "root_complex": root,
                "root_peers": root_members[root],
                "power_fraction_mean": pressure,
                "core_mhz_mean": clock,
                "temperature_c_mean": temperature,
            }
        )
    selected = min(
        candidates,
        key=lambda row: (
            -round(row["core_mhz_mean"], 1),
            round(row["power_fraction_mean"], 3),
            row["root_peers"],
            round(row["temperature_c_mean"], 2),
            row["rank"],
        ),
    )
    return {
        "policy": "highest_clock_with_power_topology_tiebreak",
        "phases": active,
        "owner_ordinal": selected["ordinal"],
        "rank": selected["rank"],
        "device": selected["device"],
        "pci": selected["pci"],
        "root_complex": selected["root_complex"],
        "root_peers": selected["root_peers"],
        "power_fraction_mean": selected["power_fraction_mean"],
        "core_mhz_mean": selected["core_mhz_mean"],
        "temperature_c_mean": selected["temperature_c_mean"],
        "candidates": sorted(candidates, key=lambda row: row["rank"]),
    }


def analyze(run_directory, drm=Path("/sys/class/drm")):
    run = run_directory / "run.json"
    report = json.loads(run.read_text())
    command = report["command"]
    devices_path = Path(
        next(arg.split("=", 1)[1] for arg in command if arg.startswith("--devices="))
    )
    models = [
        Path(arg.split("=", 1)[1]) for arg in command if arg.startswith("--model=")
    ]
    ranks = rank_devices(devices_path, models)
    monitors = [row["monitor"] for row in ranks]
    results = json.loads((run_directory / "results.json").read_text())
    windows = phase_windows(results)
    phases = summarize(run_directory / "samples.jsonl", windows, monitors)
    topology_by_monitor = topology(
        {row["monitor"]: row["device"] for row in ranks}, drm
    )
    return {
        "ranks": ranks,
        "topology": topology_by_monitor,
        "phases": phases,
        "balance": balance(phases, ranks, topology_by_monitor),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--drm", type=Path, default=Path("/sys/class/drm"))
    parser.add_argument(
        "--plan-owner",
        action="store_true",
        help="print only the telemetry-driven collective owner plan",
    )
    args = parser.parse_args()
    analysis = analyze(args.run_directory, args.drm)
    output = plan_owner(analysis) if args.plan_owner else analysis
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
