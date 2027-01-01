# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run a four-rank served A/B experiment under the caller's GPU lease.

Pass --probe to run a C1 request driver accepting --base-url and --out.
Without one this performs a coherence smoke test only. Use a separate output
directory for every package. No server is shared across observations.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODES = (
    "off",
    "analyze",
    "horizontal",
    "vertical",
    "both",
    "overlap",
    "both-overlap",
    "region",
    "legacy",
)


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def devices(config, drm=Path("/sys/class/drm")):
    cards = {
        p.read_text().strip(): p.parent for p in drm.glob("card[0-9]*/device/unique_id")
    }
    ids = [d["uri"].removeprefix("amdgpu://GPU-") for d in config["devices"].values()]
    if len(set(ids)) != 4 or len(ids) != 4 or not set(ids) <= cards.keys():
        raise ValueError("expected four distinct AMD GPU identities present in sysfs")
    return {key: next((cards[key] / "hwmon").glob("hwmon*")) for key in ids}


def snapshot(monitors):
    fields = {
        "power1_average": "power_uw",
        "power1_cap": "cap_uw",
        "freq1_input": "core_hz",
        "temp1_input": "temperature_mc",
    }
    return {
        key: {name: int((monitor / file).read_text()) for file, name in fields.items()}
        for key, monitor in monitors.items()
    }


def orders(blocks):
    if blocks < 1:
        raise ValueError("positive block count required")
    return "".join("ABBA" if i % 2 == 0 else "BAAB" for i in range(blocks))


def experiment_order(blocks, single_pass=False):
    if single_pass:
        return "AB"
    return orders(blocks)


def check_ready(base, server, names, timeout):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with status {server.returncode}")
        try:
            with urllib.request.urlopen(base + "/v1/status", timeout=3) as f:
                data = json.load(f)["data"]
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionResetError,
        ):
            time.sleep(0.25)
            continue
        if len(data) == 4 and all(d["loom"]["registration"] == "ready" for d in data):
            if {d["id"] for d in data} != set(names):
                raise RuntimeError("wrong model set")
            reports = [d["loom"].get("compilation") or {} for d in data]
            if any(r.get("errors", 0) for r in reports):
                raise RuntimeError("compilation failed")
            return {"boot_s": time.monotonic() - start, "compilation": reports}
        time.sleep(0.5)
    raise TimeoutError("model registration timed out")


def coherence(base, names, timeout):
    def call(model):
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "What is 17+25? Reply with the number only.",
                }
            ],
            "max_tokens": 64,
            "temperature": 0,
            "top_p": 1,
            "top_k": 1,
        }
        request = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Loom-Session": "known-answer",
            },
        )
        with urllib.request.urlopen(request, timeout=timeout) as stream:
            return json.load(stream)["choices"][0]["message"]["content"]

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = set(pool.map(call, names))
    if len(results) != 1 or "[/THINK]42" not in next(iter(results)):
        raise ValueError("four-rank known-answer check failed")
    return hashlib.sha256(results.pop().encode()).hexdigest()


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def placement_flags(
    control_bytes, stripe_bytes=0, slots=0, phase_select=False, owner_ordinal=0
):
    for value in (control_bytes, stripe_bytes, slots, owner_ordinal):
        if type(value) is not int or not 0 <= value < 2**31:
            raise ValueError("invalid collective memory policy")
    if (stripe_bytes or slots or owner_ordinal) and not control_bytes:
        raise ValueError("placement options require a control prefix")
    if phase_select and not control_bytes:
        raise ValueError("phase-selective placement requires a control prefix")
    if slots > 64:
        raise ValueError("too many collective slots")
    flags = [
        f"--collective_{name}_bytes={value}"
        for name, value in (("control", control_bytes), ("stripe", stripe_bytes))
        if value
    ]
    if slots:
        flags.append(f"--collective_slots={slots}")
    if owner_ordinal:
        flags.append(f"--collective_owner_ordinal={owner_ordinal}")
    if phase_select:
        flags.append("--collective_phase_select")
    return flags


def peak_host_kib(pid):
    # Linux process high-water mark at registration, before model warmup.
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("missing process memory high-water mark")


def run(
    args,
    directory,
    server_path,
    mode,
    models,
    names,
    monitors,
    *,
    control_bytes=0,
    stripe_bytes=0,
    slots=0,
    phase_select=False,
    owner_ordinal=0,
    extra_flags=(),
):
    directory.mkdir()
    settle = getattr(args, "settle_temperature_c", None)
    if settle is not None:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            hottest = max(
                value["temperature_mc"] / 1000 for value in snapshot(monitors).values()
            )
            if hottest <= settle:
                break
            time.sleep(2)
        else:
            raise TimeoutError("GPUs did not settle below requested temperature")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        address = "127.0.0.1:" + str(s.getsockname()[1])
    base = "http://" + address
    cmd = [str(server_path), f"--devices={args.devices}", f"--listen={address}"]
    if mode != "legacy":
        cmd.append("--launch_fusion=" + mode)
    cmd.extend(
        placement_flags(
            control_bytes, stripe_bytes, slots, phase_select, owner_ordinal
        )
    )
    cmd.extend(extra_flags)
    cmd.extend("--model=" + str(path) for path in models)
    report = {
        "mode": mode,
        "server_sha256": digest(server_path),
        "command": cmd,
        "settle_temperature_c": settle,
        "extra_flags": list(extra_flags),
    }
    with (directory / "serve.log").open("wb") as log:
        server = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, cwd=args.devices.parent
        )
        try:
            report.update(check_ready(base, server, names, args.timeout))
            report["boot_peak_host_kib"] = peak_host_kib(server.pid)
            report["gpu_start"] = snapshot(monitors)
            start = time.monotonic()
            report["answer_sha256"] = coherence(base, names, args.timeout)
            report["first_request_s"] = time.monotonic() - start
            if args.probe:
                with (
                    (directory / "probe.log").open("wb") as output,
                    (directory / "samples.jsonl").open("w") as samples,
                ):
                    probe = subprocess.Popen(
                        [
                            sys.executable,
                            str(args.probe),
                            "--base-url",
                            base,
                            "--out",
                            str(directory / "results.json"),
                        ],
                        env={
                            **os.environ,
                            "LOOM_MI100_MODELS": json.dumps(names),
                            "LOOM_MI100_TOKENIZER": str(
                                models[0].parent
                                / json.loads(models[0].read_text())["definition"][
                                    "tokenizer"
                                ]
                            ),
                        },
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
                    start = time.monotonic()
                    try:
                        while probe.poll() is None:
                            elapsed = time.monotonic() - start
                            if elapsed > args.timeout or server.poll() is not None:
                                raise RuntimeError("probe timed out or server exited")
                            print(
                                json.dumps(
                                    {"seconds": elapsed, "gpus": snapshot(monitors)}
                                ),
                                file=samples,
                            )
                            time.sleep(0.25)
                        if (
                            probe.returncode
                            or not (directory / "results.json").is_file()
                        ):
                            raise RuntimeError("probe failed")
                    finally:
                        stop(probe)
            report["gpu_end"] = snapshot(monitors)
            report["peak_host_kib"] = peak_host_kib(server.pid)
            (directory / "run.json").write_text(json.dumps(report, indent=2) + "\n")
            return report
        finally:
            stop(server)


def models_for(devices_path, package):
    return [devices_path.parent / f"{package}-rank{i}" / "model.json" for i in range(4)]


def input_hashes(devices_path, models, servers, probe):
    """Hash every program, tokenizer, device configuration and probe input.

    The code objects a package declares are hashed as its programs are: an
    arm is identified by every byte its server binds.
    """
    paths = [devices_path, *models, *servers]
    for p in models:
        spec = json.loads(p.read_text())["definition"]
        paths.extend(
            p.parent / x
            for x in [
                *spec["sources"],
                *spec.get("code_objects", []),
                spec["prepare"],
                spec["control"],
                spec["tokenizer"],
            ]
        )
    if probe:
        paths.append(probe.resolve())
    return {str(p): digest(p) for p in dict.fromkeys(paths)}


def experiment(args):
    args.devices = args.devices.resolve()
    models = models_for(args.devices, args.package)
    names = [json.loads(p.read_text())["name"] for p in models]
    monitors = devices(json.loads(args.devices.read_text()))
    variants = {
        "A": ((args.reference or args.server).resolve(), args.baseline_mode),
        "B": (args.server.resolve(), args.candidate_mode),
    }
    control = {
        "A": getattr(args, "baseline_control_bytes", 0),
        "B": getattr(args, "candidate_control_bytes", 0),
    }
    stripes = {
        "A": getattr(args, "baseline_stripe_bytes", 0),
        "B": getattr(args, "candidate_stripe_bytes", 0),
    }
    slots = {
        "A": getattr(args, "baseline_slots", 0),
        "B": getattr(args, "candidate_slots", 0),
    }
    phase_select = {
        "A": bool(getattr(args, "baseline_phase_select", False)),
        "B": bool(getattr(args, "candidate_phase_select", False)),
    }
    owners = {
        "A": int(getattr(args, "baseline_owner_ordinal", 0)),
        "B": int(getattr(args, "candidate_owner_ordinal", 0)),
    }
    for arm in variants:
        placement_flags(
            control[arm], stripes[arm], slots[arm], phase_select[arm], owners[arm]
        )
    order = experiment_order(args.blocks, args.single_pass)
    hashes = input_hashes(
        args.devices, models, [v[0] for v in variants.values()], args.probe
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "package": args.package,
                "order": order,
                "arms": {
                    arm: {
                        "server": str(server),
                        "mode": mode,
                        "control_bytes": control[arm],
                        "stripe_bytes": stripes[arm],
                        "slots": slots[arm],
                        "owner_ordinal": owners[arm],
                        "phase_select": phase_select[arm],
                    }
                    for arm, (server, mode) in variants.items()
                },
                "sha256": hashes,
                "kind": "c1" if args.probe else "smoke",
                "settle_temperature_c": getattr(args, "settle_temperature_c", None),
            },
            indent=2,
        )
        + "\n"
    )
    answers = set()
    for i, label in enumerate(order):
        directory = args.output / f"{i:03d}-{label}"
        kwargs = {"control_bytes": control[label]} if control[label] else {}
        if stripes[label]:
            kwargs["stripe_bytes"] = stripes[label]
        if slots[label]:
            kwargs["slots"] = slots[label]
        if owners[label]:
            kwargs["owner_ordinal"] = owners[label]
        if phase_select[label]:
            kwargs["phase_select"] = True
        report = run(
            args, directory, *variants[label], models, names, monitors, **kwargs
        )
        answers.add(report["answer_sha256"])
        if len(answers) != 1:
            raise RuntimeError("known answer changed between runs")
        print(
            directory,
            report["mode"],
            round(report["boot_s"], 2),
            sum(c.get("kernels", 0) for c in report["compilation"]),
            flush=True,
        )
    if any(digest(Path(p)) != value for p, value in hashes.items()):
        raise RuntimeError("inputs changed during the experiment")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", type=Path, required=True)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--baseline-mode", choices=MODES, default="off")
    ap.add_argument("--candidate-mode", choices=MODES, default="both")
    ap.add_argument("--baseline-control-bytes", type=int, default=0)
    ap.add_argument("--candidate-control-bytes", type=int, default=0)
    ap.add_argument("--baseline-stripe-bytes", type=int, default=0)
    ap.add_argument("--candidate-stripe-bytes", type=int, default=0)
    ap.add_argument("--baseline-slots", type=int, default=0)
    ap.add_argument("--candidate-slots", type=int, default=0)
    ap.add_argument("--baseline-phase-select", action="store_true")
    ap.add_argument("--candidate-phase-select", action="store_true")
    ap.add_argument("--baseline-owner-ordinal", type=int, default=0)
    ap.add_argument("--candidate-owner-ordinal", type=int, default=0)
    ap.add_argument(
        "--package", required=True, help="rank directory prefix, e.g. ep4r40"
    )
    ap.add_argument("--devices", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--probe", type=Path)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument(
        "--single-pass",
        action="store_true",
        help="run arm A once then arm B once instead of balanced blocks",
    )
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument(
        "--settle-temperature-c",
        type=float,
        help="wait for every GPU to cool to this temperature before each arm",
    )
    args = ap.parse_args()
    experiment(args)


if __name__ == "__main__":
    main()
