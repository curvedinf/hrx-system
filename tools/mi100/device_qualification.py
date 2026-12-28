# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run the gfx908 differential fixture set and record a qualification report.

The fixtures execute real device dispatches through ``loom-test`` and compare
outputs bitwise. Host-only command-plan fixtures are intentionally excluded:
their authored target records are incompatible with a gfx908 specialization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Mapping

FIXTURES = (
    "loom/src/loom/transforms/kernel/test/fusion_execution.loom",
    "loom/src/loom/transforms/kernel/test/state_execution.loom",
    "loom/src/loom/transforms/scf/test/masked_prefix.loom",
    "loom/src/loom/transforms/scf/test/masked_rows.loom",
    "loom/src/loom/transforms/scf/test/read_ahead.loom",
    "loom/src/loom/transforms/scf/test/shared_projection.loom",
    "loom/src/loom/transforms/vector/test/packed_dot.loom",
    "loom/src/loom/transforms/view/test/publication.loom",
)

_ZERO_FIELDS = (
    "failed_sample_count",
    "failed_trial_count",
    "skipped_case_count",
    "skipped_scenario_count",
    "planning_issue_count",
    "xfail_count",
    "xpass_count",
    "xfail_mismatch_count",
)


class DeviceQualificationError(ValueError):
    """Raised when a device result cannot be validated."""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _result_failures(result: Mapping[str, object]) -> list[str]:
    failures: list[str] = []
    if result.get("format") != "loom.test.v0":
        failures.append("result format is not loom.test.v0")
    trials = result.get("trials")
    if not isinstance(trials, list) or not trials:
        failures.append("no differential trials were executed")
        trials = []
    if result.get("trial_count") != len(trials):
        failures.append("trial_count disagrees with the trial rows")
    for index, trial in enumerate(trials):
        if not isinstance(trial, Mapping):
            failures.append(f"trial {index} is not an object")
            continue
        if trial.get("passed") is not True:
            failures.append(f"trial {index} did not pass")
        expectations = trial.get("expectations")
        if not isinstance(expectations, Mapping):
            failures.append(f"trial {index} has no expectation summary")
            continue
        count = expectations.get("expectation_count")
        passed = expectations.get("passed_count")
        if count != passed or not isinstance(count, int) or count <= 0:
            failures.append(f"trial {index} has failed or missing expectations")
    for field in _ZERO_FIELDS:
        if result.get(field, 0) != 0:
            failures.append(f"{field} is {result.get(field)}")
    return failures


def run_fixture(
    loom_test: Path,
    fixture: Path,
    *,
    device: str,
    target: str,
    timeout: float,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, object]:
    command = [
        str(loom_test),
        str(fixture),
        f"--device={device}",
        f"--target={target}",
    ]
    try:
        completed = runner(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "path": str(fixture),
            "sha256": digest(fixture),
            "command": command,
            "returncode": None,
            "trials": 0,
            "failures": [f"timed out after {timeout} seconds"],
            "passed": False,
        }
    failures: list[str] = []
    result: object = None
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        failures.append(f"invalid loom-test JSON: {error.msg}")
    if completed.returncode != 0:
        failures.append(f"loom-test exited with {completed.returncode}")
    if isinstance(result, Mapping):
        failures.extend(_result_failures(result))
        trials = result.get("trials")
        trial_count = len(trials) if isinstance(trials, list) else 0
        passed_trials = (
            sum(
                1
                for trial in trials
                if isinstance(trial, Mapping) and trial.get("passed")
            )
            if isinstance(trials, list)
            else 0
        )
    else:
        trial_count = 0
        passed_trials = 0
    if completed.stderr.strip():
        failures.append("stderr: " + completed.stderr.strip()[-1000:])
    return {
        "path": str(fixture),
        "sha256": digest(fixture),
        "command": command,
        "returncode": completed.returncode,
        "trials": trial_count,
        "passed_trials": passed_trials,
        "failures": failures,
        "passed": not failures,
    }


def build_report(
    loom_test: Path,
    fixtures: Sequence[str],
    *,
    device: str,
    target: str,
    timeout: float,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, object]:
    if not fixtures:
        raise DeviceQualificationError("at least one fixture is required")
    rows = [
        run_fixture(
            loom_test,
            Path(fixture),
            device=device,
            target=target,
            timeout=timeout,
            runner=runner,
        )
        for fixture in fixtures
    ]
    return {
        "format": "loom.mi100.device_qualification.v0",
        "device": device,
        "target": target,
        "loom_test": {"path": str(loom_test), "sha256": digest(loom_test)},
        "fixtures": rows,
        "summary": {
            "fixture_count": len(rows),
            "passed_fixture_count": sum(1 for row in rows if row["passed"]),
            "trial_count": sum(int(row["trials"]) for row in rows),
            "passed_trial_count": sum(int(row["passed_trials"]) for row in rows),
        },
        "passed": all(row["passed"] for row in rows),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loom-test", type=Path, required=True)
    parser.add_argument("--device", default="amdgpu")
    parser.add_argument("--target", default="amdgpu:gfx908")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--fixture", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    fixtures = tuple(args.fixture) or FIXTURES
    report = build_report(
        args.loom_test,
        fixtures,
        device=args.device,
        target=args.target,
        timeout=args.timeout,
    )
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    if not report["passed"]:
        for row in report["fixtures"]:
            for failure in row["failures"]:
                print(f"{row['path']}: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
