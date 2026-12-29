# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Predict final register counts from scheduled register-pressure peaks.

The scheduler's peak live units are a compile-time prediction. Final register
counts are artifact facts recorded after target allocation. This module fits a
small per-register-class linear model from recorded compile reports so a
pressure estimate can be compared with the allocation it produced. It does not
replace allocation and never claims a hardware measurement.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path


class RegisterPressureError(ValueError):
    """Raised when register-pressure evidence or a model is invalid."""


class RegisterReportError(ValueError):
    """Raised when a compile report is malformed."""


def _count(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RegisterPressureError(f"{path}: expected non-negative integer")
    return value


def _class_name(value: object, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise RegisterPressureError(f"{path}: expected non-empty string")
    return value


def calibrate_register_pressure(
    observations: Iterable[Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    """Fits ``final = slope * peak + intercept`` for each register class."""
    grouped: dict[str, list[tuple[int, int]]] = {}
    for observation in observations:
        if not isinstance(observation, Mapping):
            raise RegisterPressureError("register observation: expected object")
        register_class = _class_name(
            observation.get("register_class"), "register observation.register_class"
        )
        peak = _count(
            observation.get("predicted_peak"), "register observation.predicted_peak"
        )
        final = _count(
            observation.get("final_count"), "register observation.final_count"
        )
        grouped.setdefault(register_class, []).append((peak, final))
    model: dict[str, dict[str, object]] = {}
    for register_class, rows in sorted(grouped.items()):
        if len(rows) < 2:
            raise RegisterPressureError(
                f"register pressure {register_class}: expected at least two "
                "observations"
            )
        n = len(rows)
        sum_x = sum(float(peak) for peak, _ in rows)
        sum_y = sum(float(final) for _, final in rows)
        sum_xx = sum(float(peak) * float(peak) for peak, _ in rows)
        sum_xy = sum(float(peak) * float(final) for peak, final in rows)
        denominator = n * sum_xx - sum_x * sum_x
        if abs(denominator) < 1e-12:
            raise RegisterPressureError(
                f"register pressure {register_class}: constant predicted peak"
            )
        slope = (n * sum_xy - sum_x * sum_y) / denominator
        intercept = (sum_y - slope * sum_x) / n
        if not math.isfinite(slope) or not math.isfinite(intercept):
            raise RegisterPressureError(
                f"register pressure {register_class}: non-finite coefficient"
            )
        model[register_class] = {
            "slope": slope,
            "intercept": intercept,
            "observation_count": n,
        }
    return model


def predict_register_pressure(
    model: Mapping[str, Mapping[str, object]],
    register_class: str,
    predicted_peak: int,
) -> dict[str, object]:
    """Returns the predicted final count and its unrounded value."""
    if register_class not in model:
        raise RegisterPressureError(f"register pressure {register_class}: no model")
    coefficients = model[register_class]
    slope = coefficients.get("slope")
    intercept = coefficients.get("intercept")
    if not isinstance(slope, (int, float)) or not isinstance(intercept, (int, float)):
        raise RegisterPressureError(
            f"register pressure {register_class}: invalid coefficients"
        )
    raw = float(slope) * float(predicted_peak) + float(intercept)
    rounded = max(0, int(round(raw)))
    return {
        "register_class": register_class,
        "predicted_peak": predicted_peak,
        "predicted_final": rounded,
        "raw_predicted_final": raw,
    }


def evaluate_register_pressure(
    model: Mapping[str, Mapping[str, object]],
    observations: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Returns per-class prediction error against recorded final counts."""
    rows: list[dict[str, object]] = []
    for observation in observations:
        if not isinstance(observation, Mapping):
            raise RegisterPressureError("register observation: expected object")
        register_class = _class_name(
            observation.get("register_class"), "register observation.register_class"
        )
        peak = _count(
            observation.get("predicted_peak"), "register observation.predicted_peak"
        )
        final = _count(
            observation.get("final_count"), "register observation.final_count"
        )
        prediction = predict_register_pressure(model, register_class, peak)
        predicted_final = int(prediction["predicted_final"])
        rows.append(
            {
                "register_class": register_class,
                "predicted_peak": peak,
                "final_count": final,
                "predicted_final": predicted_final,
                "error": predicted_final - final,
                "absolute_error": abs(predicted_final - final),
            }
        )
    classes: dict[str, dict[str, object]] = {}
    for register_class in sorted({str(row["register_class"]) for row in rows}):
        class_rows = [row for row in rows if row["register_class"] == register_class]
        errors = [int(row["absolute_error"]) for row in class_rows]
        classes[register_class] = {
            "observation_count": len(class_rows),
            "mean_absolute_error": (sum(errors) / len(errors) if errors else 0.0),
            "max_absolute_error": max(errors) if errors else 0,
        }
    return {
        "format": "loom.mi100.register_pressure.v0",
        "classes": classes,
        "rows": rows,
    }


def extract_observations(report: object) -> list[dict[str, object]]:
    """Extracts scalar and vector register observations from a compile report."""
    if not isinstance(report, Mapping):
        raise RegisterReportError("report: expected object")
    entries = report.get("entries")
    if not isinstance(entries, Mapping):
        raise RegisterReportError("report.entries: expected object")
    rows_value = entries.get("rows")
    if not isinstance(rows_value, list):
        raise RegisterReportError("report.entries.rows: expected array")
    observations: list[dict[str, object]] = []
    for index, entry_value in enumerate(rows_value):
        if not isinstance(entry_value, Mapping):
            raise RegisterReportError(f"report.entries.rows[{index}]: expected object")
        resources = entry_value.get("target_resources")
        if not isinstance(resources, Mapping):
            continue
        for name in ("scalar", "vector"):
            resource = resources.get(name)
            if not isinstance(resource, Mapping):
                continue
            path = f"report.entries.rows[{index}].target_resources.{name}"
            register_class = _class_name(
                resource.get("register_class"), f"{path}.register_class"
            )
            final = resource.get("final")
            if not isinstance(final, Mapping):
                continue
            final_count = _count(
                final.get("register_count"), f"{path}.final.register_count"
            )
            pressure = resource.get("scheduled_pressure")
            if not isinstance(pressure, Mapping):
                continue
            peak = _count(
                pressure.get("peak_live_units"),
                f"{path}.scheduled_pressure.peak_live_units",
            )
            observations.append(
                {
                    "register_class": register_class,
                    "predicted_peak": peak,
                    "final_count": final_count,
                }
            )
    return observations


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    observations: list[dict[str, object]] = []
    for path in args.reports:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise RegisterReportError(f"cannot read {path}: {error}") from error
        except json.JSONDecodeError as error:
            raise RegisterReportError(
                f"{path}:{error.lineno}:{error.colno}: invalid JSON: {error.msg}"
            ) from error
        observations.extend(extract_observations(report))
    model = calibrate_register_pressure(observations)
    evaluation = evaluate_register_pressure(model, observations)
    if args.json:
        print(
            json.dumps(
                {"model": model, "evaluation": evaluation},
                indent=2,
                sort_keys=True,
            )
        )
    else:
        for register_class, coefficients in sorted(model.items()):
            metrics = evaluation["classes"][register_class]
            print(
                f"{register_class}: final = {coefficients['slope']:.4f} * peak "
                f"+ {coefficients['intercept']:.4f} "
                f"observations={coefficients['observation_count']} "
                f"mae={metrics['mean_absolute_error']:.2f} "
                f"max_error={metrics['max_absolute_error']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
