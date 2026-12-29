# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2 WITH LLVM-exception

"""Automated cost calibration from hardware measurements.

This module is the join layer between measured kernels and compiled ones. It
matches each measured kernel and grid of a ``hardware_counters.py`` summary to
compile reports, scales the report's per-workitem counts to a dispatch with the
measured grid, and reports which cost coefficients that evidence can identify
before fitting anything. A coefficient is identifiable only when its column
adds rank to the joined design; collinear columns, such as instruction, memory
and synchronization counts that all scale with one grid, are named instead of
being fitted to an arbitrary solution.

When the design has full rank the base coefficients are fitted by exact
non-negative least squares, so no cost comes out negative. The result also
carries the memory-hierarchy tables and dispatch frequencies calibrated from
the same summary, so a tuning table is produced with every uncalibrated part
listed rather than filled with a guess.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from tools.mi100 import memory_hierarchy
from tools.mi100.execution_frequency import (
    DispatchFrequency,
    extract_dispatch_frequencies,
)
from tools.mi100.kernel_tuning import COST_COEFFICIENT_KEYS

_FORMAT = "loom.mi100.calibration.v0"
# Cost coefficient and the observation feature that multiplies it.
_FEATURES = (
    ("fixed_ns", "fixed"),
    ("instruction_ns", "instruction_effects"),
    ("memory_ns", "memory_bytes"),
    ("sync_ns", "synchronization_effects"),
)
_RANK_TOLERANCE = 1e-9


class CalibrationError(ValueError):
    """Raised when calibration evidence is malformed."""


@dataclass(frozen=True)
class CalibrationObservation:
    """One measured dispatch with its compiled per-dispatch features."""

    function: str
    grid_size: int
    dispatches: int
    duration_ns: float
    features: Mapping[str, float]
    report: str
    # True when the compiled counts ignore loop trip counts.
    lower_bound: bool


def _object(value: object, path: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CalibrationError(f"{path}: expected object")
    return value


def _non_negative_number(value: object, path: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise CalibrationError(f"{path}: expected finite non-negative number")
    return float(value)


def _positive_int(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CalibrationError(f"{path}: expected positive integer")
    return value


def _count(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CalibrationError(f"{path}: expected non-negative integer")
    return float(value)


def _report_features(
    entry: Mapping[str, object], path: str
) -> tuple[dict[str, float], int | None, bool]:
    """Returns per-workitem (features, workgroup_size, lower_bound) of an entry."""
    mix = None
    lower_bound = True
    for field in ("dynamic_instruction_mix", "static_instruction_mix"):
        mix_value = entry.get(field)
        if isinstance(mix_value, Mapping) and "descriptor_count" in mix_value:
            mix = mix_value
            lower_bound = field == "static_instruction_mix"
            break
    if mix is None:
        raise CalibrationError(f"{path}: expected an instruction mix")
    read_bytes = mix.get("memory_read_byte_count")
    write_bytes = mix.get("memory_write_byte_count")
    if read_bytes is None or write_bytes is None:
        raise CalibrationError(f"{path}.{field}: expected memory byte counts")
    barriers = mix.get("execution_barrier_count")
    if barriers is None:
        raise CalibrationError(f"{path}.{field}: expected execution_barrier_count")
    features = {
        "fixed": 1.0,
        "instruction_effects": _count(
            mix["descriptor_count"], f"{path}.{field}.descriptor_count"
        ),
        "memory_bytes": _count(read_bytes, f"{path}.{field}.memory_read_byte_count")
        + _count(write_bytes, f"{path}.{field}.memory_write_byte_count"),
        "synchronization_effects": _count(
            barriers, f"{path}.{field}.execution_barrier_count"
        ),
    }
    workload_value = entry.get("workload")
    size = None
    if isinstance(workload_value, Mapping):
        size_value = workload_value.get("workgroup_size")
        if isinstance(size_value, Mapping) and "flat" in size_value:
            size = _positive_int(
                size_value["flat"], f"{path}.workload.workgroup_size.flat"
            )
    return features, size, lower_bound


def _load_reports(
    reports: Sequence[Mapping[str, object] | Path | str],
) -> list[tuple[str, Mapping[str, object]]]:
    loaded = []
    for item in reports:
        if isinstance(item, Mapping):
            name = "<memory>"
            report = item
        else:
            path = Path(item)
            with path.open("r", encoding="utf-8") as handle:
                report = json.load(handle)
            name = path.name
        loaded.append((name, _object(report, "report")))
    return loaded


def join_observations(
    summary: Mapping[str, object],
    reports: Sequence[Mapping[str, object] | Path | str],
) -> tuple[list[CalibrationObservation], list[dict[str, object]]]:
    """Joins measured kernels to compile reports by function and features.

    A measured kernel joins a compile report only when the function and the
    workgroup size match and every report of that function agrees on its
    per-workitem features. Per-dispatch features scale the per-workitem counts
    by the measured grid, which the reports lack for runtime-sized launches.
    """
    kernels = summary.get("kernels")
    if not isinstance(kernels, list):
        raise CalibrationError("summary.kernels: expected array")
    candidates: dict[str, dict[int, list[tuple[str, dict[str, float], bool]]]] = {}
    for name, report in _load_reports(reports):
        entries = _object(report.get("entries"), f"{name}.entries")
        rows = entries.get("rows")
        if not isinstance(rows, list):
            raise CalibrationError(f"{name}.entries.rows: expected array")
        for index, entry_value in enumerate(rows):
            entry = _object(entry_value, f"{name}.entries.rows[{index}]")
            function = entry.get("function") or entry.get("source_function")
            if not isinstance(function, str) or not function:
                raise CalibrationError(
                    f"{name}.entries.rows[{index}].function: expected non-empty string"
                )
            features, size, lower_bound = _report_features(
                entry, f"{name}.entries.rows[{index}]"
            )
            if size is None:
                continue
            candidates.setdefault(function, {}).setdefault(size, []).append(
                (name, features, lower_bound)
            )
    joined: list[CalibrationObservation] = []
    unjoined: list[dict[str, object]] = []
    seen: set[tuple[str, int]] = set()
    for index, kernel_value in enumerate(kernels):
        path = f"summary.kernels[{index}]"
        kernel = _object(kernel_value, path)
        function = kernel.get("kernel")
        if not isinstance(function, str) or not function:
            raise CalibrationError(f"{path}.kernel: expected non-empty string")
        grid_size = _positive_int(kernel.get("grid_size"), f"{path}.grid_size")
        dispatches = _positive_int(kernel.get("dispatches"), f"{path}.dispatches")
        workgroup_size = _positive_int(
            kernel.get("workgroup_size"), f"{path}.workgroup_size"
        )
        duration_value = kernel.get("duration_ns")
        duration = (
            duration_value.get("mean") if isinstance(duration_value, Mapping) else None
        )
        duration = _non_negative_number(duration, f"{path}.duration_ns.mean")
        if duration == 0.0:
            raise CalibrationError(f"{path}.duration_ns.mean: expected positive")
        if (function, grid_size) in seen:
            raise CalibrationError(
                f"{path}: duplicate measured {function} grid {grid_size}"
            )
        seen.add((function, grid_size))
        matches = candidates.get(function, {}).get(workgroup_size, [])
        distinct = {json.dumps(features, sort_keys=True) for _, features, _ in matches}
        if not matches:
            unjoined.append(
                {
                    "function": function,
                    "grid_size": grid_size,
                    "reason": "no_compile_report",
                }
            )
            continue
        if len(distinct) != 1:
            unjoined.append(
                {
                    "function": function,
                    "grid_size": grid_size,
                    "reason": "ambiguous_compile_reports",
                    "reports": sorted({name for name, _, _ in matches}),
                }
            )
            continue
        name, features, lower_bound = matches[0]
        workitems = grid_size * workgroup_size
        joined.append(
            CalibrationObservation(
                function=function,
                grid_size=grid_size,
                dispatches=dispatches,
                duration_ns=duration,
                features={
                    key: value * workitems if key != "fixed" else value
                    for key, value in features.items()
                },
                report=name,
                lower_bound=lower_bound,
            )
        )
    return joined, unjoined


def _rank(matrix: Sequence[Sequence[float]]) -> int:
    """Rank of a column-scaled matrix by Gaussian elimination."""
    if not matrix:
        return 0
    width = len(matrix[0])
    scales = [max(abs(row[col]) for row in matrix) for col in range(width)]
    rows = [
        [row[col] / scales[col] if scales[col] else 0.0 for col in range(width)]
        for row in matrix
    ]
    rank = 0
    for col in range(width):
        if scales[col] == 0.0 or rank == len(rows):
            continue
        pivot = max(range(rank, len(rows)), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) <= _RANK_TOLERANCE:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r][col]:
                factor = rows[r][col] / rows[rank][col]
                for c in range(col, width):
                    rows[r][c] -= factor * rows[rank][c]
        rank += 1
    return rank


def identifiability(
    observations: Sequence[CalibrationObservation],
) -> dict[str, object]:
    """Reports which cost coefficients the joined evidence can separate."""
    feature_keys = [feature for _, feature in _FEATURES]
    coefficient_keys = [key for key, _ in _FEATURES]
    columns = [[o.features[key] for key in feature_keys] for o in observations]
    full_rank = _rank(columns)
    unidentifiable = [
        key
        for index, key in enumerate(coefficient_keys)
        if _rank(
            [
                [row[i] for i in range(len(feature_keys)) if i != index]
                for row in columns
            ]
        )
        == full_rank
    ]
    return {
        "observation_count": len(observations),
        "required_rank": len(feature_keys),
        "rank": full_rank,
        "identifiable": full_rank == len(feature_keys),
        "identifiable_coefficients": [
            k for k in coefficient_keys if k not in unidentifiable
        ],
        "unidentifiable_coefficients": unidentifiable,
    }


def _solve(
    design: Sequence[Sequence[float]], targets: Sequence[float]
) -> list[float] | None:
    """Least squares on a row-major design with column scaling, or None."""
    if not design:
        return None
    width = len(design[0])
    rows = len(design)
    if rows < width:
        return None
    columns = [list(column) for column in zip(*design)]
    scales = [max((abs(value) for value in column), default=0.0) for column in columns]
    if any(scale == 0.0 for scale in scales):
        return None
    scaled = [
        [value / scale for value in column] for column, scale in zip(columns, scales)
    ]
    normal = [
        [sum(a * b for a, b in zip(scaled[i], scaled[j])) for j in range(width)]
        for i in range(width)
    ]
    rhs = [sum(a * t for a, t in zip(column, targets)) for column in scaled]
    matrix = [normal[i] + [rhs[i]] for i in range(width)]
    for col in range(width):
        pivot = max(range(col, width), key=lambda r: abs(matrix[r][col]))
        if abs(matrix[pivot][col]) <= 1e-12:
            return None
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        for r in range(col + 1, width):
            factor = matrix[r][col] / matrix[col][col]
            if factor == 0.0:
                continue
            for k in range(col, width + 1):
                matrix[r][k] -= factor * matrix[col][k]
    solution = [0.0] * width
    for i in range(width - 1, -1, -1):
        residual = matrix[i][width] - sum(
            matrix[i][k] * solution[k] for k in range(i + 1, width)
        )
        solution[i] = residual / matrix[i][i]
    return [value / scale for value, scale in zip(solution, scales)]


def fit_nonnegative(
    design: Sequence[Sequence[float]], targets: Sequence[float]
) -> list[float] | None:
    """Exact non-negative least squares over a row-major design.

    Every subset of coefficients allowed to be free is solved on its own; the
    first subset whose solution is non-negative and satisfies the zero-bound
    condition is the global optimum of this convex problem, because any such
    point meets the KKT conditions. Returns None when no free subset has full
    rank.
    """
    if not design:
        return None
    width = len(design[0])
    for size in range(width, 0, -1):
        best: tuple[float, list[float]] | None = None
        for free in itertools.combinations(range(width), size):
            sub_solution = _solve([[row[i] for i in free] for row in design], targets)
            if sub_solution is None or any(v < -1e-12 for v in sub_solution):
                continue
            solution = [0.0] * width
            for index, value in zip(free, sub_solution):
                solution[index] = max(value, 0.0)
            residuals = [
                sum(value * coefficient for value, coefficient in zip(row, solution))
                - target
                for row, target in zip(design, targets)
            ]
            # A held coefficient must not reduce the error by leaving zero.
            held = [
                sum(row[i] * residual for row, residual in zip(design, residuals))
                for i in range(width)
                if i not in free
            ]
            if any(value < -1e-9 * max(1.0, abs(value)) for value in held):
                continue
            error = sum(residual * residual for residual in residuals)
            if best is None or error < best[0]:
                best = (error, solution)
        if best is not None:
            return best[1]
    return None


def calibrate_base_coefficients(
    observations: Sequence[CalibrationObservation],
) -> dict[str, object]:
    """Fits the base coefficients when identifiable, or reports why not."""
    observations = list(observations)
    info = identifiability(observations)
    result: dict[str, object] = {"identifiability": info}
    if not info["identifiable"]:
        result["coefficients"] = None
        result["status"] = "unidentifiable"
        return result
    feature_keys = [feature for _, feature in _FEATURES]
    columns = [[o.features[key] for key in feature_keys] for o in observations]
    targets = [o.duration_ns for o in observations]
    solution = fit_nonnegative(columns, targets)
    if solution is None:
        result["coefficients"] = None
        result["status"] = "unidentifiable"
        return result
    coefficients = dict(zip(COST_COEFFICIENT_KEYS, solution))
    errors = []
    rows = []
    for observation in observations:
        predicted = sum(
            coefficients[key] * observation.features[feature]
            for key, feature in _FEATURES
        )
        residual = predicted - observation.duration_ns
        errors.append(abs(residual))
        rows.append(
            {
                "function": observation.function,
                "grid_size": observation.grid_size,
                "measured_ns": observation.duration_ns,
                "predicted_ns": predicted,
                "residual_ns": residual,
            }
        )
    mean_measured = sum(targets) / len(targets)
    sse = sum((p - t) ** 2 for p, t in zip((r["predicted_ns"] for r in rows), targets))
    sst = sum((t - mean_measured) ** 2 for t in targets)
    result.update(
        {
            "coefficients": coefficients,
            "status": "calibrated",
            "mean_absolute_error_ns": sum(errors) / len(errors),
            "max_absolute_error_ns": max(errors),
            "r_squared": 1.0 - sse / sst if sst > 0.0 else None,
            "rows": rows,
            "lower_bound_features": any(o.lower_bound for o in observations),
            "measurement": "calibrated_from_hardware_counters",
        }
    )
    return result


def calibrate(
    summary: Mapping[str, object],
    reports: Sequence[Mapping[str, object] | Path | str],
) -> dict[str, object]:
    """Produces a tuning table from one summary, with uncalibrated parts named."""
    joined, unjoined = join_observations(summary, reports)
    base = calibrate_base_coefficients(joined)
    frequencies: list[DispatchFrequency] = extract_dispatch_frequencies(summary)
    hierarchy_observations = memory_hierarchy.extract_observations(summary)
    hierarchy: dict[str, object] = {"status": "insufficient_observations"}
    if len(hierarchy_observations) >= memory_hierarchy.MIN_OBSERVATIONS:
        model = memory_hierarchy.calibrate_memory_hierarchy(hierarchy_observations)
        hierarchy = {
            "status": "calibrated",
            "model": model,
            **memory_hierarchy.build_cost_tables(model, hierarchy_observations),
        }
    uncalibrated = []
    if base["coefficients"] is None:
        uncalibrated.append("cost_coefficients")
    if hierarchy["status"] != "calibrated":
        uncalibrated.append("memory_hierarchy_costs")
        uncalibrated.append("cache_reuse")
    table: dict[str, object] = {
        "kind": "loom.mi100.kernel_tuning.calibrated",
        "cost_coefficients": base["coefficients"],
    }
    if hierarchy["status"] == "calibrated":
        table["memory_hierarchy_costs"] = hierarchy["memory_hierarchy_costs"]
        table["cache_reuse"] = hierarchy["cache_reuse"]
    return {
        "format": _FORMAT,
        "base_coefficients": base,
        "memory_hierarchy": hierarchy,
        "dispatch_frequencies": [
            {
                "function": f.function,
                "grid_size": f.grid_size,
                "dispatches": f.dispatches,
                "mean_duration_ns": f.mean_duration_ns,
            }
            for f in frequencies
        ],
        "unjoined_kernels": unjoined,
        "uncalibrated": uncalibrated,
        "tuning_table": table,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--report", type=Path, action="append", default=[])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    with args.summary.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    result = calibrate(summary, args.report)
    result["inputs"] = {
        "summary": str(args.summary),
        "reports": [str(p) for p in args.report],
    }
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    base = result["base_coefficients"]
    info = base["identifiability"]
    print(
        f"base coefficients: {base['status']} (rank {info['rank']} of "
        f"{info['required_rank']} over {info['observation_count']} joined rows)"
    )
    if base["coefficients"] is not None:
        for key, value in base["coefficients"].items():
            print(f"  {key}: {value:.6g}")
    print(f"memory hierarchy: {result['memory_hierarchy']['status']}")
    print(f"uncalibrated: {', '.join(result['uncalibrated']) or 'none'}")
    for row in result["unjoined_kernels"]:
        print(f"  unjoined {row['function']} grid {row['grid_size']}: {row['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
