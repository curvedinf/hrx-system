# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2 WITH LLVM-exception

"""Two-level memory-hierarchy costing from gfx908 hardware counters.

On MI100 the L2 (TCC) counters separate cache reuse from DRAM traffic. Every
``TCC_MISS`` becomes a DRAM read request (``TCC_EA0_RDREQ_DRAM``), every
``TCC_HIT`` is served by L2 without touching DRAM, and each request moves one
64-byte line, so ``FetchSize`` in KiB equals the DRAM read bytes. This module
turns those counters into per-level byte observations and fits a physically
ordered cost model with an exact active-set least-squares solver::

    duration_ns = fixed_ns + l2_hit_byte_ns * l2_hit_bytes
                + dram_byte_ns * dram_bytes,     0 <= l2_hit_byte_ns <= dram_byte_ns

A cache level can never be slower than DRAM, so the fit is constrained to that
order. When the measurements cannot separate the two levels the solution lands
on the ``l2_hit_byte_ns == dram_byte_ns`` boundary and the model reports
``levels_separated: false`` instead of inventing a cheaper cache level.

:func:`build_cost_tables` emits the ``memory_hierarchy_costs`` and
``cache_reuse`` tables consumed by :func:`tools.mi100.cost_model.estimate_execution_cost`,
which splits compile-report issued bytes by the measured hit rate of the same
kernel and grid. Predictions are offline estimates, not measured kernel times.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

# Each L2 request on gfx908 moves one 64-byte line in both directions.
DEFAULT_LINE_BYTES = 64.0
# Two levels plus an intercept need at least one more row than parameters.
MIN_OBSERVATIONS = 4
# Relative agreement required between independent counter derivations.
_COUNTER_TOLERANCE = 0.1
# Absolute slack when checking the physical ordering of fitted costs.
_ORDER_TOLERANCE = 1e-9

_FORMAT = "loom.mi100.memory_hierarchy.v0"


class MemoryHierarchyError(ValueError):
    """Raised when counter evidence or a hierarchy cost model is invalid."""


@dataclass(frozen=True)
class HierarchyObservation:
    """Per-dispatch mean traffic of one kernel and grid, split by level."""

    kernel: str
    grid_size: int
    workgroup_size: int
    dispatch_count: int
    l2_hit_bytes: float
    dram_read_bytes: float
    dram_write_bytes: float
    duration_ns: float

    @property
    def dram_bytes(self) -> float:
        return self.dram_read_bytes + self.dram_write_bytes

    @property
    def served_bytes(self) -> float:
        """Read bytes requested from L2, whether hit or missed."""
        return self.l2_hit_bytes + self.dram_read_bytes

    @property
    def l2_hit_rate(self) -> float:
        served = self.served_bytes
        return self.l2_hit_bytes / served if served > 0.0 else 0.0


def _mapping(value: object, path: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise MemoryHierarchyError(f"{path}: expected object")
    return value


def _int(value: object, path: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "positive" if minimum > 0 else "non-negative"
        raise MemoryHierarchyError(f"{path}: expected {qualifier} integer")
    return value


def _non_negative_number(value: object, path: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise MemoryHierarchyError(f"{path}: expected finite non-negative number")
    return float(value)


def _counter_mean(counters: Mapping[str, object], name: str, path: str) -> float:
    stats = _mapping(counters.get(name), f"{path}.{name}")
    return _non_negative_number(stats.get("mean"), f"{path}.{name}.mean")


def _agree(left: float, right: float) -> bool:
    reference = max(left, right)
    return reference == 0.0 or abs(left - right) <= _COUNTER_TOLERANCE * reference


def extract_observations(
    summary: Mapping[str, object], *, line_bytes: float = DEFAULT_LINE_BYTES
) -> list[HierarchyObservation]:
    """Splits each kernel and grid of a hardware summary into level bytes.

    The line size is validated against ``FetchSize`` and against the identity
    that every L2 miss becomes a DRAM read request, so a target with a different
    line size is rejected instead of silently mis-costed.
    """
    line_bytes = _non_negative_number(line_bytes, "line_bytes")
    if line_bytes == 0.0:
        raise MemoryHierarchyError("line_bytes: expected positive number")
    kernels = summary.get("kernels")
    if not isinstance(kernels, list):
        raise MemoryHierarchyError("summary.kernels: expected array")
    observations: list[HierarchyObservation] = []
    for index, kernel_value in enumerate(kernels):
        path = f"summary.kernels[{index}]"
        kernel = _mapping(kernel_value, path)
        name = kernel.get("kernel")
        if not isinstance(name, str) or not name:
            raise MemoryHierarchyError(f"{path}.kernel: expected non-empty string")
        grid_size = _int(kernel.get("grid_size"), f"{path}.grid_size", minimum=1)
        workgroup_size = _int(
            kernel.get("workgroup_size"), f"{path}.workgroup_size", minimum=1
        )
        dispatch_count = _int(kernel.get("dispatches"), f"{path}.dispatches", minimum=0)
        counters = _mapping(kernel.get("counters"), f"{path}.counters")
        hit_requests = _counter_mean(counters, "TCC_HIT_sum", path)
        miss_requests = _counter_mean(counters, "TCC_MISS_sum", path)
        read_requests = _counter_mean(counters, "TCC_EA0_RDREQ_DRAM_sum", path)
        # Kernels that never write have no DRAM write counter at all.
        write_requests = (
            _counter_mean(counters, "TCC_EA0_WRREQ_DRAM_sum", path)
            if "TCC_EA0_WRREQ_DRAM_sum" in counters
            else 0.0
        )
        l2_hit_bytes = hit_requests * line_bytes
        dram_read_bytes = read_requests * line_bytes
        dram_write_bytes = write_requests * line_bytes
        derived_value = kernel.get("derived")
        if isinstance(derived_value, Mapping):
            fetch_bytes = derived_value.get("fetch_bytes_mean")
            if fetch_bytes is not None:
                fetch_bytes = _non_negative_number(
                    fetch_bytes, f"{path}.derived.fetch_bytes_mean"
                )
                if not _agree(dram_read_bytes, fetch_bytes):
                    raise MemoryHierarchyError(
                        f"{path}: DRAM read requests times {line_bytes:g} bytes "
                        f"({dram_read_bytes:.0f}) disagree with FetchSize "
                        f"({fetch_bytes:.0f}); check --line-bytes"
                    )
        if not _agree(miss_requests, read_requests):
            raise MemoryHierarchyError(
                f"{path}: TCC_MISS ({miss_requests:.0f}) and DRAM read requests "
                f"({read_requests:.0f}) disagree; L2 misses must reach DRAM"
            )
        duration_value = kernel.get("duration_ns")
        duration = _mapping(duration_value, f"{path}.duration_ns").get("mean")
        duration = _non_negative_number(duration, f"{path}.duration_ns.mean")
        if duration == 0.0:
            raise MemoryHierarchyError(f"{path}.duration_ns.mean: expected positive")
        observations.append(
            HierarchyObservation(
                kernel=name,
                grid_size=grid_size,
                workgroup_size=workgroup_size,
                dispatch_count=dispatch_count,
                l2_hit_bytes=l2_hit_bytes,
                dram_read_bytes=dram_read_bytes,
                dram_write_bytes=dram_write_bytes,
                duration_ns=duration,
            )
        )
    return observations


def _least_squares(
    columns: Sequence[Sequence[float]], targets: Sequence[float]
) -> list[float] | None:
    """Solves the normal equations with pivoting and column scaling.

    Returns ``None`` when the design is rank deficient, which lets the caller
    treat that candidate as infeasible instead of dividing by a near-zero
    pivot.
    """
    row_count = len(targets)
    width = len(columns)
    if row_count < width:
        return None
    scales: list[float] = []
    scaled_columns: list[list[float]] = []
    for column in columns:
        scale = max((abs(value) for value in column), default=0.0)
        if scale == 0.0:
            return None
        scales.append(scale)
        scaled_columns.append([value / scale for value in column])
    normal = [
        [
            sum(left[row] * right[row] for row in range(row_count))
            for right in scaled_columns
        ]
        for left in scaled_columns
    ]
    rhs = [
        sum(column[row] * targets[row] for row in range(row_count))
        for column in scaled_columns
    ]
    matrix = [normal[row] + [rhs[row]] for row in range(width)]
    for col in range(width):
        pivot_row = max(range(col, width), key=lambda r: abs(matrix[r][col]))
        if abs(matrix[pivot_row][col]) <= 1e-12:
            return None
        matrix[col], matrix[pivot_row] = matrix[pivot_row], matrix[col]
        pivot = matrix[col][col]
        for row in range(col + 1, width):
            factor = matrix[row][col] / pivot
            if factor == 0.0:
                continue
            for k in range(col, width + 1):
                matrix[row][k] -= factor * matrix[col][k]
    scaled_solution = [0.0] * width
    for row in range(width - 1, -1, -1):
        residual = matrix[row][width] - sum(
            matrix[row][k] * scaled_solution[k] for k in range(row + 1, width)
        )
        scaled_solution[row] = residual / matrix[row][row]
    return [solution / scale for solution, scale in zip(scaled_solution, scales)]


def _expand(solution: Sequence[float], kind: str) -> tuple[float, float, float]:
    """Maps a reduced solution to (fixed_ns, l2_hit_byte_ns, dram_byte_ns)."""
    if kind == "free":
        return solution[0], solution[1], solution[2]
    if kind == "l2_zero":
        return solution[0], 0.0, solution[1]
    if kind == "l2_equal":
        return solution[0], solution[1], solution[1]
    if kind == "fixed_zero":
        return 0.0, solution[0], solution[1]
    if kind == "fixed_zero_l2_zero":
        return 0.0, 0.0, solution[0]
    if kind == "fixed_zero_l2_equal":
        return 0.0, solution[0], solution[0]
    if kind == "fixed_only":
        return solution[0], 0.0, 0.0
    raise MemoryHierarchyError(f"calibration: unknown candidate {kind}")


# Every active set of the three ordering constraints. The free fit is tried
# first; each remaining candidate fixes one or more constraints at their bound
# and solves the reduced problem. The feasible candidate with the lowest
# squared error is the constrained optimum. Because bytes and durations are
# non-negative, the fixed-only vertex is always feasible, so the complete set
# guarantees a solution.
_CANDIDATES = (
    ("none", "free"),
    ("l2_hit_byte_ns = 0", "l2_zero"),
    ("l2_hit_byte_ns = dram_byte_ns", "l2_equal"),
    ("fixed_ns = 0", "fixed_zero"),
    ("fixed_ns = 0, l2_hit_byte_ns = 0", "fixed_zero_l2_zero"),
    ("fixed_ns = 0, l2_hit_byte_ns = dram_byte_ns", "fixed_zero_l2_equal"),
    ("l2_hit_byte_ns = 0, dram_byte_ns = 0", "fixed_only"),
)


def calibrate_memory_hierarchy(
    observations: Iterable[HierarchyObservation],
) -> dict[str, object]:
    """Fits per-level byte costs under ``0 <= l2_hit_byte_ns <= dram_byte_ns``."""
    observations = list(observations)
    if len(observations) < MIN_OBSERVATIONS:
        raise MemoryHierarchyError(
            f"calibration: expected at least {MIN_OBSERVATIONS} observations, "
            f"got {len(observations)}"
        )
    for observation in observations:
        if not isinstance(observation, HierarchyObservation):
            raise MemoryHierarchyError("calibration: expected hierarchy observations")
    targets = [observation.duration_ns for observation in observations]
    hit = [observation.l2_hit_bytes for observation in observations]
    dram = [observation.dram_bytes for observation in observations]
    served = [left + right for left, right in zip(hit, dram)]
    ones = [1.0] * len(observations)
    layouts = {
        "free": (ones, hit, dram),
        "l2_zero": (ones, dram),
        "l2_equal": (ones, served),
        "fixed_zero": (hit, dram),
        "fixed_zero_l2_zero": (dram,),
        "fixed_zero_l2_equal": (served,),
        "fixed_only": (ones,),
    }
    best: tuple[float, float, float, float, str] | None = None
    for constraint, kind in _CANDIDATES:
        solution = _least_squares(layouts[kind], targets)
        if solution is None:
            continue
        fixed, l2_cost, dram_cost = _expand(solution, kind)
        if (
            fixed < -_ORDER_TOLERANCE
            or l2_cost < -_ORDER_TOLERANCE
            or dram_cost < -_ORDER_TOLERANCE
            or l2_cost > dram_cost + _ORDER_TOLERANCE
        ):
            continue
        fixed, l2_cost, dram_cost = (
            max(fixed, 0.0),
            max(l2_cost, 0.0),
            max(dram_cost, 0.0),
        )
        error = 0.0
        for index, target in enumerate(targets):
            residual = fixed + l2_cost * hit[index] + dram_cost * dram[index] - target
            error += residual * residual
        if best is None or error < best[0]:
            best = (error, fixed, l2_cost, dram_cost, constraint)
    if best is None:
        raise MemoryHierarchyError(
            "calibration: no fit satisfies 0 <= l2_hit_byte_ns <= dram_byte_ns"
        )
    _, fixed, l2_cost, dram_cost, constraint = best
    separated = l2_cost > 0.0 and l2_cost < dram_cost
    return {
        "format": _FORMAT,
        "fixed_ns": fixed,
        "levels": {
            "l2_hit": {
                "byte_ns": l2_cost,
                "bytes_per_ns": 1.0 / l2_cost if l2_cost > 0.0 else None,
            },
            "dram": {
                "byte_ns": dram_cost,
                "bytes_per_ns": 1.0 / dram_cost if dram_cost > 0.0 else None,
            },
        },
        "active_constraints": [] if constraint == "none" else [constraint],
        "levels_separated": separated,
        "observation_count": len(observations),
        "measurement": "calibrated_from_hardware_counters",
    }


def predict_memory_hierarchy(
    model: Mapping[str, object],
    *,
    l2_hit_bytes: float,
    dram_bytes: float,
) -> float:
    """Returns the modeled duration for the given per-level bytes."""
    if not isinstance(model, Mapping):
        raise MemoryHierarchyError("model: expected object")
    l2_hit_bytes = _non_negative_number(l2_hit_bytes, "l2_hit_bytes")
    dram_bytes = _non_negative_number(dram_bytes, "dram_bytes")
    fixed = _non_negative_number(model.get("fixed_ns"), "model.fixed_ns")
    levels = _mapping(model.get("levels"), "model.levels")
    total = fixed
    for level, bytes_count in (("l2_hit", l2_hit_bytes), ("dram", dram_bytes)):
        entry = _mapping(levels.get(level), f"model.levels.{level}")
        byte_ns = _non_negative_number(
            entry.get("byte_ns"), f"model.levels.{level}.byte_ns"
        )
        total += byte_ns * bytes_count
    return total


def evaluate_memory_hierarchy(
    model: Mapping[str, object], observations: Iterable[HierarchyObservation]
) -> dict[str, object]:
    """Reports the calibrated model's error against the measured durations."""
    rows: list[dict[str, object]] = []
    errors: list[float] = []
    squared = 0.0
    measured = []
    for observation in observations:
        predicted = predict_memory_hierarchy(
            model,
            l2_hit_bytes=observation.l2_hit_bytes,
            dram_bytes=observation.dram_bytes,
        )
        residual = predicted - observation.duration_ns
        measured.append(observation.duration_ns)
        errors.append(abs(residual))
        squared += residual * residual
        rows.append(
            {
                "kernel": observation.kernel,
                "grid_size": observation.grid_size,
                "l2_hit_bytes": observation.l2_hit_bytes,
                "dram_bytes": observation.dram_bytes,
                "l2_hit_rate": observation.l2_hit_rate,
                "measured_ns": observation.duration_ns,
                "predicted_ns": predicted,
                "residual_ns": residual,
            }
        )
    if not rows:
        raise MemoryHierarchyError("evaluation: expected at least one observation")
    mean_measured = statistics.fmean(measured)
    total_squared = sum((value - mean_measured) ** 2 for value in measured)
    return {
        "rows": rows,
        "mean_absolute_error_ns": statistics.fmean(errors),
        "max_absolute_error_ns": max(errors),
        "root_mean_squared_error_ns": math.sqrt(squared / len(rows)),
        "r_squared": 1.0 - squared / total_squared if total_squared > 0.0 else None,
        "mean_measured_ns": mean_measured,
    }


def build_cost_tables(
    model: Mapping[str, object], observations: Iterable[HierarchyObservation]
) -> dict[str, object]:
    """Emits the hierarchy-cost and cache-reuse tables for the cost model.

    The reuse table records the measured L2 hit rate per kernel and grid.
    Function and global defaults pool hit bytes over served bytes across the
    rows they cover, so an unmeasured grid inherits the reuse of its family
    instead of an arbitrary value.
    """
    levels = _mapping(model.get("levels"), "model.levels")
    hierarchy_costs: dict[str, object] = {
        "line_bytes": DEFAULT_LINE_BYTES,
        "levels": {
            level: {
                "byte_ns": _non_negative_number(
                    _mapping(levels.get(level), f"model.levels.{level}").get("byte_ns"),
                    f"model.levels.{level}.byte_ns",
                )
            }
            for level in ("l2_hit", "dram")
        },
    }
    grouped: dict[str, list[tuple[float, float]]] = {}
    rows: list[dict[str, object]] = []
    for observation in sorted(
        observations, key=lambda item: (item.kernel, item.grid_size)
    ):
        served = observation.served_bytes
        grouped.setdefault(observation.kernel, []).append(
            (served, observation.l2_hit_bytes)
        )
        rows.append(
            {
                "function": observation.kernel,
                "grid_size": observation.grid_size,
                "l2_hit_rate": observation.l2_hit_rate,
                "dispatch_count": observation.dispatch_count,
                "basis": "measured",
            }
        )

    def pooled_hit_rate(entries: Iterable[tuple[float, float]]) -> float | None:
        """Pools hit bytes over served bytes, or returns None with no traffic."""
        entries = list(entries)
        served = sum(weight for weight, _ in entries)
        if served <= 0.0:
            return None
        return sum(hits for _, hits in entries) / served

    function_defaults = {}
    for kernel, entries in sorted(grouped.items()):
        rate = pooled_hit_rate(entries)
        if rate is not None:
            function_defaults[kernel] = rate
    overall = pooled_hit_rate(
        (served, hits) for entries in grouped.values() for served, hits in entries
    )
    return {
        "memory_hierarchy_costs": hierarchy_costs,
        "cache_reuse": {
            "default_l2_hit_rate": overall if overall is not None else 0.0,
            "function_defaults": function_defaults,
            "rows": rows,
        },
    }


def _print_report(result: Mapping[str, object]) -> None:
    model = result["model"]
    evaluation = result["evaluation"]
    assert isinstance(model, Mapping) and isinstance(evaluation, Mapping)
    levels = model["levels"]
    assert isinstance(levels, Mapping)
    print(f"observations: {model['observation_count']}")
    print(f"fixed_ns: {model['fixed_ns']:.1f}")
    for level in ("l2_hit", "dram"):
        entry = levels[level]
        assert isinstance(entry, Mapping)
        bandwidth = entry["bytes_per_ns"]
        rate = f"{bandwidth:.1f}" if bandwidth is not None else "n/a"
        print(f"{level}_byte_ns: {entry['byte_ns']:.6g} (bytes/ns: {rate})")
    print(f"active_constraints: {', '.join(model['active_constraints']) or 'none'}")
    print(f"levels_separated: {str(model['levels_separated']).lower()}")
    print(
        f"mean_absolute_error_ns: {evaluation['mean_absolute_error_ns']:.1f} "
        f"max_absolute_error_ns: {evaluation['max_absolute_error_ns']:.1f}"
    )
    print("kernel grid l2_hit_rate measured_ns predicted_ns residual_ns")
    for row in evaluation["rows"]:
        assert isinstance(row, Mapping)
        print(
            f"{row['kernel']} {row['grid_size']} {row['l2_hit_rate']:.3f} "
            f"{row['measured_ns']:.1f} {row['predicted_ns']:.1f} "
            f"{row['residual_ns']:.1f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, nargs="+")
    parser.add_argument(
        "--line-bytes",
        type=float,
        default=DEFAULT_LINE_BYTES,
        help="bytes moved per L2 request on the measured target",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    observations: list[HierarchyObservation] = []
    for path in args.summary:
        with path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        observations.extend(extract_observations(summary, line_bytes=args.line_bytes))
    model = calibrate_memory_hierarchy(observations)
    result: dict[str, object] = {
        "inputs": [str(path) for path in args.summary],
        "observations": [asdict(observation) for observation in observations],
        "model": model,
        "evaluation": evaluate_memory_hierarchy(model, observations),
    }
    result.update(build_cost_tables(model, observations))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
