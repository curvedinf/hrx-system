# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2 WITH LLVM-exception

"""Execution-frequency-weighted cost decisions from measured dispatch counts.

A per-dispatch cost only matters in proportion to how often the dispatch runs.
Hardware summaries from :mod:`tools.mi100.hardware_counters` record, for every
kernel and grid, how many dispatches ran and how long each took. This module
joins those measured frequencies to per-dispatch costs, measured or predicted
by :mod:`tools.mi100.cost_model`, and reports each kernel's share of a step,
the ranking by step time, and every row whose step rank differs from its
per-dispatch rank. Rows that cannot be joined are listed with a reason rather
than weighted by a guess.

Dispatch frequency is runtime information. The compile-time fusion policy keeps
its per-launch estimates; this weighting is the workload-level decision input
for tuning and specialization priority, where the frequency is known.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

_FORMAT = "loom.mi100.execution_frequency.v0"


class ExecutionFrequencyError(ValueError):
    """Raised when dispatch frequencies or per-dispatch costs are invalid."""


@dataclass(frozen=True)
class DispatchFrequency:
    """Measured dispatch count and mean duration of one kernel and grid."""

    function: str
    grid_size: int
    dispatches: int
    mean_duration_ns: float


def _positive_int(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ExecutionFrequencyError(f"{path}: expected positive integer")
    return value


def _non_negative_number(value: object, path: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise ExecutionFrequencyError(f"{path}: expected finite non-negative number")
    return float(value)


def _function(value: object, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise ExecutionFrequencyError(f"{path}: expected non-empty string")
    return value


def extract_dispatch_frequencies(
    summary: Mapping[str, object],
) -> list[DispatchFrequency]:
    """Extracts one measured frequency per kernel and grid of a summary."""
    if not isinstance(summary, Mapping):
        raise ExecutionFrequencyError("summary: expected object")
    kernels = summary.get("kernels")
    if not isinstance(kernels, list):
        raise ExecutionFrequencyError("summary.kernels: expected array")
    frequencies: list[DispatchFrequency] = []
    seen: set[tuple[str, int]] = set()
    for index, kernel_value in enumerate(kernels):
        path = f"summary.kernels[{index}]"
        kernel = kernel_value
        if not isinstance(kernel, Mapping):
            raise ExecutionFrequencyError(f"{path}: expected object")
        function = _function(kernel.get("kernel"), f"{path}.kernel")
        grid_size = _positive_int(kernel.get("grid_size"), f"{path}.grid_size")
        dispatches = _positive_int(kernel.get("dispatches"), f"{path}.dispatches")
        duration_value = kernel.get("duration_ns")
        duration = (
            duration_value.get("mean") if isinstance(duration_value, Mapping) else None
        )
        mean_duration = _non_negative_number(duration, f"{path}.duration_ns.mean")
        if (function, grid_size) in seen:
            raise ExecutionFrequencyError(
                f"{path}: duplicate frequency for {function} grid {grid_size}"
            )
        seen.add((function, grid_size))
        frequencies.append(
            DispatchFrequency(function, grid_size, dispatches, mean_duration)
        )
    return frequencies


def measured_costs(
    frequencies: Iterable[DispatchFrequency],
) -> list[dict[str, object]]:
    """Returns the measured mean duration of each frequency as a cost row."""
    return [
        {
            "function": frequency.function,
            "grid_size": frequency.grid_size,
            "cost_ns": frequency.mean_duration_ns,
            "basis": "measured_duration_mean",
        }
        for frequency in frequencies
    ]


def validate_cost_rows(value: object) -> list[dict[str, object]]:
    """Validates per-dispatch cost rows, each with an optional exact grid."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ExecutionFrequencyError("costs: expected array")
    rows: list[dict[str, object]] = []
    for index, row_value in enumerate(value):
        path = f"costs[{index}]"
        if not isinstance(row_value, Mapping):
            raise ExecutionFrequencyError(f"{path}: expected object")
        function = _function(row_value.get("function"), f"{path}.function")
        grid_size = row_value.get("grid_size")
        if grid_size is not None:
            grid_size = _positive_int(grid_size, f"{path}.grid_size")
        cost_ns = _non_negative_number(row_value.get("cost_ns"), f"{path}.cost_ns")
        basis = row_value.get("basis", "unspecified")
        if not isinstance(basis, str) or not basis:
            raise ExecutionFrequencyError(f"{path}.basis: expected non-empty string")
        label = row_value.get("label")
        row: dict[str, object] = {
            "function": function,
            "grid_size": grid_size,
            "cost_ns": cost_ns,
            "basis": basis,
        }
        if label is not None:
            row["label"] = label
        rows.append(row)
    return rows


def _key(function: str, grid_size: int | None) -> tuple[str, int]:
    return function, grid_size if grid_size is not None else 0


def frequency_weighted_decisions(
    costs: object, frequencies: Iterable[DispatchFrequency]
) -> dict[str, object]:
    """Weights per-dispatch costs by measured dispatch counts.

    A cost with a grid joins the frequency of exactly that kernel and grid. A
    cost without one joins only when the function has a single measured grid;
    otherwise it is reported as ambiguous. Every frequency left without a cost
    is reported with its measured duration so it is never silently dropped.
    """
    cost_rows = validate_cost_rows(costs)
    frequency_rows = list(frequencies)
    by_grid: dict[tuple[str, int], DispatchFrequency] = {}
    grids_of: dict[str, list[int]] = {}
    for frequency in frequency_rows:
        key = (frequency.function, frequency.grid_size)
        if key in by_grid:
            raise ExecutionFrequencyError(
                f"frequencies: duplicate {frequency.function} grid "
                f"{frequency.grid_size}"
            )
        by_grid[key] = frequency
        grids_of.setdefault(frequency.function, []).append(frequency.grid_size)

    matched: list[tuple[dict[str, object], DispatchFrequency]] = []
    unjoined: list[dict[str, object]] = []
    used: set[tuple[str, int]] = set()
    for cost in cost_rows:
        function = str(cost["function"])
        grid_size = cost["grid_size"]
        grid_size = int(grid_size) if grid_size is not None else None
        if grid_size is not None:
            frequency = by_grid.get((function, grid_size))
            if frequency is None:
                unjoined.append({**cost, "reason": "no_frequency_for_grid"})
                continue
        else:
            grids = grids_of.get(function, [])
            if not grids:
                unjoined.append({**cost, "reason": "no_frequency"})
                continue
            if len(grids) > 1:
                unjoined.append(
                    {
                        **cost,
                        "reason": "ambiguous_frequency_grids",
                        "grid_sizes": sorted(grids),
                    }
                )
                continue
            frequency = by_grid[(function, grids[0])]
        key = (function, frequency.grid_size)
        if key in used:
            unjoined.append({**cost, "reason": "frequency_already_weighted"})
            continue
        used.add(key)
        matched.append((cost, frequency))

    rows: list[dict[str, object]] = []
    for cost, frequency in matched:
        rows.append(
            {
                "function": frequency.function,
                "grid_size": frequency.grid_size,
                "dispatches": frequency.dispatches,
                "cost_ns": cost["cost_ns"],
                "cost_basis": cost["basis"],
                "step_ns": float(cost["cost_ns"]) * frequency.dispatches,
                "measured_step_ns": frequency.mean_duration_ns * frequency.dispatches,
            }
        )
    total_step = sum(float(row["step_ns"]) for row in rows)
    for row in rows:
        row["share"] = row["step_ns"] / total_step if total_step > 0.0 else 0.0

    def ordered(by: str) -> list[dict[str, object]]:
        return sorted(
            rows,
            key=lambda row: (-float(row[by]), str(row["function"]), row["grid_size"]),
        )

    per_dispatch = ordered("cost_ns")
    by_step = ordered("step_ns")
    per_dispatch_rank = {
        (str(row["function"]), row["grid_size"]): rank
        for rank, row in enumerate(per_dispatch, 1)
    }
    step_rank = {
        (str(row["function"]), row["grid_size"]): rank
        for rank, row in enumerate(by_step, 1)
    }
    for row in rows:
        key = (str(row["function"]), row["grid_size"])
        row["per_dispatch_rank"] = per_dispatch_rank[key]
        row["step_rank"] = step_rank[key]
    rank_changes = [
        {
            "function": row["function"],
            "grid_size": row["grid_size"],
            "per_dispatch_rank": row["per_dispatch_rank"],
            "step_rank": row["step_rank"],
        }
        for row in by_step
        if row["per_dispatch_rank"] != row["step_rank"]
    ]
    unweighted = [
        {
            "function": frequency.function,
            "grid_size": frequency.grid_size,
            "dispatches": frequency.dispatches,
            "measured_duration_ns": frequency.mean_duration_ns,
            "measured_step_ns": frequency.mean_duration_ns * frequency.dispatches,
        }
        for frequency in sorted(
            frequency_rows, key=lambda item: (item.function, item.grid_size)
        )
        if (frequency.function, frequency.grid_size) not in used
    ]
    measured_total = sum(
        frequency.mean_duration_ns * frequency.dispatches
        for frequency in frequency_rows
    )
    predicted_measured = sum(float(row["measured_step_ns"]) for row in rows)
    return {
        "format": _FORMAT,
        "frequency_source": "measured_dispatches",
        "weighted_count": len(rows),
        "rows": by_step,
        "ranking": [
            {"function": row["function"], "grid_size": row["grid_size"]}
            for row in by_step
        ],
        "per_dispatch_ranking": [
            {"function": row["function"], "grid_size": row["grid_size"]}
            for row in per_dispatch
        ],
        "rank_changes": rank_changes,
        "total_step_ns": total_step,
        "measured_step_ns_of_weighted": predicted_measured,
        "measured_total_step_ns": measured_total,
        "weighted_share_of_measured": (
            predicted_measured / measured_total if measured_total > 0.0 else None
        ),
        "unweighted_frequencies": unweighted,
        "unjoined_costs": unjoined,
    }


def _print_report(result: Mapping[str, object]) -> None:
    print(f"weighted rows: {result['weighted_count']}")
    print(
        f"step time: {float(result['total_step_ns']) / 1e6:.1f} ms predicted or "
        f"supplied, {float(result['measured_total_step_ns']) / 1e6:.1f} ms measured"
    )
    print("function grid dispatches cost_ns step_ns share per_dispatch_rank step_rank")
    for row in result["rows"]:  # type: ignore[index]
        assert isinstance(row, Mapping)
        print(
            f"{row['function']} {row['grid_size']} {row['dispatches']} "
            f"{float(row['cost_ns']):.1f} {float(row['step_ns']) / 1e6:.3f}ms "
            f"{float(row['share']):.1%} {row['per_dispatch_rank']} {row['step_rank']}"
        )
    changes = result["rank_changes"]
    assert isinstance(changes, list)
    print(f"rank changes: {len(changes)}")
    for change in changes:
        assert isinstance(change, Mapping)
        print(
            f"  {change['function']} grid {change['grid_size']}: per-dispatch "
            f"{change['per_dispatch_rank']} -> step {change['step_rank']}"
        )
    for name in ("unweighted_frequencies", "unjoined_costs"):
        entries = result[name]
        assert isinstance(entries, list)
        print(f"{name}: {len(entries)}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, nargs="+")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    frequencies: list[DispatchFrequency] = []
    for path in args.summary:
        with path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        frequencies.extend(extract_dispatch_frequencies(summary))
    result = frequency_weighted_decisions(measured_costs(frequencies), frequencies)
    result["inputs"] = [str(path) for path in args.summary]
    result["frequencies"] = [asdict(frequency) for frequency in frequencies]
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
