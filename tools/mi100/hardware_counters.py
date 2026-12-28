# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2 WITH LLVM-exception.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Aggregate AMD hardware-counter captures from ``rocprofv3``.

``rocprofv3`` writes one ``counter_collection.csv`` per counter pass. Counters
that cannot share a pass are collected by replaying the same command, so the
dispatch identifiers and their order are stable across passes. This module joins
those passes into per-dispatch rows, aggregates them by kernel and geometry,
and emits the ``profile_counter`` rows consumed by :mod:`tools.mi100.counter_gate`.

The derived byte values use rocprofv3's ``FetchSize`` and ``WriteSize``, which
are reported in KiB and include cache effects. The raw DRAM request counters
count 32- or 64-byte requests, so the module reports request counts and byte
bounds rather than pretending those requests have one exact width.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from tools.mi100 import counter_gate


class HardwareCounterError(ValueError):
    """Raised when a hardware-counter capture is malformed or inconsistent."""


_COUNTER_FILE_SUFFIX = "counter_collection.csv"
_PASS_PATTERN = re.compile(r"pass_(\d+)")
_REQUIRED_COLUMNS = (
    "Dispatch_Id",
    "Kernel_Id",
    "Kernel_Name",
    "Grid_Size",
    "Workgroup_Size",
    "Counter_Name",
    "Counter_Value",
    "Start_Timestamp",
    "End_Timestamp",
)


@dataclass(frozen=True)
class DispatchCounters:
    """One dispatch joined across all counter passes."""

    dispatch_id: int
    kernel: str
    kernel_id: int
    grid_size: int
    workgroup_size: int
    duration_ns: float
    counters: Mapping[str, float]


def _float(value: object, path: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise HardwareCounterError(f"{path}: expected a number") from exc
    if not math.isfinite(number):
        raise HardwareCounterError(f"{path}: expected a finite number")
    return number


def _int(value: object, path: str) -> int:
    try:
        return int(str(value))  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise HardwareCounterError(f"{path}: expected an integer") from exc


def _pass_index(path: Path) -> int:
    matches = _PASS_PATTERN.findall(str(path))
    return int(matches[-1]) if matches else 0


def _counter_files(paths: Iterable[str | Path]) -> list[Path]:
    files: dict[Path, Path] = {}
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            candidates = sorted(path.rglob(f"*{_COUNTER_FILE_SUFFIX}"))
        elif path.is_file():
            candidates = [path]
        else:
            raise HardwareCounterError(f"{path}: no such counter capture")
        if not candidates:
            raise HardwareCounterError(f"{path}: no counter_collection.csv found")
        for candidate in candidates:
            files[candidate.resolve()] = candidate
    if not files:
        raise HardwareCounterError("no hardware-counter files were provided")
    return sorted(files.values(), key=lambda p: (_pass_index(p), str(p)))


def _read_counter_file(
    path: Path,
) -> dict[tuple[int, str, int], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise HardwareCounterError(f"{path}: missing CSV header")
        missing = [name for name in _REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise HardwareCounterError(f"{path}: missing columns {missing}")
        rows: dict[tuple[int, str, int], list[dict[str, str]]] = {}
        occurrences: defaultdict[tuple[int, str], int] = defaultdict(int)
        for line, row in enumerate(reader, 2):
            dispatch_id = _int(row["Dispatch_Id"], f"{path}:{line}: Dispatch_Id")
            kernel = row["Kernel_Name"]
            identity = (dispatch_id, kernel)
            if identity not in occurrences:
                occurrences[identity] = len(occurrences)
            key = (dispatch_id, kernel, occurrences[identity])
            rows.setdefault(key, []).append(row)
    return rows


def _metadata(
    key: tuple[int, str, int], rows: Sequence[dict[str, str]], path: Path
) -> tuple[int, int, int]:
    dispatch_id, kernel, occurrence = key
    grid_sizes = {row["Grid_Size"] for row in rows}
    workgroup_sizes = {row["Workgroup_Size"] for row in rows}
    kernel_ids = {row["Kernel_Id"] for row in rows}
    if len(grid_sizes) != 1 or len(workgroup_sizes) != 1 or len(kernel_ids) != 1:
        raise HardwareCounterError(
            f"{path}: dispatch {dispatch_id} ({kernel}#{occurrence}) metadata "
            "disagrees across counter passes"
        )
    return (
        _int(next(iter(grid_sizes)), f"{path}: Grid_Size"),
        _int(next(iter(workgroup_sizes)), f"{path}: Workgroup_Size"),
        _int(next(iter(kernel_ids)), f"{path}: Kernel_Id"),
    )


def collect(
    paths: Iterable[str | Path], *, kernel_regex: str | None = None
) -> list[DispatchCounters]:
    """Reads and joins every counter pass below |paths|.

    Passes are joined by dispatch identifier, kernel name and occurrence. The
    same dispatch must report the same kernel identifier and geometry in every
    pass. Counter values from repeated passes are averaged per dispatch.
    """
    files = _counter_files(paths)
    joined: defaultdict[tuple[int, str, int], dict[int, list[dict[str, str]]]] = (
        defaultdict(dict)
    )
    sources: dict[tuple[int, str, int], Path] = {}
    for path in files:
        pass_index = _pass_index(path)
        for key, rows in _read_counter_file(path).items():
            joined[key][pass_index] = rows
            sources.setdefault(key, path)
    pattern = re.compile(kernel_regex) if kernel_regex else None
    dispatches: list[DispatchCounters] = []
    for key in sorted(joined):
        dispatch_id, kernel, occurrence = key
        if pattern and not pattern.search(kernel):
            continue
        rows_by_pass = joined[key]
        rows = [
            row
            for pass_index in sorted(rows_by_pass)
            for row in rows_by_pass[pass_index]
        ]
        path = sources[key]
        grid_size, workgroup_size, kernel_id = _metadata(key, rows, path)
        durations: list[float] = []
        values: defaultdict[str, list[float]] = defaultdict(list)
        for row in rows:
            start = _float(row["Start_Timestamp"], f"{path}: Start_Timestamp")
            end = _float(row["End_Timestamp"], f"{path}: End_Timestamp")
            durations.append(end - start)
            name = row["Counter_Name"]
            values[name].append(_float(row["Counter_Value"], f"{path}: {name}"))
        dispatches.append(
            DispatchCounters(
                dispatch_id=dispatch_id,
                kernel=kernel,
                kernel_id=kernel_id,
                grid_size=grid_size,
                workgroup_size=workgroup_size,
                duration_ns=statistics.fmean(durations),
                counters={
                    name: statistics.fmean(samples) for name, samples in values.items()
                },
            )
        )
    if not dispatches:
        raise HardwareCounterError("no dispatches matched the requested filter")
    return dispatches


def _stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"sum": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "sum": float(sum(values)),
        "mean": statistics.fmean(values),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _counter_sum(dispatches: Sequence[DispatchCounters], name: str) -> float:
    return float(sum(item.counters.get(name, 0.0) for item in dispatches))


def _counter_mean(dispatches: Sequence[DispatchCounters], name: str) -> float:
    if not dispatches:
        return 0.0
    return statistics.fmean(item.counters.get(name, 0.0) for item in dispatches)


def _aggregate(dispatches: Sequence[DispatchCounters]) -> dict[str, object]:
    names = sorted({name for item in dispatches for name in item.counters})
    counters = {
        name: _stats([item.counters.get(name, 0.0) for item in dispatches])
        for name in names
    }
    fetch_sum = _counter_sum(dispatches, "FetchSize")
    write_sum = _counter_sum(dispatches, "WriteSize")
    hit_sum = _counter_sum(dispatches, "TCC_HIT_sum")
    miss_sum = _counter_sum(dispatches, "TCC_MISS_sum")
    read_requests = _counter_mean(dispatches, "TCC_EA0_RDREQ_DRAM_sum")
    write_requests = _counter_mean(dispatches, "TCC_EA0_WRREQ_DRAM_sum")
    waves = _counter_mean(dispatches, "SQ_WAVES")
    derived = {
        "fetch_bytes_sum": fetch_sum * 1024.0,
        "fetch_bytes_mean": _counter_mean(dispatches, "FetchSize") * 1024.0,
        "write_bytes_sum": write_sum * 1024.0,
        "write_bytes_mean": _counter_mean(dispatches, "WriteSize") * 1024.0,
        "l2_cache_hit_rate": (
            hit_sum / (hit_sum + miss_sum) if hit_sum + miss_sum else 0.0
        ),
        "dram_read_requests_mean": read_requests,
        "dram_write_requests_mean": write_requests,
        "dram_read_bytes_min_mean": read_requests * 32.0,
        "dram_read_bytes_max_mean": read_requests * 64.0,
        "dram_write_bytes_min_mean": write_requests * 32.0,
        "dram_write_bytes_max_mean": write_requests * 64.0,
        "waves_mean": waves,
        "bytes_per_wave": ((fetch_sum + write_sum) * 1024.0 / waves if waves else 0.0),
    }
    return {
        "dispatches": len(dispatches),
        "duration_ns": _stats([item.duration_ns for item in dispatches]),
        "counters": counters,
        "derived": derived,
    }


def summarize(
    paths: Iterable[str | Path], *, kernel_regex: str | None = None
) -> dict[str, object]:
    """Aggregates dispatches by kernel name, grid size and workgroup size."""
    sources = _counter_files(paths)
    dispatches = collect(sources, kernel_regex=kernel_regex)
    groups: defaultdict[tuple[str, int, int], list[DispatchCounters]] = defaultdict(
        list
    )
    for item in dispatches:
        groups[(item.kernel, item.grid_size, item.workgroup_size)].append(item)
    kernels = []
    for (kernel, grid_size, workgroup_size), items in sorted(
        groups.items(), key=lambda entry: (-len(entry[1]), entry[0])
    ):
        summary = _aggregate(items)
        kernels.append(
            {
                "kernel": kernel,
                "grid_size": grid_size,
                "workgroup_size": workgroup_size,
                "kernel_ids": sorted({item.kernel_id for item in items}),
                **summary,
            }
        )
    return {
        "format": "loom.mi100.hardware_counters.v0",
        "sources": [str(path) for path in sources],
        "dispatch_count": len(dispatches),
        "kernels": kernels,
        "total": _aggregate(dispatches),
    }


def profile_counter_rows(summary: Mapping[str, object]) -> list[dict[str, object]]:
    """Converts aggregate byte and cache counters to counter_gate rows."""
    rows: list[dict[str, object]] = []
    kernels = summary.get("kernels")
    if not isinstance(kernels, list):
        raise HardwareCounterError("summary.kernels: expected a list")
    for kernel in kernels:
        if not isinstance(kernel, Mapping):
            raise HardwareCounterError("summary.kernels: expected objects")
        derived = kernel.get("derived")
        if not isinstance(derived, Mapping):
            raise HardwareCounterError("summary.kernels[].derived: expected object")
        counters = kernel.get("counters")
        if not isinstance(counters, Mapping):
            raise HardwareCounterError("summary.kernels[].counters: expected object")
        hit = counters.get("TCC_HIT_sum", {})
        miss = counters.get("TCC_MISS_sum", {})
        hit_sum = hit.get("sum", 0.0) if isinstance(hit, Mapping) else 0.0
        miss_sum = miss.get("sum", 0.0) if isinstance(miss, Mapping) else 0.0
        values = {
            "hbm_read_bytes": derived.get("fetch_bytes_sum", 0.0),
            "hbm_write_bytes": derived.get("write_bytes_sum", 0.0),
            "l2_cache_hit": hit_sum,
            "l2_cache_miss": miss_sum,
        }
        for name, value in values.items():
            rows.append(
                {
                    "row": "profile_counter",
                    "counter": {
                        "name": name,
                        "value": int(round(float(value))),
                        "kernel": kernel.get("kernel"),
                        "grid_size": kernel.get("grid_size"),
                        "workgroup_size": kernel.get("workgroup_size"),
                    },
                }
            )
    return rows


def summarize_for_counter_gate(
    summary: Mapping[str, object],
) -> dict[str, object]:
    """Runs :func:`counter_gate.summarize_counters` on the aggregate rows."""
    return counter_gate.summarize_counters(profile_counter_rows(summary))


def check_budget(
    summary: Mapping[str, object],
    *,
    max_hbm_bytes: int | None = None,
    min_cache_hit_rate: float | None = None,
) -> list[str]:
    """Returns deterministic hardware-counter budget failures."""
    counters = summarize_for_counter_gate(summary)
    return counter_gate.check_counter_budget(
        counters,
        max_dram_bytes=max_hbm_bytes,
        min_cache_hit_rate=min_cache_hit_rate,
    )


def _print_table(summary: Mapping[str, object]) -> None:
    kernels = summary.get("kernels", [])
    assert isinstance(kernels, list)
    print(
        "kernel grid workgroup dispatches fetch_MiB write_MiB "
        "l2_hit_rate dram_read_req dram_write_req waves"
    )
    for kernel in kernels:
        if not isinstance(kernel, Mapping):
            continue
        derived = kernel.get("derived", {})
        if not isinstance(derived, Mapping):
            continue
        print(
            f"{kernel.get('kernel')} {kernel.get('grid_size')} "
            f"{kernel.get('workgroup_size')} {kernel.get('dispatches')} "
            f"{derived.get('fetch_bytes_mean', 0.0) / 1048576:.3f} "
            f"{derived.get('write_bytes_mean', 0.0) / 1048576:.3f} "
            f"{derived.get('l2_cache_hit_rate', 0.0):.4f} "
            f"{derived.get('dram_read_requests_mean', 0.0):.1f} "
            f"{derived.get('dram_write_requests_mean', 0.0):.1f} "
            f"{derived.get('waves_mean', 0.0):.1f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="+", help="rocprofv3 output directories or CSV files"
    )
    parser.add_argument("--kernel-regex", help="only aggregate matching kernels")
    parser.add_argument("--json", action="store_true", help="print the full summary")
    parser.add_argument(
        "--max-hbm-bytes", type=int, help="fail above this fetched plus written bytes"
    )
    parser.add_argument(
        "--min-cache-hit-rate", type=float, help="fail below this L2 hit rate"
    )
    args = parser.parse_args(argv)
    summary = summarize(args.paths, kernel_regex=args.kernel_regex)
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    else:
        _print_table(summary)
    if args.max_hbm_bytes is not None or args.min_cache_hit_rate is not None:
        failures = check_budget(
            summary,
            max_hbm_bytes=args.max_hbm_bytes,
            min_cache_hit_rate=args.min_cache_hit_rate,
        )
        for failure in failures:
            print(failure)
        if failures:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
