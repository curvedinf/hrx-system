# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compare estimated compiled memory traffic with recorded hardware counters.

Compile-report byte estimates describe descriptor-backed issued widths and
logical forwarding savings, not physical memory transactions. Hardware counter
captures supply the observed side. This tool keeps both bases explicit so a
compiler estimate is never reported as an observed DRAM saving.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping

from tools.mi100 import counter_gate


class MemoryDeltaError(ValueError):
    """Raised when compile-report or counter memory evidence is malformed."""


def _count(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MemoryDeltaError(f"{path}: expected non-negative integer")
    return value


def _object(value: object, path: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise MemoryDeltaError(f"{path}: expected object")
    return value


def report_memory_estimates(report: Mapping[str, object]) -> dict[str, object]:
    """Extracts issued-dispatch byte estimates and fusion memory estimates."""
    report = _object(report, "report")
    entries_value = report.get("entries", {})
    entries_object = _object(entries_value, "report.entries")
    rows_value = entries_object.get("rows", [])
    if not isinstance(rows_value, list):
        raise MemoryDeltaError("report.entries.rows: expected array")
    entries: dict[str, dict[str, object]] = {}
    missing: list[str] = []
    totals = [0, 0, 0]
    complete = True
    for index, value in enumerate(rows_value):
        row = _object(value, f"report.entries.rows[{index}]")
        function = row.get("function") or row.get("source_function")
        key = str(function) if isinstance(function, str) and function else f"#{index}"
        if key in entries:
            raise MemoryDeltaError(f"report.entries.rows[{index}]: duplicate {key!r}")
        read_bytes: int | None = None
        write_bytes: int | None = None
        total_bytes: int | None = None
        economics = row.get("economics")
        if isinstance(economics, Mapping):
            memory = economics.get("memory")
            if isinstance(memory, Mapping):
                dispatch = memory.get("dispatch_issued")
                if isinstance(dispatch, Mapping):
                    if "read_bytes" in dispatch:
                        read_bytes = _count(
                            dispatch["read_bytes"],
                            f"report.entries.rows[{index}].economics.memory."
                            "dispatch_issued.read_bytes",
                        )
                    if "write_bytes" in dispatch:
                        write_bytes = _count(
                            dispatch["write_bytes"],
                            f"report.entries.rows[{index}].economics.memory."
                            "dispatch_issued.write_bytes",
                        )
                    if "total_bytes" in dispatch:
                        total_bytes = _count(
                            dispatch["total_bytes"],
                            f"report.entries.rows[{index}].economics.memory."
                            "dispatch_issued.total_bytes",
                        )
        if read_bytes is not None and write_bytes is not None:
            computed = read_bytes + write_bytes
            if total_bytes is None:
                total_bytes = computed
            elif total_bytes != computed:
                raise MemoryDeltaError(
                    f"report.entries.rows[{index}].economics.memory."
                    "dispatch_issued.total_bytes: does not match read plus write"
                )
        entry: dict[str, object] = {
            "function": key,
            "dispatch_read_bytes": read_bytes,
            "dispatch_write_bytes": write_bytes,
            "dispatch_total_bytes": total_bytes,
        }
        entries[key] = entry
        if total_bytes is None:
            complete = False
            missing.append(key)
        else:
            totals[0] += read_bytes or 0
            totals[1] += write_bytes or 0
            totals[2] += total_bytes

    fusion = report.get("fusion")
    potential_load_bytes = 0
    forwarded_bytes = 0
    elided_stores = 0
    fused_rows = 0
    if isinstance(fusion, Mapping):
        rows = fusion.get("rows", [])
        if rows is None:
            rows = []
        if not isinstance(rows, list):
            raise MemoryDeltaError("report.fusion.rows: expected array")
        for index, value in enumerate(rows):
            row = _object(value, f"report.fusion.rows[{index}]")
            if row.get("fused") is not True:
                continue
            fused_rows += 1
            potential_load_bytes += _count(
                row.get("potential_load_bytes_saved", 0),
                f"report.fusion.rows[{index}].potential_load_bytes_saved",
            )
            forwarded_bytes += _count(
                row.get("forwarded_bytes", 0),
                f"report.fusion.rows[{index}].forwarded_bytes",
            )
            elided_stores += _count(
                row.get("elided_store_count", 0),
                f"report.fusion.rows[{index}].elided_store_count",
            )
    return {
        "entries": entries,
        "dispatch_totals": {
            "complete": bool(rows_value) and complete,
            "entry_count": len(rows_value),
            "missing_entries": sorted(missing),
            "read_bytes": totals[0] if rows_value and complete else None,
            "write_bytes": totals[1] if rows_value and complete else None,
            "total_bytes": totals[2] if rows_value and complete else None,
        },
        "fusion_savings": {
            "fused_row_count": fused_rows,
            "potential_load_bytes_saved": potential_load_bytes,
            "forwarded_bytes": forwarded_bytes,
            "elided_store_count": elided_stores,
        },
        "basis": "descriptor_issued_widths_and_logical_forwarding_not_transactions",
    }


def summarize_memory_counters(rows: Iterable[object]) -> dict[str, object]:
    """Aggregates observed traffic and cache counters from profile rows."""
    try:
        summary = counter_gate.summarize_counters(rows)
    except counter_gate.CounterError as error:
        raise MemoryDeltaError(str(error)) from error
    traffic = summary["traffic_bytes"]
    assert isinstance(traffic, dict)
    total = sum(traffic.values())
    return {
        "total_traffic_bytes": total,
        "traffic_bytes": traffic,
        "cache_hits": summary["cache_hits"],
        "cache_misses": summary["cache_misses"],
        "cache_hit_rate": summary["cache_hit_rate"],
        "uncategorized": summary["uncategorized"],
        "row_count": summary["row_count"],
        "counter_row_count": summary["counter_row_count"],
    }


def load_memory_counters(path: Path) -> dict[str, object]:
    """Loads profile-counter JSONL rows and summarizes observed memory."""
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise MemoryDeltaError(
                    f"{path}:{line_number}: invalid JSON: {error.msg}"
                ) from error
            rows.append(row)
    return summarize_memory_counters(rows)


def compare_memory(
    baseline_report: Mapping[str, object],
    candidate_report: Mapping[str, object],
    *,
    baseline_counters: Mapping[str, object] | None = None,
    candidate_counters: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Joins estimated traffic changes with optional observed counter deltas."""
    baseline = report_memory_estimates(baseline_report)
    candidate = report_memory_estimates(candidate_report)
    baseline_totals = baseline["dispatch_totals"]
    candidate_totals = candidate["dispatch_totals"]
    assert isinstance(baseline_totals, dict)
    assert isinstance(candidate_totals, dict)
    estimated_saved = None
    if (
        baseline_totals["complete"] is True
        and candidate_totals["complete"] is True
        and baseline_totals["total_bytes"] is not None
        and candidate_totals["total_bytes"] is not None
    ):
        estimated_saved = (
            baseline_totals["total_bytes"] - candidate_totals["total_bytes"]
        )
    result: dict[str, object] = {
        "baseline_estimate": baseline,
        "candidate_estimate": candidate,
        "estimated_saved_bytes": estimated_saved,
        "estimated_basis": baseline["basis"],
        "observed": None,
    }
    if baseline_counters is not None and candidate_counters is not None:
        baseline_total = baseline_counters.get("total_traffic_bytes")
        candidate_total = candidate_counters.get("total_traffic_bytes")
        if (
            isinstance(baseline_total, int)
            and isinstance(candidate_total, int)
            and not isinstance(baseline_total, bool)
            and not isinstance(candidate_total, bool)
        ):
            observed_saved = baseline_total - candidate_total
            baseline_traffic = baseline_counters.get("traffic_bytes", {})
            candidate_traffic = candidate_counters.get("traffic_bytes", {})
            if not isinstance(baseline_traffic, Mapping) or not isinstance(
                candidate_traffic, Mapping
            ):
                raise MemoryDeltaError("counter traffic_bytes: expected object")
            bytes_by_counter = []
            for name in sorted(set(baseline_traffic) | set(candidate_traffic)):
                before = _count(baseline_traffic.get(name, 0), f"baseline.{name}")
                after = _count(candidate_traffic.get(name, 0), f"candidate.{name}")
                bytes_by_counter.append(
                    {
                        "counter": name,
                        "baseline_bytes": before,
                        "candidate_bytes": after,
                        "delta_bytes": after - before,
                    }
                )
            before_rate = float(baseline_counters.get("cache_hit_rate", 0.0))
            after_rate = float(candidate_counters.get("cache_hit_rate", 0.0))
            observed: dict[str, object] = {
                "baseline_total_traffic_bytes": baseline_total,
                "candidate_total_traffic_bytes": candidate_total,
                "observed_saved_bytes": observed_saved,
                "traffic_by_counter": bytes_by_counter,
                "cache_hit_rate_delta": after_rate - before_rate,
            }
            if estimated_saved is not None:
                observed["estimate_minus_observed_saved_bytes"] = (
                    estimated_saved - observed_saved
                )
                observed["comparison_caveat"] = (
                    "issued descriptor bytes and hardware transactions use "
                    "different measurement bases"
                )
            result["observed"] = observed
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_report", type=Path)
    parser.add_argument("candidate_report", type=Path)
    parser.add_argument("--baseline-counters", type=Path)
    parser.add_argument("--candidate-counters", type=Path)
    args = parser.parse_args()
    if (args.baseline_counters is None) != (args.candidate_counters is None):
        parser.error("counter comparison requires both capture paths")
    with args.baseline_report.open("r", encoding="utf-8") as handle:
        baseline_report = json.load(handle)
    with args.candidate_report.open("r", encoding="utf-8") as handle:
        candidate_report = json.load(handle)
    baseline_counters = (
        load_memory_counters(args.baseline_counters)
        if args.baseline_counters is not None
        else None
    )
    candidate_counters = (
        load_memory_counters(args.candidate_counters)
        if args.candidate_counters is not None
        else None
    )
    print(
        json.dumps(
            compare_memory(
                baseline_report,
                candidate_report,
                baseline_counters=baseline_counters,
                candidate_counters=candidate_counters,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
