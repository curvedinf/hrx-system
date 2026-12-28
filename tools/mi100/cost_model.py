# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Deterministic predicted execution-cost breakdowns from compile reports.

The model uses calibrated coefficients from the target tuning framework and
retained compile-report quantities. It exposes every input and basis field so
a predicted cost is traceable to evidence and never mistaken for a measured
kernel time.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path

from tools.mi100.kernel_tuning import COST_COEFFICIENT_KEYS


class CostModelError(ValueError):
    """Raised when compile-report evidence or cost coefficients are invalid."""


def validate_cost_coefficients(
    coefficients: Mapping[str, object],
) -> dict[str, float]:
    """Validates and normalizes the four linear execution-cost coefficients."""
    if not isinstance(coefficients, Mapping):
        raise CostModelError("cost coefficients: expected object")
    missing = [key for key in COST_COEFFICIENT_KEYS if key not in coefficients]
    if missing:
        raise CostModelError("cost coefficients: missing " + ", ".join(missing))
    result: dict[str, float] = {}
    for key in COST_COEFFICIENT_KEYS:
        value = coefficients[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CostModelError(f"cost coefficients.{key}: expected number")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise CostModelError(
                f"cost coefficients.{key}: expected finite non-negative number"
            )
        result[key] = number
    return result


def _unsigned(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CostModelError(f"{path}: expected non-negative integer")
    return value


def _object(value: object, path: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CostModelError(f"{path}: expected object")
    return value


def _dispatch_workitems(
    report: Mapping[str, object], entry: Mapping[str, object]
) -> int | None:
    workload_value = entry.get("workload", report.get("workload"))
    if workload_value is None:
        return None
    workload = _object(workload_value, "workload")
    if "dispatch_workitem_count" in workload:
        count = _unsigned(
            workload["dispatch_workitem_count"], "workload.dispatch_workitem_count"
        )
        if count:
            return count
    size_value = workload.get("workgroup_size")
    count_value = workload.get("workgroup_count")
    if isinstance(size_value, Mapping) and isinstance(count_value, Mapping):
        size = size_value.get("flat")
        count = count_value.get("flat")
        if (
            isinstance(size, int)
            and not isinstance(size, bool)
            and isinstance(count, int)
            and not isinstance(count, bool)
            and size > 0
            and count > 0
        ):
            return size * count
    return None


def _instruction_effects(
    entry: Mapping[str, object],
) -> tuple[int | None, str | None]:
    for field, basis in (
        ("dynamic_instruction_mix", "dynamic"),
        ("static_instruction_mix", "static"),
    ):
        mix_value = entry.get(field)
        if not isinstance(mix_value, Mapping):
            continue
        if "descriptor_count" in mix_value:
            return (
                _unsigned(
                    mix_value["descriptor_count"],
                    f"entry.{field}.descriptor_count",
                ),
                basis,
            )
    return None, None


def _dispatch_issued_memory_bytes(
    entry: Mapping[str, object],
) -> tuple[int | None, str | None]:
    economics_value = entry.get("economics")
    if isinstance(economics_value, Mapping):
        memory_value = economics_value.get("memory")
        if isinstance(memory_value, Mapping):
            dispatch_value = memory_value.get("dispatch_issued")
            if isinstance(dispatch_value, Mapping):
                if "total_bytes" in dispatch_value:
                    total = _unsigned(
                        dispatch_value["total_bytes"],
                        "entry.economics.memory.dispatch_issued.total_bytes",
                    )
                    return total, "economics.dispatch_issued"
                if "read_bytes" in dispatch_value and "write_bytes" in dispatch_value:
                    total = _unsigned(
                        dispatch_value["read_bytes"],
                        "entry.economics.memory.dispatch_issued.read_bytes",
                    ) + _unsigned(
                        dispatch_value["write_bytes"],
                        "entry.economics.memory.dispatch_issued.write_bytes",
                    )
                    return total, "economics.dispatch_issued"
    for field, basis in (
        ("dynamic_instruction_mix", "dynamic_instruction_mix_bytes"),
        ("static_instruction_mix", "static_instruction_mix_bytes"),
    ):
        mix_value = entry.get(field)
        if not isinstance(mix_value, Mapping):
            continue
        if (
            "memory_read_byte_count" in mix_value
            and "memory_write_byte_count" in mix_value
        ):
            return (
                _unsigned(
                    mix_value["memory_read_byte_count"],
                    f"entry.{field}.memory_read_byte_count",
                )
                + _unsigned(
                    mix_value["memory_write_byte_count"],
                    f"entry.{field}.memory_write_byte_count",
                ),
                basis,
            )
    return None, None


def _sync_effects(entry: Mapping[str, object]) -> tuple[int | None, str | None]:
    for field, basis in (
        ("dynamic_instruction_mix", "dynamic_instruction_mix_barriers"),
        ("static_instruction_mix", "static_instruction_mix_barriers"),
    ):
        mix_value = entry.get(field)
        if not isinstance(mix_value, Mapping):
            continue
        if "execution_barrier_count" in mix_value:
            return (
                _unsigned(
                    mix_value["execution_barrier_count"],
                    f"entry.{field}.execution_barrier_count",
                ),
                basis,
            )
    wait_plan = entry.get("wait_plan")
    if isinstance(wait_plan, Mapping) and "action_count" in wait_plan:
        return _unsigned(
            wait_plan["action_count"], "entry.wait_plan.action_count"
        ), "wait_plan.action_count"
    return None, None


def estimate_execution_cost(
    report: Mapping[str, object],
    coefficients: Mapping[str, object],
    *,
    entry_index: int = 0,
) -> dict[str, object]:
    """Returns a source-traced linear cost breakdown or missing evidence."""
    report = _object(report, "report")
    normalized_coefficients = validate_cost_coefficients(coefficients)
    entries_value = report.get("entries")
    if not isinstance(entries_value, Mapping):
        raise CostModelError("report.entries: expected object")
    rows_value = entries_value.get("rows")
    if not isinstance(rows_value, list):
        raise CostModelError("report.entries.rows: expected array")
    if entry_index < 0 or entry_index >= len(rows_value):
        raise CostModelError("entry_index: out of range")
    entry = _object(rows_value[entry_index], f"report.entries.rows[{entry_index}]")
    function = entry.get("function") or entry.get("source_function")
    missing: list[str] = []
    workitems = _dispatch_workitems(report, entry)
    if workitems is None:
        missing.append("dispatch_workitem_count")
    instruction_per_workitem, instruction_basis = _instruction_effects(entry)
    if instruction_per_workitem is None:
        missing.append("descriptor_count")
    memory_bytes, memory_basis = _dispatch_issued_memory_bytes(entry)
    if memory_bytes is not None and memory_basis in (
        "dynamic_instruction_mix_bytes",
        "static_instruction_mix_bytes",
    ):
        if workitems is None:
            memory_bytes = None
        else:
            memory_bytes *= workitems
    if memory_bytes is None:
        missing.append("memory_byte_count")
    sync_per_workitem, sync_basis = _sync_effects(entry)
    if sync_per_workitem is None:
        missing.append("synchronization_count")
    if missing:
        return {
            "available": False,
            "function": function,
            "entry_index": entry_index,
            "missing_evidence": missing,
            "cost_coefficients": normalized_coefficients,
        }
    assert workitems is not None and instruction_per_workitem is not None
    assert memory_bytes is not None and sync_per_workitem is not None
    instruction_effects = instruction_per_workitem * workitems
    sync_effects = sync_per_workitem * workitems
    fixed_ns = normalized_coefficients["fixed_ns"]
    instruction_ns = normalized_coefficients["instruction_ns"] * instruction_effects
    memory_ns = normalized_coefficients["memory_ns"] * memory_bytes
    sync_ns = normalized_coefficients["sync_ns"] * sync_effects
    total_ns = fixed_ns + instruction_ns + memory_ns + sync_ns
    return {
        "available": True,
        "function": function,
        "entry_index": entry_index,
        "scope": "dispatch",
        "dispatch_workitem_count": workitems,
        "inputs": {
            "instruction_effects": instruction_effects,
            "instruction_effects_per_workitem": instruction_per_workitem,
            "memory_bytes": memory_bytes,
            "synchronization_effects": sync_effects,
            "synchronization_effects_per_workitem": sync_per_workitem,
        },
        "breakdown_ns": {
            "fixed": fixed_ns,
            "instruction": instruction_ns,
            "memory": memory_ns,
            "synchronization": sync_ns,
            "total": total_ns,
        },
        "basis": {
            "instruction": instruction_basis,
            "memory": memory_basis,
            "synchronization": sync_basis,
            "per_workitem_scaling": "dispatch_workitem_count",
            "memory_byte_kind": (
                "issued_descriptor_widths_not_memory_transactions"
                if memory_basis.startswith("economics")
                or memory_basis.startswith("dynamic_instruction_mix")
                or memory_basis.startswith("static_instruction_mix")
                else "memory_bytes"
            ),
            "measurement": "predicted_not_measured",
        },
        "cost_coefficients": normalized_coefficients,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("--entry", type=int, default=0)
    args = parser.parse_args()
    with args.report.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    with args.table.open("r", encoding="utf-8") as handle:
        table = json.load(handle)
    if not isinstance(table, Mapping) or not isinstance(
        table.get("cost_coefficients"), Mapping
    ):
        raise SystemExit("tuning table must contain cost_coefficients")
    print(
        json.dumps(
            estimate_execution_cost(
                report, table["cost_coefficients"], entry_index=args.entry
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
