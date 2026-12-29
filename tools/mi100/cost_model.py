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
from collections.abc import Mapping, Sequence
from pathlib import Path

from tools.mi100.kernel_tuning import COST_COEFFICIENT_KEYS


class CostModelError(ValueError):
    """Raised when compile-report evidence or cost coefficients are invalid."""


INSTRUCTION_CLASS_KEYS = (
    "scalar_alu",
    "vector_alu",
    "matrix",
    "memory",
    "conversion",
    "control",
    "register_move",
    "other",
)


def validate_occupancy_tier_costs(
    value: object,
) -> dict[str, list[float]] | None:
    """Validates optional per-resource occupancy-tier costs, or returns None."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CostModelError("occupancy tier costs: expected object")
    result: dict[str, list[float]] = {}
    for resource, tiers in value.items():
        if not isinstance(resource, str) or not resource:
            raise CostModelError("occupancy tier costs: expected resource names")
        if not isinstance(tiers, Sequence) or isinstance(tiers, str) or not tiers:
            raise CostModelError(
                f"occupancy tier costs.{resource}: expected a non-empty array"
            )
        costs: list[float] = []
        for tier, cost in enumerate(tiers, 1):
            if isinstance(cost, bool) or not isinstance(cost, (int, float)):
                raise CostModelError(
                    f"occupancy tier costs.{resource}[{tier}]: expected number"
                )
            number = float(cost)
            if not math.isfinite(number) or number < 0.0:
                raise CostModelError(
                    f"occupancy tier costs.{resource}[{tier}]: expected finite "
                    "non-negative number"
                )
            costs.append(number)
        result[resource] = costs
    return result


def validate_instruction_class_costs(
    value: object,
) -> dict[str, float] | None:
    """Validates optional per-class instruction costs, or returns None."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CostModelError("instruction class costs: expected object")
    missing = [key for key in INSTRUCTION_CLASS_KEYS if key not in value]
    if missing:
        raise CostModelError("instruction class costs: missing " + ", ".join(missing))
    result: dict[str, float] = {}
    for key in INSTRUCTION_CLASS_KEYS:
        cost = value[key]
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            raise CostModelError(f"instruction class costs.{key}: expected number")
        number = float(cost)
        if not math.isfinite(number) or number < 0.0:
            raise CostModelError(
                f"instruction class costs.{key}: expected finite non-negative number"
            )
        result[key] = number
    return result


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


def _instruction_mix(
    entry: Mapping[str, object],
) -> tuple[Mapping[str, object] | None, str | None]:
    for field, basis in (
        ("dynamic_instruction_mix", "dynamic"),
        ("static_instruction_mix", "static"),
    ):
        mix = entry.get(field)
        if isinstance(mix, Mapping) and "descriptor_count" in mix:
            return mix, f"{field}"
    return None, None


def _mix_count(mix: Mapping[str, object], field: str, path: str) -> int:
    return _unsigned(mix.get(field, 0), f"{path}.{field}")


def instruction_mix_breakdown(
    entry: Mapping[str, object], class_costs: object
) -> dict[str, object]:
    """Returns a per-workitem instruction-class latency breakdown."""
    normalized = validate_instruction_class_costs(class_costs)
    if normalized is None:
        raise CostModelError("instruction class costs: expected object")
    mix, basis = _instruction_mix(entry)
    if mix is None:
        raise CostModelError("entry: missing instruction mix")
    path = f"entry.{basis}"
    counts = {
        "scalar_alu": _mix_count(mix, "scalar_alu_count", path),
        "vector_alu": _mix_count(mix, "vector_alu_count", path),
        "matrix": _mix_count(mix, "matrix_count", path),
        "memory": (
            _mix_count(mix, "global_memory_count", path)
            + _mix_count(mix, "flat_memory_count", path)
            + _mix_count(mix, "local_memory_count", path)
            + _mix_count(mix, "scalar_memory_count", path)
            + _mix_count(mix, "private_memory_count", path)
            + _mix_count(mix, "generic_memory_count", path)
        ),
        "conversion": _mix_count(mix, "conversion_count", path),
        "control": _mix_count(mix, "control_count", path),
        "register_move": _mix_count(mix, "register_move_count", path),
        "other": (
            _mix_count(mix, "atomic_count", path)
            + _mix_count(mix, "cache_count", path)
            + _mix_count(mix, "unknown_count", path)
        ),
    }
    cost_ns = {key: counts[key] * normalized[key] for key in INSTRUCTION_CLASS_KEYS}
    return {
        "basis": basis,
        "counts": counts,
        "cost_ns": cost_ns,
        "total_ns": float(sum(cost_ns.values())),
    }


def occupancy_tier_breakdown(
    report: Mapping[str, object],
    entry: Mapping[str, object],
    tier_costs: object,
) -> dict[str, object]:
    """Returns occupancy-tier costs from the report's residency constraints."""
    normalized = validate_occupancy_tier_costs(tier_costs)
    if normalized is None:
        raise CostModelError("occupancy tier costs: expected object")
    constraints = report.get("residency_constraints")
    rows = constraints.get("rows") if isinstance(constraints, Mapping) else None
    if not isinstance(rows, list):
        rows = []
    entry_names = {
        entry.get(field)
        for field in (
            "function",
            "source_function",
            "target_export",
            "target_export_symbol",
        )
        if isinstance(entry.get(field), str)
    }
    result: list[dict[str, object]] = []
    uncosted: set[str] = set()
    total = 0.0
    for row in rows:
        if not isinstance(row, Mapping):
            raise CostModelError("residency_constraints.rows: expected objects")
        function = row.get("function")
        if isinstance(function, str) and entry_names and function not in entry_names:
            continue
        resource = row.get("name")
        if not isinstance(resource, str) or not resource:
            raise CostModelError("residency_constraints.rows[].name: expected string")
        tier = row.get("independent_tier")
        if isinstance(tier, bool) or not isinstance(tier, int) or tier < 1:
            raise CostModelError(
                "residency_constraints.rows[].independent_tier: expected "
                "positive integer"
            )
        costs = normalized.get(resource)
        if costs is None or tier > len(costs):
            uncosted.add(resource)
            cost = 0.0
        else:
            cost = costs[tier - 1]
        total += cost
        result.append(
            {
                "resource": resource,
                "tier": tier,
                "limiting": bool(row.get("limiting", False)),
                "cost_ns": cost,
            }
        )
    return {
        "constraints": result,
        "total_ns": total,
        "uncosted_resources": sorted(uncosted),
    }


def estimate_execution_cost(
    report: Mapping[str, object],
    coefficients: Mapping[str, object],
    *,
    entry_index: int = 0,
    instruction_class_costs: object = None,
    occupancy_tier_costs: object = None,
) -> dict[str, object]:
    """Returns a source-traced linear cost breakdown or missing evidence."""
    report = _object(report, "report")
    normalized_coefficients = validate_cost_coefficients(coefficients)
    normalized_class_costs = validate_instruction_class_costs(instruction_class_costs)
    normalized_occupancy_costs = validate_occupancy_tier_costs(occupancy_tier_costs)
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
    instruction_class_breakdown = None
    if normalized_class_costs is not None:
        mix, _ = _instruction_mix(entry)
        if mix is None:
            missing.append("instruction_mix")
        else:
            instruction_class_breakdown = instruction_mix_breakdown(
                entry, normalized_class_costs
            )
    occupancy_breakdown = None
    if normalized_occupancy_costs is not None:
        constraints = report.get("residency_constraints")
        constraint_rows = (
            constraints.get("rows") if isinstance(constraints, Mapping) else None
        )
        if not isinstance(constraint_rows, list) or not constraint_rows:
            missing.append("occupancy_tiers")
        else:
            occupancy_breakdown = occupancy_tier_breakdown(
                report, entry, normalized_occupancy_costs
            )
    if missing:
        return {
            "available": False,
            "function": function,
            "entry_index": entry_index,
            "missing_evidence": missing,
            "cost_coefficients": normalized_coefficients,
            "instruction_class_costs": normalized_class_costs,
            "occupancy_tier_costs": normalized_occupancy_costs,
        }
    assert workitems is not None and instruction_per_workitem is not None
    assert memory_bytes is not None and sync_per_workitem is not None
    instruction_effects = instruction_per_workitem * workitems
    sync_effects = sync_per_workitem * workitems
    fixed_ns = normalized_coefficients["fixed_ns"]
    if instruction_class_breakdown is not None:
        instruction_ns = float(instruction_class_breakdown["total_ns"]) * workitems
        instruction_basis = f"{instruction_class_breakdown['basis']}_class_weighted"
    else:
        instruction_ns = normalized_coefficients["instruction_ns"] * instruction_effects
    memory_ns = normalized_coefficients["memory_ns"] * memory_bytes
    sync_ns = normalized_coefficients["sync_ns"] * sync_effects
    occupancy_ns = (
        float(occupancy_breakdown["total_ns"])
        if occupancy_breakdown is not None
        else 0.0
    )
    total_ns = fixed_ns + instruction_ns + memory_ns + sync_ns + occupancy_ns
    breakdown: dict[str, float] = {
        "fixed": fixed_ns,
        "instruction": instruction_ns,
        "memory": memory_ns,
        "synchronization": sync_ns,
        "total": total_ns,
    }
    if occupancy_breakdown is not None:
        breakdown["occupancy"] = occupancy_ns
    result: dict[str, object] = {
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
        "breakdown_ns": breakdown,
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
        "instruction_class_costs": normalized_class_costs,
        "occupancy_tier_costs": normalized_occupancy_costs,
    }
    if instruction_class_breakdown is not None:
        result["instruction_class_breakdown"] = instruction_class_breakdown
    if occupancy_breakdown is not None:
        result["occupancy_tier_breakdown"] = occupancy_breakdown
    return result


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
                report,
                table["cost_coefficients"],
                entry_index=args.entry,
                instruction_class_costs=table.get("instruction_class_costs"),
                occupancy_tier_costs=table.get("occupancy_tier_costs"),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
