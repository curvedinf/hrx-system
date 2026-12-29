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

Optional per-level tables refine the flat terms: instruction-class costs weight
the instruction mix, occupancy-tier costs weight residency constraints,
memory-hierarchy costs with a cache-reuse table split dispatch-issued bytes
between L2 hits and DRAM at the hit rate measured for the same kernel and grid
(see :mod:`tools.mi100.memory_hierarchy`), and synchronization-kind costs price
execution barriers and wait actions by kind and wait counter. A measured
``execution_count`` reports the per-dispatch total weighted by how often the
dispatch runs; see :mod:`tools.mi100.execution_frequency`.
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


MEMORY_HIERARCHY_LEVELS = ("l2_hit", "dram")
DEFAULT_LINE_BYTES = 64.0
# Cache-reuse lookup bases, in falling order of evidence quality.
CACHE_REUSE_BASES = ("row", "function_default", "default")


def validate_memory_hierarchy_costs(
    value: object,
) -> dict[str, object] | None:
    """Validates optional per-level memory costs, or returns None.

    A cache level can never be slower than DRAM, so ``l2_hit.byte_ns`` must
    not exceed ``dram.byte_ns``.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CostModelError("memory hierarchy costs: expected object")
    levels_value = value.get("levels")
    if not isinstance(levels_value, Mapping):
        raise CostModelError("memory hierarchy costs.levels: expected object")
    levels: dict[str, dict[str, float]] = {}
    for level in MEMORY_HIERARCHY_LEVELS:
        level_value = levels_value.get(level)
        if not isinstance(level_value, Mapping):
            raise CostModelError(
                f"memory hierarchy costs.levels.{level}: expected object"
            )
        cost = level_value.get("byte_ns")
        if (
            isinstance(cost, bool)
            or not isinstance(cost, (int, float))
            or not math.isfinite(cost)
            or cost < 0.0
        ):
            raise CostModelError(
                f"memory hierarchy costs.levels.{level}.byte_ns: expected finite "
                "non-negative number"
            )
        levels[level] = {"byte_ns": float(cost)}
    if levels["l2_hit"]["byte_ns"] > levels["dram"]["byte_ns"]:
        raise CostModelError(
            "memory hierarchy costs: l2_hit.byte_ns must not exceed dram.byte_ns"
        )
    line_bytes = value.get("line_bytes", DEFAULT_LINE_BYTES)
    if (
        isinstance(line_bytes, bool)
        or not isinstance(line_bytes, (int, float))
        or not math.isfinite(line_bytes)
        or line_bytes <= 0.0
    ):
        raise CostModelError(
            "memory hierarchy costs.line_bytes: expected finite positive number"
        )
    return {"line_bytes": float(line_bytes), "levels": levels}


def _hit_rate(value: object, path: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise CostModelError(f"{path}: expected number in [0, 1]")
    return float(value)


def validate_cache_reuse(value: object) -> dict[str, object] | None:
    """Validates the measured L2 hit-rate table, or returns None.

    Rows are keyed by function and exact grid size; ``function_defaults``
    covers unmeasured grids of a known family and ``default_l2_hit_rate``
    covers everything else.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CostModelError("cache reuse: expected object")
    default = _hit_rate(
        value.get("default_l2_hit_rate", 0.0), "cache reuse.default_l2_hit_rate"
    )
    function_defaults_value = value.get("function_defaults", {})
    if not isinstance(function_defaults_value, Mapping):
        raise CostModelError("cache reuse.function_defaults: expected object")
    function_defaults: dict[str, float] = {}
    for name, rate in function_defaults_value.items():
        if not isinstance(name, str) or not name:
            raise CostModelError("cache reuse.function_defaults: expected names")
        function_defaults[name] = _hit_rate(
            rate, f"cache reuse.function_defaults.{name}"
        )
    rows_value = value.get("rows", [])
    if not isinstance(rows_value, list):
        raise CostModelError("cache reuse.rows: expected array")
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, int]] = set()
    for index, row_value in enumerate(rows_value):
        path = f"cache reuse.rows[{index}]"
        if not isinstance(row_value, Mapping):
            raise CostModelError(f"{path}: expected object")
        function = row_value.get("function")
        if not isinstance(function, str) or not function:
            raise CostModelError(f"{path}.function: expected non-empty string")
        grid_size = row_value.get("grid_size")
        if (
            isinstance(grid_size, bool)
            or not isinstance(grid_size, int)
            or grid_size < 1
        ):
            raise CostModelError(f"{path}.grid_size: expected positive integer")
        if (function, grid_size) in seen:
            raise CostModelError(
                f"{path}: duplicate row for {function} grid {grid_size}"
            )
        seen.add((function, grid_size))
        rows.append(
            {
                "function": function,
                "grid_size": grid_size,
                "l2_hit_rate": _hit_rate(
                    row_value.get("l2_hit_rate"), f"{path}.l2_hit_rate"
                ),
            }
        )
    return {
        "default_l2_hit_rate": default,
        "function_defaults": dict(sorted(function_defaults.items())),
        "rows": rows,
    }


SYNC_ACTION_KINDS = ("full_drain", "partial_wait")
# Wait-plan summary field that counts each action kind.
_SYNC_KIND_COUNTS = {
    "full_drain": "full_drain_count",
    "partial_wait": "partial_wait_count",
}


def _cost(value: object, path: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise CostModelError(f"{path}: expected finite non-negative number")
    return float(value)


def validate_synchronization_kind_costs(value: object) -> dict[str, object] | None:
    """Validates optional per-kind synchronization costs, or returns None.

    ``execution_barrier`` costs one execution barrier per workitem, ``actions``
    costs one wait action of each kind, and ``counters`` overrides the action
    cost per wait counter so LDS communication can be priced apart from global
    memory waits.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise CostModelError("synchronization kind costs: expected object")
    if "execution_barrier" not in value:
        raise CostModelError("synchronization kind costs: missing execution_barrier")
    barrier = _cost(
        value["execution_barrier"], "synchronization kind costs.execution_barrier"
    )
    actions_value = value.get("actions", {})
    if not isinstance(actions_value, Mapping):
        raise CostModelError("synchronization kind costs.actions: expected object")
    actions: dict[str, float] = {}
    for kind, cost in actions_value.items():
        if kind not in SYNC_ACTION_KINDS:
            raise CostModelError(
                f"synchronization kind costs.actions.{kind}: unknown action kind"
            )
        actions[kind] = _cost(cost, f"synchronization kind costs.actions.{kind}")
    counters_value = value.get("counters", {})
    if not isinstance(counters_value, Mapping):
        raise CostModelError("synchronization kind costs.counters: expected object")
    counters: dict[str, dict[str, float]] = {}
    for counter, kinds_value in counters_value.items():
        if not isinstance(counter, str) or not counter:
            raise CostModelError(
                "synchronization kind costs.counters: expected counter names"
            )
        if not isinstance(kinds_value, Mapping):
            raise CostModelError(
                f"synchronization kind costs.counters.{counter}: expected object"
            )
        kinds: dict[str, float] = {}
        for kind, cost in kinds_value.items():
            if kind not in SYNC_ACTION_KINDS:
                raise CostModelError(
                    f"synchronization kind costs.counters.{counter}.{kind}: "
                    "unknown action kind"
                )
            kinds[kind] = _cost(
                cost, f"synchronization kind costs.counters.{counter}.{kind}"
            )
        counters[counter] = dict(sorted(kinds.items()))
    return {
        "execution_barrier": barrier,
        "actions": dict(sorted(actions.items())),
        "counters": {name: counters[name] for name in sorted(counters)},
    }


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


# Memory byte bases that count per workitem and must be scaled by the dispatch.
_PER_WORKITEM_MEMORY_BASES = (
    "dynamic_instruction_mix_bytes",
    "static_instruction_mix_bytes",
)


def _dispatch_issued_memory_split(
    entry: Mapping[str, object],
) -> tuple[int, int, bool, int, str] | None:
    """Returns dispatch-issued (read, write, split_known, total, basis) bytes.

    ``split_known`` is false when only a combined total was recorded, in
    which case ``read`` carries the total and ``write`` is zero.
    """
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
                    if (
                        "read_bytes" in dispatch_value
                        and "write_bytes" in dispatch_value
                    ):
                        return (
                            _unsigned(
                                dispatch_value["read_bytes"],
                                "entry.economics.memory.dispatch_issued.read_bytes",
                            ),
                            _unsigned(
                                dispatch_value["write_bytes"],
                                "entry.economics.memory.dispatch_issued.write_bytes",
                            ),
                            True,
                            total,
                            "economics.dispatch_issued",
                        )
                    return total, 0, False, total, "economics.dispatch_issued"
                if "read_bytes" in dispatch_value and "write_bytes" in dispatch_value:
                    read = _unsigned(
                        dispatch_value["read_bytes"],
                        "entry.economics.memory.dispatch_issued.read_bytes",
                    )
                    write = _unsigned(
                        dispatch_value["write_bytes"],
                        "entry.economics.memory.dispatch_issued.write_bytes",
                    )
                    return read, write, True, read + write, "economics.dispatch_issued"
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
            read = _unsigned(
                mix_value["memory_read_byte_count"],
                f"entry.{field}.memory_read_byte_count",
            )
            write = _unsigned(
                mix_value["memory_write_byte_count"],
                f"entry.{field}.memory_write_byte_count",
            )
            return read, write, True, read + write, basis
    return None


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


def _entry_grid_size(
    report: Mapping[str, object], entry: Mapping[str, object]
) -> int | None:
    """Returns the static dispatch grid, which may be recorded at either level."""
    workload_value = entry.get("workload", report.get("workload"))
    if not isinstance(workload_value, Mapping):
        return None
    count_value = workload_value.get("workgroup_count")
    if not isinstance(count_value, Mapping):
        return None
    flat = count_value.get("flat")
    if isinstance(flat, bool) or not isinstance(flat, int) or flat < 1:
        return None
    return flat


def lookup_l2_hit_rate(
    cache_reuse: object, function: str | None, grid_size: int | None
) -> tuple[float, str]:
    """Returns the predicted L2 hit rate and the basis it was taken from."""
    normalized = validate_cache_reuse(cache_reuse)
    if normalized is None:
        raise CostModelError("cache reuse: expected object")
    if function is not None and grid_size is not None:
        for row in normalized["rows"]:
            if row["function"] == function and row["grid_size"] == grid_size:
                return float(row["l2_hit_rate"]), "row"
    if function is not None:
        defaults = normalized["function_defaults"]
        if function in defaults:
            return defaults[function], "function_default"
    return float(normalized["default_l2_hit_rate"]), "default"


def memory_hierarchy_breakdown(
    report: Mapping[str, object],
    entry: Mapping[str, object],
    hierarchy_costs: object,
    cache_reuse: object,
    *,
    read_bytes: int,
    write_bytes: int,
) -> dict[str, object]:
    """Splits dispatch-issued bytes between L2 hits and DRAM by measured reuse.

    Reads are served partly from L2 at the hit rate measured for the same
    kernel and grid; the remainder and all writes reach DRAM. The split is a
    prediction from calibrated tables, never a measurement of this dispatch.
    """
    normalized_costs = validate_memory_hierarchy_costs(hierarchy_costs)
    if normalized_costs is None:
        raise CostModelError("memory hierarchy costs: expected object")
    levels = normalized_costs["levels"]
    function = entry.get("function") or entry.get("source_function")
    grid_size = _entry_grid_size(report, entry)
    hit_rate, reuse_basis = lookup_l2_hit_rate(
        cache_reuse,
        function if isinstance(function, str) and function else None,
        grid_size,
    )
    l2_hit_bytes = read_bytes * hit_rate
    dram_read_bytes = read_bytes * (1.0 - hit_rate)
    dram_bytes = dram_read_bytes + write_bytes
    l2_cost = levels["l2_hit"]["byte_ns"] * l2_hit_bytes
    dram_cost = levels["dram"]["byte_ns"] * dram_bytes
    return {
        "l2_hit_rate": hit_rate,
        "reuse_basis": reuse_basis,
        "grid_size": grid_size,
        "issued_read_bytes": read_bytes,
        "issued_write_bytes": write_bytes,
        "levels": {
            "l2_hit": {
                "bytes": l2_hit_bytes,
                "byte_ns": levels["l2_hit"]["byte_ns"],
                "cost_ns": l2_cost,
            },
            "dram": {
                "bytes": dram_bytes,
                "read_bytes": dram_read_bytes,
                "write_bytes": write_bytes,
                "byte_ns": levels["dram"]["byte_ns"],
                "cost_ns": dram_cost,
            },
        },
        "total_ns": l2_cost + dram_cost,
        "levels_separated": levels["l2_hit"]["byte_ns"] < levels["dram"]["byte_ns"],
        "measurement": "predicted_from_calibrated_tables",
    }


def _barrier_effects(entry: Mapping[str, object]) -> tuple[int | None, str | None]:
    """Returns per-workitem execution barriers from the instruction mix."""
    for field, basis in (
        ("dynamic_instruction_mix", "dynamic"),
        ("static_instruction_mix", "static"),
    ):
        mix_value = entry.get(field)
        if isinstance(mix_value, Mapping) and "execution_barrier_count" in mix_value:
            return (
                _unsigned(
                    mix_value["execution_barrier_count"],
                    f"entry.{field}.execution_barrier_count",
                ),
                basis,
            )
    return None, None


def _wait_reason_rows(
    report: Mapping[str, object], entry: Mapping[str, object]
) -> list[Mapping[str, object]]:
    """Returns the wait reason rows recorded for this entry's function."""
    rows_value = report.get("wait_reason_summary_rows")
    rows = None
    if isinstance(rows_value, Mapping):
        rows = rows_value.get("rows")
    elif isinstance(rows_value, list):
        rows = rows_value
    if not isinstance(rows, list):
        return []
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
    return [
        row
        for row in rows
        if isinstance(row, Mapping)
        and (not entry_names or row.get("function") in entry_names)
    ]


def _sync_counts(summary: object, path: str) -> tuple[int, dict[str, int]]:
    """Returns (action_count, {kind: count}) from a wait-plan summary."""
    summary = _object(summary, path)
    action_count = _unsigned(summary.get("action_count"), f"{path}.action_count")
    counts = {
        kind: _unsigned(summary.get(field), f"{path}.{field}")
        for kind, field in _SYNC_KIND_COUNTS.items()
    }
    return action_count, counts


def synchronization_breakdown(
    report: Mapping[str, object],
    entry: Mapping[str, object],
    kind_costs: object,
    *,
    workitems: int,
) -> dict[str, object]:
    """Costs execution barriers and wait actions by kind and wait counter.

    Barriers come from the instruction mix and wait actions from the wait
    plan. When wait reason rows are recorded, each counter and reason is
    priced separately: waits on the ``lds`` counter synchronize workgroup
    communication through shared memory while ``vmem_*`` waits synchronize
    global memory. Every action without a cost is listed, never assumed free.
    """
    normalized = validate_synchronization_kind_costs(kind_costs)
    if normalized is None:
        raise CostModelError("synchronization kind costs: expected object")
    barriers, barrier_basis = _barrier_effects(entry)
    wait_plan_value = entry.get("wait_plan")
    wait_plan = wait_plan_value if isinstance(wait_plan_value, Mapping) else None
    missing: list[str] = []
    if barriers is None:
        missing.append("execution_barrier_count")
    if wait_plan is None:
        missing.append("wait_plan")
    if missing:
        return {
            "available": False,
            "missing_evidence": missing,
            "synchronization_kind_costs": normalized,
        }
    assert barriers is not None and barrier_basis is not None
    workitems = _unsigned(workitems, "workitems")
    barrier_ns = normalized["execution_barrier"] * barriers * workitems
    rows = _wait_reason_rows(report, entry)
    groups: list[dict[str, object]] = []
    if rows:
        sources = [
            (
                row.get("counter"),
                row.get("reason"),
                row.get("summary"),
                "wait_reason_summary_rows",
            )
            for row in rows
        ]
    else:
        sources = [(None, None, wait_plan, "wait_plan")]
    actions_total = 0.0
    uncosted: list[dict[str, object]] = []
    for counter, reason, summary, basis in sources:
        path = (
            f"wait_reason_summary_rows[{len(groups)}].summary"
            if rows
            else "entry.wait_plan"
        )
        action_count, counts = _sync_counts(summary, path)
        cost_ns = 0.0
        for kind, count in counts.items():
            per_action = None
            overrides = normalized["counters"].get(counter)
            if overrides is not None and kind in overrides:
                per_action = overrides[kind]
            elif kind in normalized["actions"]:
                per_action = normalized["actions"][kind]
            if per_action is None:
                if count:
                    uncosted.append(
                        {
                            "counter": counter,
                            "reason": reason,
                            "kind": kind,
                            "count": count,
                        }
                    )
                continue
            cost_ns += per_action * count * workitems
        leftover = action_count - sum(counts.values())
        if leftover > 0:
            uncosted.append(
                {
                    "counter": counter,
                    "reason": reason,
                    "kind": "other",
                    "count": leftover,
                }
            )
        actions_total += cost_ns
        groups.append(
            {
                "counter": counter,
                "reason": reason,
                **counts,
                "cost_ns": cost_ns,
                "basis": basis,
            }
        )
    return {
        "available": True,
        "workitems": workitems,
        "execution_barrier": {
            "count": barriers,
            "cost_ns": barrier_ns,
            "basis": barrier_basis,
        },
        "wait_actions": groups,
        "wait_action_cost_ns": actions_total,
        "uncosted_actions": uncosted,
        "total_ns": barrier_ns + actions_total,
        "basis": {
            "execution_barrier": barrier_basis,
            "wait_actions": "wait_reason_summary_rows" if rows else "wait_plan",
        },
        "measurement": "predicted_not_measured",
    }


def estimate_execution_cost(
    report: Mapping[str, object],
    coefficients: Mapping[str, object],
    *,
    entry_index: int = 0,
    instruction_class_costs: object = None,
    occupancy_tier_costs: object = None,
    memory_hierarchy_costs: object = None,
    cache_reuse: object = None,
    synchronization_kind_costs: object = None,
    execution_count: int | None = None,
) -> dict[str, object]:
    """Returns a source-traced linear cost breakdown or missing evidence.

    With ``memory_hierarchy_costs`` and ``cache_reuse`` the memory term is
    split into L2-hit and DRAM bytes at the measured hit rate of the same
    kernel and grid; without them the flat ``memory_ns`` coefficient applies.
    With ``synchronization_kind_costs`` barriers and wait actions are priced
    by kind and wait counter; without it the flat ``sync_ns`` coefficient
    applies. With ``execution_count``, the measured number of times the
    dispatch runs per step, the per-dispatch total is also reported weighted
    by that frequency.
    """
    report = _object(report, "report")
    normalized_coefficients = validate_cost_coefficients(coefficients)
    normalized_class_costs = validate_instruction_class_costs(instruction_class_costs)
    normalized_occupancy_costs = validate_occupancy_tier_costs(occupancy_tier_costs)
    normalized_hierarchy_costs = validate_memory_hierarchy_costs(memory_hierarchy_costs)
    normalized_cache_reuse = validate_cache_reuse(cache_reuse)
    normalized_sync_costs = validate_synchronization_kind_costs(
        synchronization_kind_costs
    )
    if execution_count is not None and (
        isinstance(execution_count, bool)
        or not isinstance(execution_count, int)
        or execution_count < 1
    ):
        raise CostModelError("execution_count: expected positive integer")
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
    memory_split = _dispatch_issued_memory_split(entry)
    memory_bytes = None
    memory_basis = None
    memory_read_bytes = memory_write_bytes = None
    memory_split_known = False
    if memory_split is not None:
        read_bytes, write_bytes, split_known, total, basis = memory_split
        if basis in _PER_WORKITEM_MEMORY_BASES:
            if workitems is None:
                memory_split = None
            else:
                read_bytes *= workitems
                write_bytes *= workitems
                total *= workitems
        if memory_split is not None:
            memory_bytes, memory_basis = total, basis
            memory_read_bytes, memory_write_bytes = read_bytes, write_bytes
            memory_split_known = split_known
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
    hierarchy_breakdown = None
    if normalized_hierarchy_costs is not None and memory_bytes is not None:
        if not memory_split_known:
            missing.append("memory_read_write_split")
        else:
            assert memory_read_bytes is not None and memory_write_bytes is not None
            hierarchy_breakdown = memory_hierarchy_breakdown(
                report,
                entry,
                normalized_hierarchy_costs,
                normalized_cache_reuse,
                read_bytes=memory_read_bytes,
                write_bytes=memory_write_bytes,
            )
    sync_breakdown = None
    if normalized_sync_costs is not None and workitems is not None:
        sync_breakdown = synchronization_breakdown(
            report, entry, normalized_sync_costs, workitems=workitems
        )
        if not sync_breakdown["available"]:
            missing.extend(sync_breakdown["missing_evidence"])
    tables: dict[str, object] = {
        "cost_coefficients": normalized_coefficients,
        "instruction_class_costs": normalized_class_costs,
        "occupancy_tier_costs": normalized_occupancy_costs,
        "memory_hierarchy_costs": normalized_hierarchy_costs,
        "cache_reuse": normalized_cache_reuse,
        "synchronization_kind_costs": normalized_sync_costs,
    }
    if missing:
        return {
            "available": False,
            "function": function,
            "entry_index": entry_index,
            "missing_evidence": missing,
            **tables,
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
    if hierarchy_breakdown is not None:
        # The calibration intercept is reported with the model; the base
        # fixed coefficient stays the single launch-overhead term.
        memory_ns = float(hierarchy_breakdown["total_ns"])
    else:
        memory_ns = normalized_coefficients["memory_ns"] * memory_bytes
    if sync_breakdown is not None:
        sync_ns = float(sync_breakdown["total_ns"])
        sync_basis = (
            f"{sync_breakdown['basis']['execution_barrier']}"
            f"+{sync_breakdown['basis']['wait_actions']}_kind_weighted"
        )
    else:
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
        **tables,
    }
    if instruction_class_breakdown is not None:
        result["instruction_class_breakdown"] = instruction_class_breakdown
    if occupancy_breakdown is not None:
        result["occupancy_tier_breakdown"] = occupancy_breakdown
    if hierarchy_breakdown is not None:
        result["memory_hierarchy_breakdown"] = hierarchy_breakdown
        result["basis"]["memory"] = f"{memory_basis}+memory_hierarchy"
        result["basis"]["memory_hierarchy"] = {
            "l2_hit_rate": hierarchy_breakdown["l2_hit_rate"],
            "reuse_basis": hierarchy_breakdown["reuse_basis"],
            "levels_separated": hierarchy_breakdown["levels_separated"],
        }
    if sync_breakdown is not None:
        result["synchronization_breakdown"] = sync_breakdown
        result["basis"]["synchronization_kinds"] = {
            "wait_actions": sync_breakdown["basis"]["wait_actions"],
            "uncosted_action_count": len(sync_breakdown["uncosted_actions"]),
        }
    if execution_count is not None:
        # The dispatch's cost per step is its per-dispatch cost times the
        # measured number of times it runs.
        result["execution_count"] = execution_count
        result["frequency_weighted_ns"] = total_ns * execution_count
        result["basis"]["execution_frequency"] = {
            "count": execution_count,
            "source": "supplied_dispatch_count",
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("--entry", type=int, default=0)
    parser.add_argument(
        "--execution-count",
        type=int,
        help="measured number of times the dispatch runs per step",
    )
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
                memory_hierarchy_costs=table.get("memory_hierarchy_costs"),
                cache_reuse=table.get("cache_reuse"),
                synchronization_kind_costs=table.get("synchronization_kind_costs"),
                execution_count=args.execution_count,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
